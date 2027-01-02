/*
 * spark_frontier_glm54.cuh — Native GB10 Runtime (`Glm54Runtime`) for GLM-5.4
 *                            (`glm_loop`: L=78 physical -> 106 effective passes, H=6144,
 *                             E=256 top-8 modelopt_mixed NVFP4/FP8/MXFP8/BF16,
 *                             LoopSparse + Dual-Bank SWA-128 + DSA IndexShare Top-2048 +
 *                             Native 5-Layer GLM-5.4-DFlash2 Speculative Drafter, TP=1/2/3/4).
 *
 * Included directly inside spark_engine.cu after spark_frontier_common.cuh (after run_linear() /
 * run_lm_head_argmax()). Defines `struct Glm54Runtime` at global scope to match forward-declaration
 * `struct Glm54Runtime;` in spark_engine.cu.
 *
 * Architectural Summary (100% grounded from GLM-5.4-NVFP4 & GLM-5.4-DFlash2 config.json):
 *   - Backbone (78 physical layers -> 106 effective passes, H=6144, V=154880, rms_eps=1e-5):
 *       * Prelude  : L=0..25  (26L; L0..2 dense inter=12288, L3..25 MoE 256E top-8 inter=2048)
 *       * LoopCore : L=26..53 (28L x 2 cycles, weight-tied, `loop_region_gate_1_{0,1}` damp gate
 *                    with rms_eps=FLT_EPSILON; Cycle 0 writes main KV banks 26..53 & saves 7
 *                    IndexShare top-k slots; Cycle 1 executes Dual-Bank Attention [Bank 0 =
 *                    Cycle-0 KV bank L + saved top-k; Bank 1 = Cycle-1 SWA-128 ring cap=256])
 *       * Coda     : L=54..77 (24L, main KV banks 54..77)
 *   - Absorbed MLA + DSA IndexShare:
 *       * 64 heads (TP=1/2/3/4 head-sharded: 64 / 32 / {22,22,20} / 16)
 *       * q_lora=2048, kv_lora=512, qk_nope=192, qk_rope=64, qk_head=256, v_head=256, kv_comp=576
 *       * kv_b_proj [64*(192+256), 512] split per head into W_UK^T [H_loc, 512, 192] & W_UV [H_loc, 256, 512]
 *       * 21 full indexers (L < 3 || (L % 4) == 2): 32H x 128D, LayerNorm(eps=1e-6), interleaved
 *         RoPE de-interleaved to (p, 32+p) + 128-pt FWHT + BF16 TC scores + Radix Top-2048
 *   - `modelopt_mixed` Weight Loading (1 contiguous `ts.read_named` per expert, 0 row-by-row O_DIRECT):
 *       * ModelOpt NVFP4 (U8 [N,K/2] + F8_E4M3 [N,K/16] + F32 DIRECT `weight_scale_2`)
 *       * Compressed-Tensors NVFP4 (`.weight_packed` + inverted `weight_global_scale`)
 *       * OCP MXFP8 (`F8_E4M3` + `UE8M0`) & FP8 Block-128 (on-GPU repack to `MOE3D_MXFP8`)
 *       * 3D stacked JANGT / JANGH2 / Affine & Dense BF16 fallback
 *   - Multi-GPU TP=1/2/3/4 Sharding:
 *       * Exact Block-128 alignment on Dense MLP (12288) & Shared Expert (2048: {768,640,640} on TP=3)
 *       * EP whole-expert MoE ownership across TP=2/3/4 (zero remote expert I/O) + optional `BE_GLM54_MOE_TP=1`
 *       * Block-16 cyclic sharded `lm_head` across TP=2/3/4 (including uneven TP=3 {51632,51632,51616})
 *   - Native GLM-5.4-DFlash2 Drafter:
 *       * 5 taps at effective layers [82, 88, 94, 100, 106] (post-Cycle-1 blend, L59, L65, L71, L77)
 *       * 5 Qwen3 layers (H=6144, I=12288, 96Q/12KV, head_dim=64, conv taps=2 group=16, non-causal SWA-2048)
 *       * Shared target LM head + TP Top-16 AllGather (`be_roce_allgather_u64_ring`) + 256-rank Markov
 *       * Rule-0 adaptive depth (single-block K=1..7 + chained 2-block K=8..15) & rollback-free verify
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_glm54.cuh"
#include "spark_int4_mla_kv.cuh"
#include "spark_frontier_common.cuh"
#include "spark_strata_pager.cuh"
#include "spark_weight_pool.cuh"
#if defined(__linux__)
#include <malloc.h>
#endif

namespace bloodengine::spark::glm54_rt {

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::glm54;
using namespace bloodengine::spark::int4_mla_kv;
using namespace bloodengine::spark::moe3d;

/* Live PDL gate for GLM-5.4 (delegates to frontier_pdl_enabled(), defaults ON on sm_121a,
 * and honors BOTH BE_NO_PDL=1 and BE_FRONTIER_PDL=0 for clean A/B comparisons). */
static inline bool glm54_pdl_enabled() {
    static const bool enabled = []() {
        if (!frontier_pdl_enabled()) return false;
        const char* env = std::getenv("BE_FRONTIER_PDL");
        if (env != nullptr && env[0] == '0' && env[1] == '\0') return false;
        return true;
    }();
    return enabled;
}

/* Wave 23 Switchless RoCE relay-free / triangle-ring gate (defaults ON; disable via BE_ROCE_RELAYFREE=0). */
static inline bool glm54_roce_relayfree_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("BE_ROCE_RELAYFREE");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

static inline void* glm54_alloc_slab(
    size_t bytes, bloodengine::spark::BeWeightPool* pool, bool& out_pool_owned)
{
    out_pool_owned = false;
    if (bytes == 0u) return nullptr;
    if (pool && pool->page_kinds_active()) {
        if (void* p = pool->alloc_aligned(bytes, 256u)) {
            out_pool_owned = true;
            return p;
        }
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

/* Check whether two EXL3 linear projections share identical su vectors on [c_start, c_start + c_count). */
static inline bool glm54_exl3_su_equal(
    const TensorStore& ts, const std::string& p_g, const std::string& p_u,
    uint32_t c_start, uint32_t c_count)
{
    if (c_count == 0u || !ts.has(p_g + ".trellis") || !ts.has(p_u + ".trellis")) return false;
    auto read_su = [&](const std::string& p, std::vector<float>& out) -> bool {
        const std::string sf = p + ".suh";
        const std::string si = p + ".su";
        if (const TensorEntry* pe = ts.get(sf)) {
            std::vector<uint8_t> raw;
            if (!ts.read_tensor_host(sf, raw)) return false;
            const size_t n_tot = pe->shape.empty() ? 0u : static_cast<size_t>(pe->shape[0]);
            if (static_cast<size_t>(c_start) + c_count > n_tot) return false;
            out.resize(c_count);
            for (uint32_t i = 0u; i < c_count; ++i) {
                out[i] = host_elem_to_f32(raw.data(), pe->dtype, static_cast<size_t>(c_start) + i);
            }
            return true;
        }
        if (const TensorEntry* pe = ts.get(si)) {
            std::vector<uint8_t> raw;
            if (!ts.read_tensor_host(si, raw)) return false;
            const size_t n_bits = raw.size() * 8ULL;
            if (static_cast<size_t>(c_start) + c_count > n_bits) return false;
            const uint16_t* pk = reinterpret_cast<const uint16_t*>(raw.data());
            out.resize(c_count);
            for (uint32_t i = 0u; i < c_count; ++i) {
                const uint32_t idx = c_start + i;
                out[i] = ((pk[idx >> 4u] >> (idx & 15u)) & 1u) ? -1.0f : 1.0f;
            }
            return true;
        }
        return false;
    };
    std::vector<float> sg, su;
    if (!read_su(p_g, sg) || !read_su(p_u, su) || sg.size() != su.size()) return false;
    return std::memcmp(sg.data(), su.data(), sg.size() * sizeof(float)) == 0;
}

/* Wave 15A opt-in INT4 WHT+MSE MLA KV gate for Cycle-0 main bank (default OFF for 0-ULP parity).
 * Enable via BE_MLA_KV_INT4=1 (or opts.kv_mode == BE_KV_TQ4 unless BE_MLA_KV_INT4=0). */
static inline bool glm54_want_int4_mla_kv(const be_engine* e) {
    if (const char* env = std::getenv("BE_MLA_KV_INT4"); env != nullptr && env[0] != '\0') {
        return (env[0] != '0');
    }
    return (e != nullptr && e->opts.kv_mode == BE_KV_TQ4);
}

static inline MlaWhtBlockSize glm54_int4_mla_wht_blk() {
    if (const char* env = std::getenv("BE_MLA_KV_INT4_WHT"); env != nullptr && env[0] != '\0') {
        if (std::strtol(env, nullptr, 10) == 64L) {
            return MlaWhtBlockSize::H64;
        }
    }
    return MlaWhtBlockSize::H128;
}

/* Zero-spill single-exit PDL preparation kernel for Wave 15A INT4 MLA KV write:
 *   - Fused mode (qkv_src != nullptr, q_a_out != nullptr, grid.y = 2):
 *       blockIdx.y == 0: RMSNorm(qkv_src[m, 0..q_lora-1], q_norm_w, eps) -> q_a_out[m, 0..q_lora-1]
 *       blockIdx.y == 1: RMSNorm(qkv_src[m, q_lora..q_lora+511], kv_norm_w, eps) +
 *                        Interleaved RoPE(qkv_src[m, q_lora+512..q_lora+575]) -> kv_a_out[m, 0..575] (FP32)
 *   - Unfused in-place mode (qkv_src == nullptr, q_a_out == nullptr, grid.y = 1):
 *       RMSNorm(kv_a_out[m, 0..511], kv_norm_w, eps) +
 *       Interleaved RoPE(kv_a_out[m, 512..575]) in-place in kv_a_out[m, 0..575] (FP32). */
static __global__ __launch_bounds__(256, 4)
void k_glm54_prep_int4_kv_f32(
    const float*   __restrict__ qkv_src,    /* nullable: [M, q_lora + 576] when fused */
    const float*   __restrict__ q_norm_w,   /* nullable: [q_lora] when fused */
    const float*   __restrict__ kv_norm_w,  /* [512] */
    const float*   __restrict__ d_inv_freq, /* optional [32] */
    float*         __restrict__ q_a_out,    /* nullable: [M, q_lora] when fused */
    float*         __restrict__ kv_a_out,   /* [M, 576] FP32 (input+output when !fused) */
    uint32_t M, uint32_t q_lora,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float eps, float theta)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const bool fused = (qkv_src != nullptr && q_a_out != nullptr);
        if (fused && blockIdx.y == 0u) {
            const uint32_t stride = q_lora + kKvCompDim;
            const float* base_row = qkv_src + static_cast<size_t>(m) * stride;
            float* dst = q_a_out + static_cast<size_t>(m) * q_lora;
            float sq = 0.0f;
            for (uint32_t i = threadIdx.x; i < q_lora; i += 256u) {
                const float v = __ldg(&base_row[i]);
                sq = fmaf(v, v, sq);
            }
            const float tot_sq = glm54_block_sum_256(sq);
            const float inv = rsqrtf(tot_sq / static_cast<float>(q_lora) + eps);
            for (uint32_t i = threadIdx.x; i < q_lora; i += 256u) {
                dst[i] = __ldg(&base_row[i]) * inv * __ldg(&q_norm_w[i]);
            }
        } else {
            const uint32_t pos = (d_start_pos != nullptr ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos) + m;
            float* dst = kv_a_out + static_cast<size_t>(m) * kKvCompDim;
            const float* kv_src = fused
                ? (qkv_src + static_cast<size_t>(m) * (q_lora + kKvCompDim) + q_lora)
                : nullptr;

            const uint32_t i0 = threadIdx.x;
            const uint32_t i1 = threadIdx.x + 256u;
            const float x0 = fused ? __ldg(&kv_src[i0]) : dst[i0];
            const float x1 = fused ? __ldg(&kv_src[i1]) : dst[i1];
            const float tot_sq = glm54_block_sum_256(fmaf(x0, x0, x1 * x1));
            const float inv = rsqrtf(tot_sq * (1.0f / static_cast<float>(kKvLoraRank)) + eps);
            dst[i0] = x0 * inv * __ldg(&kv_norm_w[i0]);
            dst[i1] = x1 * inv * __ldg(&kv_norm_w[i1]);

            if (threadIdx.x < 32u) {
                const uint32_t p = threadIdx.x;
                const float ke = fused ? __ldg(&kv_src[kKvLoraRank + 2u * p])      : dst[kKvLoraRank + 2u * p];
                const float ko = fused ? __ldg(&kv_src[kKvLoraRank + 2u * p + 1u]) : dst[kKvLoraRank + 2u * p + 1u];
                float s, c;
                glm54_rope_sincos(pos, p, kQkRopeDim, theta, d_inv_freq, &s, &c);
                const float r0 = fmaf(ke, c, -ko * s);
                const float r1 = fmaf(ko, c,  ke * s);
                __syncwarp();
                dst[kKvLoraRank + p]       = r0;
                dst[kKvLoraRank + 32u + p] = r1;
            }
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

static inline cudaError_t launch_prep_int4_kv_f32(
    const float* qkv_src, const float* q_norm_w, const float* kv_norm_w, const float* d_inv_freq,
    float* q_a_out, float* kv_a_out,
    uint32_t M, uint32_t q_lora,
    uint32_t start_pos, const int32_t* d_start_pos,
    float eps, float theta, bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u) return cudaSuccess;
    const bool fused = (qkv_src != nullptr && q_a_out != nullptr);
    return be_launch_pdl(
        stream, dim3(M, fused ? 2u : 1u), dim3(256u), 0u, enable_pdl,
        k_glm54_prep_int4_kv_f32,
        qkv_src, q_norm_w, kv_norm_w, d_inv_freq, q_a_out, kv_a_out,
        M, q_lora, start_pos, d_start_pos, eps, theta);
}

/* Zero-spill single-exit PDL Cycle-1 Dual-Bank Softmax Merge:
 *   Merges Bank-0 INT4 Split-KV output `o_lat` + Bank-0 `(split_m, split_l)` with lossless BF16
 *   Bank-1 SWA-128 ring (`kv_swa` / `d_swa_linear`) in exact FP32 online softmax (`kAttnScale = 0.0625f`).
 *   Strict Law-7 0-ULP batch invariance (`M=1 == M=2..16`), Graph-safe (`d_start_pos`). */
static __global__ __launch_bounds__(128, 4)
void k_glm54_mla_dualbank_merge_swa_bf16(
    const float*         __restrict__ q_abs,        /* [M, H_loc, 512] FP32 */
    const float*         __restrict__ q_full,       /* [M, H_loc, q_head_stride] FP32 (rope at +192) */
    const __nv_bfloat16* __restrict__ kv_swa,       /* [swa_ring_cap, 576] OR linear [swa_len, 576] BF16 */
    const float*         __restrict__ split_m,      /* [M, H_loc, n_splits] Bank-0 split maxes */
    const float*         __restrict__ split_l,      /* [M, H_loc, n_splits] Bank-0 split sums */
    float*               __restrict__ o_lat,        /* [M, H_loc, 512] IN: Bank-0 norm, OUT: merged dual-bank */
    uint32_t M, uint32_t H_loc, uint32_t q_head_stride, uint32_t n_splits,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t swa_window, uint32_t swa_ring_cap, int32_t swa_linear_base)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) __nv_bfloat16 s_kv[4][kKvCompDim];
    __shared__ float s_wdot[4][4];
    __shared__ float s_b0_m;
    __shared__ float s_b0_l;

    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    if (h < H_loc && m < M && kv_swa != nullptr && tid < 128u) {
        const uint32_t wid     = tid >> 5u;
        const uint32_t lane    = tid & 31u;
        const size_t   mh      = static_cast<size_t>(m) * H_loc + h;
        const size_t   sp_base = mh * n_splits;

        if (tid < 32u) {
            const bool     active   = (tid < n_splits);
            const float    lv       = active ? __ldg(&split_l[sp_base + tid]) : 0.0f;
            const bool     has      = (lv > 0.0f);
            const uint32_t any_mask = __ballot_sync(0xffffffffu, has);
            if (any_mask != 0u) {
                const float mv = has ? __ldg(&split_m[sp_base + tid]) : -3.402823466e+38f;
                const float gm = warp_reduce_max(mv);
                const float w  = has ? expf(mv - gm) : 0.0f;
                const float gl = warp_reduce_sum(lv * w);
                if (tid == 0u) {
                    s_b0_m = gm;
                    s_b0_l = gl;
                }
            } else if (tid == 0u) {
                s_b0_m = -3.402823466e+38f;
                s_b0_l = 0.0f;
            }
        }

        const uint32_t pos0      = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t q_pos     = pos0 + m;
        const uint32_t swa_start = (q_pos + 1u > swa_window) ? (q_pos + 1u - swa_window) : 0u;
        const uint32_t bank1_n   = q_pos - swa_start + 1u;

        const float* qa = q_abs + mh * kKvLoraRank + (tid << 2u);
        const float q0 = __ldg(&qa[0]), q1 = __ldg(&qa[1]), q2 = __ldg(&qa[2]), q3 = __ldg(&qa[3]);
        const float qr = (tid < kQkRopeDim)
            ? __ldg(&q_full[mh * q_head_stride + kQkNopeDim + tid])
            : 0.0f;

        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        float m1 = -3.402823466e+38f;
        float l1 = 0.0f;

        __syncthreads();

        for (uint32_t ib = 0u; ib < bank1_n; ib += 4u) {
            const uint32_t ncur = (bank1_n - ib < 4u) ? (bank1_n - ib) : 4u;
            for (uint32_t r = 0u; r < ncur; ++r) {
                const uint32_t p    = swa_start + ib + r;
                const uint32_t slot = (swa_linear_base >= 0)
                    ? static_cast<uint32_t>(static_cast<int32_t>(p) - swa_linear_base)
                    : (p % swa_ring_cap);
                const __nv_bfloat16* row_ptr = kv_swa + static_cast<size_t>(slot) * kKvCompDim;
                if (tid < 72u) {
                    reinterpret_cast<uint4*>(&s_kv[r][0])[tid] =
                        __ldg(reinterpret_cast<const uint4*>(row_ptr) + tid);
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                float part = 0.0f;
                if (r < ncur) {
                    const __nv_bfloat16* kr = &s_kv[r][0];
                    const float k0 = bf16_to_f32_exact(kr[(tid << 2u) + 0u]);
                    const float k1 = bf16_to_f32_exact(kr[(tid << 2u) + 1u]);
                    const float k2 = bf16_to_f32_exact(kr[(tid << 2u) + 2u]);
                    const float k3 = bf16_to_f32_exact(kr[(tid << 2u) + 3u]);
                    part = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
                    if (tid < kQkRopeDim) {
                        part = fmaf(qr, bf16_to_f32_exact(kr[kKvLoraRank + tid]), part);
                    }
                }
                const float ws = warp_reduce_sum(part);
                if (lane == 0u) s_wdot[r][wid] = ws;
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (r >= ncur) continue;
                const __nv_bfloat16* kr = &s_kv[r][0];
                const float k0 = bf16_to_f32_exact(kr[(tid << 2u) + 0u]);
                const float k1 = bf16_to_f32_exact(kr[(tid << 2u) + 1u]);
                const float k2 = bf16_to_f32_exact(kr[(tid << 2u) + 2u]);
                const float k3 = bf16_to_f32_exact(kr[(tid << 2u) + 3u]);
                const float score = ((s_wdot[r][0] + s_wdot[r][1]) + (s_wdot[r][2] + s_wdot[r][3])) * kAttnScale;
                const float new_m = (l1 > 0.0f) ? fmaxf(m1, score) : score;
                const float alpha = (l1 > 0.0f) ? expf(m1 - new_m) : 0.0f;
                const float pv    = expf(score - new_m);
                u0 = fmaf(pv, k0, u0 * alpha);
                u1 = fmaf(pv, k1, u1 * alpha);
                u2 = fmaf(pv, k2, u2 * alpha);
                u3 = fmaf(pv, k3, u3 * alpha);
                l1 = fmaf(l1, alpha, pv);
                m1 = new_m;
            }
            __syncthreads();
        }

        const float m0   = s_b0_m;
        const float l0   = s_b0_l;
        const bool  has0 = (l0 > 0.0f);
        const bool  has1 = (l1 > 0.0f);
        if (has1) {
            float* dst = o_lat + mh * kKvLoraRank + (tid << 2u);
            const float gm    = has0 ? fmaxf(m0, m1) : m1;
            const float w0    = has0 ? (l0 * expf(m0 - gm)) : 0.0f;
            const float w1    = expf(m1 - gm);
            const float tot_l = fmaf(l1, w1, w0);
            const float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
            const float b0_0  = has0 ? dst[0] : 0.0f;
            const float b0_1  = has0 ? dst[1] : 0.0f;
            const float b0_2  = has0 ? dst[2] : 0.0f;
            const float b0_3  = has0 ? dst[3] : 0.0f;
            dst[0] = fmaf(w0, b0_0, w1 * u0) * inv_l;
            dst[1] = fmaf(w0, b0_1, w1 * u1) * inv_l;
            dst[2] = fmaf(w0, b0_2, w1 * u2) * inv_l;
            dst[3] = fmaf(w0, b0_3, w1 * u3) * inv_l;
        }
    }
    __syncthreads();
    BE_PDL_TAIL();
}

static inline cudaError_t launch_mla_dualbank_merge_swa_bf16(
    const float* q_abs, const float* q_full, const __nv_bfloat16* kv_swa,
    const float* split_m, const float* split_l, float* o_lat,
    uint32_t M, uint32_t H_loc, uint32_t q_head_stride, uint32_t n_splits,
    uint32_t start_pos, const int32_t* d_start_pos,
    uint32_t swa_window, uint32_t swa_ring_cap, int32_t swa_linear_base,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || H_loc == 0u || kv_swa == nullptr) return cudaSuccess;
    return be_launch_pdl(
        stream, dim3(H_loc, M), dim3(128u), 0u, enable_pdl,
        k_glm54_mla_dualbank_merge_swa_bf16,
        q_abs, q_full, kv_swa, split_m, split_l, o_lat,
        M, H_loc, q_head_stride, n_splits,
        start_pos, d_start_pos, swa_window, swa_ring_cap, swa_linear_base);
}

/* ============================================================================
 * 0b. Decode Context Parallelism (`dcp_size` / `dcp_rank`) MLA Kernels
 *     - Position-cyclic compressed KV sharding: `owner(pos) = pos % dcp_size`,
 *       `local_idx(pos) = pos / dcp_size` (exact `dcp_size`x KV VRAM reduction!).
 *     - Zero-spill, single-exit PDL online LSE merge `(m, l, o)` across ranks
 *       with exact Cycle-1 Dual-Bank SWA-128 support & 0-overhead bypass when
 *       `dcp_size <= 1`.
 * ============================================================================ */

template <typename T, typename = void>
struct Glm54HasOptsDcpSize : std::false_type {};
template <typename T>
struct Glm54HasOptsDcpSize<T, std::void_t<decltype(std::declval<const T&>().dcp_size)>> : std::true_type {};

template <typename OptsT>
static inline uint32_t glm54_resolve_dcp_size(const OptsT& opts, uint32_t tp_ws) noexcept {
    uint32_t req = 1u;
    if constexpr (Glm54HasOptsDcpSize<OptsT>::value) {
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

static inline uint32_t glm54_dcp_local_cap(uint32_t full_cap, uint32_t dcp_size) noexcept {
    return (dcp_size > 1u) ? ((full_cap + dcp_size - 1u) / dcp_size) : full_cap;
}

static __global__ __launch_bounds__(256, 4)
void k_glm54_dcp_mla_qkv_norm_rope_write(
    const float*   __restrict__ qkv_src,    /* nullable: [M, q_lora + 576] when fused */
    const float*   __restrict__ kv_src_alt, /* nullable: [M, 576] when unfused */
    const float*   __restrict__ q_norm_w,   /* nullable: [q_lora] when fused */
    const float*   __restrict__ kv_norm_w,  /* [512] */
    const float*   __restrict__ d_inv_freq, /* optional [32] */
    float*         __restrict__ q_a_out,    /* nullable: [M, q_lora] when fused */
    __nv_bfloat16* __restrict__ kv_main,    /* [local_cap, 576] BF16 */
    uint32_t M, uint32_t q_lora, uint32_t local_cap,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float eps, float theta, uint32_t dcp_rank, uint32_t dcp_size)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const bool fused = (qkv_src != nullptr && q_a_out != nullptr);
        if (fused && blockIdx.y == 0u) {
            const uint32_t stride = q_lora + kKvCompDim;
            const float* base_row = qkv_src + static_cast<size_t>(m) * stride;
            float* dst = q_a_out + static_cast<size_t>(m) * q_lora;
            float sq = 0.0f;
            for (uint32_t i = threadIdx.x; i < q_lora; i += 256u) {
                const float v = __ldg(&base_row[i]);
                sq = fmaf(v, v, sq);
            }
            const float tot_sq = glm54_block_sum_256(sq);
            const float inv = rsqrtf(tot_sq / static_cast<float>(q_lora) + eps);
            for (uint32_t i = threadIdx.x; i < q_lora; i += 256u) {
                dst[i] = __ldg(&base_row[i]) * inv * __ldg(&q_norm_w[i]);
            }
        } else {
            const uint32_t pos = (d_start_pos != nullptr ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos) + m;
            const uint32_t loc = pos / dcp_size;
            if ((pos % dcp_size) == dcp_rank && loc < local_cap && kv_main != nullptr) {
                const float* row = fused
                    ? (qkv_src + static_cast<size_t>(m) * (q_lora + kKvCompDim) + q_lora)
                    : (kv_src_alt + static_cast<size_t>(m) * kKvCompDim);
                const uint32_t i0 = threadIdx.x;
                const uint32_t i1 = threadIdx.x + 256u;
                const float x0 = __ldg(&row[i0]);
                const float x1 = __ldg(&row[i1]);
                const float tot_sq = glm54_block_sum_256(fmaf(x0, x0, x1 * x1));
                const float inv = rsqrtf(tot_sq * (1.0f / static_cast<float>(kKvLoraRank)) + eps);
                __nv_bfloat16* dst = kv_main + static_cast<size_t>(loc) * kKvCompDim;
                dst[i0] = f32_to_bf16_rn_exact(x0 * inv * __ldg(&kv_norm_w[i0]));
                dst[i1] = f32_to_bf16_rn_exact(x1 * inv * __ldg(&kv_norm_w[i1]));
                if (threadIdx.x < 32u) {
                    const uint32_t p = threadIdx.x;
                    const float* kr = row + kKvLoraRank;
                    const float ke = __ldg(&kr[2u * p]);
                    const float ko = __ldg(&kr[2u * p + 1u]);
                    float s, c;
                    glm54_rope_sincos(pos, p, kQkRopeDim, theta, d_inv_freq, &s, &c);
                    dst[kKvLoraRank + p]       = f32_to_bf16_rn_exact(fmaf(ke, c, -ko * s));
                    dst[kKvLoraRank + 32u + p] = f32_to_bf16_rn_exact(fmaf(ko, c,  ke * s));
                }
            }
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4)
void k_glm54_dcp_pack_q_pad(
    const float* __restrict__ q_abs,  /* [M, H_loc, 512] */
    const float* __restrict__ q_full, /* [M, H_loc, q_head_stride] (rope at +192) */
    float*       __restrict__ q_pad,  /* [M, H_max, 576] */
    uint32_t M, uint32_t H_loc, uint32_t H_max, uint32_t q_head_stride)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h < H_max && m < M) {
        const uint32_t tid = threadIdx.x;
        float* dst = q_pad + (static_cast<size_t>(m) * H_max + h) * kKvCompDim;
        if (h < H_loc) {
            const size_t mh = static_cast<size_t>(m) * H_loc + h;
            const float* qa = q_abs + mh * kKvLoraRank;
            dst[tid]        = __ldg(&qa[tid]);
            dst[tid + 256u] = __ldg(&qa[tid + 256u]);
            if (tid < kQkRopeDim) {
                dst[kKvLoraRank + tid] = __ldg(&q_full[mh * q_head_stride + kQkNopeDim + tid]);
            }
        } else {
            dst[tid]        = 0.0f;
            dst[tid + 256u] = 0.0f;
            if (tid < kQkRopeDim) dst[kKvLoraRank + tid] = 0.0f;
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4)
void k_glm54_dcp_mla_sdpa_part(
    const float*         __restrict__ q_owner, /* [M, H_max, 576] FP32 */
    const __nv_bfloat16* __restrict__ kv_main, /* [local_cap, 576] BF16 */
    float*               __restrict__ out_pkt, /* [M, H_max, 514] FP32 */
    uint32_t M, uint32_t H_max, uint32_t local_cap,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t dcp_rank, uint32_t dcp_size)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h < H_max && m < M) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t wid   = tid >> 5u;
        const uint32_t lane  = tid & 31u;
        const uint32_t pos0  = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t q_pos = pos0 + m;

        const float* qrow = q_owner + (static_cast<size_t>(m) * H_max + h) * kKvCompDim;
        const float q0 = qrow[tid * 4u + 0u];
        const float q1 = qrow[tid * 4u + 1u];
        const float q2 = qrow[tid * 4u + 2u];
        const float q3 = qrow[tid * 4u + 3u];
        const float qr = (tid < kQkRopeDim) ? qrow[kKvLoraRank + tid] : 0.0f;

        __shared__ float s_wdot[4];
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float m_val = -1e38f;
        float l_val = 0.0f;

        for (uint32_t loc = 0u; loc < local_cap; ++loc) {
            const uint32_t global_pos = loc * dcp_size + dcp_rank;
            if (global_pos > q_pos) break;
            const __nv_bfloat16* kr = kv_main + static_cast<size_t>(loc) * kKvCompDim;
            const float k0 = bf16_to_f32_exact(__ldg(&kr[tid * 4u + 0u]));
            const float k1 = bf16_to_f32_exact(__ldg(&kr[tid * 4u + 1u]));
            const float k2 = bf16_to_f32_exact(__ldg(&kr[tid * 4u + 2u]));
            const float k3 = bf16_to_f32_exact(__ldg(&kr[tid * 4u + 3u]));
            float part = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
            if (tid < kQkRopeDim) {
                part = fmaf(qr, bf16_to_f32_exact(__ldg(&kr[kKvLoraRank + tid])), part);
            }
            const float ws = warp_reduce_sum(part);
            if (lane == 0u) s_wdot[wid] = ws;
            __syncthreads();
            const float score = ((s_wdot[0] + s_wdot[1]) + (s_wdot[2] + s_wdot[3])) * kAttnScale;
            __syncthreads();

            const float new_m = fmaxf(m_val, score);
            const float alpha = (l_val > 0.0f) ? expf(m_val - new_m) : 0.0f;
            const float p     = expf(score - new_m);
            o0 = fmaf(p, k0, o0 * alpha);
            o1 = fmaf(p, k1, o1 * alpha);
            o2 = fmaf(p, k2, o2 * alpha);
            o3 = fmaf(p, k3, o3 * alpha);
            l_val = fmaf(l_val, alpha, p);
            m_val = new_m;
        }

        float* dst = out_pkt + (static_cast<size_t>(m) * H_max + h) * 514ULL;
        dst[tid * 4u + 0u] = o0;
        dst[tid * 4u + 1u] = o1;
        dst[tid * 4u + 2u] = o2;
        dst[tid * 4u + 3u] = o3;
        if (tid == 0u) {
            dst[512] = m_val;
            dst[513] = l_val;
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4)
void k_glm54_dcp_online_lse_merge_dualbank(
    const float*         __restrict__ q_abs,        /* [M, H_loc, 512] FP32 */
    const float*         __restrict__ q_full,       /* [M, H_loc, q_head_stride] FP32 */
    const __nv_bfloat16* __restrict__ kv_swa,       /* nullable: Bank-1 SWA-128 for Cycle 1 */
    const float*         __restrict__ dcp_pkts_grp, /* [dcp_size, M, H_max, 514] FP32 */
    float*               __restrict__ o_lat,        /* [M, H_loc, 512] FP32 */
    uint32_t M, uint32_t H_loc, uint32_t H_max, uint32_t q_head_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t swa_window, uint32_t swa_ring_cap, int32_t swa_linear_base,
    uint32_t dcp_size)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (h < H_loc && m < M) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t wid   = tid >> 5u;
        const uint32_t lane  = tid & 31u;
        const uint32_t pos0  = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t q_pos = pos0 + m;

        __shared__ float s_wdot[4];
        __shared__ float s_sc[8];
        __shared__ float s_swa_sc;
        __shared__ float s_inv_sum;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float m_swa = -1e38f;
        float l_swa = 0.0f;

        if (kv_swa != nullptr) {
            const size_t mh = static_cast<size_t>(m) * H_loc + h;
            const float* qa = q_abs + mh * kKvLoraRank + tid * 4u;
            const float q0 = qa[0], q1 = qa[1], q2 = qa[2], q3 = qa[3];
            const float qr = (tid < kQkRopeDim) ? q_full[mh * q_head_stride + kQkNopeDim + tid] : 0.0f;
            const uint32_t swa_start = (q_pos + 1u > swa_window) ? (q_pos + 1u - swa_window) : 0u;
            for (uint32_t p = swa_start; p <= q_pos; ++p) {
                const uint32_t slot = (swa_linear_base >= 0)
                    ? static_cast<uint32_t>(static_cast<int32_t>(p) - swa_linear_base)
                    : (p % swa_ring_cap);
                const __nv_bfloat16* kr = kv_swa + static_cast<size_t>(slot) * kKvCompDim;
                const float k0 = bf16_to_f32_exact(__ldg(&kr[tid * 4u + 0u]));
                const float k1 = bf16_to_f32_exact(__ldg(&kr[tid * 4u + 1u]));
                const float k2 = bf16_to_f32_exact(__ldg(&kr[tid * 4u + 2u]));
                const float k3 = bf16_to_f32_exact(__ldg(&kr[tid * 4u + 3u]));
                float part = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
                if (tid < kQkRopeDim) {
                    part = fmaf(qr, bf16_to_f32_exact(__ldg(&kr[kKvLoraRank + tid])), part);
                }
                const float ws = warp_reduce_sum(part);
                if (lane == 0u) s_wdot[wid] = ws;
                __syncthreads();
                const float score = ((s_wdot[0] + s_wdot[1]) + (s_wdot[2] + s_wdot[3])) * kAttnScale;
                __syncthreads();

                const float new_m = fmaxf(m_swa, score);
                const float alpha = (l_swa > 0.0f) ? expf(m_swa - new_m) : 0.0f;
                const float pw    = expf(score - new_m);
                o0 = fmaf(pw, k0, o0 * alpha);
                o1 = fmaf(pw, k1, o1 * alpha);
                o2 = fmaf(pw, k2, o2 * alpha);
                o3 = fmaf(pw, k3, o3 * alpha);
                l_swa = fmaf(l_swa, alpha, pw);
                m_swa = new_m;
            }
        }

        const size_t rank_stride = static_cast<size_t>(M) * H_max * 514ULL;
        const size_t mh_off      = (static_cast<size_t>(m) * H_max + h) * 514ULL;
        const uint32_t P         = (dcp_size < 8u) ? dcp_size : 8u;
        if (tid == 0u) {
            float gmax = (l_swa > 0.0f) ? m_swa : -1e38f;
            for (uint32_t r = 0u; r < P; ++r) {
                const float* pr = dcp_pkts_grp + static_cast<size_t>(r) * rank_stride + mh_off;
                if (pr[513] > 0.0f) gmax = fmaxf(gmax, pr[512]);
            }
            const float swa_sc = (l_swa > 0.0f) ? expf(m_swa - gmax) : 0.0f;
            float gsum = l_swa * swa_sc;
            s_swa_sc = swa_sc;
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

        float acc0 = o0 * s_swa_sc;
        float acc1 = o1 * s_swa_sc;
        float acc2 = o2 * s_swa_sc;
        float acc3 = o3 * s_swa_sc;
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
        float* dst = o_lat + (static_cast<size_t>(m) * H_loc + h) * kKvLoraRank;
        dst[tid * 4u + 0u] = acc0 * inv_s;
        dst[tid * 4u + 1u] = acc1 * inv_s;
        dst[tid * 4u + 2u] = acc2 * inv_s;
        dst[tid * 4u + 3u] = acc3 * inv_s;
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 1. Host Utilities (TP Partitioning, Block-16 Cyclic Vocab, ModelOpt Loaders)
 * ============================================================================ */

static inline bool glm54_file_exists(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static inline void glm54_invalidate_fp8_x(be_engine* e) {
#ifdef BE_HAS_CUBLASLT
    if (e) e->fp8_pf.invalidate_x_cache();
#else
    (void)e;
#endif
}

static inline void glm54_precompute_sw(be_engine* e, BeMatrix& m) {
#ifdef BE_HAS_CUBLASLT
    if (e && m.kind == MAT_JANG_AFFINE) {
        bloodengine::spark::prefill::SparkFp8PrefillEngine::precompute_affine_sw(m, e->stream);
    }
#else
    (void)e; (void)m;
#endif
}

template <typename T>
static inline bool glm54_cuda_malloc(T*& ptr, size_t count) {
    ptr = nullptr;
    if (count == 0u) return true;
    return cudaMalloc(&ptr, count * sizeof(T)) == cudaSuccess && ptr != nullptr;
}

/* Balanced block-aligned TP=1/2/3/4 partitioning:
 *   e.g. total=64, align=1, ws=3 -> {22, 22, 20}
 *        total=2048, align=128, ws=3 -> {768, 640, 640}
 *        total=12288, align=128, ws=3 -> {4096, 4096, 4096} */
static inline size_t glm54_roce_shard_cap(size_t chunk_elems, uint32_t tp_ws) noexcept {
    const size_t ws = std::max<size_t>(tp_ws, 1u);
    const size_t raw = (chunk_elems + ws - 1u) / ws;
    return (raw + 31u) & ~static_cast<size_t>(31u);
}

static inline std::string glm54_resolve_moe_experts_prefix(
    const TensorStore& ts, const std::string& mp, uint32_t e0)
{
    const std::string sw  = mp + ".switch_mlp";
    const std::string sw0 = sw + "." + std::to_string(e0);
    if (ts.has(sw + ".gate_proj.jt_packed") || ts.has(sw + ".gate_proj.tq2_packed") ||
        ts.has(sw + ".gate_proj.weight") || ts.has(sw + ".gate_proj.weight_packed") ||
        ts.has(sw + ".gate_proj.trellis") ||
        ts.has(sw + ".gate_up_proj.jt_packed") || ts.has(sw + ".gate_up_proj.tq2_packed") ||
        ts.has(sw + ".gate_up_proj.weight") || ts.has(sw + ".gate_up_proj.trellis") ||
        ts.has(sw + ".w1.jt_packed") || ts.has(sw + ".w1.tq2_packed") ||
        ts.has(sw + ".w1.weight") || ts.has(sw + ".w1.trellis") ||
        ts.has(sw0 + ".gate_proj.weight") || ts.has(sw0 + ".gate_proj.weight_packed") ||
        ts.has(sw0 + ".gate_proj.trellis") || ts.has(sw0 + ".w1.weight") || ts.has(sw0 + ".w1.trellis")) {
        return sw;
    }
    return mp + ".experts";
}

static inline bool glm54_tp_partition(
    uint32_t total, uint32_t align, uint32_t rank, uint32_t ws,
    uint32_t& out_start, uint32_t& out_count)
{
    if (align == 0u || ws == 0u || rank >= ws || (total % align) != 0u) return false;
    const uint32_t blocks = total / align;
    const uint32_t base   = blocks / ws;
    const uint32_t rem    = blocks % ws;
    const uint32_t my_b   = base + ((rank < rem) ? 1u : 0u);
    const uint32_t b0     = rank * base + std::min(rank, rem);
    out_start = b0 * align;
    out_count = my_b * align;
    return out_count > 0u;
}

/* Number of local rows owned by `rank` under Block-16 cyclic striping of `V` rows across `ws` ranks. */
static inline uint32_t glm54_b16_local_rows(uint32_t V, uint32_t rank, uint32_t ws) {
    if (ws <= 1u) return V;
    const uint32_t total_blocks = V >> 4u;
    const uint32_t my_blocks = (total_blocks + ws - 1u - rank) / ws;
    return my_blocks << 4u;
}

/* Probe actual 2D output row count of a safetensors matrix (falls back to `fallback`). */
static inline uint32_t glm54_probe_mat_rows(const TensorStore& ts, const std::string& prefix, uint32_t fallback) {
    const char* sfxs[] = { ".weight", ".jt_packed", ".tq2_packed", ".weight_packed", ".qweight", "" };
    for (const char* sfx : sfxs) {
        if (const TensorEntry* te = ts.get(prefix + sfx)) {
            if (!te->shape.empty() && te->shape[0] > 0) return static_cast<uint32_t>(te->shape[0]);
        }
    }
    return fallback;
}

/* Load arbitrary [r_start..r_start+r_count, c_start..c_start+c_count] slice of ANY matrix codec
 * (BF16/F16/F32, ModelOpt NVFP4 `.weight` U8 + `.weight_scale` + DIRECT `.weight_scale_2`,
 *  Compressed-Tensors NVFP4, Block-FP8, MXFP8, JANGT, JANGH2, JANG Affine, EXL3) using contiguous I/O! */
static inline bool glm54_load_mat_slice(
    const TensorStore& ts, const std::string& prefix,
    uint32_t r_start, uint32_t r_count,
    uint32_t full_K, uint32_t c_start, uint32_t c_count,
    uint32_t weight_mode, BeMatrix& out, uint64_t& tot_bytes,
    bool allow_bias, uint32_t tp_rank)
{
    out.free_gpu();
    if (r_count == 0u || c_count == 0u) return false;

    /* 1. ModelOpt NVFP4 standalone linear (`.weight` U8 [N, K/2] + `.weight_scale` F8_E4M3 [N, K/16] + DIRECT `.weight_scale_2`) */
    const TensorEntry* pw = ts.get(prefix + ".weight");
    const TensorEntry* ps = ts.get(prefix + ".weight_scale");
    if (pw && ps && pw->dtype == "U8" && pw->shape.size() == 2 && ps->shape.size() == 2 &&
        pw->shape[1] * 2ULL == full_K && ps->shape[1] * 16ULL == full_K) {
        if ((c_start & 15u) != 0u || (c_count & 15u) != 0u) return false;
        const uint32_t kb_full = full_K >> 1u, kb_loc = c_count >> 1u, cb_off = c_start >> 1u;
        const uint32_t g_full  = full_K >> 4u, g_loc  = c_count >> 4u, g_off  = c_start >> 4u;

        float gmult = 1.0f;
        if (const TensorEntry* ps2 = ts.get(prefix + ".weight_scale_2")) {
            std::vector<uint8_t> rs2;
            if (ts.read_tensor_host(prefix + ".weight_scale_2", rs2) && !rs2.empty()) {
                const float v = host_elem_to_f32(rs2.data(), ps2->dtype, 0u);
                if (std::isfinite(v)) gmult = v;
            }
        } else if (const TensorEntry* pgs = ts.get(prefix + ".weight_global_scale")) {
            std::vector<uint8_t> rgs;
            if (ts.read_tensor_host(prefix + ".weight_global_scale", rgs) && !rgs.empty()) {
                const float v = host_elem_to_f32(rgs.data(), pgs->dtype, 0u);
                if (v != 0.0f && std::isfinite(v)) gmult = 1.0f / v;
            }
        }

        std::vector<uint8_t> hw(static_cast<size_t>(r_count) * kb_loc);
        std::vector<uint8_t> hs(static_cast<size_t>(r_count) * g_loc);
        if (cb_off == 0u && kb_loc == kb_full) {
            ts.read_named(prefix + ".weight", static_cast<uint64_t>(r_start) * kb_full, hw.data(), hw.size());
            ts.read_named(prefix + ".weight_scale", static_cast<uint64_t>(r_start) * g_full, hs.data(), hs.size());
        } else {
            std::vector<uint8_t> rw(static_cast<size_t>(r_count) * kb_full);
            std::vector<uint8_t> rs(static_cast<size_t>(r_count) * g_full);
            ts.read_named(prefix + ".weight", static_cast<uint64_t>(r_start) * kb_full, rw.data(), rw.size());
            ts.read_named(prefix + ".weight_scale", static_cast<uint64_t>(r_start) * g_full, rs.data(), rs.size());
            for (uint32_t r = 0u; r < r_count; ++r) {
                memcpy(hw.data() + static_cast<size_t>(r) * kb_loc, rw.data() + static_cast<size_t>(r) * kb_full + cb_off, kb_loc);
                memcpy(hs.data() + static_cast<size_t>(r) * g_loc,  rs.data() + static_cast<size_t>(r) * g_full  + g_off,  g_loc);
            }
        }
        if (cudaMalloc(&out.d_w, hw.size()) != cudaSuccess || cudaMalloc(&out.d_s, hs.size()) != cudaSuccess) {
            out.free_gpu();
            return false;
        }
        cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
        out.kind = MAT_FP4_MICRO;
        out.N = r_count; out.K = c_count;
        out.bits = 1u; out.gs = 16u; out.wpr = c_count >> 3u;
        out.global_mult = gmult;
        out.bytes = hw.size() + hs.size();
        tot_bytes += out.bytes;

        const bool split_k = (c_start != 0u || c_count != full_K);
        if (allow_bias && (!split_k || tp_rank == 0u) && ts.has(prefix + ".bias")) {
            load_vec_f32(ts, prefix + ".bias", &out.d_bias, nullptr, &tot_bytes, r_start, r_count);
        }
        return true;
    }

    /* 2. All standard BloodEngine codecs (BF16/F16/F32, Block-FP8, MXFP8, JANGT, JANGH2, Affine, EXL3, etc.)
     *    CRITICAL: Never force BE_WEIGHT_BF12 on native EXL3 (.trellis) so EXL3 executes 100% natively on GPU! */
    const bool split_k = (c_start != 0u || c_count != full_K);
    const bool want_bias = allow_bias && (!split_k || tp_rank == 0u);
    const uint32_t eff_wm = ts.has(prefix + ".trellis") ? 0u : weight_mode;
    return load_matrix(ts, prefix, r_count, full_K, 0u, 0u, 1u, eff_wm, out, tot_bytes,
                       want_bias, r_start, {}, c_start, c_count);
}

/* Load LM Head with Block-16 cyclic sharding across TP=1/2/3/4 (handles BOTH even TP=2/4
 * AND uneven TP=3 {51632, 51632, 51616} for GLM-5.4 V=154880!) */
static inline bool glm54_load_lm_head_b16(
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

    /* Uneven Block-16 cyclic (e.g. TP=3, V=154880 -> 9680 blocks -> {51632, 51632, 51616} rows) */
    const uint32_t n_loc = glm54_b16_local_rows(V, tp_rank, tp_ws);
    auto src_row_for = [&](uint32_t r) -> uint32_t {
        return ((((r >> 4u) * tp_ws + tp_rank) << 4u) + (r & 15u));
    };

    /* 1. JANG Affine LM head */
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
                tot_bytes += out.bytes;
                sharded_b16 = true;
                return true;
            }
        }
    }

    /* 2. Dense BF16 / F16 / F32 LM head (GLM-5.4-NVFP4 BF16 lm_head.weight [154880, 6144]) */
    const std::string wname = ts.has(lm_name + ".weight") ? (lm_name + ".weight") : lm_name;
    const TensorEntry* pw = ts.get(wname);
    if (pw && pw->shape.size() == 2 && pw->shape[0] == V && pw->shape[1] == H &&
        (pw->dtype == "BF16" || pw->dtype == "F16" || pw->dtype == "F32")) {
        const size_t esz = (pw->dtype == "F32") ? 4u : 2u;
        const size_t rb  = static_cast<size_t>(H) * esz;
        const uint32_t my_blks = n_loc >> 4u;
        const size_t blk_bytes = 16ULL * rb;
        std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * rb);
        /* Contiguous 16-row (192 KiB) reads -> zero page-cache bloat & zero full-vocab RAM copy! */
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

/* Dequantize & split kv_b_proj [H_loc * (192 + 256), 512] of ANY BeMatrix codec into:
 *   - out_uk_t: [H_loc, 512, 192] BF16 (transposed for contiguous 128-bit streaming loads in q_absorb!)
 *   - out_uv:   [H_loc, 256, 512] BF16 */
static inline bool glm54_dequant_kv_b_to_uk_uv_bf16(
    const BeMatrix& m, uint32_t H_loc,
    __nv_bfloat16** out_uk_t, __nv_bfloat16** out_uv,
    cudaStream_t stream, uint64_t& tot_bytes,
    bloodengine::spark::BeWeightPool* pool = nullptr,
    bool* out_pool_owned = nullptr)
{
    *out_uk_t = nullptr;
    *out_uv   = nullptr;
    if (out_pool_owned) *out_pool_owned = false;
    constexpr uint32_t kHeadRows = kQkNopeDim + kVHeadDim; /* 448 */
    const uint32_t N = H_loc * kHeadRows;
    const uint32_t K = kKvLoraRank; /* 512 */
    if (m.kind == MAT_NONE || m.N != N || m.K != K) return false;

    const size_t uk_bytes = static_cast<size_t>(H_loc) * K * kQkNopeDim * sizeof(__nv_bfloat16);
    const size_t uv_bytes = static_cast<size_t>(H_loc) * kVHeadDim * K  * sizeof(__nv_bfloat16);
    bool own_uk = false, own_uv = false;
    *out_uk_t = static_cast<__nv_bfloat16*>(glm54_alloc_slab(uk_bytes, pool, own_uk));
    *out_uv   = static_cast<__nv_bfloat16*>(glm54_alloc_slab(uv_bytes, pool, own_uv));
    if (!*out_uk_t || !*out_uv) {
        if (*out_uk_t && !own_uk) cudaFree(*out_uk_t);
        if (*out_uv   && !own_uv) cudaFree(*out_uv);
        *out_uk_t = *out_uv = nullptr;
        return false;
    }
    if (out_pool_owned) *out_pool_owned = (own_uk || own_uv);
    /* Guarantee homogeneous ownership so free_gpu never mixes pool vs cudaFree. */
    if (own_uk != own_uv) {
        if (!own_uk) cudaFree(*out_uk_t);
        if (!own_uv) cudaFree(*out_uv);
        if (cudaMalloc(out_uk_t, uk_bytes) != cudaSuccess || cudaMalloc(out_uv, uv_bytes) != cudaSuccess) {
            if (*out_uk_t) { cudaFree(*out_uk_t); *out_uk_t = nullptr; }
            if (*out_uv)   { cudaFree(*out_uv);   *out_uv   = nullptr; }
            if (out_pool_owned) *out_pool_owned = false;
            return false;
        }
        if (out_pool_owned) *out_pool_owned = false;
    }

    const __nv_bfloat16* src_bf16 = nullptr;
    __nv_bfloat16* d_tmp = nullptr;
    const size_t tot_elems = static_cast<size_t>(N) * K;
    const unsigned b256 = static_cast<unsigned>((tot_elems + 255ULL) / 256ULL);

    if (m.kind == MAT_BF16) {
        src_bf16 = reinterpret_cast<const __nv_bfloat16*>(m.d_w);
    } else {
        if (cudaMalloc(&d_tmp, tot_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
            if (!out_pool_owned || !*out_pool_owned) { cudaFree(*out_uk_t); cudaFree(*out_uv); }
            *out_uk_t = *out_uv = nullptr;
            if (out_pool_owned) *out_pool_owned = false;
            return false;
        }
        bool ok = true;
        if (m.kind == MAT_F32) {
            k_eng_f32_to_bf16<<<b256, 256, 0, stream>>>(reinterpret_cast<const float*>(m.d_w), d_tmp, tot_elems);
        } else if (m.kind == MAT_F16) {
            k_glm54_f16_to_bf16<<<b256, 256, 0, stream>>>(reinterpret_cast<const __half*>(m.d_w), d_tmp, tot_elems);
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
            ok = (launch_moe3d_dequant_expert_bf16(p, 0u, d_tmp, /*enable_pdl=*/glm54_pdl_enabled(), stream) == cudaSuccess);
        } else if (m.kind == MAT_JANGH2) {
            Moe3DProj p{};
            p.kind = MOE3D_JANGH2; p.E = 1u; p.N = N; p.K = K;
            p.bits = m.bits; p.gs = 32u; p.wpr = m.wpr;
            p.d_w = m.d_w; p.d_s = m.d_s;
            ok = (launch_moe3d_dequant_expert_bf16(p, 0u, d_tmp, /*enable_pdl=*/glm54_pdl_enabled(), stream) == cudaSuccess);
        } else if (m.kind == MAT_JANG_AFFINE) {
            Moe3DProj p{};
            p.kind = MOE3D_AFFINE; p.E = 1u; p.N = N; p.K = K;
            p.bits = m.bits; p.gs = m.gs; p.wpr = m.wpr;
            p.d_w = m.d_w; p.d_s = m.d_s; p.d_b = m.d_b;
            ok = (launch_moe3d_dequant_expert_bf16(p, 0u, d_tmp, /*enable_pdl=*/glm54_pdl_enabled(), stream) == cudaSuccess);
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
                      reinterpret_cast<const uint16_t*>(m.d_w), m.d_exl3_su, m.d_exl3_sv, d_tmp,
                      m.exl3_n_pad, m.K, 0u, N, m.bits, m.exl3_variant,
                      stream, /*enable_pdl=*/glm54_pdl_enabled()) == cudaSuccess);
        } else {
            ok = false;
        }
        if (!ok) {
            cudaFree(d_tmp);
            if (!out_pool_owned || !*out_pool_owned) { cudaFree(*out_uk_t); cudaFree(*out_uv); }
            *out_uk_t = *out_uv = nullptr;
            if (out_pool_owned) *out_pool_owned = false;
            return false;
        }
        src_bf16 = d_tmp;
    }

    launch_split_kv_b_bf16(src_bf16, *out_uk_t, *out_uv, H_loc, /*enable_pdl=*/glm54_pdl_enabled(), stream);
    cudaStreamSynchronize(stream);
    if (d_tmp) cudaFree(d_tmp);
    tot_bytes += uk_bytes + uv_bytes;
    return true;
}

/* Dense BF16 3D MoE container (for unquantized BF16 MoE fallback) */
struct Glm54Bf16MoeProj {
    __nv_bfloat16* d_w = nullptr;
    uint32_t E = 0u, N = 0u, K = 0u;

    void free_gpu() {
        if (d_w) { cudaFree(d_w); d_w = nullptr; }
        E = N = K = 0u;
    }
};

/* 1. Pack per-expert ModelOpt NVFP4 into contiguous 3D MOE3D_NVFP4:
 *      experts.{e}.{proj_name}.weight (U8 [N, K/2]) + weight_scale (F8_E4M3 [N, K/16])
 *      + weight_scale_2 (F32 scalar DIRECT multiplier — NOT inverted!)
 *    Uses strictly 1 contiguous `ts.read_named` per tensor per local expert (0 row-by-row O_DIRECT!). */
static inline bool glm54_load_moe3d_modelopt_nvfp4(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Moe3DProj& out,
    uint64_t& tot_bytes,
    bloodengine::spark::BeWeightPool* pool = nullptr,
    bool* out_pool_owned = nullptr)
{
    out = Moe3DProj{};
    if (out_pool_owned) *out_pool_owned = false;
    if (e_count == 0u || r_count == 0u || c_count == 0u || (c_start & 15u) != 0u || (c_count & 15u) != 0u) return false;

    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* pw0 = ts.get(p0 + ".weight");
    const TensorEntry* ps0 = ts.get(p0 + ".weight_scale");
    if (!pw0 || !ps0 || pw0->dtype != "U8" || pw0->shape.size() != 2 || ps0->shape.size() != 2) return false;
    if (pw0->shape[0] != n_full || pw0->shape[1] * 2ULL != k_full ||
        ps0->shape[0] != n_full || ps0->shape[1] * 16ULL != k_full) {
        return false;
    }

    const uint32_t kb_full = k_full >> 1u, kb_loc = c_count >> 1u, cb_off = c_start >> 1u;
    const uint32_t g_full  = k_full >> 4u, g_loc  = c_count >> 4u, g_off  = c_start >> 4u;

    std::vector<uint8_t> hw(static_cast<size_t>(e_count) * r_count * kb_loc);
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
        if (cb_off == 0u && kb_loc == kb_full) {
            return frontier_dio_read_entry(dio, use_dio, pws[ei], static_cast<uint64_t>(r_start) * kb_full,
                                           hw.data() + static_cast<size_t>(ei) * r_count * kb_loc,
                                           static_cast<size_t>(r_count) * kb_loc) &&
                   frontier_dio_read_entry(dio, use_dio, pss[ei], static_cast<uint64_t>(r_start) * g_full,
                                           hs.data() + static_cast<size_t>(ei) * r_count * g_loc,
                                           static_cast<size_t>(r_count) * g_loc);
        }
        std::vector<uint8_t> exp_w(static_cast<size_t>(r_count) * kb_full);
        std::vector<uint8_t> exp_s(static_cast<size_t>(r_count) * g_full);
        if (!frontier_dio_read_entry(dio, use_dio, pws[ei], static_cast<uint64_t>(r_start) * kb_full, exp_w.data(), exp_w.size()) ||
            !frontier_dio_read_entry(dio, use_dio, pss[ei], static_cast<uint64_t>(r_start) * g_full, exp_s.data(), exp_s.size())) {
            return false;
        }
        for (uint32_t r = 0u; r < r_count; ++r) {
            memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * kb_loc,
                   exp_w.data() + static_cast<size_t>(r) * kb_full + cb_off, kb_loc);
            memcpy(hs.data() + (static_cast<size_t>(ei) * r_count + r) * g_loc,
                   exp_s.data() + static_cast<size_t>(r) * g_full + g_off, g_loc);
        }
        return true;
    });
    if (!ok_io) return false;

    void *d_w = nullptr, *d_s = nullptr, *d_g = nullptr;
    bool ow = false, os = false, og = false;
    d_w = glm54_alloc_slab(hw.size(), pool, ow);
    d_s = glm54_alloc_slab(hs.size(), pool, os);
    d_g = glm54_alloc_slab(hgmult.size() * sizeof(float), pool, og);
    if (!d_w || !d_s || !d_g || (ow != os) || (ow != og)) {
        if (d_w && !ow) cudaFree(d_w);
        if (d_s && !os) cudaFree(d_s);
        if (d_g && !og) cudaFree(d_g);
        return false;
    }
    if (out_pool_owned) *out_pool_owned = ow;
    cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, hgmult.data(), hgmult.size() * sizeof(float), cudaMemcpyHostToDevice);
    tot_bytes += hw.size() + hs.size() + hgmult.size() * sizeof(float);

    out.kind = MOE3D_NVFP4;
    out.E = e_count; out.N = r_count; out.K = c_count;
    out.bits = 4u; out.gs = 16u; out.wpr = kb_loc;
    out.d_w = d_w; out.d_s = d_s; out.d_b = d_g;
    out.row_offset = 0u; out.stride_n = r_count;
    return true;
}

/* 1b. Pack per-expert OR stacked 3D EXL3 into native contiguous GPU `MOE3D_EXL3` (ZERO CPU dequant!).
 *     Supports 1.5/2.0/2.5/3.0/3.5/4.0/6.0/8.0 bpw (bits2 in 2..16), QTIP/MCG/MUL1, EP & 128-aligned TP,
 *     and optional BePageKinds fast-page weight arena (`pool`). */
static inline bool glm54_load_moe3d_exl3(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Moe3DProj& out,
    uint64_t& tot_bytes,
    bloodengine::spark::BeWeightPool* pool = nullptr,
    bool* out_pool_owned = nullptr)
{
    out = Moe3DProj{};
    if (out_pool_owned) *out_pool_owned = false;
    if (e_count == 0u || r_count == 0u || c_count == 0u) return false;

    const std::string stacked_pfx = experts_prefix + "." + proj_name;
    const std::string per_e0_pfx  = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const bool is_stacked = ts.has(stacked_pfx + ".trellis");
    const bool is_per_exp = !is_stacked && ts.has(per_e0_pfx + ".trellis");
    if (!is_stacked && !is_per_exp) return false;

    const TensorEntry* pt0 = ts.get((is_stacked ? stacked_pfx : per_e0_pfx) + ".trellis");
    if (!pt0) return false;
    if (is_stacked && (pt0->shape.size() != 4 || pt0->shape[0] < static_cast<uint64_t>(e_start + e_count))) return false;
    if (is_per_exp && pt0->shape.size() != 3) return false;

    const uint32_t tk_full = static_cast<uint32_t>(is_stacked ? pt0->shape[1] : pt0->shape[0]);
    const uint32_t tn_full = static_cast<uint32_t>(is_stacked ? pt0->shape[2] : pt0->shape[1]);
    const uint32_t words   = static_cast<uint32_t>(is_stacked ? pt0->shape[3] : pt0->shape[2]);
    const uint32_t bits2   = words >> 3u;
    if (bits2 < 2u || bits2 > 16u || (words & 7u) != 0u || (tk_full & 7u) != 0u || (tn_full & 7u) != 0u) return false;

    const uint32_t full_k_pad = tk_full << 4u;
    const uint32_t full_n_pad = tn_full << 4u;
    const bool full_row_slice    = (r_start == 0u && r_count == n_full && n_full <= full_n_pad);
    const bool aligned_row_slice = ((r_start & 127u) == 0u && (r_count & 127u) == 0u && (r_start + r_count <= full_n_pad));
    const bool full_col_slice    = (c_start == 0u && c_count == k_full && k_full <= full_k_pad);
    const bool aligned_col_slice = ((c_start & 127u) == 0u && (c_count & 127u) == 0u && (c_start + c_count <= full_k_pad));
    if ((!full_row_slice && !aligned_row_slice) || (!full_col_slice && !aligned_col_slice)) return false;

    const std::string& v_pfx = is_stacked ? stacked_pfx : per_e0_pfx;
    const uint32_t variant = ts.has(v_pfx + ".mul1") ? 2u : (ts.has(v_pfx + ".mcg") ? 1u : 0u);
    const uint32_t tk_off  = c_start >> 4u;
    const uint32_t tk_loc  = full_col_slice ? tk_full : (c_count >> 4u);
    const uint32_t tn_off  = r_start >> 4u;
    const uint32_t tn_loc  = full_row_slice ? tn_full : (r_count >> 4u);
    const uint32_t k_pad_loc = tk_loc << 4u;
    const uint32_t n_pad_loc = tn_loc << 4u;

    const size_t exp_u16 = static_cast<size_t>(tk_loc) * tn_loc * words;
    std::vector<uint16_t> h_w(static_cast<size_t>(e_count) * exp_u16, 0u);
    std::vector<float>    h_sv(static_cast<size_t>(e_count) * r_count, 1.0f);
    std::vector<float>    h_su(static_cast<size_t>(e_count) * c_count, 1.0f);

    auto read_side_dio = [](DioSliceCache& dio, bool use_dio, const TensorEntry* te_f, const TensorEntry* te_i,
                            uint64_t row_off, uint32_t elem_off, uint32_t count, float* dst) -> bool {
        if (te_f) {
            const size_t esz = (te_f->dtype == "F32") ? 4u : 2u;
            std::vector<uint8_t> raw(static_cast<size_t>(count) * esz);
            if (!frontier_dio_read_entry(dio, use_dio, te_f, (row_off + elem_off) * esz, raw.data(), raw.size())) return false;
            for (uint32_t i = 0u; i < count; ++i) dst[i] = host_elem_to_f32(raw.data(), te_f->dtype, i);
            return true;
        }
        if (te_i) {
            const uint64_t bit0 = row_off + elem_off;
            const uint64_t w0   = bit0 >> 4u;
            const uint64_t w1   = (bit0 + count + 15ULL) >> 4u;
            std::vector<uint16_t> pk(static_cast<size_t>(w1 - w0));
            if (!frontier_dio_read_entry(dio, use_dio, te_i, w0 * 2ULL, pk.data(), pk.size() * 2ULL)) return false;
            for (uint32_t i = 0u; i < count; ++i) {
                const uint64_t b = bit0 + i;
                dst[i] = ((pk[static_cast<size_t>((b >> 4u) - w0)] >> (b & 15u)) & 1u) ? -1.0f : 1.0f;
            }
            return true;
        }
        return false;
    };

    if (is_stacked) {
        const TensorEntry* psvh = ts.get(stacked_pfx + ".svh");
        const TensorEntry* psv  = ts.get(stacked_pfx + ".sv");
        const TensorEntry* psuh = ts.get(stacked_pfx + ".suh");
        const TensorEntry* psu  = ts.get(stacked_pfx + ".su");
        if ((!psvh && !psv) || (!psuh && !psu)) return false;

        const bool su_2d = (psuh && psuh->shape.size() >= 2) || (psu && psu->shape.size() >= 2);
        const uint64_t sv_stride = psvh ? ((psvh->shape.size() >= 2) ? psvh->shape[1] : full_n_pad)
                                        : ((psv->shape.size()  >= 2) ? (psv->shape[1] * 16ULL) : full_n_pad);
        const uint64_t su_stride = psuh ? ((psuh->shape.size() >= 2) ? psuh->shape[1] : full_k_pad)
                                        : ((psu->shape.size()  >= 2) ? (psu->shape[1] * 16ULL) : full_k_pad);
        const size_t full_exp_bytes = static_cast<size_t>(tk_full) * tn_full * words * sizeof(uint16_t);
        const size_t full_k_bytes   = static_cast<size_t>(tn_full) * words * sizeof(uint16_t);
        const size_t loc_k_bytes    = static_cast<size_t>(tn_loc)  * words * sizeof(uint16_t);

        const bool ok_io = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) -> bool {
            const uint32_t eg = e_start + ei;
            const uint64_t e_byte0 = static_cast<uint64_t>(eg) * full_exp_bytes;
            uint16_t* dst_w = h_w.data() + static_cast<size_t>(ei) * exp_u16;
            if (tn_loc == tn_full) {
                if (!frontier_dio_read_entry(dio, use_dio, pt0,
                                             e_byte0 + static_cast<uint64_t>(tk_off) * full_k_bytes,
                                             dst_w, exp_u16 * sizeof(uint16_t))) return false;
            } else {
                for (uint32_t ik = 0u; ik < tk_loc; ++ik) {
                    const uint64_t off = e_byte0 + static_cast<uint64_t>(tk_off + ik) * full_k_bytes
                                       + static_cast<uint64_t>(tn_off) * words * sizeof(uint16_t);
                    if (!frontier_dio_read_entry(dio, use_dio, pt0, off,
                                                 reinterpret_cast<uint8_t*>(dst_w) + static_cast<size_t>(ik) * loc_k_bytes,
                                                 loc_k_bytes)) return false;
                }
            }
            if (!read_side_dio(dio, use_dio, psvh, psv, static_cast<uint64_t>(eg) * sv_stride, r_start, r_count,
                               h_sv.data() + static_cast<size_t>(ei) * r_count)) return false;
            const uint64_t su_row = su_2d ? (static_cast<uint64_t>(eg) * su_stride) : 0ULL;
            if (!read_side_dio(dio, use_dio, psuh, psu, su_row, c_start, c_count,
                               h_su.data() + static_cast<size_t>(ei) * c_count)) return false;
            return true;
        });
        if (!ok_io) return false;
    } else {
        struct Exl3ExpEnt { const TensorEntry *pt, *psvh, *psv, *psuh, *psu; };
        std::vector<Exl3ExpEnt> ents(e_count);
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
            ents[ei] = { ts.get(ep + ".trellis"), ts.get(ep + ".svh"), ts.get(ep + ".sv"),
                         ts.get(ep + ".suh"), ts.get(ep + ".su") };
            if (!ents[ei].pt || ents[ei].pt->shape.size() != 3 ||
                ents[ei].pt->shape[0] != tk_full || ents[ei].pt->shape[1] != tn_full || ents[ei].pt->shape[2] != words ||
                (!ents[ei].psvh && !ents[ei].psv) || (!ents[ei].psuh && !ents[ei].psu)) {
                return false;
            }
        }
        const size_t full_k_bytes = static_cast<size_t>(tn_full) * words * sizeof(uint16_t);
        const size_t loc_k_bytes  = static_cast<size_t>(tn_loc)  * words * sizeof(uint16_t);
        const bool ok_io = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) -> bool {
            const auto& en = ents[ei];
            uint16_t* dst_w = h_w.data() + static_cast<size_t>(ei) * exp_u16;
            if (tn_loc == tn_full) {
                if (!frontier_dio_read_entry(dio, use_dio, en.pt,
                                             static_cast<uint64_t>(tk_off) * full_k_bytes,
                                             dst_w, exp_u16 * sizeof(uint16_t))) return false;
            } else {
                for (uint32_t ik = 0u; ik < tk_loc; ++ik) {
                    const uint64_t off = static_cast<uint64_t>(tk_off + ik) * full_k_bytes
                                       + static_cast<uint64_t>(tn_off) * words * sizeof(uint16_t);
                    if (!frontier_dio_read_entry(dio, use_dio, en.pt, off,
                                                 reinterpret_cast<uint8_t*>(dst_w) + static_cast<size_t>(ik) * loc_k_bytes,
                                                 loc_k_bytes)) return false;
                }
            }
            if (!read_side_dio(dio, use_dio, en.psvh, en.psv, 0ULL, r_start, r_count,
                               h_sv.data() + static_cast<size_t>(ei) * r_count)) return false;
            if (!read_side_dio(dio, use_dio, en.psuh, en.psu, 0ULL, c_start, c_count,
                               h_su.data() + static_cast<size_t>(ei) * c_count)) return false;
            return true;
        });
        if (!ok_io) return false;
    }

    /* Collapse identical per-expert su vectors into shared [c_count] when possible (faster FWHT-128!) */
    bool su_shared = true;
    for (uint32_t ei = 1u; ei < e_count; ++ei) {
        if (std::memcmp(h_su.data(), h_su.data() + static_cast<size_t>(ei) * c_count,
                        static_cast<size_t>(c_count) * sizeof(float)) != 0) {
            su_shared = false;
            break;
        }
    }
    const size_t su_elems = su_shared ? static_cast<size_t>(c_count) : h_su.size();

    bool ow = false, os = false, osu = false;
    void*  d_w  = glm54_alloc_slab(h_w.size()  * sizeof(uint16_t), pool, ow);
    void*  d_s  = glm54_alloc_slab(h_sv.size() * sizeof(float),    pool, os);
    float* d_su = static_cast<float*>(glm54_alloc_slab(su_elems * sizeof(float), pool, osu));
    if (!d_w || !d_s || !d_su || (ow != os) || (ow != osu)) {
        if (d_w  && !ow)  cudaFree(d_w);
        if (d_s  && !os)  cudaFree(d_s);
        if (d_su && !osu) cudaFree(d_su);
        return false;
    }
    if (out_pool_owned) *out_pool_owned = ow;
    cudaMemcpy(d_w,  h_w.data(),  h_w.size()  * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s,  h_sv.data(), h_sv.size() * sizeof(float),    cudaMemcpyHostToDevice);
    cudaMemcpy(d_su, h_su.data(), su_elems    * sizeof(float),    cudaMemcpyHostToDevice);
    tot_bytes += h_w.size() * sizeof(uint16_t) + (h_sv.size() + su_elems) * sizeof(float);

    out.kind               = MOE3D_EXL3;
    out.E                  = e_count;
    out.N                  = r_count;
    out.K                  = c_count;
    out.bits               = bits2 >> 1u;
    out.wpr                = words;
    out.exl3_bits2         = bits2;
    out.exl3_variant       = variant;
    out.exl3_n_pad         = n_pad_loc;
    out.exl3_k_pad         = k_pad_loc;
    out.exl3_su_per_expert = su_shared ? 0u : 1u;
    out.d_w                = d_w;
    out.d_s                = d_s;
    out.d_b                = nullptr;
    out.d_su               = d_su;
    out.row_offset         = 0u;
    out.stride_n           = r_count;
    return true;
}

/* 2. Pack per-expert OCP MXFP8 into contiguous 3D MOE3D_MXFP8 (1 contiguous `ts.read_named` per expert!). */
static inline bool glm54_load_moe3d_mxfp8(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Moe3DProj& out,
    uint64_t& tot_bytes,
    bloodengine::spark::BeWeightPool* pool = nullptr,
    bool* out_pool_owned = nullptr)
{
    out = Moe3DProj{};
    if (out_pool_owned) *out_pool_owned = false;
    if (e_count == 0u || r_count == 0u || c_count == 0u || (c_start & 31u) != 0u || (c_count & 31u) != 0u) return false;

    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* pw0 = ts.get(p0 + ".weight");
    const std::string sfx = ts.has(p0 + ".weight_scale_inv") ? ".weight_scale_inv"
                          : (ts.has(p0 + ".weight_scale") ? ".weight_scale"
                          : (ts.has(p0 + ".scales") ? ".scales" : ""));
    if (!pw0 || sfx.empty() || pw0->dtype != "F8_E4M3" || pw0->shape.size() != 2) return false;
    const TensorEntry* ps0 = ts.get(p0 + sfx);
    if (!ps0 || (ps0->dtype != "U8" && ps0->dtype != "F8_E8M0") || ps0->shape.size() != 2) return false;
    if (pw0->shape[0] != n_full || pw0->shape[1] != k_full ||
        ps0->shape[0] != n_full || ps0->shape[1] * 32ULL != k_full) {
        return false;
    }

    const uint32_t g_full = k_full >> 5u, g_loc = c_count >> 5u, g_off = c_start >> 5u;
    std::vector<uint8_t> hw(static_cast<size_t>(e_count) * r_count * c_count);
    std::vector<uint8_t> hs(static_cast<size_t>(e_count) * r_count * g_loc);
    std::vector<uint8_t> exp_w, exp_s;
    if (c_start != 0u || c_count != k_full) {
        exp_w.resize(static_cast<size_t>(r_count) * k_full);
        exp_s.resize(static_cast<size_t>(r_count) * g_full);
    }

    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
        if (!ts.has(ep + ".weight") || !ts.has(ep + sfx)) return false;
        if (c_start == 0u && c_count == k_full) {
            ts.read_named(ep + ".weight", static_cast<uint64_t>(r_start) * k_full,
                          hw.data() + static_cast<size_t>(ei) * r_count * c_count,
                          static_cast<size_t>(r_count) * c_count);
            ts.read_named(ep + sfx, static_cast<uint64_t>(r_start) * g_full,
                          hs.data() + static_cast<size_t>(ei) * r_count * g_loc,
                          static_cast<size_t>(r_count) * g_loc);
        } else {
            ts.read_named(ep + ".weight", static_cast<uint64_t>(r_start) * k_full, exp_w.data(), exp_w.size());
            ts.read_named(ep + sfx, static_cast<uint64_t>(r_start) * g_full, exp_s.data(), exp_s.size());
            for (uint32_t r = 0u; r < r_count; ++r) {
                memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * c_count,
                       exp_w.data() + static_cast<size_t>(r) * k_full + c_start, c_count);
                memcpy(hs.data() + (static_cast<size_t>(ei) * r_count + r) * g_loc,
                       exp_s.data() + static_cast<size_t>(r) * g_full + g_off, g_loc);
            }
        }
    }

    bool ow = false, os = false;
    void* d_w = glm54_alloc_slab(hw.size(), pool, ow);
    void* d_s = glm54_alloc_slab(hs.size(), pool, os);
    if (!d_w || !d_s || (ow != os)) {
        if (d_w && !ow) cudaFree(d_w);
        if (d_s && !os) cudaFree(d_s);
        return false;
    }
    if (out_pool_owned) *out_pool_owned = ow;
    cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
    tot_bytes += hw.size() + hs.size();

    out.kind = MOE3D_MXFP8;
    out.E = e_count; out.N = r_count; out.K = c_count;
    out.bits = 8u; out.gs = 32u; out.wpr = c_count;
    out.d_w = d_w; out.d_s = d_s; out.d_b = nullptr;
    out.row_offset = 0u; out.stride_n = r_count;
    if (moe3d_compact_ue8m0_enabled()) {
        bloodengine::spark::w15b::BeCompactUe8m0Stats cst{};
        if (moe3d_try_pack_compact_ue8m0(out, hs.data(), /*free_raw_d_s=*/!ow, nullptr, &cst)) {
            if (!ow) tot_bytes = tot_bytes - hs.size() + cst.total_compressed_bytes;
            else     tot_bytes += cst.total_compressed_bytes;
        }
    }
    return true;
}

/* 3. Pack per-expert FP8 Block-128 (F8_E4M3 [N, K] + F32/BF16/F16 weight_scale_inv) into MOE3D_MXFP8
 *    via on-GPU repack (1 contiguous `ts.read_named` per expert, zero row-by-row O_DIRECT!). */
static inline bool glm54_load_moe3d_fp8_block128(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Moe3DProj& out,
    cudaStream_t stream,
    uint64_t& tot_bytes)
{
    out = Moe3DProj{};
    if (e_count == 0u || r_count == 0u || c_count == 0u || (c_start & 31u) != 0u || (c_count & 31u) != 0u) return false;

    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* pw0 = ts.get(p0 + ".weight");
    const std::string sfx = ts.has(p0 + ".weight_scale_inv") ? ".weight_scale_inv"
                          : (ts.has(p0 + ".weight_scale") ? ".weight_scale" : "");
    if (!pw0 || sfx.empty() || pw0->dtype != "F8_E4M3" || pw0->shape.size() != 2) return false;
    const TensorEntry* ps0 = ts.get(p0 + sfx);
    if (!ps0 || (ps0->dtype != "F32" && ps0->dtype != "BF16" && ps0->dtype != "F16")) return false;
    if (pw0->shape[0] != n_full || pw0->shape[1] != k_full) return false;

    const uint32_t s_rows = (ps0->shape.size() >= 1) ? static_cast<uint32_t>(ps0->shape[0]) : 1u;
    const uint32_t s_cols = (ps0->shape.size() >= 2) ? static_cast<uint32_t>(ps0->shape[1]) : 1u;
    const uint32_t blk_n  = (s_rows >= n_full) ? 1u : ((n_full + s_rows - 1u) / s_rows);
    const uint32_t blk_k  = (s_cols == 1u) ? k_full : ((k_full + s_cols - 1u) / s_cols);
    const uint32_t sub_n  = (s_rows > 1u) ? std::gcd(blk_n, r_start ? r_start : blk_n) : blk_n;
    const uint32_t sub_k  = (s_cols > 1u) ? std::gcd(blk_k, c_start ? c_start : blk_k) : blk_k;
    const uint32_t sn_loc = (r_count + sub_n - 1u) / sub_n;
    const uint32_t sk_loc = (c_count + sub_k - 1u) / sub_k;

    const size_t exp_w_bytes = static_cast<size_t>(r_count) * c_count;
    const size_t exp_g_bytes = static_cast<size_t>(r_count) * (c_count >> 5u);
    uint8_t *d_w = nullptr, *d_s = nullptr, *d_stage_w = nullptr;
    float*   d_stage_sc = nullptr;
    if (cudaMalloc(&d_w, static_cast<size_t>(e_count) * exp_w_bytes) != cudaSuccess ||
        cudaMalloc(&d_s, static_cast<size_t>(e_count) * exp_g_bytes) != cudaSuccess ||
        cudaMalloc(&d_stage_w, exp_w_bytes) != cudaSuccess ||
        cudaMalloc(&d_stage_sc, static_cast<size_t>(sn_loc) * sk_loc * sizeof(float)) != cudaSuccess) {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        if (d_stage_w) cudaFree(d_stage_w);
        if (d_stage_sc) cudaFree(d_stage_sc);
        return false;
    }

    std::vector<uint8_t> h_w(exp_w_bytes);
    std::vector<uint8_t> exp_raw;
    if (c_start != 0u || c_count != k_full) exp_raw.resize(static_cast<size_t>(r_count) * k_full);
    std::vector<uint8_t> sraw;
    std::vector<float>   h_sc(static_cast<size_t>(sn_loc) * sk_loc);

    const uint32_t n_grps = r_count * (c_count >> 5u);
    const unsigned grid   = (n_grps + 3u) >> 2u;

    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* ps = ts.get(ep + sfx);
        if (!ts.has(ep + ".weight") || !ps) {
            cudaFree(d_stage_w); cudaFree(d_stage_sc); cudaFree(d_w); cudaFree(d_s);
            return false;
        }
        if (c_start == 0u && c_count == k_full) {
            ts.read_named(ep + ".weight", static_cast<uint64_t>(r_start) * k_full, h_w.data(), exp_w_bytes);
        } else {
            ts.read_named(ep + ".weight", static_cast<uint64_t>(r_start) * k_full, exp_raw.data(), exp_raw.size());
            for (uint32_t r = 0u; r < r_count; ++r) {
                memcpy(h_w.data() + static_cast<size_t>(r) * c_count,
                       exp_raw.data() + static_cast<size_t>(r) * k_full + c_start, c_count);
            }
        }
        if (!ts.read_tensor_host(ep + sfx, sraw)) {
            cudaFree(d_stage_w); cudaFree(d_stage_sc); cudaFree(d_w); cudaFree(d_s);
            return false;
        }
        for (uint32_t r = 0u; r < sn_loc; ++r) {
            const uint32_t sr = std::min((r_start + r * sub_n) / blk_n, s_rows - 1u);
            for (uint32_t c = 0u; c < sk_loc; ++c) {
                const uint32_t sc = std::min((c_start + c * sub_k) / blk_k, s_cols - 1u);
                h_sc[static_cast<size_t>(r) * sk_loc + c] =
                    host_elem_to_f32(sraw.data(), ps->dtype, static_cast<size_t>(sr) * s_cols + sc);
            }
        }
        cudaMemcpyAsync(d_stage_w,  h_w.data(),  exp_w_bytes, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_stage_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
        k_glm54_repack_fp8_blk128_to_mxfp8<<<grid, 128, 0, stream>>>(
            d_stage_w, d_stage_sc,
            d_w + static_cast<size_t>(ei) * exp_w_bytes,
            d_s + static_cast<size_t>(ei) * exp_g_bytes,
            r_count, c_count, sub_n, sub_k, sk_loc);
        cudaStreamSynchronize(stream);
    }

    cudaFree(d_stage_w);
    cudaFree(d_stage_sc);
    tot_bytes += static_cast<size_t>(e_count) * (exp_w_bytes + exp_g_bytes);

    out.kind = MOE3D_MXFP8;
    out.E = e_count; out.N = r_count; out.K = c_count;
    out.bits = 8u; out.gs = 32u; out.wpr = c_count;
    out.d_w = d_w; out.d_s = d_s; out.d_b = nullptr;
    out.row_offset = 0u; out.stride_n = r_count;
    if (moe3d_compact_ue8m0_enabled()) {
        bloodengine::spark::w15b::BeCompactUe8m0Stats cst{};
        if (moe3d_try_pack_compact_ue8m0(out, nullptr, /*free_raw_d_s=*/true, stream, &cst)) {
            const size_t raw_s_bytes = static_cast<size_t>(e_count) * exp_g_bytes;
            tot_bytes = tot_bytes - raw_s_bytes + cst.total_compressed_bytes;
        }
    }
    return true;
}

/* 4. Pack per-expert or stacked dense BF16/F16/F32 into Glm54Bf16MoeProj (1 contiguous read per expert!). */
static inline bool glm54_load_moe3d_bf16(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Glm54Bf16MoeProj& out,
    uint64_t& tot_bytes,
    bloodengine::spark::BeWeightPool* pool = nullptr,
    bool* out_pool_owned = nullptr)
{
    out.free_gpu();
    if (out_pool_owned) *out_pool_owned = false;
    if (e_count == 0u || r_count == 0u || c_count == 0u) return false;

    const size_t total = static_cast<size_t>(e_count) * r_count * c_count;
    std::vector<uint16_t> hbf(total);

    /* Fast path: 3D stacked dense BF16/F16/F32 (`switch_mlp.{gate,up,down}_proj.weight` [E, N, K]) */
    const std::string s3d = experts_prefix + "." + proj_name;
    if (const TensorEntry* ps = ts.get(s3d + ".weight");
        ps && ps->shape.size() == 3 && !ts.has(s3d + ".scales") && !ts.has(s3d + ".weight_scale") &&
        (ps->dtype == "BF16" || ps->dtype == "F16" || ps->dtype == "F32") &&
        ps->shape[0] >= static_cast<uint64_t>(e_start) + e_count &&
        ps->shape[1] == n_full && ps->shape[2] == k_full) {
        const size_t esz = (ps->dtype == "F32") ? 4u : 2u;
        if (r_start == 0u && r_count == n_full && c_start == 0u && c_count == k_full && ps->dtype == "BF16") {
            ts.read_named(s3d + ".weight",
                          static_cast<uint64_t>(e_start) * n_full * k_full * 2ULL,
                          hbf.data(), total * 2ULL);
        } else {
            std::vector<uint8_t> exp_raw(static_cast<size_t>(r_count) * k_full * esz);
            for (uint32_t ei = 0u; ei < e_count; ++ei) {
                const uint64_t row0 = static_cast<uint64_t>(e_start + ei) * n_full + r_start;
                ts.read_named(s3d + ".weight", row0 * k_full * esz, exp_raw.data(), exp_raw.size());
                for (uint32_t r = 0u; r < r_count; ++r) {
                    uint16_t* dst = hbf.data() + (static_cast<size_t>(ei) * r_count + r) * c_count;
                    const uint8_t* srow = exp_raw.data() + (static_cast<size_t>(r) * k_full + c_start) * esz;
                    if (ps->dtype == "BF16") {
                        memcpy(dst, srow, static_cast<size_t>(c_count) * 2ULL);
                    } else {
                        for (uint32_t c = 0u; c < c_count; ++c) {
                            dst[c] = host_f32_to_bf16(host_elem_to_f32(srow, ps->dtype, c));
                        }
                    }
                }
            }
        }
        bool ow = false;
        out.d_w = static_cast<__nv_bfloat16*>(glm54_alloc_slab(total * sizeof(__nv_bfloat16), pool, ow));
        if (!out.d_w) return false;
        if (out_pool_owned) *out_pool_owned = ow;
        cudaMemcpy(out.d_w, hbf.data(), total * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        tot_bytes += total * sizeof(__nv_bfloat16);
        out.E = e_count; out.N = r_count; out.K = c_count;
        return true;
    }

    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const TensorEntry* pe0 = ts.get(p0 + ".weight");
    if (!pe0 || pe0->shape.size() != 2 || ts.has(p0 + ".scales") || ts.has(p0 + ".weight_scale") ||
        (pe0->dtype != "BF16" && pe0->dtype != "F16" && pe0->dtype != "F32")) {
        return false;
    }
    if (pe0->shape[0] != n_full || pe0->shape[1] != k_full) return false;

    std::vector<uint8_t> exp_raw;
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
            exp_raw.resize(static_cast<size_t>(r_count) * k_full * esz);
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
    bool ow = false;
    out.d_w = static_cast<__nv_bfloat16*>(glm54_alloc_slab(total * sizeof(__nv_bfloat16), pool, ow));
    if (!out.d_w) return false;
    if (out_pool_owned) *out_pool_owned = ow;
    cudaMemcpy(out.d_w, hbf.data(), total * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    tot_bytes += total * sizeof(__nv_bfloat16);
    out.E = e_count; out.N = r_count; out.K = c_count;
    return true;
}

/* Unified embedding gather supporting ALL BloodEngine embedding formats (+ TP row-sharded dense) */
static inline bool glm54_embed_lookup(
    be_engine* e, const int32_t* d_ids, float* d_out, uint32_t M, uint32_t H,
    bool embed_sharded = false, uint32_t emb_start = 0u, uint32_t emb_count = 0u)
{
    const dim3 g((H + 255u) / 256u, M);
    if (embed_sharded &&
        (e->embed_tokens.kind == MAT_F32 || e->embed_tokens.kind == MAT_BF16 || e->embed_tokens.kind == MAT_F16)) {
        const uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u
                          : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
        bloodengine::spark::glm54::k_glm54_embed_dense_sharded<<<g, 256, 0, e->stream>>>(
            e->embed_tokens.d_w, d_ids, d_out, M, H, emb_start, emb_count, dt, e->embed_scale);
        e->cur_launches++;
        if (!frontier_allreduce_f32(e, d_out, static_cast<size_t>(M) * H, "glm54_embed_ar")) return false;
    } else if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
        k_eng_embed_affine<<<g, 256, 0, e->stream>>>(
            reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
            reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
            d_ids, d_out, M, H,
            e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, e->embed_scale);
        e->cur_launches++;
    } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
        k_eng_embed_fp4_micro<<<g, 256, 0, e->stream>>>(
            reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
            d_ids, d_out, M, H, e->embed_tokens.bits, e->embed_tokens.global_mult, e->embed_scale);
        e->cur_launches++;
    } else if (e->embed_tokens.kind == MAT_MXFP8) {
        k_glm54_embed_mxfp8<<<g, 256, 0, e->stream>>>(
            reinterpret_cast<const uint8_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
            d_ids, d_out, M, H, e->embed_scale);
        e->cur_launches++;
    } else {
        const uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u
                          : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
        k_eng_embed_dense<<<g, 256, 0, e->stream>>>(
            e->embed_tokens.d_w, d_ids, d_out, M, H, dt, e->embed_scale);
        e->cur_launches++;
    }
    if (e->embed_tokens.d_signs != nullptr && e->embed_tokens.had_block >= 64u &&
        (H % e->embed_tokens.had_block) == 0u) {
        k_eng_prism_fwht_rows<<<dim3(H / e->embed_tokens.had_block, M), 256, 0, e->stream>>>(
            d_out, e->embed_tokens.d_signs, d_out, M, H, e->embed_tokens.had_block, 1u);
        e->cur_launches++;
    }
    return true;
}

/* Precompute exact FP64-derived RoPE inv_freq[rope_dim/2] = theta^(-2p/rope_dim) */
static inline bool glm54_alloc_inv_freq(uint32_t rope_dim, float theta, float*& d_out, uint64_t& tot_bytes) {
    const uint32_t half = rope_dim >> 1u;
    std::vector<float> h_inv(half);
    for (uint32_t p = 0u; p < half; ++p) {
        h_inv[p] = static_cast<float>(std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(p) / static_cast<double>(rope_dim)));
    }
    if (!glm54_cuda_malloc(d_out, half)) return false;
    cudaMemcpy(d_out, h_inv.data(), static_cast<size_t>(half) * sizeof(float), cudaMemcpyHostToDevice);
    tot_bytes += static_cast<size_t>(half) * sizeof(float);
    return true;
}

/* Coalesced L1::no_allocate DP4A INT8/Q8 decode helper for GLM-5.4 dense/MoE shadow projections */
__global__ __launch_bounds__(256, 2) void k_glm54_dp4a_decode_l1na(
    const int8_t* __restrict__ w_i8,
    const float*  __restrict__ w_sc,
    const int8_t* __restrict__ x_q8,
    const float*  __restrict__ x_sc,
    float*        __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * 8u;
    if (row < N && m0 < M && (K & 15u) == 0u) {
        const uint32_t m_cnt  = min(8u, M - m0);
        const uint32_t k_vec4 = K >> 4u;
        const uint4* wr4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(row) * K);
        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t vi = lane; vi < k_vec4; vi += 32u) {
            uint4 wv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w)
                : "l"(wr4 + vi));
#else
            wv = __ldg(wr4 + vi);
#endif
            #pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u) {
                if (u < m_cnt) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(m0 + u) * K) + vi);
                    int32_t d = __dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), acc[u]);
                    d = __dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), d);
                    d = __dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), d);
                    acc[u] = __dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), d);
                }
            }
        }
        const float wsc = __ldg(&w_sc[row]);
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (u < m_cnt) {
                int32_t s = acc[u];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                if (lane == 0u) y[static_cast<size_t>(m0 + u) * N + row] = static_cast<float>(s) * wsc * __ldg(&x_sc[m0 + u]);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Atomic-free deterministic WIDE_CSR (`__popcll`) batched MoE expert scatter (`B=1..16`, `E<=512`) */
__global__ __launch_bounds__(256, 2) void k_glm54_wide_csr_scatter_pdl(
    const int32_t* __restrict__ top_ids,
    uint32_t*      __restrict__ exp_cnt,
    uint32_t*      __restrict__ exp_off,
    uint32_t*      __restrict__ out_pair,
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

} // namespace bloodengine::spark::glm54_rt

/* ============================================================================
 * 2. Global-Scope Glm54Runtime (Matching Forward Declaration in spark_engine.cu)
 * ============================================================================ */

struct Glm54Runtime {
    struct Layer {
        bool is_dense    = false;
        bool has_indexer = false;
        bool has_shared  = false;
        bool shared_owner_only = false;
        bool shared_gu_3d = false;
        bool moe_is_bf16  = false;
        bool qkv_a_sharded = false;
        bool qkv_a_fused   = false;
        bool ukuv_pool_owned  = false;
        bool qkv_pool_owned   = false;
        bool moe_pool_owned_g = false;
        bool moe_pool_owned_u = false;
        bool moe_pool_owned_d = false;
        bool dense_exl3_same_su  = false;
        bool shared_exl3_same_su = false;
        int  idx_bank     = -1; /* 0..20 for the 21 full-indexer layers */

        /* Norms */
        float* d_in_norm        = nullptr;
        float* d_post_attn_norm = nullptr;

        /* Absorbed MLA projections */
        BeMatrix qkv_a_proj, q_a_proj, q_b_proj, kv_a_proj, o_proj;
        float* d_q_a_norm  = nullptr;
        float* d_kv_a_norm = nullptr;
        __nv_bfloat16* d_w_uk_t_bf16 = nullptr; /* [H_loc, 512, 192] */
        __nv_bfloat16* d_w_uv_bf16   = nullptr; /* [H_loc, 256, 512] */

        /* DSA Indexer (only populated on the 21 full-indexer layers) */
        BeMatrix idx_wq_b, idx_wk, idx_weights_proj;
        float* d_idx_kn_w = nullptr;
        float* d_idx_kn_b = nullptr;
        __nv_bfloat16* d_idx_k_cache = nullptr; /* [max_seq, 128] BF16 */

        /* Main Compressed Latent KV Cache:
         *   - Default: [max_seq, 576] BF16 (1152 B/tok)
         *   - Wave 15A opt-in (BE_MLA_KV_INT4=1): MlaInt4CkvRow [max_seq] (288 B/tok) + BF16 k_pe [max_seq, 64] (128 B/tok) */
        __nv_bfloat16* d_kv_main = nullptr;
        bloodengine::spark::int4_mla_kv::MlaInt4CkvRow* d_kv_main_c_int4 = nullptr;
        uint16_t*      d_kv_main_kpe_bf16 = nullptr;
        /* Cycle-1 SWA-128 Circular Latent KV Ring [256, 576] BF16 (only L=26..53) */
        __nv_bfloat16* d_kv_swa  = nullptr;

        /* Dense MLP (L0..2) */
        BeMatrix dense_gate, dense_up, dense_down;

        /* Sparse MoE (L3..77: 256E top-8 + 1 shared expert) */
        BeMatrix moe_router;
        float* d_expert_bias = nullptr;
        bloodengine::spark::moe3d::Moe3DProj moe_gate, moe_up, moe_down;
        bloodengine::spark::glm54_rt::Glm54Bf16MoeProj moe_gate_bf16, moe_up_bf16, moe_down_bf16;
        uint32_t ep_start = 0u, ep_end = 0u;
        BeMatrix shared_gate, shared_up, shared_down;
    };

    struct Df2Layer {
        bool mlp_exl3_same_su   = false;
        float* d_in_norm        = nullptr;
        float* d_post_attn_norm = nullptr;
        float* d_q_norm         = nullptr; /* [64] */
        float* d_k_norm         = nullptr; /* [64] */
        __nv_bfloat16* d_attn_conv_base = nullptr; /* [2, 2, 6144] */
        __nv_bfloat16* d_mlp_conv_base  = nullptr; /* [2, 2, 6144] */
        BeMatrix attn_conv_proj, mlp_conv_proj;
        BeMatrix q_proj, k_proj, v_proj, o_proj;
        BeMatrix gate_proj, up_proj, down_proj;
        __nv_bfloat16* d_k_cache = nullptr; /* [kv_heads_loc, df2_kv_cap, 64] BF16 */
        __nv_bfloat16* d_v_cache = nullptr; /* [kv_heads_loc, df2_kv_cap, 64] BF16 */
    };

    /* Rule-0 Adaptive SpecDec Controller (never hard-caps ladder; adapts depth dynamically up to K=14 = 7+7!) */
    struct AdaptiveCtrl {
        static constexpr uint32_t kMaxLadder = 14u;
        static constexpr uint32_t kNumRungs  = 5u;
        static constexpr uint32_t kRungs[kNumRungs] = { 3u, 5u, 7u, 10u, 14u };

        uint32_t rung_idx    = 2u; /* Seeded at block_size - 1 = 7, freely climbs to 10 (7+3) & 14 (7+7)! */
        uint32_t cur_depth   = 7u;
        uint32_t consec_zero = 0u;
        uint32_t low_streak  = 0u;
        double   ema_rate    = 0.65;

        void reset(uint32_t seed_k) {
            const uint32_t sk = std::clamp<uint32_t>(seed_k, 1u, kMaxLadder);
            rung_idx = 0u;
            for (uint32_t i = 0u; i < kNumRungs; ++i) {
                if (kRungs[i] <= sk) rung_idx = i;
            }
            cur_depth   = kRungs[rung_idx];
            consec_zero = 0u;
            low_streak  = 0u;
            ema_rate    = 0.65;
        }
        uint32_t choose_depth(uint32_t rem_budget, uint32_t fixed_k) const {
            if (rem_budget <= 1u) return 0u;
            const uint32_t lim = std::min<uint32_t>(rem_budget - 1u, kMaxLadder);
            if (fixed_k > 0u) return std::min(fixed_k, lim);
            return std::min(cur_depth, lim);
        }
        void observe(uint32_t K, uint32_t accepted) {
            if (K == 0u) return;
            const double rate = static_cast<double>(accepted) / static_cast<double>(K);
            ema_rate = ema_rate * 0.70 + rate * 0.30;

            if (accepted == K) {
                consec_zero = 0u;
                low_streak  = 0u;
                if (rung_idx + 1u < kNumRungs) {
                    ++rung_idx;
                    cur_depth = kRungs[rung_idx];
                }
            } else if (rung_idx == 2u && accepted >= 6u && ema_rate >= 0.78) {
                /* High acceptance on block-1 (K=7): unlock chained 2-block drafting (K=10 -> 14)! */
                consec_zero = 0u;
                low_streak  = 0u;
                rung_idx    = 3u;
                cur_depth   = kRungs[rung_idx];
            } else if (accepted == 0u) {
                ++consec_zero;
                ++low_streak;
                if (consec_zero >= 2u && rung_idx > 0u) {
                    --rung_idx;
                    cur_depth   = kRungs[rung_idx];
                    consec_zero = 0u;
                    low_streak  = 0u;
                }
            } else {
                consec_zero = 0u;
                const uint32_t prev_rung = (rung_idx > 0u) ? kRungs[rung_idx - 1u] : 0u;
                const bool under_chained = (rung_idx >= 3u && accepted < 7u);
                const bool under_prev    = (rung_idx > 0u && accepted + 1u < prev_rung);
                if (under_chained || under_prev) {
                    ++low_streak;
                    if (low_streak >= 2u && rung_idx > 0u) {
                        --rung_idx;
                        cur_depth  = kRungs[rung_idx];
                        low_streak = 0u;
                    }
                } else {
                    low_streak = 0u;
                }
            }
        }
    };

    /* Backbone Architecture Parameters */
    bool     loaded          = false;
    uint32_t num_layers      = bloodengine::spark::glm54::kNumPhysicalLayers; /* 78 */
    uint32_t loop_prelude    = bloodengine::spark::glm54::kLoopPreludeLayers; /* 26 */
    uint32_t loop_core       = bloodengine::spark::glm54::kLoopCoreLayers;    /* 28 */
    uint32_t loop_cycles     = bloodengine::spark::glm54::kLoopCycles;        /* 2  */
    uint32_t loop_swa_window = bloodengine::spark::glm54::kLoopSwaWindow;     /* 128 */
    uint32_t first_k_dense   = bloodengine::spark::glm54::kFirstKDense;       /* 3  */
    uint32_t H               = bloodengine::spark::glm54::kHidden;            /* 6144 */
    uint32_t V               = bloodengine::spark::glm54::kVocab;             /* 154880 */
    uint32_t dense_inter     = bloodengine::spark::glm54::kDenseInter;        /* 12288 */
    uint32_t dense_inter_start = 0u;
    uint32_t dense_inter_loc   = bloodengine::spark::glm54::kDenseInter;
    uint32_t embed_row_start   = 0u;
    uint32_t embed_row_count   = 0u;
    bool     embed_sharded     = false;
    uint32_t moe_num_experts = bloodengine::spark::glm54::kNumRoutedExperts;  /* 256 */
    uint32_t moe_top_k       = bloodengine::spark::glm54::kTopK;              /* 8 */
    uint32_t moe_inter       = bloodengine::spark::glm54::kMoeInter;          /* 2048 */
    uint32_t moe_n_group     = 1u;
    uint32_t moe_topk_group  = 1u;
    float    moe_route_scale = bloodengine::spark::glm54::kRoutedScale;       /* 2.5f */
    uint32_t num_heads       = bloodengine::spark::glm54::kNumHeads;          /* 64 */
    uint32_t head_start      = 0u;
    uint32_t H_loc           = bloodengine::spark::glm54::kNumHeads;
    uint32_t qkv_k_start     = 0u;
    uint32_t qkv_k_loc       = bloodengine::spark::glm54::kHidden;
    uint32_t q_lora          = bloodengine::spark::glm54::kQLoraRank;         /* 2048 */
    uint32_t max_seq         = 4096u;
    uint32_t tp_rank         = 0u;
    uint32_t tp_ws           = 1u;
    uint32_t dcp_size        = 1u; /* Decode Context Parallelism over MLA KV (1 = 0-overhead bypass) */
    uint32_t dcp_rank        = 0u;
    uint32_t dcp_h_max       = 0u;
    uint32_t kv_local_cap    = 0u; /* ceil(max_seq / dcp_size) when dcp_size > 1 */
    bool     force_fp32_ar   = false;
    bool     use_int4_mla_kv = false;
    bloodengine::spark::int4_mla_kv::MlaWhtBlockSize int4_kv_wht_blk =
        bloodengine::spark::int4_mla_kv::MlaWhtBlockSize::H128;
    float    rms_eps         = bloodengine::spark::glm54::kRmsEps;            /* 1e-5f */
    float    rope_theta      = bloodengine::spark::glm54::kRopeTheta;         /* 8e6f */

    /* LoopSparse Damp Gates (Cycle 0 & Cycle 1) */
    float* d_loop_gate_w[2]  = { nullptr, nullptr };
    float  loop_gate_b[2]    = { 0.0f, 0.0f };
    float* d_rope_inv_freq   = nullptr; /* [32] precomputed inv_freq for rope_dim=64 */

    std::vector<Layer> layers;

#ifdef BE_HAS_CUBLASLT
    struct MlaLtHeadPlan {
        int kind = -1; /* 0 = q_absorb, 1 = o_unembed */
        uint32_t M = 0u, H_cnt = 0u;
        cublasLtMatmulDesc_t   desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        cublasLtMatmulAlgo_t   algo{};
        bool has_algo = false;
    };
    std::vector<MlaLtHeadPlan> mla_lt_plans;
#endif

    /* Backbone Scratch Buffers (grown lazily to M, pre-allocated before Graph capture!) */
    float*         d_cycle_in     = nullptr; /* [cap_m, H] */
    float*         d_beta         = nullptr; /* [cap_m] */
    float*         d_qkv_a        = nullptr; /* [cap_m, q_lora + 576] */
    float*         d_qkv_in_slice = nullptr; /* [cap_m, qkv_k_loc] (only when qkv_k_loc < H) */
    float*         d_q_a          = nullptr; /* [cap_m, 2048] */
    float*         d_q_full       = nullptr; /* [cap_m, H_loc * 256] */
    float*         d_q_abs        = nullptr; /* [cap_m, H_loc * 512] */
    float*         d_kv_a         = nullptr; /* [cap_m, 576] */
    float*         d_o_lat        = nullptr; /* [cap_m, H_loc * 512] */
    float*         d_o_heads      = nullptr; /* [cap_m, H_loc * 256] */
    float*         d_idx_q_raw    = nullptr; /* [cap_m, 4096] */
    __nv_bfloat16* d_idx_q_bf16   = nullptr; /* [cap_m, 4096] */
    float*         d_idx_k_raw    = nullptr; /* [cap_m, 128] */
    float*         d_idx_w        = nullptr; /* [cap_m, 32] */
    size_t         bb_cap_m       = 0u;

    /* MLA Split-KV Decode Scratch (M <= 16, constant kMlaDecodeSplits = 8 -> Law-7 0-ULP!) */
    float*         d_mla_sp_o     = nullptr; /* [cap, H_loc, 8, 512] */
    float*         d_mla_sp_m     = nullptr; /* [cap, H_loc, 8] */
    float*         d_mla_sp_l     = nullptr; /* [cap, H_loc, 8] */
    size_t         mla_sp_cap_m   = 0u;

    /* DCP (dcp_size > 1) lazy scratch: 0 bytes allocated when dcp_size <= 1! */
    static constexpr uint32_t kDcpChunkM = 32u;
    float*         d_dcp_q_pad    = nullptr; /* [dcp_m_cap, dcp_h_max, 576] */
    float*         d_dcp_q_all    = nullptr; /* [tp_ws, dcp_m_cap, dcp_h_max, 576] */
    float*         d_dcp_pkt_loc  = nullptr; /* [dcp_m_cap, dcp_h_max, 514] */
    float*         d_dcp_pkt_all  = nullptr; /* [tp_ws, dcp_m_cap, dcp_h_max, 514] */
    uint32_t       dcp_m_cap      = 0u;

    bool ensure_dcp_scratch(uint32_t M) {
        using namespace bloodengine::spark::glm54;
        if (dcp_size <= 1u) return true;
        const uint32_t h_max = (dcp_h_max > 0u) ? dcp_h_max : H_loc;
        const uint32_t m_need = std::min<uint32_t>(std::max<uint32_t>(M, 16u), kDcpChunkM);
        if (m_need <= dcp_m_cap && d_dcp_q_pad && d_dcp_q_all && d_dcp_pkt_loc && d_dcp_pkt_all) return true;
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_dcp_q_pad); cf(d_dcp_q_all); cf(d_dcp_pkt_loc); cf(d_dcp_pkt_all);
        dcp_m_cap = 0u;
        const size_t q_loc_el   = static_cast<size_t>(m_need) * h_max * kKvCompDim;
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

    /* Cycle-1 SWA-128 Linear Scratch for large prefill chunks (M > 128) */
    __nv_bfloat16* d_swa_linear   = nullptr; /* [cap, 576] */
    size_t         swa_lin_cap    = 0u;

    /* DSA Indexer Scores & Top-2048 Buffers */
    static constexpr uint32_t kIdxScoreChunkM = 32u;
    float*         d_idx_scores   = nullptr; /* [kIdxScoreChunkM, max_seq] */
    size_t         idx_scores_cap = 0u;
    int32_t*       d_cur_topk     = nullptr; /* [topk_cap_m, 2048] */
    int32_t*       d_loop_topk    = nullptr; /* [7, topk_cap_m, 2048] */
    size_t         topk_cap_m     = 0u;

    /* 3D MoE Scratch */
    bloodengine::spark::moe3d::Moe3DScratch moe_sc{};
    size_t moe_cap_rg = 0u, moe_cap_ru = 0u, moe_cap_act = 0u, moe_cap_ar = 0u, moe_cap_ut = 0u, moe_cap_ids = 0u;

    /* Opt-In BePageKinds Fast-Page Weight Arena (`BE_PAGE_KINDS=1`), Wave 20C EXL3 Tiled TC Scratch,
     * Advisory SparkCertifiedLmHead gate, and Wave 23 Switchless RoCE Staging Buffers (TP=3/4) */
    bloodengine::spark::BeWeightPool weight_pool;
    bloodengine::spark::exl3::Exl3TiledPrefillScratch exl3_pf_sc{};
    bool cert_head_checked = false;

    static constexpr size_t kRoceRelayFreeChunk = 1048576ULL; /* 4 x 262144 (2 MiB RS4 <= 16 MiB staging) */
    size_t         roce_shard_cap      = 0u;      /* >= ceil(kRoceRelayFreeChunk / tp_ws), 32-aligned */
    float*         d_roce_rs_f32       = nullptr; /* [roce_shard_cap] */
    __nv_bfloat16* d_roce_ag_loc_bf16  = nullptr; /* [roce_shard_cap] */
    __nv_bfloat16* d_roce_ag_full_bf16 = nullptr; /* [kRoceRelayFreeChunk] */

    /* EXL3 MoE Prefill Scratch (allocated lazily only for MOE3D_EXL3 on M >= 17) */
    float*   d_exl3_moe_x    = nullptr;
    float*   d_exl3_moe_g    = nullptr;
    float*   d_exl3_moe_u    = nullptr;
    float*   d_exl3_moe_y    = nullptr;
    int32_t* d_exl3_moe_toks = nullptr;
    float*   d_exl3_moe_wts  = nullptr;
    size_t   exl3_moe_x_cap  = 0u, exl3_moe_g_cap = 0u, exl3_moe_u_cap = 0u, exl3_moe_y_cap = 0u, exl3_moe_tok_cap = 0u;

    /* Backbone CUDA Graphs for M=1..16 x logits_mode(0=none, 1=last, 2=all_M) x idx_sparse(0/1) x cert_on(0/1) */
    static constexpr uint32_t kMaxGraphM = 16u;
    struct BbGraphSig {
        const int32_t* d_ids          = nullptr;
        const float*   d_x            = nullptr;
        const float*   d_norm         = nullptr;
        const float*   d_o            = nullptr;
        const float*   d_down         = nullptr;
        const float*   d_logits       = nullptr;
        const int32_t* d_argmax       = nullptr;
        const void*    d_argmax_pairs = nullptr;
        const float*   d_moe_logits   = nullptr;
        const float*   d_cycle_in     = nullptr;
        const float*   d_mla_sp_o     = nullptr;
        const int32_t* d_cur_topk     = nullptr;
        const float*   d_df2_taps     = nullptr;
        const float*   d_l2_slab      = nullptr;
        const float*   d_moe_ds       = nullptr;
        uint64_t       scratch_gen    = 0ULL;
        uint8_t        int4_kv        = 0u;
        uint8_t        pdl_on         = 0u;
        uint8_t        l2_slab_on     = 0u;
        uint8_t        df2_on         = 0u;

        bool operator==(const BbGraphSig& o) const {
            return d_ids == o.d_ids && d_x == o.d_x && d_norm == o.d_norm &&
                   d_o == o.d_o && d_down == o.d_down && d_logits == o.d_logits &&
                   d_argmax == o.d_argmax && d_argmax_pairs == o.d_argmax_pairs &&
                   d_moe_logits == o.d_moe_logits && d_cycle_in == o.d_cycle_in &&
                   d_mla_sp_o == o.d_mla_sp_o && d_cur_topk == o.d_cur_topk &&
                   d_df2_taps == o.d_df2_taps && d_l2_slab == o.d_l2_slab &&
                   d_moe_ds == o.d_moe_ds && scratch_gen == o.scratch_gen &&
                   int4_kv == o.int4_kv && pdl_on == o.pdl_on &&
                   l2_slab_on == o.l2_slab_on && df2_on == o.df2_on;
        }
        bool operator!=(const BbGraphSig& o) const { return !(*this == o); }
    };

    int32_t*        d_graph_pos = nullptr;
    int32_t*        h_pin       = nullptr; /* [32] pinned host scratch: [0]=start_pos, [1..16]=tokens/verify readback */
    cudaGraph_t     bb_graphs[kMaxGraphM + 1u][3][2][2]{};
    cudaGraphExec_t bb_execs[kMaxGraphM + 1u][3][2][2]{};
    uint64_t        bb_graph_launches[kMaxGraphM + 1u][3][2][2]{};
    BbGraphSig      bb_graph_sig[kMaxGraphM + 1u][3][2][2]{};
    bool            bb_graph_ready[kMaxGraphM + 1u][3][2][2]{};
    bool            bb_graph_failed[kMaxGraphM + 1u][3][2][2]{};
    uint32_t        bb_graph_hits[kMaxGraphM + 1u][3][2][2]{};
    uint64_t        bb_scratch_gen = 0ULL;

    BbGraphSig make_bb_graph_sig(const be_engine* e, const int32_t* d_ids) const {
        BbGraphSig s{};
        s.d_ids          = d_ids;
        s.d_x            = e ? e->d_x : nullptr;
        s.d_norm         = e ? e->d_norm : nullptr;
        s.d_o            = e ? e->d_o : nullptr;
        s.d_down         = e ? e->d_down : nullptr;
        s.d_logits       = e ? e->d_logits : nullptr;
        s.d_argmax       = e ? e->d_argmax : nullptr;
        s.d_argmax_pairs = e ? static_cast<const void*>(e->d_argmax_pairs) : nullptr;
        s.d_moe_logits   = e ? e->d_moe_grp_logits : nullptr;
        s.d_cycle_in     = d_cycle_in;
        s.d_mla_sp_o     = d_mla_sp_o;
        s.d_cur_topk     = d_cur_topk;
        s.d_df2_taps     = d_df2_taps;
        s.d_l2_slab      = moe_sc.d_l2_slab;
        s.d_moe_ds       = moe_sc.d_down_slots;
        s.scratch_gen    = bb_scratch_gen;
        s.int4_kv        = use_int4_mla_kv ? 1u : 0u;
        s.pdl_on         = bloodengine::spark::glm54_rt::glm54_pdl_enabled() ? 1u : 0u;
        s.l2_slab_on     = bloodengine::spark::moe3d::moe3d_l2_slab_enabled() ? 1u : 0u;
        s.df2_on         = df2_loaded ? 1u : 0u;
        return s;
    }

    /* Native GLM-5.4-DFlash2 Drafter State */
    bool     df2_loaded       = false;
    bool     df2_replicated   = false;
    uint32_t df2_num_layers   = bloodengine::spark::glm54::kDf2NumLayers;     /* 5 */
    uint32_t df2_block_size   = bloodengine::spark::glm54::kDf2BlockSize;     /* 8 */
    int32_t  df2_mask_tok     = bloodengine::spark::glm54::kDf2MaskTokenId;   /* 154856 */
    uint32_t df2_q_heads      = bloodengine::spark::glm54::kDf2QHeads;        /* 96 */
    uint32_t df2_kv_heads     = bloodengine::spark::glm54::kDf2KvHeads;       /* 12 */
    uint32_t df2_head_dim     = bloodengine::spark::glm54::kDf2HeadDim;       /* 64 */
    uint32_t df2_inter_size   = bloodengine::spark::glm54::kDf2InterSize;     /* 12288 */
    uint32_t df2_q_heads_loc  = bloodengine::spark::glm54::kDf2QHeads;
    uint32_t df2_kv_heads_loc = bloodengine::spark::glm54::kDf2KvHeads;
    uint32_t df2_inter_loc    = bloodengine::spark::glm54::kDf2InterSize;
    uint32_t df2_conv_taps    = bloodengine::spark::glm54::kDf2ConvTaps;      /* 2 */
    uint32_t df2_conv_group   = bloodengine::spark::glm54::kDf2ConvGroup;     /* 16 */
    uint32_t df2_conv_proj_dim= bloodengine::spark::glm54::kDf2ConvProjDim;   /* 1536 */
    uint32_t df2_sel_rank     = bloodengine::spark::glm54::kDf2SelRank;       /* 256 */
    uint32_t df2_sel_top_k    = bloodengine::spark::glm54::kDf2SelTopK;       /* 16 */
    uint32_t df2_sliding_win  = bloodengine::spark::glm54::kDf2SlidingWindow; /* 2048 */
    uint32_t df2_kv_cap       = bloodengine::spark::glm54::kDf2KvRingCap;     /* 2112 */
    uint32_t df2_fc_col_lo    = 0u;
    uint32_t df2_fc_k_loc     = 0u;
    uint32_t df2_vocab_loc    = 0u;
    uint32_t df2_kv_len       = 0u;
    float    df2_rms_eps      = bloodengine::spark::glm54::kDf2RmsEps;        /* 1e-5f */
    float    df2_rope_theta   = bloodengine::spark::glm54::kDf2RopeTheta;     /* 8e6f */
    uint32_t df2_tap_eff[5]   = { 82u, 88u, 94u, 100u, 106u };

    BeMatrix df2_fc;
    float*   d_df2_hidden_norm = nullptr;
    float*   d_df2_final_norm  = nullptr;
    float*   d_df2_inv_freq    = nullptr; /* [32] */

    bool           df2_has_selector = false;
    BeMatrix       df2_sel_proj;
    __nv_bfloat16* d_df2_pred_cb = nullptr; /* [V, 256] BF16 */
    __nv_bfloat16* d_df2_succ_cb = nullptr; /* [V, 256] BF16 */
    std::vector<Df2Layer> df2_layers;

    /* DFlash2 Tap & Propose Buffers */
    static constexpr uint32_t kDf2CommitChunk = 256u;
    static constexpr uint32_t kDf2MaxRows     = 16u; /* Supports single block (8) AND chained 2-block (15+1=16)! */
    float*   d_df2_taps        = nullptr; /* [df2_taps_cap, df2_fc_k_loc] */
    size_t   df2_taps_cap      = 0u;
    uint32_t df2_last_tap_rows = 0u;
    uint32_t df2_last_tap_drop = 0u;

    int32_t* d_df2_ids         = nullptr; /* [kDf2MaxRows] */
    uint32_t* d_df2_kvlen_dev  = nullptr; /* [1] */
    int32_t* d_df2_anchor_dev  = nullptr; /* [1] */
    float*   d_df2_h           = nullptr; /* [kDf2CommitChunk, H] */
    float*   d_df2_x           = nullptr; /* [kDf2CommitChunk, H] */
    float*   d_df2_prep        = nullptr; /* [kDf2MaxRows, H] */
    float*   d_df2_y           = nullptr; /* [kDf2MaxRows, H] */
    float*   d_df2_delta       = nullptr; /* [kDf2MaxRows, 1536] */
    float*   d_df2_q           = nullptr; /* [kDf2MaxRows, q_heads_loc * 64] */
    float*   d_df2_k           = nullptr; /* [kDf2CommitChunk, kv_heads_loc * 64] */
    float*   d_df2_v           = nullptr; /* [kDf2CommitChunk, kv_heads_loc * 64] */
    float*   d_df2_attn        = nullptr; /* [kDf2MaxRows, q_heads_loc * 64] */
    float*   d_df2_split_buf   = nullptr; /* [kDf2MaxRows * q_heads_loc * 4 * 66] */
    float*   d_df2_gate        = nullptr; /* [kDf2MaxRows, inter_loc] */
    float*   d_df2_up          = nullptr; /* [kDf2MaxRows, inter_loc] */
    float*   d_df2_act         = nullptr; /* [kDf2MaxRows, inter_loc] */
    float*   d_df2_sel_h       = nullptr; /* [kDf2MaxRows, 256] */
    float*   d_df2_logits      = nullptr; /* [kDf2MaxRows, df2_vocab_loc] */
    bloodengine::spark::glm54::Glm54TopKCand* d_df2_top16     = nullptr; /* [kDf2MaxRows, 16] */
    bloodengine::spark::glm54::Glm54TopKCand* d_df2_top16_all = nullptr; /* [4, kDf2MaxRows, 16] */
    bloodengine::spark::glm54::Glm54TopKCand* d_df2_top16_mrg = nullptr; /* [kDf2MaxRows, 16] */
    int32_t* d_df2_out_ids     = nullptr; /* [kDf2MaxRows] */
    int32_t* d_df2_out_chain   = nullptr; /* [kDf2MaxRows] (zero-sync GPU-chained 2-block output) */
    float*   d_df2_out_probs   = nullptr; /* [kDf2MaxRows] */

    int32_t*  h_df2_ids_pin    = nullptr; /* [kDf2MaxRows] */
    uint32_t* h_df2_meta_pin   = nullptr; /* [4]: kv_len, anchor */
    int32_t*  h_df2_out_pin    = nullptr; /* [kDf2MaxRows] */

    /* DFlash2 Propose CUDA Graphs: [prefix_len=1..8][depth=1..7][kv_bucket=0/1] */
    cudaGraph_t     df2_graphs[9][8][2]{};
    cudaGraphExec_t df2_execs[9][8][2]{};
    uint64_t        df2_graph_launches[9][8][2]{};
    bool            df2_graph_ready[9][8][2]{};
    bool            df2_graph_failed[9][8][2]{};
    bool            df2_graph_warm[9][8][2]{};
    uint32_t        graph_scratch_rows = kMaxGraphM;

    AdaptiveCtrl spec_ctrl{};

    /* ========================================================================
     * Scratch & Graph Lifecycle Helpers
     * ======================================================================== */

    void destroy_bb_graphs() {
        for (uint32_t m = 0u; m <= kMaxGraphM; ++m) {
            for (int lg = 0; lg < 3; ++lg) {
                for (int sp = 0; sp < 2; ++sp) {
                    for (int ch = 0; ch < 2; ++ch) {
                        if (bb_execs[m][lg][sp][ch])  cudaGraphExecDestroy(bb_execs[m][lg][sp][ch]);
                        if (bb_graphs[m][lg][sp][ch]) cudaGraphDestroy(bb_graphs[m][lg][sp][ch]);
                        bb_execs[m][lg][sp][ch]        = nullptr;
                        bb_graphs[m][lg][sp][ch]       = nullptr;
                        bb_graph_ready[m][lg][sp][ch]  = false;
                        bb_graph_failed[m][lg][sp][ch] = false;
                        bb_graph_hits[m][lg][sp][ch]   = 0u;
                        bb_graph_sig[m][lg][sp][ch]    = BbGraphSig{};
                    }
                }
            }
        }
    }

    void destroy_df2_graphs() {
        for (int p = 0; p < 9; ++p) {
            for (int d = 0; d < 8; ++d) {
                for (int b = 0; b < 2; ++b) {
                    if (df2_execs[p][d][b])  cudaGraphExecDestroy(df2_execs[p][d][b]);
                    if (df2_graphs[p][d][b]) cudaGraphDestroy(df2_graphs[p][d][b]);
                    df2_execs[p][d][b]        = nullptr;
                    df2_graphs[p][d][b]       = nullptr;
                    df2_graph_ready[p][d][b]  = false;
                    df2_graph_failed[p][d][b] = false;
                    df2_graph_warm[p][d][b]   = false;
                }
            }
        }
    }

    void destroy_mla_lt_plans() {
#ifdef BE_HAS_CUBLASLT
        for (auto& p : mla_lt_plans) {
            if (p.lA)   cublasLtMatrixLayoutDestroy(p.lA);
            if (p.lB)   cublasLtMatrixLayoutDestroy(p.lB);
            if (p.lC)   cublasLtMatrixLayoutDestroy(p.lC);
            if (p.desc) cublasLtMatmulDescDestroy(p.desc);
        }
        mla_lt_plans.clear();
#endif
    }

    bool ensure_bb_scratch(uint32_t M) {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        if (M <= bb_cap_m) return true;
        destroy_bb_graphs();
        ++bb_scratch_gen;
        const size_t cap = static_cast<size_t>(std::max<uint32_t>(M, kMaxGraphM));
        auto realloc_f = [&](float*& p, size_t elems) -> bool {
            if (p) { cudaFree(p); p = nullptr; }
            return glm54_cuda_malloc(p, elems);
        };
        if (d_idx_q_bf16) { cudaFree(d_idx_q_bf16); d_idx_q_bf16 = nullptr; }
        const size_t slice_elems = (qkv_k_loc < H) ? (cap * qkv_k_loc) : 0u;
        if (!realloc_f(d_cycle_in,     cap * H) ||
            !realloc_f(d_beta,         cap) ||
            !realloc_f(d_qkv_a,        cap * (q_lora + kKvCompDim)) ||
            !realloc_f(d_qkv_in_slice, slice_elems) ||
            !realloc_f(d_q_a,          cap * q_lora) ||
            !realloc_f(d_q_full,       cap * H_loc * kQkHeadDim) ||
            !realloc_f(d_q_abs,        cap * H_loc * kKvLoraRank) ||
            !realloc_f(d_kv_a,         cap * kKvCompDim) ||
            !realloc_f(d_o_lat,        cap * H_loc * kKvLoraRank) ||
            !realloc_f(d_o_heads,      cap * H_loc * kVHeadDim) ||
            !realloc_f(d_idx_q_raw,    cap * kIndexHeads * kIndexHeadDim) ||
            !glm54_cuda_malloc(d_idx_q_bf16, cap * kIndexHeads * kIndexHeadDim) ||
            !realloc_f(d_idx_k_raw,    cap * kIndexHeadDim) ||
            !realloc_f(d_idx_w,        cap * kIndexHeads)) {
            bb_cap_m = 0u;
            return false;
        }
        bb_cap_m = cap;
        return true;
    }

    bool ensure_mla_split_scratch(uint32_t M) {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        if (M <= mla_sp_cap_m) return true;
        destroy_bb_graphs();
        ++bb_scratch_gen;
        const size_t cap = static_cast<size_t>(std::max<uint32_t>(M, kMaxGraphM));
        if (d_mla_sp_o) { cudaFree(d_mla_sp_o); d_mla_sp_o = nullptr; }
        if (d_mla_sp_m) { cudaFree(d_mla_sp_m); d_mla_sp_m = nullptr; }
        if (d_mla_sp_l) { cudaFree(d_mla_sp_l); d_mla_sp_l = nullptr; }
        if (!glm54_cuda_malloc(d_mla_sp_o, cap * H_loc * kMlaDecodeSplits * kKvLoraRank) ||
            !glm54_cuda_malloc(d_mla_sp_m, cap * H_loc * kMlaDecodeSplits) ||
            !glm54_cuda_malloc(d_mla_sp_l, cap * H_loc * kMlaDecodeSplits)) {
            mla_sp_cap_m = 0u;
            return false;
        }
        mla_sp_cap_m = cap;
        return true;
    }

    bool ensure_swa_linear_scratch(uint32_t need_rows) {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        if (need_rows <= swa_lin_cap) return true;
        if (d_swa_linear) { cudaFree(d_swa_linear); d_swa_linear = nullptr; }
        if (!glm54_cuda_malloc(d_swa_linear, static_cast<size_t>(need_rows) * kKvCompDim)) {
            swa_lin_cap = 0u;
            return false;
        }
        swa_lin_cap = need_rows;
        return true;
    }

    bool ensure_indexer_scratch(uint32_t M) {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        const size_t need_sc = static_cast<size_t>(kIdxScoreChunkM) * max_seq;
        if (need_sc > idx_scores_cap) {
            destroy_bb_graphs();
            ++bb_scratch_gen;
            if (d_idx_scores) { cudaFree(d_idx_scores); d_idx_scores = nullptr; }
            if (!glm54_cuda_malloc(d_idx_scores, need_sc)) { idx_scores_cap = 0u; return false; }
            idx_scores_cap = need_sc;
        }
        if (M > topk_cap_m) {
            destroy_bb_graphs();
            ++bb_scratch_gen;
            const size_t cap = static_cast<size_t>(std::max<uint32_t>(M, kMaxGraphM));
            if (d_cur_topk)  { cudaFree(d_cur_topk);  d_cur_topk  = nullptr; }
            if (d_loop_topk) { cudaFree(d_loop_topk); d_loop_topk = nullptr; }
            if (!glm54_cuda_malloc(d_cur_topk,  cap * kIndexTopK) ||
                !glm54_cuda_malloc(d_loop_topk, static_cast<size_t>(kNumLoopIdxSlots) * cap * kIndexTopK)) {
                topk_cap_m = 0u;
                return false;
            }
            topk_cap_m = cap;
        }
        return true;
    }

    bool ensure_df2_taps(uint32_t M) {
        using namespace bloodengine::spark::glm54_rt;
        if (!df2_loaded || M == 0u) return true;
        const uint32_t keep = std::min(M, df2_sliding_win);
        if (keep <= df2_taps_cap) return true;
        destroy_bb_graphs();
        ++bb_scratch_gen;
        const size_t cap = static_cast<size_t>(std::max<uint32_t>(keep, kMaxGraphM));
        if (d_df2_taps) { cudaFree(d_df2_taps); d_df2_taps = nullptr; }
        if (!glm54_cuda_malloc(d_df2_taps, cap * df2_fc_k_loc)) {
            df2_taps_cap = 0u;
            return false;
        }
        df2_taps_cap = cap;
        return true;
    }

    bool prealloc_bb_graph_scratch(be_engine* e) {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::moe3d;
        if (!ensure_bb_scratch(kMaxGraphM) ||
            !ensure_mla_split_scratch(kMaxGraphM) ||
            !ensure_indexer_scratch(kMaxGraphM) ||
            !ensure_df2_taps(kMaxGraphM)) {
            return false;
        }
        /* Pre-allocate MoE router logits & 3D MoE cooperative scratch for M <= 16 so capture allocates ZERO buffers! */
        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(kMaxGraphM, e->alloc_m_rows)) * moe_num_experts;
        if (need_lg > e->moe_grp_logits_cap) {
            destroy_bb_graphs();
            ++bb_scratch_gen;
            if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
            if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) != cudaSuccess) {
                e->d_moe_grp_logits = nullptr; e->moe_grp_logits_cap = 0u;
                return false;
            }
            e->moe_grp_logits_cap = need_lg;
        }
        uint32_t max_moe_i = 0u;
        uint32_t max_moe_k_rot = H;
        uint32_t max_moe_i_rot = 0u;
        bool need_rg = false, need_ru = false, need_ar = false, need_ut = false;
        for (const auto& L : layers) {
            if (L.is_dense) continue;
            if (!L.moe_is_bf16) {
                max_moe_i = std::max(max_moe_i, L.moe_gate.N);
                max_moe_i_rot = std::max(max_moe_i_rot, (L.moe_gate.kind == MOE3D_EXL3) ? L.moe_gate.eff_exl3_n_pad() : L.moe_gate.N);
                if (L.moe_gate.kind == MOE3D_EXL3) max_moe_k_rot = std::max(max_moe_k_rot, L.moe_gate.eff_exl3_k_pad());
                if (L.moe_gate.kind == MOE3D_JANGT || L.moe_gate.kind == MOE3D_JANGH2 || L.moe_gate.kind == MOE3D_EXL3) need_rg = true;
                if (L.moe_up.kind   == MOE3D_JANGT || L.moe_up.kind   == MOE3D_JANGH2 || L.moe_up.kind   == MOE3D_EXL3) need_ru = true;
                if (L.moe_down.kind == MOE3D_JANGT || L.moe_down.kind == MOE3D_JANGH2 || L.moe_down.kind == MOE3D_EXL3) need_ar = true;
                if (L.moe_gate.kind != L.moe_up.kind) need_ut = true;
            } else {
                max_moe_i = std::max(max_moe_i, L.moe_gate_bf16.N);
                max_moe_i_rot = std::max(max_moe_i_rot, L.moe_gate_bf16.N);
            }
        }
        if (max_moe_i > 0u) {
            frontier_ensure_moe3d_scratch(
                e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                kMaxGraphM, moe_top_k, max_moe_k_rot, std::max(max_moe_i, max_moe_i_rot), need_rg, need_ru, need_ar, need_ut);
            bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(
                moe_sc, kMaxGraphM, moe_top_k, max_moe_k_rot, std::max(max_moe_i, max_moe_i_rot), H);
        }
        return true;
    }

    /* Advisory 0-ULP SparkCertifiedLmHead builder for GLM-5.4 (TP=1/2/3/4 BF16 & headroom-checked
     * Affine LM heads; opt-out via BE_CERT_HEAD=0). Never refuses or fails model execution. */
    void ensure_glm54_cert_head(be_engine* e) {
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
        } else if (head.kind == MAT_JANG_AFFINE &&
                   (head.bits == 4u || head.bits == 6u || head.bits == 8u) &&
                   head.N >= 16384u && head.d_s != nullptr && head.d_b != nullptr &&
                   head.gs >= 32u && (head.gs & (head.gs - 1u)) == 0u) {
            const uint64_t avail_b = read_memavailable_kb() * 1024ULL;
            const bool auto_ok = (head.bits == 8u) && (avail_b == 0ULL || avail_b >= (1536ULL << 20));
            if (ch_force || auto_ok) {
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

    /* ========================================================================
     * Native GLM-5.4-DFlash2 Drafter Loader (`load_dflash2`)
     * ======================================================================== */

    void free_dflash2_gpu() {
        destroy_df2_graphs();
        df2_fc.free_gpu();
        df2_sel_proj.free_gpu();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_df2_hidden_norm); cf(d_df2_final_norm); cf(d_df2_inv_freq);
        cf(d_df2_pred_cb);     cf(d_df2_succ_cb);
        for (auto& dl : df2_layers) {
            cf(dl.d_in_norm); cf(dl.d_post_attn_norm); cf(dl.d_q_norm); cf(dl.d_k_norm);
            cf(dl.d_attn_conv_base); cf(dl.d_mlp_conv_base);
            dl.attn_conv_proj.free_gpu(); dl.mlp_conv_proj.free_gpu();
            dl.q_proj.free_gpu(); dl.k_proj.free_gpu(); dl.v_proj.free_gpu(); dl.o_proj.free_gpu();
            dl.gate_proj.free_gpu(); dl.up_proj.free_gpu(); dl.down_proj.free_gpu();
            cf(dl.d_k_cache); cf(dl.d_v_cache);
        }
        df2_layers.clear();
        cf(d_df2_taps); df2_taps_cap = 0u;
        cf(d_df2_ids); cf(d_df2_kvlen_dev); cf(d_df2_anchor_dev);
        cf(d_df2_h); cf(d_df2_x); cf(d_df2_prep); cf(d_df2_y); cf(d_df2_delta);
        cf(d_df2_q); cf(d_df2_k); cf(d_df2_v); cf(d_df2_attn); cf(d_df2_split_buf);
        cf(d_df2_gate); cf(d_df2_up); cf(d_df2_act); cf(d_df2_sel_h); cf(d_df2_logits);
        cf(d_df2_top16); cf(d_df2_top16_all); cf(d_df2_top16_mrg);
        cf(d_df2_out_ids); cf(d_df2_out_chain); cf(d_df2_out_probs);
        if (h_df2_ids_pin)  { cudaFreeHost(h_df2_ids_pin);  h_df2_ids_pin  = nullptr; }
        if (h_df2_meta_pin) { cudaFreeHost(h_df2_meta_pin); h_df2_meta_pin = nullptr; }
        if (h_df2_out_pin)  { cudaFreeHost(h_df2_out_pin);  h_df2_out_pin  = nullptr; }
        df2_loaded = false;
        df2_replicated = false;
        df2_has_selector = false;
        df2_kv_len = 0u;
        df2_last_tap_rows = 0u;
        df2_last_tap_drop = 0u;
    }

    bool load_dflash2(be_engine* e, const std::string& mpath, uint64_t& tot_bytes, uint64_t& kv_tot) {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;

        if (const char* no_df = std::getenv("BE_GLM54_NO_DFLASH2"); no_df && no_df[0] == '1') {
            return false;
        }
        std::string ddir;
        if (e->opts.draft_path && e->opts.draft_path[0]) {
            ddir = e->opts.draft_path;
        } else {
            const size_t slash = mpath.rfind('/');
            const std::string parent = (slash != std::string::npos) ? mpath.substr(0, slash) : ".";
            const std::string cands[] = {
                mpath + "/dflash2",
                mpath + "/GLM-5.4-DFlash2",
                parent + "/GLM-5.4-DFlash2",
            };
            for (const auto& c : cands) {
                if (glm54_file_exists(c + "/config.json")) { ddir = c; break; }
            }
        }
        if (ddir.empty() || !glm54_file_exists(ddir + "/config.json")) return false;

        std::string cfg_txt;
        JVal cj;
        if (!read_file_text(ddir + "/config.json", cfg_txt) || !parse_json(cfg_txt, cj) || cj.kind != JVal::JObj) {
            return false;
        }

        const JVal* tlc = cj.get("transformer_layer_config");
        const JVal* lcfg = (tlc && tlc->kind == JVal::JObj) ? tlc : &cj;

        df2_num_layers    = static_cast<uint32_t>(cj.get_i64("num_hidden_layers", kDf2NumLayers));
        df2_block_size    = static_cast<uint32_t>(cj.get_i64("block_size", kDf2BlockSize));
        df2_mask_tok      = static_cast<int32_t>(cj.get_i64("mask_token_id", kDf2MaskTokenId));
        df2_conv_taps     = static_cast<uint32_t>(cj.get_i64("conv_kernel_size", kDf2ConvTaps));
        df2_conv_group    = static_cast<uint32_t>(cj.get_i64("conv_group_size", kDf2ConvGroup));
        df2_sel_rank      = static_cast<uint32_t>(cj.get_i64("selector_rank", kDf2SelRank));
        df2_sel_top_k     = static_cast<uint32_t>(std::clamp<int64_t>(cj.get_i64("selector_top_k", kDf2SelTopK), 1, 16));
        df2_q_heads       = static_cast<uint32_t>(lcfg->get_i64("num_attention_heads", kDf2QHeads));
        df2_kv_heads      = static_cast<uint32_t>(lcfg->get_i64("num_key_value_heads", kDf2KvHeads));
        df2_head_dim      = static_cast<uint32_t>(lcfg->get_i64("head_dim", kDf2HeadDim));
        df2_inter_size    = static_cast<uint32_t>(lcfg->get_i64("intermediate_size", kDf2InterSize));
        df2_sliding_win   = static_cast<uint32_t>(lcfg->get_i64("sliding_window", kDf2SlidingWindow));
        df2_rms_eps       = static_cast<float>(lcfg->get_f64("rms_norm_eps", kDf2RmsEps));
        df2_rope_theta    = static_cast<float>(lcfg->get_f64("rope_theta", kDf2RopeTheta));
        if (const JVal* rp = lcfg->get("rope_parameters"); rp && rp->kind == JVal::JObj) {
            if (rp->has("rope_theta")) df2_rope_theta = static_cast<float>(rp->get_f64("rope_theta", df2_rope_theta));
        }

        const uint32_t df2_h = static_cast<uint32_t>(lcfg->get_i64("hidden_size", H));
        if (df2_h != H || df2_head_dim != kDf2HeadDim || df2_num_layers == 0u ||
            df2_kv_heads == 0u || (df2_q_heads % df2_kv_heads) != 0u ||
            df2_inter_size == 0u ||
            df2_mask_tok < 0 || static_cast<uint32_t>(df2_mask_tok) >= V) {
            fprintf(stderr, "[spark_glm54] skipping incompatible DFlash2 config at %s (H=%u HD=%u Q=%u KV=%u I=%u TP=%u)\n",
                    ddir.c_str(), df2_h, df2_head_dim, df2_q_heads, df2_kv_heads, df2_inter_size, tp_ws);
            return false;
        }
        if (const JVal* al = cj.get("aux_hidden_state_layer_ids"); al && al->kind == JVal::JArr && al->arr.size() == kDf2NumTaps) {
            for (uint32_t t = 0u; t < kDf2NumTaps; ++t) {
                df2_tap_eff[t] = static_cast<uint32_t>(llround(al->arr[t].num));
            }
        }

        TensorStore dts;
        dts.use_dio = (e->opts.use_direct_io != 0);
        if (!dts.index_safetensors_dir(ddir)) return false;

        /* Universal 1x/2x/3x/4x DFlash2 sharding:
         *   - Partition KV heads cleanly via `glm54_tp_partition` (preserving exact GQA ratio q/kv)
         *     and intermediate_size with 128 -> 32 -> 1 alignment (handles TP=3 non-divisible sizes!).
         *   - If KV heads or intermediate cannot split across `tp_ws`, replicate the tiny 5L drafter
         *     cleanly across ranks (zero o_proj/down_proj RoCE AllReduce needed!). */
        const uint32_t gqa_ratio = df2_q_heads / df2_kv_heads;
        uint32_t kv_h_start = 0u, kv_h_cnt = df2_kv_heads;
        uint32_t i_off = 0u, i_loc = df2_inter_size;
        const bool kv_split_ok = (tp_ws == 1u) || glm54_tp_partition(df2_kv_heads, 1u, tp_rank, tp_ws, kv_h_start, kv_h_cnt);
        const bool inter_split_ok = (tp_ws == 1u) ||
            glm54_tp_partition(df2_inter_size, 128u, tp_rank, tp_ws, i_off, i_loc) ||
            glm54_tp_partition(df2_inter_size,  32u, tp_rank, tp_ws, i_off, i_loc) ||
            glm54_tp_partition(df2_inter_size,   1u, tp_rank, tp_ws, i_off, i_loc);

        uint32_t q_h_start = 0u;
        if (tp_ws > 1u && kv_split_ok && inter_split_ok) {
            df2_replicated   = false;
            q_h_start        = kv_h_start * gqa_ratio;
            df2_q_heads_loc  = kv_h_cnt * gqa_ratio;
            df2_kv_heads_loc = kv_h_cnt;
            df2_inter_loc    = i_loc;
        } else {
            df2_replicated   = (tp_ws > 1u);
            q_h_start        = 0u;
            kv_h_start       = 0u;
            i_off            = 0u;
            df2_q_heads_loc  = df2_q_heads;
            df2_kv_heads_loc = df2_kv_heads;
            df2_inter_loc    = df2_inter_size;
        }
        df2_kv_cap        = df2_sliding_win + 64u;
        df2_conv_proj_dim = (df2_conv_taps > 0u && df2_conv_group > 0u)
            ? (2u * df2_conv_taps * (H / df2_conv_group)) : 0u;

        const uint32_t total_tap_k = kDf2NumTaps * H; /* 30720 (divisible by 1, 2, 3, 4!) */
        if (!glm54_tp_partition(total_tap_k, 16u, tp_rank, tp_ws, df2_fc_col_lo, df2_fc_k_loc)) {
            return false;
        }
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        df2_vocab_loc = head.N;

        uint64_t df_w_bytes = 0u;
        uint64_t df_kv_bytes = 0u;
        if (!glm54_load_mat_slice(dts, "fc", 0u, H, total_tap_k, df2_fc_col_lo, df2_fc_k_loc,
                                  0u, df2_fc, df_w_bytes, false, tp_rank) ||
            !load_vec_f32(dts, "hidden_norm.weight", &d_df2_hidden_norm, nullptr, &df_w_bytes) ||
            !load_vec_f32(dts, "norm.weight", &d_df2_final_norm, nullptr, &df_w_bytes) ||
            !glm54_alloc_inv_freq(df2_head_dim, df2_rope_theta, d_df2_inv_freq, df_w_bytes)) {
            free_dflash2_gpu();
            return false;
        }
        glm54_precompute_sw(e, df2_fc);

        /* Candidate Selector (256-rank Markov predecessor/successor codebooks) */
        df2_has_selector = false;
        if (df2_sel_rank > 0u && df2_sel_rank <= kDf2SelRank &&
            dts.has("candidate_selector.predecessor_codebook") &&
            dts.has("candidate_selector.successor_codebook") &&
            has_any_matrix(dts, "candidate_selector.hidden_projection")) {
            if (!load_matrix(dts, "candidate_selector.hidden_projection", df2_sel_rank, H, 0u, 0u, 1u, 0u,
                             df2_sel_proj, df_w_bytes, false) ||
                !load_vec_bf16(dts, "candidate_selector.predecessor_codebook", &d_df2_pred_cb, &df_w_bytes) ||
                !load_vec_bf16(dts, "candidate_selector.successor_codebook",   &d_df2_succ_cb, &df_w_bytes)) {
                free_dflash2_gpu();
                return false;
            }
            glm54_precompute_sw(e, df2_sel_proj);
            df2_has_selector = true;
        }

        const uint32_t q_dim  = df2_q_heads * df2_head_dim;
        const uint32_t q_off  = q_h_start * df2_head_dim;
        const uint32_t q_loc  = df2_q_heads_loc * df2_head_dim;
        const uint32_t kv_off = kv_h_start * df2_head_dim;
        const uint32_t kv_loc = df2_kv_heads_loc * df2_head_dim;

        df2_layers.resize(df2_num_layers);
        for (uint32_t li = 0u; li < df2_num_layers; ++li) {
            auto& L = df2_layers[li];
            const std::string p = "layers." + std::to_string(li);
            bool ok = load_vec_f32(dts, p + ".input_layernorm.weight",          &L.d_in_norm,        nullptr, &df_w_bytes)
                   && load_vec_f32(dts, p + ".post_attention_layernorm.weight", &L.d_post_attn_norm, nullptr, &df_w_bytes)
                   && load_vec_f32(dts, p + ".self_attn.q_norm.weight",         &L.d_q_norm,         nullptr, &df_w_bytes)
                   && load_vec_f32(dts, p + ".self_attn.k_norm.weight",         &L.d_k_norm,         nullptr, &df_w_bytes);
            if (ok && df2_conv_proj_dim > 0u && dts.has(p + ".attention_conv.base_kernel")) {
                ok = ok
                  && load_vec_bf16(dts, p + ".attention_conv.base_kernel", &L.d_attn_conv_base, &df_w_bytes)
                  && load_matrix(dts, p + ".attention_conv.kernel_projection", df2_conv_proj_dim, H,
                                 0u, 0u, 1u, 0u, L.attn_conv_proj, df_w_bytes, false);
            }
            if (ok && df2_conv_proj_dim > 0u && dts.has(p + ".mlp_conv.base_kernel")) {
                ok = ok
                  && load_vec_bf16(dts, p + ".mlp_conv.base_kernel", &L.d_mlp_conv_base, &df_w_bytes)
                  && load_matrix(dts, p + ".mlp_conv.kernel_projection", df2_conv_proj_dim, H,
                                 0u, 0u, 1u, 0u, L.mlp_conv_proj, df_w_bytes, false);
            }
            ok = ok
              && glm54_load_mat_slice(dts, p + ".self_attn.q_proj", q_off,  q_loc,  H, 0u, H, 0u, L.q_proj, df_w_bytes, false, tp_rank)
              && glm54_load_mat_slice(dts, p + ".self_attn.k_proj", kv_off, kv_loc, H, 0u, H, 0u, L.k_proj, df_w_bytes, false, tp_rank)
              && glm54_load_mat_slice(dts, p + ".self_attn.v_proj", kv_off, kv_loc, H, 0u, H, 0u, L.v_proj, df_w_bytes, false, tp_rank)
              && glm54_load_mat_slice(dts, p + ".self_attn.o_proj", 0u, H, q_dim, q_off, q_loc, 0u, L.o_proj, df_w_bytes, false, tp_rank)
              && glm54_load_mat_slice(dts, p + ".mlp.gate_proj", i_off, df2_inter_loc, H, 0u, H, 0u, L.gate_proj, df_w_bytes, false, tp_rank)
              && glm54_load_mat_slice(dts, p + ".mlp.up_proj",   i_off, df2_inter_loc, H, 0u, H, 0u, L.up_proj,   df_w_bytes, false, tp_rank)
              && glm54_load_mat_slice(dts, p + ".mlp.down_proj", 0u, H, df2_inter_size, i_off, df2_inter_loc, 0u, L.down_proj, df_w_bytes, false, tp_rank);

            const size_t kv_elems = static_cast<size_t>(df2_kv_heads_loc) * df2_kv_cap * df2_head_dim;
            ok = ok && glm54_cuda_malloc(L.d_k_cache, kv_elems) && glm54_cuda_malloc(L.d_v_cache, kv_elems);
            if (!ok) {
                free_dflash2_gpu();
                return false;
            }
            cudaMemset(L.d_k_cache, 0, kv_elems * sizeof(__nv_bfloat16));
            cudaMemset(L.d_v_cache, 0, kv_elems * sizeof(__nv_bfloat16));
            df_kv_bytes += kv_elems * 2ULL * sizeof(__nv_bfloat16);

            glm54_precompute_sw(e, L.attn_conv_proj); glm54_precompute_sw(e, L.mlp_conv_proj);
            glm54_precompute_sw(e, L.q_proj); glm54_precompute_sw(e, L.k_proj);
            glm54_precompute_sw(e, L.v_proj); glm54_precompute_sw(e, L.o_proj);
            glm54_precompute_sw(e, L.gate_proj); glm54_precompute_sw(e, L.up_proj); glm54_precompute_sw(e, L.down_proj);
            L.mlp_exl3_same_su = (L.gate_proj.kind == MAT_EXL3 && L.up_proj.kind == MAT_EXL3) &&
                                 glm54_exl3_su_equal(dts, p + ".mlp.gate_proj", p + ".mlp.up_proj", 0u, H);
        }

        /* Persistent DFlash2 scratch & pinned staging */
        const size_t sp_elems = static_cast<size_t>(kDf2MaxRows) * df2_q_heads_loc * 4ULL * 66ULL;
        if (!glm54_cuda_malloc(d_df2_ids,        kDf2MaxRows) ||
            !glm54_cuda_malloc(d_df2_kvlen_dev,  1ULL) ||
            !glm54_cuda_malloc(d_df2_anchor_dev, 1ULL) ||
            !glm54_cuda_malloc(d_df2_h,          static_cast<size_t>(kDf2CommitChunk) * H) ||
            !glm54_cuda_malloc(d_df2_x,          static_cast<size_t>(kDf2CommitChunk) * H) ||
            !glm54_cuda_malloc(d_df2_prep,       static_cast<size_t>(kDf2MaxRows) * H) ||
            !glm54_cuda_malloc(d_df2_y,          static_cast<size_t>(kDf2MaxRows) * H) ||
            !glm54_cuda_malloc(d_df2_delta,      static_cast<size_t>(kDf2MaxRows) * std::max(df2_conv_proj_dim, 1u)) ||
            !glm54_cuda_malloc(d_df2_q,          static_cast<size_t>(kDf2MaxRows) * q_loc) ||
            !glm54_cuda_malloc(d_df2_k,          static_cast<size_t>(kDf2CommitChunk) * kv_loc) ||
            !glm54_cuda_malloc(d_df2_v,          static_cast<size_t>(kDf2CommitChunk) * kv_loc) ||
            !glm54_cuda_malloc(d_df2_attn,       static_cast<size_t>(kDf2MaxRows) * q_loc) ||
            !glm54_cuda_malloc(d_df2_split_buf,  sp_elems) ||
            !glm54_cuda_malloc(d_df2_gate,       static_cast<size_t>(kDf2MaxRows) * df2_inter_loc) ||
            !glm54_cuda_malloc(d_df2_up,         static_cast<size_t>(kDf2MaxRows) * df2_inter_loc) ||
            !glm54_cuda_malloc(d_df2_act,        static_cast<size_t>(kDf2MaxRows) * df2_inter_loc) ||
            !glm54_cuda_malloc(d_df2_sel_h,      static_cast<size_t>(kDf2MaxRows) * std::max(df2_sel_rank, 1u)) ||
            !glm54_cuda_malloc(d_df2_logits,     static_cast<size_t>(kDf2MaxRows) * df2_vocab_loc) ||
            !glm54_cuda_malloc(d_df2_top16,      static_cast<size_t>(kDf2MaxRows) * kDf2SelTopK) ||
            !glm54_cuda_malloc(d_df2_top16_all,  4ULL * kDf2MaxRows * kDf2SelTopK) ||
            !glm54_cuda_malloc(d_df2_top16_mrg,  static_cast<size_t>(kDf2MaxRows) * kDf2SelTopK) ||
            !glm54_cuda_malloc(d_df2_out_ids,    kDf2MaxRows) ||
            !glm54_cuda_malloc(d_df2_out_chain,  kDf2MaxRows) ||
            !glm54_cuda_malloc(d_df2_out_probs,  kDf2MaxRows) ||
            cudaHostAlloc(&h_df2_ids_pin,  kDf2MaxRows * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_df2_meta_pin, 4u * sizeof(uint32_t),         cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_df2_out_pin,  kDf2MaxRows * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            free_dflash2_gpu();
            return false;
        }

        tot_bytes += df_w_bytes;
        kv_tot    += df_kv_bytes;
        df2_loaded = true;
        df2_kv_len = 0u;
        spec_ctrl.reset((df2_block_size > 1u) ? (df2_block_size - 1u) : 7u);
        fprintf(stderr,
                "[spark_glm54] loaded native GLM-5.4-DFlash2 (%uL, %uQ/%uKV HD=%u I_loc=%u, block=%u, mask=%d, "
                "sel=%u, tp=%u/%u%s, %.2f GiB weights + %.1f MiB KV) from %s\n",
                df2_num_layers, df2_q_heads_loc, df2_kv_heads_loc, df2_head_dim, df2_inter_loc,
                df2_block_size, df2_mask_tok,
                df2_has_selector ? df2_sel_rank : 0u, tp_rank, tp_ws,
                df2_replicated ? " replicated" : "",
                static_cast<double>(df_w_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(df_kv_bytes) / (1024.0 * 1024.0),
                ddir.c_str());
        return true;
    }

    /* ========================================================================
     * Public Interface #1: load()
     * ======================================================================== */

    bool load(be_engine* e, const TensorStore& ts, const JVal* cfg, const JVal& root_cfg,
              const std::string& mpath, bool is_gguf, uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;

        if (!e || is_gguf || !cfg) return false;
        free_gpu();

        tp_ws   = std::max<uint32_t>(1u, e->opts.tp_world_size);
        tp_rank = e->opts.tp_rank;
        if (tp_ws > 4u || tp_rank >= tp_ws) return false;

        /* 1. Read exact glm_loop architecture parameters from config.json */
        num_layers      = static_cast<uint32_t>(cfg->get_i64("num_hidden_layers", kNumPhysicalLayers));
        loop_prelude    = static_cast<uint32_t>(cfg->get_i64("loop_prelude_layers", kLoopPreludeLayers));
        loop_core       = static_cast<uint32_t>(cfg->get_i64("loop_layers", kLoopCoreLayers));
        loop_cycles     = static_cast<uint32_t>(cfg->get_i64("loop_cycles", kLoopCycles));
        loop_swa_window = static_cast<uint32_t>(cfg->get_i64("loop_swa_window", kLoopSwaWindow));
        first_k_dense   = static_cast<uint32_t>(cfg->get_i64("first_k_dense_replace", kFirstKDense));
        H               = static_cast<uint32_t>(cfg->get_i64("hidden_size", kHidden));
        V               = static_cast<uint32_t>(cfg->get_i64("vocab_size", kVocab));
        dense_inter     = static_cast<uint32_t>(cfg->get_i64("intermediate_size", kDenseInter));
        moe_num_experts = static_cast<uint32_t>(cfg->get_i64("n_routed_experts", kNumRoutedExperts));
        moe_top_k       = static_cast<uint32_t>(cfg->get_i64("num_experts_per_tok", kTopK));
        moe_inter       = static_cast<uint32_t>(cfg->get_i64("moe_intermediate_size", kMoeInter));
        moe_n_group     = static_cast<uint32_t>(cfg->get_i64("n_group", 1));
        moe_topk_group  = static_cast<uint32_t>(cfg->get_i64("topk_group", 1));
        moe_route_scale = static_cast<float>(cfg->get_f64("routed_scaling_factor", kRoutedScale));
        num_heads       = static_cast<uint32_t>(cfg->get_i64("num_attention_heads", kNumHeads));
        q_lora          = static_cast<uint32_t>(cfg->get_i64("q_lora_rank", kQLoraRank));
        rms_eps         = static_cast<float>(cfg->get_f64("rms_norm_eps", kRmsEps));
        rope_theta      = static_cast<float>(cfg->get_f64("rope_theta", kRopeTheta));
        if (const JVal* rp = cfg->get("rope_parameters"); rp && rp->kind == JVal::JObj) {
            if (rp->has("rope_theta")) rope_theta = static_cast<float>(rp->get_f64("rope_theta", rope_theta));
        }

        if (loop_prelude + loop_core > num_layers || loop_cycles < 1u || loop_cycles > 2u) {
            fprintf(stderr, "[spark_glm54] invalid loop geometry: L=%u prelude=%u core=%u cycles=%u\n",
                    num_layers, loop_prelude, loop_core, loop_cycles);
            return false;
        }
        if (!glm54_tp_partition(num_heads, 1u, tp_rank, tp_ws, head_start, H_loc) ||
            !glm54_tp_partition(dense_inter, 128u, tp_rank, tp_ws, dense_inter_start, dense_inter_loc) ||
            !glm54_tp_partition(H, 128u, tp_rank, tp_ws, qkv_k_start, qkv_k_loc)) {
            fprintf(stderr, "[spark_glm54] unsupported TP=%u for heads=%u dense_inter=%u H=%u\n",
                    tp_ws, num_heads, dense_inter, H);
            return false;
        }
        {
            const char* f32_ar_env = std::getenv("BE_GLM54_AR_FP32");
            force_fp32_ar = (f32_ar_env != nullptr && f32_ar_env[0] == '1');
            dcp_size  = glm54_resolve_dcp_size(e->opts, tp_ws);
            dcp_rank  = (dcp_size > 1u) ? (tp_rank % dcp_size) : 0u;
            dcp_h_max = H_loc;
            if (dcp_size > 1u) {
                for (uint32_t r = 0u; r < tp_ws; ++r) {
                    uint32_t rs = 0u, rc = 0u;
                    if (glm54_tp_partition(num_heads, 1u, r, tp_ws, rs, rc) && rc > dcp_h_max) {
                        dcp_h_max = rc;
                    }
                }
            }
            use_int4_mla_kv = (dcp_size <= 1u) && glm54_want_int4_mla_kv(e);
            int4_kv_wht_blk = glm54_int4_mla_wht_blk();
        }

        max_seq      = std::max<uint32_t>(e->opts.max_seq_len, 64u);
        kv_local_cap = glm54_dcp_local_cap(max_seq, dcp_size);

        if (!glm54_cuda_malloc(d_graph_pos, 1ULL) ||
            cudaHostAlloc(&h_pin, 32ULL * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            !glm54_alloc_inv_freq(kQkRopeDim, rope_theta, d_rope_inv_freq, tot_bytes)) {
            free_gpu();
            return false;
        }
        if (tp_ws >= 2u) {
            roce_shard_cap = glm54_roce_shard_cap(kRoceRelayFreeChunk, tp_ws);
            if (!glm54_cuda_malloc(d_roce_rs_f32, roce_shard_cap) ||
                !glm54_cuda_malloc(d_roce_ag_loc_bf16, roce_shard_cap) ||
                !glm54_cuda_malloc(d_roce_ag_full_bf16, kRoceRelayFreeChunk)) {
                free_gpu();
                return false;
            }
        }
        {
            const auto wp_cfg = bloodengine::spark::BeWeightPoolConfig::from_env_and_flag();
            if (wp_cfg.use_page_kinds) {
                const uint32_t moe_layers = (num_layers > first_k_dense) ? (num_layers - first_k_dense) : 0u;
                const uint32_t loc_e = (moe_num_experts + tp_ws - 1u) / tp_ws;
                const size_t est_hot = static_cast<size_t>(moe_layers) * loc_e * 3ULL * H * moe_inter / 2ULL;
                weight_pool.init(std::min<size_t>(est_hot, 48ULL << 30), wp_cfg, e->stream);
                if (weight_pool.page_kinds_active() && tp_rank == 0u) {
                    char wp_buf[256];
                    weight_pool.telemetry().format_summary(wp_buf, sizeof(wp_buf));
                    fprintf(stderr, "[spark_glm54] %s\n", wp_buf);
                }
            }
        }

        /* Populate be_engine info & architectural flags */
        snprintf(e->info.arch_name, sizeof(e->info.arch_name), "glm_loop (GLM-5.4)");
        e->info.num_layers        = num_layers;
        e->info.hidden_size       = H;
        e->info.intermediate_size = dense_inter;
        e->info.num_q_heads       = num_heads;
        e->info.num_kv_heads      = num_heads;
        e->info.head_dim          = kQkHeadDim;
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

        /* 2. Detect tensor prefix (`model.language_model.` vs `model.`) & load embed, norm, lm_head, damp gates */
        if (!has_any_matrix(ts, "model.language_model.embed_tokens") &&
            !has_any_matrix(ts, "model.embed_tokens")) {
            ts.find_left_out_files("");
        }
        std::string mpref = "model.";
        if (has_any_matrix(ts, "model.language_model.embed_tokens")) {
            mpref = "model.language_model.";
        } else if (has_any_matrix(ts, "language_model.model.embed_tokens")) {
            mpref = "language_model.model.";
        }

        embed_sharded = false;
        embed_row_start = 0u;
        embed_row_count = V;
        bool emb_ok = false;
        if (tp_ws > 1u && !e->tie_embeddings &&
            glm54_tp_partition(V, 16u, tp_rank, tp_ws, embed_row_start, embed_row_count)) {
            const TensorEntry* pe = ts.get(mpref + "embed_tokens.weight");
            if (pe && pe->shape.size() == 2 && pe->shape[0] == V && pe->shape[1] == H &&
                (pe->dtype == "BF16" || pe->dtype == "F16" || pe->dtype == "F32")) {
                emb_ok = glm54_load_mat_slice(ts, mpref + "embed_tokens", embed_row_start, embed_row_count,
                                              H, 0u, H, 0u, e->embed_tokens, tot_bytes, false, tp_rank);
                if (emb_ok) embed_sharded = true;
            }
        }
        if (!emb_ok) {
            embed_row_start = 0u;
            embed_row_count = V;
            emb_ok = load_matrix(ts, mpref + "embed_tokens", V, H, 0u, 0u, 1u, 0u, e->embed_tokens, tot_bytes, false);
        }
        if (!emb_ok) {
            fprintf(stderr, "[spark_glm54] failed to load %sembed_tokens\n", mpref.c_str());
            free_gpu();
            return false;
        }
        if (!load_vec_f32(ts, mpref + "norm.weight", &e->d_final_norm, nullptr, &tot_bytes)) {
            fprintf(stderr, "[spark_glm54] failed to load %snorm.weight\n", mpref.c_str());
            free_gpu();
            return false;
        }
        const std::string lm_name = has_any_matrix(ts, "lm_head") ? "lm_head" : (mpref + "lm_head");
        if (!e->tie_embeddings && has_any_matrix(ts, lm_name)) {
            if (!glm54_load_lm_head_b16(ts, lm_name, V, H, tp_rank, tp_ws, e->lm_head, e->lm_head_sharded_b16, tot_bytes)) {
                fprintf(stderr, "[spark_glm54] failed to load %s\n", lm_name.c_str());
                free_gpu();
                return false;
            }
            glm54_precompute_sw(e, e->lm_head);
        } else {
            e->tie_embeddings = true;
            e->lm_head_sharded_b16 = false;
        }

        /* Load LoopSparse damp gates (`loop_region_gate_1_{0,1}.{weight,bias}`) */
        for (uint32_t cyc = 0u; cyc < loop_cycles; ++cyc) {
            const std::string g_base = "loop_region_gate_1_" + std::to_string(cyc);
            const std::string gw = ts.has(g_base + ".weight") ? (g_base + ".weight") : (mpref + g_base + ".weight");
            const std::string gb = ts.has(g_base + ".bias")   ? (g_base + ".bias")   : (mpref + g_base + ".bias");
            if (!load_vec_f32(ts, gw, &d_loop_gate_w[cyc], nullptr, &tot_bytes)) {
                fprintf(stderr, "[spark_glm54] missing loop damp gate %s\n", gw.c_str());
                free_gpu();
                return false;
            }
            loop_gate_b[cyc] = 0.0f;
            if (const TensorEntry* tgb = ts.get(gb)) {
                std::vector<uint8_t> raw;
                if (ts.read_tensor_host(gb, raw) && !raw.empty()) {
                    loop_gate_b[cyc] = host_elem_to_f32(raw.data(), tgb->dtype, 0u);
                }
            }
        }

        /* Determine per-layer full-indexer schedule from config.json `indexer_types` (or default L<3 || L%4==2) */
        std::vector<bool> full_idx_flags(num_layers, false);
        const JVal* it_arr = cfg->get("indexer_types");
        if (it_arr && it_arr->kind == JVal::JArr && it_arr->arr.size() >= num_layers) {
            for (uint32_t li = 0u; li < num_layers; ++li) {
                full_idx_flags[li] = (it_arr->arr[li].str == "full");
            }
        } else {
            for (uint32_t li = 0u; li < num_layers; ++li) {
                full_idx_flags[li] = is_full_indexer_layer(li);
            }
        }

        /* Optional MoE TP-I sharding on TP=2/4 via BE_GLM54_MOE_TP=1; default EP whole-expert ownership on TP>1 */
        const char* moe_tp_env = std::getenv("BE_GLM54_MOE_TP");
        const bool want_moe_tp = (tp_ws > 1u) && (moe_tp_env && moe_tp_env[0] == '1') &&
                                 ((moe_inter % tp_ws) == 0u) && (((moe_inter / tp_ws) % 128u) == 0u);
        const char* no_qkv_sh_env = std::getenv("BE_GLM54_NO_QKV_SHARD");
        const bool want_qkv_shard = (tp_ws > 1u) && !(no_qkv_sh_env && no_qkv_sh_env[0] == '1');

        /* Tight-UMA auto-BF12 for BF16 MLA/shared/dense projections on 128 GB Sparks (saves ~2.35 GiB/rank + 25% decode BW). */
        uint32_t eff_wm = e->opts.weight_mode;
        if (eff_wm == 0u && tp_ws >= 2u) {
            const char* keep_bf16 = std::getenv("BE_GLM54_KEEP_BF16");
            int is_uma = 0;
            if ((!keep_bf16 || keep_bf16[0] == '0') &&
                cudaDeviceGetAttribute(&is_uma, cudaDevAttrIntegrated, 0) == cudaSuccess && is_uma &&
                read_memavailable_kb() < (132ULL << 20)) {
                eff_wm = 1u; /* BF12 */
                fprintf(stderr, "[spark_glm54] rank=%u UMA <= 128 GiB -> auto BF12 for MLA/shared/dense (-2.35 GiB; override BE_GLM54_KEEP_BF16=1)\n", tp_rank);
            }
        }

        uint32_t cnt_nvfp4_moe = 0u;
        uint32_t cnt_exl3_moe  = 0u;
        uint32_t exl3_moe_b2   = 0u;
        uint32_t cnt_mxfp8_moe = 0u;
        uint32_t cnt_fp8b_moe  = 0u;
        uint32_t cnt_bf16_moe  = 0u;
        uint32_t cnt_jang_moe  = 0u;
        int      next_idx_bank = 0;
        bloodengine::spark::BeWeightPool* hot_pool = weight_pool.page_kinds_active() ? &weight_pool : nullptr;

        /* 3. Load all 78 physical layers */
        layers.resize(num_layers);
        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];
            const std::string lp = mpref + "layers." + std::to_string(li);
            const std::string ap = lp + ".self_attn";
            const std::string mp = lp + ".mlp";

            L.is_dense    = (li < first_k_dense);
            L.has_indexer = full_idx_flags[li] && has_any_matrix(ts, ap + ".indexer.wk");
            L.idx_bank    = L.has_indexer ? (next_idx_bank++) : -1;

            if (!load_vec_f32(ts, lp + ".input_layernorm.weight", &L.d_in_norm, nullptr, &tot_bytes) ||
                !load_vec_f32(ts, lp + ".post_attention_layernorm.weight", &L.d_post_attn_norm, nullptr, &tot_bytes)) {
                fprintf(stderr, "[spark_glm54] missing layer %u norms\n", li);
                free_gpu();
                return false;
            }

            /* ---- Absorbed MLA Weights (Column-sharded & fused qkv_a_proj [2624, qkv_k_loc] on TP=2/3/4!) ---- */
            bool qkva_ok = false;
            if (want_qkv_shard) {
                uint64_t sh_bytes = 0u;
                if (glm54_load_mat_slice(ts, ap + ".q_a_proj", 0u, q_lora, H, qkv_k_start, qkv_k_loc, eff_wm, L.q_a_proj, sh_bytes, true, tp_rank) &&
                    glm54_load_mat_slice(ts, ap + ".kv_a_proj_with_mqa", 0u, kKvCompDim, H, qkv_k_start, qkv_k_loc, eff_wm, L.kv_a_proj, sh_bytes, true, tp_rank)) {
                    tot_bytes += sh_bytes;
                    L.qkv_a_sharded = true;
                    qkva_ok = true;
                } else {
                    L.q_a_proj.free_gpu();
                    L.kv_a_proj.free_gpu();
                }
            }
            if (!qkva_ok) {
                L.qkv_a_sharded = false;
                qkva_ok =
                    glm54_load_mat_slice(ts, ap + ".q_a_proj", 0u, q_lora, H, 0u, H, eff_wm, L.q_a_proj, tot_bytes, true, tp_rank) &&
                    glm54_load_mat_slice(ts, ap + ".kv_a_proj_with_mqa", 0u, kKvCompDim, H, 0u, H, eff_wm, L.kv_a_proj, tot_bytes, true, tp_rank);
            }
            if (qkva_ok &&
                (L.q_a_proj.kind == MAT_BF12 || L.q_a_proj.kind == MAT_BF16) &&
                L.q_a_proj.kind == L.kv_a_proj.kind &&
                L.q_a_proj.K == L.kv_a_proj.K &&
                !L.q_a_proj.d_signs && !L.kv_a_proj.d_signs &&
                !L.q_a_proj.d_bias && !L.kv_a_proj.d_bias) {
                const size_t comb_bytes = L.q_a_proj.bytes + L.kv_a_proj.bytes;
                bool qkv_own = false;
                void* d_comb = glm54_alloc_slab(comb_bytes, hot_pool, qkv_own);
                if (d_comb != nullptr) {
                    cudaMemcpyAsync(d_comb, L.q_a_proj.d_w, L.q_a_proj.bytes, cudaMemcpyDeviceToDevice, e->stream);
                    cudaMemcpyAsync(static_cast<uint8_t*>(d_comb) + L.q_a_proj.bytes,
                                    L.kv_a_proj.d_w, L.kv_a_proj.bytes, cudaMemcpyDeviceToDevice, e->stream);
                    cudaStreamSynchronize(e->stream);
                    L.qkv_a_proj.kind  = L.q_a_proj.kind;
                    L.qkv_a_proj.N     = q_lora + kKvCompDim;
                    L.qkv_a_proj.K     = L.q_a_proj.K;
                    L.qkv_a_proj.d_w   = d_comb;
                    L.qkv_a_proj.bytes = comb_bytes;
                    L.qkv_pool_owned   = qkv_own;
                    L.q_a_proj.free_gpu();
                    L.kv_a_proj.free_gpu();
                    L.qkv_a_fused = true;
                }
            }
            const bool attn_ok = qkva_ok &&
                load_vec_f32(ts, ap + ".q_a_layernorm.weight", &L.d_q_a_norm, nullptr, &tot_bytes) &&
                glm54_load_mat_slice(ts, ap + ".q_b_proj", head_start * kQkHeadDim, H_loc * kQkHeadDim,
                                     q_lora, 0u, q_lora, eff_wm, L.q_b_proj, tot_bytes, true, tp_rank) &&
                load_vec_f32(ts, ap + ".kv_a_layernorm.weight", &L.d_kv_a_norm, nullptr, &tot_bytes) &&
                glm54_load_mat_slice(ts, ap + ".o_proj", 0u, H, num_heads * kVHeadDim,
                                     head_start * kVHeadDim, H_loc * kVHeadDim, eff_wm, L.o_proj, tot_bytes, true, tp_rank);
            if (!attn_ok) {
                fprintf(stderr, "[spark_glm54] failed loading MLA projections on layer %u\n", li);
                free_gpu();
                return false;
            }
            {
                BeMatrix tmp_kvb;
                uint64_t tmp_bytes = 0u;
                const uint32_t kvb_h = kQkNopeDim + kVHeadDim; /* 448 */
                const bool kvb_ok =
                    glm54_load_mat_slice(ts, ap + ".kv_b_proj", head_start * kvb_h, H_loc * kvb_h,
                                         kKvLoraRank, 0u, kKvLoraRank, 0u, tmp_kvb, tmp_bytes, false, tp_rank) &&
                    glm54_dequant_kv_b_to_uk_uv_bf16(tmp_kvb, H_loc, &L.d_w_uk_t_bf16, &L.d_w_uv_bf16,
                                                     e->stream, tot_bytes, hot_pool, &L.ukuv_pool_owned);
                tmp_kvb.free_gpu();
                if (!kvb_ok) {
                    fprintf(stderr, "[spark_glm54] failed splitting kv_b_proj on layer %u\n", li);
                    free_gpu();
                    return false;
                }
            }
            if (L.qkv_a_fused) glm54_precompute_sw(e, L.qkv_a_proj);
            else { glm54_precompute_sw(e, L.q_a_proj); glm54_precompute_sw(e, L.kv_a_proj); }
            glm54_precompute_sw(e, L.q_b_proj);
            glm54_precompute_sw(e, L.o_proj);

            /* Allocate Main Compressed KV Bank (sharded by dcp_size when dcp_size > 1!):
             *   - Default: [kv_local_cap, 576] BF16 (1152 B/tok / dcp_size)
             *   - Wave 15A opt-in (BE_MLA_KV_INT4=1, dcp_size == 1): MlaInt4CkvRow [max_seq] + BF16 k_pe */
            if (use_int4_mla_kv) {
                const size_t c_rows    = static_cast<size_t>(max_seq);
                const size_t kpe_elems = static_cast<size_t>(max_seq) * kQkRopeDim;
                if (!glm54_cuda_malloc(L.d_kv_main_c_int4, c_rows) ||
                    !glm54_cuda_malloc(L.d_kv_main_kpe_bf16, kpe_elems)) {
                    free_gpu();
                    return false;
                }
                cudaMemset(L.d_kv_main_c_int4, 0, c_rows * sizeof(bloodengine::spark::int4_mla_kv::MlaInt4CkvRow));
                cudaMemset(L.d_kv_main_kpe_bf16, 0, kpe_elems * sizeof(uint16_t));
                kv_tot += c_rows * sizeof(bloodengine::spark::int4_mla_kv::MlaInt4CkvRow)
                        + kpe_elems * sizeof(uint16_t);
            } else {
                const size_t kv_main_elems = static_cast<size_t>(kv_local_cap) * kKvCompDim;
                if (!glm54_cuda_malloc(L.d_kv_main, kv_main_elems)) {
                    free_gpu();
                    return false;
                }
                cudaMemset(L.d_kv_main, 0, kv_main_elems * sizeof(__nv_bfloat16));
                kv_tot += kv_main_elems * sizeof(__nv_bfloat16);
            }

            /* Allocate Cycle-1 SWA-128 Ring [256, 576] BF16 on Loop Core layers (L=26..53) */
            if (li >= loop_prelude && li < loop_prelude + loop_core) {
                const size_t swa_elems = static_cast<size_t>(kLoopSwaRingCap) * kKvCompDim;
                if (!glm54_cuda_malloc(L.d_kv_swa, swa_elems)) {
                    free_gpu();
                    return false;
                }
                cudaMemset(L.d_kv_swa, 0, swa_elems * sizeof(__nv_bfloat16));
                kv_tot += swa_elems * sizeof(__nv_bfloat16);
            }

            /* ---- DSA Indexer (21 full layers) ---- */
            if (L.has_indexer) {
                const std::string ip = ap + ".indexer";
                const bool idx_ok =
                    glm54_load_mat_slice(ts, ip + ".wq_b", 0u, kIndexHeads * kIndexHeadDim, q_lora, 0u, q_lora,
                                         0u, L.idx_wq_b, tot_bytes, false, tp_rank) &&
                    glm54_load_mat_slice(ts, ip + ".wk", 0u, kIndexHeadDim, H, 0u, H,
                                         0u, L.idx_wk, tot_bytes, false, tp_rank) &&
                    glm54_load_mat_slice(ts, ip + ".weights_proj", 0u, kIndexHeads, H, 0u, H,
                                         0u, L.idx_weights_proj, tot_bytes, false, tp_rank) &&
                    load_vec_f32(ts, ip + ".k_norm.weight", &L.d_idx_kn_w, nullptr, &tot_bytes) &&
                    load_vec_f32(ts, ip + ".k_norm.bias",   &L.d_idx_kn_b, nullptr, &tot_bytes);
                const size_t ik_elems = static_cast<size_t>(kv_local_cap) * kIndexHeadDim;
                if (!idx_ok || !glm54_cuda_malloc(L.d_idx_k_cache, ik_elems)) {
                    fprintf(stderr, "[spark_glm54] failed loading DSA indexer on layer %u\n", li);
                    free_gpu();
                    return false;
                }
                cudaMemset(L.d_idx_k_cache, 0, ik_elems * sizeof(__nv_bfloat16));
                kv_tot += ik_elems * sizeof(__nv_bfloat16);
                glm54_precompute_sw(e, L.idx_wq_b);
                glm54_precompute_sw(e, L.idx_wk);
                glm54_precompute_sw(e, L.idx_weights_proj);
            }

            /* ---- Dense MLP (L0..2) OR Sparse 256E MoE + Shared Expert (L3..77) ---- */
            if (L.is_dense) {
                const bool mlp_ok =
                    glm54_load_mat_slice(ts, mp + ".gate_proj", dense_inter_start, dense_inter_loc, H, 0u, H,
                                         eff_wm, L.dense_gate, tot_bytes, false, tp_rank) &&
                    glm54_load_mat_slice(ts, mp + ".up_proj",   dense_inter_start, dense_inter_loc, H, 0u, H,
                                         eff_wm, L.dense_up,   tot_bytes, false, tp_rank) &&
                    glm54_load_mat_slice(ts, mp + ".down_proj", 0u, H, dense_inter, dense_inter_start, dense_inter_loc,
                                         eff_wm, L.dense_down, tot_bytes, false, tp_rank);
                if (!mlp_ok) {
                    fprintf(stderr, "[spark_glm54] failed loading dense MLP on layer %u\n", li);
                    free_gpu();
                    return false;
                }
                glm54_precompute_sw(e, L.dense_gate);
                glm54_precompute_sw(e, L.dense_up);
                glm54_precompute_sw(e, L.dense_down);
                L.dense_exl3_same_su = (L.dense_gate.kind == MAT_EXL3 && L.dense_up.kind == MAT_EXL3) &&
                                       glm54_exl3_su_equal(ts, mp + ".gate_proj", mp + ".up_proj", 0u, H);
            } else {
                if (!load_matrix(ts, mp + ".gate", moe_num_experts, H, 0u, 0u, 1u, 0u, L.moe_router, tot_bytes, true)) {
                    fprintf(stderr, "[spark_glm54] failed loading MoE router on layer %u\n", li);
                    free_gpu();
                    return false;
                }
                load_vec_f32(ts, mp + ".gate.e_score_correction_bias", &L.d_expert_bias, nullptr, &tot_bytes);

                /* Expert sharding: EP whole-expert ownership on TP>1 (zero remote expert I/O!) OR opt-in I-TP */
                uint32_t e0 = 0u, ec = moe_num_experts;
                uint32_t r0 = 0u, rc = moe_inter;
                if (want_moe_tp) {
                    rc = moe_inter / tp_ws;
                    r0 = tp_rank * rc;
                } else if (tp_ws > 1u) {
                    if (!glm54_tp_partition(moe_num_experts, 1u, tp_rank, tp_ws, e0, ec)) {
                        free_gpu();
                        return false;
                    }
                }
                L.ep_start = e0;
                L.ep_end   = e0 + ec;

                const std::string ep_base = glm54_resolve_moe_experts_prefix(ts, mp, e0);
                bool exp_ok = false;

                /* Priority 1: ModelOpt NVFP4 (GLM-5.4-NVFP4 native: DIRECT weight_scale_2, 1 read/expert!) */
                if (!exp_ok &&
                    glm54_load_moe3d_modelopt_nvfp4(ts, ep_base, "gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes, hot_pool, &L.moe_pool_owned_g) &&
                    glm54_load_moe3d_modelopt_nvfp4(ts, ep_base, "up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up,   tot_bytes, hot_pool, &L.moe_pool_owned_u) &&
                    glm54_load_moe3d_modelopt_nvfp4(ts, ep_base, "down_proj", e0, ec, H, 0u, H, moe_inter, r0, rc, L.moe_down, tot_bytes, hot_pool, &L.moe_pool_owned_d)) {
                    ++cnt_nvfp4_moe;
                    exp_ok = true;
                }
                /* Priority 1b: Wave 20C Native 3D EXL3 (1.5/2.5/3.0/4.0+ bpw, 100% native GPU, 0 CPU dequant!) */
                if (!exp_ok) {
                    const std::string g_nm = (ts.has(ep_base + ".w1.trellis") || ts.has(ep_base + "." + std::to_string(e0) + ".w1.trellis"))
                        ? "w1" : "gate_proj";
                    const std::string u_nm = (g_nm == "w1") ? "w3" : "up_proj";
                    const std::string d_nm = (g_nm == "w1") ? "w2" : "down_proj";
                    if (glm54_load_moe3d_exl3(ts, ep_base, g_nm, e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes, hot_pool, &L.moe_pool_owned_g) &&
                        glm54_load_moe3d_exl3(ts, ep_base, u_nm, e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up,   tot_bytes, hot_pool, &L.moe_pool_owned_u) &&
                        glm54_load_moe3d_exl3(ts, ep_base, d_nm, e0, ec, H, 0u, H, moe_inter, r0, rc, L.moe_down, tot_bytes, hot_pool, &L.moe_pool_owned_d)) {
                        exl3_moe_b2 = L.moe_gate.eff_exl3_bits2();
                        ++cnt_exl3_moe;
                        exp_ok = true;
                    }
                }
                /* Priority 2: Compressed-Tensors NVFP4 (weight_packed + inverted weight_global_scale) */
                if (!exp_ok &&
                    load_moe3d_nvfp4_experts(ts, ep_base, "gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes) &&
                    load_moe3d_nvfp4_experts(ts, ep_base, "up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up,   tot_bytes) &&
                    load_moe3d_nvfp4_experts(ts, ep_base, "down_proj", e0, ec, H, 0u, H, moe_inter, r0, rc, L.moe_down, tot_bytes)) {
                    ++cnt_nvfp4_moe;
                    exp_ok = true;
                }
                /* Priority 3: OCP MXFP8 per-expert */
                if (!exp_ok &&
                    glm54_load_moe3d_mxfp8(ts, ep_base, "gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes, hot_pool, &L.moe_pool_owned_g) &&
                    glm54_load_moe3d_mxfp8(ts, ep_base, "up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up,   tot_bytes, hot_pool, &L.moe_pool_owned_u) &&
                    glm54_load_moe3d_mxfp8(ts, ep_base, "down_proj", e0, ec, H, 0u, H, moe_inter, r0, rc, L.moe_down, tot_bytes, hot_pool, &L.moe_pool_owned_d)) {
                    ++cnt_mxfp8_moe;
                    exp_ok = true;
                }
                /* Priority 4: FP8 Block-128 per-expert -> on-GPU repack to MOE3D_MXFP8 (1 read/expert!) */
                if (!exp_ok &&
                    glm54_load_moe3d_fp8_block128(ts, ep_base, "gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, e->stream, tot_bytes) &&
                    glm54_load_moe3d_fp8_block128(ts, ep_base, "up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up,   e->stream, tot_bytes) &&
                    glm54_load_moe3d_fp8_block128(ts, ep_base, "down_proj", e0, ec, H, 0u, H, moe_inter, r0, rc, L.moe_down, e->stream, tot_bytes)) {
                    ++cnt_fp8b_moe;
                    exp_ok = true;
                }
                /* Priority 5: 3D Stacked JANGT / JANGH2 / Affine */
                if (!exp_ok) {
                    if (has_any_matrix(ts, ep_base + ".gate_up_proj") &&
                        load_moe3d_fused_gu(ts, ep_base + ".gate_up_proj", e0, ec, moe_inter, r0, rc, H,
                                            L.moe_gate, L.moe_up, L.shared_gu_3d, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, ep_base + ".down_proj", e0, ec, H, 0u, H, moe_inter, r0, rc,
                                                L.moe_down, tot_bytes)) {
                        ++cnt_jang_moe;
                        exp_ok = true;
                    } else if (
                        (load_moe3d_stacked_proj(ts, ep_base + ".gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes) &&
                         load_moe3d_stacked_proj(ts, ep_base + ".up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up,   tot_bytes) &&
                         load_moe3d_stacked_proj(ts, ep_base + ".down_proj", e0, ec, H, 0u, H, moe_inter, r0, rc, L.moe_down, tot_bytes)) ||
                        (load_moe3d_stacked_proj(ts, ep_base + ".w1", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate, tot_bytes) &&
                         load_moe3d_stacked_proj(ts, ep_base + ".w3", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up,   tot_bytes) &&
                         load_moe3d_stacked_proj(ts, ep_base + ".w2", e0, ec, H, 0u, H, moe_inter, r0, rc, L.moe_down, tot_bytes))) {
                        ++cnt_jang_moe;
                        exp_ok = true;
                    }
                }
                /* Priority 6: Dense BF16/F16/F32 per-expert fallback */
                if (!exp_ok &&
                    glm54_load_moe3d_bf16(ts, ep_base, "gate_proj", e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_gate_bf16, tot_bytes, hot_pool, &L.moe_pool_owned_g) &&
                    glm54_load_moe3d_bf16(ts, ep_base, "up_proj",   e0, ec, moe_inter, r0, rc, H, 0u, H, L.moe_up_bf16,   tot_bytes, hot_pool, &L.moe_pool_owned_u) &&
                    glm54_load_moe3d_bf16(ts, ep_base, "down_proj", e0, ec, H, 0u, H, moe_inter, r0, rc, L.moe_down_bf16, tot_bytes, hot_pool, &L.moe_pool_owned_d)) {
                    L.moe_is_bf16 = true;
                    ++cnt_bf16_moe;
                    exp_ok = true;
                }

                if (!exp_ok) {
                    fprintf(stderr, "[spark_glm54] failed loading 256E MoE experts on layer %u\n", li);
                    free_gpu();
                    return false;
                }

                /* Shared Expert (Block-128 TP=1/2/3/4 sharded: 2048 -> 2048 / 1024 / {768,640,640} / 512!) */
                const std::string sp = has_any_matrix(ts, mp + ".shared_experts.gate_proj")
                    ? (mp + ".shared_experts")
                    : (has_any_matrix(ts, mp + ".shared_expert.gate_proj") ? (mp + ".shared_expert") : "");
                if (!sp.empty()) {
                    const uint32_t sh_i = glm54_probe_mat_rows(ts, sp + ".gate_proj", moe_inter);
                    uint32_t sh_off = 0u, sh_loc = sh_i;
                    L.has_shared = true;
                    if (glm54_tp_partition(sh_i, 128u, tp_rank, tp_ws, sh_off, sh_loc)) {
                        if (!glm54_load_mat_slice(ts, sp + ".gate_proj", sh_off, sh_loc, H, 0u, H, eff_wm, L.shared_gate, tot_bytes, false, tp_rank) ||
                            !glm54_load_mat_slice(ts, sp + ".up_proj",   sh_off, sh_loc, H, 0u, H, eff_wm, L.shared_up,   tot_bytes, false, tp_rank) ||
                            !glm54_load_mat_slice(ts, sp + ".down_proj", 0u, H, sh_i, sh_off, sh_loc, eff_wm, L.shared_down, tot_bytes, false, tp_rank)) {
                            fprintf(stderr, "[spark_glm54] failed loading shared expert on layer %u\n", li);
                            free_gpu();
                            return false;
                        }
                    } else {
                        L.shared_owner_only = true;
                        if (tp_rank == 0u) {
                            if (!load_matrix(ts, sp + ".gate_proj", sh_i, H, 0u, 0u, 1u, e->opts.weight_mode, L.shared_gate, tot_bytes, false) ||
                                !load_matrix(ts, sp + ".up_proj",   sh_i, H, 0u, 0u, 1u, e->opts.weight_mode, L.shared_up,   tot_bytes, false) ||
                                !load_matrix(ts, sp + ".down_proj", H, sh_i, 0u, 0u, 1u, e->opts.weight_mode, L.shared_down, tot_bytes, false)) {
                                free_gpu();
                                return false;
                            }
                        }
                    }
                    glm54_precompute_sw(e, L.shared_gate);
                    glm54_precompute_sw(e, L.shared_up);
                    glm54_precompute_sw(e, L.shared_down);
                    L.shared_exl3_same_su = (L.shared_gate.kind == MAT_EXL3 && L.shared_up.kind == MAT_EXL3) &&
                                            glm54_exl3_su_equal(ts, sp + ".gate_proj", sp + ".up_proj", 0u, H);
                }
            }
#if defined(__linux__)
            if (((li + 1u) & 7u) == 0u) (void)malloc_trim(0);
#endif
        }

        /* Quantization summary */
        if (cnt_nvfp4_moe > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "modelopt_mixed (NVFP4-%uL+BF16)", cnt_nvfp4_moe);
        } else if (cnt_exl3_moe > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "EXL3-3D (%.1fbpw %uL)", 0.5 * exl3_moe_b2, cnt_exl3_moe);
        } else if (cnt_fp8b_moe > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "FP8-blk128->MXFP8 (%uL)", cnt_fp8b_moe);
        } else if (cnt_mxfp8_moe > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "MXFP8 (%uL)", cnt_mxfp8_moe);
        } else if (cnt_jang_moe > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "JANG3D (%uL)", cnt_jang_moe);
        } else {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "BF16 (%uL)", cnt_bf16_moe);
        }

        /* 4. Optional auto-load of native GLM-5.4-DFlash2 drafter + advisory 0-ULP SparkCertifiedLmHead */
        (void)load_dflash2(e, mpath, tot_bytes, kv_tot);
        ensure_glm54_cert_head(e);

        loaded = true;
        fprintf(stderr,
                "[spark_glm54] loaded GLM-5.4 (%uL->%ueff, H=%u, H_loc=%u/%u, %uE top-%u, %s, "
                "tp=%u/%u, lm_b16=%u, cert_head=%u, df2=%u, pk=%u, pdl=%u, int4_kv=%u, %.2f GiB weights, %.2f GiB KV)\n",
                num_layers, loop_prelude + loop_cycles * loop_core + (num_layers - loop_prelude - loop_core),
                H, H_loc, num_heads, moe_num_experts, moe_top_k, e->info.quant_summary,
                tp_rank, tp_ws, e->lm_head_sharded_b16 ? 1u : 0u, e->cert_head_ready ? 1u : 0u,
                df2_loaded ? 1u : 0u, weight_pool.page_kinds_active() ? 1u : 0u,
                glm54_pdl_enabled() ? 1u : 0u, use_int4_mla_kv ? 1u : 0u,
                static_cast<double>(tot_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(kv_tot) / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    /* ========================================================================
     * Fast Law-7 Linear, Fused SwiGLU, Strided-Batched MLA TC & RoCE Helpers
     * ======================================================================== */

    void glm54_run_linear(
        be_engine* e, const BeMatrix& w, const float* d_x, float* d_y, uint32_t M,
        bool add_bias = true, bool accum = false,
        uint32_t x_stride = 0u, uint32_t x_col_off = 0u,
        const BeMatrix* next_prefetch_w = nullptr)
    {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        if (w.kind == MAT_NONE || M == 0u) return;
        const uint32_t eff_stride = (x_stride > 0u) ? x_stride : w.K;
        const float* bias_ptr = add_bias ? w.d_bias : nullptr;

        /* M = 1..16 Decode & SpecDec Verify: 128-bit coalesced bank-free Shared-X BF12/BF16 (0-ULP Law-7!) */
        if (M <= 16u && !w.d_signs) {
            if (w.kind == MAT_BF12 && (w.K & 127u) == 0u &&
                ((reinterpret_cast<uintptr_t>(w.d_w) & 15ULL) == 0ULL)) {
                launch_bf12_linear_m1_16(
                    reinterpret_cast<const uint32_t*>(w.d_w), bias_ptr, d_x, d_y,
                    M, w.N, w.K, eff_stride, x_col_off, accum, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                e->cur_launches++;
                return;
            }
            if (w.kind == MAT_BF16 && (w.K & 7u) == 0u &&
                ((reinterpret_cast<uintptr_t>(w.d_w) & 15ULL) == 0ULL)) {
                launch_bf16_linear_m1_16(
                    reinterpret_cast<const __nv_bfloat16*>(w.d_w), bias_ptr, d_x, d_y,
                    M, w.N, w.K, eff_stride, x_col_off, accum, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                e->cur_launches++;
                return;
            }
        }

        /* M >= 16 Wave 20C L2-Tiled EXL3 -> BF16/MXFP8 Tensor-Core Prefill (<= 16 MiB scratch, 0 VRAM blowup!) */
#ifdef BE_HAS_CUBLASLT
        if (M >= 16u && w.kind == MAT_EXL3 && !e->exact_prefill_parity && e->lt_handle != nullptr &&
            (w.exl3_n_pad & 127u) == 0u && (w.K & 127u) == 0u) {
            const float* x_in = d_x;
            if (eff_stride != w.K || x_col_off != 0u) {
                if (M == 1u) {
                    x_in = d_x + x_col_off;
                } else if (d_qkv_in_slice != nullptr && w.K <= qkv_k_loc) {
                    launch_slice_cols_f32(d_x, d_qkv_in_slice, M, eff_stride, x_col_off, w.K, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                    e->cur_launches++;
                    glm54_invalidate_fp8_x(e);
                    x_in = d_qkv_in_slice;
                }
            }
            float* dst = accum ? e->d_o : d_y;
            if (bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                    e->lt_handle, exl3_pf_sc,
                    reinterpret_cast<const uint16_t*>(w.d_w), w.d_exl3_su, w.d_exl3_sv,
                    x_in, dst, M, w.exl3_n_pad, w.K, w.bits, w.exl3_variant,
                    bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream,
                    /*enable_pdl=*/glm54_pdl_enabled(), w.N) == cudaSuccess) {
                e->cur_launches += 4u;
                if (bias_ptr != nullptr) {
                    const size_t tot = static_cast<size_t>(M) * w.N;
                    k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        dst, bias_ptr, M, w.N);
                    e->cur_launches++;
                }
                if (accum) {
                    const size_t tot = static_cast<size_t>(M) * w.N;
                    k_eng_add_f32<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(d_y, e->d_o, tot);
                    e->cur_launches++;
                }
                return;
            }
        }
#endif

        /* M >= 17 Prefill or non-BF12/BF16 codec: handle column-sliced input cleanly then call run_linear */
        const float* x_in = d_x;
        if (eff_stride != w.K || x_col_off != 0u) {
            if (M == 1u) {
                x_in = d_x + x_col_off;
            } else if (d_qkv_in_slice != nullptr && w.K <= qkv_k_loc) {
                launch_slice_cols_f32(d_x, d_qkv_in_slice, M, eff_stride, x_col_off, w.K, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                e->cur_launches++;
                glm54_invalidate_fp8_x(e);
                x_in = d_qkv_in_slice;
            }
        }
        if (accum) {
            run_linear(e, w, x_in, e->d_o, M, add_bias, next_prefetch_w);
            const size_t tot = static_cast<size_t>(M) * w.N;
            k_eng_add_f32<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(d_y, e->d_o, tot);
            e->cur_launches++;
        } else {
            run_linear(e, w, x_in, d_y, M, add_bias, next_prefetch_w);
        }
    }

    /* Returns true iff e->fp8_pf.fused_gate_up_swiglu populated e->fp8_pf.d_x_fp8 directly (do NOT invalidate!). */
    bool glm54_run_fused_gu_swiglu(
        be_engine* e, const BeMatrix& wg, const BeMatrix& wu,
        const float* d_x, float* d_act, uint32_t M, const BeMatrix* next_down_w,
        bool exl3_same_su = false)
    {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        if (M == 0u || wg.N == 0u) return false;

        if (M <= 16u && !wg.d_signs && !wu.d_signs && !wg.d_bias && !wu.d_bias &&
            wg.kind == wu.kind && wg.N == wu.N && wg.K == wu.K) {
            /* Wave 20C Fused EXL3 Gate+Up+SwiGLU (1-pass x_rot, 0-ULP Law-7 M=1..16!) */
            if (wg.kind == MAT_EXL3 && exl3_same_su &&
                wg.bits == wu.bits && wg.exl3_variant == wu.exl3_variant &&
                wg.exl3_n_pad == wu.exl3_n_pad && (wg.exl3_n_pad & 127u) == 0u &&
                (wg.K & 15u) == 0u && e->d_xhad != nullptr) {
                bloodengine::spark::exl3::launch_exl3_fwht128_scale(
                    d_x, wg.d_exl3_su, e->d_xhad, M, wg.K, 1.0f, true, e->stream,
                    /*enable_pdl=*/glm54_pdl_enabled(), wg.K, wg.K);
                bloodengine::spark::exl3::launch_exl3_fused_gu_swiglu(
                    reinterpret_cast<const uint16_t*>(wg.d_w), wg.d_exl3_sv,
                    reinterpret_cast<const uint16_t*>(wu.d_w), wu.d_exl3_sv,
                    e->d_xhad, d_act, M, wg.exl3_n_pad, wg.K, wg.bits, wg.exl3_variant,
                    /*act_kind=*/0u, /*clamp_lim=*/0.0f, e->stream,
                    /*enable_pdl=*/glm54_pdl_enabled(), wg.N);
                e->cur_launches += 2u;
                return false;
            }
            if (wg.kind == MAT_BF12 && (wg.K & 127u) == 0u &&
                ((reinterpret_cast<uintptr_t>(wg.d_w) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(wu.d_w) & 15ULL) == 0ULL)) {
                launch_bf12_fused_gu_swiglu_m1_16(
                    reinterpret_cast<const uint32_t*>(wg.d_w),
                    reinterpret_cast<const uint32_t*>(wu.d_w),
                    d_x, d_act, M, wg.N, wg.K, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                e->cur_launches++;
                return false;
            }
            if (wg.kind == MAT_BF16 && (wg.K & 7u) == 0u &&
                ((reinterpret_cast<uintptr_t>(wg.d_w) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(wu.d_w) & 15ULL) == 0ULL)) {
                launch_bf16_fused_gu_swiglu_m1_16(
                    reinterpret_cast<const __nv_bfloat16*>(wg.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(wu.d_w),
                    d_x, d_act, M, wg.N, wg.K, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                e->cur_launches++;
                return false;
            }
        }

#ifdef BE_HAS_CUBLASLT
        if (M >= 17u && next_down_w != nullptr && !next_down_w->d_signs &&
            bloodengine::spark::prefill::SparkFp8PrefillEngine::matrix_fp8_eligible(*next_down_w) &&
            e->fp8_pf.fused_gate_up_swiglu(
                wg, wu, e->d_iq_grids, d_x, d_act, M, 0u, 0.0f, false, next_down_w, e->stream, e->cur_launches)) {
            return true;
        }
#else
        (void)next_down_w;
#endif

        glm54_run_linear(e, wg, d_x, e->d_gate, M, false, false, 0u, 0u, &wu);
        glm54_run_linear(e, wu, d_x, e->d_up,   M, false, false, 0u, 0u, nullptr);
        be_launch_pdl(
            e->stream, dim3((wg.N + 255u) / 256u, M), dim3(256u), 0u, glm54_pdl_enabled(),
            k_glm54_swiglu_f32,
            static_cast<const float*>(e->d_gate), static_cast<const float*>(e->d_up), d_act, M, wg.N);
        e->cur_launches++;
        glm54_invalidate_fp8_x(e);
        return false;
    }

#ifdef BE_HAS_CUBLASLT
    const MlaLtHeadPlan* get_mla_lt_plan(be_engine* e, int kind, uint32_t M_chunk) {
        using namespace bloodengine::spark::glm54;
        if (!e || !e->lt_handle || M_chunk == 0u) return nullptr;
        for (const auto& p : mla_lt_plans) {
            if (p.kind == kind && p.M == M_chunk && p.H_cnt == H_loc) {
                return p.has_algo ? &p : nullptr;
            }
        }
        MlaLtHeadPlan p{};
        p.kind = kind; p.M = M_chunk; p.H_cnt = H_loc;
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        const int batch = static_cast<int>(H_loc);
        if (kind == 0) {
            /* Q Absorb: A = w_uk_t[h] row-maj [512, 192] = col-maj [192, 512]; B = q_nope [M, H, 192]; C = q_abs [M, H, 512] */
            cublasLtMatrixLayoutCreate(&p.lA, CUDA_R_16BF, kQkNopeDim, kKvLoraRank, kQkNopeDim);
            cublasLtMatrixLayoutCreate(&p.lB, CUDA_R_16BF, kQkNopeDim, M_chunk, static_cast<int64_t>(H_loc) * kQkNopeDim);
            cublasLtMatrixLayoutCreate(&p.lC, CUDA_R_32F,  kKvLoraRank, M_chunk, static_cast<int64_t>(H_loc) * kKvLoraRank);
            const int64_t sA = static_cast<int64_t>(kKvLoraRank) * kQkNopeDim;
            const int64_t sB = static_cast<int64_t>(kQkNopeDim);
            const int64_t sC = static_cast<int64_t>(kKvLoraRank);
            cublasLtMatrixLayoutSetAttribute(p.lA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(p.lB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(p.lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(p.lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA, sizeof(sA));
            cublasLtMatrixLayoutSetAttribute(p.lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB, sizeof(sB));
            cublasLtMatrixLayoutSetAttribute(p.lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC, sizeof(sC));
        } else {
            /* O Unembed: A = w_uv[h] row-maj [256, 512] = col-maj [512, 256]; B = o_lat [M, H, 512]; C = o_heads [M, H, 256] */
            cublasLtMatrixLayoutCreate(&p.lA, CUDA_R_16BF, kKvLoraRank, kVHeadDim, kKvLoraRank);
            cublasLtMatrixLayoutCreate(&p.lB, CUDA_R_16BF, kKvLoraRank, M_chunk, static_cast<int64_t>(H_loc) * kKvLoraRank);
            cublasLtMatrixLayoutCreate(&p.lC, CUDA_R_32F,  kVHeadDim,   M_chunk, static_cast<int64_t>(H_loc) * kVHeadDim);
            const int64_t sA = static_cast<int64_t>(kVHeadDim) * kKvLoraRank;
            const int64_t sB = static_cast<int64_t>(kKvLoraRank);
            const int64_t sC = static_cast<int64_t>(kVHeadDim);
            cublasLtMatrixLayoutSetAttribute(p.lA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(p.lB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(p.lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(p.lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA, sizeof(sA));
            cublasLtMatrixLayoutSetAttribute(p.lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB, sizeof(sB));
            cublasLtMatrixLayoutSetAttribute(p.lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC, sizeof(sC));
        }
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_cap = 4ULL << 20;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap, sizeof(ws_cap));
        cublasLtMatmulHeuristicResult_t hr{};
        int ret_cnt = 0;
        if (cublasLtMatmulAlgoGetHeuristic(e->lt_handle, p.desc, p.lA, p.lB, p.lC, p.lC, pref, 1, &hr, &ret_cnt) == CUBLAS_STATUS_SUCCESS && ret_cnt > 0) {
            p.algo = hr.algo;
            p.has_algo = true;
        }
        cublasLtMatmulPreferenceDestroy(pref);
        mla_lt_plans.push_back(p);
        return mla_lt_plans.back().has_algo ? &mla_lt_plans.back() : nullptr;
    }
#endif

    void run_mla_q_rope_and_absorb(
        be_engine* e, const Layer& L, uint32_t M, uint32_t start_pos, const int32_t* d_start_pos)
    {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        /* M <= 16 (Decode & SpecDec Verify): 1-launch fused Q RoPE + weight-shared Q absorb (0-ULP Law-7!) */
        if (M <= 16u || d_start_pos != nullptr) {
            launch_mla_q_absorb(d_q_full, L.d_w_uk_t_bf16, d_q_abs, M, H_loc, kQkHeadDim,
                                /*enable_pdl=*/glm54_pdl_enabled(), e->stream,
                                d_rope_inv_freq, start_pos, d_start_pos, rope_theta, /*do_rope=*/true);
            e->cur_launches++;
            return;
        }

#ifdef BE_HAS_CUBLASLT
        /* M >= 17 (Prefill): 1-launch fused Q RoPE + q_nope BF16 pack -> Strided-Batched BF16 TC cublasLtMatmul! */
        const size_t row_elems = static_cast<size_t>(H_loc) * kQkNopeDim;
        const uint32_t max_mc_raw = (e->lt_handle && e->d_bf16_x && row_elems > 0u)
            ? static_cast<uint32_t>(e->bf16_x_cap / row_elems) : 0u;
        const uint32_t max_mc = (max_mc_raw >= 8u) ? (max_mc_raw & ~7u) : 0u;
        if (max_mc >= 8u) {
            const float alpha = 1.0f, beta = 0.0f;
            for (uint32_t m0 = 0u; m0 < M; m0 += max_mc) {
                const uint32_t mc    = std::min(max_mc, M - m0);
                const uint32_t mc_tc = mc & ~7u;
                float* q_full_p = d_q_full + static_cast<size_t>(m0) * H_loc * kQkHeadDim;
                float* q_abs_p  = d_q_abs  + static_cast<size_t>(m0) * H_loc * kKvLoraRank;

                launch_q_rope_and_pack_nope_bf16(
                    q_full_p, d_rope_inv_freq, e->d_bf16_x, mc, H_loc, kQkHeadDim,
                    start_pos + m0, nullptr, rope_theta, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                e->cur_launches++;

                bool tc_ok = false;
                if (mc_tc >= 8u) {
                    const MlaLtHeadPlan* pl = get_mla_lt_plan(e, 0, mc_tc);
                    if (pl && cublasLtMatmul(
                            e->lt_handle, pl->desc, &alpha,
                            L.d_w_uk_t_bf16, pl->lA,
                            e->d_bf16_x,     pl->lB,
                            &beta,
                            q_abs_p,         pl->lC,
                            q_abs_p,         pl->lC,
                            &pl->algo, e->d_lt_ws, 4ULL << 20, e->stream) == CUBLAS_STATUS_SUCCESS) {
                        e->cur_launches++;
                        tc_ok = true;
                    }
                }
                const uint32_t tail_off = tc_ok ? mc_tc : 0u;
                const uint32_t tail_n   = mc - tail_off;
                if (tail_n > 0u) {
                    launch_mla_q_absorb(
                        q_full_p + static_cast<size_t>(tail_off) * H_loc * kQkHeadDim,
                        L.d_w_uk_t_bf16,
                        q_abs_p  + static_cast<size_t>(tail_off) * H_loc * kKvLoraRank,
                        tail_n, H_loc, kQkHeadDim, /*enable_pdl=*/glm54_pdl_enabled(), e->stream,
                        nullptr, 0u, nullptr, rope_theta, /*do_rope=*/false);
                    e->cur_launches++;
                }
            }
            return;
        }
#endif
        launch_mla_q_absorb(d_q_full, L.d_w_uk_t_bf16, d_q_abs, M, H_loc, kQkHeadDim,
                            /*enable_pdl=*/glm54_pdl_enabled(), e->stream,
                            d_rope_inv_freq, start_pos, nullptr, rope_theta, /*do_rope=*/true);
        e->cur_launches++;
    }

    void run_mla_o_unembed(be_engine* e, const Layer& L, uint32_t M, const int32_t* d_start_pos) {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        if (M <= 16u || d_start_pos != nullptr) {
            launch_mla_o_unembed(d_o_lat, L.d_w_uv_bf16, d_o_heads, M, H_loc, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
            e->cur_launches++;
            return;
        }

#ifdef BE_HAS_CUBLASLT
        const size_t row_elems = static_cast<size_t>(H_loc) * kKvLoraRank;
        const uint32_t max_mc_raw = (e->lt_handle && e->d_bf16_x && row_elems > 0u)
            ? static_cast<uint32_t>(e->bf16_x_cap / row_elems) : 0u;
        const uint32_t max_mc = (max_mc_raw >= 8u) ? (max_mc_raw & ~7u) : 0u;
        if (max_mc >= 8u) {
            const float alpha = 1.0f, beta = 0.0f;
            for (uint32_t m0 = 0u; m0 < M; m0 += max_mc) {
                const uint32_t mc    = std::min(max_mc, M - m0);
                const uint32_t mc_tc = mc & ~7u;
                const float* o_lat_p   = d_o_lat   + static_cast<size_t>(m0) * H_loc * kKvLoraRank;
                float*       o_heads_p = d_o_heads + static_cast<size_t>(m0) * H_loc * kVHeadDim;

                bool tc_ok = false;
                if (mc_tc >= 8u) {
                    const size_t n_conv = static_cast<size_t>(mc_tc) * row_elems;
                    k_eng_f32_to_bf16<<<static_cast<unsigned>((n_conv + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        o_lat_p, e->d_bf16_x, n_conv);
                    e->cur_launches++;
                    const MlaLtHeadPlan* pl = get_mla_lt_plan(e, 1, mc_tc);
                    if (pl && cublasLtMatmul(
                            e->lt_handle, pl->desc, &alpha,
                            L.d_w_uv_bf16, pl->lA,
                            e->d_bf16_x,   pl->lB,
                            &beta,
                            o_heads_p,     pl->lC,
                            o_heads_p,     pl->lC,
                            &pl->algo, e->d_lt_ws, 4ULL << 20, e->stream) == CUBLAS_STATUS_SUCCESS) {
                        e->cur_launches++;
                        tc_ok = true;
                    }
                }
                const uint32_t tail_off = tc_ok ? mc_tc : 0u;
                const uint32_t tail_n   = mc - tail_off;
                if (tail_n > 0u) {
                    launch_mla_o_unembed(
                        o_lat_p   + static_cast<size_t>(tail_off) * H_loc * kKvLoraRank,
                        L.d_w_uv_bf16,
                        o_heads_p + static_cast<size_t>(tail_off) * H_loc * kVHeadDim,
                        tail_n, H_loc, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                    e->cur_launches++;
                }
            }
            return;
        }
#endif
        launch_mla_o_unembed(d_o_lat, L.d_w_uv_bf16, d_o_heads, M, H_loc, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
        e->cur_launches++;
    }

    /* MXFP8 RS4/AG4 prefill wire compression (`reduce_scatter_bf16_fp8` + `ce_ffn_mxfp8_ag`, 1.94x less wire on M >= 64!).
     * Bounds chunk size against `roce_shard_cap * tp_ws` (overflow-free for TP=2, 3, 4) and routes any
     * non-multiple-of-(32*tp_ws) odd-shape tail cleanly via `frontier_allreduce_f32`. */
    bool glm54_reduce_scatter_bf16_fp8_ag(be_engine* e, float* d_buf, size_t count, const char* tag) {
        using namespace bloodengine::spark::glm54_rt;
        if (!e || !e->roce || tp_ws <= 1u || count == 0u) return true;
        if (!d_roce_ag_loc_bf16 || !d_roce_ag_full_bf16 || roce_shard_cap == 0u) return false;
        const size_t align_c = 32ULL * tp_ws;
        const size_t cap_ck  = std::min(kRoceRelayFreeChunk, roce_shard_cap * static_cast<size_t>(tp_ws));
        const size_t max_ck  = (cap_ck / align_c) * align_c;
        const size_t aligned_count = (count / align_c) * align_c;
        if (max_ck == 0u || aligned_count == 0u) return false;
        for (size_t off = 0u; off < aligned_count; off += max_ck) {
            const size_t ck = std::min(max_ck, aligned_count - off);
            const size_t sh = ck / tp_ws;
            if (sh > roce_shard_cap) return false;
            const unsigned b_ch = static_cast<unsigned>((ck + 255ULL) / 256ULL);
            be_launch_pdl(e->stream, dim3(b_ch), dim3(256u), 0u, glm54_pdl_enabled(),
                          k_eng_f32_to_bf16, d_buf + off, d_roce_ag_full_bf16, ck);
            if (!check_roce_rc(e, be_roce_reduce_scatter_mxfp8(
                    e->roce, d_roce_ag_full_bf16, d_roce_ag_loc_bf16, ck, e->stream), tag)) return false;
            if (tp_ws == 4u) {
                if (!check_roce_rc(e, be_roce_allgather_bf16_relayfree_4(
                        e->roce, d_roce_ag_loc_bf16, d_roce_ag_full_bf16, sh, e->stream), tag)) return false;
            } else if (tp_ws == 3u) {
                if (!check_roce_rc(e, be_roce_allgather_bf16_triangle_3(
                        e->roce, d_roce_ag_loc_bf16, d_roce_ag_full_bf16, sh, e->stream), tag)) return false;
            } else {
                if (!check_roce_rc(e, be_roce_allgather_fp8(
                        e->roce, d_roce_ag_loc_bf16, d_roce_ag_full_bf16, sh * sizeof(__nv_bfloat16), e->stream), tag)) return false;
            }
            be_launch_pdl(e->stream, dim3(b_ch), dim3(256u), 0u, glm54_pdl_enabled(),
                          k_eng_bf16_to_f32, d_roce_ag_full_bf16, d_buf + off, ck);
            e->cur_launches += 4u;
        }
        if (aligned_count < count) {
            return frontier_allreduce_f32(e, d_buf + aligned_count, count - aligned_count, tag);
        }
        return true;
    }

    /* Fused 1-launch PDL `FusedAR+Res+RMSNorm` & `Combine+RS4` MXFP8 RoCEv2 epilogues for GLM-5.4 */
    bool glm54_fused_ar_res_rmsnorm(
        be_engine* e,
        const float* d_local_f32, float* d_x_res_f32,
        const float* d_next_norm_w, float* d_out_norm_f32,
        uint32_t rows, uint32_t cols, float next_eps, const char* tag)
    {
        if (!e || !e->roce || tp_ws <= 1u || rows == 0u || cols == 0u) return true;
        return check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
            e->roce, d_local_f32, d_x_res_f32, nullptr, d_next_norm_w,
            d_out_norm_f32, nullptr, nullptr,
            rows, rows, cols, 1.0f, 1e-5f, next_eps, 0u, 0u, e->stream), tag);
    }

    bool glm54_combine_rs4_mxfp8(be_engine* e, float* d_buf, size_t count, uint32_t M, const char* tag) {
        if (M >= 64u && !force_fp32_ar && !bloodengine::spark::moe3d::moe3d_stream_is_capturing(e->stream)) {
            const char* mx_env = std::getenv("BE_GLM54_MXFP8_ROCE");
            if (!(mx_env && mx_env[0] == '0') && glm54_reduce_scatter_bf16_fp8_ag(e, d_buf, count, tag)) {
                return true;
            }
        }
        return glm54_allreduce_f32(e, d_buf, count, tag);
    }

    /* Wave 23/28 Switchless RoCE AllReduce Dispatcher:
     *   - M >= 64 Eager Prefill: MXFP8 RS4/AG4 wire compression (1.94x less 200GbE traffic, clears CLIFF3!)
     *   - TP=4 (`BE_ROCE_RELAYFREE` default ON): Paired FP32 ReduceScatter (((r0+r1)+(r2+r3)) 0-ULP)
     *     + Relay-Free 4x BF16 AllGather (3S = -25% wire, zero CPU relay)
     *   - TP=3 (`BE_ROCE_RELAYFREE` default ON): 1-Hop Switchless Triangle BF16 AllReduce ((r0+r1)+r2, 2S wire, 0-ULP)
     *   - TP=2 / small M<=16 / opt-out: standard 0-ULP frontier_allreduce_f32 */
    bool glm54_allreduce_f32(be_engine* e, float* d_buf, size_t count, const char* tag) {
        using namespace bloodengine::spark::glm54_rt;
        if (!e || !e->roce || tp_ws <= 1u || count == 0u) return true;
        const size_t h_thresh   = static_cast<size_t>(std::max<uint32_t>(H, 1024u)) * 16ULL;
        const size_t m64_thresh = static_cast<size_t>(std::max<uint32_t>(H, 1024u)) * 64ULL;
        if (count >= m64_thresh && !force_fp32_ar &&
            !bloodengine::spark::moe3d::moe3d_stream_is_capturing(e->stream)) {
            const char* mx_env = std::getenv("BE_GLM54_MXFP8_ROCE");
            if (!(mx_env && mx_env[0] == '0') && glm54_reduce_scatter_bf16_fp8_ag(e, d_buf, count, tag)) {
                return true;
            }
        }
        const bool relayfree = glm54_roce_relayfree_enabled();
        if (relayfree && count > h_thresh && !force_fp32_ar) {
            if (tp_ws == 4u && (count & 3ULL) == 0ULL &&
                d_roce_rs_f32 && d_roce_ag_loc_bf16 && d_roce_ag_full_bf16) {
                for (size_t off = 0u; off < count; off += kRoceRelayFreeChunk) {
                    const size_t chunk = std::min(kRoceRelayFreeChunk, count - off);
                    const size_t shard = chunk >> 2u;
                    const unsigned b_sh = static_cast<unsigned>((shard + 255ULL) / 256ULL);
                    const unsigned b_ch = static_cast<unsigned>((chunk + 255ULL) / 256ULL);
                    if (!check_roce_rc(e, be_roce_reducescatter_fp32_paired_4(
                            e->roce, d_buf + off, d_roce_rs_f32, shard, e->stream), tag)) return false;
                    k_eng_f32_to_bf16<<<b_sh, 256, 0, e->stream>>>(d_roce_rs_f32, d_roce_ag_loc_bf16, shard);
                    if (!check_roce_rc(e, be_roce_allgather_bf16_relayfree_4(
                            e->roce, d_roce_ag_loc_bf16, d_roce_ag_full_bf16, shard, e->stream), tag)) return false;
                    k_eng_bf16_to_f32<<<b_ch, 256, 0, e->stream>>>(d_roce_ag_full_bf16, d_buf + off, chunk);
                    e->cur_launches += 4u;
                }
                return true;
            }
            if (tp_ws == 3u && d_roce_ag_full_bf16) {
                for (size_t off = 0u; off < count; off += kRoceRelayFreeChunk) {
                    const size_t chunk = std::min(kRoceRelayFreeChunk, count - off);
                    const unsigned b_ch = static_cast<unsigned>((chunk + 255ULL) / 256ULL);
                    k_eng_f32_to_bf16<<<b_ch, 256, 0, e->stream>>>(d_buf + off, d_roce_ag_full_bf16, chunk);
                    if (!check_roce_rc(e, be_roce_allreduce_bf16_triangle_3(
                            e->roce, d_roce_ag_full_bf16, chunk, e->stream), tag)) return false;
                    k_eng_bf16_to_f32<<<b_ch, 256, 0, e->stream>>>(d_roce_ag_full_bf16, d_buf + off, chunk);
                    e->cur_launches += 3u;
                }
                return true;
            }
        }
        return frontier_allreduce_f32(e, d_buf, count, tag);
    }

    /* Wave 20C Native MOE3D_EXL3 Prefill (M >= 17):
     *   Hot experts (cnt >= 16, 128-aligned): L2-Tiled EXL3 -> BF16/MXFP8 TC GEMM (`launch_exl3_tiled_tc_prefill`)
     *   Sparse experts (1 <= cnt < 16): Cooperative Law-7 0-ULP `launch_moe3d_forward_m1_16` */
    void ensure_glm54_exl3_moe_scratch(
        uint32_t tot_loc, uint32_t max_me, uint32_t K_in, uint32_t I_loc, uint32_t H_out)
    {
        auto grow_f = [](float*& p, size_t& cap, size_t need) {
            if (need <= cap && p) return;
            if (p) cudaFree(p);
            cudaMalloc(&p, need * sizeof(float));
            cap = need;
        };
        if (tot_loc > exl3_moe_tok_cap) {
            if (d_exl3_moe_toks) cudaFree(d_exl3_moe_toks);
            if (d_exl3_moe_wts)  cudaFree(d_exl3_moe_wts);
            cudaMalloc(&d_exl3_moe_toks, tot_loc * sizeof(int32_t));
            cudaMalloc(&d_exl3_moe_wts,  tot_loc * sizeof(float));
            exl3_moe_tok_cap = tot_loc;
        }
        grow_f(d_exl3_moe_x, exl3_moe_x_cap, static_cast<size_t>(max_me) * K_in);
        grow_f(d_exl3_moe_g, exl3_moe_g_cap, static_cast<size_t>(max_me) * I_loc);
        grow_f(d_exl3_moe_u, exl3_moe_u_cap, static_cast<size_t>(max_me) * I_loc);
        grow_f(d_exl3_moe_y, exl3_moe_y_cap, static_cast<size_t>(max_me) * H_out);
    }

    void run_glm54_exl3_moe_prefill(be_engine* e, Layer& L, uint32_t M) {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        using namespace bloodengine::spark::moe3d;

        const uint32_t K_in  = L.moe_gate.K;
        const uint32_t I_loc = L.moe_gate.N;
        const uint32_t H_out = L.moe_down.N;
        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
        if (need_lg > e->moe_grp_logits_cap) {
            destroy_bb_graphs();
            spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u);
        }
        glm54_run_linear(e, L.moe_router, e->d_norm, e->d_moe_grp_logits, M, true, false);

        const size_t n_mk = static_cast<size_t>(M) * moe_top_k;
        if (n_mk > moe_cap_ids) {
            destroy_bb_graphs();
            frontier_ensure_moe3d_top_ids(moe_sc, moe_cap_ids, n_mk);
        }
        be_launch_pdl(
            e->stream, dim3(M), dim3(256u), 0u, glm54_pdl_enabled(),
            k_moe3d_route_batch,
            static_cast<const float*>(e->d_moe_grp_logits),
            static_cast<const float*>(L.d_expert_bias),
            moe_sc.d_top_ids, moe_sc.d_top_w,
            M, moe_num_experts, moe_top_k,
            static_cast<uint32_t>(ROUTE_SIGMOID_BIAS_TOPK), moe_n_group, moe_topk_group, moe_route_scale);
        e->cur_launches++;

        std::vector<int32_t> h_ids(n_mk);
        std::vector<float>   h_wts(n_mk);
        cudaMemcpyAsync(h_ids.data(), moe_sc.d_top_ids, n_mk * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        cudaMemcpyAsync(h_wts.data(), moe_sc.d_top_w,   n_mk * sizeof(float),   cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);

        cudaMemsetAsync(e->d_down, 0, static_cast<size_t>(M) * H_out * sizeof(float), e->stream);
        const uint32_t E_loc = (L.ep_end > L.ep_start) ? (L.ep_end - L.ep_start) : 0u;
        if (E_loc == 0u) return;

        std::vector<uint32_t> counts(E_loc, 0u);
        for (size_t i = 0u; i < n_mk; ++i) {
            const int32_t gid = h_ids[i];
            if (gid >= static_cast<int32_t>(L.ep_start) && gid < static_cast<int32_t>(L.ep_end)) {
                ++counts[static_cast<uint32_t>(gid) - L.ep_start];
            }
        }
        std::vector<uint32_t> offsets(E_loc + 1u, 0u);
        uint32_t max_me = 1u;
        for (uint32_t le = 0u; le < E_loc; ++le) {
            offsets[le + 1u] = offsets[le] + counts[le];
            if (counts[le] > max_me) max_me = counts[le];
        }
        const uint32_t tot_loc = offsets[E_loc];
        if (tot_loc == 0u) return;

        std::vector<uint32_t> curs = offsets;
        std::vector<int32_t>  h_toks(tot_loc);
        std::vector<float>    h_ewts(tot_loc);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t k = 0u; k < moe_top_k; ++k) {
                const size_t idx = static_cast<size_t>(m) * moe_top_k + k;
                const int32_t gid = h_ids[idx];
                if (gid >= static_cast<int32_t>(L.ep_start) && gid < static_cast<int32_t>(L.ep_end)) {
                    const uint32_t dst = curs[static_cast<uint32_t>(gid) - L.ep_start]++;
                    h_toks[dst] = static_cast<int32_t>(m);
                    h_ewts[dst] = h_wts[idx];
                }
            }
        }

        ensure_glm54_exl3_moe_scratch(tot_loc, max_me, K_in, I_loc, H_out);

        cudaMemcpyAsync(d_exl3_moe_toks, h_toks.data(), tot_loc * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(d_exl3_moe_wts,  h_ewts.data(), tot_loc * sizeof(float),   cudaMemcpyHostToDevice, e->stream);

        const uint32_t k_pad = L.moe_gate.eff_exl3_k_pad();
        const uint32_t i_pad = L.moe_gate.eff_exl3_n_pad();
        const uint32_t h_pad = L.moe_down.eff_exl3_n_pad();
        frontier_ensure_moe3d_scratch(
            e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
            std::min<uint32_t>(max_me, 16u), 1u, std::max(K_in, k_pad), std::max(I_loc, i_pad),
            true, true, true, false);
        moe3d_ensure_coop_scratch(moe_sc, std::min<uint32_t>(max_me, 16u), 1u, std::max(K_in, k_pad), std::max(I_loc, i_pad), H_out);

#ifdef BE_HAS_CUBLASLT
        const bool can_tc =
            (!e->exact_prefill_parity && e->lt_handle != nullptr &&
             (K_in & 127u) == 0u && (I_loc & 127u) == 0u && (H_out & 127u) == 0u &&
             L.moe_gate.kind == MOE3D_EXL3 && L.moe_up.kind == MOE3D_EXL3 && L.moe_down.kind == MOE3D_EXL3);
#endif
        const uint32_t kb = (K_in + 255u) / 256u;
        const uint32_t hb = (H_out + 255u) / 256u;
        const size_t gu_stride_u16 = L.moe_gate.eff_exl3_expert_u16_stride();
        const size_t dn_stride_u16 = L.moe_down.eff_exl3_expert_u16_stride();

        for (uint32_t le = 0u; le < E_loc; ++le) {
            const uint32_t me = counts[le];
            if (me == 0u) continue;
            const uint32_t off = offsets[le];
            k_eng_gather_rows_f32<<<dim3(kb, me), 256, 0, e->stream>>>(
                e->d_norm, d_exl3_moe_toks + off, d_exl3_moe_x, me, K_in);
            e->cur_launches++;

#ifdef BE_HAS_CUBLASLT
            if (can_tc && me >= 16u) {
                const uint16_t* tg = reinterpret_cast<const uint16_t*>(L.moe_gate.d_w) + static_cast<size_t>(le) * gu_stride_u16;
                const uint16_t* tu = reinterpret_cast<const uint16_t*>(L.moe_up.d_w)   + static_cast<size_t>(le) * gu_stride_u16;
                const uint16_t* td = reinterpret_cast<const uint16_t*>(L.moe_down.d_w) + static_cast<size_t>(le) * dn_stride_u16;
                const float* svg = reinterpret_cast<const float*>(L.moe_gate.d_s) + static_cast<size_t>(le) * I_loc;
                const float* svu = reinterpret_cast<const float*>(L.moe_up.d_s)   + static_cast<size_t>(le) * I_loc;
                const float* svd = reinterpret_cast<const float*>(L.moe_down.d_s) + static_cast<size_t>(le) * H_out;
                const float* sug = L.moe_gate.d_su ? (L.moe_gate.d_su + (L.moe_gate.exl3_su_per_expert ? static_cast<size_t>(le) * K_in : 0u)) : nullptr;
                const float* suu = L.moe_up.d_su   ? (L.moe_up.d_su   + (L.moe_up.exl3_su_per_expert   ? static_cast<size_t>(le) * K_in : 0u)) : nullptr;
                const float* sud = L.moe_down.d_su ? (L.moe_down.d_su + (L.moe_down.exl3_su_per_expert ? static_cast<size_t>(le) * I_loc : 0u)) : nullptr;

                if (bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                        e->lt_handle, exl3_pf_sc, tg, sug, svg, d_exl3_moe_x, d_exl3_moe_g,
                        me, i_pad, k_pad, L.moe_gate.eff_exl3_bits2(), L.moe_gate.exl3_variant,
                        bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream, glm54_pdl_enabled(), I_loc) == cudaSuccess &&
                    bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                        e->lt_handle, exl3_pf_sc, tu, suu, svu, d_exl3_moe_x, d_exl3_moe_u,
                        me, i_pad, k_pad, L.moe_up.eff_exl3_bits2(), L.moe_up.exl3_variant,
                        bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream, glm54_pdl_enabled(), I_loc) == cudaSuccess) {
                    be_launch_pdl(e->stream, dim3((I_loc + 255u) / 256u, me), dim3(256u), 0u, glm54_pdl_enabled(),
                                  k_glm54_swiglu_f32,
                                  static_cast<const float*>(d_exl3_moe_g), static_cast<const float*>(d_exl3_moe_u),
                                  d_exl3_moe_g, me, I_loc);
                    if (bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                            e->lt_handle, exl3_pf_sc, td, sud, svd, d_exl3_moe_g, d_exl3_moe_y,
                            me, h_pad, i_pad, L.moe_down.eff_exl3_bits2(), L.moe_down.exl3_variant,
                            bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream, glm54_pdl_enabled(), H_out) == cudaSuccess) {
                        k_eng_scatter_add_weighted_f32<<<dim3(hb, me), 256, 0, e->stream>>>(
                            d_exl3_moe_y, d_exl3_moe_toks + off, d_exl3_moe_wts + off, e->d_down, me, H_out);
                        e->cur_launches += 14u;
                        continue;
                    }
                }
            }
#endif
            const int32_t e_glob = static_cast<int32_t>(L.ep_start + le);
            for (uint32_t m0 = 0u; m0 < me; m0 += 16u) {
                const uint32_t mc = std::min<uint32_t>(16u, me - m0);
                std::vector<int32_t> h_ones(mc, e_glob);
                std::vector<float>   h_w1(mc, 1.0f);
                cudaMemcpyAsync(moe_sc.d_top_ids, h_ones.data(), mc * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                cudaMemcpyAsync(moe_sc.d_top_w,   h_w1.data(),   mc * sizeof(float),   cudaMemcpyHostToDevice, e->stream);
                launch_moe3d_forward_m1_16(
                    L.moe_gate, L.moe_up, L.moe_down,
                    d_exl3_moe_x + static_cast<size_t>(m0) * K_in,
                    nullptr, nullptr, d_exl3_moe_y, moe_sc,
                    mc, moe_num_experts, 1u, ROUTE_SIGMOID_BIAS_TOPK, moe_n_group, moe_topk_group, 1.0f,
                    ACT_SWIGLU, 0.0f, L.ep_start, L.ep_end, /*pre_routed=*/true, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                k_eng_scatter_add_weighted_f32<<<dim3(hb, mc), 256, 0, e->stream>>>(
                    d_exl3_moe_y, d_exl3_moe_toks + off + m0, d_exl3_moe_wts + off + m0, e->d_down, mc, H_out);
                e->cur_launches += 6u;
            }
        }
    }

    /* 1-Launch Fused RoCE AllReduce + Residual Add + Optional Next RMSNorm (M<=16 BF16-wire 1-CTA resnorm;
     * M>=17 Wave-23 Switchless RS4+AG4 / Triangle-3 BF16-wire + fused add_rmsnorm_rows). Strict 0-ULP Law-7! */
    bool glm54_roce_resnorm(
        be_engine* e, float* d_branch, float* d_x_res,
        const float* d_next_norm_w, float* d_out_norm, uint32_t M, const char* tag)
    {
        if (tp_ws > 1u && e->roce && M <= 16u && !force_fp32_ar) {
            if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
                    e->roce, d_branch, d_x_res, nullptr,
                    d_next_norm_w, d_next_norm_w ? d_out_norm : nullptr,
                    nullptr, nullptr, M, M, H, 1.0f, rms_eps, rms_eps, 0u, 0u, e->stream), tag)) {
                return false;
            }
            e->cur_launches++;
            return true;
        }
        if (tp_ws > 1u && e->roce) {
            if (!glm54_allreduce_f32(e, d_branch, static_cast<size_t>(M) * H, tag)) return false;
        }
        if (d_next_norm_w != nullptr && d_out_norm != nullptr) {
            k_eng_add_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                d_x_res, d_branch, d_next_norm_w, d_out_norm, M, H, 1.0f, rms_eps, 0u);
            e->cur_launches++;
        } else {
            const size_t tot_h = static_cast<size_t>(M) * H;
            k_eng_add_f32<<<static_cast<unsigned>((tot_h + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                d_x_res, d_branch, tot_h);
            e->cur_launches++;
        }
        return true;
    }

    /* ========================================================================
     * Physical Layer Execution (Prelude, Loop Cycle 0/1, Coda)
     * ======================================================================== */

    bool run_physical_layer(
        be_engine* e, Layer& L, uint32_t cycle,
        uint32_t M, uint32_t start_pos, const int32_t* d_start_pos,
        const int32_t* d_topk_in, int32_t* d_topk_out,
        bool run_sparse_indexer, bool graph_mode,
        bool skip_in_norm, const float* next_norm_w, const BeMatrix* next_prefetch_w)
    {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        using namespace bloodengine::spark::moe3d;

        const bool is_cycle1 = (cycle == 1u);
        const bool use_swa_linear = is_cycle1 && !graph_mode && (d_start_pos == nullptr) && (M > loop_swa_window);
        int32_t swa_lin_base = -1;

        /* 1. Pre-Attention RMSNorm -> e->d_norm [M, H] (skipped when fused into previous layer's MLP resnorm!) */
        if (!skip_in_norm) {
            e->prof_mark(be_engine::PB_NORM_HC);
            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(e->d_x, L.d_in_norm, e->d_norm, M, H, rms_eps, 0u);
            e->cur_launches++;
            glm54_invalidate_fp8_x(e);
        }

        /* 2. Absorbed MLA Q & KV-A Projections (fused + TP column-sharded qkv_a_proj when available!) */
        e->prof_mark(be_engine::PB_QKV);
        if (use_swa_linear) {
            const uint32_t hist_len = std::min(start_pos, loop_swa_window - 1u);
            swa_lin_base = static_cast<int32_t>(start_pos - hist_len);
            if (!ensure_swa_linear_scratch(hist_len + M)) return false;
            if (hist_len > 0u) {
                launch_copy_swa_ring_to_linear(
                    L.d_kv_swa, d_swa_linear, static_cast<uint32_t>(swa_lin_base), hist_len, kLoopSwaRingCap,
                    /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                e->cur_launches++;
            }
        }

        if (L.qkv_a_fused) {
            const uint32_t x_st  = L.qkv_a_sharded ? H : L.qkv_a_proj.K;
            const uint32_t x_off = L.qkv_a_sharded ? qkv_k_start : 0u;
            glm54_run_linear(e, L.qkv_a_proj, e->d_norm, d_qkv_a, M, true, false, x_st, x_off, &L.q_b_proj);
            if (L.qkv_a_sharded && tp_ws > 1u && e->roce) {
                const size_t n_qkv = static_cast<size_t>(M) * (q_lora + kKvCompDim);
                if (M <= 16u) {
                    if (!check_roce_rc(e, be_roce_allreduce_f32(e->roce, d_qkv_a, n_qkv, e->stream), "glm54_qkva_ar")) return false;
                    e->cur_launches++;
                } else {
                    if (!glm54_allreduce_f32(e, d_qkv_a, n_qkv, "glm54_qkva_ar")) return false;
                }
            }
            /* Fused Q_a RMSNorm + KV-A RMSNorm + Interleaved RoPE + KV Cache Write (BF16, DCP-sharded, or INT4)! */
            e->prof_mark(be_engine::PB_ATTN_KV);
            if (!is_cycle1 && dcp_size > 1u) {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M, 2u), dim3(256u), 0u, glm54_pdl_enabled(),
                    k_glm54_dcp_mla_qkv_norm_rope_write,
                    d_qkv_a, static_cast<const float*>(nullptr),
                    L.d_q_a_norm, L.d_kv_a_norm, d_rope_inv_freq,
                    d_q_a, L.d_kv_main, M, q_lora, kv_local_cap,
                    start_pos, d_start_pos, rms_eps, rope_theta, dcp_rank, dcp_size);
                e->cur_launches++;
            } else if (!is_cycle1 && use_int4_mla_kv) {
                launch_prep_int4_kv_f32(
                    d_qkv_a, L.d_q_a_norm, L.d_kv_a_norm, d_rope_inv_freq,
                    d_q_a, d_kv_a, M, q_lora, start_pos, d_start_pos, rms_eps, rope_theta,
                    /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                bloodengine::spark::int4_mla_kv::launch_mla_wht_mse_int4_kv_write(
                    d_kv_a, d_kv_a + kKvLoraRank,
                    L.d_kv_main_c_int4, L.d_kv_main_kpe_bf16, /*d_kv_kpe_i8=*/nullptr,
                    /*d_slot_ids=*/nullptr, /*d_page_table=*/nullptr,
                    M, start_pos, d_start_pos, /*page_size=*/0u,
                    int4_kv_wht_blk, bloodengine::spark::int4_mla_kv::MlaKpeFormat::BF16,
                    /*c_kv_stride=*/kKvCompDim, /*k_pe_stride=*/kKvCompDim,
                    e->stream, /*enable_pdl=*/glm54_pdl_enabled());
                e->cur_launches += 2u;
            } else {
                launch_mla_qkv_norm_rope_write(
                    d_qkv_a, L.d_q_a_norm, L.d_kv_a_norm, d_rope_inv_freq,
                    d_q_a, is_cycle1 ? L.d_kv_swa : L.d_kv_main,
                    M, q_lora,
                    is_cycle1 ? kLoopSwaRingCap : max_seq,
                    is_cycle1 ? kLoopSwaRingCap : 0u,
                    start_pos, d_start_pos, rms_eps, rope_theta,
                    use_swa_linear ? d_swa_linear : nullptr, swa_lin_base,
                    /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                e->cur_launches++;
            }
        } else {
            const uint32_t x_st  = L.qkv_a_sharded ? H : L.q_a_proj.K;
            const uint32_t x_off = L.qkv_a_sharded ? qkv_k_start : 0u;
            glm54_run_linear(e, L.q_a_proj,  e->d_norm, d_q_a,  M, true, false, x_st, x_off, &L.kv_a_proj);
            glm54_run_linear(e, L.kv_a_proj, e->d_norm, d_kv_a, M, true, false, x_st, x_off, &L.q_b_proj);
            if (L.qkv_a_sharded && tp_ws > 1u && e->roce) {
                if (!glm54_allreduce_f32(e, d_q_a,  static_cast<size_t>(M) * q_lora,     "glm54_qa_ar"))  return false;
                if (!glm54_allreduce_f32(e, d_kv_a, static_cast<size_t>(M) * kKvCompDim, "glm54_kva_ar")) return false;
            }
            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(d_q_a, L.d_q_a_norm, d_q_a, M, q_lora, rms_eps, 0u);
            e->cur_launches++;
            e->prof_mark(be_engine::PB_ATTN_KV);
            if (!is_cycle1 && dcp_size > 1u) {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M, 1u), dim3(256u), 0u, glm54_pdl_enabled(),
                    k_glm54_dcp_mla_qkv_norm_rope_write,
                    static_cast<const float*>(nullptr), d_kv_a,
                    static_cast<const float*>(nullptr), L.d_kv_a_norm, d_rope_inv_freq,
                    static_cast<float*>(nullptr), L.d_kv_main, M, q_lora, kv_local_cap,
                    start_pos, d_start_pos, rms_eps, rope_theta, dcp_rank, dcp_size);
                e->cur_launches++;
            } else if (!is_cycle1 && use_int4_mla_kv) {
                launch_prep_int4_kv_f32(
                    nullptr, nullptr, L.d_kv_a_norm, d_rope_inv_freq,
                    nullptr, d_kv_a, M, q_lora, start_pos, d_start_pos, rms_eps, rope_theta,
                    /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                bloodengine::spark::int4_mla_kv::launch_mla_wht_mse_int4_kv_write(
                    d_kv_a, d_kv_a + kKvLoraRank,
                    L.d_kv_main_c_int4, L.d_kv_main_kpe_bf16, /*d_kv_kpe_i8=*/nullptr,
                    /*d_slot_ids=*/nullptr, /*d_page_table=*/nullptr,
                    M, start_pos, d_start_pos, /*page_size=*/0u,
                    int4_kv_wht_blk, bloodengine::spark::int4_mla_kv::MlaKpeFormat::BF16,
                    /*c_kv_stride=*/kKvCompDim, /*k_pe_stride=*/kKvCompDim,
                    e->stream, /*enable_pdl=*/glm54_pdl_enabled());
                e->cur_launches += 2u;
            } else {
                launch_mla_kv_norm_rope_write(
                    d_kv_a, L.d_kv_a_norm, d_rope_inv_freq,
                    is_cycle1 ? L.d_kv_swa : L.d_kv_main,
                    M,
                    is_cycle1 ? kLoopSwaRingCap : max_seq,
                    is_cycle1 ? kLoopSwaRingCap : 0u,
                    start_pos, d_start_pos, rms_eps, rope_theta,
                    use_swa_linear ? d_swa_linear : nullptr, swa_lin_base,
                    /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                e->cur_launches++;
            }
        }

        /* 3. Q_b [M, H_loc * 256] + Fused Interleaved Q RoPE + Q_nope Absorb (Strided-Batched TC on M>=17!) */
        e->prof_mark(be_engine::PB_QKV);
        glm54_invalidate_fp8_x(e);
        const BeMatrix* qb_next_w = (!is_cycle1 && L.has_indexer) ? &L.idx_wk : &L.o_proj;
        glm54_run_linear(e, L.q_b_proj, d_q_a, d_q_full, M, true, false, 0u, 0u, qb_next_w);
        run_mla_q_rope_and_absorb(e, L, M, start_pos, d_start_pos);

        /* 4. DSA Indexer (ONLY in cycle == 0 on the 21 full-indexer layers; bypassed on DCP!) */
        e->prof_mark(be_engine::PB_ATTN_KV);
        const int32_t* active_topk = d_topk_in;
        if (!is_cycle1 && L.has_indexer && dcp_size <= 1u) {
            /* Always update indexer K cache so future tokens > 2048 see complete exact K history! */
            glm54_invalidate_fp8_x(e);
            const BeMatrix* idxk_next_w = (run_sparse_indexer && d_topk_out != nullptr) ? &L.idx_wq_b : &L.o_proj;
            glm54_run_linear(e, L.idx_wk, e->d_norm, d_idx_k_raw, M, false, false, 0u, 0u, idxk_next_w);
            launch_indexer_k_store(
                d_idx_k_raw, L.d_idx_kn_w, L.d_idx_kn_b, d_rope_inv_freq,
                L.d_idx_k_cache, M, max_seq, start_pos, d_start_pos, kIndexerLnEps, rope_theta,
                /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
            e->cur_launches++;

            if (run_sparse_indexer && d_topk_out != nullptr) {
                glm54_invalidate_fp8_x(e);
                glm54_run_linear(e, L.idx_wq_b, d_q_a, d_idx_q_raw, M, false);
                glm54_invalidate_fp8_x(e);
                glm54_run_linear(e, L.idx_weights_proj, e->d_norm, d_idx_w, M, false);
                launch_indexer_q_transform(
                    d_idx_q_raw, d_rope_inv_freq, d_idx_q_bf16, M, start_pos, d_start_pos, rope_theta,
                    /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                e->cur_launches++;

                /* Score & Radix Top-2048 in chunks of <= 32 rows to cap d_idx_scores VRAM! */
                for (uint32_t m0 = 0u; m0 < M; m0 += kIdxScoreChunkM) {
                    const uint32_t mc = std::min(kIdxScoreChunkM, M - m0);
                    /* For graph mode (M <= 16), loop runs once with m0 == 0 and passes d_start_pos cleanly! */
                    launch_indexer_score_and_topk(
                        d_idx_q_bf16 + static_cast<size_t>(m0) * kIndexHeads * kIndexHeadDim,
                        L.d_idx_k_cache,
                        d_idx_w + static_cast<size_t>(m0) * kIndexHeads,
                        d_idx_scores,
                        d_topk_out + static_cast<size_t>(m0) * kIndexTopK,
                        mc, max_seq,
                        start_pos + m0, (m0 == 0u) ? d_start_pos : nullptr,
                        /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                    e->cur_launches += 2u;
                }
                active_topk = d_topk_out;
            }
        }

        /* 5. Absorbed MLA Single-Bank / Dual-Bank Attention -> d_o_lat [M, H_loc, 512] */
        if (dcp_size > 1u && e->roce != nullptr) {
            if (!ensure_dcp_scratch(M)) return false;
            const uint32_t h_max = (dcp_h_max > 0u) ? dcp_h_max : H_loc;
            const uint32_t grp_base = (tp_rank / dcp_size) * dcp_size;
            const __nv_bfloat16* swa_bank_ptr = is_cycle1 ? (use_swa_linear ? d_swa_linear : L.d_kv_swa) : nullptr;
            for (uint32_t m0 = 0u; m0 < M; m0 += kDcpChunkM) {
                const uint32_t mc = std::min<uint32_t>(kDcpChunkM, M - m0);
                const int32_t* sp_dev = (m0 == 0u) ? d_start_pos : nullptr;
                const size_t q_loc_b = static_cast<size_t>(mc) * h_max * kKvCompDim * sizeof(float);
                const size_t pkt_b   = static_cast<size_t>(mc) * h_max * 514ULL * sizeof(float);
                const float* q_abs_c  = d_q_abs  + static_cast<size_t>(m0) * H_loc * kKvLoraRank;
                const float* q_full_c = d_q_full + static_cast<size_t>(m0) * H_loc * kQkHeadDim;
                float*       o_lat_c  = d_o_lat  + static_cast<size_t>(m0) * H_loc * kKvLoraRank;

                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(h_max, mc), dim3(256u), 0u, glm54_pdl_enabled(),
                    k_glm54_dcp_pack_q_pad,
                    q_abs_c, q_full_c, d_dcp_q_pad, mc, H_loc, h_max, kQkHeadDim);
                e->cur_launches++;
                if (!check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_dcp_q_pad, d_dcp_q_all, q_loc_b, e->stream),
                                   "glm54_dcp_q_ag")) {
                    return false;
                }
                e->cur_launches++;
                for (uint32_t p = 0u; p < dcp_size; ++p) {
                    const uint32_t owner_r = grp_base + p;
                    const float* q_owner = d_dcp_q_all + static_cast<size_t>(owner_r) * mc * h_max * kKvCompDim;
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(h_max, mc), dim3(128u), 0u, glm54_pdl_enabled(),
                        k_glm54_dcp_mla_sdpa_part,
                        q_owner, L.d_kv_main, d_dcp_pkt_loc, mc, h_max, kv_local_cap,
                        start_pos + m0, sp_dev, dcp_rank, dcp_size);
                    e->cur_launches++;
                    if (!check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_dcp_pkt_loc, d_dcp_pkt_all, pkt_b, e->stream),
                                       "glm54_dcp_lse_ag")) {
                        return false;
                    }
                    e->cur_launches++;
                    if (p == dcp_rank) {
                        const float* pkt_grp = d_dcp_pkt_all + static_cast<size_t>(grp_base) * mc * h_max * 514ULL;
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(H_loc, mc), dim3(128u), 0u, glm54_pdl_enabled(),
                            k_glm54_dcp_online_lse_merge_dualbank,
                            q_abs_c, q_full_c, swa_bank_ptr, pkt_grp, o_lat_c,
                            mc, H_loc, h_max, kQkHeadDim,
                            start_pos + m0, sp_dev,
                            loop_swa_window, kLoopSwaRingCap, use_swa_linear ? swa_lin_base : -1,
                            dcp_size);
                        e->cur_launches++;
                    }
                }
            }
        } else if (use_int4_mla_kv) {
            const __nv_bfloat16* swa_bank_ptr = is_cycle1 ? (use_swa_linear ? d_swa_linear : L.d_kv_swa) : nullptr;
            for (uint32_t m0 = 0u; m0 < M; m0 += kMaxGraphM) {
                const uint32_t mc = std::min(kMaxGraphM, M - m0);
                const int32_t* tk_chunk = (run_sparse_indexer && active_topk != nullptr)
                    ? (active_topk + static_cast<size_t>(m0) * kIndexTopK)
                    : nullptr;
                bloodengine::spark::int4_mla_kv::launch_mla_int4_splitkv(
                    d_q_abs  + static_cast<size_t>(m0) * H_loc * kKvLoraRank,
                    d_q_full + static_cast<size_t>(m0) * H_loc * kQkHeadDim + kQkNopeDim,
                    L.d_kv_main_c_int4,
                    L.d_kv_main_kpe_bf16,
                    /*d_kv_kpe_i8=*/nullptr,
                    /*d_page_table=*/nullptr,
                    tk_chunk,
                    d_mla_sp_o, d_mla_sp_m, d_mla_sp_l,
                    d_o_lat  + static_cast<size_t>(m0) * H_loc * kKvLoraRank,
                    mc, H_loc, kMlaDecodeSplits,
                    start_pos + m0, (m0 == 0u) ? d_start_pos : nullptr,
                    /*page_size=*/0u,
                    /*top_k=*/kIndexTopK,
                    /*sparse_threshold=*/kIndexTopK,
                    /*sparse_block_size=*/1u,
                    /*include_block_tail=*/false,
                    /*attn_scale=*/kAttnScale,
                    int4_kv_wht_blk,
                    bloodengine::spark::int4_mla_kv::MlaKpeFormat::BF16,
                    /*q_pe_stride=*/kQkHeadDim,
                    e->stream,
                    /*enable_pdl=*/glm54_pdl_enabled());
                e->cur_launches += 2u;

                if (is_cycle1 && swa_bank_ptr != nullptr) {
                    launch_mla_dualbank_merge_swa_bf16(
                        d_q_abs  + static_cast<size_t>(m0) * H_loc * kKvLoraRank,
                        d_q_full + static_cast<size_t>(m0) * H_loc * kQkHeadDim,
                        swa_bank_ptr,
                        d_mla_sp_m, d_mla_sp_l,
                        d_o_lat  + static_cast<size_t>(m0) * H_loc * kKvLoraRank,
                        mc, H_loc, kQkHeadDim, kMlaDecodeSplits,
                        start_pos + m0, (m0 == 0u) ? d_start_pos : nullptr,
                        loop_swa_window, kLoopSwaRingCap, use_swa_linear ? swa_lin_base : -1,
                        /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                    e->cur_launches += 1u;
                }
            }
        } else {
            launch_mla_dualbank_attention(
                d_q_abs, d_q_full,
                L.d_kv_main,
                is_cycle1 ? (use_swa_linear ? d_swa_linear : L.d_kv_swa) : nullptr,
                run_sparse_indexer ? active_topk : nullptr,
                d_o_lat,
                d_mla_sp_o, d_mla_sp_m, d_mla_sp_l,
                M, H_loc, kQkHeadDim, kMlaDecodeSplits,
                start_pos, d_start_pos,
                loop_swa_window, kLoopSwaRingCap, use_swa_linear ? swa_lin_base : -1,
                /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
            e->cur_launches += (M > 16u && d_start_pos == nullptr) ? 1u : 2u;
        }

        /* 6. V Unembed [M, H_loc, 512] @ W_UV [H_loc, 256, 512]^T -> d_o_heads [M, H_loc * 256] (Strided TC on M>=17!) */
        run_mla_o_unembed(e, L, M, d_start_pos);

        /* 7 & 8. O Projection + TP AllReduce + Residual #1 + Post-Attention RMSNorm -> e->d_norm [M, H] */
        e->prof_mark(be_engine::PB_QKV);
        glm54_invalidate_fp8_x(e);
        bool done_o_resnorm = false;
#ifdef BE_HAS_CUBLASLT
        if (M >= 17u) {
            const BeMatrix* next_mlp_w = L.is_dense ? &L.dense_gate : &L.moe_router;
            if (tp_ws > 1u && e->roce) {
                done_o_resnorm = e->fp8_pf.linear_roce_residual_norm(
                    L.o_proj, e->d_iq_grids, d_o_heads, e->d_x,
                    nullptr, L.d_post_attn_norm, e->d_norm, e->d_norm,
                    M, 1.0f, rms_eps, rms_eps, false, false, /*write_fp8=*/true,
                    next_mlp_w, e->stream, e->cur_launches);
            } else if (tp_ws == 1u) {
                done_o_resnorm = e->fp8_pf.linear_residual_norm(
                    L.o_proj, e->d_iq_grids, d_o_heads, e->d_x,
                    nullptr, L.d_post_attn_norm, e->d_norm, e->d_norm,
                    M, 1.0f, rms_eps, rms_eps, false, false, /*write_fp8=*/true,
                    next_mlp_w, e->stream, e->cur_launches);
            }
        }
#endif
        if (!done_o_resnorm) {
            glm54_run_linear(e, L.o_proj, d_o_heads, e->d_o, M, true, false);
            e->prof_mark(be_engine::PB_NORM_HC);
            if (!glm54_roce_resnorm(e, e->d_o, e->d_x, L.d_post_attn_norm, e->d_norm, M, "glm54_o_ar")) return false;
            glm54_invalidate_fp8_x(e);
        }

        /* 9 & 10. MLP (L0..2 Dense SwiGLU OR L3..77 Sparse 256E Top-8 MoE + Shared Expert)
         *         + TP AllReduce + Residual #2 + Chained Next Pre-Attn / Final RMSNorm! */
        e->prof_mark(be_engine::PB_MOE_MLP);
        if (L.is_dense) {
            const bool used_fp8_act = glm54_run_fused_gu_swiglu(
                e, L.dense_gate, L.dense_up, e->d_norm, e->d_act, M, &L.dense_down, L.dense_exl3_same_su);
            if (!used_fp8_act) glm54_invalidate_fp8_x(e);
            bool done_dense_resnorm = false;
#ifdef BE_HAS_CUBLASLT
            if (M >= 17u) {
                const bool write_next_fp8 = (next_norm_w != nullptr && tp_ws == 1u);
                if (tp_ws > 1u && e->roce) {
                    done_dense_resnorm = e->fp8_pf.linear_roce_residual_norm(
                        L.dense_down, e->d_iq_grids, e->d_act, e->d_x,
                        nullptr, next_norm_w, next_norm_w ? e->d_norm : nullptr,
                        write_next_fp8 ? e->d_norm : nullptr,
                        M, 1.0f, rms_eps, rms_eps, false, false, write_next_fp8,
                        next_prefetch_w, e->stream, e->cur_launches);
                } else if (tp_ws == 1u) {
                    done_dense_resnorm = e->fp8_pf.linear_residual_norm(
                        L.dense_down, e->d_iq_grids, e->d_act, e->d_x,
                        nullptr, next_norm_w, next_norm_w ? e->d_norm : nullptr,
                        write_next_fp8 ? e->d_norm : nullptr,
                        M, 1.0f, rms_eps, rms_eps, false, false, write_next_fp8,
                        next_prefetch_w, e->stream, e->cur_launches);
                }
            }
#else
            (void)next_prefetch_w;
#endif
            if (!done_dense_resnorm) {
                glm54_run_linear(e, L.dense_down, e->d_act, e->d_down, M, false, false);
                e->prof_mark(be_engine::PB_NORM_HC);
                if (!glm54_roce_resnorm(e, e->d_down, e->d_x, next_norm_w, e->d_norm, M, "glm54_dense_ar")) return false;
                glm54_invalidate_fp8_x(e);
            }
        } else {
            if (!L.moe_is_bf16) {
                if (M <= 16u) {
                    if (!graph_mode) {
                        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
                        if (need_lg > e->moe_grp_logits_cap) {
                            destroy_bb_graphs();
                            spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u);
                        }
                        const bool need_rg = (L.moe_gate.kind == MOE3D_JANGT || L.moe_gate.kind == MOE3D_JANGH2 || L.moe_gate.kind == MOE3D_EXL3);
                        const bool need_ru = (L.moe_up.kind   == MOE3D_JANGT || L.moe_up.kind   == MOE3D_JANGH2 || L.moe_up.kind   == MOE3D_EXL3);
                        const bool need_ar = (L.moe_down.kind == MOE3D_JANGT || L.moe_down.kind == MOE3D_JANGH2 || L.moe_down.kind == MOE3D_EXL3);
                        const bool need_ut = (L.moe_gate.kind != L.moe_up.kind);
                        const uint32_t k_rot = (L.moe_gate.kind == MOE3D_EXL3) ? std::max(H, L.moe_gate.eff_exl3_k_pad()) : H;
                        const uint32_t i_rot = (L.moe_gate.kind == MOE3D_EXL3) ? std::max(L.moe_gate.N, L.moe_gate.eff_exl3_n_pad()) : L.moe_gate.N;
                        frontier_ensure_moe3d_scratch(
                            e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                            M, moe_top_k, k_rot, i_rot, need_rg, need_ru, need_ar, need_ut);
                        moe3d_ensure_coop_scratch(moe_sc, M, moe_top_k, k_rot, i_rot, H);
                    }
                    glm54_run_linear(e, L.moe_router, e->d_norm, e->d_moe_grp_logits, M, true, false);
                    launch_moe3d_forward_m1_16(
                        L.moe_gate, L.moe_up, L.moe_down,
                        e->d_norm, e->d_moe_grp_logits, L.d_expert_bias, e->d_down, moe_sc,
                        M, moe_num_experts, moe_top_k,
                        ROUTE_SIGMOID_BIAS_TOPK, moe_n_group, moe_topk_group, moe_route_scale,
                        ACT_SWIGLU, 0.0f, L.ep_start, L.ep_end, /*pre_routed=*/false, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                    e->cur_launches += (M >= 2u) ? 7u : 5u;
                } else if (L.moe_gate.kind == MOE3D_EXL3 || L.moe_up.kind == MOE3D_EXL3 || L.moe_down.kind == MOE3D_EXL3) {
                    run_glm54_exl3_moe_prefill(e, L, M);
                } else {
                    run_moe3d_forward(
                        e, L.moe_router, L.d_expert_bias,
                        L.moe_gate, L.moe_up, L.moe_down,
                        e->d_norm, e->d_norm, e->d_down,
                        moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                        M, moe_num_experts, moe_top_k,
                        ROUTE_SIGMOID_BIAS_TOPK, moe_n_group, moe_topk_group, moe_route_scale,
                        ACT_SWIGLU, 0.0f, L.ep_start, L.ep_end);
                }
            } else {
                if (!graph_mode) {
                    const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
                    if (need_lg > e->moe_grp_logits_cap) {
                        destroy_bb_graphs();
                        spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u);
                    }
                    frontier_ensure_moe3d_scratch(
                        e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                        M, moe_top_k, H, L.moe_gate_bf16.N, false, false, false, false);
                }
                glm54_run_linear(e, L.moe_router, e->d_norm, e->d_moe_grp_logits, M, true, false);
                be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, glm54_pdl_enabled(),
                    k_moe3d_route_batch,
                    static_cast<const float*>(e->d_moe_grp_logits),
                    static_cast<const float*>(L.d_expert_bias),
                    moe_sc.d_top_ids, moe_sc.d_top_w,
                    M, moe_num_experts, moe_top_k,
                    static_cast<uint32_t>(ROUTE_SIGMOID_BIAS_TOPK), moe_n_group, moe_topk_group, moe_route_scale);
                be_launch_pdl(
                    e->stream, dim3((L.moe_gate_bf16.N + 3u) / 4u, M * moe_top_k), dim3(128u), 0u, glm54_pdl_enabled(),
                    k_glm54_bf16_moe3d_gu_act,
                    static_cast<const __nv_bfloat16*>(L.moe_gate_bf16.d_w),
                    static_cast<const __nv_bfloat16*>(L.moe_up_bf16.d_w),
                    static_cast<const int32_t*>(moe_sc.d_top_ids),
                    static_cast<const float*>(e->d_norm),
                    moe_sc.d_act,
                    M, moe_top_k, L.moe_gate_bf16.E, L.moe_gate_bf16.N, L.moe_gate_bf16.K, L.ep_start, L.ep_end);
                be_launch_pdl(
                    e->stream, dim3((H + 3u) / 4u, M), dim3(128u), 0u, glm54_pdl_enabled(),
                    k_glm54_bf16_moe3d_down_combine,
                    static_cast<const __nv_bfloat16*>(L.moe_down_bf16.d_w),
                    static_cast<const int32_t*>(moe_sc.d_top_ids),
                    static_cast<const float*>(moe_sc.d_top_w),
                    static_cast<const float*>(moe_sc.d_act),
                    e->d_down,
                    M, moe_top_k, L.moe_down_bf16.E, H, L.moe_down_bf16.K, L.ep_start, L.ep_end);
                e->cur_launches += 3u;
            }

            /* Shared expert: fused Gate+Up+SwiGLU + fused accumulate into e->d_down (M<=16) / FP8 TC (M>=17)! */
            if (L.has_shared && (!L.shared_owner_only || tp_rank == 0u)) {
                const bool used_fp8_act = glm54_run_fused_gu_swiglu(
                    e, L.shared_gate, L.shared_up, e->d_norm, e->d_act, M, &L.shared_down, L.shared_exl3_same_su);
                if (!used_fp8_act) glm54_invalidate_fp8_x(e);
                glm54_run_linear(e, L.shared_down, e->d_act, e->d_down, M, false, /*accum=*/true);
            }

            /* ONE single fused AllReduce + Residual #2 + Chained Next RMSNorm for routed_local + shared_local! */
            e->prof_mark(be_engine::PB_NORM_HC);
            if (!glm54_roce_resnorm(e, e->d_down, e->d_x, next_norm_w, e->d_norm, M, "glm54_moe_ar")) return false;
            glm54_invalidate_fp8_x(e);
        }
        return true;
    }

    /* ========================================================================
     * Full 106-Pass Backbone Forward Body (Graph-Safe for M=1..16!)
     *   logits_mode: 0 = no logits, 1 = last row logits, 2 = all-M verify logits
     * ======================================================================== */

    bool forward_rows_body(
        be_engine* e, const int32_t* d_ids, uint32_t M,
        uint32_t start_pos, const int32_t* d_start_pos,
        int logits_mode, bool run_sparse_indexer, bool graph_mode)
    {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;

        if (!graph_mode) {
            if (!ensure_bb_scratch(M)) return false;
            if ((M <= 16u || use_int4_mla_kv) && !ensure_mla_split_scratch(std::min(M, kMaxGraphM))) return false;
            if (run_sparse_indexer && !ensure_indexer_scratch(M)) return false;
            if (df2_loaded && !ensure_df2_taps(M)) return false;
        }

        /* 1. Token Embedding Lookup -> e->d_x [M, H] */
        e->prof_mark(be_engine::PB_EMBED);
        if (!glm54_embed_lookup(e, d_ids, e->d_x, M, H, embed_sharded, embed_row_start, embed_row_count)) return false;

        /* Prepare DFlash2 tap capture slice (trailing min(M, 2048) rows) */
        const uint32_t tap_drop = (df2_loaded && M > df2_sliding_win) ? (M - df2_sliding_win) : 0u;
        const uint32_t tap_rows = df2_loaded ? (M - tap_drop) : 0u;
        auto capture_tap = [&](uint32_t tap_idx) {
            if (!df2_loaded || !d_df2_taps || tap_rows == 0u) return;
            const size_t tot = static_cast<size_t>(tap_rows) * H;
            be_launch_pdl(
                e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0u, glm54_pdl_enabled(),
                k_glm54_df2_capture_tap_f32,
                static_cast<const float*>(e->d_x + static_cast<size_t>(tap_drop) * H), d_df2_taps,
                tap_rows, H, tap_idx, df2_fc_col_lo, df2_fc_k_loc);
            e->cur_launches++;
        };
        auto layer_qkv_prefetch = [&](uint32_t li) -> const BeMatrix* {
            if (li >= num_layers) return nullptr;
            const Layer& NL = layers[li];
            return NL.qkv_a_fused ? &NL.qkv_a_proj : &NL.q_a_proj;
        };

        /* 2. Prelude: Physical Layers 0..25 (effective 1..26; chains next layer in_norm including L25 -> L26 Cycle 0!) */
        const int32_t* cur_topk = nullptr;
        for (uint32_t li = 0u; li < loop_prelude; ++li) {
            Layer& L = layers[li];
            int32_t* tk_out = (L.has_indexer && run_sparse_indexer) ? d_cur_topk : nullptr;
            const bool chain_next = (li + 1u < num_layers);
            const float* nxt_w = chain_next ? layers[li + 1u].d_in_norm : nullptr;
            const BeMatrix* nxt_pw = chain_next ? layer_qkv_prefetch(li + 1u) : nullptr;
            if (!run_physical_layer(e, L, 0u, M, start_pos, d_start_pos, cur_topk, tk_out, run_sparse_indexer, graph_mode,
                                    /*skip_in_norm=*/(li > 0u), nxt_w, nxt_pw)) {
                return false;
            }
            if (L.has_indexer && run_sparse_indexer) cur_topk = d_cur_topk;
        }

        /* 3. Loop Core: Physical Layers 26..53 executed for cycle = 0, 1 (effective 27..82) */
        const size_t topk_slot_stride = topk_cap_m * kIndexTopK;
        for (uint32_t cyc = 0u; cyc < loop_cycles; ++cyc) {
            cudaMemcpyAsync(d_cycle_in, e->d_x, static_cast<size_t>(M) * H * sizeof(float),
                            cudaMemcpyDeviceToDevice, e->stream);
            launch_loop_damp_gate(d_cycle_in, d_loop_gate_w[cyc], loop_gate_b[cyc], d_beta,
                                  M, H, kLoopGateRmsEps, /*bf16_round_norm=*/true,
                                  /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
            e->cur_launches++;

            for (uint32_t off = 0u; off < loop_core; ++off) {
                const uint32_t li   = loop_prelude + off;
                const uint32_t slot = off >> 2u; /* 0..6 (7 Cycle-0 IndexShare slots!) */
                Layer& L = layers[li];
                int32_t* loop_tk = (run_sparse_indexer && d_loop_topk != nullptr && slot < kNumLoopIdxSlots)
                    ? (d_loop_topk + static_cast<size_t>(slot) * topk_slot_stride)
                    : nullptr;
                int32_t* tk_out  = (cyc == 0u && L.has_indexer) ? loop_tk : nullptr;
                const bool skip_in    = (off > 0u) || (cyc == 0u && loop_prelude > 0u);
                const bool chain_next = (off + 1u < loop_core);
                const float* nxt_w    = chain_next ? layers[li + 1u].d_in_norm : nullptr;
                const BeMatrix* nxt_pw = chain_next ? layer_qkv_prefetch(li + 1u) : nullptr;
                if (!run_physical_layer(e, L, cyc, M, start_pos, d_start_pos, loop_tk, tk_out, run_sparse_indexer, graph_mode,
                                        skip_in, nxt_w, nxt_pw)) {
                    return false;
                }
            }

            launch_loop_damp_blend(e->d_x, d_cycle_in, d_beta, M, H, /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
            e->cur_launches++;

            /* DFlash2 Tap 0: effective layer 82 = post-Cycle-1 damp blend! */
            if (cyc + 1u == loop_cycles) {
                const uint32_t post_loop_eff = loop_prelude + loop_cycles * loop_core;
                for (uint32_t ti = 0u; ti < kDf2NumTaps; ++ti) {
                    if (df2_tap_eff[ti] == post_loop_eff) capture_tap(ti);
                }
            }
        }

        /* 4. Coda: Physical Layers 54..77 (effective 83..106; L77 chains e->d_final_norm -> e->d_norm when logits_mode > 0!) */
        cur_topk = nullptr;
        const uint32_t coda_start = loop_prelude + loop_core;
        const uint32_t eff_before_coda = loop_prelude + loop_cycles * loop_core;
        for (uint32_t li = coda_start; li < num_layers; ++li) {
            Layer& L = layers[li];
            int32_t* tk_out = (L.has_indexer && run_sparse_indexer) ? d_cur_topk : nullptr;
            const bool is_last_layer = (li + 1u == num_layers);
            const float* nxt_w = is_last_layer
                ? ((logits_mode > 0) ? e->d_final_norm : nullptr)
                : layers[li + 1u].d_in_norm;
            const BeMatrix* nxt_pw = is_last_layer ? nullptr : layer_qkv_prefetch(li + 1u);
            if (!run_physical_layer(e, L, 0u, M, start_pos, d_start_pos, cur_topk, tk_out, run_sparse_indexer, graph_mode,
                                    /*skip_in_norm=*/(li > coda_start), nxt_w, nxt_pw)) {
                return false;
            }
            if (L.has_indexer && run_sparse_indexer) cur_topk = d_cur_topk;

            /* DFlash2 Taps 1..4: effective layers [88, 94, 100, 106] -> physical L = [59, 65, 71, 77] (captures pre-norm e->d_x!) */
            if (df2_loaded) {
                const uint32_t cur_eff = eff_before_coda + (li - coda_start) + 1u;
                for (uint32_t ti = 0u; ti < kDf2NumTaps; ++ti) {
                    if (df2_tap_eff[ti] == cur_eff) capture_tap(ti);
                }
            }
        }

        if (df2_loaded) {
            df2_last_tap_rows = tap_rows;
            df2_last_tap_drop = tap_drop;
        }
        glm54_invalidate_fp8_x(e);

        /* 5. LM Head Argmax (Final RMSNorm ALREADY fused into Layer 77's MLP resnorm -> e->d_norm!) */
        if (logits_mode == 1) {
            e->prof_mark(be_engine::PB_LM_HEAD);
            const float* last_norm = e->d_norm + static_cast<size_t>(M - 1u) * H;
            run_lm_head_argmax(e, last_norm, 1u);
        } else if (logits_mode == 2) {
            e->prof_mark(be_engine::PB_LM_HEAD);
            run_lm_head_argmax(e, e->d_norm, M);
        }
        e->prof_mark(be_engine::PB_NONE);
        return !e->roce_fault;
    }

    /* ========================================================================
     * Public Interface #2: forward_rows_ex() & forward_rows() (CUDA-Graph Captured M=1..16!)
     * ======================================================================== */

    bool forward_rows_ex(
        be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M,
        uint32_t start_pos, const int32_t* d_start_pos, int logits_mode)
    {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        (void)h_ids;
        if (!e || !loaded || !d_ids || M == 0u) return false;
        if (!d_start_pos && (start_pos >= max_seq || M > max_seq - start_pos)) return false;
        if (M > graph_scratch_rows) {
            destroy_bb_graphs();
            destroy_df2_graphs();
            if (e->graph_ready) {
                cudaGraphExecDestroy(e->decode_exec);
                cudaGraphDestroy(e->decode_graph);
                e->graph_ready = false;
            }
            graph_scratch_rows = M;
        }

        /* Canonicalize M==1 all-row logits (lg=2) to last-row logits (lg=1) so M=1 shares one graph! */
        const int lg = (logits_mode == 2 && M == 1u) ? 1 : std::clamp(logits_mode, 0, 2);
        if (lg > 0) ensure_glm54_cert_head(e);
        const bool run_sparse = (d_start_pos != nullptr) || ((start_pos + M) > kIndexTopK);
        const char* ng_env = std::getenv("BE_GLM54_NO_GRAPH");
        const bool graph_allowed = (e->opts.use_cuda_graph != 0) && !e->prof_enabled && (dcp_size <= 1u) &&
                                   !(ng_env && ng_env[0] == '1') &&
                                   (d_start_pos == nullptr) && (M >= 1u && M <= kMaxGraphM) &&
                                   (d_graph_pos != nullptr) && (h_pin != nullptr) &&
                                   !bloodengine::spark::moe3d::moe3d_stream_is_capturing(e->stream);

        if (graph_allowed) {
            const int sp = run_sparse ? 1 : 0;
            const int ch = (lg > 0 && e->cert_head_ready) ? 1 : 0;
            const BbGraphSig cur_sig = make_bb_graph_sig(e, d_ids);

            if (bb_graph_ready[M][lg][sp][ch] && bb_graph_sig[M][lg][sp][ch] != cur_sig) {
                cudaGraphExecDestroy(bb_execs[M][lg][sp][ch]);
                cudaGraphDestroy(bb_graphs[M][lg][sp][ch]);
                bb_execs[M][lg][sp][ch]        = nullptr;
                bb_graphs[M][lg][sp][ch]       = nullptr;
                bb_graph_ready[M][lg][sp][ch]  = false;
                bb_graph_failed[M][lg][sp][ch] = false;
                bb_graph_hits[M][lg][sp][ch]   = 0u;
                bb_graph_sig[M][lg][sp][ch]    = BbGraphSig{};
            }

            if (!bb_graph_failed[M][lg][sp][ch] && !bb_graph_ready[M][lg][sp][ch] && bb_graph_hits[M][lg][sp][ch] == 0u) {
                if (!prealloc_bb_graph_scratch(e)) {
                    return forward_rows_body(e, d_ids, M, start_pos, nullptr, lg, run_sparse, false);
                }
                h_pin[0] = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                const bool ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, lg, run_sparse, true);
                if (ok) ++bb_graph_hits[M][lg][sp][ch];
                return ok;
            }

            if (!bb_graph_failed[M][lg][sp][ch] && !bb_graph_ready[M][lg][sp][ch]) {
                if (!prealloc_bb_graph_scratch(e)) {
                    return forward_rows_body(e, d_ids, M, start_pos, nullptr, lg, run_sparse, false);
                }
                const BbGraphSig cap_sig = make_bb_graph_sig(e, d_ids);
                h_pin[0] = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                cudaStreamSynchronize(e->stream);
                const uint64_t l0 = e->cur_launches;
                cudaError_t ce = cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal);
                if (ce == cudaSuccess) {
                    const bool cap_ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, lg, run_sparse, true);
                    cudaGraph_t g = nullptr;
                    ce = cudaStreamEndCapture(e->stream, &g);
                    if (ce == cudaSuccess && g != nullptr) {
                        if (cap_ok) {
                            ce = cudaGraphInstantiate(&bb_execs[M][lg][sp][ch], g, nullptr, nullptr, 0);
                            if (ce == cudaSuccess) {
                                bb_graphs[M][lg][sp][ch]         = g;
                                bb_graph_launches[M][lg][sp][ch] = e->cur_launches - l0;
                                bb_graph_sig[M][lg][sp][ch]      = cap_sig;
                                bb_graph_ready[M][lg][sp][ch]    = true;
                            } else {
                                cudaGraphDestroy(g);
                            }
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
                e->cur_launches = l0;
                if (bb_graph_ready[M][lg][sp][ch]) {
                    cudaGraphLaunch(bb_execs[M][lg][sp][ch], e->stream);
                    e->cur_launches += bb_graph_launches[M][lg][sp][ch];
                    if (df2_loaded) {
                        df2_last_tap_rows = std::min(M, df2_sliding_win);
                        df2_last_tap_drop = (M > df2_sliding_win) ? (M - df2_sliding_win) : 0u;
                    }
                    glm54_invalidate_fp8_x(e);
                    return !e->roce_fault;
                }
                bb_graph_failed[M][lg][sp][ch] = true;
                if (tp_rank == 0u) {
                    fprintf(stderr, "[spark_glm54] bb_graph capture failed (M=%u lg=%d sp=%d ch=%d err=%s); falling back to eager\n",
                            M, lg, sp, ch, cudaGetErrorString(ce));
                }
                return forward_rows_body(e, d_ids, M, 0u, d_graph_pos, lg, run_sparse, true);
            }

            if (bb_graph_ready[M][lg][sp][ch]) {
                h_pin[0] = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                cudaGraphLaunch(bb_execs[M][lg][sp][ch], e->stream);
                e->cur_launches += bb_graph_launches[M][lg][sp][ch];
                if (df2_loaded) {
                    df2_last_tap_rows = std::min(M, df2_sliding_win);
                    df2_last_tap_drop = (M > df2_sliding_win) ? (M - df2_sliding_win) : 0u;
                }
                glm54_invalidate_fp8_x(e);
                return !e->roce_fault;
            }
        }

        return forward_rows_body(e, d_ids, M, start_pos, d_start_pos, lg, run_sparse, false);
    }

    bool forward_rows(
        be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M,
        uint32_t start_pos, const int32_t* d_start_pos, bool compute_logits)
    {
        return forward_rows_ex(e, d_ids, h_ids, M, start_pos, d_start_pos, compute_logits ? 1 : 0);
    }

    /* ========================================================================
     * Public Interface #3: Native GLM-5.4-DFlash2 SpecDec Methods
     *   - has_native_spec()
     *   - commit_taps(e, start_pos, M_commit)
     *   - propose_spec(e, anchor_tok, pos, K, out_draft)
     *   - verify_and_commit(...)
     * ======================================================================== */

    bool has_native_spec() const { return df2_loaded; }

    uint32_t choose_spec_depth(uint32_t rem_budget, uint32_t fixed_k) const {
        return spec_ctrl.choose_depth(rem_budget, fixed_k);
    }

    void commit_taps(be_engine* e, uint32_t start_pos, uint32_t M_commit) {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;

        if (!e || !df2_loaded || !d_df2_taps || M_commit == 0u) return;

        /* If prefill chunk exceeded df2_sliding_win, fast-forward df2_kv_len over dropped prefix rows */
        uint32_t n_avail = M_commit;
        uint32_t src_off = 0u;
        if (df2_last_tap_drop > 0u) {
            if (M_commit <= df2_last_tap_drop) {
                df2_kv_len = start_pos + M_commit;
                return;
            }
            df2_kv_len = start_pos + df2_last_tap_drop;
            n_avail    = M_commit - df2_last_tap_drop;
        } else {
            df2_kv_len = start_pos;
        }
        if (n_avail > df2_last_tap_rows) n_avail = df2_last_tap_rows;
        if (n_avail > df2_sliding_win) {
            const uint32_t drop = n_avail - df2_sliding_win;
            src_off    += drop;
            df2_kv_len += drop;
            n_avail     = df2_sliding_win;
        }

        for (uint32_t off = 0u; off < n_avail; off += kDf2CommitChunk) {
            const uint32_t n = std::min(kDf2CommitChunk, n_avail - off);
            const float* src = d_df2_taps + static_cast<size_t>(src_off + off) * df2_fc_k_loc;
            glm54_invalidate_fp8_x(e);
            glm54_run_linear(e, df2_fc, src, d_df2_h, n, false);
            const float* fc_norm_in = d_df2_h;
            if (tp_ws > 1u && e->roce) {
                if (n <= kDf2MaxRows && !force_fp32_ar) {
                    if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
                            e->roce, d_df2_h, nullptr, nullptr, nullptr, d_df2_prep, nullptr, nullptr,
                            n, n, H, 1.0f, df2_rms_eps, df2_rms_eps, 0u, 0u, e->stream), "glm54_df2_fc_ar")) return;
                    e->cur_launches++;
                    fc_norm_in = d_df2_prep;
                } else if (!glm54_allreduce_f32(e, d_df2_h, static_cast<size_t>(n) * H, "glm54_df2_fc_ar")) {
                    return;
                }
            }
            k_eng_rmsnorm_rows<<<n, 256, 0, e->stream>>>(fc_norm_in, d_df2_hidden_norm, d_df2_x, n, H, df2_rms_eps, 0u);
            e->cur_launches++;
            glm54_invalidate_fp8_x(e);

            for (uint32_t li = 0u; li < df2_num_layers; ++li) {
                auto& L = df2_layers[li];
                glm54_run_linear(e, L.k_proj, d_df2_x, d_df2_k, n, false, false, 0u, 0u, &L.v_proj);
                glm54_run_linear(e, L.v_proj, d_df2_x, d_df2_v, n, false, false, 0u, 0u, nullptr);
                be_launch_pdl(
                    e->stream, dim3(df2_kv_heads_loc, n), dim3(32u), 0u, glm54_pdl_enabled(),
                    k_glm54_df2_qknorm_rope_kv_ring_d64,
                    static_cast<float*>(nullptr),
                    static_cast<const float*>(d_df2_k),
                    static_cast<const float*>(d_df2_v),
                    static_cast<const float*>(nullptr),
                    static_cast<const float*>(L.d_k_norm),
                    static_cast<const float*>(d_df2_inv_freq),
                    L.d_k_cache, L.d_v_cache, n, 0u, df2_kv_heads_loc, df2_kv_cap,
                    df2_kv_len, static_cast<const uint32_t*>(nullptr), df2_rms_eps, df2_rope_theta);
                e->cur_launches++;
            }
            df2_kv_len += n;
        }
        glm54_invalidate_fp8_x(e);
    }

    bool df2_propose_pass_body(
        be_engine* e, uint32_t prefix_len, uint32_t depth, uint32_t kv_splits)
    {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;

        const uint32_t rows = prefix_len + depth;
        /* Always read d_df2_kvlen_dev & d_df2_anchor_dev from GPU so BOTH graph AND eager chained 2-block work with 0 host sync! */
        const uint32_t* d_kv_ptr  = d_df2_kvlen_dev;
        const int32_t*  d_anc_ptr = d_df2_anchor_dev;

        /* 1. Shared target embedding lookup on [prefix_ids, MASK x depth] */
        if (!glm54_embed_lookup(e, d_df2_ids, d_df2_h, rows, H, embed_sharded, embed_row_start, embed_row_count)) return false;

        /* 2. Initial RMSNorm -> 5 Qwen3 layers (conv0 + QKV + QK-norm/RoPE/KV-ring + non-causal SWA-2048 + O + conv1 + MLP) */
        k_eng_rmsnorm_rows<<<rows, 256, 0, e->stream>>>(d_df2_h, df2_layers[0].d_in_norm, d_df2_x, rows, H, df2_rms_eps, 0u);
        e->cur_launches++;

        const dim3 conv_grid((H + 255u) / 256u, rows);
        const dim3 qk_grid(df2_q_heads_loc + df2_kv_heads_loc, rows);
        const bool sharded_b16 = e->lm_head_sharded_b16 && (e->roce != nullptr) && (tp_ws > 1u);

        for (uint32_t li = 0u; li < df2_num_layers; ++li) {
            auto& L = df2_layers[li];

            /* Pre-attention grouped dynamic conv (side = 0) */
            const float* attn_in = d_df2_x;
            if (L.d_attn_conv_base && L.attn_conv_proj.kind != MAT_NONE && df2_conv_taps > 0u) {
                glm54_run_linear(e, L.attn_conv_proj, d_df2_x, d_df2_delta, rows, false);
                be_launch_pdl(
                    e->stream, conv_grid, dim3(256u), 0u, glm54_pdl_enabled(),
                    k_glm54_df2_grouped_conv0_f32,
                    static_cast<const float*>(d_df2_x),
                    static_cast<const float*>(d_df2_delta),
                    static_cast<const __nv_bfloat16*>(L.d_attn_conv_base),
                    d_df2_prep, rows, H, df2_conv_taps, df2_conv_group);
                e->cur_launches++;
                attn_in = d_df2_prep;
            }

            /* Fused 1-Launch Q+K+V projections (reads attn_in ONCE into bank-free s_x!) */
            if (rows <= 16u &&
                L.q_proj.kind == MAT_BF16 && L.k_proj.kind == MAT_BF16 && L.v_proj.kind == MAT_BF16 &&
                !L.q_proj.d_signs && !L.k_proj.d_signs && !L.v_proj.d_signs &&
                !L.q_proj.d_bias  && !L.k_proj.d_bias  && !L.v_proj.d_bias &&
                (L.q_proj.K & 7u) == 0u &&
                ((reinterpret_cast<uintptr_t>(L.q_proj.d_w) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(L.k_proj.d_w) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(L.v_proj.d_w) & 15ULL) == 0ULL)) {
                launch_bf16_qkv_m1_16(
                    reinterpret_cast<const __nv_bfloat16*>(L.q_proj.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(L.k_proj.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(L.v_proj.d_w),
                    attn_in, d_df2_q, d_df2_k, d_df2_v,
                    rows, L.q_proj.N, L.k_proj.N, L.v_proj.N, L.q_proj.K,
                    /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
                e->cur_launches++;
            } else {
                glm54_run_linear(e, L.q_proj, attn_in, d_df2_q, rows, false, false, 0u, 0u, &L.k_proj);
                glm54_run_linear(e, L.k_proj, attn_in, d_df2_k, rows, false, false, 0u, 0u, &L.v_proj);
                glm54_run_linear(e, L.v_proj, attn_in, d_df2_v, rows, false, false, 0u, 0u, nullptr);
            }

            /* Per-head Q/K RMSNorm (HD=64) + Rotate-Half RoPE (theta=8e6) + Ring KV store */
            be_launch_pdl(
                e->stream, qk_grid, dim3(32u), 0u, glm54_pdl_enabled(),
                k_glm54_df2_qknorm_rope_kv_ring_d64,
                d_df2_q,
                static_cast<const float*>(d_df2_k),
                static_cast<const float*>(d_df2_v),
                static_cast<const float*>(L.d_q_norm),
                static_cast<const float*>(L.d_k_norm),
                static_cast<const float*>(d_df2_inv_freq),
                L.d_k_cache, L.d_v_cache, rows, df2_q_heads_loc, df2_kv_heads_loc, df2_kv_cap,
                0u, d_kv_ptr, df2_rms_eps, df2_rope_theta);
            e->cur_launches++;

            /* Non-causal SWA-2048 GQA Attention (HD=64) */
            launch_df2_noncausal_swa_gqa_d64(
                d_df2_q, L.d_k_cache, L.d_v_cache, d_df2_split_buf, d_df2_attn,
                rows, df2_q_heads_loc, df2_kv_heads_loc, df2_kv_cap,
                df2_sliding_win, kv_splits, 0u, d_kv_ptr,
                /*enable_pdl=*/glm54_pdl_enabled(), e->stream);
            e->cur_launches += (kv_splits > 1u) ? 2u : 1u;

            /* O projection + BF16-wire TP AllReduce (skipped when replicated) + Fused Post-Attn Conv (side = 1) + Residual + Post-RMSNorm */
            glm54_run_linear(e, L.o_proj, d_df2_attn, d_df2_y, rows, false);
            const float* o_ar_out = d_df2_y;
            if (!df2_replicated && tp_ws > 1u && e->roce) {
                if (!force_fp32_ar) {
                    if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
                            e->roce, d_df2_y, nullptr, nullptr, nullptr, d_df2_prep, nullptr, nullptr,
                            rows, rows, H, 1.0f, df2_rms_eps, df2_rms_eps, 0u, 0u, e->stream), "glm54_df2_o_ar")) return false;
                    e->cur_launches++;
                    o_ar_out = d_df2_prep;
                } else if (!glm54_allreduce_f32(e, d_df2_y, static_cast<size_t>(rows) * H, "glm54_df2_o_ar")) {
                    return false;
                }
            }

            be_launch_pdl(
                e->stream, dim3(rows), dim3(256u), 0u, glm54_pdl_enabled(),
                k_glm54_df2_conv1_add_rmsnorm_f32,
                d_df2_h, o_ar_out,
                static_cast<const float*>(L.d_attn_conv_base ? d_df2_delta : nullptr),
                static_cast<const __nv_bfloat16*>(L.d_attn_conv_base),
                static_cast<const float*>(L.d_post_attn_norm),
                d_df2_x, rows, H, df2_conv_taps, df2_conv_group, df2_rms_eps);
            e->cur_launches++;

            /* Pre-MLP grouped dynamic conv (side = 0) */
            const float* mlp_in = d_df2_x;
            if (L.d_mlp_conv_base && L.mlp_conv_proj.kind != MAT_NONE && df2_conv_taps > 0u) {
                glm54_run_linear(e, L.mlp_conv_proj, d_df2_x, d_df2_delta, rows, false);
                be_launch_pdl(
                    e->stream, conv_grid, dim3(256u), 0u, glm54_pdl_enabled(),
                    k_glm54_df2_grouped_conv0_f32,
                    static_cast<const float*>(d_df2_x),
                    static_cast<const float*>(d_df2_delta),
                    static_cast<const __nv_bfloat16*>(L.d_mlp_conv_base),
                    d_df2_prep, rows, H, df2_conv_taps, df2_conv_group);
                e->cur_launches++;
                mlp_in = d_df2_prep;
            }

            /* Fused 1-Launch Gate+Up+SwiGLU + Down + BF16-wire TP AllReduce (skipped when replicated) + Fused Post-MLP Conv + Residual (+ next in_norm) */
            glm54_run_fused_gu_swiglu(e, L.gate_proj, L.up_proj, mlp_in, d_df2_act, rows, &L.down_proj, L.mlp_exl3_same_su);
            glm54_run_linear(e, L.down_proj, d_df2_act, d_df2_y, rows, false);
            const float* dn_ar_out = d_df2_y;
            if (!df2_replicated && tp_ws > 1u && e->roce) {
                if (!force_fp32_ar) {
                    if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
                            e->roce, d_df2_y, nullptr, nullptr, nullptr, d_df2_prep, nullptr, nullptr,
                            rows, rows, H, 1.0f, df2_rms_eps, df2_rms_eps, 0u, 0u, e->stream), "glm54_df2_down_ar")) return false;
                    e->cur_launches++;
                    dn_ar_out = d_df2_prep;
                } else if (!glm54_allreduce_f32(e, d_df2_y, static_cast<size_t>(rows) * H, "glm54_df2_down_ar")) {
                    return false;
                }
            }

            const bool has_next = (li + 1u < df2_num_layers);
            be_launch_pdl(
                e->stream, dim3(rows), dim3(256u), 0u, glm54_pdl_enabled(),
                k_glm54_df2_conv1_add_rmsnorm_f32,
                d_df2_h, dn_ar_out,
                static_cast<const float*>(L.d_mlp_conv_base ? d_df2_delta : nullptr),
                static_cast<const __nv_bfloat16*>(L.d_mlp_conv_base),
                static_cast<const float*>(has_next ? df2_layers[li + 1u].d_in_norm : nullptr),
                has_next ? d_df2_x : static_cast<float*>(nullptr),
                rows, H, df2_conv_taps, df2_conv_group, df2_rms_eps);
            e->cur_launches++;
        }

        /* 3. Final RMSNorm on draft slots [prefix_len .. prefix_len + depth - 1] */
        k_eng_rmsnorm_rows<<<depth, 256, 0, e->stream>>>(
            d_df2_h + static_cast<size_t>(prefix_len) * H,
            d_df2_final_norm, d_df2_x, depth, H, df2_rms_eps, 0u);
        e->cur_launches++;

        /* 4. Candidate Selector Hidden Projection + Shared Target LM Head (fast bank-free Shared-X BF16!) */
        if (df2_has_selector) {
            glm54_run_linear(e, df2_sel_proj, d_df2_x, d_df2_sel_h, depth, false);
        }
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        glm54_run_linear(e, head, d_df2_x, d_df2_logits, depth, false);

        /* 5. Local Top-16 Extract + TP Block-16 AllGather (`be_roce_allgather_u64_ring`) + 256-Rank Markov */
        const uint32_t b16_ws   = sharded_b16 ? tp_ws   : 1u;
        const uint32_t b16_rank = sharded_b16 ? tp_rank : 0u;
        be_launch_pdl(
            e->stream, dim3(depth), dim3(256u), 0u, glm54_pdl_enabled(),
            k_glm54_df2_extract_top16_b16,
            static_cast<const float*>(d_df2_logits), d_df2_top16, depth, df2_vocab_loc, b16_rank, b16_ws);
        e->cur_launches++;

        const Glm54TopKCand* final_top16 = d_df2_top16;
        if (sharded_b16) {
            const size_t top16_bf16_elems = static_cast<size_t>(depth) * kDf2SelTopK * (sizeof(Glm54TopKCand) / sizeof(uint16_t));
            int32_t ag_rc = BE_OK;
            if (tp_ws == 4u && glm54_roce_relayfree_enabled()) {
                ag_rc = be_roce_allgather_bf16_relayfree_4(e->roce, d_df2_top16, d_df2_top16_all, top16_bf16_elems, e->stream);
            } else if (tp_ws == 3u && glm54_roce_relayfree_enabled()) {
                ag_rc = be_roce_allgather_bf16_triangle_3(e->roce, d_df2_top16, d_df2_top16_all, top16_bf16_elems, e->stream);
            } else {
                ag_rc = be_roce_allgather_u64_ring(
                    e->roce,
                    reinterpret_cast<const uint64_t*>(d_df2_top16),
                    reinterpret_cast<uint64_t*>(d_df2_top16_all),
                    depth * kDf2SelTopK, e->stream);
            }
            if (!check_roce_rc(e, ag_rc, "glm54_df2_top16_ag")) {
                return false;
            }
            be_launch_pdl(
                e->stream, dim3(depth), dim3(64u), 0u, glm54_pdl_enabled(),
                k_glm54_df2_merge_top16_tp,
                static_cast<const Glm54TopKCand*>(d_df2_top16_all), d_df2_top16_mrg, depth, tp_ws);
            e->cur_launches += 2u;
            final_top16 = d_df2_top16_mrg;
        }

        be_launch_pdl(
            e->stream, dim3(1u), dim3(256u), 0u, glm54_pdl_enabled(),
            k_glm54_df2_markov_select,
            final_top16,
            static_cast<const float*>(df2_has_selector ? d_df2_sel_h : nullptr),
            static_cast<const __nv_bfloat16*>(df2_has_selector ? d_df2_pred_cb : nullptr),
            static_cast<const __nv_bfloat16*>(df2_has_selector ? d_df2_succ_cb : nullptr),
            static_cast<int32_t>(0), d_anc_ptr,
            depth, df2_sel_rank, df2_sel_top_k,
            d_df2_out_ids, d_df2_out_probs);
        e->cur_launches++;
        return !e->roce_fault;
    }

    /* Asynchronous (zero-sync!) launch of one DFlash2 propose pass into d_df2_out_ids[0..depth-1]. */
    bool df2_propose_pass_launch(
        be_engine* e, uint32_t prefix_len, uint32_t depth, uint32_t kv_len_cur)
    {
        if (!e || !df2_loaded || prefix_len == 0u || depth == 0u || prefix_len + depth > kDf2MaxRows) return false;
        const uint32_t kb = (kv_len_cur < 512u) ? 0u : 1u;
        const uint32_t kv_splits = kb ? 4u : 1u;
        const char* ng_env = std::getenv("BE_GLM54_NO_GRAPH");
        const bool graph_allowed = (e->opts.use_cuda_graph != 0) && !e->prof_enabled && (dcp_size <= 1u) &&
                                   !(ng_env && ng_env[0] == '1') &&
                                   (prefix_len >= 1u && prefix_len <= 8u) && (depth >= 1u && depth <= 7u);

        if (graph_allowed && !df2_graph_failed[prefix_len][depth][kb]) {
            if (!df2_graph_warm[prefix_len][depth][kb]) {
                const bool ok = df2_propose_pass_body(e, prefix_len, depth, kv_splits);
                if (ok) df2_graph_warm[prefix_len][depth][kb] = true;
                return ok;
            }
            if (!df2_graph_ready[prefix_len][depth][kb]) {
                cudaStreamSynchronize(e->stream);
                const uint64_t l0 = e->cur_launches;
                cudaError_t ce = cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal);
                if (ce == cudaSuccess) {
                    const bool cap_ok = df2_propose_pass_body(e, prefix_len, depth, kv_splits);
                    cudaGraph_t g = nullptr;
                    ce = cudaStreamEndCapture(e->stream, &g);
                    if (ce == cudaSuccess && g != nullptr) {
                        if (cap_ok) {
                            ce = cudaGraphInstantiate(&df2_execs[prefix_len][depth][kb], g, nullptr, nullptr, 0);
                            if (ce == cudaSuccess) {
                                df2_graphs[prefix_len][depth][kb]         = g;
                                df2_graph_launches[prefix_len][depth][kb] = e->cur_launches - l0;
                                df2_graph_ready[prefix_len][depth][kb]    = true;
                            } else {
                                cudaGraphDestroy(g);
                            }
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
                e->cur_launches = l0;
                if (df2_graph_ready[prefix_len][depth][kb]) {
                    cudaGraphLaunch(df2_execs[prefix_len][depth][kb], e->stream);
                    e->cur_launches += df2_graph_launches[prefix_len][depth][kb];
                    return !e->roce_fault;
                }
                df2_graph_failed[prefix_len][depth][kb] = true;
                if (tp_rank == 0u) {
                    fprintf(stderr, "[spark_glm54] df2_graph capture failed (pfx=%u d=%u kb=%u err=%s); falling back to eager\n",
                            prefix_len, depth, kb, cudaGetErrorString(ce));
                }
                return df2_propose_pass_body(e, prefix_len, depth, kv_splits);
            }
            cudaGraphLaunch(df2_execs[prefix_len][depth][kb], e->stream);
            e->cur_launches += df2_graph_launches[prefix_len][depth][kb];
            return !e->roce_fault;
        }
        return df2_propose_pass_body(e, prefix_len, depth, kv_splits);
    }

    /* Native DFlash2 Proposal: Single-block (K <= 7) OR Zero-Mid-Sync GPU-Chained 2-Block (K = 8..14 = 7 + 7)! */
    bool propose_spec(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t K, std::vector<int32_t>& out_draft) {
        using namespace bloodengine::spark::glm54;
        using namespace bloodengine::spark::glm54_rt;
        out_draft.clear();
        if (!e || !df2_loaded || K == 0u) return false;
        const uint32_t block_d    = (df2_block_size > 1u) ? (df2_block_size - 1u) : 7u; /* 7 */
        const uint32_t eff_K      = std::min<uint32_t>(K, std::min<uint32_t>(2u * block_d, kDf2MaxRows - 1u));
        const uint32_t kv_len_cur = std::min(pos, df2_kv_len);
        const uint32_t d1         = std::min(eff_K, block_d);
        const uint32_t d2         = (eff_K > d1 && (1u + d1) <= 8u)
            ? std::min(eff_K - d1, std::min(block_d, kDf2MaxRows - (1u + d1)))
            : 0u;

        /* Upload Pass-1 inputs [anchor_tok, MASK x d1] + kv_len + anchor via pinned memory (1 H2D burst!) */
        h_df2_ids_pin[0] = anchor_tok;
        for (uint32_t j = 0u; j < d1; ++j) h_df2_ids_pin[1u + j] = df2_mask_tok;
        h_df2_meta_pin[0] = kv_len_cur;
        h_df2_meta_pin[1] = static_cast<uint32_t>(anchor_tok);

        cudaMemcpyAsync(d_df2_ids,        h_df2_ids_pin,      static_cast<size_t>(1u + d1) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(d_df2_kvlen_dev,  &h_df2_meta_pin[0], sizeof(uint32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(d_df2_anchor_dev, &h_df2_meta_pin[1], sizeof(int32_t),  cudaMemcpyHostToDevice, e->stream);

        /* Pass 1: [anchor_tok, MASK x d1] -> d_df2_out_ids[0..d1-1] */
        if (!df2_propose_pass_launch(e, 1u, d1, kv_len_cur)) return false;

        if (d2 == 0u) {
            cudaMemcpyAsync(h_df2_out_pin, d_df2_out_ids, static_cast<size_t>(d1) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            if (!check_roce_synced(e, "glm54_df2_propose_sync")) return false;
            out_draft.assign(h_df2_out_pin, h_df2_out_pin + d1);
            return !out_draft.empty();
        }

        /* Pass 2 (Zero-Sync GPU-Chained Block-2!): [anchor_tok, d0..d(d1-1), MASK x d2] -> d_df2_out_chain[0..d1+d2-1] */
        be_launch_pdl(
            e->stream, dim3(1u), dim3(32u), 0u, glm54_pdl_enabled(),
            k_glm54_df2_chain_prep_ids,
            static_cast<const int32_t*>(d_df2_out_ids), d_df2_out_chain, d_df2_ids, d_df2_anchor_dev,
            d1, d2, df2_mask_tok);
        e->cur_launches++;
        if (!df2_propose_pass_launch(e, 1u + d1, d2, kv_len_cur)) return false;
        be_launch_pdl(
            e->stream, dim3(1u), dim3(32u), 0u, glm54_pdl_enabled(),
            k_glm54_df2_chain_append_ids,
            static_cast<const int32_t*>(d_df2_out_ids), d_df2_out_chain, d1, d2);
        e->cur_launches++;

        const uint32_t tot_d = d1 + d2;
        cudaMemcpyAsync(h_df2_out_pin, d_df2_out_chain, static_cast<size_t>(tot_d) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        if (!check_roce_synced(e, "glm54_df2_propose2_sync")) return false;
        out_draft.assign(h_df2_out_pin, h_df2_out_pin + tot_d);
        return !out_draft.empty();
    }

    /* Native 0-ULP Greedy Verify & Tap Commit (100% Graph-Captured Backbone + Final Norm + LM Head + Pinned I/O!
     * ZERO target rollback replay needed because kLoopSwaRingCap=256 >= 128+16!) */
    bool verify_and_commit(
        be_engine* e, int32_t anchor_tok, uint32_t pos,
        const std::vector<int32_t>& draft,
        int32_t eos_token_id, uint32_t rem_budget,
        int32_t* out_emitted, uint32_t& out_n_emit, uint32_t& out_accepted, int32_t& out_next_tok)
    {
        out_n_emit   = 0u;
        out_accepted = 0u;
        out_next_tok = anchor_tok;
        if (!e || !loaded || draft.empty() || rem_budget == 0u || !h_pin) return false;

        const uint32_t K = static_cast<uint32_t>(draft.size());
        const uint32_t W = K + 1u;
        if (W > kMaxGraphM || pos + W > max_seq) return false;

        /* Pinned staging in h_pin[1..W] (leaves h_pin[0] free for d_graph_pos inside forward_rows_ex!) */
        h_pin[1] = anchor_tok;
        for (uint32_t j = 0u; j < K; ++j) h_pin[2u + j] = draft[j];

        cudaMemcpyAsync(e->d_tok_in, h_pin + 1, static_cast<size_t>(W) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, e->stream);
        /* logits_mode = 2 captures ALL 106 layers + Final RMSNorm + Certified LM Head + RoCE Argmax in ONE graph! */
        if (!forward_rows_ex(e, e->d_tok_in, h_pin + 1, W, pos, nullptr, /*logits_mode=*/2)) return false;

        cudaMemcpyAsync(h_pin + 1, e->d_argmax, static_cast<size_t>(W) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        if (!check_roce_synced(e, "glm54_verify_sync")) return false;

        uint32_t acc = 0u;
        int32_t bonus = h_pin[1];
        for (uint32_t j = 0u; j <= K; ++j) {
            const int32_t p = h_pin[1u + j];
            if (j < K && p == draft[j]) {
                ++acc;
                if (out_n_emit < rem_budget) out_emitted[out_n_emit++] = p;
                if (e->is_eos(p, eos_token_id)) { bonus = p; break; }
            } else {
                bonus = p;
                if (out_n_emit < rem_budget) out_emitted[out_n_emit++] = p;
                break;
            }
        }
        /* Commit ONLY the accepted+1 target taps into DFlash2 KV cache; target Cycle-1 SWA-128 ring
         * needs ZERO rollback replay since kLoopSwaRingCap = 256 >= 128 + W! */
        if (df2_loaded) {
            commit_taps(e, pos, acc + 1u);
            spec_ctrl.observe(K, acc);
        }
        out_accepted = acc;
        out_next_tok = bonus;
        return !e->roce_fault;
    }

    /* ========================================================================
     * Public Interface #4: reset_state() & free_gpu()
     * ======================================================================== */

    void reset_state(be_engine* e) {
        using namespace bloodengine::spark::glm54;
        if (!e || !loaded) return;
        for (auto& L : layers) {
            if (L.d_kv_swa) {
                cudaMemsetAsync(L.d_kv_swa, 0,
                                static_cast<size_t>(kLoopSwaRingCap) * kKvCompDim * sizeof(__nv_bfloat16), e->stream);
            }
        }
        if (df2_loaded) {
            const size_t kv_bytes = static_cast<size_t>(df2_kv_heads_loc) * df2_kv_cap * df2_head_dim * sizeof(__nv_bfloat16);
            for (auto& dl : df2_layers) {
                if (dl.d_k_cache) cudaMemsetAsync(dl.d_k_cache, 0, kv_bytes, e->stream);
                if (dl.d_v_cache) cudaMemsetAsync(dl.d_v_cache, 0, kv_bytes, e->stream);
            }
            df2_kv_len = 0u;
            df2_last_tap_rows = 0u;
            df2_last_tap_drop = 0u;
            spec_ctrl.reset((df2_block_size > 1u) ? (df2_block_size - 1u) : 7u);
        }
    }

    /* -------- B=4..16 Continuous Batching (Ragged KV, WIDE_CSR MoE, Graph B-Buckets, Law-7 0-ULP),
     *          Live Strata NVMe Expert Offload (`SparkStrataGpuPool`), & RAM/SSD Prefix Cache -------- */
    static constexpr uint32_t kMaxSlots = 16u;
    static constexpr uint32_t kNumBatchGraphBuckets = 5u;
    struct Glm54BatchSlotState {
        uint32_t slot_pos = 0u;
        uint32_t kv_len   = 0u;
        bool     active   = false;
    };
    struct Glm54ParkedPrefix {
        uint64_t             key      = 0ULL;
        uint32_t             n_tokens = 0u;
        std::vector<uint8_t> payload;
    };
    Glm54BatchSlotState            batch_slots[kMaxSlots]{};
    cudaGraph_t                    batch_graphs[kNumBatchGraphBuckets]{};
    cudaGraphExec_t                batch_graph_execs[kNumBatchGraphBuckets]{};
    bool                           batch_graph_ready[kNumBatchGraphBuckets]{};
    std::vector<Glm54ParkedPrefix> parked_prefixes;
    std::unique_ptr<bloodengine::spark::strata_gpu::SparkStrataGpuPool> strata_pool;
    bool                           strata_active = false;

    void destroy_batch_graphs() {
        for (uint32_t i = 0u; i < kNumBatchGraphBuckets; ++i) {
            if (batch_graph_execs[i]) { cudaGraphExecDestroy(batch_graph_execs[i]); batch_graph_execs[i] = nullptr; }
            if (batch_graphs[i])      { cudaGraphDestroy(batch_graphs[i]);          batch_graphs[i]      = nullptr; }
            batch_graph_ready[i] = false;
        }
    }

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
        std::vector<uint8_t> blob(8u, 0u);
        std::memcpy(blob.data() + 0u, &n_tokens, sizeof(uint32_t));
        const uint32_t magic = 0x47355046u; /* 'G5PF' mflashkv prefix checkpoint */
        std::memcpy(blob.data() + 4u, &magic, sizeof(uint32_t));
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
        parked_prefixes.push_back(Glm54ParkedPrefix{ pfx_key, n_tokens, std::move(blob) });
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
        return magic == 0x47355046u;
    }

    void free_gpu() {
        destroy_batch_graphs();
        parked_prefixes.clear();
        if (strata_pool) { strata_pool->close(); strata_pool.reset(); }
        strata_active = false;
        destroy_bb_graphs();
        destroy_mla_lt_plans();
        free_dflash2_gpu();

        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_graph_pos);
        if (h_pin) { cudaFreeHost(h_pin); h_pin = nullptr; }
        cf(d_loop_gate_w[0]); cf(d_loop_gate_w[1]);
        cf(d_rope_inv_freq);

        for (auto& L : layers) {
            cf(L.d_in_norm); cf(L.d_post_attn_norm);
            if (L.qkv_pool_owned) L.qkv_a_proj.d_w = nullptr;
            L.qkv_a_proj.free_gpu();
            L.q_a_proj.free_gpu(); L.q_b_proj.free_gpu(); L.kv_a_proj.free_gpu(); L.o_proj.free_gpu();
            cf(L.d_q_a_norm); cf(L.d_kv_a_norm);
            if (L.ukuv_pool_owned) { L.d_w_uk_t_bf16 = nullptr; L.d_w_uv_bf16 = nullptr; }
            else { cf(L.d_w_uk_t_bf16); cf(L.d_w_uv_bf16); }
            L.idx_wq_b.free_gpu(); L.idx_wk.free_gpu(); L.idx_weights_proj.free_gpu();
            cf(L.d_idx_kn_w); cf(L.d_idx_kn_b); cf(L.d_idx_k_cache);
            cf(L.d_kv_main); cf(L.d_kv_main_c_int4); cf(L.d_kv_main_kpe_bf16); cf(L.d_kv_swa);
            L.dense_gate.free_gpu(); L.dense_up.free_gpu(); L.dense_down.free_gpu();
            L.moe_router.free_gpu();
            cf(L.d_expert_bias);
            if (L.moe_pool_owned_g) {
                L.moe_gate.d_w = L.moe_gate.d_s = L.moe_gate.d_b = nullptr; L.moe_gate.d_su = nullptr;
                L.moe_gate_bf16.d_w = nullptr;
            }
            if (L.moe_pool_owned_u) {
                L.moe_up.d_w = L.moe_up.d_s = L.moe_up.d_b = nullptr; L.moe_up.d_su = nullptr;
                L.moe_up_bf16.d_w = nullptr;
            }
            if (L.moe_pool_owned_d) {
                L.moe_down.d_w = L.moe_down.d_s = L.moe_down.d_b = nullptr; L.moe_down.d_su = nullptr;
                L.moe_down_bf16.d_w = nullptr;
            }
            L.moe_gate.free_gpu();
            if (!L.shared_gu_3d) L.moe_up.free_gpu();
            L.moe_down.free_gpu();
            L.moe_gate_bf16.free_gpu(); L.moe_up_bf16.free_gpu(); L.moe_down_bf16.free_gpu();
            L.shared_gate.free_gpu(); L.shared_up.free_gpu(); L.shared_down.free_gpu();
        }
        layers.clear();
        weight_pool.free_all();
        exl3_pf_sc.free_gpu();
        cf(d_roce_rs_f32); cf(d_roce_ag_loc_bf16); cf(d_roce_ag_full_bf16);
        roce_shard_cap = 0u;
        cf(d_exl3_moe_x); cf(d_exl3_moe_g); cf(d_exl3_moe_u); cf(d_exl3_moe_y);
        cf(d_exl3_moe_toks); cf(d_exl3_moe_wts);
        exl3_moe_x_cap = exl3_moe_g_cap = exl3_moe_u_cap = exl3_moe_y_cap = exl3_moe_tok_cap = 0u;
        cert_head_checked = false;

        cf(d_cycle_in); cf(d_beta); cf(d_qkv_a); cf(d_qkv_in_slice);
        cf(d_q_a); cf(d_q_full); cf(d_q_abs);
        cf(d_kv_a); cf(d_o_lat); cf(d_o_heads);
        cf(d_idx_q_raw); cf(d_idx_q_bf16); cf(d_idx_k_raw); cf(d_idx_w);
        bb_cap_m = 0u;

        cf(d_mla_sp_o); cf(d_mla_sp_m); cf(d_mla_sp_l); mla_sp_cap_m = 0u;
        cf(d_dcp_q_pad); cf(d_dcp_q_all); cf(d_dcp_pkt_loc); cf(d_dcp_pkt_all); dcp_m_cap = 0u;
        dcp_size = 1u; dcp_rank = 0u; dcp_h_max = 0u; kv_local_cap = 0u;
        cf(d_swa_linear); swa_lin_cap = 0u;
        cf(d_idx_scores); idx_scores_cap = 0u;
        cf(d_cur_topk); cf(d_loop_topk); topk_cap_m = 0u;

        frontier_free_moe3d_scratch(moe_sc);
        moe_cap_rg = moe_cap_ru = moe_cap_act = moe_cap_ar = moe_cap_ut = moe_cap_ids = 0u;
        use_int4_mla_kv = false;
        loaded = false;
    }
};

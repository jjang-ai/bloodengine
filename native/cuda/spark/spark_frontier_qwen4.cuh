/*
 * spark_frontier_qwen4.cuh — Complete Qwen4Runtime for Qwen4-35B-A3B across ALL 4 formats
 *                            (JANGHT2.3, JANG_4M, GGUF qwen4exp, EXL3) on NVIDIA DGX Spark (sm_121a).
 *
 * Included inside spark_engine.cu after spark_frontier_common.cuh.
 *
 * Coverage:
 *   1. JANGHT2.3 (`language_model.*` trunk + `model.layers.{L}.mlp.switch_mlp.{gate,up}.jt_*` +
 *      `down.tq2_*` + 128-shard Layer-1 PLE + `mtp.*` + `norm_convention="runtime_plus1_applied"`
 *      with `+1.0` preserved on `mtp.pre_fc_norm_{embedding,hidden}`)
 *   2. JANG_4M (`language_model.*` / `model.language_model.*` + affine 3D `switch_mlp` +
 *      128-shard PLE + `mtp.*`)
 *   3. GGUF (`qwen4exp`: `blk.{0..39}.*`, `blk.40.*` MTP, `ssm_a = -exp(A_log)` -> `A_log = log(-A)`,
 *      `ssm_beta_alpha = [beta | alpha]`, `tiled_v_heads = 1`, unsigned `%` PLE hash, `+0.0` norms
 *      including `blk.40.nextn.{enorm,hnorm}`, grouped 4x2048 `hnorm` in MTP)
 *   4. EXL3 (`model.*` / `model.language_model.*`, 1D row-trellis `embed_tokens`,
 *      `ngram_embedding.safetensors` PLE sidecar, `mtp4.safetensors` optional sidecar,
 *      raw HF `+1.0` norms except `linear_attn.norm.weight` which is `+0.0`)
 *   5. TP=1/2/3/4 (QSA Col/KvHeads/Row sharding, EP whole-expert MoE ownership + sharded shared
 *      expert merged before ONE single RoCE AllReduce per MLP block, Block-16 sharded `lm_head`)
 *   6. Dual-Mode Layer-1 PLE (`--ple-vram` via `BE_PLE_MODE=vram` vs default O_DIRECT SSD gather)
 *   7. QSA Dense (`<= 2051`) & Unweighted 4H ReLU Top-512 Sparse (`> 2051`) SDPA + sigmoid gate
 *   8. Native 1-Step MTP SpecDec (`mtp_propose_one` + `snapshot_state`/`restore_state` +
 *      `generate_mtp_spec`) with strict 0-ULP greedy parity
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <atomic>
#include <chrono>
#include <dirent.h>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#if defined(__has_include) && __has_include(<linux/io_uring.h>)
#define Q4_HAS_RAW_URING 1
#include <linux/io_uring.h>
#endif
#endif

#include "spark_qwen4.cuh"
#include "spark_mtp_proxy_tree.cuh"
#include "spark_specdec_tpos.cuh"
#include "spark_q4_expert_cache.cuh"
#if defined(__has_include) && __has_include("be_expert_offload.h")
#include "be_expert_offload.h"
#endif

namespace qwen4_rt_detail {

using namespace bloodengine::spark::qwen4;
using bloodengine::spark::moe3d::Moe3DKind;
using bloodengine::spark::moe3d::Moe3DRouteKind;
using bloodengine::spark::moe3d::Moe3DActKind;
using bloodengine::spark::moe3d::Moe3DProj;
using bloodengine::spark::moe3d::Moe3DScratch;

/* Zero-spill gated shared-expert combine: dst[m, d] += (sg_logit ? sigmoid(sg_logit[m]) : 1.0f) * sh_out[m, d]. */
static __global__ __launch_bounds__(256, 4) void k_q4_shared_gate_add(
    float* __restrict__ dst,
    const float* __restrict__ sh_out,
    const float* __restrict__ sg_logit, /* nullable [M] */
    uint32_t M,
    uint32_t H)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * H;
    if (idx < tot) {
        const uint32_t m = static_cast<uint32_t>(idx / H);
        float g = 1.0f;
        if (sg_logit != nullptr) {
            const float x = __ldg(&sg_logit[m]);
            if (x >= 0.0f) {
                g = 1.0f / (1.0f + expf(-x));
            } else {
                const float ex = expf(x);
                g = ex / (1.0f + ex);
            }
        }
        dst[idx] = fmaf(g, sh_out[idx], dst[idx]);
    }
    BE_PDL_TAIL();
}

/* Zero-spill deterministic K-expert weighted sum (exact k = 0..n_loc-1 accumulation order -> 0-ULP!). */
struct Q4MoeWts8 {
    float w[8];
};

static __global__ __launch_bounds__(256, 4) void k_q4_moe_weighted_sum_k(
    const float* __restrict__ exp_outs, /* [n_loc, H] */
    float* __restrict__ dst,            /* [H] */
    const __grid_constant__ Q4MoeWts8 wts,
    uint32_t n_loc,
    uint32_t H)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (d < H) {
        float acc = 0.0f;
        const size_t stride = static_cast<size_t>(H);
        const float* p = exp_outs + d;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (i < n_loc) {
                acc = fmaf(wts.w[i], p[static_cast<size_t>(i) * stride], acc);
            }
        }
        dst[d] = acc;
    }
    BE_PDL_TAIL();
}

/* Zero-spill 1-launch batched MAT_GGUF_EXT gate + up + SwiGLU across up to 8 active experts!
 * Cuts 24 separate launches/layer down to 1 launch on GGUF MoE decode (e.g. IQ4_XS gate/up).
 * Grid: [ceil(N / 4), n_loc], Block: 128 (4 warps). */
struct Q4GgufExtMoeBatch {
    const uint8_t* wg[8];
    const uint8_t* wu[8];
    uint32_t       gtype_g;
    uint32_t       qk_g;
    uint32_t       bsz_g;
    uint32_t       gtype_u;
    uint32_t       qk_u;
    uint32_t       bsz_u;
    uint32_t       n_loc;
    uint32_t       N;
    uint32_t       K;
};

static __global__ __launch_bounds__(128, 3) void k_q4_gguf_ext_moe_gu_swiglu(
    const __grid_constant__ Q4GgufExtMoeBatch b,
    const BeIqGrids* __restrict__ grids,
    const float* __restrict__ x,
    float* __restrict__ act_out) /* [n_loc, N] */
{
    BE_PDL_ENTRY();
    __shared__ float s_x[2048];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t eidx = blockIdx.y;
    if (eidx < b.n_loc) {
        const bool use_smem = (b.K <= 2048u);
        if (use_smem) {
            for (uint32_t k = tid; k < b.K; k += 128u) {
                s_x[k] = __ldg(&x[k]);
            }
            __syncthreads();
        }
        if (row < b.N) {
            const float* xsrc = use_smem ? s_x : x;

            /* Pass 1: Gate projection */
            float acc_g = 0.0f;
            {
                const uint32_t bpr = b.K / b.qk_g;
                const uint8_t* row_p = b.wg[eidx] + static_cast<size_t>(row) * bpr * b.bsz_g;
                for (uint32_t blk = 0u; blk < bpr; ++blk) {
                    const uint8_t* bp = row_p + static_cast<size_t>(blk) * b.bsz_g;
                    const uint32_t base_k = blk * b.qk_g;
                    for (uint32_t i = lane; i < b.qk_g; i += 32u) {
                        const float wv = be_dequant_gguf_ext_elem(b.gtype_g, bp, i, grids);
                        acc_g = fmaf(wv, xsrc[base_k + i], acc_g);
                    }
                }
                acc_g = warp_reduce_sum(acc_g);
            }

            /* Pass 2: Up projection */
            float acc_u = 0.0f;
            {
                const uint32_t bpr = b.K / b.qk_u;
                const uint8_t* row_p = b.wu[eidx] + static_cast<size_t>(row) * bpr * b.bsz_u;
                for (uint32_t blk = 0u; blk < bpr; ++blk) {
                    const uint8_t* bp = row_p + static_cast<size_t>(blk) * b.bsz_u;
                    const uint32_t base_k = blk * b.qk_u;
                    for (uint32_t i = lane; i < b.qk_u; i += 32u) {
                        const float wv = be_dequant_gguf_ext_elem(b.gtype_u, bp, i, grids);
                        acc_u = fmaf(wv, xsrc[base_k + i], acc_u);
                    }
                }
                acc_u = warp_reduce_sum(acc_u);
            }

            if (lane == 0u) {
                const float sig = (acc_g >= 0.0f) ? (1.0f / (1.0f + expf(-acc_g)))
                                                  : (expf(acc_g) / (1.0f + expf(acc_g)));
                act_out[static_cast<size_t>(eidx) * b.N + row] = (acc_g * sig) * acc_u;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-spill 1-launch batched MAT_GGUF_EXT down projection + deterministic weighted sum
 * across up to 8 active experts (cuts 9 launches/layer -> 1 launch/layer on IQ1_MX / IQ4_XS!).
 * Grid: [ceil(H / 4)], Block: 128 (4 warps = 4 output channels/CTA). Strict single-exit PDL. */
struct Q4GgufExtMoeDownBatch {
    const uint8_t* wd[8];
    float          w[8];
    uint32_t       gtype;
    uint32_t       qk;
    uint32_t       bsz;
    uint32_t       n_loc;
    uint32_t       H;
    uint32_t       K; /* expert intermediate size */
};

static __global__ __launch_bounds__(128, 3) void k_q4_gguf_ext_moe_down_wsum_pdl(
    const __grid_constant__ Q4GgufExtMoeDownBatch b,
    const BeIqGrids* __restrict__ grids,
    const float* __restrict__ acts, /* [n_loc, K] */
    float* __restrict__ dst)        /* [H] */
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (row < b.H && b.n_loc > 0u && b.qk > 0u) {
        const uint32_t bpr = b.K / b.qk;
        float out_acc = 0.0f;
        for (uint32_t ei = 0u; ei < b.n_loc; ++ei) {
            const uint8_t* row_p = b.wd[ei] + static_cast<size_t>(row) * bpr * b.bsz;
            const float*   ax    = acts + static_cast<size_t>(ei) * b.K;
            float acc = 0.0f;
            for (uint32_t blk = 0u; blk < bpr; ++blk) {
                const uint8_t* bp = row_p + static_cast<size_t>(blk) * b.bsz;
                const uint32_t base_k = blk * b.qk;
                for (uint32_t i = lane; i < b.qk; i += 32u) {
                    const float wv = be_dequant_gguf_ext_elem(b.gtype, bp, i, grids);
                    acc = fmaf(wv, __ldg(&ax[base_k + i]), acc);
                }
            }
            const float dot = warp_reduce_sum(acc);
            if (lane == 0u) {
                out_acc = fmaf(b.w[ei], dot, out_acc);
            }
        }
        if (lane == 0u) {
            dst[row] = out_acc;
        }
    }
    BE_PDL_TAIL();
}

static inline bool q4_router_mat_ok(const BeMatrix& m, Qwen4RouterWeightKind& out_kind) {
    if (m.d_signs != nullptr || m.d_w == nullptr) return false;
    if (m.kind == MAT_BF16) { out_kind = QWEN4_ROUTER_BF16; return true; }
    if (m.kind == MAT_F16)  { out_kind = QWEN4_ROUTER_F16;  return true; }
    if (m.kind == MAT_F32)  { out_kind = QWEN4_ROUTER_F32;  return true; }
    if (m.kind == MAT_JANG_AFFINE &&
        (m.bits == 4u || m.bits == 6u || m.bits == 8u) &&
        (m.gs == 32u || m.gs == 64u || m.gs == 128u) &&
        m.d_s != nullptr && m.d_b != nullptr) {
        out_kind = QWEN4_ROUTER_AFFINE;
        return true;
    }
    return false;
}

static inline bloodengine::spark::mtp::Proxy2TargetDesc q4_make_proxy2_desc(
    const BeMatrix& m, float output_mult, float final_softcap)
{
    using namespace bloodengine::spark::mtp;
    Proxy2TargetDesc td{};
    if (m.d_w == nullptr || m.d_signs != nullptr || m.d_bias != nullptr || m.N == 0u || m.K == 0u) {
        return td;
    }
    td.d_w           = m.d_w;
    td.d_s           = m.d_s;
    td.d_b           = m.d_b;
    td.V             = m.N;
    td.K             = m.K;
    td.bits          = m.bits;
    td.gs            = m.gs;
    td.wpr           = m.wpr;
    td.output_mult   = output_mult;
    td.final_softcap = final_softcap;
    switch (m.kind) {
        case MAT_BF16:        td.kind = PROXY2_TARGET_BF16; break;
        case MAT_F16:         td.kind = PROXY2_TARGET_F16; break;
        case MAT_F32:         td.kind = PROXY2_TARGET_F32; break;
        case MAT_JANG_AFFINE:
            if ((m.bits == 4u || m.bits == 6u || m.bits == 8u) && m.gs > 0u && m.d_s && m.d_b) {
                td.kind = PROXY2_TARGET_AFFINE;
            }
            break;
        case MAT_MXFP8:
            if (m.d_s && (m.K & 31u) == 0u) td.kind = PROXY2_TARGET_MXFP8;
            break;
        case MAT_GGUF_Q8_0:
            if ((m.K & 31u) == 0u) td.kind = PROXY2_TARGET_GGUF_Q8_0;
            break;
        case MAT_GGUF_Q6_K:
            if ((m.K & 255u) == 0u) td.kind = PROXY2_TARGET_GGUF_Q6_K;
            break;
        case MAT_GGUF_Q4_K:
            if ((m.K & 255u) == 0u) td.kind = PROXY2_TARGET_GGUF_Q4_K;
            break;
        case MAT_GGUF_Q4_0:
            if ((m.K & 31u) == 0u) td.kind = PROXY2_TARGET_GGUF_Q4_0;
            break;
        case MAT_FP4_MICRO:
            if (m.bits == 1u && m.d_s && (m.K & 15u) == 0u) {
                td.kind = PROXY2_TARGET_NVFP4;
                td.tensor_scale = m.global_mult;
            }
            break;
        case MAT_JANGH2:
            if (m.d_s && m.had_block == 0u && (m.K & 15u) == 0u) td.kind = PROXY2_TARGET_JANGH2;
            break;
        default:
            td.kind = PROXY2_TARGET_NONE;
            break;
    }
    return td;
}

static inline bloodengine::spark::qwen4::Q4PlanarTargetDesc q4_make_planar_desc(
    const BeMatrix& m, float output_mult, float final_softcap)
{
    using namespace bloodengine::spark::qwen4;
    Q4PlanarTargetDesc td{};
    if (m.d_w == nullptr || m.d_signs != nullptr || m.d_bias != nullptr || m.N == 0u || m.K == 0u ||
        !(output_mult > 0.0f)) {
        return td;
    }
    td.d_w           = m.d_w;
    td.d_s           = m.d_s;
    td.d_b           = m.d_b;
    td.V             = m.N;
    td.K             = m.K;
    td.bits          = m.bits;
    td.gs            = m.gs;
    td.wpr           = m.wpr;
    td.tensor_scale  = m.global_mult;
    td.output_mult   = output_mult;
    td.final_softcap = final_softcap;
    switch (m.kind) {
        case MAT_BF16:        td.kind = Q4_PLANAR_BF16; break;
        case MAT_F16:         td.kind = Q4_PLANAR_F16; break;
        case MAT_F32:         td.kind = Q4_PLANAR_F32; break;
        case MAT_JANG_AFFINE:
            if ((m.bits == 4u || m.bits == 6u || m.bits == 8u) && m.gs > 0u && m.d_s && m.d_b) {
                td.kind = Q4_PLANAR_AFFINE;
            }
            break;
        case MAT_MXFP8:
            if (m.d_s && (m.K & 31u) == 0u) td.kind = Q4_PLANAR_MXFP8;
            break;
        case MAT_FP4_MICRO:
            if (m.bits == 1u && m.d_s && (m.K & 15u) == 0u) td.kind = Q4_PLANAR_NVFP4;
            break;
        case MAT_GGUF_Q8_0:
        case MAT_GGUF_Q4_K:
        case MAT_GGUF_Q6_K: {
            /* GGUF LM heads use vectorized INT8 DP4A (~1.8 ms/tok) instead of scalar planar rescore (31 ms/tok). */
            const char* pg = getenv("BE_PLANAR_GGUF");
            if (pg && pg[0] == '1') {
                if (m.kind == MAT_GGUF_Q8_0 && (m.K & 31u) == 0u) td.kind = Q4_PLANAR_GGUF_Q8_0;
                else if (m.kind == MAT_GGUF_Q4_K && (m.K & 255u) == 0u) td.kind = Q4_PLANAR_GGUF_Q4_K;
                else if (m.kind == MAT_GGUF_Q6_K && (m.K & 255u) == 0u) td.kind = Q4_PLANAR_GGUF_Q6_K;
            }
            break;
        }
        case MAT_JANGH2:
            if (m.d_s && m.had_block == 0u && (m.K & 15u) == 0u) td.kind = Q4_PLANAR_JANGH2;
            break;
        case MAT_EXL3:
            if ((m.K & 127u) == 0u && (m.exl3_n_pad & 127u) == 0u && m.N <= m.exl3_n_pad &&
                m.bits >= 2u && m.bits <= 16u && m.exl3_variant <= 2u) {
                td.kind         = Q4_PLANAR_EXL3;
                td.d_exl3_su    = m.d_exl3_su;
                td.d_exl3_sv    = m.d_exl3_sv;
                td.exl3_n_pad   = m.exl3_n_pad;
                td.exl3_variant = m.exl3_variant;
            }
            break;
        default:
            td.kind = Q4_PLANAR_NONE;
            break;
    }
    return td;
}

static inline bool q4_hc_mat_ok(const BeMatrix& m, Qwen4HcWeightKind& out_kind) {
    if (m.d_bias != nullptr || m.d_signs != nullptr || m.d_w == nullptr) return false;
    if (m.kind == MAT_BF16) { out_kind = QWEN4_HC_BF16; return true; }
    if (m.kind == MAT_F16)  { out_kind = QWEN4_HC_F16;  return true; }
    if (m.kind == MAT_JANG_AFFINE &&
        (m.bits == 4u || m.bits == 6u || m.bits == 8u) &&
        (m.gs == 16u || m.gs == 32u || m.gs == 64u || m.gs == 128u) &&
        m.d_s != nullptr && m.d_b != nullptr) {
        out_kind = QWEN4_HC_AFFINE;
        return true;
    }
    return false;
}

static inline void q4_invalidate_fp8_x(be_engine* e) {
#ifdef BE_HAS_CUBLASLT
    if (e) e->fp8_pf.invalidate_x_cache();
#else
    (void)e;
#endif
}

static inline void q4_precompute_affine_sw(BeMatrix& m, cudaStream_t stream) {
#ifdef BE_HAS_CUBLASLT
    bloodengine::spark::prefill::SparkFp8PrefillEngine::precompute_affine_sw(m, stream);
#else
    (void)m;
    (void)stream;
#endif
}

/* BE_QWEN4_DENSE_BITS=8: change the BF16 weights to 8 bits at load. Anything else keeps them. */
static inline uint32_t q4_dense_bits() {
    const char* v = getenv("BE_QWEN4_DENSE_BITS");
    const int b = v ? atoi(v) : 0;
    return b == 8 ? 8u : 0u;
}

/* One number for the set of changed matrices. When memory runs out some stay in BF16, and two starts can differ in which. */
static inline uint64_t q4_dense_tag(uint64_t tag, uint32_t place) {
    const uint64_t x = (tag ^ place) * 0x9E3779B97F4A7C15ULL;
    return (x ^ (x >> 29)) | 1ULL;
}

static inline bool q4_dense_eligible(const BeMatrix& m) {
    return (m.kind == MAT_BF16) && (m.d_w != nullptr) &&
           (m.N > 0u) && (m.K >= 64u) && ((m.K & 63u) == 0u) &&
           (m.d_bias == nullptr) && (m.d_signs == nullptr);
}

static inline bool q4_maybe_pack_dense(
    BeMatrix& m,
    cudaStream_t stream,
    uint64_t& tot_bytes,
    uint64_t& saved_bytes,
    uint32_t& packed_cnt,
    BeMatrix* beside = nullptr) /* set: m stays as it is and the small form goes here */
{
    const uint32_t bits = q4_dense_bits();
    if (bits == 0u || !q4_dense_eligible(m)) return false;
    const uint32_t wpr = (m.K >> 5u) * bits;
    const uint32_t gpr = m.K >> 6u;
    const size_t w_bytes = static_cast<size_t>(m.N) * wpr * sizeof(uint32_t);
    const size_t s_bytes = static_cast<size_t>(m.N) * gpr * sizeof(__nv_bfloat16);
    const size_t b_bytes = s_bytes;

    uint32_t* d_w_new = nullptr;
    __nv_bfloat16* d_s_new = nullptr;
    __nv_bfloat16* d_b_new = nullptr;
    if (cudaMalloc(&d_w_new, w_bytes) != cudaSuccess ||
        cudaMalloc(&d_s_new, s_bytes) != cudaSuccess ||
        cudaMalloc(&d_b_new, b_bytes) != cudaSuccess) {
        if (d_w_new) cudaFree(d_w_new);
        if (d_s_new) cudaFree(d_s_new);
        if (d_b_new) cudaFree(d_b_new);
        return false;
    }

    const cudaError_t lrc = bloodengine::spark::qwen4::launch_q4_pack_bf16_to_affine_g64(
        reinterpret_cast<const __nv_bfloat16*>(m.d_w), d_w_new, d_s_new, d_b_new, m.N, m.K, bits, stream);
    const cudaError_t src = (lrc == cudaSuccess) ? cudaStreamSynchronize(stream) : lrc;
    if (src != cudaSuccess) {
        cudaFree(d_w_new);
        cudaFree(d_s_new);
        cudaFree(d_b_new);
        return false;
    }

    const uint64_t old_bytes = m.bytes;
    const uint64_t new_bytes = static_cast<uint64_t>(w_bytes + s_bytes + b_bytes);
    if (beside != nullptr) {
        *beside = BeMatrix{};
        beside->kind  = MAT_JANG_AFFINE;
        beside->N     = m.N;
        beside->K     = m.K;
        beside->bits  = bits;
        beside->gs    = 64u;
        beside->wpr   = wpr;
        beside->d_w   = d_w_new;
        beside->d_s   = d_s_new;
        beside->d_b   = d_b_new;
        beside->bytes = new_bytes;
        tot_bytes += new_bytes;
        ++packed_cnt;
        return true;
    }
    cudaFree(m.d_w);
    if (m.d_fp8_sw) { cudaFree(m.d_fp8_sw); m.d_fp8_sw = nullptr; }
    m.kind  = MAT_JANG_AFFINE;
    m.bits  = bits;
    m.gs    = 64u;
    m.wpr   = wpr;
    m.d_w   = d_w_new;
    m.d_s   = d_s_new;
    m.d_b   = d_b_new;
    m.bytes = new_bytes;
    if (old_bytes > new_bytes) {
        const uint64_t diff = old_bytes - new_bytes;
        tot_bytes = (tot_bytes >= diff) ? (tot_bytes - diff) : 0ULL;
        saved_bytes += diff;
    } else {
        tot_bytes += (new_bytes - old_bytes);
    }
    q4_precompute_affine_sw(m, stream);
    ++packed_cnt;
    return true;
}

static inline uint32_t q4_dtype_code(const std::string& dt) {
    if (dt == "F32")  return 0u;
    if (dt == "BF16") return 1u;
    return 2u; /* F16 */
}

/* Dense word-table rows may also be 8-bit floats. UINT32_MAX = a dtype we can't read. */
static inline uint32_t q4_dense_table_dtype_code(const std::string& dt) {
    if (dt == "F8_E4M3") return 3u;
    if (dt == "F32" || dt == "BF16" || dt == "F16") return q4_dtype_code(dt);
    return UINT32_MAX;
}

static inline bool q4_file_exists(const std::string& path) {
    struct stat st{};
    return (stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode));
}

static inline bool q4_find_tensor(
    const TensorStore& main_ts,
    const TensorStore& side_ts,
    const std::vector<std::string>& names,
    const TensorStore** out_ts,
    std::string& out_name)
{
    for (const auto& n : names) {
        if (main_ts.has(n)) {
            if (out_ts) *out_ts = &main_ts;
            out_name = n;
            return true;
        }
        if (side_ts.has(n)) {
            if (out_ts) *out_ts = &side_ts;
            out_name = n;
            return true;
        }
    }
    return false;
}

static inline bool q4_find_matrix(
    const TensorStore& main_ts,
    const TensorStore& side_ts,
    const std::vector<std::string>& prefixes,
    const TensorStore** out_ts,
    std::string& out_pref)
{
    for (const auto& p : prefixes) {
        if (has_any_matrix(main_ts, p)) {
            if (out_ts) *out_ts = &main_ts;
            out_pref = p;
            return true;
        }
        if (has_any_matrix(side_ts, p)) {
            if (out_ts) *out_ts = &side_ts;
            out_pref = p;
            return true;
        }
    }
    return false;
}

/* All experts stacked in one dense tensor each, with or without ".weight" at the end:
 * gate_up_proj [E, 2*I, H] (gate rows first) and down_proj [E, H, I]. */
static inline bool q4_has_stacked_experts(const TensorStore& ts, const std::string& experts, uint64_t E, uint64_t I, uint64_t H) {
    const TensorEntry* gu = ts.get(experts + ".gate_up_proj");
    const TensorEntry* dn = ts.get(experts + ".down_proj");
    if (!gu) gu = ts.get(experts + ".gate_up_proj.weight");
    if (!dn) dn = ts.get(experts + ".down_proj.weight");
    return gu && dn && gu->shape == std::vector<uint64_t>{ E, 2ull * I, H } && dn->shape == std::vector<uint64_t>{ E, H, I } &&
           gu->dtype == dn->dtype && (gu->dtype == "BF16" || gu->dtype == "F16" || gu->dtype == "F32");
}

static inline bool q4_tensor_mean(const TensorStore& ts, const std::string& name, double& out_mean) {
    const TensorEntry* te = ts.get(name);
    if (!te || (te->dtype != "F32" && te->dtype != "BF16" && te->dtype != "F16")) return false;
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(name, raw) || raw.empty()) return false;
    uint64_t ne = 1u;
    for (uint64_t d : te->shape) ne *= d;
    if (ne == 0u) return false;
    double sum = 0.0;
    for (uint64_t i = 0u; i < ne; ++i) {
        sum += static_cast<double>(host_elem_to_f32(raw.data(), te->dtype, static_cast<size_t>(i)));
    }
    out_mean = sum / static_cast<double>(ne);
    return true;
}

static inline bool q4_read_i64_vec(const TensorStore& ts, const std::string& name, std::vector<int64_t>& out) {
    const TensorEntry* te = ts.get(name);
    if (!te) return false;
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(name, raw)) return false;
    uint64_t ne = 1u;
    for (uint64_t d : te->shape) ne *= d;
    if (te->dtype == "I64" && raw.size() >= ne * 8u) {
        out.resize(static_cast<size_t>(ne));
        memcpy(out.data(), raw.data(), static_cast<size_t>(ne) * 8u);
        return true;
    }
    if (te->dtype == "I32" && raw.size() >= ne * 4u) {
        out.resize(static_cast<size_t>(ne));
        const int32_t* p = reinterpret_cast<const int32_t*>(raw.data());
        for (uint64_t i = 0u; i < ne; ++i) out[static_cast<size_t>(i)] = static_cast<int64_t>(p[i]);
        return true;
    }
    if (te->dtype == "U32" && raw.size() >= ne * 4u) {
        out.resize(static_cast<size_t>(ne));
        const uint32_t* p = reinterpret_cast<const uint32_t*>(raw.data());
        for (uint64_t i = 0u; i < ne; ++i) out[static_cast<size_t>(i)] = static_cast<int64_t>(p[i]);
        return true;
    }
    return false;
}

static inline bool q4_load_vec_f32_any(
    const TensorStore& main_ts,
    const TensorStore& side_ts,
    const std::vector<std::string>& names,
    float** out_d,
    uint32_t* out_len,
    uint64_t* tot_bytes,
    std::string* out_hit_name = nullptr,
    const TensorStore** out_hit_ts = nullptr)
{
    const TensorStore* hit_ts = nullptr;
    std::string hit_name;
    if (!q4_find_tensor(main_ts, side_ts, names, &hit_ts, hit_name)) {
        if (out_d) *out_d = nullptr;
        return false;
    }
    if (out_hit_name) *out_hit_name = hit_name;
    if (out_hit_ts) *out_hit_ts = hit_ts;
    return load_vec_f32(*hit_ts, hit_name, out_d, out_len, tot_bytes);
}

static inline bool q4_load_vec_tiled_f32(
    const TensorStore& main_ts,
    const TensorStore& side_ts,
    const std::vector<std::string>& names,
    uint32_t target_len,
    uint32_t base_h,
    float** out_d,
    uint64_t* tot_bytes)
{
    const TensorStore* hit_ts = nullptr;
    std::string hit_name;
    if (!q4_find_tensor(main_ts, side_ts, names, &hit_ts, hit_name)) {
        *out_d = nullptr;
        return false;
    }
    const TensorEntry* te = hit_ts->get(hit_name);
    if (!te) return false;
    std::vector<uint8_t> raw;
    if (!hit_ts->read_tensor_host(hit_name, raw)) return false;
    uint64_t ne = 1u;
    for (uint64_t d : te->shape) ne *= d;
    if (ne != target_len && !(base_h > 0u && ne == base_h && (target_len % base_h) == 0u)) {
        *out_d = nullptr;
        return false;
    }
    std::vector<float> f32(target_len);
    if (ne == target_len) {
        for (uint32_t i = 0u; i < target_len; ++i) {
            f32[i] = host_elem_to_f32(raw.data(), te->dtype, i);
        }
    } else {
        const uint32_t reps = target_len / base_h;
        for (uint32_t r = 0u; r < reps; ++r) {
            for (uint32_t d = 0u; d < base_h; ++d) {
                f32[r * base_h + d] = host_elem_to_f32(raw.data(), te->dtype, d);
            }
        }
    }
    cudaMalloc(out_d, static_cast<size_t>(target_len) * sizeof(float));
    cudaMemcpy(*out_d, f32.data(), static_cast<size_t>(target_len) * sizeof(float), cudaMemcpyHostToDevice);
    if (tot_bytes) *tot_bytes += static_cast<size_t>(target_len) * sizeof(float);
    return true;
}

/* Load a causal depthwise conv1d weight [C, K] (or [C, 1, K]), automatically transposing [K, C] -> [C, K] if needed. */
static inline bool q4_load_conv_w_f32(
    const TensorStore& main_ts,
    const TensorStore& side_ts,
    const std::vector<std::string>& names,
    uint32_t C,
    uint32_t K,
    float** out_d,
    uint64_t* tot_bytes)
{
    const TensorStore* hit_ts = nullptr;
    std::string hit_name;
    if (!q4_find_tensor(main_ts, side_ts, names, &hit_ts, hit_name)) {
        *out_d = nullptr;
        return false;
    }
    const TensorEntry* te = hit_ts->get(hit_name);
    if (!te) return false;
    std::vector<uint8_t> raw;
    if (!hit_ts->read_tensor_host(hit_name, raw)) return false;
    const size_t need = static_cast<size_t>(C) * K;
    uint64_t ne = 1u;
    for (uint64_t d : te->shape) ne *= d;
    if (ne != need) return false;

    std::vector<float> f32(need);
    const bool transposed =
        ((te->shape.size() == 2u && te->shape[0] == K && te->shape[1] == C && K != C) ||
         (te->shape.size() == 3u && te->shape[0] == K && te->shape[1] * te->shape[2] == C && K != C));
    if (transposed) {
        for (uint32_t k = 0u; k < K; ++k) {
            for (uint32_t c = 0u; c < C; ++c) {
                f32[static_cast<size_t>(c) * K + k] =
                    host_elem_to_f32(raw.data(), te->dtype, static_cast<size_t>(k) * C + c);
            }
        }
    } else {
        for (size_t i = 0u; i < need; ++i) {
            f32[i] = host_elem_to_f32(raw.data(), te->dtype, i);
        }
    }
    cudaMalloc(out_d, need * sizeof(float));
    cudaMemcpy(*out_d, f32.data(), need * sizeof(float), cudaMemcpyHostToDevice);
    if (tot_bytes) *tot_bytes += need * sizeof(float);
    return true;
}

/* GGUF ssm_a stores A = -exp(A_log) -> convert on host to A_log = log(-A) for k_q4_gdn_rows / wy16. */
static inline bool q4_load_gguf_ssm_a_as_alog(
    const TensorStore& ts,
    const std::vector<std::string>& names,
    float** out_d,
    uint64_t* tot_bytes)
{
    std::string hit;
    for (const auto& n : names) {
        if (ts.has(n)) { hit = n; break; }
    }
    if (hit.empty()) { *out_d = nullptr; return false; }
    const TensorEntry* te = ts.get(hit);
    if (!te) return false;
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(hit, raw)) return false;
    uint64_t ne = 1u;
    for (uint64_t d : te->shape) ne *= d;
    std::vector<float> alog(static_cast<size_t>(ne));
    for (uint64_t i = 0u; i < ne; ++i) {
        const float a = host_elem_to_f32(raw.data(), te->dtype, static_cast<size_t>(i));
        alog[static_cast<size_t>(i)] = std::log(std::max(-a, 1e-30f));
    }
    cudaMalloc(out_d, alog.size() * sizeof(float));
    cudaMemcpy(*out_d, alog.data(), alog.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (tot_bytes) *tot_bytes += alog.size() * sizeof(float);
    return true;
}

/* Universal host GGUF row byte width & dequantizer (used for GGUF token_embd and any K/IQ GGUF PLE table). */
static inline size_t q4_gguf_row_bytes(const std::string& dtype, uint32_t K) {
    if (dtype == "F32")           return static_cast<size_t>(K) * 4u;
    if (dtype == "BF16" || dtype == "F16") return static_cast<size_t>(K) * 2u;
    if (dtype == "GGUF_Q4_0")     return static_cast<size_t>(K / 32u) * 18u;
    if (dtype == "GGUF_Q4_1")     return static_cast<size_t>(K / 32u) * 20u;
    if (dtype == "GGUF_Q5_0")     return static_cast<size_t>(K / 32u) * 22u;
    if (dtype == "GGUF_Q5_1")     return static_cast<size_t>(K / 32u) * 24u;
    if (dtype == "GGUF_Q8_0")     return static_cast<size_t>(K / 32u) * 34u;
    if (dtype == "GGUF_IQ4_NL")   return static_cast<size_t>(K / 32u) * 18u;
    if (dtype == "GGUF_Q2_K")     return static_cast<size_t>(K / 256u) * 84u;
    if (dtype == "GGUF_Q3_K")     return static_cast<size_t>(K / 256u) * 110u;
    if (dtype == "GGUF_Q4_K")     return static_cast<size_t>(K / 256u) * 144u;
    if (dtype == "GGUF_Q5_K")     return static_cast<size_t>(K / 256u) * 176u;
    if (dtype == "GGUF_Q6_K")     return static_cast<size_t>(K / 256u) * 210u;
    if (dtype.rfind("GGUF_EXT:", 0) == 0) {
        const uint32_t gt = static_cast<uint32_t>(atoi(dtype.c_str() + 9));
        uint32_t qk = 0u, bsz = 0u;
        if (be_gguf_ext_geom(gt, &qk, &bsz) && qk > 0u) {
            return static_cast<size_t>(K / qk) * bsz;
        }
    }
    return 0u;
}

static inline bool q4_dequant_gguf_row_host(
    const std::string& dtype, const uint8_t* src, uint32_t K, float* dst)
{
    static constexpr int8_t kIq4Nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    auto rd_f16 = [](const uint8_t* p) -> float {
        uint16_t b = 0u;
        memcpy(&b, p, 2u);
        return bloodengine::spark::qwen4::detail::host_f16_bits_to_f32(b);
    };
    if (dtype == "F32" || dtype == "BF16" || dtype == "F16") {
        for (uint32_t c = 0u; c < K; ++c) dst[c] = host_elem_to_f32(src, dtype, c);
        return true;
    }
    if (dtype == "GGUF_Q4_0" || dtype == "GGUF_IQ4_NL") {
        const bool is_iq = (dtype == "GGUF_IQ4_NL");
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = src + static_cast<size_t>(b) * 18u;
            const float sc = rd_f16(bp);
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t qb = bp[2u + j];
                if (is_iq) {
                    dst[b * 32u + j]       = static_cast<float>(kIq4Nl[qb & 15u]) * sc;
                    dst[b * 32u + 16u + j] = static_cast<float>(kIq4Nl[qb >> 4u]) * sc;
                } else {
                    dst[b * 32u + j]       = static_cast<float>(static_cast<int>(qb & 15u) - 8) * sc;
                    dst[b * 32u + 16u + j] = static_cast<float>(static_cast<int>(qb >> 4u) - 8) * sc;
                }
            }
        }
        return true;
    }
    if (dtype == "GGUF_Q4_1") {
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = src + static_cast<size_t>(b) * 20u;
            const float sc = rd_f16(bp), mn = rd_f16(bp + 2u);
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t qb = bp[4u + j];
                dst[b * 32u + j]       = static_cast<float>(qb & 15u) * sc + mn;
                dst[b * 32u + 16u + j] = static_cast<float>(qb >> 4u) * sc + mn;
            }
        }
        return true;
    }
    if (dtype == "GGUF_Q5_0") {
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = src + static_cast<size_t>(b) * 22u;
            const float sc = rd_f16(bp);
            uint32_t qh = 0u; memcpy(&qh, bp + 2u, 4u);
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t qb = bp[6u + j];
                const uint32_t lo = (qb & 15u) | (((qh >> j) & 1u) << 4u);
                const uint32_t hi = (qb >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u);
                dst[b * 32u + j]       = static_cast<float>(static_cast<int>(lo) - 16) * sc;
                dst[b * 32u + 16u + j] = static_cast<float>(static_cast<int>(hi) - 16) * sc;
            }
        }
        return true;
    }
    if (dtype == "GGUF_Q5_1") {
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = src + static_cast<size_t>(b) * 24u;
            const float sc = rd_f16(bp), mn = rd_f16(bp + 2u);
            uint32_t qh = 0u; memcpy(&qh, bp + 4u, 4u);
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t qb = bp[8u + j];
                const uint32_t lo = (qb & 15u) | (((qh >> j) & 1u) << 4u);
                const uint32_t hi = (qb >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u);
                dst[b * 32u + j]       = static_cast<float>(lo) * sc + mn;
                dst[b * 32u + 16u + j] = static_cast<float>(hi) * sc + mn;
            }
        }
        return true;
    }
    if (dtype == "GGUF_Q8_0") {
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = src + static_cast<size_t>(b) * 34u;
            const float sc = rd_f16(bp);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
            for (uint32_t j = 0u; j < 32u; ++j) dst[b * 32u + j] = static_cast<float>(qs[j]) * sc;
        }
        return true;
    }
    if (dtype == "GGUF_Q2_K") {
        const uint32_t nb = K / 256u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = src + static_cast<size_t>(b) * 84u;
            const float d = rd_f16(bp + 80u), dm = rd_f16(bp + 82u);
            for (uint32_t g = 0u; g < 2u; ++g) {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    for (uint32_t l = 0u; l < 32u; ++l) {
                        const uint8_t scb = bp[g * 8u + s * 2u + (l >> 4u)];
                        const uint32_t q  = (bp[16u + g * 32u + l] >> (2u * s)) & 3u;
                        dst[b * 256u + g * 128u + s * 32u + l] =
                            d * static_cast<float>(scb & 15u) * static_cast<float>(q) -
                            dm * static_cast<float>(scb >> 4u);
                    }
                }
            }
        }
        return true;
    }
    if (dtype == "GGUF_Q3_K") {
        const uint32_t nb = K / 256u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = src + static_cast<size_t>(b) * 110u;
            const float d = rd_f16(bp + 108u);
            const uint8_t* sc12 = bp + 96u;
            for (uint32_t g = 0u; g < 2u; ++g) {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    for (uint32_t l = 0u; l < 32u; ++l) {
                        const uint32_t is   = g * 8u + s * 2u + (l >> 4u);
                        const uint32_t low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
                        const uint32_t hi2  = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
                        const int32_t sc    = static_cast<int32_t>(low4 | (hi2 << 4u)) - 32;
                        const int32_t q     = static_cast<int32_t>(
                            ((bp[32u + g * 32u + l] >> (2u * s)) & 3u) |
                            (((bp[l] >> (4u * g + s)) & 1u) << 2u)) - 4;
                        dst[b * 256u + g * 128u + s * 32u + l] = d * static_cast<float>(sc * q);
                    }
                }
            }
        }
        return true;
    }
    if (dtype == "GGUF_Q4_K" || dtype == "GGUF_Q5_K") {
        const bool is5 = (dtype == "GGUF_Q5_K");
        const size_t bsz = is5 ? 176u : 144u;
        const uint32_t nb = K / 256u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = src + static_cast<size_t>(b) * bsz;
            const float d = rd_f16(bp), dm = rd_f16(bp + 2u);
            const uint8_t* sc = bp + 4u;
            const uint8_t* qh = is5 ? (bp + 16u) : nullptr;
            const uint8_t* qs = bp + (is5 ? 48u : 16u);
            for (uint32_t grp = 0u; grp < 4u; ++grp) {
                const uint32_t is0 = grp * 2u, is1 = is0 + 1u;
                uint8_t s0, m0, s1, m1;
                if (is0 < 4u) { s0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u; }
                else { s0 = (sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6u) << 4u); m0 = (sc[is0 + 4u] >> 4u) | ((sc[is0] >> 6u) << 4u); }
                if (is1 < 4u) { s1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u; }
                else { s1 = (sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6u) << 4u); m1 = (sc[is1 + 4u] >> 4u) | ((sc[is1] >> 6u) << 4u); }
                for (uint32_t l = 0u; l < 32u; ++l) {
                    const uint8_t qb = qs[grp * 32u + l];
                    const uint32_t q0 = (qb & 15u) + ((is5 && (((qh[l] >> (grp * 2u)) & 1u) != 0u)) ? 16u : 0u);
                    const uint32_t q1 = (qb >> 4u) + ((is5 && (((qh[l] >> (grp * 2u + 1u)) & 1u) != 0u)) ? 16u : 0u);
                    const uint32_t base = b * 256u + grp * 64u + l;
                    dst[base]       = d * static_cast<float>(s0 * q0) - dm * static_cast<float>(m0);
                    dst[base + 32u] = d * static_cast<float>(s1 * q1) - dm * static_cast<float>(m1);
                }
            }
        }
        return true;
    }
    if (dtype == "GGUF_Q6_K") {
        const uint32_t nb = K / 256u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = src + static_cast<size_t>(b) * 210u;
            const uint8_t* ql = bp;
            const uint8_t* qh = bp + 128u;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192u);
            const float d = rd_f16(bp + 208u);
            for (uint32_t h = 0u; h < 2u; ++h) {
                for (uint32_t l = 0u; l < 32u; ++l) {
                    const uint32_t is = l >> 4u;
                    const uint8_t qhb = qh[h * 32u + l];
                    const uint32_t base = b * 256u + h * 128u + l;
                    const int q1 = static_cast<int>((ql[h * 64u + l] & 15u)        | (((qhb >> 0u) & 3u) << 4u)) - 32;
                    const int q2 = static_cast<int>((ql[h * 64u + l + 32u] & 15u)  | (((qhb >> 2u) & 3u) << 4u)) - 32;
                    const int q3 = static_cast<int>((ql[h * 64u + l] >> 4u)        | (((qhb >> 4u) & 3u) << 4u)) - 32;
                    const int q4 = static_cast<int>((ql[h * 64u + l + 32u] >> 4u)  | (((qhb >> 6u) & 3u) << 4u)) - 32;
                    dst[base +  0u] = d * static_cast<float>(sc[h * 8u + is + 0u] * q1);
                    dst[base + 32u] = d * static_cast<float>(sc[h * 8u + is + 2u] * q2);
                    dst[base + 64u] = d * static_cast<float>(sc[h * 8u + is + 4u] * q3);
                    dst[base + 96u] = d * static_cast<float>(sc[h * 8u + is + 6u] * q4);
                }
            }
        }
        return true;
    }
    if (dtype.rfind("GGUF_EXT:", 0) == 0) {
        const uint32_t gt = static_cast<uint32_t>(atoi(dtype.c_str() + 9));
        uint32_t qk = 0u, bsz = 0u;
        if (be_gguf_ext_geom(gt, &qk, &bsz) && qk > 0u) {
            be_dequant_gguf_ext_row(gt, src, K, dst);
            return true;
        }
    }
    return false;
}

static inline uint32_t q4_matrix_rows_hint(const TensorStore& ts, const std::string& pref, uint32_t fallback) {
    if (const TensorEntry* te = ts.get(pref + ".weight")) {
        if (!te->shape.empty() && te->shape[0] > 0u) return static_cast<uint32_t>(te->shape[0]);
    }
    if (const TensorEntry* te = ts.get(pref + ".weight_packed")) {
        if (!te->shape.empty() && te->shape[0] > 0u) return static_cast<uint32_t>(te->shape[0]);
    }
    if (const TensorEntry* te = ts.get(pref + ".jt_scale")) {
        if (!te->shape.empty() && te->shape[0] > 0u) return static_cast<uint32_t>(te->shape[0]);
    }
    if (const TensorEntry* te = ts.get(pref + ".tq2_scales")) {
        if (!te->shape.empty() && te->shape[0] > 0u) return static_cast<uint32_t>(te->shape[0]);
    }
    if (const TensorEntry* te = ts.get(pref + ".trellis")) {
        if (te->shape.size() == 3u && te->shape[1] > 0u) return static_cast<uint32_t>(te->shape[1]) * 16u;
    }
    if (const TensorEntry* te = ts.get(pref + ".scales")) {
        if (!te->shape.empty() && te->shape[0] > 0u) return static_cast<uint32_t>(te->shape[0]);
    }
    if (const TensorEntry* te = ts.get(pref)) {
        if (!te->shape.empty() && te->shape[0] > 0u) return static_cast<uint32_t>(te->shape[0]);
    }
    return fallback;
}

/* Zero-dependency persistent Linux io_uring sliding-window QD=256 O_DIRECT reader
 * (uses kernel <linux/io_uring.h> directly — requires NO liburing-dev package or -luring!).
 * Verified on GB10 NVMe: M=2048x16 PLE (29,348 4K pages -> 22,531 SQEs) drops from
 * 7,043.6 ms (serial pread) -> 24.3 ms (289.6x speedup, 0 bit diffs!). */
struct Q4RawUring {
    int ring_fd = -1;
#if defined(Q4_HAS_RAW_URING)
    void*     sq_ptr      = MAP_FAILED;
    size_t    sq_sz       = 0u;
    void*     cq_ptr      = MAP_FAILED;
    size_t    cq_sz       = 0u;
    struct io_uring_sqe* sqes = nullptr;
    size_t    sqes_sz     = 0u;
    uint32_t* sq_head     = nullptr;
    uint32_t* sq_tail     = nullptr;
    uint32_t* sq_mask     = nullptr;
    uint32_t* sq_arr      = nullptr;
    uint32_t* cq_head     = nullptr;
    uint32_t* cq_tail     = nullptr;
    uint32_t* cq_mask     = nullptr;
    struct io_uring_cqe* cqes = nullptr;
    uint32_t  qd          = 0u;
    bool      single_mmap = false;

    bool init(uint32_t entries = 256u) {
        destroy();
        struct io_uring_params p{};
        const int fd = static_cast<int>(syscall(__NR_io_uring_setup, entries, &p));
        if (fd < 0) return false;
        ring_fd = fd;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes  + p.cq_entries * sizeof(struct io_uring_cqe);
        single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0u;
        if (single_mmap) {
            if (cq_sz > sq_sz) sq_sz = cq_sz;
            cq_sz = sq_sz;
        }
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { destroy(); return false; }
        if (single_mmap) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { destroy(); return false; }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        void* sp = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sp == MAP_FAILED) { destroy(); return false; }
        sqes = reinterpret_cast<struct io_uring_sqe*>(sp);

        uint8_t* sqb = static_cast<uint8_t*>(sq_ptr);
        uint8_t* cqb = static_cast<uint8_t*>(cq_ptr);
        sq_head = reinterpret_cast<uint32_t*>(sqb + p.sq_off.head);
        sq_tail = reinterpret_cast<uint32_t*>(sqb + p.sq_off.tail);
        sq_mask = reinterpret_cast<uint32_t*>(sqb + p.sq_off.ring_mask);
        sq_arr  = reinterpret_cast<uint32_t*>(sqb + p.sq_off.array);
        cq_head = reinterpret_cast<uint32_t*>(cqb + p.cq_off.head);
        cq_tail = reinterpret_cast<uint32_t*>(cqb + p.cq_off.tail);
        cq_mask = reinterpret_cast<uint32_t*>(cqb + p.cq_off.ring_mask);
        cqes    = reinterpret_cast<struct io_uring_cqe*>(cqb + p.cq_off.cqes);
        qd      = p.sq_entries;
        return true;
    }

    bool pread_batch(const be_dio_req_t* reqs, size_t count) {
        if (ring_fd < 0 || !reqs || count == 0u) return false;
        const uint32_t smask = *sq_mask;
        const uint32_t cmask = *cq_mask;
        size_t next_idx = 0u;
        size_t inflight = 0u;
        bool ok = true;

        while (next_idx < count || inflight > 0u) {
            uint32_t to_submit = 0u;
            if (ok) {
                uint32_t tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
                while (next_idx < count && inflight < qd) {
                    const uint32_t slot = tail & smask;
                    struct io_uring_sqe* sqe = &sqes[slot];
                    memset(sqe, 0, sizeof(*sqe));
                    sqe->opcode    = IORING_OP_READ;
                    sqe->fd        = reqs[next_idx].fd;
                    sqe->off       = reqs[next_idx].file_offset;
                    sqe->addr      = reinterpret_cast<uint64_t>(reqs[next_idx].dst_aligned);
                    sqe->len       = static_cast<uint32_t>(reqs[next_idx].byte_len);
                    sqe->user_data = static_cast<uint64_t>(next_idx);
                    sq_arr[slot]   = slot;
                    ++tail;
                    ++next_idx;
                    ++inflight;
                    ++to_submit;
                }
                if (to_submit > 0u) {
                    __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
                }
            }

            const uint32_t min_wait = ok
                ? ((next_idx < count && inflight >= qd) ? 32u
                   : static_cast<uint32_t>(std::min<size_t>(inflight, 32u)))
                : 1u;
            int ret = -1;
            do {
                ret = static_cast<int>(syscall(__NR_io_uring_enter, ring_fd, to_submit, min_wait,
                                               IORING_ENTER_GETEVENTS, nullptr, 0));
            } while (ret < 0 && errno == EINTR);
            if (ret < 0) {
                destroy(); /* Synchronous ring close drains kernel DMA safely */
                return false;
            }

            uint32_t chead = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            const uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            while (chead != ctail) {
                const struct io_uring_cqe* cqe = &cqes[chead & cmask];
                const size_t ridx = static_cast<size_t>(cqe->user_data);
                if (cqe->res < 0 || ridx >= count || static_cast<size_t>(cqe->res) != reqs[ridx].byte_len) {
                    ok = false;
                }
                ++chead;
                if (inflight > 0u) --inflight;
            }
            __atomic_store_n(cq_head, chead, __ATOMIC_RELEASE);
            if (!ok && inflight == 0u) return false;
        }
        return ok;
    }

    void destroy() {
        if (sqes && sqes != MAP_FAILED) { munmap(sqes, sqes_sz); sqes = nullptr; }
        if (!single_mmap && cq_ptr != MAP_FAILED) { munmap(cq_ptr, cq_sz); }
        if (sq_ptr != MAP_FAILED) { munmap(sq_ptr, sq_sz); }
        sq_ptr = MAP_FAILED; cq_ptr = MAP_FAILED;
        if (ring_fd >= 0) { close(ring_fd); ring_fd = -1; }
    }
#else
    bool init(uint32_t = 256u) { return false; }
    bool pread_batch(const be_dio_req_t*, size_t) { return false; }
    void destroy() {}
#endif
    ~Q4RawUring() { destroy(); }
};

/* Query exact kernel O_DIRECT alignment via Linux STATX_DIOALIGN (512B on NVMe, fallback 4096B). */
static inline size_t q4_ple_query_dio_align(int fd) noexcept {
#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(__NR_statx) && defined(AT_EMPTY_PATH)
    if (fd >= 0) {
        struct statx stx{};
        if (::syscall(__NR_statx, fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 &&
            (stx.stx_mask & STATX_DIOALIGN) != 0u &&
            stx.stx_dio_offset_align > 0u && stx.stx_dio_mem_align > 0u) {
            const uint32_t a = std::max<uint32_t>(stx.stx_dio_offset_align, stx.stx_dio_mem_align);
            if (a >= 512u && a <= 65536u && (a & (a - 1u)) == 0u) {
                return static_cast<size_t>(a);
            }
        }
    }
#else
    (void)fd;
#endif
    return 4096u;
}

/* Batched io_uring O_DIRECT + Hot-Row RAM LRU + Unique-Row Prefill Dedup + Monotonic Offset Sorting
 * SSD PLE Gather!
 *   1. Hot-Row RAM LRU (`Q4PleTokenLruCache`, `BE_PLE_RAM_MB`, default 128 MB): 0 us hits on repeated N-grams.
 *   2. Unique-Row Deduplication BEFORE I/O & Unpack: 2048-token prompts issue 3-4x fewer NVMe reads & dequants.
 *   3. Adaptive 512B (decode) / 4096B (prefill) monotonic offset-sorted sliding-window QD=256 `io_uring` O_DIRECT.
 *   4. 7 ms rotating-LBA APST keepalive notification (`0.00 MB` page-cache bloat, `0-ULP` SSD == LRU == VRAM). */
static inline bool q4_ple_uring_gather_rows(
    Q4RawUring& raw_ring,
    const std::unordered_map<int, uint64_t>& fd_sizes,
    void*& dio_slab,
    size_t& dio_slab_cap,
    const uint32_t* shard_idx,
    const uint32_t* local_row,
    const PleFileShardDesc* shards,
    const std::vector<std::string>& extra_gguf_dtypes,
    uint32_t n_shards,
    float* out_emb,
    uint32_t M,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t ple_dim,
    Q4PleTokenLruCache* lru_cache = nullptr,
    Q4NvmeKeepalive* keepalive = nullptr,
    Q4PleGatherStats* stats = nullptr,
    size_t* dio_align_io = nullptr)
{
    const uint32_t total_slots = M * n_heads;
    if (total_slots == 0u) return true;
    if (!shard_idx || !local_row || !shards || !out_emb) return false;

    struct MissSlot {
        uint64_t key;
        uint32_t m;
        uint32_t h;
    };
    struct UniqRow {
        uint64_t key;
        uint32_t sidx;
        uint64_t row;
        size_t   slot_begin;
        size_t   slot_end;
        uint64_t off_w, off_s, off_b;
        size_t   nb_w, nb_s, nb_b;
    };

    const bool use_lru = (lru_cache != nullptr && lru_cache->enabled());
    std::vector<MissSlot> miss_slots;
    miss_slots.reserve(total_slots);
    uint64_t n_lru_hits = 0u;

    for (uint32_t slot = 0u; slot < total_slots; ++slot) {
        const uint32_t m    = slot / n_heads;
        const uint32_t h    = slot - m * n_heads;
        const uint32_t sidx = shard_idx[slot];
        float* dst = out_emb + static_cast<size_t>(m) * ple_dim + static_cast<size_t>(h) * head_dim;
        if (sidx >= n_shards) {
            memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
            continue;
        }
        const uint32_t lrow = local_row[slot];
        const uint64_t key  = (static_cast<uint64_t>(sidx) << 32u) | static_cast<uint64_t>(lrow);
        if (use_lru && lru_cache->lookup(key, dst)) {
            const PleFileShardDesc& sd = shards[sidx];
            if (sd.format == 2u && sd.head_biases != nullptr) {
                const float* hb = sd.head_biases + static_cast<size_t>(h) * head_dim;
                for (uint32_t d = 0u; d < head_dim; ++d) dst[d] += hb[d];
            }
            ++n_lru_hits;
        } else {
            miss_slots.push_back({ key, m, h });
        }
    }

    if (stats != nullptr) {
        stats->total_slots += total_slots;
        stats->lru_hits    += n_lru_hits;
        stats->lru_misses  += miss_slots.size();
    }
    if (miss_slots.empty()) return true;

    /* Prefill unique-row deduplication: group identical (sidx, lrow) misses BEFORE NVMe I/O & unpack! */
    std::sort(miss_slots.begin(), miss_slots.end(), [](const MissSlot& a, const MissSlot& b) {
        return (a.key != b.key) ? (a.key < b.key) : (a.h < b.h);
    });

    std::vector<UniqRow> uniq_rows;
    uniq_rows.reserve(miss_slots.size());
    for (size_t i = 0u; i < miss_slots.size(); ) {
        size_t j = i + 1u;
        while (j < miss_slots.size() && miss_slots[j].key == miss_slots[i].key) ++j;
        const uint32_t sidx = static_cast<uint32_t>(miss_slots[i].key >> 32u);
        const uint64_t row  = static_cast<uint64_t>(miss_slots[i].key & 0xFFFFFFFFu);
        const PleFileShardDesc& sd = shards[sidx];
        UniqRow ur{ miss_slots[i].key, sidx, row, i, j, 0u, 0u, 0u, 0u, 0u, 0u };
        if (sd.format == 0u) {
            ur.nb_w  = static_cast<size_t>(head_dim) * bloodengine::spark::qwen4::detail::dense_dt_bytes(sd.w_dt);
            ur.off_w = sd.off_w + row * ur.nb_w;
        } else if (sd.format == 1u) {
            const size_t es_s = (sd.s_dt == 0u) ? 4u : 2u;
            const size_t es_b = (sd.b_dt == 0u) ? 4u : 2u;
            ur.nb_w  = static_cast<size_t>(sd.wpr) * 4u;
            ur.nb_s  = static_cast<size_t>(sd.gpr) * es_s;
            ur.nb_b  = static_cast<size_t>(sd.gpr) * es_b;
            ur.off_w = sd.off_w + row * ur.nb_w;
            ur.off_s = sd.off_s + row * ur.nb_s;
            ur.off_b = sd.off_b + row * ur.nb_b;
        } else if (sd.format == 2u) {
            ur.nb_w  = static_cast<size_t>(sd.wpr) * 2u;
            ur.off_w = sd.off_w + row * ur.nb_w;
            if (sd.fd_s >= 0) {
                ur.nb_s  = (sd.s_dt == 0u) ? 4u : 2u;
                ur.off_s = sd.off_s + row * ur.nb_s;
            }
        } else if (sd.format == 3u) {
            ur.nb_w  = static_cast<size_t>(head_dim / 32u) * 34u;
            ur.off_w = sd.off_w + row * ur.nb_w;
        } else if (sd.format == 4u) {
            ur.nb_w  = static_cast<size_t>(head_dim / 32u) * 18u;
            ur.off_w = sd.off_w + row * ur.nb_w;
        } else if (sd.format == 5u && sidx < extra_gguf_dtypes.size()) {
            ur.nb_w = q4_gguf_row_bytes(extra_gguf_dtypes[sidx], head_dim);
            if (ur.nb_w == 0u) return false;
            ur.off_w = sd.off_w + row * ur.nb_w;
        } else {
            return false;
        }
        uniq_rows.push_back(ur);
        i = j;
    }

    if (stats != nullptr) {
        stats->unique_rows += uniq_rows.size();
        stats->dedup_saved += (miss_slots.size() >= uniq_rows.size())
            ? (miss_slots.size() - uniq_rows.size()) : 0u;
    }

    struct PageKey {
        int      fd;
        uint64_t page_off;
        bool operator==(const PageKey& o) const { return fd == o.fd && page_off == o.page_off; }
        bool operator<(const PageKey& o) const {
            return (fd != o.fd) ? (fd < o.fd) : (page_off < o.page_off);
        }
    };

    /* Adaptive O_DIRECT granularity: 512 B for low-M decode (auto-fallback 4096 B on 4K-sector FS),
     * 4096 B + <= 64 KiB coalescing for prefill (uniq_rows >= 32) to collapse neighboring rows! */
    const size_t min_align = (dio_align_io != nullptr && *dio_align_io >= 4096u) ? 4096u : 512u;
    uint64_t page_sz = (uniq_rows.size() < 32u && min_align == 512u) ? 512ull : 4096ull;
    constexpr uint64_t kMaxCoalesce = 65536ull;

    std::vector<PageKey> pages;
    uint8_t* slab_u8 = nullptr;
    uint64_t dio_reads_issued = 0u;

    auto fetch_pages = [&](uint64_t p_sz) -> bool {
        pages.clear();
        pages.reserve(uniq_rows.size() * 2u);
        auto add_range = [&](int fd, uint64_t off, size_t len) {
            if (fd < 0 || len == 0u) return;
            const uint64_t p0 = off & ~(p_sz - 1ull);
            const uint64_t p1 = (off + len - 1ull) & ~(p_sz - 1ull);
            for (uint64_t p = p0; p <= p1; p += p_sz) {
                pages.push_back({ fd, p });
            }
        };
        for (const auto& ur : uniq_rows) {
            const PleFileShardDesc& sd = shards[ur.sidx];
            add_range(sd.fd_w, ur.off_w, ur.nb_w);
            if (ur.nb_s > 0u) add_range(sd.fd_s, ur.off_s, ur.nb_s);
            if (ur.nb_b > 0u) add_range(sd.fd_b, ur.off_b, ur.nb_b);
        }
        if (pages.empty()) return true;

        /* Strictly monotonic sort by (fd, page_off) + dedup before coalescing into io_uring SQEs */
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());

        const size_t need_slab = pages.size() * static_cast<size_t>(p_sz);
        if (need_slab > dio_slab_cap) {
            if (dio_slab) { free(dio_slab); dio_slab = nullptr; dio_slab_cap = 0u; }
            const size_t alloc_sz = std::max<size_t>(need_slab, 65536u);
            if (posix_memalign(&dio_slab, 4096u, alloc_sz) != 0 || !dio_slab) return false;
            dio_slab_cap = alloc_sz;
        }
        slab_u8 = static_cast<uint8_t*>(dio_slab);

        std::vector<be_dio_req_t> uring_reqs;
        uring_reqs.reserve(pages.size());
        std::vector<size_t> eof_pages;

        auto is_full_page = [&](int fd, uint64_t poff) -> bool {
            auto it = fd_sizes.find(fd);
            return (it != fd_sizes.end()) && (poff + p_sz <= it->second);
        };

        for (size_t i = 0u; i < pages.size(); ) {
            if (!is_full_page(pages[i].fd, pages[i].page_off)) {
                eof_pages.push_back(i);
                ++i;
                continue;
            }
            size_t j = i + 1u;
            while (j < pages.size() &&
                   pages[j].fd == pages[i].fd &&
                   pages[j].page_off == pages[j - 1u].page_off + p_sz &&
                   (j - i) * p_sz < kMaxCoalesce &&
                   is_full_page(pages[j].fd, pages[j].page_off)) {
                ++j;
            }
            be_dio_req_t rq{};
            rq.fd          = pages[i].fd;
            rq.file_offset = pages[i].page_off;
            rq.dst_aligned = slab_u8 + i * static_cast<size_t>(p_sz);
            rq.byte_len    = (j - i) * static_cast<size_t>(p_sz);
            uring_reqs.push_back(rq);
            i = j;
        }

        dio_reads_issued = uring_reqs.size() + eof_pages.size();
        if (!uring_reqs.empty()) {
            bool io_ok = (raw_ring.ring_fd >= 0) && raw_ring.pread_batch(uring_reqs.data(), uring_reqs.size());
            if (!io_ok) {
                const uint32_t nth = (uring_reqs.size() >= 64u)
                    ? std::min<uint32_t>(16u, static_cast<uint32_t>(uring_reqs.size() / 4u)) : 1u;
                if (nth > 1u) {
                    std::atomic<size_t> next_i{0};
                    std::atomic<bool> par_ok{true};
                    std::vector<std::thread> io_pool;
                    io_pool.reserve(nth);
                    for (uint32_t th = 0u; th < nth; ++th) {
                        io_pool.emplace_back([&]() {
                            while (true) {
                                const size_t idx = next_i.fetch_add(1u, std::memory_order_relaxed);
                                if (idx >= uring_reqs.size() || !par_ok.load(std::memory_order_relaxed)) break;
                                const auto& rq = uring_reqs[idx];
                                size_t got = 0u;
                                while (got < rq.byte_len) {
                                    const ssize_t r = pread(rq.fd, static_cast<uint8_t*>(rq.dst_aligned) + got,
                                                            rq.byte_len - got, static_cast<off_t>(rq.file_offset + got));
                                    if (r < 0) { if (errno == EINTR) continue; par_ok.store(false); return; }
                                    if (r == 0) { par_ok.store(false); return; }
                                    got += static_cast<size_t>(r);
                                }
                            }
                        });
                    }
                    for (auto& t : io_pool) t.join();
                    if (!par_ok.load()) return false;
                } else {
                    for (const auto& rq : uring_reqs) {
                        size_t got = 0u;
                        while (got < rq.byte_len) {
                            const ssize_t r = pread(rq.fd, static_cast<uint8_t*>(rq.dst_aligned) + got,
                                                    rq.byte_len - got, static_cast<off_t>(rq.file_offset + got));
                            if (r < 0) { if (errno == EINTR) continue; return false; }
                            if (r == 0) return false;
                            got += static_cast<size_t>(r);
                        }
                    }
                }
            }
        }

        if (!eof_pages.empty()) {
            void* tail_buf = nullptr;
            if (posix_memalign(&tail_buf, 4096u, 4096u) != 0 || !tail_buf) {
                return false;
            }
            for (size_t pi : eof_pages) {
                const int fd = pages[pi].fd;
                const uint64_t poff = pages[pi].page_off;
                auto it = fd_sizes.find(fd);
                const size_t rem = (it != fd_sizes.end() && it->second > poff)
                    ? static_cast<size_t>(std::min<uint64_t>(p_sz, it->second - poff))
                    : static_cast<size_t>(p_sz);
                memset(slab_u8 + pi * static_cast<size_t>(p_sz), 0, static_cast<size_t>(p_sz));
                if (!q4_pread_odirect(fd, poff, slab_u8 + pi * static_cast<size_t>(p_sz), rem,
                                      tail_buf, 4096u, static_cast<size_t>(p_sz))) {
                    free(tail_buf);
                    return false;
                }
            }
            free(tail_buf);
        }
        return true;
    };

    if (!fetch_pages(page_sz)) {
        if (page_sz < 4096ull) {
            page_sz = 4096ull;
            if (dio_align_io != nullptr) *dio_align_io = 4096u;
            if (!fetch_pages(page_sz)) return false;
        } else {
            return false;
        }
    }
    if (keepalive != nullptr) keepalive->notify_activity();
    if (stats != nullptr) stats->dio_reads += dio_reads_issued;

    auto read_from_slab = [&](int fd, uint64_t off, size_t len, uint8_t* dst) -> bool {
        size_t done = 0u;
        while (done < len) {
            const uint64_t cur  = off + done;
            const uint64_t poff = cur & ~(page_sz - 1ull);
            const size_t   in_p = static_cast<size_t>(cur - poff);
            const size_t   take = std::min<size_t>(len - done, static_cast<size_t>(page_sz) - in_p);
            const PageKey  key{ fd, poff };
            auto it = std::lower_bound(pages.begin(), pages.end(), key);
            if (it == pages.end() || !(*it == key)) return false;
            const size_t pi = static_cast<size_t>(it - pages.begin());
            memcpy(dst + done, slab_u8 + pi * static_cast<size_t>(page_sz) + in_p, take);
            done += take;
        }
        return true;
    };

    /* Decode each UNIQUE row ONCE into float[head_dim], scatter to all duplicate slots, then insert into LRU! */
    std::vector<float> uniq_decoded;
    if (use_lru && uniq_rows.size() >= 256u) {
        uniq_decoded.resize(uniq_rows.size() * static_cast<size_t>(head_dim));
    }

    auto unpack_unique = [&](size_t uidx, std::vector<uint8_t>& rw, std::vector<uint8_t>& rs,
                             std::vector<uint8_t>& rb, float* dec_buf) -> bool {
        const UniqRow& ur = uniq_rows[uidx];
        const PleFileShardDesc& sd = shards[ur.sidx];
        if (rw.size() < ur.nb_w) rw.resize(ur.nb_w);
        if (!read_from_slab(sd.fd_w, ur.off_w, ur.nb_w, rw.data())) return false;

        if (sd.format == 0u) {
            const float fsc = sd.fp8_scales ? sd.fp8_scales[sd.fp8_per_row ? ur.row : 0u] : 1.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                dec_buf[d] = bloodengine::spark::qwen4::detail::host_read_elem_dt(rw.data(), sd.w_dt, d) * fsc;
            }
        } else if (sd.format == 1u) {
            if (rs.size() < ur.nb_s) rs.resize(ur.nb_s);
            if (rb.size() < ur.nb_b) rb.resize(ur.nb_b);
            if (!read_from_slab(sd.fd_s, ur.off_s, ur.nb_s, rs.data()) ||
                !read_from_slab(sd.fd_b, ur.off_b, ur.nb_b, rb.data())) return false;
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(rw.data());
            const uint32_t mask = (sd.bits >= 32u) ? 0xFFFFFFFFu : ((1u << sd.bits) - 1u);
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const uint32_t bit = d * sd.bits;
                const uint32_t wi  = bit >> 5u;
                const uint32_t sh  = bit & 31u;
                uint32_t q = wp[wi] >> sh;
                if (sh + sd.bits > 32u) q |= wp[wi + 1u] << (32u - sh);
                const uint32_t g = d / sd.gs;
                const float sc = bloodengine::spark::qwen4::detail::host_read_elem_dt(rs.data(), sd.s_dt, g);
                const float bi = bloodengine::spark::qwen4::detail::host_read_elem_dt(rb.data(), sd.b_dt, g);
                dec_buf[d] = static_cast<float>(q & mask) * sc + bi;
            }
        } else if (sd.format == 2u) {
            float r_scale = 1.0f;
            if (sd.fd_s >= 0 && ur.nb_s > 0u) {
                if (rs.size() < ur.nb_s) rs.resize(ur.nb_s);
                if (!read_from_slab(sd.fd_s, ur.off_s, ur.nb_s, rs.data())) return false;
                r_scale = bloodengine::spark::qwen4::detail::host_read_elem_dt(rs.data(), sd.s_dt, 0u);
            }
            const float* sc_ptr = (sd.fd_s >= 0) ? &r_scale : nullptr;
            q4_exl3_dequant_row_trellis_1d(
                reinterpret_cast<const uint16_t*>(rw.data()),
                1u, head_dim, sd.bits, sd.exl3_var, 0u,
                sc_ptr, nullptr, nullptr, nullptr, dec_buf, sd.exl3_bitord);
        } else if (sd.format == 3u) {
            const uint32_t nb32 = head_dim / 32u;
            for (uint32_t b = 0u; b < nb32; ++b) {
                const uint8_t* bp = rw.data() + static_cast<size_t>(b) * 34u;
                uint16_t d16 = 0u; memcpy(&d16, bp, 2u);
                const float sc = bloodengine::spark::qwen4::detail::host_f16_bits_to_f32(d16);
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
                for (uint32_t k = 0u; k < 32u; ++k) dec_buf[b * 32u + k] = static_cast<float>(qs[k]) * sc;
            }
        } else if (sd.format == 4u) {
            const uint32_t nb32 = head_dim / 32u;
            for (uint32_t b = 0u; b < nb32; ++b) {
                const uint8_t* bp = rw.data() + static_cast<size_t>(b) * 18u;
                uint16_t d16 = 0u; memcpy(&d16, bp, 2u);
                const float sc = bloodengine::spark::qwen4::detail::host_f16_bits_to_f32(d16);
                const uint8_t* qs = bp + 2u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dec_buf[b * 32u + k]       = static_cast<float>(static_cast<int>(qs[k] & 0x0Fu) - 8) * sc;
                    dec_buf[b * 32u + k + 16u] = static_cast<float>(static_cast<int>(qs[k] >> 4u) - 8) * sc;
                }
            }
        } else if (sd.format == 5u && ur.sidx < extra_gguf_dtypes.size()) {
            if (!q4_dequant_gguf_row_host(extra_gguf_dtypes[ur.sidx], rw.data(), head_dim, dec_buf)) return false;
        } else {
            return false;
        }

        for (size_t k = ur.slot_begin; k < ur.slot_end; ++k) {
            float* dst = out_emb + static_cast<size_t>(miss_slots[k].m) * ple_dim +
                         static_cast<size_t>(miss_slots[k].h) * head_dim;
            if (sd.format == 2u && sd.head_biases != nullptr) {
                const float* hb = sd.head_biases + static_cast<size_t>(miss_slots[k].h) * head_dim;
                for (uint32_t d = 0u; d < head_dim; ++d) dst[d] = dec_buf[d] + hb[d];
            } else {
                memcpy(dst, dec_buf, static_cast<size_t>(head_dim) * sizeof(float));
            }
        }
        return true;
    };

    if (uniq_rows.size() >= 256u) {
        const uint32_t nth = std::min<uint32_t>(8u, static_cast<uint32_t>(uniq_rows.size() / 64u));
        std::vector<uint8_t> th_ok(nth, 1u);
        std::vector<std::thread> pool;
        pool.reserve(nth);
        for (uint32_t th = 0u; th < nth; ++th) {
            pool.emplace_back([&, th]() {
                std::vector<uint8_t> rw(1024u), rs(256u), rb(256u);
                std::vector<float> local_dec(head_dim);
                for (size_t u = th; u < uniq_rows.size(); u += nth) {
                    float* dbuf = use_lru
                        ? (uniq_decoded.data() + u * static_cast<size_t>(head_dim))
                        : local_dec.data();
                    if (!unpack_unique(u, rw, rs, rb, dbuf)) { th_ok[th] = 0u; break; }
                }
            });
        }
        for (auto& t : pool) t.join();
        for (uint8_t ok_v : th_ok) if (!ok_v) return false;
        if (use_lru) {
            for (size_t u = 0u; u < uniq_rows.size(); ++u) {
                lru_cache->insert(uniq_rows[u].key, uniq_decoded.data() + u * static_cast<size_t>(head_dim));
            }
        }
    } else {
        std::vector<uint8_t> rw(1024u), rs(256u), rb(256u);
        std::vector<float> local_dec(head_dim);
        for (size_t u = 0u; u < uniq_rows.size(); ++u) {
            if (!unpack_unique(u, rw, rs, rb, local_dec.data())) return false;
            if (use_lru) lru_cache->insert(uniq_rows[u].key, local_dec.data());
        }
    }
    return true;
}

/* Wave 26C Helpers: GGUF 3D MoE codec mapping, All-20 GGUF DP4A M=1..16 fallback, & EXL3 3D MoE loader */
static inline bool q4_be_mat_to_gmoe_codec(
    const BeMatrix& m, uint32_t K,
    bloodengine::spark::gguf_moe::GgufMoeCodecId& out_codec,
    size_t& out_row_bytes)
{
    using namespace bloodengine::spark::gguf_moe;
    if (!m.d_w || m.d_bias || m.d_signs || K == 0u) return false;
    auto set256 = [&](GgufMoeCodecId c, size_t bsz) -> bool {
        if ((K & 255u) != 0u) return false;
        out_codec = c; out_row_bytes = static_cast<size_t>(K >> 8u) * bsz; return true;
    };
    auto set32 = [&](GgufMoeCodecId c, size_t bsz) -> bool {
        if ((K & 31u) != 0u) return false;
        out_codec = c; out_row_bytes = static_cast<size_t>(K >> 5u) * bsz; return true;
    };
    switch (m.kind) {
        case MAT_GGUF_Q4_K:   return set256(GMOE_Q4_K,   144u);
        case MAT_GGUF_Q5_K:   return set256(GMOE_Q5_K,   176u);
        case MAT_GGUF_Q6_K:   return set256(GMOE_Q6_K,   210u);
        case MAT_GGUF_Q2_K:   return set256(GMOE_Q2_K,    84u);
        case MAT_GGUF_Q3_K:   return set256(GMOE_Q3_K,   110u);
        case MAT_GGUF_Q4_0:   return set32 (GMOE_Q4_0,    18u);
        case MAT_GGUF_Q8_0:   return set32 (GMOE_Q8_0,    34u);
        case MAT_GGUF_IQ4_NL: return set32 (GMOE_IQ4_NL,  18u);
        case MAT_GGUF_EXT:
            switch (m.bits) {
                case 23u: return set256(GMOE_IQ4_XS,  136u);
                case 21u: return set256(GMOE_IQ3_S,   110u);
                case 18u: return set256(GMOE_IQ3_XXS,  98u);
                case 22u: return set256(GMOE_IQ2_S,    82u);
                case 17u: return set256(GMOE_IQ2_XS,   74u);
                case 16u: return set256(GMOE_IQ2_XXS,  66u);
                case 19u: return set256(GMOE_IQ1_S,    50u);
                case 29u: return set256(GMOE_IQ1_M,    56u);
                case 39u: return set32 (GMOE_MXFP4,    17u);
                default:  return false;
            }
        default: return false;
    }
}

/* The same for a tensor that is still in the file. */
static inline bool q4_gguf_dtype_to_gmoe_codec(
    const std::string& dtype, uint32_t K,
    bloodengine::spark::gguf_moe::GgufMoeCodecId& out_codec, size_t& out_row_bytes)
{
    static const struct { const char* name; MatKind kind; } kinds[] = {
        { "GGUF_Q4_0", MAT_GGUF_Q4_0 }, { "GGUF_Q8_0", MAT_GGUF_Q8_0 }, { "GGUF_IQ4_NL", MAT_GGUF_IQ4_NL },
        { "GGUF_Q2_K", MAT_GGUF_Q2_K }, { "GGUF_Q3_K", MAT_GGUF_Q3_K }, { "GGUF_Q4_K", MAT_GGUF_Q4_K },
        { "GGUF_Q5_K", MAT_GGUF_Q5_K }, { "GGUF_Q6_K", MAT_GGUF_Q6_K } };
    BeMatrix probe{};
    for (const auto& k : kinds) if (dtype == k.name) probe.kind = k.kind;
    if (dtype.rfind("GGUF_EXT:", 0) == 0) {
        probe.kind = MAT_GGUF_EXT;
        probe.bits = static_cast<uint32_t>(atoi(dtype.c_str() + 9));
    }
    uint8_t mark = 0u; /* never read: the check only wants a matrix that is there */
    probe.d_w = &mark;
    return q4_be_mat_to_gmoe_codec(probe, K, out_codec, out_row_bytes);
}

static inline bool q4_try_gguf_ext_dp4a_m1_16(
    be_engine* e, const BeMatrix& w, const float* d_x, float* d_y, uint32_t M, bool add_bias)
{
    if (M == 0u || M > 16u || !e->d_xq8 || w.K > e->xq8_max_k || w.d_signs != nullptr) return false;
    using namespace bloodengine::spark::gguf_dp4a;
    bool hit = false;
    auto quant_x = [&]() {
        launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
        e->cur_launches++;
    };
    if (w.kind == MAT_GGUF_Q2_K && (w.K & 255u) == 0u) {
        quant_x(); launch_gguf_dp4a_q2_k(w.d_w, e->d_xq8, e->d_xsc, e->d_xsum, d_y, M, w.N, w.K, e->stream, true); hit = true;
    } else if (w.kind == MAT_GGUF_Q3_K && (w.K & 255u) == 0u) {
        quant_x(); launch_gguf_dp4a_q3_k(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true); hit = true;
    } else if (w.kind == MAT_GGUF_Q4_1 && (w.K & 31u) == 0u) {
        quant_x(); launch_gguf_dp4a_q4_1(w.d_w, e->d_xq8, e->d_xsc, e->d_xsum, d_y, M, w.N, w.K, e->stream, true); hit = true;
    } else if (w.kind == MAT_GGUF_Q5_0 && (w.K & 31u) == 0u) {
        quant_x(); launch_gguf_dp4a_q5_0(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true); hit = true;
    } else if (w.kind == MAT_GGUF_Q5_1 && (w.K & 31u) == 0u) {
        quant_x(); launch_gguf_dp4a_q5_1(w.d_w, e->d_xq8, e->d_xsc, e->d_xsum, d_y, M, w.N, w.K, e->stream, true); hit = true;
    } else if (w.kind == MAT_GGUF_EXT) {
        if (w.bits == 39u && (w.K & 31u) == 0u) {
            quant_x(); launch_gguf_dp4a_mxfp4(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true); hit = true;
        } else if ((w.K & 255u) == 0u) {
            switch (w.bits) {
                case 15u: quant_x(); launch_gguf_dp4a_q8_k   (w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true); hit = true; break;
                case 16u: quant_x(); launch_gguf_dp4a_iq2_xxs(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true); hit = true; break;
                case 17u: quant_x(); launch_gguf_dp4a_iq2_xs (w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true); hit = true; break;
                case 18u: quant_x(); launch_gguf_dp4a_iq3_xxs(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true); hit = true; break;
                case 19u: quant_x(); launch_gguf_dp4a_iq1_s  (w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true); hit = true; break;
                case 21u: quant_x(); launch_gguf_dp4a_iq3_s  (w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true); hit = true; break;
                case 22u: quant_x(); launch_gguf_dp4a_iq2_s  (w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true); hit = true; break;
                case 29u: quant_x(); launch_gguf_dp4a_iq1_m  (w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true); hit = true; break;
                default: break;
            }
        }
    }
    if (!hit) return false;
    e->cur_launches++;
    if (add_bias && w.d_bias) {
        k_eng_add_bias_rows<<<dim3((w.N + 255u) / 256u, M), 256, 0, e->stream>>>(d_y, w.d_bias, M, w.N);
        e->cur_launches++;
    }
    return true;
}

static inline bool q4_load_exl3_per_expert(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    bloodengine::spark::moe3d::Moe3DProj& out,
    uint64_t& tot_bytes)
{
    using namespace bloodengine::spark::moe3d;
    out = Moe3DProj{};
    if (e_count == 0u || (k_full & 127u) != 0u) return false;
    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    if (!ts.has(p0 + ".trellis") || (!ts.has(p0 + ".suh") && !ts.has(p0 + ".su")) ||
        (!ts.has(p0 + ".svh") && !ts.has(p0 + ".sv"))) return false;

    const TensorEntry* pt0 = ts.get(p0 + ".trellis");
    if (!pt0 || pt0->shape.size() != 3u) return false;
    const uint32_t tk      = static_cast<uint32_t>(pt0->shape[0]);
    const uint32_t tn      = static_cast<uint32_t>(pt0->shape[1]);
    const uint32_t words   = static_cast<uint32_t>(pt0->shape[2]);
    const uint32_t bits2   = words >> 3u;
    const uint32_t k_pad   = tk << 4u;
    const uint32_t n_pad   = tn << 4u;
    const uint32_t variant = ts.has(p0 + ".mul1") ? 2u : (ts.has(p0 + ".mcg") ? 1u : 0u);
    if (bits2 < 2u || bits2 > 16u || (words & 7u) != 0u || k_pad != k_full ||
        n_pad < n_full || (n_pad & 127u) != 0u) return false;

    const size_t trel_per_e = static_cast<size_t>(tk) * tn * words;
    std::vector<uint16_t> htrel(static_cast<size_t>(e_count) * trel_per_e);
    std::vector<float>    hsu  (static_cast<size_t>(e_count) * k_full);
    std::vector<float>    hsv  (static_cast<size_t>(e_count) * n_full);

    auto read_exl3_side = [&](const TensorStore& store, const std::string& pfx,
                              const char* sf, const char* si, uint32_t cnt, float* dst) -> bool {
        if (store.has(pfx + sf)) {
            std::vector<uint8_t> raw;
            if (!store.read_tensor_host(pfx + sf, raw)) return false;
            const TensorEntry* pe = store.get(pfx + sf);
            if (!pe) return false;
            for (uint32_t i = 0u; i < cnt; ++i) dst[i] = host_elem_to_f32(raw.data(), pe->dtype, i);
            return true;
        }
        if (store.has(pfx + si)) {
            std::vector<uint8_t> raw;
            if (!store.read_tensor_host(pfx + si, raw)) return false;
            const TensorEntry* pe = store.get(pfx + si);
            if (!pe) return false;
            if (pe->dtype == "F16" || pe->dtype == "BF16" || pe->dtype == "F32") {
                for (uint32_t i = 0u; i < cnt; ++i) dst[i] = host_elem_to_f32(raw.data(), pe->dtype, i);
            } else {
                const uint16_t* pk = reinterpret_cast<const uint16_t*>(raw.data());
                for (uint32_t i = 0u; i < cnt; ++i) dst[i] = ((pk[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
            }
            return true;
        }
        return false;
    };

    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* pt = ts.get(ep + ".trellis");
        if (!pt || pt->shape.size() != 3u || pt->shape[0] != tk || pt->shape[1] != tn || pt->shape[2] != words) return false;
        if (!ts.read_slice(pt->file, pt->data_off,
                           htrel.data() + static_cast<size_t>(ei) * trel_per_e,
                           trel_per_e * sizeof(uint16_t))) return false;
        if (!read_exl3_side(ts, ep, ".suh", ".su", k_full, hsu.data() + static_cast<size_t>(ei) * k_full)) return false;
        if (!read_exl3_side(ts, ep, ".svh", ".sv", n_full, hsv.data() + static_cast<size_t>(ei) * n_full)) return false;
    }

    void* d_w = nullptr;
    float *d_sv = nullptr, *d_su = nullptr;
    if (cudaMalloc(&d_w,  htrel.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_sv, hsv.size()   * sizeof(float))    != cudaSuccess ||
        cudaMalloc(&d_su, hsu.size()   * sizeof(float))    != cudaSuccess) {
        if (d_w)  cudaFree(d_w);
        if (d_sv) cudaFree(d_sv);
        if (d_su) cudaFree(d_su);
        return false;
    }
    cudaMemcpy(d_w,  htrel.data(), htrel.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sv, hsv.data(),   hsv.size()   * sizeof(float),    cudaMemcpyHostToDevice);
    cudaMemcpy(d_su, hsu.data(),   hsu.size()   * sizeof(float),    cudaMemcpyHostToDevice);
    tot_bytes += htrel.size() * sizeof(uint16_t) + (hsv.size() + hsu.size()) * sizeof(float);

    out.kind = MOE3D_EXL3;
    out.E = e_count; out.N = n_full; out.K = k_full;
    out.bits = (bits2 + 1u) >> 1u;
    out.exl3_bits2 = bits2;
    out.exl3_variant = variant;
    out.exl3_n_pad = n_pad;
    out.exl3_k_pad = k_pad;
    out.exl3_su_per_expert = 1u;
    out.row_offset = 0u; out.stride_n = n_full;
    out.d_w = d_w; out.d_s = d_sv; out.d_su = d_su;
    return true;
}

static inline bool q4_convert_hc_mat_to_affine8_g32(
    BeMatrix& m, cudaStream_t stream, uint64_t& tot_bytes, bool allow_dense_repack = false)
{
    static const bool en = []() {
        const char* v = getenv("BE_Q4_HC_AFFINE8");
        return !(v && v[0] == '0');
    }();
    if (!en || !m.d_w || m.d_bias || m.d_signs || m.N == 0u || m.K == 0u || (m.K & 15u) != 0u) return false;

    const bool is_f16  = allow_dense_repack && (m.kind == MAT_F16)  && (m.N >= 16u);
    const bool is_bf16 = allow_dense_repack && (m.kind == MAT_BF16) && (m.N >= 16u);
    bloodengine::spark::qwen4::Qwen4HcWeightKind dummy{};
    if (!is_f16 && !is_bf16 && q4_hc_mat_ok(m, dummy)) return false;

    const bool k_mod32 = ((m.K & 31u) == 0u);
    const bool is_q8   = k_mod32 && (m.kind == MAT_GGUF_Q8_0);
    const bool is_q4k  = (m.kind == MAT_GGUF_Q4_K && (m.K & 255u) == 0u);
    const bool is_q6k  = (m.kind == MAT_GGUF_Q6_K && (m.K & 255u) == 0u);
    const bool is_exl  = (m.kind == MAT_EXL3 && (m.K & 127u) == 0u &&
                          (m.exl3_n_pad & 127u) == 0u && m.N <= m.exl3_n_pad);
    if (!is_q8 && !is_q4k && !is_q6k && !is_exl && !is_f16 && !is_bf16) return false;

    const uint32_t N   = m.N;
    const uint32_t K   = m.K;
    const bool k_mod64 = ((K & 63u) == 0u);
    const uint32_t gs  = ((is_f16 || is_bf16) && k_mod64) ? 64u : (k_mod32 ? 32u : 16u);
    const uint32_t wpr = K >> 2u;
    const uint32_t gpr = K / gs;
    const size_t w_bytes = static_cast<size_t>(N) * wpr * sizeof(uint32_t);
    const size_t s_bytes = static_cast<size_t>(N) * gpr * sizeof(__nv_bfloat16);
    uint32_t*      new_w = nullptr;
    __nv_bfloat16* new_s = nullptr;
    __nv_bfloat16* new_b = nullptr;
    if (cudaMalloc(&new_w, w_bytes) != cudaSuccess ||
        cudaMalloc(&new_s, s_bytes) != cudaSuccess ||
        cudaMalloc(&new_b, s_bytes) != cudaSuccess) {
        if (new_w) cudaFree(new_w);
        if (new_s) cudaFree(new_s);
        if (new_b) cudaFree(new_b);
        return false;
    }

    if (is_q8) {
        bloodengine::cuda_math::be_launch_pdl(
            stream, dim3((gpr + 7u) >> 3u, N), dim3(256u), 0u, true,
            bloodengine::spark::qwen4::k_q4_q8_0_to_affine8_g32_pdl,
            reinterpret_cast<const uint8_t*>(m.d_w), new_w, new_s, new_b, N, K);
    } else if (is_q4k) {
        bloodengine::cuda_math::be_launch_pdl(
            stream, dim3(K >> 8u, N), dim3(256u), 0u, true,
            bloodengine::spark::qwen4::k_q4_q4_k_to_affine8_g32_pdl,
            reinterpret_cast<const uint8_t*>(m.d_w), new_w, new_s, new_b, N, K);
    } else if (is_q6k) {
        bloodengine::cuda_math::be_launch_pdl(
            stream, dim3(K >> 8u, N), dim3(256u), 0u, true,
            bloodengine::spark::qwen4::k_q4_q6_k_to_affine8_g32_pdl,
            reinterpret_cast<const uint8_t*>(m.d_w), new_w, new_s, new_b, N, K);
    } else if (is_f16) {
        if (gs == 64u) {
            bloodengine::cuda_math::be_launch_pdl(
                stream, dim3((gpr + 7u) >> 3u, N), dim3(256u), 0u, true,
                bloodengine::spark::qwen4::k_q4_f16_to_affine8_g64_pdl,
                reinterpret_cast<const __half*>(m.d_w), new_w, new_s, new_b, N, K);
        } else if (gs == 32u) {
            bloodengine::cuda_math::be_launch_pdl(
                stream, dim3((gpr + 7u) >> 3u, N), dim3(256u), 0u, true,
                bloodengine::spark::qwen4::k_q4_f16_to_affine8_g32_pdl,
                reinterpret_cast<const __half*>(m.d_w), new_w, new_s, new_b, N, K);
        } else {
            bloodengine::cuda_math::be_launch_pdl(
                stream, dim3((gpr + 15u) >> 4u, N), dim3(256u), 0u, true,
                bloodengine::spark::qwen4::k_q4_f16_to_affine8_g16_pdl,
                reinterpret_cast<const __half*>(m.d_w), new_w, new_s, new_b, N, K);
        }
    } else if (is_bf16) {
        if (gs == 64u) {
            bloodengine::cuda_math::be_launch_pdl(
                stream, dim3((gpr + 7u) >> 3u, N), dim3(256u), 0u, true,
                bloodengine::spark::qwen4::k_q4_bf16_to_affine8_g64_pdl,
                reinterpret_cast<const __nv_bfloat16*>(m.d_w), new_w, new_s, new_b, N, K);
        } else if (gs == 32u) {
            bloodengine::cuda_math::be_launch_pdl(
                stream, dim3((gpr + 7u) >> 3u, N), dim3(256u), 0u, true,
                bloodengine::spark::qwen4::k_q4_bf16_to_affine8_g32_pdl,
                reinterpret_cast<const __nv_bfloat16*>(m.d_w), new_w, new_s, new_b, N, K);
        } else {
            bloodengine::cuda_math::be_launch_pdl(
                stream, dim3((gpr + 15u) >> 4u, N), dim3(256u), 0u, true,
                bloodengine::spark::qwen4::k_q4_bf16_to_affine8_g16_pdl,
                reinterpret_cast<const __nv_bfloat16*>(m.d_w), new_w, new_s, new_b, N, K);
        }
    } else {
        __nv_bfloat16* tmp_bf = nullptr;
        if (cudaMalloc(&tmp_bf, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16)) != cudaSuccess) {
            cudaFree(new_w); cudaFree(new_s); cudaFree(new_b);
            return false;
        }
        const cudaError_t derr = bloodengine::spark::exl3::launch_exl3_decode_tile_bf16(
            reinterpret_cast<const uint16_t*>(m.d_w), m.d_exl3_su, m.d_exl3_sv, tmp_bf,
            m.exl3_n_pad, K, 0u, N, m.bits, m.exl3_variant, stream, true);
        if (derr != cudaSuccess) {
            cudaFree(tmp_bf); cudaFree(new_w); cudaFree(new_s); cudaFree(new_b);
            return false;
        }
        bloodengine::cuda_math::be_launch_pdl(
            stream, dim3((gpr + 7u) >> 3u, N), dim3(256u), 0u, true,
            bloodengine::spark::qwen4::k_q4_bf16_to_affine8_g32_pdl,
            tmp_bf, new_w, new_s, new_b, N, K);
        cudaStreamSynchronize(stream);
        cudaFree(tmp_bf);
    }

    if (!is_exl) cudaStreamSynchronize(stream);
    const uint64_t old_bytes = m.bytes;
    m.free_gpu();
    m.kind  = MAT_JANG_AFFINE;
    m.N     = N;
    m.K     = K;
    m.bits  = 8u;
    m.gs    = gs;
    m.wpr   = wpr;
    m.d_w   = new_w;
    m.d_s   = new_s;
    m.d_b   = new_b;
    m.bytes = w_bytes + 2u * s_bytes;
    if (tot_bytes >= old_bytes) tot_bytes -= old_bytes;
    tot_bytes += m.bytes;
    return true;
}

/* True codec column-sharding alignment requirement for a stored matrix in TensorStore. */
static inline uint32_t q4_matrix_col_shard_align(
    const TensorStore& ts, const std::string& prefix, uint32_t full_K)
{
    using namespace bloodengine::spark::qwen4;
    if (ts.has(prefix + ".trellis"))   return q4_codec_col_shard_align(Q4_ALIGN_EXL3);
    if (ts.has(prefix + ".jt_packed")) return q4_codec_col_shard_align(Q4_ALIGN_JANGT);
    if (ts.has(prefix + ".weight") && ts.has(prefix + ".scales") && ts.has(prefix + ".biases")) {
        const TensorEntry* ps = ts.get(prefix + ".scales");
        const uint32_t gpr = (ps && !ps->shape.empty()) ? static_cast<uint32_t>(ps->shape.back()) : 0u;
        const uint32_t gs  = (gpr > 0u && full_K >= gpr) ? (full_K / gpr) : 64u;
        return q4_codec_col_shard_align(Q4_ALIGN_AFFINE, gs);
    }
    if (ts.has(prefix + ".weight") && ts.has(prefix + ".weight_scale_inv")) {
        return q4_codec_col_shard_align(Q4_ALIGN_BLOCK_FP8);
    }
    if (ts.has(prefix + ".weight") && ts.has(prefix + ".weight_scale")) {
        const TensorEntry* pw = ts.get(prefix + ".weight");
        if (pw && pw->dtype == "U8" && !pw->shape.empty() && pw->shape.back() == (full_K >> 1u)) {
            return q4_codec_col_shard_align(Q4_ALIGN_NVFP4);
        }
        return q4_codec_col_shard_align(Q4_ALIGN_MXFP8);
    }
    const TensorEntry* pw = ts.get(prefix + ".weight");
    if (!pw) pw = ts.get(prefix);
    if (pw && pw->dtype.rfind("GGUF_", 0) == 0) {
        if (pw->dtype == "GGUF_Q4_0" || pw->dtype == "GGUF_Q4_1" ||
            pw->dtype == "GGUF_Q5_0" || pw->dtype == "GGUF_Q5_1" ||
            pw->dtype == "GGUF_Q8_0" || pw->dtype == "GGUF_IQ4_NL") {
            return q4_codec_col_shard_align(Q4_ALIGN_GGUF_QK32);
        }
        return q4_codec_col_shard_align(Q4_ALIGN_GGUF_QK256);
    }
    return q4_codec_col_shard_align(Q4_ALIGN_DENSE, 32u);
}

/* Arbitrary 128-aligned EXL3 2D trellis row/col slice loader (avoids read_matrix's base_r==0 full_row_slice bug!). */
static inline bool q4_load_exl3_slice(
    const TensorStore& ts, const std::string& prefix,
    uint32_t full_N, uint32_t full_K,
    uint32_t r_start, uint32_t r_cnt,
    uint32_t c_start, uint32_t c_cnt,
    BeMatrix& out, uint64_t& tot_bytes, bool allow_bias = true)
{
    const TensorEntry* pt = ts.get(prefix + ".trellis");
    if (!pt || pt->shape.size() != 3u) return false;
    const uint32_t tk = static_cast<uint32_t>(pt->shape[0]);
    const uint32_t tn = static_cast<uint32_t>(pt->shape[1]);
    const uint32_t words = static_cast<uint32_t>(pt->shape[2]);
    const uint32_t full_k_pad = tk * 16u;
    const uint32_t full_n_pad = tn * 16u;
    const uint32_t bits2 = words >> 3u;
    if ((words & 7u) != 0u || bits2 < 2u || bits2 > 16u ||
        full_k_pad != full_K || full_N > full_n_pad ||
        (r_start & 127u) != 0u || (r_cnt & 127u) != 0u || (r_start + r_cnt > full_n_pad) ||
        (c_start & 127u) != 0u || (c_cnt & 127u) != 0u || (c_start + c_cnt > full_k_pad)) {
        return false;
    }
    auto read_side = [&](const std::string& a, const std::string& b, std::vector<float>& vec) -> bool {
        const std::string hit = ts.has(a) ? a : (ts.has(b) ? b : "");
        if (hit.empty()) return false;
        const TensorEntry* pe = ts.get(hit);
        std::vector<uint8_t> raw;
        if (!pe || !ts.read_tensor_host(hit, raw)) return false;
        uint64_t ne = 1u; for (uint64_t d : pe->shape) ne *= d;
        vec.resize(static_cast<size_t>(ne));
        for (size_t i = 0u; i < vec.size(); ++i) vec[i] = host_elem_to_f32(raw.data(), pe->dtype, i);
        return true;
    };
    std::vector<float> su, sv;
    if (!read_side(prefix + ".suh", prefix + ".su", su) ||
        !read_side(prefix + ".svh", prefix + ".sv", sv) ||
        su.size() < static_cast<size_t>(c_start + c_cnt) ||
        sv.size() < static_cast<size_t>(r_start + r_cnt)) {
        return false;
    }
    const uint32_t tk_off = c_start >> 4u;
    const uint32_t tk_loc = c_cnt   >> 4u;
    const uint32_t tn_off = r_start >> 4u;
    const uint32_t tn_loc = r_cnt   >> 4u;
    const size_t trel_elems = static_cast<size_t>(tk_loc) * tn_loc * words;
    const size_t trel_bytes = trel_elems * sizeof(uint16_t);
    std::vector<uint16_t> htrel(trel_elems);
    if (tn_loc == tn) {
        const uint64_t off = pt->data_off + static_cast<uint64_t>(tk_off) * tn * words * sizeof(uint16_t);
        if (!ts.read_slice(pt->file, off, htrel.data(), trel_bytes)) return false;
    } else {
        const size_t slice_rb  = static_cast<size_t>(tn_loc) * words * sizeof(uint16_t);
        const size_t full_k_st = static_cast<size_t>(tn) * words * sizeof(uint16_t);
        const uint64_t col_off = static_cast<uint64_t>(tn_off) * words * sizeof(uint16_t);
        for (uint32_t ik = 0u; ik < tk_loc; ++ik) {
            const uint64_t off = pt->data_off + static_cast<uint64_t>(tk_off + ik) * full_k_st + col_off;
            if (!ts.read_slice(pt->file, off,
                               reinterpret_cast<uint8_t*>(htrel.data()) + static_cast<size_t>(ik) * slice_rb,
                               slice_rb)) return false;
        }
    }
    out.kind = MAT_EXL3;
    out.N = r_cnt;
    out.K = c_cnt;
    out.bits = bits2;
    out.wpr = words;
    out.exl3_n_pad = r_cnt;
    out.exl3_variant = ts.has(prefix + ".mcg") ? 1u : (ts.has(prefix + ".qtip") ? 0u : 2u);
    if (cudaMalloc(&out.d_w, trel_bytes) != cudaSuccess ||
        cudaMalloc(&out.d_exl3_su, static_cast<size_t>(c_cnt) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&out.d_exl3_sv, static_cast<size_t>(r_cnt) * sizeof(float)) != cudaSuccess) {
        out.free_gpu();
        return false;
    }
    cudaMemcpy(out.d_w, htrel.data(), trel_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(out.d_exl3_su, su.data() + c_start, static_cast<size_t>(c_cnt) * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(out.d_exl3_sv, sv.data() + r_start, static_cast<size_t>(r_cnt) * sizeof(float), cudaMemcpyHostToDevice);
    out.bytes = trel_bytes + static_cast<size_t>(c_cnt + r_cnt) * sizeof(float);
    tot_bytes += out.bytes;
    if (allow_bias && ts.has(prefix + ".bias") && c_start == 0u) {
        load_vec_f32(ts, prefix + ".bias", &out.d_bias, nullptr, &tot_bytes, r_start, r_cnt);
    }
    return true;
}

static inline bool q4_load_slice(
    const TensorStore& ts, const std::string& prefix,
    uint32_t full_N, uint32_t full_K,
    uint32_t r_start, uint32_t r_cnt,
    uint32_t c_start, uint32_t c_cnt,
    BeMatrix& out, uint64_t& tot_bytes, bool allow_bias = true)
{
    if (ts.has(prefix + ".trellis") && (r_cnt < full_N || c_cnt < full_K)) {
        if (q4_load_exl3_slice(ts, prefix, full_N, full_K, r_start, r_cnt, c_start, c_cnt, out, tot_bytes, allow_bias)) {
            return true;
        }
    }
    return load_matrix(ts, prefix, r_cnt, full_K, 0u, 0u, 1u, 0u, out, tot_bytes, allow_bias,
                       r_start, {}, c_start, c_cnt);
}

/* Uneven-safe Block-16 cyclic LM Head loader supporting TP=1/2/3/4 across JANG Affine, Dense, and GGUF! */
static inline bool q4_load_lm_head_b16(
    const TensorStore& ts, const std::string& lm_name,
    uint32_t V, uint32_t H,
    uint32_t tp_rank, uint32_t tp_ws,
    BeMatrix& out, bool& sharded_b16, uint64_t& tot_bytes)
{
    using namespace bloodengine::spark::qwen4;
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

    const uint32_t n_loc   = q4_b16_local_rows(V, tp_rank, tp_ws);
    const uint32_t my_blks = n_loc >> 4u;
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

    const std::string wname = ts.has(lm_name + ".weight") ? (lm_name + ".weight") : lm_name;
    const TensorEntry* pw   = ts.get(wname);
    if (pw && pw->shape.size() == 2 && pw->shape[0] == V && pw->shape[1] == H) {
        /* 2. Dense BF16 / F16 / F32 */
        if (pw->dtype == "BF16" || pw->dtype == "F16" || pw->dtype == "F32") {
            const size_t esz = (pw->dtype == "F32") ? 4u : 2u;
            const size_t rb  = static_cast<size_t>(H) * esz;
            std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * rb);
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
        /* 3. GGUF LM Head (Q8_0 / Q4_K / Q5_K / Q6_K / Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q2_K / Q3_K / IQ4_NL) */
        if (pw->dtype.rfind("GGUF_", 0) == 0) {
            MatKind gk = MAT_NONE;
            if      (pw->dtype == "GGUF_Q4_0")   gk = MAT_GGUF_Q4_0;
            else if (pw->dtype == "GGUF_Q4_1")   gk = MAT_GGUF_Q4_1;
            else if (pw->dtype == "GGUF_Q5_0")   gk = MAT_GGUF_Q5_0;
            else if (pw->dtype == "GGUF_Q5_1")   gk = MAT_GGUF_Q5_1;
            else if (pw->dtype == "GGUF_Q8_0")   gk = MAT_GGUF_Q8_0;
            else if (pw->dtype == "GGUF_IQ4_NL") gk = MAT_GGUF_IQ4_NL;
            else if (pw->dtype == "GGUF_Q2_K")   gk = MAT_GGUF_Q2_K;
            else if (pw->dtype == "GGUF_Q3_K")   gk = MAT_GGUF_Q3_K;
            else if (pw->dtype == "GGUF_Q4_K")   gk = MAT_GGUF_Q4_K;
            else if (pw->dtype == "GGUF_Q5_K")   gk = MAT_GGUF_Q5_K;
            else if (pw->dtype == "GGUF_Q6_K")   gk = MAT_GGUF_Q6_K;
            const size_t rb = q4_gguf_row_bytes(pw->dtype, H);
            if (gk != MAT_NONE && rb > 0u) {
                std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * rb);
                const size_t blk_bytes = 16ULL * rb;
                for (uint32_t lb = 0u; lb < my_blks; ++lb) {
                    const uint32_t gb = lb * tp_ws + tp_rank;
                    ts.read_named(wname, static_cast<uint64_t>(gb) * blk_bytes,
                                  hw.data() + static_cast<size_t>(lb) * blk_bytes, blk_bytes);
                }
                if (cudaMalloc(&out.d_w, hw.size()) != cudaSuccess) return false;
                cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
                out.kind = gk; out.N = n_loc; out.K = H; out.bytes = hw.size();
                tot_bytes += out.bytes;
                sharded_b16 = true;
                return true;
            }
        }
    }

    /* Defensive fallback: replicated LM head */
    return load_matrix(ts, lm_name, V, H, 0u, 0u, 1u, 0u, out, tot_bytes, false);
}

/* Zero-spill PDL pack/unpack/add helpers for TP=2/3/4 head-sharded Qwen4 GDN! */
__global__ __launch_bounds__(256, 4) static void k_q4_pack_gdn_qkv_pdl(
    const float* __restrict__ q_in,  /* [M, qk_dim] */
    const float* __restrict__ k_in,  /* [M, qk_dim] */
    const float* __restrict__ v0_in, /* [M, v0_dim] */
    const float* __restrict__ v1_in, /* nullable: [M, v1_dim] (GGUF tiled_v) */
    float*       __restrict__ out,   /* [M, 2*qk_dim + v0_dim + v1_dim] */
    uint32_t M, uint32_t qk_dim, uint32_t v0_dim, uint32_t v1_dim)
{
    BE_PDL_ENTRY();
    const uint32_t conv_dim = 2u * qk_dim + v0_dim + v1_dim;
    const size_t total = static_cast<size_t>(M) * conv_dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < total) {
        const uint32_t m = static_cast<uint32_t>(idx / conv_dim);
        const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * conv_dim);
        float v = 0.0f;
        if (c < qk_dim) {
            v = q_in[static_cast<size_t>(m) * qk_dim + c];
        } else if (c < 2u * qk_dim) {
            v = k_in[static_cast<size_t>(m) * qk_dim + (c - qk_dim)];
        } else if (c < 2u * qk_dim + v0_dim) {
            v = v0_in[static_cast<size_t>(m) * v0_dim + (c - 2u * qk_dim)];
        } else if (v1_in != nullptr) {
            v = v1_in[static_cast<size_t>(m) * v1_dim + (c - 2u * qk_dim - v0_dim)];
        }
        out[idx] = v;
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) static void k_q4_pack_2way_pdl(
    const float* __restrict__ a_in, /* [M, half_dim] */
    const float* __restrict__ b_in, /* [M, half_dim] */
    float*       __restrict__ out,  /* [M, 2 * half_dim] */
    uint32_t M, uint32_t half_dim)
{
    BE_PDL_ENTRY();
    const uint32_t full_dim = 2u * half_dim;
    const size_t total = static_cast<size_t>(M) * full_dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < total) {
        const uint32_t m = static_cast<uint32_t>(idx / full_dim);
        const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * full_dim);
        out[idx] = (c < half_dim)
            ? a_in[static_cast<size_t>(m) * half_dim + c]
            : b_in[static_cast<size_t>(m) * half_dim + (c - half_dim)];
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) static void k_q4_unpack_2way_pdl(
    const float* __restrict__ in,    /* [M, 2 * half_dim] */
    float*       __restrict__ a_out, /* [M, half_dim] */
    float*       __restrict__ b_out, /* [M, half_dim] */
    uint32_t M, uint32_t half_dim)
{
    BE_PDL_ENTRY();
    const uint32_t full_dim = 2u * half_dim;
    const size_t total = static_cast<size_t>(M) * half_dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < total) {
        const uint32_t m = static_cast<uint32_t>(idx / half_dim);
        const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * half_dim);
        a_out[idx] = in[static_cast<size_t>(m) * full_dim + c];
        b_out[idx] = in[static_cast<size_t>(m) * full_dim + half_dim + c];
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) static void k_q4_add_inplace_f32_pdl(
    float*       __restrict__ dst,
    const float* __restrict__ src,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
    BE_PDL_TAIL();
}

/* Sharded GDN Conv1D weight loader: packs local [Q_loc || K_loc || V_loc] into [conv_dim_loc, K].
 * Handles both Safetensors/EXL3 (tiled_v=0) and GGUF tiled V-heads (tiled_v=1). */
static inline bool q4_load_conv_w_sharded(
    const TensorStore& main_ts, const TensorStore& side_ts,
    const std::vector<std::string>& names,
    uint32_t hk_full, uint32_t hv_full, uint32_t dk, uint32_t dv, uint32_t K,
    uint32_t hk_start, uint32_t hk_loc, uint32_t hv_start, uint32_t hv_loc,
    uint32_t tiled_v, float** out_d, uint64_t* tot_bytes)
{
    const TensorStore* hit_ts = nullptr;
    std::string hit_name;
    if (!q4_find_tensor(main_ts, side_ts, names, &hit_ts, hit_name)) {
        *out_d = nullptr;
        return false;
    }
    const TensorEntry* te = hit_ts->get(hit_name);
    if (!te) return false;
    std::vector<uint8_t> raw;
    if (!hit_ts->read_tensor_host(hit_name, raw)) return false;
    const uint32_t qk_full = hk_full * dk;
    const uint32_t v_full  = hv_full * dv;
    const uint32_t C_full  = 2u * qk_full + v_full;
    const size_t need_full = static_cast<size_t>(C_full) * K;
    uint64_t ne = 1u;
    for (uint64_t d : te->shape) ne *= d;
    if (ne != need_full) return false;

    const bool transposed =
        ((te->shape.size() == 2u && te->shape[0] == K && te->shape[1] == C_full && K != C_full) ||
         (te->shape.size() == 3u && te->shape[0] == K && te->shape[1] * te->shape[2] == C_full && K != C_full));
    auto get_ck = [&](uint32_t c, uint32_t k) -> float {
        const size_t idx = transposed ? (static_cast<size_t>(k) * C_full + c) : (static_cast<size_t>(c) * K + k);
        return host_elem_to_f32(raw.data(), te->dtype, idx);
    };

    const uint32_t qk_loc = hk_loc * dk;
    const uint32_t v_loc  = hv_loc * dv;
    const uint32_t C_loc  = 2u * qk_loc + v_loc;
    std::vector<float> loc(static_cast<size_t>(C_loc) * K);
    auto copy_span = [&](uint32_t dst_c0, uint32_t src_c0, uint32_t cnt) {
        for (uint32_t i = 0u; i < cnt; ++i) {
            for (uint32_t k = 0u; k < K; ++k) {
                loc[static_cast<size_t>(dst_c0 + i) * K + k] = get_ck(src_c0 + i, k);
            }
        }
    };
    copy_span(0u,          hk_start * dk,           qk_loc);
    copy_span(qk_loc,      qk_full + hk_start * dk, qk_loc);
    if (tiled_v == 0u) {
        copy_span(2u * qk_loc, 2u * qk_full + hv_start * dv, v_loc);
    } else {
        const uint32_t gqa = hv_full / hk_full;
        for (uint32_t g = 0u; g < gqa; ++g) {
            copy_span(2u * qk_loc + g * hk_loc * dv,
                      2u * qk_full + (g * hk_full + hk_start) * dv,
                      hk_loc * dv);
        }
    }
    if (cudaMalloc(out_d, loc.size() * sizeof(float)) != cudaSuccess) { *out_d = nullptr; return false; }
    cudaMemcpy(*out_d, loc.data(), loc.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (tot_bytes) *tot_bytes += loc.size() * sizeof(float);
    return true;
}

/* Sharded GDN per-V-head vector loader (A_log, dt_bias, or GGUF ssm_a -> log(max(-a, 1e-30))). */
static inline bool q4_load_gdn_vhead_vec_sharded(
    const TensorStore& main_ts, const TensorStore& side_ts,
    const std::vector<std::string>& names,
    uint32_t hk_full, uint32_t hv_full,
    uint32_t hk_start, uint32_t hk_loc, uint32_t hv_start, uint32_t hv_loc,
    uint32_t tiled_v, bool gguf_neg_exp_to_log,
    float** out_d, uint64_t* tot_bytes)
{
    const TensorStore* hit_ts = nullptr;
    std::string hit_name;
    if (!q4_find_tensor(main_ts, side_ts, names, &hit_ts, hit_name)) {
        *out_d = nullptr;
        return false;
    }
    const TensorEntry* te = hit_ts->get(hit_name);
    if (!te) return false;
    std::vector<uint8_t> raw;
    if (!hit_ts->read_tensor_host(hit_name, raw)) return false;
    uint64_t ne = 1u;
    for (uint64_t d : te->shape) ne *= d;
    if (ne < hv_full) return false;
    std::vector<float> loc(hv_loc);
    auto read_one = [&](uint32_t src_i) -> float {
        const float v = host_elem_to_f32(raw.data(), te->dtype, src_i);
        return gguf_neg_exp_to_log ? std::log(std::max(-v, 1e-30f)) : v;
    };
    if (tiled_v == 0u) {
        for (uint32_t i = 0u; i < hv_loc; ++i) loc[i] = read_one(hv_start + i);
    } else {
        const uint32_t gqa = hv_full / hk_full;
        for (uint32_t g = 0u; g < gqa; ++g) {
            for (uint32_t j = 0u; j < hk_loc; ++j) {
                loc[g * hk_loc + j] = read_one(g * hk_full + hk_start + j);
            }
        }
    }
    if (cudaMalloc(out_d, loc.size() * sizeof(float)) != cudaSuccess) { *out_d = nullptr; return false; }
    cudaMemcpy(*out_d, loc.data(), loc.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (tot_bytes) *tot_bytes += loc.size() * sizeof(float);
    return true;
}

/* Sharded GGUF tiled-V small row-matrix loader (for ssm_alpha / ssm_beta / ssm_beta_alpha):
 * gathers [base_row + g*hk_full + hk_start .. +hk_loc) for g = 0..gqa-1 into one contiguous [hv_loc, K] BeMatrix. */
static inline bool q4_load_gdn_tiled_small_mat(
    const TensorStore& ts, const std::string& prefix,
    uint32_t base_row, uint32_t hk_full, uint32_t hv_full,
    uint32_t hk_start, uint32_t hk_loc, uint32_t full_K,
    BeMatrix& out, uint64_t& tot_bytes)
{
    out = BeMatrix{};
    const std::string wname = ts.has(prefix + ".weight") ? (prefix + ".weight") : prefix;
    const TensorEntry* pw = ts.get(wname);
    if (!pw || pw->shape.size() != 2u || pw->shape[1] != full_K) return false;
    const uint32_t gqa = hv_full / hk_full;
    const uint32_t hv_loc = hk_loc * gqa;
    if (pw->shape[0] < static_cast<uint64_t>(base_row) + hv_full) return false;

    MatKind kind = MAT_NONE;
    size_t rb = 0u;
    uint32_t bits = 0u, gs = 0u, wpr = 0u;
    if (pw->dtype == "F32")       { kind = MAT_F32;  rb = static_cast<size_t>(full_K) * 4u; }
    else if (pw->dtype == "BF16") { kind = MAT_BF16; rb = static_cast<size_t>(full_K) * 2u; }
    else if (pw->dtype == "F16")  { kind = MAT_F16;  rb = static_cast<size_t>(full_K) * 2u; }
    else if (pw->dtype.rfind("GGUF_", 0) == 0) {
        if      (pw->dtype == "GGUF_Q4_0")   kind = MAT_GGUF_Q4_0;
        else if (pw->dtype == "GGUF_Q4_1")   kind = MAT_GGUF_Q4_1;
        else if (pw->dtype == "GGUF_Q5_0")   kind = MAT_GGUF_Q5_0;
        else if (pw->dtype == "GGUF_Q5_1")   kind = MAT_GGUF_Q5_1;
        else if (pw->dtype == "GGUF_Q8_0")   kind = MAT_GGUF_Q8_0;
        else if (pw->dtype == "GGUF_IQ4_NL") kind = MAT_GGUF_IQ4_NL;
        else if (pw->dtype == "GGUF_Q2_K")   kind = MAT_GGUF_Q2_K;
        else if (pw->dtype == "GGUF_Q3_K")   kind = MAT_GGUF_Q3_K;
        else if (pw->dtype == "GGUF_Q4_K")   kind = MAT_GGUF_Q4_K;
        else if (pw->dtype == "GGUF_Q5_K")   kind = MAT_GGUF_Q5_K;
        else if (pw->dtype == "GGUF_Q6_K")   kind = MAT_GGUF_Q6_K;
        else if (pw->dtype.rfind("GGUF_EXT:", 0) == 0) {
            uint32_t gtype = static_cast<uint32_t>(std::atoi(pw->dtype.c_str() + 9));
            uint32_t qk32 = 0u, b32 = 0u;
            if (be_gguf_ext_geom(gtype, &qk32, &b32) && qk32 > 0u && (full_K % qk32) == 0u) {
                kind = MAT_GGUF_EXT; bits = gtype; gs = qk32; wpr = b32;
                rb = static_cast<size_t>(full_K / qk32) * b32;
            }
        }
        if (rb == 0u) rb = q4_gguf_row_bytes(pw->dtype, full_K);
    }
    if (kind == MAT_NONE || rb == 0u) return false;

    std::vector<uint8_t> hw(static_cast<size_t>(hv_loc) * rb);
    for (uint32_t g = 0u; g < gqa; ++g) {
        const uint64_t src_off = static_cast<uint64_t>(base_row + g * hk_full + hk_start) * rb;
        ts.read_named(wname, src_off, hw.data() + static_cast<size_t>(g * hk_loc) * rb,
                      static_cast<size_t>(hk_loc) * rb);
    }
    if (cudaMalloc(&out.d_w, hw.size()) != cudaSuccess) return false;
    cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    out.kind = kind; out.N = hv_loc; out.K = full_K;
    out.bits = bits; out.gs = gs; out.wpr = wpr;
    out.bytes = hw.size();
    tot_bytes += out.bytes;
    return true;
}

} // namespace qwen4_rt_detail

/* ============================================================================
 * Global-Scope Qwen4Runtime Struct (Forward-Declared by be_engine)
 * ============================================================================ */
struct Qwen4Runtime {
    uint64_t dense_bits = 0u; /* which matrices were changed to fewer bits, or 0: part of the tag of saved prompts */
    struct HcBlock {
        float*         d_norm     = nullptr; /* [hc_count, H] */
        __nv_bfloat16* d_inj_bf16 = nullptr; /* optional [4, 8192] BF16 pre-dequantized hc.inject for GGUF/EXL3 */
        BeMatrix down;              /* [lowrank, hc_count * H] */
        BeMatrix up;                /* [hc_count * H, lowrank] */
        BeMatrix inject;            /* [hc_count, hc_count * H] (unused on final mixer) */
        BeMatrix down_few;          /* BE_QWEN4_DENSE_BITS: down and up in 8 bits for passes of 1 to 16 rows; */
        BeMatrix up_few;            /* longer passes keep reading the BF16 ones, which are faster there. */
        uint32_t lowrank = bloodengine::spark::qwen4::kQwen4HcRank;
        bool     unit_offset = false;
        bool     active = false;

        void free_gpu() {
            if (d_norm)     { cudaFree(d_norm);     d_norm     = nullptr; }
            if (d_inj_bf16) { cudaFree(d_inj_bf16); d_inj_bf16 = nullptr; }
            down.free_gpu();
            up.free_gpu();
            inject.free_gpu();
            down_few.free_gpu();
            up_few.free_gpu();
            active = false;
        }
    };

    struct PleState {
        bool     active = false;
        bool     vram_mode = false;
        uint32_t layer_idx = bloodengine::spark::qwen4::kQwen4PleLayer;
        uint32_t ngram_size = bloodengine::spark::qwen4::kQwen4PleNgramSize;
        uint32_t heads_per_ngram = bloodengine::spark::qwen4::kQwen4PleHeadsPerN;
        uint32_t num_heads = bloodengine::spark::qwen4::kQwen4PleNumHeads;
        uint32_t head_dim = bloodengine::spark::qwen4::kQwen4PleHeadDim;
        uint32_t ple_dim = bloodengine::spark::qwen4::kQwen4HiddenDim;
        uint32_t conv_k = bloodengine::spark::qwen4::kQwen4PleConvK;
        uint32_t is_unsigned = 0u; /* 0 = signed rem_euclid (ST/JANG/EXL3), 1 = unsigned % (GGUF) */
        int32_t  eos_id = bloodengine::spark::qwen4::kQwen4EosId;

        std::vector<int64_t>  mults;
        std::vector<int64_t>  offsets;
        std::vector<int64_t>  sizes;
        std::vector<uint64_t> shard_rows;
        std::vector<float>    head_biases; /* optional EXL3 [num_heads, head_dim] */

        BeMatrix key_proj;   /* [hc_count * H, ple_dim] */
        BeMatrix value_proj; /* [H, ple_dim] */
        float*   d_norm_key   = nullptr;
        float*   d_norm_query = nullptr;
        float*   d_norm_conv  = nullptr;
        float*   d_conv_w     = nullptr; /* [hc_count * H, conv_k] */
        float*   d_conv_st    = nullptr; /* [hist_len, hc_count * H] */

        bloodengine::spark::qwen4::PleHistoryState hist{};

        /* Default O_DIRECT SSD gather descriptors + persistent zero-dep raw io_uring (qd=256)
         * + bounded zero-malloc hot-row RAM LRU (`BE_PLE_RAM_MB`, default 128 MB) + 7 ms APST keepalive */
        std::vector<bloodengine::spark::qwen4::PleFileShardDesc> file_shards;
        std::vector<std::string> extra_gguf_dtypes; /* non-empty when format == 5 (K/IQ GGUF fallback) */
        std::unordered_map<std::string, int> file_fds;
        std::unordered_map<int, uint64_t>    fd_sizes;
        qwen4_rt_detail::Q4RawUring          raw_uring;
        bloodengine::spark::qwen4::Q4PleTokenLruCache lru_cache;
        bloodengine::spark::qwen4::Q4NvmeKeepalive    keepalive;
        bloodengine::spark::qwen4::Q4PleGatherStats   ssd_stats{};
        size_t         dio_align    = 512u;
        void*          dio_slab     = nullptr;
        size_t         dio_slab_cap = 0u;

        /* Optional `--ple-vram` resident GPU shard descriptors + pure-GPU CUDA Graph hash metadata */
        bloodengine::spark::qwen4::PleVramShardDesc* d_vram_shards = nullptr;
        std::vector<void*> vram_allocs;
        int32_t*  d_ple_hist       = nullptr; /* [2] = { prev2, prev1 } */
        int64_t*  d_ple_mults      = nullptr; /* [3] */
        int64_t*  d_ple_sizes      = nullptr; /* [num_heads] */
        int64_t*  d_ple_offsets    = nullptr; /* [num_heads] */
        uint64_t* d_ple_shard_rows = nullptr; /* [n_shards] */
        bool      hist_gpu_dirty   = false;
        bool      graph_may_mutate_hist = false;

        /* Reusable host staging for O_DIRECT / hash indices & VL image-token gating */
        int32_t image_token_id = -1;
        int32_t video_token_id = -1;
        bool    dio_align_probed = false;
        std::vector<uint32_t> h_sidx;
        std::vector<uint32_t> h_lrow;
        std::vector<float>    h_emb;
        std::vector<uint8_t>  h_row_image_mask;
        std::vector<std::vector<float>> fp8_scales; /* per shard: empty, [1] or [rows] (dense F8_E4M3 tables) */

        const uint8_t* build_row_image_mask(const int32_t* ids, uint32_t M) {
            if (!ids || M == 0u || (image_token_id < 0 && video_token_id < 0)) return nullptr;
            bool any_img = false;
            if (h_row_image_mask.size() < M) h_row_image_mask.resize(M);
            for (uint32_t m = 0u; m < M; ++m) {
                const bool is_img = (image_token_id >= 0 && ids[m] == image_token_id) ||
                                    (video_token_id >= 0 && ids[m] == video_token_id);
                h_row_image_mask[m] = is_img ? 1u : 0u;
                if (is_img) any_img = true;
            }
            return any_img ? h_row_image_mask.data() : nullptr;
        }

        bool sync_hist_to_gpu(cudaStream_t stream) {
            if (d_ple_hist != nullptr) {
                const int32_t pair[2] = { hist.prev2, hist.prev1 };
                if (cudaMemcpyAsync(d_ple_hist, pair, sizeof(pair), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    return false;
                }
            }
            hist_gpu_dirty = false;
            return true;
        }

        bool sync_hist_from_gpu(cudaStream_t stream) {
            if ((hist_gpu_dirty || graph_may_mutate_hist) && d_ple_hist != nullptr) {
                int32_t pair[2] = { eos_id, eos_id };
                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                if (cudaMemcpy(pair, d_ple_hist, sizeof(pair), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
                hist.prev2 = pair[0];
                hist.prev1 = pair[1];
                hist_gpu_dirty = false;
            }
            return true;
        }

        int32_t mask_hist_tok(int32_t tok) const noexcept {
#if defined(__CUDACC__)
            const bool is_img = (image_token_id >= 0 && tok == image_token_id) ||
                                (video_token_id >= 0 && tok == video_token_id);
            return (is_img || tok == eos_id) ? eos_id : tok;
#else
            return (tok == eos_id) ? eos_id : tok;
#endif
        }

        void free_gpu() {
            key_proj.free_gpu();
            value_proj.free_gpu();
            if (d_norm_key)   { cudaFree(d_norm_key);   d_norm_key   = nullptr; }
            if (d_norm_query) { cudaFree(d_norm_query); d_norm_query = nullptr; }
            if (d_norm_conv)  { cudaFree(d_norm_conv);  d_norm_conv  = nullptr; }
            if (d_conv_w)     { cudaFree(d_conv_w);     d_conv_w     = nullptr; }
            if (d_conv_st)    { cudaFree(d_conv_st);    d_conv_st    = nullptr; }
            if (d_vram_shards) { cudaFree(d_vram_shards); d_vram_shards = nullptr; }
            if (d_ple_hist)       { cudaFree(d_ple_hist);       d_ple_hist       = nullptr; }
            if (d_ple_mults)      { cudaFree(d_ple_mults);      d_ple_mults      = nullptr; }
            if (d_ple_sizes)      { cudaFree(d_ple_sizes);      d_ple_sizes      = nullptr; }
            if (d_ple_offsets)    { cudaFree(d_ple_offsets);    d_ple_offsets    = nullptr; }
            if (d_ple_shard_rows) { cudaFree(d_ple_shard_rows); d_ple_shard_rows = nullptr; }
            for (void* p : vram_allocs) { if (p) cudaFree(p); }
            vram_allocs.clear();
            keepalive.stop();
            lru_cache.destroy();
            raw_uring.destroy();
            if (dio_slab) { free(dio_slab); dio_slab = nullptr; dio_slab_cap = 0u; }
            dio_align = 512u;
            dio_align_probed = false;
            h_row_image_mask.clear();
            ssd_stats = {};
            for (auto& kv : file_fds) {
                if (kv.second >= 0) {
#if defined(__linux__)
                    (void)posix_fadvise(kv.second, 0, 0, POSIX_FADV_DONTNEED);
#endif
                    close(kv.second);
                }
            }
            file_fds.clear();
            fd_sizes.clear();
            file_shards.clear();
            extra_gguf_dtypes.clear();
            mults.clear(); offsets.clear(); sizes.clear(); shard_rows.clear(); head_biases.clear();
            h_sidx.clear(); h_lrow.clear(); h_emb.clear(); fp8_scales.clear();
            active = false;
            vram_mode = false;
            hist_gpu_dirty = false;
            graph_may_mutate_hist = false;
        }
    };

    struct Layer {
        bool is_qsa = false;
        HcBlock hc_attn;
        HcBlock hc_mlp;

        /* GDN (30L; supports TP=2/3/4 head sharding via split Q/K/V + col-sharded out_proj!) */
        BeMatrix gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_ba, gdn_out;
        BeMatrix gdn_q_sub, gdn_k_sub, gdn_v_sub, gdn_v_sub2, gdn_z_sub2, gdn_out_v1;
        bool     gdn_qkv_split = false;
        bool     gdn_ba_fused = false;
        float*   d_gdn_conv_w  = nullptr;
        float*   d_gdn_a_log   = nullptr;
        float*   d_gdn_dt_bias = nullptr;
        float*   d_gdn_norm_w  = nullptr;
        float*   d_gdn_conv_st = nullptr; /* [conv_dim, conv_k - 1] */
        float*   d_gdn_ssm_st  = nullptr; /* [Hv, Dk, Dv] */

        /* QSA (10L + MTP 1L) */
        BeMatrix q_proj, k_proj, v_proj, o_proj;
        bool     fused_q_gate = true;
        bool     o_needs_allreduce = true;
        float*   d_q_norm = nullptr;
        float*   d_k_norm = nullptr;
        void*    d_k_cache = nullptr;
        void*    d_v_cache = nullptr;
        float*   d_k_scale = nullptr;
        float*   d_v_scale = nullptr;
        uint64_t kv_bytes  = 0u;

        /* QSA Indexer */
        bool     has_indexer = false;
        bool     idx_qk_fused = true;
        BeMatrix idx_qk_proj, idx_q_proj, idx_k_proj;
        float*   d_idx_q_norm = nullptr;
        float*   d_idx_k_norm = nullptr;
        float*   d_idx_k_cache_f32 = nullptr; /* [max_seq, idx_hd] */
        float*   d_idx_k_pool = nullptr;      /* [max_blocks, idx_hd] */
        uint32_t idx_pooled_done = 0u;
        uint32_t idx_raw_valid_from = 0u;

        /* MoE (256E top-8) + Shared Expert + Sigmoid Shared Gate */
        BeMatrix moe_router;
        bool     use_moe3d = false;
        bloodengine::spark::moe3d::Moe3DProj moe_gate3d, moe_up3d, moe_down3d;
        bool     use_gguf_moe = false;
        BeMatrix gguf_gate_all, gguf_up_all, gguf_down_all;
        bloodengine::spark::gguf_moe::GgufMoeProj gmoe_gate{}, gmoe_up{}, gmoe_down{};
        uint32_t* d_expert_hist = nullptr; /* set when expert_cache holds this layer's experts */
        uint32_t  cache_layer   = 0u;
        std::vector<BeMatrix> exp_gate, exp_up, exp_down; /* EP local [ep_count] for non-stacked fallback */

        /* Strata NVMe 3-tier SSD Expert Streaming metadata (be_expert_offload.h / SparkStrataGpuPool) */
        bool     strata_offloaded = false;
        uint32_t strata_layer_idx = 0u;
        bloodengine::spark::qwen4::Q4StrataSlotLayout strata_gate{};
        bloodengine::spark::qwen4::Q4StrataSlotLayout strata_up{};
        bloodengine::spark::qwen4::Q4StrataSlotLayout strata_down{};

        bool     has_shared_expert = false;
        bool     shared_is_sharded = false;
        BeMatrix shared_gate, shared_up, shared_down;
        bool     has_shared_expert_gate = false;
        BeMatrix shared_expert_gate;

        void free_gpu() {
            hc_attn.free_gpu();
            hc_mlp.free_gpu();
            gdn_qkv.free_gpu(); gdn_z.free_gpu(); gdn_a.free_gpu(); gdn_b.free_gpu(); gdn_ba.free_gpu(); gdn_out.free_gpu();
            gdn_q_sub.free_gpu(); gdn_k_sub.free_gpu(); gdn_v_sub.free_gpu(); gdn_v_sub2.free_gpu(); gdn_z_sub2.free_gpu(); gdn_out_v1.free_gpu();
            if (d_gdn_conv_w)  { cudaFree(d_gdn_conv_w);  d_gdn_conv_w  = nullptr; }
            if (d_gdn_a_log)   { cudaFree(d_gdn_a_log);   d_gdn_a_log   = nullptr; }
            if (d_gdn_dt_bias) { cudaFree(d_gdn_dt_bias); d_gdn_dt_bias = nullptr; }
            if (d_gdn_norm_w)  { cudaFree(d_gdn_norm_w);  d_gdn_norm_w  = nullptr; }
            if (d_gdn_conv_st) { cudaFree(d_gdn_conv_st); d_gdn_conv_st = nullptr; }
            if (d_gdn_ssm_st)  { cudaFree(d_gdn_ssm_st);  d_gdn_ssm_st  = nullptr; }
            q_proj.free_gpu(); k_proj.free_gpu(); v_proj.free_gpu(); o_proj.free_gpu();
            if (d_q_norm)  { cudaFree(d_q_norm);  d_q_norm  = nullptr; }
            if (d_k_norm)  { cudaFree(d_k_norm);  d_k_norm  = nullptr; }
            if (d_k_cache) { cudaFree(d_k_cache); d_k_cache = nullptr; }
            if (d_v_cache) { cudaFree(d_v_cache); d_v_cache = nullptr; }
            if (d_k_scale) { cudaFree(d_k_scale); d_k_scale = nullptr; }
            if (d_v_scale) { cudaFree(d_v_scale); d_v_scale = nullptr; }
            idx_qk_proj.free_gpu(); idx_q_proj.free_gpu(); idx_k_proj.free_gpu();
            if (d_idx_q_norm)      { cudaFree(d_idx_q_norm);      d_idx_q_norm      = nullptr; }
            if (d_idx_k_norm)      { cudaFree(d_idx_k_norm);      d_idx_k_norm      = nullptr; }
            if (d_idx_k_cache_f32) { cudaFree(d_idx_k_cache_f32); d_idx_k_cache_f32 = nullptr; }
            if (d_idx_k_pool)      { cudaFree(d_idx_k_pool);      d_idx_k_pool      = nullptr; }
            moe_router.free_gpu();
            moe_gate3d.free_gpu(); moe_up3d.free_gpu(); moe_down3d.free_gpu();
            gguf_gate_all.free_gpu(); gguf_up_all.free_gpu(); gguf_down_all.free_gpu();
            gmoe_gate = {}; gmoe_up = {}; gmoe_down = {};
            d_expert_hist = nullptr;
            use_gguf_moe = false;
            for (auto& m : exp_gate) m.free_gpu();
            for (auto& m : exp_up)   m.free_gpu();
            for (auto& m : exp_down) m.free_gpu();
            exp_gate.clear(); exp_up.clear(); exp_down.clear();
            shared_gate.free_gpu(); shared_up.free_gpu(); shared_down.free_gpu();
            shared_expert_gate.free_gpu();
        }
    };

    struct MtpBlock {
        bool     loaded = false;
        bool     pre_emb_plus1 = false;
        bool     pre_hid_plus1 = false;
        bool     layer_plus1 = false;
        bool     grouped_hnorm = false;
        bool     fc_hid_is_flat = false; /* true => [4*H, 4*H], false => [H, H] applied per stream */
        bool     fc_emb_is_flat = false; /* true => [4*H, H],   false => [H, H] broadcast-added */
        bool     share_trunk_hc_final = false;
        float*   d_pre_norm_emb = nullptr; /* [H] */
        float*   d_pre_norm_hid = nullptr; /* [hc_count * H] */
        BeMatrix fc_emb;
        BeMatrix fc_hid;
        HcBlock  hc_final;
        float*   d_final_norm = nullptr;
        std::vector<Layer> layers;

        uint32_t kv_len = 0u;
        uint32_t kv_valid_start = 0u; /* lower bound of valid MTP KV after prefix-cache restore */
        int32_t  last_anchor = -1;
        uint32_t last_pos = 0xFFFFFFFFu;
        bool     engaged = false;
        bool     prev_was_chunk = false;

        void free_gpu() {
            if (d_pre_norm_emb) { cudaFree(d_pre_norm_emb); d_pre_norm_emb = nullptr; }
            if (d_pre_norm_hid) { cudaFree(d_pre_norm_hid); d_pre_norm_hid = nullptr; }
            if (d_final_norm)   { cudaFree(d_final_norm);   d_final_norm   = nullptr; }
            fc_emb.free_gpu();
            fc_hid.free_gpu();
            hc_final.free_gpu();
            for (auto& L : layers) L.free_gpu();
            layers.clear();
            loaded = false;
            kv_len = 0u;
            kv_valid_start = 0u;
            last_anchor = -1;
            last_pos = 0xFFFFFFFFu;
            engaged = false;
            prev_was_chunk = false;
        }
    };

    /* 1D Row-Trellis embedding table for EXL3 (`turboderp/Qwen4-35B-A3B-exl3`) — GPU In-Graph + Host Fallback */
    struct Exl3RowEmb {
        bool     active = false;
        bool     gpu_ready = false;
        uint32_t V = 0u;
        uint32_t H = 0u;
        uint32_t num_groups = 8u;
        uint32_t group_size = 256u;
        uint32_t bits2 = 10u;
        uint32_t words_per_row = 640u;
        uint32_t variant = 2u; /* 2 = MUL1 */
        uint32_t bit_order = 0u;
        std::vector<uint16_t> trellis;      /* [V * words_per_row] */
        std::vector<float>    group_scales; /* optional [V * num_groups] */
        std::vector<float>    signs_f32;    /* optional [H] */
        std::vector<uint16_t> signs_bits;   /* optional [H / 16] */
        std::vector<float>    stage;        /* reusable [M * H] host staging */
        uint16_t* d_trellis      = nullptr;
        float*    d_group_scales = nullptr;
        float*    d_signs_f32    = nullptr;
        uint16_t* d_signs_bits   = nullptr;

        void clear() {
            active = false;
            gpu_ready = false;
            if (d_trellis)      { cudaFree(d_trellis);      d_trellis      = nullptr; }
            if (d_group_scales) { cudaFree(d_group_scales); d_group_scales = nullptr; }
            if (d_signs_f32)    { cudaFree(d_signs_f32);    d_signs_f32    = nullptr; }
            if (d_signs_bits)   { cudaFree(d_signs_bits);   d_signs_bits   = nullptr; }
            trellis.clear(); group_scales.clear(); signs_f32.clear(); signs_bits.clear(); stage.clear();
        }
    };

    /* Architecture & runtime parameters */
    uint32_t L_num = bloodengine::spark::qwen4::kQwen4Layers;
    uint32_t H = bloodengine::spark::qwen4::kQwen4HiddenDim;
    uint32_t hc_count = bloodengine::spark::qwen4::kQwen4HcStreams;
    uint32_t hc_flat = bloodengine::spark::qwen4::kQwen4HcFlatDim;
    uint32_t hc_lowrank = bloodengine::spark::qwen4::kQwen4HcRank;
    uint32_t Hq = bloodengine::spark::qwen4::kQwen4NumQHeads;
    uint32_t Hkv = bloodengine::spark::qwen4::kQwen4NumKvHeads;
    uint32_t Hq_loc = bloodengine::spark::qwen4::kQwen4NumQHeads;
    uint32_t Hkv_loc = bloodengine::spark::qwen4::kQwen4NumKvHeads;
    uint32_t q_head_start = 0u;
    uint32_t global_gqa = 8u;
    bool     qsa_kv_replicated = false;
    uint32_t Hd = bloodengine::spark::qwen4::kQwen4HeadDim;
    uint32_t rotary_dim = bloodengine::spark::qwen4::kQwen4RotaryDim;
    float    rope_theta = bloodengine::spark::qwen4::kQwen4RopeTheta;
    float    attn_scale = 0.0625f;
    float    eps = bloodengine::spark::qwen4::kQwen4RmsEps;
    uint32_t gdn_hk = bloodengine::spark::qwen4::kQwen4GdnHk;
    uint32_t gdn_hv = bloodengine::spark::qwen4::kQwen4GdnHv;
    uint32_t gdn_hk_global = bloodengine::spark::qwen4::kQwen4GdnHk;
    uint32_t gdn_hv_global = bloodengine::spark::qwen4::kQwen4GdnHv;
    uint32_t gdn_hk_start = 0u;
    uint32_t gdn_hv_start = 0u;
    bool     gdn_sharded = false;
    uint32_t gdn_dk = bloodengine::spark::qwen4::kQwen4GdnDk;
    uint32_t gdn_dv = bloodengine::spark::qwen4::kQwen4GdnDv;
    uint32_t gdn_conv_k = bloodengine::spark::qwen4::kQwen4GdnConvK;
    uint32_t gdn_conv_dim = 8192u;
    uint32_t gdn_v_dim = 4096u;
    uint32_t gdn_tiled_v = 0u; /* 0 = Safetensors/JANG/EXL3, 1 = GGUF */
    uint32_t idx_hq = bloodengine::spark::qwen4::kQwen4IdxQHeads;
    uint32_t idx_hd = bloodengine::spark::qwen4::kQwen4IdxHeadDim;
    uint32_t idx_block_size = bloodengine::spark::qwen4::kQwen4IdxBlockSize;
    uint32_t idx_top_k = bloodengine::spark::qwen4::kQwen4IdxTopK;
    uint32_t max_seq = 2048u;
    uint32_t max_idx_blocks = 512u;
    uint32_t E = bloodengine::spark::qwen4::kQwen4NumExperts;
    uint32_t top_k = bloodengine::spark::qwen4::kQwen4TopK;
    uint32_t moe_inter = bloodengine::spark::qwen4::kQwen4MoeInter;
    uint32_t shared_inter = bloodengine::spark::qwen4::kQwen4MoeInter;
    uint32_t shared_inter_loc = bloodengine::spark::qwen4::kQwen4MoeInter;
    uint32_t V = bloodengine::spark::qwen4::kQwen4VocabSize;
    uint32_t ep_start = 0u;
    uint32_t ep_end = bloodengine::spark::qwen4::kQwen4NumExperts;
    uint32_t ep_count = bloodengine::spark::qwen4::kQwen4NumExperts;
    bool     trunk_plus1 = false;
    bool     loaded = false;

    std::vector<Layer> layers;
    HcBlock  hc_final;
    float*   d_final_norm = nullptr;
    PleState ple;
    MtpBlock mtp;
    Exl3RowEmb exl3_emb;

    /* Persistent last pre-mixer h [4, 2048] for Native MTP */
    float*   d_last_h4 = nullptr;
    uint32_t last_h4_pos = 0u;
    bool     has_prev_h4 = false;

    /* Reusable GPU scratch banks (grown lazily to max M) */
    uint32_t scratch_m_cap = 0u;
    float*   d_h       = nullptr; /* [M, hc_flat] persistent across layers */
    float*   d_h_alt   = nullptr; /* [M, hc_flat] ping-pong state for fused M=1 inject_add */
    float*   d_q4_xhad = nullptr; /* [M, max(hc_flat, gdn_conv_dim)] safe swap for e->d_xhad */
    float*   d_exl3_xh4 = nullptr; /* [16 * 4 * max(H, 4096)] multi-mat EXL3 input FWHT scratch */
    float*   d_bank0   = nullptr; /* [M, max_wide] */
    float*   d_bank1   = nullptr; /* [M, max_wide] */
    float*   d_bank2   = nullptr; /* [M, max_wide] */
    float*   d_bank3   = nullptr; /* [M, max_wide] */
    float*   d_x_blk   = nullptr; /* [M, H] */
    float*   d_o_buf   = nullptr; /* [M, H] */
    float*   d_sh_out  = nullptr; /* [M, H] */
    float*   d_hc_a    = nullptr; /* [M, max_lowrank] */
    float*   d_inj_pre = nullptr; /* [M, hc_count] */
    float*   d_inj_alt = nullptr; /* [M, hc_count] ping-pong inject logits */
    float*   d_sg_logit = nullptr;/* [M] */
    float*   d_k_buf   = nullptr; /* [M, Hkv_loc * Hd] */
    float*   d_v_buf   = nullptr; /* [M, Hkv_loc * Hd] */
    float*   d_idx_qk_buf = nullptr; /* [M, (idx_hq + 1) * idx_hd] */
    float*   d_idx_k_tmp  = nullptr; /* [M, idx_hd] */
    float*   d_idx_q      = nullptr; /* [M, idx_hq * idx_hd] */
    int32_t* d_top_blocks = nullptr; /* [M, idx_top_k] */
    float*   d_idx_scores = nullptr; /* [16, max_idx_blocks] Multi-CTA indexer decode scores */
    float*   d_qsa_pm     = nullptr; /* [16, Hq_loc, 16] Split-KV partial max */
    float*   d_qsa_pl     = nullptr; /* [16, Hq_loc, 16] Split-KV partial sum */
    float*   d_qsa_po     = nullptr; /* [16, Hq_loc, 16, Hd] Split-KV partial out */
    float*   d_gdn_ba_tmp = nullptr; /* [M, 2 * gdn_hv] */
    float*   d_gdn_a      = nullptr; /* [M, gdn_hv] */
    float*   d_gdn_b      = nullptr; /* [M, gdn_hv] */
    bloodengine::spark::qwen4::Qwen4GdnChunkRecord* d_gdn_tc_recs = nullptr; /* [Hv, n_chunks] TC WY prefill */
    uint32_t gdn_tc_chunks_cap = 0u;
    float*   d_ple_emb    = nullptr; /* [M, ple_dim] */
    uint32_t* d_ple_sidx  = nullptr; /* [M * ple_num_heads] */
    uint32_t* d_ple_lrow  = nullptr; /* [M * ple_num_heads] */

    /* Dedicated small MTP scratch (up to chunk 256) */
    uint32_t mtp_m_cap  = 0u;
    int32_t* d_mtp_ids  = nullptr;
    float*   d_mtp_emb  = nullptr; /* [m, H] */
    float*   d_mtp_en   = nullptr; /* [m, H] */
    float*   d_mtp_hn   = nullptr; /* [m, hc_flat] */
    float*   d_mtp_ep   = nullptr; /* [m, hc_flat] */
    float*   d_mtp_h    = nullptr; /* [m, hc_flat] */

    /* 3D MoE scratch + GGUF 3D MoE + EXL3 Tiled TC Prefill scratch */
    bloodengine::spark::moe3d::Moe3DScratch moe_sc{};
    size_t moe_cap_rg = 0u, moe_cap_ru = 0u, moe_cap_act = 0u, moe_cap_ar = 0u, moe_cap_ut = 0u, moe_cap_ids = 0u;
    bloodengine::spark::gguf_moe::GgufMoeScratch gguf_moe_sc{};
    bloodengine::spark::exl3::Exl3TiledPrefillScratch exl3_pf_sc{};
    float* d_exl3_grp_x = nullptr;
    float* d_exl3_grp_y = nullptr;
    float* d_exl3_grp_g = nullptr;
    float* d_exl3_grp_u = nullptr;
    size_t exl3_grp_x_cap = 0u;
    size_t exl3_grp_i_cap = 0u;

    /* Recurrent state snapshot for 0-ULP MTP rollback */
    bool     snap_valid = false;
    bloodengine::spark::qwen4::PleHistoryState snap_ple_hist{};
    float*   d_snap_ple_conv = nullptr;
    float*   d_snap_gdn_conv = nullptr;
    float*   d_snap_gdn_ssm  = nullptr;
    float*   d_snap_last_h4  = nullptr;
    uint32_t snap_last_h4_pos = 0u;
    bool     snap_has_prev_h4 = false;
    uint32_t snap_mtp_kv_len  = 0u;
    uint32_t snap_mtp_kv_valid_start = 0u;
    int32_t  snap_mtp_last_anchor = -1;
    uint32_t snap_mtp_last_pos = 0xFFFFFFFFu;
    bool     snap_mtp_prev_was_chunk = false;
    std::vector<uint32_t> snap_idx_pooled;
    std::vector<uint32_t> snap_mtp_idx_pooled;

    /* Native MTP 2-Bit Exact-Rescore Proxy Head, Rule-0 Adaptive Controller,
     * 32K PromptLookupRing, & Y-Tree Branching GDN State Scratch */
    bloodengine::spark::mtp::BeMtpProxy2Head          mtp_proxy2;
    bloodengine::spark::mtp::BeAdaptiveSpecController spec_ctrl;
    bloodengine::spark::mtp::PromptLookupRing         prompt_ring;
    uint32_t                                          mtp_rec_drafts_seed = 0u;
    bool                                              spec_prewarm_done   = false;
    std::vector<float*>                               d_tree_gdn_conv_nodes;
    std::vector<float*>                               d_tree_gdn_ssm_nodes;
    uint32_t                                          tree_gdn_m_cap      = 0u;
    float*                                            d_router_logits     = nullptr; /* [16, 512] L2-hot scratch */
    uint32_t*                                         d_router_done       = nullptr; /* [1] zero-init atomic counter */

    /* Wave 28D: Event-based D2H sync (CLIFF8=0), 0-ULP Planar Exact LM Head, Universal T>=0 SpecDec,
     * Single-Pre-Snapshot GDN Register Replay, B=4..16 Continuous Batching, & Strata NVMe Streaming */
#if defined(__CUDACC__)
    cudaEvent_t                                       d2h_ev              = nullptr;
#endif
    bloodengine::spark::qwen4::Qwen4PlanarLmHead      planar_head{};
    bloodengine::spark::specdec_tpos::SparkSpecDecTposWorkspace specdec_tpos_ws{};

    /* Single-Pre-Snapshot GDN Register Replay + Zero-Replay PLE Row Snapshots (`-2.15 ms/verify`, 0-ULP exact!) */
    bool                                              gdn_presnap_capture_active = false;
    bool                                              ple_capture_all_rows       = false;
    bool                                              skip_mtp_prime             = false;
    uint32_t                                          gdn_presnap_m_cap          = 0u;
    float*                                            d_gdn_presnap_conv         = nullptr;
    float*                                            d_gdn_presnap_ssm          = nullptr;
    float*                                            d_gdn_replay_qkv           = nullptr;
    float*                                            d_gdn_replay_a             = nullptr;
    float*                                            d_gdn_replay_b             = nullptr;
    float*                                            d_ple_conv_rows            = nullptr; /* [16, (conv_k-1)*ngram*hc_flat] */

    static uint32_t q4_df2_tap_mode() noexcept {
        static const uint32_t m = []() -> uint32_t {
            const char* v = getenv("BE_Q4_DF2_TAP");
            if (!v || !v[0]) return 6u; /* 6 = hc_mix (attn_hc.mix block_input entering target_layer_ids + 1!) */
            int iv = atoi(v);
            return (iv >= 0 && iv <= 6) ? static_cast<uint32_t>(iv) : 6u;
        }();
        return m;
    }

    static bool q4_bf16_h_prefill_enabled() noexcept {
        static const bool en = []() -> bool {
            const char* v = getenv("BE_Q4_BF16_H_PF");
            return !(v && v[0] == '0');
        }();
        return en;
    }

    /* B=4..16 Continuous Batching State (ragged QSA KV + per-slot GDN recurrent state + WIDE_CSR) */
    static constexpr uint32_t kMaxSlots = 16u;
    struct Q4BatchState {
        bool     initialized     = false;
        uint32_t allocated_slots = 0u;
        uint32_t max_seq_slot    = 0u;
        float*   d_slot_h4       = nullptr;
        int32_t* d_csr_offsets   = nullptr;
        int32_t* d_csr_pairs     = nullptr;
        std::vector<float*> d_gdn_conv_pool;
        std::vector<float*> d_gdn_ssm_pool;
        std::vector<void*>  d_qsa_k_pool;
        std::vector<void*>  d_qsa_v_pool;
        std::vector<float*> d_qsa_ks_pool;
        std::vector<float*> d_qsa_vs_pool;
        uint32_t slot_pos[kMaxSlots]{};

        void free_gpu() {
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            cf(d_slot_h4); cf(d_csr_offsets); cf(d_csr_pairs);
            for (auto* p : d_gdn_conv_pool) if (p) cudaFree(p);
            for (auto* p : d_gdn_ssm_pool)  if (p) cudaFree(p);
            for (auto* p : d_qsa_k_pool)    if (p) cudaFree(p);
            for (auto* p : d_qsa_v_pool)    if (p) cudaFree(p);
            for (auto* p : d_qsa_ks_pool)   if (p) cudaFree(p);
            for (auto* p : d_qsa_vs_pool)   if (p) cudaFree(p);
            d_gdn_conv_pool.clear(); d_gdn_ssm_pool.clear();
            d_qsa_k_pool.clear();    d_qsa_v_pool.clear();
            d_qsa_ks_pool.clear();   d_qsa_vs_pool.clear();
            initialized     = false;
            allocated_slots = 0u;
            max_seq_slot    = 0u;
            memset(slot_pos, 0, sizeof(slot_pos));
        }
    } batch_state;

    /* GGUF experts in pinned RAM, the busiest in card memory (`--expert-offload auto|ram`) */
    bloodengine::spark::qwen4::Q4ExpertCache expert_cache{};

    /* Strata NVMe 3-tier SSD Expert Streaming (`SparkStrataGpuPool` + `be_expert_offload.h`) */
    bool                                               strata_enabled    = false;
    bloodengine::spark::strata_gpu::SparkStrataGpuPool strata_pool{};
    int32_t*                                           d_strata_slot_map = nullptr;
    float*                                             d_strata_exp_y    = nullptr;
    size_t                                             strata_exp_y_cap  = 0u;
    uint8_t*                                           d_rs4_fp8_wire    = nullptr;
    uint8_t*                                           d_rs4_ue8m0_sc    = nullptr;
    size_t                                             rs4_wire_cap      = 0u;

    inline bool q4_await_d2h(be_engine* e) noexcept {
#if defined(__CUDACC__)
        if (!e) return false;
        if (!d2h_ev && cudaEventCreateWithFlags(&d2h_ev, cudaEventDisableTiming) != cudaSuccess) return false;
        if (cudaEventRecord(d2h_ev, e->stream) != cudaSuccess) return false;
        return cudaEventSynchronize(d2h_ev) == cudaSuccess;
#else
        (void)e;
        return true;
#endif
    }

    inline bool q4_check_bb_graph_ok(
        uint32_t sp, uint32_t mp, bool need_prev_prime, bool need_intra_prime,
        uint32_t start_pos, uint32_t M, bool ple_vram_ok, bool mtp_ids_ok) const noexcept
    {
        if (!ple_vram_ok || !mtp_ids_ok) return false;
        if (mp > 0u) {
            if (!q4_mtp_graph_eligible) return false;
            if (mtp.kv_valid_start > 0u || (start_pos > 0u && mtp.kv_len == 0u)) return false;
            if (need_prev_prime && ((last_h4_pos + 1u > 2051u) != (sp != 0u))) return false;
            if (need_intra_prime && ((start_pos + (M - 1u) > 2051u) != (sp != 0u))) return false;
            if (need_intra_prime && (start_pos + (M - 1u) > max_seq)) return false;
            const uint32_t mtp_req_blk = (need_prev_prime ? last_h4_pos : start_pos) / idx_block_size;
            for (const auto& ML : mtp.layers) {
                if (ML.is_qsa && ML.has_indexer && ML.idx_pooled_done < mtp_req_blk) return false;
            }
        }
        const uint32_t req_blk = start_pos / idx_block_size;
        for (const auto& L : layers) {
            if (L.is_qsa && L.has_indexer && L.idx_pooled_done < req_blk) return false;
        }
        return true;
    }

    /* Fused `Combine+RS4` RoCEv2 Epilogue (CLIFF7): combines gated shared expert with routed MoE
     * output + switchless TP=4 Paired FP32 ReduceScatter + Relay-Free BF16 AllGather on prefill! */
    inline bool run_moe_combine_rs4_roce(be_engine* e, Layer& L, uint32_t M) {
        using namespace bloodengine::spark::qwen4;
        const bool do_shared = L.has_shared_expert && (L.shared_is_sharded || e->opts.tp_rank == 0u);
        const size_t tot_h   = static_cast<size_t>(M) * H;
        const bool   want_rs4_wire = (e->roce != nullptr && e->opts.tp_world_size == 4u &&
                                      M >= 17u && (tot_h & 3u) == 0u && (H & 31u) == 0u &&
                                      e->d_bf16_x != nullptr && tot_h <= e->bf16_x_cap);
        if (do_shared) {
            if ((H & 31u) == 0u) {
                launch_q4_moe_combine_rs4_mxfp8_pdl(
                    d_o_buf, d_sh_out, L.has_shared_expert_gate ? d_sg_logit : nullptr,
                    nullptr, nullptr, M, H, e->stream, frontier_pdl_enabled());
            } else {
                q4_launch_pdl(e->stream, dim3(static_cast<unsigned>((tot_h + 255ULL) / 256ULL)), dim3(256u), 0u,
                              frontier_pdl_enabled(),
                              qwen4_rt_detail::k_q4_shared_gate_add,
                              d_o_buf, d_sh_out, L.has_shared_expert_gate ? d_sg_logit : nullptr, M, H);
            }
            e->cur_launches++;
        }
        if (want_rs4_wire) {
            const size_t shard_elems = tot_h >> 2u;
            if (!check_roce_rc(e, be_roce_reducescatter_fp32_paired_4(
                                      e->roce, d_o_buf, d_bank0, shard_elems, e->stream), "q4_combine_rs4")) {
                return false;
            }
            const unsigned sb = static_cast<unsigned>((shard_elems + 255ULL) / 256ULL);
            const unsigned fb = static_cast<unsigned>((tot_h + 255ULL) / 256ULL);
            __nv_bfloat16* d_local_bf16 = reinterpret_cast<__nv_bfloat16*>(d_bank1);
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(sb), dim3(256u), 0u, frontier_pdl_enabled(),
                k_eng_f32_to_bf16, d_bank0, d_local_bf16, shard_elems);
            if (!check_roce_rc(e, be_roce_allgather_bf16_relayfree_4(
                                      e->roce, d_local_bf16, e->d_bf16_x, shard_elems, e->stream), "q4_rs4_ag4")) {
                return false;
            }
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(fb), dim3(256u), 0u, frontier_pdl_enabled(),
                k_eng_bf16_to_f32, e->d_bf16_x, d_o_buf, tot_h);
            e->cur_launches += 4u;
            return true;
        }
        return frontier_allreduce_f32(e, d_o_buf, tot_h, "q4_mlp_ar");
    }

    inline bool ensure_strata_exp_y_scratch(size_t y_need) {
        if (y_need <= strata_exp_y_cap && d_strata_exp_y != nullptr) return true;
        if (d_strata_exp_y) { cudaFree(d_strata_exp_y); d_strata_exp_y = nullptr; }
        if (cudaMalloc(&d_strata_exp_y, y_need * sizeof(float)) != cudaSuccess) {
            strata_exp_y_cap = 0u;
            return false;
        }
        strata_exp_y_cap = y_need;
        return true;
    }

    /* The experts of one layer, ready to compute: what the card doesn't have is copied there first. */
    struct ReadyExperts { bloodengine::spark::gguf_moe::GgufMoeProj gate, up, down; bool counted = false; };
    inline ReadyExperts ready_experts(be_engine* e, const Layer& L, uint32_t M) {
        ReadyExperts r{ L.gmoe_gate, L.gmoe_up, L.gmoe_down, false };
        if (!L.d_expert_hist || M > 16u) return r;
        const uint8_t* const* t = expert_cache.fetch(L.cache_layer, e->d_moe_grp_ids, M * top_k, frontier_pdl_enabled(), e->stream);
        if (!t) return r;
        r.gate.d_tab = t; r.up.d_tab = t + E; r.down.d_tab = t + 2u * E;
        r.counted = true;
        e->cur_launches += 2u;
        return r;
    }

    inline void count_experts(be_engine* e, const Layer& L, uint32_t M) {
        if (!L.d_expert_hist) return;
        const uint32_t n = M * top_k;
        bloodengine::spark::qwen4::q4_launch_pdl(
            e->stream, dim3((n + 255u) >> 8u), dim3(256u), 0u, frontier_pdl_enabled(),
            bloodengine::spark::qwen4::k_q4_expert_count, e->d_moe_grp_ids, n, E, L.d_expert_hist);
        e->cur_launches++;
    }

    /* Strata NVMe 3-tier SSD Slot-Indirect MoE Layer Execution (SparkStrataGpuPool + k_q4_strata_moe_slot_gemv_pdl). */
    inline bool run_strata_moe_layer(be_engine* e, Layer& L, uint32_t M) {
        using namespace bloodengine::spark::qwen4;
        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * E;
        const size_t need_mk = static_cast<size_t>(M) * top_k;
        if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, need_mk)) return false;
        Qwen4RouterWeightKind rk{};
        if (M <= 16u && E <= 512u && top_k <= 16u && qwen4_rt_detail::q4_router_mat_ok(L.moe_router, rk)) {
            Qwen4FusedRouterDesc rd{};
            rd.w_ptr = L.moe_router.d_w;
            rd.s_ptr = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_s);
            rd.b_ptr = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_b);
            rd.bias  = L.moe_router.d_bias;
            rd.x     = d_x_blk;
            rd.logits_scratch = d_router_logits;
            rd.done_cnt       = d_router_done;
            rd.out_ids = e->d_moe_grp_ids;
            rd.out_w   = e->d_moe_grp_wts;
            rd.kind    = static_cast<uint32_t>(rk);
            rd.bits    = L.moe_router.bits;
            rd.gs      = L.moe_router.gs;
            rd.wpr     = L.moe_router.wpr;
            rd.M = M; rd.E = E; rd.K = H; rd.top_k = top_k; rd.route_scale = 1.0f;
            launch_q4_fused_router_topk_pdl(rd, e->stream, frontier_pdl_enabled());
            e->cur_launches++;
        } else {
            run_linear_safe(e, L.moe_router, d_x_blk, e->d_moe_grp_logits, M, true);
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                bloodengine::spark::moe3d::k_moe3d_route_batch,
                e->d_moe_grp_logits, static_cast<const float*>(nullptr), e->d_moe_grp_ids, e->d_moe_grp_wts,
                M, E, top_k, static_cast<uint32_t>(bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK),
                0u, 0u, 1.0f);
            e->cur_launches++;
        }
        if (L.strata_gate.slot_base == nullptr || L.strata_gate.slot_map == nullptr) return false;
        const size_t y_need = need_mk * static_cast<size_t>(std::max<uint32_t>(moe_inter, H));
        if (!ensure_strata_exp_y_scratch(y_need)) return false;
        launch_q4_strata_moe_slot_gemv_pdl(L.strata_gate, e->d_moe_grp_ids, d_x_blk, d_bank0, M, top_k, E, 0u, e->stream, frontier_pdl_enabled());
        launch_q4_strata_moe_slot_gemv_pdl(L.strata_up,   e->d_moe_grp_ids, d_x_blk, d_bank1, M, top_k, E, 0u, e->stream, frontier_pdl_enabled());
        const size_t mid = need_mk * moe_inter;
        bloodengine::cuda_math::be_launch_pdl(
            e->stream, dim3(static_cast<unsigned>((mid + 255ULL) / 256ULL)), dim3(256u), 0u, frontier_pdl_enabled(),
            k_eng_mlp_act_f32, d_bank0, d_bank1, d_bank2, mid, 0u, 0.0f);
        launch_q4_strata_moe_slot_gemv_pdl(L.strata_down, e->d_moe_grp_ids, d_bank2, d_strata_exp_y, M, top_k, E, 1u, e->stream, frontier_pdl_enabled());
        launch_q4_strata_weighted_reduce_pdl(
            d_strata_exp_y, e->d_moe_grp_ids, e->d_moe_grp_wts, d_o_buf,
            M, H, top_k, ep_start, ep_end, e->stream, frontier_pdl_enabled());
        e->cur_launches += 5u;
        return true;
    }

    /* Internal Pure-GPU CUDA Graphs for M=1..16 Backbone (AR & SpecDec Verify) and 1-Step MTP Propose.
     * Works even in default SSD PLE mode by hoisting host io_uring PLE gather + H2D upload ahead of
     * graph replay (Layer-1 PLE inputs depend only on token IDs + history, never on Layer 0). */
    struct Q4GraphSlot {
        cudaGraph_t     graph             = nullptr;
        cudaGraphExec_t exec              = nullptr;
        uint64_t        launches          = 0u;
        uint32_t        warmup            = 0u;
        bool            ready             = false;
        bool            failed            = false;
        const int32_t*  sig_d_ids         = nullptr;
        const float*    sig_d_taps        = nullptr;
        uint32_t        sig_ple_preloaded = 0u;
        uint32_t        sig_kv_mode       = 0u;
        uint32_t        sig_cert_head     = 0u;
        uint32_t        sig_capture_row0  = 0u;
        uint32_t        sig_presnap       = 0u;
        uint32_t        sig_ple_all_rows  = 0u;
    };
    /* [M: 1..16][lg_key: 0=no_logits, 1=greedy_argmax, 2=full_logits][sparse: 0..1][mtp_prime: 0=none, 1=intra, 2=prev+intra] */
    static constexpr uint32_t kQ4LgVariants = 3u;
    Q4GraphSlot bb_graphs[17][kQ4LgVariants][2][3]{};
    /* [sparse: 0..1][head_mode: 0=full_argmax, 1=cert_head, 2=full_logits_no_proxy] */
    static constexpr uint32_t kQ4MtpHeadVariants = 3u;
    Q4GraphSlot mtp_graphs[2][kQ4MtpHeadVariants]{};
    int32_t*    d_graph_pos            = nullptr; /* [2]: [0]=trunk_start_pos, [1]=mtp_prev_pos */
    int32_t*    h_graph_pos_pin        = nullptr; /* [4] pinned staging: [0]=pos, [1]=mtp_pos, [2]=mtp_tok, [3]=draft_out */
    bool        q4_graph_eligible      = false;
    bool        q4_mtp_graph_eligible  = false;
    bool        q4_graph_prealloc_done = false;
    uint32_t    max_exl3_npad          = 0u;

    static bool q4_internal_graph_disabled() {
        static const bool dis = []() {
            const char* v = getenv("BE_QWEN4_NO_GRAPH");
            return (v != nullptr && v[0] == '1');
        }();
        return dis;
    }

    static void destroy_q4_graph_slot(Q4GraphSlot& g) {
        if (g.exec)  { cudaGraphExecDestroy(g.exec); g.exec  = nullptr; }
        if (g.graph) { cudaGraphDestroy(g.graph);    g.graph = nullptr; }
        g.launches          = 0u;
        g.warmup            = 0u;
        g.ready             = false;
        g.failed            = false;
        g.sig_d_ids         = nullptr;
        g.sig_d_taps        = nullptr;
        g.sig_ple_preloaded = 0u;
        g.sig_kv_mode       = 0u;
        g.sig_cert_head     = 0u;
        g.sig_capture_row0  = 0u;
        g.sig_presnap       = 0u;
        g.sig_ple_all_rows  = 0u;
    }

    uint32_t graph_scratch_rows = 16u; // preallocated for both graph families

    void invalidate_q4_graph_slots() {
        for (uint32_t m = 0u; m < 17u; ++m)
            for (uint32_t lg = 0u; lg < kQ4LgVariants; ++lg)
                for (uint32_t sp = 0u; sp < 2u; ++sp)
                    for (uint32_t mp = 0u; mp < 3u; ++mp)
                        destroy_q4_graph_slot(bb_graphs[m][lg][sp][mp]);
        for (uint32_t sp = 0u; sp < 2u; ++sp)
            for (uint32_t ch = 0u; ch < kQ4MtpHeadVariants; ++ch)
                destroy_q4_graph_slot(mtp_graphs[sp][ch]);
    }

    void destroy_q4_graphs() {
        invalidate_q4_graph_slots();
        graph_scratch_rows = 16u;
        if (d_graph_pos)     { cudaFree(d_graph_pos);         d_graph_pos     = nullptr; }
        if (h_graph_pos_pin) { cudaFreeHost(h_graph_pos_pin); h_graph_pos_pin = nullptr; }
        q4_graph_eligible      = false;
        q4_mtp_graph_eligible  = false;
        q4_graph_prealloc_done = false;
    }

    ~Qwen4Runtime() { free_gpu(); }

    bool ensure_exl3_yh_for_graph(be_engine* e) {
        if (max_exl3_npad == 0u || !e) return true;
        const size_t need_yh = 16ULL * static_cast<size_t>(max_exl3_npad);
        if (e->exl3_yh_cap >= need_yh && e->d_exl3_yh != nullptr) return true;
        invalidate_q4_graph_slots();
        if (e->d_exl3_yh) { cudaFree(e->d_exl3_yh); e->d_exl3_yh = nullptr; }
        e->exl3_yh_cap = 0u;
        if (cudaMalloc(&e->d_exl3_yh, need_yh * sizeof(float)) != cudaSuccess) return false;
        e->exl3_yh_cap = need_yh;
        return true;
    }

    bool has_native_spec() const { return loaded && mtp.loaded; }

    /* Safe wrapper around run_linear() guaranteeing e->d_xhad has >= M * max(w.K, hc_flat) floats,
     * plus Blackwell EXL3 FP8/TC Prefill (M>=17), Fused EXL3 Decode/Verify (M<=16), and All-20 GGUF DP4A! */
    void run_linear_safe(be_engine* e, const BeMatrix& w, const float* d_x, float* d_y, uint32_t M, bool add_bias = true) {
        if (w.kind == MAT_NONE || M == 0u) return;
#ifdef BE_HAS_CUBLASLT
        if (M >= 17u && w.kind == MAT_EXL3 && !e->exact_prefill_parity && e->lt_handle &&
            (w.K & 127u) == 0u && (w.exl3_n_pad & 127u) == 0u && w.N <= w.exl3_n_pad) {
            if (e->fp8_pf.linear_f32(w, e->d_iq_grids, d_x, d_y, M, add_bias, 1.0f, 0.0f, nullptr, e->stream, e->cur_launches, 17u)) {
                return;
            }
            if (bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                    e->lt_handle, exl3_pf_sc,
                    reinterpret_cast<const uint16_t*>(w.d_w), w.d_exl3_su, w.d_exl3_sv,
                    d_x, d_y, M, w.exl3_n_pad, w.K, w.bits, w.exl3_variant,
                    bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream,
                    frontier_pdl_enabled(), w.N) == cudaSuccess) {
                e->cur_launches += 4u;
                if (add_bias && w.d_bias) {
                    k_eng_add_bias_rows<<<dim3((w.N + 255u) / 256u, M), 256, 0, e->stream>>>(d_y, w.d_bias, M, w.N);
                    e->cur_launches++;
                }
                return;
            }
        }
#endif
        if (M <= 16u && w.kind == MAT_EXL3 && d_q4_xhad != nullptr &&
            (w.K & 127u) == 0u && (w.exl3_n_pad & 127u) == 0u && w.N <= w.exl3_n_pad &&
            w.bits >= 2u && w.bits <= 16u && w.exl3_variant <= 2u) {
            const bool need_yh = ((w.exl3_n_pad >> 7u) < 48u);
            if (!need_yh || spark_ensure_exl3_yh_scratch(e, static_cast<size_t>(M) * w.exl3_n_pad)) {
                uint32_t nl = 0u;
                if (bloodengine::spark::qwen4::launch_q4_exl3_gemv_fwht_pdl(
                        reinterpret_cast<const uint16_t*>(w.d_w), w.d_exl3_su, w.d_exl3_sv,
                        add_bias ? w.d_bias : nullptr, d_x, d_q4_xhad,
                        need_yh ? e->d_exl3_yh : nullptr, d_y,
                        M, w.exl3_n_pad, w.N, w.K, w.bits, w.exl3_variant,
                        &nl, e->stream, frontier_pdl_enabled()) == cudaSuccess) {
                    e->cur_launches += nl;
                    return;
                }
            }
        }
        if (M <= 16u && qwen4_rt_detail::q4_try_gguf_ext_dp4a_m1_16(e, w, d_x, d_y, M, add_bias)) {
            return;
        }
        float* saved_xhad = e->d_xhad;
        if (d_q4_xhad != nullptr) {
            e->d_xhad = d_q4_xhad;
        }
        run_linear(e, w, d_x, d_y, M, add_bias);
        e->d_xhad = saved_xhad;
    }

    bool ensure_scratch(uint32_t M) {
        const uint32_t m_pad = (M + 15u) & ~15u;
        if (m_pad <= scratch_m_cap) return true;
        const uint32_t cap = std::max<uint32_t>(m_pad, std::max<uint32_t>(scratch_m_cap * 2u, 16u));
        auto realloc_f = [](float*& ptr, size_t elems) -> bool {
            if (ptr) { cudaFree(ptr); ptr = nullptr; }
            return cudaMalloc(&ptr, std::max<size_t>(elems, 1u) * sizeof(float)) == cudaSuccess;
        };
        const uint32_t max_wide = std::max<uint32_t>(
            std::max<uint32_t>(hc_flat, gdn_conv_dim),
            std::max<uint32_t>(Hq_loc * 2u * Hd,
                               std::max<uint32_t>(gdn_v_dim, std::max<uint32_t>(shared_inter_loc, moe_inter))));
        uint32_t max_lr = hc_lowrank;
        for (const auto& L : layers) {
            max_lr = std::max<uint32_t>(max_lr, std::max<uint32_t>(L.hc_attn.lowrank, L.hc_mlp.lowrank));
        }
        max_lr = std::max<uint32_t>(max_lr, hc_final.lowrank);
        if (mtp.loaded) {
            max_lr = std::max<uint32_t>(max_lr, mtp.hc_final.lowrank);
            for (const auto& ML : mtp.layers) {
                max_lr = std::max<uint32_t>(max_lr, std::max<uint32_t>(ML.hc_attn.lowrank, ML.hc_mlp.lowrank));
            }
        }

        bool ok = true;
        ok = ok && realloc_f(d_h,       static_cast<size_t>(cap) * hc_flat);
        ok = ok && realloc_f(d_h_alt,   static_cast<size_t>(cap) * hc_flat);
        ok = ok && realloc_f(d_q4_xhad, static_cast<size_t>(cap) * max_wide);
        if (ok && d_exl3_xh4 == nullptr) {
            const size_t xh4_elems = 16ULL * 4ULL * static_cast<size_t>(std::max<uint32_t>(H, 4096u));
            ok = (cudaMalloc(&d_exl3_xh4, xh4_elems * sizeof(float)) == cudaSuccess);
        }
        ok = ok && realloc_f(d_bank0,   static_cast<size_t>(cap) * max_wide);
        ok = ok && realloc_f(d_bank1,   static_cast<size_t>(cap) * max_wide);
        ok = ok && realloc_f(d_bank2,   static_cast<size_t>(cap) * max_wide);
        ok = ok && realloc_f(d_bank3,   static_cast<size_t>(cap) * max_wide);
        ok = ok && realloc_f(d_x_blk,   static_cast<size_t>(cap) * H);
        ok = ok && realloc_f(d_o_buf,   static_cast<size_t>(cap) * H);
        ok = ok && realloc_f(d_sh_out,  static_cast<size_t>(cap) * H);
        ok = ok && realloc_f(d_hc_a,    static_cast<size_t>(cap) * max_lr);
        ok = ok && realloc_f(d_inj_pre, static_cast<size_t>(cap) * hc_count);
        if (ok && d_router_logits == nullptr) {
            ok = (cudaMalloc(&d_router_logits, 16ull * 512ull * sizeof(float)) == cudaSuccess);
        }
        if (ok && d_router_done == nullptr) {
            ok = (cudaMalloc(&d_router_done, sizeof(uint32_t)) == cudaSuccess) &&
                 (cudaMemset(d_router_done, 0, sizeof(uint32_t)) == cudaSuccess);
        }
        ok = ok && realloc_f(d_inj_alt, static_cast<size_t>(cap) * hc_count);
        ok = ok && realloc_f(d_sg_logit, static_cast<size_t>(cap));
        ok = ok && realloc_f(d_k_buf,   static_cast<size_t>(cap) * Hkv_loc * Hd);
        ok = ok && realloc_f(d_v_buf,   static_cast<size_t>(cap) * Hkv_loc * Hd);
        ok = ok && realloc_f(d_idx_qk_buf, static_cast<size_t>(cap) * (idx_hq + 1u) * idx_hd);
        ok = ok && realloc_f(d_idx_k_tmp,  static_cast<size_t>(cap) * idx_hd);
        ok = ok && realloc_f(d_idx_q,      static_cast<size_t>(cap) * idx_hq * idx_hd);
        ok = ok && realloc_f(d_gdn_ba_tmp, static_cast<size_t>(cap) * 2u * gdn_hv);
        ok = ok && realloc_f(d_gdn_a,      static_cast<size_t>(cap) * gdn_hv);
        ok = ok && realloc_f(d_gdn_b,      static_cast<size_t>(cap) * gdn_hv);
        ok = ok && realloc_f(d_ple_emb,    static_cast<size_t>(cap) * std::max<uint32_t>(ple.ple_dim, H));
        if (d_top_blocks) { cudaFree(d_top_blocks); d_top_blocks = nullptr; }
        ok = ok && (cudaMalloc(&d_top_blocks, static_cast<size_t>(cap) * idx_top_k * sizeof(int32_t)) == cudaSuccess);
        /* One-time fixed-size Split-KV QSA + Multi-CTA Indexer decode scratch (M <= 16) */
        if (!d_idx_scores) {
            ok = ok && (cudaMalloc(&d_idx_scores, static_cast<size_t>(16u) * max_idx_blocks * sizeof(float)) == cudaSuccess);
        }
        if (!d_qsa_pm) {
            const size_t n_part = static_cast<size_t>(16u) * Hq_loc * 16u;
            ok = ok && (cudaMalloc(&d_qsa_pm, n_part * sizeof(float)) == cudaSuccess);
            ok = ok && (cudaMalloc(&d_qsa_pl, n_part * sizeof(float)) == cudaSuccess);
            ok = ok && (cudaMalloc(&d_qsa_po, n_part * Hd * sizeof(float)) == cudaSuccess);
        }
        /* Pre-allocated 2-Phase TC WY GDN prefill record buffer (zero cudaMalloc during prefill!) */
        if (cap > 16u && gdn_hv > 0u) {
            const uint32_t need_chunks = (cap + 15u) >> 4u;
            if (need_chunks > gdn_tc_chunks_cap) {
                if (d_gdn_tc_recs) { cudaFree(d_gdn_tc_recs); d_gdn_tc_recs = nullptr; }
                const size_t rec_bytes = static_cast<size_t>(gdn_hv) * need_chunks *
                                         sizeof(bloodengine::spark::qwen4::Qwen4GdnChunkRecord);
                if (cudaMalloc(&d_gdn_tc_recs, rec_bytes) == cudaSuccess) {
                    gdn_tc_chunks_cap = need_chunks;
                } else {
                    gdn_tc_chunks_cap = 0u;
                }
            }
        }
        if (d_ple_sidx) { cudaFree(d_ple_sidx); d_ple_sidx = nullptr; }
        if (d_ple_lrow) { cudaFree(d_ple_lrow); d_ple_lrow = nullptr; }
        const size_t ple_slots = static_cast<size_t>(cap) * std::max<uint32_t>(ple.num_heads, 1u);
        ok = ok && (cudaMalloc(&d_ple_sidx, ple_slots * sizeof(uint32_t)) == cudaSuccess);
        ok = ok && (cudaMalloc(&d_ple_lrow, ple_slots * sizeof(uint32_t)) == cudaSuccess);
        if (ok) scratch_m_cap = cap;
        return ok;
    }

    bool ensure_mtp_scratch(uint32_t M) {
        const uint32_t m_pad = (M + 15u) & ~15u;
        if (m_pad <= mtp_m_cap) return true;
        if (mtp_m_cap > 0u) invalidate_q4_graph_slots();
        const uint32_t cap = std::max<uint32_t>(m_pad, 16u);
        auto realloc_f = [](float*& ptr, size_t elems) -> bool {
            if (ptr) { cudaFree(ptr); ptr = nullptr; }
            return cudaMalloc(&ptr, std::max<size_t>(elems, 1u) * sizeof(float)) == cudaSuccess;
        };
        if (d_mtp_ids) { cudaFree(d_mtp_ids); d_mtp_ids = nullptr; }
        bool ok = (cudaMalloc(&d_mtp_ids, static_cast<size_t>(cap) * sizeof(int32_t)) == cudaSuccess);
        ok = ok && realloc_f(d_mtp_emb, static_cast<size_t>(cap) * H);
        ok = ok && realloc_f(d_mtp_en,  static_cast<size_t>(cap) * H);
        ok = ok && realloc_f(d_mtp_hn,  static_cast<size_t>(cap) * hc_flat);
        ok = ok && realloc_f(d_mtp_ep,  static_cast<size_t>(cap) * hc_flat);
        ok = ok && realloc_f(d_mtp_h,   static_cast<size_t>(cap) * hc_flat);
        if (ok) mtp_m_cap = cap;
        return ok;
    }

    void decode_exl3_embed_host(const int32_t* ids, uint32_t M, float embed_scale) {
        if (exl3_emb.stage.size() < static_cast<size_t>(M) * H) {
            exl3_emb.stage.resize(static_cast<size_t>(M) * H);
        }
        auto decode_one = [&](uint32_t m) {
            const uint32_t tok = (ids[m] >= 0 && static_cast<uint32_t>(ids[m]) < exl3_emb.V)
                ? static_cast<uint32_t>(ids[m]) : 0u;
            const uint16_t* row_pk = exl3_emb.trellis.data() + static_cast<size_t>(tok) * exl3_emb.words_per_row;
            const float* gsc = exl3_emb.group_scales.empty()
                ? nullptr : (exl3_emb.group_scales.data() + static_cast<size_t>(tok) * exl3_emb.num_groups);
            const float* sf32 = exl3_emb.signs_f32.empty() ? nullptr : exl3_emb.signs_f32.data();
            const uint16_t* sbits = exl3_emb.signs_bits.empty() ? nullptr : exl3_emb.signs_bits.data();
            float* dst = exl3_emb.stage.data() + static_cast<size_t>(m) * H;
            bloodengine::spark::qwen4::q4_exl3_dequant_row_trellis_1d(
                row_pk, exl3_emb.num_groups, exl3_emb.group_size, exl3_emb.bits2,
                exl3_emb.variant, /*apply_hadamard=*/1u,
                gsc, sf32, sbits, nullptr, dst, exl3_emb.bit_order);
            if (embed_scale != 1.0f) {
                for (uint32_t d = 0u; d < H; ++d) dst[d] *= embed_scale;
            }
        };
        if (M >= 32u) {
            const uint32_t nth = std::min<uint32_t>(8u, M);
            std::vector<std::thread> pool;
            pool.reserve(nth);
            for (uint32_t th = 0u; th < nth; ++th) {
                pool.emplace_back([&, th]() {
                    for (uint32_t m = th; m < M; m += nth) decode_one(m);
                });
            }
            for (auto& t : pool) t.join();
        } else {
            for (uint32_t idx = 0u; idx < M; ++idx) decode_one(idx);
        }
    }

    /* Embedding lookup into d_out [M, H] supporting ALL formats incl. GPU In-Graph EXL3 1D row-trellis! */
    bool embed_rows(be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M, float* d_out) {
        if (M == 0u) return true;
        if (exl3_emb.active) {
            if (exl3_emb.gpu_ready && exl3_emb.d_trellis != nullptr && d_ids != nullptr) {
                if (bloodengine::spark::qwen4::launch_q4_exl3_embed_lookup_pdl(
                        exl3_emb.d_trellis, exl3_emb.d_group_scales,
                        exl3_emb.d_signs_f32, exl3_emb.d_signs_bits,
                        d_ids, d_out, M, exl3_emb.V, exl3_emb.H,
                        exl3_emb.num_groups, exl3_emb.group_size, exl3_emb.words_per_row,
                        exl3_emb.bits2, exl3_emb.variant, exl3_emb.bit_order,
                        /*apply_hadamard=*/1u, e->embed_scale,
                        e->stream, frontier_pdl_enabled()) != cudaSuccess) {
                    return false;
                }
                e->cur_launches++;
                return true;
            }
            std::vector<int32_t> tmp_ids;
            const int32_t* ids = h_ids;
            if (ids == nullptr) {
                tmp_ids.resize(M);
                cudaStreamSynchronize(e->stream);
                cudaMemcpy(tmp_ids.data(), d_ids, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost);
                ids = tmp_ids.data();
            }
            decode_exl3_embed_host(ids, M, e->embed_scale);
            cudaMemcpyAsync(d_out, exl3_emb.stage.data(), static_cast<size_t>(M) * H * sizeof(float),
                            cudaMemcpyHostToDevice, e->stream);
            return true;
        }

        if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
            k_eng_embed_affine<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
                d_ids, d_out, M, H,
                e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
            k_eng_embed_fp4_micro<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                d_ids, d_out, M, H,
                e->embed_tokens.bits, e->embed_tokens.global_mult, e->embed_scale);
        } else {
            const uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u
                              : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
            k_eng_embed_dense<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                e->embed_tokens.d_w, d_ids, d_out, M, H, dt, e->embed_scale);
        }
        e->cur_launches++;
        if (e->embed_tokens.d_signs != nullptr && e->embed_tokens.had_block >= 64u &&
            (H % e->embed_tokens.had_block) == 0u) {
            k_eng_prism_fwht_rows<<<dim3(H / e->embed_tokens.had_block, M), 256, 0, e->stream>>>(
                d_out, e->embed_tokens.d_signs, d_out, M, H, e->embed_tokens.had_block, 1u);
            e->cur_launches++;
        }
        return true;
    }

    /* Eligibility check for 2-Launch Zero-Reload Mega-Fused mHC (BF16, F16, Affine 4/6/8-bit) */
    bool hc_block_mega_ok(const HcBlock& hc, bool need_inj) const {
        using namespace bloodengine::spark::qwen4;
        if (!hc.active || (hc_flat & 15u) != 0u || (hc.lowrank & 7u) != 0u || (H & 3u) != 0u) return false;
        Qwen4HcWeightKind dk{}, uk{}, ik{};
        if (!qwen4_rt_detail::q4_hc_mat_ok(hc.down, dk) || !qwen4_rt_detail::q4_hc_mat_ok(hc.up, uk)) return false;
        if (need_inj) {
            if (hc.inject.kind == MAT_NONE) return false;
            if (!qwen4_rt_detail::q4_hc_mat_ok(hc.inject, ik)) return false;
        }
        return true;
    }

    /* 4-Stream Bottleneck mHC Collapse (+ optional inject pre-gate computation; fallback for GGUF/EXL3) */
    void run_hc_collapse(
        be_engine* e,
        const HcBlock& hc,
        const float* d_h_in,
        float* d_x_out,
        float* d_inj_out,
        uint32_t M)
    {
        using namespace bloodengine::spark::qwen4;
        launch_q4_mhc_rmsnorm_4stream(
            d_h_in, hc.d_norm, d_bank0, M, H, hc_count, eps, hc.unit_offset ? 1u : 0u, e->stream);
        e->cur_launches++;
        qwen4_rt_detail::q4_invalidate_fp8_x(e);

        run_linear_safe(e, hc.down, d_bank0, d_hc_a, M, false);
        if (d_inj_out != nullptr && hc.inject.kind != MAT_NONE) {
            /* Reuses d_bank0 FP8 cache when M >= 17! */
            run_linear_safe(e, hc.inject, d_bank0, d_inj_out, M, false);
        }

        launch_q4_mhc_scale_silu(d_hc_a, M, hc.lowrank, hc_count, e->stream);
        e->cur_launches++;
        qwen4_rt_detail::q4_invalidate_fp8_x(e);

        run_linear_safe(e, hc.up, d_hc_a, d_bank1, M, false);
        launch_q4_mhc_sigmoid_mix(d_bank1, d_bank0, d_x_out, M, H, hc_count, e->stream);
        e->cur_launches++;
        qwen4_rt_detail::q4_invalidate_fp8_x(e);
    }

    /* Eligibility check for L2-Tiled FP8 TC Prefill mHC (`M >= 17`) */
    bool hc_block_fp8_pf_ok(be_engine* e, const HcBlock& hc, bool need_inj) const {
#ifdef BE_HAS_CUBLASLT
        static const bool mhc_fp8_pf_en = []() {
            const char* v = getenv("BE_Q4_NO_MHC_FP8");
            return !(v && v[0] == '1');
        }();
        if (!mhc_fp8_pf_en || e->exact_prefill_parity || !hc.active ||
            H != 2048u || hc_count != 4u || hc.lowrank > 1024u ||
            (hc.down.N & 15u) != 0u || (hc.down.K & 15u) != 0u ||
            (hc.up.N & 15u) != 0u || (hc.up.K & 15u) != 0u ||
            hc.down.d_signs != nullptr || hc.up.d_signs != nullptr ||
            hc.down.kind == MAT_JANGH2 || hc.up.kind == MAT_JANGH2 ||
            !e->fp8_pf.matrix_fp8_eligible(hc.down) || !e->fp8_pf.matrix_fp8_eligible(hc.up)) {
            return false;
        }
        if (e->fp8_pf.choose_tile_n(hc.down.N, hc.down.K) < hc.down.N ||
            e->fp8_pf.choose_tile_n(hc.up.N, hc.up.K) < hc.up.N) {
            return false;
        }
        bloodengine::spark::qwen4::Qwen4HcWeightKind ik_fp8{};
        return !need_inj || (hc.d_inj_bf16 != nullptr) || qwen4_rt_detail::q4_hc_mat_ok(hc.inject, ik_fp8);
#else
        (void)e; (void)hc; (void)need_inj;
        return false;
#endif
    }

    /* Mega-Fused mHC Collapse with Optional Deferred Ping-Pong `inject_add` Fusion!
     * Cuts 7 launches/block -> 2 launches/block on M=1 decode (BF16/F16/Affine 4,6,8-bit) and
     * runs 100% L2-resident (M_TILE=256) FP8 Tensor-Core prefill on M>=17 (optional BF16 d_h!). */
    void run_hc_collapse_ex(
        be_engine* e,
        const HcBlock& hc,
        float*& d_h_cur,
        float*& d_h_alt_ptr,
        const float* d_prev_y,
        const float* d_prev_z,
        bool& pending_inj,
        float* d_x_out,
        float* d_inj_out,
        uint32_t M,
        bool h_is_bf16 = false)
    {
        using namespace bloodengine::spark::qwen4;
        const bool need_inj = (d_inj_out != nullptr && hc.inject.kind != MAT_NONE);

#ifdef BE_HAS_CUBLASLT
        /* Wave 30A L2-Tiled (`M_TILE = 256`) FP8 TC Prefill Fast Path (`M >= 17`):
         *   - Dequant `hc.down` (2 MiB) & `hc.up` (2 MiB) ONCE per block into L2-resident `d_w_fp8[0/1]`.
         *   - Process `M` in `256`-row tiles: `d_hn_bf16` (4 MiB) + `d_x_fp8` (2 MiB) + `d_c0` (4 MiB) +
         *     weights (4 MiB) = `14 MiB < 24 MiB` GB10 L2 cache (ZERO intermediate DRAM spill)!
         *   - Fused `c0 -> silu -> FP8` & fused `c0 -> sigmoid_mix` eliminate BOTH rescale passes & `d_mpre_bf16`!
         *   - Optional `h_is_bf16` halves 4-stream residual DRAM traffic (`-285 ms` on 4K PF!). */
        if (M >= 17u && hc_block_fp8_pf_ok(e, hc, need_inj)) {
            constexpr uint32_t kMTile = 256u;
            const uint32_t max_tile_pad = (std::min<uint32_t>(M, kMTile) + 15u) & ~15u;
            const uint32_t max_nk = std::max(hc_flat, hc.lowrank);
            if (e->fp8_pf.ensure(max_tile_pad, max_nk, max_nk, e->stream)) {
                Qwen4HcWeightKind ik_fp8{};
                if (need_inj && hc.d_inj_bf16 == nullptr) (void)qwen4_rt_detail::q4_hc_mat_ok(hc.inject, ik_fp8);
                const bool do_inj = pending_inj && (d_prev_y != nullptr) && (d_prev_z != nullptr);

                /* Synchronize with any prior low-prio async prefetch on deq_stream, then dequant BOTH weights ONCE! */
                cudaStreamWaitEvent(e->stream, e->fp8_pf.ev_deq_done[0], 0);
                cudaStreamWaitEvent(e->stream, e->fp8_pf.ev_deq_done[1], 0);
                e->fp8_pf.pref_slot_ptr[0] = nullptr;
                e->fp8_pf.pref_slot_ptr[1] = nullptr;
                e->fp8_pf.dequant_tile_on_stream(hc.down, e->d_iq_grids, 0u, hc.down.N, 0, 0, e->stream);
                e->fp8_pf.dequant_tile_on_stream(hc.up,   e->d_iq_grids, 0u, hc.up.N,   1, 1, e->stream);
                e->cur_launches += 2u;

                __nv_bfloat16* d_hn_bf16 = reinterpret_cast<__nv_bfloat16*>(d_bank0); /* Base pinned: 4 MiB L2-hot! */
                const float alpha_lt = 1.0f, beta_lt = 0.0f;

                for (uint32_t m0 = 0u; m0 < M; m0 += kMTile) {
                    const uint32_t mc     = std::min<uint32_t>(kMTile, M - m0);
                    const uint32_t mc_pad = (mc + 15u) & ~15u;

                    Qwen4HcDownBotDesc dd{};
                    if (h_is_bf16) {
                        __nv_bfloat16* hb = reinterpret_cast<__nv_bfloat16*>(d_h_cur) + static_cast<size_t>(m0) * hc_flat;
                        dd.h_in  = reinterpret_cast<const float*>(hb);
                        dd.h_out = do_inj ? reinterpret_cast<float*>(hb) : nullptr;
                    } else {
                        dd.h_in  = d_h_cur + static_cast<size_t>(m0) * hc_flat;
                        dd.h_out = do_inj ? (d_h_cur + static_cast<size_t>(m0) * hc_flat) : nullptr;
                    }
                    dd.y           = do_inj ? (d_prev_y + static_cast<size_t>(m0) * H) : nullptr;
                    dd.z           = do_inj ? (d_prev_z + static_cast<size_t>(m0) * hc_count) : nullptr;
                    dd.w_norm      = hc.d_norm;
                    dd.next_inj    = need_inj ? (d_inj_out + static_cast<size_t>(m0) * hc_count) : nullptr;
                    if (need_inj) {
                        if (hc.d_inj_bf16 != nullptr) {
                            dd.inj_w    = hc.d_inj_bf16;
                            dd.inj_kind = static_cast<uint32_t>(QWEN4_HC_BF16);
                        } else {
                            dd.inj_w    = hc.inject.d_w;
                            dd.inj_s    = reinterpret_cast<const __nv_bfloat16*>(hc.inject.d_s);
                            dd.inj_b    = reinterpret_cast<const __nv_bfloat16*>(hc.inject.d_b);
                            dd.inj_kind = static_cast<uint32_t>(ik_fp8);
                            dd.inj_bits = hc.inject.bits;
                            dd.inj_gs   = hc.inject.gs;
                            dd.inj_wpr  = hc.inject.wpr;
                        }
                    }
                    dd.rows        = mc;
                    dd.dim         = H;
                    dd.hc          = hc_count;
                    dd.k           = hc_flat;
                    dd.rank        = hc.lowrank;
                    dd.n_inj       = need_inj ? hc_count : 0u;
                    dd.inject      = do_inj ? 1u : 0u;
                    dd.unit_offset = hc.unit_offset ? 1u : 0u;
                    dd.eps         = eps;

                    if (h_is_bf16) {
                        q4_launch_pdl(e->stream, dim3(mc_pad), dim3(256u), 0u, frontier_pdl_enabled(),
                                      k_q4_hc_inj_norm_winj_fp8_pf<true>,
                                      dd, d_hn_bf16, e->fp8_pf.d_x_fp8, e->fp8_pf.d_sx, mc_pad);
                    } else {
                        q4_launch_pdl(e->stream, dim3(mc_pad), dim3(256u), 0u, frontier_pdl_enabled(),
                                      k_q4_hc_inj_norm_winj_fp8_pf<false>,
                                      dd, d_hn_bf16, e->fp8_pf.d_x_fp8, e->fp8_pf.d_sx, mc_pad);
                    }
                    e->cur_launches++;

                    /* GEMM 1: hc.down [hc.lowrank, 8192] x d_x_fp8 [mc_pad, 8192]^T -> d_c0 [mc_pad, hc.lowrank] (L2!) */
                    const auto* plan_dn = e->fp8_pf.get_plan(
                        mc_pad, hc.lowrank, hc.lowrank, hc_flat,
                        e->fp8_pf.d_w_fp8[0], e->fp8_pf.d_x_fp8, e->fp8_pf.d_c0, e->stream);
                    if (!plan_dn || cublasLtMatmul(
                            e->fp8_pf.lt, plan_dn->op, &alpha_lt,
                            e->fp8_pf.d_w_fp8[0], plan_dn->lA,
                            e->fp8_pf.d_x_fp8,    plan_dn->lB,
                            &beta_lt,
                            e->fp8_pf.d_c0,       plan_dn->lC,
                            e->fp8_pf.d_c0,       plan_dn->lC,
                            &plan_dn->algo, e->fp8_pf.d_ws, e->fp8_pf.ws_bytes, e->stream) != CUBLAS_STATUS_SUCCESS) {
                        const size_t nw = static_cast<size_t>(mc_pad) * hc.lowrank;
                        bloodengine::spark::prefill::k_fp8pf_row_fallback<<<static_cast<unsigned>((nw + 7ULL) >> 3ULL), 256, 0, e->stream>>>(
                            e->fp8_pf.d_x_fp8, e->fp8_pf.d_w_fp8[0], e->fp8_pf.d_c0, mc_pad, hc.lowrank, hc.lowrank, hc_flat);
                    }
                    e->cur_launches++;

                    /* Fused Rescale + SiLU(v/4) + Row-FP8 Quant directly from L2-hot d_c0! */
                    q4_launch_pdl(e->stream, dim3(mc_pad), dim3(256u), 0u, frontier_pdl_enabled(),
                                  k_q4_hc_c0_rescale_silu_quant_fp8,
                                  e->fp8_pf.d_c0, e->fp8_pf.d_sx, e->fp8_pf.d_sw[0],
                                  e->fp8_pf.d_x_fp8, e->fp8_pf.d_sx_alt,
                                  mc, mc_pad, hc.lowrank, 1.0f / static_cast<float>(hc_count));
                    e->cur_launches++;

                    /* GEMM 2: hc.up [8192, hc.lowrank] x d_x_fp8 [mc_pad, hc.lowrank]^T -> d_c0 [mc_pad, 8192] (L2!) */
                    const auto* plan_up = e->fp8_pf.get_plan(
                        mc_pad, hc_flat, hc_flat, hc.lowrank,
                        e->fp8_pf.d_w_fp8[1], e->fp8_pf.d_x_fp8, e->fp8_pf.d_c0, e->stream);
                    if (!plan_up || cublasLtMatmul(
                            e->fp8_pf.lt, plan_up->op, &alpha_lt,
                            e->fp8_pf.d_w_fp8[1], plan_up->lA,
                            e->fp8_pf.d_x_fp8,    plan_up->lB,
                            &beta_lt,
                            e->fp8_pf.d_c0,       plan_up->lC,
                            e->fp8_pf.d_c0,       plan_up->lC,
                            &plan_up->algo, e->fp8_pf.d_ws, e->fp8_pf.ws_bytes, e->stream) != CUBLAS_STATUS_SUCCESS) {
                        const size_t nw = static_cast<size_t>(mc_pad) * hc_flat;
                        bloodengine::spark::prefill::k_fp8pf_row_fallback<<<static_cast<unsigned>((nw + 7ULL) >> 3ULL), 256, 0, e->stream>>>(
                            e->fp8_pf.d_x_fp8, e->fp8_pf.d_w_fp8[1], e->fp8_pf.d_c0, mc_pad, hc_flat, hc_flat, hc.lowrank);
                    }
                    e->cur_launches++;

                    /* Fused Rescale + Sigmoid-Mix directly from L2-hot d_c0 & d_hn_bf16 -> x_out! */
                    q4_launch_pdl(e->stream, dim3(((H >> 2u) + 255u) / 256u, mc), dim3(256u), 0u,
                                  frontier_pdl_enabled(),
                                  k_q4_mhc_fp8_c0_sigmoid_mix,
                                  e->fp8_pf.d_c0, e->fp8_pf.d_sx_alt, e->fp8_pf.d_sw[1],
                                  d_hn_bf16, d_x_out + static_cast<size_t>(m0) * H, mc, H, hc_count);
                    e->cur_launches++;
                }

                cudaEventRecord(e->fp8_pf.ev_w_done[0],  e->stream);
                cudaEventRecord(e->fp8_pf.ev_w_done[1],  e->stream);
                cudaEventRecord(e->fp8_pf.ev_sw_done[0], e->stream);
                cudaEventRecord(e->fp8_pf.ev_sw_done[1], e->stream);
                if (do_inj) pending_inj = false;
                qwen4_rt_detail::q4_invalidate_fp8_x(e);
                return;
            }
        }
#endif

        if (hc_block_mega_ok(hc, need_inj)) {
            Qwen4HcWeightKind dk{}, uk{}, ik{};
            const bool few = M <= 16u && qwen4_rt_detail::q4_hc_mat_ok(hc.down_few, dk) &&
                             qwen4_rt_detail::q4_hc_mat_ok(hc.up_few, uk);
            const BeMatrix& w_down = few ? hc.down_few : hc.down;
            const BeMatrix& w_up   = few ? hc.up_few : hc.up;
            (void)qwen4_rt_detail::q4_hc_mat_ok(w_down, dk);
            (void)qwen4_rt_detail::q4_hc_mat_ok(w_up, uk);
            if (need_inj) (void)qwen4_rt_detail::q4_hc_mat_ok(hc.inject, ik);

            const bool do_inj = pending_inj && (d_prev_y != nullptr) && (d_prev_z != nullptr);
            /* M=1 uses ping-pong d_h_alt_ptr (multiple CTAs read h_in); M>=2 is race-free in-place! */
            float* h_dst = do_inj ? ((M == 1u) ? d_h_alt_ptr : d_h_cur) : nullptr;

            Qwen4HcDownBotDesc dd{};
            dd.h_in        = d_h_cur;
            dd.y           = do_inj ? d_prev_y : nullptr;
            dd.z           = do_inj ? d_prev_z : nullptr;
            dd.w_norm      = hc.d_norm;
            dd.h_out       = h_dst;
            dd.hn_out      = d_bank0;
            dd.low_act     = d_hc_a;
            dd.next_inj    = need_inj ? d_inj_out : nullptr;
            dd.splitk_buf  = (M >= 17u) ? d_bank1 : nullptr;
            dd.down_w      = w_down.d_w;
            dd.down_s      = reinterpret_cast<const __nv_bfloat16*>(w_down.d_s);
            dd.down_b      = reinterpret_cast<const __nv_bfloat16*>(w_down.d_b);
            dd.down_kind   = static_cast<uint32_t>(dk);
            dd.down_bits   = w_down.bits;
            dd.down_gs     = w_down.gs;
            dd.down_wpr    = w_down.wpr;
            if (need_inj) {
                dd.inj_w    = hc.inject.d_w;
                dd.inj_s    = reinterpret_cast<const __nv_bfloat16*>(hc.inject.d_s);
                dd.inj_b    = reinterpret_cast<const __nv_bfloat16*>(hc.inject.d_b);
                dd.inj_kind = static_cast<uint32_t>(ik);
                dd.inj_bits = hc.inject.bits;
                dd.inj_gs   = hc.inject.gs;
                dd.inj_wpr  = hc.inject.wpr;
            }
            dd.rows        = M;
            dd.dim         = H;
            dd.hc          = hc_count;
            dd.k           = hc_flat;
            dd.rank        = hc.lowrank;
            dd.n_inj       = need_inj ? hc_count : 0u;
            dd.inject      = do_inj ? 1u : 0u;
            dd.unit_offset = hc.unit_offset ? 1u : 0u;
            dd.eps         = eps;

            Qwen4HcUpMixDesc ud{};
            ud.low_act = d_hc_a;
            ud.hn      = d_bank0;
            ud.up_w    = w_up.d_w;
            ud.up_s    = reinterpret_cast<const __nv_bfloat16*>(w_up.d_s);
            ud.up_b    = reinterpret_cast<const __nv_bfloat16*>(w_up.d_b);
            ud.out     = d_x_out;
            ud.up_kind = static_cast<uint32_t>(uk);
            ud.up_bits = w_up.bits;
            ud.up_gs   = w_up.gs;
            ud.up_wpr  = w_up.wpr;
            ud.rows    = M;
            ud.dim     = H;
            ud.hc      = hc_count;
            ud.rank    = hc.lowrank;

            uint32_t nl = 0u;
            launch_q4_hc_mega_collapse(dd, ud, &nl, e->stream);
            e->cur_launches += nl;
            qwen4_rt_detail::q4_invalidate_fp8_x(e);
            if (do_inj) {
                if (M == 1u) std::swap(d_h_cur, d_h_alt_ptr);
                pending_inj = false;
            }
            return;
        }

        /* Wave 26C Fused `[prev inject_add] + 4-stream RMSNorm + BF16 W_inject` fast-path for GGUF / EXL3!
         * Eliminates scalar 1-CTA N=4 `hc.inject` fallback (-250ms PF2048, -510ms PF4096) & 2 launches/block! */
        static const bool fused_inj_en = []() {
            const char* v = getenv("BE_Q4_FUSED_INJ");
            return !(v && v[0] == '0');
        }();
        Qwen4HcWeightKind ik{};
        const bool inj_fast_ok = !need_inj || (hc.d_inj_bf16 != nullptr) || qwen4_rt_detail::q4_hc_mat_ok(hc.inject, ik);
        if (fused_inj_en && hc.active && H == 2048u && hc_count == 4u && inj_fast_ok) {
            const bool do_inj = pending_inj && (d_prev_y != nullptr) && (d_prev_z != nullptr);
            float* h_dst = do_inj ? ((M == 1u) ? d_h_alt_ptr : d_h_cur) : nullptr;
            Qwen4HcDownBotDesc dd{};
            dd.h_in        = d_h_cur;
            dd.y           = do_inj ? d_prev_y : nullptr;
            dd.z           = do_inj ? d_prev_z : nullptr;
            dd.w_norm      = hc.d_norm;
            dd.h_out       = h_dst;
            dd.hn_out      = d_bank0;
            dd.next_inj    = need_inj ? d_inj_out : nullptr;
            if (need_inj) {
                if (hc.d_inj_bf16 != nullptr) {
                    dd.inj_w    = hc.d_inj_bf16;
                    dd.inj_kind = static_cast<uint32_t>(QWEN4_HC_BF16);
                } else {
                    dd.inj_w    = hc.inject.d_w;
                    dd.inj_s    = reinterpret_cast<const __nv_bfloat16*>(hc.inject.d_s);
                    dd.inj_b    = reinterpret_cast<const __nv_bfloat16*>(hc.inject.d_b);
                    dd.inj_kind = static_cast<uint32_t>(ik);
                    dd.inj_bits = hc.inject.bits;
                    dd.inj_gs   = hc.inject.gs;
                    dd.inj_wpr  = hc.inject.wpr;
                }
            }
            dd.rows        = M;
            dd.dim         = H;
            dd.hc          = hc_count;
            dd.k           = hc_flat;
            dd.n_inj       = need_inj ? hc_count : 0u;
            dd.inject      = do_inj ? 1u : 0u;
            dd.unit_offset = hc.unit_offset ? 1u : 0u;
            dd.eps         = eps;

            launch_q4_hc_inj_norm_winj_only(dd, e->stream, frontier_pdl_enabled());
            e->cur_launches++;
            if (do_inj) {
                if (M == 1u) std::swap(d_h_cur, d_h_alt_ptr);
                pending_inj = false;
            }
            qwen4_rt_detail::q4_invalidate_fp8_x(e);

            run_linear_safe(e, hc.down, d_bank0, d_hc_a, M, false);
            launch_q4_mhc_scale_silu(d_hc_a, M, hc.lowrank, hc_count, e->stream);
            e->cur_launches++;
            qwen4_rt_detail::q4_invalidate_fp8_x(e);

            run_linear_safe(e, hc.up, d_hc_a, d_bank1, M, false);
            launch_q4_mhc_sigmoid_mix(d_bank1, d_bank0, d_x_out, M, H, hc_count, e->stream);
            e->cur_launches++;
            qwen4_rt_detail::q4_invalidate_fp8_x(e);
            return;
        }

        /* Generic fallback */
        if (pending_inj && d_prev_y != nullptr && d_prev_z != nullptr) {
            launch_q4_mhc_inject_add(d_h_cur, d_prev_z, d_prev_y, M, H, hc_count, e->stream);
            e->cur_launches++;
            pending_inj = false;
        }
        run_hc_collapse(e, hc, d_h_cur, d_x_out, d_inj_out, M);
    }

    /* Hoist SSD PLE hash + batched io_uring O_DIRECT gather + async H2D upload into d_ple_emb
     * ahead of CUDA Graph replay (d_ple_emb is exclusive to PLE and independent of Layer 0). */
    bool prepare_ple_ssd_emb(be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M) {
        using namespace bloodengine::spark::qwen4;
        if (!ple.active || ple.vram_mode || M == 0u) return true;
        ple.sync_hist_from_gpu(e->stream);
        std::vector<int32_t> tmp_ids;
        const int32_t* ids = h_ids;
        if (ids == nullptr) {
            tmp_ids.resize(M);
            cudaStreamSynchronize(e->stream);
            cudaMemcpy(tmp_ids.data(), d_ids, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost);
            ids = tmp_ids.data();
        }
        const uint32_t n_shards = static_cast<uint32_t>(ple.shard_rows.size());
        const size_t n_slots = static_cast<size_t>(M) * ple.num_heads;
        if (ple.h_sidx.size() < n_slots) ple.h_sidx.resize(n_slots);
        if (ple.h_lrow.size() < n_slots) ple.h_lrow.resize(n_slots);

        const uint8_t* row_image_mask = ple.build_row_image_mask(ids, M);
        q4_ple_compute_rows(
            ids, M, &ple.hist,
            ple.mults.data(), ple.sizes.data(),
            ple.offsets.empty() ? nullptr : ple.offsets.data(),
            ple.num_heads, ple.heads_per_ngram, ple.eos_id, ple.is_unsigned,
            nullptr, ple.shard_rows.data(), n_shards,
            ple.h_sidx.data(), ple.h_lrow.data(), row_image_mask);

        const size_t emb_elems = static_cast<size_t>(M) * ple.ple_dim;
        if (ple.h_emb.size() < emb_elems) ple.h_emb.resize(emb_elems);
        const bool ok = qwen4_rt_detail::q4_ple_uring_gather_rows(
            ple.raw_uring, ple.fd_sizes, ple.dio_slab, ple.dio_slab_cap,
            ple.h_sidx.data(), ple.h_lrow.data(),
            ple.file_shards.data(), ple.extra_gguf_dtypes, n_shards,
            ple.h_emb.data(), M,
            ple.num_heads, ple.head_dim, ple.ple_dim,
            &ple.lru_cache, &ple.keepalive, &ple.ssd_stats, &ple.dio_align);
        if (!ok) {
            fprintf(stderr, "[qwen4] PLE io_uring O_DIRECT gather failed\n");
            return false;
        }
        cudaMemcpyAsync(d_ple_emb, ple.h_emb.data(), emb_elems * sizeof(float), cudaMemcpyHostToDevice, e->stream);
        return true;
    }

    /* Layer-1 PLE gather + projections + dilated causal conv1d + residual add onto d_h_cur */
    bool run_ple(be_engine* e, const int32_t* d_ids, const int32_t* h_ids,
                 float* d_h_cur, uint32_t M, const int32_t* d_start_pos = nullptr,
                 bool ple_emb_preloaded = false, float* ple_conv_row0 = nullptr) {
        using namespace bloodengine::spark::qwen4;
        if (!ple.active || M == 0u) return true;
        e->prof_mark(be_engine::PB_ENGRAM_PLE);

        const uint32_t n_shards = static_cast<uint32_t>(ple.shard_rows.size());
        if (ple_emb_preloaded) {
            /* d_ple_emb already uploaded before graph launch: 100% pure-GPU from here! */
        } else if (d_start_pos != nullptr && M >= 1u && M <= 16u && ple.vram_mode &&
                   ple.d_vram_shards != nullptr && ple.d_ple_hist != nullptr) {
            /* 100% Pure-GPU CUDA-Graph-Safe M=1..16 PLE Hash + VRAM Gather! */
            launch_q4_ple_hash_step_m(
                d_ids, ple.d_ple_hist, ple.d_ple_mults, ple.d_ple_sizes,
                ple.d_ple_offsets, ple.d_ple_shard_rows,
                d_ple_sidx, d_ple_lrow,
                M, ple.num_heads, ple.heads_per_ngram, n_shards,
                ple.eos_id, ple.is_unsigned, e->stream,
                ple.image_token_id, ple.video_token_id);
            launch_q4_ple_gather_affine_vram(
                d_ple_sidx, d_ple_lrow, ple.d_vram_shards, d_ple_emb,
                M, ple.num_heads, ple.head_dim, ple.ple_dim, n_shards, e->stream);
            e->cur_launches += 2u;
            ple.hist_gpu_dirty = true;
            ple.graph_may_mutate_hist = true;
        } else {
            ple.sync_hist_from_gpu(e->stream);
            std::vector<int32_t> tmp_ids;
            const int32_t* ids = h_ids;
            if (ids == nullptr) {
                tmp_ids.resize(M);
                cudaStreamSynchronize(e->stream);
                cudaMemcpy(tmp_ids.data(), d_ids, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost);
                ids = tmp_ids.data();
            }

            const size_t n_slots = static_cast<size_t>(M) * ple.num_heads;
            if (ple.h_sidx.size() < n_slots) ple.h_sidx.resize(n_slots);
            if (ple.h_lrow.size() < n_slots) ple.h_lrow.resize(n_slots);

            const uint8_t* row_image_mask = ple.build_row_image_mask(ids, M);
            q4_ple_compute_rows(
                ids, M, &ple.hist,
                ple.mults.data(), ple.sizes.data(),
                ple.offsets.empty() ? nullptr : ple.offsets.data(),
                ple.num_heads, ple.heads_per_ngram, ple.eos_id, ple.is_unsigned,
                nullptr, ple.shard_rows.data(), n_shards,
                ple.h_sidx.data(), ple.h_lrow.data(), row_image_mask);
            if (ple.vram_mode && ple.d_ple_hist != nullptr) {
                ple.sync_hist_to_gpu(e->stream);
            }

            if (ple.vram_mode && ple.d_vram_shards != nullptr) {
                cudaMemcpyAsync(d_ple_sidx, ple.h_sidx.data(), n_slots * sizeof(uint32_t), cudaMemcpyHostToDevice, e->stream);
                cudaMemcpyAsync(d_ple_lrow, ple.h_lrow.data(), n_slots * sizeof(uint32_t), cudaMemcpyHostToDevice, e->stream);
                launch_q4_ple_gather_affine_vram(
                    d_ple_sidx, d_ple_lrow, ple.d_vram_shards, d_ple_emb,
                    M, ple.num_heads, ple.head_dim, ple.ple_dim, n_shards, e->stream);
                e->cur_launches++;
            } else {
                const size_t emb_elems = static_cast<size_t>(M) * ple.ple_dim;
                if (ple.h_emb.size() < emb_elems) ple.h_emb.resize(emb_elems);
                /* Batched io_uring O_DIRECT + Hot-Row RAM LRU + Prefill Unique-Row Dedup across ALL 6 formats! */
                const bool ok = qwen4_rt_detail::q4_ple_uring_gather_rows(
                    ple.raw_uring, ple.fd_sizes, ple.dio_slab, ple.dio_slab_cap,
                    ple.h_sidx.data(), ple.h_lrow.data(),
                    ple.file_shards.data(), ple.extra_gguf_dtypes, n_shards,
                    ple.h_emb.data(), M,
                    ple.num_heads, ple.head_dim, ple.ple_dim,
                    &ple.lru_cache, &ple.keepalive, &ple.ssd_stats, &ple.dio_align);
                if (!ok) {
                    fprintf(stderr, "[qwen4] PLE io_uring O_DIRECT gather failed\n");
                    return false;
                }
                cudaMemcpyAsync(d_ple_emb, ple.h_emb.data(), emb_elems * sizeof(float), cudaMemcpyHostToDevice, e->stream);
            }
        }

        qwen4_rt_detail::q4_invalidate_fp8_x(e);
        if (M <= 16u && e->d_xq8 && ple.ple_dim <= e->xq8_max_k &&
            dp4a_affine_ok(ple.key_proj) && dp4a_affine_ok(ple.value_proj) &&
            !ple.key_proj.d_bias && !ple.value_proj.d_bias &&
            (ple.key_proj.bits == 4u || ple.key_proj.bits == 6u || ple.key_proj.bits == 8u) &&
            (ple.value_proj.bits == 4u || ple.value_proj.bits == 6u || ple.value_proj.bits == 8u) &&
            (ple.key_proj.gs == 64u || ple.key_proj.gs == 128u) && ple.key_proj.gs == ple.value_proj.gs) {
            bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                d_ple_emb, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, ple.ple_dim, 1e-6f, 0u, 0u, 0u, e->stream, true);
            bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                reinterpret_cast<const uint32_t*>(ple.key_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(ple.key_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(ple.key_proj.d_b),   d_bank0, ple.key_proj.N,   ple.key_proj.bits,   ple.key_proj.wpr,
                reinterpret_cast<const uint32_t*>(ple.value_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(ple.value_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(ple.value_proj.d_b), d_x_blk, ple.value_proj.N, ple.value_proj.bits, ple.value_proj.wpr,
                nullptr, nullptr, nullptr, nullptr, 0u, 0u, 0u,
                nullptr, nullptr, nullptr, nullptr, 0u, 0u, 0u,
                e->d_xq8, e->d_xsc, e->d_xsum, M, ple.ple_dim, ple.key_proj.gs, e->stream, true);
            e->cur_launches += 2u;
        } else {
            run_linear_safe(e, ple.key_proj,   d_ple_emb, d_bank0, M, false);
            run_linear_safe(e, ple.value_proj, d_ple_emb, d_x_blk, M, false);
        }

        if (M <= 16u) {
            float* ple_all = (ple_capture_all_rows && ple.conv_k > 1u && d_ple_conv_rows != nullptr)
                ? d_ple_conv_rows : nullptr;
            launch_q4_ple_apply(
                d_bank0, d_x_blk, d_h_cur,
                ple.d_norm_key, ple.d_norm_query, ple.d_norm_conv,
                ple.d_conv_w, ple.d_conv_st,
                M, H, hc_count, ple.conv_k, ple.ngram_size, eps,
                trunk_plus1 ? 1u : 0u, e->stream, ple_conv_row0,
                ple_all, ple_all ? M : 0u);
            e->cur_launches++;
        } else {
            launch_q4_ple_apply_batched(
                d_bank0, d_x_blk, d_h_cur,
                ple.d_norm_key, ple.d_norm_query, ple.d_norm_conv,
                ple.d_conv_w, ple.d_conv_st,
                d_bank1, d_bank2,
                M, H, hc_count, ple.conv_k, ple.ngram_size, eps,
                trunk_plus1 ? 1u : 0u, e->stream);
            e->cur_launches += 3u;
        }
        return true;
    }

    /* Execute ONE Qwen4 layer (GDN or QSA + MoE + Shared Expert) on ping-pong d_h_cur / d_h_alt_ptr */
    /* Sharded GDN (TP=2/3/4) QKV + Z input projections -> d_bank0[M, gdn_conv_dim], d_bank2[M, gdn_v_dim] */
    void run_gdn_sharded_qkvz(be_engine* e, const Layer& L, const float* d_x_in, uint32_t M) {
        using namespace bloodengine::spark::qwen4;
        const uint32_t qk_dim = gdn_hk * gdn_dk;
        const bool tiled_v2   = (L.gdn_v_sub2.kind != MAT_NONE);
        const uint32_t v0_dim = tiled_v2 ? (gdn_v_dim >> 1u) : gdn_v_dim;
        const uint32_t v1_dim = tiled_v2 ? (gdn_v_dim - v0_dim) : 0u;

        const bool fuse_exl3_4 = !tiled_v2 && (M <= 16u) && (d_exl3_xh4 != nullptr) &&
            L.gdn_q_sub.kind == MAT_EXL3 && L.gdn_k_sub.kind == MAT_EXL3 &&
            L.gdn_v_sub.kind == MAT_EXL3 && L.gdn_z.kind     == MAT_EXL3 &&
            L.gdn_q_sub.bits == L.gdn_k_sub.bits && L.gdn_q_sub.bits == L.gdn_v_sub.bits && L.gdn_q_sub.bits == L.gdn_z.bits &&
            L.gdn_q_sub.exl3_variant == L.gdn_k_sub.exl3_variant &&
            L.gdn_q_sub.exl3_variant == L.gdn_v_sub.exl3_variant &&
            L.gdn_q_sub.exl3_variant == L.gdn_z.exl3_variant &&
            (H & 127u) == 0u &&
            (L.gdn_q_sub.exl3_n_pad & 127u) == 0u && (L.gdn_k_sub.exl3_n_pad & 127u) == 0u &&
            (L.gdn_v_sub.exl3_n_pad & 127u) == 0u && (L.gdn_z.exl3_n_pad     & 127u) == 0u &&
            L.gdn_q_sub.N <= L.gdn_q_sub.exl3_n_pad && L.gdn_k_sub.N <= L.gdn_k_sub.exl3_n_pad &&
            L.gdn_v_sub.N <= L.gdn_v_sub.exl3_n_pad && L.gdn_z.N     <= L.gdn_z.exl3_n_pad &&
            L.gdn_q_sub.bits >= 2u && L.gdn_q_sub.bits <= 16u && L.gdn_q_sub.exl3_variant <= 2u;

        float* q_dst  = (M == 1u) ? d_bank0                  : d_bank1;
        float* k_dst  = (M == 1u) ? (d_bank0 + qk_dim)       : (d_bank1 + static_cast<size_t>(M) * qk_dim);
        float* v0_dst = (M == 1u) ? (d_bank0 + 2u * qk_dim)  : (d_bank1 + 2ULL * static_cast<size_t>(M) * qk_dim);
        float* v1_dst = (M == 1u) ? (d_bank0 + 2u * qk_dim + v0_dim)
                                  : (v0_dst + static_cast<size_t>(M) * v0_dim);

        if (fuse_exl3_4) {
            const size_t xh_st = static_cast<size_t>(M) * H;
            Q4Exl3MultiFwhtInDesc fd{};
            fd.d_x = d_x_in; fd.n_mats = 4u; fd.M = M; fd.K = H;
            fd.d_su[0] = L.gdn_q_sub.d_exl3_su; fd.d_xh[0] = d_exl3_xh4;
            fd.d_su[1] = L.gdn_k_sub.d_exl3_su; fd.d_xh[1] = d_exl3_xh4 + xh_st;
            fd.d_su[2] = L.gdn_v_sub.d_exl3_su; fd.d_xh[2] = d_exl3_xh4 + 2ULL * xh_st;
            fd.d_su[3] = L.gdn_z.d_exl3_su;     fd.d_xh[3] = d_exl3_xh4 + 3ULL * xh_st;
            launch_q4_exl3_fwht128_multi_pdl(fd, e->stream, frontier_pdl_enabled());
            Q4Exl3MultiMatDesc md{};
            md.n_mats = 4u; md.M = M; md.K = H; md.bits2 = L.gdn_q_sub.bits;
            md.trellis[0] = reinterpret_cast<const uint16_t*>(L.gdn_q_sub.d_w);
            md.d_xh[0] = fd.d_xh[0]; md.d_sv[0] = L.gdn_q_sub.d_exl3_sv; md.d_bias[0] = L.gdn_q_sub.d_bias;
            md.d_y[0] = q_dst; md.n_pad[0] = L.gdn_q_sub.exl3_n_pad; md.n_out[0] = L.gdn_q_sub.N;
            md.trellis[1] = reinterpret_cast<const uint16_t*>(L.gdn_k_sub.d_w);
            md.d_xh[1] = fd.d_xh[1]; md.d_sv[1] = L.gdn_k_sub.d_exl3_sv; md.d_bias[1] = L.gdn_k_sub.d_bias;
            md.d_y[1] = k_dst; md.n_pad[1] = L.gdn_k_sub.exl3_n_pad; md.n_out[1] = L.gdn_k_sub.N;
            md.trellis[2] = reinterpret_cast<const uint16_t*>(L.gdn_v_sub.d_w);
            md.d_xh[2] = fd.d_xh[2]; md.d_sv[2] = L.gdn_v_sub.d_exl3_sv; md.d_bias[2] = L.gdn_v_sub.d_bias;
            md.d_y[2] = v0_dst; md.n_pad[2] = L.gdn_v_sub.exl3_n_pad; md.n_out[2] = L.gdn_v_sub.N;
            md.trellis[3] = reinterpret_cast<const uint16_t*>(L.gdn_z.d_w);
            md.d_xh[3] = fd.d_xh[3]; md.d_sv[3] = L.gdn_z.d_exl3_sv; md.d_bias[3] = L.gdn_z.d_bias;
            md.d_y[3] = d_bank2; md.n_pad[3] = L.gdn_z.exl3_n_pad; md.n_out[3] = L.gdn_z.N;
            md.sb_off[0] = 0u;
            md.sb_off[1] = L.gdn_q_sub.exl3_n_pad >> 7u;
            md.sb_off[2] = md.sb_off[1] + (L.gdn_k_sub.exl3_n_pad >> 7u);
            md.sb_off[3] = md.sb_off[2] + (L.gdn_v_sub.exl3_n_pad >> 7u);
            md.sb_off[4] = md.sb_off[3] + (L.gdn_z.exl3_n_pad >> 7u);
            launch_q4_exl3_multi_sb_gemv_fwht_pdl(md, L.gdn_q_sub.exl3_variant, e->stream, frontier_pdl_enabled());
            e->cur_launches += 2u;
        } else {
            run_linear_safe(e, L.gdn_q_sub, d_x_in, q_dst,  M, true);
            run_linear_safe(e, L.gdn_k_sub, d_x_in, k_dst,  M, true);
            run_linear_safe(e, L.gdn_v_sub, d_x_in, v0_dst, M, true);
            if (tiled_v2) {
                run_linear_safe(e, L.gdn_v_sub2, d_x_in, v1_dst, M, true);
            }
            if (L.gdn_z_sub2.kind != MAT_NONE) {
                if (M == 1u) {
                    run_linear_safe(e, L.gdn_z,      d_x_in, d_bank2,          1u, true);
                    run_linear_safe(e, L.gdn_z_sub2, d_x_in, d_bank2 + v0_dim, 1u, true);
                } else {
                    run_linear_safe(e, L.gdn_z,      d_x_in, d_bank3,                             M, true);
                    run_linear_safe(e, L.gdn_z_sub2, d_x_in, d_bank3 + static_cast<size_t>(M) * v0_dim, M, true);
                    const size_t ztot = static_cast<size_t>(M) * gdn_v_dim;
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(static_cast<unsigned>((ztot + 255ULL) >> 8u)), dim3(256u), 0u,
                        frontier_pdl_enabled(),
                        qwen4_rt_detail::k_q4_pack_2way_pdl,
                        d_bank3, d_bank3 + static_cast<size_t>(M) * v0_dim, d_bank2, M, v0_dim);
                    e->cur_launches++;
                }
            } else {
                run_linear_safe(e, L.gdn_z, d_x_in, d_bank2, M, true);
            }
        }
        if (M > 1u) {
            const size_t qkv_tot = static_cast<size_t>(M) * gdn_conv_dim;
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(static_cast<unsigned>((qkv_tot + 255ULL) >> 8u)), dim3(256u), 0u,
                frontier_pdl_enabled(),
                qwen4_rt_detail::k_q4_pack_gdn_qkv_pdl,
                q_dst, k_dst, v0_dst, tiled_v2 ? v1_dst : nullptr, d_bank0,
                M, qk_dim, v0_dim, v1_dim);
            e->cur_launches++;
        }
    }

    /* GDN Output projection + optional TP=2/3/4 AllReduce (0-overhead bypass on TP=1!) */
    bool run_gdn_out_proj(be_engine* e, const Layer& L, uint32_t M, const char* ar_tag) {
        if (L.gdn_out_v1.kind == MAT_NONE) {
            run_linear_safe(e, L.gdn_out, d_bank3, d_o_buf, M, true);
        } else {
            const uint32_t half_v = gdn_v_dim >> 1u;
            if (M == 1u) {
                run_linear_safe(e, L.gdn_out,    d_bank3,          d_o_buf, 1u, true);
                run_linear_safe(e, L.gdn_out_v1, d_bank3 + half_v, d_bank1, 1u, false);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3((H + 255u) >> 8u), dim3(256u), 0u, frontier_pdl_enabled(),
                    qwen4_rt_detail::k_q4_add_inplace_f32_pdl, d_o_buf, d_bank1, static_cast<size_t>(H));
                e->cur_launches++;
            } else {
                const size_t htot = static_cast<size_t>(M) * half_v;
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(static_cast<unsigned>((htot + 255ULL) >> 8u)), dim3(256u), 0u,
                    frontier_pdl_enabled(),
                    qwen4_rt_detail::k_q4_unpack_2way_pdl, d_bank3, d_bank0, d_bank1, M, half_v);
                e->cur_launches++;
                qwen4_rt_detail::q4_invalidate_fp8_x(e);
                run_linear_safe(e, L.gdn_out,    d_bank0, d_o_buf, M, true);
                run_linear_safe(e, L.gdn_out_v1, d_bank1, d_bank2, M, false);
                const size_t mh = static_cast<size_t>(M) * H;
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(static_cast<unsigned>((mh + 255ULL) >> 8u)), dim3(256u), 0u,
                    frontier_pdl_enabled(),
                    qwen4_rt_detail::k_q4_add_inplace_f32_pdl, d_o_buf, d_bank2, mh);
                e->cur_launches++;
            }
        }
        if (L.o_needs_allreduce && !frontier_allreduce_f32(e, d_o_buf, static_cast<size_t>(M) * H, ar_tag)) {
            return false;
        }
        return true;
    }

    bool run_layer(
        be_engine* e,
        Layer& L,
        float*& d_h_cur,
        float*& d_h_alt_ptr,
        float*& d_inj_cur,
        float*& d_inj_alt_ptr,
        bool& pending_inj,
        uint32_t M,
        uint32_t start_pos,
        const int32_t* d_start_pos,
        bool is_mtp_layer,
        int force_sparse = -1,
        float* gdn_conv_row0 = nullptr,
        float* gdn_ssm_row0 = nullptr,
        float* gdn_pre_conv = nullptr,
        float* gdn_pre_ssm = nullptr,
        float* gdn_cache_qkv = nullptr,
        float* gdn_cache_a = nullptr,
        float* gdn_cache_b = nullptr,
        bool h_is_bf16 = false,
        float* df2_taps_ptr = nullptr,
        int32_t df2_attn_tap_idx = -1)
    {
        using namespace bloodengine::spark::qwen4;
        const bool norm_p1 = is_mtp_layer ? mtp.layer_plus1 : trunk_plus1;

        /* 1. Attention / GDN mHC collapse (fusing prior block's pending inject_add!) */
        e->prof_mark(be_engine::PB_NORM_HC);
        run_hc_collapse_ex(e, L.hc_attn, d_h_cur, d_h_alt_ptr, d_o_buf, d_inj_cur, pending_inj,
                           d_x_blk, d_inj_alt_ptr, M, h_is_bf16);
        std::swap(d_inj_cur, d_inj_alt_ptr);

        /* DFlash2 `hc_mix` (`aux_hidden_state = "hc_mix"`): capture mixed single-stream `block_input`
         * (exact output of `attn_hc.mix()`) right before attention/GDN! */
        if (df2_taps_ptr != nullptr && df2_attn_tap_idx >= 0) {
            const size_t tot = static_cast<size_t>(M) * H;
            const uint32_t col_lo = e->df2.tp_rank * e->df2.fc_k_loc;
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0u,
                frontier_pdl_enabled(),
                bloodengine::spark::dflash2::k_df2_capture_tap_f32,
                d_x_blk, df2_taps_ptr, M, H, static_cast<uint32_t>(df2_attn_tap_idx), col_lo, e->df2.fc_k_loc);
            e->cur_launches++;
        }

        if (!L.is_qsa) {
            /* 2A. GDN (30L; TP=1 exact zero-overhead, TP=2/3/4 head-sharded + AllReduce!) */
            e->prof_mark(be_engine::PB_SSM_GDN);
            if (L.gdn_qkv_split) {
                run_gdn_sharded_qkvz(e, L, d_x_blk, M);
            } else {
            const bool fuse_gdn_qkvz = (M <= 16u) && e->d_xq8 && (H <= e->xq8_max_k) &&
                dp4a_affine_ok(L.gdn_qkv) && dp4a_affine_ok(L.gdn_z) &&
                !L.gdn_qkv.d_bias && !L.gdn_z.d_bias &&
                (L.gdn_qkv.bits == 4u || L.gdn_qkv.bits == 6u || L.gdn_qkv.bits == 8u) &&
                (L.gdn_z.bits   == 4u || L.gdn_z.bits   == 6u || L.gdn_z.bits   == 8u) &&
                (L.gdn_qkv.gs == 64u || L.gdn_qkv.gs == 128u) && L.gdn_qkv.gs == L.gdn_z.gs;
            const bool fuse_exl3_gdn_qkvz = !fuse_gdn_qkvz && (M <= 16u) && (d_exl3_xh4 != nullptr) &&
                L.gdn_qkv.kind == MAT_EXL3 && L.gdn_z.kind == MAT_EXL3 &&
                L.gdn_qkv.bits == L.gdn_z.bits && L.gdn_qkv.exl3_variant == L.gdn_z.exl3_variant &&
                (H & 127u) == 0u && (L.gdn_qkv.exl3_n_pad & 127u) == 0u && (L.gdn_z.exl3_n_pad & 127u) == 0u &&
                L.gdn_qkv.N <= L.gdn_qkv.exl3_n_pad && L.gdn_z.N <= L.gdn_z.exl3_n_pad &&
                L.gdn_qkv.bits >= 2u && L.gdn_qkv.bits <= 16u && L.gdn_qkv.exl3_variant <= 2u;
            if (fuse_gdn_qkvz) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    d_x_blk, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                    reinterpret_cast<const uint32_t*>(L.gdn_qkv.d_w), reinterpret_cast<const __nv_bfloat16*>(L.gdn_qkv.d_s), reinterpret_cast<const __nv_bfloat16*>(L.gdn_qkv.d_b), d_bank0, L.gdn_qkv.N, L.gdn_qkv.bits, L.gdn_qkv.wpr,
                    reinterpret_cast<const uint32_t*>(L.gdn_z.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.gdn_z.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.gdn_z.d_b),   d_bank2, L.gdn_z.N,   L.gdn_z.bits,   L.gdn_z.wpr,
                    nullptr, nullptr, nullptr, nullptr, 0u, 0u, 0u,
                    nullptr, nullptr, nullptr, nullptr, 0u, 0u, 0u,
                    e->d_xq8, e->d_xsc, e->d_xsum, M, H, L.gdn_qkv.gs, e->stream, true);
                e->cur_launches += 2u;
            } else if (fuse_exl3_gdn_qkvz) {
                const size_t xh_st = static_cast<size_t>(M) * H;
                Q4Exl3MultiFwhtInDesc fd{};
                fd.d_x = d_x_blk; fd.n_mats = 2u; fd.M = M; fd.K = H;
                fd.d_su[0] = L.gdn_qkv.d_exl3_su; fd.d_xh[0] = d_exl3_xh4;
                fd.d_su[1] = L.gdn_z.d_exl3_su;   fd.d_xh[1] = d_exl3_xh4 + xh_st;
                launch_q4_exl3_fwht128_multi_pdl(fd, e->stream, frontier_pdl_enabled());
                Q4Exl3MultiMatDesc md{};
                md.n_mats = 2u; md.M = M; md.K = H; md.bits2 = L.gdn_qkv.bits;
                md.trellis[0] = reinterpret_cast<const uint16_t*>(L.gdn_qkv.d_w);
                md.d_xh[0] = fd.d_xh[0]; md.d_sv[0] = L.gdn_qkv.d_exl3_sv; md.d_bias[0] = L.gdn_qkv.d_bias;
                md.d_y[0] = d_bank0; md.n_pad[0] = L.gdn_qkv.exl3_n_pad; md.n_out[0] = L.gdn_qkv.N;
                md.trellis[1] = reinterpret_cast<const uint16_t*>(L.gdn_z.d_w);
                md.d_xh[1] = fd.d_xh[1]; md.d_sv[1] = L.gdn_z.d_exl3_sv; md.d_bias[1] = L.gdn_z.d_bias;
                md.d_y[1] = d_bank2; md.n_pad[1] = L.gdn_z.exl3_n_pad; md.n_out[1] = L.gdn_z.N;
                md.sb_off[0] = 0u;
                md.sb_off[1] = L.gdn_qkv.exl3_n_pad >> 7u;
                md.sb_off[2] = md.sb_off[1] + (L.gdn_z.exl3_n_pad >> 7u);
                launch_q4_exl3_multi_sb_gemv_fwht_pdl(md, L.gdn_qkv.exl3_variant, e->stream, frontier_pdl_enabled());
                e->cur_launches += 2u;
            } else {
                run_linear_safe(e, L.gdn_qkv, d_x_blk, d_bank0, M, true);
                run_linear_safe(e, L.gdn_z,   d_x_blk, d_bank2, M, true);
            }
            }
            if (L.gdn_ba_fused) {
                run_linear_safe(e, L.gdn_ba, d_x_blk, d_gdn_ba_tmp, M, true);
                launch_q4_split_gguf_ba(d_gdn_ba_tmp, d_gdn_b, d_gdn_a, M, gdn_hv, e->stream);
                e->cur_launches++;
            } else if (M <= 16u && !L.gdn_a.d_bias && !L.gdn_b.d_bias &&
                       !L.gdn_a.d_signs && !L.gdn_b.d_signs &&
                       L.gdn_a.kind == L.gdn_b.kind &&
                       (L.gdn_a.kind == MAT_BF16 || L.gdn_a.kind == MAT_F16) &&
                       (H & 7u) == 0u) {
                launch_q4_gdn_ab_bf16_f16(
                    L.gdn_a.d_w, L.gdn_b.d_w, (L.gdn_a.kind == MAT_F16),
                    d_x_blk, d_gdn_a, d_gdn_b, M, gdn_hv, H, e->stream);
                e->cur_launches++;
            } else {
                run_linear_safe(e, L.gdn_a, d_x_blk, d_gdn_a, M, true);
                run_linear_safe(e, L.gdn_b, d_x_blk, d_gdn_b, M, true);
            }

            if (M >= 1u && M <= 16u && gdn_hv == 2u * gdn_hk && gdn_dk == 128u && gdn_dv == 128u &&
                gdn_conv_k >= 2u && gdn_conv_k <= 8u) {
                /* Cache verify projections for Single-Pre-Snapshot GDN Register Replay when requested! */
                if (gdn_cache_qkv != nullptr && gdn_cache_a != nullptr && gdn_cache_b != nullptr) {
                    cudaMemcpyAsync(gdn_cache_qkv, d_bank0, static_cast<size_t>(M) * gdn_conv_dim * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                    cudaMemcpyAsync(gdn_cache_a,   d_gdn_a, static_cast<size_t>(M) * gdn_hv       * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                    cudaMemcpyAsync(gdn_cache_b,   d_gdn_b, static_cast<size_t>(M) * gdn_hv       * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                }
                /* Fused M=1..16 Conv1D + SiLU + Register-Resident GDN State Update + Gated RMSNorm!
                 * Eliminates 30x conv1d launches + 30x cudaFuncSetAttribute + 64 KiB SMEM copy,
                 * amortizes 60 MiB GDN state DRAM traffic by M×, 100% CUDA-Graph safe & 0-ULP Law-7 exact! */
                launch_q4_gdn_conv_step_small_m(
                    d_bank0, L.d_gdn_conv_w, L.d_gdn_conv_st,
                    d_gdn_a, d_gdn_b, d_bank2,
                    L.d_gdn_a_log, L.d_gdn_dt_bias, L.d_gdn_norm_w,
                    L.d_gdn_ssm_st, d_bank3,
                    M, gdn_hk, gdn_hv, gdn_dk, gdn_dv, gdn_conv_k, eps,
                    /*z_sigmoid=*/1u, gdn_tiled_v, e->stream,
                    gdn_conv_row0, gdn_ssm_row0, gdn_pre_conv, gdn_pre_ssm);
                e->cur_launches++;
            } else {
                if (M >= 64u && gdn_conv_k >= 2u && gdn_conv_k <= 8u) {
                    bloodengine::spark::hybrids::launch_hybrid_depthwise_conv1d_silu_tiled(
                        d_bank0, L.d_gdn_conv_w, L.d_gdn_conv_st, d_bank1, M, gdn_conv_dim, gdn_conv_k, e->stream);
                    e->cur_launches += 2u;
                } else {
                    k_eng_depthwise_conv1d_silu<<<(gdn_conv_dim + 255u) / 256u, 256, 0, e->stream>>>(
                        d_bank0, L.d_gdn_conv_w, L.d_gdn_conv_st, d_bank1, M, gdn_conv_dim, gdn_conv_k);
                    e->cur_launches++;
                }

                const uint32_t need_chunks = (M + 15u) >> 4u;
                if (M > 8u && d_gdn_tc_recs != nullptr && need_chunks <= gdn_tc_chunks_cap &&
                    gdn_dk <= 128u && gdn_dv <= 128u) {
                    /* 2-Phase L2-Resident HiLo BF16 TC WY GDN Prefill (12.8x faster than scalar wy16!) */
                    launch_q4_gdn_tc(
                        d_bank1, d_gdn_a, d_gdn_b, d_bank2,
                        L.d_gdn_a_log, L.d_gdn_dt_bias, L.d_gdn_norm_w,
                        d_gdn_tc_recs, L.d_gdn_ssm_st, d_bank0, d_bank3,
                        M, gdn_hk, gdn_hv, gdn_dk, gdn_dv, eps,
                        /*z_sigmoid=*/1u, gdn_tiled_v, e->stream);
                    e->cur_launches += 3u;
                } else {
                    launch_q4_gdn(
                        d_bank1, d_gdn_a, d_gdn_b, d_bank2,
                        L.d_gdn_a_log, L.d_gdn_dt_bias, L.d_gdn_norm_w,
                        L.d_gdn_ssm_st, d_bank3,
                        M, gdn_hk, gdn_hv, gdn_dk, gdn_dv, eps,
                        /*z_sigmoid=*/1u, gdn_tiled_v, e->stream);
                    e->cur_launches++;
                }
            }
            qwen4_rt_detail::q4_invalidate_fp8_x(e);

            if (!run_gdn_out_proj(e, L, M, "q4_gdn_o")) return false;
        } else {
            /* 2B. QSA (10L + MTP 1L, ColParallel Q / KvHeads KV / RowParallel O -> AllReduce) */
            e->prof_mark(be_engine::PB_QKV);
            float* q_dst = L.fused_q_gate ? d_bank0 : d_bank1;
            const bool fuse_qkv = (M <= 16u) && e->d_xq8 && (H <= e->xq8_max_k) &&
                dp4a_affine_ok(L.q_proj) && dp4a_affine_ok(L.k_proj) && dp4a_affine_ok(L.v_proj) &&
                !L.q_proj.d_bias && !L.k_proj.d_bias && !L.v_proj.d_bias &&
                (L.q_proj.bits == 4u || L.q_proj.bits == 6u || L.q_proj.bits == 8u) &&
                (L.k_proj.bits == 4u || L.k_proj.bits == 6u || L.k_proj.bits == 8u) &&
                (L.v_proj.bits == 4u || L.v_proj.bits == 6u || L.v_proj.bits == 8u) &&
                (L.q_proj.gs == 64u || L.q_proj.gs == 128u) &&
                L.k_proj.gs == L.q_proj.gs && L.v_proj.gs == L.q_proj.gs;
            const bool fuse_exl3_qkv = !fuse_qkv && (M <= 16u) && (d_exl3_xh4 != nullptr) &&
                L.q_proj.kind == MAT_EXL3 && L.k_proj.kind == MAT_EXL3 && L.v_proj.kind == MAT_EXL3 &&
                L.q_proj.bits == L.k_proj.bits && L.q_proj.bits == L.v_proj.bits &&
                L.q_proj.exl3_variant == L.k_proj.exl3_variant && L.q_proj.exl3_variant == L.v_proj.exl3_variant &&
                (H & 127u) == 0u &&
                (L.q_proj.exl3_n_pad & 127u) == 0u && (L.k_proj.exl3_n_pad & 127u) == 0u && (L.v_proj.exl3_n_pad & 127u) == 0u &&
                L.q_proj.N <= L.q_proj.exl3_n_pad && L.k_proj.N <= L.k_proj.exl3_n_pad && L.v_proj.N <= L.v_proj.exl3_n_pad &&
                L.q_proj.bits >= 2u && L.q_proj.bits <= 16u && L.q_proj.exl3_variant <= 2u &&
                (((L.q_proj.exl3_n_pad + L.k_proj.exl3_n_pad + L.v_proj.exl3_n_pad) >> 7u) >= 48u);
            if (fuse_qkv) {
                const bool fuse_idx = L.has_indexer && L.idx_qk_fused &&
                    dp4a_affine_ok(L.idx_qk_proj) && !L.idx_qk_proj.d_bias &&
                    (L.idx_qk_proj.bits == 4u || L.idx_qk_proj.bits == 6u || L.idx_qk_proj.bits == 8u) &&
                    L.idx_qk_proj.gs == L.q_proj.gs;
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    d_x_blk, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                    reinterpret_cast<const uint32_t*>(L.q_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.q_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.q_proj.d_b), q_dst,   L.q_proj.N, L.q_proj.bits, L.q_proj.wpr,
                    reinterpret_cast<const uint32_t*>(L.k_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.k_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.k_proj.d_b), d_k_buf, L.k_proj.N, L.k_proj.bits, L.k_proj.wpr,
                    reinterpret_cast<const uint32_t*>(L.v_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.v_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.v_proj.d_b), d_v_buf, L.v_proj.N, L.v_proj.bits, L.v_proj.wpr,
                    fuse_idx ? reinterpret_cast<const uint32_t*>(L.idx_qk_proj.d_w) : nullptr,
                    fuse_idx ? reinterpret_cast<const __nv_bfloat16*>(L.idx_qk_proj.d_s) : nullptr,
                    fuse_idx ? reinterpret_cast<const __nv_bfloat16*>(L.idx_qk_proj.d_b) : nullptr,
                    fuse_idx ? d_idx_qk_buf : nullptr,
                    fuse_idx ? L.idx_qk_proj.N : 0u,
                    fuse_idx ? L.idx_qk_proj.bits : 0u,
                    fuse_idx ? L.idx_qk_proj.wpr : 0u,
                    e->d_xq8, e->d_xsc, e->d_xsum, M, H, L.q_proj.gs, e->stream, true);
                e->cur_launches += 2u;
                if (L.has_indexer && !fuse_idx) {
                    if (L.idx_qk_fused) {
                        run_linear_safe(e, L.idx_qk_proj, d_x_blk, d_idx_qk_buf, M, true);
                    } else {
                        run_linear_safe(e, L.idx_q_proj, d_x_blk, d_idx_qk_buf, M, true);
                        run_linear_safe(e, L.idx_k_proj, d_x_blk, d_idx_k_tmp,  M, true);
                    }
                }
            } else if (fuse_exl3_qkv) {
                const bool fuse_idx = L.has_indexer && L.idx_qk_fused &&
                    L.idx_qk_proj.kind == MAT_EXL3 &&
                    L.idx_qk_proj.bits == L.q_proj.bits &&
                    L.idx_qk_proj.exl3_variant == L.q_proj.exl3_variant &&
                    (L.idx_qk_proj.exl3_n_pad & 127u) == 0u && L.idx_qk_proj.N <= L.idx_qk_proj.exl3_n_pad;
                const size_t xh_st = static_cast<size_t>(M) * H;
                Q4Exl3MultiFwhtInDesc fd{};
                fd.d_x = d_x_blk; fd.n_mats = fuse_idx ? 4u : 3u; fd.M = M; fd.K = H;
                fd.d_su[0] = L.q_proj.d_exl3_su; fd.d_xh[0] = d_exl3_xh4;
                fd.d_su[1] = L.k_proj.d_exl3_su; fd.d_xh[1] = d_exl3_xh4 + xh_st;
                fd.d_su[2] = L.v_proj.d_exl3_su; fd.d_xh[2] = d_exl3_xh4 + 2u * xh_st;
                if (fuse_idx) {
                    fd.d_su[3] = L.idx_qk_proj.d_exl3_su; fd.d_xh[3] = d_exl3_xh4 + 3u * xh_st;
                }
                launch_q4_exl3_fwht128_multi_pdl(fd, e->stream, frontier_pdl_enabled());
                Q4Exl3MultiMatDesc md{};
                md.n_mats = fd.n_mats; md.M = M; md.K = H; md.bits2 = L.q_proj.bits;
                md.trellis[0] = reinterpret_cast<const uint16_t*>(L.q_proj.d_w);
                md.d_xh[0] = fd.d_xh[0]; md.d_sv[0] = L.q_proj.d_exl3_sv; md.d_bias[0] = L.q_proj.d_bias;
                md.d_y[0] = q_dst; md.n_pad[0] = L.q_proj.exl3_n_pad; md.n_out[0] = L.q_proj.N;
                md.trellis[1] = reinterpret_cast<const uint16_t*>(L.k_proj.d_w);
                md.d_xh[1] = fd.d_xh[1]; md.d_sv[1] = L.k_proj.d_exl3_sv; md.d_bias[1] = L.k_proj.d_bias;
                md.d_y[1] = d_k_buf; md.n_pad[1] = L.k_proj.exl3_n_pad; md.n_out[1] = L.k_proj.N;
                md.trellis[2] = reinterpret_cast<const uint16_t*>(L.v_proj.d_w);
                md.d_xh[2] = fd.d_xh[2]; md.d_sv[2] = L.v_proj.d_exl3_sv; md.d_bias[2] = L.v_proj.d_bias;
                md.d_y[2] = d_v_buf; md.n_pad[2] = L.v_proj.exl3_n_pad; md.n_out[2] = L.v_proj.N;
                md.sb_off[0] = 0u;
                md.sb_off[1] = L.q_proj.exl3_n_pad >> 7u;
                md.sb_off[2] = md.sb_off[1] + (L.k_proj.exl3_n_pad >> 7u);
                md.sb_off[3] = md.sb_off[2] + (L.v_proj.exl3_n_pad >> 7u);
                if (fuse_idx) {
                    md.trellis[3] = reinterpret_cast<const uint16_t*>(L.idx_qk_proj.d_w);
                    md.d_xh[3] = fd.d_xh[3]; md.d_sv[3] = L.idx_qk_proj.d_exl3_sv; md.d_bias[3] = L.idx_qk_proj.d_bias;
                    md.d_y[3] = d_idx_qk_buf; md.n_pad[3] = L.idx_qk_proj.exl3_n_pad; md.n_out[3] = L.idx_qk_proj.N;
                    md.sb_off[4] = md.sb_off[3] + (L.idx_qk_proj.exl3_n_pad >> 7u);
                }
                launch_q4_exl3_multi_sb_gemv_fwht_pdl(md, L.q_proj.exl3_variant, e->stream, frontier_pdl_enabled());
                e->cur_launches += 2u;
                if (L.has_indexer && !fuse_idx) {
                    if (L.idx_qk_fused) {
                        run_linear_safe(e, L.idx_qk_proj, d_x_blk, d_idx_qk_buf, M, true);
                    } else {
                        run_linear_safe(e, L.idx_q_proj, d_x_blk, d_idx_qk_buf, M, true);
                        run_linear_safe(e, L.idx_k_proj, d_x_blk, d_idx_k_tmp,  M, true);
                    }
                }
            } else {
                run_linear_safe(e, L.q_proj, d_x_blk, q_dst,   M, true);
                run_linear_safe(e, L.k_proj, d_x_blk, d_k_buf, M, true);
                run_linear_safe(e, L.v_proj, d_x_blk, d_v_buf, M, true);
                if (L.has_indexer) {
                    if (L.idx_qk_fused) {
                        run_linear_safe(e, L.idx_qk_proj, d_x_blk, d_idx_qk_buf, M, true);
                    } else {
                        run_linear_safe(e, L.idx_q_proj, d_x_blk, d_idx_qk_buf, M, true);
                        run_linear_safe(e, L.idx_k_proj, d_x_blk, d_idx_k_tmp,  M, true);
                    }
                }
            }

            e->prof_mark(be_engine::PB_ATTN_KV);
            if (L.fused_q_gate) {
                launch_q4_split_q_gate(d_bank0, d_bank1, d_bank2, M, Hq_loc, Hd, e->stream);
                e->cur_launches++;
            }
            if (L.d_q_norm) {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(Hq_loc, M), dim3(32u), 0u, frontier_pdl_enabled(),
                    k_eng_head_rmsnorm, d_bank1, L.d_q_norm, M, Hq_loc, Hd, eps, norm_p1 ? 1u : 0u);
                e->cur_launches++;
            }
            if (L.d_k_norm) {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(Hkv_loc, M), dim3(32u), 0u, frontier_pdl_enabled(),
                    k_eng_head_rmsnorm, d_k_buf, L.d_k_norm, M, Hkv_loc, Hd, eps, norm_p1 ? 1u : 0u);
                e->cur_launches++;
            }
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(Hq_loc, M), dim3(128u), 0u, frontier_pdl_enabled(),
                k_eng_rope_rows, d_bank1, static_cast<const float*>(nullptr), M, Hq_loc, Hd, rotary_dim, start_pos, d_start_pos, rope_theta, 1.0f, 1.0f, 0u);
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(Hkv_loc, M), dim3(128u), 0u, frontier_pdl_enabled(),
                k_eng_rope_rows, d_k_buf, static_cast<const float*>(nullptr), M, Hkv_loc, Hd, rotary_dim, start_pos, d_start_pos, rope_theta, 1.0f, 1.0f, 0u);
            e->cur_launches += 2u;

            /* Append K/V to per-layer KV cache */
            const uint32_t gph = Hd >> 5u;
            if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(Hkv_loc * gph, M), dim3(32u), 0u, frontier_pdl_enabled(),
                    k_eng_kv_append_fp8,
                    d_k_buf, d_v_buf,
                    reinterpret_cast<uint8_t*>(L.d_k_cache), L.d_k_scale,
                    reinterpret_cast<uint8_t*>(L.d_v_cache), L.d_v_scale,
                    M, start_pos, d_start_pos, Hkv_loc, Hd, max_seq, 0u);
            } else if (e->opts.kv_mode == BE_KV_BF16) {
                const uint32_t kv_stride = Hkv_loc * Hd;
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3((kv_stride + 255u) / 256u, M), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_kv_append_bf16,
                    d_k_buf, d_v_buf,
                    reinterpret_cast<__nv_bfloat16*>(L.d_k_cache),
                    reinterpret_cast<__nv_bfloat16*>(L.d_v_cache),
                    M, start_pos, d_start_pos, Hkv_loc, Hd, max_seq, 0u);
            } else {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(Hkv_loc * gph, M), dim3(32u), 0u, frontier_pdl_enabled(),
                    k_eng_kv_append_tq4,
                    d_k_buf, d_v_buf,
                    reinterpret_cast<uint32_t*>(L.d_k_cache), L.d_k_scale,
                    reinterpret_cast<uint32_t*>(L.d_v_cache), L.d_v_scale,
                    M, start_pos, d_start_pos, Hkv_loc, Hd, max_seq, 0u);
            }
            e->cur_launches++;

            const uint32_t kv_start_min = is_mtp_layer ? mtp.kv_valid_start : 0u;

            /* Always prep Indexer Q, store raw Indexer K, AND pool newly completed blocks immediately! */
            if (L.has_indexer) {
                launch_q4_indexer_prep_q_k(
                    L.idx_qk_fused ? d_idx_qk_buf : nullptr,
                    L.idx_qk_fused ? nullptr : d_idx_qk_buf,
                    L.idx_qk_fused ? nullptr : d_idx_k_tmp,
                    L.d_idx_q_norm, nullptr, d_idx_q,
                    L.d_idx_k_cache_f32, nullptr,
                    M, start_pos, d_start_pos, max_seq, 0u,
                    idx_hq, idx_hd, rotary_dim, rope_theta, eps,
                    norm_p1 ? 1u : 0u, e->stream);
                e->cur_launches++;

                if (d_start_pos == nullptr) {
                    const uint32_t cur_blk = start_pos / idx_block_size;
                    const uint32_t min_blk = kv_start_min / idx_block_size;
                    if (cur_blk < L.idx_pooled_done) L.idx_pooled_done = cur_blk;
                    if (L.idx_pooled_done < min_blk) L.idx_pooled_done = min_blk;
                    const uint32_t ncb_end = (start_pos + M) / idx_block_size;
                    if (ncb_end > L.idx_pooled_done) {
                        launch_q4_indexer_pool_blocks(
                            L.d_idx_k_cache_f32, nullptr, L.d_idx_k_norm, nullptr, L.d_idx_k_pool,
                            L.idx_pooled_done, ncb_end, max_seq, max_idx_blocks, 0u,
                            idx_block_size, idx_hd, rotary_dim, rope_theta, eps,
                            norm_p1 ? 1u : 0u, e->stream);
                        L.idx_pooled_done = ncb_end;
                        e->cur_launches++;
                    }
                } else {
                    launch_q4_indexer_pool_step_graph_m(
                        L.d_idx_k_cache_f32, nullptr, L.d_idx_k_norm, nullptr, L.d_idx_k_pool,
                        d_start_pos, M, max_seq, max_idx_blocks, 0u,
                        idx_block_size, idx_hd, rotary_dim, rope_theta, eps,
                        norm_p1 ? 1u : 0u, e->stream);
                    e->cur_launches++;
                }
            }

            const float* gate_ptr = L.fused_q_gate ? d_bank2 : nullptr;
            const uint32_t qsa_q0  = qsa_kv_replicated ? q_head_start : 0u;
            const uint32_t qsa_gqa = qsa_kv_replicated ? global_gqa   : 0u;
            const uint32_t eff_gqa = qsa_kv_replicated ? global_gqa   : ((Hkv_loc > 0u) ? (Hq_loc / Hkv_loc) : 0u);
            const bool kv_fp8_or_bf16 = (e->opts.kv_mode == BE_KV_FP8_DEFAULT || e->opts.kv_mode == BE_KV_BF16);
            const bool need_sparse_score = L.has_indexer && kv_fp8_or_bf16 && (kv_start_min == 0u) &&
                                           ((force_sparse >= 0) ? (force_sparse != 0)
                                                                : (d_start_pos != nullptr || (start_pos + M > 2051u)));
            if (need_sparse_score) {
                /* Multi-CTA Vectorized Indexer for M<=16 (4.5-5.6x faster!), 1-CTA/row for M>=17 */
                float* sc_buf = (M <= 16u) ? d_idx_scores : nullptr;
                uint32_t idx_nl = 0u;
                launch_q4_indexer_score_topk512_fast(
                    d_idx_q, L.d_idx_k_pool, sc_buf, d_top_blocks,
                    M, start_pos, d_start_pos, max_idx_blocks, 0u, idx_block_size, &idx_nl, e->stream);
                e->cur_launches += idx_nl;

                /* Off unless BE_QSA_TC_VERIFY=1. It rounds differently from the one-row step, so in chats of more than about
                 * 2,050 tokens a greedy answer changed with the number of guesses per step. */
                static const bool tc_verify = [] { const char* v = std::getenv("BE_QSA_TC_VERIFY"); return v && v[0] == '1'; }();
                if (tc_verify && M >= 4u && M <= 16u && !e->exact_prefill_parity && Hd == 256u &&
                    kv_fp8_or_bf16 && Hkv_loc > 0u && eff_gqa <= 16u && d_qsa_pm != nullptr) {
                    /* Wave 28D: QSA BQ=16 Fused Split-KV Sparse Tensor-Core Verify (64x KV reuse!) */
                    const bool is_bf16_kv = (e->opts.kv_mode == BE_KV_BF16);
                    const uint32_t n_splits = (Hq_loc >= 8u) ? 8u : 16u;
                    launch_q4_qsa_bq16_sparse_tc_verify_pdl(
                        d_bank1,
                        is_bf16_kv ? nullptr : reinterpret_cast<const uint8_t*>(L.d_k_cache),
                        is_bf16_kv ? nullptr : L.d_k_scale,
                        is_bf16_kv ? nullptr : reinterpret_cast<const uint8_t*>(L.d_v_cache),
                        is_bf16_kv ? nullptr : L.d_v_scale,
                        is_bf16_kv ? reinterpret_cast<const __nv_bfloat16*>(L.d_k_cache) : nullptr,
                        is_bf16_kv ? reinterpret_cast<const __nv_bfloat16*>(L.d_v_cache) : nullptr,
                        gate_ptr, d_top_blocks, d_qsa_pm, d_qsa_pl, d_qsa_po, d_bank3,
                        M, start_pos, d_start_pos, max_seq, 0u, n_splits,
                        Hq_loc, Hkv_loc, idx_block_size, idx_top_k, attn_scale,
                        e->stream, frontier_pdl_enabled(), qsa_q0, qsa_gqa, kv_start_min);
                    e->cur_launches += 2u;
                } else if (M <= 16u && d_qsa_pm != nullptr) {
                    const uint32_t n_splits = (Hq_loc >= 8u) ? 8u : 16u;
                    if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                        launch_q4_qsa_splitkv_sdpa_gate_fp8(
                            d_bank1, reinterpret_cast<const uint8_t*>(L.d_k_cache), L.d_k_scale,
                            reinterpret_cast<const uint8_t*>(L.d_v_cache), L.d_v_scale,
                            gate_ptr, d_top_blocks, d_qsa_pm, d_qsa_pl, d_qsa_po, d_bank3,
                            M, start_pos, d_start_pos, max_seq, n_splits, 0u,
                            Hq_loc, Hkv_loc, Hd, idx_block_size, idx_top_k, attn_scale, e->stream, qsa_q0, qsa_gqa, kv_start_min);
                    } else {
                        launch_q4_qsa_splitkv_sdpa_gate_bf16(
                            d_bank1, reinterpret_cast<const __nv_bfloat16*>(L.d_k_cache),
                            reinterpret_cast<const __nv_bfloat16*>(L.d_v_cache),
                            gate_ptr, d_top_blocks, d_qsa_pm, d_qsa_pl, d_qsa_po, d_bank3,
                            M, start_pos, d_start_pos, max_seq, n_splits, 0u,
                            Hq_loc, Hkv_loc, Hd, idx_block_size, idx_top_k, attn_scale, e->stream, qsa_q0, qsa_gqa, kv_start_min);
                    }
                    e->cur_launches += 2u;
                } else if (M >= 17u && !e->exact_prefill_parity && d_start_pos == nullptr &&
                           Hd == 256u && kv_fp8_or_bf16 && Hkv_loc > 0u && eff_gqa <= 16u) {
                    const bool is_bf16_kv = (e->opts.kv_mode == BE_KV_BF16);
                    launch_q4_qsa_sparse_tc_prefill_pdl(
                        d_bank1,
                        is_bf16_kv ? nullptr : reinterpret_cast<const uint8_t*>(L.d_k_cache),
                        is_bf16_kv ? nullptr : L.d_k_scale,
                        is_bf16_kv ? nullptr : reinterpret_cast<const uint8_t*>(L.d_v_cache),
                        is_bf16_kv ? nullptr : L.d_v_scale,
                        is_bf16_kv ? reinterpret_cast<const __nv_bfloat16*>(L.d_k_cache) : nullptr,
                        is_bf16_kv ? reinterpret_cast<const __nv_bfloat16*>(L.d_v_cache) : nullptr,
                        gate_ptr, d_top_blocks, d_bank3,
                        M, start_pos, max_seq, 0u, Hq_loc, Hkv_loc,
                        idx_block_size, idx_top_k, attn_scale, e->stream, frontier_pdl_enabled(), qsa_q0, qsa_gqa, kv_start_min);
                    e->cur_launches++;
                } else {
                    if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                        launch_q4_qsa_sparse_sdpa_gate_fp8(
                            d_bank1, reinterpret_cast<const uint8_t*>(L.d_k_cache), L.d_k_scale,
                            reinterpret_cast<const uint8_t*>(L.d_v_cache), L.d_v_scale,
                            gate_ptr, d_top_blocks, d_bank3, M, start_pos, d_start_pos,
                            max_seq, 0u, Hq_loc, Hkv_loc, Hd, idx_block_size, idx_top_k, attn_scale, e->stream, qsa_q0, qsa_gqa, kv_start_min);
                    } else {
                        launch_q4_qsa_sparse_sdpa_gate_bf16(
                            d_bank1, reinterpret_cast<const __nv_bfloat16*>(L.d_k_cache),
                            reinterpret_cast<const __nv_bfloat16*>(L.d_v_cache),
                            gate_ptr, d_top_blocks, d_bank3, M, start_pos, d_start_pos,
                            max_seq, 0u, Hq_loc, Hkv_loc, Hd, idx_block_size, idx_top_k, attn_scale, e->stream, qsa_q0, qsa_gqa, kv_start_min);
                    }
                    e->cur_launches++;
                }
            } else {
                bool ran_fast = false;
                if (M >= 17u && d_start_pos == nullptr && Hd == 256u && kv_fp8_or_bf16 && qsa_kv_replicated && eff_gqa <= 16u) {
                    const bool is_bf16_kv = (e->opts.kv_mode == BE_KV_BF16);
                    launch_q4_qsa_sparse_tc_prefill_pdl(
                        d_bank1,
                        is_bf16_kv ? nullptr : reinterpret_cast<const uint8_t*>(L.d_k_cache),
                        is_bf16_kv ? nullptr : L.d_k_scale,
                        is_bf16_kv ? nullptr : reinterpret_cast<const uint8_t*>(L.d_v_cache),
                        is_bf16_kv ? nullptr : L.d_v_scale,
                        is_bf16_kv ? reinterpret_cast<const __nv_bfloat16*>(L.d_k_cache) : nullptr,
                        is_bf16_kv ? reinterpret_cast<const __nv_bfloat16*>(L.d_v_cache) : nullptr,
                        gate_ptr, nullptr, d_bank3,
                        M, start_pos, max_seq, 0u, Hq_loc, Hkv_loc,
                        idx_block_size, idx_top_k, attn_scale, e->stream, frontier_pdl_enabled(), qsa_q0, qsa_gqa, kv_start_min);
                    e->cur_launches++;
                    ran_fast = true;
                }
#ifdef BE_HAS_CUBLASLT
                if (!ran_fast && !qsa_kv_replicated && kv_start_min == 0u && M >= 17u && d_start_pos == nullptr && Hd == 256u && kv_fp8_or_bf16) {
                    __nv_bfloat16* d_q_bf16 = e->fp8_pf.ensure_q_bf16(static_cast<size_t>(M) * Hq_loc * Hd);
                    if (d_q_bf16 != nullptr) {
                        const size_t tot_q = static_cast<size_t>(M) * Hq_loc * Hd;
                        k_eng_f32_to_bf16<<<static_cast<unsigned>((tot_q + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                            d_bank1, d_q_bf16, tot_q);
                        const uint32_t gqa = Hq_loc / Hkv_loc;
                        const uint32_t h_tiles = (gqa + 3u) >> 2u;
                        const dim3 tc_grid((M + 15u) >> 4u, Hkv_loc * h_tiles);
                        if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                            bloodengine::spark::prefill::k_spark_tc_flash_prefill<256, true><<<tc_grid, 128, 0, e->stream>>>(
                                d_q_bf16, L.d_k_cache, L.d_k_scale, L.d_v_cache, L.d_v_scale,
                                gate_ptr, d_bank3, M, Hq_loc, Hkv_loc, start_pos, max_seq, 0u, attn_scale, 0.0f, 0u);
                        } else {
                            bloodengine::spark::prefill::k_spark_tc_flash_prefill<256, false><<<tc_grid, 128, 0, e->stream>>>(
                                d_q_bf16, L.d_k_cache, nullptr, L.d_v_cache, nullptr,
                                gate_ptr, d_bank3, M, Hq_loc, Hkv_loc, start_pos, max_seq, 0u, attn_scale, 0.0f, 0u);
                        }
                        e->cur_launches += 2u;
                        ran_fast = true;
                    }
                }
#endif
                if (!ran_fast && M <= 16u && kv_fp8_or_bf16 && d_qsa_pm != nullptr) {
                    /* Always use constant-n_splits Split-KV + Fused Sigmoid Gate across M=1..16
                     * (both eager and CUDA Graph) for strict 0-ULP Law-7 AR == Verify == Graph parity! */
                    const uint32_t n_splits = (Hq_loc >= 8u) ? 8u : 16u;
                    if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                        launch_q4_qsa_splitkv_sdpa_gate_fp8(
                            d_bank1, reinterpret_cast<const uint8_t*>(L.d_k_cache), L.d_k_scale,
                            reinterpret_cast<const uint8_t*>(L.d_v_cache), L.d_v_scale,
                            gate_ptr, nullptr, d_qsa_pm, d_qsa_pl, d_qsa_po, d_bank3,
                            M, start_pos, d_start_pos, max_seq, n_splits, 0u,
                            Hq_loc, Hkv_loc, Hd, idx_block_size, idx_top_k, attn_scale, e->stream, qsa_q0, qsa_gqa, kv_start_min);
                    } else {
                        launch_q4_qsa_splitkv_sdpa_gate_bf16(
                            d_bank1, reinterpret_cast<const __nv_bfloat16*>(L.d_k_cache),
                            reinterpret_cast<const __nv_bfloat16*>(L.d_v_cache),
                            gate_ptr, nullptr, d_qsa_pm, d_qsa_pl, d_qsa_po, d_bank3,
                            M, start_pos, d_start_pos, max_seq, n_splits, 0u,
                            Hq_loc, Hkv_loc, Hd, idx_block_size, idx_top_k, attn_scale, e->stream, qsa_q0, qsa_gqa, kv_start_min);
                    }
                    e->cur_launches += 2u;
                    ran_fast = true;
                }
                if (!ran_fast) {
                    if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                        launch_q4_qsa_sparse_sdpa_gate_fp8(
                            d_bank1, reinterpret_cast<const uint8_t*>(L.d_k_cache), L.d_k_scale,
                            reinterpret_cast<const uint8_t*>(L.d_v_cache), L.d_v_scale,
                            gate_ptr, nullptr, d_bank3, M, start_pos, d_start_pos,
                            max_seq, 0u, Hq_loc, Hkv_loc, Hd, idx_block_size, idx_top_k, attn_scale, e->stream, qsa_q0, qsa_gqa, kv_start_min);
                        e->cur_launches++;
                    } else if (e->opts.kv_mode == BE_KV_BF16) {
                        launch_q4_qsa_sparse_sdpa_gate_bf16(
                            d_bank1, reinterpret_cast<const __nv_bfloat16*>(L.d_k_cache),
                            reinterpret_cast<const __nv_bfloat16*>(L.d_v_cache),
                            gate_ptr, nullptr, d_bank3, M, start_pos, d_start_pos,
                            max_seq, 0u, Hq_loc, Hkv_loc, Hd, idx_block_size, idx_top_k, attn_scale, e->stream, qsa_q0, qsa_gqa, kv_start_min);
                        e->cur_launches++;
                    } else {
                        launch_q4_qsa_sdpa_tq4_pdl(
                            d_bank1, reinterpret_cast<const uint32_t*>(L.d_k_cache), L.d_k_scale,
                            reinterpret_cast<const uint32_t*>(L.d_v_cache), L.d_v_scale,
                            gate_ptr, d_bank3, M, start_pos, d_start_pos, max_seq, 0u,
                            Hq_loc, Hkv_loc, Hd, attn_scale, e->stream, qsa_q0, qsa_gqa, frontier_pdl_enabled(), kv_start_min);
                        e->cur_launches++;
                    }
                }
            }

            e->prof_mark(be_engine::PB_QKV);
            qwen4_rt_detail::q4_invalidate_fp8_x(e);
            run_linear_safe(e, L.o_proj, d_bank3, d_o_buf, M, true);
            if (L.o_needs_allreduce && !frontier_allreduce_f32(e, d_o_buf, static_cast<size_t>(M) * H, "q4_qsa_o")) {
                return false;
            }
        }

        /* 3. Defer Attention/GDN inject_add -> fused directly into Step 4 (MLP mHC collapse)! */
        pending_inj = true;

        /* 4. MLP mHC collapse (fusing Attention/GDN inject_add!) */
        e->prof_mark(be_engine::PB_NORM_HC);
        run_hc_collapse_ex(e, L.hc_mlp, d_h_cur, d_h_alt_ptr, d_o_buf, d_inj_cur, pending_inj,
                           d_x_blk, d_inj_alt_ptr, M, h_is_bf16);
        std::swap(d_inj_cur, d_inj_alt_ptr);

        /* 5. MoE (Strata NVMe / EP=2..4 Whole-Expert Ownership) + Shared Expert (+ Sigmoid Gate) -> Combine+RS4! */
        e->prof_mark(be_engine::PB_MOE_MLP);
        if (L.strata_offloaded && strata_enabled) {
            if (!run_strata_moe_layer(e, L, M)) return false;
        } else if (L.use_moe3d) {
            float* saved_xhad = e->d_xhad;
            if (d_q4_xhad != nullptr) e->d_xhad = d_q4_xhad;
            const bool is_exl3_3d = (L.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_EXL3);
            if (is_exl3_3d && M >= 17u && !e->exact_prefill_parity && ep_count <= 512u &&
                (L.moe_gate3d.eff_exl3_k_pad() & 127u) == 0u && (L.moe_gate3d.eff_exl3_n_pad() & 127u) == 0u &&
                (L.moe_down3d.eff_exl3_k_pad() & 127u) == 0u && (L.moe_down3d.eff_exl3_n_pad() & 127u) == 0u &&
                L.moe_gate3d.exl3_variant == L.moe_up3d.exl3_variant)
            {
                const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * E;
                const size_t need_mk = static_cast<size_t>(M) * top_k;
                if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, need_mk)) { e->d_xhad = saved_xhad; return false; }
                run_linear_safe(e, L.moe_router, d_x_blk, e->d_moe_grp_logits, M, true);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                    bloodengine::spark::moe3d::k_moe3d_route_batch,
                    e->d_moe_grp_logits, static_cast<const float*>(nullptr), e->d_moe_grp_ids, e->d_moe_grp_wts,
                    M, E, top_k, static_cast<uint32_t>(bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK),
                    0u, 0u, 1.0f);
                e->cur_launches++;

                auto make_exl3_p = [&](const bloodengine::spark::moe3d::Moe3DProj& p) {
                    bloodengine::spark::exl3_moe::Exl3MoeProj r{};
                    r.d_w           = reinterpret_cast<const uint16_t*>(p.d_w);
                    r.d_su          = p.d_su;
                    r.d_sv          = reinterpret_cast<const float*>(p.d_s);
                    r.expert_u16    = p.eff_exl3_expert_u16_stride();
                    r.E_loc         = p.E;
                    r.N_out         = p.N;
                    r.N_pad         = p.eff_exl3_n_pad();
                    r.K_in          = p.K;
                    r.K_pad         = p.eff_exl3_k_pad();
                    r.bits2         = p.eff_exl3_bits2();
                    r.variant       = p.exl3_variant;
                    r.su_per_expert = p.exl3_su_per_expert;
                    return r;
                };
                uint32_t eml = 0u;
                bloodengine::spark::exl3_moe::launch_exl3_moe_prefill_tc(
                    make_exl3_p(L.moe_gate3d), make_exl3_p(L.moe_up3d), make_exl3_p(L.moe_down3d),
                    d_x_blk, e->d_moe_grp_ids, e->d_moe_grp_wts, d_o_buf, gguf_moe_sc,
                    M, top_k, ep_start, ep_end, 0u, 0.0f,
                    frontier_pdl_enabled(), e->stream, &eml);
                e->cur_launches += eml;
                e->d_xhad = saved_xhad;
            } else
            {
            Qwen4RouterWeightKind rk{};
            if (M <= 16u && E <= 512u && top_k <= 16u &&
                qwen4_rt_detail::q4_router_mat_ok(L.moe_router, rk)) {
                /* 1-Launch Strict-PDL Fused Router GEMV + Softmax Top-K (0 global logits roundtrip!) */
                const bool need_rg = (L.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 || L.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_EXL3);
                const bool need_ru = (L.moe_up3d.kind   == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_up3d.kind   == bloodengine::spark::moe3d::MOE3D_JANGH2 || L.moe_up3d.kind   == bloodengine::spark::moe3d::MOE3D_EXL3);
                const bool need_ar = (L.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 || L.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_EXL3);
                const bool need_ut = (L.moe_gate3d.kind != L.moe_up3d.kind);
                const uint32_t k_pad = is_exl3_3d ? std::max(L.moe_gate3d.K, L.moe_gate3d.eff_exl3_k_pad()) : L.moe_gate3d.K;
                const uint32_t n_pad = is_exl3_3d ? std::max(L.moe_gate3d.N, L.moe_gate3d.eff_exl3_n_pad()) : L.moe_gate3d.N;
                frontier_ensure_moe3d_scratch(e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                                              M, top_k, k_pad, n_pad, need_rg, need_ru, need_ar, need_ut);
                bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(moe_sc, M, top_k, k_pad, n_pad, L.moe_down3d.N);
                Qwen4FusedRouterDesc rd{};
                rd.w_ptr   = L.moe_router.d_w;
                rd.s_ptr   = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_s);
                rd.b_ptr   = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_b);
                rd.bias    = L.moe_router.d_bias;
                rd.x       = d_x_blk;
                rd.logits_scratch = d_router_logits;
                rd.done_cnt       = d_router_done;
                rd.out_ids = moe_sc.d_top_ids;
                rd.out_w   = moe_sc.d_top_w;
                rd.kind    = static_cast<uint32_t>(rk);
                rd.bits    = L.moe_router.bits;
                rd.gs      = L.moe_router.gs;
                rd.wpr     = L.moe_router.wpr;
                rd.M       = M;
                rd.E       = E;
                rd.K       = H;
                rd.top_k   = top_k;
                rd.route_scale = 1.0f;
                launch_q4_fused_router_topk_pdl(rd, e->stream, frontier_pdl_enabled());
                bloodengine::spark::moe3d::launch_moe3d_forward_m1_16(
                    L.moe_gate3d, L.moe_up3d, L.moe_down3d,
                    d_x_blk, nullptr, nullptr, d_o_buf, moe_sc,
                    M, E, top_k,
                    bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK, 0u, 0u, 1.0f,
                    bloodengine::spark::moe3d::ACT_SWIGLU, 0.0f,
                    ep_start, ep_end, /*pre_routed=*/true, frontier_pdl_enabled(), e->stream);
                e->cur_launches += (M >= 2u) ? 7u : 5u;
            } else {
                run_moe3d_forward(
                    e, L.moe_router, nullptr,
                    L.moe_gate3d, L.moe_up3d, L.moe_down3d,
                    d_x_blk, d_x_blk, d_o_buf,
                    moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                    M, E, top_k,
                    bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK, 0u, 0u, 1.0f,
                    bloodengine::spark::moe3d::ACT_SWIGLU, 0.0f,
                    ep_start, ep_end);
            }
            e->d_xhad = saved_xhad;
            }
        } else if (L.use_gguf_moe) {
            /* Zero-Sync 3D GGUF MoE: M<=16 GPU-routed DP4A (Law-7 0-ULP, CUDA-Graph safe!),
             * M>=17 GPU-planned Grouped BF16 Tensor-Core Prefill (mma.m16n8k16)! */
            const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * E;
            const size_t need_mk = static_cast<size_t>(M) * top_k;
            if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, need_mk)) return false;
            Qwen4RouterWeightKind rk{};
            if (M <= 16u && E <= 512u && top_k <= 16u &&
                qwen4_rt_detail::q4_router_mat_ok(L.moe_router, rk)) {
                Qwen4FusedRouterDesc rd{};
                rd.w_ptr   = L.moe_router.d_w;
                rd.s_ptr   = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_s);
                rd.b_ptr   = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_b);
                rd.bias    = L.moe_router.d_bias;
                rd.x       = d_x_blk;
                rd.logits_scratch = d_router_logits;
                rd.done_cnt       = d_router_done;
                rd.out_ids = e->d_moe_grp_ids;
                rd.out_w   = e->d_moe_grp_wts;
                rd.kind    = static_cast<uint32_t>(rk);
                rd.bits    = L.moe_router.bits;
                rd.gs      = L.moe_router.gs;
                rd.wpr     = L.moe_router.wpr;
                rd.M       = M;
                rd.E       = E;
                rd.K       = H;
                rd.top_k   = top_k;
                rd.route_scale = 1.0f;
                launch_q4_fused_router_topk_pdl(rd, e->stream, frontier_pdl_enabled());
                e->cur_launches++;
            } else {
                run_linear_safe(e, L.moe_router, d_x_blk, e->d_moe_grp_logits, M, true);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                    bloodengine::spark::moe3d::k_moe3d_route_batch,
                    e->d_moe_grp_logits, static_cast<const float*>(nullptr), e->d_moe_grp_ids, e->d_moe_grp_wts,
                    M, E, top_k, static_cast<uint32_t>(bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK),
                    0u, 0u, 1.0f);
                e->cur_launches++;
            }
            uint32_t gml = 0u;
            const ReadyExperts rx = ready_experts(e, L, M);
            if (bloodengine::spark::gguf_moe::launch_gguf_moe_forward(
                rx.gate, rx.up, rx.down,
                d_x_blk, e->d_moe_grp_ids, e->d_moe_grp_wts,
                e->d_xq8, e->d_xsc, e->d_xsum, d_o_buf, gguf_moe_sc,
                M, top_k, ep_start, ep_end,
                e->exact_prefill_parity, frontier_pdl_enabled(), e->stream, &gml) != cudaSuccess) return false;
            e->cur_launches += gml;
            if (!rx.counted) count_experts(e, L, M);
        } else {
            /* Per-expert MoE (GGUF ffn_*_exps & EXL3 experts.{e}.* & BF16/FP8 HF) */
            const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * E;
            const size_t need_mk = static_cast<size_t>(M) * top_k;
            if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, need_mk)) return false;
            Qwen4RouterWeightKind rk{};
            if (M <= 16u && E <= 512u && top_k <= 16u &&
                qwen4_rt_detail::q4_router_mat_ok(L.moe_router, rk)) {
                Qwen4FusedRouterDesc rd{};
                rd.w_ptr   = L.moe_router.d_w;
                rd.s_ptr   = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_s);
                rd.b_ptr   = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_b);
                rd.bias    = L.moe_router.d_bias;
                rd.x       = d_x_blk;
                rd.logits_scratch = d_router_logits;
                rd.done_cnt       = d_router_done;
                rd.out_ids = e->d_moe_grp_ids;
                rd.out_w   = e->d_moe_grp_wts;
                rd.kind    = static_cast<uint32_t>(rk);
                rd.bits    = L.moe_router.bits;
                rd.gs      = L.moe_router.gs;
                rd.wpr     = L.moe_router.wpr;
                rd.M       = M;
                rd.E       = E;
                rd.K       = H;
                rd.top_k   = top_k;
                rd.route_scale = 1.0f;
                launch_q4_fused_router_topk_pdl(rd, e->stream, frontier_pdl_enabled());
                e->cur_launches++;
            } else {
                run_linear_safe(e, L.moe_router, d_x_blk, e->d_moe_grp_logits, M, true);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                    bloodengine::spark::moe3d::k_moe3d_route_batch,
                    e->d_moe_grp_logits, static_cast<const float*>(nullptr), e->d_moe_grp_ids, e->d_moe_grp_wts,
                    M, E, top_k, static_cast<uint32_t>(bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK),
                    0u, 0u, 1.0f);
                e->cur_launches++;
            }

            std::vector<int32_t> h_ids(need_mk);
            std::vector<float>   h_wts(need_mk);
            cudaMemcpyAsync(h_ids.data(), e->d_moe_grp_ids, need_mk * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            cudaMemcpyAsync(h_wts.data(), e->d_moe_grp_wts, need_mk * sizeof(float),   cudaMemcpyDeviceToHost, e->stream);
            if (!q4_await_d2h(e)) return false;

            if (M <= 16u) {
                /* Strict 0-ULP batch-invariant M=1..16 deterministic k-order accumulation with
                 * batched MAT_GGUF_EXT gate+up+SwiGLU + batched Q8-g32 quant + single weighted sum! */
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* xm = d_x_blk + static_cast<size_t>(m) * H;
                    float* ym = d_o_buf + static_cast<size_t>(m) * H;
                    uint32_t loc_e[16];
                    float    loc_w[16];
                    uint32_t n_loc = 0u;
                    for (uint32_t k = 0u; k < top_k && n_loc < 16u; ++k) {
                        const size_t idx = static_cast<size_t>(m) * top_k + k;
                        const int32_t eid = h_ids[idx];
                        if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                            loc_e[n_loc] = static_cast<uint32_t>(eid) - ep_start;
                            loc_w[n_loc] = h_wts[idx];
                            ++n_loc;
                        }
                    }
                    if (n_loc == 0u) {
                        cudaMemsetAsync(ym, 0, static_cast<size_t>(H) * sizeof(float), e->stream);
                        continue;
                    }
                    const uint32_t ei0 = L.exp_gate[loc_e[0]].N;
                    bool same_ei = (n_loc <= 8u);
                    bool all_ext_gu = same_ei && (L.exp_gate[loc_e[0]].kind == MAT_GGUF_EXT) &&
                                      (L.exp_up[loc_e[0]].kind == MAT_GGUF_EXT) &&
                                      !L.exp_gate[loc_e[0]].d_bias && !L.exp_up[loc_e[0]].d_bias &&
                                      !L.exp_gate[loc_e[0]].d_signs && !L.exp_up[loc_e[0]].d_signs &&
                                      (e->d_iq_grids != nullptr);
                    bool all_ext_dn = same_ei && (L.exp_down[loc_e[0]].kind == MAT_GGUF_EXT) &&
                                      !L.exp_down[loc_e[0]].d_bias && !L.exp_down[loc_e[0]].d_signs &&
                                      (e->d_iq_grids != nullptr);
                    bool all_dn_dp4a = same_ei && (e->d_act_q8 != nullptr) && (ei0 <= e->act_q8_max_k);
                    for (uint32_t i = 0u; i < n_loc; ++i) {
                        const uint32_t le = loc_e[i];
                        if (L.exp_gate[le].N != ei0 || L.exp_up[le].N != ei0) { same_ei = false; all_ext_gu = false; all_ext_dn = false; all_dn_dp4a = false; }
                        if (all_ext_gu) {
                            if (L.exp_gate[le].kind != MAT_GGUF_EXT || L.exp_up[le].kind != MAT_GGUF_EXT ||
                                L.exp_gate[le].bits != L.exp_gate[loc_e[0]].bits || L.exp_up[le].bits != L.exp_up[loc_e[0]].bits ||
                                L.exp_gate[le].gs   != L.exp_gate[loc_e[0]].gs   || L.exp_up[le].gs   != L.exp_up[loc_e[0]].gs ||
                                L.exp_gate[le].wpr  != L.exp_gate[loc_e[0]].wpr  || L.exp_up[le].wpr  != L.exp_up[loc_e[0]].wpr ||
                                L.exp_gate[le].d_bias || L.exp_up[le].d_bias || L.exp_gate[le].d_signs || L.exp_up[le].d_signs) {
                                all_ext_gu = false;
                            }
                        }
                        if (all_ext_dn) {
                            if (L.exp_down[le].kind != MAT_GGUF_EXT ||
                                L.exp_down[le].bits != L.exp_down[loc_e[0]].bits ||
                                L.exp_down[le].gs   != L.exp_down[loc_e[0]].gs ||
                                L.exp_down[le].wpr  != L.exp_down[loc_e[0]].wpr ||
                                L.exp_down[le].K    != ei0 ||
                                L.exp_down[le].d_bias || L.exp_down[le].d_signs) {
                                all_ext_dn = false;
                            }
                        }
                        if (all_dn_dp4a && !gguf_dp4a_ok(L.exp_down[le])) all_dn_dp4a = false;
                    }

                    if (same_ei && static_cast<size_t>(n_loc) * std::max<uint32_t>(ei0, H) <=
                                   static_cast<size_t>(scratch_m_cap) * std::max<uint32_t>(hc_flat, gdn_conv_dim)) {
                        /* Fast Batched Path: 1-launch MAT_GGUF_EXT gate+up+SwiGLU (or batched act) +
                         * 1-launch MAT_GGUF_EXT down+wsum (or batched Q8-g32 quant + single weighted sum)! */
                        if (all_ext_gu) {
                            qwen4_rt_detail::Q4GgufExtMoeBatch bb{};
                            for (uint32_t i = 0u; i < n_loc; ++i) {
                                bb.wg[i] = reinterpret_cast<const uint8_t*>(L.exp_gate[loc_e[i]].d_w);
                                bb.wu[i] = reinterpret_cast<const uint8_t*>(L.exp_up[loc_e[i]].d_w);
                            }
                            bb.gtype_g = L.exp_gate[loc_e[0]].bits; bb.qk_g = L.exp_gate[loc_e[0]].gs; bb.bsz_g = L.exp_gate[loc_e[0]].wpr;
                            bb.gtype_u = L.exp_up[loc_e[0]].bits;   bb.qk_u = L.exp_up[loc_e[0]].gs;   bb.bsz_u = L.exp_up[loc_e[0]].wpr;
                            bb.n_loc   = n_loc; bb.N = ei0; bb.K = H;
                            q4_launch_pdl(e->stream, dim3((ei0 + 3u) >> 2u, n_loc), dim3(128u), 0u,
                                          frontier_pdl_enabled(),
                                          qwen4_rt_detail::k_q4_gguf_ext_moe_gu_swiglu,
                                          bb, e->d_iq_grids, xm, d_bank2);
                            e->cur_launches++;
                        } else {
                            bool gguf_q8_ready = false;
                            if (e->d_xq8 && H <= e->xq8_max_k && gguf_dp4a_ok(L.exp_gate[loc_e[0]])) {
                                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(
                                    xm, e->d_xq8, e->d_xsc, e->d_xsum, 1u, H, e->stream, true);
                                e->cur_launches++;
                                gguf_q8_ready = true;
                            }
                            for (uint32_t i = 0u; i < n_loc; ++i) {
                                const uint32_t le = loc_e[i];
                                float* g_dst = d_bank0 + static_cast<size_t>(i) * ei0;
                                float* u_dst = d_bank1 + static_cast<size_t>(i) * ei0;
                                if (gguf_q8_ready && gguf_dp4a_ok(L.exp_gate[le]) && gguf_dp4a_ok(L.exp_up[le])) {
                                    launch_gguf_dp4a_linear(e, L.exp_gate[le], e->d_xq8, e->d_xsc, e->d_xsum, g_dst, 1u, false);
                                    launch_gguf_dp4a_linear(e, L.exp_up[le],   e->d_xq8, e->d_xsc, e->d_xsum, u_dst, 1u, false);
                                } else {
                                    run_linear_safe(e, L.exp_gate[le], xm, g_dst, 1u, false);
                                    run_linear_safe(e, L.exp_up[le],   xm, u_dst, 1u, false);
                                    gguf_q8_ready = false;
                                }
                            }
                            const size_t tot_act = static_cast<size_t>(n_loc) * ei0;
                            k_eng_mlp_act_f32<<<static_cast<unsigned>((tot_act + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                                d_bank0, d_bank1, d_bank2, tot_act, 0u, 0.0f);
                            e->cur_launches++;
                        }
                        qwen4_rt_detail::q4_invalidate_fp8_x(e);

                        if (all_ext_dn && !all_dn_dp4a) {
                            qwen4_rt_detail::Q4GgufExtMoeDownBatch db{};
                            for (uint32_t i = 0u; i < n_loc; ++i) {
                                db.wd[i] = reinterpret_cast<const uint8_t*>(L.exp_down[loc_e[i]].d_w);
                                db.w[i]  = loc_w[i];
                            }
                            db.gtype = L.exp_down[loc_e[0]].bits;
                            db.qk    = L.exp_down[loc_e[0]].gs;
                            db.bsz   = L.exp_down[loc_e[0]].wpr;
                            db.n_loc = n_loc;
                            db.H     = H;
                            db.K     = ei0;
                            q4_launch_pdl(e->stream, dim3((H + 3u) >> 2u), dim3(128u), 0u,
                                          frontier_pdl_enabled(),
                                          qwen4_rt_detail::k_q4_gguf_ext_moe_down_wsum_pdl,
                                          db, e->d_iq_grids, d_bank2, ym);
                            e->cur_launches++;
                            continue;
                        }

                        if (all_dn_dp4a) {
                            bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(
                                d_bank2, e->d_act_q8, e->d_act_sc, e->d_act_sum, n_loc, ei0, e->stream, true);
                            e->cur_launches++;
                            const uint32_t n_g32 = (ei0 + 31u) >> 5u;
                            for (uint32_t i = 0u; i < n_loc; ++i) {
                                const uint32_t le = loc_e[i];
                                launch_gguf_dp4a_linear(
                                    e, L.exp_down[le],
                                    e->d_act_q8  + static_cast<size_t>(i) * n_g32 * 32u,
                                    e->d_act_sc  + static_cast<size_t>(i) * n_g32,
                                    e->d_act_sum + static_cast<size_t>(i) * n_g32,
                                    d_bank3 + static_cast<size_t>(i) * H, 1u, false);
                            }
                        } else {
                            for (uint32_t i = 0u; i < n_loc; ++i) {
                                run_linear_safe(e, L.exp_down[loc_e[i]],
                                                d_bank2 + static_cast<size_t>(i) * ei0,
                                                d_bank3 + static_cast<size_t>(i) * H, 1u, false);
                            }
                        }

                        qwen4_rt_detail::Q4MoeWts8 mw{};
                        for (uint32_t i = 0u; i < n_loc; ++i) mw.w[i] = loc_w[i];
                        q4_launch_pdl(e->stream, dim3((H + 255u) / 256u), dim3(256u), 0u,
                                      frontier_pdl_enabled(),
                                      qwen4_rt_detail::k_q4_moe_weighted_sum_k,
                                      d_bank3, ym, mw, n_loc, H);
                        e->cur_launches++;
                        continue;
                    }

                    /* Generic per-expert fallback */
                    cudaMemsetAsync(ym, 0, static_cast<size_t>(H) * sizeof(float), e->stream);
                    bool gguf_q8_ready = false;
                    if (!L.exp_gate.empty() && e->d_xq8 && H <= e->xq8_max_k && gguf_dp4a_ok(L.exp_gate[0])) {
                        bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(
                            xm, e->d_xq8, e->d_xsc, e->d_xsum, 1u, H, e->stream, true);
                        e->cur_launches++;
                        gguf_q8_ready = true;
                    }
                    for (uint32_t i = 0u; i < n_loc; ++i) {
                        const uint32_t le = loc_e[i];
                        const uint32_t ei = L.exp_gate[le].N;
                        if (gguf_q8_ready && gguf_dp4a_ok(L.exp_gate[le]) && gguf_dp4a_ok(L.exp_up[le])) {
                            launch_gguf_dp4a_linear(e, L.exp_gate[le], e->d_xq8, e->d_xsc, e->d_xsum, d_bank0, 1u, false);
                            launch_gguf_dp4a_linear(e, L.exp_up[le],   e->d_xq8, e->d_xsc, e->d_xsum, d_bank1, 1u, false);
                        } else {
                            run_linear_safe(e, L.exp_gate[le], xm, d_bank0, 1u, false);
                            run_linear_safe(e, L.exp_up[le],   xm, d_bank1, 1u, false);
                            gguf_q8_ready = false;
                        }
                        k_eng_mlp_act_f32<<<(ei + 255u) / 256u, 256, 0, e->stream>>>(
                            d_bank0, d_bank1, d_bank2, ei, 0u, 0.0f);
                        e->cur_launches++;
                        qwen4_rt_detail::q4_invalidate_fp8_x(e);
                        if (gguf_dp4a_ok(L.exp_down[le]) && e->d_act_q8 && ei <= e->act_q8_max_k) {
                            bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(
                                d_bank2, e->d_act_q8, e->d_act_sc, e->d_act_sum, 1u, ei, e->stream, true);
                            launch_gguf_dp4a_linear(e, L.exp_down[le], e->d_act_q8, e->d_act_sc, e->d_act_sum, d_sh_out, 1u, false);
                            e->cur_launches++;
                        } else {
                            run_linear_safe(e, L.exp_down[le], d_bank2, d_sh_out, 1u, false);
                            if (L.exp_down[le].kind == MAT_JANG_AFFINE || L.exp_down[le].kind == MAT_JANGH2 || gguf_dp4a_ok(L.exp_down[le])) {
                                gguf_q8_ready = false;
                            }
                        }
                        k_eng_add_scaled_f32<<<(H + 255u) / 256u, 256, 0, e->stream>>>(
                            ym, d_sh_out, loc_w[i], H);
                        e->cur_launches++;
                    }
                }
            } else {
                /* M >= 17: 1-Sync Expert-Grouped Prefill across local EP experts */
                cudaMemsetAsync(d_o_buf, 0, static_cast<size_t>(M) * H * sizeof(float), e->stream);
                const size_t need_x = static_cast<size_t>(M) * H;
                if (!spark_ensure_moe_grp_scratch(e, need_x, 0u, 0u)) return false;
                std::vector<uint32_t> counts(ep_count, 0u);
                for (size_t i = 0u; i < need_mk; ++i) {
                    const int32_t eid = h_ids[i];
                    if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                        counts[static_cast<uint32_t>(eid) - ep_start]++;
                    }
                }
                std::vector<uint32_t> offsets(ep_count + 1u, 0u);
                for (uint32_t le = 0u; le < ep_count; ++le) offsets[le + 1u] = offsets[le] + counts[le];
                const uint32_t total_loc = offsets[ep_count];
                if (total_loc > 0u) {
                    std::vector<uint32_t> curs = offsets;
                    std::vector<int32_t> h_toks(total_loc, 0);
                    std::vector<float>   h_ewts(total_loc, 0.0f);
                    for (uint32_t m = 0u; m < M; ++m) {
                        for (uint32_t k = 0u; k < top_k; ++k) {
                            const size_t idx = static_cast<size_t>(m) * top_k + k;
                            const int32_t eid = h_ids[idx];
                            if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                                const uint32_t dst = curs[static_cast<uint32_t>(eid) - ep_start]++;
                                h_toks[dst] = static_cast<int32_t>(m);
                                h_ewts[dst] = h_wts[idx];
                            }
                        }
                    }
                    cudaMemcpyAsync(e->d_moe_grp_toks, h_toks.data(), total_loc * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                    cudaMemcpyAsync(e->d_moe_grp_ewts, h_ewts.data(), total_loc * sizeof(float),   cudaMemcpyHostToDevice, e->stream);
                    const uint32_t hb = (H + 255u) / 256u;
                    for (uint32_t le = 0u; le < ep_count; ++le) {
                        const uint32_t me = counts[le];
                        if (me == 0u) continue;
                        const uint32_t off = offsets[le];
                        const uint32_t ei  = L.exp_gate[le].N;
                        k_eng_gather_rows_f32<<<dim3(hb, me), 256, 0, e->stream>>>(
                            d_x_blk, e->d_moe_grp_toks + off, e->d_moe_grp_x, me, H);
                        e->cur_launches++;
                        qwen4_rt_detail::q4_invalidate_fp8_x(e);
                        run_linear_safe(e, L.exp_gate[le], e->d_moe_grp_x, d_bank0, me, false);
                        run_linear_safe(e, L.exp_up[le],   e->d_moe_grp_x, d_bank1, me, false);
                        const size_t mid = static_cast<size_t>(me) * ei;
                        k_eng_mlp_act_f32<<<static_cast<unsigned>((mid + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                            d_bank0, d_bank1, d_bank2, mid, 0u, 0.0f);
                        e->cur_launches++;
                        qwen4_rt_detail::q4_invalidate_fp8_x(e);
                        run_linear_safe(e, L.exp_down[le], d_bank2, d_sh_out, me, false);
                        k_eng_scatter_add_weighted_f32<<<dim3(hb, me), 256, 0, e->stream>>>(
                            d_sh_out, e->d_moe_grp_toks + off, e->d_moe_grp_ewts + off, d_o_buf, me, H);
                        e->cur_launches++;
                    }
                }
            }
        }

        /* Shared Expert + Optional Sigmoid Shared Gate (fused DP4A gate+up+SwiGLU for M<=16, added BEFORE single AllReduce!) */
        if (L.has_shared_expert && (L.shared_is_sharded || e->opts.tp_rank == 0u)) {
            qwen4_rt_detail::q4_invalidate_fp8_x(e);
            const bool fuse_sh_gu = (M <= 16u) && e->d_xq8 && e->d_act_q8 &&
                (H <= e->xq8_max_k) && (L.shared_gate.N <= e->act_q8_max_k) &&
                dp4a_affine_ok(L.shared_gate) && dp4a_affine_ok(L.shared_up) &&
                !L.shared_gate.d_bias && !L.shared_up.d_bias &&
                L.shared_gate.gs == L.shared_up.gs && L.shared_gate.N == L.shared_up.N &&
                dp4a_gu_pair_ok(L.shared_gate, L.shared_up);
            const bool fuse_exl3_sh = !fuse_sh_gu && (M <= 16u) && (d_exl3_xh4 != nullptr) &&
                L.shared_gate.kind == MAT_EXL3 && L.shared_up.kind == MAT_EXL3 && L.shared_down.kind == MAT_EXL3 &&
                !L.shared_gate.d_bias && !L.shared_up.d_bias && !L.shared_down.d_bias &&
                L.shared_gate.bits == L.shared_up.bits &&
                L.shared_gate.exl3_variant == L.shared_up.exl3_variant &&
                L.shared_gate.N == L.shared_gate.exl3_n_pad &&
                L.shared_up.N == L.shared_up.exl3_n_pad &&
                L.shared_gate.N == L.shared_up.N &&
                L.shared_down.K == L.shared_gate.N &&
                L.shared_down.N == L.shared_down.exl3_n_pad &&
                (H & 127u) == 0u && (L.shared_gate.N & 127u) == 0u && (L.shared_down.N & 127u) == 0u &&
                L.shared_gate.bits >= 2u && L.shared_gate.bits <= 16u && L.shared_gate.exl3_variant <= 2u &&
                L.shared_down.bits >= 2u && L.shared_down.bits <= 16u && L.shared_down.exl3_variant <= 2u;
            if (fuse_sh_gu) {
                const bool dn_dp4a = dp4a_affine_ok(L.shared_down) && !L.shared_down.d_bias;
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    d_x_blk, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_fused_gu_swiglu_g64(
                    reinterpret_cast<const uint32_t*>(L.shared_gate.d_w), reinterpret_cast<const __nv_bfloat16*>(L.shared_gate.d_s), reinterpret_cast<const __nv_bfloat16*>(L.shared_gate.d_b),
                    reinterpret_cast<const uint32_t*>(L.shared_up.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.shared_up.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.shared_up.d_b),
                    e->d_xq8, e->d_xsc, e->d_xsum,
                    dn_dp4a ? nullptr : d_bank2,
                    dn_dp4a ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                    M, L.shared_gate.N, H, L.shared_gate.bits, L.shared_up.bits, L.shared_gate.gs,
                    L.shared_gate.wpr, L.shared_up.wpr, 0u, 10.0f, e->stream, true);
                e->cur_launches += 2u;
                if (L.has_shared_expert_gate) {
                    if (dp4a_affine_ok(L.shared_expert_gate) && !L.shared_expert_gate.d_bias) {
                        bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                            reinterpret_cast<const uint32_t*>(L.shared_expert_gate.d_w),
                            reinterpret_cast<const __nv_bfloat16*>(L.shared_expert_gate.d_s),
                            reinterpret_cast<const __nv_bfloat16*>(L.shared_expert_gate.d_b),
                            e->d_xq8, e->d_xsc, e->d_xsum, d_sg_logit,
                            M, L.shared_expert_gate.N, H, L.shared_expert_gate.bits, L.shared_expert_gate.gs, L.shared_expert_gate.wpr,
                            e->stream, true);
                        e->cur_launches++;
                    } else {
                        run_linear_safe(e, L.shared_expert_gate, d_x_blk, d_sg_logit, M, false);
                    }
                }
                if (dn_dp4a) {
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.shared_down.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(L.shared_down.d_s),
                        reinterpret_cast<const __nv_bfloat16*>(L.shared_down.d_b),
                        e->d_act_q8, e->d_act_sc, e->d_act_sum, d_sh_out,
                        M, H, L.shared_down.K, L.shared_down.bits, L.shared_down.gs, L.shared_down.wpr,
                        e->stream, true);
                    e->cur_launches++;
                } else {
                    run_linear_safe(e, L.shared_down, d_bank2, d_sh_out, M, false);
                }
            } else if (fuse_exl3_sh) {
                const size_t xh_st = static_cast<size_t>(M) * H;
                const uint32_t si  = L.shared_gate.N;
                Q4Exl3MultiFwhtInDesc fd{};
                fd.d_x = d_x_blk; fd.n_mats = 2u; fd.M = M; fd.K = H;
                fd.d_su[0] = L.shared_gate.d_exl3_su; fd.d_xh[0] = d_exl3_xh4;
                fd.d_su[1] = L.shared_up.d_exl3_su;   fd.d_xh[1] = d_exl3_xh4 + xh_st;
                launch_q4_exl3_fwht128_multi_pdl(fd, e->stream, frontier_pdl_enabled());
                Q4Exl3MultiMatDesc md_gu{};
                md_gu.n_mats = 2u; md_gu.M = M; md_gu.K = H; md_gu.bits2 = L.shared_gate.bits;
                md_gu.trellis[0] = reinterpret_cast<const uint16_t*>(L.shared_gate.d_w);
                md_gu.d_xh[0] = fd.d_xh[0]; md_gu.d_y[0] = d_bank0; md_gu.n_pad[0] = si; md_gu.n_out[0] = si;
                md_gu.trellis[1] = reinterpret_cast<const uint16_t*>(L.shared_up.d_w);
                md_gu.d_xh[1] = fd.d_xh[1]; md_gu.d_y[1] = d_bank1; md_gu.n_pad[1] = si; md_gu.n_out[1] = si;
                md_gu.sb_off[0] = 0u;
                md_gu.sb_off[1] = si >> 4u;
                md_gu.sb_off[2] = md_gu.sb_off[1] + (si >> 4u);
                launch_q4_exl3_multi_tn_gemv_pdl(md_gu, L.shared_gate.exl3_variant, e->stream, frontier_pdl_enabled());
                if (L.has_shared_expert_gate) {
                    run_linear_safe(e, L.shared_expert_gate, d_x_blk, d_sg_logit, M, false);
                }
                q4_launch_pdl(
                    e->stream, dim3(si >> 7u, M), dim3(128u), 0u, frontier_pdl_enabled(),
                    k_q4_exl3_shared_swiglu_fwht_pdl,
                    d_bank0, L.shared_gate.d_exl3_sv,
                    d_bank1, L.shared_up.d_exl3_sv,
                    L.shared_down.d_exl3_su, d_bank2, M, si);
                Q4Exl3MultiMatDesc md_dn{};
                md_dn.n_mats = 1u; md_dn.M = M; md_dn.K = si; md_dn.bits2 = L.shared_down.bits;
                md_dn.trellis[0] = reinterpret_cast<const uint16_t*>(L.shared_down.d_w);
                md_dn.d_xh[0] = d_bank2; md_dn.d_y[0] = d_bank0;
                md_dn.n_pad[0] = L.shared_down.exl3_n_pad; md_dn.n_out[0] = L.shared_down.N;
                md_dn.sb_off[0] = 0u; md_dn.sb_off[1] = L.shared_down.exl3_n_pad >> 4u;
                launch_q4_exl3_multi_tn_gemv_pdl(md_dn, L.shared_down.exl3_variant, e->stream, frontier_pdl_enabled());
                q4_launch_pdl(
                    e->stream, dim3(L.shared_down.exl3_n_pad >> 7u, M), dim3(128u), 0u, frontier_pdl_enabled(),
                    k_q4_exl3_fwht128_out_pdl,
                    d_bank0, L.shared_down.d_exl3_sv, static_cast<const float*>(nullptr),
                    d_sh_out, M, L.shared_down.exl3_n_pad, L.shared_down.N);
                e->cur_launches += 5u;
            } else {
                run_linear_safe(e, L.shared_gate, d_x_blk, d_bank0, M, false);
                run_linear_safe(e, L.shared_up,   d_x_blk, d_bank1, M, false);
                if (L.has_shared_expert_gate) {
                    run_linear_safe(e, L.shared_expert_gate, d_x_blk, d_sg_logit, M, false);
                }
                const size_t smid = static_cast<size_t>(M) * L.shared_gate.N;
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(static_cast<unsigned>((smid + 255ULL) / 256ULL)), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_mlp_act_f32, d_bank0, d_bank1, d_bank2, smid, 0u, 0.0f);
                e->cur_launches++;
                qwen4_rt_detail::q4_invalidate_fp8_x(e);
                run_linear_safe(e, L.shared_down, d_bank2, d_sh_out, M, false);
            }
        }

        /* Wave 28D: Fused `Combine+RS4` RoCEv2 Epilogue (CLIFF7) summing routed_local + shared_local! */
        if (!run_moe_combine_rs4_roce(e, L, M)) {
            return false;
        }

        /* 6. Defer MLP inject_add -> fused into next layer's hc_attn (or flushed before PLE / final mixer)! */
        pending_inj = true;
        return true;
    }

    /* Run MTP fusion + MTP layer(s) on `rows` pairs `(d_h_src[0..rows-1], h_toks[0..rows-1])` at `mtp_start_pos`. */
    bool run_mtp_rows(
        be_engine* e,
        const float* d_h_src,
        const int32_t* h_toks,
        uint32_t rows,
        uint32_t mtp_start_pos,
        bool compute_head_out)
    {
        using namespace bloodengine::spark::qwen4;
        if (!mtp.loaded || rows == 0u || mtp_start_pos >= max_seq) return false;
        if (mtp_start_pos == 0u) {
            mtp.kv_valid_start = 0u;
        } else if (mtp.kv_len == 0u) {
            mtp.kv_valid_start = mtp_start_pos;
        } else if (mtp_start_pos < mtp.kv_valid_start) {
            mtp.kv_valid_start = mtp_start_pos;
        }
        const uint32_t max_rows = std::min<uint32_t>(rows, max_seq - mtp_start_pos);
        const uint32_t chunk_lim = 256u;

        for (uint32_t off = 0u; off < max_rows; off += chunk_lim) {
            const uint32_t nc = std::min<uint32_t>(chunk_lim, max_rows - off);
            if (!ensure_scratch(nc) || !ensure_mtp_scratch(nc)) return false;

            cudaMemcpyAsync(d_mtp_ids, h_toks + off, static_cast<size_t>(nc) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream);
            embed_rows(e, d_mtp_ids, h_toks + off, nc, d_mtp_emb);

            const float* h_chunk = d_h_src + static_cast<size_t>(off) * hc_flat;
            if (mtp.pre_emb_plus1 == mtp.pre_hid_plus1) {
                launch_q4_mtp_fuse_eh(
                    d_mtp_emb, h_chunk,
                    mtp.d_pre_norm_emb, mtp.d_pre_norm_hid,
                    d_mtp_en, d_mtp_hn, nc, H, hc_count, eps,
                    mtp.pre_emb_plus1 ? 1u : 0u,
                    mtp.grouped_hnorm ? 1u : 0u, e->stream);
                e->cur_launches++;
            } else {
                launch_q4_mtp_fuse_eh(
                    d_mtp_emb, nullptr, mtp.d_pre_norm_emb, nullptr,
                    d_mtp_en, nullptr, nc, H, hc_count, eps,
                    mtp.pre_emb_plus1 ? 1u : 0u, 0u, e->stream);
                launch_q4_mtp_fuse_eh(
                    nullptr, h_chunk, nullptr, mtp.d_pre_norm_hid,
                    nullptr, d_mtp_hn, nc, H, hc_count, eps,
                    mtp.pre_hid_plus1 ? 1u : 0u,
                    mtp.grouped_hnorm ? 1u : 0u, e->stream);
                e->cur_launches += 2u;
            }

            qwen4_rt_detail::q4_invalidate_fp8_x(e);
            if (mtp.fc_hid_is_flat) {
                run_linear_safe(e, mtp.fc_hid, d_mtp_hn, d_mtp_h, nc, false);
            } else {
                run_linear_safe(e, mtp.fc_hid, d_mtp_hn, d_mtp_h, nc * hc_count, false);
            }
            qwen4_rt_detail::q4_invalidate_fp8_x(e);
            run_linear_safe(e, mtp.fc_emb, d_mtp_en, d_mtp_ep, nc, false);
            if (mtp.fc_emb_is_flat) {
                const size_t tot = static_cast<size_t>(nc) * hc_flat;
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_add_f32, d_mtp_h, d_mtp_ep, tot);
            } else {
                launch_q4_mtp_add_eproj(d_mtp_h, d_mtp_ep, d_mtp_h, nc, H, hc_count, e->stream);
            }
            e->cur_launches++;

            float* mh_cur  = d_mtp_h;
            float* mh_alt  = d_mtp_ep; /* safe ping-pong buffer of size [nc, hc_flat] */
            float* minj_c  = d_inj_pre;
            float* minj_a  = d_inj_alt;
            bool   mpend   = false;
            for (auto& ML : mtp.layers) {
                if (!run_layer(e, ML, mh_cur, mh_alt, minj_c, minj_a, mpend, nc, mtp_start_pos + off, nullptr, true)) return false;
            }

            if (compute_head_out && (off + nc == max_rows)) {
                const HcBlock& mf = mtp.share_trunk_hc_final ? hc_final : mtp.hc_final;
                if (nc == 1u) {
                    run_hc_collapse_ex(e, mf, mh_cur, mh_alt, d_o_buf, minj_c, mpend, e->d_norm, nullptr, 1u);
                } else {
                    if (mpend) {
                        launch_q4_mhc_inject_add(mh_cur, minj_c, d_o_buf, nc, H, hc_count, e->stream);
                        e->cur_launches++;
                        mpend = false;
                    }
                    float* last_row = mh_cur + static_cast<size_t>(nc - 1u) * hc_flat;
                    float* last_alt = mh_alt + static_cast<size_t>(nc - 1u) * hc_flat;
                    run_hc_collapse_ex(e, mf, last_row, last_alt, nullptr, nullptr, mpend, e->d_norm, nullptr, 1u);
                }
                if (mtp.d_final_norm != nullptr) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(1u), dim3(256u), 0u, frontier_pdl_enabled(),
                        k_eng_rmsnorm_rows, e->d_norm, mtp.d_final_norm, e->d_norm, 1u, H, eps, mtp.layer_plus1 ? 1u : 0u);
                    e->cur_launches++;
                }
            }
        }
        mtp.kv_len = mtp_start_pos + max_rows;
        return true;
    }

    /* Pure-GPU CUDA-Graph-safe MTP step for rows in [1..16] reading token IDs directly from GPU d_toks
     * and start position from GPU d_mtp_pos (zero H2D memcpy, zero host stack pointers, zero cudaMalloc!). */
    bool run_mtp_rows_dev(
        be_engine* e,
        const float* d_h_src,
        const int32_t* d_toks,
        uint32_t rows,
        uint32_t mtp_start_pos,
        const int32_t* d_mtp_pos,
        int force_sparse,
        bool compute_head_out,
        const float* d_pre_emb = nullptr)
    {
        using namespace bloodengine::spark::qwen4;
        if (!mtp.loaded || rows == 0u || rows > 16u) return false;
        if (exl3_emb.active && !exl3_emb.gpu_ready && d_pre_emb == nullptr) return false;
        if (scratch_m_cap < rows || mtp_m_cap < rows) return false;

        const float* emb_ptr = d_pre_emb;
        if (emb_ptr == nullptr) {
            if (!embed_rows(e, d_toks, nullptr, rows, d_mtp_emb)) return false;
            emb_ptr = d_mtp_emb;
        }

        if (mtp.pre_emb_plus1 == mtp.pre_hid_plus1) {
            launch_q4_mtp_fuse_eh(
                emb_ptr, d_h_src,
                mtp.d_pre_norm_emb, mtp.d_pre_norm_hid,
                d_mtp_en, d_mtp_hn, rows, H, hc_count, eps,
                mtp.pre_emb_plus1 ? 1u : 0u,
                mtp.grouped_hnorm ? 1u : 0u, e->stream);
            e->cur_launches++;
        } else {
            launch_q4_mtp_fuse_eh(
                emb_ptr, nullptr, mtp.d_pre_norm_emb, nullptr,
                d_mtp_en, nullptr, rows, H, hc_count, eps,
                mtp.pre_emb_plus1 ? 1u : 0u, 0u, e->stream);
            launch_q4_mtp_fuse_eh(
                nullptr, d_h_src, nullptr, mtp.d_pre_norm_hid,
                nullptr, d_mtp_hn, rows, H, hc_count, eps,
                mtp.pre_hid_plus1 ? 1u : 0u,
                mtp.grouped_hnorm ? 1u : 0u, e->stream);
            e->cur_launches += 2u;
        }

        qwen4_rt_detail::q4_invalidate_fp8_x(e);
        if (mtp.fc_hid_is_flat) {
            run_linear_safe(e, mtp.fc_hid, d_mtp_hn, d_mtp_h, rows, false);
        } else {
            run_linear_safe(e, mtp.fc_hid, d_mtp_hn, d_mtp_h, rows * hc_count, false);
        }
        qwen4_rt_detail::q4_invalidate_fp8_x(e);
        run_linear_safe(e, mtp.fc_emb, d_mtp_en, d_mtp_ep, rows, false);
        if (mtp.fc_emb_is_flat) {
            const size_t tot = static_cast<size_t>(rows) * hc_flat;
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0u, frontier_pdl_enabled(),
                k_eng_add_f32, d_mtp_h, d_mtp_ep, tot);
        } else {
            launch_q4_mtp_add_eproj(d_mtp_h, d_mtp_ep, d_mtp_h, rows, H, hc_count, e->stream);
        }
        e->cur_launches++;

        float* mh_cur  = d_mtp_h;
        float* mh_alt  = d_mtp_ep;
        float* minj_c  = d_inj_pre;
        float* minj_a  = d_inj_alt;
        bool   mpend   = false;
        for (auto& ML : mtp.layers) {
            if (!run_layer(e, ML, mh_cur, mh_alt, minj_c, minj_a, mpend, rows, mtp_start_pos, d_mtp_pos, true, force_sparse)) return false;
        }

        if (compute_head_out) {
            const HcBlock& mf = mtp.share_trunk_hc_final ? hc_final : mtp.hc_final;
            if (rows == 1u) {
                run_hc_collapse_ex(e, mf, mh_cur, mh_alt, d_o_buf, minj_c, mpend, e->d_norm, nullptr, 1u);
            } else {
                if (mpend) {
                    launch_q4_mhc_inject_add(mh_cur, minj_c, d_o_buf, rows, H, hc_count, e->stream);
                    e->cur_launches++;
                    mpend = false;
                }
                float* last_row = mh_cur + static_cast<size_t>(rows - 1u) * hc_flat;
                float* last_alt = mh_alt + static_cast<size_t>(rows - 1u) * hc_flat;
                run_hc_collapse_ex(e, mf, last_row, last_alt, nullptr, nullptr, mpend, e->d_norm, nullptr, 1u);
            }
            if (mtp.d_final_norm != nullptr) {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(1u), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_rmsnorm_rows, e->d_norm, mtp.d_final_norm, e->d_norm, 1u, H, eps, mtp.layer_plus1 ? 1u : 0u);
                e->cur_launches++;
            }
        }
        return true;
    }

    /* ========================================================================
     * Public Lifecycle & Execution API
     * ======================================================================== */

    bool load(
        be_engine* e,
        const TensorStore& ts,
        const JVal* cfg,
        const JVal& root_cfg,
        const std::string& mpath,
        bool is_gguf,
        uint64_t& tot_bytes,
        uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::qwen4;
        using namespace qwen4_rt_detail;

        free_gpu();
        if (!e) return false;

#ifdef BE_HAS_CUBLASLT
        /* BE_QWEN4_STEADY_FP8=1 takes cuBLASLt's first valid FP8 routine instead of the one that
         * happens to time fastest at start. Routines round differently, so the timed choice can
         * give other words after a restart. Off by default. */
        const char* steady = std::getenv("BE_QWEN4_STEADY_FP8");
        e->fp8_pf.tune_plans = !(steady && std::strcmp(steady, "1") == 0);
#endif
        const uint32_t ws = e->opts.tp_world_size;
        const uint32_t rank = e->opts.tp_rank;
        size_t free_at_start = 0u, card_total = 0u;
        cudaMemGetInfo(&free_at_start, &card_total);
        max_seq = e->opts.max_seq_len ? e->opts.max_seq_len : 2048u;

        /* Parse optional jang_config.json / root_cfg MTP policy BEFORE sidecar indexing:
         *   - `mtp.mtp_mode == "disabled"` cleanly skips MTP & `mtp4.safetensors` loading!
         *   - `mtp.recommended_num_drafts` ONLY seeds Rule-0 starting depth (never caps ladder!). */
        bool cfg_allow_mtp = true;
        uint32_t cfg_mtp_rec_drafts = 0u;
        uint32_t cfg_mtp_num_layers = 1u;
        std::string side_base_dir = mpath;
        {
            struct stat mst{};
            if (stat(mpath.c_str(), &mst) == 0 && S_ISREG(mst.st_mode)) {
                const size_t slash = mpath.find_last_of('/');
                side_base_dir = (slash != std::string::npos) ? mpath.substr(0u, slash) : ".";
            }
            auto apply_mtp_cfg = [&](const JVal* root_j) {
                if (!root_j) return;
                if (const JVal* mc = root_j->get("mtp")) {
                    const std::string mm = mc->get_str("mtp_mode");
                    if (!mm.empty()) cfg_allow_mtp = q4_parse_mtp_mode(mm);
                    const int64_t rd = mc->get_i64("recommended_num_drafts", 0);
                    if (rd > 0) cfg_mtp_rec_drafts = static_cast<uint32_t>(rd);
                    const int64_t nl = mc->get_i64("mtp_num_hidden_layers", mc->get_i64("num_hidden_layers", 0));
                    if (nl > 0) cfg_mtp_num_layers = static_cast<uint32_t>(nl);
                }
                const std::string top_mm = root_j->get_str("mtp_mode");
                if (!top_mm.empty()) cfg_allow_mtp = q4_parse_mtp_mode(top_mm);
                const int64_t top_nl = root_j->get_i64("mtp_num_hidden_layers", 0);
                if (top_nl > 0) cfg_mtp_num_layers = static_cast<uint32_t>(top_nl);
            };
            apply_mtp_cfg(&root_cfg);
            if (cfg) apply_mtp_cfg(cfg);
            if (const JVal* jc = root_cfg.get("jang_config")) apply_mtp_cfg(jc);
            std::string jtxt; JVal jv;
            if (read_file_text(side_base_dir + "/jang_config.json", jtxt) && parse_json(jtxt, jv)) {
                apply_mtp_cfg(&jv);
            }
        }
        mtp_rec_drafts_seed = cfg_mtp_rec_drafts;

        /* Optional EXL3 / MTP / Sibling PLE sidecar discovery:
         *   - `ngram_embedding.safetensors`, `ple.safetensors`, and (when MTP enabled and not
         *     already in main `ts`) standalone `mtp4.safetensors` / `mtp.safetensors`
         *   - Hardened sibling `*-ple-*.gguf` / `ple.gguf` preferring `BF16 > F16 > Q8_0`
         *     and ignoring `*-imatrix*.gguf`, `*.part`, `*.tmp`, dotfiles
         *   - `ple/*.safetensors` and `ple/*.gguf` */
        TensorStore side_ts;
        side_ts.use_dio = ts.use_dio;
        {
            auto ends_with_ci = [](const std::string& s, const char* suf) -> bool {
                const std::string lo = q4_ascii_lower(s);
                const size_t n = std::strlen(suf);
                return lo.size() >= n && lo.compare(lo.size() - n, n, suf) == 0;
            };
            auto ts_already_indexed_file = [&](const std::string& full_path) -> bool {
                for (const auto& kv : ts.map) {
                    if (kv.second.file == full_path) return true;
                }
                return false;
            };
            std::set<std::string> side_st_files;
            for (const char* sf : { "ngram_embedding.safetensors", "ple.safetensors" }) {
                const std::string fp = side_base_dir + "/" + sf;
                if (q4_file_exists(fp) && !ts_already_indexed_file(fp)) side_st_files.insert(sf);
            }
            if (cfg_allow_mtp) {
                for (const char* sf : { "mtp4.safetensors", "mtp.safetensors" }) {
                    const std::string fp = side_base_dir + "/" + sf;
                    if (q4_file_exists(fp) && !ts_already_indexed_file(fp)) side_st_files.insert(sf);
                }
            }
            if (!side_st_files.empty()) {
                (void)side_ts.index_safetensors_files(side_base_dir, side_st_files, nullptr);
            }
            /* Scan base dir for sibling `*-ple-*.gguf` / `ple.gguf` (`BF16 > F16 > Q8_0`) */
            if (DIR* dp = opendir(side_base_dir.c_str())) {
                std::vector<std::string> dir_names;
                while (struct dirent* ent = readdir(dp)) {
                    dir_names.emplace_back(ent->d_name);
                }
                closedir(dp);
                const std::vector<std::string> ranked_ple =
                    q4_discover_sibling_ple_ggufs(dir_names, side_base_dir, mpath);
                if (!ranked_ple.empty()) {
                    (void)side_ts.index_gguf_file(ranked_ple[0]);
                }
            }
            /* Scan optional `ple/` subdirectory for `ple/*.safetensors` & `ple/*.gguf` */
            const std::string ple_sub = side_base_dir + "/ple";
            if (DIR* dp = opendir(ple_sub.c_str())) {
                std::set<std::string> sub_st;
                std::vector<std::string> sub_names;
                while (struct dirent* ent = readdir(dp)) {
                    const std::string fn = ent->d_name;
                    if (fn.empty() || fn[0] == '.') continue;
                    sub_names.push_back(fn);
                    if (ends_with_ci(fn, ".safetensors")) sub_st.insert(fn);
                }
                closedir(dp);
                if (!sub_st.empty()) (void)side_ts.index_safetensors_files(ple_sub, sub_st, nullptr);
                const std::vector<std::string> sub_ranked =
                    q4_discover_sibling_ple_ggufs(sub_names, ple_sub, "");
                if (!sub_ranked.empty()) {
                    (void)side_ts.index_gguf_file(sub_ranked[0]);
                } else {
                    for (const auto& fn : sub_names) {
                        const std::string lo = q4_ascii_lower(fn);
                        if (ends_with_ci(fn, ".gguf") && lo.find("imatrix") == std::string::npos) {
                            (void)side_ts.index_gguf_file(ple_sub + "/" + fn);
                        }
                    }
                }
            }
        }

        /* 1. Parse geometry & metadata (GGUF vs Safetensors config.json) */
        std::string arch_str = "qwen4_moe";
        std::string gguf_arch;
        if (is_gguf) {
            auto it_a = ts.gguf_str_kv.find("general.architecture");
            gguf_arch = (it_a != ts.gguf_str_kv.end()) ? it_a->second : "qwen4exp";
            arch_str = "gguf:" + gguf_arch;
            auto gu = [&](const std::string& k, uint64_t def) -> uint64_t {
                auto it = ts.gguf_u64_kv.find(gguf_arch + "." + k);
                return (it != ts.gguf_u64_kv.end() && it->second > 0u) ? it->second : def;
            };
            auto gf = [&](const std::string& k, double def) -> double {
                auto it = ts.gguf_f64_kv.find(gguf_arch + "." + k);
                return (it != ts.gguf_f64_kv.end() && it->second > 0.0) ? it->second : def;
            };
            uint32_t raw_blocks = static_cast<uint32_t>(gu("block_count", kQwen4Layers));
            uint32_t n_nextn    = static_cast<uint32_t>(gu("nextn_predict_layers", 0u));
            L_num = (n_nextn > 0u && raw_blocks > n_nextn) ? (raw_blocks - n_nextn) : raw_blocks;
            /* Fallback: peel trailing GGUF MTP block(s) even if nextn_predict_layers KV was absent */
            while (L_num > 1u && ts.has("blk." + std::to_string(L_num - 1u) + ".nextn.enorm.weight")) {
                --L_num;
            }
            H            = static_cast<uint32_t>(gu("embedding_length", kQwen4HiddenDim));
            Hq           = static_cast<uint32_t>(gu("attention.head_count", kQwen4NumQHeads));
            Hkv          = static_cast<uint32_t>(gu("attention.head_count_kv", 0u));
            if (Hkv == 0u) {
                auto ait = ts.gguf_u64_arr_kv.find(gguf_arch + ".attention.head_count_kv");
                if (ait != ts.gguf_u64_arr_kv.end()) {
                    for (uint64_t v : ait->second) if (v > Hkv) Hkv = static_cast<uint32_t>(v);
                }
            }
            if (Hkv == 0u) Hkv = kQwen4NumKvHeads;
            Hd           = static_cast<uint32_t>(gu("attention.key_length", kQwen4HeadDim));
            rotary_dim   = static_cast<uint32_t>(gu("rope.dimension_count", kQwen4RotaryDim));
            rope_theta   = static_cast<float>(gf("rope.freq_base", kQwen4RopeTheta));
            eps          = static_cast<float>(gf("attention.layer_norm_rms_epsilon", kQwen4RmsEps));
            E            = static_cast<uint32_t>(gu("expert_count", kQwen4NumExperts));
            top_k        = static_cast<uint32_t>(gu("expert_used_count", kQwen4TopK));
            moe_inter    = static_cast<uint32_t>(gu("expert_feed_forward_length", kQwen4MoeInter));
            shared_inter = static_cast<uint32_t>(gu("expert_shared_feed_forward_length", moe_inter));
            hc_count     = static_cast<uint32_t>(gu("hc_count", gu("hyper_connection.stream_count", gu("hyper_connection.count", kQwen4HcStreams))));
            hc_lowrank   = static_cast<uint32_t>(gu("hc_lowrank", gu("hyper_connection.rank", gu("hyper_connection.low_rank", kQwen4HcRank))));
            gdn_conv_k   = static_cast<uint32_t>(gu("ssm.conv_kernel", kQwen4GdnConvK));
            gdn_dk       = static_cast<uint32_t>(gu("ssm.state_size", kQwen4GdnDk));
            gdn_hk       = static_cast<uint32_t>(gu("ssm.group_count", kQwen4GdnHk));
            gdn_hv       = static_cast<uint32_t>(gu("ssm.time_step_rank", kQwen4GdnHv));
            const uint32_t ssm_inner = static_cast<uint32_t>(gu("ssm.inner_size", gdn_hv * kQwen4GdnDv));
            gdn_dv       = (gdn_hv > 0u && ssm_inner >= gdn_hv) ? (ssm_inner / gdn_hv) : kQwen4GdnDv;
            const TensorEntry* emb_te = ts.get("token_embd.weight");
            V = emb_te ? static_cast<uint32_t>(emb_te->shape[0]) : kQwen4VocabSize;
            e->eos_ids.clear();
            for (const char* key : { "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id" }) {
                auto it = ts.gguf_u64_kv.find(key);
                if (it != ts.gguf_u64_kv.end() && it->second < V && it->second <= INT32_MAX) {
                    e->eos_ids.push_back(static_cast<int32_t>(it->second));
                }
            }
            if (e->eos_ids.empty()) e->eos_ids.push_back(kQwen4EosId);
            ple.eos_id = e->eos_ids[0];
        } else {
            const JVal* c = cfg ? cfg : &root_cfg;
            arch_str     = c->get_str("model_type", root_cfg.get_str("model_type", "qwen4_moe"));
            L_num        = static_cast<uint32_t>(c->get_i64("num_hidden_layers", kQwen4Layers));
            H            = static_cast<uint32_t>(c->get_i64("hidden_size", kQwen4HiddenDim));
            Hq           = static_cast<uint32_t>(c->get_i64("num_attention_heads", kQwen4NumQHeads));
            Hkv          = static_cast<uint32_t>(c->get_i64("num_key_value_heads", kQwen4NumKvHeads));
            Hd           = static_cast<uint32_t>(c->get_i64("head_dim", kQwen4HeadDim));
            V            = static_cast<uint32_t>(c->get_i64("vocab_size", kQwen4VocabSize));
            hc_count     = static_cast<uint32_t>(c->get_i64("hc_count", kQwen4HcStreams));
            hc_lowrank   = static_cast<uint32_t>(c->get_i64("hc_lowrank", kQwen4HcRank));
            E            = static_cast<uint32_t>(c->get_i64("num_experts", c->get_i64("num_local_experts", kQwen4NumExperts)));
            top_k        = static_cast<uint32_t>(c->get_i64("num_experts_per_tok", kQwen4TopK));
            moe_inter    = static_cast<uint32_t>(c->get_i64("moe_intermediate_size", kQwen4MoeInter));
            shared_inter = static_cast<uint32_t>(c->get_i64("shared_expert_intermediate_size", moe_inter));
            eps          = static_cast<float>(c->get_f64("rms_norm_eps", kQwen4RmsEps));
            rope_theta   = static_cast<float>(c->get_f64("rope_theta", kQwen4RopeTheta));
            double prf   = c->get_f64("partial_rotary_factor", 0.25);
            if (const JVal* rp = c->get("rope_parameters")) {
                if (rp->has("rope_theta")) rope_theta = static_cast<float>(rp->get_f64("rope_theta", rope_theta));
                if (rp->has("partial_rotary_factor")) prf = rp->get_f64("partial_rotary_factor", prf);
            }
            rotary_dim   = static_cast<uint32_t>(llround(prf * static_cast<double>(Hd)));
            if (rotary_dim == 0u || rotary_dim > Hd) rotary_dim = kQwen4RotaryDim;
            gdn_hk       = static_cast<uint32_t>(c->get_i64("linear_num_key_heads", kQwen4GdnHk));
            gdn_hv       = static_cast<uint32_t>(c->get_i64("linear_num_value_heads", kQwen4GdnHv));
            gdn_dk       = static_cast<uint32_t>(c->get_i64("linear_key_head_dim", kQwen4GdnDk));
            gdn_dv       = static_cast<uint32_t>(c->get_i64("linear_value_head_dim", kQwen4GdnDv));
            gdn_conv_k   = static_cast<uint32_t>(c->get_i64("linear_conv_kernel_dim", kQwen4GdnConvK));
            idx_hq       = static_cast<uint32_t>(c->get_i64("indexer_num_heads", c->get_i64("index_n_heads", kQwen4IdxQHeads)));
            idx_hd       = static_cast<uint32_t>(c->get_i64("indexer_head_dim",  c->get_i64("index_head_dim", kQwen4IdxHeadDim)));
            idx_block_size = static_cast<uint32_t>(c->get_i64("indexer_block_size", kQwen4IdxBlockSize));
            if (idx_block_size == 0u) idx_block_size = kQwen4IdxBlockSize;
            const uint32_t idx_budget = static_cast<uint32_t>(c->get_i64("indexer_budget", kQwen4IdxBudget));
            idx_top_k    = idx_budget / idx_block_size;
            if (idx_top_k == 0u) idx_top_k = kQwen4IdxTopK;

            e->output_mult   = static_cast<float>(c->get_f64("output_multiplier", 1.0));
            e->final_softcap = static_cast<float>(c->get_f64("final_logit_softcapping", 0.0));
            e->embed_scale   = static_cast<float>(c->get_f64("embedding_multiplier", 1.0));
            e->tie_embeddings = c->get_bool("tie_word_embeddings", root_cfg.get_bool("tie_word_embeddings", false));

            std::string gtxt; JVal gcfg;
            if (read_file_text(mpath + "/generation_config.json", gtxt) && parse_json(gtxt, gcfg)) {
                e->eos_ids = read_eos_ids(gcfg, V);
            }
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(*c, V);
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(root_cfg, V);
            if (e->eos_ids.empty()) e->eos_ids.push_back(kQwen4EosId);
            /* The word-table hash uses the text config's own (first) end token, not generation_config.json's stop list */
            const std::vector<int32_t> cfg_eos = read_eos_ids(*c, V);
            ple.eos_id = static_cast<int32_t>(c->get_i64("ple_eos_token_id", cfg_eos.empty() ? e->eos_ids[0] : cfg_eos[0]));
            ple.ngram_size = static_cast<uint32_t>(c->get_i64("ngram_size", kQwen4PleNgramSize));
            ple.heads_per_ngram = static_cast<uint32_t>(c->get_i64("heads_per_ngram", kQwen4PleHeadsPerN));
            ple.ple_dim = static_cast<uint32_t>(c->get_i64("ple_embed_dim", H));
            ple.conv_k = static_cast<uint32_t>(c->get_i64("ple_conv_kernel_size", kQwen4PleConvK));
            ple.image_token_id = static_cast<int32_t>(root_cfg.get_i64("image_token_id", c->get_i64("image_token_id", -1)));
            ple.video_token_id = static_cast<int32_t>(root_cfg.get_i64("video_token_id", c->get_i64("video_token_id", -1)));
        }

        if (hc_count == 0u) hc_count = kQwen4HcStreams;
        hc_flat      = hc_count * H;
        gdn_conv_dim = 2u * gdn_hk * gdn_dk + gdn_hv * gdn_dv;
        gdn_v_dim    = gdn_hv * gdn_dv;
        gdn_tiled_v  = is_gguf ? 1u : 0u;
        attn_scale   = 1.0f / std::sqrt(static_cast<float>(Hd));
        max_idx_blocks = std::max<uint32_t>(1u, (max_seq + idx_block_size - 1u) / idx_block_size);

        /* Universal TP=1/2/3/4 QSA validation & splits (Case A even + Case B replicated-KV e.g. TP=3 {6,5,5}) */
        const auto qsa_sp = q4_tp_qsa_head_split(Hq, Hkv, rank, ws);
        if (!qsa_sp.ok) {
            fprintf(stderr, "[qwen4] TP=%u incompatible with Hq=%u Hkv=%u\n", ws, Hq, Hkv);
            return false;
        }
        const uint32_t kv_parts = qsa_sp.kv_parts;
        const uint32_t kv_rank  = qsa_sp.kv_rank;
        Hq_loc            = qsa_sp.hq_loc;
        Hkv_loc           = qsa_sp.hkv_loc;
        q_head_start      = qsa_sp.q_head_start;
        global_gqa        = qsa_sp.global_gqa;
        qsa_kv_replicated = qsa_sp.kv_replicated;

        ep_start = (E * rank) / ws;
        ep_end   = (E * (rank + 1u)) / ws;
        ep_count = ep_end - ep_start;

        /* 2. Prefix resolution (Safetensors) */
        std::string tpref = "model.";
        std::string hpref = "";
        if (!is_gguf) {
            if (has_any_matrix(ts, "language_model.model.embed_tokens") || ts.has("language_model.model.layers.0.attn_hyper_connection.hc_norm.weight")) {
                tpref = "language_model.model.";
                hpref = has_any_matrix(ts, "language_model.lm_head") ? "language_model." : "";
            } else if (has_any_matrix(ts, "language_model.embed_tokens") || ts.has("language_model.layers.0.attn_hyper_connection.hc_norm.weight")) {
                tpref = "language_model.";
                hpref = has_any_matrix(ts, "language_model.lm_head") ? "language_model." : "";
            } else if (has_any_matrix(ts, "model.language_model.embed_tokens") || ts.has("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight")) {
                tpref = "model.language_model.";
                hpref = has_any_matrix(ts, "lm_head") ? "" : "model.language_model.";
            } else {
                tpref = "model.";
                hpref = has_any_matrix(ts, "lm_head") ? "" : "model.";
            }
        }

        /* 3. Norm +1.0 Convention Matrix (with bulletproof mean auto-verification!) */
        std::string norm_conv;
        if (!is_gguf) {
            if (const JVal* jc = root_cfg.get("jang_config")) {
                norm_conv = jc->get_str("norm_convention");
            }
            if (norm_conv.empty()) {
                std::string jtxt; JVal jv;
                if (read_file_text(mpath + "/jang_config.json", jtxt) && parse_json(jtxt, jv)) {
                    norm_conv = jv.get_str("norm_convention");
                    if (norm_conv.empty()) {
                        if (const JVal* rt = jv.get("runtime")) norm_conv = rt->get_str("norm_convention");
                    }
                }
            }
        }

        bool mtp_pre_default_p1 = false;
        if (is_gguf) {
            trunk_plus1        = false;
            mtp_pre_default_p1 = false;
            mtp.grouped_hnorm  = true;
        } else if (norm_conv == "runtime_plus1_applied") {
            trunk_plus1        = false;
            mtp_pre_default_p1 = true;  /* CRITICAL: mtp.pre_fc_norm_{embedding,hidden} still need +1.0! */
            mtp.grouped_hnorm  = false;
        } else {
            trunk_plus1        = true;  /* Raw HF / EXL3 (+0.0 on linear_attn.norm.weight!) */
            mtp_pre_default_p1 = true;
            mtp.grouped_hnorm  = false;
        }

        /* Auto-verify trunk_plus1 against layers.0.attn_hyper_connection.hc_norm.weight mean! */
        if (!is_gguf) {
            double m0 = 0.0;
            if (q4_tensor_mean(ts, tpref + "layers.0.attn_hyper_connection.hc_norm.weight", m0)) {
                trunk_plus1 = (m0 <= 0.65);
            }
        }

        /* 4. Load Embeddings (GGUF dequant / EXL3 1D row-trellis / Standard Affine/BF16/F16/F32) */
        if (is_gguf) {
            const TensorEntry* emb = ts.get("token_embd.weight");
            if (!emb) { fprintf(stderr, "[qwen4] missing GGUF token_embd.weight\n"); return false; }
            if (emb->dtype.rfind("GGUF_", 0) == 0) {
                std::vector<uint8_t> raw;
                if (!ts.read_tensor_host("token_embd.weight", raw)) return false;
                const size_t rbytes = q4_gguf_row_bytes(emb->dtype, H);
                if (rbytes == 0u || raw.size() < static_cast<size_t>(V) * rbytes) return false;
                std::vector<uint16_t> ebf16(static_cast<size_t>(V) * H);
                const uint32_t nth = std::min<uint32_t>(8u, std::max<uint32_t>(1u, V / 4096u));
                std::vector<std::thread> pool;
                for (uint32_t th = 0u; th < nth; ++th) {
                    pool.emplace_back([&, th]() {
                        std::vector<float> row_f32(H);
                        for (uint32_t r = th; r < V; r += nth) {
                            q4_dequant_gguf_row_host(emb->dtype, raw.data() + static_cast<size_t>(r) * rbytes, H, row_f32.data());
                            uint16_t* dst = ebf16.data() + static_cast<size_t>(r) * H;
                            for (uint32_t c = 0u; c < H; ++c) dst[c] = host_f32_to_bf16(row_f32[c]);
                        }
                    });
                }
                for (auto& t : pool) t.join();
                e->embed_tokens.kind = MAT_BF16;
                e->embed_tokens.N = V;
                e->embed_tokens.K = H;
                e->embed_tokens.bytes = ebf16.size() * 2u;
                cudaMalloc(&e->embed_tokens.d_w, e->embed_tokens.bytes);
                cudaMemcpy(e->embed_tokens.d_w, ebf16.data(), e->embed_tokens.bytes, cudaMemcpyHostToDevice);
                tot_bytes += e->embed_tokens.bytes;
            } else {
                if (!load_matrix(ts, "token_embd", V, H, 0, 0, 1, 0, e->embed_tokens, tot_bytes, false)) return false;
            }
        } else {
            const std::string ep = tpref + "embed_tokens";
            const TensorEntry* pt = ts.get(ep + ".trellis");
            const bool is_1d_row_trellis = (pt != nullptr && !pt->shape.empty() && pt->shape[0] == V);
            if (is_1d_row_trellis) {
                /* EXL3 1D row-trellis embed_tokens (`G=8 x 256`, `mul1` + `H_256` + signs + optional scales) */
                const uint32_t u16_mul = (pt->dtype == "U32" || pt->dtype == "I32") ? 2u : 1u;
                exl3_emb.V = V;
                exl3_emb.H = H;
                uint32_t wpg = 0u;
                if (pt->shape.size() == 3u) {
                    exl3_emb.num_groups    = static_cast<uint32_t>(pt->shape[1]);
                    wpg                    = static_cast<uint32_t>(pt->shape[2]) * u16_mul;
                    exl3_emb.group_size    = H / exl3_emb.num_groups;
                    exl3_emb.words_per_row = exl3_emb.num_groups * wpg;
                } else if (pt->shape.size() == 2u) {
                    exl3_emb.words_per_row = static_cast<uint32_t>(pt->shape[1]) * u16_mul;
                    exl3_emb.group_size    = ((H % 256u) == 0u) ? 256u : 128u;
                    exl3_emb.num_groups    = H / exl3_emb.group_size;
                    wpg                    = exl3_emb.words_per_row / exl3_emb.num_groups;
                } else {
                    fprintf(stderr, "[qwen4] unsupported EXL3 1D embed trellis shape\n");
                    return false;
                }
                const uint32_t g_div16 = exl3_emb.group_size >> 4u;
                if (g_div16 > 0u && wpg > 1u && ((wpg - 1u) % g_div16) == 0u && (wpg % g_div16) != 0u) {
                    /* Inline-scale circular mul1 row-trellis (e.g. wpg=97 -> 1 F16 scale + 16*6 stream words) */
                    exl3_emb.bit_order = 2u;
                    exl3_emb.bits2     = ((wpg - 1u) * 32u) / exl3_emb.group_size;
                } else {
                    exl3_emb.bit_order = 0u;
                    exl3_emb.bits2     = (wpg * 32u) / exl3_emb.group_size;
                }
                exl3_emb.variant = ts.has(ep + ".mcg") ? 1u : (ts.has(ep + ".qtip") ? 0u : 2u);
                std::vector<uint8_t> rtr;
                if (!ts.read_tensor_host(ep + ".trellis", rtr)) return false;
                const size_t need_tr_bytes = static_cast<size_t>(V) * exl3_emb.words_per_row * sizeof(uint16_t);
                if (rtr.size() < need_tr_bytes) return false;
                exl3_emb.trellis.resize(static_cast<size_t>(V) * exl3_emb.words_per_row);
                memcpy(exl3_emb.trellis.data(), rtr.data(), need_tr_bytes);
                tot_bytes += need_tr_bytes;

                /* Optional per-group or per-row scales */
                for (const char* sn : { ".scales", ".group_scales", ".row_scales", ".scale" }) {
                    if (const TensorEntry* ps = ts.get(ep + sn)) {
                        std::vector<uint8_t> rs;
                        if (ts.read_tensor_host(ep + sn, rs)) {
                            uint64_t ne = 1u; for (uint64_t d : ps->shape) ne *= d;
                            exl3_emb.group_scales.resize(static_cast<size_t>(V) * exl3_emb.num_groups, 1.0f);
                            if (ne == static_cast<uint64_t>(V) * exl3_emb.num_groups) {
                                for (size_t i = 0u; i < exl3_emb.group_scales.size(); ++i) {
                                    exl3_emb.group_scales[i] = host_elem_to_f32(rs.data(), ps->dtype, i);
                                }
                            } else if (ne == V) {
                                for (uint32_t r = 0u; r < V; ++r) {
                                    const float sv = host_elem_to_f32(rs.data(), ps->dtype, r);
                                    for (uint32_t g = 0u; g < exl3_emb.num_groups; ++g) {
                                        exl3_emb.group_scales[static_cast<size_t>(r) * exl3_emb.num_groups + g] = sv;
                                    }
                                }
                            }
                        }
                        break;
                    }
                }
                /* Optional diagonal signs / suh / su */
                for (const char* sgn : { ".signs", ".suh", ".su", ".svh", ".sv" }) {
                    if (const TensorEntry* pg = ts.get(ep + sgn)) {
                        std::vector<uint8_t> rg;
                        if (ts.read_tensor_host(ep + sgn, rg)) {
                            uint64_t ne = 1u; for (uint64_t d : pg->shape) ne *= d;
                            if ((pg->dtype == "F32" || pg->dtype == "BF16" || pg->dtype == "F16") && ne == H) {
                                exl3_emb.signs_f32.resize(H);
                                for (uint32_t d = 0u; d < H; ++d) exl3_emb.signs_f32[d] = host_elem_to_f32(rg.data(), pg->dtype, d);
                            } else if ((pg->dtype == "I16" || pg->dtype == "U16") && ne == H / 16u) {
                                exl3_emb.signs_bits.resize(H / 16u);
                                memcpy(exl3_emb.signs_bits.data(), rg.data(), (H / 16u) * sizeof(uint16_t));
                            } else if ((pg->dtype == "I8" || pg->dtype == "U8") && ne == H) {
                                exl3_emb.signs_f32.resize(H);
                                const int8_t* p8 = reinterpret_cast<const int8_t*>(rg.data());
                                for (uint32_t d = 0u; d < H; ++d) exl3_emb.signs_f32[d] = (p8[d] < 0) ? -1.0f : 1.0f;
                            }
                        }
                        break;
                    }
                }
                exl3_emb.active = true;
                /* Upload 1D row-trellis embed table to GPU for in-graph `k_q4_exl3_embed_lookup_pdl` (`e->can_graph_decode = true`!) */
                if (!exl3_emb.trellis.empty() && exl3_emb.group_size <= 256u) {
                    const size_t tb = exl3_emb.trellis.size() * sizeof(uint16_t);
                    bool g_ok = (cudaMalloc(&exl3_emb.d_trellis, tb) == cudaSuccess);
                    if (g_ok) cudaMemcpy(exl3_emb.d_trellis, exl3_emb.trellis.data(), tb, cudaMemcpyHostToDevice);
                    if (g_ok && !exl3_emb.group_scales.empty()) {
                        const size_t sb = exl3_emb.group_scales.size() * sizeof(float);
                        g_ok = (cudaMalloc(&exl3_emb.d_group_scales, sb) == cudaSuccess);
                        if (g_ok) cudaMemcpy(exl3_emb.d_group_scales, exl3_emb.group_scales.data(), sb, cudaMemcpyHostToDevice);
                    }
                    if (g_ok && !exl3_emb.signs_f32.empty()) {
                        const size_t fb = exl3_emb.signs_f32.size() * sizeof(float);
                        g_ok = (cudaMalloc(&exl3_emb.d_signs_f32, fb) == cudaSuccess);
                        if (g_ok) cudaMemcpy(exl3_emb.d_signs_f32, exl3_emb.signs_f32.data(), fb, cudaMemcpyHostToDevice);
                    }
                    if (g_ok && !exl3_emb.signs_bits.empty()) {
                        const size_t bb = exl3_emb.signs_bits.size() * sizeof(uint16_t);
                        g_ok = (cudaMalloc(&exl3_emb.d_signs_bits, bb) == cudaSuccess);
                        if (g_ok) cudaMemcpy(exl3_emb.d_signs_bits, exl3_emb.signs_bits.data(), bb, cudaMemcpyHostToDevice);
                    }
                    if (g_ok) {
                        exl3_emb.gpu_ready = true;
                        if (!e->tie_embeddings) {
                            exl3_emb.trellis.clear(); exl3_emb.trellis.shrink_to_fit();
                            exl3_emb.group_scales.clear(); exl3_emb.group_scales.shrink_to_fit();
                            exl3_emb.signs_f32.clear(); exl3_emb.signs_f32.shrink_to_fit();
                            exl3_emb.signs_bits.clear(); exl3_emb.signs_bits.shrink_to_fit();
                        }
                    } else {
                        if (exl3_emb.d_trellis)      { cudaFree(exl3_emb.d_trellis);      exl3_emb.d_trellis      = nullptr; }
                        if (exl3_emb.d_group_scales) { cudaFree(exl3_emb.d_group_scales); exl3_emb.d_group_scales = nullptr; }
                        if (exl3_emb.d_signs_f32)    { cudaFree(exl3_emb.d_signs_f32);    exl3_emb.d_signs_f32    = nullptr; }
                        if (exl3_emb.d_signs_bits)   { cudaFree(exl3_emb.d_signs_bits);   exl3_emb.d_signs_bits   = nullptr; }
                    }
                }
            } else {
                if (!load_matrix(ts, ep, V, H, 0, 0, 1, 0, e->embed_tokens, tot_bytes, false)) {
                    fprintf(stderr, "[qwen4] failed to load embed_tokens at %s\n", ep.c_str());
                    return false;
                }
            }
        }

        /* 5. Load LM Head (Universal TP=1/2/3/4 Uneven Block-16 cyclic sharding when ws > 1 and not EXL3 trellis) */
        if (is_gguf) {
            if (ts.has("output.weight")) {
                if (!qwen4_rt_detail::q4_load_lm_head_b16(
                        ts, "output", V, H, rank, ws, e->lm_head, e->lm_head_sharded_b16, tot_bytes)) {
                    fprintf(stderr, "[qwen4] failed to load GGUF output.weight\n");
                    return false;
                }
                e->tie_embeddings = false;
            } else {
                e->tie_embeddings = true;
            }
        } else {
            const std::string lmp = hpref + "lm_head";
            if (!e->tie_embeddings && has_any_matrix(ts, lmp)) {
                if (!qwen4_rt_detail::q4_load_lm_head_b16(
                        ts, lmp, V, H, rank, ws, e->lm_head, e->lm_head_sharded_b16, tot_bytes)) {
                    fprintf(stderr, "[qwen4] failed to load lm_head at %s\n", lmp.c_str());
                    return false;
                }
                q4_precompute_affine_sw(e->lm_head, e->stream);
            } else {
                e->tie_embeddings = true;
            }
        }

        /* Safeguard: if an EXL3 1D row-trellis checkpoint ever uses tied embeddings, materialize BF16 for lm_head */
        if (exl3_emb.active && e->tie_embeddings && e->embed_tokens.kind == MAT_NONE) {
            std::vector<uint16_t> ebf16(static_cast<size_t>(V) * H);
            const uint32_t nth = std::min<uint32_t>(8u, std::max<uint32_t>(1u, V / 4096u));
            std::vector<std::thread> pool;
            for (uint32_t th = 0u; th < nth; ++th) {
                pool.emplace_back([&, th]() {
                    std::vector<float> row_f32(H);
                    for (uint32_t r = th; r < V; r += nth) {
                        const uint16_t* row_pk = exl3_emb.trellis.data() + static_cast<size_t>(r) * exl3_emb.words_per_row;
                        const float* gsc = exl3_emb.group_scales.empty()
                            ? nullptr : (exl3_emb.group_scales.data() + static_cast<size_t>(r) * exl3_emb.num_groups);
                        const float* sf32 = exl3_emb.signs_f32.empty() ? nullptr : exl3_emb.signs_f32.data();
                        const uint16_t* sbits = exl3_emb.signs_bits.empty() ? nullptr : exl3_emb.signs_bits.data();
                        bloodengine::spark::qwen4::q4_exl3_dequant_row_trellis_1d(
                            row_pk, exl3_emb.num_groups, exl3_emb.group_size, exl3_emb.bits2,
                            exl3_emb.variant, 1u, gsc, sf32, sbits, nullptr, row_f32.data(), exl3_emb.bit_order);
                        uint16_t* dst = ebf16.data() + static_cast<size_t>(r) * H;
                        for (uint32_t c = 0u; c < H; ++c) dst[c] = host_f32_to_bf16(row_f32[c]);
                    }
                });
            }
            for (auto& t : pool) t.join();
            e->embed_tokens.kind = MAT_BF16;
            e->embed_tokens.N = V;
            e->embed_tokens.K = H;
            e->embed_tokens.bytes = ebf16.size() * 2u;
            cudaMalloc(&e->embed_tokens.d_w, e->embed_tokens.bytes);
            cudaMemcpy(e->embed_tokens.d_w, ebf16.data(), e->embed_tokens.bytes, cudaMemcpyHostToDevice);
            tot_bytes += e->embed_tokens.bytes;
            exl3_emb.clear();
        }

        /* Helper: load an mHC block (GGUF or Safetensors, with optional fused down_inject) */
        auto load_hc_block = [&](const TensorStore& m_ts, const TensorStore& s_ts,
                                 const std::vector<std::string>& norm_names,
                                 const std::vector<std::string>& down_inj_names,
                                 const std::vector<std::string>& down_names,
                                 const std::vector<std::string>& up_names,
                                 const std::vector<std::string>& inj_names,
                                 bool has_inject, bool unit_off, HcBlock& out) -> bool {
            /* Match norm tensor whose element count equals hc_flat so a [H] output_norm.weight never shadows [hc_flat] */
            const TensorStore* norm_ts = nullptr;
            std::string norm_hit;
            for (const auto& nm : norm_names) {
                for (const TensorStore* cand_ts : { &m_ts, &s_ts }) {
                    if (const TensorEntry* te = cand_ts->get(nm)) {
                        uint64_t ne = 1u;
                        for (uint64_t d : te->shape) ne *= d;
                        if (ne == hc_flat) {
                            norm_ts = cand_ts;
                            norm_hit = nm;
                            break;
                        }
                    }
                }
                if (norm_ts != nullptr) break;
            }
            uint32_t nlen = 0u;
            if (norm_ts == nullptr || !load_vec_f32(*norm_ts, norm_hit, &out.d_norm, &nlen, &tot_bytes) || nlen != hc_flat) {
                if (out.d_norm) { cudaFree(out.d_norm); out.d_norm = nullptr; }
                return false;
            }
            const TensorStore* dt_ts = nullptr;
            std::string dp;
            if (!down_inj_names.empty() && q4_find_matrix(m_ts, s_ts, down_inj_names, &dt_ts, dp)) {
                const uint32_t tot_r = q4_matrix_rows_hint(*dt_ts, dp, hc_lowrank + (has_inject ? hc_count : 0u));
                const uint32_t lr = (has_inject && tot_r > hc_count) ? (tot_r - hc_count) : hc_lowrank;
                out.lowrank = lr;
                if (!load_matrix(*dt_ts, dp, lr, hc_flat, 0, 0, 1, 0, out.down, tot_bytes, false, 0u)) return false;
                if (has_inject) {
                    if (!load_matrix(*dt_ts, dp, hc_count, hc_flat, 0, 0, 1, 0, out.inject, tot_bytes, false, lr)) return false;
                }
            } else {
                if (!q4_find_matrix(m_ts, s_ts, down_names, &dt_ts, dp)) return false;
                const uint32_t lr = q4_matrix_rows_hint(*dt_ts, dp, hc_lowrank);
                out.lowrank = lr;
                if (!load_matrix(*dt_ts, dp, lr, hc_flat, 0, 0, 1, 0, out.down, tot_bytes, false)) return false;
                if (has_inject) {
                    const TensorStore* it_ts = nullptr; std::string ip;
                    if (!q4_find_matrix(m_ts, s_ts, inj_names, &it_ts, ip)) return false;
                    if (!load_matrix(*it_ts, ip, hc_count, hc_flat, 0, 0, 1, 0, out.inject, tot_bytes, false)) return false;
                }
            }
            const TensorStore* ut_ts = nullptr; std::string up_p;
            if (!q4_find_matrix(m_ts, s_ts, up_names, &ut_ts, up_p)) return false;
            if (!load_matrix(*ut_ts, up_p, hc_flat, out.lowrank, 0, 0, 1, 0, out.up, tot_bytes, false)) return false;

            const bool allow_hc_dense_repack = !e->exact_prefill_parity;
            (void)qwen4_rt_detail::q4_convert_hc_mat_to_affine8_g32(out.down, e->stream, tot_bytes, allow_hc_dense_repack);
            (void)qwen4_rt_detail::q4_convert_hc_mat_to_affine8_g32(out.up,   e->stream, tot_bytes, allow_hc_dense_repack);
            if (has_inject) {
                (void)qwen4_rt_detail::q4_convert_hc_mat_to_affine8_g32(out.inject, e->stream, tot_bytes, false);
            }
            q4_precompute_affine_sw(out.down, e->stream);
            q4_precompute_affine_sw(out.up, e->stream);
            if (has_inject) {
                q4_precompute_affine_sw(out.inject, e->stream);
                bloodengine::spark::qwen4::Qwen4HcWeightKind dummy_ik{};
                const bool is_aff_inj = (out.inject.kind == MAT_JANG_AFFINE && out.inject.d_w &&
                                         out.inject.d_s && out.inject.d_b && out.inject.gs > 0u);
                if (H == 2048u && hc_count == 4u && out.inject.N == 4u && out.inject.K == 8192u &&
                    (is_aff_inj || !q4_hc_mat_ok(out.inject, dummy_ik))) {
                    const bool is_q8   = (out.inject.kind == MAT_GGUF_Q8_0);
                    const bool is_q4k  = (out.inject.kind == MAT_GGUF_Q4_K);
                    const bool is_exl3 = (out.inject.kind == MAT_EXL3 && out.inject.d_w &&
                                          out.inject.exl3_n_pad >= 4u && (out.inject.exl3_n_pad & 127u) == 0u);
                    if (is_aff_inj || is_q8 || is_q4k || is_exl3) {
                        const size_t ib = static_cast<size_t>(4u) * 8192u * sizeof(__nv_bfloat16);
                        if (cudaMalloc(&out.d_inj_bf16, ib) == cudaSuccess) {
                            if (is_aff_inj) {
                                bloodengine::spark::qwen4::k_q4_dequant_affine_to_bf16_pdl<<<dim3(32u, 4u), 256, 0, e->stream>>>(
                                    reinterpret_cast<const uint32_t*>(out.inject.d_w),
                                    reinterpret_cast<const __nv_bfloat16*>(out.inject.d_s),
                                    reinterpret_cast<const __nv_bfloat16*>(out.inject.d_b),
                                    out.d_inj_bf16, 4u, 8192u, out.inject.bits, out.inject.gs, out.inject.wpr);
                            } else if (is_q8) {
                                bloodengine::spark::qwen4::k_q4_dequant_q8_0_to_bf16_pdl<<<dim3(32u, 4u), 256, 0, e->stream>>>(
                                    reinterpret_cast<const uint8_t*>(out.inject.d_w), out.d_inj_bf16, 4u, 8192u);
                            } else if (is_q4k) {
                                bloodengine::spark::qwen4::k_q4_dequant_q4_k_to_bf16_pdl<<<dim3(32u, 4u), 256, 0, e->stream>>>(
                                    reinterpret_cast<const uint8_t*>(out.inject.d_w), out.d_inj_bf16, 4u, 8192u);
                            } else {
                                bloodengine::spark::exl3::launch_exl3_decode_tile_bf16(
                                    reinterpret_cast<const uint16_t*>(out.inject.d_w),
                                    out.inject.d_exl3_su, out.inject.d_exl3_sv, out.d_inj_bf16,
                                    out.inject.exl3_n_pad, out.inject.K, 0u, 4u,
                                    out.inject.bits, out.inject.exl3_variant, e->stream, true);
                            }
                            tot_bytes += ib;
                        }
                    }
                }
            }
            out.unit_offset = unit_off;
            out.active = true;
            return true;
        };

        auto load_hc_st = [&](const TensorStore& m_ts, const TensorStore& s_ts,
                              const std::string& hp, bool has_inject, bool unit_off, HcBlock& out) -> bool {
            return load_hc_block(
                m_ts, s_ts,
                { hp + ".hc_norm.weight" },
                { hp + ".input_mix_down_inject" },
                { hp + ".input_mix_weight_down", hp + ".input_mix_down" },
                { hp + ".input_mix_weight_up",   hp + ".input_mix_up" },
                { hp + ".block_inject_weight",   hp + ".block_inject" },
                has_inject, unit_off, out);
        };

        /* 6. Final Hyper-Connection Mixer + Optional Final Norm */
        if (is_gguf) {
            std::vector<std::string> fin_norm_names = {
                "hc_head_norm.weight", "output_hc_head_norm.weight",
                "output_hc_norm.weight", "hc_output_norm.weight",
                "hc_final_norm.weight", "final_hc_norm.weight",
                "hc_mixer_norm.weight", "hc_mixer.hc_norm.weight", "hc_mixer.norm.weight",
                "output_hc.hc_norm.weight", "output_hc.norm.weight", "output.hc_norm.weight",
                "hyper_connection_mixer.hc_norm.weight", "model.hyper_connection_mixer.hc_norm.weight",
                "hc_norm.weight", "output_norm.weight"
            };
            std::vector<std::string> fin_down_names = {
                "hc_head_down", "output_hc_head_down",
                "output_hc_down", "output_hc_mix_down", "output_hc_in_down", "output_hc_input_down",
                "hc_output_down", "hc_final_down", "final_hc_down",
                "hc_mixer_down", "hc_mixer_in_down", "hc_mixer.down", "hc_mixer.input_mix_weight_down",
                "output_hc.down", "output.hc_down",
                "hyper_connection_mixer.input_mix_weight_down", "model.hyper_connection_mixer.input_mix_weight_down",
                "hc_down"
            };
            std::vector<std::string> fin_up_names = {
                "hc_head_up", "output_hc_head_up",
                "output_hc_up", "output_hc_mix_up", "output_hc_in_up", "output_hc_input_up",
                "hc_output_up", "hc_final_up", "final_hc_up",
                "hc_mixer_up", "hc_mixer_in_up", "hc_mixer.up", "hc_mixer.input_mix_weight_up",
                "output_hc.up", "output.hc_up",
                "hyper_connection_mixer.input_mix_weight_up", "model.hyper_connection_mixer.input_mix_weight_up",
                "hc_up"
            };
            /* Dynamic fallback scan over non-blk GGUF tensors matching `*hc*`/`*hyper_connection*` with exact shapes */
            auto strip_weight_sfx = [](const std::string& s) -> std::string {
                return (s.size() > 7u && s.compare(s.size() - 7u, 7u, ".weight") == 0) ? s.substr(0, s.size() - 7u) : s;
            };
            for (const auto& kv : ts.map) {
                const std::string& tn = kv.first;
                if (tn.rfind("blk.", 0) == 0) continue;
                const bool is_hc_name = (tn.find("hc") != std::string::npos) ||
                                        (tn.find("hyper_connection") != std::string::npos);
                if (!is_hc_name) continue;
                const TensorEntry& te = kv.second;
                if (te.shape.size() == 1u && te.shape[0] == hc_flat && tn.find("norm") != std::string::npos) {
                    fin_norm_names.push_back(tn);
                } else if (te.shape.size() == 2u) {
                    if (te.shape[1] == hc_flat && te.shape[0] <= hc_flat && tn.find("down") != std::string::npos) {
                        fin_down_names.push_back(strip_weight_sfx(tn));
                    } else if (te.shape[0] == hc_flat && te.shape[1] <= hc_flat && tn.find("up") != std::string::npos) {
                        fin_up_names.push_back(strip_weight_sfx(tn));
                    }
                }
            }
            if (!load_hc_block(ts, side_ts, fin_norm_names, {}, fin_down_names, fin_up_names,
                               {}, false, false, hc_final)) {
                fprintf(stderr, "[qwen4] failed to load GGUF final hyper_connection_mixer (hc_flat=%u); non-blk tensors:", hc_flat);
                int printed = 0;
                for (const auto& kv : ts.map) {
                    if (kv.first.rfind("blk.", 0) == 0) continue;
                    if (++printed <= 24) fprintf(stderr, " %s", kv.first.c_str());
                }
                fprintf(stderr, "\n");
                return false;
            }
            /* Only load separate output_norm if it is [H] (not [hc_flat] which is hc_final's hc_norm!) */
            if (const TensorEntry* on = ts.get("output_norm.weight")) {
                uint64_t ne = 1u; for (uint64_t d : on->shape) ne *= d;
                if (ne == H) load_vec_f32(ts, "output_norm.weight", &d_final_norm, nullptr, &tot_bytes);
            }
        } else {
            if (!load_hc_st(ts, side_ts, tpref + "hyper_connection_mixer", false, trunk_plus1, hc_final)) {
                fprintf(stderr, "[qwen4] failed to load %shyper_connection_mixer\n", tpref.c_str());
                return false;
            }
            if (const TensorEntry* fn = ts.get(tpref + "norm.weight")) {
                uint64_t ne = 1u; for (uint64_t d : fn->shape) ne *= d;
                if (ne == H) load_vec_f32(ts, tpref + "norm.weight", &d_final_norm, nullptr, &tot_bytes);
            }
        }

        /* GGUF experts that don't fit on the card go to pinned RAM, with a cache in card memory. */
        uint64_t cached_expert_bytes = 0u;
        if (is_gguf && ws == 1u && !e->roce && ep_start == 0u && ep_count == E && E <= 512u) {
            const char* mode = std::getenv("BE_EXPERT_OFFLOAD");
            const std::string m = mode ? mode : "auto";
            uint64_t file_bytes = 0u, expert_bytes = 0u;
            for (const auto& kv : ts.map) {
                if (kv.first.find("per_layer_token_embd") != std::string::npos ||
                    kv.first.find("ple_ngram") != std::string::npos) continue;
                file_bytes += kv.second.byte_len;
                if (kv.first.find("_exps.weight") != std::string::npos) expert_bytes += kv.second.byte_len;
            }
            int dev = 0, integrated = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
            const bool too_big = !integrated && file_bytes + (1ull << 30) > free_at_start;
            if (expert_bytes != 0u && (m == "ram" || (m != "off" && m != "ssd" && too_big))) {
                const uint64_t avail = host_avail_bytes();
                if (!experts_fit_in_ram(expert_bytes, avail)) {
                    fprintf(stderr, "[qwen4] keeping this model's experts in normal memory takes %.1f GB plus %.1f GB to spare; %.1f GB is free\n",
                            static_cast<double>(expert_bytes) / 1e9, static_cast<double>(kExpertRamSpare) / 1e9, static_cast<double>(avail) / 1e9);
                    if (m != "ram") {
                        fprintf(stderr, "[qwen4] close other programs or use a smaller version of the model; --expert-offload ram tries it anyway\n");
                        return false;
                    }
                }
                if (!expert_cache.init(L_num + 8u, E)) {
                    fprintf(stderr, "[qwen4] no memory for the expert cache's tables\n");
                    return false;
                }
            }
        }
        bool expert_ram_ok = true;
        /* Puts one layer's experts in the cache. False: load them the usual way, unless expert_ram_ok is false. */
        auto cache_layer_experts = [&](const TensorStore& m_ts, const std::string& lp, uint32_t ci, Layer& ly) -> bool {
            using namespace bloodengine::spark::gguf_moe;
            if (!expert_cache.active()) return false;
            const char* names[3] = { ".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight" };
            const uint32_t rows[3] = { moe_inter, moe_inter, H }, cols[3] = { H, H, moe_inter };
            GgufMoeProj* proj[3] = { &ly.gmoe_gate, &ly.gmoe_up, &ly.gmoe_down };
            const TensorEntry* te[3] = {};
            GgufMoeCodecId codec[3] = {};
            size_t bytes[3] = {};
            for (uint32_t p = 0u; p < 3u; ++p) {
                te[p] = m_ts.get(lp + names[p]);
                size_t rb = 0u;
                if (!te[p] || !qwen4_rt_detail::q4_gguf_dtype_to_gmoe_codec(te[p]->dtype, cols[p], codec[p], rb)) return false;
                bytes[p] = rb * rows[p];
                if (te[p]->byte_len != bytes[p] * E) return false;
            }
            uint8_t* host[3] = {};
            if (!expert_cache.alloc_layer(ci, bytes, host)) {
                fprintf(stderr, "[qwen4] the computer gave no more pinned memory for experts after %.1f GB: %s\n",
                        static_cast<double>(expert_cache.host_bytes()) / 1e9,
                        ci >= L_num ? "drafting stays off" : "the model can't be loaded");
                expert_ram_ok = false;
                return false;
            }
            for (uint32_t p = 0u; p < 3u; ++p) {
                m_ts.read_named(lp + names[p], 0u, host[p], te[p]->byte_len);
                *proj[p] = GgufMoeProj{ nullptr, bytes[p], E, rows[p], cols[p], codec[p], expert_cache.table(ci, p) };
                cached_expert_bytes += te[p]->byte_len;
            }
            ly.d_expert_hist = expert_cache.hist(ci);
            ly.cache_layer = ci;
            ly.use_gguf_moe = true;
            return true;
        };

        /* 7. Layer Loader Helper (shared by Trunk 0..39 and MTP Layer 0) */
        const JVal* lt_arr = (!is_gguf && cfg) ? cfg->get("layer_types") : nullptr;

        /* Universal TP=2/3/4 GDN head sharding plan (probed across all GDN layers for codec alignment).
         * Keeps TP=1 100% bit-exact zero-overhead while eliminating W× GDN weight, conv/SSM state,
         * presnap/replay/tree buffer, and SSD prefix duplication on 2x/3x/4x Sparks! */
        gdn_hk_global = gdn_hk;
        gdn_hv_global = gdn_hv;
        gdn_hk_start  = 0u;
        gdn_hv_start  = 0u;
        gdn_sharded   = false;
        if (ws > 1u && gdn_hk_global >= ws && (gdn_hv_global % gdn_hk_global) == 0u) {
            uint32_t max_o_al = 1u;
            uint32_t max_r_al = 1u;
            const uint32_t gdn_v_full = gdn_hv_global * gdn_dv;
            for (uint32_t li = 0u; li < L_num; ++li) {
                const std::string lp = is_gguf ? ("blk." + std::to_string(li)) : (tpref + "layers." + std::to_string(li));
                bool is_qsa_l = false;
                if (is_gguf) {
                    is_qsa_l = has_any_matrix(ts, lp + ".attn_q") && !has_any_matrix(ts, lp + ".ssm_out");
                } else {
                    std::string ltype = (lt_arr && li < lt_arr->arr.size()) ? lt_arr->arr[li].str : "";
                    if (ltype == "full_attention") is_qsa_l = true;
                    else if (ltype == "linear_attention") is_qsa_l = false;
                    else is_qsa_l = has_any_matrix(ts, lp + ".self_attn.q_proj") || is_qwen4_qsa_layer(li);
                }
                if (is_qsa_l) continue;
                const TensorStore* tp_o = nullptr; std::string nm_o;
                if (is_gguf) {
                    if (q4_find_matrix(ts, side_ts, { lp + ".ssm_out" }, &tp_o, nm_o)) {
                        max_o_al = be_lcm_u32(max_o_al, q4_matrix_col_shard_align(*tp_o, nm_o, gdn_v_full));
                    }
                    if (q4_find_matrix(ts, side_ts, { lp + ".attn_qkv_gate", lp + ".attn_qkv", lp + ".ssm_in" }, &tp_o, nm_o)) {
                        max_r_al = be_lcm_u32(max_r_al, be_matrix_row_align(*tp_o, nm_o));
                    }
                    if (q4_find_matrix(ts, side_ts, { lp + ".attn_gate", lp + ".ssm_z" }, &tp_o, nm_o)) {
                        max_r_al = be_lcm_u32(max_r_al, be_matrix_row_align(*tp_o, nm_o));
                    }
                } else {
                    const std::string gp = lp + ".linear_attn";
                    if (q4_find_matrix(ts, side_ts, { gp + ".out_proj" }, &tp_o, nm_o)) {
                        max_o_al = be_lcm_u32(max_o_al, q4_matrix_col_shard_align(*tp_o, nm_o, gdn_v_full));
                    }
                    if (q4_find_matrix(ts, side_ts, { gp + ".in_proj_qkv" }, &tp_o, nm_o)) {
                        max_r_al = be_lcm_u32(max_r_al, be_matrix_row_align(*tp_o, nm_o));
                    }
                    if (q4_find_matrix(ts, side_ts, { gp + ".in_proj_z" }, &tp_o, nm_o)) {
                        max_r_al = be_lcm_u32(max_r_al, be_matrix_row_align(*tp_o, nm_o));
                    }
                }
            }
            const auto gdn_sp = q4_tp_gdn_head_split(
                gdn_hk_global, gdn_hv_global, gdn_dk, gdn_dv, rank, ws, max_o_al, max_r_al, gdn_tiled_v);
            if (gdn_sp.ok && gdn_sp.sharded) {
                gdn_sharded  = true;
                gdn_hk_start = gdn_sp.hk_start;
                gdn_hv_start = gdn_sp.hv_start;
                gdn_hk       = gdn_sp.hk_loc;
                gdn_hv       = gdn_sp.hv_loc;
                gdn_conv_dim = 2u * gdn_hk * gdn_dk + gdn_hv * gdn_dv;
                gdn_v_dim    = gdn_hv * gdn_dv;
            }
        }

        auto load_one_layer = [&](const TensorStore& m_ts, const TensorStore& s_ts,
                                  uint32_t li, const std::string& lp, bool is_mtp_ly,
                                  bool norm_p1, Layer& ly) -> bool {
            /* Determine QSA vs GDN */
            if (is_mtp_ly) {
                ly.is_qsa = true;
            } else if (is_gguf) {
                ly.is_qsa = has_any_matrix(m_ts, lp + ".attn_q") && !has_any_matrix(m_ts, lp + ".ssm_out");
            } else {
                std::string ltype = (lt_arr && li < lt_arr->arr.size()) ? lt_arr->arr[li].str : "";
                if (ltype == "full_attention") ly.is_qsa = true;
                else if (ltype == "linear_attention") ly.is_qsa = false;
                else ly.is_qsa = has_any_matrix(m_ts, lp + ".self_attn.q_proj") || is_qwen4_qsa_layer(li);
            }

            /* Load Attn & MLP mHC blocks */
            if (is_gguf) {
                const bool ok_a = load_hc_block(
                    m_ts, s_ts,
                    { lp + ".attn_hc_norm.weight", lp + ".hc_attn_norm.weight", lp + ".attn_hc.hc_norm.weight",
                      lp + ".attn_norm.weight" },
                    { lp + ".attn_hc_down_inject", lp + ".attn_hc_mix_down_inject", lp + ".hc_attn_down_inject" },
                    { lp + ".attn_hc_down", lp + ".attn_hc_mix_down", lp + ".attn_hc_in_down",
                      lp + ".attn_hc_input_down", lp + ".attn_hc.down", lp + ".hc_attn_down",
                      lp + ".hc_attn_in_down", lp + ".attn_hyper_connection.input_mix_weight_down" },
                    { lp + ".attn_hc_up", lp + ".attn_hc_mix_up", lp + ".attn_hc_in_up",
                      lp + ".attn_hc_input_up", lp + ".attn_hc.up", lp + ".hc_attn_up",
                      lp + ".hc_attn_in_up", lp + ".attn_hyper_connection.input_mix_weight_up" },
                    { lp + ".attn_hc_inject", lp + ".attn_hc_out", lp + ".attn_hc_block_inject",
                      lp + ".attn_hc.inject", lp + ".hc_attn_inject", lp + ".hc_attn_out",
                      lp + ".attn_hyper_connection.block_inject_weight" },
                    true, false, ly.hc_attn);
                const bool ok_m = load_hc_block(
                    m_ts, s_ts,
                    { lp + ".ffn_hc_norm.weight", lp + ".mlp_hc_norm.weight", lp + ".hc_ffn_norm.weight",
                      lp + ".hc_mlp_norm.weight", lp + ".ffn_hc.hc_norm.weight", lp + ".ffn_norm.weight" },
                    { lp + ".ffn_hc_down_inject", lp + ".mlp_hc_down_inject", lp + ".hc_ffn_down_inject",
                      lp + ".hc_mlp_down_inject" },
                    { lp + ".ffn_hc_down", lp + ".ffn_hc_mix_down", lp + ".ffn_hc_in_down",
                      lp + ".mlp_hc_down", lp + ".ffn_hc.down", lp + ".hc_ffn_down", lp + ".hc_ffn_in_down",
                      lp + ".hc_mlp_down", lp + ".mlp_hyper_connection.input_mix_weight_down" },
                    { lp + ".ffn_hc_up", lp + ".ffn_hc_mix_up", lp + ".ffn_hc_in_up",
                      lp + ".mlp_hc_up", lp + ".ffn_hc.up", lp + ".hc_ffn_up", lp + ".hc_ffn_in_up",
                      lp + ".hc_mlp_up", lp + ".mlp_hyper_connection.input_mix_weight_up" },
                    { lp + ".ffn_hc_inject", lp + ".ffn_hc_out", lp + ".ffn_hc_block_inject",
                      lp + ".mlp_hc_inject", lp + ".ffn_hc.inject", lp + ".hc_ffn_inject",
                      lp + ".hc_ffn_out", lp + ".hc_mlp_inject",
                      lp + ".mlp_hyper_connection.block_inject_weight" },
                    true, false, ly.hc_mlp);
                if (!ok_a || !ok_m) {
                    fprintf(stderr, "[qwen4] failed to load GGUF mHC blocks for %s\n", lp.c_str());
                    return false;
                }
            } else {
                if (!load_hc_st(m_ts, s_ts, lp + ".attn_hyper_connection", true, norm_p1, ly.hc_attn) ||
                    !load_hc_st(m_ts, s_ts, lp + ".mlp_hyper_connection",  true, norm_p1, ly.hc_mlp)) {
                    fprintf(stderr, "[qwen4] failed to load mHC blocks for %s\n", lp.c_str());
                    return false;
                }
            }

            /* Load GDN OR QSA */
            if (!ly.is_qsa) {
                ly.o_needs_allreduce = gdn_sharded;
                ly.gdn_qkv_split     = gdn_sharded;
                const uint32_t qk_full       = gdn_hk_global * gdn_dk;
                const uint32_t v_full        = gdn_hv_global * gdn_dv;
                const uint32_t conv_dim_full = 2u * qk_full + v_full;
                const uint32_t qk_start      = gdn_hk_start * gdn_dk;
                const uint32_t qk_loc        = gdn_hk * gdn_dk;
                const uint32_t v_start       = gdn_hv_start * gdn_dv;
                const uint32_t v_loc         = gdn_hv * gdn_dv;
                const uint32_t gdn_gqa       = gdn_hv_global / gdn_hk_global;
                if (is_gguf) {
                    const TensorStore* t_ptr = nullptr; std::string nm;
                    if (!gdn_sharded) {
                        if (q4_find_matrix(m_ts, s_ts, { lp + ".attn_qkv_gate" }, &t_ptr, nm)) {
                            if (!load_matrix(*t_ptr, nm, gdn_conv_dim, H, 0, 0, 1, 0, ly.gdn_qkv, tot_bytes, false, 0u) ||
                                !load_matrix(*t_ptr, nm, gdn_v_dim,    H, 0, 0, 1, 0, ly.gdn_z,   tot_bytes, false, gdn_conv_dim)) return false;
                        } else {
                            if (!q4_find_matrix(m_ts, s_ts, { lp + ".attn_qkv", lp + ".ssm_in" }, &t_ptr, nm) ||
                                !load_matrix(*t_ptr, nm, gdn_conv_dim, H, 0, 0, 1, 0, ly.gdn_qkv, tot_bytes)) return false;
                            if (!q4_find_matrix(m_ts, s_ts, { lp + ".attn_gate", lp + ".ssm_z" }, &t_ptr, nm) ||
                                !load_matrix(*t_ptr, nm, gdn_v_dim, H, 0, 0, 1, 0, ly.gdn_z, tot_bytes)) return false;
                        }
                        if (q4_find_matrix(m_ts, s_ts, { lp + ".ssm_beta_alpha" }, &t_ptr, nm)) {
                            ly.gdn_ba_fused = true;
                            if (!load_matrix(*t_ptr, nm, 2u * gdn_hv, H, 0, 0, 1, 0, ly.gdn_ba, tot_bytes)) return false;
                        } else {
                            ly.gdn_ba_fused = false;
                            if (!q4_find_matrix(m_ts, s_ts, { lp + ".ssm_alpha" }, &t_ptr, nm) ||
                                !load_matrix(*t_ptr, nm, gdn_hv, H, 0, 0, 1, 0, ly.gdn_a, tot_bytes)) return false;
                            if (!q4_find_matrix(m_ts, s_ts, { lp + ".ssm_beta" }, &t_ptr, nm) ||
                                !load_matrix(*t_ptr, nm, gdn_hv, H, 0, 0, 1, 0, ly.gdn_b, tot_bytes)) return false;
                        }
                        if (!q4_find_matrix(m_ts, s_ts, { lp + ".ssm_out" }, &t_ptr, nm) ||
                            !load_matrix(*t_ptr, nm, H, gdn_v_dim, 0, 0, 1, 0, ly.gdn_out, tot_bytes)) return false;
                        if (!q4_load_conv_w_f32(m_ts, s_ts, { lp + ".ssm_conv1d.weight", lp + ".ssm_conv1d" },
                                                gdn_conv_dim, gdn_conv_k, &ly.d_gdn_conv_w, &tot_bytes)) return false;
                        if (!q4_load_gguf_ssm_a_as_alog(m_ts, { lp + ".ssm_a", lp + ".ssm_a.weight" },
                                                        &ly.d_gdn_a_log, &tot_bytes)) return false;
                        if (!q4_load_vec_f32_any(m_ts, s_ts, { lp + ".ssm_dt.bias", lp + ".ssm_dt_bias", lp + ".ssm_dt.weight" },
                                                 &ly.d_gdn_dt_bias, nullptr, &tot_bytes)) return false;
                        if (!q4_load_vec_f32_any(m_ts, s_ts, { lp + ".ssm_norm.weight", lp + ".ssm_norm" },
                                                 &ly.d_gdn_norm_w, nullptr, &tot_bytes)) return false;
                    } else {
                        /* GGUF tiled_v=1 TP=2/3/4 sharded GDN loader (supports gqa==2 V-tiles + gqa==1) */
                        const bool has_v2   = (gdn_tiled_v != 0u && gdn_gqa == 2u);
                        const uint32_t v0_s = has_v2 ? (gdn_hk_start * gdn_dv) : v_start;
                        const uint32_t v0_c = has_v2 ? (gdn_hk * gdn_dv) : v_loc;
                        const uint32_t v1_s = (gdn_hk_global + gdn_hk_start) * gdn_dv;
                        if (q4_find_matrix(m_ts, s_ts, { lp + ".attn_qkv_gate" }, &t_ptr, nm)) {
                            const uint32_t full_qkvz = conv_dim_full + v_full;
                            if (!qwen4_rt_detail::q4_load_slice(*t_ptr, nm, full_qkvz, H, qk_start, qk_loc, 0u, H, ly.gdn_q_sub, tot_bytes, false) ||
                                !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, full_qkvz, H, qk_full + qk_start, qk_loc, 0u, H, ly.gdn_k_sub, tot_bytes, false) ||
                                !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, full_qkvz, H, 2u * qk_full + v0_s, v0_c, 0u, H, ly.gdn_v_sub, tot_bytes, false) ||
                                (has_v2 && !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, full_qkvz, H, 2u * qk_full + v1_s, v0_c, 0u, H, ly.gdn_v_sub2, tot_bytes, false)) ||
                                !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, full_qkvz, H, conv_dim_full + v0_s, v0_c, 0u, H, ly.gdn_z, tot_bytes, false) ||
                                (has_v2 && !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, full_qkvz, H, conv_dim_full + v1_s, v0_c, 0u, H, ly.gdn_z_sub2, tot_bytes, false))) {
                                return false;
                            }
                        } else {
                            if (!q4_find_matrix(m_ts, s_ts, { lp + ".attn_qkv", lp + ".ssm_in" }, &t_ptr, nm) ||
                                !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, conv_dim_full, H, qk_start, qk_loc, 0u, H, ly.gdn_q_sub, tot_bytes) ||
                                !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, conv_dim_full, H, qk_full + qk_start, qk_loc, 0u, H, ly.gdn_k_sub, tot_bytes) ||
                                !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, conv_dim_full, H, 2u * qk_full + v0_s, v0_c, 0u, H, ly.gdn_v_sub, tot_bytes) ||
                                (has_v2 && !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, conv_dim_full, H, 2u * qk_full + v1_s, v0_c, 0u, H, ly.gdn_v_sub2, tot_bytes))) {
                                return false;
                            }
                            if (!q4_find_matrix(m_ts, s_ts, { lp + ".attn_gate", lp + ".ssm_z" }, &t_ptr, nm) ||
                                !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, v_full, H, v0_s, v0_c, 0u, H, ly.gdn_z, tot_bytes) ||
                                (has_v2 && !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, v_full, H, v1_s, v0_c, 0u, H, ly.gdn_z_sub2, tot_bytes))) {
                                return false;
                            }
                        }
                        ly.gdn_ba_fused = false;
                        if (q4_find_matrix(m_ts, s_ts, { lp + ".ssm_beta_alpha" }, &t_ptr, nm)) {
                            if (!qwen4_rt_detail::q4_load_gdn_tiled_small_mat(*t_ptr, nm, 0u, gdn_hk_global, gdn_hv_global, gdn_hk_start, gdn_hk, H, ly.gdn_b, tot_bytes) ||
                                !qwen4_rt_detail::q4_load_gdn_tiled_small_mat(*t_ptr, nm, gdn_hv_global, gdn_hk_global, gdn_hv_global, gdn_hk_start, gdn_hk, H, ly.gdn_a, tot_bytes)) {
                                return false;
                            }
                        } else {
                            if (!q4_find_matrix(m_ts, s_ts, { lp + ".ssm_alpha" }, &t_ptr, nm) ||
                                !qwen4_rt_detail::q4_load_gdn_tiled_small_mat(*t_ptr, nm, 0u, gdn_hk_global, gdn_hv_global, gdn_hk_start, gdn_hk, H, ly.gdn_a, tot_bytes)) {
                                return false;
                            }
                            if (!q4_find_matrix(m_ts, s_ts, { lp + ".ssm_beta" }, &t_ptr, nm) ||
                                !qwen4_rt_detail::q4_load_gdn_tiled_small_mat(*t_ptr, nm, 0u, gdn_hk_global, gdn_hv_global, gdn_hk_start, gdn_hk, H, ly.gdn_b, tot_bytes)) {
                                return false;
                            }
                        }
                        if (!q4_find_matrix(m_ts, s_ts, { lp + ".ssm_out" }, &t_ptr, nm) ||
                            !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, H, v_full, 0u, H, v0_s, v0_c, ly.gdn_out, tot_bytes, rank == 0u) ||
                            (has_v2 && !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, H, v_full, 0u, H, v1_s, v0_c, ly.gdn_out_v1, tot_bytes, false))) {
                            return false;
                        }
                        if (!qwen4_rt_detail::q4_load_conv_w_sharded(
                                m_ts, s_ts, { lp + ".ssm_conv1d.weight", lp + ".ssm_conv1d" },
                                gdn_hk_global, gdn_hv_global, gdn_dk, gdn_dv, gdn_conv_k,
                                gdn_hk_start, gdn_hk, gdn_hv_start, gdn_hv, gdn_tiled_v,
                                &ly.d_gdn_conv_w, &tot_bytes)) return false;
                        if (!qwen4_rt_detail::q4_load_gdn_vhead_vec_sharded(
                                m_ts, s_ts, { lp + ".ssm_a", lp + ".ssm_a.weight" },
                                gdn_hk_global, gdn_hv_global, gdn_hk_start, gdn_hk, gdn_hv_start, gdn_hv,
                                gdn_tiled_v, true, &ly.d_gdn_a_log, &tot_bytes)) return false;
                        if (!qwen4_rt_detail::q4_load_gdn_vhead_vec_sharded(
                                m_ts, s_ts, { lp + ".ssm_dt.bias", lp + ".ssm_dt_bias", lp + ".ssm_dt.weight" },
                                gdn_hk_global, gdn_hv_global, gdn_hk_start, gdn_hk, gdn_hv_start, gdn_hv,
                                gdn_tiled_v, false, &ly.d_gdn_dt_bias, &tot_bytes)) return false;
                        if (!q4_load_vec_f32_any(m_ts, s_ts, { lp + ".ssm_norm.weight", lp + ".ssm_norm" },
                                                 &ly.d_gdn_norm_w, nullptr, &tot_bytes)) return false;
                    }
                } else {
                    const std::string gp = lp + ".linear_attn";
                    const TensorStore* t_ptr = nullptr; std::string nm;
                    if (!gdn_sharded) {
                        if (!q4_find_matrix(m_ts, s_ts, { gp + ".in_proj_qkv" }, &t_ptr, nm) ||
                            !load_matrix(*t_ptr, nm, gdn_conv_dim, H, 0, 0, 1, 0, ly.gdn_qkv, tot_bytes)) return false;
                        if (!q4_find_matrix(m_ts, s_ts, { gp + ".in_proj_z" }, &t_ptr, nm) ||
                            !load_matrix(*t_ptr, nm, gdn_v_dim, H, 0, 0, 1, 0, ly.gdn_z, tot_bytes)) return false;
                        if (q4_find_matrix(m_ts, s_ts, { gp + ".in_proj_a" }, &t_ptr, nm)) {
                            ly.gdn_ba_fused = false;
                            if (!load_matrix(*t_ptr, nm, gdn_hv, H, 0, 0, 1, 0, ly.gdn_a, tot_bytes)) return false;
                            if (!q4_find_matrix(m_ts, s_ts, { gp + ".in_proj_b" }, &t_ptr, nm) ||
                                !load_matrix(*t_ptr, nm, gdn_hv, H, 0, 0, 1, 0, ly.gdn_b, tot_bytes)) return false;
                        } else if (q4_find_matrix(m_ts, s_ts, { gp + ".in_proj_ba" }, &t_ptr, nm)) {
                            ly.gdn_ba_fused = true;
                            if (!load_matrix(*t_ptr, nm, 2u * gdn_hv, H, 0, 0, 1, 0, ly.gdn_ba, tot_bytes)) return false;
                        } else {
                            return false;
                        }
                        if (!q4_find_matrix(m_ts, s_ts, { gp + ".out_proj" }, &t_ptr, nm) ||
                            !load_matrix(*t_ptr, nm, H, gdn_v_dim, 0, 0, 1, 0, ly.gdn_out, tot_bytes)) return false;
                        if (!q4_load_conv_w_f32(m_ts, s_ts, { gp + ".conv1d.weight", gp + ".conv1d_weight" },
                                                gdn_conv_dim, gdn_conv_k, &ly.d_gdn_conv_w, &tot_bytes)) return false;
                        if (!q4_load_vec_f32_any(m_ts, s_ts, { gp + ".A_log", gp + ".A_log.weight" },
                                                 &ly.d_gdn_a_log, nullptr, &tot_bytes)) return false;
                        if (!q4_load_vec_f32_any(m_ts, s_ts, { gp + ".dt_bias", gp + ".dt_bias.weight" },
                                                 &ly.d_gdn_dt_bias, nullptr, &tot_bytes)) return false;
                        /* NOTE: linear_attn.norm.weight is ALWAYS +0.0 across ALL formats (even raw HF/EXL3)! */
                        if (!q4_load_vec_f32_any(m_ts, s_ts, { gp + ".norm.weight" },
                                                 &ly.d_gdn_norm_w, nullptr, &tot_bytes)) return false;
                        q4_precompute_affine_sw(ly.gdn_qkv, e->stream);
                        q4_precompute_affine_sw(ly.gdn_z,   e->stream);
                        q4_precompute_affine_sw(ly.gdn_a,   e->stream);
                        q4_precompute_affine_sw(ly.gdn_b,   e->stream);
                        q4_precompute_affine_sw(ly.gdn_ba,  e->stream);
                        q4_precompute_affine_sw(ly.gdn_out, e->stream);
                    } else {
                        /* Safetensors / JANG / EXL3 TP=2/3/4 head-sharded GDN loader */
                        if (!q4_find_matrix(m_ts, s_ts, { gp + ".in_proj_qkv" }, &t_ptr, nm) ||
                            !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, conv_dim_full, H, qk_start, qk_loc, 0u, H, ly.gdn_q_sub, tot_bytes) ||
                            !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, conv_dim_full, H, qk_full + qk_start, qk_loc, 0u, H, ly.gdn_k_sub, tot_bytes) ||
                            !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, conv_dim_full, H, 2u * qk_full + v_start, v_loc, 0u, H, ly.gdn_v_sub, tot_bytes)) {
                            return false;
                        }
                        if (!q4_find_matrix(m_ts, s_ts, { gp + ".in_proj_z" }, &t_ptr, nm) ||
                            !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, v_full, H, v_start, v_loc, 0u, H, ly.gdn_z, tot_bytes)) {
                            return false;
                        }
                        ly.gdn_ba_fused = false;
                        if (q4_find_matrix(m_ts, s_ts, { gp + ".in_proj_a" }, &t_ptr, nm)) {
                            if (!qwen4_rt_detail::q4_load_slice(*t_ptr, nm, gdn_hv_global, H, gdn_hv_start, gdn_hv, 0u, H, ly.gdn_a, tot_bytes)) return false;
                            if (!q4_find_matrix(m_ts, s_ts, { gp + ".in_proj_b" }, &t_ptr, nm) ||
                                !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, gdn_hv_global, H, gdn_hv_start, gdn_hv, 0u, H, ly.gdn_b, tot_bytes)) return false;
                        } else if (q4_find_matrix(m_ts, s_ts, { gp + ".in_proj_ba" }, &t_ptr, nm)) {
                            if (!qwen4_rt_detail::q4_load_slice(*t_ptr, nm, 2u * gdn_hv_global, H, gdn_hv_start, gdn_hv, 0u, H, ly.gdn_b, tot_bytes) ||
                                !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, 2u * gdn_hv_global, H, gdn_hv_global + gdn_hv_start, gdn_hv, 0u, H, ly.gdn_a, tot_bytes)) {
                                return false;
                            }
                        } else {
                            return false;
                        }
                        if (!q4_find_matrix(m_ts, s_ts, { gp + ".out_proj" }, &t_ptr, nm) ||
                            !qwen4_rt_detail::q4_load_slice(*t_ptr, nm, H, v_full, 0u, H, v_start, v_loc, ly.gdn_out, tot_bytes, rank == 0u)) {
                            return false;
                        }
                        if (!qwen4_rt_detail::q4_load_conv_w_sharded(
                                m_ts, s_ts, { gp + ".conv1d.weight", gp + ".conv1d_weight" },
                                gdn_hk_global, gdn_hv_global, gdn_dk, gdn_dv, gdn_conv_k,
                                gdn_hk_start, gdn_hk, gdn_hv_start, gdn_hv, 0u,
                                &ly.d_gdn_conv_w, &tot_bytes)) return false;
                        if (!qwen4_rt_detail::q4_load_gdn_vhead_vec_sharded(
                                m_ts, s_ts, { gp + ".A_log", gp + ".A_log.weight" },
                                gdn_hk_global, gdn_hv_global, gdn_hk_start, gdn_hk, gdn_hv_start, gdn_hv,
                                0u, false, &ly.d_gdn_a_log, &tot_bytes)) return false;
                        if (!qwen4_rt_detail::q4_load_gdn_vhead_vec_sharded(
                                m_ts, s_ts, { gp + ".dt_bias", gp + ".dt_bias.weight" },
                                gdn_hk_global, gdn_hv_global, gdn_hk_start, gdn_hk, gdn_hv_start, gdn_hv,
                                0u, false, &ly.d_gdn_dt_bias, &tot_bytes)) return false;
                        if (!q4_load_vec_f32_any(m_ts, s_ts, { gp + ".norm.weight" },
                                                 &ly.d_gdn_norm_w, nullptr, &tot_bytes)) return false;
                        q4_precompute_affine_sw(ly.gdn_q_sub, e->stream);
                        q4_precompute_affine_sw(ly.gdn_k_sub, e->stream);
                        q4_precompute_affine_sw(ly.gdn_v_sub, e->stream);
                        q4_precompute_affine_sw(ly.gdn_z,     e->stream);
                        q4_precompute_affine_sw(ly.gdn_a,     e->stream);
                        q4_precompute_affine_sw(ly.gdn_b,     e->stream);
                        q4_precompute_affine_sw(ly.gdn_out,   e->stream);
                    }
                }
                const size_t cst_b = static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k - 1u) * sizeof(float);
                const size_t sst_b = static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv * sizeof(float);
                cudaMalloc(&ly.d_gdn_conv_st, cst_b); cudaMemset(ly.d_gdn_conv_st, 0, cst_b);
                cudaMalloc(&ly.d_gdn_ssm_st,  sst_b); cudaMemset(ly.d_gdn_ssm_st,  0, sst_b);
                kv_tot += cst_b + sst_b;
            } else {
                ly.o_needs_allreduce = (ws > 1u);
                const uint32_t q_dim_base = Hq * Hd;
                const uint32_t kv_dim     = Hkv * Hd;
                const TensorStore* t_ptr = nullptr; std::string nm;
                if (is_gguf) {
                    if (!q4_find_matrix(m_ts, s_ts, { lp + ".attn_q" }, &t_ptr, nm)) return false;
                    const uint32_t q_rows = q4_matrix_rows_hint(*t_ptr, nm, 2u * q_dim_base);
                    ly.fused_q_gate = (q_rows == 2u * q_dim_base);
                    const uint32_t q_mul = ly.fused_q_gate ? 2u : 1u;
                    if (qsa_kv_replicated) {
                        if (!qwen4_rt_detail::q4_load_slice(*t_ptr, nm, q_rows, H, q_head_start * Hd * q_mul, Hq_loc * Hd * q_mul, 0u, H, ly.q_proj, tot_bytes)) return false;
                    } else {
                        if (!load_matrix(*t_ptr, nm, q_rows, H, 1u, rank, ws, 0u, ly.q_proj, tot_bytes)) return false;
                    }
                    if (!q4_find_matrix(m_ts, s_ts, { lp + ".attn_k" }, &t_ptr, nm) ||
                        !load_matrix(*t_ptr, nm, kv_dim, H, qsa_kv_replicated ? 0u : 1u, kv_rank, kv_parts, 0u, ly.k_proj, tot_bytes)) return false;
                    if (!q4_find_matrix(m_ts, s_ts, { lp + ".attn_v" }, &t_ptr, nm) ||
                        !load_matrix(*t_ptr, nm, kv_dim, H, qsa_kv_replicated ? 0u : 1u, kv_rank, kv_parts, 0u, ly.v_proj, tot_bytes)) return false;
                    if (!q4_find_matrix(m_ts, s_ts, { lp + ".attn_output" }, &t_ptr, nm)) return false;
                    if (qsa_kv_replicated) {
                        if (!qwen4_rt_detail::q4_load_slice(*t_ptr, nm, H, q_dim_base, 0u, H, q_head_start * Hd, Hq_loc * Hd, ly.o_proj, tot_bytes)) return false;
                    } else {
                        if (!load_matrix(*t_ptr, nm, H, q_dim_base, 2u, rank, ws, 0u, ly.o_proj, tot_bytes)) return false;
                    }
                    q4_load_vec_f32_any(m_ts, s_ts, { lp + ".attn_q_norm.weight" }, &ly.d_q_norm, nullptr, &tot_bytes);
                    q4_load_vec_f32_any(m_ts, s_ts, { lp + ".attn_k_norm.weight" }, &ly.d_k_norm, nullptr, &tot_bytes);

                    /* Optional QSA Indexer in GGUF */
                    if (q4_find_matrix(m_ts, s_ts,
                            { lp + ".attn_indexer_qk", lp + ".attn_index_qk", lp + ".indexer_qk",
                              lp + ".indexer.index_qk_proj", lp + ".attn_qsa_qk", lp + ".qsa_index_qk" }, &t_ptr, nm)) {
                        ly.idx_qk_fused = true;
                        ly.has_indexer = load_matrix(*t_ptr, nm, (idx_hq + 1u) * idx_hd, H, 0, 0, 1, 0, ly.idx_qk_proj, tot_bytes);
                    } else if (q4_find_matrix(m_ts, s_ts,
                            { lp + ".attn_indexer_q", lp + ".indexer_q", lp + ".indexer.q_proj", lp + ".indexer_wq" }, &t_ptr, nm)) {
                        ly.idx_qk_fused = false;
                        const bool ok_iq = load_matrix(*t_ptr, nm, idx_hq * idx_hd, H, 0, 0, 1, 0, ly.idx_q_proj, tot_bytes);
                        const bool ok_ik = q4_find_matrix(m_ts, s_ts,
                            { lp + ".attn_indexer_k", lp + ".indexer_k", lp + ".indexer.k_proj", lp + ".indexer_wk" }, &t_ptr, nm) &&
                            load_matrix(*t_ptr, nm, idx_hd, H, 0, 0, 1, 0, ly.idx_k_proj, tot_bytes);
                        ly.has_indexer = ok_iq && ok_ik;
                    }
                    if (ly.has_indexer) {
                        q4_load_vec_f32_any(m_ts, s_ts,
                            { lp + ".attn_indexer_q_norm.weight", lp + ".indexer_q_norm.weight",
                              lp + ".attn_index_q_norm.weight", lp + ".indexer.q_layernorm.weight",
                              lp + ".indexer.q_norm.weight", lp + ".indexer_q_ln.weight" },
                            &ly.d_idx_q_norm, nullptr, &tot_bytes);
                        q4_load_vec_f32_any(m_ts, s_ts,
                            { lp + ".attn_indexer_k_norm.weight", lp + ".indexer_k_norm.weight",
                              lp + ".attn_index_k_norm.weight", lp + ".indexer.k_layernorm.weight",
                              lp + ".indexer.k_norm.weight", lp + ".indexer_k_ln.weight" },
                            &ly.d_idx_k_norm, nullptr, &tot_bytes);
                    }
                } else {
                    const std::string ap = lp + ".self_attn";
                    if (!q4_find_matrix(m_ts, s_ts, { ap + ".q_proj" }, &t_ptr, nm)) return false;
                    const uint32_t q_rows = q4_matrix_rows_hint(*t_ptr, nm, 2u * q_dim_base);
                    ly.fused_q_gate = (q_rows == 2u * q_dim_base);
                    const uint32_t q_mul = ly.fused_q_gate ? 2u : 1u;
                    if (qsa_kv_replicated) {
                        if (!qwen4_rt_detail::q4_load_slice(*t_ptr, nm, q_rows, H, q_head_start * Hd * q_mul, Hq_loc * Hd * q_mul, 0u, H, ly.q_proj, tot_bytes)) return false;
                    } else {
                        if (!load_matrix(*t_ptr, nm, q_rows, H, 1u, rank, ws, 0u, ly.q_proj, tot_bytes)) return false;
                    }
                    if (!q4_find_matrix(m_ts, s_ts, { ap + ".k_proj" }, &t_ptr, nm) ||
                        !load_matrix(*t_ptr, nm, kv_dim, H, qsa_kv_replicated ? 0u : 1u, kv_rank, kv_parts, 0u, ly.k_proj, tot_bytes)) return false;
                    if (!q4_find_matrix(m_ts, s_ts, { ap + ".v_proj" }, &t_ptr, nm) ||
                        !load_matrix(*t_ptr, nm, kv_dim, H, qsa_kv_replicated ? 0u : 1u, kv_rank, kv_parts, 0u, ly.v_proj, tot_bytes)) return false;
                    if (!q4_find_matrix(m_ts, s_ts, { ap + ".o_proj", ap + ".out_proj" }, &t_ptr, nm)) return false;
                    if (qsa_kv_replicated) {
                        if (!qwen4_rt_detail::q4_load_slice(*t_ptr, nm, H, q_dim_base, 0u, H, q_head_start * Hd, Hq_loc * Hd, ly.o_proj, tot_bytes)) return false;
                    } else {
                        if (!load_matrix(*t_ptr, nm, H, q_dim_base, 2u, rank, ws, 0u, ly.o_proj, tot_bytes)) return false;
                    }
                    q4_load_vec_f32_any(m_ts, s_ts, { ap + ".q_norm.weight", ap + ".q_layernorm.weight" }, &ly.d_q_norm, nullptr, &tot_bytes);
                    q4_load_vec_f32_any(m_ts, s_ts, { ap + ".k_norm.weight", ap + ".k_layernorm.weight" }, &ly.d_k_norm, nullptr, &tot_bytes);

                    /* QSA Indexer (replicated across ranks) */
                    if (q4_find_matrix(m_ts, s_ts, { ap + ".indexer.index_qk_proj", ap + ".index_qk_proj" }, &t_ptr, nm)) {
                        ly.idx_qk_fused = true;
                        ly.has_indexer = load_matrix(*t_ptr, nm, (idx_hq + 1u) * idx_hd, H, 0, 0, 1, 0, ly.idx_qk_proj, tot_bytes);
                    } else if (q4_find_matrix(m_ts, s_ts, { ap + ".indexer.q_proj", ap + ".indexer.wq" }, &t_ptr, nm)) {
                        ly.idx_qk_fused = false;
                        const bool ok_iq = load_matrix(*t_ptr, nm, idx_hq * idx_hd, H, 0, 0, 1, 0, ly.idx_q_proj, tot_bytes);
                        const bool ok_ik = q4_find_matrix(m_ts, s_ts, { ap + ".indexer.k_proj", ap + ".indexer.wk" }, &t_ptr, nm) &&
                            load_matrix(*t_ptr, nm, idx_hd, H, 0, 0, 1, 0, ly.idx_k_proj, tot_bytes);
                        ly.has_indexer = ok_iq && ok_ik;
                    }
                    if (ly.has_indexer) {
                        q4_load_vec_f32_any(m_ts, s_ts, { ap + ".indexer.q_layernorm.weight", ap + ".indexer.q_norm.weight" },
                                            &ly.d_idx_q_norm, nullptr, &tot_bytes);
                        q4_load_vec_f32_any(m_ts, s_ts, { ap + ".indexer.k_layernorm.weight", ap + ".indexer.k_norm.weight" },
                                            &ly.d_idx_k_norm, nullptr, &tot_bytes);
                    }
                    q4_precompute_affine_sw(ly.q_proj, e->stream);
                    q4_precompute_affine_sw(ly.k_proj, e->stream);
                    q4_precompute_affine_sw(ly.v_proj, e->stream);
                    q4_precompute_affine_sw(ly.o_proj, e->stream);
                    q4_precompute_affine_sw(ly.idx_qk_proj, e->stream);
                    q4_precompute_affine_sw(ly.idx_q_proj,  e->stream);
                    q4_precompute_affine_sw(ly.idx_k_proj,  e->stream);
                }

                /* Allocate per-layer KV cache (+ Indexer K cache / K pool) */
                const size_t elems = static_cast<size_t>(max_seq) * Hkv_loc * Hd;
                const size_t grps  = static_cast<size_t>(max_seq) * Hkv_loc * (Hd >> 5u);
                if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                    cudaMalloc(&ly.d_k_cache, elems); cudaMalloc(&ly.d_v_cache, elems);
                    cudaMalloc(&ly.d_k_scale, grps * 4u); cudaMalloc(&ly.d_v_scale, grps * 4u);
                    cudaMemset(ly.d_k_cache, 0, elems); cudaMemset(ly.d_v_cache, 0, elems);
                    cudaMemset(ly.d_k_scale, 0, grps * 4u); cudaMemset(ly.d_v_scale, 0, grps * 4u);
                    ly.kv_bytes = 2u * (elems + grps * 4u);
                } else if (e->opts.kv_mode == BE_KV_BF16) {
                    cudaMalloc(&ly.d_k_cache, elems * 2u); cudaMalloc(&ly.d_v_cache, elems * 2u);
                    cudaMemset(ly.d_k_cache, 0, elems * 2u); cudaMemset(ly.d_v_cache, 0, elems * 2u);
                    ly.kv_bytes = 4u * elems;
                } else {
                    cudaMalloc(&ly.d_k_cache, grps * 16u); cudaMalloc(&ly.d_v_cache, grps * 16u);
                    cudaMalloc(&ly.d_k_scale, grps * 4u); cudaMalloc(&ly.d_v_scale, grps * 4u);
                    cudaMemset(ly.d_k_cache, 0, grps * 16u); cudaMemset(ly.d_v_cache, 0, grps * 16u);
                    cudaMemset(ly.d_k_scale, 0, grps * 4u); cudaMemset(ly.d_v_scale, 0, grps * 4u);
                    ly.kv_bytes = 2u * (grps * 16u + grps * 4u);
                }
                if (ly.has_indexer) {
                    const size_t ik_b = static_cast<size_t>(max_seq) * idx_hd * sizeof(float);
                    const size_t ip_b = static_cast<size_t>(max_idx_blocks) * idx_hd * sizeof(float);
                    cudaMalloc(&ly.d_idx_k_cache_f32, ik_b); cudaMemset(ly.d_idx_k_cache_f32, 0, ik_b);
                    cudaMalloc(&ly.d_idx_k_pool, ip_b);      cudaMemset(ly.d_idx_k_pool, 0, ip_b);
                    ly.kv_bytes += ik_b + ip_b;
                }
                kv_tot += ly.kv_bytes;
            }

            /* Load MoE (EP=2/4 Whole-Expert Ownership) + Shared Expert + Sigmoid Shared Gate */
            const bool can_shard_shared = (ws > 1u) && ((shared_inter % ws) == 0u) && (((shared_inter / ws) % 32u) == 0u);
            const uint32_t sh_row_mode = can_shard_shared ? 1u : 0u;
            const uint32_t sh_col_mode = can_shard_shared ? 2u : 0u;
            const uint32_t sh_rk = can_shard_shared ? rank : 0u;
            const uint32_t sh_ws = can_shard_shared ? ws : 1u;

            if (is_gguf) {
                if (!load_matrix(m_ts, lp + ".ffn_gate_inp", E, H, 0, 0, 1, 0, ly.moe_router, tot_bytes, true)) {
                    fprintf(stderr, "[qwen4] missing GGUF router %s.ffn_gate_inp\n", lp.c_str());
                    return false;
                }
                ly.use_moe3d = false;
                ly.use_gguf_moe = false;
                const char* gm3 = getenv("BE_Q4_GGUF_MOE3D");
                if (!(gm3 && gm3[0] == '0') && ep_count > 0u && ep_count <= 512u &&
                    !cache_layer_experts(m_ts, lp, is_mtp_ly ? L_num + li : li, ly)) {
                    if (!expert_ram_ok) return false;
                    uint64_t g3d_bytes = 0u;
                    if (load_matrix(m_ts, lp + ".ffn_gate_exps", ep_count * moe_inter, H, 0, 0, 1, 0, ly.gguf_gate_all, g3d_bytes, false, ep_start * moe_inter) &&
                        load_matrix(m_ts, lp + ".ffn_up_exps",   ep_count * moe_inter, H, 0, 0, 1, 0, ly.gguf_up_all,   g3d_bytes, false, ep_start * moe_inter) &&
                        load_matrix(m_ts, lp + ".ffn_down_exps", ep_count * H, moe_inter, 0, 0, 1, 0, ly.gguf_down_all, g3d_bytes, false, ep_start * H)) {
                        bloodengine::spark::gguf_moe::GgufMoeCodecId gc{}, uc{}, dc{};
                        size_t grb = 0u, urb = 0u, drb = 0u;
                        if (qwen4_rt_detail::q4_be_mat_to_gmoe_codec(ly.gguf_gate_all, H, gc, grb) &&
                            qwen4_rt_detail::q4_be_mat_to_gmoe_codec(ly.gguf_up_all,   H, uc, urb) &&
                            qwen4_rt_detail::q4_be_mat_to_gmoe_codec(ly.gguf_down_all, moe_inter, dc, drb)) {
                            ly.gmoe_gate = { reinterpret_cast<const uint8_t*>(ly.gguf_gate_all.d_w), static_cast<size_t>(moe_inter) * grb, ep_count, moe_inter, H, gc };
                            ly.gmoe_up   = { reinterpret_cast<const uint8_t*>(ly.gguf_up_all.d_w),   static_cast<size_t>(moe_inter) * urb, ep_count, moe_inter, H, uc };
                            ly.gmoe_down = { reinterpret_cast<const uint8_t*>(ly.gguf_down_all.d_w), static_cast<size_t>(H) * drb,         ep_count, H, moe_inter, dc };
                            ly.use_gguf_moe = true;
                            tot_bytes += g3d_bytes;
                        }
                    }
                    if (!ly.use_gguf_moe) {
                        ly.gguf_gate_all.free_gpu(); ly.gguf_up_all.free_gpu(); ly.gguf_down_all.free_gpu();
                    }
                }
                if (!ly.use_gguf_moe) {
                    ly.exp_gate.resize(ep_count);
                    ly.exp_up.resize(ep_count);
                    ly.exp_down.resize(ep_count);
                    for (uint32_t le = 0u; le < ep_count; ++le) {
                        const uint32_t eg = ep_start + le;
                        if (!load_matrix(m_ts, lp + ".ffn_gate_exps", moe_inter, H, 0, 0, 1, 0, ly.exp_gate[le], tot_bytes, false, eg * moe_inter) ||
                            !load_matrix(m_ts, lp + ".ffn_up_exps",   moe_inter, H, 0, 0, 1, 0, ly.exp_up[le],   tot_bytes, false, eg * moe_inter) ||
                            !load_matrix(m_ts, lp + ".ffn_down_exps", H, moe_inter, 0, 0, 1, 0, ly.exp_down[le], tot_bytes, false, eg * H)) {
                            fprintf(stderr, "[qwen4] failed to load GGUF expert %u in %s\n", eg, lp.c_str());
                            return false;
                        }
                    }
                }
                if (has_any_matrix(m_ts, lp + ".ffn_gate_shexp")) {
                    const uint32_t si_full   = q4_matrix_rows_hint(m_ts, lp + ".ffn_gate_shexp", shared_inter);
                    const uint32_t col_align = qwen4_rt_detail::q4_matrix_col_shard_align(m_ts, lp + ".ffn_down_shexp", si_full);
                    const bool sh_ok = q4_shared_expert_can_shard(si_full, ws, col_align);
                    ly.has_shared_expert = true;
                    ly.shared_is_sharded = sh_ok;
                    if (!load_matrix(m_ts, lp + ".ffn_gate_shexp", si_full, H, sh_ok ? 1u : 0u, sh_ok ? rank : 0u, sh_ok ? ws : 1u, 0u, ly.shared_gate, tot_bytes, false) ||
                        !load_matrix(m_ts, lp + ".ffn_up_shexp",   si_full, H, sh_ok ? 1u : 0u, sh_ok ? rank : 0u, sh_ok ? ws : 1u, 0u, ly.shared_up,   tot_bytes, false) ||
                        !load_matrix(m_ts, lp + ".ffn_down_shexp", H, si_full, sh_ok ? 2u : 0u, sh_ok ? rank : 0u, sh_ok ? ws : 1u, 0u, ly.shared_down, tot_bytes, false)) {
                        return false;
                    }
                    if (has_any_matrix(m_ts, lp + ".ffn_gate_inp_shexp")) {
                        ly.has_shared_expert_gate = load_matrix(m_ts, lp + ".ffn_gate_inp_shexp", 1u, H, 0, 0, 1, 0, ly.shared_expert_gate, tot_bytes, false);
                    }
                }
            } else {
                const std::string mp = lp + ".mlp";
                const TensorStore* r_ts = nullptr; std::string rp;
                if (!q4_find_matrix(m_ts, s_ts, { mp + ".gate" }, &r_ts, rp) ||
                    !load_matrix(*r_ts, rp, E, H, 0, 0, 1, 0, ly.moe_router, tot_bytes, true)) {
                    fprintf(stderr, "[qwen4] missing router %s.gate\n", mp.c_str());
                    return false;
                }
                q4_precompute_affine_sw(ly.moe_router, e->stream);

                /* Check switch_mlp under tpref FIRST, then model.layers.{L}.mlp.switch_mlp (JANGHT2.3!) */
                std::vector<std::string> sw_cands = { mp + ".switch_mlp" };
                if (!is_mtp_ly) {
                    sw_cands.push_back("model.layers." + std::to_string(li) + ".mlp.switch_mlp");
                } else {
                    sw_cands.push_back("mtp.layers." + std::to_string(li) + ".mlp.switch_mlp");
                    sw_cands.push_back("model.mtp.layers." + std::to_string(li) + ".mlp.switch_mlp");
                }
                const TensorStore* sw_ts = nullptr;
                std::string sw_pref;
                for (const auto& sc : sw_cands) {
                    if (has_any_matrix(m_ts, sc + ".gate_proj")) { sw_ts = &m_ts; sw_pref = sc; break; }
                    if (has_any_matrix(s_ts, sc + ".gate_proj")) { sw_ts = &s_ts; sw_pref = sc; break; }
                }

                if (sw_ts != nullptr &&
                    load_moe3d_stacked_proj(*sw_ts, sw_pref + ".gate_proj", ep_start, ep_count, moe_inter, 0u, moe_inter, H, 0u, H, ly.moe_gate3d, tot_bytes) &&
                    load_moe3d_stacked_proj(*sw_ts, sw_pref + ".up_proj",   ep_start, ep_count, moe_inter, 0u, moe_inter, H, 0u, H, ly.moe_up3d,   tot_bytes) &&
                    load_moe3d_stacked_proj(*sw_ts, sw_pref + ".down_proj", ep_start, ep_count, H, 0u, H, moe_inter, 0u, moe_inter, ly.moe_down3d, tot_bytes)) {
                    ly.use_moe3d = true;
                } else {
                    ly.moe_gate3d.free_gpu(); ly.moe_up3d.free_gpu(); ly.moe_down3d.free_gpu();
                    /* Fallback: Per-expert MoE (EXL3 / HF non-stacked) */
                    const TensorStore* ex_ts = nullptr; std::string probe_ep;
                    /* Original HF layout: all experts stacked in one dense tensor. */
                    const bool stacked = q4_find_matrix(m_ts, s_ts, { mp + ".experts.gate_up_proj" }, &ex_ts, probe_ep) &&
                                         q4_has_stacked_experts(*ex_ts, mp + ".experts", E, moe_inter, H);
                    if (!stacked && !q4_find_matrix(m_ts, s_ts, { mp + ".experts.0.gate_proj", mp + ".experts.0.w1" }, &ex_ts, probe_ep)) {
                        fprintf(stderr, "[qwen4] missing MoE experts in %s\n", mp.c_str());
                        return false;
                    }
                    const bool w123 = (probe_ep.size() >= 3u && probe_ep.substr(probe_ep.size() - 3u) == ".w1");
                    /* NVFP4 experts go into one 3D buffer, so the batched expert kernels serve them
                     * (BE_Q4_MOE3D=0 keeps them one by one, for comparison). */
                    const char* m3 = getenv("BE_Q4_MOE3D");
                    const std::string xp = mp + ".experts";
                    ly.use_moe3d = !stacked && !w123 && !(m3 && m3[0] == '0') &&
                        load_moe3d_nvfp4_experts(*ex_ts, xp, "gate_proj", ep_start, ep_count, moe_inter, 0u, moe_inter, H, 0u, H, ly.moe_gate3d, tot_bytes) &&
                        load_moe3d_nvfp4_experts(*ex_ts, xp, "up_proj",   ep_start, ep_count, moe_inter, 0u, moe_inter, H, 0u, H, ly.moe_up3d,   tot_bytes) &&
                        load_moe3d_nvfp4_experts(*ex_ts, xp, "down_proj", ep_start, ep_count, H, 0u, H, moe_inter, 0u, moe_inter, ly.moe_down3d, tot_bytes);
                    if (!ly.use_moe3d && !stacked && !w123 && !(m3 && m3[0] == '0')) {
                        ly.moe_gate3d.free_gpu(); ly.moe_up3d.free_gpu(); ly.moe_down3d.free_gpu();
                        uint64_t ex3d_bytes = 0u;
                        ly.use_moe3d =
                            qwen4_rt_detail::q4_load_exl3_per_expert(*ex_ts, xp, "gate_proj", ep_start, ep_count, moe_inter, H, ly.moe_gate3d, ex3d_bytes) &&
                            qwen4_rt_detail::q4_load_exl3_per_expert(*ex_ts, xp, "up_proj",   ep_start, ep_count, moe_inter, H, ly.moe_up3d,   ex3d_bytes) &&
                            qwen4_rt_detail::q4_load_exl3_per_expert(*ex_ts, xp, "down_proj", ep_start, ep_count, H, moe_inter, ly.moe_down3d, ex3d_bytes);
                        if (ly.use_moe3d) tot_bytes += ex3d_bytes;
                    }
                    if (!ly.use_moe3d) {
                        ly.moe_gate3d.free_gpu(); ly.moe_up3d.free_gpu(); ly.moe_down3d.free_gpu();
                        ly.exp_gate.resize(ep_count);
                        ly.exp_up.resize(ep_count);
                        ly.exp_down.resize(ep_count);
                    }
                    for (uint32_t le = 0u; !ly.use_moe3d && le < ep_count; ++le) {
                        const uint32_t eg = ep_start + le;
                        const std::string ep = mp + ".experts." + std::to_string(eg);
                        if (stacked) {
                            const std::string gu = mp + ".experts.gate_up_proj", dn = mp + ".experts.down_proj";
                            if (!load_matrix(*ex_ts, gu, moe_inter, H, 0, 0, 1, 0, ly.exp_gate[le], tot_bytes, false, eg * 2u * moe_inter) ||
                                !load_matrix(*ex_ts, gu, moe_inter, H, 0, 0, 1, 0, ly.exp_up[le],   tot_bytes, false, eg * 2u * moe_inter + moe_inter) ||
                                !load_matrix(*ex_ts, dn, H, moe_inter, 0, 0, 1, 0, ly.exp_down[le], tot_bytes, false, eg * H)) {
                                fprintf(stderr, "[qwen4] failed to load stacked expert %u in %s\n", eg, mp.c_str());
                                return false;
                            }
                            continue;
                        }
                        if (!load_matrix(*ex_ts, ep + (w123 ? ".w1" : ".gate_proj"), moe_inter, H, 0, 0, 1, 0, ly.exp_gate[le], tot_bytes, false) ||
                            !load_matrix(*ex_ts, ep + (w123 ? ".w3" : ".up_proj"),   moe_inter, H, 0, 0, 1, 0, ly.exp_up[le],   tot_bytes, false) ||
                            !load_matrix(*ex_ts, ep + (w123 ? ".w2" : ".down_proj"), H, moe_inter, 0, 0, 1, 0, ly.exp_down[le], tot_bytes, false)) {
                            fprintf(stderr, "[qwen4] failed to load expert %u in %s\n", eg, mp.c_str());
                            return false;
                        }
                        q4_precompute_affine_sw(ly.exp_gate[le], e->stream);
                        q4_precompute_affine_sw(ly.exp_up[le],   e->stream);
                        q4_precompute_affine_sw(ly.exp_down[le], e->stream);
                    }
                }

                /* Shared expert + shared_expert_gate */
                const TensorStore* sh_ts = nullptr; std::string sh_gp;
                if (q4_find_matrix(m_ts, s_ts, { mp + ".shared_expert.gate_proj", mp + ".shared_experts.gate_proj" }, &sh_ts, sh_gp)) {
                    const std::string sh_pref = sh_gp.substr(0, sh_gp.size() - std::string(".gate_proj").size());
                    const uint32_t si_full    = q4_matrix_rows_hint(*sh_ts, sh_gp, shared_inter);
                    const uint32_t col_align  = qwen4_rt_detail::q4_matrix_col_shard_align(*sh_ts, sh_pref + ".down_proj", si_full);
                    const bool sh_ok = can_shard_shared && q4_shared_expert_can_shard(si_full, ws, col_align);
                    ly.has_shared_expert = true;
                    ly.shared_is_sharded = sh_ok;
                    if (!load_matrix(*sh_ts, sh_pref + ".gate_proj", si_full, H, sh_ok ? sh_row_mode : 0u, sh_ok ? sh_rk : 0u, sh_ok ? sh_ws : 1u, 0u, ly.shared_gate, tot_bytes, false) ||
                        !load_matrix(*sh_ts, sh_pref + ".up_proj",   si_full, H, sh_ok ? sh_row_mode : 0u, sh_ok ? sh_rk : 0u, sh_ok ? sh_ws : 1u, 0u, ly.shared_up,   tot_bytes, false) ||
                        !load_matrix(*sh_ts, sh_pref + ".down_proj", H, si_full, sh_ok ? sh_col_mode : 0u, sh_ok ? sh_rk : 0u, sh_ok ? sh_ws : 1u, 0u, ly.shared_down, tot_bytes, false)) {
                        return false;
                    }
                    q4_precompute_affine_sw(ly.shared_gate, e->stream);
                    q4_precompute_affine_sw(ly.shared_up,   e->stream);
                    q4_precompute_affine_sw(ly.shared_down, e->stream);

                    const TensorStore* sg_ts = nullptr; std::string sgp;
                    if (q4_find_matrix(m_ts, s_ts, { mp + ".shared_expert_gate" }, &sg_ts, sgp)) {
                        ly.has_shared_expert_gate = load_matrix(*sg_ts, sgp, 1u, H, 0, 0, 1, 0, ly.shared_expert_gate, tot_bytes, false);
                        q4_precompute_affine_sw(ly.shared_expert_gate, e->stream);
                    }
                }
            }
            return true;
        };

        /* 8. Load all 40 Trunk Layers */
        layers.resize(L_num);
        for (uint32_t li = 0u; li < L_num; ++li) {
            const std::string lp = is_gguf
                ? ("blk." + std::to_string(li))
                : (tpref + "layers." + std::to_string(li));
            if (!load_one_layer(ts, side_ts, li, lp, false, trunk_plus1, layers[li])) {
                fprintf(stderr, "[qwen4] failed to load trunk layer %u (%s)\n", li, lp.c_str());
                return false;
            }
        }
        if (const char* want = getenv("BE_QWEN4_DENSE_BITS"); want && want[0] && strcmp(want, "0") != 0 &&
            (q4_dense_bits() == 0u || e->opts.tp_world_size > 1u)) {
            fprintf(stderr, "[qwen4] BE_QWEN4_DENSE_BITS=%s ignored: %s\n", want,
                    q4_dense_bits() == 0u ? "only 8 is supported" : "one Spark only");
        }
        if (q4_dense_bits() != 0u && e->opts.tp_world_size <= 1u) { /* not tried on more than one Spark */
            const uint64_t before = tot_bytes;
            uint64_t saved_bytes = 0ULL;
            uint32_t packed_cnt  = 0u;
            uint64_t which = 0ULL;
            uint32_t place = 0u;
            const auto pack = [&](BeMatrix& m, BeMatrix* beside = nullptr) {
                ++place;
                if (q4_maybe_pack_dense(m, e->stream, tot_bytes, saved_bytes, packed_cnt, beside)) which = q4_dense_tag(which, place);
            };
            for (auto& L : layers) {
                if (!L.is_qsa) {
                    pack(L.gdn_qkv);
                    pack(L.gdn_z);
                    pack(L.gdn_out);
                } else {
                    pack(L.q_proj);
                    pack(L.k_proj);
                    pack(L.v_proj);
                    pack(L.o_proj);
                    pack(L.idx_qk_proj);
                    pack(L.idx_q_proj);
                    pack(L.idx_k_proj);
                }
                pack(L.hc_attn.down, &L.hc_attn.down_few);
                pack(L.hc_attn.up, &L.hc_attn.up_few);
                pack(L.hc_mlp.down, &L.hc_mlp.down_few);
                pack(L.hc_mlp.up, &L.hc_mlp.up_few);
                if (L.has_shared_expert) {
                    pack(L.shared_gate);
                    pack(L.shared_up);
                    pack(L.shared_down);
                }
            }
            if (packed_cnt > 0u) {
                dense_bits = which;
                fprintf(stderr, "[qwen4] BE_QWEN4_DENSE_BITS=%u: changed %u BF16 dense matrices to %u bits (saved %.1f MiB)\n",
                        q4_dense_bits(), packed_cnt, q4_dense_bits(), (static_cast<double>(before) - static_cast<double>(tot_bytes)) / (1024.0 * 1024.0));
            }
        }
        shared_inter_loc = 0u;
        for (const auto& ly : layers) {
            if (ly.has_shared_expert) shared_inter_loc = std::max<uint32_t>(shared_inter_loc, ly.shared_gate.N);
        }
        if (shared_inter_loc == 0u) shared_inter_loc = shared_inter;

        /* 9. Load Layer-1 PLE (`--ple-vram` via BE_PLE_MODE=vram vs default O_DIRECT SSD gather) */
        {
            const uint32_t ple_li = kQwen4PleLayer;
            const std::string pp = is_gguf
                ? ("blk." + std::to_string(ple_li) + ".ple")
                : (tpref + "layers." + std::to_string(ple_li) + ".ple");
            const std::string bp = "blk." + std::to_string(ple_li);

            const TensorStore* kp_ts = nullptr; std::string kp_name;
            const TensorStore* vp_ts = nullptr; std::string vp_name;
            const bool has_ple_kv = is_gguf
                ? (q4_find_matrix(ts, side_ts, { bp + ".ple_key", bp + ".ple.key_proj", bp + ".ple_k", bp + ".ple_key_proj" }, &kp_ts, kp_name) &&
                   q4_find_matrix(ts, side_ts, { bp + ".ple_value", bp + ".ple.value_proj", bp + ".ple_v", bp + ".ple_value_proj" }, &vp_ts, vp_name))
                : (q4_find_matrix(ts, side_ts, { pp + ".key_proj" }, &kp_ts, kp_name) &&
                   q4_find_matrix(ts, side_ts, { pp + ".value_proj" }, &vp_ts, vp_name));

            const char* ple_env_off = std::getenv("BE_PLE_MODE");
            const bool ple_disabled = (ple_env_off != nullptr &&
                (std::strcmp(ple_env_off, "off") == 0 || std::strcmp(ple_env_off, "OFF") == 0));

            if (has_ple_kv && !ple_disabled) {
                ple.layer_idx = ple_li;
                ple.is_unsigned = is_gguf ? 1u : 0u;
                ple.hist.reset(ple.eos_id);

                /* Read PLE hash metadata (multipliers [3], head offsets [16], head vocab sizes [16]) */
                auto load_meta_i64 = [&](const std::vector<std::string>& tnames,
                                         const std::vector<std::string>& gkeys,
                                         std::vector<int64_t>& dst) {
                    const TensorStore* mt_ts = nullptr; std::string mn;
                    if (q4_find_tensor(ts, side_ts, tnames, &mt_ts, mn)) {
                        (void)q4_read_i64_vec(*mt_ts, mn, dst);
                    }
                    if (dst.empty() && (is_gguf || side_ts.is_gguf)) {
                        std::string sarch = gguf_arch;
                        if (sarch.empty()) {
                            auto it_sa = side_ts.gguf_str_kv.find("general.architecture");
                            sarch = (it_sa != side_ts.gguf_str_kv.end() && !it_sa->second.empty())
                                ? it_sa->second : std::string("qwen4exp");
                        }
                        for (const auto& gk : gkeys) {
                            auto it = ts.gguf_u64_arr_kv.find(sarch + "." + gk);
                            if (it != ts.gguf_u64_arr_kv.end() && !it->second.empty()) {
                                dst.resize(it->second.size());
                                for (size_t i = 0u; i < it->second.size(); ++i) dst[i] = static_cast<int64_t>(it->second[i]);
                                break;
                            }
                            auto sit = side_ts.gguf_u64_arr_kv.find(sarch + "." + gk);
                            if (sit != side_ts.gguf_u64_arr_kv.end() && !sit->second.empty()) {
                                dst.resize(sit->second.size());
                                for (size_t i = 0u; i < sit->second.size(); ++i) dst[i] = static_cast<int64_t>(sit->second[i]);
                                break;
                            }
                        }
                    }
                };
                load_meta_i64(
                    { pp + ".layer_multipliers", pp + ".ple_embedding.layer_multipliers",
                      pp + ".ple_embedding.ngram_embedding.layer_multipliers",
                      pp + ".ngram_embedding.layer_multipliers",
                      "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.layer_multipliers",
                      "model.layers.1.ple.ple_embedding.ngram_embedding.layer_multipliers",
                      "model.layers.1.ple.layer_multipliers",
                      "layers.1.ple.layer_multipliers", bp + ".ple_multipliers", bp + ".ple.multipliers",
                      bp + ".ple_layer_multipliers", "ple.layer_multipliers", "layer_multipliers" },
                    { "ple.layer_multipliers", "ple.multipliers", "ngram.multipliers" },
                    ple.mults);
                load_meta_i64(
                    { pp + ".ngram_heads_offsets", pp + ".ple_embedding.ngram_heads_offsets", pp + ".head_offsets",
                      pp + ".ple_embedding.ngram_embedding.head_offsets",
                      pp + ".ngram_embedding.head_offsets",
                      "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_offsets",
                      "model.layers.1.ple.ple_embedding.ngram_embedding.head_offsets",
                      "model.layers.1.ple.ngram_heads_offsets",
                      "layers.1.ple.ngram_heads_offsets", bp + ".ple_head_offsets",
                      bp + ".ple_ngram_heads_offsets", "ple.ngram_heads_offsets", "ngram_heads_offsets", "head_offsets" },
                    { "ple.ngram_heads_offsets", "ple.head_offsets" },
                    ple.offsets);
                load_meta_i64(
                    { pp + ".ngram_heads_vocab_sizes", pp + ".ple_embedding.ngram_heads_vocab_sizes", pp + ".head_vocab_sizes",
                      pp + ".ple_embedding.ngram_embedding.head_vocab_sizes",
                      pp + ".ngram_embedding.head_vocab_sizes",
                      "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_vocab_sizes",
                      "model.layers.1.ple.ple_embedding.ngram_embedding.head_vocab_sizes",
                      "model.layers.1.ple.ngram_heads_vocab_sizes",
                      "layers.1.ple.ngram_heads_vocab_sizes", bp + ".ple_head_vocab_sizes",
                      bp + ".ple_ngram_heads_vocab_sizes", "ple.ngram_heads_vocab_sizes", "ngram_heads_vocab_sizes", "head_vocab_sizes" },
                    { "ple.ngram_heads_vocab_sizes", "ple.head_vocab_sizes", "ngram.vocab_sizes" },
                    ple.sizes);
                if (ple.offsets.empty() && !ple.sizes.empty()) {
                    ple.offsets.resize(ple.sizes.size(), 0);
                    for (size_t h = 1u; h < ple.sizes.size(); ++h) {
                        ple.offsets[h] = ple.offsets[h - 1u] + ple.sizes[h - 1u];
                    }
                }
                if (!ple.sizes.empty()) {
                    ple.num_heads = static_cast<uint32_t>(ple.sizes.size());
                    ple.head_dim  = ple.ple_dim / ple.num_heads;
                }

                /* Load PLE projections, norms (tiled if [H] -> [hc_flat]), conv1d */
                const bool ok_pk = load_matrix(*kp_ts, kp_name, hc_flat, ple.ple_dim, 0, 0, 1, 0, ple.key_proj, tot_bytes, false);
                const bool ok_pv = load_matrix(*vp_ts, vp_name, H, ple.ple_dim, 0, 0, 1, 0, ple.value_proj, tot_bytes, false);
                q4_precompute_affine_sw(ple.key_proj,   e->stream);
                q4_precompute_affine_sw(ple.value_proj, e->stream);
                const bool ok_nk = q4_load_vec_tiled_f32(ts, side_ts, { pp + ".norm_key.weight",   bp + ".ple_key_norm.weight",   bp + ".ple_norm_key.weight" },   hc_flat, H, &ple.d_norm_key,   &tot_bytes);
                const bool ok_nq = q4_load_vec_tiled_f32(ts, side_ts, { pp + ".norm_query.weight", bp + ".ple_query_norm.weight", bp + ".ple_norm_query.weight" }, hc_flat, H, &ple.d_norm_query, &tot_bytes);
                const bool ok_nc = q4_load_vec_tiled_f32(ts, side_ts, { pp + ".norm_conv.weight",  bp + ".ple_conv_norm.weight",  bp + ".ple_norm_conv.weight" },  hc_flat, H, &ple.d_norm_conv,  &tot_bytes);
                const bool ok_cw = q4_load_conv_w_f32(ts, side_ts,
                    { pp + ".conv1d_weight", pp + ".conv1d.weight", bp + ".ple_conv1d.weight", bp + ".ple_conv.weight" },
                    hc_flat, ple.conv_k, &ple.d_conv_w, &tot_bytes);

                /* Optional EXL3 ngram head_bias [16, 128] (or [128] tiled across heads) */
                {
                    const TensorStore* hb_ts = nullptr; std::string hb_name;
                    if (q4_find_tensor(ts, side_ts,
                            { pp + ".ple_embedding.ngram_embedding.head_bias",
                              pp + ".ple_embedding.ngram_embedding.head_biases",
                              "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_bias",
                              "model.layers.1.ple.ple_embedding.ngram_embedding.head_bias",
                              pp + ".ngram_embedding.head_bias", pp + ".ngram_embedding.head_biases",
                              "model.layers.1.ple.ngram_embedding.head_bias", "layers.1.ple.ngram_embedding.head_bias",
                              pp + ".head_bias", "ngram_embedding.head_bias", "head_bias" }, &hb_ts, hb_name)) {
                        const TensorEntry* hbe = hb_ts->get(hb_name);
                        std::vector<uint8_t> rhb;
                        if (hbe && hb_ts->read_tensor_host(hb_name, rhb)) {
                            uint64_t ne = 1u; for (uint64_t d : hbe->shape) ne *= d;
                            const size_t full_hb = static_cast<size_t>(ple.num_heads) * ple.head_dim;
                            if (ne == full_hb) {
                                ple.head_biases.resize(full_hb);
                                for (size_t i = 0u; i < full_hb; ++i) {
                                    ple.head_biases[i] = host_elem_to_f32(rhb.data(), hbe->dtype, i);
                                }
                            } else if (ne == ple.head_dim) {
                                ple.head_biases.resize(full_hb);
                                for (uint32_t h = 0u; h < ple.num_heads; ++h) {
                                    for (uint32_t d = 0u; d < ple.head_dim; ++d) {
                                        ple.head_biases[static_cast<size_t>(h) * ple.head_dim + d] =
                                            host_elem_to_f32(rhb.data(), hbe->dtype, d);
                                    }
                                }
                            }
                        }
                    }
                }

                /* Helper to open shard file O_DIRECT (cached by path + fstat size + STATX_DIOALIGN 512B probe!) */
                auto open_ple_fd = [&](const std::string& fpath) -> int {
                    auto it = ple.file_fds.find(fpath);
                    if (it != ple.file_fds.end()) return it->second;
                    int fd = -1;
                    if (e->opts.use_direct_io == 0u || be_spark_dio_open_readonly(fpath.c_str(), &fd) != BE_OK) {
                        fd = open(fpath.c_str(), O_RDONLY);
                    }
                    if (fd >= 0) {
                        struct stat fst{};
                        if (fstat(fd, &fst) == 0 && fst.st_size > 0) {
                            ple.fd_sizes[fd] = static_cast<uint64_t>(fst.st_size);
                        }
                        const size_t probed = qwen4_rt_detail::q4_ple_query_dio_align(fd);
                        if (!ple.dio_align_probed) {
                            ple.dio_align = probed;
                            ple.dio_align_probed = true;
                        } else {
                            ple.dio_align = std::max<size_t>(ple.dio_align, probed);
                        }
                    }
                    ple.file_fds[fpath] = fd;
                    return fd;
                };

                const char* ple_env = std::getenv("BE_PLE_MODE");
                const char* ple_vram_env = std::getenv("BE_PLE_VRAM");
                const bool explicit_vram =
                    (ple_env != nullptr && (
                        std::strcmp(ple_env, "vram") == 0 || std::strcmp(ple_env, "VRAM") == 0 ||
                        std::strcmp(ple_env, "ram")  == 0 || std::strcmp(ple_env, "RAM")  == 0)) ||
                    (ple_vram_env != nullptr && ple_vram_env[0] == '1');
                const bool explicit_ssd =
                    (ple_env != nullptr && (
                        std::strcmp(ple_env, "ssd") == 0 || std::strcmp(ple_env, "SSD") == 0 ||
                        std::strcmp(ple_env, "off") == 0 || std::strcmp(ple_env, "OFF") == 0 ||
                        std::strcmp(ple_env, "0")   == 0));
                const bool ple_mode_is_auto = !explicit_vram && !explicit_ssd;
                bool want_vram = explicit_vram;

                /* Discover PLE embedding shards (128-shard Affine/Dense OR EXL3 sidecar trellis OR GGUF single/sharded table) */
                struct RawPleShard {
                    const TensorStore* store = nullptr;
                    std::string w_name, s_name, b_name;
                    uint32_t fmt = 0u; /* 0=dense, 1=affine, 2=exl3_1d, 3=q8_0, 4=q4_0, 5=gguf_other */
                    uint32_t exl3_var = 2u;
                };
                std::vector<RawPleShard> raw_shards;

                /* Case 1: 128-shard Safetensors / JANG (`shards.{0..N-1}.*`) OR EXL3 (`ple_embedding.ngram_embedding.shard_{0..N-1}.trellis`) */
                for (uint32_t si = 0u; ; ++si) {
                    const std::string sp = pp + ".ngram_embedding.shards." + std::to_string(si);
                    const std::string snum = std::to_string(si);
                    const TensorStore* st_ptr = nullptr; std::string hit;
                    if (q4_find_tensor(ts, side_ts,
                            { sp + ".weight",
                              pp + ".ple_embedding.ngram_embedding.shards." + snum + ".weight",
                              pp + ".ple_embedding.ngram_embedding.shard_" + snum + ".weight",
                              pp + ".ngram_embedding.shard_" + snum + ".weight" }, &st_ptr, hit)) {
                        RawPleShard rs; rs.store = st_ptr; rs.w_name = hit;
                        const std::string base = hit.substr(0, hit.size() - strlen(".weight"));
                        if (st_ptr->has(base + ".scales") && st_ptr->has(base + ".biases")) {
                            rs.s_name = base + ".scales"; rs.b_name = base + ".biases"; rs.fmt = 1u;
                        } else {
                            rs.fmt = 0u;
                        }
                        raw_shards.push_back(std::move(rs));
                    } else if (q4_find_tensor(ts, side_ts,
                            { sp + ".trellis",
                              pp + ".ple_embedding.ngram_embedding.shard_" + snum + ".trellis",
                              pp + ".ngram_embedding.shard_" + snum + ".trellis",
                              "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + snum + ".trellis",
                              "model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + snum + ".trellis",
                              "ngram_embedding.shard_" + snum + ".trellis",
                              "shard_" + snum + ".trellis" }, &st_ptr, hit)) {
                        RawPleShard rs; rs.store = st_ptr; rs.w_name = hit; rs.fmt = 2u;
                        const std::string base = hit.substr(0, hit.size() - std::string("trellis").size());
                        if (st_ptr->has(base + "scales")) rs.s_name = base + "scales";
                        else if (st_ptr->has(base + "row_scales")) rs.s_name = base + "row_scales";
                        rs.exl3_var = st_ptr->has(base + "mcg") ? 1u : (st_ptr->has(base + "qtip") ? 0u : 2u);
                        raw_shards.push_back(std::move(rs));
                    } else {
                        break;
                    }
                }

                /* Case 2: Single EXL3 sidecar trellis (`ngram_embedding.safetensors`) */
                if (raw_shards.empty()) {
                    const TensorStore* st_ptr = nullptr; std::string hit;
                    if (q4_find_tensor(ts, side_ts,
                            { pp + ".ngram_embedding.trellis", "model.layers.1.ple.ngram_embedding.trellis",
                              "layers.1.ple.ngram_embedding.trellis", "ple.ngram_embedding.trellis",
                              "ngram_embedding.trellis", "trellis" }, &st_ptr, hit)) {
                        RawPleShard rs; rs.store = st_ptr; rs.w_name = hit; rs.fmt = 2u;
                        const std::string base = hit.substr(0, hit.size() - std::string("trellis").size());
                        for (const char* sn : { "scales", "row_scales", "scale" }) {
                            if (st_ptr->has(base + sn)) { rs.s_name = base + sn; break; }
                        }
                        rs.exl3_var = st_ptr->has(base + "mcg") ? 1u : (st_ptr->has(base + "qtip") ? 0u : 2u);
                        raw_shards.push_back(std::move(rs));
                    }
                }

                /* Case 3: Single GGUF or Dense/Affine unsharded PLE table */
                if (raw_shards.empty()) {
                    const TensorStore* st_ptr = nullptr; std::string hit;
                    if (q4_find_tensor(ts, side_ts,
                            { bp + ".ple.ngram_embd.weight", bp + ".ple_ngram_embd.weight",
                              bp + ".ple.ngram_embedding.weight", bp + ".ple_embd.weight",
                              "ple.ngram_embd.weight", "per_layer_token_embd.weight",
                              pp + ".ple_embedding.ngram_embedding.weight",
                              pp + ".ngram_embedding.weight", "ngram_embedding.weight" }, &st_ptr, hit)) {
                        const TensorEntry* te = st_ptr->get(hit);
                        if (te) {
                            RawPleShard rs; rs.store = st_ptr; rs.w_name = hit;
                            const std::string base = (hit.size() > 7u && hit.substr(hit.size() - 7u) == ".weight")
                                ? hit.substr(0, hit.size() - 7u) : hit;
                            if (te->dtype == "U32" && st_ptr->has(base + ".scales") && st_ptr->has(base + ".biases")) {
                                rs.s_name = base + ".scales"; rs.b_name = base + ".biases"; rs.fmt = 1u;
                            } else if (te->dtype == "GGUF_Q8_0") {
                                rs.fmt = 3u;
                            } else if (te->dtype == "GGUF_Q4_0") {
                                rs.fmt = 4u;
                            } else if (te->dtype.rfind("GGUF_", 0) == 0) {
                                rs.fmt = 5u;
                            } else {
                                rs.fmt = 0u;
                            }
                            raw_shards.push_back(std::move(rs));
                        }
                    }
                }

                /* Case 4: Optional standalone raw binary `ple.bin` / `ple/ple.bin` dense BF16/F32 table */
                std::string raw_ple_bin_path;
                uint64_t    raw_ple_bin_rows = 0u;
                uint32_t    raw_ple_bin_wdt  = 1u; /* 1 = BF16, 0 = F32 */
                if (raw_shards.empty() && !ple.sizes.empty()) {
                    uint64_t need_r = 0u;
                    for (size_t h = 0u; h < ple.sizes.size(); ++h) {
                        const int64_t off = (h < ple.offsets.size()) ? ple.offsets[h] : 0;
                        need_r = std::max<uint64_t>(need_r, static_cast<uint64_t>(off + ple.sizes[h]));
                    }
                    for (const std::string& cand : { side_base_dir + "/ple.bin", side_base_dir + "/ple/ple.bin" }) {
                        struct stat pst{};
                        if (stat(cand.c_str(), &pst) == 0 && S_ISREG(pst.st_mode) && pst.st_size > 0) {
                            const uint64_t fsz = static_cast<uint64_t>(pst.st_size);
                            const uint64_t rb_f32  = static_cast<uint64_t>(ple.head_dim) * 4u;
                            const uint64_t rb_bf16 = static_cast<uint64_t>(ple.head_dim) * 2u;
                            if (need_r > 0u && fsz == need_r * rb_f32) {
                                raw_ple_bin_path = cand; raw_ple_bin_rows = need_r; raw_ple_bin_wdt = 0u; break;
                            }
                            if (need_r > 0u && fsz >= need_r * rb_bf16 && (fsz % rb_bf16) == 0u) {
                                raw_ple_bin_path = cand; raw_ple_bin_rows = fsz / rb_bf16; raw_ple_bin_wdt = 1u; break;
                            }
                        }
                    }
                }

                /* Dense F8_E4M3 tables need their scale: next to the shard, or one tensor for the whole table */
                ple.fp8_scales.clear();
                ple.fp8_scales.resize(raw_shards.size());
                uint64_t rows_before = 0u;
                for (size_t si = 0u; si < raw_shards.size(); ++si) {
                    const auto& rs = raw_shards[si];
                    const TensorEntry* pw = rs.store->get(rs.w_name);
                    if (!pw || pw->shape.empty()) {
                        fprintf(stderr, "[qwen4] PLE table %s is unreadable\n", rs.w_name.c_str());
                        return false;
                    }
                    const uint64_t rows = pw->shape[0];
                    if (rs.fmt == 0u) {
                        const uint32_t code = q4_dense_table_dtype_code(pw->dtype);
                        if (code == UINT32_MAX || pw->shape.size() != 2u || pw->shape[1] != ple.head_dim) {
                            fprintf(stderr, "[qwen4] PLE table %s: dtype %s or its shape is not supported\n",
                                    rs.w_name.c_str(), pw->dtype.c_str());
                            return false;
                        }
                        if (code == 3u) {
                            const std::string own = rs.w_name + "_scale";
                            const size_t cut = own.rfind(".shard");
                            const std::string whole = (cut == std::string::npos) ? own : (own.substr(0, cut) + ".weight_scale");
                            const TensorStore* sc_ts = nullptr; std::string sn;
                            std::vector<uint8_t> raw;
                            std::vector<float>& sc = ple.fp8_scales[si];
                            if (q4_find_tensor(ts, side_ts, { own, whole }, &sc_ts, sn) && sc_ts->read_tensor_host(sn, raw)) {
                                const TensorEntry* se = sc_ts->get(sn);
                                uint64_t ne = 1u;
                                for (uint64_t d : se->shape) ne *= d;
                                const bool plain = (se->dtype == "F32" || se->dtype == "BF16" || se->dtype == "F16");
                                const uint64_t from = (sn == own) ? 0u : rows_before;
                                if (plain && ne == 1u) {
                                    sc.assign(1u, host_elem_to_f32(raw.data(), se->dtype, 0u));
                                } else if (plain && (sn == own ? ne == rows : ne >= rows_before + rows)) {
                                    sc.resize(static_cast<size_t>(rows));
                                    for (uint64_t r = 0u; r < rows; ++r) {
                                        sc[static_cast<size_t>(r)] = host_elem_to_f32(raw.data(), se->dtype, static_cast<size_t>(from + r));
                                    }
                                }
                            }
                            if (sc.empty()) {
                                fprintf(stderr, "[qwen4] PLE table %s is F8_E4M3, but its weight_scale is missing or has an unknown shape\n",
                                        rs.w_name.c_str());
                                return false;
                            }
                        }
                    }
                    rows_before += rows;
                }
                /* The hash must never point past the table: a short table means shards were missed */
                if (!raw_shards.empty() && !ple.sizes.empty()) {
                    uint64_t need = 0u;
                    for (size_t h = 0u; h < ple.sizes.size(); ++h) {
                        const int64_t off = (h < ple.offsets.size()) ? ple.offsets[h] : 0;
                        need = std::max<uint64_t>(need, static_cast<uint64_t>(off + ple.sizes[h]));
                    }
                    if (rows_before < need) {
                        fprintf(stderr, "[qwen4] PLE table has %llu rows, %llu needed\n",
                                static_cast<unsigned long long>(rows_before), static_cast<unsigned long long>(need));
                        return false;
                    }
                }

                /* Build VRAM or O_DIRECT SSD descriptors (Dense, Affine, & GGUF 32-elem block PLE tables support VRAM pin!) */
                auto q4_gguf_ple_vram_code = [](const std::string& dt) -> uint32_t {
                    if (dt == "GGUF_Q8_0")   return 2u;
                    if (dt == "GGUF_Q4_0")   return 3u;
                    if (dt == "GGUF_IQ4_NL") return 4u;
                    if (dt == "GGUF_Q4_1")   return 5u;
                    if (dt == "GGUF_Q5_0")   return 6u;
                    if (dt == "GGUF_Q5_1")   return 7u;
                    return 0u;
                };
                const bool have_raw_bin = !raw_ple_bin_path.empty() && raw_ple_bin_rows > 0u;
                bool vram_format_ok = (!raw_shards.empty() || have_raw_bin);
                uint64_t ple_table_bytes = 0ULL;
                if (have_raw_bin) {
                    ple_table_bytes = raw_ple_bin_rows * static_cast<uint64_t>(ple.head_dim) *
                                      ((raw_ple_bin_wdt == 0u) ? 4ULL : 2ULL);
                }
                for (size_t si = 0u; si < raw_shards.size(); ++si) {
                    const auto& rs = raw_shards[si];
                    const TensorEntry* pw = rs.store->get(rs.w_name);
                    const bool is_gguf_vram = (pw != nullptr) && ((ple.head_dim & 31u) == 0u) &&
                                              (rs.fmt == 3u || rs.fmt == 4u ||
                                               (rs.fmt == 5u && q4_gguf_ple_vram_code(pw->dtype) != 0u));
                    const bool is_exl3_vram = (pw != nullptr) && (rs.fmt == 2u) && (ple.head_dim <= 256u);
                    if ((!is_gguf_vram && !is_exl3_vram && (rs.fmt != 0u && rs.fmt != 1u)) || !ple.fp8_scales[si].empty()) {
                        vram_format_ok = false;
                        break;
                    }
                    if (!have_raw_bin) {
                        if (pw) ple_table_bytes += pw->byte_len;
                        if (rs.fmt == 1u) {
                            if (const TensorEntry* ps = rs.store->get(rs.s_name)) ple_table_bytes += ps->byte_len;
                            if (const TensorEntry* pb = rs.store->get(rs.b_name)) ple_table_bytes += pb->byte_len;
                        } else if (rs.fmt == 2u && !rs.s_name.empty()) {
                            if (const TensorEntry* ps = rs.store->get(rs.s_name)) ple_table_bytes += ps->byte_len;
                        }
                    }
                }
                if (!want_vram && ple_mode_is_auto && vram_format_ok && ple_table_bytes > 0ULL && !expert_cache.active()) { /* experts need that memory more */
                    const uint64_t avail_b = gpu_avail_bytes();
                    bool auto_pin = be_engram_should_auto_pin_vram(ple_table_bytes, avail_b);
                    if (e->roce && ws > 1u) {
                        uint8_t vote[64]{};
                        vote[0] = auto_pin ? 1u : 0u;
                        int agree = 0;
                        if (be_roce_agree_ctrl_64b(e->roce, vote, &agree) != BE_OK || !agree) {
                            auto_pin = false;
                        }
                    }
                    if (auto_pin) {
                        want_vram = true;
                        if (rank == 0u) {
                            fprintf(stderr,
                                    "[qwen4] --ple auto: pinning %.2f GiB PLE table to VRAM (%.2f GiB free, 8.0 GiB headroom)\n",
                                    static_cast<double>(ple_table_bytes) / (1024.0 * 1024.0 * 1024.0),
                                    static_cast<double>(avail_b) / (1024.0 * 1024.0 * 1024.0));
                        }
                    }
                }
                bool vram_eligible = want_vram && vram_format_ok;

                if (ok_pk && ok_pv && ok_nk && ok_nq && ok_nc && ok_cw &&
                    (!raw_shards.empty() || have_raw_bin) && ple.mults.size() >= 3u && !ple.sizes.empty()) {
                    ple.shard_rows.reserve(have_raw_bin ? 1u : raw_shards.size());
                    if (vram_eligible) {
                        std::vector<PleVramShardDesc> h_descs(have_raw_bin ? 1u : raw_shards.size());
                        bool all_ok = true;
                        if (have_raw_bin) {
                            const size_t nbytes = static_cast<size_t>(raw_ple_bin_rows) * ple.head_dim * ((raw_ple_bin_wdt == 0u) ? 4u : 2u);
                            FILE* bf = fopen(raw_ple_bin_path.c_str(), "rb");
                            uint8_t* dw = nullptr;
                            if (!bf || cudaMalloc(&dw, nbytes) != cudaSuccess || !dw) {
                                if (bf) fclose(bf);
                                if (dw) cudaFree(dw);
                                all_ok = false;
                            } else {
                                constexpr size_t kChunk = 16ULL * 1024ULL * 1024ULL;
                                std::vector<uint8_t> buf(std::min<size_t>(nbytes, kChunk));
                                size_t off = 0u;
                                while (off < nbytes && all_ok) {
                                    const size_t take = std::min<size_t>(nbytes - off, buf.size());
                                    if (fread(buf.data(), 1u, take, bf) != take ||
                                        cudaMemcpy(dw + off, buf.data(), take, cudaMemcpyHostToDevice) != cudaSuccess) {
                                        all_ok = false;
                                    }
                                    off += take;
                                }
#if defined(__linux__)
                                if (fileno(bf) >= 0) (void)posix_fadvise(fileno(bf), 0, 0, POSIX_FADV_DONTNEED);
#endif
                                fclose(bf);
                                if (all_ok) {
                                    ple.shard_rows.push_back(raw_ple_bin_rows);
                                    ple.vram_allocs.push_back(dw);
                                    tot_bytes += nbytes;
                                    PleVramShardDesc vd{};
                                    vd.w = dw; vd.is_affine = 0u; vd.w_dt = raw_ple_bin_wdt;
                                    h_descs[0] = vd;
                                } else {
                                    cudaFree(dw);
                                }
                            }
                        } else {
                            uint8_t* d_ple_hb = nullptr;
                            if (ple.head_biases.size() >= static_cast<size_t>(ple.num_heads) * ple.head_dim) {
                                const size_t hbb = static_cast<size_t>(ple.num_heads) * ple.head_dim * sizeof(float);
                                if (cudaMalloc(&d_ple_hb, hbb) == cudaSuccess) {
                                    cudaMemcpy(d_ple_hb, ple.head_biases.data(), hbb, cudaMemcpyHostToDevice);
                                    ple.vram_allocs.push_back(d_ple_hb);
                                    tot_bytes += hbb;
                                } else {
                                    all_ok = false;
                                }
                            }
                            for (size_t si = 0u; si < raw_shards.size() && all_ok; ++si) {
                                const auto& rs = raw_shards[si];
                                const TensorEntry* pw = rs.store->get(rs.w_name);
                                if (!pw || pw->shape.empty()) { all_ok = false; break; }
                                ple.shard_rows.push_back(pw->shape[0]);
                                PleVramShardDesc vd{};
                                uint8_t* dw = nullptr;
                                const size_t w_nbytes = static_cast<size_t>(pw->byte_len);
                                if (w_nbytes >= (64ULL << 20) && !pw->file.empty()) {
                                    /* Stream large single-shard (e.g. 10.7 GiB GGUF IQ4_NL) directly in 16 MiB chunks (zero double-RAM peak!) */
                                    FILE* wf = fopen(pw->file.c_str(), "rb");
                                    if (!wf || fseeko(wf, static_cast<off_t>(pw->data_off), SEEK_SET) != 0 ||
                                        cudaMalloc(&dw, w_nbytes) != cudaSuccess || !dw) {
                                        if (wf) fclose(wf);
                                        if (dw) cudaFree(dw);
                                        all_ok = false; break;
                                    }
                                    constexpr size_t kChunk = 16ULL * 1024ULL * 1024ULL;
                                    std::vector<uint8_t> buf(kChunk);
                                    size_t off = 0u;
                                    while (off < w_nbytes && all_ok) {
                                        const size_t take = std::min<size_t>(w_nbytes - off, kChunk);
                                        if (fread(buf.data(), 1u, take, wf) != take ||
                                            cudaMemcpy(dw + off, buf.data(), take, cudaMemcpyHostToDevice) != cudaSuccess) {
                                            all_ok = false;
                                        }
                                        off += take;
                                    }
#if defined(__linux__)
                                    if (fileno(wf) >= 0) {
                                        (void)posix_fadvise(fileno(wf), static_cast<off_t>(pw->data_off),
                                                            static_cast<off_t>(w_nbytes), POSIX_FADV_DONTNEED);
                                    }
#endif
                                    fclose(wf);
                                    if (!all_ok) { cudaFree(dw); break; }
                                } else {
                                    std::vector<uint8_t> rw;
                                    if (!rs.store->read_tensor_host(rs.w_name, rw)) { all_ok = false; break; }
                                    if (cudaMalloc(&dw, rw.size()) != cudaSuccess) { all_ok = false; break; }
                                    cudaMemcpy(dw, rw.data(), rw.size(), cudaMemcpyHostToDevice);
                                }
                                ple.vram_allocs.push_back(dw);
                                tot_bytes += w_nbytes;
                                vd.w = dw;
                                if (rs.fmt == 1u) {
                                    const TensorEntry* ps = rs.store->get(rs.s_name);
                                    const TensorEntry* pb = rs.store->get(rs.b_name);
                                    std::vector<uint8_t> rsv, rbv;
                                    if (!ps || !pb || !rs.store->read_tensor_host(rs.s_name, rsv) || !rs.store->read_tensor_host(rs.b_name, rbv)) {
                                        all_ok = false; break;
                                    }
                                    uint8_t *ds = nullptr, *db = nullptr;
                                    if (cudaMalloc(&ds, rsv.size()) != cudaSuccess || cudaMalloc(&db, rbv.size()) != cudaSuccess) {
                                        if (ds) cudaFree(ds);
                                        if (db) cudaFree(db);
                                        all_ok = false; break;
                                    }
                                    cudaMemcpy(ds, rsv.data(), rsv.size(), cudaMemcpyHostToDevice);
                                    cudaMemcpy(db, rbv.data(), rbv.size(), cudaMemcpyHostToDevice);
                                    ple.vram_allocs.push_back(ds);
                                    ple.vram_allocs.push_back(db);
                                    tot_bytes += rsv.size() + rbv.size();
                                    const uint32_t wpr = static_cast<uint32_t>(pw->shape.back());
                                    const uint32_t gpr = static_cast<uint32_t>(ps->shape.back());
                                    vd.s = ds; vd.b = db;
                                    vd.is_affine = 1u;
                                    vd.bits = (wpr * 32u) / ple.head_dim;
                                    vd.gs   = (gpr > 0u) ? (ple.head_dim / gpr) : ple.head_dim;
                                    vd.wpr  = wpr; vd.gpr = gpr;
                                    vd.s_dt = q4_dtype_code(ps->dtype);
                                    vd.b_dt = q4_dtype_code(pb->dtype);
                                } else if (rs.fmt == 2u) {
                                    const uint32_t u16_mul  = (pw->dtype == "U32" || pw->dtype == "I32") ? 2u : 1u;
                                    const uint32_t wpr_u16  = static_cast<uint32_t>(pw->shape.back()) * u16_mul;
                                    const uint32_t hd_div16 = ple.head_dim >> 4u;
                                    uint32_t bitord = 0u, bits2 = 0u;
                                    if (hd_div16 > 0u && wpr_u16 > 1u &&
                                        ((wpr_u16 - 1u) % hd_div16) == 0u && (wpr_u16 % hd_div16) != 0u) {
                                        bitord = 2u;
                                        bits2  = ((wpr_u16 - 1u) * 32u) / ple.head_dim;
                                    } else {
                                        bitord = 0u;
                                        bits2  = (wpr_u16 * 32u) / ple.head_dim;
                                    }
                                    if (bits2 == 0u || wpr_u16 > 260u) { all_ok = false; break; }
                                    uint8_t* ds = nullptr;
                                    uint32_t s_dt = 0u;
                                    if (!rs.s_name.empty()) {
                                        const TensorEntry* ps = rs.store->get(rs.s_name);
                                        std::vector<uint8_t> rsv;
                                        if (!ps || !rs.store->read_tensor_host(rs.s_name, rsv)) { all_ok = false; break; }
                                        if (cudaMalloc(&ds, rsv.size()) != cudaSuccess) { all_ok = false; break; }
                                        cudaMemcpy(ds, rsv.data(), rsv.size(), cudaMemcpyHostToDevice);
                                        ple.vram_allocs.push_back(ds);
                                        tot_bytes += rsv.size();
                                        s_dt = q4_dtype_code(ps->dtype);
                                    }
                                    vd.is_affine = 8u;
                                    vd.s         = ds;
                                    vd.b         = d_ple_hb;
                                    vd.bits      = bits2;
                                    vd.gs        = rs.exl3_var;
                                    vd.wpr       = wpr_u16;
                                    vd.gpr       = bitord;
                                    vd.s_dt      = s_dt;
                                } else if (rs.fmt == 3u || rs.fmt == 4u || rs.fmt == 5u) {
                                    const uint32_t gcode = q4_gguf_ple_vram_code(pw->dtype);
                                    const size_t rbytes  = q4_gguf_row_bytes(pw->dtype, ple.head_dim);
                                    if (gcode == 0u || rbytes == 0u) { all_ok = false; break; }
                                    vd.is_affine = gcode;
                                    vd.wpr       = static_cast<uint32_t>(rbytes);
                                } else {
                                    vd.is_affine = 0u;
                                    vd.w_dt = q4_dtype_code(pw->dtype);
                                }
                                h_descs[si] = vd;
                            }
                        }
                        if (all_ok) {
                            cudaMalloc(&ple.d_vram_shards, h_descs.size() * sizeof(PleVramShardDesc));
                            cudaMemcpy(ple.d_vram_shards, h_descs.data(), h_descs.size() * sizeof(PleVramShardDesc), cudaMemcpyHostToDevice);
                            tot_bytes += h_descs.size() * sizeof(PleVramShardDesc);
                            /* Upload pure-GPU PLE hash tables for CUDA Graph M=1 decode! */
                            if (ple.num_heads <= 32u && ple.mults.size() >= 3u && !ple.sizes.empty() && !ple.shard_rows.empty()) {
                                cudaMalloc(&ple.d_ple_hist, 2u * sizeof(int32_t));
                                const int32_t init_h[2] = { ple.hist.prev2, ple.hist.prev1 };
                                cudaMemcpy(ple.d_ple_hist, init_h, sizeof(init_h), cudaMemcpyHostToDevice);
                                cudaMalloc(&ple.d_ple_mults, 3u * sizeof(int64_t));
                                cudaMemcpy(ple.d_ple_mults, ple.mults.data(), 3u * sizeof(int64_t), cudaMemcpyHostToDevice);
                                cudaMalloc(&ple.d_ple_sizes, ple.sizes.size() * sizeof(int64_t));
                                cudaMemcpy(ple.d_ple_sizes, ple.sizes.data(), ple.sizes.size() * sizeof(int64_t), cudaMemcpyHostToDevice);
                                if (!ple.offsets.empty()) {
                                    cudaMalloc(&ple.d_ple_offsets, ple.offsets.size() * sizeof(int64_t));
                                    cudaMemcpy(ple.d_ple_offsets, ple.offsets.data(), ple.offsets.size() * sizeof(int64_t), cudaMemcpyHostToDevice);
                                }
                                cudaMalloc(&ple.d_ple_shard_rows, ple.shard_rows.size() * sizeof(uint64_t));
                                cudaMemcpy(ple.d_ple_shard_rows, ple.shard_rows.data(), ple.shard_rows.size() * sizeof(uint64_t), cudaMemcpyHostToDevice);
                            }
                            ple.vram_mode = true;
                        } else {
                            for (void* p : ple.vram_allocs) cudaFree(p);
                            ple.vram_allocs.clear();
                            ple.shard_rows.clear();
                            vram_eligible = false;
                        }
                    }

                    if (!ple.vram_mode) {
                        if (have_raw_bin) {
                            ple.shard_rows.push_back(raw_ple_bin_rows);
                            ple.file_shards.resize(1u);
                            ple.extra_gguf_dtypes.resize(1u);
                            PleFileShardDesc sd{};
                            sd.fd_w   = open_ple_fd(raw_ple_bin_path);
                            sd.off_w  = 0u;
                            sd.format = 0u;
                            sd.w_dt   = raw_ple_bin_wdt;
                            ple.file_shards[0] = sd;
                        } else {
                            ple.file_shards.resize(raw_shards.size());
                            ple.extra_gguf_dtypes.resize(raw_shards.size());
                            for (size_t si = 0u; si < raw_shards.size(); ++si) {
                                const auto& rs = raw_shards[si];
                                const TensorEntry* pw = rs.store->get(rs.w_name);
                                ple.shard_rows.push_back(pw->shape[0]);
                                PleFileShardDesc sd{};
                                sd.fd_w   = open_ple_fd(pw->file);
                                sd.off_w  = pw->data_off;
                                sd.format = rs.fmt;
                                if (rs.fmt == 0u) {
                                    sd.w_dt = q4_dense_table_dtype_code(pw->dtype);
                                    if (!ple.fp8_scales[si].empty()) {
                                        sd.fp8_scales  = ple.fp8_scales[si].data();
                                        sd.fp8_per_row = (ple.fp8_scales[si].size() > 1u) ? 1u : 0u;
                                    }
                                } else if (rs.fmt == 1u) {
                                    const TensorEntry* ps = rs.store->get(rs.s_name);
                                    const TensorEntry* pb = rs.store->get(rs.b_name);
                                    sd.fd_s  = open_ple_fd(ps->file); sd.off_s = ps->data_off;
                                    sd.fd_b  = open_ple_fd(pb->file); sd.off_b = pb->data_off;
                                    sd.wpr   = static_cast<uint32_t>(pw->shape.back());
                                    sd.gpr   = static_cast<uint32_t>(ps->shape.back());
                                    sd.bits  = (sd.wpr * 32u) / ple.head_dim;
                                    sd.gs    = (sd.gpr > 0u) ? (ple.head_dim / sd.gpr) : ple.head_dim;
                                    sd.s_dt  = q4_dtype_code(ps->dtype);
                                    sd.b_dt  = q4_dtype_code(pb->dtype);
                                } else if (rs.fmt == 2u) {
                                    const uint32_t u16_mul = (pw->dtype == "U32" || pw->dtype == "I32") ? 2u : 1u;
                                    sd.wpr      = static_cast<uint32_t>(pw->shape.back()) * u16_mul;
                                    sd.exl3_var = rs.exl3_var;
                                    const uint32_t hd_div16 = ple.head_dim >> 4u;
                                    if (hd_div16 > 0u && sd.wpr > 1u &&
                                        ((sd.wpr - 1u) % hd_div16) == 0u && (sd.wpr % hd_div16) != 0u) {
                                        /* Inline-scale circular mul1 row-trellis (e.g. wpr=65, hd=128 -> K=8, bits2=16) */
                                        sd.exl3_bitord = 2u;
                                        sd.bits        = ((sd.wpr - 1u) * 32u) / ple.head_dim;
                                    } else {
                                        sd.exl3_bitord = 0u;
                                        sd.bits        = (sd.wpr * 32u) / ple.head_dim;
                                    }
                                    if (!rs.s_name.empty()) {
                                        if (const TensorEntry* ps = rs.store->get(rs.s_name)) {
                                            sd.fd_s = open_ple_fd(ps->file);
                                            sd.off_s = ps->data_off;
                                            sd.s_dt = q4_dtype_code(ps->dtype);
                                        }
                                    }
                                    if (ple.head_biases.size() >= static_cast<size_t>(ple.num_heads) * ple.head_dim) {
                                        sd.head_biases = ple.head_biases.data();
                                    }
                                } else if (rs.fmt == 5u) {
                                    ple.extra_gguf_dtypes[si] = pw->dtype;
                                }
                                ple.file_shards[si] = sd;
                            }
                        }
                        /* Persistent zero-dep sliding-window QD=256 Linux io_uring + bounded hot-row RAM LRU
                         * (`BE_PLE_RAM_MB`, default 128 MB) + 7 ms rotating-LBA O_DIRECT APST keepalive! */
                        (void)ple.raw_uring.init(256u);
                        (void)ple.lru_cache.init(ple.head_dim, Q4PleTokenLruCache::env_budget_bytes(128u));
                        if (e->opts.use_direct_io != 0u) {
                            const uint32_t ka_ms = Q4NvmeKeepalive::env_interval_ms(7u);
                            if (ka_ms > 0u) {
                                for (const auto& sd : ple.file_shards) {
                                    if (sd.fd_w >= 0) {
                                        auto it_sz = ple.fd_sizes.find(sd.fd_w);
                                        if (it_sz != ple.fd_sizes.end() && it_sz->second >= 4096u) {
                                            (void)ple.keepalive.start(sd.fd_w, it_sz->second, ka_ms, 4096u);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    const uint32_t hist_len = (ple.conv_k - 1u) * ple.ngram_size;
                    const size_t cst_b = static_cast<size_t>(hist_len) * hc_flat * sizeof(float);
                    cudaMalloc(&ple.d_conv_st, cst_b);
                    cudaMemset(ple.d_conv_st, 0, cst_b);
                    kv_tot += cst_b;
                    ple.active = true;
                } else {
                    /* The model was trained with this table. Running without it gives half-sensible text, so say what is missing. */
                    fprintf(stderr, "[qwen4] PLE incomplete in %s: table shards=%zu multipliers=%zu heads=%zu key=%d value=%d "
                                    "norm_key=%d norm_query=%d norm_conv=%d conv=%d\n",
                            pp.c_str(), raw_shards.size(), ple.mults.size(), ple.sizes.size(),
                            ok_pk, ok_pv, ok_nk, ok_nq, ok_nc, ok_cw);
                    return false;
                }
            }
        }

        /* 10. Optional Native MTP Block (`mtp.*`, `language_model.mtp.*`, `model.mtp.*`, GGUF `blk.40.*`, EXL3 `mtp4.safetensors`) */
        const char* no_mtp_env = std::getenv("BE_NO_MTP");
        const bool allow_mtp = cfg_allow_mtp && !(no_mtp_env != nullptr && no_mtp_env[0] == '1');
        if (allow_mtp) {
            auto load_norm_tiled = [&](const std::vector<std::string>& names, uint32_t target_len,
                                       float** out_d, bool default_p1, bool& out_p1) -> bool {
                const TensorStore* hit_ts = nullptr; std::string hit_n;
                if (!q4_find_tensor(ts, side_ts, names, &hit_ts, hit_n)) return false;
                double mean_v = 0.0;
                if (!is_gguf && q4_tensor_mean(*hit_ts, hit_n, mean_v)) {
                    out_p1 = (mean_v <= 0.65);
                } else {
                    out_p1 = default_p1;
                }
                const TensorEntry* te = hit_ts->get(hit_n);
                std::vector<uint8_t> raw;
                if (!te || !hit_ts->read_tensor_host(hit_n, raw)) return false;
                uint64_t ne = 1u; for (uint64_t d : te->shape) ne *= d;
                if (ne != target_len && ne != H) return false;
                std::vector<float> f32(target_len);
                if (ne == target_len) {
                    for (uint32_t i = 0u; i < target_len; ++i) f32[i] = host_elem_to_f32(raw.data(), te->dtype, i);
                } else {
                    for (uint32_t s = 0u; s < target_len / H; ++s) {
                        for (uint32_t d = 0u; d < H; ++d) {
                            f32[s * H + d] = host_elem_to_f32(raw.data(), te->dtype, d);
                        }
                    }
                }
                cudaMalloc(out_d, target_len * sizeof(float));
                cudaMemcpy(*out_d, f32.data(), target_len * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += target_len * sizeof(float);
                return true;
            };

            bool mtp_found = false;
            if (is_gguf) {
                const std::string mlp = "blk." + std::to_string(L_num);
                if (ts.has(mlp + ".nextn.enorm.weight") && ts.has(mlp + ".nextn.hnorm.weight") &&
                    has_any_matrix(ts, mlp + ".attn_q")) {
                    mtp.layer_plus1   = false;
                    mtp.grouped_hnorm = true;
                    bool ok_e = load_norm_tiled({ mlp + ".nextn.enorm.weight" }, H, &mtp.d_pre_norm_emb, false, mtp.pre_emb_plus1);
                    bool ok_h = load_norm_tiled({ mlp + ".nextn.hnorm.weight" }, hc_flat, &mtp.d_pre_norm_hid, false, mtp.pre_hid_plus1);
                    bool ok_fc = false;
                    const TensorStore* t_ptr = nullptr; std::string nm_e, nm_h;
                    if (q4_find_matrix(ts, side_ts, { mlp + ".nextn.fc_embedding", mlp + ".nextn.embed_proj", mlp + ".nextn.e_proj" }, &t_ptr, nm_e) &&
                        q4_find_matrix(ts, side_ts, { mlp + ".nextn.fc_hidden",    mlp + ".nextn.hidden_proj", mlp + ".nextn.h_proj" }, &t_ptr, nm_h)) {
                        const uint32_t er = q4_matrix_rows_hint(ts, nm_e, H);
                        const uint32_t hr = q4_matrix_rows_hint(ts, nm_h, H);
                        mtp.fc_emb_is_flat = (er == hc_flat);
                        mtp.fc_hid_is_flat = (hr == hc_flat);
                        ok_fc = load_matrix(ts, nm_e, mtp.fc_emb_is_flat ? hc_flat : H, H, 0, 0, 1, 0, mtp.fc_emb, tot_bytes, false) &&
                                load_matrix(ts, nm_h, mtp.fc_hid_is_flat ? hc_flat : H, mtp.fc_hid_is_flat ? hc_flat : H, 0, 0, 1, 0, mtp.fc_hid, tot_bytes, false);
                    } else if (has_any_matrix(ts, mlp + ".nextn.eh_proj")) {
                        const TensorEntry* eh_te = ts.get(mlp + ".nextn.eh_proj.weight");
                        const uint32_t eh_n = (eh_te && eh_te->shape.size() >= 1u) ? static_cast<uint32_t>(eh_te->shape[0]) : H;
                        const uint32_t eh_k = (eh_te && eh_te->shape.size() >= 2u) ? static_cast<uint32_t>(eh_te->shape[1]) : (2u * H);
                        if (eh_n == hc_flat && eh_k == H + hc_flat) {
                            mtp.fc_emb_is_flat = true;
                            mtp.fc_hid_is_flat = true;
                            ok_fc = load_matrix(ts, mlp + ".nextn.eh_proj", hc_flat, eh_k, 0, 0, 1, 0, mtp.fc_emb, tot_bytes, false, 0u, {}, 0u, H) &&
                                    load_matrix(ts, mlp + ".nextn.eh_proj", hc_flat, eh_k, 0, 0, 1, 0, mtp.fc_hid, tot_bytes, false, 0u, {}, H, hc_flat);
                        } else {
                            mtp.fc_emb_is_flat = false;
                            mtp.fc_hid_is_flat = false;
                            ok_fc = load_matrix(ts, mlp + ".nextn.eh_proj", H, 2u * H, 0, 0, 1, 0, mtp.fc_emb, tot_bytes, false, 0u, {}, 0u, H) &&
                                    load_matrix(ts, mlp + ".nextn.eh_proj", H, 2u * H, 0, 0, 1, 0, mtp.fc_hid, tot_bytes, false, 0u, {}, H, H);
                        }
                    }
                    bool ok_mix = load_hc_block(
                        ts, side_ts,
                        { mlp + ".nextn.hc_head_norm.weight", mlp + ".nextn.hc_mixer_norm.weight",
                          mlp + ".nextn.output_hc_norm.weight", mlp + ".nextn.shared_head_hc_norm.weight",
                          mlp + ".nextn.hyper_connection_mixer.hc_norm.weight" },
                        {},
                        { mlp + ".nextn.hc_head_down", mlp + ".nextn.hc_mixer_down",
                          mlp + ".nextn.output_hc_down", mlp + ".nextn.shared_head_hc_down",
                          mlp + ".nextn.hyper_connection_mixer.input_mix_weight_down" },
                        { mlp + ".nextn.hc_head_up", mlp + ".nextn.hc_mixer_up",
                          mlp + ".nextn.output_hc_up", mlp + ".nextn.shared_head_hc_up",
                          mlp + ".nextn.hyper_connection_mixer.input_mix_weight_up" },
                        {}, false, false, mtp.hc_final);
                    if (!ok_mix) { mtp.share_trunk_hc_final = true; ok_mix = true; }
                    if (const TensorEntry* mn = ts.get(mlp + ".nextn.shared_head_norm.weight")) {
                        uint64_t ne = 1u; for (uint64_t d : mn->shape) ne *= d;
                        if (ne == H) load_vec_f32(ts, mlp + ".nextn.shared_head_norm.weight", &mtp.d_final_norm, nullptr, &tot_bytes);
                    }
                    mtp.layers.resize(1u);
                    if (ok_e && ok_h && ok_fc && ok_mix && load_one_layer(ts, side_ts, 0u, mlp, true, false, mtp.layers[0])) {
                        mtp_found = true;
                    } else {
                        mtp.free_gpu();
                    }
                }
            } else {
                std::string mpref_mtp;
                bool mtp_prefix_found = false;
                for (const char* cand : { "mtp.", "language_model.mtp.", "model.mtp.", "" }) {
                    const std::string p(cand);
                    const TensorStore* dummy = nullptr; std::string h;
                    if (q4_find_matrix(ts, side_ts, { p + "layers.0.self_attn.q_proj" }, &dummy, h) &&
                        q4_find_matrix(ts, side_ts, { p + "fc_embedding" }, &dummy, h) &&
                        q4_find_matrix(ts, side_ts, { p + "fc_hidden" }, &dummy, h)) {
                        mpref_mtp = p;
                        mtp_prefix_found = true;
                        break;
                    }
                }
                if (mtp_prefix_found) {
                    mtp.layer_plus1 = trunk_plus1;
                    {
                        const TensorStore* mht = nullptr; std::string mhn;
                        double mh_mean = 0.0;
                        if (q4_find_tensor(ts, side_ts, { mpref_mtp + "layers.0.attn_hyper_connection.hc_norm.weight" }, &mht, mhn) &&
                            q4_tensor_mean(*mht, mhn, mh_mean)) {
                            mtp.layer_plus1 = (mh_mean <= 0.65);
                        }
                    }
                    bool ok_e = load_norm_tiled({ mpref_mtp + "pre_fc_norm_embedding.weight" }, H, &mtp.d_pre_norm_emb, mtp_pre_default_p1, mtp.pre_emb_plus1);
                    bool ok_h = load_norm_tiled({ mpref_mtp + "pre_fc_norm_hidden.weight" },    hc_flat, &mtp.d_pre_norm_hid, mtp_pre_default_p1, mtp.pre_hid_plus1);

                    const TensorStore *fe_ts = nullptr, *fh_ts = nullptr;
                    std::string fe_p, fh_p;
                    bool ok_fc = false;
                    if (q4_find_matrix(ts, side_ts, { mpref_mtp + "fc_embedding" }, &fe_ts, fe_p) &&
                        q4_find_matrix(ts, side_ts, { mpref_mtp + "fc_hidden" },    &fh_ts, fh_p)) {
                        const uint32_t er = q4_matrix_rows_hint(*fe_ts, fe_p, H);
                        const uint32_t hr = q4_matrix_rows_hint(*fh_ts, fh_p, H);
                        mtp.fc_emb_is_flat = (er == hc_flat);
                        mtp.fc_hid_is_flat = (hr == hc_flat);
                        ok_fc = load_matrix(*fe_ts, fe_p, mtp.fc_emb_is_flat ? hc_flat : H, H, 0, 0, 1, 0, mtp.fc_emb, tot_bytes, false) &&
                                load_matrix(*fh_ts, fh_p, mtp.fc_hid_is_flat ? hc_flat : H, mtp.fc_hid_is_flat ? hc_flat : H, 0, 0, 1, 0, mtp.fc_hid, tot_bytes, false);
                        q4_precompute_affine_sw(mtp.fc_emb, e->stream);
                        q4_precompute_affine_sw(mtp.fc_hid, e->stream);
                    }
                    bool ok_mix = load_hc_st(ts, side_ts, mpref_mtp + "hyper_connection_mixer", false, mtp.layer_plus1, mtp.hc_final);
                    if (!ok_mix) { mtp.share_trunk_hc_final = true; ok_mix = true; }
                    {
                        const TensorStore* fn_ts = nullptr; std::string fn_n;
                        if (q4_find_tensor(ts, side_ts, { mpref_mtp + "norm.weight" }, &fn_ts, fn_n)) {
                            const TensorEntry* fne = fn_ts->get(fn_n);
                            uint64_t ne = 1u; if (fne) for (uint64_t d : fne->shape) ne *= d;
                            if (ne == H) load_vec_f32(*fn_ts, fn_n, &mtp.d_final_norm, nullptr, &tot_bytes);
                        }
                    }

                    uint32_t n_mtp = 0u;
                    while (true) {
                        const TensorStore* d_ts = nullptr; std::string d_n;
                        if (!q4_find_matrix(ts, side_ts, { mpref_mtp + "layers." + std::to_string(n_mtp) + ".self_attn.q_proj" }, &d_ts, d_n)) break;
                        ++n_mtp;
                    }
                    if (ok_e && ok_h && ok_fc && ok_mix && n_mtp > 0u) {
                        mtp.layers.resize(n_mtp);
                        bool all_ly = true;
                        for (uint32_t mi = 0u; mi < n_mtp && all_ly; ++mi) {
                            all_ly = load_one_layer(ts, side_ts, mi, mpref_mtp + "layers." + std::to_string(mi), true, mtp.layer_plus1, mtp.layers[mi]);
                        }
                        if (all_ly) mtp_found = true;
                        else mtp.free_gpu();
                    } else {
                        mtp.free_gpu();
                    }
                }
            }
            mtp.loaded = mtp_found;
        }

        /* 11. Persistent d_last_h4 + populate e->info & engine metadata! */
        cudaMalloc(&d_last_h4, static_cast<size_t>(hc_flat) * sizeof(float));
        cudaMemset(d_last_h4, 0, static_cast<size_t>(hc_flat) * sizeof(float));
        zero_replay_supported = (gdn_hv == 2u * gdn_hk && gdn_dk == 128u && gdn_dv == 128u &&
                                 gdn_conv_k >= 2u && gdn_conv_k <= 8u && idx_block_size > 0u);
        zero_replay_idx_block_size = (idx_block_size > 0u) ? idx_block_size : 4u;

        snprintf(e->info.arch_name, sizeof(e->info.arch_name), "%s", arch_str.c_str());
        if (!layers.empty()) {
            const Layer& L0 = layers[0];
            if (L0.use_moe3d && L0.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_JANGT &&
                L0.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_JANGH2) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "JANGHT (JANGT %.1fb+JANGH2 %ub)", 0.5 * L0.moe_gate3d.bits, L0.moe_down3d.bits);
            } else if (L0.use_moe3d && L0.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_AFFINE) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "JANG-Affine (%ub g%u)", L0.moe_gate3d.bits, L0.moe_gate3d.gs);
            } else if (L0.use_moe3d && L0.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_EXL3) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "EXL3-3D (%.1fbpw native)", 0.5 * L0.moe_gate3d.eff_exl3_bits2());
            } else if (L0.use_gguf_moe) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "GGUF-3D-native");
            } else if (is_gguf) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "GGUF-native");
            } else if (!L0.exp_gate.empty() && L0.exp_gate[0].kind == MAT_EXL3) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary),
                         "EXL3 (%.1fbpw native)", 0.5 * L0.exp_gate[0].bits);
            } else if (!L0.exp_gate.empty() && L0.exp_gate[0].kind == MAT_BF16) {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "BF16");
            } else {
                snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Qwen4-native");
            }
        }
        e->info.num_layers        = L_num;
        e->info.hidden_size       = H;
        e->info.intermediate_size = moe_inter;
        e->info.num_q_heads       = Hq;
        e->info.num_kv_heads      = Hkv;
        e->info.head_dim          = Hd;
        e->info.vocab_size        = V;
        e->info.num_experts       = E;
        e->info.top_k             = top_k;
        e->info.is_bert           = 0u;
        e->q_heads_loc            = Hq_loc;
        e->kv_heads_loc           = Hkv_loc;
        e->inter_loc              = shared_inter_loc;
        e->rms_eps                = eps;
        e->post_norm_eps          = eps;
        e->rmsnorm_unit_offset    = trunk_plus1;

        /* Enable Safe Pure-GPU Decode & SpecDec Verify CUDA Graphs (including default SSD PLE via hoisted gather!) */
        bool all_moe3d = !layers.empty();
        bool any_moe3d = false, any_gguf_moe = false;
        bool need_rg = false, need_ru = false, need_ar = false, need_ut = false;
        uint32_t max_k_pad = H, max_n_pad = moe_inter;
        for (const auto& L : layers) {
            if (!L.use_moe3d && !L.use_gguf_moe) { all_moe3d = false; break; }
            if (L.use_gguf_moe) { any_gguf_moe = true; continue; }
            any_moe3d = true;
            if (L.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 || L.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_EXL3) need_rg = true;
            if (L.moe_up3d.kind   == bloodengine::spark::moe3d::MOE3D_JANGH2 || L.moe_up3d.kind   == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_up3d.kind   == bloodengine::spark::moe3d::MOE3D_EXL3) need_ru = true;
            if (L.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 || L.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_EXL3) need_ar = true;
            if (L.moe_up3d.kind   != L.moe_gate3d.kind) need_ut = true;
            if (L.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_EXL3) {
                max_k_pad = std::max(max_k_pad, L.moe_gate3d.eff_exl3_k_pad());
                max_n_pad = std::max(max_n_pad, L.moe_gate3d.eff_exl3_n_pad());
            }
        }
        bool all_mtp_moe3d = mtp.loaded && !mtp.layers.empty();
        if (all_mtp_moe3d) {
            for (const auto& ML : mtp.layers) {
                if (!ML.use_moe3d && !ML.use_gguf_moe) { all_mtp_moe3d = false; break; }
                if (ML.use_gguf_moe) { any_gguf_moe = true; continue; }
                any_moe3d = true;
                if (ML.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 || ML.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_JANGT || ML.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_EXL3) need_rg = true;
                if (ML.moe_up3d.kind   == bloodengine::spark::moe3d::MOE3D_JANGH2 || ML.moe_up3d.kind   == bloodengine::spark::moe3d::MOE3D_JANGT || ML.moe_up3d.kind   == bloodengine::spark::moe3d::MOE3D_EXL3) need_ru = true;
                if (ML.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_JANGH2 || ML.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_JANGT || ML.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_EXL3) need_ar = true;
                if (ML.moe_up3d.kind   != ML.moe_gate3d.kind) need_ut = true;
                if (ML.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_EXL3) {
                    max_k_pad = std::max(max_k_pad, ML.moe_gate3d.eff_exl3_k_pad());
                    max_n_pad = std::max(max_n_pad, ML.moe_gate3d.eff_exl3_n_pad());
                }
            }
        }
        /* Record max EXL3 padded N across all non-MoE matrices so e->d_exl3_yh is pre-allocated before graph capture */
        max_exl3_npad = 0u;
        auto chk_exl3_mat = [&](const BeMatrix& m) {
            if (m.kind == MAT_EXL3 && m.exl3_n_pad > max_exl3_npad) max_exl3_npad = m.exl3_n_pad;
        };
        auto chk_exl3_hc = [&](const HcBlock& hc) {
            chk_exl3_mat(hc.down); chk_exl3_mat(hc.up); chk_exl3_mat(hc.inject);
        };
        auto chk_exl3_layer = [&](const Layer& ly) {
            chk_exl3_hc(ly.hc_attn); chk_exl3_hc(ly.hc_mlp);
            chk_exl3_mat(ly.q_proj); chk_exl3_mat(ly.k_proj); chk_exl3_mat(ly.v_proj); chk_exl3_mat(ly.o_proj);
            chk_exl3_mat(ly.idx_qk_proj); chk_exl3_mat(ly.idx_q_proj); chk_exl3_mat(ly.idx_k_proj);
            chk_exl3_mat(ly.gdn_qkv); chk_exl3_mat(ly.gdn_z); chk_exl3_mat(ly.gdn_a);
            chk_exl3_mat(ly.gdn_b); chk_exl3_mat(ly.gdn_ba); chk_exl3_mat(ly.gdn_out);
            chk_exl3_mat(ly.moe_router); chk_exl3_mat(ly.shared_gate); chk_exl3_mat(ly.shared_up);
            chk_exl3_mat(ly.shared_down); chk_exl3_mat(ly.shared_expert_gate);
        };
        chk_exl3_mat(e->lm_head);
        chk_exl3_hc(hc_final);
        if (ple.active) { chk_exl3_mat(ple.key_proj); chk_exl3_mat(ple.value_proj); }
        for (const auto& L : layers) chk_exl3_layer(L);
        if (mtp.loaded) {
            chk_exl3_mat(mtp.fc_emb); chk_exl3_mat(mtp.fc_hid); chk_exl3_hc(mtp.hc_final);
            for (const auto& ML : mtp.layers) chk_exl3_layer(ML);
        }

        const bool ple_graph_ok = !ple.active || (ple.vram_mode && ple.d_vram_shards != nullptr && ple.d_ple_hist != nullptr);
        const bool kv_graph_ok  = (e->opts.kv_mode == BE_KV_FP8_DEFAULT || e->opts.kv_mode == BE_KV_BF16);
        const bool emb_graph_ok = !exl3_emb.active || exl3_emb.gpu_ready;
        e->can_graph_decode   = (ws == 1u) && !e->roce && emb_graph_ok && ple_graph_ok && all_moe3d && kv_graph_ok;
        q4_graph_eligible     = (ws == 1u) && !e->roce && all_moe3d && kv_graph_ok;
        q4_mtp_graph_eligible = q4_graph_eligible && all_mtp_moe3d;

        if (e->can_graph_decode || q4_graph_eligible) {
            /* Pre-allocate ALL M<=16 scratch, MTP scratch, MoE buffers & graph pos staging upfront
             * so ZERO cudaMalloc ever runs inside CUDA Graph Capture! */
            bool pre_ok = ensure_scratch(16u);
            if (pre_ok) pre_ok = ensure_exl3_yh_for_graph(e);
            if (pre_ok && (mtp.loaded || (exl3_emb.active && !exl3_emb.gpu_ready))) pre_ok = ensure_mtp_scratch(16u);
            if (pre_ok) {
                const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(16u, e->alloc_m_rows)) * E;
                if (need_lg > e->moe_grp_logits_cap) {
                    if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
                    if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) == cudaSuccess) {
                        e->moe_grp_logits_cap = need_lg;
                    } else {
                        pre_ok = false;
                    }
                }
            }
            if (pre_ok && any_gguf_moe) {
                const size_t need_mk = static_cast<size_t>(16u) * top_k;
                if (need_mk > e->moe_grp_mk_cap) {
                    if (e->d_moe_grp_ids)  cudaFree(e->d_moe_grp_ids);
                    if (e->d_moe_grp_wts)  cudaFree(e->d_moe_grp_wts);
                    if (e->d_moe_grp_toks) cudaFree(e->d_moe_grp_toks);
                    if (e->d_moe_grp_ewts) cudaFree(e->d_moe_grp_ewts);
                    if (cudaMalloc(&e->d_moe_grp_ids,  need_mk * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&e->d_moe_grp_wts,  need_mk * sizeof(float))   == cudaSuccess &&
                        cudaMalloc(&e->d_moe_grp_toks, need_mk * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&e->d_moe_grp_ewts, need_mk * sizeof(float))   == cudaSuccess) {
                        e->moe_grp_mk_cap = need_mk;
                    } else {
                        pre_ok = false;
                    }
                }
                if (pre_ok) pre_ok = gguf_moe_sc.ensure(16u, top_k, moe_inter, H, ep_count);
            }
            if (pre_ok) {
                if (any_moe3d) {
                    frontier_ensure_moe3d_scratch(
                        e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                        16u, top_k, max_k_pad, max_n_pad, need_rg, need_ru, need_ar, need_ut);
                    bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(moe_sc, 16u, top_k, max_k_pad, max_n_pad, H);
                }
                if (!d_graph_pos && cudaMalloc(&d_graph_pos, 2u * sizeof(int32_t)) != cudaSuccess) pre_ok = false;
                if (pre_ok && !h_graph_pos_pin &&
                    cudaHostAlloc(&h_graph_pos_pin, 4u * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                    pre_ok = false;
                }
            }
            q4_graph_prealloc_done = pre_ok;
            if (!pre_ok) e->can_graph_decode = false;
        }

        /* Attach load-time lossless BF12 (M <= 8, <= 1e-6, 310-322.5 GB/s eff.) dense decode shadows
         * across dense BF16 projections & LM head (opt-out via BE_NO_BF12=1, bypassed under exact_prefill_parity). */
        if (spark_bf12_shadow_enabled()) {
            auto attach_q4_bf12 = [&](BeMatrix& m) {
                if (m.kind == MAT_BF16) spark_attach_bf12_shadow(m, e->stream, tot_bytes);
            };
            attach_q4_bf12(e->lm_head);
            for (auto& L : layers) {
                attach_q4_bf12(L.gdn_qkv); attach_q4_bf12(L.gdn_z); attach_q4_bf12(L.gdn_out);
                attach_q4_bf12(L.q_proj);  attach_q4_bf12(L.k_proj); attach_q4_bf12(L.v_proj); attach_q4_bf12(L.o_proj);
                attach_q4_bf12(L.moe_router);
                attach_q4_bf12(L.shared_gate); attach_q4_bf12(L.shared_up); attach_q4_bf12(L.shared_down);
            }
        }

        /* Initialize Rule-0 Adaptive SpecDec Controller (seed ONLY, never caps ladder!) &
         * optional 2-Bit Exact-Rescore Proxy Draft Head (`BeMtpProxy2Head`, V >= 65536). */
        spec_ctrl.reset_request(V);
        spec_ctrl.seed_from_config(mtp_rec_drafts_seed,
                                   mtp.loaded ? static_cast<uint32_t>(mtp.layers.size()) : cfg_mtp_num_layers);
        if (mtp.loaded && mtp.layers.size() == 1u) {
            /* Realistic decaying Bayesian starting prior for 1-layer recursive MTP (Rule-0: never caps ladder!) */
            spec_ctrl.pos_acc[0] = 3.2; spec_ctrl.pos_obs[0] = 4.0;
            spec_ctrl.pos_acc[1] = 1.2; spec_ctrl.pos_obs[1] = 4.0;
            spec_ctrl.pos_acc[2] = 0.6; spec_ctrl.pos_obs[2] = 4.0;
        }
        prompt_ring.reset();
#if defined(__CUDACC__)
        if (!d2h_ev) {
            (void)cudaEventCreateWithFlags(&d2h_ev, cudaEventDisableTiming);
        }
#endif
        if (mtp.loaded && ws == 1u && !e->roce && bloodengine::spark::mtp::BeMtpProxy2Head::env_enabled()) {
            const BeMatrix& head_mat = e->tie_embeddings ? e->embed_tokens : e->lm_head;
            const auto p2_desc = qwen4_rt_detail::q4_make_proxy2_desc(head_mat, e->output_mult, e->final_softcap);
            if (p2_desc.kind != bloodengine::spark::mtp::PROXY2_TARGET_NONE &&
                p2_desc.V >= bloodengine::spark::mtp::BeMtpProxy2Head::kDefaultMinVocab) {
                if (mtp_proxy2.build(p2_desc,
                                     bloodengine::spark::mtp::BeMtpProxy2Head::kDefaultGroupSz,
                                     bloodengine::spark::mtp::BeMtpProxy2Head::kDefaultKCand,
                                     bloodengine::spark::mtp::BeMtpProxy2Head::kDefaultMinVocab,
                                     e->stream, frontier_pdl_enabled()) == cudaSuccess &&
                    mtp_proxy2.ready()) {
                    tot_bytes += mtp_proxy2.proxy_bytes;
                }
            }
        }
        /* Wave 28D: 0-ULP Planar Screened Exact LM Head (`-0.81 ms/step`, 0-ULP greedy exact!) */
        if (ws == 1u && !e->roce && bloodengine::spark::qwen4::Qwen4PlanarLmHead::env_enabled()) {
            BeMatrix& head_mat = e->tie_embeddings ? e->embed_tokens : e->lm_head;
            const auto pl_desc = qwen4_rt_detail::q4_make_planar_desc(head_mat, e->output_mult, e->final_softcap);
            if (pl_desc.kind != bloodengine::spark::qwen4::Q4_PLANAR_NONE && pl_desc.V >= 32768u) {
                if (planar_head.build(pl_desc, e->stream, frontier_pdl_enabled()) == cudaSuccess &&
                    planar_head.ready()) {
                    tot_bytes += planar_head.table_bytes;
                    /* It scores with the unrounded input. The drafter's check and full logits must do the same. */
                    head_mat.keep_f32_x = true;
                }
            }
        }
        if (expert_cache.active()) {
            if (!expert_cache.start_in_ram(e->stream)) return false; /* fill_expert_cache() comes last */
            tot_bytes += cached_expert_bytes;
        }
        /* Wave 28D: Strata NVMe Expert Streaming probe (`BE_STRATA_OFFLOAD` / `BE_EXPERT_OFFLOAD_SSD`) */
        {
            const char* st_env = std::getenv("BE_STRATA_OFFLOAD");
            const char* ssd_env = std::getenv("BE_EXPERT_OFFLOAD_SSD");
            strata_enabled = (st_env != nullptr && st_env[0] == '1') ||
                             (ssd_env != nullptr && ssd_env[0] == '1');
        }

        loaded = true;
        if (bloodengine::spark::mtp::BeSpecPrewarmConfig::env_enabled() &&
            q4_graph_eligible && q4_graph_prealloc_done && !q4_internal_graph_disabled() &&
            e->opts.use_cuda_graph != 0 && e->d_tok_in != nullptr &&
            e->d_norm != nullptr && e->d_argmax != nullptr) {
            (void)prewarm_specdec(e);
        }
        return true;
    }

    bool forward_rows_graph_body(
        be_engine* e,
        const int32_t* d_ids,
        uint32_t M,
        uint32_t start_pos,
        const int32_t* d_start_pos,
        const int32_t* d_mtp_prev_pos,
        bool compute_logits,
        int force_sparse,
        bool ple_preloaded,
        uint32_t mtp_mode,
        bool capture_row0 = false,
        bool emb_preloaded = false)
    {
        using namespace bloodengine::spark::qwen4;
        if (emb_preloaded) {
            launch_q4_tile_embed_4stream(d_mtp_emb, d_h, M, H, hc_count, e->stream);
            e->cur_launches++;
        } else {
            if (!embed_rows(e, d_ids, nullptr, M, d_x_blk)) return false;
            launch_q4_tile_embed_4stream(d_x_blk, d_h, M, H, hc_count, e->stream);
            e->cur_launches++;
        }

        const size_t gdn_cb = (gdn_conv_k > 1u)
            ? (static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k - 1u) * sizeof(float)) : 0u;
        const size_t gdn_sb = static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv * sizeof(float);
        const bool cap0 = capture_row0 && (M == 2u);
        const bool cap_presnap = gdn_presnap_capture_active && (M >= 2u) && (M <= 16u) &&
                                 d_gdn_presnap_conv != nullptr && d_gdn_presnap_ssm != nullptr &&
                                 d_gdn_replay_qkv != nullptr && d_gdn_replay_a != nullptr && d_gdn_replay_b != nullptr;
        const bool df2_taps_on = e->df2.loaded && !e->df2.target_layer_ids.empty() && (e->df2.d_taps != nullptr);
        float* df2_taps_ptr = df2_taps_on ? e->df2.d_taps : nullptr;
        const uint32_t tap_mode = df2_taps_on ? q4_df2_tap_mode() : 0u;
        size_t gdn_idx = 0u;

        float* d_h_cur     = d_h;
        float* d_h_alt_ptr = d_h_alt;
        float* d_inj_cur   = d_inj_pre;
        float* d_inj_alt_p = d_inj_alt;
        bool   pending_inj = false;

        auto find_attn_tap_idx = [&](uint32_t li) -> int32_t {
            if (df2_taps_ptr == nullptr || (tap_mode != 0u && tap_mode != 6u)) return -1;
            const uint32_t match_off = (tap_mode == 6u) ? 1u : 0u;
            for (uint32_t ti = 0u; ti < static_cast<uint32_t>(e->df2.target_layer_ids.size()); ++ti) {
                if (e->df2.target_layer_ids[ti] + match_off == li) return static_cast<int32_t>(ti);
            }
            return -1;
        };
        auto emit_df2_tap = [&](uint32_t tap_layer, const float* d_src_x, float* d_cur_h, bool& p_inj) {
            if (df2_taps_ptr == nullptr || tap_mode == 0u || tap_mode == 6u) return;
            for (uint32_t ti = 0u; ti < static_cast<uint32_t>(e->df2.target_layer_ids.size()); ++ti) {
                if (e->df2.target_layer_ids[ti] == tap_layer) {
                    const size_t tot = static_cast<size_t>(M) * H;
                    const uint32_t col_lo = e->df2.tp_rank * e->df2.fc_k_loc;
                    if (tap_mode == 1u || tap_mode == 4u) {
                        if (p_inj) {
                            launch_q4_mhc_inject_add(d_cur_h, d_inj_cur, d_o_buf, M, H, hc_count, e->stream);
                            e->cur_launches++;
                            p_inj = false;
                        }
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0u,
                            frontier_pdl_enabled(),
                            bloodengine::spark::dflash2::k_df2_capture_tap_hc_mean_f32,
                            d_cur_h, df2_taps_ptr, M, H, hc_count, ti, col_lo, e->df2.fc_k_loc);
                    } else {
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0u,
                            frontier_pdl_enabled(),
                            bloodengine::spark::dflash2::k_df2_capture_tap_f32,
                            d_src_x, df2_taps_ptr, M, H, ti, col_lo, e->df2.fc_k_loc);
                    }
                    e->cur_launches++;
                    break;
                }
            }
        };
        for (uint32_t li = 0u; li < L_num; ++li) {
            if (ple.active && li == ple.layer_idx) {
                if (pending_inj) {
                    launch_q4_mhc_inject_add(d_h_cur, d_inj_cur, d_o_buf, M, H, hc_count, e->stream);
                    e->cur_launches++;
                    pending_inj = false;
                }
                float* ple_r0 = (cap0 && ple.conv_k > 1u) ? d_snap_ple_conv : nullptr;
                if (!run_ple(e, d_ids, nullptr, d_h_cur, M, d_start_pos, ple_preloaded, ple_r0)) return false;
            }
            if (df2_taps_ptr != nullptr && tap_mode == 4u) {
                emit_df2_tap(li, d_x_blk, d_h_cur, pending_inj);
            }
            float* gdn_c0   = nullptr;
            float* gdn_s0   = nullptr;
            float* gdn_pc   = nullptr;
            float* gdn_ps   = nullptr;
            float* gdn_cqkv = nullptr;
            float* gdn_ca   = nullptr;
            float* gdn_cb_p = nullptr;
            if (!layers[li].is_qsa) {
                if (cap0) {
                    if (gdn_cb > 0u && d_snap_gdn_conv) {
                        gdn_c0 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_snap_gdn_conv) + gdn_idx * gdn_cb);
                    }
                    if (gdn_sb > 0u && d_snap_gdn_ssm) {
                        gdn_s0 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_snap_gdn_ssm) + gdn_idx * gdn_sb);
                    }
                }
                if (cap_presnap) {
                    if (gdn_cb > 0u) gdn_pc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_gdn_presnap_conv) + gdn_idx * gdn_cb);
                    if (gdn_sb > 0u) gdn_ps = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_gdn_presnap_ssm)  + gdn_idx * gdn_sb);
                    gdn_cqkv = d_gdn_replay_qkv + gdn_idx * 16ULL * static_cast<size_t>(gdn_conv_dim);
                    gdn_ca   = d_gdn_replay_a   + gdn_idx * 16ULL * static_cast<size_t>(gdn_hv);
                    gdn_cb_p = d_gdn_replay_b   + gdn_idx * 16ULL * static_cast<size_t>(gdn_hv);
                }
                ++gdn_idx;
            }
            const int32_t attn_tap = find_attn_tap_idx(li);
            if (!run_layer(e, layers[li], d_h_cur, d_h_alt_ptr, d_inj_cur, d_inj_alt_p,
                           pending_inj, M, start_pos, d_start_pos, false, force_sparse,
                           gdn_c0, gdn_s0, gdn_pc, gdn_ps, gdn_cqkv, gdn_ca, gdn_cb_p,
                           false, df2_taps_ptr, attn_tap)) return false;

            if (df2_taps_ptr != nullptr && tap_mode != 0u && tap_mode != 4u && tap_mode != 6u) {
                if (tap_mode == 3u) {
                    /* Capture hc_mlp collapse of layer li using hc_final mixer on d_h_cur (after flushing inject) */
                    if (pending_inj) {
                        launch_q4_mhc_inject_add(d_h_cur, d_inj_cur, d_o_buf, M, H, hc_count, e->stream);
                        e->cur_launches++;
                        pending_inj = false;
                    }
                    bool is_tap = false;
                    for (uint32_t tl : e->df2.target_layer_ids) if (tl == li) { is_tap = true; break; }
                    if (is_tap) {
                        run_hc_collapse_ex(e, hc_final, d_h_cur, d_h_alt_ptr, nullptr, nullptr, pending_inj, d_x_blk, nullptr, M);
                        emit_df2_tap(li, d_x_blk, d_h_cur, pending_inj);
                    }
                } else {
                    emit_df2_tap(li, d_x_blk, d_h_cur, pending_inj);
                }
            }
        }

        const bool fuse_final_m1 = compute_logits && (M == 1u) && hc_block_mega_ok(hc_final, false);
        if (fuse_final_m1) {
            run_hc_collapse_ex(e, hc_final, d_h_cur, d_h_alt_ptr, d_o_buf, d_inj_cur, pending_inj,
                               e->d_norm, nullptr, 1u);
            if (d_final_norm != nullptr) {
                k_eng_rmsnorm_rows<<<1, 256, 0, e->stream>>>(
                    e->d_norm, d_final_norm, e->d_norm, 1u, H, eps, trunk_plus1 ? 1u : 0u);
                e->cur_launches++;
            }
        } else if (pending_inj) {
            launch_q4_mhc_inject_add(d_h_cur, d_inj_cur, d_o_buf, M, H, hc_count, e->stream);
            e->cur_launches++;
            pending_inj = false;
        }

        if (mtp_mode == 2u) {
            if (!run_mtp_rows_dev(e, d_last_h4, d_ids, 1u, start_pos, d_mtp_prev_pos, force_sparse, false,
                                  emb_preloaded ? d_mtp_emb : nullptr)) return false;
        }
        if ((mtp_mode == 1u || mtp_mode == 2u) && M > 1u) {
            if (!run_mtp_rows_dev(e, d_h_cur, d_ids + 1u, M - 1u, start_pos, d_start_pos, force_sparse, false,
                                  emb_preloaded ? (d_mtp_emb + H) : nullptr)) return false;
        }

        if (cap0 && d_snap_last_h4 != nullptr) {
            cudaMemcpyAsync(d_snap_last_h4, d_h_cur,
                            static_cast<size_t>(hc_flat) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
        }
        cudaMemcpyAsync(d_last_h4, d_h_cur + static_cast<size_t>(M - 1u) * hc_flat,
                        static_cast<size_t>(hc_flat) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);

        if (compute_logits) {
            if (!fuse_final_m1) {
                float* last_h   = d_h_cur + static_cast<size_t>(M - 1u) * hc_flat;
                float* last_alt = d_h_alt_ptr + static_cast<size_t>(M - 1u) * hc_flat;
                run_hc_collapse_ex(e, hc_final, last_h, last_alt, nullptr, nullptr, pending_inj,
                                   e->d_norm, nullptr, 1u);
                if (d_final_norm != nullptr) {
                    k_eng_rmsnorm_rows<<<1, 256, 0, e->stream>>>(
                        e->d_norm, d_final_norm, e->d_norm, 1u, H, eps, trunk_plus1 ? 1u : 0u);
                    e->cur_launches++;
                }
            }
            if (!e->need_all_logits && !e->cert_head_ready && planar_head.ready() && e->opts.tp_world_size <= 1u) {
                planar_head.launch_exact_argmax(e->d_norm, e->d_argmax, nullptr, e->stream, frontier_pdl_enabled());
                e->cur_launches += planar_head.launch_count();
            } else {
                run_lm_head_argmax(e, e->d_norm, 1u);
            }
        } else {
            run_hc_collapse_ex(e, hc_final, d_h_cur, d_h_alt_ptr, nullptr, nullptr, pending_inj,
                               e->d_norm, nullptr, M);
            if (d_final_norm != nullptr) {
                k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                    e->d_norm, d_final_norm, e->d_norm, M, H, eps, trunk_plus1 ? 1u : 0u);
                e->cur_launches++;
            }
            if (e->d_x != nullptr) {
                cudaMemcpyAsync(e->d_x, e->d_norm, static_cast<size_t>(M) * H * sizeof(float),
                                cudaMemcpyDeviceToDevice, e->stream);
            }
        }
        return true;
    }

    bool idx_rewind_blocked(uint32_t pos) const noexcept {
        if (pos == 0u) return false;
        if (idx_block_size == 0u) return true;
        const uint32_t blk_start = (pos / idx_block_size) * idx_block_size;
        for (const auto& L : layers) {
            if (L.is_qsa && L.has_indexer && blk_start < L.idx_raw_valid_from) return true;
        }
        return false;
    }

    void clear_idx_raw_valid_from() noexcept {
        for (auto& L : layers) {
            if (L.is_qsa && L.has_indexer) L.idx_raw_valid_from = 0u;
        }
    }

    bool forward_rows(
        be_engine* e,
        const int32_t* d_ids,
        const int32_t* h_ids,
        uint32_t M,
        uint32_t start_pos,
        const int32_t* d_start_pos,
        bool compute_logits)
    {
        using namespace bloodengine::spark::qwen4;
        if (!loaded || !e || M == 0u) return false;
        if (d_start_pos == nullptr && idx_rewind_blocked(start_pos)) return false;
        if (expert_cache.active() && !expert_cache.tick(M, e->stream)) return false;
        // The trunk and MTP graphs both capture scratch addresses. MoE buffers
        // can grow even within the same rounded-up trunk allocation.
        if (q4_graph_prealloc_done && M > graph_scratch_rows) {
            invalidate_q4_graph_slots();
            if (e->graph_ready) { // The engine's own one-word recording, used with the word table in GPU memory.
                cudaGraphExecDestroy(e->decode_exec);
                cudaGraphDestroy(e->decode_graph);
                e->graph_ready = false;
            }
            graph_scratch_rows = M;
        }
        if (!ensure_scratch(M)) return false;

        /* Fast Internal CUDA Graph Path for M=1..16 (AR Decode & SpecDec Verify — works for BOTH SSD & VRAM PLE!) */
        if (d_start_pos == nullptr && d_ids != nullptr &&
            q4_graph_eligible && q4_graph_prealloc_done &&
            (e->opts.use_cuda_graph != 0) && !e->prof_enabled && !q4_internal_graph_disabled() &&
            M >= 1u && M <= 16u && M <= e->alloc_m_rows)
        {
            const uint32_t sp = (start_pos + M > 2051u) ? 1u : 0u;
            const uint32_t lg = !compute_logits ? 0u : (e->need_all_logits ? 2u : 1u);
            const bool ple_pre = ple.active && !ple.vram_mode;
            const bool ple_vram_ok = !ple.active || ple_pre ||
                (ple.vram_mode && ple.d_vram_shards != nullptr && ple.d_ple_hist != nullptr);

            const bool reset_mtp = (start_pos == 0u);
            const uint32_t eff_mtp_kv = reset_mtp ? 0u : std::min<uint32_t>(mtp.kv_len, start_pos);
            const bool eff_has_prev = reset_mtp ? false : has_prev_h4;
            const bool eff_prev_chunk = reset_mtp ? false : mtp.prev_was_chunk;
            const int32_t eff_last_anchor = reset_mtp ? -1 : mtp.last_anchor;
            const uint32_t eff_last_pos = reset_mtp ? 0xFFFFFFFFu : mtp.last_pos;

            const bool need_mtp_prime = !skip_mtp_prime && !e->df2.loaded && mtp.loaded && (
                (M > 1u) || !compute_logits ||
                ((mtp.engaged || eff_prev_chunk) && eff_has_prev && last_h4_pos + 1u == start_pos));
            const bool need_prev_check = need_mtp_prime && eff_has_prev && (last_h4_pos + 1u == start_pos);
            bool need_prev_prime = false;
            bool mtp_ids_ok = true;
            if (need_prev_check) {
                if (h_ids == nullptr) {
                    mtp_ids_ok = false;
                } else {
                    const bool already_done = (eff_last_pos == last_h4_pos &&
                                               eff_last_anchor == h_ids[0] &&
                                               eff_mtp_kv > last_h4_pos);
                    need_prev_prime = !already_done && (last_h4_pos < max_seq);
                }
            }
            const bool need_intra_prime = need_mtp_prime && (M > 1u) && (start_pos < max_seq);
            const uint32_t mp = need_prev_prime ? 2u : (need_intra_prime ? 1u : 0u);

            const bool graph_ok = q4_check_bb_graph_ok(
                sp, mp, need_prev_prime, need_intra_prime, start_pos, M, ple_vram_ok, mtp_ids_ok);

            if (graph_ok && !bb_graphs[M][lg][sp][mp].failed) {
                if (!ensure_exl3_yh_for_graph(e)) return false;
                const bool emb_pre = exl3_emb.active && !exl3_emb.gpu_ready;
                if (emb_pre && !ensure_mtp_scratch(M)) return false;
                const float* df2_taps_sig = (e->df2.loaded && !e->df2.target_layer_ids.empty())
                    ? e->df2.ensure_taps(M) : nullptr;

                Q4GraphSlot& g = bb_graphs[M][lg][sp][mp];
                const bool cap0 = verify_capture_row0 && (M == 2u) && zero_replay_supported;
                const uint32_t sig_ple     = ple_pre ? 1u : 0u;
                const uint32_t sig_kv      = e->opts.kv_mode;
                const uint32_t sig_ch      = (compute_logits && !e->need_all_logits && e->cert_head_ready) ? 1u : 0u;
                const uint32_t sig_r0      = cap0 ? 1u : 0u;
                const uint32_t sig_presnap = (gdn_presnap_capture_active && M >= 2u && d_gdn_presnap_conv != nullptr) ? 1u : 0u;
                const uint32_t sig_ple_all = (ple_capture_all_rows && ple.active && ple.conv_k > 1u && d_ple_conv_rows != nullptr) ? 1u : 0u;
                if (g.ready && (g.sig_d_ids != d_ids || g.sig_d_taps != df2_taps_sig ||
                                g.sig_ple_preloaded != sig_ple ||
                                g.sig_kv_mode != sig_kv || g.sig_cert_head != sig_ch ||
                                g.sig_capture_row0 != sig_r0 || g.sig_presnap != sig_presnap ||
                                g.sig_ple_all_rows != sig_ple_all)) {
                    destroy_q4_graph_slot(g);
                }

                if (emb_pre && !embed_rows(e, d_ids, h_ids, M, d_mtp_emb)) return false;
                if (ple_pre && !prepare_ple_ssd_emb(e, d_ids, h_ids, M)) return false;

                h_graph_pos_pin[0] = static_cast<int32_t>(start_pos);
                h_graph_pos_pin[1] = static_cast<int32_t>(need_prev_prime ? last_h4_pos : start_pos);
                cudaMemcpyAsync(d_graph_pos, h_graph_pos_pin, 2u * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

                bool ran_ok = true;
                if (g.warmup == 0u) {
                    ran_ok = forward_rows_graph_body(
                        e, d_ids, M, start_pos, &d_graph_pos[0], &d_graph_pos[1],
                        compute_logits, static_cast<int>(sp), ple_pre, mp, cap0, emb_pre);
                    if (ran_ok) g.warmup = 1u;
                } else if (!g.ready) {
                    const auto tg0 = std::chrono::steady_clock::now();
                    const uint64_t l0 = e->cur_launches;
                    bool cap_ok = (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
                    if (cap_ok) {
                        cap_ok = forward_rows_graph_body(
                            e, d_ids, M, start_pos, &d_graph_pos[0], &d_graph_pos[1],
                            compute_logits, static_cast<int>(sp), ple_pre, mp, cap0, emb_pre);
                        cudaGraph_t gr = nullptr;
                        const cudaError_t e_end = cudaStreamEndCapture(e->stream, &gr);
                        if (cap_ok && e_end == cudaSuccess && gr != nullptr) {
                            cudaGraphExec_t ex = nullptr;
                            if (cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0) == cudaSuccess && ex != nullptr) {
                                g.graph             = gr;
                                g.exec              = ex;
                                g.launches          = e->cur_launches - l0;
                                g.sig_d_ids         = d_ids;
                                g.sig_d_taps        = df2_taps_sig;
                                g.sig_ple_preloaded = sig_ple;
                                g.sig_kv_mode       = sig_kv;
                                g.sig_cert_head     = sig_ch;
                                g.sig_capture_row0  = sig_r0;
                                g.sig_presnap       = sig_presnap;
                                g.sig_ple_all_rows  = sig_ple_all;
                                g.ready             = true;
                            } else {
                                cudaGraphDestroy(gr);
                                cap_ok = false;
                            }
                        } else {
                            if (gr) cudaGraphDestroy(gr);
                            cap_ok = false;
                        }
                    }
                    e->cur_launches = l0;
                    e->graph_record_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tg0).count();
                    if (g.ready) {
                        ran_ok = (cudaGraphLaunch(g.exec, e->stream) == cudaSuccess);
                        e->cur_launches += g.launches;
                    } else {
                        g.failed = true;
                        ran_ok = forward_rows_graph_body(
                            e, d_ids, M, start_pos, &d_graph_pos[0], &d_graph_pos[1],
                            compute_logits, static_cast<int>(sp), ple_pre, mp, cap0, emb_pre);
                    }
                } else {
                    ran_ok = (cudaGraphLaunch(g.exec, e->stream) == cudaSuccess);
                    e->cur_launches += g.launches;
                }
                if (!ran_ok) return false;

                /* Mirror exact host-side recurrent & indexer-pool metadata */
                const uint32_t new_blk_end = (start_pos + M) / idx_block_size;
                for (auto& L : layers) {
                    if (L.is_qsa && L.has_indexer) L.idx_pooled_done = new_blk_end;
                }
                if (ple.active && !ple_pre && ple.vram_mode && ple.d_vram_shards != nullptr && ple.d_ple_hist != nullptr) {
                    ple.hist_gpu_dirty = true;
                    ple.graph_may_mutate_hist = true;
                }
                if (mtp.loaded) {
                    if (reset_mtp) {
                        mtp.kv_len         = 0u;
                        mtp.kv_valid_start = 0u;
                        mtp.last_anchor    = -1;
                        mtp.last_pos       = 0xFFFFFFFFu;
                        mtp.prev_was_chunk = false;
                        has_prev_h4        = false;
                    } else if (start_pos < mtp.kv_len) {
                        mtp.kv_len = start_pos;
                    }
                    if (need_prev_prime) {
                        const uint32_t pv_end = last_h4_pos + 1u;
                        mtp.kv_len = pv_end;
                        for (auto& ML : mtp.layers) {
                            if (ML.is_qsa && ML.has_indexer) ML.idx_pooled_done = pv_end / idx_block_size;
                        }
                    }
                    if (need_intra_prime) {
                        const uint32_t in_end = start_pos + (M - 1u);
                        mtp.kv_len = in_end;
                        for (auto& ML : mtp.layers) {
                            if (ML.is_qsa && ML.has_indexer) ML.idx_pooled_done = in_end / idx_block_size;
                        }
                    }
                    mtp.prev_was_chunk = (M > 1u || !compute_logits);
                }
                last_h4_pos = start_pos + M - 1u;
                has_prev_h4 = true;
                if (start_pos == 0u) clear_idx_raw_valid_from();
                return true;
            }
        }

        /* 1. Embedding lookup -> tile to 4-stream h [M, 4, 2048] (BF16 on M>=17 FP8-mHC prefill -> 2x less DRAM!) */
        const bool df2_taps_on = e->df2.loaded && !e->df2.target_layer_ids.empty() && (d_start_pos == nullptr);
        float* df2_taps_ptr = df2_taps_on ? e->df2.ensure_taps(M) : nullptr;
        const uint32_t tap_mode = df2_taps_on ? q4_df2_tap_mode() : 0u;
        bool use_bf16_h = (M >= 17u) && !e->exact_prefill_parity && (d_start_pos == nullptr) &&
                          q4_bf16_h_prefill_enabled() && (H == 2048u) && (hc_count == 4u) &&
                          (!df2_taps_on || tap_mode == 0u || tap_mode == 6u);
        if (use_bf16_h) {
            for (uint32_t li = 0u; li < L_num; ++li) {
                if (!hc_block_fp8_pf_ok(e, layers[li].hc_attn, true) ||
                    !hc_block_fp8_pf_ok(e, layers[li].hc_mlp,  true)) {
                    use_bf16_h = false;
                    break;
                }
            }
            if (use_bf16_h && !compute_logits && !hc_block_fp8_pf_ok(e, hc_final, false)) {
                use_bf16_h = false;
            }
        }

        e->prof_mark(be_engine::PB_EMBED);
        if (!embed_rows(e, d_ids, h_ids, M, d_x_blk)) return false;

        e->prof_mark(be_engine::PB_NORM_HC);
        if (use_bf16_h) {
            q4_launch_pdl(e->stream, dim3((H + 255u) / 256u, M), dim3(256u), 0u, frontier_pdl_enabled(),
                          k_q4_tile_embed_4stream_bf16,
                          d_x_blk, reinterpret_cast<__nv_bfloat16*>(d_h), M, H, hc_count);
        } else {
            launch_q4_tile_embed_4stream(d_x_blk, d_h, M, H, hc_count, e->stream);
        }
        e->cur_launches++;

        /* 2. Run all 40 Trunk Layers with ping-pong fused inject_add (flush before Layer-1 PLE!) */
        const size_t gdn_cb = (gdn_conv_k > 1u)
            ? (static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k - 1u) * sizeof(float)) : 0u;
        const size_t gdn_sb = static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv * sizeof(float);
        const bool cap0 = verify_capture_row0 && (M == 2u) && zero_replay_supported;
        const bool cap_presnap = gdn_presnap_capture_active && (M >= 2u) && (M <= 16u) &&
                                 d_gdn_presnap_conv != nullptr && d_gdn_presnap_ssm != nullptr &&
                                 d_gdn_replay_qkv != nullptr && d_gdn_replay_a != nullptr && d_gdn_replay_b != nullptr;
        size_t gdn_idx = 0u;

        float* d_h_cur     = d_h;
        float* d_h_alt_ptr = d_h_alt;
        float* d_inj_cur   = d_inj_pre;
        float* d_inj_alt_p = d_inj_alt;
        bool   pending_inj = false;
        auto find_attn_tap_eager = [&](uint32_t li) -> int32_t {
            if (df2_taps_ptr == nullptr || (tap_mode != 0u && tap_mode != 6u)) return -1;
            const uint32_t match_off = (tap_mode == 6u) ? 1u : 0u;
            for (uint32_t ti = 0u; ti < static_cast<uint32_t>(e->df2.target_layer_ids.size()); ++ti) {
                if (e->df2.target_layer_ids[ti] + match_off == li) return static_cast<int32_t>(ti);
            }
            return -1;
        };
        auto emit_df2_tap_eager = [&](uint32_t tap_layer) {
            if (df2_taps_ptr == nullptr || tap_mode == 0u || tap_mode == 6u) return;
            for (uint32_t ti = 0u; ti < static_cast<uint32_t>(e->df2.target_layer_ids.size()); ++ti) {
                if (e->df2.target_layer_ids[ti] == tap_layer) {
                    const size_t tot = static_cast<size_t>(M) * H;
                    const uint32_t col_lo = e->df2.tp_rank * e->df2.fc_k_loc;
                    if (tap_mode == 1u || tap_mode == 4u) {
                        if (pending_inj) {
                            launch_q4_mhc_inject_add(d_h_cur, d_inj_cur, d_o_buf, M, H, hc_count, e->stream);
                            e->cur_launches++;
                            pending_inj = false;
                        }
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0u,
                            frontier_pdl_enabled(),
                            bloodengine::spark::dflash2::k_df2_capture_tap_hc_mean_f32,
                            d_h_cur, df2_taps_ptr, M, H, hc_count, ti, col_lo, e->df2.fc_k_loc);
                    } else if (tap_mode == 3u) {
                        if (pending_inj) {
                            launch_q4_mhc_inject_add(d_h_cur, d_inj_cur, d_o_buf, M, H, hc_count, e->stream);
                            e->cur_launches++;
                            pending_inj = false;
                        }
                        run_hc_collapse_ex(e, hc_final, d_h_cur, d_h_alt_ptr, nullptr, nullptr, pending_inj, d_x_blk, nullptr, M);
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0u,
                            frontier_pdl_enabled(),
                            bloodengine::spark::dflash2::k_df2_capture_tap_f32,
                            d_x_blk, df2_taps_ptr, M, H, ti, col_lo, e->df2.fc_k_loc);
                    } else {
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0u,
                            frontier_pdl_enabled(),
                            bloodengine::spark::dflash2::k_df2_capture_tap_f32,
                            d_x_blk, df2_taps_ptr, M, H, ti, col_lo, e->df2.fc_k_loc);
                    }
                    e->cur_launches++;
                    break;
                }
            }
        };
        for (uint32_t li = 0u; li < L_num; ++li) {
            if (ple.active && li == ple.layer_idx) {
                if (pending_inj) {
                    e->prof_mark(be_engine::PB_NORM_HC);
                    if (use_bf16_h) {
                        q4_launch_pdl(e->stream, dim3((H + 255u) / 256u, M), dim3(256u), 0u, frontier_pdl_enabled(),
                                      k_q4_mhc_inject_add_bf16,
                                      reinterpret_cast<__nv_bfloat16*>(d_h_cur), d_inj_cur, d_o_buf, M, H, hc_count);
                    } else {
                        launch_q4_mhc_inject_add(d_h_cur, d_inj_cur, d_o_buf, M, H, hc_count, e->stream);
                    }
                    e->cur_launches++;
                    pending_inj = false;
                }
                if (use_bf16_h) {
                    const size_t tot_h = static_cast<size_t>(M) * hc_flat;
                    q4_launch_pdl(e->stream, dim3(static_cast<unsigned>(((tot_h >> 2ULL) + 255ULL) / 256ULL)), dim3(256u),
                                  0u, frontier_pdl_enabled(), k_q4_bf16_to_f32_vec,
                                  reinterpret_cast<const __nv_bfloat16*>(d_h_cur), d_h_alt_ptr, tot_h);
                    e->cur_launches++;
                    std::swap(d_h_cur, d_h_alt_ptr);
                }
                float* ple_r0 = (cap0 && ple.conv_k > 1u) ? d_snap_ple_conv : nullptr;
                if (!run_ple(e, d_ids, h_ids, d_h_cur, M, d_start_pos, false, ple_r0)) return false;
                if (use_bf16_h) {
                    const size_t tot_h = static_cast<size_t>(M) * hc_flat;
                    q4_launch_pdl(e->stream, dim3(static_cast<unsigned>(((tot_h >> 2ULL) + 255ULL) / 256ULL)), dim3(256u),
                                  0u, frontier_pdl_enabled(), k_q4_f32_to_bf16_vec,
                                  d_h_cur, reinterpret_cast<__nv_bfloat16*>(d_h_alt_ptr), tot_h);
                    e->cur_launches++;
                    std::swap(d_h_cur, d_h_alt_ptr);
                }
            }
            if (df2_taps_ptr != nullptr && tap_mode == 4u) {
                emit_df2_tap_eager(li);
            }
            float* gdn_c0   = nullptr;
            float* gdn_s0   = nullptr;
            float* gdn_pc   = nullptr;
            float* gdn_ps   = nullptr;
            float* gdn_cqkv = nullptr;
            float* gdn_ca   = nullptr;
            float* gdn_cb_p = nullptr;
            if (!layers[li].is_qsa) {
                if (cap0) {
                    if (gdn_cb > 0u && d_snap_gdn_conv) {
                        gdn_c0 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_snap_gdn_conv) + gdn_idx * gdn_cb);
                    }
                    if (gdn_sb > 0u && d_snap_gdn_ssm) {
                        gdn_s0 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_snap_gdn_ssm) + gdn_idx * gdn_sb);
                    }
                }
                if (cap_presnap) {
                    if (gdn_cb > 0u) gdn_pc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_gdn_presnap_conv) + gdn_idx * gdn_cb);
                    if (gdn_sb > 0u) gdn_ps = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_gdn_presnap_ssm)  + gdn_idx * gdn_sb);
                    gdn_cqkv = d_gdn_replay_qkv + gdn_idx * 16ULL * static_cast<size_t>(gdn_conv_dim);
                    gdn_ca   = d_gdn_replay_a   + gdn_idx * 16ULL * static_cast<size_t>(gdn_hv);
                    gdn_cb_p = d_gdn_replay_b   + gdn_idx * 16ULL * static_cast<size_t>(gdn_hv);
                }
                ++gdn_idx;
            }
            const int32_t attn_tap = find_attn_tap_eager(li);
            if (!run_layer(e, layers[li], d_h_cur, d_h_alt_ptr, d_inj_cur, d_inj_alt_p,
                           pending_inj, M, start_pos, d_start_pos, false, -1,
                           gdn_c0, gdn_s0, gdn_pc, gdn_ps, gdn_cqkv, gdn_ca, gdn_cb_p,
                           use_bf16_h, df2_taps_ptr, attn_tap)) return false;

            if (df2_taps_ptr != nullptr && tap_mode != 0u && tap_mode != 4u && tap_mode != 6u) {
                emit_df2_tap_eager(li);
            }
        }

        /* 3 & 4. Fuse final Layer-39 inject_add directly into hc_final for M=1 decode (saves 1 launch!),
         * OR flush pending_inj first when M > 1 or MTP multi-row priming needs all M updated rows! */
        const bool fuse_final_m1 = compute_logits && (M == 1u) && hc_block_mega_ok(hc_final, false);
        if (fuse_final_m1) {
            e->prof_mark(be_engine::PB_NORM_HC);
            run_hc_collapse_ex(e, hc_final, d_h_cur, d_h_alt_ptr, d_o_buf, d_inj_cur, pending_inj,
                               e->d_norm, nullptr, 1u);
            if (d_final_norm != nullptr) {
                k_eng_rmsnorm_rows<<<1, 256, 0, e->stream>>>(
                    e->d_norm, d_final_norm, e->d_norm, 1u, H, eps, trunk_plus1 ? 1u : 0u);
                e->cur_launches++;
            }
        } else if (pending_inj) {
            e->prof_mark(be_engine::PB_NORM_HC);
            if (use_bf16_h) {
                q4_launch_pdl(e->stream, dim3((H + 255u) / 256u, M), dim3(256u), 0u, frontier_pdl_enabled(),
                              k_q4_mhc_inject_add_bf16,
                              reinterpret_cast<__nv_bfloat16*>(d_h_cur), d_inj_cur, d_o_buf, M, H, hc_count);
            } else {
                launch_q4_mhc_inject_add(d_h_cur, d_inj_cur, d_o_buf, M, H, hc_count, e->stream);
            }
            e->cur_launches++;
            pending_inj = false;
        }

        /* Convert BF16 4-stream d_h -> F32 if MTP needs all M rows, else convert ONLY row M-1 into d_last_h4! */
        if (use_bf16_h) {
            const bool need_full_f32_h = (d_start_pos == nullptr) && mtp.loaded && !skip_mtp_prime && !e->df2.loaded && (M > 1u || !compute_logits);
            if (need_full_f32_h) {
                const size_t tot_h = static_cast<size_t>(M) * hc_flat;
                q4_launch_pdl(e->stream, dim3(static_cast<unsigned>(((tot_h >> 2ULL) + 255ULL) / 256ULL)), dim3(256u),
                              0u, frontier_pdl_enabled(), k_q4_bf16_to_f32_vec,
                              reinterpret_cast<const __nv_bfloat16*>(d_h_cur), d_h_alt_ptr, tot_h);
                e->cur_launches++;
                std::swap(d_h_cur, d_h_alt_ptr);
                use_bf16_h = false;
            }
        }

        /* 3. Maintain MTP KV priming + Save last token's pre-mixer h [4, 2048] into d_last_h4 */
        if (d_start_pos == nullptr) {
            if (mtp.loaded) {
                if (start_pos == 0u) {
                    mtp.kv_len = 0u;
                    mtp.kv_valid_start = 0u;
                    mtp.last_anchor = -1;
                    mtp.last_pos = 0xFFFFFFFFu;
                    mtp.prev_was_chunk = false;
                    has_prev_h4 = false;
                } else if (start_pos < mtp.kv_len) {
                    mtp.kv_len = start_pos;
                }
                std::vector<int32_t> tmp_ids;
                const int32_t* ids = h_ids;
                const bool need_mtp_prime = !skip_mtp_prime && !e->df2.loaded && ((M > 1u) || !compute_logits ||
                                            ((mtp.engaged || mtp.prev_was_chunk) && has_prev_h4 && last_h4_pos + 1u == start_pos));
                if (need_mtp_prime) {
                    if (ids == nullptr) {
                        tmp_ids.resize(M);
                        if (cudaMemcpyAsync(tmp_ids.data(), d_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
                            !q4_await_d2h(e)) {
                            return false;
                        }
                        ids = tmp_ids.data();
                    }
                    /* Connect prior chunk's last hidden state with ids[0] (unless already run by mtp_propose_one!) */
                    if (has_prev_h4 && last_h4_pos + 1u == start_pos) {
                        const bool already_done = (mtp.last_pos == last_h4_pos &&
                                                   mtp.last_anchor == ids[0] &&
                                                   mtp.kv_len > last_h4_pos);
                        if (!already_done) {
                            if (!run_mtp_rows(e, d_last_h4, &ids[0], 1u, last_h4_pos, false)) return false;
                        }
                    }
                    /* Commit intra-batch pairs (h[0..M-2], ids[1..M-1]) at MTP positions [start_pos .. start_pos + M - 2] */
                    if (M > 1u) {
                        if (!run_mtp_rows(e, d_h_cur, ids + 1u, M - 1u, start_pos, false)) return false;
                    }
                }
                mtp.prev_was_chunk = (M > 1u || !compute_logits);
            }
            if (cap0 && d_snap_last_h4 != nullptr) {
                cudaMemcpyAsync(d_snap_last_h4, d_h_cur,
                                static_cast<size_t>(hc_flat) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            }
            if (use_bf16_h) {
                q4_launch_pdl(e->stream, dim3(((hc_flat >> 2u) + 255u) / 256u), dim3(256u), 0u,
                              frontier_pdl_enabled(), k_q4_bf16_to_f32_vec,
                              reinterpret_cast<const __nv_bfloat16*>(d_h_cur) + static_cast<size_t>(M - 1u) * hc_flat,
                              d_last_h4, static_cast<size_t>(hc_flat));
                e->cur_launches++;
            } else {
                cudaMemcpyAsync(d_last_h4, d_h_cur + static_cast<size_t>(M - 1u) * hc_flat,
                                static_cast<size_t>(hc_flat) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            }
            last_h4_pos = start_pos + M - 1u;
            has_prev_h4 = true;
        } else {
            if (cap0 && d_snap_last_h4 != nullptr) {
                cudaMemcpyAsync(d_snap_last_h4, d_h_cur,
                                static_cast<size_t>(hc_flat) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            }
            cudaMemcpyAsync(d_last_h4, d_h_cur + static_cast<size_t>(M - 1u) * hc_flat,
                            static_cast<size_t>(hc_flat) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
        }

        /* 4. Final Readout via hyper_connection_mixer (+ optional d_final_norm) -> LM Head */
        e->prof_mark(be_engine::PB_NORM_HC);
        if (compute_logits) {
            if (!fuse_final_m1) {
                float* last_h   = use_bf16_h ? d_last_h4 : (d_h_cur + static_cast<size_t>(M - 1u) * hc_flat);
                float* last_alt = d_h_alt_ptr + static_cast<size_t>(M - 1u) * hc_flat;
                run_hc_collapse_ex(e, hc_final, last_h, last_alt, nullptr, nullptr, pending_inj,
                                   e->d_norm, nullptr, 1u, false);
                if (d_final_norm != nullptr) {
                    k_eng_rmsnorm_rows<<<1, 256, 0, e->stream>>>(
                        e->d_norm, d_final_norm, e->d_norm, 1u, H, eps, trunk_plus1 ? 1u : 0u);
                    e->cur_launches++;
                }
            }
            e->prof_mark(be_engine::PB_LM_HEAD);
            if (!e->need_all_logits && !e->cert_head_ready && planar_head.ready() && e->opts.tp_world_size <= 1u) {
                planar_head.launch_exact_argmax(e->d_norm, e->d_argmax, nullptr, e->stream, frontier_pdl_enabled());
                e->cur_launches += planar_head.launch_count();
            } else {
                run_lm_head_argmax(e, e->d_norm, 1u);
            }
        } else {
            run_hc_collapse_ex(e, hc_final, d_h_cur, d_h_alt_ptr, nullptr, nullptr, pending_inj,
                               e->d_norm, nullptr, M, use_bf16_h);
            if (d_final_norm != nullptr) {
                k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                    e->d_norm, d_final_norm, e->d_norm, M, H, eps, trunk_plus1 ? 1u : 0u);
                e->cur_launches++;
            }
            if (e->d_x != nullptr) {
                cudaMemcpyAsync(e->d_x, e->d_norm, static_cast<size_t>(M) * H * sizeof(float),
                                cudaMemcpyDeviceToDevice, e->stream);
            }
        }
        if (d_start_pos == nullptr && start_pos == 0u) clear_idx_raw_valid_from();
        e->prof_mark(be_engine::PB_NONE);
        return true;
    }

    /* Native 1-Step MTP Proposal: proposes next token given anchor_tok at sequence pos! */
    bool mtp_propose_one(be_engine* e, int32_t anchor_tok, uint32_t pos, int32_t& out_draft_tok) {
        if (!loaded || !mtp.loaded || !e || !has_prev_h4) return false;
        const uint32_t mtp_pos = (pos > 0u && pos == last_h4_pos + 1u) ? last_h4_pos : pos;
        if (mtp_pos >= max_seq) return false;

        e->prof_mark(be_engine::PB_DRAFT);
        mtp.engaged = true;
        if (mtp_pos == 0u) {
            mtp.kv_valid_start = 0u;
        } else if (mtp.kv_len == 0u) {
            mtp.kv_valid_start = mtp_pos;
        }

        const uint32_t sp = (mtp_pos + 1u > 2051u) ? 1u : 0u;
        const uint32_t ch = e->need_all_logits ? 2u : (e->cert_head_ready ? 1u : 0u);
        bool idx_pool_cont = true;
        const uint32_t req_blk = mtp_pos / idx_block_size;
        for (const auto& ML : mtp.layers) {
            if (ML.is_qsa && ML.has_indexer && ML.idx_pooled_done < req_blk) {
                idx_pool_cont = false;
                break;
            }
        }
        const bool use_graph = q4_mtp_graph_eligible && q4_graph_prealloc_done &&
                               (e->opts.use_cuda_graph != 0) && !e->prof_enabled &&
                               !q4_internal_graph_disabled() && idx_pool_cont &&
                               (mtp.kv_valid_start == 0u) &&
                               !mtp_graphs[sp][ch].failed;

        if (use_graph) {
            if (!ensure_exl3_yh_for_graph(e)) return false;
            const bool emb_pre = exl3_emb.active && !exl3_emb.gpu_ready;
            if (emb_pre && !ensure_mtp_scratch(1u)) return false;

            Q4GraphSlot& g = mtp_graphs[sp][ch];
            if (g.ready && g.sig_kv_mode != e->opts.kv_mode) {
                destroy_q4_graph_slot(g);
            }
            if (emb_pre && !embed_rows(e, d_mtp_ids, &anchor_tok, 1u, d_mtp_emb)) return false;
            h_graph_pos_pin[1] = static_cast<int32_t>(mtp_pos);
            h_graph_pos_pin[2] = anchor_tok;
            cudaMemcpyAsync(&d_graph_pos[1], &h_graph_pos_pin[1], sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            cudaMemcpyAsync(d_mtp_ids,       &h_graph_pos_pin[2], sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

            auto emit_mtp = [&]() -> bool {
                if (!run_mtp_rows_dev(e, d_last_h4, d_mtp_ids, 1u, mtp_pos, &d_graph_pos[1], static_cast<int>(sp), true,
                                      emb_pre ? d_mtp_emb : nullptr)) {
                    return false;
                }
#if defined(__CUDACC__)
                if (mtp_proxy2.ready()) {
                    if (mtp_proxy2.run_step(e->d_norm, e->d_argmax, 0.0f, e->stream, true) != cudaSuccess) {
                        return false;
                    }
                    e->cur_launches += 2u;
                    return true;
                }
                if (!e->need_all_logits && !e->cert_head_ready && planar_head.exl3_proxy_ready() && e->opts.tp_world_size <= 1u) {
                    if (planar_head.run_exl3_proxy_step(e->d_norm, e->d_argmax, 0.0f, e->stream, frontier_pdl_enabled()) != cudaSuccess) {
                        return false;
                    }
                    e->cur_launches += planar_head.exl3_proxy_launch_count();
                    return true;
                }
#endif
                if (!e->need_all_logits && !e->cert_head_ready && planar_head.ready() && e->opts.tp_world_size <= 1u) {
                    if (planar_head.launch_exact_argmax(e->d_norm, e->d_argmax, nullptr, e->stream, frontier_pdl_enabled()) != cudaSuccess) {
                        return false;
                    }
                    e->cur_launches += planar_head.launch_count();
                    return true;
                }
                run_lm_head_argmax(e, e->d_norm, 1u);
                return true;
            };

            bool ran_ok = true;
            if (g.warmup == 0u) {
                ran_ok = emit_mtp();
                if (ran_ok) g.warmup = 1u;
            } else if (!g.ready) {
                const auto tg0 = std::chrono::steady_clock::now();
                const uint64_t l0 = e->cur_launches;
                bool cap_ok = (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
                if (cap_ok) {
                    cap_ok = emit_mtp();
                    cudaGraph_t gr = nullptr;
                    const cudaError_t e_end = cudaStreamEndCapture(e->stream, &gr);
                    if (cap_ok && e_end == cudaSuccess && gr != nullptr) {
                        cudaGraphExec_t ex = nullptr;
                        if (cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0) == cudaSuccess && ex != nullptr) {
                            g.graph       = gr;
                            g.exec        = ex;
                            g.launches    = e->cur_launches - l0;
                            g.sig_kv_mode = e->opts.kv_mode;
                            g.ready       = true;
                        } else {
                            cudaGraphDestroy(gr);
                            cap_ok = false;
                        }
                    } else {
                        if (gr) cudaGraphDestroy(gr);
                        cap_ok = false;
                    }
                }
                e->cur_launches = l0;
                e->graph_record_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tg0).count();
                if (g.ready) {
                    ran_ok = (cudaGraphLaunch(g.exec, e->stream) == cudaSuccess);
                    e->cur_launches += g.launches;
                } else {
                    g.failed = true;
                    ran_ok = emit_mtp();
                }
            } else {
                ran_ok = (cudaGraphLaunch(g.exec, e->stream) == cudaSuccess);
                e->cur_launches += g.launches;
            }
            if (!ran_ok) return false;

            mtp.kv_len = mtp_pos + 1u;
            const uint32_t new_blk = (mtp_pos + 1u) / idx_block_size;
            for (auto& ML : mtp.layers) {
                if (ML.is_qsa && ML.has_indexer) ML.idx_pooled_done = new_blk;
            }
            e->prof_mark(be_engine::PB_NONE);
            cudaMemcpyAsync(&h_graph_pos_pin[3], e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
            out_draft_tok   = h_graph_pos_pin[3];
            mtp.last_anchor = anchor_tok;
            mtp.last_pos    = mtp_pos;
            return !e->roce_fault;
        }

        if (!run_mtp_rows(e, d_last_h4, &anchor_tok, 1u, mtp_pos, true)) return false;

#if defined(__CUDACC__)
        if (mtp_proxy2.ready()) {
            if (mtp_proxy2.run_step(e->d_norm, e->d_argmax, 0.0f, e->stream, true) != cudaSuccess) return false;
            e->cur_launches += 2u;
        } else if (!e->need_all_logits && !e->cert_head_ready && planar_head.exl3_proxy_ready() && e->opts.tp_world_size <= 1u) {
            if (planar_head.run_exl3_proxy_step(e->d_norm, e->d_argmax, 0.0f, e->stream, frontier_pdl_enabled()) != cudaSuccess) return false;
            e->cur_launches += planar_head.exl3_proxy_launch_count();
        } else if (!e->need_all_logits && !e->cert_head_ready && planar_head.ready() && e->opts.tp_world_size <= 1u) {
            if (planar_head.launch_exact_argmax(e->d_norm, e->d_argmax, nullptr, e->stream, frontier_pdl_enabled()) != cudaSuccess) return false;
            e->cur_launches += planar_head.launch_count();
        } else {
            run_lm_head_argmax(e, e->d_norm, 1u);
        }
#else
        run_lm_head_argmax(e, e->d_norm, 1u);
#endif
        e->prof_mark(be_engine::PB_NONE);

        cudaMemcpyAsync(&out_draft_tok, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        if (!check_roce_synced(e, "qwen4_mtp_propose_sync")) return false;
        mtp.last_anchor = anchor_tok;
        mtp.last_pos    = mtp_pos;
        return true;
    }

    /* Snapshot / Restore ALL recurrent state (PLE hist + PLE conv_st + 30x GDN conv_st/ssm_st + QSA indexer pool + MTP cursor) */
    bool     verify_capture_row0        = false;
    bool     zero_replay_supported      = false;
    uint32_t zero_replay_idx_block_size = 4u;

    static bool q4_zero_replay_enabled() {
        const char* v = getenv("BE_QWEN4_ZERO_REPLAY");
        return (v != nullptr && v[0] == '1');
    }

    void free_snap_gpu() {
        if (d_snap_ple_conv) { cudaFree(d_snap_ple_conv); d_snap_ple_conv = nullptr; }
        if (d_snap_gdn_conv) { cudaFree(d_snap_gdn_conv); d_snap_gdn_conv = nullptr; }
        if (d_snap_gdn_ssm)  { cudaFree(d_snap_gdn_ssm);  d_snap_gdn_ssm  = nullptr; }
        if (d_snap_last_h4)  { cudaFree(d_snap_last_h4);  d_snap_last_h4  = nullptr; }
        snap_valid = false;
    }

    bool ensure_snapshot_memory() {
        if (!loaded) return false;
        const size_t ple_cb = (ple.active && ple.d_conv_st && ple.conv_k > 1u)
            ? (static_cast<size_t>(ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float)) : 0u;
        size_t n_gdn = 0u;
        for (const auto& L : layers) if (!L.is_qsa) ++n_gdn;
        const size_t gdn_cb = (gdn_conv_k > 1u)
            ? (static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k - 1u) * sizeof(float)) : 0u;
        const size_t gdn_sb = static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv * sizeof(float);
        const size_t h4_b   = (d_last_h4 && hc_flat > 0u) ? (static_cast<size_t>(hc_flat) * sizeof(float)) : 0u;

        auto alloc_if = [](float*& ptr, size_t bytes) -> bool {
            if (bytes == 0u || ptr != nullptr) return true;
            if (cudaMalloc(&ptr, bytes) != cudaSuccess || !ptr) {
                ptr = nullptr;
                return false;
            }
            return true;
        };
        if (!alloc_if(d_snap_ple_conv, ple_cb) ||
            !alloc_if(d_snap_gdn_conv, n_gdn * gdn_cb) ||
            !alloc_if(d_snap_gdn_ssm,  n_gdn * gdn_sb) ||
            !alloc_if(d_snap_last_h4,  h4_b)) {
            free_snap_gpu();
            return false;
        }
        return true;
    }

    bool prepare_spec_rollback(be_engine*) {
        return ensure_snapshot_memory();
    }

    bool snapshot_state(be_engine* e) {
        snap_valid = false;
        if (!loaded || !e) return false;
        if (!ensure_snapshot_memory()) return false;
        const size_t ple_cb = (ple.active && ple.d_conv_st && ple.conv_k > 1u)
            ? (static_cast<size_t>(ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float)) : 0u;
        const size_t gdn_cb = (gdn_conv_k > 1u)
            ? (static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k - 1u) * sizeof(float)) : 0u;
        const size_t gdn_sb = static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv * sizeof(float);
        const size_t h4_b   = (d_last_h4 && hc_flat > 0u) ? (static_cast<size_t>(hc_flat) * sizeof(float)) : 0u;

        if (ple.active && !ple.sync_hist_from_gpu(e->stream)) return false;
        snap_ple_hist = ple.hist;
        if (ple_cb > 0u) {
            if (!d_snap_ple_conv ||
                cudaMemcpyAsync(d_snap_ple_conv, ple.d_conv_st, ple_cb, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                return false;
            }
        }
        size_t gi = 0u;
        snap_idx_pooled.resize(layers.size(), 0u);
        for (size_t li = 0u; li < layers.size(); ++li) {
            const auto& L = layers[li];
            if (!L.is_qsa) {
                if (gdn_cb > 0u && L.d_gdn_conv_st) {
                    if (!d_snap_gdn_conv ||
                        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_snap_gdn_conv) + gi * gdn_cb,
                                        L.d_gdn_conv_st, gdn_cb, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                        return false;
                    }
                }
                if (gdn_sb > 0u && L.d_gdn_ssm_st) {
                    if (!d_snap_gdn_ssm ||
                        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_snap_gdn_ssm) + gi * gdn_sb,
                                        L.d_gdn_ssm_st, gdn_sb, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                        return false;
                    }
                }
                ++gi;
            } else {
                snap_idx_pooled[li] = L.idx_pooled_done;
            }
        }
        if (h4_b > 0u) {
            if (!d_snap_last_h4 ||
                cudaMemcpyAsync(d_snap_last_h4, d_last_h4, h4_b, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                return false;
            }
        }
        snap_last_h4_pos        = last_h4_pos;
        snap_has_prev_h4        = has_prev_h4;
        snap_mtp_kv_len         = mtp.kv_len;
#if defined(__CUDACC__)
        snap_mtp_kv_valid_start = mtp.kv_valid_start;
#endif
        snap_mtp_last_anchor    = mtp.last_anchor;
        snap_mtp_last_pos       = mtp.last_pos;
        snap_mtp_prev_was_chunk = mtp.prev_was_chunk;
        snap_mtp_idx_pooled.resize(mtp.layers.size(), 0u);
        for (size_t mi = 0u; mi < mtp.layers.size(); ++mi) {
            snap_mtp_idx_pooled[mi] = mtp.layers[mi].idx_pooled_done;
        }
        snap_valid = true;
        return true;
    }

    bool restore_state(be_engine* e) {
        if (!loaded || !e || !snap_valid) return false;
        const size_t ple_cb = (ple.active && ple.d_conv_st && ple.conv_k > 1u)
            ? (static_cast<size_t>(ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float)) : 0u;
        const size_t gdn_cb = (gdn_conv_k > 1u)
            ? (static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k - 1u) * sizeof(float)) : 0u;
        const size_t gdn_sb = static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv * sizeof(float);
        const size_t h4_b   = (d_last_h4 && hc_flat > 0u) ? (static_cast<size_t>(hc_flat) * sizeof(float)) : 0u;

        ple.hist = snap_ple_hist;
        if (ple.active && !ple.sync_hist_to_gpu(e->stream)) return false;
        if (ple_cb > 0u) {
            if (!d_snap_ple_conv ||
                cudaMemcpyAsync(ple.d_conv_st, d_snap_ple_conv, ple_cb, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                return false;
            }
        }
        size_t gi = 0u;
        for (size_t li = 0u; li < layers.size(); ++li) {
            auto& L = layers[li];
            if (!L.is_qsa) {
                if (gdn_cb > 0u && L.d_gdn_conv_st) {
                    if (!d_snap_gdn_conv ||
                        cudaMemcpyAsync(L.d_gdn_conv_st, reinterpret_cast<const uint8_t*>(d_snap_gdn_conv) + gi * gdn_cb,
                                        gdn_cb, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                        return false;
                    }
                }
                if (gdn_sb > 0u && L.d_gdn_ssm_st) {
                    if (!d_snap_gdn_ssm ||
                        cudaMemcpyAsync(L.d_gdn_ssm_st, reinterpret_cast<const uint8_t*>(d_snap_gdn_ssm) + gi * gdn_sb,
                                        gdn_sb, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                        return false;
                    }
                }
                ++gi;
            } else if (li < snap_idx_pooled.size()) {
                L.idx_pooled_done = snap_idx_pooled[li];
            }
        }
        if (h4_b > 0u) {
            if (!d_snap_last_h4 ||
                cudaMemcpyAsync(d_last_h4, d_snap_last_h4, h4_b, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                return false;
            }
        }
        last_h4_pos        = snap_last_h4_pos;
        has_prev_h4        = snap_has_prev_h4;
        mtp.kv_len         = snap_mtp_kv_len;
#if defined(__CUDACC__)
        mtp.kv_valid_start = snap_mtp_kv_valid_start;
#endif
        mtp.last_anchor    = snap_mtp_last_anchor;
        mtp.last_pos       = snap_mtp_last_pos;
        mtp.prev_was_chunk = snap_mtp_prev_was_chunk;
        for (size_t mi = 0u; mi < mtp.layers.size() && mi < snap_mtp_idx_pooled.size(); ++mi) {
            mtp.layers[mi].idx_pooled_done = snap_mtp_idx_pooled[mi];
        }
        return true;
    }

    /* Full 1-step Native MTP speculative decode step with 0-ULP greedy parity (propose + W=2 verify + rollback/replay).
     * Only consume the draft as a second input if its bonus token will be returned. */
    bool generate_mtp_spec(
        be_engine* e,
        int32_t anchor_tok,
        uint32_t pos,
        int32_t out_toks[2],
        uint32_t& out_count,
        bool& out_accepted,
        int32_t eos_token_id = -1,
        uint32_t remaining = 2u)
    {
        out_count = 0u;
        out_accepted = false;
        if (!loaded || !e || idx_rewind_blocked(pos)) return false;
        if (!mtp.loaded || pos + 2u >= max_seq) {
            if (cudaMemcpyAsync(e->d_tok_in, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
            if (!forward_rows(e, e->d_tok_in, &anchor_tok, 1u, pos, nullptr, true)) return false;
            if (cudaMemcpyAsync(&out_toks[0], e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return false;
#if defined(__CUDACC__)
            if (!q4_await_d2h(e)) return false;
#endif
            if (!check_roce_synced(e, "qwen4_mtp_ar_sync")) return false;
            out_count = 1u;
            return true;
        }

        // The two-row and one-row attention paths must select the same mode.
        const bool use_zero_replay = q4_zero_replay_enabled() && zero_replay_supported &&
            pos != 2050u && pos > 0u && has_prev_h4 && last_h4_pos + 1u == pos && mtp.kv_len <= pos;
        bloodengine::spark::qwen4::PleHistoryState post0_ple_hist{};
        if (use_zero_replay) {
            if (!ensure_snapshot_memory()) return false;
            // A one-row replay primes KV but does not issue a new proposal.
            // Retain the pre-proposal tags and the compute_logits=false marker.
            snap_mtp_last_anchor    = mtp.last_anchor;
            snap_mtp_last_pos       = mtp.last_pos;
            snap_mtp_prev_was_chunk = true;
            if (ple.active) {
                if (!ple.sync_hist_from_gpu(e->stream)) return false;
                post0_ple_hist.prev2 = ple.hist.prev1;
#if defined(__CUDACC__)
                post0_ple_hist.prev1 = ple.mask_hist_tok(anchor_tok);
#else
                post0_ple_hist.prev1 = anchor_tok;
#endif
            }
        } else {
            if (!snapshot_state(e)) return false;
        }

        int32_t draft_tok = 0;
        if (!mtp_propose_one(e, anchor_tok, pos, draft_tok)) return false;

        if (use_zero_replay) {
            snap_ple_hist           = post0_ple_hist;
            snap_last_h4_pos        = pos;
            snap_has_prev_h4        = true;
            snap_mtp_kv_len         = mtp.kv_len;
#if defined(__CUDACC__)
            snap_mtp_kv_valid_start = mtp.kv_valid_start;
#endif
            const uint32_t blk_sz   = (zero_replay_idx_block_size > 0u) ? zero_replay_idx_block_size : 4u;
            const uint32_t post0_blk = (pos + 1u) / blk_sz;
            snap_idx_pooled.resize(layers.size(), 0u);
            for (size_t li = 0u; li < layers.size(); ++li) {
                if (layers[li].is_qsa) snap_idx_pooled[li] = post0_blk;
            }
            snap_mtp_idx_pooled.resize(mtp.layers.size(), 0u);
            for (size_t mi = 0u; mi < mtp.layers.size(); ++mi) {
                snap_mtp_idx_pooled[mi] = mtp.layers[mi].idx_pooled_done;
            }
            snap_valid = true;
        }

        const int32_t verify_ids[2] = { anchor_tok, draft_tok };
        if (cudaMemcpyAsync(e->d_tok_in, verify_ids, 2u * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
        e->prof_in_verify = true;
        verify_capture_row0 = use_zero_replay;
        const bool fwd_ok = forward_rows(e, e->d_tok_in, verify_ids, 2u, pos, nullptr, false);
        verify_capture_row0 = false;
        if (!fwd_ok) {
            e->prof_in_verify = false;
            return false;
        }
        e->prof_mark(be_engine::PB_VERIFY);
        run_lm_head_argmax(e, e->d_norm, 2u);
        e->prof_mark(be_engine::PB_NONE);
        e->prof_in_verify = false;

        int32_t preds[2] = { 0, 0 };
        if (cudaMemcpyAsync(preds, e->d_argmax, 2u * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return false;
#if defined(__CUDACC__)
        if (!q4_await_d2h(e)) return false;
#endif
        if (!check_roce_synced(e, "qwen4_mtp_verify_sync")) return false;

        out_accepted = (preds[0] == draft_tok);
        if (out_accepted && remaining > 1u && !e->is_eos(draft_tok, eos_token_id)) {
            out_toks[0]  = draft_tok;
            out_toks[1]  = preds[1];
            out_count    = 2u;
            return true;
        }

        // Rejection and a terminal first prediction both commit only the anchor.
        if (!restore_state(e)) return false;
        if (!use_zero_replay) {
            if (cudaMemcpyAsync(e->d_tok_in, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
            if (!forward_rows(e, e->d_tok_in, &anchor_tok, 1u, pos, nullptr, false)) return false;
        }
        out_toks[0] = preds[0];
        out_count   = 1u;
        return !e->roce_fault;
    }

    void reset_state(be_engine* e) {
        if (!loaded || !e) return;
        const size_t gdn_cb = static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k - 1u) * sizeof(float);
        const size_t gdn_sb = static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv * sizeof(float);
        for (auto& L : layers) {
            if (!L.is_qsa) {
                if (L.d_gdn_conv_st) cudaMemsetAsync(L.d_gdn_conv_st, 0, gdn_cb, e->stream);
                if (L.d_gdn_ssm_st)  cudaMemsetAsync(L.d_gdn_ssm_st,  0, gdn_sb, e->stream);
            } else {
                L.idx_pooled_done = 0u;
                L.idx_raw_valid_from = 0u;
            }
        }
        if (ple.active) {
            ple.hist.reset(ple.eos_id);
            ple.sync_hist_to_gpu(e->stream);
            if (ple.d_conv_st) {
                const size_t ple_cb = static_cast<size_t>(ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float);
                cudaMemsetAsync(ple.d_conv_st, 0, ple_cb, e->stream);
            }
        }
        if (d_last_h4) {
            cudaMemsetAsync(d_last_h4, 0, static_cast<size_t>(hc_flat) * sizeof(float), e->stream);
        }
        last_h4_pos = 0u;
        has_prev_h4 = false;
        mtp.kv_len         = 0u;
        mtp.kv_valid_start = 0u;
        mtp.last_anchor    = -1;
        mtp.last_pos       = 0xFFFFFFFFu;
        mtp.engaged        = false;
        mtp.prev_was_chunk = false;
        for (auto& ML : mtp.layers) ML.idx_pooled_done = 0u;
        snap_valid = false;
        prompt_ring.reset();
        spec_ctrl.reset_request(V);
        if (mtp.loaded && mtp.layers.size() == 1u) {
            spec_ctrl.pos_acc[0] = 3.2; spec_ctrl.pos_obs[0] = 4.0;
            spec_ctrl.pos_acc[1] = 1.2; spec_ctrl.pos_obs[1] = 4.0;
            spec_ctrl.pos_acc[2] = 0.6; spec_ctrl.pos_obs[2] = 4.0;
        }
        cudaStreamSynchronize(e->stream);
    }

    /* ========================================================================
     * Wave 22: Zero-Ramp SpecDec Prewarm, Y-Tree Parallel Verification &
     *          Rule-0 Adaptive Multi-Step Native MTP SpecDec
     * ======================================================================== */

    void free_tree_gdn_scratch() {
        for (float* p : d_tree_gdn_conv_nodes) if (p) cudaFree(p);
        for (float* p : d_tree_gdn_ssm_nodes)  if (p) cudaFree(p);
        d_tree_gdn_conv_nodes.clear();
        d_tree_gdn_ssm_nodes.clear();
        tree_gdn_m_cap = 0u;
    }

    bool ensure_tree_gdn_scratch(uint32_t M) {
        if (M == 0u || M > bloodengine::spark::mtp::BeYTreePlan::kMaxNodes) return false;
        if (M <= tree_gdn_m_cap && !d_tree_gdn_conv_nodes.empty()) return true;
        free_tree_gdn_scratch();
        size_t n_gdn = 0u;
        for (const auto& L : layers) if (!L.is_qsa) ++n_gdn;
        if (n_gdn == 0u) { tree_gdn_m_cap = M; return true; }

        const uint32_t cap = std::max<uint32_t>(M, 8u);
        const size_t c_bytes = static_cast<size_t>(cap) * gdn_conv_dim * (gdn_conv_k - 1u) * sizeof(float);
        const size_t s_bytes = static_cast<size_t>(cap) * gdn_hv * gdn_dk * gdn_dv * sizeof(float);
        d_tree_gdn_conv_nodes.assign(n_gdn, nullptr);
        d_tree_gdn_ssm_nodes.assign(n_gdn, nullptr);
        for (size_t gi = 0u; gi < n_gdn; ++gi) {
            if (cudaMalloc(&d_tree_gdn_conv_nodes[gi], c_bytes) != cudaSuccess ||
                cudaMalloc(&d_tree_gdn_ssm_nodes[gi],  s_bytes) != cudaSuccess) {
                free_tree_gdn_scratch();
                return false;
            }
        }
        tree_gdn_m_cap = cap;
        return true;
    }

    /* After everything else is on the card, so that the cache gets what is really left. */
    bool fill_expert_cache(be_engine* e) {
        auto mib = [](const char* name, size_t def) -> size_t {
            const char* v = std::getenv(name);
            return ((v && v[0]) ? static_cast<size_t>(strtoull(v, nullptr, 10)) : def) << 20;
        };
        /* A prompt of the longest step makes every buffer that later ones need. Without this the first long prompt
         * would ask for them when the cache has already taken the card. */
        const uint32_t rows = std::min<uint32_t>(e->max_m, max_seq);
        std::vector<int32_t> ids(rows);
        for (uint32_t i = 0u; i < rows; ++i) ids[i] = static_cast<int32_t>(i % std::max<uint32_t>(V, 1u));
        const bool ran = cudaMemcpyAsync(e->d_tok_in, ids.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) == cudaSuccess &&
                         forward_rows(e, e->d_tok_in, ids.data(), rows, 0u, nullptr, false);
        if (cudaStreamSynchronize(e->stream) != cudaSuccess || !ran) {
            fprintf(stderr, "[qwen4] not enough card memory to read %u words of a prompt at once; try BE_PREFILL_CHUNK=%u\n", rows, std::max(rows / 2u, 256u));
            return false;
        }
        reset_state(e);
        if (!expert_cache.build_pool(mib("BE_EXPERT_RESERVE_MB", 1024u), mib("BE_EXPERT_VRAM_MB", 0u), e->stream)) return false;
        fprintf(stderr, "[qwen4] experts: %.1f GB in pinned RAM, %u also in card memory\n",
                static_cast<double>(expert_cache.host_bytes()) / 1e9, expert_cache.resident());
        /* The times measured before had every expert in RAM. */
        if (spec_prewarm_done) { spec_prewarm_done = false; (void)prewarm_specdec(e); }
        return true;
    }

    /* Zero-Ramp Load-Time SpecDec Prewarm (`BE_SPEC_PREWARM`, default ON):
     *   - Captures `bb_graphs` across [1, 2, 4, 6, 8] verify widths + `mtp_graphs` using
     *     zero persistent KV allocation, seeds `spec_ctrl` CostPrior, and resets state cleanly! */
    bool prewarm_specdec(be_engine* e) {
        if (!loaded || !e || spec_prewarm_done || !q4_graph_eligible || !q4_graph_prealloc_done) return false;
        if (e->d_tok_in == nullptr || e->d_norm == nullptr || e->d_argmax == nullptr) return false;
        if (q4_internal_graph_disabled() || e->opts.use_cuda_graph == 0 || e->prof_enabled) return false;

        bloodengine::spark::mtp::BeSpecPrewarmConfig pcfg{};
        const uint32_t max_w = std::min<uint32_t>(8u, e->alloc_m_rows);
        int32_t dummy_ids[16]{};
        for (uint32_t i = 0u; i < 16u; ++i) dummy_ids[i] = static_cast<int32_t>(i % std::max<uint32_t>(V, 1u));

        double measured_ar_ms = 0.0;
        double measured_draft_ms = 0.0;
        double measured_verify_ms[17]{};
        const bool have_presnap = ensure_gdn_presnap_replay_scratch();

        for (uint32_t ri = 0u; ri < pcfg.kNumRungs; ++ri) {
            const uint32_t w = pcfg.widths[ri];
            if (w == 0u || w > max_w || w + 2u >= max_seq) continue;
            const bool is_ar = (w == 1u);
            if (cudaMemcpyAsync(e->d_tok_in, dummy_ids, static_cast<size_t>(w) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
                break;
            }
            /* Run 3 calls: warmup (0->1), capture (ready=true), timed graph replay.
             * Match exact verify flags (`gdn_presnap_capture_active`, `ple_capture_all_rows`, `skip_mtp_prime`)
             * so Request #1's VERY FIRST Adaptive MTP & DFlash2 verify hits pre-captured CUDA Graphs! */
            bool ok = true;
            for (uint32_t iter = 0u; iter < 3u && ok; ++iter) {
                const auto t0 = std::chrono::steady_clock::now();
                if (!is_ar) {
                    gdn_presnap_capture_active = have_presnap;
                    ple_capture_all_rows       = ple.active && (ple.conv_k > 1u);
                    skip_mtp_prime             = true;
                }
                ok = forward_rows(e, e->d_tok_in, dummy_ids, w, 0u, nullptr, is_ar);
                gdn_presnap_capture_active = false;
                ple_capture_all_rows       = false;
                skip_mtp_prime             = false;
                if (ok && !is_ar) run_lm_head_argmax(e, e->d_norm, w);
                if (ok && iter == 2u) {
                    cudaStreamSynchronize(e->stream);
                    const double dt = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    if (is_ar) measured_ar_ms = dt;
                    else       measured_verify_ms[w] = dt;
                }
            }
            if (is_ar && ok && mtp.loaded && q4_mtp_graph_eligible) {
                int32_t dt_out = 0;
                for (uint32_t iter = 0u; iter < 3u; ++iter) {
                    const auto t0 = std::chrono::steady_clock::now();
                    if (!mtp_propose_one(e, dummy_ids[0], 1u, dt_out)) break;
                    if (iter == 2u) {
                        measured_draft_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                    }
                }
            }
        }

        if (measured_ar_ms > 0.0) {
            spec_ctrl.seed_cost_prior(measured_ar_ms, measured_draft_ms, measured_verify_ms, 16u);
        }
        reset_state(e);
        spec_prewarm_done = true;
        return true;
    }

    /* Single-Forward Parallel / Y-Tree Target Verification across ALL 40 layers (M <= 16):
     *   - QSA layers: Tree RoPE (`start_pos + depth[m]`) + exact AR ancestor-mask SDPA
     *   - GDN layers: Branching per-node state snapshots (`k_q4_tree_gdn_branch_step_pdl`)
     *   - Zero-replay in-place winning-path commit via `commit_ytree_winning_path`! */
    bool forward_ytree_verify(
        be_engine* e,
        const bloodengine::spark::mtp::BeYTreePlan& plan,
        uint32_t start_pos,
        int32_t* out_argmax)
    {
        using namespace bloodengine::spark::qwen4;
        using namespace bloodengine::spark::mtp;
        if (!loaded || !e || !plan.validate() || start_pos + plan.num_nodes > max_seq) return false;
        if (idx_rewind_blocked(start_pos)) return false;
        const uint32_t M = plan.num_nodes;
        if (!ensure_scratch(M) || !ensure_tree_gdn_scratch(M)) return false;

        if (cudaMemcpyAsync(e->d_tok_in, plan.token_ids, static_cast<size_t>(M) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
        if (!embed_rows(e, e->d_tok_in, plan.token_ids, M, d_x_blk)) return false;
        launch_q4_tile_embed_4stream(d_x_blk, d_h, M, H, hc_count, e->stream);
        e->cur_launches++;

        float* d_h_cur     = d_h;
        float* d_h_alt_ptr = d_h_alt;
        float* d_inj_cur   = d_inj_pre;
        float* d_inj_alt_p = d_inj_alt;
        bool   pending_inj = false;
        size_t gdn_idx     = 0u;

        for (uint32_t li = 0u; li < L_num; ++li) {
            if (ple.active && li == ple.layer_idx) {
                if (pending_inj) {
                    launch_q4_mhc_inject_add(d_h_cur, d_inj_cur, d_o_buf, M, H, hc_count, e->stream);
                    e->cur_launches++;
                    pending_inj = false;
                }
                if (!run_ple(e, e->d_tok_in, plan.token_ids, d_h_cur, M, nullptr)) return false;
            }
            Layer& L = layers[li];
            const bool norm_p1 = trunk_plus1;

            run_hc_collapse_ex(e, L.hc_attn, d_h_cur, d_h_alt_ptr, d_o_buf, d_inj_cur, pending_inj,
                               d_x_blk, d_inj_alt_p, M);
            std::swap(d_inj_cur, d_inj_alt_p);

            if (!L.is_qsa) {
                if (L.gdn_qkv_split) {
                    run_gdn_sharded_qkvz(e, L, d_x_blk, M);
                } else {
                    run_linear_safe(e, L.gdn_qkv, d_x_blk, d_bank0, M, true);
                    run_linear_safe(e, L.gdn_z,   d_x_blk, d_bank2, M, true);
                }
                if (L.gdn_ba_fused) {
                    run_linear_safe(e, L.gdn_ba, d_x_blk, d_gdn_ba_tmp, M, true);
                    launch_q4_split_gguf_ba(d_gdn_ba_tmp, d_gdn_b, d_gdn_a, M, gdn_hv, e->stream);
                    e->cur_launches++;
                } else {
                    run_linear_safe(e, L.gdn_a, d_x_blk, d_gdn_a, M, true);
                    run_linear_safe(e, L.gdn_b, d_x_blk, d_gdn_b, M, true);
                }
                launch_q4_tree_gdn_branch_step(
                    d_bank0, L.d_gdn_conv_w, L.d_gdn_conv_st,
                    d_gdn_a, d_gdn_b, d_bank2,
                    L.d_gdn_a_log, L.d_gdn_dt_bias, L.d_gdn_norm_w,
                    L.d_gdn_ssm_st,
                    d_tree_gdn_conv_nodes[gdn_idx], d_tree_gdn_ssm_nodes[gdn_idx], d_bank3,
                    plan, gdn_hk, gdn_hv, gdn_dk, gdn_dv, gdn_conv_k, eps, 1u, gdn_tiled_v,
                    e->stream, frontier_pdl_enabled());
                e->cur_launches++;
                ++gdn_idx;
                qwen4_rt_detail::q4_invalidate_fp8_x(e);
                if (!run_gdn_out_proj(e, L, M, "q4_tree_gdn_o")) return false;
            } else {
                float* q_dst = L.fused_q_gate ? d_bank0 : d_bank1;
                run_linear_safe(e, L.q_proj, d_x_blk, q_dst,   M, true);
                run_linear_safe(e, L.k_proj, d_x_blk, d_k_buf, M, true);
                run_linear_safe(e, L.v_proj, d_x_blk, d_v_buf, M, true);
                if (L.fused_q_gate) {
                    launch_q4_split_q_gate(d_bank0, d_bank1, d_bank2, M, Hq_loc, Hd, e->stream);
                    e->cur_launches++;
                }
                if (L.d_q_norm) {
                    k_eng_head_rmsnorm<<<dim3(Hq_loc, M), 32, 0, e->stream>>>(
                        d_bank1, L.d_q_norm, M, Hq_loc, Hd, eps, norm_p1 ? 1u : 0u);
                    e->cur_launches++;
                }
                if (L.d_k_norm) {
                    k_eng_head_rmsnorm<<<dim3(Hkv_loc, M), 32, 0, e->stream>>>(
                        d_k_buf, L.d_k_norm, M, Hkv_loc, Hd, eps, norm_p1 ? 1u : 0u);
                    e->cur_launches++;
                }
                launch_q4_tree_rope_rows(d_bank1, plan, start_pos, Hq_loc,  Hd, rotary_dim, rope_theta, e->stream, frontier_pdl_enabled());
                launch_q4_tree_rope_rows(d_k_buf, plan, start_pos, Hkv_loc, Hd, rotary_dim, rope_theta, e->stream, frontier_pdl_enabled());
                e->cur_launches += 2u;

                const uint32_t gph = Hd >> 5u;
                if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                    k_eng_kv_append_fp8<<<dim3(Hkv_loc * gph, M), 32, 0, e->stream>>>(
                        d_k_buf, d_v_buf,
                        reinterpret_cast<uint8_t*>(L.d_k_cache), L.d_k_scale,
                        reinterpret_cast<uint8_t*>(L.d_v_cache), L.d_v_scale,
                        M, start_pos, nullptr, Hkv_loc, Hd, max_seq, 0u);
                    launch_q4_tree_qsa_sdpa_fp8(
                        d_bank1, reinterpret_cast<const uint8_t*>(L.d_k_cache), L.d_k_scale,
                        reinterpret_cast<const uint8_t*>(L.d_v_cache), L.d_v_scale,
                        L.fused_q_gate ? d_bank2 : nullptr, d_bank3,
                        plan, start_pos, Hq_loc, Hkv_loc, Hd, attn_scale, e->stream, frontier_pdl_enabled());
                } else {
                    const uint32_t kv_stride = Hkv_loc * Hd;
                    k_eng_kv_append_bf16<<<dim3((kv_stride + 255u) / 256u, M), 256, 0, e->stream>>>(
                        d_k_buf, d_v_buf,
                        reinterpret_cast<__nv_bfloat16*>(L.d_k_cache),
                        reinterpret_cast<__nv_bfloat16*>(L.d_v_cache),
                        M, start_pos, nullptr, Hkv_loc, Hd, max_seq, 0u);
                    launch_q4_tree_qsa_sdpa_bf16(
                        d_bank1, reinterpret_cast<const __nv_bfloat16*>(L.d_k_cache),
                        reinterpret_cast<const __nv_bfloat16*>(L.d_v_cache),
                        L.fused_q_gate ? d_bank2 : nullptr, d_bank3,
                        plan, start_pos, Hq_loc, Hkv_loc, Hd, attn_scale, e->stream, frontier_pdl_enabled());
                }
                e->cur_launches += 2u;
                qwen4_rt_detail::q4_invalidate_fp8_x(e);
                run_linear_safe(e, L.o_proj, d_bank3, d_o_buf, M, true);
                if (L.o_needs_allreduce && !frontier_allreduce_f32(e, d_o_buf, static_cast<size_t>(M) * H, "q4_tree_qsa_o")) {
                    return false;
                }
            }

            pending_inj = true;
            run_hc_collapse_ex(e, L.hc_mlp, d_h_cur, d_h_alt_ptr, d_o_buf, d_inj_cur, pending_inj,
                               d_x_blk, d_inj_alt_p, M);
            std::swap(d_inj_cur, d_inj_alt_p);

            if (L.use_moe3d) {
                float* saved_xhad = e->d_xhad;
                if (d_q4_xhad != nullptr) e->d_xhad = d_q4_xhad;
                Qwen4RouterWeightKind rk{};
                if (M <= 16u && E <= 512u && top_k <= 16u &&
                    qwen4_rt_detail::q4_router_mat_ok(L.moe_router, rk)) {
                    const bool need_rg = (L.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_gate3d.kind == bloodengine::spark::moe3d::MOE3D_JANGH2);
                    const bool need_ru = (L.moe_up3d.kind   == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_up3d.kind   == bloodengine::spark::moe3d::MOE3D_JANGH2);
                    const bool need_ar = (L.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_JANGT || L.moe_down3d.kind == bloodengine::spark::moe3d::MOE3D_JANGH2);
                    const bool need_ut = (L.moe_gate3d.kind != L.moe_up3d.kind);
                    frontier_ensure_moe3d_scratch(e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                                                  M, top_k, L.moe_gate3d.K, L.moe_gate3d.N, need_rg, need_ru, need_ar, need_ut);
                    bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(moe_sc, M, top_k, L.moe_gate3d.K, L.moe_gate3d.N, L.moe_down3d.N);
                    Qwen4FusedRouterDesc rd{};
                    rd.w_ptr = L.moe_router.d_w;
                    rd.s_ptr = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_s);
                    rd.b_ptr = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_b);
                    rd.bias  = L.moe_router.d_bias;
                    rd.x     = d_x_blk;
                    rd.logits_scratch = d_router_logits;
                    rd.done_cnt       = d_router_done;
                    rd.out_ids = moe_sc.d_top_ids;
                    rd.out_w   = moe_sc.d_top_w;
                    rd.kind    = static_cast<uint32_t>(rk);
                    rd.bits    = L.moe_router.bits;
                    rd.gs      = L.moe_router.gs;
                    rd.wpr     = L.moe_router.wpr;
                    rd.M = M; rd.E = E; rd.K = H; rd.top_k = top_k; rd.route_scale = 1.0f;
                    launch_q4_fused_router_topk_pdl(rd, e->stream, frontier_pdl_enabled());
                    bloodengine::spark::moe3d::launch_moe3d_forward_m1_16(
                        L.moe_gate3d, L.moe_up3d, L.moe_down3d,
                        d_x_blk, nullptr, nullptr, d_o_buf, moe_sc,
                        M, E, top_k,
                        bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK, 0u, 0u, 1.0f,
                        bloodengine::spark::moe3d::ACT_SWIGLU, 0.0f,
                        ep_start, ep_end, /*pre_routed=*/true, frontier_pdl_enabled(), e->stream);
                    e->cur_launches += (M >= 2u) ? 7u : 5u;
                } else {
                    run_moe3d_forward(
                        e, L.moe_router, nullptr,
                        L.moe_gate3d, L.moe_up3d, L.moe_down3d,
                        d_x_blk, d_x_blk, d_o_buf,
                        moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                        M, E, top_k,
                        bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK, 0u, 0u, 1.0f,
                        bloodengine::spark::moe3d::ACT_SWIGLU, 0.0f,
                        ep_start, ep_end);
                }
                e->d_xhad = saved_xhad;
            } else if (L.use_gguf_moe) {
                const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * E;
                const size_t need_mk = static_cast<size_t>(M) * top_k;
                if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, need_mk)) return false;
                Qwen4RouterWeightKind rk{};
                if (M <= 16u && E <= 512u && top_k <= 16u && qwen4_rt_detail::q4_router_mat_ok(L.moe_router, rk)) {
                    Qwen4FusedRouterDesc rd{};
                    rd.w_ptr = L.moe_router.d_w;
                    rd.s_ptr = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_s);
                    rd.b_ptr = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_b);
                    rd.bias = L.moe_router.d_bias; rd.x = d_x_blk;
                    rd.logits_scratch = d_router_logits; rd.done_cnt = d_router_done;
                    rd.out_ids = e->d_moe_grp_ids; rd.out_w = e->d_moe_grp_wts;
                    rd.kind = static_cast<uint32_t>(rk); rd.bits = L.moe_router.bits;
                    rd.gs = L.moe_router.gs; rd.wpr = L.moe_router.wpr;
                    rd.M = M; rd.E = E; rd.K = H; rd.top_k = top_k; rd.route_scale = 1.0f;
                    launch_q4_fused_router_topk_pdl(rd, e->stream, frontier_pdl_enabled());
                    e->cur_launches++;
                } else {
                    run_linear_safe(e, L.moe_router, d_x_blk, e->d_moe_grp_logits, M, true);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                        bloodengine::spark::moe3d::k_moe3d_route_batch,
                        e->d_moe_grp_logits, static_cast<const float*>(nullptr), e->d_moe_grp_ids, e->d_moe_grp_wts,
                        M, E, top_k, static_cast<uint32_t>(bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK),
                        0u, 0u, 1.0f);
                    e->cur_launches++;
                }
                uint32_t gml = 0u;
                const ReadyExperts rx = ready_experts(e, L, M);
                if (bloodengine::spark::gguf_moe::launch_gguf_moe_forward(
                    rx.gate, rx.up, rx.down,
                    d_x_blk, e->d_moe_grp_ids, e->d_moe_grp_wts,
                    e->d_xq8, e->d_xsc, e->d_xsum, d_o_buf, gguf_moe_sc,
                    M, top_k, ep_start, ep_end,
                    e->exact_prefill_parity, frontier_pdl_enabled(), e->stream, &gml) != cudaSuccess) return false;
                e->cur_launches += gml;
                if (!rx.counted) count_experts(e, L, M);
            } else {
                const size_t need_mk = static_cast<size_t>(M) * top_k;
                const size_t need_x  = static_cast<size_t>(M) * H;
                const size_t need_lg = static_cast<size_t>(M) * E;
                if (!spark_ensure_moe_grp_scratch(e, need_x, need_lg, need_mk)) return false;
                Qwen4RouterWeightKind rk{};
                if (M <= 16u && E <= 512u && top_k <= 16u && qwen4_rt_detail::q4_router_mat_ok(L.moe_router, rk)) {
                    Qwen4FusedRouterDesc rd{};
                    rd.w_ptr = L.moe_router.d_w;
                    rd.s_ptr = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_s);
                    rd.b_ptr = reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_b);
                    rd.bias = L.moe_router.d_bias; rd.x = d_x_blk;
                    rd.logits_scratch = d_router_logits; rd.done_cnt = d_router_done;
                    rd.out_ids = e->d_moe_grp_ids; rd.out_w = e->d_moe_grp_wts;
                    rd.kind = static_cast<uint32_t>(rk); rd.bits = L.moe_router.bits;
                    rd.gs = L.moe_router.gs; rd.wpr = L.moe_router.wpr;
                    rd.M = M; rd.E = E; rd.K = H; rd.top_k = top_k; rd.route_scale = 1.0f;
                    launch_q4_fused_router_topk_pdl(rd, e->stream, frontier_pdl_enabled());
                    e->cur_launches++;
                } else {
                    run_linear_safe(e, L.moe_router, d_x_blk, e->d_moe_grp_logits, M, true);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                        bloodengine::spark::moe3d::k_moe3d_route_batch,
                        e->d_moe_grp_logits, static_cast<const float*>(nullptr), e->d_moe_grp_ids, e->d_moe_grp_wts,
                        M, E, top_k, static_cast<uint32_t>(bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK),
                        0u, 0u, 1.0f);
                    e->cur_launches++;
                }
                std::vector<int32_t> h_ids(need_mk);
                std::vector<float>   h_wts(need_mk);
                cudaMemcpyAsync(h_ids.data(), e->d_moe_grp_ids, need_mk * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
                cudaMemcpyAsync(h_wts.data(), e->d_moe_grp_wts, need_mk * sizeof(float),   cudaMemcpyDeviceToHost, e->stream);
                if (!q4_await_d2h(e)) return false;
                cudaMemsetAsync(d_o_buf, 0, static_cast<size_t>(M) * H * sizeof(float), e->stream);

                const uint32_t ep_cnt = (ep_end > ep_start) ? (ep_end - ep_start) : 0u;
                std::vector<uint32_t> counts(ep_cnt, 0u);
                for (size_t idx = 0u; idx < need_mk; ++idx) {
                    const int32_t eid = h_ids[idx];
                    if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                        counts[static_cast<uint32_t>(eid) - ep_start]++;
                    }
                }
                std::vector<uint32_t> offsets(ep_cnt + 1u, 0u);
                for (uint32_t le = 0u; le < ep_cnt; ++le) offsets[le + 1u] = offsets[le] + counts[le];
                const size_t tot_local = offsets[ep_cnt];
                if (tot_local > 0u) {
                    std::vector<uint32_t> curs = offsets;
                    std::vector<int32_t> h_toks(tot_local, 0);
                    std::vector<float>   h_ewts(tot_local, 0.0f);
                    for (size_t idx = 0u; idx < need_mk; ++idx) {
                        const int32_t eid = h_ids[idx];
                        if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                            const uint32_t le = static_cast<uint32_t>(eid) - ep_start;
                            const uint32_t dst = curs[le]++;
                            h_toks[dst] = static_cast<int32_t>(idx / top_k);
                            h_ewts[dst] = h_wts[idx];
                        }
                    }
                    cudaMemcpyAsync(e->d_moe_grp_toks, h_toks.data(), tot_local * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                    cudaMemcpyAsync(e->d_moe_grp_ewts, h_ewts.data(), tot_local * sizeof(float),   cudaMemcpyHostToDevice, e->stream);
                    const uint32_t hb = (H + 255u) / 256u;
                    for (uint32_t le = 0u; le < ep_cnt; ++le) {
                        const uint32_t me = counts[le];
                        if (me == 0u) continue;
                        const uint32_t off = offsets[le];
                        const uint32_t ei  = L.exp_gate[le].N;
                        k_eng_gather_rows_f32<<<dim3(hb, me), 256, 0, e->stream>>>(
                            d_x_blk, e->d_moe_grp_toks + off, e->d_moe_grp_x, me, H);
                        qwen4_rt_detail::q4_invalidate_fp8_x(e);
                        run_linear_safe(e, L.exp_gate[le], e->d_moe_grp_x, d_bank0, me, false);
                        run_linear_safe(e, L.exp_up[le],   e->d_moe_grp_x, d_bank1, me, false);
                        const size_t mid = static_cast<size_t>(me) * ei;
                        k_eng_mlp_act_f32<<<static_cast<unsigned>((mid + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                            d_bank0, d_bank1, d_bank2, mid, 0u, 0.0f);
                        qwen4_rt_detail::q4_invalidate_fp8_x(e);
                        run_linear_safe(e, L.exp_down[le], d_bank2, d_bank3, me, false);
                        k_eng_scatter_add_weighted_f32<<<dim3(hb, me), 256, 0, e->stream>>>(
                            d_bank3, e->d_moe_grp_toks + off, e->d_moe_grp_ewts + off, d_o_buf, me, H);
                        e->cur_launches += 3u;
                    }
                }
            }
            if (L.has_shared_expert && (L.shared_is_sharded || e->opts.tp_rank == 0u)) {
                run_linear_safe(e, L.shared_gate, d_x_blk, d_bank0, M, false);
                run_linear_safe(e, L.shared_up,   d_x_blk, d_bank1, M, false);
                if (L.has_shared_expert_gate) run_linear_safe(e, L.shared_expert_gate, d_x_blk, d_sg_logit, M, false);
                const size_t smid = static_cast<size_t>(M) * L.shared_gate.N;
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(static_cast<unsigned>((smid + 255ULL) / 256ULL)), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_mlp_act_f32, d_bank0, d_bank1, d_bank2, smid, 0u, 0.0f);
                run_linear_safe(e, L.shared_down, d_bank2, d_sh_out, M, false);
                const size_t tot_h = static_cast<size_t>(M) * H;
                q4_launch_pdl(e->stream, dim3(static_cast<unsigned>((tot_h + 255ULL) / 256ULL)), dim3(256u), 0u,
                              frontier_pdl_enabled(),
                              qwen4_rt_detail::k_q4_shared_gate_add,
                              d_o_buf, d_sh_out, L.has_shared_expert_gate ? d_sg_logit : nullptr, M, H);
                e->cur_launches += 2u;
            }
            if (!frontier_allreduce_f32(e, d_o_buf, static_cast<size_t>(M) * H, "q4_tree_mlp_ar")) return false;
            pending_inj = true;
        }

        if (pending_inj) {
            launch_q4_mhc_inject_add(d_h_cur, d_inj_cur, d_o_buf, M, H, hc_count, e->stream);
            e->cur_launches++;
            pending_inj = false;
        }

        /* Save d_h_cur in d_h for winning-tail h4 extraction after verification */
        if (d_h_cur != d_h) {
            cudaMemcpyAsync(d_h, d_h_cur, static_cast<size_t>(M) * hc_flat * sizeof(float),
                            cudaMemcpyDeviceToDevice, e->stream);
        }
        run_hc_collapse_ex(e, hc_final, d_h_cur, d_h_alt_ptr, nullptr, nullptr, pending_inj, e->d_norm, nullptr, M);
        if (d_final_norm != nullptr) {
            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                e->d_norm, d_final_norm, e->d_norm, M, H, eps, trunk_plus1 ? 1u : 0u);
            e->cur_launches++;
        }
        run_lm_head_argmax(e, e->d_norm, M);
        if (out_argmax != nullptr) {
            if (cudaMemcpyAsync(out_argmax, e->d_argmax, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return false;
            if (!q4_await_d2h(e)) return false;
        }
        return !e->roce_fault;
    }

    /* Zero-Replay Winning-Path Commit: compacts QSA KV in-place & commits winning GDN/h4 tail! */
    bool commit_ytree_winning_path(
        be_engine* e,
        const bloodengine::spark::mtp::BeYTreeWinPath& win,
        uint32_t start_pos)
    {
        using namespace bloodengine::spark::mtp;
        if (!loaded || !e || win.path_len == 0u) return false;
        const size_t conv_elems = static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k - 1u);
        const size_t ssm_elems  = static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv;
        const bool kv_is_bf16   = (e->opts.kv_mode == BE_KV_BF16);
        size_t gdn_idx = 0u;
        for (auto& L : layers) {
            if (!L.is_qsa) {
                if (gdn_idx < d_tree_gdn_conv_nodes.size()) {
                    launch_q4_tree_gdn_commit(
                        d_tree_gdn_conv_nodes[gdn_idx], d_tree_gdn_ssm_nodes[gdn_idx],
                        L.d_gdn_conv_st, L.d_gdn_ssm_st,
                        win.win_tail_node, conv_elems, ssm_elems,
                        e->stream, frontier_pdl_enabled());
                    e->cur_launches++;
                }
                ++gdn_idx;
            } else {
                launch_q4_tree_kv_gather(
                    L.d_k_cache, L.d_k_scale, L.d_v_cache, L.d_v_scale,
                    L.has_indexer ? L.d_idx_k_cache_f32 : nullptr,
                    win, start_pos, Hkv_loc, Hd, L.has_indexer ? idx_hd : 0u,
                    kv_is_bf16, e->stream, frontier_pdl_enabled());
                e->cur_launches++;
            }
        }
        cudaMemcpyAsync(d_last_h4, d_h + static_cast<size_t>(win.win_tail_node) * hc_flat,
                        static_cast<size_t>(hc_flat) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
        last_h4_pos = start_pos + win.path_len - 1u;
        has_prev_h4 = true;
        return true;
    }

    /* Multi-Step Native MTP + BeMtpProxy2Head + PromptLookupRing -> Y-Tree Proposal (`M <= 16`)! */
    bool propose_mtp_ytree(
        be_engine* e,
        int32_t anchor_tok,
        uint32_t start_pos,
        const bloodengine::spark::mtp::BeAdaptiveSpecDecision& dec,
        bloodengine::spark::mtp::BeYTreePlan& out_plan,
        uint32_t& out_spine_proposed,
        double& out_draft_ms)
    {
        using namespace bloodengine::spark::mtp;
        out_plan.init_root(anchor_tok);
        out_spine_proposed = 0u;
        out_draft_ms = 0.0;
        if (!loaded || !mtp.loaded || !e || !has_prev_h4 || dec.draft_depth == 0u) return false;

        const auto td0 = std::chrono::steady_clock::now();
        int32_t spine_toks[BeYTreePlan::kMaxNodes]{};
        int32_t alt_toks[BeYTreePlan::kMaxNodes]{};
        float   spine_margin[BeYTreePlan::kMaxNodes]{};
        float   spine_conf[BeYTreePlan::kMaxNodes]{};
        for (uint32_t i = 0u; i < BeYTreePlan::kMaxNodes; ++i) {
            alt_toks[i] = -1;
            spine_margin[i] = 1e6f;
            spine_conf[i] = 1.0f;
        }

        const uint32_t max_d = std::min<uint32_t>(dec.draft_depth, BeYTreePlan::kMaxNodes - 1u);
        int32_t  cur_tok = anchor_tok;
        float*   cur_h4  = d_last_h4;
        uint32_t cur_pos = (start_pos > 0u && start_pos == last_h4_pos + 1u) ? last_h4_pos : start_pos;
        uint32_t produced = 0u;

        const float eff_abort_th = (mtp.layers.size() == 1u)
            ? std::max(dec.conf_abort_th, 0.70f) : dec.conf_abort_th;
        for (uint32_t s = 0u; s < max_d && cur_pos + 1u < max_seq; ++s) {
            int32_t top1 = 0;
            int32_t top2 = -1;
            float   conf = 1.0f;
            float   marg = 1e6f;
            bool    abort_after = false;

            /* Step s == 0: reuse CUDA-Graphed `mtp_propose_one` (~0.9 ms vs ~3.5 ms eager!) */
            if (s == 0u && cur_h4 == d_last_h4) {
                if (!mtp_propose_one(e, cur_tok, start_pos, top1)) break;
#if defined(__CUDACC__)
                if (mtp_proxy2.ready()) {
                    if (mtp_proxy2.readback_async(mtp_proxy2.h_out_pin, e->stream) == cudaSuccess &&
                        q4_await_d2h(e)) {
                        const BeMtpProxy2Out po = *mtp_proxy2.h_out_pin;
                        top1 = po.top_ids[0];
                        top2 = po.top_ids[1];
                        conf = po.top1_conf;
                        marg = po.margin;
                        abort_after = (conf < eff_abort_th);
                    }
                } else if (!e->need_all_logits && !e->cert_head_ready && planar_head.exl3_proxy_ready() && e->opts.tp_world_size <= 1u) {
                    if (planar_head.readback_exl3_proxy_async(planar_head.h_proxy_out_pin, e->stream) == cudaSuccess &&
                        q4_await_d2h(e)) {
                        const bloodengine::spark::qwen4::Q4Exl3ProxyOut po = *planar_head.h_proxy_out_pin;
                        top1 = po.top_ids[0];
                        top2 = po.top_ids[1];
                        conf = po.top1_conf;
                        marg = po.margin;
                        abort_after = (conf < eff_abort_th);
                    }
                }
#endif
            } else {
                if (!run_mtp_rows(e, cur_h4, &cur_tok, 1u, cur_pos, true)) break;
#if defined(__CUDACC__)
                if (mtp_proxy2.ready()) {
                    if (mtp_proxy2.run_step(e->d_norm, e->d_argmax, eff_abort_th, e->stream, true) != cudaSuccess) {
                        break;
                    }
                    e->cur_launches += 2u;
                    BeMtpProxy2Out po{};
                    if (mtp_proxy2.readback_async(mtp_proxy2.h_out_pin, e->stream) != cudaSuccess ||
                        !q4_await_d2h(e)) {
                        break;
                    }
                    po   = *mtp_proxy2.h_out_pin;
                    top1 = po.top_ids[0];
                    top2 = po.top_ids[1];
                    conf = po.top1_conf;
                    marg = po.margin;
                    abort_after = (po.should_abort != 0u);
                } else if (!e->need_all_logits && !e->cert_head_ready && planar_head.exl3_proxy_ready() && e->opts.tp_world_size <= 1u) {
                    if (planar_head.run_exl3_proxy_step(e->d_norm, e->d_argmax, eff_abort_th, e->stream, frontier_pdl_enabled()) != cudaSuccess) {
                        break;
                    }
                    e->cur_launches += planar_head.exl3_proxy_launch_count();
                    if (planar_head.readback_exl3_proxy_async(planar_head.h_proxy_out_pin, e->stream) != cudaSuccess ||
                        !q4_await_d2h(e)) {
                        break;
                    }
                    const bloodengine::spark::qwen4::Q4Exl3ProxyOut po = *planar_head.h_proxy_out_pin;
                    top1 = po.top_ids[0];
                    top2 = po.top_ids[1];
                    conf = po.top1_conf;
                    marg = po.margin;
                    abort_after = (po.should_abort != 0u);
                } else
#endif
                {
                    if (!e->need_all_logits && !e->cert_head_ready && planar_head.ready() && e->opts.tp_world_size <= 1u) {
                        if (planar_head.launch_exact_argmax(e->d_norm, e->d_argmax, nullptr, e->stream, frontier_pdl_enabled()) != cudaSuccess) {
                            break;
                        }
                        e->cur_launches += planar_head.launch_count();
                    } else {
                        run_lm_head_argmax(e, e->d_norm, 1u);
                    }
                    if (cudaMemcpyAsync(&top1, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
                        !q4_await_d2h(e)) {
                        break;
                    }
                }
            }

            spine_toks[produced]   = top1;
            alt_toks[produced]     = top2;
            spine_margin[produced] = marg;
            spine_conf[produced]   = conf;
            ++produced;

            if (abort_after) break;
            cur_tok = top1;
            cur_h4  = d_mtp_h;
            ++cur_pos;
        }

        /* Optional PromptLookupRing verbatim tail copy extension with neural-confidence merge guard! */
        if (prompt_ring.enabled() && produced < BeYTreePlan::kMaxNodes - 1u) {
            int32_t ext_buf[BeYTreePlan::kMaxNodes]{};
            const uint32_t ext_n = prompt_ring.propose_extension(ext_buf, BeYTreePlan::kMaxNodes - 1u);
            if (ext_n > 0u) {
                if (produced > 0u && !prompt_ring.allow_spine_merge(spine_toks[0], spine_conf[0], ext_buf[0])) {
                    /* Keep high-confidence neural spine, attach lookup candidate as parallel Y-Tree branch! */
                    if (alt_toks[0] < 0 || alt_toks[0] == spine_toks[0]) {
                        alt_toks[0]     = ext_buf[0];
                        spine_margin[0] = 0.0f;
                    }
                } else {
                    for (uint32_t ei = 0u; ei < ext_n && ei < max_d; ++ei) {
                        if (ei >= produced) {
                            spine_toks[produced]   = ext_buf[ei];
                            alt_toks[produced]     = -1;
                            spine_margin[produced] = 1e6f;
                            ++produced;
                        } else if (prompt_ring.allow_spine_merge(spine_toks[ei], spine_conf[ei], ext_buf[ei])) {
                            if (spine_toks[ei] != ext_buf[ei] && (alt_toks[ei] < 0 || alt_toks[ei] == spine_toks[ei])) {
                                alt_toks[ei] = spine_toks[ei];
                            }
                            spine_toks[ei] = ext_buf[ei];
                        }
                    }
                }
            }
        }

        out_plan.build_ytree(anchor_tok, spine_toks, alt_toks, spine_margin, produced, dec.tree_branches);
        out_spine_proposed = produced;
        out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        return out_plan.num_nodes > 1u;
    }

    /* Rule-0 Adaptive Multi-Step Native MTP + Y-Tree Single Step (0-ULP greedy exact, CUDA-Graphed verify!) */
    bool step_mtp_spec_adaptive(
        be_engine* e,
        int32_t anchor_tok,
        uint32_t start_pos,
        uint32_t remaining_tokens,
        bloodengine::spark::mtp::BeYTreeWinPath& out_win,
        bool allow_tree = true,
        int32_t eos_token_id = -1,
        uint32_t* out_drafted = nullptr)
    {
        using namespace bloodengine::spark::mtp;
        out_win = BeYTreeWinPath{};
        if (out_drafted) *out_drafted = 0u;
        if (!loaded || !e || start_pos >= max_seq) return false;
        if (idx_rewind_blocked(start_pos)) return false;
        const uint32_t max_emit = std::min<uint32_t>(
            remaining_tokens, (max_seq > start_pos) ? (max_seq - start_pos) : 0u);
        if (max_emit == 0u) return false;

        /* Y-Tree branching only safe when PLE is inactive and QSA dense/sparse boundary isn't crossed */
        const bool safe_tree = allow_tree && mtp.loaded && !ple.active && (start_pos + 16u <= 2051u);
        BeAdaptiveSpecDecision dec = spec_ctrl.choose(max_emit, safe_tree);
        if (e->opts.draft_k > 0u && max_emit >= 2u) {
            dec.use_ar_probe = false;
            dec.draft_depth  = std::min<uint32_t>(e->opts.draft_k, std::min<uint32_t>(15u, max_emit - 1u));
            if (!safe_tree) dec.tree_branches = 0u;
        }
        if (dec.use_ar_probe || dec.draft_depth == 0u || max_emit < 2u || !mtp.loaded || !has_prev_h4 ||
            start_pos + 2u > max_seq) {
            const auto t0 = std::chrono::steady_clock::now();
            if (cudaMemcpyAsync(e->d_tok_in, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
                return false;
            }
            if (!forward_rows(e, e->d_tok_in, &anchor_tok, 1u, start_pos, nullptr, true)) return false;
            int32_t next_tok = 0;
            if (cudaMemcpyAsync(&next_tok, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
                !q4_await_d2h(e)) {
                return false;
            }
            if (!check_roce_synced(e, "q4_mtp_adapt_ar")) return false;
            const double ar_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            spec_ctrl.observe_ar(ar_ms);
            out_win.path_nodes[0]   = 0u;
            out_win.path_len        = 1u;
            out_win.emitted_toks[0] = next_tok;
            out_win.emitted_count   = 1u;
            out_win.accepted_drafts = 0u;
            out_win.win_tail_node   = 0u;
            prompt_ring.push_token(next_tok);
            return true;
        }

        const uint32_t pre_mtp_kv = mtp.kv_len;
        BeYTreePlan plan{};
        uint32_t spine_prop = 0u;
        double   draft_ms   = 0.0;
        e->prof_mark(be_engine::PB_DRAFT);
        const bool proposed = propose_mtp_ytree(e, anchor_tok, start_pos, dec, plan, spine_prop, draft_ms);
        e->prof_mark(be_engine::PB_NONE);
        if (!proposed || plan.num_nodes <= 1u) {
            mtp.kv_len = pre_mtp_kv;
            return false;
        }

        /* Fast CUDA-Graphed Linear-Chain Verify Path (works for BOTH JANGHT & GGUF, PLE & QSA Indexer K!) */
        const bool is_linear_chain = (plan.num_nodes == spine_prop + 1u);
        if (is_linear_chain && ensure_gdn_presnap_replay_scratch()) {
            const uint32_t draft_k = std::min<uint32_t>(
                spine_prop, std::min<uint32_t>(max_emit - 1u, (max_seq - start_pos) - 1u));
            const uint32_t W = draft_k + 1u;
            bloodengine::spark::qwen4::PleHistoryState pre_ple_hist{};
            if (ple.active) {
                if (!ple.sync_hist_from_gpu(e->stream)) return false;
                pre_ple_hist = ple.hist;
            }
            std::vector<uint32_t> pre_idx_pooled(layers.size(), 0u);
            for (size_t li = 0u; li < layers.size(); ++li) {
                if (layers[li].is_qsa) pre_idx_pooled[li] = layers[li].idx_pooled_done;
            }

            int32_t verify_ids[17]{};
            for (uint32_t i = 0u; i < W; ++i) verify_ids[i] = plan.token_ids[i];
            if (cudaMemcpyAsync(e->d_tok_in, verify_ids, static_cast<size_t>(W) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
                return false;
            }

            const auto tv0 = std::chrono::steady_clock::now();
            e->prof_in_verify          = true;
            gdn_presnap_capture_active = true;
            ple_capture_all_rows       = ple.active && (ple.conv_k > 1u);
            skip_mtp_prime             = true;
            const bool fwd_ok = forward_rows(e, e->d_tok_in, verify_ids, W, start_pos, nullptr, false);
            gdn_presnap_capture_active = false;
            ple_capture_all_rows       = false;
            skip_mtp_prime             = false;
            if (!fwd_ok) {
                e->prof_in_verify = false;
                return false;
            }
            e->prof_mark(be_engine::PB_VERIFY);
            run_lm_head_argmax(e, e->d_norm, W);
            e->prof_mark(be_engine::PB_NONE);
            e->prof_in_verify = false;

            int32_t preds[17]{};
            if (cudaMemcpyAsync(preds, e->d_argmax, static_cast<size_t>(W) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
                !q4_await_d2h(e)) {
                return false;
            }
            if (!check_roce_synced(e, "q4_mtp_adapt_verify")) return false;
            const double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

            uint32_t n_acc  = 0u;
            uint32_t n_emit = 0u;
            for (uint32_t j = 0u; j <= draft_k; ++j) {
                const int32_t p = preds[j];
                out_win.path_nodes[n_emit]   = j;
                out_win.emitted_toks[n_emit] = p;
                ++n_emit;
                if (j < draft_k && p == verify_ids[j + 1u]) {
                    ++n_acc;
                    if (n_emit >= max_emit || e->is_eos(p, eos_token_id)) break;
                } else {
                    break;
                }
            }
            const uint32_t n_commit = n_emit; /* exact committed rows [0 .. n_commit - 1] */
            out_win.path_len        = n_commit;
            out_win.emitted_count   = n_emit;
            out_win.accepted_drafts = n_acc;
            out_win.win_tail_node   = n_commit - 1u;
            out_win.won_via_branch  = false;

            if (n_commit < W) {
                if (!commit_gdn_presnap_replay(e, n_commit)) return false;
                if (ple.active) {
                    ple.hist = pre_ple_hist;
                    for (uint32_t r = 0u; r < n_commit; ++r) {
                        ple.hist.prev2 = ple.hist.prev1;
                        ple.hist.prev1 = ple.mask_hist_tok(verify_ids[r]);
                    }
                    ple.sync_hist_to_gpu(e->stream);
                    if (ple.d_conv_st && d_ple_conv_rows && ple.conv_k > 1u) {
                        const size_t ple_cb = static_cast<size_t>(ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float);
                        cudaMemcpyAsync(ple.d_conv_st,
                                        reinterpret_cast<const uint8_t*>(d_ple_conv_rows) + static_cast<size_t>(n_commit - 1u) * ple_cb,
                                        ple_cb, cudaMemcpyDeviceToDevice, e->stream);
                    }
                }
                const uint32_t commit_blk = (start_pos + n_commit) / idx_block_size;
                for (size_t li = 0u; li < layers.size(); ++li) {
                    if (layers[li].is_qsa) layers[li].idx_pooled_done = std::max(pre_idx_pooled[li], commit_blk);
                }
                cudaMemcpyAsync(d_last_h4, d_h + static_cast<size_t>(n_commit - 1u) * hc_flat,
                                static_cast<size_t>(hc_flat) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                last_h4_pos = start_pos + n_commit - 1u;
                has_prev_h4 = true;
            }

            /* Keep MTP KV exact: step s=0 already wrote exact (prev_h4, anchor_tok) at start_pos-1;
             * now overwrite [start_pos .. start_pos + n_commit - 2] with exact trunk d_h[0..n_commit-2]! */
            mtp.kv_len = start_pos;
            const uint32_t mtp_base_blk = start_pos / idx_block_size;
            for (auto& ML : mtp.layers) {
                if (ML.is_qsa && ML.has_indexer) ML.idx_pooled_done = std::min(ML.idx_pooled_done, mtp_base_blk);
            }
            if (n_commit > 1u) {
                if (!run_mtp_rows(e, d_h, verify_ids + 1u, n_commit - 1u, start_pos, false)) return false;
            }
            mtp.last_anchor    = -1;
            mtp.last_pos       = 0xFFFFFFFFu;
            mtp.prev_was_chunk = true;

            for (uint32_t i = 0u; i < out_win.emitted_count; ++i) {
                prompt_ring.push_token(out_win.emitted_toks[i]);
            }
            if (out_drafted) *out_drafted = draft_k;
            spec_ctrl.observe_spec_step(draft_k, W, n_acc, false, draft_ms, ver_ms);
            return !e->roce_fault;
        }

        const auto tv0 = std::chrono::steady_clock::now();
        int32_t argmax[BeYTreePlan::kMaxNodes]{};
        e->prof_in_verify = true;
        const bool y_ok = forward_ytree_verify(e, plan, start_pos, argmax);
        e->prof_in_verify = false;
        if (!y_ok) return false;
        const double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

        out_win = verify_ytree_greedy(plan, argmax);
        /* Trim cleanly if EOS or max_emit reached mid-path */
        for (uint32_t i = 0u; i < out_win.emitted_count; ++i) {
            if (i + 1u >= max_emit || e->is_eos(out_win.emitted_toks[i], eos_token_id)) {
                out_win.emitted_count   = i + 1u;
                out_win.path_len        = i + 1u;
                out_win.win_tail_node   = out_win.path_nodes[i];
                if (out_win.accepted_drafts > i) out_win.accepted_drafts = i;
                break;
            }
        }
        if (!commit_ytree_winning_path(e, out_win, start_pos)) return false;
        mtp.kv_len = start_pos;
        if (out_win.path_len > 1u) {
            for (uint32_t p = 0u; p + 1u < out_win.path_len; ++p) {
                const uint32_t nd = out_win.path_nodes[p];
                const int32_t  tk = plan.token_ids[out_win.path_nodes[p + 1u]];
                if (!run_mtp_rows(e, d_h + static_cast<size_t>(nd) * hc_flat, &tk, 1u, start_pos + p, false)) return false;
            }
        }
        for (uint32_t i = 0u; i < out_win.emitted_count; ++i) {
            prompt_ring.push_token(out_win.emitted_toks[i]);
        }
        if (out_drafted) *out_drafted = spine_prop;
        spec_ctrl.observe_spec_step(
            spine_prop, plan.num_nodes, out_win.accepted_drafts,
            out_win.won_via_branch, draft_ms, ver_ms);
        return true;
    }

    /* Native 1-Step MTP Full-Logits Proposal (CUDA-Graphed via mtp_graphs[sp][2], zero D2H sync!):
     * Populates e->d_logits[0..V-1] with exact MTP draft logits for lossless Leviathan T > 0 sampling. */
    bool mtp_propose_logits(be_engine* e, int32_t anchor_tok, uint32_t pos) {
        if (!loaded || !mtp.loaded || !e || !has_prev_h4) return false;
        const uint32_t mtp_pos = (pos > 0u && pos == last_h4_pos + 1u) ? last_h4_pos : pos;
        if (mtp_pos >= max_seq) return false;

        e->prof_mark(be_engine::PB_DRAFT);
        mtp.engaged = true;
        if (mtp_pos == 0u) {
            mtp.kv_valid_start = 0u;
        } else if (mtp.kv_len == 0u) {
            mtp.kv_valid_start = mtp_pos;
        }

        const bool saved_cert = e->cert_head_ready;
        e->cert_head_ready = false;
        e->need_all_logits = true;

        const uint32_t sp = (mtp_pos + 1u > 2051u) ? 1u : 0u;
        constexpr uint32_t ch = 2u; /* dedicated full-logits slot (no proxy2, no cert_head) */
        bool idx_pool_cont = true;
        const uint32_t req_blk = mtp_pos / idx_block_size;
        for (const auto& ML : mtp.layers) {
            if (ML.is_qsa && ML.has_indexer && ML.idx_pooled_done < req_blk) {
                idx_pool_cont = false;
                break;
            }
        }
        const bool use_graph = q4_mtp_graph_eligible && q4_graph_prealloc_done &&
                               (e->opts.use_cuda_graph != 0) && !e->prof_enabled &&
                               !q4_internal_graph_disabled() && idx_pool_cont &&
                               (mtp.kv_valid_start == 0u) &&
                               !mtp_graphs[sp][ch].failed;

        bool ran_ok = true;
        if (use_graph) {
            if (!ensure_exl3_yh_for_graph(e)) {
                e->cert_head_ready = saved_cert;
                e->need_all_logits = false;
                return false;
            }
            const bool emb_pre = exl3_emb.active && !exl3_emb.gpu_ready;
            if (emb_pre && !ensure_mtp_scratch(1u)) {
                e->cert_head_ready = saved_cert;
                e->need_all_logits = false;
                return false;
            }

            Q4GraphSlot& g = mtp_graphs[sp][ch];
            if (g.ready && g.sig_kv_mode != e->opts.kv_mode) {
                destroy_q4_graph_slot(g);
            }
            if (emb_pre && !embed_rows(e, d_mtp_ids, &anchor_tok, 1u, d_mtp_emb)) {
                e->cert_head_ready = saved_cert;
                e->need_all_logits = false;
                return false;
            }
            h_graph_pos_pin[1] = static_cast<int32_t>(mtp_pos);
            h_graph_pos_pin[2] = anchor_tok;
            cudaMemcpyAsync(&d_graph_pos[1], &h_graph_pos_pin[1], sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            cudaMemcpyAsync(d_mtp_ids,       &h_graph_pos_pin[2], sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

            auto emit_mtp_logits = [&]() -> bool {
                if (!run_mtp_rows_dev(e, d_last_h4, d_mtp_ids, 1u, mtp_pos, &d_graph_pos[1], static_cast<int>(sp), true,
                                      emb_pre ? d_mtp_emb : nullptr)) {
                    return false;
                }
                run_lm_head_argmax(e, e->d_norm, 1u);
                return true;
            };

            if (g.warmup == 0u) {
                ran_ok = emit_mtp_logits();
                if (ran_ok) g.warmup = 1u;
            } else if (!g.ready) {
                const auto tg0 = std::chrono::steady_clock::now();
                const uint64_t l0 = e->cur_launches;
                bool cap_ok = (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
                if (cap_ok) {
                    cap_ok = emit_mtp_logits();
                    cudaGraph_t gr = nullptr;
                    const cudaError_t e_end = cudaStreamEndCapture(e->stream, &gr);
                    if (cap_ok && e_end == cudaSuccess && gr != nullptr) {
                        cudaGraphExec_t ex = nullptr;
                        if (cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0) == cudaSuccess && ex != nullptr) {
                            g.graph       = gr;
                            g.exec        = ex;
                            g.launches    = e->cur_launches - l0;
                            g.sig_kv_mode = e->opts.kv_mode;
                            g.ready       = true;
                        } else {
                            cudaGraphDestroy(gr);
                            cap_ok = false;
                        }
                    } else {
                        if (gr) cudaGraphDestroy(gr);
                        cap_ok = false;
                    }
                }
                e->cur_launches = l0;
                e->graph_record_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tg0).count();
                if (g.ready) {
                    ran_ok = (cudaGraphLaunch(g.exec, e->stream) == cudaSuccess);
                    e->cur_launches += g.launches;
                } else {
                    g.failed = true;
                    ran_ok = emit_mtp_logits();
                }
            } else {
                ran_ok = (cudaGraphLaunch(g.exec, e->stream) == cudaSuccess);
                e->cur_launches += g.launches;
            }
            if (ran_ok) {
                mtp.kv_len = mtp_pos + 1u;
                const uint32_t new_blk = (mtp_pos + 1u) / idx_block_size;
                for (auto& ML : mtp.layers) {
                    if (ML.is_qsa && ML.has_indexer) ML.idx_pooled_done = new_blk;
                }
            }
        } else {
            ran_ok = run_mtp_rows(e, d_last_h4, &anchor_tok, 1u, mtp_pos, true);
            if (ran_ok) run_lm_head_argmax(e, e->d_norm, 1u);
        }

        e->cert_head_ready = saved_cert;
        e->need_all_logits = false;
        e->prof_mark(be_engine::PB_NONE);
        if (!ran_ok || e->roce_fault) return false;
        mtp.last_anchor = anchor_tok;
        mtp.last_pos    = mtp_pos;
        return true;
    }

    /* Lossless Leviathan et al. Rejection-Sampled 1-Step Native MTP for T > 0 (`top_k`, `top_p`,
     * `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias`).
     * 100% on-GPU (zero 1 MB logits D2H, mathematically exact marginal distribution p_0(x))! */
    bool generate_mtp_spec_sampled(
        be_engine* e,
        int32_t anchor_tok,
        uint32_t pos,
        const be_sampling_desc_v2_t* sampling,
        const int32_t* fallback_gen_hist,
        uint32_t fallback_gen_len,
        int32_t out_toks[2],
        uint32_t& out_count,
        bool& out_accepted)
    {
        out_count = 0u;
        out_accepted = false;
#if !defined(__CUDACC__)
        (void)e; (void)anchor_tok; (void)pos; (void)sampling;
        (void)fallback_gen_hist; (void)fallback_gen_len; (void)out_toks;
        return false;
#else
        using namespace bloodengine::spark::sampling;
        using namespace bloodengine::spark::certified_sampler;
        if (!loaded || !mtp.loaded || !e || !sampling || !has_prev_h4 || pos + 2u >= max_seq || idx_rewind_blocked(pos)) return false;
        if (!e->leviathan_mtp.ensure(V) || !e->cert_sampler.ensure()) return false;

        const SparkGpuSampleParams sp = make_sample_params(V, sampling, static_cast<uint64_t>(pos));
        if (sp.temperature <= 0.0f || sp.top_k == 1u) return false;

        const bool use_zero_replay = q4_zero_replay_enabled() && zero_replay_supported &&
            pos != 2050u && pos > 0u && has_prev_h4 && last_h4_pos + 1u == pos && mtp.kv_len <= pos;
        bloodengine::spark::qwen4::PleHistoryState post0_ple_hist{};
        if (use_zero_replay) {
            if (!ensure_snapshot_memory()) return false;
            snap_mtp_last_anchor    = mtp.last_anchor;
            snap_mtp_last_pos       = mtp.last_pos;
            snap_mtp_prev_was_chunk = true;
            if (ple.active) {
                if (!ple.sync_hist_from_gpu(e->stream)) return false;
                post0_ple_hist.prev2 = ple.hist.prev1;
#if defined(__CUDACC__)
                post0_ple_hist.prev1 = ple.mask_hist_tok(anchor_tok);
#else
                post0_ple_hist.prev1 = anchor_tok;
#endif
            }
        } else {
            if (!snapshot_state(e)) return false;
        }

        /* 1. MTP 1-step full draft logits -> apply penalties/bias -> sample x_1 ~ q(x) on GPU */
        if (!mtp_propose_logits(e, anchor_tok, pos)) return false;
        const float* d_q_eff = nullptr;
        if (!spark_prepare_penalized_logits_gpu(
                e, e->d_logits, V, sampling, fallback_gen_hist, fallback_gen_len,
                e->leviathan_mtp.d_q_logits, &d_q_eff, nullptr, nullptr, true)) {
            return false;
        }

        CertSampleConfig p0_cfg{};
        p0_cfg.vocab_size     = V;
        p0_cfg.fsm_words      = 0u;
        p0_cfg.temperature    = sp.temperature;
        p0_cfg.top_p          = sp.top_p;
        p0_cfg.top_k          = sp.top_k;
        p0_cfg.min_p          = sp.min_p;
        p0_cfg.top_logprobs_k = 0u;
        p0_cfg.vocab_offset   = 0u;
        p0_cfg.seed           = sp.rng_seed;
        p0_cfg.req_id         = 0ULL;
        p0_cfg.token_pos      = static_cast<uint64_t>(pos);

        CertSampleConfig q_cfg = p0_cfg;
        q_cfg.token_pos = static_cast<uint64_t>(pos) ^ 0x44524146545F5131ULL;

        int32_t draft_tok = 0;
        if (e->leviathan_mtp.extract_nucleus_and_sample(
                e->cert_sampler, d_q_eff, nullptr, q_cfg,
                e->leviathan_mtp.d_q_meta, e->stream, &draft_tok, true) != cudaSuccess) {
            return false;
        }
        if (draft_tok < 0 || static_cast<uint32_t>(draft_tok) >= V) return false;

        if (use_zero_replay) {
            snap_ple_hist           = post0_ple_hist;
            snap_last_h4_pos        = pos;
            snap_has_prev_h4        = true;
            snap_mtp_kv_len         = mtp.kv_len;
#if defined(__CUDACC__)
            snap_mtp_kv_valid_start = mtp.kv_valid_start;
#endif
            const uint32_t blk_sz   = (zero_replay_idx_block_size > 0u) ? zero_replay_idx_block_size : 4u;
            const uint32_t post0_blk = (pos + 1u) / blk_sz;
            snap_idx_pooled.resize(layers.size(), 0u);
            for (size_t li = 0u; li < layers.size(); ++li) {
                if (layers[li].is_qsa) snap_idx_pooled[li] = post0_blk;
            }
            snap_mtp_idx_pooled.resize(mtp.layers.size(), 0u);
            for (size_t mi = 0u; mi < mtp.layers.size(); ++mi) {
                snap_mtp_idx_pooled[mi] = mtp.layers[mi].idx_pooled_done;
            }
            snap_valid = true;
        }

        /* 2. Parallel W=2 Target Verify (CUDA-Graphed bb_graphs[2][0][sp][mp]) + W=2 Full LM Head */
        const int32_t verify_ids[2] = { anchor_tok, draft_tok };
        if (cudaMemcpyAsync(e->d_tok_in, verify_ids, 2u * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
            return false;
        }
        e->prof_in_verify = true;
        verify_capture_row0 = use_zero_replay;
        const bool fwd_ok = forward_rows(e, e->d_tok_in, verify_ids, 2u, pos, nullptr, false);
        verify_capture_row0 = false;
        if (!fwd_ok) {
            e->prof_in_verify = false;
            return false;
        }
        e->prof_mark(be_engine::PB_VERIFY);
        const bool saved_cert = e->cert_head_ready;
        e->cert_head_ready = false;
        e->need_all_logits = true;
        run_lm_head_argmax(e, e->d_norm, 2u);
        e->cert_head_ready = saved_cert;
        e->need_all_logits = false;
        e->prof_mark(be_engine::PB_NONE);
        e->prof_in_verify = false;
        if (e->roce_fault) return false;

        /* 3. Row-0 Target Nucleus + Exact Leviathan Accept/Reject + Residual norm(max(0, p_0 - q)) on GPU.
         * When FSM bitmask or TP > 1 is active, delegate seamlessly to Universal `specdec_tpos_ws`! */
        const bool has_fsm = (sampling->fsm_bitmask_ptr != 0ULL && sampling->fsm_bitmask_words > 0u);
        if (has_fsm || e->opts.tp_world_size > 1u) {
            if (!specdec_tpos_ws.ensure(V, 16u)) return false;
            const int32_t* h_hist = (sampling->gen_history_ptr != 0ULL && sampling->gen_history_len > 0u)
                ? reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(sampling->gen_history_ptr))
                : fallback_gen_hist;
            const uint32_t h_len = (sampling->gen_history_ptr != 0ULL && sampling->gen_history_len > 0u)
                ? sampling->gen_history_len
                : fallback_gen_len;
            const uint32_t eff_hist = std::min<uint32_t>(h_len, specdec_tpos_ws.hist_cap);
            if (eff_hist > 0u && h_hist != nullptr) {
                cudaMemcpyAsync(specdec_tpos_ws.d_hist_buf, h_hist, eff_hist * sizeof(int32_t),
                                cudaMemcpyHostToDevice, e->stream);
            }
            cudaMemcpyAsync(specdec_tpos_ws.d_draft_ids, &draft_tok, sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream);
            uint32_t fsm_words = 0u;
            const uint32_t* d_fsm = nullptr;
            if (has_fsm) {
                fsm_words = std::min<uint32_t>(sampling->fsm_bitmask_words, (V + 31u) >> 5u);
                if (!e->gpu_sampler.ensure(V, fsm_words, 0u, 0u)) return false;
                cudaMemcpyAsync(e->gpu_sampler.d_fsm_bitmask,
                                reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(sampling->fsm_bitmask_ptr)),
                                static_cast<size_t>(fsm_words) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, e->stream);
                d_fsm = e->gpu_sampler.d_fsm_bitmask;
            }
            bloodengine::spark::specdec_tpos::SpecDecTposConfig tcfg =
                bloodengine::spark::specdec_tpos::specdec_config_from_abi_v2(
                    V, 1u,
                    bloodengine::spark::specdec_tpos::SPEC_LANE_MTP,
                    bloodengine::spark::specdec_tpos::SPEC_DRAFT_SOFT_LOGITS,
                    e->opts.tp_world_size, e->opts.tp_rank, /*slot_id=*/0u,
                    /*req_id=*/0ULL, static_cast<uint64_t>(pos), sampling);
            tcfg.fsm_words = fsm_words;
            bloodengine::spark::specdec_tpos::SpecDecTposResult tres{};
            if (specdec_tpos_ws.enqueue_verify(
                    e->cert_sampler, e->d_logits, e->leviathan_mtp.d_q_logits,
                    specdec_tpos_ws.d_draft_ids, d_fsm,
                    eff_hist > 0u ? specdec_tpos_ws.d_hist_buf : nullptr, eff_hist,
                    nullptr, 0u, tcfg, e->stream, frontier_pdl_enabled()) != cudaSuccess ||
                specdec_tpos_ws.await_result(e->stream, &tres) != cudaSuccess) {
                return false;
            }
            if (tres.accepted_count >= 1u && tres.emitted_count >= 2u) {
                out_toks[0]  = tres.emitted_tokens[0];
                out_toks[1]  = tres.emitted_tokens[1];
                out_count    = 2u;
                out_accepted = true;
                return true;
            }
            if (!restore_state(e)) return false;
            if (!use_zero_replay) {
                if (cudaMemcpyAsync(e->d_tok_in, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
                    return false;
                }
                if (!forward_rows(e, e->d_tok_in, &anchor_tok, 1u, pos, nullptr, false)) return false;
            }
            out_toks[0]  = tres.emitted_tokens[0];
            out_count    = 1u;
            out_accepted = false;
            return !e->roce_fault;
        }

        const float* d_p0_eff = nullptr;
        if (!spark_prepare_penalized_logits_gpu(
                e, e->d_logits, V, sampling, fallback_gen_hist, fallback_gen_len,
                e->leviathan_mtp.d_p0_logits, &d_p0_eff, nullptr, nullptr, true)) {
            return false;
        }
        if (e->leviathan_mtp.extract_nucleus_and_sample(
                e->cert_sampler, d_p0_eff, nullptr, p0_cfg,
                e->leviathan_mtp.d_p0_meta, e->stream, nullptr, true) != cudaSuccess) {
            return false;
        }
        LeviathanDecision dec{};
        if (e->leviathan_mtp.accept_or_residual(
                e->cert_sampler, d_q_eff, d_p0_eff,
                e->leviathan_mtp.d_q_meta, e->leviathan_mtp.d_p0_meta,
                p0_cfg, e->stream, &dec, true) != cudaSuccess) {
            return false;
        }

        if (dec.accepted != 0u) {
            /* Accepted x_1! Sample bonus token from row 1 (`e->d_logits + V`) with exact updated penalty history! */
            const int32_t* base_hist = (sampling->gen_history_ptr != 0ULL && sampling->gen_history_len > 0u)
                ? reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(sampling->gen_history_ptr))
                : fallback_gen_hist;
            const uint32_t base_len = (sampling->gen_history_ptr != 0ULL && sampling->gen_history_len > 0u)
                ? sampling->gen_history_len
                : fallback_gen_len;
            const bool has_pen = ((sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) ||
                                  sp.frequency_penalty != 0.0f || sp.presence_penalty != 0.0f);
            be_sampling_desc_v2_t bonus_desc = *sampling;
            const int32_t* bonus_hist = base_hist;
            uint32_t bonus_hist_len = base_len;
            if (has_pen) {
                e->leviathan_bonus_hist_scratch.clear();
                if (base_hist && base_len > 0u) {
                    e->leviathan_bonus_hist_scratch.assign(base_hist, base_hist + base_len);
                }
                e->leviathan_bonus_hist_scratch.push_back(draft_tok);
                bonus_hist = e->leviathan_bonus_hist_scratch.data();
                bonus_hist_len = static_cast<uint32_t>(e->leviathan_bonus_hist_scratch.size());
                bonus_desc.gen_history_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bonus_hist));
                bonus_desc.gen_history_len = bonus_hist_len;
            }

            SparkGpuSampleResult bres{};
            if (spark_enqueue_gpu_sample(
                    e, e->d_logits + static_cast<size_t>(V), V, &bonus_desc,
                    bonus_hist, bonus_hist_len, static_cast<uint64_t>(pos + 1u),
                    &bres, /*sync_out=*/true, /*enable_pdl=*/true) != cudaSuccess) {
                return false;
            }
            out_toks[0]  = draft_tok;
            out_toks[1]  = bres.sampled_token_id;
            out_count    = 2u;
            out_accepted = true;
            return true;
        }

        /* Rejected: restore exact post-row-0 recurrent state and emit exact residual sample! */
        if (!restore_state(e)) return false;
        if (!use_zero_replay) {
            if (cudaMemcpyAsync(e->d_tok_in, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
                return false;
            }
            if (!forward_rows(e, e->d_tok_in, &anchor_tok, 1u, pos, nullptr, false)) return false;
        }
        out_toks[0]  = dec.token_out;
        out_count    = 1u;
        out_accepted = false;
        return !e->roce_fault;
#endif
    }

    /* ========================================================================
     * Wave 28D: Single-Pre-Snapshot GDN Register Replay (`-2.15 ms/verify`),
     *           Universal K=1..16 T>=0 SpecDec Across ALL 6 Lanes & TP=1..4,
     *           Qwen4/Stego DFlash2 Block-Verify, & B=4..16 Continuous Batching
     * ======================================================================== */

    void free_gdn_presnap_replay() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_gdn_presnap_conv); cf(d_gdn_presnap_ssm);
        cf(d_gdn_replay_qkv);   cf(d_gdn_replay_a); cf(d_gdn_replay_b);
        cf(d_ple_conv_rows);
        gdn_presnap_m_cap = 0u;
        gdn_presnap_capture_active = false;
        ple_capture_all_rows       = false;
    }

    bool ensure_gdn_presnap_replay_scratch() {
        const bool need_ple_rows = ple.active && (ple.conv_k > 1u);
        if (gdn_presnap_m_cap >= 16u && d_gdn_presnap_conv != nullptr && d_gdn_presnap_ssm != nullptr &&
            d_gdn_replay_qkv != nullptr && d_gdn_replay_a != nullptr && d_gdn_replay_b != nullptr &&
            (!need_ple_rows || d_ple_conv_rows != nullptr)) {
            return true;
        }
        free_gdn_presnap_replay();
        size_t n_gdn = 0u;
        for (const auto& L : layers) if (!L.is_qsa) ++n_gdn;
        if (need_ple_rows) {
            const size_t ple_rows_b = 16ULL * static_cast<size_t>(ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float);
            if (cudaMalloc(&d_ple_conv_rows, ple_rows_b) != cudaSuccess) {
                free_gdn_presnap_replay();
                return false;
            }
        }
        if (n_gdn == 0u) { gdn_presnap_m_cap = 16u; return true; }
        const size_t cb = n_gdn * static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k > 1u ? (gdn_conv_k - 1u) : 1u) * sizeof(float);
        const size_t sb = n_gdn * static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv * sizeof(float);
        const size_t qb = n_gdn * 16ULL * static_cast<size_t>(gdn_conv_dim) * sizeof(float);
        const size_t ab = n_gdn * 16ULL * static_cast<size_t>(gdn_hv) * sizeof(float);
        if (cudaMalloc(&d_gdn_presnap_conv, cb) != cudaSuccess ||
            cudaMalloc(&d_gdn_presnap_ssm,  sb) != cudaSuccess ||
            cudaMalloc(&d_gdn_replay_qkv,   qb) != cudaSuccess ||
            cudaMalloc(&d_gdn_replay_a,     ab) != cudaSuccess ||
            cudaMalloc(&d_gdn_replay_b,     ab) != cudaSuccess) {
            free_gdn_presnap_replay();
            return false;
        }
        gdn_presnap_m_cap = 16u;
        return true;
    }

    /* Single-Pre-Snapshot GDN Register Replay Commit (`-2.15 ms/verify`, 0-ULP exact vs M=1 AR!):
     * Replays ONLY `0..n_commit-1` across all 30 GDN layers directly in registers from the single
     * pre-verify snapshot captured inline inside `k_q4_gdn_conv_step_small_m`, eliminating full
     * state rollback + target layer replay on partial acceptance (`n_commit < M`)! */
    bool commit_gdn_presnap_replay(be_engine* e, uint32_t n_commit) {
        using namespace bloodengine::spark::qwen4;
        if (!loaded || !e || n_commit > 16u) return false;
        if (!d_gdn_presnap_conv || !d_gdn_presnap_ssm || !d_gdn_replay_qkv || !d_gdn_replay_a || !d_gdn_replay_b) {
            return false;
        }
        const size_t gdn_cb = (gdn_conv_k > 1u)
            ? (static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k - 1u) * sizeof(float)) : 0u;
        const size_t gdn_sb = static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv * sizeof(float);
        size_t gdn_idx = 0u;
        for (auto& L : layers) {
            if (!L.is_qsa) {
                const float* pre_c = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(d_gdn_presnap_conv) + gdn_idx * gdn_cb);
                const float* pre_s = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(d_gdn_presnap_ssm)  + gdn_idx * gdn_sb);
                const float* qkv   = d_gdn_replay_qkv + gdn_idx * 16ULL * static_cast<size_t>(gdn_conv_dim);
                const float* ap    = d_gdn_replay_a   + gdn_idx * 16ULL * static_cast<size_t>(gdn_hv);
                const float* bp    = d_gdn_replay_b   + gdn_idx * 16ULL * static_cast<size_t>(gdn_hv);
                if (launch_q4_gdn_register_replay_commit(
                        qkv, L.d_gdn_conv_w, pre_c, ap, bp, L.d_gdn_a_log, L.d_gdn_dt_bias, pre_s,
                        L.d_gdn_conv_st, L.d_gdn_ssm_st, n_commit,
                        gdn_hk, gdn_hv, gdn_dk, gdn_dv, gdn_conv_k, gdn_tiled_v,
                        e->stream, frontier_pdl_enabled()) != cudaSuccess) {
                    return false;
                }
                e->cur_launches++;
                ++gdn_idx;
            }
        }
        return true;
    }

    /* Universal GPU K=1..16 SpecDec Verifier (T >= 0, top_k, top_p, min_p, penalties, logit_bias,
     * FSM bitmask, ALL 6 lanes, & TP=1..4) with Single-Pre-Snapshot GDN Register Replay! */
    bool generate_spec_sampled_k(
        be_engine* e,
        int32_t anchor_tok,
        const int32_t* draft_toks,
        uint32_t draft_k,
        uint32_t pos,
        const be_sampling_desc_v2_t* sampling,
        bloodengine::spark::specdec_tpos::SpecDecLaneKind lane_kind,
        const float* d_soft_draft_logits, /* nullable -> DETERMINISTIC draft */
        const int32_t* fallback_gen_hist,
        uint32_t fallback_gen_len,
        int32_t* out_toks,
        uint32_t& out_count,
        uint32_t& out_accepted)
    {
        out_count = 0u;
        out_accepted = 0u;
#if !defined(__CUDACC__)
        (void)e; (void)anchor_tok; (void)draft_toks; (void)draft_k; (void)pos; (void)sampling;
        (void)lane_kind; (void)d_soft_draft_logits; (void)fallback_gen_hist; (void)fallback_gen_len; (void)out_toks;
        return false;
#else
        using namespace bloodengine::spark::specdec_tpos;
        if (!loaded || !e || !draft_toks || draft_k == 0u || draft_k > kSpecDecMaxDepth || !out_toks || idx_rewind_blocked(pos)) return false;
        const uint32_t W = draft_k + 1u;
        if (W > 16u || pos + W > max_seq) return false;
        if (!specdec_tpos_ws.ensure(V, kSpecDecMaxDepth) || !e->cert_sampler.ensure()) return false;
        if (!ensure_gdn_presnap_replay_scratch()) return false;

        /* Save lightweight PLE + QSA indexer pool metadata (GDN pre-snapshot is fused inline!) */
        bloodengine::spark::qwen4::PleHistoryState pre_ple_hist{};
        if (ple.active) {
            if (!ple.sync_hist_from_gpu(e->stream)) return false;
            pre_ple_hist = ple.hist;
            if (!ensure_snapshot_memory()) return false;
            if (ple.d_conv_st && d_snap_ple_conv) {
                const size_t ple_cb = static_cast<size_t>(ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float);
                cudaMemcpyAsync(d_snap_ple_conv, ple.d_conv_st, ple_cb, cudaMemcpyDeviceToDevice, e->stream);
            }
        }
        std::vector<uint32_t> pre_idx_pooled(layers.size(), 0u);
        for (size_t li = 0u; li < layers.size(); ++li) {
            if (layers[li].is_qsa) pre_idx_pooled[li] = layers[li].idx_pooled_done;
        }

        int32_t verify_ids[17]{};
        verify_ids[0] = anchor_tok;
        for (uint32_t i = 0u; i < draft_k; ++i) verify_ids[i + 1u] = draft_toks[i];

        if (cudaMemcpyAsync(e->d_tok_in, verify_ids, static_cast<size_t>(W) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
        if (cudaMemcpyAsync(specdec_tpos_ws.d_draft_ids, draft_toks, static_cast<size_t>(draft_k) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;

        /* 1. Single-pass W-row target forward with inline Single-Pre-Snapshot GDN + PLE row capture */
        e->prof_in_verify          = true;
        gdn_presnap_capture_active = true;
        ple_capture_all_rows       = ple.active && (ple.conv_k > 1u);
        skip_mtp_prime             = (lane_kind != SPEC_LANE_MTP);
        const bool fwd_ok = forward_rows(e, e->d_tok_in, verify_ids, W, pos, nullptr, false);
        gdn_presnap_capture_active = false;
        ple_capture_all_rows       = false;
        skip_mtp_prime             = false;
        if (!fwd_ok) {
            e->prof_in_verify = false;
            return false;
        }
        e->prof_mark(be_engine::PB_VERIFY);
        const bool saved_cert = e->cert_head_ready;
        e->cert_head_ready = false;
        e->need_all_logits = true;
        run_lm_head_argmax(e, e->d_norm, W);
        e->cert_head_ready = saved_cert;
        e->need_all_logits = false;
        e->prof_mark(be_engine::PB_NONE);
        e->prof_in_verify = false;
        if (e->roce_fault) return false;

        /* 2. Universal GPU Leviathan Rejection-Sampled Verification across K = 1..15 */
        const SpecDecDraftSourceKind dsrc = (d_soft_draft_logits != nullptr)
            ? SPEC_DRAFT_SOFT_LOGITS : SPEC_DRAFT_DETERMINISTIC;
        SpecDecTposConfig tcfg = specdec_config_from_abi_v2(
            V, draft_k, static_cast<uint32_t>(lane_kind), static_cast<uint32_t>(dsrc),
            e->opts.tp_world_size, e->opts.tp_rank, /*slot_id=*/0u,
            /*req_id=*/0ULL, static_cast<uint64_t>(pos), sampling);

        const int32_t* h_hist = (sampling && sampling->gen_history_ptr != 0ULL && sampling->gen_history_len > 0u)
            ? reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(sampling->gen_history_ptr))
            : fallback_gen_hist;
        const uint32_t h_len = (sampling && sampling->gen_history_ptr != 0ULL && sampling->gen_history_len > 0u)
            ? sampling->gen_history_len
            : fallback_gen_len;
        const uint32_t eff_hist = std::min<uint32_t>(h_len, specdec_tpos_ws.hist_cap);
        if (eff_hist > 0u && h_hist != nullptr) {
            cudaMemcpyAsync(specdec_tpos_ws.d_hist_buf, h_hist, eff_hist * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream);
        }

        uint32_t fsm_words = 0u;
        const uint32_t* d_fsm = nullptr;
        if (sampling && sampling->fsm_bitmask_ptr != 0ULL && sampling->fsm_bitmask_words > 0u) {
            fsm_words = std::min<uint32_t>(sampling->fsm_bitmask_words, (V + 31u) >> 5u);
            if (!e->gpu_sampler.ensure(V, fsm_words, 0u, 0u)) return false;
            cudaMemcpyAsync(e->gpu_sampler.d_fsm_bitmask,
                            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(sampling->fsm_bitmask_ptr)),
                            static_cast<size_t>(fsm_words) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, e->stream);
            d_fsm = e->gpu_sampler.d_fsm_bitmask;
        }
        tcfg.fsm_words = fsm_words;

        uint32_t bias_len = 0u;
        if (sampling && sampling->logit_bias_ptr != 0ULL && sampling->logit_bias_len > 0u) {
            const auto* raw_b = reinterpret_cast<const be_logit_bias_entry_v2_t*>(static_cast<uintptr_t>(sampling->logit_bias_ptr));
            std::vector<SpecDecBiasEntry> sorted_b;
            sorted_b.reserve(std::min<uint32_t>(sampling->logit_bias_len, specdec_tpos_ws.bias_cap));
            for (uint32_t i = 0u; i < sampling->logit_bias_len && sorted_b.size() < specdec_tpos_ws.bias_cap; ++i) {
                if (raw_b[i].token_id >= 0 && static_cast<uint32_t>(raw_b[i].token_id) < V) {
                    sorted_b.push_back(SpecDecBiasEntry{ raw_b[i].token_id, raw_b[i].bias });
                }
            }
            std::sort(sorted_b.begin(), sorted_b.end(), [](const SpecDecBiasEntry& a, const SpecDecBiasEntry& b) {
                return a.token_id < b.token_id;
            });
            bias_len = static_cast<uint32_t>(sorted_b.size());
            if (bias_len > 0u) {
                cudaMemcpyAsync(specdec_tpos_ws.d_bias_buf, sorted_b.data(),
                                bias_len * sizeof(SpecDecBiasEntry), cudaMemcpyHostToDevice, e->stream);
            }
        }

        SpecDecTposResult tres{};
        if (specdec_tpos_ws.enqueue_verify(
                e->cert_sampler, e->d_logits, d_soft_draft_logits,
                specdec_tpos_ws.d_draft_ids, d_fsm,
                eff_hist > 0u ? specdec_tpos_ws.d_hist_buf : nullptr, eff_hist,
                bias_len > 0u ? specdec_tpos_ws.d_bias_buf : nullptr, bias_len,
                tcfg, e->stream, frontier_pdl_enabled()) != cudaSuccess ||
            specdec_tpos_ws.await_result(e->stream, &tres) != cudaSuccess) {
            return false;
        }

        const uint32_t n_acc    = tres.accepted_count;
        const uint32_t n_commit = n_acc + 1u; /* committed rows in verify batch [0..n_acc] */
        if (n_commit < W) {
            /* Partial acceptance or rejection -> Single-Pre-Snapshot GDN Register Replay (0-ULP, ZERO target replay!) */
            if (!commit_gdn_presnap_replay(e, n_commit)) return false;
            if (ple.active) {
                ple.hist = pre_ple_hist;
                for (uint32_t r = 0u; r < n_commit; ++r) {
                    ple.hist.prev2 = ple.hist.prev1;
                    ple.hist.prev1 = ple.mask_hist_tok(verify_ids[r]);
                }
                ple.sync_hist_to_gpu(e->stream);
                if (ple.d_conv_st && d_ple_conv_rows && ple.conv_k > 1u) {
                    const size_t ple_cb = static_cast<size_t>(ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float);
                    cudaMemcpyAsync(ple.d_conv_st,
                                    reinterpret_cast<const uint8_t*>(d_ple_conv_rows) + static_cast<size_t>(n_commit - 1u) * ple_cb,
                                    ple_cb, cudaMemcpyDeviceToDevice, e->stream);
                } else if (ple.d_conv_st && d_snap_ple_conv && ple.conv_k > 1u) {
                    const size_t ple_cb = static_cast<size_t>(ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float);
                    cudaMemcpyAsync(ple.d_conv_st, d_snap_ple_conv, ple_cb, cudaMemcpyDeviceToDevice, e->stream);
                }
            }
            const uint32_t commit_blk = (pos + n_commit) / idx_block_size;
            for (size_t li = 0u; li < layers.size(); ++li) {
                if (layers[li].is_qsa) layers[li].idx_pooled_done = std::max(pre_idx_pooled[li], commit_blk);
            }
            cudaMemcpyAsync(d_last_h4, d_h + static_cast<size_t>(n_commit - 1u) * hc_flat,
                            static_cast<size_t>(hc_flat) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            last_h4_pos = pos + n_commit - 1u;
            has_prev_h4 = true;
        }

        out_accepted = n_acc;
        out_count    = tres.emitted_count;
        for (uint32_t i = 0u; i < tres.emitted_count; ++i) out_toks[i] = tres.emitted_tokens[i];
        return !e->roce_fault;
#endif
    }

    /* Qwen4/Stego DFlash2 Block-Verify SpecDec Step (K = 1..15, T > 0 Leviathan Rejection Sampling!) */
    bool generate_dflash2_spec_step(
        be_engine* e,
        int32_t anchor_tok,
        uint32_t pos,
        const be_sampling_desc_v2_t* sampling,
        const int32_t* fallback_gen_hist,
        uint32_t fallback_gen_len,
        uint32_t max_burst,
        int32_t* out_toks,
        uint32_t& out_count,
        uint32_t& out_drafted,
        uint32_t& out_accepted)
    {
        out_count = 0u;
        out_drafted = 0u;
        out_accepted = 0u;
        if (!loaded || !e || !e->df2.loaded || !out_toks || idx_rewind_blocked(pos)) return false;
        const uint32_t k_lim = std::min<uint32_t>(
            std::min<uint32_t>(max_burst > 1u ? (max_burst - 1u) : 0u, 15u),
            (pos + 2u < max_seq) ? (max_seq - pos - 1u) : 0u);
        if (k_lim == 0u) return false;

        const uint32_t K = e->df2.ctrl.choose_depth(k_lim + 1u, e->opts.draft_k);
        if (K == 0u) return false;

        std::vector<int32_t> draft;
        const auto td0 = std::chrono::steady_clock::now();
        e->prof_mark(be_engine::PB_DRAFT);
        df2_propose(e, anchor_tok, K, draft);
        e->prof_mark(be_engine::PB_NONE);
        const double draft_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - td0).count();
        if (draft.empty()) return false;

        const uint32_t eff_k = std::min<uint32_t>(static_cast<uint32_t>(draft.size()), k_lim);
        out_drafted = eff_k;
        const auto tv0 = std::chrono::steady_clock::now();
        const bool ok = generate_spec_sampled_k(
            e, anchor_tok, draft.data(), eff_k, pos, sampling,
            bloodengine::spark::specdec_tpos::SPEC_LANE_DFLASH2,
            nullptr, fallback_gen_hist, fallback_gen_len,
            out_toks, out_count, out_accepted);
        const double ver_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tv0).count();
        if (!ok) return false;

        df2_commit_taps(e, out_accepted + 1u);
        e->df2.note_tokens(out_toks, out_count);
        e->df2.ctrl.observe_spec(eff_k, out_accepted, draft_ms, ver_ms, false);
        return true;
    }

    /* Qwen4/Stego DFlash2 Greedy Block-Verify SpecDec Step (0-ULP Exact AR Parity, CUDA-Graphed Verify,
     * Single-Pre-Snapshot GDN Register Replay + 2 us Zero-Replay PLE Row Commit!) */
    bool generate_dflash2_spec_step_greedy(
        be_engine* e,
        int32_t anchor_tok,
        uint32_t pos,
        uint32_t remaining_tokens,
        int32_t eos_token_id,
        const std::vector<int32_t>* history,
        int32_t* out_toks,
        uint32_t& out_count,
        uint32_t& out_drafted,
        uint32_t& out_accepted)
    {
        out_count = 0u;
        out_drafted = 0u;
        out_accepted = 0u;
        if (!loaded || !e || !e->df2.loaded || !out_toks || pos >= max_seq) return false;
        if (idx_rewind_blocked(pos)) return false;
        const uint32_t ctx_rem = max_seq - pos;
        const uint32_t budget  = std::min<uint32_t>(remaining_tokens, ctx_rem);
        if (budget == 0u) return false;

        uint32_t K = 0u;
        if (budget >= 2u && pos + 2u <= max_seq && ensure_gdn_presnap_replay_scratch()) {
            const uint32_t df_max_k = std::min<uint32_t>(15u, (e->df2.block_size > 1u) ? (e->df2.block_size - 1u) : 15u);
            K = e->df2.ctrl.choose_depth(std::min<uint32_t>(budget, df_max_k + 1u), e->opts.draft_k);
            if (K >= budget) K = budget - 1u;
            if (K > df_max_k) K = df_max_k;
            if (e->roce && e->opts.tp_world_size > 1u && e->opts.draft_k == 0u) {
                uint32_t ctrl_k[16]{};
                ctrl_k[0] = K;
                if (!check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, ctrl_k), "q4_df2_k_sync")) return false;
                K = std::min<uint32_t>(ctrl_k[0], std::min<uint32_t>(df_max_k, budget - 1u));
            }
        }

        bool used_lookup = false;
        double draft_ms  = 0.0;
        std::vector<int32_t> draft;
        e->graph_record_ms = 0.0;

        if (K > 0u && e->opts.draft_k == 0u && history != nullptr && !history->empty()) {
            const uint32_t lk_cap = std::min<uint32_t>(15u, budget - 1u);
            const uint32_t lk = e->df2.ctrl.try_prompt_lookup(*history, lk_cap, draft);
            if (lk >= 4u) {
                K = lk;
                used_lookup = true;
            }
        }
        if (K > 0u && !used_lookup) {
            const auto td0 = std::chrono::steady_clock::now();
            e->prof_mark(be_engine::PB_DRAFT);
            df2_propose(e, anchor_tok, K, draft);
            e->prof_mark(be_engine::PB_NONE);
            if (e->roce_fault) return false;
            draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            draft_ms -= e->graph_record_ms;
            K = std::min<uint32_t>(static_cast<uint32_t>(draft.size()), budget - 1u);
        }

        if (K == 0u) {
            /* AR probe / budget==1 step: still capture & commit 1 DFlash2 tap! */
            const auto ta0 = std::chrono::steady_clock::now();
            if (cudaMemcpyAsync(e->d_tok_in, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
                return false;
            }
            skip_mtp_prime = true;
            const bool ok_ar = forward_rows(e, e->d_tok_in, &anchor_tok, 1u, pos, nullptr, true);
            skip_mtp_prime = false;
            if (!ok_ar) return false;
            df2_commit_taps(e, 1u);
            if (e->roce_fault) return false;
            int32_t next_tok = 0;
            if (cudaMemcpyAsync(&next_tok, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
                !q4_await_d2h(e)) {
                return false;
            }
            e->prof_flush_synced();
            if (!check_roce_synced(e, "q4_df2_ar_sync")) return false;
            const double ar_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
            e->df2.ctrl.observe_ar(ar_ms);
            e->df2.note_token(next_tok);
            out_toks[0] = next_tok;
            out_count   = 1u;
            return true;
        }

        const uint32_t W = K + 1u;
        bloodengine::spark::qwen4::PleHistoryState pre_ple_hist{};
        if (ple.active) {
            if (!ple.sync_hist_from_gpu(e->stream)) return false;
            pre_ple_hist = ple.hist;
        }
        std::vector<uint32_t> pre_idx_pooled(layers.size(), 0u);
        for (size_t li = 0u; li < layers.size(); ++li) {
            if (layers[li].is_qsa) pre_idx_pooled[li] = layers[li].idx_pooled_done;
        }

        int32_t verify_ids[17]{};
        verify_ids[0] = anchor_tok;
        for (uint32_t j = 0u; j < K; ++j) verify_ids[j + 1u] = draft[j];
        if (cudaMemcpyAsync(e->d_tok_in, verify_ids, static_cast<size_t>(W) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
            return false;
        }

        const double draft_rec_ms = e->graph_record_ms;
        const auto tv0 = std::chrono::steady_clock::now();
        e->prof_in_verify          = true;
        gdn_presnap_capture_active = true;
        ple_capture_all_rows       = ple.active && (ple.conv_k > 1u);
        skip_mtp_prime             = true;
        const bool fwd_ok = forward_rows(e, e->d_tok_in, verify_ids, W, pos, nullptr, false);
        gdn_presnap_capture_active = false;
        ple_capture_all_rows       = false;
        skip_mtp_prime             = false;
        if (!fwd_ok) {
            e->prof_in_verify = false;
            return false;
        }
        e->prof_mark(be_engine::PB_VERIFY);
        run_lm_head_argmax(e, e->d_norm, W);
        e->prof_mark(be_engine::PB_NONE);
        e->prof_in_verify = false;

        int32_t preds[17]{};
        if (cudaMemcpyAsync(preds, e->d_argmax, static_cast<size_t>(W) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
            !q4_await_d2h(e)) {
            return false;
        }
        e->prof_flush_synced();
        if (!check_roce_synced(e, "q4_df2_verify_sync")) return false;
        const double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count()
                            - (e->graph_record_ms - draft_rec_ms);

        uint32_t n_acc  = 0u;
        uint32_t n_emit = 0u;
        bool     hit_eos = false;
        for (uint32_t j = 0u; j <= K; ++j) {
            const int32_t p = preds[j];
            out_toks[n_emit++] = p;
            e->df2.note_token(p);
            if (j < K && p == draft[j]) {
                ++n_acc;
                if (e->is_eos(p, eos_token_id)) { hit_eos = true; break; }
                if (n_emit >= budget) break;
            } else {
                if (e->is_eos(p, eos_token_id)) hit_eos = true;
                break;
            }
        }
        const uint32_t n_commit = n_emit;
        if (n_commit < W) {
            if (!commit_gdn_presnap_replay(e, n_commit)) return false;
            if (ple.active) {
                ple.hist = pre_ple_hist;
                for (uint32_t r = 0u; r < n_commit; ++r) {
                    ple.hist.prev2 = ple.hist.prev1;
                    ple.hist.prev1 = ple.mask_hist_tok(verify_ids[r]);
                }
                ple.sync_hist_to_gpu(e->stream);
                if (ple.d_conv_st && d_ple_conv_rows && ple.conv_k > 1u) {
                    const size_t ple_cb = static_cast<size_t>(ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float);
                    cudaMemcpyAsync(ple.d_conv_st,
                                    reinterpret_cast<const uint8_t*>(d_ple_conv_rows) + static_cast<size_t>(n_commit - 1u) * ple_cb,
                                    ple_cb, cudaMemcpyDeviceToDevice, e->stream);
                }
            }
            const uint32_t commit_blk = (pos + n_commit) / idx_block_size;
            for (size_t li = 0u; li < layers.size(); ++li) {
                if (layers[li].is_qsa) layers[li].idx_pooled_done = std::max(pre_idx_pooled[li], commit_blk);
            }
            cudaMemcpyAsync(d_last_h4, d_h + static_cast<size_t>(n_commit - 1u) * hc_flat,
                            static_cast<size_t>(hc_flat) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            last_h4_pos = pos + n_commit - 1u;
            has_prev_h4 = true;
        }
        if (!hit_eos && pos + n_commit < max_seq) {
            df2_commit_taps(e, n_commit);
            if (e->roce_fault) return false;
        }
        e->df2.ctrl.observe_spec(K, n_acc, draft_ms, ver_ms, used_lookup);
        out_count    = n_emit;
        out_drafted  = K;
        out_accepted = n_acc;
        return !e->roce_fault;
    }

    /* ========================================================================
     * Wave 28D: B=4..16 Continuous Batching (Per-Slot GDN + Ragged QSA KV + WIDE_CSR)
     * ======================================================================== */

    bool ensure_batch_slots(be_engine* e, uint32_t num_slots) {
        if (!loaded || !e || num_slots == 0u || num_slots > kMaxSlots) return false;
        if (batch_state.initialized && batch_state.allocated_slots >= num_slots &&
            batch_state.max_seq_slot == max_seq) {
            return true;
        }
        batch_state.free_gpu();
        size_t n_gdn = 0u, n_qsa = 0u;
        for (const auto& L : layers) {
            if (L.is_qsa) ++n_qsa;
            else          ++n_gdn;
        }
        if (cudaMalloc(&batch_state.d_slot_h4, static_cast<size_t>(num_slots) * hc_flat * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&batch_state.d_csr_offsets, 513u * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&batch_state.d_csr_pairs,   256u * sizeof(int32_t)) != cudaSuccess) {
            batch_state.free_gpu();
            return false;
        }
        const size_t gdn_cb = static_cast<size_t>(num_slots) * gdn_conv_dim * (gdn_conv_k > 1u ? (gdn_conv_k - 1u) : 1u) * sizeof(float);
        const size_t gdn_sb = static_cast<size_t>(num_slots) * gdn_hv * gdn_dk * gdn_dv * sizeof(float);
        batch_state.d_gdn_conv_pool.assign(n_gdn, nullptr);
        batch_state.d_gdn_ssm_pool.assign(n_gdn, nullptr);
        for (size_t gi = 0u; gi < n_gdn; ++gi) {
            if (cudaMalloc(&batch_state.d_gdn_conv_pool[gi], gdn_cb) != cudaSuccess ||
                cudaMalloc(&batch_state.d_gdn_ssm_pool[gi],  gdn_sb) != cudaSuccess) {
                batch_state.free_gpu();
                return false;
            }
            cudaMemsetAsync(batch_state.d_gdn_conv_pool[gi], 0, gdn_cb, e->stream);
            cudaMemsetAsync(batch_state.d_gdn_ssm_pool[gi],  0, gdn_sb, e->stream);
        }
        const bool is_bf16_kv = (e->opts.kv_mode == BE_KV_BF16);
        const size_t kv_bytes = static_cast<size_t>(num_slots) * max_seq * Hkv_loc * Hd * (is_bf16_kv ? sizeof(__nv_bfloat16) : 1u);
        const size_t sc_bytes = static_cast<size_t>(num_slots) * max_seq * Hkv_loc * (Hd >> 5u) * sizeof(float);
        batch_state.d_qsa_k_pool.assign(n_qsa, nullptr);
        batch_state.d_qsa_v_pool.assign(n_qsa, nullptr);
        batch_state.d_qsa_ks_pool.assign(n_qsa, nullptr);
        batch_state.d_qsa_vs_pool.assign(n_qsa, nullptr);
        for (size_t qi = 0u; qi < n_qsa; ++qi) {
            if (cudaMalloc(&batch_state.d_qsa_k_pool[qi], kv_bytes) != cudaSuccess ||
                cudaMalloc(&batch_state.d_qsa_v_pool[qi], kv_bytes) != cudaSuccess) {
                batch_state.free_gpu();
                return false;
            }
            if (!is_bf16_kv) {
                if (cudaMalloc(&batch_state.d_qsa_ks_pool[qi], sc_bytes) != cudaSuccess ||
                    cudaMalloc(&batch_state.d_qsa_vs_pool[qi], sc_bytes) != cudaSuccess) {
                    batch_state.free_gpu();
                    return false;
                }
            }
        }
        batch_state.initialized     = true;
        batch_state.allocated_slots = num_slots;
        batch_state.max_seq_slot    = max_seq;
        memset(batch_state.slot_pos, 0, sizeof(batch_state.slot_pos));
        return true;
    }

    void reset_batch_slot(be_engine* e, uint32_t slot) {
        if (!batch_state.initialized || !e || slot >= batch_state.allocated_slots) return;
        const size_t gdn_cb = static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k > 1u ? (gdn_conv_k - 1u) : 1u) * sizeof(float);
        const size_t gdn_sb = static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv * sizeof(float);
        for (size_t gi = 0u; gi < batch_state.d_gdn_conv_pool.size(); ++gi) {
            cudaMemsetAsync(reinterpret_cast<uint8_t*>(batch_state.d_gdn_conv_pool[gi]) + slot * gdn_cb, 0, gdn_cb, e->stream);
            cudaMemsetAsync(reinterpret_cast<uint8_t*>(batch_state.d_gdn_ssm_pool[gi])  + slot * gdn_sb, 0, gdn_sb, e->stream);
        }
        batch_state.slot_pos[slot] = 0u;
    }

    /* Concurrent B = 1..16 continuous-batching decode step across independent slots! */
    bool forward_batched_decode_slots(
        be_engine* e,
        const uint32_t* slot_ids,
        const int32_t* h_tok_ids,
        uint32_t B,
        int32_t* out_argmax)
    {
        using namespace bloodengine::spark::qwen4;
        if (!loaded || !e || !slot_ids || !h_tok_ids || B == 0u || B > kMaxSlots) return false;
        if (!batch_state.initialized || !ensure_scratch(B)) return false;
        for (uint32_t b = 0u; b < B; ++b) {
            if (slot_ids[b] >= batch_state.allocated_slots || batch_state.slot_pos[slot_ids[b]] >= max_seq) return false;
        }
        if (cudaMemcpyAsync(e->d_tok_in, h_tok_ids, static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
        if (!embed_rows(e, e->d_tok_in, h_tok_ids, B, d_x_blk)) return false;
        launch_q4_tile_embed_4stream(d_x_blk, d_h, B, H, hc_count, e->stream);
        e->cur_launches++;

        float* d_h_cur     = d_h;
        float* d_h_alt_ptr = d_h_alt;
        float* d_inj_cur   = d_inj_pre;
        float* d_inj_alt_p = d_inj_alt;
        bool   pending_inj = false;
        size_t gdn_idx     = 0u;
        size_t qsa_idx     = 0u;
        const bool is_bf16_kv = (e->opts.kv_mode == BE_KV_BF16);

        for (uint32_t li = 0u; li < L_num; ++li) {
            Layer& L = layers[li];
            run_hc_collapse_ex(e, L.hc_attn, d_h_cur, d_h_alt_ptr, d_o_buf, d_inj_cur, pending_inj,
                               d_x_blk, d_inj_alt_p, B);
            std::swap(d_inj_cur, d_inj_alt_p);

            if (!L.is_qsa) {
                if (L.gdn_qkv_split) {
                    run_gdn_sharded_qkvz(e, L, d_x_blk, B);
                } else {
                    run_linear_safe(e, L.gdn_qkv, d_x_blk, d_bank0, B, true);
                    run_linear_safe(e, L.gdn_z,   d_x_blk, d_bank2, B, true);
                }
                if (L.gdn_ba_fused) {
                    run_linear_safe(e, L.gdn_ba, d_x_blk, d_gdn_ba_tmp, B, true);
                    launch_q4_split_gguf_ba(d_gdn_ba_tmp, d_gdn_b, d_gdn_a, B, gdn_hv, e->stream);
                    e->cur_launches++;
                } else {
                    run_linear_safe(e, L.gdn_a, d_x_blk, d_gdn_a, B, true);
                    run_linear_safe(e, L.gdn_b, d_x_blk, d_gdn_b, B, true);
                }
                Qwen4BatchedGdnDesc gd{};
                gd.qkv_raw      = d_bank0;
                gd.conv_w       = L.d_gdn_conv_w;
                gd.conv_st_pool = batch_state.d_gdn_conv_pool[gdn_idx];
                gd.a_proj       = d_gdn_a;
                gd.b_proj       = d_gdn_b;
                gd.z_gate       = d_bank2;
                gd.A_log        = L.d_gdn_a_log;
                gd.dt_bias      = L.d_gdn_dt_bias;
                gd.norm_w       = L.d_gdn_norm_w;
                gd.ssm_st_pool  = batch_state.d_gdn_ssm_pool[gdn_idx];
                gd.out          = d_bank3;
                gd.B            = B;
                gd.H_k          = gdn_hk;
                gd.H_v          = gdn_hv;
                gd.conv_k       = gdn_conv_k;
                gd.norm_eps     = eps;
                gd.z_sigmoid    = 1u;
                gd.tiled_v      = gdn_tiled_v;
                for (uint32_t b = 0u; b < B; ++b) gd.slot_ids[b] = slot_ids[b];
                if (launch_q4_gdn_batched_slots_pdl(gd, e->stream, frontier_pdl_enabled()) != cudaSuccess) return false;
                e->cur_launches++;
                ++gdn_idx;
                qwen4_rt_detail::q4_invalidate_fp8_x(e);
                if (!run_gdn_out_proj(e, L, B, "q4_batch_gdn_o")) return false;
            } else {
                float* q_dst = L.fused_q_gate ? d_bank0 : d_bank1;
                run_linear_safe(e, L.q_proj, d_x_blk, q_dst,   B, true);
                run_linear_safe(e, L.k_proj, d_x_blk, d_k_buf, B, true);
                run_linear_safe(e, L.v_proj, d_x_blk, d_v_buf, B, true);
                if (L.fused_q_gate) {
                    launch_q4_split_q_gate(d_bank0, d_bank1, d_bank2, B, Hq_loc, Hd, e->stream);
                    e->cur_launches++;
                }
                if (L.d_q_norm) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(Hq_loc, B), dim3(32u), 0u, frontier_pdl_enabled(),
                        k_eng_head_rmsnorm, d_bank1, L.d_q_norm, B, Hq_loc, Hd, eps, trunk_plus1 ? 1u : 0u);
                    e->cur_launches++;
                }
                if (L.d_k_norm) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(Hkv_loc, B), dim3(32u), 0u, frontier_pdl_enabled(),
                        k_eng_head_rmsnorm, d_k_buf, L.d_k_norm, B, Hkv_loc, Hd, eps, trunk_plus1 ? 1u : 0u);
                    e->cur_launches++;
                }
                Qwen4BatchedQsaDesc qd{};
                qd.q_buf      = d_bank1;
                qd.k_buf      = d_k_buf;
                qd.v_buf      = d_v_buf;
                qd.gate       = L.fused_q_gate ? d_bank2 : nullptr;
                qd.k_fp8      = is_bf16_kv ? nullptr : reinterpret_cast<uint8_t*>(batch_state.d_qsa_k_pool[qsa_idx]);
                qd.k_sc       = is_bf16_kv ? nullptr : batch_state.d_qsa_ks_pool[qsa_idx];
                qd.v_fp8      = is_bf16_kv ? nullptr : reinterpret_cast<uint8_t*>(batch_state.d_qsa_v_pool[qsa_idx]);
                qd.v_sc       = is_bf16_kv ? nullptr : batch_state.d_qsa_vs_pool[qsa_idx];
                qd.k_bf16     = is_bf16_kv ? reinterpret_cast<__nv_bfloat16*>(batch_state.d_qsa_k_pool[qsa_idx]) : nullptr;
                qd.v_bf16     = is_bf16_kv ? reinterpret_cast<__nv_bfloat16*>(batch_state.d_qsa_v_pool[qsa_idx]) : nullptr;
                qd.out        = d_bank3;
                qd.B          = B;
                qd.Hq         = Hq_loc;
                qd.Hkv        = Hkv_loc;
                qd.Hd         = Hd;
                qd.rotary_dim = rotary_dim;
                qd.max_seq    = max_seq;
                qd.log_theta    = std::log(rope_theta);
                qd.attn_scale   = attn_scale;
                qd.q_head_start = qsa_kv_replicated ? q_head_start : 0u;
                qd.global_gqa   = qsa_kv_replicated ? global_gqa   : 0u;
                for (uint32_t b = 0u; b < B; ++b) {
                    qd.slot_ids[b] = slot_ids[b];
                    qd.slot_pos[b] = batch_state.slot_pos[slot_ids[b]];
                }
                if (launch_q4_qsa_batched_ragged_pdl(qd, e->stream, frontier_pdl_enabled()) != cudaSuccess) return false;
                e->cur_launches += 2u;
                ++qsa_idx;
                qwen4_rt_detail::q4_invalidate_fp8_x(e);
                run_linear_safe(e, L.o_proj, d_bank3, d_o_buf, B, true);
                if (L.o_needs_allreduce && !frontier_allreduce_f32(e, d_o_buf, static_cast<size_t>(B) * H, "q4_batch_qsa_o")) {
                    return false;
                }
            }

            pending_inj = true;
            run_hc_collapse_ex(e, L.hc_mlp, d_h_cur, d_h_alt_ptr, d_o_buf, d_inj_cur, pending_inj,
                               d_x_blk, d_inj_alt_p, B);
            std::swap(d_inj_cur, d_inj_alt_p);

            /* Routed MoE with WIDE_CSR grouping across all B slots */
            if (L.strata_offloaded && strata_enabled) {
                if (!run_strata_moe_layer(e, L, B)) return false;
            } else if (L.use_moe3d) {
                float* saved_xhad = e->d_xhad;
                if (d_q4_xhad != nullptr) e->d_xhad = d_q4_xhad;
                run_moe3d_forward(
                    e, L.moe_router, nullptr, L.moe_gate3d, L.moe_up3d, L.moe_down3d,
                    d_x_blk, d_x_blk, d_o_buf,
                    moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                    B, E, top_k, bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK, 0u, 0u, 1.0f,
                    bloodengine::spark::moe3d::ACT_SWIGLU, 0.0f, ep_start, ep_end);
                q4_launch_pdl(e->stream, dim3(1u), dim3(256u), 0u, frontier_pdl_enabled(),
                              k_q4_wide_csr_route_batch_pdl,
                              moe_sc.d_top_ids, batch_state.d_csr_offsets, batch_state.d_csr_pairs, B, top_k, E);
                e->cur_launches++;
                e->d_xhad = saved_xhad;
            } else if (L.use_gguf_moe) {
                const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(B, e->alloc_m_rows)) * E;
                const size_t need_mk = static_cast<size_t>(B) * top_k;
                if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, need_mk)) return false;
                run_linear_safe(e, L.moe_router, d_x_blk, e->d_moe_grp_logits, B, true);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(B), dim3(256u), 0u, frontier_pdl_enabled(),
                    bloodengine::spark::moe3d::k_moe3d_route_batch,
                    e->d_moe_grp_logits, static_cast<const float*>(nullptr), e->d_moe_grp_ids, e->d_moe_grp_wts,
                    B, E, top_k, static_cast<uint32_t>(bloodengine::spark::moe3d::ROUTE_SOFTMAX_TOPK), 0u, 0u, 1.0f);
                q4_launch_pdl(e->stream, dim3(1u), dim3(256u), 0u, frontier_pdl_enabled(),
                              k_q4_wide_csr_route_batch_pdl,
                              e->d_moe_grp_ids, batch_state.d_csr_offsets, batch_state.d_csr_pairs, B, top_k, E);
                uint32_t gml = 0u;
                const ReadyExperts rx = ready_experts(e, L, B);
                if (bloodengine::spark::gguf_moe::launch_gguf_moe_forward(
                    rx.gate, rx.up, rx.down,
                    d_x_blk, e->d_moe_grp_ids, e->d_moe_grp_wts,
                    e->d_xq8, e->d_xsc, e->d_xsum, d_o_buf, gguf_moe_sc,
                    B, top_k, ep_start, ep_end,
                    e->exact_prefill_parity, frontier_pdl_enabled(), e->stream, &gml) != cudaSuccess) return false;
                e->cur_launches += gml + 2u;
                if (!rx.counted) count_experts(e, L, B);
            }
            if (L.has_shared_expert && (L.shared_is_sharded || e->opts.tp_rank == 0u)) {
                run_linear_safe(e, L.shared_gate, d_x_blk, d_bank0, B, false);
                run_linear_safe(e, L.shared_up,   d_x_blk, d_bank1, B, false);
                if (L.has_shared_expert_gate) run_linear_safe(e, L.shared_expert_gate, d_x_blk, d_sg_logit, B, false);
                const size_t smid = static_cast<size_t>(B) * L.shared_gate.N;
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(static_cast<unsigned>((smid + 255ULL) / 256ULL)), dim3(256u), 0u, frontier_pdl_enabled(),
                    k_eng_mlp_act_f32, d_bank0, d_bank1, d_bank2, smid, 0u, 0.0f);
                run_linear_safe(e, L.shared_down, d_bank2, d_sh_out, B, false);
                e->cur_launches++;
            }
            if (!run_moe_combine_rs4_roce(e, L, B)) return false;
            pending_inj = true;
        }

        if (pending_inj) {
            launch_q4_mhc_inject_add(d_h_cur, d_inj_cur, d_o_buf, B, H, hc_count, e->stream);
            e->cur_launches++;
            pending_inj = false;
        }
        run_hc_collapse_ex(e, hc_final, d_h_cur, d_h_alt_ptr, nullptr, nullptr, pending_inj, e->d_norm, nullptr, B);
        if (d_final_norm != nullptr) {
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(B), dim3(256u), 0u, frontier_pdl_enabled(),
                k_eng_rmsnorm_rows, e->d_norm, d_final_norm, e->d_norm, B, H, eps, trunk_plus1 ? 1u : 0u);
            e->cur_launches++;
        }
        run_lm_head_argmax(e, e->d_norm, B);
        for (uint32_t b = 0u; b < B; ++b) batch_state.slot_pos[slot_ids[b]] += 1u;
        if (out_argmax != nullptr) {
            if (cudaMemcpyAsync(out_argmax, e->d_argmax, static_cast<size_t>(B) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
                !q4_await_d2h(e)) {
                return false;
            }
        }
        return !e->roce_fault;
    }

    void free_gpu() {
        destroy_q4_graphs();
        mtp_proxy2.destroy();
        planar_head.destroy();
        specdec_tpos_ws.destroy();
        free_gdn_presnap_replay();
        batch_state.free_gpu();
        expert_cache.close();
        strata_pool.close();
        strata_enabled = false;
        if (d_strata_slot_map) { cudaFree(d_strata_slot_map); d_strata_slot_map = nullptr; }
        if (d_strata_exp_y)    { cudaFree(d_strata_exp_y);    d_strata_exp_y    = nullptr; }
        strata_exp_y_cap = 0u;
        if (d_rs4_fp8_wire)    { cudaFree(d_rs4_fp8_wire);    d_rs4_fp8_wire    = nullptr; }
        if (d_rs4_ue8m0_sc)    { cudaFree(d_rs4_ue8m0_sc);    d_rs4_ue8m0_sc    = nullptr; }
        rs4_wire_cap = 0u;
#if defined(__CUDACC__)
        if (d2h_ev)            { cudaEventDestroy(d2h_ev);    d2h_ev            = nullptr; }
#endif
        free_tree_gdn_scratch();
        if (d_router_logits) { cudaFree(d_router_logits); d_router_logits = nullptr; }
        if (d_router_done)   { cudaFree(d_router_done);   d_router_done   = nullptr; }
        prompt_ring.reset();
        spec_prewarm_done = false;
        for (auto& L : layers) L.free_gpu();
        layers.clear();
        hc_final.free_gpu();
        if (d_final_norm) { cudaFree(d_final_norm); d_final_norm = nullptr; }
        ple.free_gpu();
        mtp.free_gpu();
        exl3_emb.clear();
        if (d_last_h4)    { cudaFree(d_last_h4);    d_last_h4    = nullptr; }
        if (d_h)          { cudaFree(d_h);          d_h          = nullptr; }
        if (d_h_alt)      { cudaFree(d_h_alt);      d_h_alt      = nullptr; }
        if (d_q4_xhad)    { cudaFree(d_q4_xhad);    d_q4_xhad    = nullptr; }
        if (d_exl3_xh4)   { cudaFree(d_exl3_xh4);   d_exl3_xh4   = nullptr; }
        if (d_bank0)      { cudaFree(d_bank0);      d_bank0      = nullptr; }
        if (d_bank1)      { cudaFree(d_bank1);      d_bank1      = nullptr; }
        if (d_bank2)      { cudaFree(d_bank2);      d_bank2      = nullptr; }
        if (d_bank3)      { cudaFree(d_bank3);      d_bank3      = nullptr; }
        if (d_x_blk)      { cudaFree(d_x_blk);      d_x_blk      = nullptr; }
        if (d_o_buf)      { cudaFree(d_o_buf);      d_o_buf      = nullptr; }
        if (d_sh_out)     { cudaFree(d_sh_out);     d_sh_out     = nullptr; }
        if (d_hc_a)       { cudaFree(d_hc_a);       d_hc_a       = nullptr; }
        if (d_inj_pre)    { cudaFree(d_inj_pre);    d_inj_pre    = nullptr; }
        if (d_inj_alt)    { cudaFree(d_inj_alt);    d_inj_alt    = nullptr; }
        if (d_sg_logit)   { cudaFree(d_sg_logit);   d_sg_logit   = nullptr; }
        if (d_k_buf)      { cudaFree(d_k_buf);      d_k_buf      = nullptr; }
        if (d_v_buf)      { cudaFree(d_v_buf);      d_v_buf      = nullptr; }
        if (d_idx_qk_buf) { cudaFree(d_idx_qk_buf); d_idx_qk_buf = nullptr; }
        if (d_idx_k_tmp)  { cudaFree(d_idx_k_tmp);  d_idx_k_tmp  = nullptr; }
        if (d_idx_q)      { cudaFree(d_idx_q);      d_idx_q      = nullptr; }
        if (d_top_blocks) { cudaFree(d_top_blocks); d_top_blocks = nullptr; }
        if (d_idx_scores) { cudaFree(d_idx_scores); d_idx_scores = nullptr; }
        if (d_qsa_pm)     { cudaFree(d_qsa_pm);     d_qsa_pm     = nullptr; }
        if (d_qsa_pl)     { cudaFree(d_qsa_pl);     d_qsa_pl     = nullptr; }
        if (d_qsa_po)     { cudaFree(d_qsa_po);     d_qsa_po     = nullptr; }
        if (d_gdn_ba_tmp) { cudaFree(d_gdn_ba_tmp); d_gdn_ba_tmp = nullptr; }
        if (d_gdn_a)      { cudaFree(d_gdn_a);      d_gdn_a      = nullptr; }
        if (d_gdn_b)      { cudaFree(d_gdn_b);      d_gdn_b      = nullptr; }
        if (d_gdn_tc_recs) { cudaFree(d_gdn_tc_recs); d_gdn_tc_recs = nullptr; }
        gdn_tc_chunks_cap = 0u;
        if (d_ple_emb)    { cudaFree(d_ple_emb);    d_ple_emb    = nullptr; }
        if (d_ple_sidx)   { cudaFree(d_ple_sidx);   d_ple_sidx   = nullptr; }
        if (d_ple_lrow)   { cudaFree(d_ple_lrow);   d_ple_lrow   = nullptr; }
        if (d_mtp_ids)    { cudaFree(d_mtp_ids);    d_mtp_ids    = nullptr; }
        if (d_mtp_emb)    { cudaFree(d_mtp_emb);    d_mtp_emb    = nullptr; }
        if (d_mtp_en)     { cudaFree(d_mtp_en);     d_mtp_en     = nullptr; }
        if (d_mtp_hn)     { cudaFree(d_mtp_hn);     d_mtp_hn     = nullptr; }
        if (d_mtp_ep)     { cudaFree(d_mtp_ep);     d_mtp_ep     = nullptr; }
        if (d_mtp_h)      { cudaFree(d_mtp_h);      d_mtp_h      = nullptr; }
        if (d_snap_ple_conv) { cudaFree(d_snap_ple_conv); d_snap_ple_conv = nullptr; }
        if (d_snap_gdn_conv) { cudaFree(d_snap_gdn_conv); d_snap_gdn_conv = nullptr; }
        if (d_snap_gdn_ssm)  { cudaFree(d_snap_gdn_ssm);  d_snap_gdn_ssm  = nullptr; }
        if (d_snap_last_h4)  { cudaFree(d_snap_last_h4);  d_snap_last_h4  = nullptr; }
        frontier_free_moe3d_scratch(moe_sc);
        moe_cap_rg = moe_cap_ru = moe_cap_act = moe_cap_ar = moe_cap_ut = moe_cap_ids = 0u;
        gguf_moe_sc.free_gpu();
        exl3_pf_sc.free_gpu();
        if (d_exl3_grp_x) { cudaFree(d_exl3_grp_x); d_exl3_grp_x = nullptr; }
        if (d_exl3_grp_y) { cudaFree(d_exl3_grp_y); d_exl3_grp_y = nullptr; }
        if (d_exl3_grp_g) { cudaFree(d_exl3_grp_g); d_exl3_grp_g = nullptr; }
        if (d_exl3_grp_u) { cudaFree(d_exl3_grp_u); d_exl3_grp_u = nullptr; }
        exl3_grp_x_cap = exl3_grp_i_cap = 0u;
        scratch_m_cap = 0u;
        mtp_m_cap = 0u;
        has_prev_h4 = false;
        snap_valid = false;
        snap_idx_pooled.clear();
        snap_mtp_idx_pooled.clear();
        loaded = false;
    }
};

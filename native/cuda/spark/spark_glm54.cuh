/*
 * spark_glm54.cuh — Clean-Room Zero-Spill Blackwell GB10 (sm_121a) CUDA Kernel Suite
 *                   for GLM-5.4 (`glm_loop`: L=78 physical -> 106 effective passes,
 *                   H=6144, E=256 top-8 NVFP4/FP8/BF16, LoopSparse + Dual-Bank SWA-128 +
 *                   DSA IndexShare Top-2048 + Native 5-Layer GLM-5.4-DFlash2 Drafter).
 *
 * Architectural Constants (100% verified against GLM-5.4-NVFP4 & GLM-5.4-DFlash2 config.json):
 *   - Backbone: 78 physical layers -> 106 effective passes:
 *       * Prelude  : L=0..25  (26L; L0..2 dense inter=12288, L3..25 MoE 256E top-8 inter=2048)
 *       * LoopCore : L=26..53 (28L x 2 cycles, weight-tied, loop_region_gate_1_{0,1} damp gate
 *                    with rms_eps=FLT_EPSILON; Cycle 0 writes KV bank L & saves 7 IndexShare top-k
 *                    slots; Cycle 1 runs Dual-Bank Attention [Cycle-0 KV bank L + Cycle-1 SWA-128])
 *       * Coda     : L=54..77 (24L, KV bank L)
 *   - MLA + DSA IndexShare:
 *       * 64 heads (TP=1/2/3/4 head-sharded: 64 / 32 / {22,22,20} / 16)
 *       * q_lora=2048, kv_lora=512, qk_nope=192, qk_rope=64, qk_head=256, v_head=256, kv_comp=576
 *       * attn_scale = 1 / sqrt(256) = 0.0625f, rope_theta = 8000000.0f, rope_interleave = true
 *       * 21 full indexers: L < 3 || (L % 4) == 2 -> {0,1,2, 6,10,14,18,22, 26,30,34,38,42,46,50,
 *         54,58,62,66,70,74}; 32H x 128D, k_norm LayerNorm(eps=1e-6), interleaved RoPE [0..63]
 *         de-interleaved to (p, 32+p) before 128-pt orthonormal FWHT, ReLU-dot * (w/sqrt(32)),
 *         deterministic ascending Radix Top-2048.
 *   - Native GLM-5.4-DFlash2 Drafter:
 *       * 5 taps at effective layers [82, 88, 94, 100, 106] (post-Cycle-1 blend, L59, L65, L71, L77)
 *       * 5 Qwen3 layers: H=6144, I=12288, 96Q/12KV, head_dim=64, rotate-half RoPE theta=8e6,
 *         rms_eps=1e-5, grouped dynamic conv (taps=2, group=16), non-causal SWA-2048,
 *         block_size=8 (mask_token_id=154856), 256-rank Markov candidate selector (top_k=16).
 *
 * Blackwell sm_121a X-Ray Guarantees:
 *   - 0 warnings under `-gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Werror=all-warnings`
 *     (NO `--use_fast_math`!)
 *   - 0 bytes stack frame, 0 bytes spill stores/loads, 0 STL/LDL, 0 LDGSTS (`odd_ur=0`)
 *   - Non-volatile 128-bit streaming global loads (`load_u4_l1_noalloc`)
 *   - Strictly valid PDL (`BE_PDL_ENTRY()` before first global load, single `BE_PDL_TAIL()` after
 *     final global stores) passing strict single-exit PDL SASS ordering audits
 *   - Strict Law-7 0-ULP batch invariance (`M=1 == M=2..16`) across all decode/verify kernels
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "../common/be_quant_math.cuh"

namespace bloodengine::spark::glm54 {

using namespace bloodengine::cuda_math;

/* ============================================================================
 * 0. Exact GLM-5.4 & GLM-5.4-DFlash2 Architectural Constants & Helpers
 * ============================================================================ */

inline constexpr uint32_t kVocab              = 154880u;
inline constexpr uint32_t kHidden             = 6144u;
inline constexpr uint32_t kDenseInter         = 12288u;
inline constexpr uint32_t kMoeInter           = 2048u;
inline constexpr uint32_t kFirstKDense        = 3u;

/* Looped Transformer Schedule (78 physical -> 106 effective passes) */
inline constexpr uint32_t kNumPhysicalLayers  = 78u;
inline constexpr uint32_t kLoopPreludeLayers  = 26u;  /* L=0..25  (eff 0..25)   */
inline constexpr uint32_t kLoopCoreLayers     = 28u;  /* L=26..53 (eff 26..81)  */
inline constexpr uint32_t kLoopCycles         = 2u;
inline constexpr uint32_t kLoopCodaLayers     = 24u;  /* L=54..77 (eff 82..105) */
inline constexpr uint32_t kEffectiveNumLayers = kLoopPreludeLayers + kLoopCycles * kLoopCoreLayers + kLoopCodaLayers; /* 106 */
inline constexpr uint32_t kLoopSwaWindow      = 128u;
inline constexpr uint32_t kLoopSwaRingCap     = 256u; /* Power-of-2 >= 128 + 16 -> rollback-free W<=16 SpecDec! */

/* MoE Configuration (L=3..77) */
inline constexpr uint32_t kNumRoutedExperts   = 256u;
inline constexpr uint32_t kTopK               = 8u;
inline constexpr uint32_t kNumSharedExperts   = 1u;
inline constexpr float    kRoutedScale        = 2.5f;
inline constexpr float    kRmsEps             = 1e-5f;
inline constexpr float    kLoopGateRmsEps     = 1.1920928955078125e-7f; /* FLT_EPSILON */
inline constexpr float    kIndexerLnEps       = 1e-6f;

/* Absorbed MLA + DSA IndexShare Configuration */
inline constexpr uint32_t kNumHeads           = 64u;
inline constexpr uint32_t kQLoraRank          = 2048u;
inline constexpr uint32_t kKvLoraRank         = 512u;
inline constexpr uint32_t kQkNopeDim          = 192u;
inline constexpr uint32_t kQkRopeDim          = 64u;
inline constexpr uint32_t kQkHeadDim          = kQkNopeDim + kQkRopeDim; /* 256 */
inline constexpr uint32_t kVHeadDim           = 256u;
inline constexpr uint32_t kKvCompDim          = kKvLoraRank + kQkRopeDim; /* 576 */
inline constexpr float    kAttnScale          = 0.0625f; /* 1 / sqrt(256) */
inline constexpr float    kRopeTheta          = 8000000.0f;

/* DSA Indexer (21 full layers: L < 3 || (L % 4) == 2) */
inline constexpr uint32_t kIndexHeads         = 32u;
inline constexpr uint32_t kIndexHeadDim       = 128u;
inline constexpr uint32_t kIndexTopK          = 2048u;
inline constexpr uint32_t kNumFullIndexers    = 21u;
inline constexpr uint32_t kNumLoopIdxSlots    = 7u; /* L={26,30,34,38,42,46,50} */
inline constexpr float    kIndexScale         = 0.08838834764831845f; /* 1 / sqrt(128) */
inline constexpr float    kIndexWeightScale   = 0.1767766952966369f;  /* 1 / sqrt(32)  */

/* Native GLM-5.4-DFlash2 Drafter Constants */
inline constexpr uint32_t kDf2NumLayers       = 5u;
inline constexpr uint32_t kDf2NumTaps         = 5u;
inline constexpr uint32_t kDf2TapEffective[5] = { 82u, 88u, 94u, 100u, 106u };
inline constexpr uint32_t kDf2BlockSize       = 8u;
inline constexpr int32_t  kDf2MaskTokenId     = 154856;
inline constexpr uint32_t kDf2QHeads          = 96u;
inline constexpr uint32_t kDf2KvHeads         = 12u;
inline constexpr uint32_t kDf2HeadDim         = 64u;
inline constexpr uint32_t kDf2InterSize       = 12288u;
inline constexpr uint32_t kDf2ConvTaps        = 2u;
inline constexpr uint32_t kDf2ConvGroup       = 16u;
inline constexpr uint32_t kDf2ConvProjDim     = 2u * kDf2ConvTaps * (kHidden / kDf2ConvGroup); /* 1536 */
inline constexpr uint32_t kDf2SelRank         = 256u;
inline constexpr uint32_t kDf2SelTopK         = 16u;
inline constexpr uint32_t kDf2SlidingWindow   = 2048u;
inline constexpr uint32_t kDf2KvRingCap       = kDf2SlidingWindow + 64u; /* 2112 */
inline constexpr float    kDf2RopeTheta       = 8000000.0f;
inline constexpr float    kDf2RmsEps          = 1e-5f;

/* Constant Split-KV count for M=1..16 Law-7 0-ULP Decode/Verify */
inline constexpr uint32_t kMlaDecodeSplits    = 8u;

struct Glm54TopKCand {
    float   val;
    int32_t id;
};
static_assert(sizeof(Glm54TopKCand) == 8u, "Glm54TopKCand must be 8 bytes for RoCE u64 AllGather");

__host__ __device__ inline constexpr bool is_dense_layer(uint32_t layer) noexcept {
    return layer < kFirstKDense;
}

__host__ __device__ inline constexpr bool is_full_indexer_layer(uint32_t layer) noexcept {
    return (layer < kNumPhysicalLayers) && (layer < 3u || (layer % 4u) == 2u);
}

__host__ __device__ inline constexpr int indexer_bank_id(uint32_t layer) noexcept {
    if (layer >= kNumPhysicalLayers) return -1;
    if (layer < 3u) return static_cast<int>(layer);
    if ((layer % 4u) != 2u) return -1;
    return static_cast<int>(3u + (layer - 6u) / 4u);
}

__host__ __device__ inline constexpr int loop_indexshare_slot(uint32_t layer) noexcept {
    if (layer < kLoopPreludeLayers || layer >= kLoopPreludeLayers + kLoopCoreLayers) return -1;
    return static_cast<int>((layer - kLoopPreludeLayers) >> 2u);
}

/* ============================================================================
 * 1. Zero-Stack Device Helpers (Streaming Loads, RoPE, Block Reductions, MMA)
 * ============================================================================ */

static __device__ __forceinline__ float glm54_block_sum_256(float v) {
    __shared__ float sm[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;
    v = warp_reduce_sum(v);
    if (lane == 0u) sm[wid] = v;
    __syncthreads();
    const float s0 = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    const float s1 = (sm[4] + sm[5]) + (sm[6] + sm[7]);
    __syncthreads();
    return s0 + s1;
}

static __device__ __forceinline__ float glm54_block_sum_128(float v) {
    __shared__ float sm[4];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5u;
    v = warp_reduce_sum(v);
    if (lane == 0u) sm[wid] = v;
    __syncthreads();
    const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    __syncthreads();
    return tot;
}

static __device__ __forceinline__ float4 glm54_ld_f4_stream(const float* base, size_t idx4) {
    const uint4 u = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(base), idx4);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                       __uint_as_float(u.z), __uint_as_float(u.w));
}

/* Zero-stack FP64-phase RoPE (theta^(-2*pair/dim)):
 *   - Uses optional precomputed d_inv_freq[pair] when non-null (0 transcendental calls)
 *   - Otherwise computes exact FP64 exp2(-pair * 2 / dim * log2(theta))
 *   - Reduces angle in FP64 into [-pi, pi] before calling zero-stack be_sincosf_zerostack! */
static __device__ __forceinline__ void glm54_rope_sincos(
    uint32_t pos, uint32_t pair, uint32_t rope_dim, float theta,
    const float* __restrict__ d_inv_freq, float* sp, float* cp)
{
    double inv_f;
    if (d_inv_freq != nullptr) {
        inv_f = static_cast<double>(__ldg(&d_inv_freq[pair]));
    } else {
        /* -log2(8000000.0) = -22.931568569324174087 */
        const double neg_log2_theta = (theta == kRopeTheta)
            ? -22.931568569324174087
            : -log2(static_cast<double>(theta));
        inv_f = exp2(neg_log2_theta * (static_cast<double>(pair * 2u) / static_cast<double>(rope_dim)));
    }
    const double ang = static_cast<double>(pos) * inv_f;
    constexpr double kInv2Pi = 0.15915494309189533576888376337251;
    constexpr double k2Pi    = 6.28318530717958647692528676655901;
    const float red = static_cast<float>(ang - rint(ang * kInv2Pi) * k2Pi);
    be_sincosf_zerostack(red, sp, cp);
}

static __device__ __forceinline__ void glm54_ldmatrix_x2_trans_bf16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = 0u;
#endif
}

static __device__ __forceinline__ uint32_t glm54_float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

/* ============================================================================
 * 2. LoopSparse Damp Gate & Blend Kernels (GlmLoopDampGate)
 *    gate_in = rms_norm(cycle_in, eps = FLT_EPSILON) (optional BF16 round parity)
 *    beta[m] = sigmoid(dot(gate_in[m], gate_w) + gate_b)
 *    blend:    h[m, d] = cycle_in[m, d] + beta[m] * (h[m, d] - cycle_in[m, d])
 * ============================================================================ */

__global__ __launch_bounds__(256, 4)
void k_glm54_loop_damp_gate_f32(
    const float* __restrict__ cycle_in,     /* [M, D] */
    const float* __restrict__ gate_w,       /* [D] */
    float                     gate_b,       /* scalar bias */
    float*       __restrict__ beta_out,     /* [M] */
    uint32_t M, uint32_t D, float eps, uint32_t bf16_round_norm)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const float* xr = cycle_in + static_cast<size_t>(m) * D;
        const bool vec4 = ((D & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(gate_w) & 15ULL) == 0ULL);

        float sq = 0.0f;
        if (vec4) {
            const uint32_t d4 = D >> 2u;
            for (uint32_t i = threadIdx.x; i < d4; i += 256u) {
                const float4 v = glm54_ld_f4_stream(xr, i);
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        } else {
            for (uint32_t i = threadIdx.x; i < D; i += 256u) {
                const float v = __ldg(&xr[i]);
                sq = fmaf(v, v, sq);
            }
        }
        const float tot_sq = glm54_block_sum_256(sq);
        const float inv = rsqrtf(tot_sq / static_cast<float>(D) + eps);

        float dot = 0.0f;
        if (vec4) {
            const uint32_t d4 = D >> 2u;
            for (uint32_t i = threadIdx.x; i < d4; i += 256u) {
                const float4 xv = glm54_ld_f4_stream(xr, i);
                const float4 wv = glm54_ld_f4_stream(gate_w, i);
                float n0 = xv.x * inv, n1 = xv.y * inv, n2 = xv.z * inv, n3 = xv.w * inv;
                if (bf16_round_norm != 0u) {
                    n0 = round_bf16_f32(n0); n1 = round_bf16_f32(n1);
                    n2 = round_bf16_f32(n2); n3 = round_bf16_f32(n3);
                }
                dot = fmaf(n0, wv.x, fmaf(n1, wv.y, fmaf(n2, wv.z, fmaf(n3, wv.w, dot))));
            }
        } else {
            for (uint32_t i = threadIdx.x; i < D; i += 256u) {
                float nv = __ldg(&xr[i]) * inv;
                if (bf16_round_norm != 0u) nv = round_bf16_f32(nv);
                dot = fmaf(nv, __ldg(&gate_w[i]), dot);
            }
        }
        const float tot_dot = glm54_block_sum_256(dot);
        if (threadIdx.x == 0u) {
            beta_out[m] = sigmoid_f32(tot_dot + gate_b);
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_glm54_loop_damp_blend_f32(
    float*       __restrict__ h,            /* [M, D] updated in-place */
    const float* __restrict__ cycle_in,     /* [M, D] */
    const float* __restrict__ beta,         /* [M] */
    uint32_t M, uint32_t D)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * D;
    if (idx < tot) {
        const uint32_t m = static_cast<uint32_t>(idx / D);
        const float b = __ldg(&beta[m]);
        const float c = __ldg(&cycle_in[idx]);
        const float hv = h[idx];
        h[idx] = fmaf(b, hv - c, c);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 3. Interleaved RoPE (De-Interleaving (2p, 2p+1) -> (p, 32+p)) & MLA KV Cache
 * ============================================================================ */

/* Apply interleaved RoPE in-place on [rope_off .. rope_off + 63] of each head in q_full [M, H, head_stride].
 * Matches modeling_glm_loop.py: reads pairs (2*p, 2*p+1) and writes half-split (p, 32+p).
 * Grid: dim3((H + 3) / 4, M), Block: 128 (4 warps x 32 lanes). */
__global__ __launch_bounds__(128, 4)
void k_glm54_q_rope_interleaved_f32(
    float*         __restrict__ q_full,      /* [M, H, head_stride] */
    const float*   __restrict__ d_inv_freq,  /* optional [32] */
    uint32_t M, uint32_t H, uint32_t head_stride, uint32_t rope_off,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos, float theta)
{
    BE_PDL_ENTRY();
    const uint32_t h    = blockIdx.x * 4u + (threadIdx.x >> 5u);
    const uint32_t p    = threadIdx.x & 31u;
    const uint32_t m    = blockIdx.y;
    if (m < M && h < H) {
        const uint32_t pos = (d_start_pos != nullptr ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
        float* qr = q_full + (static_cast<size_t>(m) * H + h) * head_stride + rope_off;
        const float q_even = qr[2u * p];
        const float q_odd  = qr[2u * p + 1u];
        float s, c;
        glm54_rope_sincos(pos, p, kQkRopeDim, theta, d_inv_freq, &s, &c);
        const float o0 = fmaf(q_even, c, -q_odd * s);
        const float o1 = fmaf(q_odd,  c,  q_even * s);
        __syncwarp();
        qr[p]       = o0;
        qr[32u + p] = o1;
    }
    BE_PDL_TAIL();
}

/* Fused MLA KV pipeline:
 *   kv_a [M, 576] -> RMSNorm(c_kv[0..511], kv_norm, eps) + Interleaved RoPE(k_rot[512..575])
 *   -> write packed [576] BF16 into kv_cache (linear if ring_cap == 0, else circular ring pos % ring_cap)
 *   AND optionally into linear prefill scratch swa_linear[pos - swa_linear_base, 576] (race-free M > ring_cap!).
 * Grid: M, Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_glm54_kv_norm_rope_write_bf16(
    const float*   __restrict__ kv_a,           /* [M, 576] */
    const float*   __restrict__ kv_norm_w,      /* [512] */
    const float*   __restrict__ d_inv_freq,     /* optional [32] */
    __nv_bfloat16* __restrict__ kv_cache,       /* [cache_cap, 576] */
    uint32_t M, uint32_t cache_cap, uint32_t ring_cap,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float eps, float theta,
    __nv_bfloat16* __restrict__ swa_linear      = nullptr,
    int32_t                     swa_linear_base = -1)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t pos = (d_start_pos != nullptr ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
        const float* row = kv_a + static_cast<size_t>(m) * kKvCompDim;

        const bool skip_ring_race = (ring_cap > 0u && M > ring_cap && m < (M - ring_cap));
        const uint32_t slot = (ring_cap > 0u) ? (pos % ring_cap) : pos;
        const bool write_cache = (!skip_ring_race) && (kv_cache != nullptr) && (slot < cache_cap);
        const bool write_lin   = (swa_linear != nullptr) && (swa_linear_base >= 0) &&
                                 (static_cast<int32_t>(pos) >= swa_linear_base);

        /* Part A: RMSNorm(kv_a[0..511], kv_norm_w) -> 2 elements/thread */
        const uint32_t i0 = threadIdx.x;
        const uint32_t i1 = threadIdx.x + 256u;
        const float x0 = __ldg(&row[i0]);
        const float x1 = __ldg(&row[i1]);
        const float tot_sq = glm54_block_sum_256(fmaf(x0, x0, x1 * x1));
        const float inv = rsqrtf(tot_sq * (1.0f / static_cast<float>(kKvLoraRank)) + eps);
        const __nv_bfloat16 b0 = f32_to_bf16_rn_exact(x0 * inv * __ldg(&kv_norm_w[i0]));
        const __nv_bfloat16 b1 = f32_to_bf16_rn_exact(x1 * inv * __ldg(&kv_norm_w[i1]));

        if (write_cache) {
            __nv_bfloat16* dst = kv_cache + static_cast<size_t>(slot) * kKvCompDim;
            dst[i0] = b0;
            dst[i1] = b1;
        }
        if (write_lin) {
            __nv_bfloat16* ldst = swa_linear + static_cast<size_t>(static_cast<int32_t>(pos) - swa_linear_base) * kKvCompDim;
            ldst[i0] = b0;
            ldst[i1] = b1;
        }

        /* Part B: Interleaved RoPE on k_rot[512..575] -> store half-split (p, 32+p) */
        if (threadIdx.x < 32u) {
            const uint32_t p = threadIdx.x;
            const float* kr = row + kKvLoraRank;
            const float ke = __ldg(&kr[2u * p]);
            const float ko = __ldg(&kr[2u * p + 1u]);
            float s, c;
            glm54_rope_sincos(pos, p, kQkRopeDim, theta, d_inv_freq, &s, &c);
            const __nv_bfloat16 r0 = f32_to_bf16_rn_exact(fmaf(ke, c, -ko * s));
            const __nv_bfloat16 r1 = f32_to_bf16_rn_exact(fmaf(ko, c,  ke * s));
            if (write_cache) {
                __nv_bfloat16* dst = kv_cache + static_cast<size_t>(slot) * kKvCompDim + kKvLoraRank;
                dst[p]       = r0;
                dst[32u + p] = r1;
            }
            if (write_lin) {
                __nv_bfloat16* ldst = swa_linear + static_cast<size_t>(static_cast<int32_t>(pos) - swa_linear_base) * kKvCompDim + kKvLoraRank;
                ldst[p]       = r0;
                ldst[32u + p] = r1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused QKV-A pipeline (for fused qkv_a_proj [M, q_lora + 576]):
 *   blockIdx.y == 0: RMSNorm(qkv_a[m, 0..q_lora-1], q_norm_w, eps) -> q_a_out[m, 0..q_lora-1]
 *   blockIdx.y == 1: RMSNorm(qkv_a[m, q_lora..q_lora+511], kv_norm_w, eps) +
 *                    Interleaved RoPE(qkv_a[m, q_lora+512..q_lora+575]) -> kv_cache (+ optional swa_linear)
 * Grid: dim3(M, 2), Block: 256. 0 spills, graph-safe (d_start_pos), strict Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_glm54_qkv_norm_rope_write_bf16(
    const float*   __restrict__ qkv_a,          /* [M, q_lora + 576] */
    const float*   __restrict__ q_norm_w,       /* [q_lora] */
    const float*   __restrict__ kv_norm_w,      /* [512] */
    const float*   __restrict__ d_inv_freq,     /* optional [32] */
    float*         __restrict__ q_a_out,        /* [M, q_lora] */
    __nv_bfloat16* __restrict__ kv_cache,       /* [cache_cap, 576] */
    uint32_t M, uint32_t q_lora, uint32_t cache_cap, uint32_t ring_cap,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float eps, float theta,
    __nv_bfloat16* __restrict__ swa_linear      = nullptr,
    int32_t                     swa_linear_base = -1)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t stride = q_lora + kKvCompDim;
        const float* base_row = qkv_a + static_cast<size_t>(m) * stride;
        if (blockIdx.y == 0u) {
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
            const uint32_t pos = (d_start_pos != nullptr ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
            const float* row = base_row + q_lora;

            const bool skip_ring_race = (ring_cap > 0u && M > ring_cap && m < (M - ring_cap));
            const uint32_t slot = (ring_cap > 0u) ? (pos % ring_cap) : pos;
            const bool write_cache = (!skip_ring_race) && (kv_cache != nullptr) && (slot < cache_cap);
            const bool write_lin   = (swa_linear != nullptr) && (swa_linear_base >= 0) &&
                                     (static_cast<int32_t>(pos) >= swa_linear_base);

            const uint32_t i0 = threadIdx.x;
            const uint32_t i1 = threadIdx.x + 256u;
            const float x0 = __ldg(&row[i0]);
            const float x1 = __ldg(&row[i1]);
            const float tot_sq = glm54_block_sum_256(fmaf(x0, x0, x1 * x1));
            const float inv = rsqrtf(tot_sq * (1.0f / static_cast<float>(kKvLoraRank)) + eps);
            const __nv_bfloat16 b0 = f32_to_bf16_rn_exact(x0 * inv * __ldg(&kv_norm_w[i0]));
            const __nv_bfloat16 b1 = f32_to_bf16_rn_exact(x1 * inv * __ldg(&kv_norm_w[i1]));

            if (write_cache) {
                __nv_bfloat16* dst = kv_cache + static_cast<size_t>(slot) * kKvCompDim;
                dst[i0] = b0;
                dst[i1] = b1;
            }
            if (write_lin) {
                __nv_bfloat16* ldst = swa_linear + static_cast<size_t>(static_cast<int32_t>(pos) - swa_linear_base) * kKvCompDim;
                ldst[i0] = b0;
                ldst[i1] = b1;
            }

            if (threadIdx.x < 32u) {
                const uint32_t p = threadIdx.x;
                const float* kr = row + kKvLoraRank;
                const float ke = __ldg(&kr[2u * p]);
                const float ko = __ldg(&kr[2u * p + 1u]);
                float s, c;
                glm54_rope_sincos(pos, p, kQkRopeDim, theta, d_inv_freq, &s, &c);
                const __nv_bfloat16 r0 = f32_to_bf16_rn_exact(fmaf(ke, c, -ko * s));
                const __nv_bfloat16 r1 = f32_to_bf16_rn_exact(fmaf(ko, c,  ke * s));
                if (write_cache) {
                    __nv_bfloat16* dst = kv_cache + static_cast<size_t>(slot) * kKvCompDim + kKvLoraRank;
                    dst[p]       = r0;
                    dst[32u + p] = r1;
                }
                if (write_lin) {
                    __nv_bfloat16* ldst = swa_linear + static_cast<size_t>(static_cast<int32_t>(pos) - swa_linear_base) * kKvCompDim + kKvLoraRank;
                    ldst[p]       = r0;
                    ldst[32u + p] = r1;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Vectorized column slicer for TP-sharded prefill inputs [M, full_K] -> [M, col_cnt].
 * Grid: dim3((col_cnt/4 + 255) / 256, M) when vec4 aligned, else dim3((col_cnt + 255) / 256, M). */
__global__ __launch_bounds__(256, 4)
void k_glm54_slice_cols_f32(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    uint32_t M, uint32_t full_K, uint32_t col_off, uint32_t col_cnt)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    if (m < M) {
        const bool vec4 = ((full_K & 3u) == 0u) && ((col_off & 3u) == 0u) && ((col_cnt & 3u) == 0u);
        if (vec4) {
            const uint32_t c4 = blockIdx.x * 256u + threadIdx.x;
            const uint32_t n4 = col_cnt >> 2u;
            if (c4 < n4) {
                const float4* sp = reinterpret_cast<const float4*>(src + static_cast<size_t>(m) * full_K + col_off);
                float4*       dp = reinterpret_cast<float4*>(dst + static_cast<size_t>(m) * col_cnt);
                dp[c4] = __ldg(&sp[c4]);
            }
        } else {
            const uint32_t c = blockIdx.x * 256u + threadIdx.x;
            if (c < col_cnt) {
                dst[static_cast<size_t>(m) * col_cnt + c] = __ldg(&src[static_cast<size_t>(m) * full_K + col_off + c]);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused Prefill Q RoPE (in-place on [192..255]) + q_nope F32->BF16 pack ([0..191] -> contiguous [M, H_loc, 192])
 * for Strided-Batched BF16 Tensor-Core cublasLtMatmul!
 * Grid: dim3(H_loc, M), Block: 256 (1 CTA = 1 (m, h) head). */
__global__ __launch_bounds__(256, 4)
void k_glm54_q_rope_and_pack_nope_bf16(
    float*         __restrict__ q_full,       /* [M, H_loc, q_head_stride] */
    const float*   __restrict__ d_inv_freq,   /* optional [32] */
    __nv_bfloat16* __restrict__ q_nope_bf16,  /* [M, H_loc, 192] */
    uint32_t M, uint32_t H_loc, uint32_t q_head_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos, float theta)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (m < M && h < H_loc) {
        const size_t mh = static_cast<size_t>(m) * H_loc + h;
        float* qr = q_full + mh * q_head_stride;
        if (tid < kQkNopeDim) {
            q_nope_bf16[mh * kQkNopeDim + tid] = f32_to_bf16_rn_exact(__ldg(&qr[tid]));
        } else if (tid < kQkNopeDim + 32u) {
            const uint32_t p   = tid - kQkNopeDim;
            const uint32_t pos = (d_start_pos != nullptr ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
            float* rptr = qr + kQkNopeDim;
            const float qe = rptr[2u * p];
            const float qo = rptr[2u * p + 1u];
            float s, c;
            glm54_rope_sincos(pos, p, kQkRopeDim, theta, d_inv_freq, &s, &c);
            const float o0 = fmaf(qe, c, -qo * s);
            const float o1 = fmaf(qo, c,  qe * s);
            __syncwarp();
            rptr[p]       = o0;
            rptr[32u + p] = o1;
        }
    }
    BE_PDL_TAIL();
}

/* Copy previous SWA ring tokens [swa_base .. swa_base + n_prev - 1] into linear scratch [0 .. n_prev - 1].
 * Grid: n_prev, Block: 128 (72 uint4 = 576 BF16 per row!). */
__global__ __launch_bounds__(128, 4)
void k_glm54_copy_swa_ring_to_linear_bf16(
    const __nv_bfloat16* __restrict__ swa_ring,
    __nv_bfloat16*       __restrict__ swa_linear,
    uint32_t swa_base, uint32_t n_prev, uint32_t ring_cap)
{
    BE_PDL_ENTRY();
    const uint32_t i = blockIdx.x;
    if (i < n_prev && threadIdx.x < 72u) {
        const uint32_t slot = (swa_base + i) % ring_cap;
        const uint4* src = reinterpret_cast<const uint4*>(swa_ring   + static_cast<size_t>(slot) * kKvCompDim);
        uint4*       dst = reinterpret_cast<uint4*>(swa_linear + static_cast<size_t>(i) * kKvCompDim);
        dst[threadIdx.x] = load_u4_l1_noalloc(src, threadIdx.x);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 4. Absorbed MLA Projection Kernels (Split KV_B, Q Absorb, O Unembed)
 *    - Load-time split + transpose of kv_b_proj [H_loc * 448, 512] ->
 *        w_uk_t [H_loc, 512, 192] BF16 (contiguous 128-bit loads along 192!)
 *        w_uv   [H_loc, 256, 512] BF16 (contiguous 128-bit loads along 512!)
 *    - Strict Law-7 0-ULP batch invariance across M=1..16 (and arbitrary odd M!)
 * ============================================================================ */

__global__ __launch_bounds__(256, 4)
void k_glm54_split_kv_b_bf16(
    const __nv_bfloat16* __restrict__ kv_b,   /* [H_loc * 448, 512] */
    __nv_bfloat16*       __restrict__ w_uk_t, /* [H_loc, 512, 192]  */
    __nv_bfloat16*       __restrict__ w_uv,   /* [H_loc, 256, 512]  */
    uint32_t H_loc)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(H_loc) * (kQkNopeDim + kVHeadDim) * kKvLoraRank;
    if (idx < tot) {
        const uint32_t r   = static_cast<uint32_t>(idx & 511ULL);
        const size_t   hr  = idx >> 9u;
        const uint32_t h   = static_cast<uint32_t>(hr / 448ULL);
        const uint32_t row = static_cast<uint32_t>(hr - static_cast<size_t>(h) * 448ULL);
        const __nv_bfloat16 v = __ldg(&kv_b[idx]);
        if (row < kQkNopeDim) {
            w_uk_t[(static_cast<size_t>(h) * kKvLoraRank + r) * kQkNopeDim + row] = v;
        } else {
            w_uv[(static_cast<size_t>(h) * kVHeadDim + (row - kQkNopeDim)) * kKvLoraRank + r] = v;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_glm54_f16_to_bf16(
    const __half*  __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_rn_exact(__half2float(src[i]));
    BE_PDL_TAIL();
}

/* Absorbed Q projection (Weight-Shared across up to 16 rows + optional Fused Interleaved Q RoPE!):
 *   q_abs[m, h, r] = sum_{d=0..191} q_full[m, h, d] * w_uk_t[h, r, d]
 *   - 4 warps/CTA, 1 warp per output r in [0..511]: lanes 0..23 load w_uk_t[h, r, 0..191] ONCE into
 *     8 float registers, then stream over m in [m0 .. min(M, m0+16)) -> 8x-16x less weight BW on Verify!
 *   - When do_rope != 0, (blockIdx.x == 0 && wid == 0) also applies interleaved RoPE in-place on
 *     q_full[m, h, 192..255] -> ZERO race (q_absorb only reads 0..191), saves 106 launches/step!
 *   - Grid: dim3(128, H_loc, (M + 15) / 16), Block: 128 -> strict Law-7 0-ULP, 0 spills! */
__global__ __launch_bounds__(128, 4)
void k_glm54_mla_q_absorb_f32(
    float*               __restrict__ q_full,     /* [M, H_loc, q_head_stride] */
    const __nv_bfloat16* __restrict__ w_uk_t,     /* [H_loc, 512, 192] BF16 */
    float*               __restrict__ q_abs,      /* [M, H_loc, 512] FP32 */
    uint32_t M, uint32_t H_loc, uint32_t q_head_stride,
    const float*         __restrict__ d_inv_freq = nullptr,
    uint32_t start_pos = 0u, const int32_t* __restrict__ d_start_pos = nullptr,
    float theta = kRopeTheta, uint32_t do_rope = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 4u + wid;
    const uint32_t h    = blockIdx.y;
    const uint32_t m0   = blockIdx.z * 16u;

    if (m0 < M && h < H_loc && r < kKvLoraRank) {
        const uint32_t m_end = (m0 + 16u < M) ? (m0 + 16u) : M;

        /* Optional fused interleaved RoPE on q_full[m, h, 192..255] (owned uniquely by blockIdx.x==0, wid==0) */
        if (do_rope != 0u && blockIdx.x == 0u && wid == 0u) {
            const uint32_t pos0 = (d_start_pos != nullptr) ? static_cast<uint32_t>(*d_start_pos) : start_pos;
            for (uint32_t m = m0; m < m_end; ++m) {
                float* rptr = q_full + (static_cast<size_t>(m) * H_loc + h) * q_head_stride + kQkNopeDim;
                const float qe = rptr[2u * lane];
                const float qo = rptr[2u * lane + 1u];
                float s, c;
                glm54_rope_sincos(pos0 + m, lane, kQkRopeDim, theta, d_inv_freq, &s, &c);
                const float o0 = fmaf(qe, c, -qo * s);
                const float o1 = fmaf(qo, c,  qe * s);
                __syncwarp();
                rptr[lane]       = o0;
                rptr[32u + lane] = o1;
            }
        }

        const __nv_bfloat16* wr = w_uk_t + (static_cast<size_t>(h) * kKvLoraRank + r) * kQkNopeDim;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float w4 = 0.0f, w5 = 0.0f, w6 = 0.0f, w7 = 0.0f;
        if (lane < 24u) {
            const uint4 wv = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr), lane);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            w0 = f0.x; w1 = f0.y; w2 = f1.x; w3 = f1.y;
            w4 = f2.x; w5 = f2.y; w6 = f3.x; w7 = f3.y;
        }

        for (uint32_t m = m0; m < m_end; ++m) {
            float acc = 0.0f;
            if (lane < 24u) {
                const float* qr = q_full + (static_cast<size_t>(m) * H_loc + h) * q_head_stride;
                const float4 q0 = *reinterpret_cast<const float4*>(qr + lane * 8u + 0u);
                const float4 q1 = *reinterpret_cast<const float4*>(qr + lane * 8u + 4u);
                acc = fmaf(w0, q0.x, fmaf(w1, q0.y, fmaf(w2, q0.z, fmaf(w3, q0.w, acc))));
                acc = fmaf(w4, q1.x, fmaf(w5, q1.y, fmaf(w6, q1.z, fmaf(w7, q1.w, acc))));
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0u) {
                q_abs[(static_cast<size_t>(m) * H_loc + h) * kKvLoraRank + r] = acc;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Absorbed V unembed (Weight-Shared across BM in {1, 8, 16} rows!):
 *   o_heads[m, h, dv] = sum_{r=0..511} o_lat[m, h, r] * w_uv[h, dv, r]
 *   - 4 warps/CTA, 1 warp per output dv in [0..255] (512 elems = 2 passes x 8 BF16/lane loaded ONCE!)
 *   - For BM > 1, stages each warp's 1 KiB weight row into 4 KiB SMEM (`s_w[4][64]`) and loops in
 *     4-row tiles (`<= 80 regs`, 6-8 CTAs/SM = 50-67% occupancy vs 255-reg/16% cliff!)
 *   - Grid: dim3(64, H_loc, (M + BM - 1) / BM), Block: 128 -> strict Law-7 0-ULP, 0 spills! */
template <int BM>
__global__ __launch_bounds__(128, (BM == 1 ? 8 : 6))
void k_glm54_mla_o_unembed_bm_f32(
    const float*         __restrict__ o_lat,   /* [M, H_loc, 512] FP32 */
    const __nv_bfloat16* __restrict__ w_uv,    /* [H_loc, 256, 512] BF16 */
    float*               __restrict__ o_heads, /* [M, H_loc, 256] FP32 */
    uint32_t M, uint32_t H_loc)
{
    static_assert(BM == 1 || (BM % 4) == 0, "BM must be 1 or a multiple of 4");
    BE_PDL_ENTRY();
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t dv   = blockIdx.x * 4u + wid;
    const uint32_t h    = blockIdx.y;
    const uint32_t m0   = blockIdx.z * static_cast<uint32_t>(BM);

    if (m0 < M && h < H_loc && dv < kVHeadDim) {
        const __nv_bfloat16* wr = w_uv + (static_cast<size_t>(h) * kVHeadDim + dv) * kKvLoraRank;
        if constexpr (BM == 1) {
            const float* xr = o_lat + (static_cast<size_t>(m0) * H_loc + h) * kKvLoraRank;
            float acc = 0.0f;
            #pragma unroll 1
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t idx8 = lane + pass * 32u;
                const uint4 wv = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr), idx8);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                const float4 x0 = *reinterpret_cast<const float4*>(xr + idx8 * 8u + 0u);
                const float4 x1 = *reinterpret_cast<const float4*>(xr + idx8 * 8u + 4u);
                acc = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, acc))));
                acc = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, acc))));
            }
            const float s = warp_reduce_sum(acc);
            if (lane == 0u) {
                o_heads[(static_cast<size_t>(m0) * H_loc + h) * kVHeadDim + dv] = s;
            }
        } else {
            __shared__ __align__(16) uint4 s_w[4][64];
            s_w[wid][lane]       = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr), lane);
            s_w[wid][lane + 32u] = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr), lane + 32u);

            const size_t row_stride = static_cast<size_t>(H_loc) * kKvLoraRank;
            const float* xr_h = o_lat + static_cast<size_t>(h) * kKvLoraRank;

            #pragma unroll 1
            for (uint32_t m_sub = 0u; m_sub < static_cast<uint32_t>(BM); m_sub += 4u) {
                const uint32_t mb_base = m0 + m_sub;
                if (mb_base >= M) break;
                const uint32_t gm0 = mb_base;
                const uint32_t gm1 = (mb_base + 1u < M) ? (mb_base + 1u) : (M - 1u);
                const uint32_t gm2 = (mb_base + 2u < M) ? (mb_base + 2u) : (M - 1u);
                const uint32_t gm3 = (mb_base + 3u < M) ? (mb_base + 3u) : (M - 1u);
                const float* xr0 = xr_h + static_cast<size_t>(gm0) * row_stride;
                const float* xr1 = xr_h + static_cast<size_t>(gm1) * row_stride;
                const float* xr2 = xr_h + static_cast<size_t>(gm2) * row_stride;
                const float* xr3 = xr_h + static_cast<size_t>(gm3) * row_stride;

                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                #pragma unroll 1
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    const uint32_t idx8 = lane + pass * 32u;
                    const uint4 wv = s_w[wid][idx8];
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                    const uint32_t x_off = idx8 * 8u;
                    {
                        const float4 x0 = *reinterpret_cast<const float4*>(xr0 + x_off + 0u);
                        const float4 x1 = *reinterpret_cast<const float4*>(xr0 + x_off + 4u);
                        acc0 = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, acc0))));
                        acc0 = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, acc0))));
                    }
                    {
                        const float4 x0 = *reinterpret_cast<const float4*>(xr1 + x_off + 0u);
                        const float4 x1 = *reinterpret_cast<const float4*>(xr1 + x_off + 4u);
                        acc1 = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, acc1))));
                        acc1 = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, acc1))));
                    }
                    {
                        const float4 x0 = *reinterpret_cast<const float4*>(xr2 + x_off + 0u);
                        const float4 x1 = *reinterpret_cast<const float4*>(xr2 + x_off + 4u);
                        acc2 = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, acc2))));
                        acc2 = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, acc2))));
                    }
                    {
                        const float4 x0 = *reinterpret_cast<const float4*>(xr3 + x_off + 0u);
                        const float4 x1 = *reinterpret_cast<const float4*>(xr3 + x_off + 4u);
                        acc3 = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, acc3))));
                        acc3 = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, acc3))));
                    }
                }
                const float s0 = warp_reduce_sum(acc0);
                const float s1 = warp_reduce_sum(acc1);
                const float s2 = warp_reduce_sum(acc2);
                const float s3 = warp_reduce_sum(acc3);
                if (lane == 0u) {
                    o_heads[(static_cast<size_t>(mb_base + 0u) * H_loc + h) * kVHeadDim + dv] = s0;
                    if (mb_base + 1u < M) o_heads[(static_cast<size_t>(mb_base + 1u) * H_loc + h) * kVHeadDim + dv] = s1;
                    if (mb_base + 2u < M) o_heads[(static_cast<size_t>(mb_base + 2u) * H_loc + h) * kVHeadDim + dv] = s2;
                    if (mb_base + 3u < M) o_heads[(static_cast<size_t>(mb_base + 3u) * H_loc + h) * kVHeadDim + dv] = s3;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 5. DSA IndexShare Indexer Kernels
 *    - K pipeline: LayerNorm(128, 1e-6) -> interleaved RoPE [0..63] to (p, 32+p) -> FWHT-128 -> BF16 cache
 *    - Q pipeline: interleaved RoPE [0..63] to (p, 32+p) -> FWHT-128 -> BF16
 *    - Scoring   : Blackwell BF16 Tensor Core (m16n8k16) sum_{h=0..31} (w_h/sqrt(32)) * ReLU(dot(q_h, k_t)/sqrt(128))
 *    - Top-2048  : Exact 4-pass 8-bit Radix Threshold + Deterministic Ascending Stream Compaction
 * ============================================================================ */

/* Grid: (M + 7) / 8, Block: 256 (8 warps = 8 tokens/CTA, 32 lanes x 4 elems = 128). */
__global__ __launch_bounds__(256, 4)
void k_glm54_indexer_k_norm_rope_hadamard_store(
    const float*   __restrict__ k_raw,      /* [M, 128] FP32 */
    const float*   __restrict__ kn_w,       /* [128] FP32 */
    const float*   __restrict__ kn_b,       /* [128] FP32 */
    const float*   __restrict__ d_inv_freq, /* optional [32] */
    __nv_bfloat16* __restrict__ k_cache,    /* [cache_cap, 128] BF16 */
    uint32_t M, uint32_t cache_cap,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float eps, float theta)
{
    BE_PDL_ENTRY();
    __shared__ float s_buf[8][128];
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m    = blockIdx.x * 8u + wid;

    if (m < M) {
        const uint32_t pos = (d_start_pos != nullptr ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
        if (pos < cache_cap) {
            const float* src = k_raw + static_cast<size_t>(m) * kIndexHeadDim;
            const float x0 = __ldg(&src[lane * 4u + 0u]);
            const float x1 = __ldg(&src[lane * 4u + 1u]);
            const float x2 = __ldg(&src[lane * 4u + 2u]);
            const float x3 = __ldg(&src[lane * 4u + 3u]);

            const float mean = warp_reduce_sum(x0 + x1 + x2 + x3) * (1.0f / 128.0f);
            const float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
            const float var = warp_reduce_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * (1.0f / 128.0f);
            const float inv = rsqrtf(var + eps);

            s_buf[wid][lane * 4u + 0u] = fmaf(d0 * inv, __ldg(&kn_w[lane * 4u + 0u]), __ldg(&kn_b[lane * 4u + 0u]));
            s_buf[wid][lane * 4u + 1u] = fmaf(d1 * inv, __ldg(&kn_w[lane * 4u + 1u]), __ldg(&kn_b[lane * 4u + 1u]));
            s_buf[wid][lane * 4u + 2u] = fmaf(d2 * inv, __ldg(&kn_w[lane * 4u + 2u]), __ldg(&kn_b[lane * 4u + 2u]));
            s_buf[wid][lane * 4u + 3u] = fmaf(d3 * inv, __ldg(&kn_w[lane * 4u + 3u]), __ldg(&kn_b[lane * 4u + 3u]));
            __syncwarp();

            const float ke = s_buf[wid][2u * lane];
            const float ko = s_buf[wid][2u * lane + 1u];
            float s, c;
            glm54_rope_sincos(pos, lane, kQkRopeDim, theta, d_inv_freq, &s, &c);
            const float r0 = fmaf(ke, c, -ko * s);
            const float r1 = fmaf(ko, c,  ke * s);
            __syncwarp();
            s_buf[wid][lane]       = r0;
            s_buf[wid][32u + lane] = r1;
            __syncwarp();

            float v0 = s_buf[wid][lane * 4u + 0u];
            float v1 = s_buf[wid][lane * 4u + 1u];
            float v2 = s_buf[wid][lane * 4u + 2u];
            float v3 = s_buf[wid][lane * 4u + 3u];
            warp_fwht128(v0, v1, v2, v3, lane);

            __nv_bfloat16* dst = k_cache + static_cast<size_t>(pos) * kIndexHeadDim;
            dst[lane * 4u + 0u] = f32_to_bf16_rn_exact(v0);
            dst[lane * 4u + 1u] = f32_to_bf16_rn_exact(v1);
            dst[lane * 4u + 2u] = f32_to_bf16_rn_exact(v2);
            dst[lane * 4u + 3u] = f32_to_bf16_rn_exact(v3);
        }
    }
    BE_PDL_TAIL();
}

/* Grid: (M * 32 + 7) / 8, Block: 256 (8 warps = 8 (m, h) heads/CTA). */
__global__ __launch_bounds__(256, 4)
void k_glm54_indexer_q_rope_hadamard_bf16(
    const float*   __restrict__ q_raw,      /* [M, 32, 128] FP32 */
    const float*   __restrict__ d_inv_freq, /* optional [32] */
    __nv_bfloat16* __restrict__ q_out_bf16, /* [M, 32, 128] BF16 */
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos, float theta)
{
    BE_PDL_ENTRY();
    __shared__ float s_buf[8][128];
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t mh   = blockIdx.x * 8u + wid;

    if (mh < M * kIndexHeads) {
        const uint32_t m   = mh / kIndexHeads;
        const uint32_t pos = (d_start_pos != nullptr ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
        const float* src = q_raw + static_cast<size_t>(mh) * kIndexHeadDim;
        s_buf[wid][lane * 4u + 0u] = __ldg(&src[lane * 4u + 0u]);
        s_buf[wid][lane * 4u + 1u] = __ldg(&src[lane * 4u + 1u]);
        s_buf[wid][lane * 4u + 2u] = __ldg(&src[lane * 4u + 2u]);
        s_buf[wid][lane * 4u + 3u] = __ldg(&src[lane * 4u + 3u]);
        __syncwarp();

        const float qe = s_buf[wid][2u * lane];
        const float qo = s_buf[wid][2u * lane + 1u];
        float s, c;
        glm54_rope_sincos(pos, lane, kQkRopeDim, theta, d_inv_freq, &s, &c);
        const float r0 = fmaf(qe, c, -qo * s);
        const float r1 = fmaf(qo, c,  qe * s);
        __syncwarp();
        s_buf[wid][lane]       = r0;
        s_buf[wid][32u + lane] = r1;
        __syncwarp();

        float v0 = s_buf[wid][lane * 4u + 0u];
        float v1 = s_buf[wid][lane * 4u + 1u];
        float v2 = s_buf[wid][lane * 4u + 2u];
        float v3 = s_buf[wid][lane * 4u + 3u];
        warp_fwht128(v0, v1, v2, v3, lane);

        __nv_bfloat16* dst = q_out_bf16 + static_cast<size_t>(mh) * kIndexHeadDim;
        dst[lane * 4u + 0u] = f32_to_bf16_rn_exact(v0);
        dst[lane * 4u + 1u] = f32_to_bf16_rn_exact(v1);
        dst[lane * 4u + 2u] = f32_to_bf16_rn_exact(v2);
        dst[lane * 4u + 3u] = f32_to_bf16_rn_exact(v3);
    }
    BE_PDL_TAIL();
}

/* Blackwell BF16 Tensor Core Indexer Scoring (m16n8k16, zero LDGSTS, zero spills, strict Law-7 0-ULP!):
 *   scores[m, t] = sum_{h=0..31} (w_proj[m,h] / sqrt(32)) * ReLU(dot(q_idx[m,h], k_cache[t]) / sqrt(128))
 * Grid: dim3((score_stride + 127) / 128, M), Block: 128 (4 warps).
 * NOTE: CTA-uniform early check on total_kv allows safe CUDA Graph launch with fixed grid (max_seq+127)/128! */
__global__ __launch_bounds__(128, 4)
void k_glm54_indexer_scores_tc(
    const __nv_bfloat16* __restrict__ q_idx,       /* [M, 32, 128] BF16 */
    const __nv_bfloat16* __restrict__ k_cache,     /* [cache_cap, 128] BF16 */
    const float*         __restrict__ w_proj,      /* [M, 32] FP32 */
    float*               __restrict__ scores,      /* [M, score_stride] FP32 */
    uint32_t M, uint32_t score_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t pos0 = (d_start_pos != nullptr) ? static_cast<uint32_t>(*d_start_pos) : start_pos;
    const uint32_t total_kv = pos0 + M;
    const uint32_t tile_base0 = blockIdx.x * 128u;

    if (m < M && total_kv > kIndexTopK && tile_base0 < total_kv) {
        const uint32_t q_pos = pos0 + m;
        __shared__ __align__(16) __nv_bfloat16 s_q[32][136];
        __shared__ __align__(16) __nv_bfloat16 s_k[32][136];
        __shared__ float s_w[32];

        const uint4* qsrc = reinterpret_cast<const uint4*>(q_idx + static_cast<size_t>(m) * kIndexHeads * kIndexHeadDim);
        #pragma unroll
        for (uint32_t i = threadIdx.x; i < 512u; i += 128u) {
            const uint32_t qr  = i >> 4u;
            const uint32_t qc8 = i & 15u;
            reinterpret_cast<uint4*>(&s_q[qr][0])[qc8] = load_u4_l1_noalloc(qsrc, i);
        }
        if (threadIdx.x < 32u) {
            s_w[threadIdx.x] = __ldg(&w_proj[static_cast<size_t>(m) * kIndexHeads + threadIdx.x]) * kIndexWeightScale;
        }
        __syncthreads();

        const uint32_t wid  = threadIdx.x >> 5u;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t g    = lane >> 2u;
        const uint32_t t    = lane & 3u;

        #pragma unroll 1
        for (uint32_t rep = 0u; rep < 4u; ++rep) {
            const uint32_t t_tile = tile_base0 + rep * 32u;
            if (t_tile >= total_kv) break;

            #pragma unroll
            for (uint32_t idx = threadIdx.x; idx < 512u; idx += 128u) {
                const uint32_t kr  = idx >> 4u;
                const uint32_t kc8 = idx & 15u;
                const uint32_t kt  = t_tile + kr;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (kt < total_kv) {
                    v = load_u4_l1_noalloc(
                        reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(kt) * kIndexHeadDim), kc8);
                }
                reinterpret_cast<uint4*>(&s_k[kr][0])[kc8] = v;
            }
            __syncthreads();

            const uint32_t my_k0 = t_tile + wid * 8u;
            if (my_k0 < total_kv) {
                float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
                float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const uint32_t ko = ks * 16u;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[wid * 8u + g][ko + t * 2u]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[wid * 8u + g][ko + 8u + t * 2u]);

                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][ko + t * 2u]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8u][ko + t * 2u]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][ko + 8u + t * 2u]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8u][ko + 8u + t * 2u]);
                    mma_m16n8k16_bf16(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0, b1);

                    const uint32_t c0 = *reinterpret_cast<const uint32_t*>(&s_q[16u + g][ko + t * 2u]);
                    const uint32_t c1 = *reinterpret_cast<const uint32_t*>(&s_q[24u + g][ko + t * 2u]);
                    const uint32_t c2 = *reinterpret_cast<const uint32_t*>(&s_q[16u + g][ko + 8u + t * 2u]);
                    const uint32_t c3 = *reinterpret_cast<const uint32_t*>(&s_q[24u + g][ko + 8u + t * 2u]);
                    mma_m16n8k16_bf16(d0b, d1b, d2b, d3b, c0, c1, c2, c3, b0, b1);
                }
#endif
                const float w0 = s_w[g], w1 = s_w[g + 8u], w2 = s_w[16u + g], w3 = s_w[24u + g];
                float se = w0 * fmaxf(d0a * kIndexScale, 0.0f)
                         + w1 * fmaxf(d2a * kIndexScale, 0.0f)
                         + w2 * fmaxf(d0b * kIndexScale, 0.0f)
                         + w3 * fmaxf(d2b * kIndexScale, 0.0f);
                float so = w0 * fmaxf(d1a * kIndexScale, 0.0f)
                         + w1 * fmaxf(d3a * kIndexScale, 0.0f)
                         + w2 * fmaxf(d1b * kIndexScale, 0.0f)
                         + w3 * fmaxf(d3b * kIndexScale, 0.0f);
                #pragma unroll
                for (int mask = 4; mask <= 16; mask <<= 1) {
                    se += __shfl_xor_sync(0xFFFFFFFFu, se, mask);
                    so += __shfl_xor_sync(0xFFFFFFFFu, so, mask);
                }
                if (g == 0u) {
                    const uint32_t k_even = my_k0 + t * 2u;
                    const uint32_t k_odd  = k_even + 1u;
                    if (k_even < total_kv && k_even < score_stride) {
                        scores[static_cast<size_t>(m) * score_stride + k_even] = (k_even <= q_pos) ? se : -1e38f;
                    }
                    if (k_odd < total_kv && k_odd < score_stride) {
                        scores[static_cast<size_t>(m) * score_stride + k_odd]  = (k_odd <= q_pos) ? so : -1e38f;
                    }
                }
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* Exact 4-Pass 8-Bit Radix-Threshold + Deterministic Ascending Stream Compaction Top-2048!
 * Grid: M, Block: 256. Emits strictly ascending positions into topk_out[m, 0..2047] (-1 padded if valid_n < 2048). */
__global__ __launch_bounds__(256, 2)
void k_glm54_indexer_radix_topk2048(
    const float* __restrict__ scores,       /* [M, score_stride] */
    int32_t*     __restrict__ topk_out,     /* [M, 2048] */
    uint32_t M, uint32_t score_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    if (m < M) {
        const uint32_t pos0     = (d_start_pos != nullptr) ? static_cast<uint32_t>(*d_start_pos) : start_pos;
        const uint32_t total_kv = pos0 + M;
        const uint32_t q_pos    = pos0 + m;
        const uint32_t valid_n  = (q_pos + 1u < total_kv) ? (q_pos + 1u) : total_kv;
        int32_t* dst = topk_out + static_cast<size_t>(m) * kIndexTopK;

        if (valid_n <= kIndexTopK) {
            for (uint32_t i = threadIdx.x; i < kIndexTopK; i += 256u) {
                dst[i] = (i < valid_n) ? static_cast<int32_t>(i) : -1;
            }
        } else {
            const float* srow = scores + static_cast<size_t>(m) * score_stride;
            __shared__ uint32_t s_whist[8][256];
            __shared__ uint32_t s_prefix;
            __shared__ int32_t  s_rem;
            __shared__ uint32_t s_warp_cnt[8];
            __shared__ uint32_t s_base_out;
            __shared__ int32_t  s_ties_rem;

            const uint32_t wid  = threadIdx.x >> 5u;
            const uint32_t lane = threadIdx.x & 31u;

            if (threadIdx.x == 0u) {
                s_prefix = 0u;
                s_rem = static_cast<int32_t>(kIndexTopK);
            }
            __syncthreads();

            for (int pass = 0; pass < 4; ++pass) {
                const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
                const uint32_t keep_mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32u - static_cast<uint32_t>(pass * 8)));
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) s_whist[w][threadIdx.x] = 0u;
                __syncthreads();

                const uint32_t pfx = s_prefix;
                for (uint32_t t = threadIdx.x; t < valid_n; t += 256u) {
                    const uint32_t su = glm54_float_to_sortable_u32(__ldg(&srow[t]));
                    if ((su & keep_mask) == pfx) {
                        atomicAdd(&s_whist[wid][(su >> shift) & 0xFFu], 1u);
                    }
                }
                __syncthreads();

                uint32_t btot = 0u;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) btot += s_whist[w][threadIdx.x];
                s_whist[0][threadIdx.x] = btot;
                __syncthreads();

                if (threadIdx.x == 0u) {
                    int32_t rem = s_rem;
                    for (int b = 255; b >= 0; --b) {
                        const int32_t c = static_cast<int32_t>(s_whist[0][b]);
                        if (c >= rem) {
                            s_prefix = pfx | (static_cast<uint32_t>(b) << shift);
                            s_rem = rem;
                            break;
                        }
                        rem -= c;
                    }
                }
                __syncthreads();
            }

            const uint32_t thresh = s_prefix;
            if (threadIdx.x == 0u) {
                s_ties_rem = (s_rem > 0) ? s_rem : 0;
                s_base_out = 0u;
            }
            __syncthreads();

            for (uint32_t base = 0u; base < valid_n; base += 256u) {
                const uint32_t t = base + threadIdx.x;
                bool is_gt = false;
                bool is_eq = false;
                if (t < valid_n) {
                    const uint32_t su = glm54_float_to_sortable_u32(__ldg(&srow[t]));
                    is_gt = (su > thresh);
                    is_eq = (su == thresh);
                }

                const uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
                const uint32_t eq_before = __popc(eq_ballot & ((1u << lane) - 1u));
                if (lane == 0u) s_warp_cnt[wid] = __popc(eq_ballot);
                __syncthreads();
                uint32_t eq_warp_off = 0u;
                for (uint32_t w = 0u; w < wid; ++w) eq_warp_off += s_warp_cnt[w];
                uint32_t eq_chunk_tot = eq_warp_off;
                for (uint32_t w = wid; w < 8u; ++w) eq_chunk_tot += s_warp_cnt[w];

                const int32_t ties_avail = s_ties_rem;
                const bool take = is_gt || (is_eq && static_cast<int32_t>(eq_warp_off + eq_before) < ties_avail);
                __syncthreads();
                if (threadIdx.x == 0u) {
                    const int32_t next_ties = ties_avail - static_cast<int32_t>(eq_chunk_tot);
                    s_ties_rem = (next_ties > 0) ? next_ties : 0;
                }

                const uint32_t tk_ballot = __ballot_sync(0xFFFFFFFFu, take);
                const uint32_t tk_before = __popc(tk_ballot & ((1u << lane) - 1u));
                if (lane == 0u) s_warp_cnt[wid] = __popc(tk_ballot);
                __syncthreads();
                uint32_t tk_warp_off = 0u;
                for (uint32_t w = 0u; w < wid; ++w) tk_warp_off += s_warp_cnt[w];
                uint32_t tk_chunk_tot = tk_warp_off;
                for (uint32_t w = wid; w < 8u; ++w) tk_chunk_tot += s_warp_cnt[w];

                const uint32_t out_pos = s_base_out + tk_warp_off + tk_before;
                if (take && out_pos < kIndexTopK) {
                    dst[out_pos] = static_cast<int32_t>(t);
                }
                __syncthreads();
                if (threadIdx.x == 0u) s_base_out += tk_chunk_tot;
                __syncthreads();
                if (s_base_out >= kIndexTopK) break;
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 6. Unified Dual-Bank SWA-128 + Sparse Top-2048 Absorbed MLA Attention
 *    - Path A (M=1..16 Decode/Verify): Constant-Split Split-KV Online Softmax
 *        * 128 threads/CTA, 4-key SMEM streaming buffer (4.5 KiB SMEM, 0 spills!)
 *        * Strict Law-7 0-ULP invariance (`M=1 == M=2..16`) across all ctx lengths!
 *        * Arbitrary H_loc (supports TP=1/2/3/4 including {22,22,20})!
 *    - Path B (M>=17 Prefill): 16-Head-Grouped 256-Thread Blackwell BF16 Tensor Core
 *        * 8 warps split V[512] into 8x64 -> ONLY 32 accumulators/thread (0 spills!)
 *        * Zero LDGSTS (128-bit streaming load_u4_l1_noalloc), boundary-guarded H_loc!
 * ============================================================================ */

/* Path A Stage 1: Grid = dim3(H_loc, n_splits, M), Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_glm54_mla_dualbank_splitkv_part(
    const float*         __restrict__ q_abs,           /* [M, H_loc, 512] FP32 */
    const float*         __restrict__ q_full,          /* [M, H_loc, q_head_stride] FP32 (rope at +192) */
    const __nv_bfloat16* __restrict__ kv0,             /* [cache_cap, 576] BF16 */
    const __nv_bfloat16* __restrict__ kv_swa,          /* nullable: [swa_ring_cap, 576] OR linear [swa_len, 576] */
    const int32_t*       __restrict__ topk,            /* nullable: [M, 2048] */
    float*               __restrict__ split_o,         /* [M, H_loc, n_splits, 512] FP32 */
    float*               __restrict__ split_m,         /* [M, H_loc, n_splits] FP32 */
    float*               __restrict__ split_l,         /* [M, H_loc, n_splits] FP32 */
    uint32_t M, uint32_t H_loc, uint32_t q_head_stride, uint32_t n_splits,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t swa_window, uint32_t swa_ring_cap, int32_t swa_linear_base)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t m = blockIdx.z;

    if (h < H_loc && s < n_splits && m < M) {
        const uint32_t tid   = threadIdx.x; /* 0..127 */
        const uint32_t pos0  = (d_start_pos != nullptr) ? static_cast<uint32_t>(*d_start_pos) : start_pos;
        const uint32_t q_pos = pos0 + m;

        /* Strict Law-7: bank0_n & bank1_n depend ONLY on q_pos (independent of M!) */
        const bool use_sparse = (topk != nullptr) && ((q_pos + 1u) > kIndexTopK);
        const uint32_t bank0_n = use_sparse ? kIndexTopK : (q_pos + 1u);
        const uint32_t swa_start = (q_pos + 1u > swa_window) ? (q_pos + 1u - swa_window) : 0u;
        const uint32_t bank1_n = (kv_swa != nullptr) ? (q_pos - swa_start + 1u) : 0u;
        const uint32_t total_items = bank0_n + bank1_n;

        const uint32_t chunk = (total_items + n_splits - 1u) / n_splits;
        const uint32_t i_beg = s * chunk;
        const uint32_t i_end = (i_beg + chunk < total_items) ? (i_beg + chunk) : total_items;

        const size_t sp_idx = (static_cast<size_t>(m) * H_loc + h) * n_splits + s;
        float* dst_o = split_o + sp_idx * kKvLoraRank;

        if (i_beg >= i_end) {
            dst_o[tid * 4u + 0u] = 0.0f;
            dst_o[tid * 4u + 1u] = 0.0f;
            dst_o[tid * 4u + 2u] = 0.0f;
            dst_o[tid * 4u + 3u] = 0.0f;
            if (tid == 0u) {
                split_m[sp_idx] = -1e38f;
                split_l[sp_idx] = 0.0f;
            }
        } else {
            __shared__ __align__(16) __nv_bfloat16 s_kv[4][576];
            __shared__ uint8_t s_ok[4];
            __shared__ float   s_wdot[4][4]; /* 4 keys x 4 warps -> 1 single __syncthreads() per 4 keys! */

            const uint32_t wid  = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const size_t mh = static_cast<size_t>(m) * H_loc + h;
            const float* qa = q_abs + mh * kKvLoraRank + tid * 4u;
            const float q0 = qa[0], q1 = qa[1], q2 = qa[2], q3 = qa[3];
            const float qr = (tid < kQkRopeDim)
                ? q_full[mh * q_head_stride + kQkNopeDim + tid]
                : 0.0f;

            const int32_t* tk_row = use_sparse ? (topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;

            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            float m_val = -1e38f;
            float l_val = 0.0f;

            for (uint32_t ib = i_beg; ib < i_end; ib += 4u) {
                const uint32_t ncur = (i_end - ib < 4u) ? (i_end - ib) : 4u;

                /* Cooperative cached 128-bit load of up to 4 KV rows (reused in L1/L2 across 16 heads & M rows!) */
                if (tid < 4u) s_ok[tid] = 0u;
                __syncthreads();

                for (uint32_t r = 0u; r < ncur; ++r) {
                    const uint32_t idx = ib + r;
                    const __nv_bfloat16* row_ptr = nullptr;
                    if (idx < bank0_n) {
                        if (tk_row != nullptr) {
                            const int32_t p = __ldg(&tk_row[idx]);
                            if (p >= 0 && static_cast<uint32_t>(p) <= q_pos) {
                                row_ptr = kv0 + static_cast<size_t>(p) * kKvCompDim;
                            }
                        } else {
                            row_ptr = kv0 + static_cast<size_t>(idx) * kKvCompDim;
                        }
                    } else {
                        const uint32_t p = swa_start + (idx - bank0_n);
                        const uint32_t slot = (swa_linear_base >= 0)
                            ? static_cast<uint32_t>(static_cast<int32_t>(p) - swa_linear_base)
                            : (p % swa_ring_cap);
                        row_ptr = kv_swa + static_cast<size_t>(slot) * kKvCompDim;
                    }
                    if (tid == 0u) s_ok[r] = (row_ptr != nullptr) ? 1u : 0u;
                    if (row_ptr != nullptr && tid < 72u) {
                        reinterpret_cast<uint4*>(&s_kv[r][0])[tid] =
                            __ldg(reinterpret_cast<const uint4*>(row_ptr) + tid);
                    }
                }
                __syncthreads();

                /* Compute all 4 warp-level partial dots & reduce across 4 warps in ONE __syncthreads() (0-ULP identical!) */
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    float part = 0.0f;
                    if (r < ncur && s_ok[r] != 0u) {
                        const __nv_bfloat16* kr = &s_kv[r][0];
                        const float k0 = bf16_to_f32_exact(kr[tid * 4u + 0u]);
                        const float k1 = bf16_to_f32_exact(kr[tid * 4u + 1u]);
                        const float k2 = bf16_to_f32_exact(kr[tid * 4u + 2u]);
                        const float k3 = bf16_to_f32_exact(kr[tid * 4u + 3u]);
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
                    if (r >= ncur || s_ok[r] == 0u) continue;
                    const __nv_bfloat16* kr = &s_kv[r][0];
                    const float k0 = bf16_to_f32_exact(kr[tid * 4u + 0u]);
                    const float k1 = bf16_to_f32_exact(kr[tid * 4u + 1u]);
                    const float k2 = bf16_to_f32_exact(kr[tid * 4u + 2u]);
                    const float k3 = bf16_to_f32_exact(kr[tid * 4u + 3u]);
                    const float score = ((s_wdot[r][0] + s_wdot[r][1]) + (s_wdot[r][2] + s_wdot[r][3])) * kAttnScale;
                    const float new_m = fmaxf(m_val, score);
                    const float alpha = (m_val > -1e37f) ? expf(m_val - new_m) : 0.0f;
                    const float p     = expf(score - new_m);
                    o0 = fmaf(p, k0, o0 * alpha);
                    o1 = fmaf(p, k1, o1 * alpha);
                    o2 = fmaf(p, k2, o2 * alpha);
                    o3 = fmaf(p, k3, o3 * alpha);
                    l_val = fmaf(l_val, alpha, p);
                    m_val = new_m;
                }
                __syncthreads();
            }

            dst_o[tid * 4u + 0u] = o0;
            dst_o[tid * 4u + 1u] = o1;
            dst_o[tid * 4u + 2u] = o2;
            dst_o[tid * 4u + 3u] = o3;
            if (tid == 0u) {
                split_m[sp_idx] = m_val;
                split_l[sp_idx] = l_val;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Path A Stage 2 (Reduce): Grid = dim3(H_loc, M), Block = 128 (4 dims/thread = 512). */
__global__ __launch_bounds__(128, 4)
void k_glm54_mla_dualbank_splitkv_reduce(
    const float* __restrict__ split_o, /* [M, H_loc, n_splits, 512] */
    const float* __restrict__ split_m, /* [M, H_loc, n_splits] */
    const float* __restrict__ split_l, /* [M, H_loc, n_splits] */
    float*       __restrict__ o_lat,   /* [M, H_loc, 512] FP32 */
    uint32_t M, uint32_t H_loc, uint32_t n_splits)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    if (h < H_loc && m < M) {
        const size_t mh = static_cast<size_t>(m) * H_loc + h;
        const size_t sp_base = mh * n_splits;
        float gm = -1e38f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            gm = fmaxf(gm, split_m[sp_base + s]);
        }
        float gl = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float ls = split_l[sp_base + s];
            if (ls <= 0.0f) continue;
            const float w = expf(split_m[sp_base + s] - gm);
            const float* so = split_o + (sp_base + s) * kKvLoraRank + tid * 4u;
            gl = fmaf(ls, w, gl);
            a0 = fmaf(so[0], w, a0);
            a1 = fmaf(so[1], w, a1);
            a2 = fmaf(so[2], w, a2);
            a3 = fmaf(so[3], w, a3);
        }
        const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float* dst = o_lat + mh * kKvLoraRank + tid * 4u;
        dst[0] = a0 * inv;
        dst[1] = a1 * inv;
        dst[2] = a2 * inv;
        dst[3] = a3 * inv;
    }
    BE_PDL_TAIL();
}

/* Path B (M >= 17 Prefill): 16-Head-Grouped 256-Thread Blackwell BF16 Tensor Core Dual-Bank FlashMLA!
 *   - 8 warps/CTA: Q@K^T split 2 col-groups x 4 K-quarters (9 MMAs/warp);
 *                  P@V split 8 x 64 V-cols -> ONLY 32 accumulators/thread (0 spills!)
 *   - Supports arbitrary H_loc (boundary-guarded for TP=3 {22,22,20}), dense or Top-2048, single or Dual-Bank SWA-128!
 *   - Grid: dim3(M, (H_loc + 15) / 16), Block: 256. */
__global__ __launch_bounds__(256, 2)
void k_glm54_mla_dualbank_prefill_tc(
    const float*         __restrict__ q_abs,           /* [M, H_loc, 512] FP32 */
    const float*         __restrict__ q_full,          /* [M, H_loc, q_head_stride] FP32 */
    const __nv_bfloat16* __restrict__ kv0,             /* [cache_cap, 576] BF16 */
    const __nv_bfloat16* __restrict__ kv_swa,          /* nullable: [swa_ring_cap, 576] OR linear */
    const int32_t*       __restrict__ topk,            /* nullable: [M, 2048] */
    float*               __restrict__ o_lat,           /* [M, H_loc, 512] FP32 */
    uint32_t M, uint32_t H_loc, uint32_t q_head_stride,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t swa_window, uint32_t swa_ring_cap, int32_t swa_linear_base)
{
    BE_PDL_ENTRY();
    constexpr uint32_t kStride = 584u; /* 576 + 8 BF16 padding -> 0 bank conflicts */
    constexpr uint32_t kBn     = 16u;

    const uint32_t m  = blockIdx.x;
    const uint32_t h0 = blockIdx.y * 16u;

    if (m < M && h0 < H_loc) {
        const uint32_t bh_cur = (H_loc - h0 < 16u) ? (H_loc - h0) : 16u;
        const uint32_t tid  = threadIdx.x;
        const uint32_t wid  = tid >> 5u; /* 0..7 */
        const uint32_t lane = tid & 31u;
        const uint32_t g    = lane >> 2u; /* 0..7 */
        const uint32_t t    = lane & 3u;  /* 0..3 */

        const uint32_t pos0  = (d_start_pos != nullptr) ? static_cast<uint32_t>(*d_start_pos) : start_pos;
        const uint32_t q_pos = pos0 + m;
        const bool use_sparse = (topk != nullptr) && ((q_pos + 1u) > kIndexTopK);
        const uint32_t bank0_n   = use_sparse ? kIndexTopK : (q_pos + 1u);
        const uint32_t swa_start = (q_pos + 1u > swa_window) ? (q_pos + 1u - swa_window) : 0u;
        const uint32_t bank1_n   = (kv_swa != nullptr) ? (q_pos - swa_start + 1u) : 0u;
        const uint32_t total_items = bank0_n + bank1_n;

        __shared__ __align__(16) __nv_bfloat16 s_q[16][kStride];
        __shared__ __align__(16) __nv_bfloat16 s_kv[kBn][kStride];
        __shared__ float                       s_qpart[4][16][kBn];
        __shared__ __align__(16) __nv_bfloat16 s_p[16][kBn];
        __shared__ float                       s_alpha[16];
        __shared__ float                       s_mmax[16];
        __shared__ float                       s_lsum[16];
        __shared__ int32_t                     s_valid[kBn];

        /* Load Q[bh_cur, 576] F32 -> s_q[16][584] BF16 */
        for (uint32_t idx = tid; idx < 16u * kKvCompDim; idx += 256u) {
            const uint32_t hh = idx / kKvCompDim;
            const uint32_t c  = idx - hh * kKvCompDim;
            __nv_bfloat16 bv = f32_to_bf16_rn_exact(0.0f);
            if (hh < bh_cur) {
                const size_t mh = static_cast<size_t>(m) * H_loc + (h0 + hh);
                const float fv = (c < kKvLoraRank)
                    ? __ldg(&q_abs[mh * kKvLoraRank + c])
                    : __ldg(&q_full[mh * q_head_stride + kQkNopeDim + (c - kKvLoraRank)]);
                bv = f32_to_bf16_rn_exact(fv);
            }
            s_q[hh][c] = bv;
        }
        if (tid < 16u) {
            s_mmax[tid] = -1e38f;
            s_lsum[tid] = 0.0f;
        }
        __syncthreads();

        float o0[8], o1[8], o2[8], o3[8];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f;
        }

        const int32_t* tk_row = use_sparse ? (topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;
        const uint32_t qk_col_grp = wid & 1u;  /* 0 = cols 0..7, 1 = cols 8..15 */
        const uint32_t qk_k_qtr   = wid >> 1u; /* 0..3 -> 9 k-steps each (36 * 16 = 576!) */
        const uint32_t v_base     = wid * 64u; /* 8 warps x 64 cols = 512 V-dims */

        for (uint32_t ib = 0u; ib < total_items; ib += kBn) {
            const uint32_t bn_cur = (total_items - ib < kBn) ? (total_items - ib) : kBn;

            if (tid < kBn) {
                int32_t tag = 0;
                if (tid < bn_cur) {
                    const uint32_t idx = ib + tid;
                    if (idx < bank0_n) {
                        if (tk_row != nullptr) {
                            const int32_t p = __ldg(&tk_row[idx]);
                            if (p >= 0 && static_cast<uint32_t>(p) <= q_pos) tag = p + 1;
                        } else {
                            tag = static_cast<int32_t>(idx) + 1;
                        }
                    } else {
                        const uint32_t p = swa_start + (idx - bank0_n);
                        const uint32_t slot = (swa_linear_base >= 0)
                            ? static_cast<uint32_t>(static_cast<int32_t>(p) - swa_linear_base)
                            : (p % swa_ring_cap);
                        tag = -(static_cast<int32_t>(slot) + 1);
                    }
                }
                s_valid[tid] = tag;
            }
            __syncthreads();

            /* Coalesced streaming load of 16 KV rows [16 x 72 uint4 = 1152 uint4] */
            for (uint32_t idx = tid; idx < kBn * 72u; idx += 256u) {
                const uint32_t r  = idx / 72u;
                const uint32_t c8 = idx - r * 72u;
                const int32_t tag = s_valid[r];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (tag > 0) {
                    v = __ldg(reinterpret_cast<const uint4*>(kv0 + static_cast<size_t>(tag - 1) * kKvCompDim) + c8);
                } else if (tag < 0) {
                    v = __ldg(reinterpret_cast<const uint4*>(kv_swa + static_cast<size_t>(-tag - 1) * kKvCompDim) + c8);
                }
                reinterpret_cast<uint4*>(&s_kv[r][0])[c8] = v;
            }
            __syncthreads();

            /* Phase A: S[16, 16] = Q[16, 576] @ K[16, 576]^T across 2 col-groups x 4 K-quarters */
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const __nv_bfloat16* k_row = &s_kv[qk_col_grp * 8u + g][0];
            const __nv_bfloat16* q_r0  = &s_q[g][0];
            const __nv_bfloat16* q_r8  = &s_q[g + 8u][0];
            const uint32_t ks_beg = qk_k_qtr * 9u;
            const uint32_t ks_end = ks_beg + 9u;
            #pragma unroll 3
            for (uint32_t ks = ks_beg; ks < ks_end; ++ks) {
                const uint32_t ko = ks * 16u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + t * 2u);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + t * 2u);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_r0 + ko + 8u + t * 2u);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_r8 + ko + 8u + t * 2u);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + ko + t * 2u);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + ko + 8u + t * 2u);
                mma_m16n8k16_bf16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
#endif
            const uint32_t col0 = qk_col_grp * 8u + t * 2u;
            const uint32_t col1 = col0 + 1u;
            s_qpart[qk_k_qtr][g][col0]      = sd0;
            s_qpart[qk_k_qtr][g][col1]      = sd1;
            s_qpart[qk_k_qtr][g + 8u][col0] = sd2;
            s_qpart[qk_k_qtr][g + 8u][col1] = sd3;
            __syncthreads();

            /* Phase B: Combine 4 K-quarters + Online Softmax (256 threads = 16 heads x 16 keys!) */
            {
                const uint32_t hh    = tid >> 4u; /* 0..15 */
                const uint32_t k_col = tid & 15u; /* 0..15 */
                const float raw_sum = (s_qpart[0][hh][k_col] + s_qpart[1][hh][k_col])
                                    + (s_qpart[2][hh][k_col] + s_qpart[3][hh][k_col]);
                const float sc = (s_valid[k_col] != 0) ? (raw_sum * kAttnScale) : -1e38f;
                const unsigned hmask = ((lane & 16u) != 0u) ? 0xFFFF0000u : 0x0000FFFFu;
                float tmax = sc;
                tmax = fmaxf(tmax, __shfl_xor_sync(hmask, tmax, 8));
                tmax = fmaxf(tmax, __shfl_xor_sync(hmask, tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor_sync(hmask, tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor_sync(hmask, tmax, 1));
                const float old_m = s_mmax[hh];
                const float new_m = fmaxf(old_m, tmax);
                const float alpha = (old_m > -1e37f) ? expf(old_m - new_m) : 0.0f;
                const float p     = (sc > -1e37f) ? expf(sc - new_m) : 0.0f;
                float tsum = p;
                tsum += __shfl_xor_sync(hmask, tsum, 8);
                tsum += __shfl_xor_sync(hmask, tsum, 4);
                tsum += __shfl_xor_sync(hmask, tsum, 2);
                tsum += __shfl_xor_sync(hmask, tsum, 1);
                s_p[hh][k_col] = f32_to_bf16_rn_exact(p);
                if (k_col == 0u) {
                    s_alpha[hh] = alpha;
                    s_mmax[hh]  = new_m;
                    s_lsum[hh]  = fmaf(s_lsum[hh], alpha, tsum);
                }
            }
            __syncthreads();

            /* Phase C: Rescale O + Accumulate O[16, 512] += P[16, 16] @ V[16, 512] (8 tiles/warp!) */
            const float al0 = s_alpha[g];
            const float al8 = s_alpha[g + 8u];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                o0[nt] *= al0; o1[nt] *= al0;
                o2[nt] *= al8; o3[nt] *= al8;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][t * 2u]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][t * 2u]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][8u + t * 2u]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8u][8u + t * 2u]);
            const uint32_t lr  = lane & 15u;
            const __nv_bfloat16* v_row_ptr = &s_kv[lr][v_base];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                uint32_t vb0, vb1;
                glm54_ldmatrix_x2_trans_bf16(vb0, vb1, v_row_ptr + nt * 8u);
                mma_m16n8k16_bf16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
            }
#endif
            __syncthreads();
        }

        /* Write final normalized FP32 outputs (boundary-guarded for H_loc % 16 != 0!) */
        if (g < bh_cur) {
            const float inv0 = (s_lsum[g] > 0.0f) ? (1.0f / s_lsum[g]) : 0.0f;
            float* dst0 = o_lat + (static_cast<size_t>(m) * H_loc + h0 + g) * kKvLoraRank + v_base;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                dst0[nt * 8u + t * 2u + 0u] = o0[nt] * inv0;
                dst0[nt * 8u + t * 2u + 1u] = o1[nt] * inv0;
            }
        }
        if (g + 8u < bh_cur) {
            const float inv8 = (s_lsum[g + 8u] > 0.0f) ? (1.0f / s_lsum[g + 8u]) : 0.0f;
            float* dst8 = o_lat + (static_cast<size_t>(m) * H_loc + h0 + g + 8u) * kKvLoraRank + v_base;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                dst8[nt * 8u + t * 2u + 0u] = o2[nt] * inv8;
                dst8[nt * 8u + t * 2u + 1u] = o3[nt] * inv8;
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 7. Native GLM-5.4-DFlash2 Drafter Kernels (head_dim=64, 96Q/12KV, conv taps=2
 *    group=16, non-causal SWA-2048, Block-16 Top-16 Extract, 256-Rank Markov!)
 * ============================================================================ */

/* Capture target hidden tap d_x [M, H] into rank-sliced d_taps [M, fc_k_loc] at tap_idx (0..4). */
__global__ __launch_bounds__(256, 4)
void k_glm54_df2_capture_tap_f32(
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
            d_taps[static_cast<size_t>(row) * fc_k_loc + (gcol - col_lo)] = __ldg(&d_x[idx]);
        }
    }
    BE_PDL_TAIL();
}

/* Pre-sublayer grouped dynamic convolution (side = 0, taps = 2, group_size = 16).
 * Grid: dim3((H + 255) / 256, rows), Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_glm54_df2_grouped_conv0_f32(
    const float*         __restrict__ x,     /* [rows, H] */
    const float*         __restrict__ delta, /* [rows, 2, taps, groups] */
    const __nv_bfloat16* __restrict__ base,  /* [2, taps, H] */
    float*               __restrict__ out,   /* [rows, H] */
    uint32_t rows, uint32_t H, uint32_t taps, uint32_t group_size)
{
    BE_PDL_ENTRY();
    const uint32_t ch  = blockIdx.x * 256u + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (ch < H && row < rows) {
        const uint32_t groups = H / group_size;
        const uint32_t grp    = ch / group_size;
        float acc = 0.0f;
        for (uint32_t t = 0u; t < taps && t <= row; ++t) {
            const float xv = __ldg(&x[static_cast<size_t>(row - t) * H + ch]);
            const float bv = bf16_to_f32_exact(__ldg(&base[static_cast<size_t>(t) * H + ch]));
            const float dv = __ldg(&delta[(static_cast<size_t>(row * 2u) * taps + t) * groups + grp]);
            acc = fmaf(bv + dv, xv, acc);
        }
        out[static_cast<size_t>(row) * H + ch] = round_bf16_f32(acc);
    }
    BE_PDL_TAIL();
}

/* Fused Post-sublayer grouped dynamic conv (side = 1) + Residual Add + Optional Next RMSNorm.
 * Uses SMEM s_h[6144] (24 KiB -> 0 local arrays, 0 register spills!).
 * Grid: rows, Block: 256. */
__global__ __launch_bounds__(256, 3)
void k_glm54_df2_conv1_add_rmsnorm_f32(
    float*               __restrict__ h,       /* [rows, D] updated in-place */
    const float*         __restrict__ y,       /* [rows, D] */
    const float*         __restrict__ delta,   /* [rows, 2, taps, groups] nullable */
    const __nv_bfloat16* __restrict__ base,    /* [2, taps, D] nullable */
    const float*         __restrict__ next_w,  /* [D] nullable */
    float*               __restrict__ next_x,  /* [rows, D] nullable */
    uint32_t rows, uint32_t D, uint32_t taps, uint32_t group_size, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row < rows) {
        __shared__ float s_h[kHidden];
        float* hr = h + static_cast<size_t>(row) * D;
        float sq = 0.0f;

        if (base != nullptr && delta != nullptr) {
            const uint32_t groups = D / group_size;
            for (uint32_t ch = threadIdx.x; ch < D; ch += 256u) {
                const uint32_t grp = ch / group_size;
                float acc = 0.0f;
                for (uint32_t t = 0u; t < taps && t <= row; ++t) {
                    const float yv = __ldg(&y[static_cast<size_t>(row - t) * D + ch]);
                    const float bv = bf16_to_f32_exact(__ldg(&base[static_cast<size_t>(taps + t) * D + ch]));
                    const float dv = __ldg(&delta[(static_cast<size_t>(row * 2u + 1u) * taps + t) * groups + grp]);
                    acc = fmaf(bv + dv, yv, acc);
                }
                const float ybf  = round_bf16_f32(acc);
                const float hnew = round_bf16_f32(hr[ch] + ybf);
                hr[ch] = hnew;
                if (D <= kHidden) s_h[ch] = hnew;
                sq = fmaf(hnew, hnew, sq);
            }
        } else {
            const float* yr = y + static_cast<size_t>(row) * D;
            for (uint32_t ch = threadIdx.x; ch < D; ch += 256u) {
                const float hnew = round_bf16_f32(hr[ch] + __ldg(&yr[ch]));
                hr[ch] = hnew;
                if (D <= kHidden) s_h[ch] = hnew;
                sq = fmaf(hnew, hnew, sq);
            }
        }

        if (next_w != nullptr && next_x != nullptr) {
            const float tot_sq = glm54_block_sum_256(sq);
            const float inv = rsqrtf(tot_sq / static_cast<float>(D) + eps);
            float* nr = next_x + static_cast<size_t>(row) * D;
            for (uint32_t ch = threadIdx.x; ch < D; ch += 256u) {
                const float hv = (D <= kHidden) ? s_h[ch] : hr[ch];
                nr[ch] = round_bf16_f32(round_bf16_f32(hv * inv) * __ldg(&next_w[ch]));
            }
        }
    }
    BE_PDL_TAIL();
}

/* Per-Head Q/K RMSNorm (head_dim=64, eps=1e-5) + Standard Rotate-Half RoPE (theta=8e6) + Circular Ring BF16 KV Store.
 * When q_heads == 0 (d_q == nullptr), acts as commit_taps KV-only kernel!
 * Grid: dim3(q_heads + kv_heads, M), Block: 32 (1 warp = 1 head, 2 dims/lane: lane and lane+32). */
__global__ __launch_bounds__(32, 8)
void k_glm54_df2_qknorm_rope_kv_ring_d64(
    float*         __restrict__ d_q,        /* nullable: [M, QH, 64] FP32 */
    const float*   __restrict__ d_k,        /* [M, KVH, 64] FP32 */
    const float*   __restrict__ d_v,        /* [M, KVH, 64] FP32 */
    const float*   __restrict__ d_q_norm,   /* nullable: [64] FP32 */
    const float*   __restrict__ d_k_norm,   /* [64] FP32 */
    const float*   __restrict__ d_inv_freq, /* optional [32] FP32 */
    __nv_bfloat16* __restrict__ k_cache,    /* [KVH, kv_cap, 64] BF16 */
    __nv_bfloat16* __restrict__ v_cache,    /* [KVH, kv_cap, 64] BF16 */
    uint32_t M, uint32_t q_heads, uint32_t kv_heads, uint32_t kv_cap,
    uint32_t start_pos, const uint32_t* __restrict__ d_start_pos,
    float eps, float theta)
{
    BE_PDL_ENTRY();
    const uint32_t h_idx = blockIdx.x;
    const uint32_t m     = blockIdx.y;
    const uint32_t lane  = threadIdx.x;

    if (m < M && h_idx < q_heads + kv_heads) {
        const uint32_t pos = (d_start_pos != nullptr ? *d_start_pos : start_pos) + m;
        float s, c;
        glm54_rope_sincos(pos, lane, kDf2HeadDim, theta, d_inv_freq, &s, &c);

        if (h_idx < q_heads) {
            if (d_q != nullptr) {
                float* qp = d_q + (static_cast<size_t>(m) * q_heads + h_idx) * kDf2HeadDim;
                float x0 = qp[lane];
                float x1 = qp[lane + 32u];
                const float sq = warp_reduce_sum(fmaf(x0, x0, x1 * x1));
                const float inv = rsqrtf(sq * (1.0f / static_cast<float>(kDf2HeadDim)) + eps);
                if (d_q_norm != nullptr) {
                    x0 *= inv * __ldg(&d_q_norm[lane]);
                    x1 *= inv * __ldg(&d_q_norm[lane + 32u]);
                } else {
                    x0 *= inv;
                    x1 *= inv;
                }
                qp[lane]       = fmaf(x0, c, -x1 * s);
                qp[lane + 32u] = fmaf(x1, c,  x0 * s);
            }
        } else {
            const uint32_t kh = h_idx - q_heads;
            const size_t kbase = (static_cast<size_t>(m) * kv_heads + kh) * kDf2HeadDim;
            float k0 = __ldg(&d_k[kbase + lane]);
            float k1 = __ldg(&d_k[kbase + lane + 32u]);
            const float sq = warp_reduce_sum(fmaf(k0, k0, k1 * k1));
            const float inv = rsqrtf(sq * (1.0f / static_cast<float>(kDf2HeadDim)) + eps);
            if (d_k_norm != nullptr) {
                k0 *= inv * __ldg(&d_k_norm[lane]);
                k1 *= inv * __ldg(&d_k_norm[lane + 32u]);
            } else {
                k0 *= inv;
                k1 *= inv;
            }
            const uint32_t ring_slot = pos % kv_cap;
            const size_t dst = (static_cast<size_t>(kh) * kv_cap + ring_slot) * kDf2HeadDim;
            k_cache[dst + lane]       = f32_to_bf16_rn_exact(fmaf(k0, c, -k1 * s));
            k_cache[dst + lane + 32u] = f32_to_bf16_rn_exact(fmaf(k1, c,  k0 * s));
            v_cache[dst + lane]       = f32_to_bf16_rn_exact(__ldg(&d_v[kbase + lane]));
            v_cache[dst + lane + 32u] = f32_to_bf16_rn_exact(__ldg(&d_v[kbase + lane + 32u]));
        }
    }
    BE_PDL_TAIL();
}

/* Non-Causal SWA-2048 Split-KV GQA Attention (head_dim=64, 96Q/12KV -> GQA-8, scale=0.125f).
 * Every draft row r in [0..rows) attends to [max(0, kv_len + r - window) .. kv_len + rows).
 * Grid: (rows * q_heads * splits + 3) / 4, Block: 128 (4 warps). */
__global__ __launch_bounds__(128, 4)
void k_glm54_df2_noncausal_swa_gqa_d64_part(
    const float*         __restrict__ q,          /* [rows, QH, 64] FP32 */
    const __nv_bfloat16* __restrict__ k_cache,    /* [KVH, kv_cap, 64] BF16 */
    const __nv_bfloat16* __restrict__ v_cache,    /* [KVH, kv_cap, 64] BF16 */
    float*               __restrict__ split_buf,  /* nullable when splits==1: [rows * QH * splits * 66] */
    float*               __restrict__ out_direct, /* nullable when splits>1:  [rows, QH, 64] FP32 */
    uint32_t rows, uint32_t q_heads, uint32_t kv_heads, uint32_t kv_cap,
    uint32_t window, uint32_t splits,
    uint32_t kv_len_host, const uint32_t* __restrict__ d_kv_len)
{
    BE_PDL_ENTRY();
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t task = blockIdx.x * 4u + wid;
    const uint32_t n_rq = rows * q_heads;

    if (task < n_rq * splits) {
        const uint32_t sp  = task % splits;
        const uint32_t rq  = task / splits;
        const uint32_t row = rq / q_heads;
        const uint32_t qh  = rq - row * q_heads;
        const uint32_t gqa = q_heads / kv_heads;
        const uint32_t kh  = qh / gqa;

        const uint32_t kv_len = (d_kv_len != nullptr) ? *d_kv_len : kv_len_host;
        const uint32_t q_pos  = kv_len + row;
        const uint32_t k_beg  = (q_pos > window) ? (q_pos - window) : 0u;
        const uint32_t k_end  = kv_len + rows;
        const uint32_t k_cnt  = (k_end > k_beg) ? (k_end - k_beg) : 0u;
        const uint32_t chunk  = (k_cnt + splits - 1u) / splits;
        const uint32_t my_beg = k_beg + sp * chunk;
        const uint32_t my_end = (my_beg + chunk < k_end) ? (my_beg + chunk) : k_end;

        const float* qp = q + static_cast<size_t>(rq) * kDf2HeadDim;
        const float q0 = qp[lane];
        const float q1 = qp[lane + 32u];
        constexpr float kScale = 0.125f; /* 1 / sqrt(64) */

        const __nv_bfloat16* kb = k_cache + static_cast<size_t>(kh) * kv_cap * kDf2HeadDim;
        const __nv_bfloat16* vb = v_cache + static_cast<size_t>(kh) * kv_cap * kDf2HeadDim;

        float m_val = -1e38f;
        float l_val = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;

        for (uint32_t kp = my_beg; kp < my_end; ++kp) {
            const uint32_t slot = kp % kv_cap;
            const size_t off = static_cast<size_t>(slot) * kDf2HeadDim;
            const float k0 = bf16_to_f32_exact(__ldg(&kb[off + lane]));
            const float k1 = bf16_to_f32_exact(__ldg(&kb[off + lane + 32u]));
            const float sc = warp_reduce_sum(fmaf(q0, k0, q1 * k1)) * kScale;
            const float new_m = fmaxf(m_val, sc);
            const float alpha = (m_val > -1e37f) ? expf(m_val - new_m) : 0.0f;
            const float p     = expf(sc - new_m);
            const float v0 = bf16_to_f32_exact(__ldg(&vb[off + lane]));
            const float v1 = bf16_to_f32_exact(__ldg(&vb[off + lane + 32u]));
            o0 = fmaf(p, v0, o0 * alpha);
            o1 = fmaf(p, v1, o1 * alpha);
            l_val = fmaf(l_val, alpha, p);
            m_val = new_m;
        }

        if (splits == 1u && out_direct != nullptr) {
            const float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            float* dp = out_direct + static_cast<size_t>(rq) * kDf2HeadDim;
            dp[lane]       = o0 * inv;
            dp[lane + 32u] = o1 * inv;
        } else {
            float* dst = split_buf + (static_cast<size_t>(rq) * splits + sp) * 66ULL;
            dst[lane]       = o0;
            dst[lane + 32u] = o1;
            if (lane == 0u) {
                dst[64] = m_val;
                dst[65] = l_val;
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 4)
void k_glm54_df2_noncausal_swa_gqa_d64_reduce(
    const float* __restrict__ split_buf, /* [n_rq, splits, 66] */
    float*       __restrict__ out_f32,   /* [n_rq, 64] FP32 */
    uint32_t n_rq, uint32_t splits)
{
    BE_PDL_ENTRY();
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rq   = blockIdx.x * 4u + wid;

    if (rq < n_rq) {
        const float* base = split_buf + static_cast<size_t>(rq) * splits * 66ULL;
        float gm = -1e38f;
        for (uint32_t s = 0u; s < splits; ++s) gm = fmaxf(gm, base[s * 66u + 64u]);
        float gl = 0.0f, a0 = 0.0f, a1 = 0.0f;
        for (uint32_t s = 0u; s < splits; ++s) {
            const float* sp = base + s * 66u;
            const float ls = sp[65];
            if (ls <= 0.0f) continue;
            const float w = expf(sp[64] - gm);
            gl = fmaf(ls, w, gl);
            a0 = fmaf(sp[lane],       w, a0);
            a1 = fmaf(sp[lane + 32u], w, a1);
        }
        const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float* dp = out_f32 + static_cast<size_t>(rq) * kDf2HeadDim;
        dp[lane]       = a0 * inv;
        dp[lane + 32u] = a1 * inv;
    }
    BE_PDL_TAIL();
}

/* Extract Local Top-16 (logit, global_id) per draft row from FP32 logits [depth, vocab_loc].
 * Supports BOTH replicated (b16_ws <= 1) AND Block-16 cyclic TP=2/3/4 sharded lm_head!
 * Grid: depth, Block: 256. */
__global__ __launch_bounds__(256, 2)
void k_glm54_df2_extract_top16_b16(
    const float*   __restrict__ logits,    /* [depth, vocab_loc] */
    Glm54TopKCand* __restrict__ top16_out, /* [depth, 16] */
    uint32_t depth, uint32_t vocab_loc, uint32_t b16_rank, uint32_t b16_ws)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row < depth) {
        const float* lr = logits + static_cast<size_t>(row) * vocab_loc;
        float   t0 = -1e30f, t1 = -1e30f;
        int32_t i0 = -1,     i1 = -1;
        for (uint32_t i = threadIdx.x; i < vocab_loc; i += 256u) {
            const float lv = __ldg(&lr[i]);
            const int32_t gid = (b16_ws > 1u)
                ? static_cast<int32_t>((((i >> 4u) * b16_ws + b16_rank) << 4u) + (i & 15u))
                : static_cast<int32_t>(i);
            if (lv > t0 || (lv == t0 && (i0 < 0 || gid < i0))) {
                t1 = t0; i1 = i0;
                t0 = lv; i0 = gid;
            } else if (lv > t1 || (lv == t1 && (i1 < 0 || gid < i1))) {
                t1 = lv; i1 = gid;
            }
        }
        __shared__ float   c_val[512];
        __shared__ int32_t c_id[512];
        __shared__ float   s_val[256];
        __shared__ int32_t s_pos[256];
        c_val[threadIdx.x]        = t0; c_id[threadIdx.x]        = i0;
        c_val[threadIdx.x + 256u] = t1; c_id[threadIdx.x + 256u] = i1;
        __syncthreads();

        for (uint32_t k = 0u; k < kDf2SelTopK; ++k) {
            float   bv = c_val[threadIdx.x];
            int32_t bp = static_cast<int32_t>(threadIdx.x);
            const float   v2 = c_val[threadIdx.x + 256u];
            const int32_t p2 = static_cast<int32_t>(threadIdx.x + 256u);
            if (v2 > bv || (v2 == bv && c_id[p2] >= 0 && (c_id[bp] < 0 || c_id[p2] < c_id[bp]))) {
                bv = v2; bp = p2;
            }
            s_val[threadIdx.x] = bv;
            s_pos[threadIdx.x] = bp;
            __syncthreads();

            for (uint32_t st = 128u; st > 0u; st >>= 1u) {
                if (threadIdx.x < st) {
                    const float   va = s_val[threadIdx.x],      vb = s_val[threadIdx.x + st];
                    const int32_t pa = s_pos[threadIdx.x],      pb = s_pos[threadIdx.x + st];
                    if (vb > va || (vb == va && c_id[pb] >= 0 && (c_id[pa] < 0 || c_id[pb] < c_id[pa]))) {
                        s_val[threadIdx.x] = vb;
                        s_pos[threadIdx.x] = pb;
                    }
                }
                __syncthreads();
            }
            if (threadIdx.x == 0u) {
                const int32_t pos = s_pos[0];
                top16_out[row * kDf2SelTopK + k] = Glm54TopKCand{ c_val[pos], c_id[pos] };
                c_val[pos] = -1e30f;
                c_id[pos]  = -1;
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* Merge [W, depth, 16] gathered Top-16 candidates across TP=2/3/4 into global [depth, 16].
 * Grid: depth, Block: 64. */
__global__ __launch_bounds__(64, 2)
void k_glm54_df2_merge_top16_tp(
    const Glm54TopKCand* __restrict__ all_cands, /* [W, depth, 16] */
    Glm54TopKCand*       __restrict__ out,       /* [depth, 16] */
    uint32_t depth, uint32_t W)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.x;
    if (row < depth) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t n_tot = W * kDf2SelTopK;
        __shared__ float   s_v[64];
        __shared__ int32_t s_id[64];
        if (tid < n_tot) {
            const uint32_t r = tid >> 4u;
            const uint32_t k = tid & 15u;
            const Glm54TopKCand c = all_cands[(r * depth + row) * kDf2SelTopK + k];
            s_v[tid]  = c.val;
            s_id[tid] = c.id;
        } else {
            s_v[tid]  = -1e30f;
            s_id[tid] = -1;
        }
        __syncthreads();

        if (tid == 0u) {
            for (uint32_t k = 0u; k < kDf2SelTopK; ++k) {
                int32_t best = -1;
                float   bv   = -1e30f;
                int32_t bi   = 0x7FFFFFFF;
                for (uint32_t j = 0u; j < n_tot; ++j) {
                    if (s_id[j] >= 0 && (best < 0 || s_v[j] > bv || (s_v[j] == bv && s_id[j] < bi))) {
                        best = static_cast<int32_t>(j);
                        bv = s_v[j];
                        bi = s_id[j];
                    }
                }
                if (best >= 0) {
                    out[row * kDf2SelTopK + k] = Glm54TopKCand{ bv, bi };
                    s_v[best]  = -1e30f;
                    s_id[best] = -1;
                } else {
                    out[row * kDf2SelTopK + k] = Glm54TopKCand{ -1e30f, -1 };
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Single-block GPU 256-Rank Markov Chain Selector (GLM-5.4-DFlash2).
 * Grid: 1, Block: 256 (8 warps x 2 passes = 16 candidates evaluated in parallel per draft position). */
__global__ __launch_bounds__(256, 2)
void k_glm54_df2_markov_select(
    const Glm54TopKCand* __restrict__ top16,       /* [depth, 16] */
    const float*         __restrict__ sel_h,       /* nullable: [depth, rank] FP32 */
    const __nv_bfloat16* __restrict__ pred_cb,     /* nullable: [V, rank] BF16 */
    const __nv_bfloat16* __restrict__ succ_cb,     /* nullable: [V, rank] BF16 */
    int32_t anchor_id, const int32_t* __restrict__ d_anchor_id,
    uint32_t depth, uint32_t sel_rank, uint32_t sel_top_k,
    int32_t* __restrict__ out_ids,                 /* [depth] */
    float*   __restrict__ out_probs = nullptr)     /* nullable: [depth] */
{
    BE_PDL_ENTRY();
    __shared__ float   s_scores[16];
    __shared__ int32_t s_cids[16];
    __shared__ float   s_ph[kDf2SelRank];
    __shared__ int32_t s_prev;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5u;
    const uint32_t eff_k = (sel_top_k < kDf2SelTopK) ? sel_top_k : kDf2SelTopK;
    const bool has_markov = (sel_h != nullptr && pred_cb != nullptr && succ_cb != nullptr &&
                             sel_rank > 0u && sel_rank <= kDf2SelRank);

    if (tid == 0u) {
        s_prev = (d_anchor_id != nullptr) ? *d_anchor_id : anchor_id;
    }
    __syncthreads();

    for (uint32_t row = 0u; row < depth; ++row) {
        const int32_t prev = s_prev;
        if (has_markov && tid < sel_rank) {
            const float pv = (prev >= 0) ? bf16_to_f32_exact(__ldg(&pred_cb[static_cast<size_t>(prev) * sel_rank + tid])) : 0.0f;
            const float hv = __ldg(&sel_h[static_cast<size_t>(row) * sel_rank + tid]);
            s_ph[tid] = pv * hv;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t k = wid + pass * 8u;
            if (k < eff_k) {
                const Glm54TopKCand cand = top16[row * kDf2SelTopK + k];
                float edge = 0.0f;
                if (has_markov && cand.id >= 0) {
                    const __nv_bfloat16* sc = succ_cb + static_cast<size_t>(cand.id) * sel_rank;
                    float sum = 0.0f;
                    for (uint32_t r = lane; r < sel_rank; r += 32u) {
                        sum = fmaf(s_ph[r], bf16_to_f32_exact(__ldg(&sc[r])), sum);
                    }
                    edge = warp_reduce_sum(sum);
                }
                if (lane == 0u) {
                    s_scores[k] = cand.val + edge;
                    s_cids[k]   = cand.id;
                }
            } else if (lane == 0u) {
                s_scores[k] = -1e30f;
                s_cids[k]   = -1;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float   best_s  = -1e30f;
            int32_t best_id = 0;
            bool    found   = false;
            for (uint32_t k = 0u; k < eff_k; ++k) {
                const int32_t cid = s_cids[k];
                const float   sc  = s_scores[k];
                if (cid < 0) continue;
                if (!found || sc > best_s || (sc == best_s && cid < best_id)) {
                    found   = true;
                    best_s  = sc;
                    best_id = cid;
                }
            }
            out_ids[row] = best_id;
            if (out_probs != nullptr) {
                float z = 0.0f;
                for (uint32_t k = 0u; k < eff_k; ++k) {
                    if (s_cids[k] >= 0) z += expf(s_scores[k] - best_s);
                }
                out_probs[row] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            }
            s_prev = best_id;
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 8. SwiGLU & BF16 3D MoE Fallback Kernels (Zero-Spill, Streaming Loads)
 * ============================================================================ */

__global__ __launch_bounds__(256, 4)
void k_glm54_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    uint32_t M, uint32_t inter)
{
    BE_PDL_ENTRY();
    const uint32_t row = blockIdx.y;
    const uint32_t j   = blockIdx.x * 256u + threadIdx.x;
    if (row < M && j < inter) {
        const size_t idx = static_cast<size_t>(row) * inter + j;
        out[idx] = silu_f32(__ldg(&gate[idx])) * __ldg(&up[idx]);
    }
    BE_PDL_TAIL();
}

/* Fallback 3D BF16 MoE Gate+Up+SwiGLU (for unquantized BF16 MoE checkpoints / MTP Layer 78).
 * Grid: dim3((I_loc + 3) / 4, M * top_k), Block: 128. */
__global__ __launch_bounds__(128, 4)
void k_glm54_bf16_moe3d_gu_act(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const int32_t*       __restrict__ top_ids, /* [M, top_k] */
    const float*         __restrict__ x_in,    /* [M, K] */
    float*               __restrict__ act_out, /* [M, top_k, I_loc] */
    uint32_t M, uint32_t top_k, uint32_t E_loc, uint32_t I_loc, uint32_t K,
    uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t ms   = blockIdx.y;

    if (row < I_loc && ms < M * top_k) {
        const int32_t gid = top_ids[ms];
        if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) {
            if (lane == 0u) act_out[static_cast<size_t>(ms) * I_loc + row] = 0.0f;
        } else {
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            if (le >= E_loc) {
                if (lane == 0u) act_out[static_cast<size_t>(ms) * I_loc + row] = 0.0f;
            } else {
                const uint32_t m = ms / top_k;
                const float* xr  = x_in + static_cast<size_t>(m) * K;
                const size_t er  = static_cast<size_t>(le) * I_loc + row;
                const __nv_bfloat16* wg = w_gate + er * K;
                const __nv_bfloat16* wu = w_up   + er * K;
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
                        const uint4 gv = load_u4_l1_noalloc(wg4, i);
                        const uint4 uv = load_u4_l1_noalloc(wu4, i);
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
                        ag = fmaf(bf16_to_f32_exact(__ldg(&wg[c])), xv, ag);
                        au = fmaf(bf16_to_f32_exact(__ldg(&wu[c])), xv, au);
                    }
                }
                ag = warp_reduce_sum(ag);
                au = warp_reduce_sum(au);
                if (lane == 0u) {
                    act_out[static_cast<size_t>(ms) * I_loc + row] = silu_f32(ag) * au;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fallback 3D BF16 MoE Down + Weighted Combine. Grid: dim3((H + 3) / 4, M), Block: 128. */
__global__ __launch_bounds__(128, 4)
void k_glm54_bf16_moe3d_down_combine(
    const __nv_bfloat16* __restrict__ w_down,  /* [E_loc, H, I_loc] */
    const int32_t*       __restrict__ top_ids, /* [M, top_k] */
    const float*         __restrict__ top_w,   /* [M, top_k] */
    const float*         __restrict__ act_in,  /* [M, top_k, I_loc] */
    float*               __restrict__ y_out,   /* [M, H] */
    uint32_t M, uint32_t top_k, uint32_t E_loc, uint32_t H, uint32_t I_loc,
    uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;

    if (row < H && m < M) {
        const size_t m_base = static_cast<size_t>(m) * top_k;
        const bool vec8 = ((I_loc & 7u) == 0u);
        float tot = 0.0f;

        for (uint32_t slot = 0u; slot < top_k; ++slot) {
            const size_t ms   = m_base + slot;
            const int32_t gid = top_ids[ms];
            if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
            const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
            if (le >= E_loc) continue;

            const float* ar = act_in + ms * I_loc;
            const __nv_bfloat16* wd = w_down + (static_cast<size_t>(le) * H + row) * I_loc;
            float acc = 0.0f;
            if (vec8 && ((reinterpret_cast<uintptr_t>(wd) & 15ULL) == 0ULL) &&
                        ((reinterpret_cast<uintptr_t>(ar) & 15ULL) == 0ULL)) {
                const uint32_t k8 = I_loc >> 3u;
                const uint4* wd4 = reinterpret_cast<const uint4*>(wd);
                const float4* a4 = reinterpret_cast<const float4*>(ar);
                for (uint32_t i = lane; i < k8; i += 32u) {
                    const uint4 dv = load_u4_l1_noalloc(wd4, i);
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
                    acc = fmaf(bf16_to_f32_exact(__ldg(&wd[c])), ar[c], acc);
                }
            }
            const float dot = warp_reduce_sum(acc);
            if (lane == 0u) tot = fmaf(dot, top_w[ms], tot);
        }
        if (lane == 0u) y_out[static_cast<size_t>(m) * H + row] = tot;
    }
    BE_PDL_TAIL();
}

static __device__ __forceinline__ float glm54_ue8m0_to_f32(uint8_t b) {
    if (b == 255u) return 0.0f;
    if (b == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(b) << 23u);
}

/* OCP MXFP8 embedding gather (for MXFP8 embedding tables). Grid: dim3((H+255)/256, M), Block: 256. */
__global__ __launch_bounds__(256, 4)
void k_glm54_embed_mxfp8(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ ue8m0_scales,
    const int32_t* __restrict__ ids,
    float*         __restrict__ out,
    uint32_t M, uint32_t H, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (m < M && c < H) {
        const size_t tok = static_cast<size_t>(ids[m]);
        const uint32_t gpr = H >> 5u;
        const float sc = glm54_ue8m0_to_f32(__ldg(&ue8m0_scales[tok * gpr + (c >> 5u)]));
        const float v  = fp8_e4m3_to_f32(__ldg(&w_fp8[tok * H + c]));
        out[static_cast<size_t>(m) * H + c] = v * sc * scale;
    }
    BE_PDL_TAIL();
}

/* On-GPU Repack of FP8 Block-128 [N, K] + F32 block scales [ceil(N/blk_n), ceil(K/blk_k)]
 * into OCP MXFP8 (F8_E4M3 [N, K] + UE8M0 [N, K/32], group=32) for native MOE3D_MXFP8 execution!
 * 1 warp = 1 group of 32 columns. Grid: (N * (K/32) + 3) / 4, Block: 128. */
__global__ __launch_bounds__(128, 4)
void k_glm54_repack_fp8_blk128_to_mxfp8(
    const uint8_t* __restrict__ src_fp8,    /* [N, K] F8_E4M3 */
    const float*   __restrict__ src_scale,  /* [sn, sk] FP32 */
    uint8_t*       __restrict__ dst_fp8,    /* [N, K] F8_E4M3 */
    uint8_t*       __restrict__ dst_ue8m0,  /* [N, K/32] UE8M0 */
    uint32_t N, uint32_t K, uint32_t blk_n, uint32_t blk_k, uint32_t sk)
{
    BE_PDL_ENTRY();
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp_global = blockIdx.x * 4u + wid;
    const uint32_t gpr = K >> 5u;

    if (grp_global < N * gpr) {
        const uint32_t r = grp_global / gpr;
        const uint32_t g = grp_global - r * gpr;
        const uint32_t c = (g << 5u) + lane;
        const float sc_blk = __ldg(&src_scale[static_cast<size_t>(r / blk_n) * sk + (c / blk_k)]);
        const float val    = fp8_e4m3_to_f32(__ldg(&src_fp8[static_cast<size_t>(r) * K + c])) * sc_blk;

        const float amax = warp_reduce_max(fabsf(val));
        uint8_t exp_u8 = 0u;
        float inv_sc = 0.0f;
        if (amax > 0.0f) {
            /* Choose smallest power-of-2 scale 2^(e-127) such that amax / scale <= 448.0f */
            const float needed = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(needed);
            int32_t e = static_cast<int32_t>((bits >> 23u) & 0xFFu);
            if ((bits & 0x007FFFFFu) != 0u) e += 1;
            if (e < 1)   e = 1;
            if (e > 254) e = 254;
            exp_u8 = static_cast<uint8_t>(e);
            const float sc_mxfp8 = __uint_as_float(static_cast<uint32_t>(e) << 23u);
            inv_sc = 1.0f / sc_mxfp8;
        } else {
            exp_u8 = 127u;
            inv_sc = 1.0f;
        }
        const float q = fminf(fmaxf(val * inv_sc, -448.0f), 448.0f);
        dst_fp8[static_cast<size_t>(r) * K + c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0u) {
            dst_ue8m0[grp_global] = exp_u8;
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 8b. 128-Bit Coalesced Bank-Free Shared-X BF12 & BF16 Linear / Fused Kernels
 *     (M = 1..16 Decode & SpecDec Verify: Strict Law-7 0-ULP, 0 Spills, PDL!)
 * ============================================================================ */

/* Zero-Bank-Conflict 128-bit Streaming MAT_BF12 Linear (supports strided x_col_off & ACCUM +=!).
 *   - 8 warps/CTA = 8 output rows/CTA; bank-free s_x[BM][288] (swz = i + ((i>>5)<<2))
 *   - 100% coalesced 128-bit loads into s_w[8][96] (gcd(3, 32) == 1 -> 0 bank conflicts!)
 *   - Requirements: (K & 127u) == 0u (covers ALL GLM-5.4 TP=1/2/3/4 shapes including K=640!).
 *   - Identical FP32 accumulation across BM=1, 8, 16 -> guaranteed 0-ULP Law-7 SpecDec parity! */
template <int BM, bool ACCUM>
__global__ __launch_bounds__(256, (BM == 1 ? 4 : (BM <= 8 ? 3 : 2)))
void k_glm54_bf12_linear_bm(
    const uint32_t* __restrict__ w12,
    const float*    __restrict__ bias,
    const float*    __restrict__ x,
    float*          __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t x_stride, uint32_t x_col_off)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(BM);

    if (m0 < M) {
        __shared__ __align__(16) float    s_x[BM][288];
        __shared__ __align__(16) uint32_t s_w[8][96];

        const uint32_t row_words = (K >> 3u) * 3u;
        const uint32_t* wr = (row < N) ? (w12 + static_cast<size_t>(row) * row_words) : w12;
        const uint32_t sx_dst = tid + ((tid >> 5u) << 2u);
        const uint32_t xoff   = (lane << 3u) + ((lane >> 2u) << 2u);

        float acc[BM];
        #pragma unroll
        for (int mb = 0; mb < BM; ++mb) acc[mb] = 0.0f;

        for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
            const uint32_t rem_k = (K - k0 < 256u) ? (K - k0) : 256u;
            #pragma unroll
            for (int mb = 0; mb < BM; ++mb) {
                const uint32_t gm = m0 + static_cast<uint32_t>(mb);
                s_x[mb][sx_dst] = (gm < M && tid < rem_k)
                    ? __ldg(&x[static_cast<size_t>(gm) * x_stride + x_col_off + k0 + tid])
                    : 0.0f;
            }
            __syncthreads();

            if (row < N) {
                const uint32_t rem_g  = rem_k >> 3u;
                const uint32_t rem_u4 = (rem_g * 3u) >> 2u;
                if (lane < rem_u4) {
                    reinterpret_cast<uint4*>(&s_w[warp][0])[lane] =
                        load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr + (k0 >> 3u) * 3u), lane);
                }
                __syncwarp();
                if (lane < rem_g) {
                    const uint32_t w0 = s_w[warp][lane * 3u + 0u];
                    const uint32_t w1 = s_w[warp][lane * 3u + 1u];
                    const uint32_t w2 = s_w[warp][lane * 3u + 2u];
                    {
                        const float f0 = unpack_bf12_to_f32(w0);
                        const float f1 = unpack_bf12_to_f32(w0 >> 12u);
                        const float f2 = unpack_bf12_to_f32((w0 >> 24u) | ((w1 & 0xFu) << 8u));
                        const float f3 = unpack_bf12_to_f32(w1 >> 4u);
                        #pragma unroll
                        for (int mb = 0; mb < BM; ++mb) {
                            const float4 x0 = *reinterpret_cast<const float4*>(&s_x[mb][xoff]);
                            acc[mb] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w, acc[mb]))));
                        }
                    }
                    {
                        const float f4 = unpack_bf12_to_f32(w1 >> 16u);
                        const float f5 = unpack_bf12_to_f32((w1 >> 28u) | ((w2 & 0xFFu) << 4u));
                        const float f6 = unpack_bf12_to_f32(w2 >> 8u);
                        const float f7 = unpack_bf12_to_f32(w2 >> 20u);
                        #pragma unroll
                        for (int mb = 0; mb < BM; ++mb) {
                            const float4 x1 = *reinterpret_cast<const float4*>(&s_x[mb][xoff + 4u]);
                            acc[mb] = fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, acc[mb]))));
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (row < N) {
            const float bv = (bias != nullptr) ? __ldg(&bias[row]) : 0.0f;
            #pragma unroll
            for (int mb = 0; mb < BM; ++mb) {
                const float s = warp_reduce_sum(acc[mb]);
                if (lane == 0u && m0 + static_cast<uint32_t>(mb) < M) {
                    const size_t idx = static_cast<size_t>(m0 + static_cast<uint32_t>(mb)) * N + row;
                    if constexpr (ACCUM) {
                        y[idx] = y[idx] + (s + bv);
                    } else {
                        y[idx] = s + bv;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused MAT_BF12 Gate + Up + SwiGLU (M = 1..16, BM in {1, 8} -> max 16 acc regs, 0 spills, Law-7 0-ULP!). */
template <int BM>
__global__ __launch_bounds__(256, (BM == 1 ? 4 : 2))
void k_glm54_bf12_fused_gu_swiglu_bm(
    const uint32_t* __restrict__ wg12,
    const uint32_t* __restrict__ wu12,
    const float*    __restrict__ x,
    float*          __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(BM);

    if (m0 < M) {
        __shared__ __align__(16) float    s_x[BM][288];
        __shared__ __align__(16) uint32_t s_w[8][96];

        const uint32_t row_words = (K >> 3u) * 3u;
        const uint32_t* wgr = (row < N) ? (wg12 + static_cast<size_t>(row) * row_words) : wg12;
        const uint32_t* wur = (row < N) ? (wu12 + static_cast<size_t>(row) * row_words) : wu12;
        const uint32_t sx_dst = tid + ((tid >> 5u) << 2u);
        const uint32_t xoff   = (lane << 3u) + ((lane >> 2u) << 2u);

        float ag[BM], au[BM];
        #pragma unroll
        for (int mb = 0; mb < BM; ++mb) { ag[mb] = 0.0f; au[mb] = 0.0f; }

        for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
            const uint32_t rem_k = (K - k0 < 256u) ? (K - k0) : 256u;
            #pragma unroll
            for (int mb = 0; mb < BM; ++mb) {
                const uint32_t gm = m0 + static_cast<uint32_t>(mb);
                s_x[mb][sx_dst] = (gm < M && tid < rem_k)
                    ? __ldg(&x[static_cast<size_t>(gm) * K + k0 + tid])
                    : 0.0f;
            }
            __syncthreads();

            if (row < N) {
                const uint32_t rem_g  = rem_k >> 3u;
                const uint32_t rem_u4 = (rem_g * 3u) >> 2u;
                const uint32_t w_off  = (k0 >> 3u) * 3u;

                if (lane < rem_u4) {
                    reinterpret_cast<uint4*>(&s_w[warp][0])[lane] =
                        load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wgr + w_off), lane);
                }
                __syncwarp();
                if (lane < rem_g) {
                    const uint32_t w0 = s_w[warp][lane * 3u + 0u];
                    const uint32_t w1 = s_w[warp][lane * 3u + 1u];
                    const uint32_t w2 = s_w[warp][lane * 3u + 2u];
                    const float f0 = unpack_bf12_to_f32(w0);
                    const float f1 = unpack_bf12_to_f32(w0 >> 12u);
                    const float f2 = unpack_bf12_to_f32((w0 >> 24u) | ((w1 & 0xFu) << 8u));
                    const float f3 = unpack_bf12_to_f32(w1 >> 4u);
                    const float f4 = unpack_bf12_to_f32(w1 >> 16u);
                    const float f5 = unpack_bf12_to_f32((w1 >> 28u) | ((w2 & 0xFFu) << 4u));
                    const float f6 = unpack_bf12_to_f32(w2 >> 8u);
                    const float f7 = unpack_bf12_to_f32(w2 >> 20u);
                    #pragma unroll
                    for (int mb = 0; mb < BM; ++mb) {
                        const float4 x0 = *reinterpret_cast<const float4*>(&s_x[mb][xoff]);
                        const float4 x1 = *reinterpret_cast<const float4*>(&s_x[mb][xoff + 4u]);
                        ag[mb] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w, ag[mb]))));
                        ag[mb] = fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, ag[mb]))));
                    }
                }
                __syncwarp();
                if (lane < rem_u4) {
                    reinterpret_cast<uint4*>(&s_w[warp][0])[lane] =
                        load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wur + w_off), lane);
                }
                __syncwarp();
                if (lane < rem_g) {
                    const uint32_t w0 = s_w[warp][lane * 3u + 0u];
                    const uint32_t w1 = s_w[warp][lane * 3u + 1u];
                    const uint32_t w2 = s_w[warp][lane * 3u + 2u];
                    const float f0 = unpack_bf12_to_f32(w0);
                    const float f1 = unpack_bf12_to_f32(w0 >> 12u);
                    const float f2 = unpack_bf12_to_f32((w0 >> 24u) | ((w1 & 0xFu) << 8u));
                    const float f3 = unpack_bf12_to_f32(w1 >> 4u);
                    const float f4 = unpack_bf12_to_f32(w1 >> 16u);
                    const float f5 = unpack_bf12_to_f32((w1 >> 28u) | ((w2 & 0xFFu) << 4u));
                    const float f6 = unpack_bf12_to_f32(w2 >> 8u);
                    const float f7 = unpack_bf12_to_f32(w2 >> 20u);
                    #pragma unroll
                    for (int mb = 0; mb < BM; ++mb) {
                        const float4 x0 = *reinterpret_cast<const float4*>(&s_x[mb][xoff]);
                        const float4 x1 = *reinterpret_cast<const float4*>(&s_x[mb][xoff + 4u]);
                        au[mb] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w, au[mb]))));
                        au[mb] = fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, au[mb]))));
                    }
                }
            }
            __syncthreads();
        }

        if (row < N) {
            #pragma unroll
            for (int mb = 0; mb < BM; ++mb) {
                const float sg = warp_reduce_sum(ag[mb]);
                const float su = warp_reduce_sum(au[mb]);
                if (lane == 0u && m0 + static_cast<uint32_t>(mb) < M) {
                    act_out[static_cast<size_t>(m0 + static_cast<uint32_t>(mb)) * N + row] = silu_f32(sg) * su;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Bank-Conflict 128-bit Streaming MAT_BF16 Linear (M = 1..16, strided x_col_off & ACCUM +=!).
 *   - 8 warps/CTA = 8 output rows/CTA; bank-free s_x[BM][288]; 1 uint4 = 8 BF16/lane!
 *   - Requirements: (K & 7u) == 0u, 16-byte aligned w. Strict Law-7 0-ULP, 0 spills! */
template <int BM, bool ACCUM>
__global__ __launch_bounds__(256, (BM == 1 ? 4 : (BM <= 8 ? 3 : 2)))
void k_glm54_bf16_linear_bm(
    const __nv_bfloat16* __restrict__ w,
    const float*         __restrict__ bias,
    const float*         __restrict__ x,
    float*               __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t x_stride, uint32_t x_col_off)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(BM);

    if (m0 < M) {
        __shared__ __align__(16) float s_x[BM][288];
        const __nv_bfloat16* wr = (row < N) ? (w + static_cast<size_t>(row) * K) : w;
        const uint32_t sx_dst = tid + ((tid >> 5u) << 2u);
        const uint32_t xoff   = (lane << 3u) + ((lane >> 2u) << 2u);

        float acc[BM];
        #pragma unroll
        for (int mb = 0; mb < BM; ++mb) acc[mb] = 0.0f;

        for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
            const uint32_t rem_k = (K - k0 < 256u) ? (K - k0) : 256u;
            #pragma unroll
            for (int mb = 0; mb < BM; ++mb) {
                const uint32_t gm = m0 + static_cast<uint32_t>(mb);
                s_x[mb][sx_dst] = (gm < M && tid < rem_k)
                    ? __ldg(&x[static_cast<size_t>(gm) * x_stride + x_col_off + k0 + tid])
                    : 0.0f;
            }
            __syncthreads();

            if (row < N) {
                const uint32_t rem_g = rem_k >> 3u;
                if (lane < rem_g) {
                    const uint4 wv = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr + k0), lane);
                    {
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                        #pragma unroll
                        for (int mb = 0; mb < BM; ++mb) {
                            const float4 x0 = *reinterpret_cast<const float4*>(&s_x[mb][xoff]);
                            acc[mb] = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, acc[mb]))));
                        }
                    }
                    {
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                        #pragma unroll
                        for (int mb = 0; mb < BM; ++mb) {
                            const float4 x1 = *reinterpret_cast<const float4*>(&s_x[mb][xoff + 4u]);
                            acc[mb] = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, acc[mb]))));
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (row < N) {
            const float bv = (bias != nullptr) ? __ldg(&bias[row]) : 0.0f;
            #pragma unroll
            for (int mb = 0; mb < BM; ++mb) {
                const float s = warp_reduce_sum(acc[mb]);
                if (lane == 0u && m0 + static_cast<uint32_t>(mb) < M) {
                    const size_t idx = static_cast<size_t>(m0 + static_cast<uint32_t>(mb)) * N + row;
                    if constexpr (ACCUM) {
                        y[idx] = y[idx] + (s + bv);
                    } else {
                        y[idx] = s + bv;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused MAT_BF16 Gate + Up + SwiGLU (M = 1..16, BM in {1, 8}, 0 spills, Law-7 0-ULP!). */
template <int BM>
__global__ __launch_bounds__(256, (BM == 1 ? 4 : 2))
void k_glm54_bf16_fused_gu_swiglu_bm(
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    const float*         __restrict__ x,
    float*               __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * static_cast<uint32_t>(BM);

    if (m0 < M) {
        __shared__ __align__(16) float s_x[BM][288];
        const __nv_bfloat16* wgr = (row < N) ? (wg + static_cast<size_t>(row) * K) : wg;
        const __nv_bfloat16* wur = (row < N) ? (wu + static_cast<size_t>(row) * K) : wu;
        const uint32_t sx_dst = tid + ((tid >> 5u) << 2u);
        const uint32_t xoff   = (lane << 3u) + ((lane >> 2u) << 2u);

        float ag[BM], au[BM];
        #pragma unroll
        for (int mb = 0; mb < BM; ++mb) { ag[mb] = 0.0f; au[mb] = 0.0f; }

        for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
            const uint32_t rem_k = (K - k0 < 256u) ? (K - k0) : 256u;
            #pragma unroll
            for (int mb = 0; mb < BM; ++mb) {
                const uint32_t gm = m0 + static_cast<uint32_t>(mb);
                s_x[mb][sx_dst] = (gm < M && tid < rem_k)
                    ? __ldg(&x[static_cast<size_t>(gm) * K + k0 + tid])
                    : 0.0f;
            }
            __syncthreads();

            if (row < N) {
                const uint32_t rem_g = rem_k >> 3u;
                if (lane < rem_g) {
                    const uint4 gv = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wgr + k0), lane);
                    const uint4 uv = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wur + k0), lane);
                    const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
                    const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
                    const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.z));
                    const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.w));
                    const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
                    const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
                    const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.z));
                    const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.w));
                    #pragma unroll
                    for (int mb = 0; mb < BM; ++mb) {
                        const float4 x0 = *reinterpret_cast<const float4*>(&s_x[mb][xoff]);
                        const float4 x1 = *reinterpret_cast<const float4*>(&s_x[mb][xoff + 4u]);
                        ag[mb] = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, fmaf(g1.x, x0.z, fmaf(g1.y, x0.w, ag[mb]))));
                        ag[mb] = fmaf(g2.x, x1.x, fmaf(g2.y, x1.y, fmaf(g3.x, x1.z, fmaf(g3.y, x1.w, ag[mb]))));
                        au[mb] = fmaf(u0.x, x0.x, fmaf(u0.y, x0.y, fmaf(u1.x, x0.z, fmaf(u1.y, x0.w, au[mb]))));
                        au[mb] = fmaf(u2.x, x1.x, fmaf(u2.y, x1.y, fmaf(u3.x, x1.z, fmaf(u3.y, x1.w, au[mb]))));
                    }
                }
            }
            __syncthreads();
        }

        if (row < N) {
            #pragma unroll
            for (int mb = 0; mb < BM; ++mb) {
                const float sg = warp_reduce_sum(ag[mb]);
                const float su = warp_reduce_sum(au[mb]);
                if (lane == 0u && m0 + static_cast<uint32_t>(mb) < M) {
                    act_out[static_cast<size_t>(m0 + static_cast<uint32_t>(mb)) * N + row] = silu_f32(sg) * su;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused 1-Launch DFlash2 Q+K+V Projection (MAT_BF16, reads attn_in ONCE into bank-free s_x, 0 spills!). */
template <int BM>
__global__ __launch_bounds__(256, (BM == 1 ? 4 : (BM <= 8 ? 3 : 2)))
void k_glm54_bf16_qkv_bm(
    const __nv_bfloat16* __restrict__ wq,
    const __nv_bfloat16* __restrict__ wk,
    const __nv_bfloat16* __restrict__ wv,
    const float*         __restrict__ x,
    float*               __restrict__ yq,
    float*               __restrict__ yk,
    float*               __restrict__ yv,
    uint32_t M, uint32_t nq, uint32_t nk, uint32_t nv, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t grow  = blockIdx.x * 8u + warp;
    const uint32_t ntot  = nq + nk + nv;
    const uint32_t m0    = blockIdx.y * static_cast<uint32_t>(BM);

    if (m0 < M) {
        __shared__ __align__(16) float s_x[BM][288];
        const __nv_bfloat16* wr = wq;
        float* ydst = yq;
        uint32_t lrow = 0u, out_n = nq;
        if (grow < nq) {
            wr = wq + static_cast<size_t>(grow) * K;
            ydst = yq; lrow = grow; out_n = nq;
        } else if (grow < nq + nk) {
            lrow = grow - nq;
            wr = wk + static_cast<size_t>(lrow) * K;
            ydst = yk; out_n = nk;
        } else if (grow < ntot) {
            lrow = grow - nq - nk;
            wr = wv + static_cast<size_t>(lrow) * K;
            ydst = yv; out_n = nv;
        }

        const uint32_t sx_dst = tid + ((tid >> 5u) << 2u);
        const uint32_t xoff   = (lane << 3u) + ((lane >> 2u) << 2u);

        float acc[BM];
        #pragma unroll
        for (int mb = 0; mb < BM; ++mb) acc[mb] = 0.0f;

        for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
            const uint32_t rem_k = (K - k0 < 256u) ? (K - k0) : 256u;
            #pragma unroll
            for (int mb = 0; mb < BM; ++mb) {
                const uint32_t gm = m0 + static_cast<uint32_t>(mb);
                s_x[mb][sx_dst] = (gm < M && tid < rem_k)
                    ? __ldg(&x[static_cast<size_t>(gm) * K + k0 + tid])
                    : 0.0f;
            }
            __syncthreads();

            if (grow < ntot) {
                const uint32_t rem_g = rem_k >> 3u;
                if (lane < rem_g) {
                    const uint4 w4 = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr + k0), lane);
                    {
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.y));
                        #pragma unroll
                        for (int mb = 0; mb < BM; ++mb) {
                            const float4 x0 = *reinterpret_cast<const float4*>(&s_x[mb][xoff]);
                            acc[mb] = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, acc[mb]))));
                        }
                    }
                    {
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.z));
                        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4.w));
                        #pragma unroll
                        for (int mb = 0; mb < BM; ++mb) {
                            const float4 x1 = *reinterpret_cast<const float4*>(&s_x[mb][xoff + 4u]);
                            acc[mb] = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, acc[mb]))));
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (grow < ntot) {
            #pragma unroll
            for (int mb = 0; mb < BM; ++mb) {
                const float s = warp_reduce_sum(acc[mb]);
                if (lane == 0u && m0 + static_cast<uint32_t>(mb) < M) {
                    ydst[static_cast<size_t>(m0 + static_cast<uint32_t>(mb)) * out_n + lrow] = s;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync GPU Chained 2-Block DFlash2 Helpers (eliminates mid-chain cudaStreamSynchronize!):
 *   1) prep:   saves pass-1 d1 outputs into d_chain[0..d1-1], populates d_ids[1..d1] + MASK[d1+1..d1+d2],
 *              and updates *d_anchor_dev = d_pass1[d1 - 1].
 *   2) append: copies pass-2 d2 outputs into d_chain[d1..d1+d2-1]. */
__global__ __launch_bounds__(32, 1)
void k_glm54_df2_chain_prep_ids(
    const int32_t* __restrict__ d_pass1_out,
    int32_t*       __restrict__ d_chain_out,
    int32_t*       __restrict__ d_ids,
    int32_t*       __restrict__ d_anchor_dev,
    uint32_t d1, uint32_t d2, int32_t mask_tok)
{
    BE_PDL_ENTRY();
    const uint32_t t = threadIdx.x;
    if (t < d1) {
        const int32_t tok = d_pass1_out[t];
        d_chain_out[t] = tok;
        d_ids[1u + t]  = tok;
        if (t + 1u == d1) *d_anchor_dev = tok;
    } else if (t < d1 + d2) {
        d_ids[1u + t] = mask_tok;
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(32, 1)
void k_glm54_df2_chain_append_ids(
    const int32_t* __restrict__ d_pass2_out,
    int32_t*       __restrict__ d_chain_out,
    uint32_t d1, uint32_t d2)
{
    BE_PDL_ENTRY();
    const uint32_t t = threadIdx.x;
    if (t < d2) {
        d_chain_out[d1 + t] = d_pass2_out[t];
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 9. Clean C++ Host Launchers (PDL-capable, Graph-Safe)
 * ============================================================================ */

inline cudaError_t launch_loop_damp_gate(
    const float* d_cycle_in, const float* d_gate_w, float gate_b, float* d_beta,
    uint32_t M, uint32_t D, float eps, bool bf16_round_norm, bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || D == 0u) return cudaSuccess;
    return be_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
                         k_glm54_loop_damp_gate_f32,
                         d_cycle_in, d_gate_w, gate_b, d_beta, M, D, eps, bf16_round_norm ? 1u : 0u);
}

inline cudaError_t launch_loop_damp_blend(
    float* d_h, const float* d_cycle_in, const float* d_beta,
    uint32_t M, uint32_t D, bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || D == 0u) return cudaSuccess;
    const size_t tot = static_cast<size_t>(M) * D;
    return be_launch_pdl(stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0, enable_pdl,
                         k_glm54_loop_damp_blend_f32, d_h, d_cycle_in, d_beta, M, D);
}

inline cudaError_t launch_mla_q_rope(
    float* d_q_full, const float* d_inv_freq,
    uint32_t M, uint32_t H, uint32_t head_stride, uint32_t rope_off,
    uint32_t start_pos, const int32_t* d_start_pos, float theta,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || H == 0u) return cudaSuccess;
    return be_launch_pdl(stream, dim3((H + 3u) >> 2u, M), dim3(128u), 0, enable_pdl,
                         k_glm54_q_rope_interleaved_f32,
                         d_q_full, d_inv_freq, M, H, head_stride, rope_off, start_pos, d_start_pos, theta);
}

inline cudaError_t launch_mla_kv_norm_rope_write(
    const float* d_kv_a, const float* d_kv_norm_w, const float* d_inv_freq,
    __nv_bfloat16* d_kv_cache, uint32_t M, uint32_t cache_cap, uint32_t ring_cap,
    uint32_t start_pos, const int32_t* d_start_pos, float eps, float theta,
    __nv_bfloat16* d_swa_linear, int32_t swa_linear_base,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u) return cudaSuccess;
    return be_launch_pdl(stream, dim3(M), dim3(256u), 0, enable_pdl,
                         k_glm54_kv_norm_rope_write_bf16,
                         d_kv_a, d_kv_norm_w, d_inv_freq, d_kv_cache, M, cache_cap, ring_cap,
                         start_pos, d_start_pos, eps, theta, d_swa_linear, swa_linear_base);
}

inline cudaError_t launch_copy_swa_ring_to_linear(
    const __nv_bfloat16* d_swa_ring, __nv_bfloat16* d_swa_linear,
    uint32_t swa_base, uint32_t n_prev, uint32_t ring_cap,
    bool enable_pdl, cudaStream_t stream)
{
    if (n_prev == 0u) return cudaSuccess;
    return be_launch_pdl(stream, dim3(n_prev), dim3(128u), 0, enable_pdl,
                         k_glm54_copy_swa_ring_to_linear_bf16,
                         d_swa_ring, d_swa_linear, swa_base, n_prev, ring_cap);
}

inline cudaError_t launch_split_kv_b_bf16(
    const __nv_bfloat16* d_kv_b, __nv_bfloat16* d_w_uk_t, __nv_bfloat16* d_w_uv,
    uint32_t H_loc, bool enable_pdl, cudaStream_t stream)
{
    if (H_loc == 0u) return cudaSuccess;
    const size_t tot = static_cast<size_t>(H_loc) * (kQkNopeDim + kVHeadDim) * kKvLoraRank;
    return be_launch_pdl(stream, dim3(static_cast<unsigned>((tot + 255ULL) / 256ULL)), dim3(256u), 0, enable_pdl,
                         k_glm54_split_kv_b_bf16, d_kv_b, d_w_uk_t, d_w_uv, H_loc);
}

inline cudaError_t launch_mla_qkv_norm_rope_write(
    const float* d_qkv_a, const float* d_q_norm_w, const float* d_kv_norm_w, const float* d_inv_freq,
    float* d_q_a_out, __nv_bfloat16* d_kv_cache, uint32_t M, uint32_t q_lora,
    uint32_t cache_cap, uint32_t ring_cap,
    uint32_t start_pos, const int32_t* d_start_pos, float eps, float theta,
    __nv_bfloat16* d_swa_linear, int32_t swa_linear_base,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u) return cudaSuccess;
    return be_launch_pdl(stream, dim3(M, 2u), dim3(256u), 0, enable_pdl,
                         k_glm54_qkv_norm_rope_write_bf16,
                         d_qkv_a, d_q_norm_w, d_kv_norm_w, d_inv_freq, d_q_a_out, d_kv_cache,
                         M, q_lora, cache_cap, ring_cap, start_pos, d_start_pos, eps, theta,
                         d_swa_linear, swa_linear_base);
}

inline cudaError_t launch_slice_cols_f32(
    const float* d_src, float* d_dst, uint32_t M, uint32_t full_K, uint32_t col_off, uint32_t col_cnt,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || col_cnt == 0u) return cudaSuccess;
    const bool vec4 = ((full_K & 3u) == 0u) && ((col_off & 3u) == 0u) && ((col_cnt & 3u) == 0u);
    const uint32_t items = vec4 ? (col_cnt >> 2u) : col_cnt;
    return be_launch_pdl(stream, dim3((items + 255u) >> 8u, M), dim3(256u), 0, enable_pdl,
                         k_glm54_slice_cols_f32, d_src, d_dst, M, full_K, col_off, col_cnt);
}

inline cudaError_t launch_q_rope_and_pack_nope_bf16(
    float* d_q_full, const float* d_inv_freq, __nv_bfloat16* d_q_nope_bf16,
    uint32_t M, uint32_t H_loc, uint32_t q_head_stride,
    uint32_t start_pos, const int32_t* d_start_pos, float theta,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || H_loc == 0u) return cudaSuccess;
    return be_launch_pdl(stream, dim3(H_loc, M), dim3(256u), 0, enable_pdl,
                         k_glm54_q_rope_and_pack_nope_bf16,
                         d_q_full, d_inv_freq, d_q_nope_bf16, M, H_loc, q_head_stride,
                         start_pos, d_start_pos, theta);
}

inline cudaError_t launch_mla_q_absorb(
    float* d_q_full, const __nv_bfloat16* d_w_uk_t, float* d_q_abs,
    uint32_t M, uint32_t H_loc, uint32_t q_head_stride,
    bool enable_pdl, cudaStream_t stream,
    const float* d_inv_freq = nullptr, uint32_t start_pos = 0u,
    const int32_t* d_start_pos = nullptr, float theta = kRopeTheta, bool do_rope = false)
{
    if (M == 0u || H_loc == 0u) return cudaSuccess;
    return be_launch_pdl(stream, dim3(kKvLoraRank >> 2u, H_loc, (M + 15u) >> 4u), dim3(128u), 0, enable_pdl,
                         k_glm54_mla_q_absorb_f32, d_q_full, d_w_uk_t, d_q_abs, M, H_loc, q_head_stride,
                         d_inv_freq, start_pos, d_start_pos, theta, do_rope ? 1u : 0u);
}

inline cudaError_t launch_mla_o_unembed(
    const float* d_o_lat, const __nv_bfloat16* d_w_uv, float* d_o_heads,
    uint32_t M, uint32_t H_loc, bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || H_loc == 0u) return cudaSuccess;
    if (M == 1u) {
        return be_launch_pdl(stream, dim3(kVHeadDim >> 2u, H_loc, 1u), dim3(128u), 0, enable_pdl,
                             k_glm54_mla_o_unembed_bm_f32<1>, d_o_lat, d_w_uv, d_o_heads, M, H_loc);
    }
    if (M <= 8u) {
        return be_launch_pdl(stream, dim3(kVHeadDim >> 2u, H_loc, 1u), dim3(128u), 0, enable_pdl,
                             k_glm54_mla_o_unembed_bm_f32<8>, d_o_lat, d_w_uv, d_o_heads, M, H_loc);
    }
    return be_launch_pdl(stream, dim3(kVHeadDim >> 2u, H_loc, (M + 15u) >> 4u), dim3(128u), 0, enable_pdl,
                         k_glm54_mla_o_unembed_bm_f32<16>, d_o_lat, d_w_uv, d_o_heads, M, H_loc);
}

inline cudaError_t launch_bf12_linear_m1_16(
    const uint32_t* d_w12, const float* d_bias, const float* d_x, float* d_y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t x_stride, uint32_t x_col_off,
    bool accum, bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || N == 0u) return cudaSuccess;
    const uint32_t gx = (N + 7u) >> 3u;
    if (M == 1u) {
        return accum
            ? be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                            k_glm54_bf12_linear_bm<1, true>,  d_w12, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off)
            : be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                            k_glm54_bf12_linear_bm<1, false>, d_w12, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off);
    }
    if (M <= 8u) {
        return accum
            ? be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                            k_glm54_bf12_linear_bm<8, true>,  d_w12, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off)
            : be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                            k_glm54_bf12_linear_bm<8, false>, d_w12, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off);
    }
    const uint32_t gy = (M + 15u) >> 4u;
    return accum
        ? be_launch_pdl(stream, dim3(gx, gy), dim3(256u), 0, enable_pdl,
                        k_glm54_bf12_linear_bm<16, true>,  d_w12, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off)
        : be_launch_pdl(stream, dim3(gx, gy), dim3(256u), 0, enable_pdl,
                        k_glm54_bf12_linear_bm<16, false>, d_w12, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off);
}

inline cudaError_t launch_bf12_fused_gu_swiglu_m1_16(
    const uint32_t* d_wg12, const uint32_t* d_wu12, const float* d_x, float* d_act,
    uint32_t M, uint32_t N, uint32_t K, bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || N == 0u) return cudaSuccess;
    const uint32_t gx = (N + 7u) >> 3u;
    if (M == 1u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_glm54_bf12_fused_gu_swiglu_bm<1>, d_wg12, d_wu12, d_x, d_act, M, N, K);
    }
    return be_launch_pdl(stream, dim3(gx, (M + 7u) >> 3u), dim3(256u), 0, enable_pdl,
                         k_glm54_bf12_fused_gu_swiglu_bm<8>, d_wg12, d_wu12, d_x, d_act, M, N, K);
}

inline cudaError_t launch_bf16_linear_m1_16(
    const __nv_bfloat16* d_w, const float* d_bias, const float* d_x, float* d_y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t x_stride, uint32_t x_col_off,
    bool accum, bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || N == 0u) return cudaSuccess;
    const uint32_t gx = (N + 7u) >> 3u;
    if (M == 1u) {
        return accum
            ? be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                            k_glm54_bf16_linear_bm<1, true>,  d_w, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off)
            : be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                            k_glm54_bf16_linear_bm<1, false>, d_w, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off);
    }
    if (M <= 8u) {
        return accum
            ? be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                            k_glm54_bf16_linear_bm<8, true>,  d_w, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off)
            : be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                            k_glm54_bf16_linear_bm<8, false>, d_w, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off);
    }
    const uint32_t gy = (M + 15u) >> 4u;
    return accum
        ? be_launch_pdl(stream, dim3(gx, gy), dim3(256u), 0, enable_pdl,
                        k_glm54_bf16_linear_bm<16, true>,  d_w, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off)
        : be_launch_pdl(stream, dim3(gx, gy), dim3(256u), 0, enable_pdl,
                        k_glm54_bf16_linear_bm<16, false>, d_w, d_bias, d_x, d_y, M, N, K, x_stride, x_col_off);
}

inline cudaError_t launch_bf16_fused_gu_swiglu_m1_16(
    const __nv_bfloat16* d_wg, const __nv_bfloat16* d_wu, const float* d_x, float* d_act,
    uint32_t M, uint32_t N, uint32_t K, bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || N == 0u) return cudaSuccess;
    const uint32_t gx = (N + 7u) >> 3u;
    if (M == 1u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_glm54_bf16_fused_gu_swiglu_bm<1>, d_wg, d_wu, d_x, d_act, M, N, K);
    }
    return be_launch_pdl(stream, dim3(gx, (M + 7u) >> 3u), dim3(256u), 0, enable_pdl,
                         k_glm54_bf16_fused_gu_swiglu_bm<8>, d_wg, d_wu, d_x, d_act, M, N, K);
}

inline cudaError_t launch_bf16_qkv_m1_16(
    const __nv_bfloat16* d_wq, const __nv_bfloat16* d_wk, const __nv_bfloat16* d_wv,
    const float* d_x, float* d_yq, float* d_yk, float* d_yv,
    uint32_t M, uint32_t nq, uint32_t nk, uint32_t nv, uint32_t K,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || nq + nk + nv == 0u) return cudaSuccess;
    const uint32_t gx = (nq + nk + nv + 7u) >> 3u;
    if (M == 1u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_glm54_bf16_qkv_bm<1>, d_wq, d_wk, d_wv, d_x, d_yq, d_yk, d_yv, M, nq, nk, nv, K);
    }
    if (M <= 8u) {
        return be_launch_pdl(stream, dim3(gx, 1u), dim3(256u), 0, enable_pdl,
                             k_glm54_bf16_qkv_bm<8>, d_wq, d_wk, d_wv, d_x, d_yq, d_yk, d_yv, M, nq, nk, nv, K);
    }
    return be_launch_pdl(stream, dim3(gx, (M + 15u) >> 4u), dim3(256u), 0, enable_pdl,
                         k_glm54_bf16_qkv_bm<16>, d_wq, d_wk, d_wv, d_x, d_yq, d_yk, d_yv, M, nq, nk, nv, K);
}

inline cudaError_t launch_indexer_k_store(
    const float* d_k_raw, const float* d_kn_w, const float* d_kn_b, const float* d_inv_freq,
    __nv_bfloat16* d_k_cache, uint32_t M, uint32_t cache_cap,
    uint32_t start_pos, const int32_t* d_start_pos, float eps, float theta,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u) return cudaSuccess;
    return be_launch_pdl(stream, dim3((M + 7u) >> 3u), dim3(256u), 0, enable_pdl,
                         k_glm54_indexer_k_norm_rope_hadamard_store,
                         d_k_raw, d_kn_w, d_kn_b, d_inv_freq, d_k_cache, M, cache_cap,
                         start_pos, d_start_pos, eps, theta);
}

inline cudaError_t launch_indexer_q_transform(
    const float* d_q_raw, const float* d_inv_freq, __nv_bfloat16* d_q_out_bf16,
    uint32_t M, uint32_t start_pos, const int32_t* d_start_pos, float theta,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u) return cudaSuccess;
    return be_launch_pdl(stream, dim3((M * kIndexHeads + 7u) >> 3u), dim3(256u), 0, enable_pdl,
                         k_glm54_indexer_q_rope_hadamard_bf16,
                         d_q_raw, d_inv_freq, d_q_out_bf16, M, start_pos, d_start_pos, theta);
}

inline cudaError_t launch_indexer_score_and_topk(
    const __nv_bfloat16* d_q_idx, const __nv_bfloat16* d_k_cache, const float* d_w_proj,
    float* d_scores, int32_t* d_topk_out,
    uint32_t M, uint32_t score_stride,
    uint32_t start_pos, const int32_t* d_start_pos,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u) return cudaSuccess;
    const uint32_t kv_grid = (d_start_pos != nullptr)
        ? ((score_stride + 127u) >> 7u)
        : (((start_pos + M) + 127u) >> 7u);
    cudaError_t err = be_launch_pdl(
        stream, dim3(kv_grid, M), dim3(128u), 0, enable_pdl,
        k_glm54_indexer_scores_tc,
        d_q_idx, d_k_cache, d_w_proj, d_scores, M, score_stride, start_pos, d_start_pos);
    if (err != cudaSuccess) return err;
    return be_launch_pdl(
        stream, dim3(M), dim3(256u), 0, enable_pdl,
        k_glm54_indexer_radix_topk2048,
        d_scores, d_topk_out, M, score_stride, start_pos, d_start_pos);
}

inline cudaError_t launch_mla_dualbank_attention(
    const float* d_q_abs, const float* d_q_full,
    const __nv_bfloat16* d_kv0, const __nv_bfloat16* d_kv_swa,
    const int32_t* d_topk, float* d_o_lat,
    float* d_split_o, float* d_split_m, float* d_split_l,
    uint32_t M, uint32_t H_loc, uint32_t q_head_stride, uint32_t n_splits,
    uint32_t start_pos, const int32_t* d_start_pos,
    uint32_t swa_window, uint32_t swa_ring_cap, int32_t swa_linear_base,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || H_loc == 0u) return cudaSuccess;
    if (M > 16u && d_start_pos == nullptr) {
        return be_launch_pdl(
            stream, dim3(M, (H_loc + 15u) >> 4u), dim3(256u), 0, enable_pdl,
            k_glm54_mla_dualbank_prefill_tc,
            d_q_abs, d_q_full, d_kv0, d_kv_swa, d_topk, d_o_lat,
            M, H_loc, q_head_stride, start_pos, d_start_pos, swa_window, swa_ring_cap, swa_linear_base);
    }
    const uint32_t sp = (n_splits > 0u) ? n_splits : kMlaDecodeSplits;
    cudaError_t err = be_launch_pdl(
        stream, dim3(H_loc, sp, M), dim3(128u), 0, enable_pdl,
        k_glm54_mla_dualbank_splitkv_part,
        d_q_abs, d_q_full, d_kv0, d_kv_swa, d_topk,
        d_split_o, d_split_m, d_split_l,
        M, H_loc, q_head_stride, sp, start_pos, d_start_pos,
        swa_window, swa_ring_cap, swa_linear_base);
    if (err != cudaSuccess) return err;
    return be_launch_pdl(
        stream, dim3(H_loc, M), dim3(128u), 0, enable_pdl,
        k_glm54_mla_dualbank_splitkv_reduce,
        d_split_o, d_split_m, d_split_l, d_o_lat, M, H_loc, sp);
}

inline cudaError_t launch_df2_noncausal_swa_gqa_d64(
    const float* d_q, const __nv_bfloat16* d_k_cache, const __nv_bfloat16* d_v_cache,
    float* d_split_buf, float* d_out_f32,
    uint32_t rows, uint32_t q_heads, uint32_t kv_heads, uint32_t kv_cap,
    uint32_t window, uint32_t splits, uint32_t kv_len_host, const uint32_t* d_kv_len,
    bool enable_pdl, cudaStream_t stream)
{
    if (rows == 0u || q_heads == 0u) return cudaSuccess;
    const uint32_t sp   = (splits > 0u) ? splits : 1u;
    const uint32_t n_rq = rows * q_heads;
    cudaError_t err = be_launch_pdl(
        stream, dim3((n_rq * sp + 3u) >> 2u), dim3(128u), 0, enable_pdl,
        k_glm54_df2_noncausal_swa_gqa_d64_part,
        d_q, d_k_cache, d_v_cache,
        (sp > 1u) ? d_split_buf : nullptr,
        (sp == 1u) ? d_out_f32 : nullptr,
        rows, q_heads, kv_heads, kv_cap, window, sp, kv_len_host, d_kv_len);
    if (err != cudaSuccess || sp == 1u) return err;
    return be_launch_pdl(
        stream, dim3((n_rq + 3u) >> 2u), dim3(128u), 0, enable_pdl,
        k_glm54_df2_noncausal_swa_gqa_d64_reduce,
        d_split_buf, d_out_f32, n_rq, sp);
}

/* TP-sharded dense embedding lookup: ranks owning [row_start, row_start + row_count) write
 * scaled rows; other ranks write exact 0.0f so a single AllReduce reconstructs 0-ULP exact x. */
static __global__ __launch_bounds__(256, 4)
void k_glm54_embed_dense_sharded(
    const void*    __restrict__ w,
    const int32_t* __restrict__ ids,
    float*         __restrict__ out,
    uint32_t M,
    uint32_t H,
    uint32_t row_start,
    uint32_t row_count,
    uint32_t dt, /* 0=F32, 1=BF16, 2=F16 */
    float scale)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && c < H) {
        const int32_t tid = ids[m];
        float v = 0.0f;
        if (tid >= 0) {
            const uint32_t ut = static_cast<uint32_t>(tid);
            if (ut >= row_start && ut < row_start + row_count) {
                const size_t idx = static_cast<size_t>(ut - row_start) * H + c;
                if (dt == 0u) {
                    v = reinterpret_cast<const float*>(w)[idx];
                } else if (dt == 1u) {
                    v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(w)[idx]);
                } else {
                    v = __half2float(reinterpret_cast<const __half*>(w)[idx]);
                }
                v *= scale;
            }
        }
        out[static_cast<size_t>(m) * H + c] = v;
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::glm54

/*
 * spark_frontier_kimi31.cuh — Native GB10 Runtime (`Kimi31Runtime`) for Kimi-K3.1-Pro
 *                             (`kimi_k31` / `KimiLinearForCausalLM`) across CYBER-JANGT
 *                             (Ragged L=12 V=2 JANGT + Q8 + Q6), 3D Stacked/Per-Expert MoE
 *                             (JANGT H128 / JANGH2 / MXFP8 / NVFP4 / Affine / BF16), and
 *                             Bundled 5-Layer DFlash2 MLA Speculative Drafter.
 *
 * Included directly inside spark_engine.cu after spark_frontier_common.cuh.
 *
 * Architecture Summary (100% grounded from Kimi-K3.1-Pro-CYBER-JANGT config.json & safetensors):
 *   - Backbone: L=93 (0..92), H=7168, V=163840, tie_word_embeddings=false, rms_norm_eps=1e-5
 *       * L0     : Dense MLP (I=33792, SiTU-GLU beta=4.0, linear_beta=25.0)
 *       * L1..92 : LatentMoE (896E top-16, sigmoid + e_score_correction_bias, renorm scale=1.0,
 *                  latent=3584, I=3072, SiTU-GLU beta=4.0, linear_beta=25.0;
 *                  routed_expert_down_proj [3584, 7168] -> routed experts -> EP AllReduce ->
 *                  routed_expert_norm [3584] -> col-sharded routed_expert_up_proj [7168, 3584]
 *                  + 2 shared experts I=6144 SiTU -> 1 fused AllReduce!)
 *       * Block Attention Residuals (`attn_res_block_size = 12`, max 8 banked checkpoints pushed
 *         at layers {0, 12, 24, 36, 48, 60, 72, 84} + final `output_attn_res`):
 *           Pre-folded score vector cw = res_norm * res_proj; fused residual add + bank write +
 *           softmax mix + output RMSNorm (FP32 bank for M<=16, BF16 bank for M>=17).
 *       * 69 KDA layers (all layers not in dsa_layers):
 *           96H x 128D (dim=12288), K_conv=4, gate_lower_bound=-5.0, full-rank g_proj [12288, 7168],
 *           A_log stored padded to [128] on disk (strictly slices [0..95] across heads!),
 *           STRICTLY sigmoid-gated RMSNorm o_norm(y) * sigmoid(g_raw).
 *           M<=8: k_k31_kda_decode_vsplit (with optional zero-replay per-step snapshot);
 *           M>8:  k_k31_kda_chunked_wy16.
 *       * 24 DSA-MLA layers (1-indexed [4,8,...,92,93] -> 0-indexed {3,7,11,...,87,91,92}):
 *           96H, q_lora=1536, kv_lora=512, qk_nope=128, qk_rope=64, v_dim=128, scale=1/sqrt(192),
 *           mla_use_nope=true (NO RoPE!), mla_use_output_gate=true (per-element sigmoid(g_proj)),
 *           absorbs kv_b_proj into BF16 W_KC / W_VC [H_loc, 128, 512] on load across all codecs,
 *           token-level DSA indexer (32H x 128D, LayerNorm k_norm, index_rope_dim=0, Top-2048,
 *           index_skip_topk_offset=1), consistent S=8 Split-KV on M<=8 (Law-7 0-ULP M=1==M=8!).
 *       * TP=1/2/3/4 Sharding:
 *           - 96 heads: {96}, {48,48}, {32,32,32}, {24,24,24,24} (dim_loc in {12288,6144,4096,3072})
 *           - L0 dense I=33792: {33792}, {16896x2}, {11264x3}, {8448x4} (all %128==0)
 *           - Shared experts I=6144: {6144}, {3072x2}, {2048x3}, {1536x4} (all %128==0)
 *           - Routed experts E=896: EP whole-expert ownership ({896}, {448x2}, {299,299,298}, {224x4})
 *           - routed_expert_up_proj [7168, 3584]: col-sharded align 64 ({3584}, {1792x2}, {1216,1216,1152}, {896x4})
 *           - lm_head [163840, 7168] & DFlash2 successor_codebook: Block-16 cyclic sharding
 *       * Dynamic-Pos CUDA Graphs for M=1 AR & M=2..16 Verify + Zero-Replay Per-Step KDA Snapshot
 *         + Graphed DFlash2 Commit Taps (M=1..16)
 *   - Native Bundled DFlash2 Drafter (<mpath>/dflash2):
 *       * 5L MLA (96H, YaRN RoPE theta=50000 factor=32 orig=32768, SWA-1024 circular ring, B=5,
 *         mask_token_id=163824, target_layer_ids={7,23,51,67,83,91} via aux_hidden_stream="attn_res",
 *         dynamic grouped conv k=2 g=16, SwiGLU I=14336, 256-rank Markov candidate selector).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_kimi31.cuh"
#include "spark_frontier_common.cuh"
#include "spark_weight_pool.cuh"
#if defined(__linux__)
#include <malloc.h>
#endif

namespace bloodengine::spark::kimi31_rt {

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::eng;
using namespace bloodengine::spark::kimi31;
using namespace bloodengine::spark::moe3d;

/* Graph-safe cached enable gate for Tiled-SMEM G<=4 Ragged JANGT MoE (disable via BE_K31_NO_GRP4=1). */
static inline bool k31_grp4_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("BE_K31_NO_GRP4");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    return enabled;
}

/* Wave 23 Switchless RoCE relay-free / triangle-ring gate (defaults ON; disable via BE_ROCE_RELAYFREE=0). */
static inline bool k31_roce_relayfree_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("BE_ROCE_RELAYFREE");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

static inline void* k31_alloc_slab(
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

static inline bool k31_exl3_su_equal(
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

/* Minimum active rows per expert before paying BF16 DRAM dequant -> cuBLASLt TC bounce in prefill
 * (default 24u, clamped >= 3u; override via BE_K31_TC_MIN_ROWS for instant A/B!). */
static inline uint32_t k31_tc_min_rows() {
    static const uint32_t thresh = []() -> uint32_t {
        const char* env = std::getenv("BE_K31_TC_MIN_ROWS");
        if (env && env[0] != '\0') {
            const int v = std::atoi(env);
            return (v < 3) ? 3u : static_cast<uint32_t>(v);
        }
        return 24u;
    }();
    return thresh;
}

template <typename KernelFn, typename... Args>
static inline void k31_pdl_launch(
    cudaStream_t stream, dim3 grid, dim3 block, bool enable_pdl,
    KernelFn kernel, Args... args)
{
    if (enable_pdl) {
        (void)bloodengine::cuda_math::be_launch_pdl(stream, grid, block, 0u, true, kernel, args...);
    } else {
        kernel<<<grid, block, 0, stream>>>(args...);
    }
}

/* ============================================================================
 * 1. Lightweight Zero-Spill PDL-Clean Helper Kernels
 * ============================================================================ */

static __global__ __launch_bounds__(64, 4)
void k_k31rt_split_kvb_bf16(
    const __nv_bfloat16* __restrict__ src,  /* [H_loc * 256, 512] */
    __nv_bfloat16*       __restrict__ w_kc, /* [H_loc, 128, 512] */
    __nv_bfloat16*       __restrict__ w_vc, /* [H_loc, 128, 512] */
    uint32_t H_loc)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t row = blockIdx.y; /* 0..255 */
    if (h < H_loc && row < 256u) {
        const size_t src_row = static_cast<size_t>(h) * 256ULL + row;
        const uint4* sp = reinterpret_cast<const uint4*>(src + src_row * kMlaKvLora);
        __nv_bfloat16* dst_base = (row < kMlaQkNope)
            ? (w_kc + (static_cast<size_t>(h) * kMlaQkNope + row) * kMlaKvLora)
            : (w_vc + (static_cast<size_t>(h) * kMlaVDim + (row - kMlaQkNope)) * kMlaKvLora);
        uint4* dp = reinterpret_cast<uint4*>(dst_base);
        for (uint32_t i = threadIdx.x; i < 64u; i += blockDim.x) {
            dp[i] = k31_ld_stream_u4(sp + i);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4)
void k_k31rt_transpose_head_512_128_bf16(
    const __nv_bfloat16* __restrict__ src, /* [H_loc, 512, 128] */
    __nv_bfloat16*       __restrict__ dst, /* [H_loc, 128, 512] */
    uint32_t H_loc)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t d = blockIdx.y; /* 0..127 */
    if (h < H_loc && d < 128u) {
        const __nv_bfloat16* sh = src + static_cast<size_t>(h) * (kMlaKvLora * 128u);
        __nv_bfloat16* dh = dst + (static_cast<size_t>(h) * 128u + d) * kMlaKvLora;
        for (uint32_t r = threadIdx.x; r < kMlaKvLora; r += blockDim.x) {
            dh[r] = __ldg(&sh[static_cast<size_t>(r) * 128u + d]);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4)
void k_k31rt_f16_to_bf16(
    const __half*  __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(__half2float(__ldg(&src[i])));
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4)
void k_k31rt_slice_cols_f32(
    const float* __restrict__ src, /* [M, full_K] */
    float*       __restrict__ dst, /* [M, loc_K] */
    uint32_t M, uint32_t full_K, uint32_t col_off, uint32_t loc_K)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && c < loc_K) {
        dst[static_cast<size_t>(m) * loc_K + c] = src[static_cast<size_t>(m) * full_K + col_off + c];
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4)
void k_k31rt_embed_mxfp8(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ ue8m0_scales,
    const int32_t* __restrict__ ids,
    float*         __restrict__ out,
    uint32_t M, uint32_t H, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && c < H) {
        const size_t tok = static_cast<size_t>(ids[m]);
        const uint32_t gpr = H >> 5u;
        const float sc = ue8m0_to_f32(__ldg(&ue8m0_scales[tok * gpr + (c >> 5u)]));
        const float v  = fp8_e4m3_to_f32(__ldg(&w_fp8[tok * H + c]));
        out[static_cast<size_t>(m) * H + c] = v * sc * scale;
    }
    BE_PDL_TAIL();
}

/* Grouped Ragged-JANGT Prefill: Gather lat_x[tok_idx[r]] * inv_su[le] -> FWHT-128 -> BF16 [M_pad, K].
 * Grid: M_pad blocks, Block: 256 (8 warps x 32 lanes). Zero-pads rows [R..M_pad). 0 spills, PDL-clean! */
static __global__ __launch_bounds__(256, 4)
void k_k31rt_gather_invsu_fwht128_bf16_pad(
    const float*   __restrict__ x_in,     /* [M, K] FP32 */
    const int32_t* __restrict__ tok_idx,  /* [R] token row indices */
    const __half*  __restrict__ inv_su_e, /* [K] F16 pre-folded (jt_inv_dpre * jt_su) for expert le */
    __nv_bfloat16* __restrict__ out_bf16, /* [M_pad, K] BF16 */
    uint32_t R, uint32_t M_pad, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t r = blockIdx.x;
    if (r < M_pad && (K & 127u) == 0u) {
        const uint32_t warp   = threadIdx.x >> 5u;
        const uint32_t lane   = threadIdx.x & 31u;
        const uint32_t n_b128 = K >> 7u;
        __nv_bfloat16* dst    = out_bf16 + static_cast<size_t>(r) * K;
        if (r < R) {
            const uint32_t tok = static_cast<uint32_t>(tok_idx[r]);
            const float* xr    = x_in + static_cast<size_t>(tok) * K;
            for (uint32_t b = warp; b < n_b128; b += 8u) {
                const uint32_t base = (b << 7u) + (lane << 2u);
                const float4 xv = *reinterpret_cast<const float4*>(xr + base);
                float a0 = xv.x, a1 = xv.y, a2 = xv.z, a3 = xv.w;
                if (inv_su_e != nullptr) {
                    const uint2 s2 = *reinterpret_cast<const uint2*>(inv_su_e + base);
                    const uint16_t u0 = static_cast<uint16_t>(s2.x & 0xFFFFu);
                    const uint16_t u1 = static_cast<uint16_t>(s2.x >> 16u);
                    const uint16_t u2 = static_cast<uint16_t>(s2.y & 0xFFFFu);
                    const uint16_t u3 = static_cast<uint16_t>(s2.y >> 16u);
                    a0 *= __half2float(__ushort_as_half(u0));
                    a1 *= __half2float(__ushort_as_half(u1));
                    a2 *= __half2float(__ushort_as_half(u2));
                    a3 *= __half2float(__ushort_as_half(u3));
                }
                k31_warp_fwht128(a0, a1, a2, a3, lane);
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(a0, a1);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(a2, a3);
                *reinterpret_cast<uint2*>(dst + base) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&p0),
                    *reinterpret_cast<const uint32_t*>(&p1));
            }
        } else {
            for (uint32_t b = warp; b < n_b128; b += 8u) {
                const uint32_t base = (b << 7u) + (lane << 2u);
                *reinterpret_cast<uint2*>(dst + base) = make_uint2(0u, 0u);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Grouped Ragged-JANGT Prefill: Fused SiTU-GLU * w2_inv_su[le] -> FWHT-128 -> BF16 [M_pad, I_ff].
 * Grid: M_pad blocks, Block: 256 (8 warps x 32 lanes). Zero-pads rows [R..M_pad). 0 spills, PDL-clean! */
static __global__ __launch_bounds__(256, 4)
void k_k31rt_situ_invsu_fwht128_bf16_pad(
    const float*   __restrict__ gate,     /* [M_pad, I_ff] FP32 */
    const float*   __restrict__ up,       /* [M_pad, I_ff] FP32 */
    const __half*  __restrict__ inv_su_e, /* [I_ff] F16 pre-folded w2 (jt_inv_dpre * jt_su) */
    __nv_bfloat16* __restrict__ out_bf16, /* [M_pad, I_ff] BF16 */
    uint32_t R, uint32_t M_pad, uint32_t I_ff,
    float beta, float lin_beta)
{
    BE_PDL_ENTRY();
    const uint32_t r = blockIdx.x;
    if (r < M_pad && (I_ff & 127u) == 0u) {
        const uint32_t warp   = threadIdx.x >> 5u;
        const uint32_t lane   = threadIdx.x & 31u;
        const uint32_t n_b128 = I_ff >> 7u;
        __nv_bfloat16* dst    = out_bf16 + static_cast<size_t>(r) * I_ff;
        if (r < R) {
            const float* gr    = gate + static_cast<size_t>(r) * I_ff;
            const float* ur    = up   + static_cast<size_t>(r) * I_ff;
            const float inv_b  = 1.0f / beta;
            const float inv_lb = (lin_beta > 0.0f) ? (1.0f / lin_beta) : 0.0f;
            for (uint32_t b = warp; b < n_b128; b += 8u) {
                const uint32_t base = (b << 7u) + (lane << 2u);
                const float4 gv = *reinterpret_cast<const float4*>(gr + base);
                const float4 uv = *reinterpret_cast<const float4*>(ur + base);
                float a0 = k31_situ_f32(gv.x, uv.x, beta, inv_b, lin_beta, inv_lb);
                float a1 = k31_situ_f32(gv.y, uv.y, beta, inv_b, lin_beta, inv_lb);
                float a2 = k31_situ_f32(gv.z, uv.z, beta, inv_b, lin_beta, inv_lb);
                float a3 = k31_situ_f32(gv.w, uv.w, beta, inv_b, lin_beta, inv_lb);
                if (inv_su_e != nullptr) {
                    const uint2 s2 = *reinterpret_cast<const uint2*>(inv_su_e + base);
                    const uint16_t u0 = static_cast<uint16_t>(s2.x & 0xFFFFu);
                    const uint16_t u1 = static_cast<uint16_t>(s2.x >> 16u);
                    const uint16_t u2 = static_cast<uint16_t>(s2.y & 0xFFFFu);
                    const uint16_t u3 = static_cast<uint16_t>(s2.y >> 16u);
                    a0 *= __half2float(__ushort_as_half(u0));
                    a1 *= __half2float(__ushort_as_half(u1));
                    a2 *= __half2float(__ushort_as_half(u2));
                    a3 *= __half2float(__ushort_as_half(u3));
                }
                k31_warp_fwht128(a0, a1, a2, a3, lane);
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(a0, a1);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(a2, a3);
                *reinterpret_cast<uint2*>(dst + base) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&p0),
                    *reinterpret_cast<const uint32_t*>(&p1));
            }
        } else {
            for (uint32_t b = warp; b < n_b128; b += 8u) {
                const uint32_t base = (b << 7u) + (lane << 2u);
                *reinterpret_cast<uint2*>(dst + base) = make_uint2(0u, 0u);
            }
        }
    }
    BE_PDL_TAIL();
}

/* PDL-Clean Gather Rows for Small-Expert (cnt <= 2) Batched GEMV Fallback. */
static __global__ __launch_bounds__(256, 4)
void k_k31rt_gather_rows_f32(
    const float*   __restrict__ src,
    const int32_t* __restrict__ idx,
    float*         __restrict__ dst,
    uint32_t R, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (r < R && c < K) {
        dst[static_cast<size_t>(r) * K + c] = src[static_cast<size_t>(idx[r]) * K + c];
    }
    BE_PDL_TAIL();
}

/* PDL-Clean Weighted Scatter-Add for Single-Expert TC GEMM Output (distinct idx per expert!). */
static __global__ __launch_bounds__(256, 4)
void k_k31rt_scatter_add_weighted_f32(
    const float*   __restrict__ src,
    const int32_t* __restrict__ idx,
    const float*   __restrict__ wts,
    float*         __restrict__ dst,
    uint32_t R, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (r < R && c < K) {
        const size_t di = static_cast<size_t>(idx[r]) * K + c;
        dst[di] = fmaf(wts[r], src[static_cast<size_t>(r) * K + c], dst[di]);
    }
    BE_PDL_TAIL();
}

/* Deterministic Atomic-Free CSR Scatter-Add for Batched Small Experts (cnt <= 2).
 * Grid: dim3((K + 255) / 256, U), Block: 256. Each CTA owns a distinct token row comb_toks[u]. */
static __global__ __launch_bounds__(256, 4)
void k_k31rt_small_combine_indexed(
    const float*   __restrict__ down_slots, /* [S_chunk, K] FP32 */
    const int32_t* __restrict__ comb_slots, /* [S_chunk] slot idx per CSR entry */
    const float*   __restrict__ comb_wts,   /* [S_chunk] routing weight per CSR entry */
    const int32_t* __restrict__ comb_toks,  /* [U] unique token row index */
    const int32_t* __restrict__ comb_offs,  /* [U + 1] CSR offsets */
    float*         __restrict__ y_out,      /* [M, K] FP32 accumulated in-place */
    uint32_t U, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t u = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (u < U && c < K) {
        const int32_t beg  = comb_offs[u];
        const int32_t end  = comb_offs[u + 1u];
        const uint32_t tok = static_cast<uint32_t>(comb_toks[u]);
        float acc = y_out[static_cast<size_t>(tok) * K + c];
        for (int32_t p = beg; p < end; ++p) {
            const uint32_t s = static_cast<uint32_t>(comb_slots[p]);
            acc = fmaf(down_slots[static_cast<size_t>(s) * K + c], comb_wts[p], acc);
        }
        y_out[static_cast<size_t>(tok) * K + c] = acc;
    }
    BE_PDL_TAIL();
}

/* Zero-Spill 3D BF16 MoE Gate + Up + Exact SiTU-GLU (for unquantized BF16 Kimi-K3.1 checkpoints).
 * Grid: dim3((I_loc + 3) / 4, M * top_k), Block: 128 (4 warps x 32 lanes). Law-7 0-ULP! */
static __global__ __launch_bounds__(128, 4)
void k_k31rt_bf16_moe_gu_situ(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const int32_t*       __restrict__ top_ids, /* [M * top_k] */
    const float*         __restrict__ x_in,    /* [M, K] */
    float*               __restrict__ act_out, /* [M * top_k, I_loc] */
    uint32_t M, uint32_t top_k, uint32_t E_loc,
    uint32_t I_loc, uint32_t K,
    uint32_t stride_n_g, uint32_t row_off_g,
    uint32_t stride_n_u, uint32_t row_off_u,
    float beta, float lin_beta,
    uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t ms   = blockIdx.y;
    if (row < I_loc && ms < M * top_k) {
        const int32_t gid = top_ids[ms];
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
            const uint32_t local_e = static_cast<uint32_t>(gid) - ep_start;
            if (local_e < E_loc) {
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
                        const uint4 gv = k31_ld_stream_u4(wg4 + i);
                        const uint4 uv = k31_ld_stream_u4(wu4 + i);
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
                ag = k31_warp_sum(ag);
                au = k31_warp_sum(au);
                if (lane == 0u) {
                    const float inv_b  = 1.0f / beta;
                    const float inv_lb = (lin_beta > 0.0f) ? (1.0f / lin_beta) : 0.0f;
                    act_out[static_cast<size_t>(ms) * I_loc + row] =
                        k31_situ_f32(ag, au, beta, inv_b, lin_beta, inv_lb);
                }
            } else if (lane == 0u) {
                act_out[static_cast<size_t>(ms) * I_loc + row] = 0.0f;
            }
        } else if (lane == 0u) {
            act_out[static_cast<size_t>(ms) * I_loc + row] = 0.0f;
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Spill 3D BF16 MoE Down + Deterministic Fixed-Order Weighted Combine. Law-7 0-ULP!
 * Grid: dim3((H_out + 3) / 4, M), Block: 128 (4 warps x 32 lanes). */
static __global__ __launch_bounds__(128, 4)
void k_k31rt_bf16_moe_down_combine(
    const __nv_bfloat16* __restrict__ w_down,  /* [E_loc, H_out, I_loc] */
    const int32_t*       __restrict__ top_ids, /* [M, top_k] */
    const float*         __restrict__ top_w,   /* [M, top_k] */
    const float*         __restrict__ act_in,  /* [M, top_k, I_loc] */
    float*               __restrict__ y_out,   /* [M, H_out] */
    uint32_t M, uint32_t top_k, uint32_t E_loc,
    uint32_t H_out, uint32_t I_loc,
    uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row < H_out && m < M) {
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
            const __nv_bfloat16* wd = w_down + (static_cast<size_t>(local_e) * H_out + row) * I_loc;
            float acc = 0.0f;
            if (vec8 && ((reinterpret_cast<uintptr_t>(wd) & 15ULL) == 0ULL) &&
                        ((reinterpret_cast<uintptr_t>(ar) & 15ULL) == 0ULL)) {
                const uint32_t k8 = I_loc >> 3u;
                const uint4* wd4 = reinterpret_cast<const uint4*>(wd);
                const float4* a4 = reinterpret_cast<const float4*>(ar);
                for (uint32_t i = lane; i < k8; i += 32u) {
                    const uint4 dv = k31_ld_stream_u4(wd4 + i);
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
            const float dot = k31_warp_sum(acc);
            if (lane == 0u) tot = fmaf(dot, top_w[ms], tot);
        }
        if (lane == 0u) {
            y_out[static_cast<size_t>(m) * H_out + row] = tot;
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 2. Host Utility Helpers, Unified K31Linear (BeMatrix + Native Q8 + Native Q6),
 *    and Ragged JANGT / 3D / BF16 MoE Loaders
 * ============================================================================ */

static inline size_t k31_roce_shard_cap(size_t chunk_elems, uint32_t tp_ws) noexcept {
    const size_t ws = std::max<size_t>(tp_ws, 1u);
    const size_t raw = (chunk_elems + ws - 1u) / ws;
    return (raw + 31u) & ~static_cast<size_t>(31u);
}

static inline std::string k31_resolve_moe_experts_prefix(
    const TensorStore& ts, const std::string& mp, uint32_t ep_start)
{
    const std::string sw = mp + ".switch_mlp";
    const std::string sw0 = sw + "." + std::to_string(ep_start);
    if (ts.has(sw + ".gate_proj.jt_packed") || ts.has(sw + ".gate_proj.tq2_packed") ||
        ts.has(sw + ".gate_proj.weight") || ts.has(sw + ".gate_proj.weight_packed") ||
        ts.has(sw + ".gate_proj.trellis") ||
        ts.has(sw + ".gate_up_proj.jt_packed") || ts.has(sw + ".gate_up_proj.tq2_packed") ||
        ts.has(sw + ".gate_up_proj.weight") || ts.has(sw + ".gate_up_proj.trellis") ||
        ts.has(sw + ".w1.jt_packed") || ts.has(sw + ".w1.tq2_packed") ||
        ts.has(sw + ".w1.weight") || ts.has(sw + ".w1.trellis") ||
        ts.has(sw0 + ".w1.jt_packed") || ts.has(sw0 + ".w1.weight") || ts.has(sw0 + ".w1.trellis") ||
        ts.has(sw0 + ".gate_proj.weight") || ts.has(sw0 + ".gate_proj.weight_packed") ||
        ts.has(sw0 + ".gate_proj.trellis")) {
        return sw;
    }
    return mp + ".experts";
}

static inline bool k31_tp_partition(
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

static inline uint32_t k31_b16_local_rows(uint32_t full_rows, uint32_t tp_rank, uint32_t tp_ws) {
    if (tp_ws <= 1u || (full_rows & 15u) != 0u) return full_rows;
    const uint32_t n_blks  = full_rows >> 4u;
    const uint32_t my_blks = (n_blks > tp_rank) ? (((n_blks - 1u - tp_rank) / tp_ws) + 1u) : 0u;
    return my_blks << 4u;
}

static inline uint64_t k31_host_avail_bytes() {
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

static inline bool k31_is_file(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static inline bool k31_is_dir(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static inline std::string k31_parent_dir(const std::string& p) {
    size_t end = p.size();
    while (end > 1u && p[end - 1u] == '/') --end;
    const size_t sl = p.rfind('/', end - 1u);
    if (sl == std::string::npos) return ".";
    if (sl == 0u) return "/";
    return p.substr(0u, sl);
}

static inline std::string k31_basename(const std::string& p) {
    size_t end = p.size();
    while (end > 1u && p[end - 1u] == '/') --end;
    const size_t sl = p.rfind('/', end - 1u);
    return (sl == std::string::npos) ? p.substr(0u, end) : p.substr(sl + 1u, end - sl - 1u);
}

static inline void k31_invalidate_fp8_x(be_engine* e) {
    if (e) e->bf16_x_last_ptr = nullptr;
#ifdef BE_HAS_CUBLASLT
    if (e) e->fp8_pf.invalidate_x_cache();
#endif
}

static inline void k31_precompute_sw(be_engine* e, BeMatrix& m) {
#ifdef BE_HAS_CUBLASLT
    if (e && m.kind == MAT_JANG_AFFINE) {
        bloodengine::spark::prefill::SparkFp8PrefillEngine::precompute_affine_sw(m, e->stream);
    }
#else
    (void)e; (void)m;
#endif
}

static inline bool k31_has_linear(const TensorStore& ts, const std::string& prefix) {
    return (ts.has(prefix + ".q8_weight") && ts.has(prefix + ".q8_scale")) ||
           (ts.has(prefix + ".q6_packed") && ts.has(prefix + ".q6_scale") && ts.has(prefix + ".q6_bias")) ||
           has_any_matrix(ts, prefix);
}

static inline uint32_t k31_probe_mat_rows(const TensorStore& ts, const std::string& prefix, uint32_t fallback = 0u) {
    static const char* const kSfx[] = {
        ".q8_weight", ".q6_packed", ".weight", ".jt_packed", ".tq2_packed",
        ".weight_packed", ".qweight", "._weight_qdata"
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

/* Unified Linear Weight Container: BeMatrix (BF16/F16/F32/FP8/MXFP8/NVFP4/Affine/JANGT/JANGH2)
 * PLUS native Kimi-K3.1 Q8 (I8 + F16 scale) and Group-64 Q6 (U8 3B/4w + F16 scale + F16 bias). */
struct K31Linear {
    enum Kind : uint8_t { KIND_NONE = 0, KIND_BE = 1, KIND_Q8 = 2, KIND_Q6 = 3 };
    Kind     kind = KIND_NONE;
    bool     pool_owned = false;
    uint32_t N = 0u, K = 0u;
    BeMatrix be{};

    /* Native Q8 */
    int8_t*  d_q8_w = nullptr; /* [N, K] */
    __half*  d_q8_s = nullptr; /* [N] */

    /* Native Q6 */
    uint8_t* d_q6_p = nullptr; /* [N, 3*K/4] */
    __half*  d_q6_s = nullptr; /* [N, K/64] */
    __half*  d_q6_b = nullptr; /* [N, K/64] */

    /* Optional bias (FP32 [N]) */
    float*   d_bias = nullptr;

    bool valid() const { return kind != KIND_NONE && N > 0u && K > 0u; }

    void free_gpu() {
        be.free_gpu();
        if (!pool_owned) {
            if (d_q8_w) { cudaFree(d_q8_w); }
            if (d_q8_s) { cudaFree(d_q8_s); }
            if (d_q6_p) { cudaFree(d_q6_p); }
            if (d_q6_s) { cudaFree(d_q6_s); }
            if (d_q6_b) { cudaFree(d_q6_b); }
        }
        d_q8_w = nullptr; d_q8_s = nullptr;
        d_q6_p = nullptr; d_q6_s = nullptr; d_q6_b = nullptr;
        if (d_bias) { cudaFree(d_bias); d_bias = nullptr; }
        pool_owned = false;
        kind = KIND_NONE;
        N = K = 0u;
    }
};

/* Load K31Linear with arbitrary aligned [r_start, r_start + r_cnt) x [c_start, c_start + c_cnt) slice.
 * Always performs 1 contiguous disk read per tensor (ZERO row-by-row O_DIRECT loops!). */
static inline bool k31_load_linear_slice(
    be_engine* e,
    const TensorStore& ts,
    const std::string& prefix,
    uint32_t full_N, uint32_t r_start, uint32_t r_cnt,
    uint32_t full_K, uint32_t c_start, uint32_t c_cnt,
    K31Linear& out,
    uint64_t& tot_bytes,
    bool allow_bias = true,
    uint32_t tp_rank = 0u,
    bloodengine::spark::BeWeightPool* pool = nullptr)
{
    out.free_gpu();
    if (r_cnt == 0u || c_cnt == 0u || r_start + r_cnt > full_N || c_start + c_cnt > full_K) return false;
    const bool bias_ok = allow_bias && ((c_cnt == full_K) || (tp_rank == 0u));

    /* 1. Native Kimi-K3.1 Q8 (.q8_weight I8 [N, K] + .q8_scale F16 [N]) */
    if (ts.has(prefix + ".q8_weight") && ts.has(prefix + ".q8_scale")) {
        const TensorEntry* pw = ts.get(prefix + ".q8_weight");
        const TensorEntry* ps = ts.get(prefix + ".q8_scale");
        if (!pw || !ps || pw->shape.size() != 2 || pw->shape[0] != full_N || pw->shape[1] != full_K) {
            return false;
        }
        std::vector<int8_t> hw(static_cast<size_t>(r_cnt) * c_cnt);
        if (c_start == 0u && c_cnt == full_K) {
            ts.read_named(prefix + ".q8_weight",
                          static_cast<uint64_t>(r_start) * full_K,
                          hw.data(), hw.size());
        } else {
            std::vector<int8_t> raw_w(static_cast<size_t>(r_cnt) * full_K);
            ts.read_named(prefix + ".q8_weight",
                          static_cast<uint64_t>(r_start) * full_K,
                          raw_w.data(), raw_w.size());
            for (uint32_t r = 0u; r < r_cnt; ++r) {
                memcpy(hw.data() + static_cast<size_t>(r) * c_cnt,
                       raw_w.data() + static_cast<size_t>(r) * full_K + c_start,
                       c_cnt);
            }
        }
        const size_t sesz = (ps->dtype == "F32") ? 4u : 2u;
        std::vector<uint8_t> raw_s(static_cast<size_t>(r_cnt) * sesz);
        ts.read_named(prefix + ".q8_scale", static_cast<uint64_t>(r_start) * sesz, raw_s.data(), raw_s.size());
        std::vector<uint16_t> hs(r_cnt);
        if (ps->dtype == "F16") {
            memcpy(hs.data(), raw_s.data(), static_cast<size_t>(r_cnt) * 2ULL);
        } else {
            for (uint32_t r = 0u; r < r_cnt; ++r) {
                hs[r] = host_f32_to_fp16_bits(host_elem_to_f32(raw_s.data(), ps->dtype, r));
            }
        }
        bool ow = false, os = false;
        out.d_q8_w = static_cast<int8_t*>(k31_alloc_slab(hw.size(), pool, ow));
        out.d_q8_s = static_cast<__half*>(k31_alloc_slab(hs.size() * 2ULL, pool, os));
        if (!out.d_q8_w || !out.d_q8_s || (ow != os)) {
            if (out.d_q8_w && !ow) cudaFree(out.d_q8_w);
            if (out.d_q8_s && !os) cudaFree(out.d_q8_s);
            out.d_q8_w = nullptr; out.d_q8_s = nullptr;
            out.free_gpu();
            return false;
        }
        out.pool_owned = ow;
        cudaMemcpy(out.d_q8_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_q8_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += hw.size() + hs.size() * 2ULL;
        if (bias_ok && ts.has(prefix + ".bias")) {
            load_vec_f32(ts, prefix + ".bias", &out.d_bias, nullptr, &tot_bytes, r_start, r_cnt);
        }
        out.kind = K31Linear::KIND_Q8;
        out.N = r_cnt;
        out.K = c_cnt;
        return true;
    }

    /* 2. Native Kimi-K3.1 Q6 (.q6_packed U8 [N, 3*K/4] + .q6_scale F16 [N, K/64] + .q6_bias F16 [N, K/64]) */
    if (ts.has(prefix + ".q6_packed") && ts.has(prefix + ".q6_scale") && ts.has(prefix + ".q6_bias")) {
        const TensorEntry* pp = ts.get(prefix + ".q6_packed");
        const TensorEntry* ps = ts.get(prefix + ".q6_scale");
        const TensorEntry* pb = ts.get(prefix + ".q6_bias");
        if (!pp || !ps || !pb || (full_K & 63u) != 0u || (c_start & 63u) != 0u || (c_cnt & 63u) != 0u) {
            return false;
        }
        const uint32_t rb_full = (full_K * 3u) >> 2u;
        const uint32_t rb_loc  = (c_cnt * 3u) >> 2u;
        const uint32_t cb_off  = (c_start * 3u) >> 2u;
        const uint32_t g_full  = full_K >> 6u;
        const uint32_t g_loc   = c_cnt >> 6u;
        const uint32_t g_off   = c_start >> 6u;
        if (pp->shape.size() != 2 || pp->shape[0] != full_N || pp->shape[1] != rb_full) return false;

        std::vector<uint8_t> hp(static_cast<size_t>(r_cnt) * rb_loc);
        if (c_start == 0u && c_cnt == full_K) {
            ts.read_named(prefix + ".q6_packed", static_cast<uint64_t>(r_start) * rb_full, hp.data(), hp.size());
        } else {
            std::vector<uint8_t> raw_p(static_cast<size_t>(r_cnt) * rb_full);
            ts.read_named(prefix + ".q6_packed", static_cast<uint64_t>(r_start) * rb_full, raw_p.data(), raw_p.size());
            for (uint32_t r = 0u; r < r_cnt; ++r) {
                memcpy(hp.data() + static_cast<size_t>(r) * rb_loc,
                       raw_p.data() + static_cast<size_t>(r) * rb_full + cb_off,
                       rb_loc);
            }
        }

        auto load_f16_2d_slice = [&](const std::string& tname, const TensorEntry* te, std::vector<uint16_t>& dst) {
            const size_t esz = (te->dtype == "F32") ? 4u : 2u;
            std::vector<uint8_t> raw(static_cast<size_t>(r_cnt) * g_full * esz);
            ts.read_named(tname, static_cast<uint64_t>(r_start) * g_full * esz, raw.data(), raw.size());
            dst.resize(static_cast<size_t>(r_cnt) * g_loc);
            for (uint32_t r = 0u; r < r_cnt; ++r) {
                uint16_t* dr = dst.data() + static_cast<size_t>(r) * g_loc;
                const uint8_t* sr = raw.data() + (static_cast<size_t>(r) * g_full + g_off) * esz;
                if (te->dtype == "F16") {
                    memcpy(dr, sr, static_cast<size_t>(g_loc) * 2ULL);
                } else {
                    for (uint32_t g = 0u; g < g_loc; ++g) {
                        dr[g] = host_f32_to_fp16_bits(host_elem_to_f32(sr, te->dtype, g));
                    }
                }
            }
        };
        std::vector<uint16_t> hs, hb;
        load_f16_2d_slice(prefix + ".q6_scale", ps, hs);
        load_f16_2d_slice(prefix + ".q6_bias",  pb, hb);

        bool op = false, os = false, ob = false;
        out.d_q6_p = static_cast<uint8_t*>(k31_alloc_slab(hp.size(), pool, op));
        out.d_q6_s = static_cast<__half*>(k31_alloc_slab(hs.size() * 2ULL, pool, os));
        out.d_q6_b = static_cast<__half*>(k31_alloc_slab(hb.size() * 2ULL, pool, ob));
        if (!out.d_q6_p || !out.d_q6_s || !out.d_q6_b || (op != os) || (op != ob)) {
            if (out.d_q6_p && !op) cudaFree(out.d_q6_p);
            if (out.d_q6_s && !os) cudaFree(out.d_q6_s);
            if (out.d_q6_b && !ob) cudaFree(out.d_q6_b);
            out.d_q6_p = nullptr; out.d_q6_s = nullptr; out.d_q6_b = nullptr;
            out.free_gpu();
            return false;
        }
        out.pool_owned = op;
        cudaMemcpy(out.d_q6_p, hp.data(), hp.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_q6_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_q6_b, hb.data(), hb.size() * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += hp.size() + hs.size() * 2ULL + hb.size() * 2ULL;
        if (bias_ok && ts.has(prefix + ".bias")) {
            load_vec_f32(ts, prefix + ".bias", &out.d_bias, nullptr, &tot_bytes, r_start, r_cnt);
        }
        out.kind = K31Linear::KIND_Q6;
        out.N = r_cnt;
        out.K = c_cnt;
        return true;
    }

    /* 3. Generic BloodEngine BeMatrix (BF16/F16/F32/BF12/FP8/MXFP8/NVFP4/Affine/JANGT/JANGH2/EXL3)
     *    CRITICAL: Never force BE_WEIGHT_BF12 on native EXL3 (.trellis) so EXL3 runs 100% natively on GPU! */
    const uint32_t wm = ts.has(prefix + ".trellis") ? 0u : (e ? e->opts.weight_mode : 0u);
    if (!load_matrix(ts, prefix, r_cnt, full_K, 0u, 0u, 1u, wm,
                     out.be, tot_bytes, bias_ok, r_start, {}, c_start, c_cnt)) {
        return false;
    }
    k31_precompute_sw(e, out.be);
    out.kind = K31Linear::KIND_BE;
    out.N = out.be.N;
    out.K = out.be.K;
    return true;
}

/* Helper: run tiled BF16 Tensor-Core GEMM via e->lt_handle for Q8/Q6/Ragged-JANGT on M >= 16.
 * Supports arbitrary M_rows (no M_pad required -> safe for !y_has_mpad!) and arbitrary N_full/nc. */
#ifdef BE_HAS_CUBLASLT
static inline bool k31_run_cublaslt_bf16_tile(
    be_engine* e,
    const __nv_bfloat16* w_tile_bf16, /* [nc, K] row-major -> col-major [K, nc] */
    const __nv_bfloat16* x_bf16,      /* [M_rows, K] row-major -> col-major [K, M_rows] */
    float* d_y_row0,                  /* [M_rows, N_full] row-major */
    uint32_t M_rows, uint32_t N_full, uint32_t n0, uint32_t nc, uint32_t K)
{
    if (!e || !e->lt_handle || M_rows == 0u || nc == 0u || (K & 7u) != 0u) return false;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, nc,     K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, M_rows, K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F,  nc, M_rows, N_full);

    const be_engine::LtAlgoKey lkey{ M_rows, nc, N_full, K };
    auto ok_it = e->lt_algo_ok.find(lkey);
    bool has_algo = false;
    cublasLtMatmulAlgo_t algo{};
    if (ok_it == e->lt_algo_ok.end()) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_cap = 4ULL << 20;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap, sizeof(ws_cap));
        cublasLtMatmulHeuristicResult_t hr{};
        int ret_cnt = 0;
        if (cublasLtMatmulAlgoGetHeuristic(e->lt_handle, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &hr, &ret_cnt) == CUBLAS_STATUS_SUCCESS && ret_cnt > 0) {
            has_algo = true;
            algo = hr.algo;
            e->lt_algo_cache[lkey] = algo;
        }
        cublasLtMatmulPreferenceDestroy(pref);
        e->lt_algo_ok[lkey] = has_algo;
    } else if (ok_it->second) {
        has_algo = true;
        algo = e->lt_algo_cache[lkey];
    }

    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = has_algo ? cublasLtMatmul(
        e->lt_handle, opDesc, &alpha, w_tile_bf16, aDesc, x_bf16, bDesc,
        &beta, d_y_row0 + n0, cDesc, d_y_row0 + n0, cDesc, &algo, e->d_lt_ws, 4ULL << 20, e->stream)
        : CUBLAS_STATUS_NOT_SUPPORTED;
    if (st == CUBLAS_STATUS_SUCCESS) e->cur_launches++;
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return (st == CUBLAS_STATUS_SUCCESS);
}
#endif

/* Unified Linear Dispatch:
 *   - M = 1..15 (Decode & SpecDec Verify): exact 0-ULP Law-7 LDG128NA PDL GEMV (NEVER touches M=1..8 latency!).
 *   - M >= 16   (Prefill / Batched Verify): L2-resident tiled LDG128NA dequant-to-BF16 + cuBLASLt BF16 TC GEMM
 *               with sibling-projection d_bf16_x caching and automatic M-chunking for large K (12288/33792/43008)
 *               and exact M-row output for !y_has_mpad! */
static inline void k31_run_linear(
    be_engine* e,
    const K31Linear& w,
    const float* d_x,
    float* d_y,
    uint32_t M,
    bool y_has_mpad = true,
    const BeMatrix* pf_hint = nullptr,
    bloodengine::spark::exl3::Exl3TiledPrefillScratch* exl3_pf_sc = nullptr)
{
    if (!e || !w.valid() || M == 0u) return;
    if (w.kind == K31Linear::KIND_BE) {
        if (M == 1u && w.be.kind == MAT_BF16 && w.be.d_w != nullptr &&
            w.be.d_bias == nullptr && w.be.d_signs == nullptr &&
            (w.be.K & 7u) == 0u &&
            ((reinterpret_cast<uintptr_t>(w.be.d_w) & 15ULL) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(d_x)      & 15ULL) == 0ULL)) {
            k31_pdl_launch(e->stream, dim3((w.be.N + 7u) / 8u), dim3(128u), frontier_pdl_enabled(),
                           k_k31_bf16_gemv_2r_m1,
                           reinterpret_cast<const __nv_bfloat16*>(w.be.d_w), d_x, d_y, w.be.N, w.be.K);
            e->cur_launches++;
            return;
        }
#ifdef BE_HAS_CUBLASLT
        if (M >= 16u && w.be.kind == MAT_EXL3 && !e->exact_prefill_parity &&
            e->lt_handle != nullptr && exl3_pf_sc != nullptr &&
            (w.be.exl3_n_pad & 127u) == 0u && (w.be.K & 127u) == 0u) {
            if (bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                    e->lt_handle, *exl3_pf_sc,
                    reinterpret_cast<const uint16_t*>(w.be.d_w), w.be.d_exl3_su, w.be.d_exl3_sv,
                    d_x, d_y, M, w.be.exl3_n_pad, w.be.K, w.be.bits, w.be.exl3_variant,
                    bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream,
                    frontier_pdl_enabled(), w.be.N) == cudaSuccess) {
                e->cur_launches += 4u;
                if (w.be.d_bias != nullptr) {
                    const size_t tot = static_cast<size_t>(M) * w.be.N;
                    k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        d_y, w.be.d_bias, M, w.be.N);
                    e->cur_launches++;
                }
                return;
            }
        }
#else
        (void)exl3_pf_sc;
#endif
        run_linear(e, w.be, d_x, d_y, M, true, pf_hint);
        return;
    }

    const bool use_pdl = frontier_pdl_enabled();
    bool ran_tc = false;
#ifdef BE_HAS_CUBLASLT
    if (!e->exact_prefill_parity && M >= 16u && e->lt_handle && e->d_bf16_x && e->d_bf16_w &&
        (w.K & 7u) == 0u &&
        static_cast<size_t>(w.K) * 16ULL <= e->bf16_w_cap &&
        static_cast<size_t>(w.K) <= e->bf16_x_cap) {
        const uint32_t max_m_by_x = static_cast<uint32_t>(e->bf16_x_cap / w.K);
        const uint32_t M_pad_all  = (M + 15u) & ~15u;
        const bool can_single_pad = y_has_mpad && (M_pad_all <= e->alloc_m_rows) && (M_pad_all <= max_m_by_x);
        uint32_t m_chunk = can_single_pad ? M : std::min<uint32_t>(M, max_m_by_x);
        if (m_chunk < M && m_chunk >= 16u) m_chunk &= ~15u;

        /* L2-cache-resident BF16 weight tile: <= 16 MiB (8M BF16 elems) so dequant -> TC hits GB10 24 MiB L2! */
        uint32_t max_rows_cap = static_cast<uint32_t>(e->bf16_w_cap / w.K);
        if (max_rows_cap >= 16u) max_rows_cap &= ~15u;
        uint32_t n_tile = max_rows_cap;
        if (w.N <= max_rows_cap && static_cast<size_t>(w.N) * w.K <= (10ULL << 20)) {
            n_tile = w.N;
        } else {
            uint32_t l2_rows = static_cast<uint32_t>((8ULL << 20) / w.K);
            if (l2_rows >= 64u) l2_rows &= ~63u;
            else if (l2_rows >= 16u) l2_rows &= ~15u;
            l2_rows = std::clamp<uint32_t>(l2_rows, 16u, 2048u);
            n_tile = std::min<uint32_t>(l2_rows, max_rows_cap);
        }
        if (n_tile == 0u) n_tile = std::min<uint32_t>(w.N, static_cast<uint32_t>(e->bf16_w_cap / w.K));

        bool all_ok = (m_chunk > 0u) && (n_tile > 0u);
        for (uint32_t m0 = 0u; all_ok && m0 < M; m0 += m_chunk) {
            const uint32_t mc = std::min<uint32_t>(m_chunk, M - m0);
            const uint32_t m_lt = (can_single_pad && m0 == 0u && mc == M) ? M_pad_all : mc;
            const bool single_full = (m0 == 0u && mc == M);
            const bool x_cache_hit = single_full &&
                                     (e->bf16_x_last_ptr == d_x) &&
                                     (e->bf16_x_last_m == m_lt) &&
                                     (e->bf16_x_last_k == w.K);
            if (!x_cache_hit) {
                k31_pdl_launch(e->stream, dim3(m_lt), dim3(256u), use_pdl,
                               k_k31_f32_to_bf16_rows,
                               d_x + static_cast<size_t>(m0) * w.K, e->d_bf16_x, mc, m_lt, w.K);
                e->cur_launches++;
                if (single_full) {
                    e->bf16_x_last_ptr = d_x;
                    e->bf16_x_last_m   = m_lt;
                    e->bf16_x_last_k   = w.K;
                } else {
                    e->bf16_x_last_ptr = nullptr;
                }
            }
            float* d_y_chunk = d_y + static_cast<size_t>(m0) * w.N;
            for (uint32_t n0 = 0u; all_ok && n0 < w.N; n0 += n_tile) {
                const uint32_t nc = std::min<uint32_t>(n_tile, w.N - n0);
                if (w.kind == K31Linear::KIND_Q8) {
                    k31_pdl_launch(e->stream, k31_q8_dequant_grid(nc, w.K), dim3(256u), use_pdl,
                                   k_k31_q8_dequant_bf16,
                                   w.d_q8_w, w.d_q8_s, e->d_bf16_w, n0, nc, w.K, 0u);
                } else {
                    k31_pdl_launch(e->stream, k31_q6_dequant_grid(nc, w.K), dim3(128u), use_pdl,
                                   k_k31_q6_dequant_bf16,
                                   w.d_q6_p, w.d_q6_s, w.d_q6_b, e->d_bf16_w, n0, nc, w.K, 0u);
                }
                e->cur_launches++;
                all_ok = k31_run_cublaslt_bf16_tile(e, e->d_bf16_w, e->d_bf16_x, d_y_chunk, m_lt, w.N, n0, nc, w.K);
            }
        }
        ran_tc = all_ok;
    }
#else
    (void)y_has_mpad;
#endif

    if (!ran_tc) {
        if (w.kind == K31Linear::KIND_Q8) {
            if (M == 1u) {
                if ((w.K & 15u) == 0u &&
                    ((reinterpret_cast<uintptr_t>(w.d_q8_w) & 15ULL) == 0ULL) &&
                    ((reinterpret_cast<uintptr_t>(d_x)      & 15ULL) == 0ULL)) {
                    k31_pdl_launch(e->stream, dim3((w.N + 7u) / 8u), dim3(128u), use_pdl,
                                   k_k31_q8_gemv_2r_m1,
                                   w.d_q8_w, w.d_q8_s, d_x, d_y, w.N, w.K);
                } else {
                    k31_pdl_launch(e->stream, dim3((w.N + 3u) / 4u, 1u), dim3(128u), use_pdl,
                                   k_k31_q8_gemv,
                                   w.d_q8_w, w.d_q8_s, d_x, d_y, 1u, w.N, w.K);
                }
            } else if (M <= 4u) {
                k31_pdl_launch(e->stream, dim3((w.N + 3u) / 4u, 1u), dim3(128u), use_pdl,
                               k_k31_q8_gemv_multi<4u>,
                               w.d_q8_w, w.d_q8_s, d_x, d_y, M, w.N, w.K);
            } else {
                k31_pdl_launch(e->stream, dim3((w.N + 3u) / 4u, (M + 7u) / 8u), dim3(128u), use_pdl,
                               k_k31_q8_gemv_multi<8u>,
                               w.d_q8_w, w.d_q8_s, d_x, d_y, M, w.N, w.K);
            }
        } else {
            if (M == 1u) {
                k31_pdl_launch(e->stream, dim3((w.N + 3u) / 4u, 1u), dim3(128u), use_pdl,
                               k_k31_q6_gemv,
                               w.d_q6_p, w.d_q6_s, w.d_q6_b, d_x, d_y, 1u, w.N, w.K);
            } else if (M <= 4u) {
                k31_pdl_launch(e->stream, dim3((w.N + 3u) / 4u, 1u), dim3(128u), use_pdl,
                               k_k31_q6_gemv_multi<4u>,
                               w.d_q6_p, w.d_q6_s, w.d_q6_b, d_x, d_y, M, w.N, w.K);
            } else {
                k31_pdl_launch(e->stream, dim3((w.N + 3u) / 4u, (M + 7u) / 8u), dim3(128u), use_pdl,
                               k_k31_q6_gemv_multi<8u>,
                               w.d_q6_p, w.d_q6_s, w.d_q6_b, d_x, d_y, M, w.N, w.K);
            }
        }
        e->cur_launches++;
    }
    if (w.d_bias != nullptr) {
        const size_t tot = static_cast<size_t>(M) * w.N;
        k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
            d_y, w.d_bias, M, w.N);
        e->cur_launches++;
    }
}

/* Dequantize a loaded kv_b_proj K31Linear [H_loc * 256, 512] of ANY codec (Q8, Q6, BF16,
 * F16, F32, BF12, JANGT, JANGH2, Affine, MXFP8, Block-FP8, NVFP4, NF4) into absorbed
 * W_KC [H_loc, 128, 512] BF16 and W_VC [H_loc, 128, 512] BF16! */
static inline bool k31_dequant_kv_b_to_kc_vc_bf16(
    const K31Linear& lin, uint32_t H_loc,
    __nv_bfloat16** out_kc, __nv_bfloat16** out_vc,
    cudaStream_t stream, uint64_t& tot_bytes,
    bloodengine::spark::BeWeightPool* pool = nullptr,
    bool* out_pool_owned = nullptr)
{
    *out_kc = nullptr;
    *out_vc = nullptr;
    if (out_pool_owned) *out_pool_owned = false;
    const uint32_t N = H_loc * (kMlaQkNope + kMlaVDim); /* H_loc * 256 */
    const uint32_t K = kMlaKvLora;                      /* 512 */
    if (!lin.valid() || lin.N != N || lin.K != K) return false;

    const size_t half_elems = static_cast<size_t>(H_loc) * kMlaQkNope * K;
    const size_t half_bytes = half_elems * sizeof(__nv_bfloat16);
    bool own_kc = false, own_vc = false;
    *out_kc = static_cast<__nv_bfloat16*>(k31_alloc_slab(half_bytes, pool, own_kc));
    *out_vc = static_cast<__nv_bfloat16*>(k31_alloc_slab(half_bytes, pool, own_vc));
    if (!*out_kc || !*out_vc || (own_kc != own_vc)) {
        if (*out_kc && !own_kc) cudaFree(*out_kc);
        if (*out_vc && !own_vc) cudaFree(*out_vc);
        *out_kc = *out_vc = nullptr;
        return false;
    }
    if (out_pool_owned) *out_pool_owned = own_kc;

    const __nv_bfloat16* src_bf16 = nullptr;
    __nv_bfloat16* d_tmp = nullptr;
    const size_t tot_elems = static_cast<size_t>(N) * K;
    const unsigned b256 = static_cast<unsigned>((tot_elems + 255ULL) / 256ULL);

    if (lin.kind == K31Linear::KIND_BE && lin.be.kind == MAT_BF16) {
        src_bf16 = reinterpret_cast<const __nv_bfloat16*>(lin.be.d_w);
    } else {
        if (cudaMalloc(&d_tmp, tot_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
            if (!own_kc) { cudaFree(*out_kc); cudaFree(*out_vc); }
            *out_kc = *out_vc = nullptr;
            if (out_pool_owned) *out_pool_owned = false;
            return false;
        }
        bool ok = true;
        if (lin.kind == K31Linear::KIND_Q8) {
            k_k31_q8_dequant_bf16<<<k31_q8_dequant_grid(N, K), 256, 0, stream>>>(
                lin.d_q8_w, lin.d_q8_s, d_tmp, 0u, N, K);
        } else if (lin.kind == K31Linear::KIND_Q6) {
            k_k31_q6_dequant_bf16<<<k31_q6_dequant_grid(N, K), 128, 0, stream>>>(
                lin.d_q6_p, lin.d_q6_s, lin.d_q6_b, d_tmp, 0u, N, K);
        } else {
            const BeMatrix& m = lin.be;
            if (m.kind == MAT_F32) {
                k_eng_f32_to_bf16<<<b256, 256, 0, stream>>>(reinterpret_cast<const float*>(m.d_w), d_tmp, tot_elems);
            } else if (m.kind == MAT_F16) {
                k_k31rt_f16_to_bf16<<<b256, 256, 0, stream>>>(reinterpret_cast<const __half*>(m.d_w), d_tmp, tot_elems);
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
                          reinterpret_cast<const uint16_t*>(m.d_w), m.d_exl3_su, m.d_exl3_sv, d_tmp,
                          m.exl3_n_pad, m.K, 0u, N, m.bits, m.exl3_variant,
                          stream, frontier_pdl_enabled()) == cudaSuccess);
            } else {
                ok = false;
            }
        }
        if (!ok) {
            cudaFree(d_tmp);
            if (!own_kc) { cudaFree(*out_kc); cudaFree(*out_vc); }
            *out_kc = *out_vc = nullptr;
            if (out_pool_owned) *out_pool_owned = false;
            return false;
        }
        src_bf16 = d_tmp;
    }

    k_k31rt_split_kvb_bf16<<<dim3(H_loc, 256u), 64, 0, stream>>>(src_bf16, *out_kc, *out_vc, H_loc);
    cudaStreamSynchronize(stream);
    if (d_tmp) cudaFree(d_tmp);
    tot_bytes += half_bytes * 2ULL;
    return true;
}

/* Optional Pre-Split w_kc / w_vc BF16 loader */
static inline bool k31_load_presplit_w_kc_w_vc_bf16(
    const TensorStore& ts, const std::string& ap,
    uint32_t head_start, uint32_t H_loc,
    __nv_bfloat16** out_kc, __nv_bfloat16** out_vc,
    cudaStream_t stream, uint64_t& tot_bytes)
{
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

    const bool kc_128_512 = (tkc->shape[1] == kMlaQkNope && tkc->shape[2] == kMlaKvLora);
    const bool kc_512_128 = (tkc->shape[1] == kMlaKvLora && tkc->shape[2] == kMlaQkNope);
    const bool vc_128_512 = (tvc->shape[1] == kMlaVDim   && tvc->shape[2] == kMlaKvLora);
    const bool vc_512_128 = (tvc->shape[1] == kMlaKvLora && tvc->shape[2] == kMlaVDim);
    if ((!kc_128_512 && !kc_512_128) || (!vc_128_512 && !vc_512_128)) return false;

    const size_t head_elems = static_cast<size_t>(kMlaQkNope) * kMlaKvLora;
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
    if ((kc_512_128 || vc_512_128) && cudaMalloc(&d_tmp, loc_bytes) != cudaSuccess) {
        cudaFree(*out_kc); cudaFree(*out_vc);
        *out_kc = *out_vc = nullptr;
        return false;
    }
    if (kc_128_512) {
        cudaMemcpy(*out_kc, hkc.data(), loc_bytes, cudaMemcpyHostToDevice);
    } else {
        cudaMemcpy(d_tmp, hkc.data(), loc_bytes, cudaMemcpyHostToDevice);
        k_k31rt_transpose_head_512_128_bf16<<<dim3(H_loc, kMlaQkNope), 256, 0, stream>>>(d_tmp, *out_kc, H_loc);
    }
    if (vc_128_512) {
        cudaMemcpy(*out_vc, hvc.data(), loc_bytes, cudaMemcpyHostToDevice);
    } else {
        cudaMemcpy(d_tmp, hvc.data(), loc_bytes, cudaMemcpyHostToDevice);
        k_k31rt_transpose_head_512_128_bf16<<<dim3(H_loc, kMlaVDim), 256, 0, stream>>>(d_tmp, *out_vc, H_loc);
    }
    if (d_tmp) {
        cudaStreamSynchronize(stream);
        cudaFree(d_tmp);
    }
    tot_bytes += loc_bytes * 2ULL;
    return true;
}

/* Load a 2D BF16/F16/F32 matrix into device BF16 with optional Block-16 cyclic row sharding */
static inline bool k31_load_mat_bf16_b16(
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
    if (b16_cyclic && (tp_ws <= 1u || (full_rows & 15u) != 0u)) b16_cyclic = false;
    const uint32_t n_loc = b16_cyclic ? k31_b16_local_rows(full_rows, tp_rank, tp_ws) : full_rows;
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
            const uint8_t* srow = raw.data() + static_cast<size_t>(sr) * cols * esz;
            for (uint32_t c = 0u; c < cols; ++c) {
                dst[c] = host_f32_to_bf16(host_elem_to_f32(srow, te->dtype, c));
            }
        }
    }
    if (cudaMalloc(out_d, tot * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
    cudaMemcpy(*out_d, hbf.data(), tot * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    tot_bytes += tot * sizeof(__nv_bfloat16);
    out_rows = n_loc;
    return true;
}

/* Load LM Head with Block-16 cyclic sharding across TP=1/2/3/4 (handles uneven TP=3 {54624,54608,54608}!) */
static inline bool k31_load_lm_head_b16(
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

    const uint32_t n_loc = k31_b16_local_rows(V, tp_rank, tp_ws);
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

    /* 2. Dense BF16 / F16 / F32 LM head (direct Block-16 chunk reads!) */
    const std::string wname = ts.has(lm_name + ".weight") ? (lm_name + ".weight") : lm_name;
    const TensorEntry* pw = ts.get(wname);
    if (pw && pw->shape.size() == 2 && pw->shape[0] == V && pw->shape[1] == H &&
        (pw->dtype == "BF16" || pw->dtype == "F16" || pw->dtype == "F32")) {
        const size_t esz = (pw->dtype == "F32") ? 4u : 2u;
        const size_t rb  = static_cast<size_t>(H) * esz;
        std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * rb);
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

    return load_matrix(ts, lm_name, V, H, 0u, 0u, 1u, 0u, out, tot_bytes, false);
}

/* Unified embedding gather supporting all BloodEngine embedding codecs (+ TP row-sharded dense) */
static inline bool k31_embed_lookup(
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
        if (!frontier_allreduce_f32(e, d_out, static_cast<size_t>(M) * H, "k31_embed_ar")) return false;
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
        k_k31rt_embed_mxfp8<<<g, 256, 0, e->stream>>>(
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

/* Pre-fold Block-AttnRes score vector cw = res_norm * res_proj (F32 [H]) on GPU */
static inline bool k31_load_res_cw(
    const TensorStore& ts,
    const std::string& norm_name,
    const std::string& proj_name,
    uint32_t H,
    float** out_cw,
    cudaStream_t stream,
    uint64_t& tot_bytes)
{
    *out_cw = nullptr;
    float *d_n = nullptr, *d_p = nullptr;
    uint32_t ln = 0u, lp = 0u;
    uint64_t tmp_b = 0u;
    if (!load_vec_f32(ts, norm_name, &d_n, &ln, &tmp_b) ||
        !load_vec_f32(ts, proj_name, &d_p, &lp, &tmp_b) ||
        ln != H || lp != H) {
        if (d_n) cudaFree(d_n);
        if (d_p) cudaFree(d_p);
        return false;
    }
    if (cudaMalloc(out_cw, static_cast<size_t>(H) * sizeof(float)) != cudaSuccess) {
        cudaFree(d_n); cudaFree(d_p);
        return false;
    }
    k_k31_fold_res_cw<<<(H + 255u) / 256u, 256, 0, stream>>>(d_n, d_p, *out_cw, H);
    cudaStreamSynchronize(stream);
    cudaFree(d_n);
    cudaFree(d_p);
    tot_bytes += static_cast<size_t>(H) * sizeof(float);
    return true;
}

/* ============================================================================
 * 3. Native Ragged JANGT L=12 V=2 MoE Arena Container (100% CYBER-JANGT Match)
 *    + 3D MXFP8 / BF16 MoE Fallback Loaders
 * ============================================================================ */

struct K31RaggedJangtMoe {
    bool     loaded = false;
    bool     pool_owned = false;
    bool     strata_offloaded = false;
    uint32_t strata_layer_idx = 0u;
    uint32_t E_loc = 0u;
    uint32_t ep_start = 0u, ep_end = 0u;
    uint32_t K_lat = 0u, I_ff = 0u;

    /* Flat per-layer packed GPU arenas (3 allocs/layer instead of 2688!) */
    uint32_t* d_w1_arena = nullptr;
    uint32_t* d_w3_arena = nullptr;
    uint32_t* d_w2_arena = nullptr;

    /* Per-expert metadata on device (length E_loc) */
    uint64_t* d_w1_ptrs = nullptr;
    uint64_t* d_w3_ptrs = nullptr;
    uint64_t* d_w2_ptrs = nullptr;
    int32_t*  d_w1_W    = nullptr;
    int32_t*  d_w2_W    = nullptr;
    int32_t*  d_p0      = nullptr;
    int32_t*  d_p1      = nullptr;

    /* Per-expert byte offsets inside a Strata GPU slot (used when strata_offloaded == true) */
    uint32_t* d_strata_off_w1 = nullptr;
    uint32_t* d_strata_off_w3 = nullptr;
    uint32_t* d_strata_off_w2 = nullptr;
    std::vector<uint32_t> h_strata_off_w1, h_strata_off_w3, h_strata_off_w2;

    /* Host mirror for M >= 17 grouped TC prefill dispatch (zero D2H readback!) */
    std::vector<uint64_t> h_w1_ptrs, h_w3_ptrs, h_w2_ptrs;
    std::vector<int32_t>  h_w1_W, h_w2_W, h_p0, h_p1;

    /* Flat scales & pre-folded (jt_inv_dpre * jt_su) F16 tables */
    __half*   d_w1_scale   = nullptr; /* [E_loc, I_ff] */
    __half*   d_w3_scale   = nullptr; /* [E_loc, I_ff] */
    __half*   d_w2_scale   = nullptr; /* [E_loc, K_lat] */
    __half*   d_w13_inv_su = nullptr; /* [E_loc, K_lat] */
    __half*   d_w2_inv_su  = nullptr; /* [E_loc, I_ff] */

    void free_gpu() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        if (pool_owned) {
            d_w1_arena = d_w3_arena = d_w2_arena = nullptr;
        } else {
            cf(d_w1_arena); cf(d_w3_arena); cf(d_w2_arena);
        }
        cf(d_w1_ptrs); cf(d_w3_ptrs); cf(d_w2_ptrs);
        cf(d_w1_W); cf(d_w2_W); cf(d_p0); cf(d_p1);
        cf(d_strata_off_w1); cf(d_strata_off_w3); cf(d_strata_off_w2);
        cf(d_w1_scale); cf(d_w3_scale); cf(d_w2_scale);
        cf(d_w13_inv_su); cf(d_w2_inv_su);
        h_strata_off_w1.clear(); h_strata_off_w3.clear(); h_strata_off_w2.clear();
        h_w1_ptrs.clear(); h_w3_ptrs.clear(); h_w2_ptrs.clear();
        h_w1_W.clear(); h_w2_W.clear(); h_p0.clear(); h_p1.clear();
        loaded = false;
        pool_owned = false;
        strata_offloaded = false;
        strata_layer_idx = 0u;
        E_loc = ep_start = ep_end = K_lat = I_ff = 0u;
    }

    /* Exact packed U32 words per row for Ragged JANGT L=12 V=2:
     *   unpadded = ceil((Q * 2*(p0+p1) + 12) / 32), padded (+1 sentinel word in CYBER-JANGT) = unpadded + 1. */
    static uint32_t words_per_row_unpadded(uint32_t K, int32_t p0, int32_t p1) {
        const uint32_t q = K >> 3u;
        const uint32_t step_bits = 2u * static_cast<uint32_t>(p0 + p1);
        return (q * step_bits + 12u + 31u) >> 5u;
    }

    static bool words_match_kpat(uint32_t K, uint32_t W, int32_t p0, int32_t p1) {
        const uint32_t w0 = words_per_row_unpadded(K, p0, p1);
        return (W == w0) || (W == w0 + 1u);
    }

    /* Infer (p0, p1) from packed row word count W and input dimension K (exact for all 6 bitrates!). */
    static bool infer_p0_p1(uint32_t K, uint32_t W, int32_t& out_p0, int32_t& out_p1) {
        static constexpr float kRates[6] = { 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 2.0f };
        for (float r : kRates) {
            int32_t p0 = 0, p1 = 0;
            if (k31_jangt_kpat(r, p0, p1) && words_match_kpat(K, W, p0, p1)) {
                out_p0 = p0;
                out_p1 = p1;
                return true;
            }
        }
        return false;
    }

    bool load(const TensorStore& ts, const std::string& exp_pfx,
              uint32_t ep0, uint32_t ep1, uint32_t k_lat, uint32_t i_ff,
              uint64_t& tot_bytes,
              bloodengine::spark::BeWeightPool* pool = nullptr)
    {
        free_gpu();
        if (ep1 <= ep0 || (k_lat & 127u) != 0u || (i_ff & 127u) != 0u) return false;
        const uint32_t eloc = ep1 - ep0;
        const std::string e0p = exp_pfx + "." + std::to_string(ep0);
        if (!ts.has(e0p + ".w1.jt_packed") || !ts.has(e0p + ".w3.jt_packed") || !ts.has(e0p + ".w2.jt_packed")) {
            return false;
        }

        /* Read layer-level sign vectors jt_su_gu [K_lat], jt_su_dn [I_ff] (I8 in {-1,+1} or F32/F16/BF16) */
        auto read_su = [&](const std::string& name, uint32_t len, std::vector<float>& dst) {
            dst.assign(len, 1.0f);
            const TensorEntry* te = ts.get(name);
            if (!te) return;
            std::vector<uint8_t> raw;
            if (!ts.read_tensor_host(name, raw)) return;
            if (te->dtype == "I8" && raw.size() >= len) {
                const int8_t* p = reinterpret_cast<const int8_t*>(raw.data());
                for (uint32_t i = 0u; i < len; ++i) dst[i] = static_cast<float>(p[i]);
            } else if ((te->dtype == "F32" || te->dtype == "F16" || te->dtype == "BF16") &&
                       raw.size() >= len * (te->dtype == "F32" ? 4u : 2u)) {
                for (uint32_t i = 0u; i < len; ++i) dst[i] = host_elem_to_f32(raw.data(), te->dtype, i);
            }
        };
        std::vector<float> su_gu, su_dn;
        read_su(exp_pfx + ".jt_su_gu", k_lat, su_gu);
        read_su(exp_pfx + ".jt_su_dn", i_ff,  su_dn);

        /* Optional layer-level jt_kbits [E_full] F16/F32 */
        std::vector<float> h_kbits;
        if (const TensorEntry* tkb = ts.get(exp_pfx + ".jt_kbits")) {
            std::vector<uint8_t> rkb;
            if (ts.read_tensor_host(exp_pfx + ".jt_kbits", rkb)) {
                const uint32_t nk = static_cast<uint32_t>(tkb->shape.empty() ? 0 : tkb->shape[0]);
                h_kbits.resize(nk);
                for (uint32_t i = 0u; i < nk; ++i) h_kbits[i] = host_elem_to_f32(rkb.data(), tkb->dtype, i);
            }
        }

        /* Pass 1: Measure exact arena word offsets & (p0, p1) for every local expert (16-word aligned!) */
        h_w1_W.resize(eloc, 0);
        h_w2_W.resize(eloc, 0);
        h_p0.resize(eloc, 0);
        h_p1.resize(eloc, 0);
        std::vector<size_t> off1(eloc, 0u), off2(eloc, 0u);
        size_t tot_w1_words = 0u, tot_w2_words = 0u;
        auto align16 = [](size_t x) { return (x + 15ULL) & ~15ULL; };

        for (uint32_t le = 0u; le < eloc; ++le) {
            const uint32_t eg = ep0 + le;
            const std::string ep = exp_pfx + "." + std::to_string(eg);
            const TensorEntry* tw1 = ts.get(ep + ".w1.jt_packed");
            const TensorEntry* tw3 = ts.get(ep + ".w3.jt_packed");
            const TensorEntry* tw2 = ts.get(ep + ".w2.jt_packed");
            if (!tw1 || !tw3 || !tw2 || tw1->shape.size() != 2 || tw3->shape.size() != 2 || tw2->shape.size() != 2 ||
                tw1->shape[0] != i_ff || tw3->shape[0] != i_ff || tw2->shape[0] != k_lat ||
                tw1->shape[1] != tw3->shape[1]) {
                return false;
            }
            const uint32_t w1 = static_cast<uint32_t>(tw1->shape[1]);
            const uint32_t w2 = static_cast<uint32_t>(tw2->shape[1]);
            int32_t p0 = 0, p1 = 0;
            bool ok_rate = false;
            if (eg < h_kbits.size()) {
                int32_t kp0 = 0, kp1 = 0;
                if (k31_jangt_kpat(h_kbits[eg], kp0, kp1) &&
                    words_match_kpat(k_lat, w1, kp0, kp1) &&
                    words_match_kpat(i_ff,  w2, kp0, kp1)) {
                    p0 = kp0;
                    p1 = kp1;
                    ok_rate = true;
                }
            }
            if (!ok_rate && !infer_p0_p1(k_lat, w1, p0, p1)) return false;
            if (!words_match_kpat(i_ff, w2, p0, p1)) return false;

            h_w1_W[le] = static_cast<int32_t>(w1);
            h_w2_W[le] = static_cast<int32_t>(w2);
            h_p0[le]   = p0;
            h_p1[le]   = p1;
            off1[le]   = tot_w1_words;
            off2[le]   = tot_w2_words;
            tot_w1_words += align16(static_cast<size_t>(i_ff)  * w1);
            tot_w2_words += align16(static_cast<size_t>(k_lat) * w2);
        }

        /* Pass 2: One contiguous read per expert tensor -> packed flat host arenas (NO row-by-row DIO!) */
        std::vector<uint32_t> hw1_ar(tot_w1_words, 0u);
        std::vector<uint32_t> hw3_ar(tot_w1_words, 0u);
        std::vector<uint32_t> hw2_ar(tot_w2_words, 0u);
        std::vector<uint16_t> hw1_sc(static_cast<size_t>(eloc) * i_ff, 0u);
        std::vector<uint16_t> hw3_sc(static_cast<size_t>(eloc) * i_ff, 0u);
        std::vector<uint16_t> hw2_sc(static_cast<size_t>(eloc) * k_lat, 0u);
        std::vector<uint16_t> hw13_isu(static_cast<size_t>(eloc) * k_lat, 0u);
        std::vector<uint16_t> hw2_isu(static_cast<size_t>(eloc) * i_ff, 0u);

        struct ExpEntries {
            const TensorEntry *w1, *w3, *w2, *s1, *s3, *s2, *i1, *i2;
        };
        std::vector<ExpEntries> ents(eloc);
        for (uint32_t le = 0u; le < eloc; ++le) {
            const std::string ep = exp_pfx + "." + std::to_string(ep0 + le);
            ents[le] = {
                ts.get(ep + ".w1.jt_packed"), ts.get(ep + ".w3.jt_packed"), ts.get(ep + ".w2.jt_packed"),
                ts.get(ep + ".w1.jt_scale"),  ts.get(ep + ".w3.jt_scale"),  ts.get(ep + ".w2.jt_scale"),
                ts.get(ep + ".w1.jt_inv_dpre"), ts.get(ep + ".w2.jt_inv_dpre")
            };
            if (!ents[le].w1 || !ents[le].w3 || !ents[le].w2 || !ents[le].s1 || !ents[le].s3 || !ents[le].s2) {
                return false;
            }
        }

        const bool ok_io = frontier_parallel_experts(eloc, ts.use_dio, [&](uint32_t le, DioSliceCache& dio, bool use_dio) -> bool {
            const auto& en = ents[le];
            const size_t n1 = static_cast<size_t>(i_ff)  * static_cast<size_t>(h_w1_W[le]);
            const size_t n2 = static_cast<size_t>(k_lat) * static_cast<size_t>(h_w2_W[le]);
            if (!frontier_dio_read_entry(dio, use_dio, en.w1, 0ULL, hw1_ar.data() + off1[le], n1 * 4ULL) ||
                !frontier_dio_read_entry(dio, use_dio, en.w3, 0ULL, hw3_ar.data() + off1[le], n1 * 4ULL) ||
                !frontier_dio_read_entry(dio, use_dio, en.w2, 0ULL, hw2_ar.data() + off2[le], n2 * 4ULL)) {
                return false;
            }
            auto read_f16 = [&](const TensorEntry* te, uint32_t len, uint16_t* dst, const std::vector<float>* mul_su) -> bool {
                if (!te) return false;
                const size_t esz = (te->dtype == "F32") ? 4u : 2u;
                std::vector<uint8_t> raw(static_cast<size_t>(len) * esz);
                if (!frontier_dio_read_entry(dio, use_dio, te, 0ULL, raw.data(), raw.size())) return false;
                if (!mul_su && te->dtype == "F16") {
                    memcpy(dst, raw.data(), static_cast<size_t>(len) * 2ULL);
                } else {
                    for (uint32_t i = 0u; i < len; ++i) {
                        float v = host_elem_to_f32(raw.data(), te->dtype, i);
                        if (mul_su) v *= (*mul_su)[i];
                        dst[i] = host_f32_to_fp16_bits(v);
                    }
                }
                return true;
            };
            if (!read_f16(en.s1, i_ff,  hw1_sc.data() + static_cast<size_t>(le) * i_ff,  nullptr) ||
                !read_f16(en.s3, i_ff,  hw3_sc.data() + static_cast<size_t>(le) * i_ff,  nullptr) ||
                !read_f16(en.s2, k_lat, hw2_sc.data() + static_cast<size_t>(le) * k_lat, nullptr)) {
                return false;
            }
            if (en.i1) {
                if (!read_f16(en.i1, k_lat, hw13_isu.data() + static_cast<size_t>(le) * k_lat, &su_gu)) return false;
            } else {
                for (uint32_t c = 0u; c < k_lat; ++c) hw13_isu[static_cast<size_t>(le) * k_lat + c] = host_f32_to_fp16_bits(su_gu[c]);
            }
            if (en.i2) {
                if (!read_f16(en.i2, i_ff, hw2_isu.data() + static_cast<size_t>(le) * i_ff, &su_dn)) return false;
            } else {
                for (uint32_t c = 0u; c < i_ff; ++c) hw2_isu[static_cast<size_t>(le) * i_ff + c] = host_f32_to_fp16_bits(su_dn[c]);
            }
            return true;
        });
        if (!ok_io) return false;

        /* Pass 3: Allocate flat GPU arenas (from BePageKinds weight pool when active) + device pointer tables */
        bool ow1 = false, ow3 = false, ow2 = false;
        d_w1_arena = static_cast<uint32_t*>(k31_alloc_slab(hw1_ar.size() * 4ULL, pool, ow1));
        d_w3_arena = static_cast<uint32_t*>(k31_alloc_slab(hw3_ar.size() * 4ULL, pool, ow3));
        d_w2_arena = static_cast<uint32_t*>(k31_alloc_slab(hw2_ar.size() * 4ULL, pool, ow2));
        if (!d_w1_arena || !d_w3_arena || !d_w2_arena || (ow1 != ow3) || (ow1 != ow2)) {
            if (d_w1_arena && !ow1) cudaFree(d_w1_arena);
            if (d_w3_arena && !ow3) cudaFree(d_w3_arena);
            if (d_w2_arena && !ow2) cudaFree(d_w2_arena);
            d_w1_arena = d_w3_arena = d_w2_arena = nullptr;
            free_gpu();
            return false;
        }
        pool_owned = ow1;
        if (cudaMalloc(&d_w1_ptrs,    eloc * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_w3_ptrs,    eloc * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_w2_ptrs,    eloc * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_w1_W,       eloc * sizeof(int32_t))  != cudaSuccess ||
            cudaMalloc(&d_w2_W,       eloc * sizeof(int32_t))  != cudaSuccess ||
            cudaMalloc(&d_p0,         eloc * sizeof(int32_t))  != cudaSuccess ||
            cudaMalloc(&d_p1,         eloc * sizeof(int32_t))  != cudaSuccess ||
            cudaMalloc(&d_w1_scale,   hw1_sc.size()   * 2ULL) != cudaSuccess ||
            cudaMalloc(&d_w3_scale,   hw3_sc.size()   * 2ULL) != cudaSuccess ||
            cudaMalloc(&d_w2_scale,   hw2_sc.size()   * 2ULL) != cudaSuccess ||
            cudaMalloc(&d_w13_inv_su, hw13_isu.size() * 2ULL) != cudaSuccess ||
            cudaMalloc(&d_w2_inv_su,  hw2_isu.size()  * 2ULL) != cudaSuccess) {
            free_gpu();
            return false;
        }

        h_w1_ptrs.resize(eloc);
        h_w3_ptrs.resize(eloc);
        h_w2_ptrs.resize(eloc);
        for (uint32_t le = 0u; le < eloc; ++le) {
            h_w1_ptrs[le] = reinterpret_cast<uint64_t>(d_w1_arena + off1[le]);
            h_w3_ptrs[le] = reinterpret_cast<uint64_t>(d_w3_arena + off1[le]);
            h_w2_ptrs[le] = reinterpret_cast<uint64_t>(d_w2_arena + off2[le]);
        }

        cudaMemcpy(d_w1_arena,   hw1_ar.data(),    hw1_ar.size()   * 4ULL, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w3_arena,   hw3_ar.data(),    hw3_ar.size()   * 4ULL, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w2_arena,   hw2_ar.data(),    hw2_ar.size()   * 4ULL, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w1_ptrs,    h_w1_ptrs.data(), eloc * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w3_ptrs,    h_w3_ptrs.data(), eloc * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w2_ptrs,    h_w2_ptrs.data(), eloc * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w1_W,       h_w1_W.data(),    eloc * sizeof(int32_t),  cudaMemcpyHostToDevice);
        cudaMemcpy(d_w2_W,       h_w2_W.data(),    eloc * sizeof(int32_t),  cudaMemcpyHostToDevice);
        cudaMemcpy(d_p0,         h_p0.data(),      eloc * sizeof(int32_t),  cudaMemcpyHostToDevice);
        cudaMemcpy(d_p1,         h_p1.data(),      eloc * sizeof(int32_t),  cudaMemcpyHostToDevice);
        cudaMemcpy(d_w1_scale,   hw1_sc.data(),    hw1_sc.size()   * 2ULL, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w3_scale,   hw3_sc.data(),    hw3_sc.size()   * 2ULL, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w2_scale,   hw2_sc.data(),    hw2_sc.size()   * 2ULL, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w13_inv_su, hw13_isu.data(),  hw13_isu.size() * 2ULL, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w2_inv_su,  hw2_isu.data(),   hw2_isu.size()  * 2ULL, cudaMemcpyHostToDevice);

        tot_bytes += (hw1_ar.size() + hw3_ar.size() + hw2_ar.size()) * 4ULL
                   + (hw1_sc.size() + hw3_sc.size() + hw2_sc.size() + hw13_isu.size() + hw2_isu.size()) * 2ULL
                   + eloc * (3ULL * sizeof(uint64_t) + 4ULL * sizeof(int32_t));
        E_loc    = eloc;
        ep_start = ep0;
        ep_end   = ep1;
        K_lat    = k_lat;
        I_ff     = i_ff;
        loaded   = true;
        return true;
    }

    /* Wave 26D Strata NVMe Meta-Only Loader:
     *   - Loads ONLY tiny scales & inv_dpre (2.69 GB across all 92 layers) via coalesced O_DIRECT spans!
     *   - Leaves 341 GB packed trellis weights (`w1/w2/w3.jt_packed`) on NVMe, registering 1 single
     *     contiguous `CONTIGUOUS_BLOB` extent per expert whenever back-to-back in the same shard
     *     (100.0% of Kimi-K3.1-Pro-CYBER-JANGT -> read_amp = 1.000, mincore = 0.00 MB!). */
    bool load_strata_meta(
        const TensorStore& ts, const std::string& exp_pfx,
        uint32_t ep0, uint32_t ep1, uint32_t k_lat, uint32_t i_ff,
        uint32_t strata_li,
        std::unordered_map<std::string, uint32_t>& shard_map,
        std::vector<std::string>& shard_paths,
        std::vector<BeStrataExpertDesc>& out_descs,
        uint64_t& out_exp_bytes,
        uint32_t& out_max_exp_bytes,
        uint64_t& tot_bytes)
    {
        free_gpu();
        if (ts.is_gguf || ep1 <= ep0 || (k_lat & 127u) != 0u || (i_ff & 127u) != 0u) return false;
        const uint32_t eloc = ep1 - ep0;
        const std::string e0p = exp_pfx + "." + std::to_string(ep0);
        if (!ts.has(e0p + ".w1.jt_packed") || !ts.has(e0p + ".w3.jt_packed") || !ts.has(e0p + ".w2.jt_packed")) {
            return false;
        }

        auto get_file_idx = [&](const std::string& path) -> uint32_t {
            auto it = shard_map.find(path);
            if (it != shard_map.end()) return it->second;
            const uint32_t idx = static_cast<uint32_t>(shard_paths.size());
            shard_map.emplace(path, idx);
            shard_paths.push_back(path);
            return idx;
        };

        auto read_su = [&](const std::string& name, uint32_t len, std::vector<float>& dst) {
            dst.assign(len, 1.0f);
            const TensorEntry* te = ts.get(name);
            if (!te) return;
            std::vector<uint8_t> raw;
            if (!ts.read_tensor_host(name, raw)) return;
            if (te->dtype == "I8" && raw.size() >= len) {
                const int8_t* p = reinterpret_cast<const int8_t*>(raw.data());
                for (uint32_t i = 0u; i < len; ++i) dst[i] = static_cast<float>(p[i]);
            } else if ((te->dtype == "F32" || te->dtype == "F16" || te->dtype == "BF16") &&
                       raw.size() >= len * (te->dtype == "F32" ? 4u : 2u)) {
                for (uint32_t i = 0u; i < len; ++i) dst[i] = host_elem_to_f32(raw.data(), te->dtype, i);
            }
        };
        std::vector<float> su_gu, su_dn;
        read_su(exp_pfx + ".jt_su_gu", k_lat, su_gu);
        read_su(exp_pfx + ".jt_su_dn", i_ff,  su_dn);

        std::vector<float> h_kbits;
        if (const TensorEntry* tkb = ts.get(exp_pfx + ".jt_kbits")) {
            std::vector<uint8_t> rkb;
            if (ts.read_tensor_host(exp_pfx + ".jt_kbits", rkb)) {
                const uint32_t nk = static_cast<uint32_t>(tkb->shape.empty() ? 0 : tkb->shape[0]);
                h_kbits.resize(nk);
                for (uint32_t i = 0u; i < nk; ++i) h_kbits[i] = host_elem_to_f32(rkb.data(), tkb->dtype, i);
            }
        }

        h_w1_W.resize(eloc, 0);
        h_w2_W.resize(eloc, 0);
        h_p0.resize(eloc, 0);
        h_p1.resize(eloc, 0);
        h_strata_off_w1.resize(eloc, 0u);
        h_strata_off_w3.resize(eloc, 0u);
        h_strata_off_w2.resize(eloc, 0u);
        out_descs.clear();
        out_descs.resize(eloc);

        struct ScaleJob {
            const TensorEntry* te;
            uint32_t le;
            uint8_t  kind; /* 0=s1, 1=s3, 2=s2, 3=i1, 4=i2 */
        };
        std::vector<ScaleJob> sjobs;
        sjobs.reserve(static_cast<size_t>(eloc) * 5u);
        std::vector<uint8_t> has_i1(eloc, 0u), has_i2(eloc, 0u);

        for (uint32_t le = 0u; le < eloc; ++le) {
            const uint32_t eg = ep0 + le;
            const std::string ep = exp_pfx + "." + std::to_string(eg);
            const TensorEntry* tw1 = ts.get(ep + ".w1.jt_packed");
            const TensorEntry* tw3 = ts.get(ep + ".w3.jt_packed");
            const TensorEntry* tw2 = ts.get(ep + ".w2.jt_packed");
            const TensorEntry* ts1 = ts.get(ep + ".w1.jt_scale");
            const TensorEntry* ts3 = ts.get(ep + ".w3.jt_scale");
            const TensorEntry* ts2 = ts.get(ep + ".w2.jt_scale");
            const TensorEntry* ti1 = ts.get(ep + ".w1.jt_inv_dpre");
            const TensorEntry* ti2 = ts.get(ep + ".w2.jt_inv_dpre");
            if (!tw1 || !tw3 || !tw2 || !ts1 || !ts3 || !ts2 ||
                tw1->shape.size() != 2 || tw3->shape.size() != 2 || tw2->shape.size() != 2 ||
                tw1->shape[0] != i_ff || tw3->shape[0] != i_ff || tw2->shape[0] != k_lat ||
                tw1->shape[1] != tw3->shape[1]) {
                return false;
            }
            const uint32_t w1 = static_cast<uint32_t>(tw1->shape[1]);
            const uint32_t w2 = static_cast<uint32_t>(tw2->shape[1]);
            int32_t p0 = 0, p1 = 0;
            bool ok_rate = false;
            if (eg < h_kbits.size()) {
                int32_t kp0 = 0, kp1 = 0;
                if (k31_jangt_kpat(h_kbits[eg], kp0, kp1) &&
                    words_match_kpat(k_lat, w1, kp0, kp1) &&
                    words_match_kpat(i_ff,  w2, kp0, kp1)) {
                    p0 = kp0; p1 = kp1; ok_rate = true;
                }
            }
            if (!ok_rate && !infer_p0_p1(k_lat, w1, p0, p1)) return false;
            if (!words_match_kpat(i_ff, w2, p0, p1)) return false;
            h_w1_W[le] = static_cast<int32_t>(w1);
            h_w2_W[le] = static_cast<int32_t>(w2);
            h_p0[le]   = p0;
            h_p1[le]   = p1;

            BeStrataExpertDesc& d = out_descs[le];
            d = BeStrataExpertDesc{};
            d.layer_idx  = strata_li;
            d.expert_idx = le;
            d.codec      = BeStrataCodec::JANGT;

            const uint64_t o1 = tw1->data_off, e1 = o1 + tw1->byte_len;
            const uint64_t o2 = tw2->data_off, e2 = o2 + tw2->byte_len;
            const uint64_t o3 = tw3->data_off, e3 = o3 + tw3->byte_len;
            const uint64_t min_o = std::min({o1, o2, o3});
            const uint64_t max_e = std::max({e1, e2, e3});
            const uint64_t sum_b = tw1->byte_len + tw2->byte_len + tw3->byte_len;
            if (tw1->file == tw2->file && tw2->file == tw3->file && (max_e - min_o) == sum_b && sum_b <= UINT32_MAX) {
                if (!d.add_extent(get_file_idx(tw1->file), min_o, sum_b,
                                  BeStrataTensorRole::CONTIGUOUS_BLOB, BeStrataCodec::JANGT, 2u, 16u)) {
                    return false;
                }
                h_strata_off_w1[le] = static_cast<uint32_t>(o1 - min_o);
                h_strata_off_w2[le] = static_cast<uint32_t>(o2 - min_o);
                h_strata_off_w3[le] = static_cast<uint32_t>(o3 - min_o);
            } else {
                d.flags = BE_STRATA_FLAG_MULTI_TENSOR;
                const uint32_t off_w1 = be_strata_align_up_u32(d.total_bytes, 16u);
                if (!d.add_extent(get_file_idx(tw1->file), o1, tw1->byte_len, BeStrataTensorRole::GATE_WEIGHT, BeStrataCodec::JANGT, 2u, 16u)) return false;
                const uint32_t off_w3 = be_strata_align_up_u32(d.total_bytes, 16u);
                if (!d.add_extent(get_file_idx(tw3->file), o3, tw3->byte_len, BeStrataTensorRole::UP_WEIGHT,   BeStrataCodec::JANGT, 2u, 16u)) return false;
                const uint32_t off_w2 = be_strata_align_up_u32(d.total_bytes, 16u);
                if (!d.add_extent(get_file_idx(tw2->file), o2, tw2->byte_len, BeStrataTensorRole::DOWN_WEIGHT, BeStrataCodec::JANGT, 2u, 16u)) return false;
                h_strata_off_w1[le] = off_w1;
                h_strata_off_w3[le] = off_w3;
                h_strata_off_w2[le] = off_w2;
            }
            out_exp_bytes += d.total_bytes;
            if (d.total_bytes > out_max_exp_bytes) out_max_exp_bytes = d.total_bytes;

            sjobs.push_back(ScaleJob{ts1, le, 0u});
            sjobs.push_back(ScaleJob{ts3, le, 1u});
            sjobs.push_back(ScaleJob{ts2, le, 2u});
            if (ti1) { sjobs.push_back(ScaleJob{ti1, le, 3u}); has_i1[le] = 1u; }
            if (ti2) { sjobs.push_back(ScaleJob{ti2, le, 4u}); has_i2[le] = 1u; }
        }

        /* Coalesced O_DIRECT read of all scale & inv_dpre tensors (~29 MB/layer in 1-2 syscalls, 0 page cache!) */
        std::sort(sjobs.begin(), sjobs.end(), [](const ScaleJob& a, const ScaleJob& b) {
            if (a.te->file != b.te->file) return a.te->file < b.te->file;
            return a.te->data_off < b.te->data_off;
        });

        std::vector<uint16_t> hw1_sc(static_cast<size_t>(eloc) * i_ff, 0u);
        std::vector<uint16_t> hw3_sc(static_cast<size_t>(eloc) * i_ff, 0u);
        std::vector<uint16_t> hw2_sc(static_cast<size_t>(eloc) * k_lat, 0u);
        std::vector<uint16_t> hw13_isu(static_cast<size_t>(eloc) * k_lat, 0u);
        std::vector<uint16_t> hw2_isu(static_cast<size_t>(eloc) * i_ff, 0u);

        std::vector<uint8_t> span_buf;
        size_t ji = 0u;
        while (ji < sjobs.size()) {
            const std::string& fpath = sjobs[ji].te->file;
            const uint64_t span_start = sjobs[ji].te->data_off;
            uint64_t span_end = span_start + sjobs[ji].te->byte_len;
            size_t j_end = ji + 1u;
            while (j_end < sjobs.size() && sjobs[j_end].te->file == fpath) {
                const uint64_t noff = sjobs[j_end].te->data_off;
                const uint64_t nend = noff + sjobs[j_end].te->byte_len;
                const uint64_t gap  = (noff > span_end) ? (noff - span_end) : 0ULL;
                const uint64_t new_end = std::max(span_end, nend);
                if (gap > 262144ULL || (new_end - span_start) > (64ULL << 20)) break;
                span_end = new_end;
                ++j_end;
            }
            const size_t span_len = static_cast<size_t>(span_end - span_start);
            if (span_buf.size() < span_len) span_buf.resize(span_len);
            if (!ts.dio.read_slice(fpath, span_start, span_buf.data(), span_len, ts.use_dio)) return false;

            for (size_t k = ji; k < j_end; ++k) {
                const ScaleJob& sj = sjobs[k];
                const uint8_t* src = span_buf.data() + static_cast<size_t>(sj.te->data_off - span_start);
                const uint32_t le  = sj.le;
                auto copy_f16 = [&](uint32_t len, uint16_t* dst, const std::vector<float>* mul_su) {
                    if (!mul_su && sj.te->dtype == "F16") {
                        std::memcpy(dst, src, static_cast<size_t>(len) * 2ULL);
                    } else {
                        for (uint32_t c = 0u; c < len; ++c) {
                            float v = host_elem_to_f32(src, sj.te->dtype, c);
                            if (mul_su) v *= (*mul_su)[c];
                            dst[c] = host_f32_to_fp16_bits(v);
                        }
                    }
                };
                if (sj.kind == 0u)      copy_f16(i_ff,  hw1_sc.data()   + static_cast<size_t>(le) * i_ff,  nullptr);
                else if (sj.kind == 1u) copy_f16(i_ff,  hw3_sc.data()   + static_cast<size_t>(le) * i_ff,  nullptr);
                else if (sj.kind == 2u) copy_f16(k_lat, hw2_sc.data()   + static_cast<size_t>(le) * k_lat, nullptr);
                else if (sj.kind == 3u) copy_f16(k_lat, hw13_isu.data() + static_cast<size_t>(le) * k_lat, &su_gu);
                else                    copy_f16(i_ff,  hw2_isu.data()  + static_cast<size_t>(le) * i_ff,  &su_dn);
            }
            ji = j_end;
        }
        for (uint32_t le = 0u; le < eloc; ++le) {
            if (!has_i1[le]) {
                for (uint32_t c = 0u; c < k_lat; ++c) hw13_isu[static_cast<size_t>(le) * k_lat + c] = host_f32_to_fp16_bits(su_gu[c]);
            }
            if (!has_i2[le]) {
                for (uint32_t c = 0u; c < i_ff; ++c) hw2_isu[static_cast<size_t>(le) * i_ff + c] = host_f32_to_fp16_bits(su_dn[c]);
            }
        }

        if (cudaMalloc(&d_w1_ptrs,       eloc * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_w3_ptrs,       eloc * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_w2_ptrs,       eloc * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_w1_W,          eloc * sizeof(int32_t))  != cudaSuccess ||
            cudaMalloc(&d_w2_W,          eloc * sizeof(int32_t))  != cudaSuccess ||
            cudaMalloc(&d_p0,            eloc * sizeof(int32_t))  != cudaSuccess ||
            cudaMalloc(&d_p1,            eloc * sizeof(int32_t))  != cudaSuccess ||
            cudaMalloc(&d_strata_off_w1, eloc * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_strata_off_w3, eloc * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_strata_off_w2, eloc * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_w1_scale,      hw1_sc.size()   * 2ULL)  != cudaSuccess ||
            cudaMalloc(&d_w3_scale,      hw3_sc.size()   * 2ULL)  != cudaSuccess ||
            cudaMalloc(&d_w2_scale,      hw2_sc.size()   * 2ULL)  != cudaSuccess ||
            cudaMalloc(&d_w13_inv_su,    hw13_isu.size() * 2ULL)  != cudaSuccess ||
            cudaMalloc(&d_w2_inv_su,     hw2_isu.size()  * 2ULL)  != cudaSuccess) {
            free_gpu();
            return false;
        }

        h_w1_ptrs.assign(eloc, 0ULL);
        h_w3_ptrs.assign(eloc, 0ULL);
        h_w2_ptrs.assign(eloc, 0ULL);
        cudaMemset(d_w1_ptrs, 0, eloc * sizeof(uint64_t));
        cudaMemset(d_w3_ptrs, 0, eloc * sizeof(uint64_t));
        cudaMemset(d_w2_ptrs, 0, eloc * sizeof(uint64_t));
        cudaMemcpy(d_w1_W,          h_w1_W.data(),          eloc * sizeof(int32_t),  cudaMemcpyHostToDevice);
        cudaMemcpy(d_w2_W,          h_w2_W.data(),          eloc * sizeof(int32_t),  cudaMemcpyHostToDevice);
        cudaMemcpy(d_p0,            h_p0.data(),            eloc * sizeof(int32_t),  cudaMemcpyHostToDevice);
        cudaMemcpy(d_p1,            h_p1.data(),            eloc * sizeof(int32_t),  cudaMemcpyHostToDevice);
        cudaMemcpy(d_strata_off_w1, h_strata_off_w1.data(), eloc * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_strata_off_w3, h_strata_off_w3.data(), eloc * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_strata_off_w2, h_strata_off_w2.data(), eloc * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w1_scale,      hw1_sc.data(),          hw1_sc.size()   * 2ULL,  cudaMemcpyHostToDevice);
        cudaMemcpy(d_w3_scale,      hw3_sc.data(),          hw3_sc.size()   * 2ULL,  cudaMemcpyHostToDevice);
        cudaMemcpy(d_w2_scale,      hw2_sc.data(),          hw2_sc.size()   * 2ULL,  cudaMemcpyHostToDevice);
        cudaMemcpy(d_w13_inv_su,    hw13_isu.data(),        hw13_isu.size() * 2ULL,  cudaMemcpyHostToDevice);
        cudaMemcpy(d_w2_inv_su,     hw2_isu.data(),         hw2_isu.size()  * 2ULL,  cudaMemcpyHostToDevice);

        tot_bytes += (hw1_sc.size() + hw3_sc.size() + hw2_sc.size() + hw13_isu.size() + hw2_isu.size()) * 2ULL
                   + eloc * (3ULL * sizeof(uint64_t) + 7ULL * sizeof(uint32_t));
        E_loc            = eloc;
        ep_start         = ep0;
        ep_end           = ep1;
        K_lat            = k_lat;
        I_ff             = i_ff;
        strata_layer_idx = strata_li;
        strata_offloaded = true;
        loaded           = true;
        return true;
    }
};

struct K31Bf16MoeProj {
    __nv_bfloat16* d_w = nullptr;
    uint32_t E = 0u, N = 0u, K = 0u;
    uint32_t row_offset = 0u, stride_n = 0u;
    uint32_t eff_stride_n() const { return (stride_n != 0u) ? stride_n : N; }
    void free_gpu() {
        if (d_w) { cudaFree(d_w); d_w = nullptr; }
        E = N = K = row_offset = stride_n = 0u;
    }
};

/* Wave 20C Native 3D EXL3 MoE Loader for Kimi-K3.1 (per-expert w1/w3/w2 or gate_proj/up_proj/down_proj
 * AND stacked 3D EXL3; 1.5/2.5/3.0/4.0+ bpw, QTIP/MCG/MUL1, ZERO CPU dequant, BePageKinds aware!) */
static inline bool k31_load_moe3d_exl3(
    const TensorStore& ts, const std::string& experts_prefix, const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Moe3DProj& out, uint64_t& tot_bytes,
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
    void*  d_w  = k31_alloc_slab(h_w.size()  * sizeof(uint16_t), pool, ow);
    void*  d_s  = k31_alloc_slab(h_sv.size() * sizeof(float),    pool, os);
    float* d_su = static_cast<float*>(k31_alloc_slab(su_elems * sizeof(float), pool, osu));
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

/* Pack per-expert OCP MXFP8 safetensors into contiguous 3D MOE3D_MXFP8 (1 read/expert) */
static inline bool k31_load_moe3d_mxfp8_experts(
    const TensorStore& ts, const std::string& experts_prefix, const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Moe3DProj& out, uint64_t& tot_bytes,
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
    if (pw0->shape[0] != n_full || pw0->shape[1] != k_full || ps0->shape[1] * 32ULL != k_full) return false;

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
        if (c_start == 0u && c_count == k_full) {
            ts.read_named(ep + ".weight", static_cast<uint64_t>(r_start) * k_full,
                          hw.data() + static_cast<size_t>(ei) * r_count * c_count, static_cast<size_t>(r_count) * c_count);
            ts.read_named(ep + sfx, static_cast<uint64_t>(r_start) * g_full,
                          hs.data() + static_cast<size_t>(ei) * r_count * g_loc, static_cast<size_t>(r_count) * g_loc);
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
    void* d_w = k31_alloc_slab(hw.size(), pool, ow);
    void* d_s = k31_alloc_slab(hs.size(), pool, os);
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
    return true;
}

/* Load 3D stacked OR per-expert dense BF16/F16/F32 MoE projection (1 read/expert) */
static inline bool k31_load_bf16_moe3d_proj(
    const TensorStore& ts,
    const std::string& stacked_prefix, const std::string& experts_prefix, const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    K31Bf16MoeProj& out, uint64_t& tot_bytes,
    bloodengine::spark::BeWeightPool* pool = nullptr,
    bool* out_pool_owned = nullptr)
{
    out.free_gpu();
    if (out_pool_owned) *out_pool_owned = false;
    if (e_count == 0u || r_count == 0u || c_count == 0u) return false;
    const std::string sw = stacked_prefix + ".weight";
    const TensorEntry* p3 = ts.get(sw);
    if (p3 && p3->shape.size() == 3 && !ts.has(stacked_prefix + ".scales") &&
        (p3->dtype == "BF16" || p3->dtype == "F16" || p3->dtype == "F32")) {
        const size_t esz = (p3->dtype == "F32") ? 4u : 2u;
        const size_t total = static_cast<size_t>(e_count) * r_count * c_count;
        std::vector<uint16_t> hbf(total);
        if (r_start == 0u && r_count == n_full && c_start == 0u && c_count == k_full && p3->dtype == "BF16") {
            ts.read_named(sw, static_cast<uint64_t>(e_start) * n_full * k_full * 2ULL, hbf.data(), total * 2ULL);
        } else {
            std::vector<uint8_t> exp_raw(static_cast<size_t>(r_count) * k_full * esz);
            for (uint32_t ei = 0u; ei < e_count; ++ei) {
                const uint64_t off0 = (static_cast<uint64_t>(e_start + ei) * n_full + r_start) * k_full * esz;
                ts.read_named(sw, off0, exp_raw.data(), exp_raw.size());
                for (uint32_t r = 0u; r < r_count; ++r) {
                    uint16_t* dst = hbf.data() + (static_cast<size_t>(ei) * r_count + r) * c_count;
                    const uint8_t* srow = exp_raw.data() + (static_cast<size_t>(r) * k_full + c_start) * esz;
                    if (p3->dtype == "BF16") memcpy(dst, srow, static_cast<size_t>(c_count) * 2ULL);
                    else for (uint32_t c = 0u; c < c_count; ++c) dst[c] = host_f32_to_bf16(host_elem_to_f32(srow, p3->dtype, c));
                }
            }
        }
        bool ow = false;
        out.d_w = static_cast<__nv_bfloat16*>(k31_alloc_slab(total * 2ULL, pool, ow));
        if (!out.d_w) return false;
        if (out_pool_owned) *out_pool_owned = ow;
        cudaMemcpy(out.d_w, hbf.data(), total * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += total * 2ULL;
        out.E = e_count; out.N = r_count; out.K = c_count; out.row_offset = 0u; out.stride_n = r_count;
        return true;
    }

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
                    if (pe->dtype == "BF16") memcpy(dst, srow, static_cast<size_t>(c_count) * 2ULL);
                    else for (uint32_t c = 0u; c < c_count; ++c) dst[c] = host_f32_to_bf16(host_elem_to_f32(srow, pe->dtype, c));
                }
            }
        }
        bool ow = false;
        out.d_w = static_cast<__nv_bfloat16*>(k31_alloc_slab(total * 2ULL, pool, ow));
        if (!out.d_w) return false;
        if (out_pool_owned) *out_pool_owned = ow;
        cudaMemcpy(out.d_w, hbf.data(), total * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += total * 2ULL;
        out.E = e_count; out.N = r_count; out.K = c_count; out.row_offset = 0u; out.stride_n = r_count;
        return true;
    }
    return false;
}

/* Atomic-free deterministic WIDE_CSR (`__popcll`) batched MoE expert scatter (`B=1..16`, `E<=512`) */
__global__ __launch_bounds__(256, 2) void k_k31_wide_csr_scatter_pdl(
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

/* ============================================================================
 * 3b. Decode Context Parallelism (`dcp_size` / `dcp_rank`) NoPE MLA Kernels
 *     - Position-cyclic latent KV sharding: `owner(pos) = pos % dcp_size`,
 *       `local_idx(pos) = pos / dcp_size` (exact `dcp_size`x KV VRAM reduction!).
 *     - Zero-spill, single-exit PDL online LSE merge `(m, l, o)` across ranks
 *       with 0-overhead bypass when `dcp_size <= 1`.
 * ============================================================================ */

template <typename T, typename = void>
struct K31HasOptsDcpSize : std::false_type {};
template <typename T>
struct K31HasOptsDcpSize<T, std::void_t<decltype(std::declval<const T&>().dcp_size)>> : std::true_type {};

template <typename OptsT>
static inline uint32_t k31_resolve_dcp_size(const OptsT& opts, uint32_t tp_ws) noexcept {
    uint32_t req = 1u;
    if constexpr (K31HasOptsDcpSize<OptsT>::value) {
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

static inline uint32_t k31_dcp_local_cap(uint32_t full_cap, uint32_t dcp_size) noexcept {
    return (dcp_size > 1u) ? ((full_cap + dcp_size - 1u) / dcp_size) : full_cap;
}

static __global__ __launch_bounds__(256, 4)
void k_k31_dcp_mla_kv_write_bf16(
    const float*   __restrict__ c_kv_in,    /* [M, c_in_stride] */
    const float*   __restrict__ k_pe_in,    /* [M, k_in_stride] */
    __nv_bfloat16* __restrict__ c_kv_cache, /* [local_cap, 512] */
    __nv_bfloat16* __restrict__ k_pe_cache, /* [local_cap, 64] */
    uint32_t M, uint32_t pos0_host, uint32_t local_cap,
    const int32_t* __restrict__ d_pos_dev,
    uint32_t c_in_stride, uint32_t k_in_stride,
    uint32_t dcp_rank, uint32_t dcp_size)
{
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
void k_k31_dcp_mla_kv_write_fp8(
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
                const float amax   = k31_warp_max(fabsf(v));
                const float sc     = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
                const float inv    = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                c_kv_fp8[static_cast<size_t>(loc) * kMlaKvLora + col] = k31_f32_to_fp8_e4m3(v * inv);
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
void k_k31_dcp_pack_q_pad(
    const float* __restrict__ q_abs,  /* [M, H_loc, 512] */
    const float* __restrict__ q_b,    /* [M, H_loc, q_head_stride] (reads [kMlaQkNope..+63]) */
    float*       __restrict__ q_pad,  /* [M, H_max, 576] */
    uint32_t M, uint32_t H_loc, uint32_t H_max, uint32_t q_head_stride)
{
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
                dst[kMlaKvLora + tid] = __ldg(&q_b[mh * q_head_stride + kMlaQkNope + tid]);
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
void k_k31_dcp_mla_sdpa_part(
    const float*         __restrict__ q_owner,    /* [M, H_max, 576] */
    const __nv_bfloat16* __restrict__ c_kv_bf16,  /* [local_cap, 512] nullable */
    const uint8_t*       __restrict__ c_kv_fp8,   /* [local_cap, 512] nullable */
    const float*         __restrict__ c_kv_scale, /* [local_cap, 16]  nullable */
    const __nv_bfloat16* __restrict__ k_pe_bf16,  /* [local_cap, 64] */
    float*               __restrict__ out_pkt,    /* [M, H_max, 514] */
    uint32_t M, uint32_t H_max, uint32_t local_cap,
    uint32_t pos0_host, float scale,
    const int32_t*       __restrict__ d_pos_dev,
    uint32_t dcp_rank, uint32_t dcp_size)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (h < H_max && m < M && tid < 128u) {
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t c0   = tid << 2u;
        const uint32_t pos_q = (d_pos_dev ? static_cast<uint32_t>(__ldg(d_pos_dev)) : pos0_host) + m;

        const float* qrow = q_owner + (static_cast<size_t>(m) * H_max + h) * (kMlaKvLora + kMlaQkRope);
        const float q0 = qrow[c0 + 0u];
        const float q1 = qrow[c0 + 1u];
        const float q2 = qrow[c0 + 2u];
        const float q3 = qrow[c0 + 3u];
        const float qpe = (tid < kMlaQkRope) ? qrow[kMlaKvLora + tid] : 0.0f;

        __shared__ float s_red[4];
        float m_run = -1e38f;
        float l_run = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (uint32_t loc = 0u; loc < local_cap; ++loc) {
            const uint32_t global_pos = loc * dcp_size + dcp_rank;
            if (global_pos > pos_q) break;

            float v0, v1, v2, v3;
            if (c_kv_bf16 != nullptr) {
                const __nv_bfloat16* cp = c_kv_bf16 + static_cast<size_t>(loc) * kMlaKvLora + c0;
                v0 = __bfloat162float(__ldg(&cp[0]));
                v1 = __bfloat162float(__ldg(&cp[1]));
                v2 = __bfloat162float(__ldg(&cp[2]));
                v3 = __bfloat162float(__ldg(&cp[3]));
            } else {
                const float sc = __ldg(&c_kv_scale[static_cast<size_t>(loc) * 16ULL + (c0 >> 5u)]);
                const uint8_t* fp = c_kv_fp8 + static_cast<size_t>(loc) * kMlaKvLora + c0;
                v0 = k31_fp8_e4m3_to_f32(__ldg(&fp[0])) * sc;
                v1 = k31_fp8_e4m3_to_f32(__ldg(&fp[1])) * sc;
                v2 = k31_fp8_e4m3_to_f32(__ldg(&fp[2])) * sc;
                v3 = k31_fp8_e4m3_to_f32(__ldg(&fp[3])) * sc;
            }

            float part = fmaf(q0, v0, fmaf(q1, v1, fmaf(q2, v2, q3 * v3)));
            if (tid < kMlaQkRope) {
                const float kpe = __bfloat162float(__ldg(&k_pe_bf16[static_cast<size_t>(loc) * kMlaQkRope + tid]));
                part = fmaf(qpe, kpe, part);
            }
            const float ws = k31_warp_sum(part);
            if (lane == 0u) s_red[warp] = ws;
            __syncthreads();
            const float logit = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * scale;
            __syncthreads();

            const float m_new = fmaxf(m_run, logit);
            const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
            const float p     = expf(logit - m_new);
            l_run = fmaf(l_run, alpha, p);
            o0 = fmaf(o0, alpha, p * v0);
            o1 = fmaf(o1, alpha, p * v1);
            o2 = fmaf(o2, alpha, p * v2);
            o3 = fmaf(o3, alpha, p * v3);
            m_run = m_new;
        }

        float* dst = out_pkt + (static_cast<size_t>(m) * H_max + h) * 514ULL;
        dst[c0 + 0u] = o0;
        dst[c0 + 1u] = o1;
        dst[c0 + 2u] = o2;
        dst[c0 + 3u] = o3;
        if (tid == 0u) {
            dst[512] = m_run;
            dst[513] = l_run;
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 4)
void k_k31_dcp_online_lse_merge(
    const float* __restrict__ dcp_pkts_grp, /* [dcp_size, M, H_max, 514] */
    float*       __restrict__ attn_lat,     /* [M, H_loc, 512] */
    uint32_t M, uint32_t H_loc, uint32_t H_max, uint32_t dcp_size)
{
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

        const uint32_t c0 = tid << 2u;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint32_t r = 0u; r < P; ++r) {
            const float sc = s_sc[r];
            if (sc > 0.0f) {
                const float* pr = dcp_pkts_grp + static_cast<size_t>(r) * rank_stride + mh_off;
                acc0 = fmaf(sc, pr[c0 + 0u], acc0);
                acc1 = fmaf(sc, pr[c0 + 1u], acc1);
                acc2 = fmaf(sc, pr[c0 + 2u], acc2);
                acc3 = fmaf(sc, pr[c0 + 3u], acc3);
            }
        }
        const float inv_s = s_inv_sum;
        float* dst = attn_lat + (static_cast<size_t>(m) * H_loc + h) * kMlaKvLora;
        dst[c0 + 0u] = acc0 * inv_s;
        dst[c0 + 1u] = acc1 * inv_s;
        dst[c0 + 2u] = acc2 * inv_s;
        dst[c0 + 3u] = acc3 * inv_s;
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::kimi31_rt

/* ============================================================================
 * 4. Kimi31Runtime — Global Frontier Runtime Class (frontier_kind = 6u)
 * ============================================================================ */

struct Kimi31Runtime {
    bool     loaded = false;
    uint32_t tp_rank = 0u;
    uint32_t tp_ws   = 1u;
    uint32_t dcp_size     = 1u; /* Decode Context Parallelism over MLA KV (1 = 0-overhead bypass) */
    uint32_t dcp_rank     = 0u;
    uint32_t dcp_h_max    = 0u;
    uint32_t kv_local_cap = 0u; /* ceil(max_seq / dcp_size) when dcp_size > 1 */

    /* Backbone Architecture Parameters (verified against Kimi-K3.1-Pro-CYBER-JANGT) */
    uint32_t num_layers         = 93u;
    uint32_t first_k_dense      = 1u;
    uint32_t H                  = 7168u;
    uint32_t V                  = 163840u;
    uint32_t num_heads          = 96u;
    uint32_t head_start         = 0u;
    uint32_t H_loc              = 96u;
    uint32_t dim_loc            = 12288u;
    uint32_t dense_inter        = 33792u;
    uint32_t dense_inter_start  = 0u;
    uint32_t dense_inter_loc    = 33792u;
    uint32_t q_lora             = 1536u;
    uint32_t moe_num_experts    = 896u;
    uint32_t moe_top_k          = 16u;
    uint32_t moe_latent_dim     = 3584u;
    uint32_t moe_inter          = 3072u;
    uint32_t moe_shared_inter   = 6144u;
    uint32_t moe_sh_start       = 0u;
    uint32_t moe_sh_loc         = 6144u;
    uint32_t moe_up_c0          = 0u;
    uint32_t moe_up_cloc        = 3584u;
    uint32_t ep_start           = 0u;
    uint32_t ep_end             = 896u;
    uint32_t max_seq            = 2048u;
    uint32_t attn_res_blk       = 12u;
    uint32_t attn_res_max_banks = 8u;
    uint32_t dsa_topk           = 2048u;
    uint32_t dsa_skip_offset    = 1u;
    uint32_t dsa_sparse_thresh  = 2049u;
    float    rms_eps            = 1e-5f;
    float    situ_beta          = 4.0f;
    float    situ_linear_beta   = 25.0f;
    float    kda_lower_bound    = -5.0f;
    float    mla_scale          = 0.07216878364870322f;
    float    moe_route_scale    = 1.0f;
    bool     has_attn_res       = true;
    bool     use_bf16_kv        = false;
    bool     tie_embeddings     = false;

    /* Final Output Block-AttnRes Pre-Folded Score Vector [H] */
    float*   d_out_res_cw       = nullptr;

    enum MoeBackend : uint8_t {
        MOE_NONE   = 0,
        MOE_RAGGED = 1, /* Native CYBER-JANGT ragged L=12 V=2 per-expert arenas */
        MOE_3D     = 2, /* BloodEngine Moe3DProj (JANGT H128 / JANGH2 / MXFP8 / NVFP4 / Affine) */
        MOE_BF16   = 3, /* Unquantized 3D BF16 MoE */
    };

    struct Layer {
        bool     is_dsa = false;
        bool     is_moe = false;
        bool     has_indexer = false;
        bool     has_shared = false;
        bool     shared_gu_3d = false;
        bool     kcvc_pool_owned = false;
        bool     moe_pool_owned_g = false;
        bool     moe_pool_owned_u = false;
        bool     moe_pool_owned_d = false;
        bool     dense_exl3_same_su = false;
        bool     shared_exl3_same_su = false;
        MoeBackend moe_kind = MOE_NONE;
        uint32_t o_norm_stride = 0u;

        /* Pre-folded Block-AttnRes score vectors [H] + layer RMSNorms [H] */
        float*   d_attn_res_cw    = nullptr;
        float*   d_mlp_res_cw     = nullptr;
        float*   d_in_norm        = nullptr;
        float*   d_post_attn_norm = nullptr;

        /* KDA Weights (69 layers) */
        bloodengine::spark::kimi31_rt::K31Linear kda_q_proj, kda_k_proj, kda_v_proj;
        bloodengine::spark::kimi31_rt::K31Linear kda_f_a_proj, kda_f_b_proj;
        bloodengine::spark::kimi31_rt::K31Linear kda_g_proj, kda_b_proj, kda_o_proj;
        float*   d_q_conv_w  = nullptr; /* [dim_loc, 4] */
        float*   d_k_conv_w  = nullptr;
        float*   d_v_conv_w  = nullptr;
        float*   d_q_conv_b  = nullptr; /* optional */
        float*   d_k_conv_b  = nullptr;
        float*   d_v_conv_b  = nullptr;
        float*   d_a_log     = nullptr; /* [H_loc] sliced from A_log[0..95] */
        float*   d_dt_bias   = nullptr; /* [dim_loc] */
        float*   d_o_norm    = nullptr; /* [128] or [dim_loc] */

        /* KDA Persistent Recurrent State */
        float*   d_q_conv_st = nullptr; /* [3, dim_loc] */
        float*   d_k_conv_st = nullptr;
        float*   d_v_conv_st = nullptr;
        float*   d_ssm_st    = nullptr; /* [H_loc, 128, 128] */

        /* Optional Zero-Replay Per-Step KDA Snapshot Views (non-owning slices into d_step_snap) */
        float*   d_q_conv_snap = nullptr;
        float*   d_k_conv_snap = nullptr;
        float*   d_v_conv_snap = nullptr;
        float*   d_ssm_snap    = nullptr;

        /* DSA-MLA Weights (24 layers, NoPE + Per-Element Sigmoid Output Gate) */
        bloodengine::spark::kimi31_rt::K31Linear mla_q_a_proj, mla_q_b_proj, mla_kv_a_proj;
        bloodengine::spark::kimi31_rt::K31Linear mla_g_proj, mla_o_proj;
        float*         d_q_a_norm   = nullptr; /* [1536] */
        float*         d_kv_a_norm  = nullptr; /* [512] */
        __nv_bfloat16* d_w_kc_bf16  = nullptr; /* [H_loc, 128, 512] */
        __nv_bfloat16* d_w_vc_bf16  = nullptr; /* [H_loc, 128, 512] */

        /* DSA Indexer Weights & Token-Level Key Cache */
        bloodengine::spark::kimi31_rt::K31Linear idx_wq_b, idx_wk, idx_weights_proj;
        float*         d_idx_k_norm_w = nullptr; /* [128] */
        float*         d_idx_k_norm_b = nullptr; /* [128] */
        __nv_bfloat16* d_idx_k_bf16   = nullptr; /* [max_seq, 128] */
        uint8_t*       d_idx_k_fp8    = nullptr; /* [max_seq, 128] */
        float*         d_idx_k_fp8_sc = nullptr; /* [max_seq] */

        /* DSA-MLA Latent KV Cache (shared across all 96 heads!) */
        __nv_bfloat16* d_c_kv_bf16  = nullptr; /* [max_seq, 512] */
        __nv_bfloat16* d_k_pe_bf16  = nullptr; /* [max_seq, 64]  */
        uint8_t*       d_c_kv_fp8   = nullptr; /* [max_seq, 512] */
        float*         d_c_kv_scale = nullptr; /* [max_seq, 16]  */

        /* L0 Dense MLP (SiTU) */
        bloodengine::spark::kimi31_rt::K31Linear dense_gate, dense_up, dense_down;

        /* L1..92 LatentMoE (Router + Latent Down/Norm/Up + Routed Experts + Shared Experts) */
        bloodengine::spark::kimi31_rt::K31Linear moe_router;
        float*   d_expert_bias = nullptr; /* [896] */
        bloodengine::spark::kimi31_rt::K31Linear moe_lat_down, moe_lat_up;
        float*   d_routed_norm = nullptr; /* [3584] */

        bloodengine::spark::kimi31_rt::K31RaggedJangtMoe ragged_moe{};
        bloodengine::spark::moe3d::Moe3DProj             moe_gate{}, moe_up{}, moe_down{};
        bloodengine::spark::kimi31_rt::K31Bf16MoeProj    moe_gate_bf16{}, moe_up_bf16{}, moe_down_bf16{};

        bloodengine::spark::kimi31_rt::K31Linear shared_gate, shared_up, shared_down;
    };
    std::vector<Layer> layers;

    /* Shared Backbone Scratch Buffers */
    float*         d_work          = nullptr;
    size_t         work_cap_floats = 0u;
    float*         d_res_prefix    = nullptr; /* [M_cap, H] FP32 */
    size_t         res_pref_cap    = 0u;
    float*         d_res_bank_f32  = nullptr; /* [16, max_banks, H] FP32 for M <= 16 */
    __nv_bfloat16* d_res_bank_bf16 = nullptr; /* [M_cap, max_banks, H] BF16 for M >= 17 */
    size_t         res_bank_bf_cap = 0u;

    /* DSA Indexer & Split-KV Scratch */
    float*         d_dsa_scores    = nullptr; /* [M, max_seq] */
    size_t         dsa_scores_cap  = 0u;
    int32_t*       d_dsa_topk      = nullptr; /* [M, dsa_topk] */
    size_t         dsa_topk_cap    = 0u;
    float*         d_mla_sp_o      = nullptr; /* [M, H_loc, 8, 512] */
    float*         d_mla_sp_m      = nullptr; /* [M, H_loc, 8] */
    float*         d_mla_sp_l      = nullptr; /* [M, H_loc, 8] */
    uint32_t       mla_sp_cap_m    = 0u;

    /* DCP (dcp_size > 1) lazy scratch: 0 bytes allocated when dcp_size <= 1! */
    static constexpr uint32_t kDcpChunkM = 32u;
    float*         d_dcp_q_pad     = nullptr; /* [dcp_m_cap, dcp_h_max, 576] */
    float*         d_dcp_q_all     = nullptr; /* [tp_ws, dcp_m_cap, dcp_h_max, 576] */
    float*         d_dcp_pkt_loc   = nullptr; /* [dcp_m_cap, dcp_h_max, 514] */
    float*         d_dcp_pkt_all   = nullptr; /* [tp_ws, dcp_m_cap, dcp_h_max, 514] */
    uint32_t       dcp_m_cap       = 0u;

    bool ensure_dcp_scratch(uint32_t M) {
        using namespace bloodengine::spark::kimi31;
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

    /* LatentMoE & Ragged JANGT Scratch */
    float*         d_lat_in        = nullptr; /* [M_pad, moe_latent_dim] */
    float*         d_lat_out       = nullptr; /* [M_pad, moe_latent_dim] */
    float*         d_lat_up_in     = nullptr; /* [M_pad, moe_up_cloc] */
    size_t         lat_cap_m       = 0u;
    float*         d_rj_x_rot      = nullptr; /* [M_slots, K_lat] */
    float*         d_rj_mid        = nullptr; /* [M_slots, I_ff] */
    float*         d_rj_mid_rot    = nullptr; /* [M_slots, I_ff] */
    float*         d_rj_down_slots = nullptr; /* [M_slots, K_lat] */
    int32_t*       d_rj_top_ids    = nullptr; /* [M_slots] */
    float*         d_rj_top_w      = nullptr; /* [M_slots] */
    size_t         rj_cap_slots    = 0u;
    /* Persistent GPU Local-Expert Grouper Scratch (M <= 16, slots <= 256, CUDA-Graph safe) */
    int32_t*       d_rj_grp_le     = nullptr; /* [256] local expert id per group */
    uint32_t*      d_rj_grp_cnt    = nullptr; /* [256] slots per group (1..4) */
    uint32_t*      d_rj_grp_slots  = nullptr; /* [1024] slot indices per group */
    uint32_t*      d_rj_num_groups = nullptr; /* [1] active group count */
    /* Grouped TC Prefill + Small-Expert CSR Metadata Scratch */
    int32_t*       d_rj_exp_toks   = nullptr; /* [rj_exp_cap] grouped token row indices */
    float*         d_rj_exp_wts    = nullptr; /* [rj_exp_cap] grouped routing weights */
    size_t         rj_exp_cap      = 0u;
    int32_t*       d_rj_small_toks = nullptr; /* [256] token indices for small-expert GEMV chunk */
    int32_t*       d_rj_comb_slots = nullptr; /* [256] CSR slot indices */
    float*         d_rj_comb_wts   = nullptr; /* [256] CSR routing weights */
    int32_t*       d_rj_comb_toks  = nullptr; /* [256] CSR unique token rows */
    int32_t*       d_rj_comb_offs  = nullptr; /* [257] CSR offsets */

    /* Standard 3D MoE Scratch (when MOE_3D / MOE_BF16 backend is used) */
    bloodengine::spark::moe3d::Moe3DScratch moe_sc{};
    size_t moe_cap_rg = 0u, moe_cap_ru = 0u, moe_cap_act = 0u, moe_cap_ar = 0u, moe_cap_ut = 0u, moe_cap_ids = 0u;

    /* Wave 26D Live Strata 3-Tier NVMe Expert Offload for Ragged JANGT (406 GB Kimi-K3.1 on 1x Spark!) */
    std::unique_ptr<bloodengine::spark::strata_gpu::SparkStrataGpuPool> strata_pool;
    bool                  strata_active              = false;
    uint32_t              strata_num_layers          = 0u;
    uint32_t              strata_e_loc               = 0u;
    uint32_t              strata_num_vram_slots      = 0u;
    std::vector<uint32_t> strata_prefill_hist;
    bool                  strata_prefill_dirty       = false;
    uint64_t              strata_prefill_warmed_tot  = 0ULL;
    int32_t*              h_strata_ids_pin           = nullptr;
    size_t                strata_ids_pin_cap         = 0u;
    uint32_t*             d_strata_active_le         = nullptr;
    size_t                strata_active_le_cap       = 0u;
    uint64_t*             h_strata_ptrs_pin          = nullptr;
    size_t                strata_ptrs_pin_cap        = 0u;
    /* Wave 31D Router-Weight L+1 Overlapped Lookahead + Online EMA Logit-Delta Calibration */
    float*                d_strata_l1_norm           = nullptr; /* [16, H] */
    float*                d_strata_l1_logits         = nullptr; /* [16, moe_num_experts] */
    int32_t*              d_strata_l1_ids            = nullptr; /* [16, 32] */
    float*                d_strata_l1_w              = nullptr; /* [16, 32] (keys when renorm==2) */
    int32_t*              h_strata_l1_ids_pin        = nullptr; /* [16 * 32] */
    float*                d_strata_l1_ema            = nullptr; /* [strata_num_layers, moe_num_experts] (~322 KB) */
    float*                d_strata_l1_pred_prev      = nullptr; /* [moe_num_experts] (3.5 KB) */
    std::vector<uint8_t>  strata_l1_ema_seen;
    bool                  strata_l1_pred_valid       = false;
    uint32_t              strata_l1_pred_target      = 0u;
    cudaEvent_t           ev_strata_router           = nullptr;

    bool fill_strata_telemetry(be_strata_telemetry_v2_t* out_tel) const {
        if (!out_tel || !strata_active || !strata_pool) return false;
        const auto st = strata_pool->telemetry();
        out_tel->vram_pool_bytes      = st.vram_pool_bytes;
        out_tel->staging_ring_bytes   = st.staging_ring_bytes;
        out_tel->ram_tier_bytes       = st.ram_tier_bytes;
        out_tel->lookups              = st.lookups;
        out_tel->vram_hits            = st.vram_hits;
        out_tel->prefetch_hits        = st.prefetch_hits;
        out_tel->nvme_misses          = st.nvme_misses;
        out_tel->nvme_read_bytes      = st.nvme_read_bytes;
        out_tel->l1_prefetches_enq    = st.l1_prefetches_enq;
        out_tel->l2_prefetches_enq    = st.l2_prefetches_enq;
        out_tel->prefill_warmed_slots = std::max<uint64_t>(st.prefill_warmed_slots, strata_prefill_warmed_tot);
        out_tel->num_vram_slots       = st.num_vram_slots;
        out_tel->offload_active       = 1u;
        out_tel->read_amp             = st.read_amp;
        return true;
    }

    bool ensure_strata_staging(size_t n_ids, size_t n_act) {
        if (n_ids > strata_ids_pin_cap) {
            if (h_strata_ids_pin) cudaFreeHost(h_strata_ids_pin);
            const size_t cap = std::max<size_t>(n_ids, 4096ULL);
            if (cudaHostAlloc(&h_strata_ids_pin, cap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                h_strata_ids_pin = nullptr; strata_ids_pin_cap = 0u; return false;
            }
            strata_ids_pin_cap = cap;
        }
        if (n_act > strata_active_le_cap) {
            if (d_strata_active_le) cudaFree(d_strata_active_le);
            const size_t cap = std::max<size_t>(n_act, 1024ULL);
            if (cudaMalloc(&d_strata_active_le, cap * sizeof(uint32_t)) != cudaSuccess) {
                d_strata_active_le = nullptr; strata_active_le_cap = 0u; return false;
            }
            strata_active_le_cap = cap;
        }
        if (n_act > strata_ptrs_pin_cap) {
            if (h_strata_ptrs_pin) cudaFreeHost(h_strata_ptrs_pin);
            const size_t cap = std::max<size_t>(n_act, 1024ULL);
            if (cudaHostAlloc(&h_strata_ptrs_pin, cap * sizeof(uint64_t), cudaHostAllocDefault) != cudaSuccess) {
                h_strata_ptrs_pin = nullptr; strata_ptrs_pin_cap = 0u; return false;
            }
            strata_ptrs_pin_cap = cap;
        }
        if (!d_strata_l1_norm && H > 0u && moe_num_experts > 0u && strata_num_layers > 0u) {
            const size_t ema_el = static_cast<size_t>(strata_num_layers) * moe_num_experts;
            if (cudaMalloc(&d_strata_l1_norm,      16ULL * H * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_strata_l1_logits,    16ULL * moe_num_experts * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_strata_l1_ids,       16ULL * 32ULL * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_strata_l1_w,         16ULL * 32ULL * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_strata_l1_ema,       ema_el * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_strata_l1_pred_prev, static_cast<size_t>(moe_num_experts) * sizeof(float)) != cudaSuccess ||
                cudaHostAlloc(&h_strata_l1_ids_pin,  16ULL * 32ULL * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                if (d_strata_l1_norm)      { cudaFree(d_strata_l1_norm);      d_strata_l1_norm      = nullptr; }
                if (d_strata_l1_logits)    { cudaFree(d_strata_l1_logits);    d_strata_l1_logits    = nullptr; }
                if (d_strata_l1_ids)       { cudaFree(d_strata_l1_ids);       d_strata_l1_ids       = nullptr; }
                if (d_strata_l1_w)         { cudaFree(d_strata_l1_w);         d_strata_l1_w         = nullptr; }
                if (d_strata_l1_ema)       { cudaFree(d_strata_l1_ema);       d_strata_l1_ema       = nullptr; }
                if (d_strata_l1_pred_prev) { cudaFree(d_strata_l1_pred_prev); d_strata_l1_pred_prev = nullptr; }
                if (h_strata_l1_ids_pin)   { cudaFreeHost(h_strata_l1_ids_pin);  h_strata_l1_ids_pin  = nullptr; }
            } else {
                cudaMemset(d_strata_l1_ema, 0, ema_el * sizeof(float));
                strata_l1_ema_seen.assign(strata_num_layers, 0u);
                strata_l1_pred_valid = false;
            }
        }
        if (!ev_strata_router) {
            if (cudaEventCreateWithFlags(&ev_strata_router, cudaEventDisableTiming) != cudaSuccess) {
                ev_strata_router = nullptr;
            }
        }
        return true;
    }

    /* Pad `dst[out_c..want)` with already-VRAM-resident expert IDs for `target_sli` so
     * SparkStrataGpuPool::enqueue_lookahead_stage hits `eff_top_k_` (suppressing low-hit Markov
     * backfill) while issuing ZERO NVMe reads for the resident padding IDs! */
    void strata_fill_resident_pad(uint32_t target_sli, uint32_t* dst, uint32_t& out_c, uint32_t want) const {
        if (!strata_pool || target_sli >= strata_num_layers || strata_e_loc == 0u || out_c >= want) return;
        const int32_t* stbl = strata_pool->host_slot_table();
        if (!stbl) return;
        const size_t base = static_cast<size_t>(target_sli) * strata_e_loc;
        for (uint32_t ex = 0u; ex < strata_e_loc && out_c < want; ++ex) {
            if (stbl[base + ex] < 0) continue;
            bool dup = false;
            for (uint32_t q = 0u; q < out_c; ++q) {
                if (dst[q] == ex) { dup = true; break; }
            }
            if (!dup) dst[out_c++] = ex;
        }
    }

    /* Build Router-Weight L+1 lookahead hint list: up to `max_cold` unique COLD experts predicted
     * by layer L+1's calibrated VRAM-resident router, padded to `moe_top_k` with already-resident
     * L+1 IDs to suppress low-hit Markov backfill. */
    void strata_build_router_l1_lookahead(
        uint32_t target_sli, const int32_t* pred_ids,
        uint32_t mc, uint32_t pred_k, uint32_t max_cold,
        uint32_t* dst, uint32_t& out_c) const
    {
        out_c = 0u;
        if (!strata_pool || !pred_ids || target_sli >= strata_num_layers || strata_e_loc == 0u) return;
        const int32_t* stbl = strata_pool->host_slot_table();
        if (!stbl) return;
        const uint32_t max_pred = std::min<uint32_t>(moe_top_k, 16u);
        const uint32_t cold_cap = std::min<uint32_t>(max_cold, max_pred);
        const size_t base = static_cast<size_t>(target_sli) * strata_e_loc;
        /* Rank-major scan across mc rows so highest-confidence predicted cold experts go first. */
        for (uint32_t k = 0u; k < pred_k && out_c < cold_cap; ++k) {
            for (uint32_t m = 0u; m < mc && out_c < cold_cap; ++m) {
                const int32_t gid = pred_ids[static_cast<size_t>(m) * pred_k + k];
                if (gid < static_cast<int32_t>(ep_start) || gid >= static_cast<int32_t>(ep_end)) continue;
                const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                if (le >= strata_e_loc || stbl[base + le] >= 0) continue; /* already resident in VRAM */
                bool dup = false;
                for (uint32_t q = 0u; q < out_c; ++q) {
                    if (dst[q] == le) { dup = true; break; }
                }
                if (!dup) dst[out_c++] = le;
            }
        }
        strata_fill_resident_pad(target_sli, dst, out_c, max_pred);
    }

    /* Opt-In BePageKinds Fast-Page Weight Arena (`BE_PAGE_KINDS=1`), Wave 20C EXL3 Tiled TC Scratch,
     * Advisory SparkCertifiedLmHead gate, and Wave 23 Switchless RoCE Staging Buffers (TP=3/4) */
    bloodengine::spark::BeWeightPool weight_pool;
    bloodengine::spark::exl3::Exl3TiledPrefillScratch exl3_pf_sc{};
    bool cert_head_checked = false;

    static constexpr size_t kRoceRelayFreeChunk = 1048576ULL; /* 4 x 262144 */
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

    /* Recurrent State Fallback Snapshot + Zero-Replay Per-Step Snapshot */
    uint8_t* d_rec_snap         = nullptr;
    size_t   rec_snap_bytes     = 0u;
    uint8_t* d_step_snap        = nullptr;
    size_t   step_snap_bytes    = 0u;
    bool     step_snap_tried    = false;
    bool     step_snap_armed    = false;
    bool     step_snap_valid    = false;
    bool     step_snap_restored = false;
    uint32_t step_snap_pos      = 0u;
    uint32_t step_snap_M        = 0u;
    int32_t  step_snap_ids[17]{};

    /* Dynamic-Pos CUDA Graphs (M=1 AR + M=2..16 Verify, TP=1..4 safe!) */
    uint32_t        embed_row_start  = 0u;
    uint32_t        embed_row_count  = 0u;
    bool            embed_sharded    = false;
    static constexpr uint32_t kK31MaxGraphM = 16u;
    static constexpr uint32_t kStepSnapMax  = 8u;
    int32_t*        d_graph_pos      = nullptr; /* [1] */
    int32_t*        d_df2_commit_pos = nullptr; /* [1] */
    int32_t*        h_k31_pin        = nullptr; /* [36] pinned staging: [0]=bb_pos, [1..15]=df2_in, [16..31]=df2_out, [32]=df2_commit_pos */
    /* Keyed by [M][lg][sn]: lg in {0=no_logits, 1=greedy_last, 2=full_logits}, sn in {0=no_snap, 1=rec_snap} */
    static constexpr int kLgVariants = 3;
    cudaGraph_t     bb_graphs[kK31MaxGraphM + 1u][kLgVariants][2]{};
    cudaGraphExec_t bb_execs[kK31MaxGraphM + 1u][kLgVariants][2]{};
    uint64_t        bb_graph_launches[kK31MaxGraphM + 1u][kLgVariants][2]{};
    const int32_t*  bb_graph_ids_ptr[kK31MaxGraphM + 1u][kLgVariants][2]{};
    uint32_t        bb_graph_hits[kK31MaxGraphM + 1u][kLgVariants][2]{};
    bool            bb_graph_ready[kK31MaxGraphM + 1u][kLgVariants][2]{};
    uint8_t         bb_graph_cert_head[kK31MaxGraphM + 1u][kLgVariants][2]{};
    uint32_t        graph_scratch_rows = kK31MaxGraphM;

    /* Dynamic-Pos CUDA Graphs for DFlash2 Commit Taps (M=1..16) */
    cudaGraph_t     df2_commit_graphs[kK31MaxGraphM + 1u]{};
    cudaGraphExec_t df2_commit_execs[kK31MaxGraphM + 1u]{};
    uint64_t        df2_commit_launches[kK31MaxGraphM + 1u]{};
    const float*    df2_commit_taps_ptr[kK31MaxGraphM + 1u]{};
    bool            df2_commit_warm[kK31MaxGraphM + 1u]{};
    bool            df2_commit_ready[kK31MaxGraphM + 1u]{};

    /* Rule-0 Adaptive SpecDec Controller (seeds from df2_block_size-1=4; scales up to K=8 via 2-block chaining!) */
    struct AdaptiveCtrl {
        static constexpr uint32_t kMaxLadder = 8u;
        double pos_acc[kMaxLadder]{};
        double pos_obs[kMaxLadder]{};
        uint32_t cur_depth = 4u;
        uint32_t consec_zero = 0u;

        void reset(uint32_t seed_k) {
            for (uint32_t i = 0u; i < kMaxLadder; ++i) { pos_acc[i] = 0.0; pos_obs[i] = 0.0; }
            cur_depth   = std::clamp<uint32_t>(seed_k, 1u, kMaxLadder);
            consec_zero = 0u;
        }
        uint32_t choose_depth(uint32_t rem_budget, uint32_t fixed_k) const {
            if (rem_budget <= 1u) return 0u;
            const uint32_t lim = std::min<uint32_t>(rem_budget - 1u, kMaxLadder);
            if (fixed_k > 0u) return std::min(fixed_k, lim);
            return std::min(cur_depth, lim);
        }
        void observe(uint32_t K, uint32_t accepted) {
            constexpr double kDecay = 0.90;
            for (uint32_t j = 0u; j < K && j < kMaxLadder; ++j) {
                if (j < accepted) {
                    pos_acc[j] = pos_acc[j] * kDecay + 1.0;
                    pos_obs[j] = pos_obs[j] * kDecay + 1.0;
                } else if (j == accepted) {
                    pos_acc[j] = pos_acc[j] * kDecay;
                    pos_obs[j] = pos_obs[j] * kDecay + 1.0;
                    break;
                }
            }
            if (accepted == K) {
                consec_zero = 0u;
                if (cur_depth < kMaxLadder) cur_depth = std::min(kMaxLadder, cur_depth + 2u);
            } else if (accepted == 0u) {
                ++consec_zero;
                if (consec_zero >= 2u && cur_depth > 2u) cur_depth = std::max<uint32_t>(2u, cur_depth - 2u);
            } else {
                consec_zero = 0u;
                if (accepted + 2u < cur_depth && cur_depth > 4u) {
                    cur_depth = std::max<uint32_t>(4u, accepted + 2u);
                }
            }
        }
    };
    AdaptiveCtrl spec_ctrl{};

    uint32_t choose_spec_depth(uint32_t rem_budget, uint32_t fixed_k) const {
        return df2_loaded ? spec_ctrl.choose_depth(rem_budget, fixed_k) : 0u;
    }
    void observe_spec(uint32_t K, uint32_t accepted) {
        if (df2_loaded) spec_ctrl.observe(K, accepted);
    }

    /* ========================================================================
     * Bundled Native 5-Layer DFlash2 MLA Speculative Drafter State
     * ======================================================================== */
    bool     df2_loaded          = false;
    uint32_t df2_num_layers      = 5u;
    uint32_t df2_block_size      = 5u;
    int32_t  df2_mask_tok        = 163824;
    uint32_t df2_swa_window      = 1024u;
    uint32_t df2_inter           = 14336u;
    uint32_t df2_inter_start     = 0u;
    uint32_t df2_inter_loc       = 14336u;
    uint32_t df2_q_lora          = 1536u;
    uint32_t df2_num_heads       = 96u;
    uint32_t df2_head_start      = 0u;
    uint32_t df2_h_loc           = 96u;
    uint32_t df2_conv_k          = 2u;
    uint32_t df2_conv_g          = 16u;
    uint32_t df2_sel_rank        = 256u;
    uint32_t df2_sel_top_k       = 32u;
    uint32_t df2_vocab_loc       = 163840u;
    uint32_t df2_fc_c0           = 0u;
    uint32_t df2_fc_k_loc        = 43008u;
    bool     df2_fc_sharded      = false;
    bool     df2_has_selector    = false;
    float    df2_rms_eps         = 1e-5f;
    float    df2_mla_scale       = 0.07216878364870322f;
    uint32_t df2_kv_len          = 0u;
    uint32_t df2_last_tap_M      = 0u;
    uint32_t df2_tap_cap_rows    = 0u;
    std::vector<uint32_t> df2_tap_layers;

    bloodengine::spark::kimi31_rt::K31Linear df2_fc;
    float*         d_df2_hidden_norm = nullptr;
    float*         d_df2_final_norm  = nullptr;
    float*         d_df2_inv_freq    = nullptr; /* [32] YaRN inv_freq */
    bloodengine::spark::kimi31_rt::K31Linear df2_sel_proj;
    __nv_bfloat16* d_df2_pred_cb     = nullptr; /* [V, 256] BF16 */
    __nv_bfloat16* d_df2_succ_cb     = nullptr; /* [V, 256] BF16 replicated for Top-32 Markov selector */

    struct Df2Layer {
        bool           mlp_exl3_same_su = false;
        float*         d_in_norm        = nullptr;
        float*         d_post_attn_norm = nullptr;
        __nv_bfloat16* d_attn_conv_base = nullptr; /* [2, 2, H] */
        bloodengine::spark::kimi31_rt::K31Linear attn_conv_proj;
        __nv_bfloat16* d_mlp_conv_base  = nullptr; /* [2, 2, H] */
        bloodengine::spark::kimi31_rt::K31Linear mlp_conv_proj;

        bloodengine::spark::kimi31_rt::K31Linear q_a_proj, q_b_proj, kv_a_proj, o_proj;
        float*         d_q_a_norm  = nullptr;
        float*         d_kv_a_norm = nullptr;
        __nv_bfloat16* d_w_kc_bf16 = nullptr; /* [df2_h_loc, 128, 512] */
        __nv_bfloat16* d_w_vc_bf16 = nullptr; /* [df2_h_loc, 128, 512] */

        bloodengine::spark::kimi31_rt::K31Linear gate_proj, up_proj, down_proj;

        /* SWA-1024 Circular Ring Latent KV Cache (BF16) */
        __nv_bfloat16* d_ring_c_kv = nullptr; /* [swa_win, 512] */
        __nv_bfloat16* d_ring_k_pe = nullptr; /* [swa_win, 64]  */
    };
    std::vector<Df2Layer> df2_layers;

    /* DFlash2 Scratch */
    float*   d_df2_taps     = nullptr; /* [tap_cap_rows, df2_fc_k_loc] */
    float*   d_df2_ctx      = nullptr; /* [commit_chunk, H] */
    float*   d_df2_h        = nullptr; /* [B_max, H] */
    float*   d_df2_x        = nullptr; /* [B_max, H] */
    float*   d_df2_prep     = nullptr; /* [B_max, H] */
    float*   d_df2_y        = nullptr; /* [B_max, H] */
    float*   d_df2_delta    = nullptr; /* [B_max, conv_out] */
    float*   d_df2_q_a      = nullptr; /* [B_max, q_lora] */
    float*   d_df2_q_b      = nullptr; /* [B_max, df2_h_loc * 192] */
    float*   d_df2_q_abs    = nullptr; /* [B_max, df2_h_loc * 512] */
    float*   d_df2_attn_lat = nullptr; /* [B_max, df2_h_loc * 512] */
    float*   d_df2_kv_a     = nullptr; /* [commit_chunk, 576] */
    float*   d_df2_c_kv     = nullptr; /* [commit_chunk, 512] */
    float*   d_df2_blk_kpe  = nullptr; /* [B_max, 64] */
    float*   d_df2_gate     = nullptr; /* [B_max, df2_inter_loc] */
    float*   d_df2_up       = nullptr; /* [B_max, df2_inter_loc] */
    float*   d_df2_act      = nullptr; /* [B_max, df2_inter_loc] */
    float*   d_df2_sel_h    = nullptr; /* [B_max, sel_rank] */
    float*   d_df2_logits   = nullptr; /* [B_max, df2_vocab_loc] */
    bloodengine::spark::kimi31::K31TopKCand* d_df2_top32     = nullptr; /* [B_max, 32] */
    bloodengine::spark::kimi31::K31TopKCand* d_df2_top32_all = nullptr; /* [4, B_max, 32] */
    bloodengine::spark::kimi31::K31TopKCand* d_df2_top32_mrg = nullptr; /* [B_max, 32] */
    int32_t* d_df2_ids      = nullptr; /* [B_max] */
    int32_t* d_df2_prev_tok = nullptr; /* [1] */
    int32_t* d_df2_out_ids  = nullptr; /* [B_max] */
    static constexpr uint32_t kDf2CommitChunk = 64u;
    static constexpr uint32_t kDf2MaxB        = 16u;

    /* ========================================================================
     * Graph & Scratch Lifecycle Helpers
     * ======================================================================== */

    void destroy_bb_graphs() {
        for (uint32_t m = 0u; m <= kK31MaxGraphM; ++m) {
            for (int lg = 0; lg < kLgVariants; ++lg) {
                for (int sn = 0; sn < 2; ++sn) {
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

    void destroy_df2_commit_graphs() {
        for (uint32_t m = 0u; m <= kK31MaxGraphM; ++m) {
            if (df2_commit_execs[m])  { cudaGraphExecDestroy(df2_commit_execs[m]); df2_commit_execs[m] = nullptr; }
            if (df2_commit_graphs[m]) { cudaGraphDestroy(df2_commit_graphs[m]);    df2_commit_graphs[m] = nullptr; }
            df2_commit_launches[m] = 0u;
            df2_commit_taps_ptr[m] = nullptr;
            df2_commit_warm[m]     = false;
            df2_commit_ready[m]    = false;
        }
    }

    bool ensure_work(uint32_t M_pad) {
        using namespace bloodengine::spark::kimi31;
        const size_t kda_row = 6ULL * dim_loc + H_loc + 256ULL;
        const size_t dsa_row = static_cast<size_t>(q_lora)
                             + static_cast<size_t>(H_loc) * kMlaQkHead
                             + static_cast<size_t>(H_loc) * kMlaKvLora
                             + static_cast<size_t>(H_loc) * kMlaKvLora
                             + (kMlaKvLora + kMlaQkRope)
                             + kMlaKvLora
                             + dim_loc /* per-element g_proj */
                             + static_cast<size_t>(kDsaIdxHeads) * kDsaIdxDim
                             + kDsaIdxDim + kDsaIdxHeads + 512ULL;
        const size_t per_row = std::max(kda_row, dsa_row);
        const size_t need = static_cast<size_t>(M_pad) * per_row;
        if (need <= work_cap_floats && d_work != nullptr) return true;
        destroy_bb_graphs();
        if (d_work) { cudaFree(d_work); d_work = nullptr; work_cap_floats = 0u; }
        if (cudaMalloc(&d_work, need * sizeof(float)) != cudaSuccess) return false;
        work_cap_floats = need;
        return true;
    }

    bool ensure_res_buffers(uint32_t M) {
        const size_t need_p = static_cast<size_t>(std::max<uint32_t>(M, 16u)) * H;
        if (need_p > res_pref_cap || !d_res_prefix) {
            destroy_bb_graphs();
            if (d_res_prefix) { cudaFree(d_res_prefix); d_res_prefix = nullptr; res_pref_cap = 0u; }
            if (cudaMalloc(&d_res_prefix, need_p * sizeof(float)) != cudaSuccess) return false;
            res_pref_cap = need_p;
        }
        if (has_attn_res && attn_res_max_banks > 0u) {
            if (!d_res_bank_f32) {
                const size_t nb = 16ULL * attn_res_max_banks * H;
                if (cudaMalloc(&d_res_bank_f32, nb * sizeof(float)) != cudaSuccess) return false;
            }
            if (M > 16u) {
                const size_t nb_bf = static_cast<size_t>(M) * attn_res_max_banks * H;
                if (nb_bf > res_bank_bf_cap || !d_res_bank_bf16) {
                    if (d_res_bank_bf16) { cudaFree(d_res_bank_bf16); d_res_bank_bf16 = nullptr; res_bank_bf_cap = 0u; }
                    if (cudaMalloc(&d_res_bank_bf16, nb_bf * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
                    res_bank_bf_cap = nb_bf;
                }
            }
        }
        return true;
    }

    bool ensure_dsa_scratch(uint32_t M) {
        const size_t need_sc = static_cast<size_t>(M) * max_seq;
        if (need_sc > dsa_scores_cap || !d_dsa_scores) {
            destroy_bb_graphs();
            if (d_dsa_scores) { cudaFree(d_dsa_scores); d_dsa_scores = nullptr; dsa_scores_cap = 0u; }
            if (cudaMalloc(&d_dsa_scores, need_sc * sizeof(float)) != cudaSuccess) return false;
            dsa_scores_cap = need_sc;
        }
        const size_t need_tk = static_cast<size_t>(M) * dsa_topk;
        if (need_tk > dsa_topk_cap || !d_dsa_topk) {
            destroy_bb_graphs();
            if (d_dsa_topk) { cudaFree(d_dsa_topk); d_dsa_topk = nullptr; dsa_topk_cap = 0u; }
            if (cudaMalloc(&d_dsa_topk, need_tk * sizeof(int32_t)) != cudaSuccess) return false;
            dsa_topk_cap = need_tk;
        }
        return true;
    }

    bool ensure_mla_splitk_scratch(uint32_t M) {
        using namespace bloodengine::spark::kimi31;
        const uint32_t m_need = std::max<uint32_t>(M, 16u);
        if (m_need <= mla_sp_cap_m && d_mla_sp_o != nullptr) return true;
        destroy_bb_graphs();
        if (d_mla_sp_o) { cudaFree(d_mla_sp_o); d_mla_sp_o = nullptr; }
        if (d_mla_sp_m) { cudaFree(d_mla_sp_m); d_mla_sp_m = nullptr; }
        if (d_mla_sp_l) { cudaFree(d_mla_sp_l); d_mla_sp_l = nullptr; }
        mla_sp_cap_m = 0u;
        const size_t mh_sp = static_cast<size_t>(m_need) * H_loc * kMlaSplitK;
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

    bool ensure_latent_moe_scratch(uint32_t M_pad, uint32_t slots_need) {
        if (M_pad > lat_cap_m || !d_lat_in) {
            destroy_bb_graphs();
            if (d_lat_in)    { cudaFree(d_lat_in);    d_lat_in = nullptr; }
            if (d_lat_out)   { cudaFree(d_lat_out);   d_lat_out = nullptr; }
            if (d_lat_up_in) { cudaFree(d_lat_up_in); d_lat_up_in = nullptr; }
            lat_cap_m = 0u;
            const uint32_t mp = std::max<uint32_t>(M_pad, 16u);
            if (cudaMalloc(&d_lat_in,    static_cast<size_t>(mp) * moe_latent_dim * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_lat_out,   static_cast<size_t>(mp) * moe_latent_dim * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_lat_up_in, static_cast<size_t>(mp) * moe_up_cloc    * sizeof(float)) != cudaSuccess) {
                return false;
            }
            lat_cap_m = mp;
        }
        const size_t sn = std::max<size_t>(slots_need, 16ULL * moe_top_k);
        if (sn > rj_cap_slots || !d_rj_x_rot) {
            destroy_bb_graphs();
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            cf(d_rj_x_rot); cf(d_rj_mid); cf(d_rj_mid_rot); cf(d_rj_down_slots);
            cf(d_rj_top_ids); cf(d_rj_top_w);
            rj_cap_slots = 0u;
            if (cudaMalloc(&d_rj_x_rot,      sn * moe_latent_dim * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_rj_mid,        sn * moe_inter      * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_rj_mid_rot,    sn * moe_inter      * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_rj_down_slots, sn * moe_latent_dim * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_rj_top_ids,    sn * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_rj_top_w,      sn * sizeof(float))   != cudaSuccess) {
                return false;
            }
            rj_cap_slots = sn;
        }
        if (!d_rj_grp_le) {
            destroy_bb_graphs();
            if (cudaMalloc(&d_rj_grp_le,     256ULL  * sizeof(int32_t))  != cudaSuccess ||
                cudaMalloc(&d_rj_grp_cnt,    256ULL  * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_rj_grp_slots,  1024ULL * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_rj_num_groups, sizeof(uint32_t))           != cudaSuccess) {
                auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
                cf(d_rj_grp_le); cf(d_rj_grp_cnt); cf(d_rj_grp_slots); cf(d_rj_num_groups);
                return false;
            }
        }
        return true;
    }

    bool ensure_rj_grouped_scratch(size_t exp_slots_need) {
        if (exp_slots_need > rj_exp_cap || !d_rj_exp_toks || !d_rj_exp_wts) {
            if (d_rj_exp_toks) { cudaFree(d_rj_exp_toks); d_rj_exp_toks = nullptr; }
            if (d_rj_exp_wts)  { cudaFree(d_rj_exp_wts);  d_rj_exp_wts  = nullptr; }
            rj_exp_cap = 0u;
            const size_t cap = std::max<size_t>(exp_slots_need, 4096u);
            if (cudaMalloc(&d_rj_exp_toks, cap * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_rj_exp_wts,  cap * sizeof(float))   != cudaSuccess) {
                if (d_rj_exp_toks) { cudaFree(d_rj_exp_toks); d_rj_exp_toks = nullptr; }
                if (d_rj_exp_wts)  { cudaFree(d_rj_exp_wts);  d_rj_exp_wts  = nullptr; }
                return false;
            }
            rj_exp_cap = cap;
        }
        if (!d_rj_small_toks) {
            if (cudaMalloc(&d_rj_small_toks, 256ULL * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_rj_comb_slots, 256ULL * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_rj_comb_wts,   256ULL * sizeof(float))   != cudaSuccess ||
                cudaMalloc(&d_rj_comb_toks,  256ULL * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_rj_comb_offs,  257ULL * sizeof(int32_t)) != cudaSuccess) {
                auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
                cf(d_rj_small_toks); cf(d_rj_comb_slots); cf(d_rj_comb_wts);
                cf(d_rj_comb_toks);  cf(d_rj_comb_offs);
                return false;
            }
        }
        return true;
    }

    bool ensure_df2_taps(uint32_t M) {
        if (!df2_loaded || M == 0u || df2_fc_k_loc == 0u) return true;
        if (M <= df2_tap_cap_rows && d_df2_taps != nullptr) return true;
        destroy_bb_graphs();
        destroy_df2_commit_graphs();
        if (d_df2_taps) { cudaFree(d_df2_taps); d_df2_taps = nullptr; df2_tap_cap_rows = 0u; }
        const uint32_t want = std::max<uint32_t>(M, 64u);
        if (cudaMalloc(&d_df2_taps, static_cast<size_t>(want) * df2_fc_k_loc * sizeof(float)) != cudaSuccess) {
            return false;
        }
        df2_tap_cap_rows = want;
        return true;
    }

    bool ensure_step_snap() {
        using namespace bloodengine::spark::kimi31;
        using namespace bloodengine::spark::kimi31_rt;
        if (d_step_snap != nullptr) return true;
        if (step_snap_tried) return false;
        step_snap_tried = true;
        const char* env = std::getenv("BE_K31_STEP_SNAP");
        if (env && std::atoi(env) == 0) return false;

        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
        size_t need = 0u;
        for (const auto& L : layers) {
            if (!L.is_dsa) {
                need += align256(static_cast<size_t>(kStepSnapMax) * conv_b) * 3ULL;
                need += align256(static_cast<size_t>(kStepSnapMax) * ssm_b);
            }
        }
        if (need == 0u) return false;
        const uint64_t avail = k31_host_avail_bytes();
        if (avail > 0ULL && avail < need + (2048ULL << 20)) return false;
        if (cudaMalloc(&d_step_snap, need) != cudaSuccess) {
            d_step_snap = nullptr;
            return false;
        }
        step_snap_bytes = need;
        size_t off = 0u;
        for (auto& L : layers) {
            if (!L.is_dsa) {
                const size_t cb = align256(static_cast<size_t>(kStepSnapMax) * conv_b);
                const size_t sb = align256(static_cast<size_t>(kStepSnapMax) * ssm_b);
                L.d_q_conv_snap = reinterpret_cast<float*>(d_step_snap + off); off += cb;
                L.d_k_conv_snap = reinterpret_cast<float*>(d_step_snap + off); off += cb;
                L.d_v_conv_snap = reinterpret_cast<float*>(d_step_snap + off); off += cb;
                L.d_ssm_snap    = reinterpret_cast<float*>(d_step_snap + off); off += sb;
            }
        }
        return true;
    }

    bool apply_step_snap(be_engine* e, uint32_t step_idx) {
        using namespace bloodengine::spark::kimi31;
        if (!e || !d_step_snap || step_idx >= kStepSnapMax) return false;
        const size_t conv_el = 3ULL * dim_loc;
        const size_t ssm_el  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim;
        bool ok = true;
        for (auto& L : layers) {
            if (!L.is_dsa) {
                ok &= cudaMemcpyAsync(L.d_q_conv_st, L.d_q_conv_snap + static_cast<size_t>(step_idx) * conv_el, conv_el * sizeof(float), cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess;
                ok &= cudaMemcpyAsync(L.d_k_conv_st, L.d_k_conv_snap + static_cast<size_t>(step_idx) * conv_el, conv_el * sizeof(float), cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess;
                ok &= cudaMemcpyAsync(L.d_v_conv_st, L.d_v_conv_snap + static_cast<size_t>(step_idx) * conv_el, conv_el * sizeof(float), cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess;
                ok &= cudaMemcpyAsync(L.d_ssm_st,    L.d_ssm_snap    + static_cast<size_t>(step_idx) * ssm_el,  ssm_el  * sizeof(float), cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess;
            }
        }
        return ok;
    }

    bool prealloc_bb_graph_scratch(be_engine* e) {
        using namespace bloodengine::spark::moe3d;
        const uint32_t mg = 16u;
        if (!ensure_work(mg) || !ensure_res_buffers(mg) ||
            !ensure_dsa_scratch(mg) || !ensure_mla_splitk_scratch(mg) ||
            !ensure_latent_moe_scratch(mg, mg * moe_top_k)) {
            return false;
        }
        if (df2_loaded && !ensure_df2_taps(mg)) return false;

        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(mg, e->alloc_m_rows)) * moe_num_experts;
        if (need_lg > e->moe_grp_logits_cap) {
            destroy_bb_graphs();
            if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
            if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) != cudaSuccess) {
                e->d_moe_grp_logits = nullptr;
                e->moe_grp_logits_cap = 0u;
                return false;
            }
            e->moe_grp_logits_cap = need_lg;
        }
        bool need_3d = false, need_rg = false, need_ru = false, need_ar = false, need_ut = false;
        uint32_t max_i = 0u;
        uint32_t max_k_rot = moe_latent_dim;
        for (const auto& L : layers) {
            if (!L.is_moe) continue;
            if (L.moe_kind == MOE_3D) {
                need_3d = true;
                need_rg |= (L.moe_gate.kind == MOE3D_JANGT || L.moe_gate.kind == MOE3D_JANGH2 || L.moe_gate.kind == MOE3D_EXL3);
                need_ru |= (L.moe_up.kind   == MOE3D_JANGT || L.moe_up.kind   == MOE3D_JANGH2 || L.moe_up.kind   == MOE3D_EXL3);
                need_ar |= (L.moe_down.kind == MOE3D_JANGT || L.moe_down.kind == MOE3D_JANGH2 || L.moe_down.kind == MOE3D_EXL3);
                need_ut |= (L.moe_gate.kind != L.moe_up.kind);
                max_i = std::max(max_i, (L.moe_gate.kind == MOE3D_EXL3) ? std::max(L.moe_gate.N, L.moe_gate.eff_exl3_n_pad()) : L.moe_gate.N);
                if (L.moe_gate.kind == MOE3D_EXL3) max_k_rot = std::max(max_k_rot, std::max(L.moe_gate.K, L.moe_gate.eff_exl3_k_pad()));
                else max_k_rot = std::max(max_k_rot, L.moe_gate.K);
            } else if (L.moe_kind == MOE_BF16) {
                need_3d = true;
                max_i = std::max(max_i, L.moe_gate_bf16.N);
                max_k_rot = std::max(max_k_rot, L.moe_gate_bf16.K);
            }
        }
        if (need_3d && max_i > 0u) {
            frontier_ensure_moe3d_scratch(
                e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                mg, moe_top_k, max_k_rot, max_i, need_rg, need_ru, need_ar, need_ut);
            moe3d_ensure_coop_scratch(moe_sc, mg, moe_top_k, max_k_rot, max_i, max_k_rot);
        }
        return true;
    }

    /* Advisory 0-ULP SparkCertifiedLmHead builder for Kimi-K3.1 (TP=1/2/3/4 BF16 & headroom-checked
     * Affine LM heads; opt-out via BE_CERT_HEAD=0). Never refuses or fails model execution. */
    void ensure_kimi31_cert_head(be_engine* e) {
        using namespace bloodengine::spark::kimi31_rt;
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
            const uint64_t avail_b = k31_host_avail_bytes();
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

    /* Wave 23 Switchless RoCE AllReduce Dispatcher for Kimi-K3.1:
     *   - TP=4 (`BE_ROCE_RELAYFREE` default ON): Paired FP32 ReduceScatter (((r0+r1)+(r2+r3)) 0-ULP)
     *     + Relay-Free 4x BF16 AllGather (3S = -25% wire, zero CPU relay)
     *   - TP=3 (`BE_ROCE_RELAYFREE` default ON): 1-Hop Switchless Triangle BF16 AllReduce ((r0+r1)+r2, 2S wire, 0-ULP)
     *   - TP=2 / small M<=16 / opt-out: standard frontier_allreduce_f32 */
    bool k31_allreduce_f32(be_engine* e, float* d_buf, size_t count, const char* tag) {
        using namespace bloodengine::spark::kimi31_rt;
        if (!e || !e->roce || tp_ws <= 1u || count == 0u) return true;
        const size_t h_thresh = static_cast<size_t>(std::max<uint32_t>(H, 1024u)) * 16ULL;
        const bool relayfree = k31_roce_relayfree_enabled();
        if (relayfree && count > h_thresh) {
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

    /* Fused 1-launch PDL `FusedAR+Res+RMSNorm` RoCEv2 epilogue for Kimi-K3.1 (clears CLIFF7!) */
    bool k31_fused_ar_res_rmsnorm(
        be_engine* e,
        const float* d_local_f32, float* d_x_res_f32,
        const float* d_next_norm_w, float* d_out_norm_f32,
        uint32_t rows, uint32_t cols, float next_eps, const char* tag)
    {
        if (!e || !e->roce || tp_ws <= 1u || rows == 0u || cols == 0u) return true;
        return check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
            e->roce, d_local_f32, d_x_res_f32, nullptr, d_next_norm_w,
            d_out_norm_f32, nullptr, nullptr,
            rows, rows, cols, 1.0f, 1e-6f, next_eps, 0u, 0u, e->stream), tag);
    }

    /* Fused `Combine+RS4` MXFP8 prefill wire compression (M >= 64 -> 1.94x less wire; M <= 16 -> 0-ULP FP32/BF16).
     * Sizes chunks strictly against `roce_shard_cap * tp_ws` (overflow-free for TP=2, 3, 4) and routes any
     * non-multiple-of-(32*tp_ws) odd-shape tail cleanly through `k31_allreduce_f32`. */
    bool k31_combine_rs4_mxfp8(be_engine* e, float* d_buf, size_t count, uint32_t M, const char* tag) {
        if (!e || !e->roce || tp_ws <= 1u || count == 0u) return true;
        if (M >= 64u && d_roce_ag_loc_bf16 && d_roce_ag_full_bf16 && roce_shard_cap > 0u &&
            !bloodengine::spark::moe3d::moe3d_stream_is_capturing(e->stream)) {
            const size_t align_c = 32ULL * tp_ws;
            const size_t cap_ck  = std::min(kRoceRelayFreeChunk, roce_shard_cap * static_cast<size_t>(tp_ws));
            const size_t max_ck  = (cap_ck / align_c) * align_c;
            const size_t aligned_count = (count / align_c) * align_c;
            if (max_ck > 0u && aligned_count > 0u) {
                for (size_t off = 0u; off < aligned_count; off += max_ck) {
                    const size_t ck = std::min(max_ck, aligned_count - off);
                    const size_t sh = ck / tp_ws;
                    if (sh > roce_shard_cap) return k31_allreduce_f32(e, d_buf + off, count - off, tag);
                    const unsigned b_ch = static_cast<unsigned>((ck + 255ULL) / 256ULL);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(b_ch), dim3(256u), 0u, frontier_pdl_enabled(),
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
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(b_ch), dim3(256u), 0u, frontier_pdl_enabled(),
                        k_eng_bf16_to_f32, d_roce_ag_full_bf16, d_buf + off, ck);
                    e->cur_launches += 4u;
                }
                if (aligned_count < count) {
                    return k31_allreduce_f32(e, d_buf + aligned_count, count - aligned_count, tag);
                }
                return true;
            }
        }
        return k31_allreduce_f32(e, d_buf, count, tag);
    }

    inline void k31_rt_linear(
        be_engine* e, const bloodengine::spark::kimi31_rt::K31Linear& w,
        const float* d_x, float* d_y, uint32_t M,
        bool y_has_mpad = true, const BeMatrix* pf_hint = nullptr)
    {
        bloodengine::spark::kimi31_rt::k31_run_linear(e, w, d_x, d_y, M, y_has_mpad, pf_hint, &exl3_pf_sc);
    }

    /* Wave 20C Native MOE3D_EXL3 Prefill (M >= 17) for Kimi-K3.1:
     *   Hot experts (cnt >= 16, 128-aligned): L2-Tiled EXL3 -> BF16/MXFP8 TC (`launch_exl3_tiled_tc_prefill`) + exact SiTU-GLU
     *   Sparse experts (1 <= cnt < 16): Cooperative Law-7 0-ULP `launch_moe3d_forward_m1_16(..., pre_routed=true)` */
    void ensure_k31_exl3_moe_scratch(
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

    void run_k31_exl3_moe_prefill(
        be_engine* e, const Layer& L,
        const float* d_router_in, const float* d_exp_in, float* d_exp_out, uint32_t M)
    {
        using namespace bloodengine::spark::kimi31;
        using namespace bloodengine::spark::kimi31_rt;
        using namespace bloodengine::spark::moe3d;

        const uint32_t K_in  = L.moe_gate.K;
        const uint32_t I_loc = L.moe_gate.N;
        const uint32_t H_out = L.moe_down.N;
        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
        if (need_lg > e->moe_grp_logits_cap) {
            destroy_bb_graphs();
            spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u);
        }
        k31_rt_linear(e, L.moe_router, d_router_in, e->d_moe_grp_logits, M, true);

        const size_t n_mk = static_cast<size_t>(M) * moe_top_k;
        if (n_mk > moe_cap_ids) {
            destroy_bb_graphs();
            frontier_ensure_moe3d_top_ids(moe_sc, moe_cap_ids, n_mk);
        }
        bloodengine::cuda_math::be_launch_pdl(
            e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
            k_k31_moe_router_sigmoid_bias,
            static_cast<const float*>(e->d_moe_grp_logits),
            static_cast<const float*>(L.d_expert_bias),
            moe_sc.d_top_ids, moe_sc.d_top_w,
            M, moe_num_experts, moe_top_k, moe_route_scale, 1u);
        e->cur_launches++;

        std::vector<int32_t> h_ids(n_mk);
        std::vector<float>   h_wts(n_mk);
        cudaMemcpyAsync(h_ids.data(), moe_sc.d_top_ids, n_mk * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        cudaMemcpyAsync(h_wts.data(), moe_sc.d_top_w,   n_mk * sizeof(float),   cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);

        cudaMemsetAsync(d_exp_out, 0, static_cast<size_t>(M) * H_out * sizeof(float), e->stream);
        const uint32_t E_loc = (ep_end > ep_start) ? (ep_end - ep_start) : 0u;
        if (E_loc == 0u) return;

        std::vector<uint32_t> counts(E_loc, 0u);
        for (size_t i = 0u; i < n_mk; ++i) {
            const int32_t gid = h_ids[i];
            if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                ++counts[static_cast<uint32_t>(gid) - ep_start];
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
                if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                    const uint32_t dst = curs[static_cast<uint32_t>(gid) - ep_start]++;
                    h_toks[dst] = static_cast<int32_t>(m);
                    h_ewts[dst] = h_wts[idx];
                }
            }
        }

        ensure_k31_exl3_moe_scratch(tot_loc, max_me, K_in, I_loc, H_out);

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
        const bool use_pdl = frontier_pdl_enabled();
        const uint32_t kb = (K_in + 255u) / 256u;
        const uint32_t hb = (H_out + 255u) / 256u;
        const size_t gu_stride_u16 = L.moe_gate.eff_exl3_expert_u16_stride();
        const size_t dn_stride_u16 = L.moe_down.eff_exl3_expert_u16_stride();

        for (uint32_t le = 0u; le < E_loc; ++le) {
            const uint32_t me = counts[le];
            if (me == 0u) continue;
            const uint32_t off = offsets[le];
            k31_pdl_launch(e->stream, dim3(kb, me), dim3(256u), use_pdl,
                           k_k31rt_gather_rows_f32,
                           d_exp_in, d_exl3_moe_toks + off, d_exl3_moe_x, me, K_in);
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
                        bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream, use_pdl, I_loc) == cudaSuccess &&
                    bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                        e->lt_handle, exl3_pf_sc, tu, suu, svu, d_exl3_moe_x, d_exl3_moe_u,
                        me, i_pad, k_pad, L.moe_up.eff_exl3_bits2(), L.moe_up.exl3_variant,
                        bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream, use_pdl, I_loc) == cudaSuccess) {
                    k_k31_situ_glu<<<dim3((I_loc + 255u) / 256u, me), 256, 0, e->stream>>>(
                        d_exl3_moe_g, d_exl3_moe_u, d_exl3_moe_g, me, I_loc, situ_beta, situ_linear_beta);
                    if (bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                            e->lt_handle, exl3_pf_sc, td, sud, svd, d_exl3_moe_g, d_exl3_moe_y,
                            me, h_pad, i_pad, L.moe_down.eff_exl3_bits2(), L.moe_down.exl3_variant,
                            bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream, use_pdl, H_out) == cudaSuccess) {
                        k31_pdl_launch(e->stream, dim3(hb, me), dim3(256u), use_pdl,
                                       k_k31rt_scatter_add_weighted_f32,
                                       d_exl3_moe_y, d_exl3_moe_toks + off, d_exl3_moe_wts + off, d_exp_out, me, H_out);
                        e->cur_launches += 14u;
                        continue;
                    }
                }
            }
#endif
            const int32_t e_glob = static_cast<int32_t>(ep_start + le);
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
                    mc, moe_num_experts, 1u, ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, 1.0f,
                    ACT_SITU, Moe3DSitu{situ_beta, situ_linear_beta}, ep_start, ep_end, /*pre_routed=*/true, use_pdl, e->stream);
                k31_pdl_launch(e->stream, dim3(hb, mc), dim3(256u), use_pdl,
                               k_k31rt_scatter_add_weighted_f32,
                               d_exl3_moe_y, d_exl3_moe_toks + off + m0, d_exl3_moe_wts + off + m0, d_exp_out, mc, H_out);
                e->cur_launches += 6u;
            }
        }
    }

    /* ========================================================================
     * Bundled Native 5-Layer DFlash2 MLA Drafter Loader
     * ======================================================================== */

    void free_df2_gpu() {
        destroy_df2_commit_graphs();
        df2_fc.free_gpu();
        df2_sel_proj.free_gpu();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_df2_commit_pos);
        cf(d_df2_hidden_norm); cf(d_df2_final_norm); cf(d_df2_inv_freq);
        cf(d_df2_pred_cb); cf(d_df2_succ_cb);
        for (auto& dl : df2_layers) {
            cf(dl.d_in_norm); cf(dl.d_post_attn_norm);
            cf(dl.d_attn_conv_base); cf(dl.d_mlp_conv_base);
            dl.attn_conv_proj.free_gpu(); dl.mlp_conv_proj.free_gpu();
            dl.q_a_proj.free_gpu(); dl.q_b_proj.free_gpu(); dl.kv_a_proj.free_gpu(); dl.o_proj.free_gpu();
            cf(dl.d_q_a_norm); cf(dl.d_kv_a_norm); cf(dl.d_w_kc_bf16); cf(dl.d_w_vc_bf16);
            dl.gate_proj.free_gpu(); dl.up_proj.free_gpu(); dl.down_proj.free_gpu();
            cf(dl.d_ring_c_kv); cf(dl.d_ring_k_pe);
        }
        df2_layers.clear();
        cf(d_df2_taps); cf(d_df2_ctx); cf(d_df2_h); cf(d_df2_x); cf(d_df2_prep); cf(d_df2_y);
        cf(d_df2_delta); cf(d_df2_q_a); cf(d_df2_q_b); cf(d_df2_q_abs); cf(d_df2_attn_lat);
        cf(d_df2_kv_a); cf(d_df2_c_kv); cf(d_df2_blk_kpe); cf(d_df2_gate); cf(d_df2_up); cf(d_df2_act);
        cf(d_df2_sel_h); cf(d_df2_logits);
        cf(d_df2_top32); cf(d_df2_top32_all); cf(d_df2_top32_mrg);
        cf(d_df2_ids); cf(d_df2_prev_tok); cf(d_df2_out_ids);
        df2_tap_layers.clear();
        df2_tap_cap_rows = 0u;
        df2_kv_len = 0u;
        df2_last_tap_M = 0u;
        df2_has_selector = false;
        df2_loaded = false;
    }

    bool load_dflash2(be_engine* e, const std::string& mpath, bool is_gguf,
                      uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::kimi31;
        using namespace bloodengine::spark::kimi31_rt;
        free_df2_gpu();
        if (const char* no_df = std::getenv("BE_K31_NO_DFLASH2"); no_df && std::atoi(no_df) != 0) {
            return false;
        }

        std::string df_dir;
        if (e->opts.draft_path && e->opts.draft_path[0]) {
            const std::string sp = e->opts.draft_path;
            df_dir = k31_is_dir(sp) ? sp : k31_parent_dir(sp);
        } else if (!is_gguf) {
            if (k31_is_dir(mpath + "/dflash2")) df_dir = mpath + "/dflash2";
        }
        if (df_dir.empty() || !k31_is_file(df_dir + "/config.json")) return false;

        /* Skip gracefully if UMA headroom is below 7 GiB (drafter is ~5.6 GiB / TP) */
        const uint64_t avail = k31_host_avail_bytes();
        const uint64_t est_need = (6200ULL << 20) / std::max(1u, tp_ws);
        if (avail > 0ULL && avail < est_need + (1536ULL << 20)) return false;

        std::string ctxt;
        JVal dc;
        if (!read_file_text(df_dir + "/config.json", ctxt) || !parse_json(ctxt, dc) || dc.kind != JVal::JObj) {
            return false;
        }

        TensorStore dts;
        dts.use_dio = (e->opts.use_direct_io != 0);
        if (!dts.index_safetensors_dir(df_dir) || dts.map.empty()) return false;

        std::string pfx;
        for (const auto& kv : dts.map) {
            const size_t p = kv.first.find("layers.0.");
            if (p != std::string::npos) { pfx = kv.first.substr(0u, p); break; }
        }
        if (!k31_has_linear(dts, pfx + "layers.0.self_attn.kv_a_proj_with_mqa")) return false;

        const JVal* sub = (dc.get("dflash_config") && dc.get("dflash_config")->kind == JVal::JObj)
                        ? dc.get("dflash_config") : nullptr;
        auto di64 = [&](const char* k, int64_t def) -> int64_t {
            if (sub && sub->has(k)) return sub->get_i64(k, def);
            return dc.get_i64(k, def);
        };
        auto df64 = [&](const char* k, double def) -> double {
            if (sub && sub->has(k)) return sub->get_f64(k, def);
            return dc.get_f64(k, def);
        };

        df2_num_layers = static_cast<uint32_t>(di64("num_hidden_layers", kDf2NumLayers));
        df2_block_size = static_cast<uint32_t>(di64("block_size", kDf2BlockSize));
        if (df2_block_size < 2u || df2_block_size > kDf2MaxB) df2_block_size = kDf2BlockSize;
        df2_mask_tok   = static_cast<int32_t>(di64("mask_token_id", kDf2MaskTokId));
        df2_swa_window = static_cast<uint32_t>(di64("sliding_window", kDf2SwaWindow));
        if (df2_swa_window == 0u) df2_swa_window = kDf2SwaWindow;
        df2_inter      = static_cast<uint32_t>(di64("intermediate_size", kDf2Inter));
        df2_q_lora     = static_cast<uint32_t>(di64("q_lora_rank", kMlaQLora));
        df2_num_heads  = static_cast<uint32_t>(di64("num_attention_heads", kMlaNumHeads));
        df2_conv_k     = static_cast<uint32_t>(di64("conv_kernel_size", kDf2ConvKernelSize));
        df2_conv_g     = static_cast<uint32_t>(di64("conv_group_size", kDf2ConvGroupSize));
        df2_sel_rank   = static_cast<uint32_t>(di64("selector_rank", kDf2SelRank));
        df2_sel_top_k  = static_cast<uint32_t>(di64("selector_top_k", kDf2SelTopK));
        if (df2_sel_top_k == 0u || df2_sel_top_k > kDf2SelTopK) df2_sel_top_k = kDf2SelTopK;
        df2_rms_eps    = static_cast<float>(df64("rms_norm_eps", rms_eps));

        df2_tap_layers.clear();
        const JVal* tl = (sub && sub->get("target_layer_ids")) ? sub->get("target_layer_ids") : dc.get("target_layer_ids");
        if (tl && tl->kind == JVal::JArr && !tl->arr.empty()) {
            for (const auto& v : tl->arr) df2_tap_layers.push_back(static_cast<uint32_t>(llround(v.num)));
        } else {
            for (uint32_t i = 0u; i < kDf2NumTaps; ++i) df2_tap_layers.push_back(kDf2TapLayers[i]);
        }

        const uint32_t df2_h_align = ((df2_num_heads % 2u) == 0u) ? 2u : 1u;
        if (!k31_tp_partition(df2_num_heads, df2_h_align, tp_rank, tp_ws, df2_head_start, df2_h_loc)) {
            if (!k31_tp_partition(df2_num_heads, 1u, tp_rank, tp_ws, df2_head_start, df2_h_loc)) return false;
        }
        if (!k31_tp_partition(df2_inter, 128u, tp_rank, tp_ws, df2_inter_start, df2_inter_loc)) {
            if (!k31_tp_partition(df2_inter, 1u, tp_rank, tp_ws, df2_inter_start, df2_inter_loc)) return false;
        }

        /* Compute exact YaRN inv_freq [32] and attention mscale */
        const JVal* rs = (dc.get("rope_parameters") && dc.get("rope_parameters")->kind == JVal::JObj)
                       ? dc.get("rope_parameters")
                       : ((dc.get("rope_scaling") && dc.get("rope_scaling")->kind == JVal::JObj) ? dc.get("rope_scaling") : nullptr);
        const double r_theta     = rs ? rs->get_f64("rope_theta", dc.get_f64("rope_theta", kDf2RopeTheta))
                                      : dc.get_f64("rope_theta", kDf2RopeTheta);
        const double r_factor    = rs ? rs->get_f64("factor", kDf2YarnFactor) : 1.0;
        const double r_beta_fast = rs ? rs->get_f64("beta_fast", kDf2YarnBetaFast) : kDf2YarnBetaFast;
        const double r_beta_slow = rs ? rs->get_f64("beta_slow", kDf2YarnBetaSlow) : kDf2YarnBetaSlow;
        const int    r_orig_max  = rs ? static_cast<int>(rs->get_i64("original_max_position_embeddings", kDf2YarnOrigMaxPos))
                                      : kDf2YarnOrigMaxPos;
        const double r_mscale    = rs ? rs->get_f64("mscale", 1.0) : 1.0;
        const double r_mscale_ad = rs ? rs->get_f64("mscale_all_dim", 1.0) : 1.0;

        float h_inv[kMlaQkRope / 2u];
        k31_build_yarn_inv_freq(h_inv, kMlaQkRope, r_theta, r_factor, r_orig_max, r_beta_fast, r_beta_slow);
        auto yarn_get_mscale = [](double scale, double ms) -> double {
            return (scale <= 1.0) ? 1.0 : (0.1 * ms * std::log(scale) + 1.0);
        };
        const double ms_eff = (r_factor > 1.0 && r_mscale_ad > 0.0)
            ? (yarn_get_mscale(r_factor, r_mscale) / yarn_get_mscale(r_factor, r_mscale_ad))
            : 1.0;
        df2_mla_scale = static_cast<float>((ms_eff * ms_eff) / std::sqrt(static_cast<double>(kMlaQkHead)));

        uint64_t df_w_bytes = 0u, df_kv_bytes = 0u;
        if (cudaMalloc(&d_df2_inv_freq, sizeof(h_inv)) != cudaSuccess) { free_df2_gpu(); return false; }
        cudaMemcpy(d_df2_inv_freq, h_inv, sizeof(h_inv), cudaMemcpyHostToDevice);
        df_w_bytes += sizeof(h_inv);

        /* Target tap projection fc [H, n_taps * H] (col-sharded across TP=1/2/3/4!) + norms */
        const uint32_t fc_full_k = static_cast<uint32_t>(df2_tap_layers.size()) * H;
        df2_fc_sharded = (tp_ws > 1u) && k31_tp_partition(fc_full_k, 128u, tp_rank, tp_ws, df2_fc_c0, df2_fc_k_loc);
        if (!df2_fc_sharded) { df2_fc_c0 = 0u; df2_fc_k_loc = fc_full_k; }

        if (!k31_load_linear_slice(e, dts, pfx + "fc", H, 0u, H, fc_full_k, df2_fc_c0, df2_fc_k_loc, df2_fc, df_w_bytes, true, tp_rank) ||
            !load_vec_f32(dts, pfx + "hidden_norm.weight", &d_df2_hidden_norm, nullptr, &df_w_bytes) ||
            !load_vec_f32(dts, pfx + "norm.weight",        &d_df2_final_norm,  nullptr, &df_w_bytes)) {
            free_df2_gpu();
            return false;
        }

        /* Optional 256-rank CP-Trilinear Markov Candidate Selector over Top-K base logits */
        df2_vocab_loc = e->lm_head_sharded_b16 ? k31_b16_local_rows(V, tp_rank, tp_ws) : V;
        const std::string spfx = pfx + "candidate_selector.";
        if (k31_has_linear(dts, spfx + "hidden_projection") &&
            dts.has(spfx + "predecessor_codebook") &&
            dts.has(spfx + "successor_codebook")) {
            uint32_t pred_rows = 0u, succ_rows = 0u;
            if (k31_load_linear_slice(e, dts, spfx + "hidden_projection", df2_sel_rank, 0u, df2_sel_rank, H, 0u, H,
                                      df2_sel_proj, df_w_bytes, false, tp_rank) &&
                k31_load_mat_bf16_b16(dts, spfx + "predecessor_codebook", V, df2_sel_rank, false, 0u, 1u,
                                      &d_df2_pred_cb, pred_rows, df_w_bytes) &&
                k31_load_mat_bf16_b16(dts, spfx + "successor_codebook", V, df2_sel_rank, false, 0u, 1u,
                                      &d_df2_succ_cb, succ_rows, df_w_bytes) &&
                pred_rows == V && succ_rows == V) {
                df2_has_selector = true;
            }
        }

        /* Load 5 DFlash2 MLA + Dynamic Grouped Conv + SwiGLU Layers */
        const uint32_t conv_out = (df2_conv_k > 0u && df2_conv_g > 0u) ? (2u * df2_conv_k * (H / df2_conv_g)) : 0u;
        df2_layers.resize(df2_num_layers);
        for (uint32_t li = 0u; li < df2_num_layers; ++li) {
            Df2Layer& dl = df2_layers[li];
            const std::string lp = pfx + "layers." + std::to_string(li);
            const std::string ap = lp + ".self_attn";
            const std::string mp = lp + ".mlp";

            if (!load_vec_f32(dts, lp + ".input_layernorm.weight",          &dl.d_in_norm,        nullptr, &df_w_bytes) ||
                !load_vec_f32(dts, lp + ".post_attention_layernorm.weight", &dl.d_post_attn_norm, nullptr, &df_w_bytes)) {
                free_df2_gpu();
                return false;
            }
            if (conv_out > 0u && dts.has(lp + ".attention_conv.base_kernel") &&
                k31_has_linear(dts, lp + ".attention_conv.kernel_projection")) {
                load_vec_bf16(dts, lp + ".attention_conv.base_kernel", &dl.d_attn_conv_base, &df_w_bytes);
                k31_load_linear_slice(e, dts, lp + ".attention_conv.kernel_projection",
                                      conv_out, 0u, conv_out, H, 0u, H, dl.attn_conv_proj, df_w_bytes, false, tp_rank);
            }
            if (conv_out > 0u && dts.has(lp + ".mlp_conv.base_kernel") &&
                k31_has_linear(dts, lp + ".mlp_conv.kernel_projection")) {
                load_vec_bf16(dts, lp + ".mlp_conv.base_kernel", &dl.d_mlp_conv_base, &df_w_bytes);
                k31_load_linear_slice(e, dts, lp + ".mlp_conv.kernel_projection",
                                      conv_out, 0u, conv_out, H, 0u, H, dl.mlp_conv_proj, df_w_bytes, false, tp_rank);
            }

            bool ok = k31_load_linear_slice(e, dts, ap + ".q_a_proj", df2_q_lora, 0u, df2_q_lora, H, 0u, H, dl.q_a_proj, df_w_bytes, true, tp_rank)
                   && load_vec_f32(dts, ap + ".q_a_layernorm.weight", &dl.d_q_a_norm, nullptr, &df_w_bytes)
                   && k31_load_linear_slice(e, dts, ap + ".q_b_proj", df2_num_heads * kMlaQkHead,
                                            df2_head_start * kMlaQkHead, df2_h_loc * kMlaQkHead,
                                            df2_q_lora, 0u, df2_q_lora, dl.q_b_proj, df_w_bytes, true, tp_rank)
                   && k31_load_linear_slice(e, dts, ap + ".kv_a_proj_with_mqa", kMlaKvLora + kMlaQkRope,
                                            0u, kMlaKvLora + kMlaQkRope, H, 0u, H, dl.kv_a_proj, df_w_bytes, true, tp_rank)
                   && load_vec_f32(dts, ap + ".kv_a_layernorm.weight", &dl.d_kv_a_norm, nullptr, &df_w_bytes)
                   && k31_load_linear_slice(e, dts, ap + ".o_proj", H, 0u, H, df2_num_heads * kMlaVDim,
                                            df2_head_start * kMlaVDim, df2_h_loc * kMlaVDim, dl.o_proj, df_w_bytes, true, tp_rank);
            if (ok) {
                K31Linear tmp_kvb;
                uint64_t tmp_b = 0u;
                ok = k31_load_linear_slice(e, dts, ap + ".kv_b_proj",
                                           df2_num_heads * (kMlaQkNope + kMlaVDim),
                                           df2_head_start * (kMlaQkNope + kMlaVDim),
                                           df2_h_loc * (kMlaQkNope + kMlaVDim),
                                           kMlaKvLora, 0u, kMlaKvLora, tmp_kvb, tmp_b, false, tp_rank)
                  && k31_dequant_kv_b_to_kc_vc_bf16(tmp_kvb, df2_h_loc, &dl.d_w_kc_bf16, &dl.d_w_vc_bf16, e->stream, df_w_bytes);
                tmp_kvb.free_gpu();
            }
            if (ok) {
                ok = k31_load_linear_slice(e, dts, mp + ".gate_proj", df2_inter, df2_inter_start, df2_inter_loc, H, 0u, H, dl.gate_proj, df_w_bytes, false, tp_rank)
                  && k31_load_linear_slice(e, dts, mp + ".up_proj",   df2_inter, df2_inter_start, df2_inter_loc, H, 0u, H, dl.up_proj,   df_w_bytes, false, tp_rank)
                  && k31_load_linear_slice(e, dts, mp + ".down_proj", H, 0u, H, df2_inter, df2_inter_start, df2_inter_loc, dl.down_proj, df_w_bytes, false, tp_rank);
                dl.mlp_exl3_same_su = ok &&
                    (dl.gate_proj.kind == K31Linear::KIND_BE && dl.up_proj.kind == K31Linear::KIND_BE &&
                     dl.gate_proj.be.kind == MAT_EXL3 && dl.up_proj.be.kind == MAT_EXL3) &&
                    k31_exl3_su_equal(dts, mp + ".gate_proj", mp + ".up_proj", 0u, H);
            }
            if (!ok) { free_df2_gpu(); return false; }

            /* Allocate SWA-1024 circular ring KV */
            const size_t c_bytes = static_cast<size_t>(df2_swa_window) * kMlaKvLora * sizeof(__nv_bfloat16);
            const size_t k_bytes = static_cast<size_t>(df2_swa_window) * kMlaQkRope * sizeof(__nv_bfloat16);
            if (cudaMalloc(&dl.d_ring_c_kv, c_bytes) != cudaSuccess ||
                cudaMalloc(&dl.d_ring_k_pe, k_bytes) != cudaSuccess) {
                free_df2_gpu();
                return false;
            }
            cudaMemset(dl.d_ring_c_kv, 0, c_bytes);
            cudaMemset(dl.d_ring_k_pe, 0, k_bytes);
            df_kv_bytes += c_bytes + k_bytes;
        }

        /* Allocate DFlash2 Scratch */
        const size_t c_out = std::max<size_t>(conv_out, 1u);
        auto ck = [](cudaError_t err) { return err == cudaSuccess; };
        if (!ck(cudaMalloc(&d_df2_ctx,      static_cast<size_t>(kDf2CommitChunk) * H * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_h,        static_cast<size_t>(kDf2MaxB) * H * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_x,        static_cast<size_t>(kDf2MaxB) * H * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_prep,     static_cast<size_t>(kDf2MaxB) * H * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_y,        static_cast<size_t>(kDf2MaxB) * H * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_delta,    static_cast<size_t>(kDf2MaxB) * c_out * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_q_a,      static_cast<size_t>(kDf2MaxB) * df2_q_lora * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_q_b,      static_cast<size_t>(kDf2MaxB) * df2_h_loc * kMlaQkHead * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_q_abs,    static_cast<size_t>(kDf2MaxB) * df2_h_loc * kMlaKvLora * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_attn_lat, static_cast<size_t>(kDf2MaxB) * df2_h_loc * kMlaKvLora * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_kv_a,     static_cast<size_t>(kDf2CommitChunk) * (kMlaKvLora + kMlaQkRope) * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_c_kv,     static_cast<size_t>(kDf2CommitChunk) * kMlaKvLora * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_blk_kpe,  static_cast<size_t>(kDf2MaxB) * kMlaQkRope * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_gate,     static_cast<size_t>(kDf2MaxB) * df2_inter_loc * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_up,       static_cast<size_t>(kDf2MaxB) * df2_inter_loc * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_act,      static_cast<size_t>(kDf2MaxB) * df2_inter_loc * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_sel_h,     static_cast<size_t>(kDf2MaxB) * std::max<uint32_t>(1u, df2_sel_rank) * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_logits,    static_cast<size_t>(kDf2MaxB) * df2_vocab_loc * sizeof(float))) ||
            !ck(cudaMalloc(&d_df2_top32,     static_cast<size_t>(kDf2MaxB) * kDf2SelTopK * sizeof(K31TopKCand))) ||
            !ck(cudaMalloc(&d_df2_top32_all, 4ULL * static_cast<size_t>(kDf2MaxB) * kDf2SelTopK * sizeof(K31TopKCand))) ||
            !ck(cudaMalloc(&d_df2_top32_mrg, static_cast<size_t>(kDf2MaxB) * kDf2SelTopK * sizeof(K31TopKCand))) ||
            !ck(cudaMalloc(&d_df2_ids,        kDf2MaxB * sizeof(int32_t))) ||
            !ck(cudaMalloc(&d_df2_prev_tok,   sizeof(int32_t))) ||
            !ck(cudaMalloc(&d_df2_out_ids,    kDf2MaxB * sizeof(int32_t))) ||
            !ck(cudaMalloc(&d_df2_commit_pos, sizeof(int32_t)))) {
            free_df2_gpu();
            return false;
        }

        tot_bytes += df_w_bytes;
        kv_tot    += df_kv_bytes;
        df2_loaded = true;
        spec_ctrl.reset((df2_block_size > 1u) ? (df2_block_size - 1u) : 4u);
        return true;
    }

    /* ========================================================================
     * Backbone Loader (`Kimi31Runtime::load`)
     * ======================================================================== */

    bool load(be_engine* e, const TensorStore& ts, const JVal* cfg, const JVal& root_cfg,
              const std::string& mpath, bool is_gguf,
              uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::kimi31;
        using namespace bloodengine::spark::kimi31_rt;
        using namespace bloodengine::spark::moe3d;

        free_gpu();
        if (!e || !cfg) return false;

        tp_rank = e->opts.tp_rank;
        tp_ws   = std::max<uint32_t>(e->opts.tp_world_size, 1u);
        max_seq = e->opts.max_seq_len;
        use_bf16_kv = (e->opts.kv_mode == BE_KV_BF16);

        /* 1. Detect tensor naming prefix (`language_model.model.` vs `model.`) */
        const std::string pfx = ts.has("language_model.model.embed_tokens.weight") ? "language_model.model."
                              : (ts.has("model.embed_tokens.weight") ? "model." : "");
        const std::string lm_name = ts.has("language_model.lm_head.weight") ? "language_model.lm_head"
                                  : (has_any_matrix(ts, "language_model.lm_head") ? "language_model.lm_head"
                                  : (has_any_matrix(ts, "lm_head") ? "lm_head" : (pfx + "embed_tokens")));

        /* 2. Read Exact Kimi-K3.1 Architecture Config */
        num_layers       = static_cast<uint32_t>(cfg->get_i64("num_hidden_layers", kNumLayers));
        first_k_dense    = static_cast<uint32_t>(cfg->get_i64("first_k_dense_replace", kFirstKDense));
        H                = static_cast<uint32_t>(cfg->get_i64("hidden_size", kHidden));
        V                = static_cast<uint32_t>(cfg->get_i64("vocab_size", kVocab));
        num_heads        = static_cast<uint32_t>(cfg->get_i64("num_attention_heads", kKdaNumHeads));
        dense_inter      = static_cast<uint32_t>(cfg->get_i64("intermediate_size", kDenseInter));
        q_lora           = static_cast<uint32_t>(cfg->get_i64("q_lora_rank", kMlaQLora));
        moe_num_experts  = static_cast<uint32_t>(cfg->get_i64("num_experts", cfg->get_i64("n_routed_experts", kMoeNumExperts)));
        moe_top_k        = static_cast<uint32_t>(cfg->get_i64("num_experts_per_token", cfg->get_i64("num_experts_per_tok", kMoeTopK)));
        moe_latent_dim   = static_cast<uint32_t>(cfg->get_i64("moe_latent_size", cfg->get_i64("routed_expert_hidden_size", kMoeLatentDim)));
        moe_inter        = static_cast<uint32_t>(cfg->get_i64("moe_intermediate_size", kMoeInter));
        const uint32_t n_shared = static_cast<uint32_t>(cfg->get_i64("num_shared_experts", cfg->get_i64("n_shared_experts", kMoeNumShared)));
        moe_shared_inter = static_cast<uint32_t>(cfg->get_i64("shared_expert_intermediate_size", static_cast<int64_t>(n_shared) * moe_inter));
        rms_eps          = static_cast<float>(cfg->get_f64("rms_norm_eps", kRmsEps));
        situ_beta        = static_cast<float>(cfg->get_f64("activation_situ_beta", kSituBeta));
        situ_linear_beta = static_cast<float>(cfg->get_f64("activation_situ_linear_beta", kSituLinearBeta));
        moe_route_scale  = static_cast<float>(cfg->get_f64("routed_scaling_factor", kMoeRoutedScale));
        tie_embeddings   = cfg->get_bool("tie_word_embeddings", root_cfg.get_bool("tie_word_embeddings", false));

        attn_res_blk     = static_cast<uint32_t>(cfg->get_i64("attn_res_block_size", kAttnResBlockSize));
        has_attn_res     = (attn_res_blk > 0u) && ts.has(pfx + "output_attn_res_norm.weight") && ts.has(pfx + "output_attn_res_proj.weight");
        attn_res_max_banks = has_attn_res ? ((num_layers + attn_res_blk - 1u) / attn_res_blk) : 0u;
        if (attn_res_max_banks > 16u) attn_res_max_banks = 16u;

        /* Linear-attn (KDA) & DSA sub-configs */
        const JVal* la_cfg = (cfg->get("linear_attn_config") && cfg->get("linear_attn_config")->kind == JVal::JObj)
                           ? cfg->get("linear_attn_config") : nullptr;
        kda_lower_bound = la_cfg ? static_cast<float>(la_cfg->get_f64("gate_lower_bound", kKdaLowerBound))
                                 : static_cast<float>(cfg->get_f64("gate_lower_bound", kKdaLowerBound));

        const JVal* dsa_cfg = (cfg->get("dsa_config") && cfg->get("dsa_config")->kind == JVal::JObj)
                            ? cfg->get("dsa_config") : nullptr;
        dsa_topk        = static_cast<uint32_t>(dsa_cfg ? dsa_cfg->get_i64("index_topk", kDsaTopK)
                                                        : cfg->get_i64("index_topk", kDsaTopK));
        dsa_skip_offset = static_cast<uint32_t>(dsa_cfg ? dsa_cfg->get_i64("index_skip_topk_offset", kDsaSkipTopKOffset)
                                                        : cfg->get_i64("index_skip_topk_offset", kDsaSkipTopKOffset));
        dsa_sparse_thresh = dsa_topk + dsa_skip_offset;
        mla_scale = 1.0f / std::sqrt(static_cast<float>(kMlaQkHead));

        /* Build 0-indexed DSA layer mask from 1-indexed `dsa_layers` / `full_attn_layers` */
        std::vector<bool> dsa_mask(num_layers, false);
        const JVal* dl_arr = (dsa_cfg && dsa_cfg->get("dsa_layers") && dsa_cfg->get("dsa_layers")->kind == JVal::JArr)
                           ? dsa_cfg->get("dsa_layers")
                           : ((la_cfg && la_cfg->get("full_attn_layers") && la_cfg->get("full_attn_layers")->kind == JVal::JArr)
                              ? la_cfg->get("full_attn_layers") : nullptr);
        if (dl_arr) {
            for (const auto& v : dl_arr->arr) {
                const int64_t idx1 = llround(v.num);
                if (idx1 >= 1 && static_cast<uint32_t>(idx1) <= num_layers) {
                    dsa_mask[static_cast<uint32_t>(idx1 - 1)] = true;
                }
            }
        } else {
            for (uint32_t li = 0u; li < num_layers; ++li) {
                dsa_mask[li] = is_dsa_layer(static_cast<int>(li));
            }
        }

        /* 3. TP=1/2/3/4 Sharding Geometry (align=2 on even num_heads keeps q_b_proj H_loc*192 128-aligned for EXL3 on TP=3!) */
        const uint32_t head_align = ((num_heads % 2u) == 0u) ? 2u : 1u;
        if (!k31_tp_partition(num_heads, head_align, tp_rank, tp_ws, head_start, H_loc)) {
            if (!k31_tp_partition(num_heads, 1u, tp_rank, tp_ws, head_start, H_loc)) return false;
        }
        dim_loc = H_loc * kKdaHeadDim;
        dcp_size     = k31_resolve_dcp_size(e->opts, tp_ws);
        dcp_rank     = (dcp_size > 1u) ? (tp_rank % dcp_size) : 0u;
        dcp_h_max    = H_loc;
        kv_local_cap = k31_dcp_local_cap(max_seq, dcp_size);
        if (dcp_size > 1u) {
            for (uint32_t r = 0u; r < tp_ws; ++r) {
                uint32_t rs = 0u, rc = 0u;
                if ((k31_tp_partition(num_heads, head_align, r, tp_ws, rs, rc) ||
                     k31_tp_partition(num_heads, 1u, r, tp_ws, rs, rc)) && rc > dcp_h_max) {
                    dcp_h_max = rc;
                }
            }
        }
        if (!k31_tp_partition(dense_inter, 128u, tp_rank, tp_ws, dense_inter_start, dense_inter_loc)) {
            if (!k31_tp_partition(dense_inter, 1u, tp_rank, tp_ws, dense_inter_start, dense_inter_loc)) return false;
        }
        if (moe_shared_inter > 0u) {
            if (!k31_tp_partition(moe_shared_inter, 64u, tp_rank, tp_ws, moe_sh_start, moe_sh_loc)) {
                if (!k31_tp_partition(moe_shared_inter, 1u, tp_rank, tp_ws, moe_sh_start, moe_sh_loc)) return false;
            }
        }
        {
            uint32_t ep_cnt = 0u;
            if (!k31_tp_partition(moe_num_experts, 1u, tp_rank, tp_ws, ep_start, ep_cnt)) return false;
            ep_end = ep_start + ep_cnt;
        }
        /* 128-aligned latent col-sharding first (gives {1280,1152,1152} on TP=3: EXL3 + Q6 + JANGT native!) */
        if (!k31_tp_partition(moe_latent_dim, 128u, tp_rank, tp_ws, moe_up_c0, moe_up_cloc)) {
            if (!k31_tp_partition(moe_latent_dim, 64u, tp_rank, tp_ws, moe_up_c0, moe_up_cloc)) {
                if (!k31_tp_partition(moe_latent_dim, 1u, tp_rank, tp_ws, moe_up_c0, moe_up_cloc)) return false;
            }
        }

        /* Populate be_engine info fields so spark_engine.cu allocates matching scratch */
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
        e->embed_scale            = 1.0f;
        e->output_mult            = 1.0f;
        e->final_softcap          = 0.0f;
        e->tie_embeddings         = tie_embeddings;
        e->eos_ids = read_eos_ids(*cfg, V);
        if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(root_cfg, V);
        if (e->eos_ids.empty()) e->eos_ids.push_back(163586);

        /* 4. Load Top-Level Weights (TP-sharded embed_tokens, norm, output_attn_res, Block-16 lm_head) */
        embed_sharded   = false;
        embed_row_start = 0u;
        embed_row_count = V;
        bool emb_ok = false;
        if (tp_ws > 1u && !tie_embeddings &&
            k31_tp_partition(V, 16u, tp_rank, tp_ws, embed_row_start, embed_row_count)) {
            const TensorEntry* pe = ts.get(pfx + "embed_tokens.weight");
            if (pe && pe->shape.size() == 2 && pe->shape[0] == V && pe->shape[1] == H &&
                (pe->dtype == "BF16" || pe->dtype == "F16" || pe->dtype == "F32")) {
                emb_ok = load_matrix(ts, pfx + "embed_tokens", embed_row_count, H, 0u, 0u, 1u, 0u,
                                     e->embed_tokens, tot_bytes, false, embed_row_start);
                if (emb_ok) embed_sharded = true;
            }
        }
        if (!emb_ok) {
            embed_row_start = 0u;
            embed_row_count = V;
            emb_ok = load_matrix(ts, pfx + "embed_tokens", V, H, 0u, 0u, 1u, 0u, e->embed_tokens, tot_bytes, false);
        }
        if (!emb_ok ||
            !load_vec_f32(ts, pfx + "norm.weight", &e->d_final_norm, nullptr, &tot_bytes)) {
            free_gpu();
            return false;
        }
        if (has_attn_res) {
            if (!k31_load_res_cw(ts, pfx + "output_attn_res_norm.weight", pfx + "output_attn_res_proj.weight",
                                 H, &d_out_res_cw, e->stream, tot_bytes)) {
                free_gpu();
                return false;
            }
        }
        if (!tie_embeddings) {
            if (!k31_load_lm_head_b16(ts, lm_name, V, H, tp_rank, tp_ws, e->lm_head, e->lm_head_sharded_b16, tot_bytes)) {
                free_gpu();
                return false;
            }
        }

        /* Allocate Graph dynamic-pos + pinned staging + Wave 23 switchless RoCE staging (TP=3/4) */
        if (cudaMalloc(&d_graph_pos, sizeof(int32_t)) != cudaSuccess ||
            cudaHostAlloc(&h_k31_pin, 36u * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            free_gpu();
            return false;
        }
        if (tp_ws >= 2u) {
            roce_shard_cap = k31_roce_shard_cap(kRoceRelayFreeChunk, tp_ws);
            if (cudaMalloc(&d_roce_rs_f32,       roce_shard_cap * sizeof(float))         != cudaSuccess ||
                cudaMalloc(&d_roce_ag_loc_bf16,  roce_shard_cap * sizeof(__nv_bfloat16)) != cudaSuccess ||
                cudaMalloc(&d_roce_ag_full_bf16, kRoceRelayFreeChunk * sizeof(__nv_bfloat16)) != cudaSuccess) {
                free_gpu();
                return false;
            }
        }
        {
            const auto wp_cfg = bloodengine::spark::BeWeightPoolConfig::from_env_and_flag();
            if (wp_cfg.use_page_kinds) {
                const uint32_t moe_layers = (num_layers > first_k_dense) ? (num_layers - first_k_dense) : 0u;
                const uint32_t loc_e = ep_end - ep_start;
                const size_t est_hot = static_cast<size_t>(moe_layers) * loc_e * 3ULL * moe_latent_dim * moe_inter / 4ULL;
                weight_pool.init(std::min<size_t>(est_hot, 48ULL << 30), wp_cfg, e->stream);
                if (weight_pool.page_kinds_active() && tp_rank == 0u) {
                    char wp_buf[256];
                    weight_pool.telemetry().format_summary(wp_buf, sizeof(wp_buf));
                    fprintf(stderr, "[spark_kimi31] %s\n", wp_buf);
                }
            }
        }

        /* 5. Load All 93 Hybrid Layers (+ Wave 26D Auto/Explicit Strata NVMe Offload for Ragged JANGT!) */
        uint32_t cnt_ragged = 0u, cnt_ragged_strata = 0u, cnt_exl3 = 0u, exl3_b2 = 0u, cnt_mxfp8 = 0u, cnt_nvfp4 = 0u, cnt_3d = 0u, cnt_bf16 = 0u;
        bloodengine::spark::BeWeightPool* hot_pool = weight_pool.page_kinds_active() ? &weight_pool : nullptr;
        layers.resize(num_layers);

        /* Pre-probe total local Ragged JANGT expert bytes (0 disk I/O!) to decide Strata NVMe offload */
        bool use_ragged_strata = false;
        uint64_t est_ragged_bytes = 0ULL;
        {
            const uint32_t e_cnt_p = ep_end - ep_start;
            for (uint32_t li = first_k_dense; li < num_layers; ++li) {
                const std::string lp = pfx + "layers." + std::to_string(li);
                const std::string mp = k31_has_linear(ts, lp + ".block_sparse_moe.gate")
                                     ? (lp + ".block_sparse_moe") : (lp + ".mlp");
                const std::string ep_base = k31_resolve_moe_experts_prefix(ts, mp, ep_start);
                const std::string ep = ep_base + "." + std::to_string(ep_start);
                if (!ts.has(ep + ".w1.jt_packed")) continue;
                for (uint32_t le = 0u; le < e_cnt_p; ++le) {
                    const std::string eep = ep_base + "." + std::to_string(ep_start + le);
                    if (const TensorEntry* t = ts.get(eep + ".w1.jt_packed")) est_ragged_bytes += t->byte_len;
                    if (const TensorEntry* t = ts.get(eep + ".w2.jt_packed")) est_ragged_bytes += t->byte_len;
                    if (const TensorEntry* t = ts.get(eep + ".w3.jt_packed")) est_ragged_bytes += t->byte_len;
                }
            }
            if (est_ragged_bytes > 0ULL && !ts.is_gguf) {
                const char* off_env = std::getenv("BE_EXPERT_OFFLOAD");
                const char* vb_env  = std::getenv("BE_EXPERT_VRAM_MB");
                const bool force_off = (off_env && (std::strcmp(off_env, "0") == 0 || std::strcmp(off_env, "off") == 0 || std::strcmp(off_env, "none") == 0));
                const bool force_on  = (off_env && (std::strcmp(off_env, "nvme") == 0 || std::strcmp(off_env, "1") == 0 || std::strcmp(off_env, "on") == 0)) ||
                                       (vb_env && vb_env[0] != '\0');
                if (!force_off) {
                    if (force_on) {
                        use_ragged_strata = true;
                    } else {
                        size_t free_b = 0u, total_b = 0u;
                        (void)cudaMemGetInfo(&free_b, &total_b);
                        const uint64_t avail_kb = read_memavailable_kb();
                        uint64_t avail_b = (free_b > 0u) ? static_cast<uint64_t>(free_b) : (avail_kb * 1024ULL);
                        if (avail_kb > 0ULL && avail_kb * 1024ULL < avail_b) avail_b = avail_kb * 1024ULL;
                        /* Reserve ~70 GB for backbone+KV+scratch; auto-engage Strata when routed experts won't fit! */
                        const uint64_t backbone_est = (70ULL << 30) / std::max<uint32_t>(tp_ws, 1u);
                        if (avail_b > 0ULL && est_ragged_bytes + backbone_est > avail_b) {
                            use_ragged_strata = true;
                        }
                    }
                }
            }
        }
        std::unordered_map<std::string, uint32_t> strata_shard_map;
        std::vector<std::string> strata_shard_paths;
        std::vector<std::vector<BeStrataExpertDesc>> strata_pending_descs;
        uint64_t strata_tot_exp_bytes = 0ULL;
        uint32_t strata_max_exp_bytes = 0u;

        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];
            const std::string lp = pfx + "layers." + std::to_string(li);
            const std::string ap = lp + ".self_attn";

            /* Layer norms + pre-folded Block-AttnRes score vectors */
            if (!load_vec_f32(ts, lp + ".input_layernorm.weight",          &L.d_in_norm,        nullptr, &tot_bytes) ||
                !load_vec_f32(ts, lp + ".post_attention_layernorm.weight", &L.d_post_attn_norm, nullptr, &tot_bytes)) {
                free_gpu();
                return false;
            }
            if (has_attn_res) {
                if (!k31_load_res_cw(ts, lp + ".self_attention_res_norm.weight", lp + ".self_attention_res_proj.weight",
                                     H, &L.d_attn_res_cw, e->stream, tot_bytes) ||
                    !k31_load_res_cw(ts, lp + ".mlp_res_norm.weight", lp + ".mlp_res_proj.weight",
                                     H, &L.d_mlp_res_cw, e->stream, tot_bytes)) {
                    free_gpu();
                    return false;
                }
            }

            /* Determine attention kind from config + tensor sanity check */
            L.is_dsa = dsa_mask[li] || k31_has_linear(ts, ap + ".kv_a_proj_with_mqa");

            if (!L.is_dsa) {
                /* ---- KDA Layer (69 layers) ---- */
                const uint32_t full_dim = num_heads * kKdaHeadDim;
                const uint32_t d_start  = head_start * kKdaHeadDim;
                const uint32_t fa_rank  = k31_probe_mat_rows(ts, ap + ".f_a_proj", kKdaHeadDim);

                bool ok = k31_load_linear_slice(e, ts, ap + ".q_proj", full_dim, d_start, dim_loc, H, 0u, H, L.kda_q_proj, tot_bytes, true, tp_rank, hot_pool)
                       && k31_load_linear_slice(e, ts, ap + ".k_proj", full_dim, d_start, dim_loc, H, 0u, H, L.kda_k_proj, tot_bytes, true, tp_rank, hot_pool)
                       && k31_load_linear_slice(e, ts, ap + ".v_proj", full_dim, d_start, dim_loc, H, 0u, H, L.kda_v_proj, tot_bytes, true, tp_rank, hot_pool)
                       && k31_load_linear_slice(e, ts, ap + ".g_proj", full_dim, d_start, dim_loc, H, 0u, H, L.kda_g_proj, tot_bytes, true, tp_rank, hot_pool)
                       && k31_load_linear_slice(e, ts, ap + ".b_proj", num_heads, head_start, H_loc, H, 0u, H, L.kda_b_proj, tot_bytes, true, tp_rank, hot_pool)
                       && k31_load_linear_slice(e, ts, ap + ".o_proj", H, 0u, H, full_dim, d_start, dim_loc, L.kda_o_proj, tot_bytes, true, tp_rank, hot_pool);

                if (ok && k31_has_linear(ts, ap + ".f_a_proj") && k31_has_linear(ts, ap + ".f_b_proj")) {
                    ok = k31_load_linear_slice(e, ts, ap + ".f_a_proj", fa_rank, 0u, fa_rank, H, 0u, H, L.kda_f_a_proj, tot_bytes, true, tp_rank)
                      && k31_load_linear_slice(e, ts, ap + ".f_b_proj", full_dim, d_start, dim_loc, fa_rank, 0u, fa_rank, L.kda_f_b_proj, tot_bytes, true, tp_rank);
                } else if (ok && k31_has_linear(ts, ap + ".f_proj")) {
                    ok = k31_load_linear_slice(e, ts, ap + ".f_proj", full_dim, d_start, dim_loc, H, 0u, H, L.kda_f_b_proj, tot_bytes, true, tp_rank);
                } else {
                    ok = false;
                }

                /* CRITICAL: A_log on disk is padded F32 [128] where [0..95] are valid -> slice [head_start, H_loc)! */
                uint32_t on_len = 0u;
                ok = ok
                  && load_vec_f32(ts, ap + ".A_log",           &L.d_a_log,    nullptr, &tot_bytes, head_start, H_loc)
                  && load_vec_f32(ts, ap + ".dt_bias",         &L.d_dt_bias,  nullptr, &tot_bytes, d_start, dim_loc)
                  && load_vec_f32(ts, ap + ".q_conv1d.weight", &L.d_q_conv_w, nullptr, &tot_bytes, d_start * kKdaConvK, dim_loc * kKdaConvK)
                  && load_vec_f32(ts, ap + ".k_conv1d.weight", &L.d_k_conv_w, nullptr, &tot_bytes, d_start * kKdaConvK, dim_loc * kKdaConvK)
                  && load_vec_f32(ts, ap + ".v_conv1d.weight", &L.d_v_conv_w, nullptr, &tot_bytes, d_start * kKdaConvK, dim_loc * kKdaConvK);

                if (ok && ts.has(ap + ".o_norm.weight")) {
                    const TensorEntry* ton = ts.get(ap + ".o_norm.weight");
                    const uint64_t on_tot = (ton && !ton->shape.empty()) ? ton->shape[0] : kKdaHeadDim;
                    if (on_tot == full_dim) {
                        ok = load_vec_f32(ts, ap + ".o_norm.weight", &L.d_o_norm, &on_len, &tot_bytes, d_start, dim_loc);
                        L.o_norm_stride = kKdaHeadDim;
                    } else {
                        ok = load_vec_f32(ts, ap + ".o_norm.weight", &L.d_o_norm, &on_len, &tot_bytes, 0u, kKdaHeadDim);
                        L.o_norm_stride = 0u;
                    }
                }
                if (ok && ts.has(ap + ".q_conv1d.bias")) load_vec_f32(ts, ap + ".q_conv1d.bias", &L.d_q_conv_b, nullptr, &tot_bytes, d_start, dim_loc);
                if (ok && ts.has(ap + ".k_conv1d.bias")) load_vec_f32(ts, ap + ".k_conv1d.bias", &L.d_k_conv_b, nullptr, &tot_bytes, d_start, dim_loc);
                if (ok && ts.has(ap + ".v_conv1d.bias")) load_vec_f32(ts, ap + ".v_conv1d.bias", &L.d_v_conv_b, nullptr, &tot_bytes, d_start, dim_loc);
                if (!ok) { free_gpu(); return false; }

                /* Allocate persistent KDA Conv1D + SSM recurrent state */
                const size_t conv_b = 3ULL * dim_loc * sizeof(float);
                const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
                if (cudaMalloc(&L.d_q_conv_st, conv_b) != cudaSuccess ||
                    cudaMalloc(&L.d_k_conv_st, conv_b) != cudaSuccess ||
                    cudaMalloc(&L.d_v_conv_st, conv_b) != cudaSuccess ||
                    cudaMalloc(&L.d_ssm_st,    ssm_b)  != cudaSuccess) {
                    free_gpu();
                    return false;
                }
                cudaMemset(L.d_q_conv_st, 0, conv_b);
                cudaMemset(L.d_k_conv_st, 0, conv_b);
                cudaMemset(L.d_v_conv_st, 0, conv_b);
                cudaMemset(L.d_ssm_st,    0, ssm_b);
                kv_tot += 3ULL * conv_b + ssm_b;
            } else {
                /* ---- DSA-MLA Layer (24 layers, NoPE + Per-Element Gate + Token Indexer) ---- */
                const uint32_t full_dim = num_heads * kMlaVDim;
                const uint32_t d_start  = head_start * kMlaVDim;

                bool ok = k31_load_linear_slice(e, ts, ap + ".q_a_proj", q_lora, 0u, q_lora, H, 0u, H, L.mla_q_a_proj, tot_bytes, true, tp_rank)
                       && load_vec_f32(ts, ap + ".q_a_layernorm.weight", &L.d_q_a_norm, nullptr, &tot_bytes)
                       && k31_load_linear_slice(e, ts, ap + ".q_b_proj", num_heads * kMlaQkHead,
                                                head_start * kMlaQkHead, H_loc * kMlaQkHead,
                                                q_lora, 0u, q_lora, L.mla_q_b_proj, tot_bytes, true, tp_rank)
                       && k31_load_linear_slice(e, ts, ap + ".kv_a_proj_with_mqa", kMlaKvLora + kMlaQkRope,
                                                0u, kMlaKvLora + kMlaQkRope, H, 0u, H, L.mla_kv_a_proj, tot_bytes, true, tp_rank)
                       && load_vec_f32(ts, ap + ".kv_a_layernorm.weight", &L.d_kv_a_norm, nullptr, &tot_bytes)
                       && k31_load_linear_slice(e, ts, ap + ".o_proj", H, 0u, H, full_dim, d_start, dim_loc, L.mla_o_proj, tot_bytes, true, tp_rank);

                if (ok && k31_has_linear(ts, ap + ".g_proj")) {
                    ok = k31_load_linear_slice(e, ts, ap + ".g_proj", full_dim, d_start, dim_loc, H, 0u, H, L.mla_g_proj, tot_bytes, true, tp_rank);
                }

                /* Absorb kv_b_proj -> W_KC / W_VC BF16 [H_loc, 128, 512] */
                if (ok) {
                    if (ts.has(ap + ".w_kc") || ts.has(ap + ".w_kc.weight")) {
                        ok = k31_load_presplit_w_kc_w_vc_bf16(ts, ap, head_start, H_loc, &L.d_w_kc_bf16, &L.d_w_vc_bf16, e->stream, tot_bytes);
                    } else {
                        K31Linear tmp_kvb;
                        uint64_t tmp_b = 0u;
                        ok = k31_load_linear_slice(e, ts, ap + ".kv_b_proj",
                                                   num_heads * (kMlaQkNope + kMlaVDim),
                                                   head_start * (kMlaQkNope + kMlaVDim),
                                                   H_loc * (kMlaQkNope + kMlaVDim),
                                                   kMlaKvLora, 0u, kMlaKvLora, tmp_kvb, tmp_b, false, tp_rank)
                          && k31_dequant_kv_b_to_kc_vc_bf16(tmp_kvb, H_loc, &L.d_w_kc_bf16, &L.d_w_vc_bf16,
                                                            e->stream, tot_bytes, hot_pool, &L.kcvc_pool_owned);
                        tmp_kvb.free_gpu();
                    }
                }

                /* DSA Token-Level Indexer (replicated across ranks) */
                const std::string ip = ap + ".indexer";
                if (ok && k31_has_linear(ts, ip + ".wq_b") && k31_has_linear(ts, ip + ".wk") &&
                    k31_has_linear(ts, ip + ".weights_proj")) {
                    L.has_indexer = true;
                    ok = k31_load_linear_slice(e, ts, ip + ".wq_b", kDsaIdxHeads * kDsaIdxDim, 0u, kDsaIdxHeads * kDsaIdxDim,
                                               q_lora, 0u, q_lora, L.idx_wq_b, tot_bytes, true, tp_rank)
                      && k31_load_linear_slice(e, ts, ip + ".wk", kDsaIdxDim, 0u, kDsaIdxDim, H, 0u, H, L.idx_wk, tot_bytes, true, tp_rank)
                      && k31_load_linear_slice(e, ts, ip + ".weights_proj", kDsaIdxHeads, 0u, kDsaIdxHeads, H, 0u, H, L.idx_weights_proj, tot_bytes, true, tp_rank)
                      && load_vec_f32(ts, ip + ".k_norm.weight", &L.d_idx_k_norm_w, nullptr, &tot_bytes);
                    if (ok && ts.has(ip + ".k_norm.bias")) {
                        ok = load_vec_f32(ts, ip + ".k_norm.bias", &L.d_idx_k_norm_b, nullptr, &tot_bytes);
                    }
                }
                if (!ok) { free_gpu(); return false; }

                /* Allocate MLA Latent KV Cache (sharded by dcp_size when dcp_size > 1!) + DSA Indexer Key Cache */
                const size_t kpe_b = static_cast<size_t>(kv_local_cap) * kMlaQkRope * sizeof(__nv_bfloat16);
                if (cudaMalloc(&L.d_k_pe_bf16, kpe_b) != cudaSuccess) { free_gpu(); return false; }
                cudaMemset(L.d_k_pe_bf16, 0, kpe_b);
                kv_tot += kpe_b;

                if (use_bf16_kv) {
                    const size_t c_b = static_cast<size_t>(kv_local_cap) * kMlaKvLora * sizeof(__nv_bfloat16);
                    if (cudaMalloc(&L.d_c_kv_bf16, c_b) != cudaSuccess) { free_gpu(); return false; }
                    cudaMemset(L.d_c_kv_bf16, 0, c_b);
                    kv_tot += c_b;
                } else {
                    const size_t c_b = static_cast<size_t>(kv_local_cap) * kMlaKvLora;
                    const size_t s_b = static_cast<size_t>(kv_local_cap) * 16ULL * sizeof(float);
                    if (cudaMalloc(&L.d_c_kv_fp8, c_b) != cudaSuccess ||
                        cudaMalloc(&L.d_c_kv_scale, s_b) != cudaSuccess) {
                        free_gpu();
                        return false;
                    }
                    cudaMemset(L.d_c_kv_fp8, 0, c_b);
                    cudaMemset(L.d_c_kv_scale, 0, s_b);
                    kv_tot += c_b + s_b;
                }

                if (L.has_indexer) {
                    if (use_bf16_kv) {
                        const size_t ik_b = static_cast<size_t>(kv_local_cap) * kDsaIdxDim * sizeof(__nv_bfloat16);
                        if (cudaMalloc(&L.d_idx_k_bf16, ik_b) != cudaSuccess) { free_gpu(); return false; }
                        cudaMemset(L.d_idx_k_bf16, 0, ik_b);
                        kv_tot += ik_b;
                    } else {
                        const size_t ik_b = static_cast<size_t>(kv_local_cap) * kDsaIdxDim;
                        const size_t is_b = static_cast<size_t>(kv_local_cap) * sizeof(float);
                        if (cudaMalloc(&L.d_idx_k_fp8, ik_b) != cudaSuccess ||
                            cudaMalloc(&L.d_idx_k_fp8_sc, is_b) != cudaSuccess) {
                            free_gpu();
                            return false;
                        }
                        cudaMemset(L.d_idx_k_fp8, 0, ik_b);
                        cudaMemset(L.d_idx_k_fp8_sc, 0, is_b);
                        kv_tot += ik_b + is_b;
                    }
                }
            }

            /* ---- MLP / LatentMoE Block ---- */
            const std::string mp = k31_has_linear(ts, lp + ".block_sparse_moe.gate")
                                 ? (lp + ".block_sparse_moe")
                                 : (lp + ".mlp");
            L.is_moe = (li >= first_k_dense) && k31_has_linear(ts, mp + ".gate");

            if (!L.is_moe) {
                /* L0 Dense MLP (SiTU, I=33792) */
                if (!k31_load_linear_slice(e, ts, mp + ".gate_proj", dense_inter, dense_inter_start, dense_inter_loc, H, 0u, H, L.dense_gate, tot_bytes, false, tp_rank, hot_pool) ||
                    !k31_load_linear_slice(e, ts, mp + ".up_proj",   dense_inter, dense_inter_start, dense_inter_loc, H, 0u, H, L.dense_up,   tot_bytes, false, tp_rank, hot_pool) ||
                    !k31_load_linear_slice(e, ts, mp + ".down_proj", H, 0u, H, dense_inter, dense_inter_start, dense_inter_loc, L.dense_down, tot_bytes, false, tp_rank, hot_pool)) {
                    free_gpu();
                    return false;
                }
                L.dense_exl3_same_su =
                    (L.dense_gate.kind == K31Linear::KIND_BE && L.dense_up.kind == K31Linear::KIND_BE &&
                     L.dense_gate.be.kind == MAT_EXL3 && L.dense_up.be.kind == MAT_EXL3) &&
                    k31_exl3_su_equal(ts, mp + ".gate_proj", mp + ".up_proj", 0u, H);
            } else {
                /* L1..92 LatentMoE */
                if (!k31_load_linear_slice(e, ts, mp + ".gate", moe_num_experts, 0u, moe_num_experts, H, 0u, H, L.moe_router, tot_bytes, true, tp_rank)) {
                    free_gpu();
                    return false;
                }
                if (ts.has(mp + ".gate.e_score_correction_bias")) {
                    load_vec_f32(ts, mp + ".gate.e_score_correction_bias", &L.d_expert_bias, nullptr, &tot_bytes);
                }

                /* Latent down / norm / col-sharded up projections */
                const bool has_latent = k31_has_linear(ts, mp + ".routed_expert_down_proj") &&
                                        k31_has_linear(ts, mp + ".routed_expert_up_proj");
                const uint32_t exp_k_in = has_latent ? moe_latent_dim : H;
                if (has_latent) {
                    if (!k31_load_linear_slice(e, ts, mp + ".routed_expert_down_proj", moe_latent_dim, 0u, moe_latent_dim, H, 0u, H, L.moe_lat_down, tot_bytes, false, tp_rank) ||
                        !k31_load_linear_slice(e, ts, mp + ".routed_expert_up_proj",   H, 0u, H, moe_latent_dim, moe_up_c0, moe_up_cloc, L.moe_lat_up, tot_bytes, false, tp_rank)) {
                        free_gpu();
                        return false;
                    }
                    if (ts.has(mp + ".routed_expert_norm.weight")) {
                        load_vec_f32(ts, mp + ".routed_expert_norm.weight", &L.d_routed_norm, nullptr, &tot_bytes);
                    }
                }

                /* Routed Experts: 1) Ragged JANGT (Strata NVMe or Full-VRAM) -> 1b) Wave 20C Native 3D EXL3 -> 2) 3D Stacked/Per-Expert -> 3) 3D BF16 */
                const std::string ep = k31_resolve_moe_experts_prefix(ts, mp, ep_start);
                const uint32_t e_cnt = ep_end - ep_start;
                if (use_ragged_strata) {
                    const uint32_t sli = static_cast<uint32_t>(strata_pending_descs.size());
                    std::vector<BeStrataExpertDesc> layer_descs;
                    if (L.ragged_moe.load_strata_meta(
                            ts, ep, ep_start, ep_end, exp_k_in, moe_inter, sli,
                            strata_shard_map, strata_shard_paths, layer_descs,
                            strata_tot_exp_bytes, strata_max_exp_bytes, tot_bytes)) {
                        strata_pending_descs.push_back(std::move(layer_descs));
                        L.moe_kind = MOE_RAGGED;
                        ++cnt_ragged;
                        ++cnt_ragged_strata;
                    } else {
                        free_gpu();
                        return false;
                    }
                } else if (L.ragged_moe.load(ts, ep, ep_start, ep_end, exp_k_in, moe_inter, tot_bytes, hot_pool)) {
                    L.moe_kind = MOE_RAGGED;
                    ++cnt_ragged;
                } else {
                    bool loaded_3d = false;
                    /* 1b. Wave 20C Native 3D EXL3 (1.5/2.5/3.0/4.0+ bpw, w1/w3/w2 or gate_proj/up_proj/down_proj, 0 CPU dequant!) */
                    {
                        const std::string g_ex = (ts.has(ep + ".w1.trellis") || ts.has(ep + "." + std::to_string(ep_start) + ".w1.trellis"))
                            ? "w1" : "gate_proj";
                        const std::string u_ex = (g_ex == "w1") ? "w3" : "up_proj";
                        const std::string d_ex = (g_ex == "w1") ? "w2" : "down_proj";
                        if (k31_load_moe3d_exl3(ts, ep, g_ex, ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_gate, tot_bytes, hot_pool, &L.moe_pool_owned_g) &&
                            k31_load_moe3d_exl3(ts, ep, u_ex, ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_up,   tot_bytes, hot_pool, &L.moe_pool_owned_u) &&
                            k31_load_moe3d_exl3(ts, ep, d_ex, ep_start, e_cnt, exp_k_in,  0u, exp_k_in,  moe_inter, 0u, moe_inter, L.moe_down, tot_bytes, hot_pool, &L.moe_pool_owned_d)) {
                            loaded_3d = true;
                            exl3_b2 = L.moe_gate.eff_exl3_bits2();
                            ++cnt_exl3;
                        }
                    }
                    /* 2a. Stacked 3D fused gate_up_proj + down_proj (JANGT H128 / JANGH2 / Affine) */
                    if (!loaded_3d &&
                        load_moe3d_fused_gu(ts, ep + ".gate_up_proj", ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in,
                                            L.moe_gate, L.moe_up, L.shared_gu_3d, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, ep + ".down_proj", ep_start, e_cnt, exp_k_in, 0u, exp_k_in, moe_inter, 0u, moe_inter,
                                                L.moe_down, tot_bytes)) {
                        loaded_3d = true;
                        ++cnt_3d;
                    }
                    /* 2b. Stacked 3D separate gate/up/down or w1/w3/w2 */
                    if (!loaded_3d &&
                        ((load_moe3d_stacked_proj(ts, ep + ".gate_proj", ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_gate, tot_bytes) &&
                          load_moe3d_stacked_proj(ts, ep + ".up_proj",   ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_up,   tot_bytes) &&
                          load_moe3d_stacked_proj(ts, ep + ".down_proj", ep_start, e_cnt, exp_k_in,  0u, exp_k_in,  moe_inter, 0u, moe_inter, L.moe_down, tot_bytes)) ||
                         (load_moe3d_stacked_proj(ts, ep + ".w1", ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_gate, tot_bytes) &&
                          load_moe3d_stacked_proj(ts, ep + ".w3", ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_up,   tot_bytes) &&
                          load_moe3d_stacked_proj(ts, ep + ".w2", ep_start, e_cnt, exp_k_in,  0u, exp_k_in,  moe_inter, 0u, moe_inter, L.moe_down, tot_bytes)))) {
                        loaded_3d = true;
                        ++cnt_3d;
                    }
                    /* 2c. Per-expert MXFP8 (w1/w3/w2 or gate_proj/up_proj/down_proj) */
                    if (!loaded_3d) {
                        const std::string g_nm = ts.has(ep + "." + std::to_string(ep_start) + ".w1.weight") ? "w1" : "gate_proj";
                        const std::string u_nm = (g_nm == "w1") ? "w3" : "up_proj";
                        const std::string d_nm = (g_nm == "w1") ? "w2" : "down_proj";
                        if (k31_load_moe3d_mxfp8_experts(ts, ep, g_nm, ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_gate, tot_bytes, hot_pool, &L.moe_pool_owned_g) &&
                            k31_load_moe3d_mxfp8_experts(ts, ep, u_nm, ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_up,   tot_bytes, hot_pool, &L.moe_pool_owned_u) &&
                            k31_load_moe3d_mxfp8_experts(ts, ep, d_nm, ep_start, e_cnt, exp_k_in,  0u, exp_k_in,  moe_inter, 0u, moe_inter, L.moe_down, tot_bytes, hot_pool, &L.moe_pool_owned_d)) {
                            loaded_3d = true;
                            ++cnt_mxfp8;
                        } else if (load_moe3d_nvfp4_experts(ts, ep, g_nm, ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_gate, tot_bytes) &&
                                   load_moe3d_nvfp4_experts(ts, ep, u_nm, ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_up,   tot_bytes) &&
                                   load_moe3d_nvfp4_experts(ts, ep, d_nm, ep_start, e_cnt, exp_k_in,  0u, exp_k_in,  moe_inter, 0u, moe_inter, L.moe_down, tot_bytes)) {
                            loaded_3d = true;
                            ++cnt_nvfp4;
                        }
                    }
                    if (loaded_3d) {
                        L.moe_kind = MOE_3D;
                    } else {
                        /* 3. Unquantized 3D / Per-Expert BF16 MoE */
                        const std::string g_nm = ts.has(ep + "." + std::to_string(ep_start) + ".w1.weight") ? "w1" : "gate_proj";
                        const std::string u_nm = (g_nm == "w1") ? "w3" : "up_proj";
                        const std::string d_nm = (g_nm == "w1") ? "w2" : "down_proj";
                        if (k31_load_bf16_moe3d_proj(ts, ep + "." + g_nm, ep, g_nm, ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_gate_bf16, tot_bytes, hot_pool, &L.moe_pool_owned_g) &&
                            k31_load_bf16_moe3d_proj(ts, ep + "." + u_nm, ep, u_nm, ep_start, e_cnt, moe_inter, 0u, moe_inter, exp_k_in, 0u, exp_k_in, L.moe_up_bf16,   tot_bytes, hot_pool, &L.moe_pool_owned_u) &&
                            k31_load_bf16_moe3d_proj(ts, ep + "." + d_nm, ep, d_nm, ep_start, e_cnt, exp_k_in,  0u, exp_k_in,  moe_inter, 0u, moe_inter, L.moe_down_bf16, tot_bytes, hot_pool, &L.moe_pool_owned_d)) {
                            L.moe_kind = MOE_BF16;
                            ++cnt_bf16;
                        } else {
                            free_gpu();
                            return false;
                        }
                    }
                }

                /* Shared Experts (Q6 or BeMatrix, TP-sharded along shared_inter=6144) */
                const std::string sp = mp + ".shared_experts";
                if (moe_sh_loc > 0u && k31_has_linear(ts, sp + ".gate_proj") &&
                    k31_has_linear(ts, sp + ".up_proj") && k31_has_linear(ts, sp + ".down_proj")) {
                    L.has_shared = true;
                    if (!k31_load_linear_slice(e, ts, sp + ".gate_proj", moe_shared_inter, moe_sh_start, moe_sh_loc, H, 0u, H, L.shared_gate, tot_bytes, false, tp_rank, hot_pool) ||
                        !k31_load_linear_slice(e, ts, sp + ".up_proj",   moe_shared_inter, moe_sh_start, moe_sh_loc, H, 0u, H, L.shared_up,   tot_bytes, false, tp_rank, hot_pool) ||
                        !k31_load_linear_slice(e, ts, sp + ".down_proj", H, 0u, H, moe_shared_inter, moe_sh_start, moe_sh_loc, L.shared_down, tot_bytes, false, tp_rank, hot_pool)) {
                        free_gpu();
                        return false;
                    }
                    L.shared_exl3_same_su =
                        (L.shared_gate.kind == K31Linear::KIND_BE && L.shared_up.kind == K31Linear::KIND_BE &&
                         L.shared_gate.be.kind == MAT_EXL3 && L.shared_up.be.kind == MAT_EXL3) &&
                        k31_exl3_su_equal(ts, sp + ".gate_proj", sp + ".up_proj", 0u, H);
                }
            }
#if defined(__linux__)
            if (((li + 1u) & 7u) == 0u) (void)malloc_trim(0);
#endif
        }

        /* Summarize quantization format */
        if (cnt_ragged_strata > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "CYBER-JANGT (Strata NVMe L12V2 + Q8 + Q6)");
        } else if (cnt_ragged > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "CYBER-JANGT (Ragged L12V2 + Q8 + Q6)");
        } else if (cnt_exl3 > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "EXL3-3D (%.1fbpw %uL)", 0.5 * exl3_b2, cnt_exl3);
        } else if (cnt_mxfp8 > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "MXFP8 (E4M3 UE8M0 g32)");
        } else if (cnt_nvfp4 > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "NVFP4 (E2M1 g16)");
        } else if (cnt_3d > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "JANG 3D MoE");
        } else if (cnt_bf16 > 0u) {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "BF16");
        } else {
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "Native");
        }

        loaded = true;

        /* 6. Optional Bundled Native DFlash2 MLA Drafter (never fails backbone load!) + advisory SparkCertifiedLmHead */
        const char* nodf2_env = std::getenv("BE_NO_DFLASH2");
        if (!(nodf2_env && nodf2_env[0] == '1')) {
            try {
                (void)load_dflash2(e, mpath, is_gguf, tot_bytes, kv_tot);
            } catch (const TensorLoadError&) {
                free_df2_gpu();
            }
        }
        ensure_kimi31_cert_head(e);

        /* 7. Initialize SparkStrataGpuPool AFTER all resident backbone/drafter weights are allocated
         *    so UMA headroom is measured cleanly (0 B RAM tier, O_DIRECT + io_uring READ_FIXED, 7 ms APST)! */
        if (cnt_ragged_strata > 0u && !strata_pending_descs.empty()) {
            using namespace bloodengine::spark::strata_gpu;
            const uint32_t s_layers = static_cast<uint32_t>(strata_pending_descs.size());
            const uint32_t s_eloc   = ep_end - ep_start;
            /* +2 pages slack guarantees unaligned safetensors offsets fit in IORING_OP_READ_FIXED staging! */
            const uint32_t eff_max_exp = strata_max_exp_bytes + 2u * BE_STRATA_PAGE_ALIGN;

            uint64_t vram_budget = 0ULL;
            if (const char* vb_env = std::getenv("BE_EXPERT_VRAM_MB"); vb_env && vb_env[0]) {
                const long mb = std::strtol(vb_env, nullptr, 10);
                vram_budget = (mb > 0) ? (static_cast<uint64_t>(mb) << 20u) : 0ULL;
            } else {
                size_t free_b = 0u, total_b = 0u;
                (void)cudaMemGetInfo(&free_b, &total_b);
                const uint64_t avail_kb = read_memavailable_kb();
                uint64_t avail_b = (free_b > 0u) ? static_cast<uint64_t>(free_b) : (avail_kb * 1024ULL);
                if (avail_kb > 0ULL && avail_kb * 1024ULL < avail_b) avail_b = avail_kb * 1024ULL;
                const uint64_t headroom = std::min<uint64_t>(10ULL << 30, avail_b / 3ULL);
                vram_budget = (avail_b > headroom) ? (avail_b - headroom) : 0ULL;
                if (vram_budget > strata_tot_exp_bytes) vram_budget = strata_tot_exp_bytes;
            }
            bool lookahead_on = true;
            if (const char* la_env = std::getenv("BE_EXPERT_LOOKAHEAD"); la_env && la_env[0]) {
                lookahead_on = (std::strcmp(la_env, "0") != 0 && std::strcmp(la_env, "off") != 0);
            }

            SparkStrataGpuConfig scfg{};
            scfg.num_layers            = s_layers;
            scfg.experts_per_layer     = s_eloc;
            scfg.top_k                 = std::max<uint32_t>(moe_top_k, 1u);
            scfg.max_batch_tokens      = std::max<uint32_t>(e->max_m, 16u);
            scfg.max_expert_bytes      = eff_max_exp;
            scfg.total_expert_bytes    = strata_tot_exp_bytes;
            scfg.vram_budget_bytes     = vram_budget;
            scfg.is_uma                = true;
            scfg.allow_ram_on_uma      = false;
            scfg.global_shared_pool    = true;
            scfg.enable_async_prefetch = lookahead_on;
            scfg.enable_pdl            = true;

            auto pool = std::make_unique<SparkStrataGpuPool>();
            if (pool->init(scfg) != 0) {
                free_gpu();
                return false;
            }
            bool reg_ok = true;
            for (const auto& spath : strata_shard_paths) {
                if (pool->register_shard_file(spath.c_str()) < 0) { reg_ok = false; break; }
            }
            for (uint32_t sli = 0u; reg_ok && sli < s_layers; ++sli) {
                for (const auto& d : strata_pending_descs[sli]) {
                    if (!pool->register_expert(d)) { reg_ok = false; break; }
                }
            }
            if (!reg_ok || !ensure_strata_staging(static_cast<size_t>(std::max<uint32_t>(e->max_m, 16u)) * moe_top_k, s_eloc)) {
                pool->close();
                free_gpu();
                return false;
            }
            strata_pool              = std::move(pool);
            strata_active            = true;
            strata_num_layers        = s_layers;
            strata_e_loc             = s_eloc;
            const auto st_init       = strata_pool->telemetry();
            strata_num_vram_slots    = st_init.num_vram_slots;
            strata_prefill_hist.assign(static_cast<size_t>(s_layers) * s_eloc, 0u);
            strata_prefill_dirty     = false;
            strata_prefill_warmed_tot = 0ULL;
            if (tp_rank == 0u) {
                fprintf(stderr,
                        "[spark_kimi31] Strata NVMe active: %u MoE layers x %u experts (%.2f GB on NVMe), "
                        "GPU pool=%.2f GB (%u slots @ %.2f MB), staging=%.1f MB, ram_tier=%llu B, "
                        "direct_io=%d, uring=%d, keepalive=%ums\n",
                        s_layers, s_eloc, static_cast<double>(strata_tot_exp_bytes) / 1e9,
                        static_cast<double>(st_init.vram_pool_bytes) / 1e9, st_init.num_vram_slots,
                        static_cast<double>(st_init.slot_stride_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(st_init.staging_ring_bytes) / (1024.0 * 1024.0),
                        static_cast<unsigned long long>(st_init.ram_tier_bytes),
                        st_init.direct_io_enabled ? 1 : 0, st_init.uring_enabled ? 1 : 0, st_init.keepalive_interval_ms);
            }
        }
        return true;
    }

    /* ========================================================================
     * Ragged JANGT MoE Forward:
     *   - M <= 16: Law-7 0-ULP Tiled-SMEM G<=4 Expert-Deduplicated Ragged GEMV
     *              (4 KiB SMEM, PDL-overlapped, CUDA-Graph capturable)
     *   - M >= 17: Hybrid Grouped Prefill — Zero-DRAM-Dequant Tiled-SMEM G<=4
     *              for sparse experts (1 <= cnt < tc_min_rows, default 24) +
     *              Single-Dequant cuBLASLt BF16 Tensor-Core GEMM for hot
     *              experts (cnt >= tc_min_rows) -> eliminates 14.2x BF16 DRAM
     *              dequant bounce on PF2048!
     * ======================================================================== */

    void run_shared_experts_to_o(be_engine* e, const Layer& L, const float* d_in, uint32_t M, bool use_pdl) {
        using namespace bloodengine::spark::kimi31;
        using namespace bloodengine::spark::kimi31_rt;
        k31_invalidate_fp8_x(e);
        if (M <= 16u && L.shared_exl3_same_su && situ_beta == 1.0f && situ_linear_beta <= 0.0f &&
            L.shared_gate.kind == K31Linear::KIND_BE && L.shared_up.kind == K31Linear::KIND_BE &&
            L.shared_gate.be.kind == MAT_EXL3 && L.shared_up.be.kind == MAT_EXL3 &&
            L.shared_gate.be.bits == L.shared_up.be.bits &&
            L.shared_gate.be.exl3_variant == L.shared_up.be.exl3_variant &&
            L.shared_gate.be.exl3_n_pad == L.shared_up.be.exl3_n_pad &&
            e->d_xhad != nullptr) {
            bloodengine::spark::exl3::launch_exl3_fwht128_scale(
                d_in, L.shared_gate.be.d_exl3_su, e->d_xhad, M, L.shared_gate.be.K,
                1.0f, true, e->stream, frontier_pdl_enabled(), L.shared_gate.be.K, L.shared_gate.be.K);
            bloodengine::spark::exl3::launch_exl3_fused_gu_swiglu(
                reinterpret_cast<const uint16_t*>(L.shared_gate.be.d_w), L.shared_gate.be.d_exl3_sv,
                reinterpret_cast<const uint16_t*>(L.shared_up.be.d_w),   L.shared_up.be.d_exl3_sv,
                e->d_xhad, e->d_act, M, L.shared_gate.be.exl3_n_pad, L.shared_gate.be.K,
                L.shared_gate.be.bits, L.shared_gate.be.exl3_variant,
                0u, 0.0f, e->stream, frontier_pdl_enabled(), L.shared_gate.be.N);
            e->cur_launches += 2u;
        } else if (M == 1u &&
                   L.shared_gate.kind == K31Linear::KIND_Q6 && L.shared_up.kind == K31Linear::KIND_Q6 &&
                   L.shared_gate.N == moe_sh_loc && L.shared_up.N == moe_sh_loc &&
                   L.shared_gate.K == L.shared_up.K && (L.shared_gate.K & 63u) == 0u &&
                   !L.shared_gate.d_bias && !L.shared_up.d_bias &&
                   ((reinterpret_cast<uintptr_t>(L.shared_gate.d_q6_p) & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(L.shared_up.d_q6_p)   & 15ULL) == 0ULL) &&
                   ((reinterpret_cast<uintptr_t>(d_in)                 & 15ULL) == 0ULL)) {
            k31_pdl_launch(e->stream, dim3((moe_sh_loc + 3u) / 4u), dim3(128u), use_pdl,
                           k_k31_q6_gemv_gu_situ_m1,
                           L.shared_gate.d_q6_p, L.shared_gate.d_q6_s, L.shared_gate.d_q6_b,
                           L.shared_up.d_q6_p,   L.shared_up.d_q6_s,   L.shared_up.d_q6_b,
                           d_in, e->d_act, moe_sh_loc, L.shared_gate.K, situ_beta, situ_linear_beta);
            e->cur_launches++;
        } else {
            k31_rt_linear(e, L.shared_gate, d_in, e->d_gate, M, true);
            k31_rt_linear(e, L.shared_up,   d_in, e->d_up,   M, true);
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3((moe_sh_loc + 255u) / 256u, M), dim3(256u), 0u, use_pdl,
                k_k31_situ_glu,
                static_cast<const float*>(e->d_gate), static_cast<const float*>(e->d_up),
                e->d_act, M, moe_sh_loc, situ_beta, situ_linear_beta);
            e->cur_launches++;
        }
        k31_invalidate_fp8_x(e);
        k31_rt_linear(e, L.shared_down, e->d_act, e->d_o, M, true);
    }

    void run_ragged_jangt_moe(
        be_engine* e, const Layer& L,
        const float* d_router_in, const float* d_lat_x, float* d_lat_y,
        uint32_t M, bool graph_mode,
        uint32_t li, uint32_t cur_nvb, bool has_lat, bool overlap_lat_shared)
    {
        using namespace bloodengine::spark::kimi31;
        using namespace bloodengine::spark::kimi31_rt;

        const auto& rm = L.ragged_moe;
        if (!graph_mode) {
            const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
            spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u);
        }
        const bool use_strata_rm = rm.strata_offloaded && strata_active && strata_pool;

        /* Warm hottest prefill experts into Strata GPU pool right before Decode / Verify Step 0! */
        if (use_strata_rm && M <= 16u && strata_prefill_dirty && rm.strata_layer_idx == 0u) {
            const auto wres = strata_pool->warm_from_prefill(
                strata_prefill_hist.data(), strata_prefill_hist.size(), e->stream);
            strata_prefill_warmed_tot += wres.warmed_slots;
            strata_prefill_dirty = false;
        }

        k31_run_linear(e, L.moe_router, d_router_in, e->d_moe_grp_logits, M, true);

#ifdef BE_HAS_CUBLASLT
        const uint32_t max_gate_cols = std::max(e->inter_loc, e->info.hidden_size);
        const uint32_t max_rows_13   = (rm.K_lat > 0u) ? (static_cast<uint32_t>(e->bf16_w_cap / rm.K_lat) & ~15u) : 0u;
        const uint32_t max_rows_2    = (rm.I_ff  > 0u) ? (static_cast<uint32_t>(e->bf16_w_cap / rm.I_ff)  & ~15u) : 0u;
        const uint32_t n_tile_13     = std::min<uint32_t>(rm.I_ff,  max_rows_13);
        const uint32_t n_tile_2      = std::min<uint32_t>(rm.K_lat, max_rows_2);
        const uint32_t max_tc_rows   = (std::max(rm.K_lat, rm.I_ff) > 0u)
            ? std::min<uint32_t>(e->alloc_m_rows,
                                 static_cast<uint32_t>(e->bf16_x_cap / std::max(rm.K_lat, rm.I_ff)) & ~15u)
            : 0u;
        const bool can_grouped_tc =
            !graph_mode && (M > 16u) && (M <= e->alloc_m_rows) &&
            (e->lt_handle != nullptr) && (e->d_bf16_x != nullptr) && (e->d_bf16_w != nullptr) &&
            (e->d_moe_ids != nullptr) && (e->d_moe_w != nullptr) &&
            ((rm.K_lat & 127u) == 0u) && ((rm.I_ff & 127u) == 0u) &&
            (rm.I_ff <= max_gate_cols) && (rm.K_lat <= e->info.hidden_size) &&
            (n_tile_13 >= 16u) && (n_tile_2 >= 16u) && (max_tc_rows >= 16u) &&
            (rm.E_loc == rm.h_w1_ptrs.size());

        const size_t total_slots = static_cast<size_t>(M) * moe_top_k;
        if (can_grouped_tc &&
            ensure_latent_moe_scratch((M + 15u) & ~15u, 256u) &&
            ensure_rj_grouped_scratch(total_slots))
        {
            /* 1. Route all M tokens in one launch & zero output latent accumulator */
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(M), dim3(256u), 0u, frontier_pdl_enabled(),
                k_k31_moe_router_sigmoid_bias,
                static_cast<const float*>(e->d_moe_grp_logits),
                static_cast<const float*>(L.d_expert_bias),
                e->d_moe_ids, e->d_moe_w,
                M, moe_num_experts, moe_top_k, moe_route_scale, 1u);
            e->cur_launches++;
            cudaMemsetAsync(d_lat_y, 0, static_cast<size_t>(M) * rm.K_lat * sizeof(float), e->stream);

            std::vector<int32_t> h_ids(total_slots);
            std::vector<float>   h_wts(total_slots);
            cudaMemcpyAsync(h_ids.data(), e->d_moe_ids, total_slots * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            cudaMemcpyAsync(h_wts.data(), e->d_moe_w,   total_slots * sizeof(float),   cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);

            /* 2. CSR-bucket active local experts [ep_start .. ep_end) on host */
            std::vector<uint32_t> exp_cnt(rm.E_loc, 0u);
            for (size_t s = 0u; s < total_slots; ++s) {
                const int32_t gid = h_ids[s];
                if (gid >= static_cast<int32_t>(rm.ep_start) && gid < static_cast<int32_t>(rm.ep_end)) {
                    ++exp_cnt[static_cast<uint32_t>(gid) - rm.ep_start];
                }
            }
            if (use_strata_rm && strata_prefill_hist.size() == static_cast<size_t>(strata_num_layers) * strata_e_loc) {
                uint32_t* lhist = strata_prefill_hist.data() + static_cast<size_t>(rm.strata_layer_idx) * strata_e_loc;
                for (uint32_t le = 0u; le < rm.E_loc; ++le) lhist[le] += exp_cnt[le];
                strata_prefill_dirty = true;
            }
            std::vector<uint32_t> exp_offs(rm.E_loc + 1u, 0u);
            for (uint32_t le = 0u; le < rm.E_loc; ++le) exp_offs[le + 1u] = exp_offs[le] + exp_cnt[le];
            const uint32_t tot_local = exp_offs[rm.E_loc];
            if (tot_local == 0u) return;

            std::vector<uint32_t> cursor = exp_offs;
            std::vector<int32_t>  exp_toks(tot_local);
            std::vector<float>    exp_wts(tot_local);
            for (uint32_t m = 0u; m < M; ++m) {
                const size_t base = static_cast<size_t>(m) * moe_top_k;
                for (uint32_t k = 0u; k < moe_top_k; ++k) {
                    const int32_t gid = h_ids[base + k];
                    if (gid >= static_cast<int32_t>(rm.ep_start) && gid < static_cast<int32_t>(rm.ep_end)) {
                        const uint32_t le  = static_cast<uint32_t>(gid) - rm.ep_start;
                        const uint32_t pos = cursor[le]++;
                        exp_toks[pos] = static_cast<int32_t>(m);
                        exp_wts[pos]  = h_wts[base + k];
                    }
                }
            }

            /* One bulk H2D upload of all grouped token indices & routing weights */
            cudaMemcpyAsync(d_rj_exp_toks, exp_toks.data(), static_cast<size_t>(tot_local) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream);
            cudaMemcpyAsync(d_rj_exp_wts,  exp_wts.data(),  static_cast<size_t>(tot_local) * sizeof(float),
                            cudaMemcpyHostToDevice, e->stream);

            std::vector<uint32_t> active_les;
            active_les.reserve(rm.E_loc);
            for (uint32_t le = 0u; le < rm.E_loc; ++le) {
                if (exp_cnt[le] > 0u) active_les.push_back(le);
            }
            const uint32_t wave_cap = use_strata_rm
                ? std::max<uint32_t>(strata_num_vram_slots, moe_top_k)
                : static_cast<uint32_t>(active_les.size());

            const uint32_t tc_min_rows = k31_tc_min_rows();
            const uint32_t dq_bx_13 = ((rm.K_lat >> 3u) + 255u) / 256u;
            const uint32_t dq_bx_2  = ((rm.I_ff  >> 3u) + 255u) / 256u;
            const uint32_t sc_bx    = (rm.K_lat + 255u) / 256u;
            const bool use_pdl  = frontier_pdl_enabled();
            const bool use_grp4 = k31_grp4_enabled() &&
                                  (d_rj_grp_le != nullptr) && (d_rj_grp_cnt != nullptr) &&
                                  (d_rj_grp_slots != nullptr) && (d_rj_num_groups != nullptr);

            std::vector<uint64_t> wave_w1_ptr(rm.E_loc, 0ULL);
            std::vector<uint64_t> wave_w3_ptr(rm.E_loc, 0ULL);
            std::vector<uint64_t> wave_w2_ptr(rm.E_loc, 0ULL);
            if (!use_strata_rm) {
                wave_w1_ptr = rm.h_w1_ptrs;
                wave_w3_ptr = rm.h_w3_ptrs;
                wave_w2_ptr = rm.h_w2_ptrs;
            }

            std::vector<int32_t> sm_gids, sm_toks;
            std::vector<float>   sm_wts;
            std::vector<int32_t>  tok_to_u(M, -1);
            std::vector<int32_t>  h_comb_toks, h_comb_offs, h_comb_slots, h_u_cnt, h_grp_le;
            std::vector<float>    h_comb_wts;
            std::vector<uint32_t> h_grp_cnt, h_grp_slots;
            constexpr uint32_t kSmChunk = 256u;

            for (size_t w0 = 0u; w0 < active_les.size(); w0 += wave_cap) {
                const uint32_t w_cnt = static_cast<uint32_t>(std::min<size_t>(wave_cap, active_les.size() - w0));
                const bool is_last_wave = (w0 + w_cnt >= active_les.size());

                if (use_strata_rm) {
                    if (!ensure_strata_staging(total_slots, w_cnt)) return;
                    uint32_t l1_pred[32]{}, l2_pred[32]{};
                    uint32_t l1_cnt = 0u, l2_cnt = 0u;
                    if (is_last_wave) {
                        const uint32_t max_pred = std::min<uint32_t>(moe_top_k, 16u);
                        strata_fill_resident_pad(rm.strata_layer_idx + 1u, l1_pred, l1_cnt, max_pred);
                        strata_fill_resident_pad(rm.strata_layer_idx + 2u, l2_pred, l2_cnt, max_pred);
                    }
                    const auto sres = strata_pool->resolve_layer_batch(
                        rm.strata_layer_idx, active_les.data() + w0, w_cnt, 1u, e->stream,
                        (is_last_wave && l1_cnt) ? l1_pred : nullptr, is_last_wave ? l1_cnt : 0u,
                        (is_last_wave && l2_cnt) ? l2_pred : nullptr, is_last_wave ? l2_cnt : 0u);
                    if (sres.status != 0 || !sres.d_active_ptrs) return;
                    cudaMemcpyAsync(d_strata_active_le, active_les.data() + w0,
                                    static_cast<size_t>(w_cnt) * sizeof(uint32_t), cudaMemcpyHostToDevice, e->stream);
                    k31_pdl_launch(e->stream, dim3((w_cnt + 255u) / 256u), dim3(256u), use_pdl,
                                   k_k31_scatter_strata_ptrs,
                                   d_strata_active_le, sres.d_active_ptrs,
                                   rm.d_strata_off_w1, rm.d_strata_off_w3, rm.d_strata_off_w2,
                                   rm.d_w1_ptrs, rm.d_w3_ptrs, rm.d_w2_ptrs, w_cnt, rm.E_loc);
                    e->cur_launches++;
                    bool any_hot = false;
                    for (uint32_t wi = 0u; wi < w_cnt; ++wi) {
                        if (exp_cnt[active_les[w0 + wi]] >= tc_min_rows) { any_hot = true; break; }
                    }
                    if (any_hot) {
                        cudaMemcpyAsync(h_strata_ptrs_pin, sres.d_active_ptrs,
                                        static_cast<size_t>(w_cnt) * sizeof(uint64_t), cudaMemcpyDeviceToHost, e->stream);
                        cudaStreamSynchronize(e->stream);
                        for (uint32_t wi = 0u; wi < w_cnt; ++wi) {
                            const uint32_t le = active_les[w0 + wi];
                            const uint64_t bp = h_strata_ptrs_pin[wi];
                            wave_w1_ptr[le] = bp + rm.h_strata_off_w1[le];
                            wave_w3_ptr[le] = bp + rm.h_strata_off_w3[le];
                            wave_w2_ptr[le] = bp + rm.h_strata_off_w2[le];
                        }
                    }
                }

                sm_gids.clear(); sm_toks.clear(); sm_wts.clear();
                for (uint32_t wi = 0u; wi < w_cnt; ++wi) {
                    const uint32_t le  = active_les[w0 + wi];
                    const uint32_t beg = exp_offs[le];
                    const uint32_t cnt = exp_offs[le + 1u] - beg;
                    if (cnt == 0u) continue;
                    if (cnt < tc_min_rows) {
                        const int32_t gid = static_cast<int32_t>(rm.ep_start + le);
                        for (uint32_t i = 0u; i < cnt; ++i) {
                            sm_gids.push_back(gid);
                            sm_toks.push_back(exp_toks[beg + i]);
                            sm_wts.push_back(exp_wts[beg + i]);
                        }
                        continue;
                    }

                    const uint32_t w1_W = static_cast<uint32_t>(rm.h_w1_W[le]);
                    const uint32_t w2_W = static_cast<uint32_t>(rm.h_w2_W[le]);
                    const uint32_t p0   = static_cast<uint32_t>(rm.h_p0[le]);
                    const uint32_t p1   = static_cast<uint32_t>(rm.h_p1[le]);
                    const uint32_t* w1_base = reinterpret_cast<const uint32_t*>(wave_w1_ptr[le]);
                    const uint32_t* w3_base = reinterpret_cast<const uint32_t*>(wave_w3_ptr[le]);
                    const uint32_t* w2_base = reinterpret_cast<const uint32_t*>(wave_w2_ptr[le]);
                    const __half*   w1_sc   = rm.d_w1_scale   + static_cast<size_t>(le) * rm.I_ff;
                    const __half*   w3_sc   = rm.d_w3_scale   + static_cast<size_t>(le) * rm.I_ff;
                    const __half*   w2_sc   = rm.d_w2_scale   + static_cast<size_t>(le) * rm.K_lat;
                    const __half*   w13_isu = rm.d_w13_inv_su + static_cast<size_t>(le) * rm.K_lat;
                    const __half*   w2_isu  = rm.d_w2_inv_su  + static_cast<size_t>(le) * rm.I_ff;

                    for (uint32_t c0 = 0u; c0 < cnt; c0 += max_tc_rows) {
                        const uint32_t rc      = std::min(max_tc_rows, cnt - c0);
                        const uint32_t M_pad_e = (rc + 15u) & ~15u;
                        const int32_t* d_etok  = d_rj_exp_toks + beg + c0;
                        const float*   d_ewt   = d_rj_exp_wts  + beg + c0;

                        e->bf16_x_last_ptr = nullptr;
                        k_k31rt_gather_invsu_fwht128_bf16_pad<<<M_pad_e, 256, 0, e->stream>>>(
                            d_lat_x, d_etok, w13_isu, e->d_bf16_x, rc, M_pad_e, rm.K_lat);
                        e->cur_launches++;

                        bool tc_ok = true;
                        for (uint32_t n0 = 0u; tc_ok && n0 < rm.I_ff; n0 += n_tile_13) {
                            const uint32_t nc = std::min(n_tile_13, rm.I_ff - n0);
                            k_k31_ragged_jangt_dequant_bf16<<<dim3(dq_bx_13, nc), 256, 0, e->stream>>>(
                                w1_base + static_cast<size_t>(n0) * w1_W, w1_sc + n0,
                                e->d_bf16_w, nc, rm.K_lat, w1_W, p0, p1);
                            e->cur_launches++;
                            tc_ok = k31_run_cublaslt_bf16_tile(
                                e, e->d_bf16_w, e->d_bf16_x, e->d_gate, M_pad_e, rm.I_ff, n0, nc, rm.K_lat);
                        }
                        for (uint32_t n0 = 0u; tc_ok && n0 < rm.I_ff; n0 += n_tile_13) {
                            const uint32_t nc = std::min(n_tile_13, rm.I_ff - n0);
                            k_k31_ragged_jangt_dequant_bf16<<<dim3(dq_bx_13, nc), 256, 0, e->stream>>>(
                                w3_base + static_cast<size_t>(n0) * w1_W, w3_sc + n0,
                                e->d_bf16_w, nc, rm.K_lat, w1_W, p0, p1);
                            e->cur_launches++;
                            tc_ok = k31_run_cublaslt_bf16_tile(
                                e, e->d_bf16_w, e->d_bf16_x, e->d_up, M_pad_e, rm.I_ff, n0, nc, rm.K_lat);
                        }
                        if (tc_ok) {
                            k_k31rt_situ_invsu_fwht128_bf16_pad<<<M_pad_e, 256, 0, e->stream>>>(
                                e->d_gate, e->d_up, w2_isu, e->d_bf16_x, rc, M_pad_e, rm.I_ff,
                                situ_beta, situ_linear_beta);
                            e->cur_launches++;
                        }
                        for (uint32_t n0 = 0u; tc_ok && n0 < rm.K_lat; n0 += n_tile_2) {
                            const uint32_t nc = std::min(n_tile_2, rm.K_lat - n0);
                            k_k31_ragged_jangt_dequant_bf16<<<dim3(dq_bx_2, nc), 256, 0, e->stream>>>(
                                w2_base + static_cast<size_t>(n0) * w2_W, w2_sc + n0,
                                e->d_bf16_w, nc, rm.I_ff, w2_W, p0, p1);
                            e->cur_launches++;
                            tc_ok = k31_run_cublaslt_bf16_tile(
                                e, e->d_bf16_w, e->d_bf16_x, e->d_o, M_pad_e, rm.K_lat, n0, nc, rm.I_ff);
                        }
                        if (tc_ok) {
                            k_k31rt_scatter_add_weighted_f32<<<dim3(sc_bx, rc), 256, 0, e->stream>>>(
                                e->d_o, d_etok, d_ewt, d_lat_y, rc, rm.K_lat);
                            e->cur_launches++;
                        } else {
                            const int32_t gid = static_cast<int32_t>(rm.ep_start + le);
                            for (uint32_t i = 0u; i < rc; ++i) {
                                sm_gids.push_back(gid);
                                sm_toks.push_back(exp_toks[beg + c0 + i]);
                                sm_wts.push_back(exp_wts[beg + c0 + i]);
                            }
                        }
                    }
                }

                const uint32_t n_sm = static_cast<uint32_t>(sm_gids.size());
                if (n_sm > 0u) {
                    for (uint32_t s0 = 0u; s0 < n_sm; ) {
                        uint32_t sc = std::min(kSmChunk, n_sm - s0);
                        if (use_grp4 && s0 + sc < n_sm && sc > 16u) {
                            const int32_t boundary_gid = sm_gids[s0 + sc];
                            uint32_t back = sc;
                            while (back > 16u && sm_gids[s0 + back - 1u] == boundary_gid) --back;
                            if (back >= kSmChunk - 32u) sc = back;
                        }
                        h_comb_toks.clear();
                        h_u_cnt.clear();
                        for (uint32_t i = 0u; i < sc; ++i) {
                            const int32_t t = sm_toks[s0 + i];
                            int32_t u = tok_to_u[static_cast<size_t>(t)];
                            if (u < 0) {
                                u = static_cast<int32_t>(h_comb_toks.size());
                                tok_to_u[static_cast<size_t>(t)] = u;
                                h_comb_toks.push_back(t);
                                h_u_cnt.push_back(0);
                            }
                            ++h_u_cnt[static_cast<size_t>(u)];
                        }
                        const uint32_t U = static_cast<uint32_t>(h_comb_toks.size());
                        h_comb_offs.resize(U + 1u);
                        h_comb_offs[0] = 0;
                        for (uint32_t u = 0u; u < U; ++u) h_comb_offs[u + 1u] = h_comb_offs[u] + h_u_cnt[u];

                        std::vector<int32_t> u_cur(h_comb_offs.begin(), h_comb_offs.begin() + U);
                        h_comb_slots.resize(sc);
                        h_comb_wts.resize(sc);
                        for (uint32_t i = 0u; i < sc; ++i) {
                            const int32_t u = tok_to_u[static_cast<size_t>(sm_toks[s0 + i])];
                            const int32_t p = u_cur[static_cast<size_t>(u)]++;
                            h_comb_slots[static_cast<size_t>(p)] = static_cast<int32_t>(i);
                            h_comb_wts[static_cast<size_t>(p)]   = sm_wts[s0 + i];
                        }
                        for (uint32_t u = 0u; u < U; ++u) tok_to_u[static_cast<size_t>(h_comb_toks[u])] = -1;

                        cudaMemcpyAsync(d_rj_top_ids,    sm_gids.data() + s0, static_cast<size_t>(sc) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                        cudaMemcpyAsync(d_rj_small_toks, sm_toks.data() + s0, static_cast<size_t>(sc) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                        cudaMemcpyAsync(d_rj_comb_slots, h_comb_slots.data(), static_cast<size_t>(sc) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                        cudaMemcpyAsync(d_rj_comb_wts,   h_comb_wts.data(),   static_cast<size_t>(sc) * sizeof(float),   cudaMemcpyHostToDevice, e->stream);
                        cudaMemcpyAsync(d_rj_comb_toks,  h_comb_toks.data(),  static_cast<size_t>(U)  * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                        cudaMemcpyAsync(d_rj_comb_offs,  h_comb_offs.data(),  static_cast<size_t>(U + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

                        if (use_grp4) {
                            h_grp_le.clear(); h_grp_cnt.clear(); h_grp_slots.clear();
                            for (uint32_t i = 0u; i < sc; ) {
                                const int32_t gid = sm_gids[s0 + i];
                                const int32_t le  = gid - static_cast<int32_t>(rm.ep_start);
                                uint32_t c = 1u;
                                while (c < 4u && (i + c) < sc && sm_gids[s0 + i + c] == gid) ++c;
                                h_grp_le.push_back(le);
                                h_grp_cnt.push_back(c);
                                h_grp_slots.push_back(i);
                                h_grp_slots.push_back((c > 1u) ? (i + 1u) : i);
                                h_grp_slots.push_back((c > 2u) ? (i + 2u) : i);
                                h_grp_slots.push_back((c > 3u) ? (i + 3u) : i);
                                i += c;
                            }
                            const uint32_t n_groups = static_cast<uint32_t>(h_grp_le.size());
                            cudaMemcpyAsync(d_rj_grp_le,     h_grp_le.data(),    static_cast<size_t>(n_groups) * sizeof(int32_t),  cudaMemcpyHostToDevice, e->stream);
                            cudaMemcpyAsync(d_rj_grp_cnt,    h_grp_cnt.data(),   static_cast<size_t>(n_groups) * sizeof(uint32_t), cudaMemcpyHostToDevice, e->stream);
                            cudaMemcpyAsync(d_rj_grp_slots,  h_grp_slots.data(), static_cast<size_t>(n_groups) * 4ULL * sizeof(uint32_t), cudaMemcpyHostToDevice, e->stream);
                            cudaMemcpyAsync(d_rj_num_groups, &n_groups,          sizeof(uint32_t),                                  cudaMemcpyHostToDevice, e->stream);

                            k31_pdl_launch(e->stream, dim3(sc_bx, sc), dim3(256u), use_pdl,
                                           k_k31rt_gather_rows_f32, d_lat_x, d_rj_small_toks, d_rj_down_slots, sc, rm.K_lat);
                            k31_pdl_launch(e->stream, dim3(sc), dim3(256u), use_pdl,
                                           k_k31_ragged_jangt_prep_fwht128,
                                           d_rj_down_slots, d_rj_top_ids, rm.d_w13_inv_su, d_rj_x_rot,
                                           sc, 1u, rm.K_lat, rm.ep_start, rm.ep_end, 1u);
                            k31_pdl_launch(e->stream, dim3((rm.I_ff + 7u) / 8u, n_groups), dim3(256u), use_pdl,
                                           k_k31_ragged_jangt_w13_situ_grp4,
                                           d_rj_x_rot, d_rj_grp_le, d_rj_grp_cnt, d_rj_grp_slots, d_rj_num_groups,
                                           rm.d_w1_ptrs, rm.d_w3_ptrs, rm.d_w1_W, rm.d_p0, rm.d_p1,
                                           rm.d_w1_scale, rm.d_w3_scale, rm.d_w2_inv_su, d_rj_mid,
                                           rm.I_ff, rm.K_lat, situ_beta, situ_linear_beta);
                            k31_pdl_launch(e->stream, dim3(sc), dim3(256u), use_pdl,
                                           k_k31_ragged_jangt_prep_fwht128,
                                           d_rj_mid, d_rj_top_ids, static_cast<const __half*>(nullptr), d_rj_mid_rot,
                                           sc, 1u, rm.I_ff, rm.ep_start, rm.ep_end, 1u);
                            k31_pdl_launch(e->stream, dim3((rm.K_lat + 7u) / 8u, n_groups), dim3(256u), use_pdl,
                                           k_k31_ragged_jangt_w2_grp4,
                                           d_rj_mid_rot, d_rj_grp_le, d_rj_grp_cnt, d_rj_grp_slots, d_rj_num_groups,
                                           rm.d_w2_ptrs, rm.d_w2_W, rm.d_p0, rm.d_p1,
                                           rm.d_w2_scale, d_rj_down_slots,
                                           rm.K_lat, rm.I_ff);
                            k31_pdl_launch(e->stream, dim3(sc_bx, U), dim3(256u), use_pdl,
                                           k_k31rt_small_combine_indexed,
                                           d_rj_down_slots, d_rj_comb_slots, d_rj_comb_wts,
                                           d_rj_comb_toks, d_rj_comb_offs, d_lat_y, U, rm.K_lat);
                        } else {
                            k_k31rt_gather_rows_f32<<<dim3(sc_bx, sc), 256, 0, e->stream>>>(
                                d_lat_x, d_rj_small_toks, d_rj_down_slots, sc, rm.K_lat);
                            k_k31_ragged_jangt_prep_fwht128<<<sc, 256, 0, e->stream>>>(
                                d_rj_down_slots, d_rj_top_ids, rm.d_w13_inv_su, d_rj_x_rot,
                                sc, 1u, rm.K_lat, rm.ep_start, rm.ep_end, 1u);
                            k_k31_ragged_jangt_w13_situ<<<dim3((rm.I_ff + 7u) / 8u, sc), 256, 0, e->stream>>>(
                                d_rj_x_rot, d_rj_top_ids,
                                rm.d_w1_ptrs, rm.d_w3_ptrs, rm.d_w1_W, rm.d_p0, rm.d_p1,
                                rm.d_w1_scale, rm.d_w3_scale, rm.d_w2_inv_su, d_rj_mid,
                                sc, rm.I_ff, rm.K_lat, rm.ep_start, rm.ep_end,
                                situ_beta, situ_linear_beta);
                            k_k31_ragged_jangt_prep_fwht128<<<sc, 256, 0, e->stream>>>(
                                d_rj_mid, d_rj_top_ids, nullptr, d_rj_mid_rot,
                                sc, 1u, rm.I_ff, rm.ep_start, rm.ep_end, 1u);
                            k_k31_ragged_jangt_w2_slots<<<dim3((rm.K_lat + 7u) / 8u, sc), 256, 0, e->stream>>>(
                                d_rj_mid_rot, d_rj_top_ids,
                                rm.d_w2_ptrs, rm.d_w2_W, rm.d_p0, rm.d_p1,
                                rm.d_w2_scale, d_rj_down_slots,
                                sc, rm.K_lat, rm.I_ff, rm.ep_start, rm.ep_end);
                            k_k31rt_small_combine_indexed<<<dim3(sc_bx, U), 256, 0, e->stream>>>(
                                d_rj_down_slots, d_rj_comb_slots, d_rj_comb_wts,
                                d_rj_comb_toks, d_rj_comb_offs, d_lat_y, U, rm.K_lat);
                        }
                        e->cur_launches += 6u;
                        s0 += sc;
                    }
                }
            }
            return;
        }
#endif

        /* Law-7 0-ULP Decode / Verify Path (M <= 16, CUDA-Graph safe when full-VRAM; Strata NVMe resolved per sub-wave!) */
        const uint32_t chunk_m = (M <= 16u) ? M : 16u;
        if (!graph_mode) ensure_latent_moe_scratch((M + 15u) & ~15u, chunk_m * moe_top_k);
        const bool use_pdl = frontier_pdl_enabled();

        const uint32_t max_vslots = use_strata_rm
            ? std::max<uint32_t>(strata_num_vram_slots, moe_top_k) : 0u;
        std::vector<uint8_t>  seen_le;
        std::vector<uint32_t> active_le;
        if (use_strata_rm) {
            seen_le.assign(rm.E_loc, 0u);
            active_le.reserve(std::min<uint32_t>(rm.E_loc, max_vslots));
        }

        /* Router-Weight L+1 Overlapped Lookahead + Online EMA Logit-Delta Calibration constants:
         *   - Window-matched cap of <=6 cold experts/layer (~24 MB fits GB10's ~2.5 ms compute window @ 9 GB/s NVMe)
         *   - Online EMA (decay=0.70) tracks layer-specific (delta_mlp_{L-1} + delta_attn_L) logit shift in 322 KiB */
        constexpr uint32_t kLaMaxCold   = 6u;
        constexpr float    kLaEmaDecay  = 0.70f;
        constexpr float    kLaEmaScale  = 1.0f;

        /* Online EMA Logit-Delta Update: compare THIS layer's true router logits against raw prediction
         * made at layer L-1 (~2.5 ms ago!) to learn layer-specific (delta_mlp_{L-1} + delta_attn_L) shift! */
        if (use_strata_rm && strata_l1_pred_valid && strata_l1_pred_target == rm.strata_layer_idx &&
            d_strata_l1_ema != nullptr && d_strata_l1_pred_prev != nullptr &&
            rm.strata_layer_idx < strata_l1_ema_seen.size()) {
            const uint32_t is_first = (strata_l1_ema_seen[rm.strata_layer_idx] == 0u) ? 1u : 0u;
            k31_pdl_launch(e->stream, dim3(1u), dim3(256u), use_pdl,
                           k_k31_strata_l1_ema_update,
                           static_cast<const float*>(e->d_moe_grp_logits),
                           static_cast<const float*>(d_strata_l1_pred_prev),
                           d_strata_l1_ema + static_cast<size_t>(rm.strata_layer_idx) * moe_num_experts,
                           moe_num_experts, M - 1u, kLaEmaDecay, is_first);
            e->cur_launches++;
            strata_l1_ema_seen[rm.strata_layer_idx] = 1u;
        }
        strata_l1_pred_valid = false;

        for (uint32_t m0 = 0u; m0 < M; ) {
            uint32_t mc = std::min(chunk_m, M - m0);
            if (use_strata_rm) {
                /* Route full chunk first, then trim `mc` if unique experts exceed tiny test budget */
                const uint32_t full_slots = mc * moe_top_k;
                const float* lg_c = e->d_moe_grp_logits + static_cast<size_t>(m0) * moe_num_experts;
                k31_pdl_launch(e->stream, dim3(mc), dim3(256u), use_pdl,
                               k_k31_moe_router_sigmoid_bias,
                               lg_c, L.d_expert_bias, d_rj_top_ids, d_rj_top_w,
                               mc, moe_num_experts, moe_top_k, moe_route_scale, 1u);
                e->cur_launches++;
                if (!ensure_strata_staging(full_slots, rm.E_loc)) return;
                cudaMemcpyAsync(h_strata_ids_pin, d_rj_top_ids, static_cast<size_t>(full_slots) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, e->stream);

                /* Wave 31D Router-Weight L+1 Overlapped Lookahead + Online EMA Calibration:
                 * evaluate L+1's VRAM-resident router in the SAME GPU batch before single event sync! */
                const bool can_router_l1 =
                    (m0 + mc >= M) && (mc <= 16u) &&
                    (static_cast<uint32_t>(mc) * moe_top_k <= max_vslots) &&
                    (li + 1u < num_layers) && layers[li + 1u].is_moe &&
                    (layers[li + 1u].moe_kind == MOE_RAGGED) &&
                    (rm.strata_layer_idx + 1u < strata_num_layers) &&
                    (d_strata_l1_norm != nullptr) && (d_strata_l1_logits != nullptr) &&
                    (d_strata_l1_ids != nullptr) && (d_strata_l1_w != nullptr) &&
                    (h_strata_l1_ids_pin != nullptr);
                const uint32_t pred_k = std::min<uint32_t>(std::min<uint32_t>(moe_top_k, 16u), moe_num_experts);
                if (can_router_l1) {
                    const Layer& L_next = layers[li + 1u];
                    const uint32_t next_sli = rm.strata_layer_idx + 1u;
                    const float* x_l1_in = d_router_in + static_cast<size_t>(m0) * H;
                    if (L_next.d_post_attn_norm != nullptr) {
                        /* Read-only Block-AttnRes + L+1 post_attention_layernorm (does not mutate banks/prefix!) */
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(mc), dim3(256u), 0u, use_pdl,
                            k_k31_attn_res_step_f32,
                            static_cast<const float*>(d_res_prefix + static_cast<size_t>(m0) * H),
                            static_cast<const float*>(nullptr),
                            static_cast<float*>(nullptr),
                            has_attn_res ? d_res_bank_f32 : static_cast<float*>(nullptr),
                            static_cast<const float*>(L_next.d_mlp_res_cw),
                            static_cast<const float*>(L_next.d_post_attn_norm),
                            d_strata_l1_norm,
                            mc, H, attn_res_max_banks, cur_nvb, 0u, rms_eps, rms_eps);
                        e->cur_launches++;
                        x_l1_in = d_strata_l1_norm;
                    }
                    k31_run_linear(e, L_next.moe_router, x_l1_in, d_strata_l1_logits, mc, true);
                    if (d_strata_l1_ema != nullptr && d_strata_l1_pred_prev != nullptr &&
                        next_sli < strata_l1_ema_seen.size()) {
                        const uint32_t apply_ema = (strata_l1_ema_seen[next_sli] != 0u) ? 1u : 0u;
                        k31_pdl_launch(e->stream, dim3(mc), dim3(256u), use_pdl,
                                       k_k31_strata_l1_add_ema_save_prev,
                                       d_strata_l1_logits, d_strata_l1_pred_prev,
                                       static_cast<const float*>(d_strata_l1_ema + static_cast<size_t>(next_sli) * moe_num_experts),
                                       mc, moe_num_experts, kLaEmaScale, apply_ema);
                        e->cur_launches++;
                        strata_l1_pred_valid  = true;
                        strata_l1_pred_target = next_sli;
                    }
                    k31_pdl_launch(e->stream, dim3(mc), dim3(256u), use_pdl,
                                   k_k31_moe_router_sigmoid_bias,
                                   static_cast<const float*>(d_strata_l1_logits),
                                   static_cast<const float*>(L_next.d_expert_bias),
                                   d_strata_l1_ids, d_strata_l1_w,
                                   mc, moe_num_experts, pred_k, moe_route_scale, 2u);
                    e->cur_launches++;
                    cudaMemcpyAsync(h_strata_l1_ids_pin, d_strata_l1_ids,
                                    static_cast<size_t>(mc) * pred_k * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, e->stream);
                }

                /* Wave 31D Overlap: record event after router+D2H, then IMMEDIATELY enqueue Layer L's
                 * moe_lat_down + shared_experts on GPU while CPU syncs only the router event and runs
                 * Strata NVMe demand reads IN PARALLEL! */
                if (m0 == 0u && overlap_lat_shared && ev_strata_router != nullptr) {
                    cudaEventRecord(ev_strata_router, e->stream);
                    if (has_lat) {
                        k31_invalidate_fp8_x(e);
                        k31_rt_linear(e, L.moe_lat_down, d_router_in, d_lat_in, M, true);
                    }
                    if (L.has_shared) {
                        run_shared_experts_to_o(e, L, d_router_in, M, use_pdl);
                    }
                    cudaEventSynchronize(ev_strata_router);
                } else {
                    if (m0 == 0u && overlap_lat_shared) {
                        if (has_lat) {
                            k31_invalidate_fp8_x(e);
                            k31_rt_linear(e, L.moe_lat_down, d_router_in, d_lat_in, M, true);
                        }
                        if (L.has_shared) {
                            run_shared_experts_to_o(e, L, d_router_in, M, use_pdl);
                        }
                    }
                    cudaStreamSynchronize(e->stream);
                }

                active_le.clear();
                uint32_t fit_m = 0u;
                while (fit_m < mc) {
                    uint32_t add_new = 0u;
                    for (uint32_t k = 0u; k < moe_top_k; ++k) {
                        const int32_t gid = h_strata_ids_pin[static_cast<size_t>(fit_m) * moe_top_k + k];
                        if (gid >= static_cast<int32_t>(rm.ep_start) && gid < static_cast<int32_t>(rm.ep_end)) {
                            const uint32_t le = static_cast<uint32_t>(gid) - rm.ep_start;
                            if (!seen_le[le]) { seen_le[le] = 2u; ++add_new; }
                        }
                    }
                    const bool fits = (active_le.size() + add_new <= max_vslots);
                    for (uint32_t k = 0u; k < moe_top_k; ++k) {
                        const int32_t gid = h_strata_ids_pin[static_cast<size_t>(fit_m) * moe_top_k + k];
                        if (gid >= static_cast<int32_t>(rm.ep_start) && gid < static_cast<int32_t>(rm.ep_end)) {
                            const uint32_t le = static_cast<uint32_t>(gid) - rm.ep_start;
                            if (seen_le[le] == 2u) {
                                if (fits) { seen_le[le] = 1u; active_le.push_back(le); }
                                else      { seen_le[le] = 0u; }
                            }
                        }
                    }
                    if (!fits) break;
                    ++fit_m;
                }
                for (uint32_t le : active_le) seen_le[le] = 0u;
                if (fit_m == 0u) return;
                mc = fit_m;

                if (M > 16u && strata_prefill_hist.size() == static_cast<size_t>(strata_num_layers) * strata_e_loc) {
                    uint32_t* lhist = strata_prefill_hist.data() + static_cast<size_t>(rm.strata_layer_idx) * strata_e_loc;
                    for (uint32_t s = 0u; s < mc * moe_top_k; ++s) {
                        const int32_t gid = h_strata_ids_pin[s];
                        if (gid >= static_cast<int32_t>(rm.ep_start) && gid < static_cast<int32_t>(rm.ep_end)) {
                            lhist[static_cast<uint32_t>(gid) - rm.ep_start] += 1u;
                        }
                    }
                    strata_prefill_dirty = true;
                }

                if (!active_le.empty()) {
                    const uint32_t n_act = static_cast<uint32_t>(active_le.size());
                    const bool is_last = (m0 + mc >= M);
                    uint32_t l1_pred[32]{}, l2_pred[32]{};
                    uint32_t l1_cnt = 0u, l2_cnt = 0u;
                    if (is_last) {
                        const uint32_t max_pred = std::min<uint32_t>(moe_top_k, 16u);
                        if (can_router_l1) {
                            strata_build_router_l1_lookahead(
                                rm.strata_layer_idx + 1u, h_strata_l1_ids_pin,
                                mc, pred_k, kLaMaxCold, l1_pred, l1_cnt);
                            /* Suppress wasted ~1%-hit L+2 NVMe reads via resident-ID padding! */
                            strata_fill_resident_pad(rm.strata_layer_idx + 2u, l2_pred, l2_cnt, max_pred);
                        } else {
                            strata_fill_resident_pad(rm.strata_layer_idx + 1u, l1_pred, l1_cnt, max_pred);
                            strata_fill_resident_pad(rm.strata_layer_idx + 2u, l2_pred, l2_cnt, max_pred);
                        }
                    }
                    const auto sres = strata_pool->resolve_layer_batch(
                        rm.strata_layer_idx, active_le.data(), n_act, 1u, e->stream,
                        (is_last && l1_cnt) ? l1_pred : nullptr, is_last ? l1_cnt : 0u,
                        (is_last && l2_cnt) ? l2_pred : nullptr, is_last ? l2_cnt : 0u);
                    if (sres.status != 0 || !sres.d_active_ptrs) return;
                    cudaMemcpyAsync(d_strata_active_le, active_le.data(),
                                    static_cast<size_t>(n_act) * sizeof(uint32_t), cudaMemcpyHostToDevice, e->stream);
                    k31_pdl_launch(e->stream, dim3((n_act + 255u) / 256u), dim3(256u), use_pdl,
                                   k_k31_scatter_strata_ptrs,
                                   d_strata_active_le, sres.d_active_ptrs,
                                   rm.d_strata_off_w1, rm.d_strata_off_w3, rm.d_strata_off_w2,
                                   rm.d_w1_ptrs, rm.d_w3_ptrs, rm.d_w2_ptrs, n_act, rm.E_loc);
                    e->cur_launches++;
                }
            }

            const uint32_t slots = mc * moe_top_k;
            const float* lg_c = e->d_moe_grp_logits + static_cast<size_t>(m0) * moe_num_experts;
            const float* x_c  = d_lat_x + static_cast<size_t>(m0) * rm.K_lat;
            float*       y_c  = d_lat_y + static_cast<size_t>(m0) * rm.K_lat;

            const bool use_grp4 = k31_grp4_enabled() && (slots <= 256u) &&
                                  (d_rj_grp_le != nullptr) && (d_rj_grp_cnt != nullptr) &&
                                  (d_rj_grp_slots != nullptr) && (d_rj_num_groups != nullptr);

            if (use_grp4) {
                /* 1. Exact Sigmoid + Bias Top-16 Renorm Router (already ran above when use_strata_rm) */
                if (!use_strata_rm) {
                    k31_pdl_launch(e->stream, dim3(mc), dim3(256u), use_pdl,
                                   k_k31_moe_router_sigmoid_bias,
                                   lg_c, L.d_expert_bias, d_rj_top_ids, d_rj_top_w,
                                   mc, moe_num_experts, moe_top_k, moe_route_scale, 1u);
                    e->cur_launches++;
                }

                /* 2. 1-CTA GPU Local-Expert Grouper (filters EP + packs duplicates up to G=4) */
                k31_pdl_launch(e->stream, dim3(1u), dim3(256u), use_pdl,
                               k_k31_group_local_slots_m16,
                               d_rj_top_ids, d_rj_grp_le, d_rj_grp_cnt, d_rj_grp_slots,
                               d_rj_num_groups, slots, rm.ep_start, rm.ep_end);

                /* 3. FWHT-128 Pre-Rotation on x * (w13_inv_dpre * jt_su_gu) */
                k31_pdl_launch(e->stream, dim3(slots), dim3(256u), use_pdl,
                               k_k31_ragged_jangt_prep_fwht128,
                               x_c, d_rj_top_ids, rm.d_w13_inv_su, d_rj_x_rot,
                               slots, moe_top_k, rm.K_lat, rm.ep_start, rm.ep_end, 0u);

                /* 4. Tiled-SMEM (4 KiB) Expert-Deduplicated W1 + W3 + SiTU-GLU * w2_inv_su */
                k31_pdl_launch(e->stream, dim3((rm.I_ff + 7u) / 8u, slots), dim3(256u), use_pdl,
                               k_k31_ragged_jangt_w13_situ_grp4,
                               d_rj_x_rot, d_rj_grp_le, d_rj_grp_cnt, d_rj_grp_slots, d_rj_num_groups,
                               rm.d_w1_ptrs, rm.d_w3_ptrs, rm.d_w1_W, rm.d_p0, rm.d_p1,
                               rm.d_w1_scale, rm.d_w3_scale, rm.d_w2_inv_su, d_rj_mid,
                               rm.I_ff, rm.K_lat, situ_beta, situ_linear_beta);

                /* 5. FWHT-128 Pre-Rotation on mid (inv_su already fused in step 4!) */
                k31_pdl_launch(e->stream, dim3(slots), dim3(256u), use_pdl,
                               k_k31_ragged_jangt_prep_fwht128,
                               d_rj_mid, d_rj_top_ids, static_cast<const __half*>(nullptr), d_rj_mid_rot,
                               slots, moe_top_k, rm.I_ff, rm.ep_start, rm.ep_end, 1u);

                /* 6. Tiled-SMEM (4 KiB) Expert-Deduplicated W2 Projection */
                k31_pdl_launch(e->stream, dim3((rm.K_lat + 7u) / 8u, slots), dim3(256u), use_pdl,
                               k_k31_ragged_jangt_w2_grp4,
                               d_rj_mid_rot, d_rj_grp_le, d_rj_grp_cnt, d_rj_grp_slots, d_rj_num_groups,
                               rm.d_w2_ptrs, rm.d_w2_W, rm.d_p0, rm.d_p1,
                               rm.d_w2_scale, d_rj_down_slots,
                               rm.K_lat, rm.I_ff);

                /* 7. Deterministic Fixed-Order Weighted Combine (ZERO atomics, 0-ULP Law-7!) */
                k31_pdl_launch(e->stream, dim3((rm.K_lat + 255u) / 256u, mc), dim3(256u), use_pdl,
                               k_k31_moe_weighted_reduce,
                               d_rj_down_slots, d_rj_top_ids, d_rj_top_w, y_c,
                               mc, moe_top_k, rm.K_lat, rm.ep_start, rm.ep_end);

                e->cur_launches += 6u;
            } else {
                /* Baseline per-slot fallback (BE_K31_NO_GRP4=1 escape hatch for instant A/B) */
                if (!use_strata_rm) {
                    k_k31_moe_router_sigmoid_bias<<<mc, 256, 0, e->stream>>>(
                        lg_c, L.d_expert_bias, d_rj_top_ids, d_rj_top_w,
                        mc, moe_num_experts, moe_top_k, moe_route_scale, 1u);
                    e->cur_launches++;
                }

                k_k31_ragged_jangt_prep_fwht128<<<slots, 256, 0, e->stream>>>(
                    x_c, d_rj_top_ids, rm.d_w13_inv_su, d_rj_x_rot,
                    slots, moe_top_k, rm.K_lat, rm.ep_start, rm.ep_end, 0u);

                k_k31_ragged_jangt_w13_situ<<<dim3((rm.I_ff + 7u) / 8u, slots), 256, 0, e->stream>>>(
                    d_rj_x_rot, d_rj_top_ids,
                    rm.d_w1_ptrs, rm.d_w3_ptrs, rm.d_w1_W, rm.d_p0, rm.d_p1,
                    rm.d_w1_scale, rm.d_w3_scale, rm.d_w2_inv_su, d_rj_mid,
                    slots, rm.I_ff, rm.K_lat, rm.ep_start, rm.ep_end,
                    situ_beta, situ_linear_beta);

                k_k31_ragged_jangt_prep_fwht128<<<slots, 256, 0, e->stream>>>(
                    d_rj_mid, d_rj_top_ids, nullptr, d_rj_mid_rot,
                    slots, moe_top_k, rm.I_ff, rm.ep_start, rm.ep_end, 1u);

                k_k31_ragged_jangt_w2_slots<<<dim3((rm.K_lat + 7u) / 8u, slots), 256, 0, e->stream>>>(
                    d_rj_mid_rot, d_rj_top_ids,
                    rm.d_w2_ptrs, rm.d_w2_W, rm.d_p0, rm.d_p1,
                    rm.d_w2_scale, d_rj_down_slots,
                    slots, rm.K_lat, rm.I_ff, rm.ep_start, rm.ep_end);

                k_k31_moe_weighted_reduce<<<dim3((rm.K_lat + 255u) / 256u, mc), 256, 0, e->stream>>>(
                    d_rj_down_slots, d_rj_top_ids, d_rj_top_w, y_c,
                    mc, moe_top_k, rm.K_lat, rm.ep_start, rm.ep_end);

                e->cur_launches += 5u;
            }
            m0 += mc;
        }
    }

    /* ========================================================================
     * Backbone Forward Body + Dynamic-Pos CUDA Graph Wrapper (M=1..16, TP=1..4)
     * ======================================================================== */

    bool forward_rows_body(be_engine* e, const int32_t* d_ids, uint32_t M,
                           uint32_t start_pos, const int32_t* d_start_pos,
                           bool compute_logits, bool graph_mode, bool record_step_snap = false)
    {
        using namespace bloodengine::spark::kimi31;
        using namespace bloodengine::spark::kimi31_rt;
        using namespace bloodengine::spark::moe3d;

        const uint32_t M_pad = (M + 15u) & ~15u;
        if (!graph_mode) {
            if (!ensure_work(M_pad) || !ensure_res_buffers(M) ||
                !ensure_mla_splitk_scratch(M) || !ensure_latent_moe_scratch(M_pad, std::min(M, 16u) * moe_top_k)) {
                return false;
            }
            if (df2_loaded && !ensure_df2_taps(M)) return false;
        }

        /* Carve aligned non-overlapping KDA & DSA-MLA scratch slices out of d_work */
        auto bump = [](float*& ptr, size_t cnt) -> float* {
            float* out = ptr;
            ptr += (cnt + 31ULL) & ~31ULL;
            return out;
        };

        float* pk = d_work;
        float* d_kda_q  = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_k  = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_v  = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_f  = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_g  = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_y  = bump(pk, static_cast<size_t>(M_pad) * dim_loc);
        float* d_kda_b  = bump(pk, static_cast<size_t>(M_pad) * H_loc);
        float* d_kda_fa = d_kda_y; /* dead before KDA recurrence -> safe scratch for f_a_proj [M_pad, 128] */

        float* pm = d_work;
        float* d_mla_q_a      = bump(pm, static_cast<size_t>(M_pad) * q_lora);
        float* d_mla_q_b      = bump(pm, static_cast<size_t>(M_pad) * H_loc * kMlaQkHead);
        float* d_mla_q_abs    = bump(pm, static_cast<size_t>(M_pad) * H_loc * kMlaKvLora);
        float* d_mla_attn_lat = bump(pm, static_cast<size_t>(M_pad) * H_loc * kMlaKvLora);
        float* d_mla_kv_a     = bump(pm, static_cast<size_t>(M_pad) * (kMlaKvLora + kMlaQkRope));
        float* d_mla_c_kv     = bump(pm, static_cast<size_t>(M_pad) * kMlaKvLora);
        float* d_mla_g        = bump(pm, static_cast<size_t>(M_pad) * dim_loc);
        float* d_dsa_qix      = bump(pm, static_cast<size_t>(M_pad) * kDsaIdxHeads * kDsaIdxDim);
        float* d_dsa_wk       = bump(pm, static_cast<size_t>(M_pad) * kDsaIdxDim);
        float* d_dsa_w_ix     = bump(pm, static_cast<size_t>(M_pad) * kDsaIdxHeads);
        float* d_mla_o_heads  = d_mla_q_abs; /* dead once SDPA completes -> reuse for V unembed output [M_pad, dim_loc] */

        const bool may_need_dsa = graph_mode || (d_start_pos != nullptr) || (start_pos + M >= dsa_sparse_thresh);
        if (!graph_mode && may_need_dsa && !ensure_dsa_scratch(M)) return false;

        const bool use_pdl = frontier_pdl_enabled();
        const bool use_bf16_bank = has_attn_res && (M > 16u);
        auto run_attn_res_step = [&](const float* pa, const float* pb, float* pout,
                                     const float* cw, const float* out_nw, float* dst_out,
                                     uint32_t cur_nvb, uint32_t write_bank) {
            if (use_bf16_bank) {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, use_pdl,
                    k_k31_attn_res_step_bf16bank,
                    pa, pb, pout, d_res_bank_bf16, cw, out_nw, dst_out,
                    M, H, attn_res_max_banks, cur_nvb, write_bank, rms_eps, rms_eps);
            } else {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, use_pdl,
                    k_k31_attn_res_step_f32,
                    pa, pb, pout, has_attn_res ? d_res_bank_f32 : static_cast<float*>(nullptr),
                    cw, out_nw, dst_out,
                    M, H, attn_res_max_banks, cur_nvb, write_bank, rms_eps, rms_eps);
            }
            e->cur_launches++;
        };

        /* 1. Embedding lookup -> d_res_prefix [M, H] FP32 */
        e->prof_mark(be_engine::PB_EMBED);
        if (!k31_embed_lookup(e, d_ids, d_res_prefix, M, H, embed_sharded, embed_row_start, embed_row_count)) return false;
        k31_invalidate_fp8_x(e);

        /* 2. 93-Layer Hybrid Block-AttnRes Forward (69 KDA + 24 DSA-MLA; L0 Dense + L1..92 LatentMoE) */
        uint32_t nvb = 0u;
        bool prev_has_mlp = false;

        for (uint32_t li = 0u; li < num_layers; ++li) {
            Layer& L = layers[li];

            /* Check if (li - 1) is a DFlash2 aux_hidden_stream="attn_res" tap layer */
            int tap_slot = -1;
            if (df2_loaded && li > 0u) {
                for (uint32_t t = 0u; t < static_cast<uint32_t>(df2_tap_layers.size()); ++t) {
                    if (df2_tap_layers[t] == li - 1u) { tap_slot = static_cast<int>(t); break; }
                }
            }

            /* Pre-Attention Block-AttnRes + Bank Push (li % 12 == 0) + input_layernorm */
            e->prof_mark(be_engine::PB_NORM_HC);
            const bool do_push = has_attn_res && (attn_res_blk > 0u) && ((li % attn_res_blk) == 0u) && (nvb < attn_res_max_banks);
            const float* pa_in = d_res_prefix;
            const float* pb_in = prev_has_mlp ? e->d_down : nullptr;
            float* pout_in     = prev_has_mlp ? d_res_prefix : nullptr;

            if (tap_slot >= 0) {
                /* Capture raw AttnRes mixed hidden state into e->d_o, pack DFlash2 tap, then RMSNorm -> e->d_norm */
                run_attn_res_step(pa_in, pb_in, pout_in, L.d_attn_res_cw, nullptr, e->d_o, nvb, do_push ? 1u : 0u);
                const size_t tot_h = static_cast<size_t>(M) * H;
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(static_cast<unsigned>((tot_h + 255ULL) / 256ULL)), dim3(256u), 0u, use_pdl,
                    k_k31_df2_capture_tap,
                    static_cast<const float*>(e->d_o), d_df2_taps, M, H, static_cast<uint32_t>(tap_slot), df2_fc_c0, df2_fc_k_loc);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, use_pdl,
                    k_eng_rmsnorm_rows,
                    static_cast<const float*>(e->d_o), static_cast<const float*>(L.d_in_norm), e->d_norm, M, H, rms_eps, 0u);
                e->cur_launches += 2u;
            } else {
                run_attn_res_step(pa_in, pb_in, pout_in, L.d_attn_res_cw, L.d_in_norm, e->d_norm, nvb, do_push ? 1u : 0u);
            }
            if (do_push) ++nvb;
            k31_invalidate_fp8_x(e);

            if (!L.is_dsa) {
                /* ---- KDA Block (69 layers) ---- */
                e->prof_mark(be_engine::PB_QKV);
                if (M == 1u &&
                    L.kda_q_proj.kind == K31Linear::KIND_Q8 && L.kda_k_proj.kind == K31Linear::KIND_Q8 &&
                    L.kda_v_proj.kind == K31Linear::KIND_Q8 && L.kda_g_proj.kind == K31Linear::KIND_Q8 &&
                    L.kda_q_proj.N == dim_loc && L.kda_k_proj.N == dim_loc &&
                    L.kda_v_proj.N == dim_loc && L.kda_g_proj.N == dim_loc &&
                    L.kda_q_proj.K == H && L.kda_k_proj.K == H &&
                    L.kda_v_proj.K == H && L.kda_g_proj.K == H &&
                    (H & 15u) == 0u &&
                    !L.kda_q_proj.d_bias && !L.kda_k_proj.d_bias &&
                    !L.kda_v_proj.d_bias && !L.kda_g_proj.d_bias &&
                    ((reinterpret_cast<uintptr_t>(L.kda_q_proj.d_q8_w) & 15ULL) == 0ULL) &&
                    ((reinterpret_cast<uintptr_t>(L.kda_k_proj.d_q8_w) & 15ULL) == 0ULL) &&
                    ((reinterpret_cast<uintptr_t>(L.kda_v_proj.d_q8_w) & 15ULL) == 0ULL) &&
                    ((reinterpret_cast<uintptr_t>(L.kda_g_proj.d_q8_w) & 15ULL) == 0ULL) &&
                    ((reinterpret_cast<uintptr_t>(e->d_norm)           & 15ULL) == 0ULL)) {
                    k31_pdl_launch(e->stream, dim3((dim_loc + 3u) / 4u), dim3(128u), use_pdl,
                                   k_k31_q8_gemv_qkvg_m1,
                                   L.kda_q_proj.d_q8_w, L.kda_q_proj.d_q8_s, d_kda_q,
                                   L.kda_k_proj.d_q8_w, L.kda_k_proj.d_q8_s, d_kda_k,
                                   L.kda_v_proj.d_q8_w, L.kda_v_proj.d_q8_s, d_kda_v,
                                   L.kda_g_proj.d_q8_w, L.kda_g_proj.d_q8_s, d_kda_g,
                                   static_cast<const float*>(e->d_norm), dim_loc, H);
                    e->cur_launches++;
                } else {
                    k31_rt_linear(e, L.kda_q_proj, e->d_norm, d_kda_q, M, true);
                    k31_rt_linear(e, L.kda_k_proj, e->d_norm, d_kda_k, M, true);
                    k31_rt_linear(e, L.kda_v_proj, e->d_norm, d_kda_v, M, true);
                    k31_rt_linear(e, L.kda_g_proj, e->d_norm, d_kda_g, M, true);
                }
                k31_rt_linear(e, L.kda_b_proj, e->d_norm, d_kda_b, M, true);
                if (L.kda_f_a_proj.valid()) {
                    k31_rt_linear(e, L.kda_f_a_proj, e->d_norm, d_kda_fa, M, true);
                    k31_invalidate_fp8_x(e);
                    k31_rt_linear(e, L.kda_f_b_proj, d_kda_fa, d_kda_f, M, true);
                } else {
                    k31_rt_linear(e, L.kda_f_b_proj, e->d_norm, d_kda_f, M, true);
                }

                e->prof_mark(be_engine::PB_SSM_GDN);
                const bool do_snap = record_step_snap && (M >= 2u) && (M <= kStepSnapMax + 1u) && (L.d_ssm_snap != nullptr);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3((dim_loc + 255u) / 256u, 3u), dim3(256u), 0u, use_pdl,
                    k_k31_conv1d_silu_k4_qkv,
                    d_kda_q, static_cast<const float*>(L.d_q_conv_w), L.d_q_conv_st, static_cast<const float*>(L.d_q_conv_b),
                    d_kda_k, static_cast<const float*>(L.d_k_conv_w), L.d_k_conv_st, static_cast<const float*>(L.d_k_conv_b),
                    d_kda_v, static_cast<const float*>(L.d_v_conv_w), L.d_v_conv_st, static_cast<const float*>(L.d_v_conv_b),
                    M, dim_loc,
                    do_snap ? L.d_q_conv_snap : static_cast<float*>(nullptr),
                    do_snap ? L.d_k_conv_snap : static_cast<float*>(nullptr),
                    do_snap ? L.d_v_conv_snap : static_cast<float*>(nullptr));
                e->cur_launches++;

                if (M <= 16u) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(4u, H_loc), dim3(128u), 0u, use_pdl,
                        k_k31_kda_decode_vsplit,
                        static_cast<const float*>(d_kda_q), static_cast<const float*>(d_kda_k),
                        static_cast<const float*>(d_kda_v), static_cast<const float*>(d_kda_f),
                        static_cast<const float*>(d_kda_b),
                        static_cast<const float*>(L.d_a_log), static_cast<const float*>(L.d_dt_bias),
                        L.d_ssm_st, d_kda_y,
                        M, H_loc, kda_lower_bound, rms_eps, static_cast<float*>(nullptr),
                        do_snap ? L.d_ssm_snap : static_cast<float*>(nullptr));
                } else {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(4u, H_loc), dim3(128u), 0u, use_pdl,
                        k_k31_kda_chunked_wy16,
                        static_cast<const float*>(d_kda_q), static_cast<const float*>(d_kda_k),
                        static_cast<const float*>(d_kda_v), static_cast<const float*>(d_kda_f),
                        static_cast<const float*>(d_kda_b),
                        static_cast<const float*>(L.d_a_log), static_cast<const float*>(L.d_dt_bias),
                        L.d_ssm_st, d_kda_y,
                        M, H_loc, kda_lower_bound, rms_eps, static_cast<float*>(nullptr));
                }
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(H_loc, M), dim3(128u), 0u, use_pdl,
                    k_k31_kda_gated_rmsnorm,
                    static_cast<const float*>(d_kda_y), static_cast<const float*>(d_kda_g),
                    static_cast<const float*>(L.d_o_norm), d_kda_y, M, H_loc, rms_eps, L.o_norm_stride);
                e->cur_launches += 2u;

                e->prof_mark(be_engine::PB_QKV);
                k31_invalidate_fp8_x(e);
                k31_rt_linear(e, L.kda_o_proj, d_kda_y, e->d_o, M, true);
                if (!k31_allreduce_f32(e, e->d_o, static_cast<size_t>(M) * H, "k31_kda_o_ar")) return false;
            } else {
                /* ---- DSA-MLA Block (24 layers, NoPE + Per-Element Sigmoid Gate + Token Top-2048) ---- */
                e->prof_mark(be_engine::PB_QKV);
                k31_rt_linear(e, L.mla_q_a_proj,  e->d_norm, d_mla_q_a,  M, true);
                k31_rt_linear(e, L.mla_kv_a_proj, e->d_norm, d_mla_kv_a, M, true);
                if (L.mla_g_proj.valid()) {
                    k31_rt_linear(e, L.mla_g_proj, e->d_norm, d_mla_g, M, true);
                }
                if (L.has_indexer) {
                    k31_rt_linear(e, L.idx_wk, e->d_norm, d_dsa_wk, M, true);
                    if (may_need_dsa) {
                        k31_rt_linear(e, L.idx_weights_proj, e->d_norm, d_dsa_w_ix, M, true);
                    }
                }

                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, use_pdl,
                    k_eng_rmsnorm_rows,
                    static_cast<const float*>(d_mla_q_a), static_cast<const float*>(L.d_q_a_norm),
                    d_mla_q_a, M, q_lora, rms_eps, 0u);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(M), dim3(256u), 0u, use_pdl,
                    k_eng_rmsnorm_strided,
                    static_cast<const float*>(d_mla_kv_a), static_cast<const float*>(L.d_kv_a_norm),
                    d_mla_c_kv, M, kMlaKvLora, kMlaKvLora + kMlaQkRope, rms_eps);
                e->cur_launches += 2u;

                k31_invalidate_fp8_x(e);
                k31_rt_linear(e, L.mla_q_b_proj, d_mla_q_a, d_mla_q_b, M, true);
                if (L.has_indexer && may_need_dsa) {
                    k31_rt_linear(e, L.idx_wq_b, d_mla_q_a, d_dsa_qix, M, true);
                }

                /* NoPE MLA: NO RoPE applied to q_b or k_pe! Write latent KV cache (DCP-sharded if dcp_size > 1) + absorb Q */
                e->prof_mark(be_engine::PB_ATTN_KV);
                if (dcp_size > 1u) {
                    if (use_bf16_kv) {
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(1u, M), dim3(256u), 0u, use_pdl,
                            k_k31_dcp_mla_kv_write_bf16,
                            static_cast<const float*>(d_mla_c_kv), static_cast<const float*>(d_mla_kv_a + kMlaKvLora),
                            L.d_c_kv_bf16, L.d_k_pe_bf16,
                            M, start_pos, kv_local_cap, d_start_pos, kMlaKvLora, kMlaKvLora + kMlaQkRope,
                            dcp_rank, dcp_size);
                    } else {
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(18u, M), dim3(32u), 0u, use_pdl,
                            k_k31_dcp_mla_kv_write_fp8,
                            static_cast<const float*>(d_mla_c_kv), static_cast<const float*>(d_mla_kv_a + kMlaKvLora),
                            L.d_c_kv_fp8, L.d_c_kv_scale, L.d_k_pe_bf16,
                            M, start_pos, kv_local_cap, d_start_pos, kMlaKvLora, kMlaKvLora + kMlaQkRope,
                            dcp_rank, dcp_size);
                    }
                } else if (use_bf16_kv) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(1u, M), dim3(256u), 0u, use_pdl,
                        k_k31_mla_kv_write_bf16,
                        static_cast<const float*>(d_mla_c_kv), static_cast<const float*>(d_mla_kv_a + kMlaKvLora),
                        L.d_c_kv_bf16, L.d_k_pe_bf16,
                        M, start_pos, 0u, d_start_pos, kMlaKvLora, kMlaKvLora + kMlaQkRope);
                } else {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(18u, M), dim3(32u), 0u, use_pdl,
                        k_k31_mla_kv_write_fp8,
                        static_cast<const float*>(d_mla_c_kv), static_cast<const float*>(d_mla_kv_a + kMlaKvLora),
                        L.d_c_kv_fp8, L.d_c_kv_scale, L.d_k_pe_bf16,
                        M, start_pos, 0u, d_start_pos, kMlaKvLora, kMlaKvLora + kMlaQkRope);
                }
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(4u, H_loc, (M + 3u) / 4u), dim3(128u), 0u, use_pdl,
                    k_k31_mla_q_absorb,
                    static_cast<const float*>(d_mla_q_b), static_cast<const __nv_bfloat16*>(L.d_w_kc_bf16),
                    d_mla_q_abs, M, H_loc, kMlaQkHead);
                e->cur_launches += 2u;

                /* DSA Indexer Key LayerNorm Write + Optional Sparse Token-Level Top-2048 Selection (bypassed on DCP) */
                const int32_t* topk_ptr = nullptr;
                if (L.has_indexer && dcp_size <= 1u) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(M), dim3(128u), 0u, use_pdl,
                        k_k31_dsa_k_layernorm_write,
                        static_cast<const float*>(d_dsa_wk),
                        static_cast<const float*>(L.d_idx_k_norm_w), static_cast<const float*>(L.d_idx_k_norm_b),
                        L.d_idx_k_bf16, L.d_idx_k_fp8, L.d_idx_k_fp8_sc,
                        M, start_pos, max_seq, d_start_pos, rms_eps);
                    e->cur_launches++;
                    if (may_need_dsa) {
                        const uint32_t score_len = (d_start_pos != nullptr)
                            ? max_seq : std::min(start_pos + M, max_seq);
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3((score_len + 3u) / 4u, M), dim3(128u), 0u, use_pdl,
                            k_k31_dsa_score_tokens,
                            static_cast<const float*>(d_dsa_qix), static_cast<const float*>(d_dsa_w_ix),
                            static_cast<const __nv_bfloat16*>(L.d_idx_k_bf16),
                            static_cast<const uint8_t*>(L.d_idx_k_fp8),
                            static_cast<const float*>(L.d_idx_k_fp8_sc),
                            d_dsa_scores, M, start_pos, max_seq, d_start_pos);
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(M), dim3(256u), 0u, use_pdl,
                            k_k31_dsa_radix_topk,
                            static_cast<const float*>(d_dsa_scores), d_dsa_topk, M, start_pos, max_seq,
                            dsa_topk, dsa_skip_offset, d_start_pos);
                        e->cur_launches += 2u;
                        topk_ptr = d_dsa_topk;
                    }
                }

                /* Absorbed NoPE MLA SDPA: DCP Online LSE Merge when dcp_size > 1, else Split-KV / Dense */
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
                        const float* q_b_c    = d_mla_q_b   + static_cast<size_t>(m0) * H_loc * kMlaQkHead;
                        float*       lat_c    = d_mla_attn_lat + static_cast<size_t>(m0) * H_loc * kMlaKvLora;

                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(h_max, mc), dim3(256u), 0u, use_pdl,
                            k_k31_dcp_pack_q_pad,
                            q_abs_c, q_b_c, d_dcp_q_pad, mc, H_loc, h_max, kMlaQkHead);
                        e->cur_launches++;
                        if (!check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_dcp_q_pad, d_dcp_q_all, q_loc_b, e->stream),
                                           "k31_dcp_q_ag")) {
                            return false;
                        }
                        e->cur_launches++;
                        for (uint32_t p = 0u; p < dcp_size; ++p) {
                            const uint32_t owner_r = grp_base + p;
                            const float* q_owner = d_dcp_q_all + static_cast<size_t>(owner_r) * mc * h_max * (kMlaKvLora + kMlaQkRope);
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(h_max, mc), dim3(128u), 0u, use_pdl,
                                k_k31_dcp_mla_sdpa_part,
                                q_owner,
                                static_cast<const __nv_bfloat16*>(L.d_c_kv_bf16),
                                static_cast<const uint8_t*>(L.d_c_kv_fp8),
                                static_cast<const float*>(L.d_c_kv_scale),
                                static_cast<const __nv_bfloat16*>(L.d_k_pe_bf16),
                                d_dcp_pkt_loc, mc, h_max, kv_local_cap,
                                start_pos + m0, mla_scale, sp_dev, dcp_rank, dcp_size);
                            e->cur_launches++;
                            if (!check_roce_rc(e, be_roce_allgather_fp8(e->roce, d_dcp_pkt_loc, d_dcp_pkt_all, pkt_b, e->stream),
                                               "k31_dcp_lse_ag")) {
                                return false;
                            }
                            e->cur_launches++;
                            if (p == dcp_rank) {
                                const float* pkt_grp = d_dcp_pkt_all + static_cast<size_t>(grp_base) * mc * h_max * 514ULL;
                                bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3(H_loc, mc), dim3(128u), 0u, use_pdl,
                                    k_k31_dcp_online_lse_merge,
                                    pkt_grp, lat_c, mc, H_loc, h_max, dcp_size);
                                e->cur_launches++;
                            }
                        }
                    }
                } else if (M <= 16u) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(kMlaSplitK, H_loc, M), dim3(128u), 0u, use_pdl,
                        k_k31_mla_sdpa_dsa_splitk,
                        static_cast<const float*>(d_mla_q_abs), static_cast<const float*>(d_mla_q_b),
                        static_cast<const __nv_bfloat16*>(L.d_c_kv_bf16),
                        static_cast<const uint8_t*>(L.d_c_kv_fp8),
                        static_cast<const float*>(L.d_c_kv_scale),
                        static_cast<const __nv_bfloat16*>(L.d_k_pe_bf16), topk_ptr,
                        d_mla_sp_o, d_mla_sp_m, d_mla_sp_l,
                        M, H_loc, kMlaSplitK, start_pos, dsa_topk, dsa_sparse_thresh, mla_scale, d_start_pos, kMlaQkHead);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(H_loc, M), dim3(128u), 0u, use_pdl,
                        k_k31_mla_sdpa_dsa_splitk_reduce,
                        static_cast<const float*>(d_mla_sp_o), static_cast<const float*>(d_mla_sp_m),
                        static_cast<const float*>(d_mla_sp_l), d_mla_attn_lat, M, H_loc, kMlaSplitK);
                    e->cur_launches += 2u;
                } else {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(H_loc, M), dim3(128u), 0u, use_pdl,
                        k_k31_mla_sdpa_dsa,
                        static_cast<const float*>(d_mla_q_abs), static_cast<const float*>(d_mla_q_b),
                        static_cast<const __nv_bfloat16*>(L.d_c_kv_bf16),
                        static_cast<const uint8_t*>(L.d_c_kv_fp8),
                        static_cast<const float*>(L.d_c_kv_scale),
                        static_cast<const __nv_bfloat16*>(L.d_k_pe_bf16), topk_ptr,
                        d_mla_attn_lat, M, H_loc, start_pos, dsa_topk, dsa_sparse_thresh, mla_scale, d_start_pos, kMlaQkHead);
                    e->cur_launches++;
                }

                /* V-Unembed + PER-ELEMENT Sigmoid Output Gate -> o_proj -> AllReduce */
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(H_loc, M), dim3(128u), 0u, use_pdl,
                    k_k31_mla_v_unembed_elem_gate,
                    static_cast<const float*>(d_mla_attn_lat),
                    static_cast<const __nv_bfloat16*>(L.d_w_vc_bf16),
                    L.mla_g_proj.valid() ? static_cast<const float*>(d_mla_g) : static_cast<const float*>(nullptr),
                    d_mla_o_heads, M, H_loc);
                e->cur_launches++;

                e->prof_mark(be_engine::PB_QKV);
                k31_invalidate_fp8_x(e);
                k31_rt_linear(e, L.mla_o_proj, d_mla_o_heads, e->d_o, M, true);
                if (!k31_allreduce_f32(e, e->d_o, static_cast<size_t>(M) * H, "k31_dsa_o_ar")) return false;
            }

            /* Pre-MLP Block-AttnRes (fused residual update: fresh block if do_push, else prefix + e->d_o!) + post_attention_layernorm */
            e->prof_mark(be_engine::PB_NORM_HC);
            if (do_push) {
                run_attn_res_step(e->d_o, nullptr, d_res_prefix, L.d_mlp_res_cw, L.d_post_attn_norm, e->d_norm, nvb, 0u);
            } else {
                run_attn_res_step(d_res_prefix, e->d_o, d_res_prefix, L.d_mlp_res_cw, L.d_post_attn_norm, e->d_norm, nvb, 0u);
            }
            k31_invalidate_fp8_x(e);

            /* ---- MLP / LatentMoE Block ---- */
            e->prof_mark(be_engine::PB_MOE_MLP);
            if (!L.is_moe) {
                /* L0 Dense SiTU MLP (I=33792) */
                if (M <= 16u && L.dense_exl3_same_su && situ_beta == 1.0f && situ_linear_beta <= 0.0f &&
                    L.dense_gate.kind == K31Linear::KIND_BE && L.dense_up.kind == K31Linear::KIND_BE &&
                    L.dense_gate.be.kind == MAT_EXL3 && L.dense_up.be.kind == MAT_EXL3 &&
                    L.dense_gate.be.bits == L.dense_up.be.bits &&
                    L.dense_gate.be.exl3_variant == L.dense_up.be.exl3_variant &&
                    L.dense_gate.be.exl3_n_pad == L.dense_up.be.exl3_n_pad &&
                    e->d_xhad != nullptr) {
                    bloodengine::spark::exl3::launch_exl3_fwht128_scale(
                        e->d_norm, L.dense_gate.be.d_exl3_su, e->d_xhad, M, L.dense_gate.be.K,
                        1.0f, true, e->stream, frontier_pdl_enabled(), L.dense_gate.be.K, L.dense_gate.be.K);
                    bloodengine::spark::exl3::launch_exl3_fused_gu_swiglu(
                        reinterpret_cast<const uint16_t*>(L.dense_gate.be.d_w), L.dense_gate.be.d_exl3_sv,
                        reinterpret_cast<const uint16_t*>(L.dense_up.be.d_w),   L.dense_up.be.d_exl3_sv,
                        e->d_xhad, e->d_act, M, L.dense_gate.be.exl3_n_pad, L.dense_gate.be.K,
                        L.dense_gate.be.bits, L.dense_gate.be.exl3_variant,
                        0u, 0.0f, e->stream, frontier_pdl_enabled(), L.dense_gate.be.N);
                    e->cur_launches += 2u;
                } else {
                    k31_rt_linear(e, L.dense_gate, e->d_norm, e->d_gate, M, true);
                    k31_rt_linear(e, L.dense_up,   e->d_norm, e->d_up,   M, true);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((dense_inter_loc + 255u) / 256u, M), dim3(256u), 0u, use_pdl,
                        k_k31_situ_glu,
                        static_cast<const float*>(e->d_gate), static_cast<const float*>(e->d_up),
                        e->d_act, M, dense_inter_loc, situ_beta, situ_linear_beta);
                    e->cur_launches++;
                }
                k31_invalidate_fp8_x(e);
                k31_rt_linear(e, L.dense_down, e->d_act, e->d_down, M, true);
                if (!k31_allreduce_f32(e, e->d_down, static_cast<size_t>(M) * H, "k31_dense_ar")) return false;
            } else {
                /* L1..92 LatentMoE */
                const bool has_lat = L.moe_lat_down.valid() && L.moe_lat_up.valid();
                const float* exp_in = e->d_norm;
                float* exp_out      = has_lat ? d_lat_out : e->d_down;
                const uint32_t exp_dim = has_lat ? moe_latent_dim : H;
                const bool overlap_lat_shared =
                    !graph_mode && (M <= 16u) &&
                    (L.moe_kind == MOE_RAGGED) && L.ragged_moe.strata_offloaded &&
                    strata_active && strata_pool;

                if (has_lat) {
                    if (!overlap_lat_shared) {
                        k31_rt_linear(e, L.moe_lat_down, e->d_norm, d_lat_in, M, true);
                    }
                    exp_in = d_lat_in;
                }

                if (L.moe_kind == MOE_RAGGED) {
                    run_ragged_jangt_moe(e, L, e->d_norm, exp_in, exp_out, M, graph_mode,
                                         li, nvb, has_lat, overlap_lat_shared);
                } else if (L.moe_kind == MOE_3D) {
                    if (L.moe_gate.kind == MOE3D_EXL3 || L.moe_up.kind == MOE3D_EXL3 || L.moe_down.kind == MOE3D_EXL3) {
                        if (M <= 16u) {
                            if (!graph_mode) {
                                const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
                                if (need_lg > e->moe_grp_logits_cap) {
                                    destroy_bb_graphs();
                                    spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u);
                                }
                                const uint32_t k_rot = std::max(exp_dim, L.moe_gate.eff_exl3_k_pad());
                                const uint32_t i_rot = std::max(L.moe_gate.N, L.moe_gate.eff_exl3_n_pad());
                                frontier_ensure_moe3d_scratch(
                                    e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                                    M, moe_top_k, k_rot, i_rot, true, true, true, (L.moe_gate.kind != L.moe_up.kind));
                                moe3d_ensure_coop_scratch(moe_sc, M, moe_top_k, k_rot, i_rot, exp_dim);
                            }
                            k31_rt_linear(e, L.moe_router, e->d_norm, e->d_moe_grp_logits, M, true);
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(M), dim3(256u), 0u, use_pdl,
                                k_k31_moe_router_sigmoid_bias,
                                static_cast<const float*>(e->d_moe_grp_logits),
                                static_cast<const float*>(L.d_expert_bias),
                                moe_sc.d_top_ids, moe_sc.d_top_w,
                                M, moe_num_experts, moe_top_k, moe_route_scale, 1u);
                            launch_moe3d_forward_m1_16(
                                L.moe_gate, L.moe_up, L.moe_down,
                                exp_in, nullptr, nullptr, exp_out, moe_sc,
                                M, moe_num_experts, moe_top_k,
                                ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, moe_route_scale,
                                ACT_SITU, Moe3DSitu{situ_beta, situ_linear_beta}, ep_start, ep_end, /*pre_routed=*/true,
                                /*enable_pdl=*/frontier_pdl_enabled(), e->stream);
                            e->cur_launches += (M >= 2u) ? 7u : 5u;
                        } else {
                            run_k31_exl3_moe_prefill(e, L, e->d_norm, exp_in, exp_out, M);
                        }
                    } else {
                        run_moe3d_forward(
                            e, L.moe_router.be, L.d_expert_bias,
                            L.moe_gate, L.moe_up, L.moe_down,
                            exp_in, e->d_norm, exp_out,
                            moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                            M, moe_num_experts, moe_top_k,
                            ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, moe_route_scale,
                            ACT_SITU, Moe3DSitu{situ_beta, situ_linear_beta}, ep_start, ep_end);
                    }
                } else {
                    /* MOE_BF16 with exact SiTU-GLU */
                    if (!graph_mode) {
                        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
                        spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u);
                        frontier_ensure_moe3d_scratch(
                            e, moe_sc, moe_cap_rg, moe_cap_ru, moe_cap_act, moe_cap_ar, moe_cap_ut, moe_cap_ids,
                            M, moe_top_k, exp_dim, L.moe_gate_bf16.N, false, false, false, false);
                    }
                    k31_run_linear(e, L.moe_router, e->d_norm, e->d_moe_grp_logits, M, true);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(M), dim3(256u), 0u, use_pdl,
                        k_k31_moe_router_sigmoid_bias,
                        static_cast<const float*>(e->d_moe_grp_logits),
                        static_cast<const float*>(L.d_expert_bias),
                        moe_sc.d_top_ids, moe_sc.d_top_w,
                        M, moe_num_experts, moe_top_k, moe_route_scale, 1u);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((L.moe_gate_bf16.N + 3u) / 4u, M * moe_top_k), dim3(128u), 0u, use_pdl,
                        k_k31rt_bf16_moe_gu_situ,
                        static_cast<const __nv_bfloat16*>(L.moe_gate_bf16.d_w),
                        static_cast<const __nv_bfloat16*>(L.moe_up_bf16.d_w),
                        static_cast<const int32_t*>(moe_sc.d_top_ids), exp_in, moe_sc.d_act,
                        M, moe_top_k, L.moe_gate_bf16.E, L.moe_gate_bf16.N, L.moe_gate_bf16.K,
                        L.moe_gate_bf16.eff_stride_n(), L.moe_gate_bf16.row_offset,
                        L.moe_up_bf16.eff_stride_n(), L.moe_up_bf16.row_offset,
                        situ_beta, situ_linear_beta, ep_start, ep_end);
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((exp_dim + 3u) / 4u, M), dim3(128u), 0u, use_pdl,
                        k_k31rt_bf16_moe_down_combine,
                        static_cast<const __nv_bfloat16*>(L.moe_down_bf16.d_w),
                        static_cast<const int32_t*>(moe_sc.d_top_ids),
                        static_cast<const float*>(moe_sc.d_top_w),
                        static_cast<const float*>(moe_sc.d_act), exp_out,
                        M, moe_top_k, L.moe_down_bf16.E, exp_dim, L.moe_down_bf16.K, ep_start, ep_end);
                    e->cur_launches += 3u;
                }

                if (has_lat) {
                    /* EP AllReduce on latent [M, 3584] -> routed_expert_norm -> col-sharded routed_expert_up_proj */
                    if (!k31_allreduce_f32(e, d_lat_out, static_cast<size_t>(M) * moe_latent_dim, "k31_moe_lat_ar")) return false;
                    if (L.d_routed_norm != nullptr) {
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(M), dim3(256u), 0u, use_pdl,
                            k_eng_rmsnorm_rows,
                            static_cast<const float*>(d_lat_out), static_cast<const float*>(L.d_routed_norm),
                            d_lat_out, M, moe_latent_dim, rms_eps, 0u);
                        e->cur_launches++;
                    }
                    const float* up_src = d_lat_out;
                    if (moe_up_cloc < moe_latent_dim) {
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3((moe_up_cloc + 255u) / 256u, M), dim3(256u), 0u, use_pdl,
                            k_k31rt_slice_cols_f32,
                            static_cast<const float*>(d_lat_out), d_lat_up_in, M, moe_latent_dim, moe_up_c0, moe_up_cloc);
                        e->cur_launches++;
                        up_src = d_lat_up_in;
                    }
                    k31_invalidate_fp8_x(e);
                    k31_rt_linear(e, L.moe_lat_up, up_src, e->d_down, M, true);
                }

                /* Shared Experts (2x I=3072 -> I=6144, Q6/BeMatrix, SiTU) summed locally into e->d_down */
                if (L.has_shared) {
                    if (!overlap_lat_shared) {
                        run_shared_experts_to_o(e, L, e->d_norm, M, use_pdl);
                    }
                    const size_t tot_h = static_cast<size_t>(M) * H;
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(static_cast<unsigned>((tot_h + 255ULL) / 256ULL)), dim3(256u), 0u, use_pdl,
                        k_eng_add_f32, e->d_down, static_cast<const float*>(e->d_o), tot_h);
                    e->cur_launches++;
                }

                /* ONE Fused AllReduce for col-sharded routed_expert_up_proj + TP-sharded shared_experts! */
                if (!k31_allreduce_f32(e, e->d_down, static_cast<size_t>(M) * H, "k31_moe_out_ar")) return false;
            }
            prev_has_mlp = true;
        }

        /* 3. Final Output Block-AttnRes -> ALWAYS writes pre-norm final hidden states to e->d_x [M, H]!
         *    (Guarantees spark_engine.cu verify path can apply e->d_final_norm + run_lm_head_argmax directly.) */
        e->prof_mark(be_engine::PB_NORM_HC);
        run_attn_res_step(d_res_prefix, prev_has_mlp ? e->d_down : nullptr, nullptr,
                          d_out_res_cw, nullptr, e->d_x, nvb, 0u);
        if (df2_loaded) {
            for (uint32_t t = 0u; t < static_cast<uint32_t>(df2_tap_layers.size()); ++t) {
                if (df2_tap_layers[t] == num_layers - 1u) {
                    const size_t tot_h = static_cast<size_t>(M) * H;
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(static_cast<unsigned>((tot_h + 255ULL) / 256ULL)), dim3(256u), 0u, use_pdl,
                        k_k31_df2_capture_tap,
                        static_cast<const float*>(e->d_x), d_df2_taps, M, H, t, df2_fc_c0, df2_fc_k_loc);
                    e->cur_launches++;
                }
            }
            df2_last_tap_M = M;
        }
        k31_invalidate_fp8_x(e);

        /* 4. Final RMSNorm + LM Head Argmax on last row when requested */
        if (compute_logits) {
            const float* last_x = e->d_x + static_cast<size_t>(M - 1u) * H;
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(1u), dim3(256u), 0u, use_pdl,
                k_eng_rmsnorm_rows,
                last_x, static_cast<const float*>(e->d_final_norm), e->d_norm, 1u, H, rms_eps, 0u);
            e->cur_launches++;
            e->prof_mark(be_engine::PB_LM_HEAD);
            run_lm_head_argmax(e, e->d_norm, 1u);
        }
        e->prof_mark(be_engine::PB_NONE);
        return true;
    }

    bool forward_rows(be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M,
                      uint32_t start_pos, const int32_t* d_start_pos, bool compute_logits)
    {
        using namespace bloodengine::spark::kimi31_rt;
        if (!e || !loaded || !d_ids || M == 0u) return false;
        if (M > graph_scratch_rows) {
            destroy_bb_graphs();
            destroy_df2_commit_graphs();
            if (e->graph_ready) {
                cudaGraphExecDestroy(e->decode_exec);
                cudaGraphDestroy(e->decode_graph);
                e->graph_ready = false;
            }
            graph_scratch_rows = M;
        }

        /* Zero-Replay Fast Path for KDA SpecDec Rollback */
        if (!compute_logits && d_start_pos == nullptr && step_snap_restored && step_snap_valid &&
            d_step_snap != nullptr && h_ids != nullptr &&
            start_pos == step_snap_pos && M >= 1u && M < step_snap_M) {
            bool ids_match = true;
            for (uint32_t i = 0u; i < M; ++i) {
                if (h_ids[i] != step_snap_ids[i]) { ids_match = false; break; }
            }
            if (ids_match) {
                const bool applied = apply_step_snap(e, M - 1u);
                if (df2_loaded && applied) df2_last_tap_M = M;
                step_snap_valid = step_snap_restored = step_snap_armed = false;
                return applied;
            }
        }

        const bool rec_snap = (step_snap_armed && !compute_logits && d_start_pos == nullptr && M >= 2u &&
                               M <= kStepSnapMax + 1u && d_step_snap != nullptr);
        auto finish_snap = [&](bool ok) {
            if (ok && rec_snap && step_snap_armed && h_ids != nullptr) {
                step_snap_pos = start_pos;
                step_snap_M   = M;
                for (uint32_t i = 0u; i < M; ++i) step_snap_ids[i] = h_ids[i];
                step_snap_valid    = true;
                step_snap_restored = false;
                step_snap_armed    = false;
            } else {
                step_snap_valid = step_snap_restored = step_snap_armed = false;
            }
            return ok;
        };

        if (compute_logits) ensure_kimi31_cert_head(e);
        const char* ng_env = std::getenv("BE_K31_NO_GRAPH");
        const bool graph_allowed = (e->opts.use_cuda_graph != 0) && !e->prof_enabled && !strata_active && (dcp_size <= 1u) &&
                                   !(ng_env && ng_env[0] == '1') &&
                                   (d_start_pos == nullptr) && (M >= 1u && M <= kK31MaxGraphM) &&
                                   (d_graph_pos != nullptr) && (h_k31_pin != nullptr);

        if (graph_allowed) {
            const int lg = !compute_logits ? 0 : (e->need_all_logits ? 2 : 1);
            const int sn = rec_snap ? 1 : 0;
            const uint8_t cur_ch = (lg == 1 && e->cert_head_ready) ? 1u : 0u;
            const uint32_t min_hits = ((M == 1u && lg >= 1) || (M >= 2u && lg == 0)) ? 1u : 5u;
            if (bb_graph_ready[M][lg][sn] &&
                (bb_graph_ids_ptr[M][lg][sn] != d_ids || bb_graph_cert_head[M][lg][sn] != cur_ch)) {
                cudaGraphExecDestroy(bb_execs[M][lg][sn]); bb_execs[M][lg][sn] = nullptr;
                cudaGraphDestroy(bb_graphs[M][lg][sn]);    bb_graphs[M][lg][sn] = nullptr;
                bb_graph_ready[M][lg][sn]     = false;
                bb_graph_hits[M][lg][sn]      = 0u;
                bb_graph_ids_ptr[M][lg][sn]   = nullptr;
                bb_graph_cert_head[M][lg][sn] = 0u;
            }
            if (!bb_graph_ready[M][lg][sn] && bb_graph_hits[M][lg][sn] < min_hits) {
                if (!prealloc_bb_graph_scratch(e)) {
                    return finish_snap(forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false, rec_snap));
                }
                h_k31_pin[0] = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_k31_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                const bool ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true, rec_snap);
                if (ok) ++bb_graph_hits[M][lg][sn];
                return finish_snap(ok);
            }
            if (!bb_graph_ready[M][lg][sn]) {
                if (!prealloc_bb_graph_scratch(e)) {
                    return finish_snap(forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false, rec_snap));
                }
                h_k31_pin[0] = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_k31_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                cudaStreamSynchronize(e->stream);
                const uint64_t l0 = e->cur_launches;
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool cap_ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true, rec_snap);
                    cudaGraph_t g = nullptr;
                    if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && g != nullptr) {
                        if (cap_ok && cudaGraphInstantiate(&bb_execs[M][lg][sn], g, nullptr, nullptr, 0) == cudaSuccess) {
                            bb_graphs[M][lg][sn]         = g;
                            bb_graph_launches[M][lg][sn] = e->cur_launches - l0;
                            bb_graph_ids_ptr[M][lg][sn]   = d_ids;
                            bb_graph_cert_head[M][lg][sn] = cur_ch;
                            bb_graph_ready[M][lg][sn]     = true;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
                e->cur_launches = l0;
                if (bb_graph_ready[M][lg][sn]) {
                    cudaGraphLaunch(bb_execs[M][lg][sn], e->stream);
                    e->cur_launches += bb_graph_launches[M][lg][sn];
                    if (df2_loaded) df2_last_tap_M = M;
                    k31_invalidate_fp8_x(e);
                    return finish_snap(true);
                }
                return finish_snap(forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true, rec_snap));
            }
            h_k31_pin[0] = static_cast<int32_t>(start_pos);
            cudaMemcpyAsync(d_graph_pos, h_k31_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            cudaGraphLaunch(bb_execs[M][lg][sn], e->stream);
            e->cur_launches += bb_graph_launches[M][lg][sn];
            if (df2_loaded) df2_last_tap_M = M;
            k31_invalidate_fp8_x(e);
            return finish_snap(true);
        }

        return finish_snap(forward_rows_body(e, d_ids, M, start_pos, d_start_pos, compute_logits, false, rec_snap));
    }

    /* ========================================================================
     * Native DFlash2 MLA Drafter: Commit Taps (Graphed M=1..16) & Propose
     * ======================================================================== */

    bool dflash_commit_taps_chunk(be_engine* e, uint32_t row_off, uint32_t cur_pos,
                                  const int32_t* d_pos_p, uint32_t n)
    {
        using namespace bloodengine::spark::kimi31;
        using namespace bloodengine::spark::kimi31_rt;
        const float* src = d_df2_taps + static_cast<size_t>(row_off) * df2_fc_k_loc;

        k31_invalidate_fp8_x(e);
        k31_rt_linear(e, df2_fc, src, d_df2_ctx, n, false);
        if (df2_fc_sharded) {
            if (!k31_allreduce_f32(e, d_df2_ctx, static_cast<size_t>(n) * H, "k31_df2_fc_ar")) return false;
        }
        k_eng_rmsnorm_rows<<<n, 256, 0, e->stream>>>(d_df2_ctx, d_df2_hidden_norm, d_df2_ctx, n, H, df2_rms_eps, 0u);
        e->cur_launches++;
        k31_invalidate_fp8_x(e);

        for (uint32_t li = 0u; li < df2_num_layers; ++li) {
            Df2Layer& dl = df2_layers[li];
            k31_run_linear(e, dl.kv_a_proj, d_df2_ctx, d_df2_kv_a, n, false);
            k_eng_rmsnorm_strided<<<n, 256, 0, e->stream>>>(
                d_df2_kv_a, dl.d_kv_a_norm, d_df2_c_kv, n, kMlaKvLora, kMlaKvLora + kMlaQkRope, df2_rms_eps);
            k_k31_df2_rope_interleaved<<<dim3(1u, n), 128, 0, e->stream>>>(
                d_df2_kv_a, d_df2_inv_freq, n, 1u, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope, cur_pos, d_pos_p);
            k_k31_mla_kv_write_bf16<<<dim3(1u, n), 256, 0, e->stream>>>(
                d_df2_c_kv, d_df2_kv_a + kMlaKvLora,
                dl.d_ring_c_kv, dl.d_ring_k_pe,
                n, cur_pos, df2_swa_window, d_pos_p, kMlaKvLora, kMlaKvLora + kMlaQkRope);
            e->cur_launches += 3u;
        }
        return true;
    }

    void dflash_commit_taps(be_engine* e, uint32_t start_pos, uint32_t M) {
        using namespace bloodengine::spark::kimi31;
        using namespace bloodengine::spark::kimi31_rt;
        if (!e || !df2_loaded || M == 0u || !d_df2_taps) return;
        if (M > df2_last_tap_M) M = df2_last_tap_M;
        if (M == 0u) return;

        uint32_t tap_off = 0u;
        if (M > df2_swa_window) {
            const uint32_t drop = M - df2_swa_window;
            tap_off   += drop;
            start_pos += drop;
            M          = df2_swa_window;
        }

        const char* ng_env = std::getenv("BE_K31_NO_GRAPH");
        const bool graph_allowed = (e->opts.use_cuda_graph != 0) && !e->prof_enabled &&
                                   !(ng_env && ng_env[0] == '1') &&
                                   (tap_off == 0u) && (M >= 1u && M <= kK31MaxGraphM) &&
                                   (M <= kDf2CommitChunk) &&
                                   (d_df2_commit_pos != nullptr) && (h_k31_pin != nullptr);

        if (graph_allowed) {
            if (df2_commit_ready[M] && df2_commit_taps_ptr[M] != d_df2_taps) {
                cudaGraphExecDestroy(df2_commit_execs[M]); df2_commit_execs[M] = nullptr;
                cudaGraphDestroy(df2_commit_graphs[M]);    df2_commit_graphs[M] = nullptr;
                df2_commit_launches[M] = 0u;
                df2_commit_taps_ptr[M] = nullptr;
                df2_commit_warm[M]     = false;
                df2_commit_ready[M]    = false;
            }
            h_k31_pin[32] = static_cast<int32_t>(start_pos);
            cudaMemcpyAsync(d_df2_commit_pos, &h_k31_pin[32], sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            if (!df2_commit_warm[M]) {
                if (!dflash_commit_taps_chunk(e, 0u, 0u, d_df2_commit_pos, M)) return;
                df2_commit_warm[M] = true;
            } else if (!df2_commit_ready[M]) {
                cudaStreamSynchronize(e->stream);
                const uint64_t l0 = e->cur_launches;
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool cap_ok = dflash_commit_taps_chunk(e, 0u, 0u, d_df2_commit_pos, M);
                    cudaGraph_t g = nullptr;
                    if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && g != nullptr) {
                        if (cap_ok && cudaGraphInstantiate(&df2_commit_execs[M], g, nullptr, nullptr, 0) == cudaSuccess) {
                            df2_commit_graphs[M]   = g;
                            df2_commit_launches[M] = e->cur_launches - l0;
                            df2_commit_taps_ptr[M] = d_df2_taps;
                            df2_commit_ready[M]    = true;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
                e->cur_launches = l0;
                if (df2_commit_ready[M]) {
                    cudaGraphLaunch(df2_commit_execs[M], e->stream);
                    e->cur_launches += df2_commit_launches[M];
                } else if (!dflash_commit_taps_chunk(e, 0u, 0u, d_df2_commit_pos, M)) {
                    return;
                }
            } else {
                cudaGraphLaunch(df2_commit_execs[M], e->stream);
                e->cur_launches += df2_commit_launches[M];
            }
            df2_kv_len = start_pos + M;
            k31_invalidate_fp8_x(e);
            return;
        }

        for (uint32_t off = 0u; off < M; off += kDf2CommitChunk) {
            const uint32_t n = std::min(kDf2CommitChunk, M - off);
            if (!dflash_commit_taps_chunk(e, tap_off + off, start_pos + off, nullptr, n)) return;
        }
        df2_kv_len = start_pos + M;
        k31_invalidate_fp8_x(e);
    }

    bool dflash_propose_pass(
        be_engine* e, const int32_t* pfx_ids, uint32_t prefix_len, uint32_t n_pred,
        uint32_t pos, uint32_t kv_len, std::vector<int32_t>& out_draft)
    {
        using namespace bloodengine::spark::kimi31;
        using namespace bloodengine::spark::kimi31_rt;
        if (!e || !df2_loaded || prefix_len == 0u || n_pred == 0u) return false;

        const uint32_t B = prefix_len + n_pred; /* [pfx_ids[0..prefix_len-1], mask_tok x n_pred] */
        if (B > kDf2MaxB || (1u + B) > 16u) return false;

        for (uint32_t r = 0u; r < prefix_len; ++r) h_k31_pin[1u + r] = pfx_ids[r];
        for (uint32_t r = prefix_len; r < B; ++r)  h_k31_pin[1u + r] = df2_mask_tok;
        cudaMemcpyAsync(d_df2_ids,      &h_k31_pin[1],          static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(d_df2_prev_tok, &h_k31_pin[prefix_len], sizeof(int32_t),                          cudaMemcpyHostToDevice, e->stream);

        /* 1. Shared Target Embedding + First Layer input_layernorm */
        if (!k31_embed_lookup(e, d_df2_ids, d_df2_h, B, H, embed_sharded, embed_row_start, embed_row_count)) return false;
        k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(d_df2_h, df2_layers[0].d_in_norm, d_df2_x, B, H, df2_rms_eps, 0u);
        e->cur_launches++;
        k31_invalidate_fp8_x(e);

        /* 2. 5-Layer MLA + Dynamic Grouped Conv + SwiGLU Draft Forward */
        for (uint32_t li = 0u; li < df2_num_layers; ++li) {
            Df2Layer& dl = df2_layers[li];

            const float* attn_in = d_df2_x;
            if (dl.d_attn_conv_base && dl.attn_conv_proj.valid() && df2_conv_k > 0u) {
                k31_run_linear(e, dl.attn_conv_proj, d_df2_x, d_df2_delta, B, false);
                k_k31_df2_grouped_conv0<<<dim3((H + 255u) / 256u, B), 256, 0, e->stream>>>(
                    d_df2_x, d_df2_delta, dl.d_attn_conv_base, d_df2_prep, B, H, df2_conv_k, df2_conv_g);
                e->cur_launches++;
                attn_in = d_df2_prep;
            }

            k31_invalidate_fp8_x(e);
            k31_run_linear(e, dl.q_a_proj,  attn_in, d_df2_q_a,  B, false);
            k31_run_linear(e, dl.kv_a_proj, attn_in, d_df2_kv_a, B, false);
            k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(d_df2_q_a, dl.d_q_a_norm, d_df2_q_a, B, df2_q_lora, df2_rms_eps, 0u);
            k_eng_rmsnorm_strided<<<B, 256, 0, e->stream>>>(
                d_df2_kv_a, dl.d_kv_a_norm, d_df2_c_kv, B, kMlaKvLora, kMlaKvLora + kMlaQkRope, df2_rms_eps);
            e->cur_launches += 2u;

            k31_invalidate_fp8_x(e);
            k31_run_linear(e, dl.q_b_proj, d_df2_q_a, d_df2_q_b, B, false);

            /* YaRN Interleaved RoPE on trailing-64 of q_b & blk k_pe */
            k_k31_df2_rope_interleaved<<<dim3((df2_h_loc + 3u) / 4u, B), 128, 0, e->stream>>>(
                d_df2_q_b, d_df2_inv_freq, B, df2_h_loc, kMlaQkHead, kMlaQkNope, kMlaQkRope, pos, nullptr);
            k_k31_df2_rope_interleaved<<<dim3(1u, B), 128, 0, e->stream>>>(
                d_df2_kv_a, d_df2_inv_freq, B, 1u, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope, pos, nullptr);
            k_k31rt_slice_cols_f32<<<dim3(1u, B), 64, 0, e->stream>>>(
                d_df2_kv_a, d_df2_blk_kpe, B, kMlaKvLora + kMlaQkRope, kMlaKvLora, kMlaQkRope);

            /* Absorbed Q + Non-Destructive Bidirectional Block & SWA-1024 Ring SDPA + V-Unembed */
            k_k31_mla_q_absorb<<<dim3(4u, df2_h_loc, (B + 3u) / 4u), 128, 0, e->stream>>>(
                d_df2_q_b, dl.d_w_kc_bf16, d_df2_q_abs, B, df2_h_loc, kMlaQkHead);
            k_k31_df2_mla_swa_sdpa<<<dim3(df2_h_loc, B), 128, 0, e->stream>>>(
                d_df2_q_abs, d_df2_q_b, dl.d_ring_c_kv, dl.d_ring_k_pe,
                d_df2_c_kv, d_df2_blk_kpe, d_df2_attn_lat,
                B, df2_h_loc, kv_len, df2_swa_window, df2_mla_scale, nullptr);
            k_k31_mla_v_unembed_elem_gate<<<dim3(df2_h_loc, B), 128, 0, e->stream>>>(
                d_df2_attn_lat, dl.d_w_vc_bf16, nullptr, d_df2_q_abs, B, df2_h_loc);
            e->cur_launches += 6u;

            k31_invalidate_fp8_x(e);
            k31_rt_linear(e, dl.o_proj, d_df2_q_abs, d_df2_y, B, false);
            if (!k31_allreduce_f32(e, d_df2_y, static_cast<size_t>(B) * H, "k31_df2_o_ar")) return false;

            k_k31_df2_grouped_conv1_add_rmsnorm<<<B, 256, 0, e->stream>>>(
                d_df2_h, d_df2_y,
                dl.d_attn_conv_base ? d_df2_delta : nullptr, dl.d_attn_conv_base,
                dl.d_post_attn_norm, d_df2_x, B, H, df2_conv_k, df2_conv_g, df2_rms_eps);
            e->cur_launches++;

            const float* mlp_in = d_df2_x;
            if (dl.d_mlp_conv_base && dl.mlp_conv_proj.valid() && df2_conv_k > 0u) {
                k31_invalidate_fp8_x(e);
                k31_run_linear(e, dl.mlp_conv_proj, d_df2_x, d_df2_delta, B, false);
                k_k31_df2_grouped_conv0<<<dim3((H + 255u) / 256u, B), 256, 0, e->stream>>>(
                    d_df2_x, d_df2_delta, dl.d_mlp_conv_base, d_df2_prep, B, H, df2_conv_k, df2_conv_g);
                e->cur_launches++;
                mlp_in = d_df2_prep;
            }

            /* Standard SwiGLU MLP (hidden_act = "silu" in dflash2/config.json) */
            k31_invalidate_fp8_x(e);
            if (B <= 16u && dl.mlp_exl3_same_su &&
                dl.gate_proj.kind == K31Linear::KIND_BE && dl.up_proj.kind == K31Linear::KIND_BE &&
                dl.gate_proj.be.kind == MAT_EXL3 && dl.up_proj.be.kind == MAT_EXL3 &&
                dl.gate_proj.be.bits == dl.up_proj.be.bits &&
                dl.gate_proj.be.exl3_variant == dl.up_proj.be.exl3_variant &&
                dl.gate_proj.be.exl3_n_pad == dl.up_proj.be.exl3_n_pad &&
                e->d_xhad != nullptr) {
                bloodengine::spark::exl3::launch_exl3_fwht128_scale(
                    mlp_in, dl.gate_proj.be.d_exl3_su, e->d_xhad, B, dl.gate_proj.be.K,
                    1.0f, true, e->stream, frontier_pdl_enabled(), dl.gate_proj.be.K, dl.gate_proj.be.K);
                bloodengine::spark::exl3::launch_exl3_fused_gu_swiglu(
                    reinterpret_cast<const uint16_t*>(dl.gate_proj.be.d_w), dl.gate_proj.be.d_exl3_sv,
                    reinterpret_cast<const uint16_t*>(dl.up_proj.be.d_w),   dl.up_proj.be.d_exl3_sv,
                    e->d_xhad, d_df2_act, B, dl.gate_proj.be.exl3_n_pad, dl.gate_proj.be.K,
                    dl.gate_proj.be.bits, dl.gate_proj.be.exl3_variant,
                    0u, 0.0f, e->stream, frontier_pdl_enabled(), dl.gate_proj.be.N);
                e->cur_launches += 2u;
            } else {
                k31_rt_linear(e, dl.gate_proj, mlp_in, d_df2_gate, B, false);
                k31_rt_linear(e, dl.up_proj,   mlp_in, d_df2_up,   B, false);
                const size_t mid_el = static_cast<size_t>(B) * df2_inter_loc;
                k_eng_mlp_act_f32<<<static_cast<unsigned>((mid_el + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    d_df2_gate, d_df2_up, d_df2_act, mid_el, 0u, 0.0f);
                e->cur_launches++;
            }
            k31_invalidate_fp8_x(e);
            k31_rt_linear(e, dl.down_proj, d_df2_act, d_df2_y, B, false);
            if (!k31_allreduce_f32(e, d_df2_y, static_cast<size_t>(B) * H, "k31_df2_mlp_ar")) return false;

            const float* next_nw = (li + 1u == df2_num_layers) ? d_df2_final_norm : df2_layers[li + 1u].d_in_norm;
            k_k31_df2_grouped_conv1_add_rmsnorm<<<B, 256, 0, e->stream>>>(
                d_df2_h, d_df2_y,
                dl.d_mlp_conv_base ? d_df2_delta : nullptr, dl.d_mlp_conv_base,
                next_nw, d_df2_x, B, H, df2_conv_k, df2_conv_g, df2_rms_eps);
            e->cur_launches++;
        }

        /* 3. Predict draft slots from rows [prefix_len .. prefix_len + n_pred - 1] via Shared LM Head +
         *    Top-32 TP AllGather + 256-Rank CP-Trilinear Markov Candidate Selector (1 RoCE op total!) */
        const float* pred_x = d_df2_x + static_cast<size_t>(prefix_len) * H;
        k31_invalidate_fp8_x(e);
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        run_linear(e, head, pred_x, d_df2_logits, n_pred, false);
        const char* no_sel_env = std::getenv("BE_K31_DF2_NO_SEL");
        const bool use_sel = df2_has_selector && !(no_sel_env && no_sel_env[0] == '1');
        if (use_sel) {
            k31_invalidate_fp8_x(e);
            k31_run_linear(e, df2_sel_proj, pred_x, d_df2_sel_h, n_pred, false);
        }

        const bool sharded_b16 = e->lm_head_sharded_b16 && (e->roce != nullptr) && (tp_ws > 1u);
        k_k31_df2_extract_top32<<<n_pred, 256, 0, e->stream>>>(
            d_df2_logits, d_df2_top32, n_pred, df2_vocab_loc,
            sharded_b16 ? tp_rank : 0u, sharded_b16 ? tp_ws : 1u);
        e->cur_launches++;

        const K31TopKCand* final_top32 = d_df2_top32;
        if (sharded_b16) {
            const size_t top_bytes = static_cast<size_t>(n_pred) * kDf2SelTopK * sizeof(K31TopKCand);
            int32_t ag_rc = BE_OK;
            if (tp_ws == 4u && k31_roce_relayfree_enabled()) {
                ag_rc = be_roce_allgather_bf16_relayfree_4(
                    e->roce, d_df2_top32, d_df2_top32_all, top_bytes / sizeof(uint16_t), e->stream);
            } else if (tp_ws == 3u && k31_roce_relayfree_enabled()) {
                ag_rc = be_roce_allgather_bf16_triangle_3(
                    e->roce, d_df2_top32, d_df2_top32_all, top_bytes / sizeof(uint16_t), e->stream);
            } else {
                ag_rc = be_roce_allgather_fp8(
                    e->roce, d_df2_top32, d_df2_top32_all, top_bytes, e->stream);
            }
            if (!check_roce_rc(e, ag_rc, "k31_df2_top32_ag")) {
                return false;
            }
            k_k31_df2_merge_top32_tp<<<n_pred, 128, 0, e->stream>>>(
                d_df2_top32_all, d_df2_top32_mrg, n_pred, tp_ws);
            e->cur_launches += 2u;
            final_top32 = d_df2_top32_mrg;
        }

        k_k31_df2_markov_select<<<1, 256, 0, e->stream>>>(
            final_top32,
            use_sel ? d_df2_sel_h   : nullptr,
            use_sel ? d_df2_pred_cb : nullptr,
            use_sel ? d_df2_succ_cb : nullptr,
            d_df2_prev_tok,
            n_pred, V, df2_sel_rank, df2_sel_top_k, d_df2_out_ids);
        e->cur_launches++;

        int32_t* h_out = &h_k31_pin[16];
        cudaMemcpyAsync(h_out, d_df2_out_ids, static_cast<size_t>(n_pred) * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        if (!check_roce_synced(e, "k31_df2_propose_sync")) return false;
        out_draft.insert(out_draft.end(), h_out, h_out + n_pred);
        k31_invalidate_fp8_x(e);
        return true;
    }

    /* Native DFlash2 Proposal (Single-block K <= 4 OR Chained 2-block K = 5..8!) */
    bool dflash_propose(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t K, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        if (!e || !df2_loaded || K == 0u || df2_block_size < 2u) return false;

        const uint32_t block_d = df2_block_size - 1u; /* 4 draft slots for block_size = 5 */
        const uint32_t eff_K   = std::min<uint32_t>(K, AdaptiveCtrl::kMaxLadder); /* up to 8 */
        const uint32_t kv_len  = std::min(pos, df2_kv_len);

        /* Pass 1: [anchor_tok, MASK x d1] -> predicts up to 4 draft tokens */
        const uint32_t d1 = std::min(eff_K, block_d);
        int32_t pfx[kDf2MaxB]{};
        pfx[0] = anchor_tok;
        if (!dflash_propose_pass(e, pfx, 1u, d1, pos, kv_len, out_draft)) return false;

        /* Pass 2 (Chained Block-2 when K > block_d): [anchor_tok, d0..d{d1-1}, MASK x d2] -> up to 4 more! */
        if (eff_K > d1 && out_draft.size() == d1 && (1u + d1) < kDf2MaxB) {
            const uint32_t d2 = std::min(eff_K - d1, std::min(block_d, kDf2MaxB - (1u + d1)));
            if (d2 > 0u) {
                for (uint32_t j = 0u; j < d1; ++j) pfx[1u + j] = out_draft[j];
                if (!dflash_propose_pass(e, pfx, 1u + d1, d2, pos, kv_len, out_draft)) return false;
            }
        }
        return !out_draft.empty();
    }

    /* ========================================================================
     * Recurrent State Snapshot / Restore (KDA Rollback for SpecDec)
     * ======================================================================== */

    size_t rec_snap_need_bytes() const {
        using namespace bloodengine::spark::kimi31;
        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        size_t need = 0u;
        for (const auto& L : layers) {
            if (!L.is_dsa) need += 3ULL * conv_b + ssm_b;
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
        if (ensure_step_snap()) return true;
        return ensure_rec_snap();
    }

    bool save_recurrent_state(be_engine* e, uint32_t verify_W = 0u) {
        using namespace bloodengine::spark::kimi31;
        if (!e || !loaded) return false;
        step_snap_valid = step_snap_restored = false;
        step_snap_armed = (verify_W == 0u || verify_W <= kStepSnapMax + 1u) && ensure_step_snap();
        if (step_snap_armed) return true;

        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        if (rec_snap_need_bytes() == 0u) return true;
        if (!ensure_rec_snap()) return false;
        size_t off = 0u;
        bool ok = true;
        for (const auto& L : layers) {
            if (!L.is_dsa) {
                ok &= cudaMemcpyAsync(d_rec_snap + off, L.d_q_conv_st, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(d_rec_snap + off, L.d_k_conv_st, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(d_rec_snap + off, L.d_v_conv_st, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(d_rec_snap + off, L.d_ssm_st,    ssm_b,  cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += ssm_b;
            }
        }
        return ok;
    }

    bool restore_recurrent_state(be_engine* e) {
        using namespace bloodengine::spark::kimi31;
        if (!e || !loaded) return false;
        if (step_snap_valid && d_step_snap != nullptr) {
            step_snap_restored = true;
            return true;
        }
        if (rec_snap_need_bytes() == 0u) return true;
        if (!d_rec_snap) return false;
        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        size_t off = 0u;
        bool ok = true;
        for (auto& L : layers) {
            if (!L.is_dsa) {
                ok &= cudaMemcpyAsync(L.d_q_conv_st, d_rec_snap + off, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(L.d_k_conv_st, d_rec_snap + off, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(L.d_v_conv_st, d_rec_snap + off, conv_b, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += conv_b;
                ok &= cudaMemcpyAsync(L.d_ssm_st,    d_rec_snap + off, ssm_b,  cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess; off += ssm_b;
            }
        }
        return ok;
    }

    /* ========================================================================
     * Public Interface: reset_state(), free_gpu(), has_native_spec()
     * ======================================================================== */

    void reset_state(be_engine* e) {
        using namespace bloodengine::spark::kimi31;
        if (!e || !loaded) return;
        const size_t conv_b = 3ULL * dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        for (auto& L : layers) {
            if (!L.is_dsa) {
                if (L.d_q_conv_st) cudaMemsetAsync(L.d_q_conv_st, 0, conv_b, e->stream);
                if (L.d_k_conv_st) cudaMemsetAsync(L.d_k_conv_st, 0, conv_b, e->stream);
                if (L.d_v_conv_st) cudaMemsetAsync(L.d_v_conv_st, 0, conv_b, e->stream);
                if (L.d_ssm_st)    cudaMemsetAsync(L.d_ssm_st,    0, ssm_b,  e->stream);
            }
        }
        df2_kv_len = 0u;
        df2_last_tap_M = 0u;
        step_snap_armed = step_snap_valid = step_snap_restored = false;
        if (df2_loaded) spec_ctrl.reset((df2_block_size > 1u) ? (df2_block_size - 1u) : 4u);
        strata_l1_pred_valid = false;
        if (!strata_l1_ema_seen.empty()) std::fill(strata_l1_ema_seen.begin(), strata_l1_ema_seen.end(), 0u);
        if (d_strata_l1_ema && strata_num_layers > 0u && moe_num_experts > 0u) {
            cudaMemsetAsync(d_strata_l1_ema, 0,
                            static_cast<size_t>(strata_num_layers) * moe_num_experts * sizeof(float), e->stream);
        }
    }

    /* -------- B=4..16 Continuous Batching (Ragged KV, WIDE_CSR MoE, Graph B-Buckets, Law-7 0-ULP)
     *          & RAM/SSD Prefix Cache Checkpoint Save/Restore (`be_ssd_cache.h` / `mflashkv`) -------- */
    static constexpr uint32_t kMaxSlots = 16u;
    static constexpr uint32_t kNumBatchGraphBuckets = 5u;
    struct K31BatchSlotState {
        uint32_t slot_pos = 0u;
        uint32_t kv_len   = 0u;
        bool     active   = false;
    };
    struct K31ParkedPrefix {
        uint64_t             key      = 0ULL;
        uint32_t             n_tokens = 0u;
        std::vector<uint8_t> payload;
    };
    K31BatchSlotState            batch_slots[kMaxSlots]{};
    cudaGraph_t                  batch_graphs[kNumBatchGraphBuckets]{};
    cudaGraphExec_t              batch_graph_execs[kNumBatchGraphBuckets]{};
    bool                         batch_graph_ready[kNumBatchGraphBuckets]{};
    std::vector<K31ParkedPrefix> parked_prefixes;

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
        const size_t rec_b = rec_snap_bytes;
        std::vector<uint8_t> blob(8u + rec_b, 0u);
        std::memcpy(blob.data() + 0u, &n_tokens, sizeof(uint32_t));
        const uint32_t magic = 0x4B335046u; /* 'K3PF' mflashkv prefix checkpoint */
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
        parked_prefixes.push_back(K31ParkedPrefix{ pfx_key, n_tokens, std::move(blob) });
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
        if (magic != 0x4B335046u) return false;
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
        free_df2_gpu();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_out_res_cw);
        cf(d_step_snap); step_snap_bytes = 0u; step_snap_tried = false;
        step_snap_armed = step_snap_valid = step_snap_restored = false;
        cf(d_rec_snap); rec_snap_bytes = 0u;
        cf(d_graph_pos);
        if (h_k31_pin) { cudaFreeHost(h_k31_pin); h_k31_pin = nullptr; }

        for (auto& L : layers) {
            cf(L.d_attn_res_cw); cf(L.d_mlp_res_cw);
            cf(L.d_in_norm); cf(L.d_post_attn_norm);

            L.kda_q_proj.free_gpu(); L.kda_k_proj.free_gpu(); L.kda_v_proj.free_gpu();
            L.kda_f_a_proj.free_gpu(); L.kda_f_b_proj.free_gpu();
            L.kda_g_proj.free_gpu(); L.kda_b_proj.free_gpu(); L.kda_o_proj.free_gpu();
            cf(L.d_q_conv_w); cf(L.d_k_conv_w); cf(L.d_v_conv_w);
            cf(L.d_q_conv_b); cf(L.d_k_conv_b); cf(L.d_v_conv_b);
            cf(L.d_a_log); cf(L.d_dt_bias); cf(L.d_o_norm);
            cf(L.d_q_conv_st); cf(L.d_k_conv_st); cf(L.d_v_conv_st); cf(L.d_ssm_st);

            L.mla_q_a_proj.free_gpu(); L.mla_q_b_proj.free_gpu(); L.mla_kv_a_proj.free_gpu();
            L.mla_g_proj.free_gpu(); L.mla_o_proj.free_gpu();
            cf(L.d_q_a_norm); cf(L.d_kv_a_norm);
            if (L.kcvc_pool_owned) { L.d_w_kc_bf16 = nullptr; L.d_w_vc_bf16 = nullptr; }
            else { cf(L.d_w_kc_bf16); cf(L.d_w_vc_bf16); }

            L.idx_wq_b.free_gpu(); L.idx_wk.free_gpu(); L.idx_weights_proj.free_gpu();
            cf(L.d_idx_k_norm_w); cf(L.d_idx_k_norm_b);
            cf(L.d_idx_k_bf16); cf(L.d_idx_k_fp8); cf(L.d_idx_k_fp8_sc);
            cf(L.d_c_kv_bf16); cf(L.d_k_pe_bf16); cf(L.d_c_kv_fp8); cf(L.d_c_kv_scale);

            L.dense_gate.free_gpu(); L.dense_up.free_gpu(); L.dense_down.free_gpu();

            L.moe_router.free_gpu(); cf(L.d_expert_bias);
            L.moe_lat_down.free_gpu(); L.moe_lat_up.free_gpu(); cf(L.d_routed_norm);
            L.ragged_moe.free_gpu();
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
            L.moe_gate_bf16.free_gpu();
            if (!L.shared_gu_3d) L.moe_up_bf16.free_gpu();
            L.moe_down_bf16.free_gpu();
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

        cf(d_work); work_cap_floats = 0u;
        cf(d_res_prefix); res_pref_cap = 0u;
        cf(d_res_bank_f32); cf(d_res_bank_bf16); res_bank_bf_cap = 0u;
        cf(d_dsa_scores); dsa_scores_cap = 0u;
        cf(d_dsa_topk); dsa_topk_cap = 0u;
        cf(d_mla_sp_o); cf(d_mla_sp_m); cf(d_mla_sp_l); mla_sp_cap_m = 0u;
        cf(d_dcp_q_pad); cf(d_dcp_q_all); cf(d_dcp_pkt_loc); cf(d_dcp_pkt_all); dcp_m_cap = 0u;
        dcp_size = 1u; dcp_rank = 0u; dcp_h_max = 0u; kv_local_cap = 0u;
        cf(d_lat_in); cf(d_lat_out); cf(d_lat_up_in); lat_cap_m = 0u;
        cf(d_rj_x_rot); cf(d_rj_mid); cf(d_rj_mid_rot); cf(d_rj_down_slots);
        cf(d_rj_top_ids); cf(d_rj_top_w); rj_cap_slots = 0u;
        cf(d_rj_grp_le); cf(d_rj_grp_cnt); cf(d_rj_grp_slots); cf(d_rj_num_groups);
        cf(d_rj_exp_toks); cf(d_rj_exp_wts); rj_exp_cap = 0u;
        cf(d_rj_small_toks); cf(d_rj_comb_slots); cf(d_rj_comb_wts);
        cf(d_rj_comb_toks); cf(d_rj_comb_offs);

        frontier_free_moe3d_scratch(moe_sc);
        moe_cap_rg = moe_cap_ru = moe_cap_act = moe_cap_ar = moe_cap_ut = moe_cap_ids = 0u;
        if (strata_pool)        { strata_pool->close(); strata_pool.reset(); }
        if (h_strata_ids_pin)   { cudaFreeHost(h_strata_ids_pin);  h_strata_ids_pin   = nullptr; strata_ids_pin_cap   = 0u; }
        if (h_strata_ptrs_pin)  { cudaFreeHost(h_strata_ptrs_pin); h_strata_ptrs_pin  = nullptr; strata_ptrs_pin_cap  = 0u; }
        if (d_strata_active_le) { cudaFree(d_strata_active_le);    d_strata_active_le = nullptr; strata_active_le_cap = 0u; }
        cf(d_strata_l1_norm); cf(d_strata_l1_logits); cf(d_strata_l1_ids); cf(d_strata_l1_w);
        cf(d_strata_l1_ema); cf(d_strata_l1_pred_prev);
        if (h_strata_l1_ids_pin)  { cudaFreeHost(h_strata_l1_ids_pin);  h_strata_l1_ids_pin  = nullptr; }
        if (ev_strata_router)     { cudaEventDestroy(ev_strata_router); ev_strata_router     = nullptr; }
        strata_l1_ema_seen.clear();
        strata_l1_pred_valid = false;
        strata_prefill_hist.clear();
        strata_active = false; strata_num_layers = 0u; strata_e_loc = 0u; strata_num_vram_slots = 0u;
        strata_prefill_dirty = false; strata_prefill_warmed_tot = 0ULL;
        loaded = false;
    }

    bool has_native_spec() const { return df2_loaded; }
};

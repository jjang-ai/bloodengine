/*
 * spark_mistral5.cuh — Zero-Spill 4-Arch Blackwell CUDA Kernel Suite for Mistral-5
 *                      (`Mistral-5-Nano-95B-A7B` & `Mistral-5-Flash-422B-A24B`, `nemochonk`).
 *
 * Subsystems (ALL strict single-exit PDL `BE_PDL_ENTRY()` / `BE_PDL_TAIL()`, 0 stack, 0 spills
 * across sm_100a / sm_103a / sm_120a / sm_121a, 0 `__half2`, Law-7 0-ULP `M=1..16`):
 *   1. 3-Stream Wide Residual (`wide_residual: num_residuals=3`):
 *        - `k_m5_wide_res_init_pdl`       (embedding -> multi-stream state init)
 *        - `k_m5_wide_res_read_norm_pdl`  (fused 1-kernel 3-stream softmax read-mix + RMSNorm)
 *        - `k_m5_wide_res_write_pdl`      (fused 1-kernel retention-discounted multi-stream write)
 *   2. `M` Linear Attention (Gated DeltaNet / KDA-style):
 *        - `k_m5_conv1d_qkv_silu_pdl`     (separate q/k/v causal conv1d + SiLU + state update + snap)
 *        - `k_m5_gdn_decode_step_pdl`     (zero-spill strict-PDL Law-7 0-ULP decode/verify,
 *                                          supports scalar GDN & per-channel KDA, D_k/D_v <= 256)
 *        - `k_m5_gdn_post_norm_gate_pdl`  (per-head RMSNorm + SiLU/Sigmoid output gate, D_v <= 256)
 *        - Prefill M>=17 delegates directly to `launch_spark_gdn_wy64_prefill` (`spark_hybrids.cuh`)
 *   3. `*` Full Sparse Attention (`NoPE`, `n_kv_heads=1` MQA, `HD=256`, FP8 KV + FP8 DSA Indexer):
 *        - `k_m5_kv_write_fp8_pdl`        (optional QK RMSNorm + FP8 E4M3 g32 / BF16 KV cache write)
 *        - `k_m5_dsa_k_norm_write_fp8_pdl`(RMSNorm/LayerNorm + FP8 E4M3 indexer key cache write)
 *        - `k_m5_dsa_score_fp8_pdl`       (causal multi-head ReLU-weighted FP8 indexer scoring)
 *        - `k_m5_dsa_radix_topk_pdl`      (exact deterministic 4-pass radix ascending Top-K)
 *        - `k_m5_mqa_sparse_attn_split_pdl` + `k_m5_mqa_split_reduce_pdl`
 *          (8-head-sharing SMEM MQA NoPE sparse/dense attention, FP8 & BF16 KV, Law-7 0-ULP!)
 *   4. `E` Latent MoE (`NORMALIZED_SIGMOID + load_balancing_bias`, `routed_scale=3.16`):
 *        - `k_m5_moe_router_norm_sigmoid_pdl`
 *        - `k_m5_moe_dedup_m16_pdl`       (0-sync on-device deduplication for M=1..16 weight sharing)
 *        - `k_m5_moe_mxfp4_gu_swiglu_pdl` & `k_m5_moe_mxfp4_down_pdl` (native E2M1 + UE8M0 g32 Law-7!)
 *        - `k_m5_moe_bf16_gu_swiglu_pdl`  & `k_m5_moe_bf16_down_pdl`  (native BF16 3D MoE Law-7!)
 *        - `k_m5_moe_weighted_reduce_pdl` (deterministic weighted sum over EP range)
 *        - `k_m5_moe_group_plan_pdl`      (0-sync GPU histogram + BM=64 tile scheduler for M>=17)
 *        - `k_m5_moe_mxfp4_tc_gu_pdl`     & `k_m5_moe_mxfp4_tc_down_pdl` (Grouped BF16 TC MXFP4!)
 *        - `k_m5_moe_bf16_tc_gu_pdl`      & `k_m5_moe_bf16_tc_down_pdl`  (Grouped BF16 TC BF16!)
 *   5. Utility & MTP-3 Kernels:
 *        - `k_m5_add_inplace_pdl`, `k_m5_swiglu_pdl`, `k_m5_concat_eh_norm_pdl`,
 *          `k_m5_embed_mxfp8_pdl`, `k_m5_copy_rows_pdl`
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../common/be_quant_math.cuh"

namespace bloodengine::spark::mistral5 {

using namespace bloodengine::cuda_math;

static constexpr uint32_t kM5MaxStreams  = 8u;
static constexpr uint32_t kM5MaxTopK     = 32u;
static constexpr uint32_t kM5MaxRouterE  = 2048u;
static constexpr uint32_t kM5MaxDsaHeads = 32u;
static constexpr uint32_t kM5MaxDsaDim   = 128u;
static constexpr uint32_t kM5MaxHeadDim  = 256u;
static constexpr uint32_t kM5MaxConvK    = 8u;
static constexpr uint32_t kM5TcBM        = 64u;
static constexpr uint32_t kM5TcBN        = 64u;
static constexpr uint32_t kM5TcBK        = 64u;
static constexpr uint32_t kM5TcLd        = 72u; /* 144B: 16B aligned, 0-bank-conflict ldmatrix */

/* Non-volatile streaming L1-bypass + L2::256B 128-bit load (enables ptxas multi-load hoisting!) */
__device__ __forceinline__ uint4 m5_ld_stream_u4_l256(const uint4* ptr, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 v;
    const void* addr = static_cast<const void*>(ptr + idx);
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(addr));
    return v;
#else
    return load_u4_l1_noalloc(ptr, idx);
#endif
}

template <typename KernelFn, typename... Args>
static inline cudaError_t m5_pdl_launch(
    cudaStream_t stream, dim3 grid, dim3 block, size_t smem_bytes, bool enable_pdl,
    KernelFn kernel, Args... args)
{
    if (enable_pdl) {
        return be_launch_pdl(stream, grid, block, smem_bytes, true, kernel, args...);
    }
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    return cudaGetLastError();
}

__device__ __forceinline__ float m5_fp4_e2m1(uint32_t q) {
    const uint32_t m = q & 7u;
    const float v = (m < 4u) ? (0.5f * static_cast<float>(m))
                  : ((m < 6u) ? static_cast<float>(m - 2u)
                  : ((m == 6u) ? 4.0f : 6.0f));
    return (q & 8u) ? -v : v;
}

__device__ __forceinline__ float2 m5_cvt_e2m1x2_f32x2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm("{.reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b;}\n"
        : "=r"(out) : "r"(byte_val));
    return __half22float2(*reinterpret_cast<const __half2*>(&out));
#else
    return make_float2(
        m5_fp4_e2m1(byte_val & 15u),
        m5_fp4_e2m1((byte_val >> 4u) & 15u));
#endif
}

__device__ __forceinline__ uint32_t m5_e2m1x2_scale_bf16x2(uint32_t byte_val, float sc) {
    const float2 f = m5_cvt_e2m1x2_f32x2(byte_val);
    return pack_bf16x2_u32(f.x * sc, f.y * sc);
}

__device__ __forceinline__ uint32_t m5_fp8x2_scale_bf16x2(uint32_t pair16, float sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h2_u;
    asm("{.reg .b16 p; cvt.u16.u32 p, %1; cvt.rn.f16x2.e4m3x2 %0, p;}\n"
        : "=r"(h2_u) : "r"(pair16));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
    return pack_bf16x2_u32(f.x * sc, f.y * sc);
#else
    return pack_bf16x2_u32(
        fp8_e4m3_to_f32(static_cast<uint8_t>(pair16 & 0xFFu)) * sc,
        fp8_e4m3_to_f32(static_cast<uint8_t>((pair16 >> 8u) & 0xFFu)) * sc);
#endif
}

__device__ __forceinline__ float m5_dot_fp4_u32_8(
    uint32_t wd, const float4& a0, const float4& a1, float sc)
{
    const float2 f01 = m5_cvt_e2m1x2_f32x2( wd         & 0xFFu);
    const float2 f23 = m5_cvt_e2m1x2_f32x2((wd >>  8u) & 0xFFu);
    const float2 f45 = m5_cvt_e2m1x2_f32x2((wd >> 16u) & 0xFFu);
    const float2 f67 = m5_cvt_e2m1x2_f32x2((wd >> 24u) & 0xFFu);
    float p = 0.0f;
    p = fmaf(f01.x, a0.x, p); p = fmaf(f01.y, a0.y, p);
    p = fmaf(f23.x, a0.z, p); p = fmaf(f23.y, a0.w, p);
    p = fmaf(f45.x, a1.x, p); p = fmaf(f45.y, a1.y, p);
    p = fmaf(f67.x, a1.z, p); p = fmaf(f67.y, a1.w, p);
    return p * sc;
}

__device__ __forceinline__ float m5_dot_fp4_pre8(
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    const float4& a0, const float4& a1, float sc)
{
    float p = 0.0f;
    p = fmaf(w0, a0.x, p); p = fmaf(w1, a0.y, p);
    p = fmaf(w2, a0.z, p); p = fmaf(w3, a0.w, p);
    p = fmaf(w4, a1.x, p); p = fmaf(w5, a1.y, p);
    p = fmaf(w6, a1.z, p); p = fmaf(w7, a1.w, p);
    return p * sc;
}

__device__ __forceinline__ void m5_ldmatrix_x4(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void m5_ldmatrix_x2(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void m5_ldmatrix_x4_u8(uint32_t (&r)[4], const uint8_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void m5_ldmatrix_x2_trans(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ uint32_t m5_swz64_u4(uint32_t r, uint32_t c16) {
    return c16 ^ (r & 3u);
}

/* Ozaki 3-pass BF16-HiLo split & MMA helpers (0 __half2, 0 spills, ~14-bit mantissa) */
__device__ __forceinline__ void m5_split2_bf16_hilo(
    float a, float b, uint16_t* dst_hi, uint16_t* dst_lo, uint32_t c)
{
    const uint32_t h  = pack_bf16x2_u32(a, b);
    const float    ha = __uint_as_float(h << 16u);
    const float    hb = __uint_as_float(h & 0xFFFF0000u);
    const uint32_t l  = pack_bf16x2_u32(__fadd_rn(a, -ha), __fadd_rn(b, -hb));
    *reinterpret_cast<uint32_t*>(dst_hi + c) = h;
    *reinterpret_cast<uint32_t*>(dst_lo + c) = l;
}

__device__ __forceinline__ void m5_split4_bf16_hilo(
    const float4& v, uint16_t* dst_hi, uint16_t* dst_lo, uint32_t c)
{
    m5_split2_bf16_hilo(v.x, v.y, dst_hi, dst_lo, c);
    m5_split2_bf16_hilo(v.z, v.w, dst_hi, dst_lo, c + 2u);
}

__device__ __forceinline__ void m5_mma3_bf16(
    float& d0, float& d1, float& d2, float& d3,
    const uint32_t (&ah)[4], const uint32_t (&al)[4],
    const uint32_t (&bh)[2], const uint32_t (&bl)[2])
{
    mma_m16n8k16_bf16(d0, d1, d2, d3, ah[0], ah[1], ah[2], ah[3], bh[0], bh[1]);
    mma_m16n8k16_bf16(d0, d1, d2, d3, ah[0], ah[1], ah[2], ah[3], bl[0], bl[1]);
    mma_m16n8k16_bf16(d0, d1, d2, d3, al[0], al[1], al[2], al[3], bh[0], bh[1]);
}

/* Unpack 4 packed E2M1 nibbles in lo16 -> 4 bytes with E2M1 in bits[5:2] for Blackwell mxf8f6f4.e4m3.e2m1 */
__device__ __forceinline__ uint32_t m5_unpack_e2m1_4_to_b52(uint32_t lo16) {
    const uint32_t dup = __byte_perm(lo16, 0u, 0x1100u);
    return ((dup << 2u) & 0x003C003Cu) | ((dup >> 2u) & 0x3C003C00u);
}

/* Exact pure-bitwise E2M1 nibble -> FP8 E4M3FN byte (0 LUT, 0 branches) for sm_100a/sm_103a fallback */
__device__ __forceinline__ uint32_t m5_e2m1_nib_to_e4m3(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t v = (mag == 0u) ? 0u : ((mag == 1u) ? 0x30u : ((mag << 2u) + 0x30u));
    return v | ((nib & 8u) << 4u);
}

__device__ __forceinline__ uint32_t m5_unpack_e2m1_4_to_e4m3(uint32_t lo16) {
    return  m5_e2m1_nib_to_e4m3( lo16         & 15u)        |
           (m5_e2m1_nib_to_e4m3((lo16 >>  4u) & 15u) <<  8u) |
           (m5_e2m1_nib_to_e4m3((lo16 >>  8u) & 15u) << 16u) |
           (m5_e2m1_nib_to_e4m3((lo16 >> 12u) & 15u) << 24u);
}

/* Blackwell sm_120a/sm_121a mixed-precision hardware OMMA.SF: FP8-E4M3 (A) x FP4-E2M1 (B) with UE8M0 g32 scales */
template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void m5_mma_mxf8f4_m16n8k32_sf(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

/* ============================================================================
 * SUITE 1: 3-Stream Wide Residual (`wide_residual: num_residuals=3`)
 *   State layout: R[m, s, d] where m in [0..M), s in [0..S), d in [0..D).
 * ============================================================================ */

enum M5WideResReadMode : uint32_t {
    M5_WR_READ_SOFTMAX = 0u, /* r[s] = softmax(read_logit)[s] */
    M5_WR_READ_SIGMOID = 1u, /* r[s] = sigmoid(read_logit[s]) */
};

enum M5WideResWriteMode : uint32_t {
    M5_WR_WRITE_SOFTMAX    = 0u, /* w[s] = softmax(write_logit)[s] */
    M5_WR_WRITE_SIGMOID    = 1u, /* w[s] = sigmoid(write_logit[s]) */
    M5_WR_WRITE_SIGMOID_2X = 2u, /* w[s] = 2 * sigmoid(write_logit[s]) */
};

/* Initialize S-stream wide residual buffer R[M, S, D] from embedding x_emb[M, D].
 * init_mode == 0: replicate x_emb into all S streams; init_mode == 1: stream 0 = x_emb, others = 0. */
__global__ __launch_bounds__(256, 4)
void k_m5_wide_res_init_pdl(
    const float* __restrict__ x_emb, /* [M, D] */
    float*       __restrict__ R,     /* [M, S, D] */
    uint32_t M, uint32_t S, uint32_t D, uint32_t init_mode)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (m < M && d < D && S > 0u && S <= kM5MaxStreams) {
        const float v = x_emb[static_cast<size_t>(m) * D + d];
        const size_t base = static_cast<size_t>(m) * S * D;
        for (uint32_t s = 0u; s < S; ++s) {
            R[base + static_cast<size_t>(s) * D + d] = (init_mode == 0u || s == 0u) ? v : 0.0f;
        }
    }
    BE_PDL_TAIL();
}

/* Fused 1-Kernel 3-Stream Wide-Residual Read-Mix + RMSNorm (1-pass SMEM-cached for D <= 4096!):
 *   r[s] = read_logit ? (read_mode==SIGMOID ? sigmoid(read_logit[s]) : softmax(read_logit)[s]) : (1 / S)
 *   x_mix[m, d] = sum_{s=0}^{S-1} r[s] * R[m, s, d]
 *   x_norm[m, d] = x_mix[m, d] * rsqrt(mean_d(x_mix^2) + eps) * norm_w[d]
 *   Optional x_mix_out writes un-normalized x_mix[m, d] in the same pass!
 *   Grid = M, Block = 256. Supports ANY odd D (137, 317, 3072, 5632). Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(256, 3)
void k_m5_wide_res_read_norm_pdl(
    const float* __restrict__ R,          /* [M, S, D] */
    const float* __restrict__ read_logit, /* [S] nullable -> uniform 1/S */
    const float* __restrict__ norm_w,     /* [D] nullable -> 1.0f */
    float*       __restrict__ x_norm_out, /* [M, D] nullable if only x_mix needed */
    float*       __restrict__ x_mix_out,  /* [M, D] nullable */
    uint32_t M, uint32_t S, uint32_t D, float eps,
    uint32_t read_mode = M5_WR_READ_SOFTMAX)
{
    BE_PDL_ENTRY();
    __shared__ float s_r[kM5MaxStreams];
    __shared__ float s_wsum[8];
    __shared__ float s_mix[4096]; /* 16 KiB -> single-pass R read for D <= 4096 (0-ULP!) */

    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && S > 0u && S <= kM5MaxStreams && D > 0u) {
        if (tid == 0u) {
            if (read_logit != nullptr) {
                if (read_mode == M5_WR_READ_SIGMOID) {
                    for (uint32_t s = 0u; s < S; ++s) s_r[s] = sigmoid_f32(read_logit[s]);
                } else {
                    float mx = read_logit[0];
                    for (uint32_t s = 1u; s < S; ++s) mx = fmaxf(mx, read_logit[s]);
                    float den = 0.0f;
                    for (uint32_t s = 0u; s < S; ++s) {
                        const float e = expf(read_logit[s] - mx);
                        s_r[s] = e;
                        den += e;
                    }
                    const float inv_den = (den > 0.0f) ? (1.0f / den) : (1.0f / static_cast<float>(S));
                    for (uint32_t s = 0u; s < S; ++s) s_r[s] *= inv_den;
                }
            } else {
                const float u = 1.0f / static_cast<float>(S);
                for (uint32_t s = 0u; s < S; ++s) s_r[s] = u;
            }
        }
        __syncthreads();

        const float* rm = R + static_cast<size_t>(m) * S * D;
        const bool cache_smem = (D <= 4096u);
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            float mix = 0.0f;
            for (uint32_t s = 0u; s < S; ++s) {
                mix = fmaf(s_r[s], rm[static_cast<size_t>(s) * D + d], mix);
            }
            if (cache_smem) s_mix[d] = mix;
            if (x_mix_out != nullptr) x_mix_out[static_cast<size_t>(m) * D + d] = mix;
            sq = fmaf(mix, mix, sq);
        }

        if (x_norm_out != nullptr) {
            const float ws = warp_reduce_sum(sq);
            if (lane == 0u) s_wsum[warp] = ws;
            __syncthreads();
            const float tot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                              ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
            const float inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
            float* dst = x_norm_out + static_cast<size_t>(m) * D;
            for (uint32_t d = tid; d < D; d += 256u) {
                float mix = 0.0f;
                if (cache_smem) {
                    mix = s_mix[d];
                } else if (x_mix_out != nullptr) {
                    mix = x_mix_out[static_cast<size_t>(m) * D + d];
                } else {
                    for (uint32_t s = 0u; s < S; ++s) {
                        mix = fmaf(s_r[s], rm[static_cast<size_t>(s) * D + d], mix);
                    }
                }
                const float nw = norm_w ? __ldg(&norm_w[d]) : 1.0f;
                dst[d] = mix * inv_rms * nw;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Wave 26C: Fused Wide-Residual Write (Node i) + Next Read-Norm (Node i+1) + Optional Dual Shortcut Capture!
 *   Reads R[m, 0..S-1, d] ONCE, writes updated R ONCE, computes next node's pre-norm (and optional
 *   shortcut_moe_pos1 pre-norm) directly from registers -> 2.5x lower DRAM traffic & 100 fewer launches!
 *   Exact same FMA & reduction order as separate kernels -> STRICT 0-ULP BIT-EXACT!
 *   Grid = M, Block = 256. 32 KiB SMEM (D <= 4096), 0 spills across all 4 arches, strict PDL! */
__global__ __launch_bounds__(256, 2)
void k_m5_wide_res_write_read_norm_pdl(
    float*       __restrict__ R,                 /* [M, S, D] in-place */
    const float* __restrict__ y_sub,             /* [M, D] nullable -> read-only dual-norm mode */
    const float* __restrict__ write_logit,       /* [S] nullable */
    const float* __restrict__ retention_logit,   /* [S] nullable */
    const float* __restrict__ next_read_logit,   /* [S] nullable */
    const float* __restrict__ next_norm_w,       /* [D] nullable */
    float*       __restrict__ next_norm_out,     /* [M, D] nullable */
    float*       __restrict__ next_mix_out,      /* [M, D] nullable */
    const float* __restrict__ sh_read_logit,     /* [S] nullable (shortcut capture) */
    const float* __restrict__ sh_norm_w,         /* [D] nullable */
    float*       __restrict__ sh_norm_out,       /* [M, D] nullable */
    uint32_t M, uint32_t S, uint32_t D, float eps,
    uint32_t write_mode, float max_forget, uint32_t read_mode)
{
    BE_PDL_ENTRY();
    __shared__ float s_w[kM5MaxStreams];
    __shared__ float s_d[kM5MaxStreams];
    __shared__ float s_r1[kM5MaxStreams];
    __shared__ float s_r2[kM5MaxStreams];
    __shared__ float s_wsum1[8];
    __shared__ float s_wsum2[8];
    __shared__ float s_mix1[4096]; /* 16 KiB */
    __shared__ float s_mix2[4096]; /* 16 KiB */

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && S > 0u && S <= kM5MaxStreams && D > 0u && D <= 4096u) {
        if (tid == 0u) {
            if (y_sub != nullptr) {
                if (write_logit != nullptr) {
                    if (write_mode == M5_WR_WRITE_SOFTMAX) {
                        float mx = write_logit[0];
                        for (uint32_t s = 1u; s < S; ++s) mx = fmaxf(mx, write_logit[s]);
                        float den = 0.0f;
                        for (uint32_t s = 0u; s < S; ++s) { const float e = expf(write_logit[s] - mx); s_w[s] = e; den += e; }
                        const float inv_den = (den > 0.0f) ? (1.0f / den) : (1.0f / static_cast<float>(S));
                        for (uint32_t s = 0u; s < S; ++s) s_w[s] *= inv_den;
                    } else {
                        const float mul = (write_mode == M5_WR_WRITE_SIGMOID_2X) ? 2.0f : 1.0f;
                        for (uint32_t s = 0u; s < S; ++s) s_w[s] = mul * sigmoid_f32(write_logit[s]);
                    }
                } else {
                    for (uint32_t s = 0u; s < S; ++s) s_w[s] = 1.0f;
                }
                if (retention_logit != nullptr) {
                    if (max_forget > 0.0f) {
                        for (uint32_t s = 0u; s < S; ++s) s_d[s] = fmaf(-max_forget, sigmoid_f32(-retention_logit[s]), 1.0f);
                    } else {
                        for (uint32_t s = 0u; s < S; ++s) s_d[s] = sigmoid_f32(retention_logit[s]);
                    }
                } else {
                    for (uint32_t s = 0u; s < S; ++s) s_d[s] = 1.0f;
                }
            }
            auto fill_read = [&](const float* rl, float* dst_r) {
                if (rl != nullptr) {
                    if (read_mode == M5_WR_READ_SIGMOID) {
                        for (uint32_t s = 0u; s < S; ++s) dst_r[s] = sigmoid_f32(rl[s]);
                    } else {
                        float mx = rl[0];
                        for (uint32_t s = 1u; s < S; ++s) mx = fmaxf(mx, rl[s]);
                        float den = 0.0f;
                        for (uint32_t s = 0u; s < S; ++s) { const float e = expf(rl[s] - mx); dst_r[s] = e; den += e; }
                        const float inv_den = (den > 0.0f) ? (1.0f / den) : (1.0f / static_cast<float>(S));
                        for (uint32_t s = 0u; s < S; ++s) dst_r[s] *= inv_den;
                    }
                } else {
                    const float u = 1.0f / static_cast<float>(S);
                    for (uint32_t s = 0u; s < S; ++s) dst_r[s] = u;
                }
            };
            if (next_norm_out != nullptr || next_mix_out != nullptr) fill_read(next_read_logit, s_r1);
            if (sh_norm_out   != nullptr) fill_read(sh_read_logit, s_r2);
        }
        __syncthreads();

        float* rm = R + static_cast<size_t>(m) * S * D;
        const float* ym = y_sub ? (y_sub + static_cast<size_t>(m) * D) : nullptr;
        const bool do_n1 = (next_norm_out != nullptr || next_mix_out != nullptr);
        const bool do_sh = (sh_norm_out   != nullptr);

        float sq1 = 0.0f, sq2 = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float yv = ym ? ym[d] : 0.0f;
            float mix1 = 0.0f, mix2 = 0.0f;
            for (uint32_t s = 0u; s < S; ++s) {
                const size_t idx = static_cast<size_t>(s) * D + d;
                float rv = rm[idx];
                if (ym != nullptr) {
                    rv = fmaf(s_d[s], rv, s_w[s] * yv);
                    rm[idx] = rv;
                }
                if (do_n1) mix1 = fmaf(s_r1[s], rv, mix1);
                if (do_sh) mix2 = fmaf(s_r2[s], rv, mix2);
            }
            if (do_n1) {
                s_mix1[d] = mix1;
                if (next_mix_out != nullptr) next_mix_out[static_cast<size_t>(m) * D + d] = mix1;
                sq1 = fmaf(mix1, mix1, sq1);
            }
            if (do_sh) {
                s_mix2[d] = mix2;
                sq2 = fmaf(mix2, mix2, sq2);
            }
        }

        if (next_norm_out != nullptr) {
            const float ws1 = warp_reduce_sum(sq1);
            if (lane == 0u) s_wsum1[warp] = ws1;
        }
        if (do_sh) {
            const float ws2 = warp_reduce_sum(sq2);
            if (lane == 0u) s_wsum2[warp] = ws2;
        }
        if (next_norm_out != nullptr || do_sh) __syncthreads();

        if (next_norm_out != nullptr) {
            const float tot1 = ((s_wsum1[0] + s_wsum1[1]) + (s_wsum1[2] + s_wsum1[3])) +
                               ((s_wsum1[4] + s_wsum1[5]) + (s_wsum1[6] + s_wsum1[7]));
            const float inv1 = rsqrtf(tot1 / static_cast<float>(D) + eps);
            float* dst1 = next_norm_out + static_cast<size_t>(m) * D;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float nw = next_norm_w ? __ldg(&next_norm_w[d]) : 1.0f;
                dst1[d] = s_mix1[d] * inv1 * nw;
            }
        }
        if (do_sh) {
            const float tot2 = ((s_wsum2[0] + s_wsum2[1]) + (s_wsum2[2] + s_wsum2[3])) +
                               ((s_wsum2[4] + s_wsum2[5]) + (s_wsum2[6] + s_wsum2[7]));
            const float inv2 = rsqrtf(tot2 / static_cast<float>(D) + eps);
            float* dst2 = sh_norm_out + static_cast<size_t>(m) * D;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float nw = sh_norm_w ? __ldg(&sh_norm_w[d]) : 1.0f;
                dst2[d] = s_mix2[d] * inv2 * nw;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused 1-Kernel Retention-Discounted 3-Stream Wide-Residual Write:
 *   disc[s] = retention_logit ? (max_forget > 0 ? (1 - max_forget * sigmoid(-retention_logit[s])) : sigmoid(retention_logit[s])) : 1.0f
 *   w[s]    = write_logit ? act(write_logit)[s] : 1.0f
 *   R[m, s, d] = disc[s] * R[m, s, d] + w[s] * y_sub[m, d]
 *   Grid = dim3((D + 255) / 256, M), Block = 256. Supports ANY odd D. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_m5_wide_res_write_pdl(
    float*       __restrict__ R,               /* [M, S, D] in-place */
    const float* __restrict__ y_sub,           /* [M, D] */
    const float* __restrict__ write_logit,     /* [S] nullable -> 1.0f */
    const float* __restrict__ retention_logit, /* [S] nullable -> 1.0f */
    uint32_t M, uint32_t S, uint32_t D, uint32_t write_mode,
    float max_forget = 0.0f)
{
    BE_PDL_ENTRY();
    __shared__ float s_w[kM5MaxStreams];
    __shared__ float s_d[kM5MaxStreams];

    const uint32_t m = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t tid = threadIdx.x;

    if (m < M && S > 0u && S <= kM5MaxStreams && D > 0u) {
        if (tid == 0u) {
            if (write_logit != nullptr) {
                if (write_mode == M5_WR_WRITE_SOFTMAX) {
                    float mx = write_logit[0];
                    for (uint32_t s = 1u; s < S; ++s) mx = fmaxf(mx, write_logit[s]);
                    float den = 0.0f;
                    for (uint32_t s = 0u; s < S; ++s) {
                        const float e = expf(write_logit[s] - mx);
                        s_w[s] = e;
                        den += e;
                    }
                    const float inv_den = (den > 0.0f) ? (1.0f / den) : (1.0f / static_cast<float>(S));
                    for (uint32_t s = 0u; s < S; ++s) s_w[s] *= inv_den;
                } else {
                    const float mul = (write_mode == M5_WR_WRITE_SIGMOID_2X) ? 2.0f : 1.0f;
                    for (uint32_t s = 0u; s < S; ++s) s_w[s] = mul * sigmoid_f32(write_logit[s]);
                }
            } else {
                for (uint32_t s = 0u; s < S; ++s) s_w[s] = 1.0f;
            }
            if (retention_logit != nullptr) {
                if (max_forget > 0.0f) {
                    for (uint32_t s = 0u; s < S; ++s) {
                        s_d[s] = fmaf(-max_forget, sigmoid_f32(-retention_logit[s]), 1.0f);
                    }
                } else {
                    for (uint32_t s = 0u; s < S; ++s) s_d[s] = sigmoid_f32(retention_logit[s]);
                }
            } else {
                for (uint32_t s = 0u; s < S; ++s) s_d[s] = 1.0f;
            }
        }
        __syncthreads();

        if (d < D) {
            const float yv = y_sub[static_cast<size_t>(m) * D + d];
            float* rm = R + static_cast<size_t>(m) * S * D;
            for (uint32_t s = 0u; s < S; ++s) {
                const size_t idx = static_cast<size_t>(s) * D + d;
                rm[idx] = fmaf(s_d[s], rm[idx], s_w[s] * yv);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 2: `M` Linear Attention (GDN / KDA-style)
 *   - Separate q_conv1d, k_conv1d, v_conv1d + SiLU -> packed qkv [M, 2*q_dim + v_dim]
 *   - Zero-spill strict-PDL Law-7 0-ULP decode/verify (`k_m5_gdn_decode_step_pdl`)
 *   - Per-head RMSNorm + SiLU/Sigmoid gate (`k_m5_gdn_post_norm_gate_pdl`)
 *   - Prefill M>=17 delegates to `launch_spark_gdn_wy64_prefill` (`spark_hybrids.cuh`)
 * ============================================================================ */

__global__ __launch_bounds__(256, 4)
void k_m5_conv1d_qkv_silu_pdl(
    const float* __restrict__ q_in,     /* [M, q_dim] */
    const float* __restrict__ k_in,     /* [M, q_dim] */
    const float* __restrict__ v_in,     /* [M, v_dim] */
    const float* __restrict__ q_conv_w, /* [q_dim, K_c] nullable */
    const float* __restrict__ k_conv_w, /* [q_dim, K_c] nullable */
    const float* __restrict__ v_conv_w, /* [v_dim, K_c] nullable */
    const float* __restrict__ q_conv_b, /* [q_dim] nullable */
    const float* __restrict__ k_conv_b, /* [q_dim] nullable */
    const float* __restrict__ v_conv_b, /* [v_dim] nullable */
    float*       __restrict__ q_st,     /* [q_dim, K_c - 1] in-place */
    float*       __restrict__ k_st,     /* [q_dim, K_c - 1] in-place */
    float*       __restrict__ v_st,     /* [v_dim, K_c - 1] in-place */
    float*       __restrict__ qkv_out,  /* [M, 2*q_dim + v_dim] */
    uint32_t M, uint32_t q_dim, uint32_t v_dim, uint32_t conv_k, uint32_t apply_silu,
    float*       __restrict__ q_st_slots = nullptr, /* [M, q_dim, K_c - 1] optional per-token snapshot */
    float*       __restrict__ k_st_slots = nullptr, /* [M, q_dim, K_c - 1] optional per-token snapshot */
    float*       __restrict__ v_st_slots = nullptr) /* [M, v_dim, K_c - 1] optional per-token snapshot */
{
    BE_PDL_ENTRY();
    const uint32_t tot_dim = 2u * q_dim + v_dim;
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;

    if (ch < tot_dim && M > 0u && conv_k >= 1u && conv_k <= kM5MaxConvK) {
        const bool is_q = (ch < q_dim);
        const bool is_k = (!is_q && ch < 2u * q_dim);
        const uint32_t lc     = is_q ? ch : (is_k ? (ch - q_dim) : (ch - 2u * q_dim));
        const uint32_t in_str = is_q ? q_dim : (is_k ? q_dim : v_dim);
        const float*   src    = is_q ? q_in : (is_k ? k_in : v_in);
        const float*   cw     = is_q ? q_conv_w : (is_k ? k_conv_w : v_conv_w);
        const float*   cb     = is_q ? q_conv_b : (is_k ? k_conv_b : v_conv_b);
        float*         st_ptr = is_q ? q_st : (is_k ? k_st : v_st);
        float*         sl_ptr = is_q ? q_st_slots : (is_k ? k_st_slots : v_st_slots);

        if (cw == nullptr || conv_k <= 1u) {
            const float bv = cb ? __ldg(&cb[lc]) : 0.0f;
            const float w0 = cw ? __ldg(&cw[lc]) : 1.0f;
            for (uint32_t m = 0u; m < M; ++m) {
                const float x = src[static_cast<size_t>(m) * in_str + lc] * w0 + bv;
                qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(x) : x;
            }
        } else {
            const uint32_t km1 = conv_k - 1u;
            const float* wrow = cw + static_cast<size_t>(lc) * conv_k;
            float*       srow = st_ptr + static_cast<size_t>(lc) * km1;
            const float  bv   = cb ? __ldg(&cb[lc]) : 0.0f;

            /* Unrolled register shift buffer for common K_c <= 4 (0 spills!), fallback for K_c in [5..8] */
            if (conv_k == 4u) {
                const float w0 = __ldg(&wrow[0]), w1 = __ldg(&wrow[1]);
                const float w2 = __ldg(&wrow[2]), w3 = __ldg(&wrow[3]);
                float c0 = srow[0], c1 = srow[1], c2 = srow[2];
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    const float acc = fmaf(c0, w0, fmaf(c1, w1, fmaf(c2, w2, fmaf(x, w3, bv))));
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    c0 = c1; c1 = c2; c2 = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * 3u;
                        dst_s[0] = c0; dst_s[1] = c1; dst_s[2] = c2;
                    }
                }
                srow[0] = c0; srow[1] = c1; srow[2] = c2;
            } else if (conv_k == 3u) {
                const float w0 = __ldg(&wrow[0]), w1 = __ldg(&wrow[1]), w2 = __ldg(&wrow[2]);
                float c0 = srow[0], c1 = srow[1];
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    const float acc = fmaf(c0, w0, fmaf(c1, w1, fmaf(x, w2, bv)));
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    c0 = c1; c1 = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * 2u;
                        dst_s[0] = c0; dst_s[1] = c1;
                    }
                }
                srow[0] = c0; srow[1] = c1;
            } else {
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    float acc = bv;
                    for (uint32_t j = 0u; j < km1; ++j) {
                        acc = fmaf(srow[j], __ldg(&wrow[j]), acc);
                    }
                    acc = fmaf(x, __ldg(&wrow[km1]), acc);
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    for (uint32_t j = 0u; j + 1u < km1; ++j) srow[j] = srow[j + 1u];
                    srow[km1 - 1u] = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * km1;
                        for (uint32_t j = 0u; j < km1; ++j) dst_s[j] = srow[j];
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Spill Strict-PDL GDN / KDA Decode & SpecDec Verify Recurrence:
 *   Grid = dim3((D_v + 31) / 32, H_v), Block = 128 (4 warps x 32 lanes).
 *   Caches state tile S[0..D_k-1, v0..v0+31] in SMEM when D_k <= 128 (16.5 KB -> 4 CTAs/SM!),
 *   and streams cleanly through L1/L2 when 128 < D_k <= 256.
 *   Matches `launch_spark_gdn_wy64_prefill` equations identically and is 0-ULP Law-7 across M=1..16! */
__global__ __launch_bounds__(128, 2)
void k_m5_gdn_decode_step_pdl(
    const float* __restrict__ qkv,       /* [M, 2*H_k*D_k + H_v*D_v] */
    const float* __restrict__ a_in,      /* [M, H_v] (scalar) or [M, H_v*D_k] (per-channel) */
    const float* __restrict__ b_in,      /* [M, H_v] */
    const float* __restrict__ a_log,     /* [H_v] */
    const float* __restrict__ dt_bias,   /* [H_v] (scalar) or [H_v*D_k] (per-channel), nullable */
    float*       __restrict__ state,     /* [H_v, D_k, D_v] in-place */
    float*       __restrict__ y_raw_out, /* [M, H_v, D_v] */
    uint32_t M, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v,
    uint32_t decay_per_channel,
    float*       __restrict__ state_slots = nullptr) /* [M, H_v, D_k, D_v] optional per-token snapshot */
{
    BE_PDL_ENTRY();
    __shared__ float s_S[128][33]; /* 16,896 B: bank-conflict-free SMEM state tile for D_k <= 128 */
    __shared__ float s_q[kM5MaxHeadDim];
    __shared__ float s_k[kM5MaxHeadDim];
    __shared__ float s_dec[kM5MaxHeadDim];
    __shared__ float s_v[32];
    __shared__ float s_delta[32];
    __shared__ float s_pred_p[4][33];
    __shared__ float s_y_p[4][33];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_beta;

    const uint32_t v_tile = blockIdx.x;
    const uint32_t hv     = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t dv     = v_tile * 32u + lane;

    if (hv < H_v && M > 0u && H_k > 0u && (H_v % H_k) == 0u &&
        D_k > 0u && D_k <= kM5MaxHeadDim && D_v > 0u && D_v <= kM5MaxHeadDim)
    {
        const uint32_t hk        = hv / (H_v / H_k);
        const uint32_t q_dim     = H_k * D_k;
        const uint32_t conv_dim  = 2u * q_dim + H_v * D_v;
        const float    neg_exp_a = -expf(__ldg(&a_log[hv]));
        const float    scale_q   = rsqrtf(static_cast<float>(D_k));
        const bool     use_smem  = (D_k <= 128u);
        float* g_S = state + static_cast<size_t>(hv) * D_k * D_v;

        if (use_smem) {
            for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                s_S[dk][lane] = (dv < D_v) ? g_S[static_cast<size_t>(dk) * D_v + dv] : 0.0f;
            }
            __syncthreads();
        }

        for (uint32_t m = 0u; m < M; ++m) {
            const float* row = qkv + static_cast<size_t>(m) * conv_dim;
            const float* qr  = row + hk * D_k;
            const float* kr  = row + q_dim + hk * D_k;
            const float* vr  = row + 2u * q_dim + hv * D_v;

            /* 1. Cooperatively compute L2 norms of q and k + per-dk decay + beta */
            float q_sq = 0.0f, k_sq = 0.0f;
            for (uint32_t dk = tid; dk < D_k; dk += 128u) {
                const float qv = qr[dk];
                const float kv = kr[dk];
                s_q[dk] = qv;
                s_k[dk] = kv;
                q_sq = fmaf(qv, qv, q_sq);
                k_sq = fmaf(kv, kv, k_sq);
            }
            const float wq = warp_reduce_sum(q_sq);
            const float wk = warp_reduce_sum(k_sq);
            if (lane == 0u) {
                s_red_q[warp] = wq;
                s_red_k[warp] = wk;
            }
            if (tid < 32u) {
                s_v[tid] = (v_tile * 32u + tid < D_v) ? vr[v_tile * 32u + tid] : 0.0f;
            }
            if (tid == 0u) {
                s_beta = sigmoid_f32(b_in[static_cast<size_t>(m) * H_v + hv]);
            }
            __syncthreads();

            const float tot_q = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
            const float tot_k = (s_red_k[0] + s_red_k[1]) + (s_red_k[2] + s_red_k[3]);
            const float inv_q = rsqrtf(tot_q + 1e-6f) * scale_q;
            const float inv_k = rsqrtf(tot_k + 1e-6f);

            if (decay_per_channel != 0u) {
                const float* ar = a_in + (static_cast<size_t>(m) * H_v + hv) * D_k;
                const float* dr = dt_bias ? (dt_bias + static_cast<size_t>(hv) * D_k) : nullptr;
                for (uint32_t dk = tid; dk < D_k; dk += 128u) {
                    s_q[dk] *= inv_q;
                    s_k[dk] *= inv_k;
                    const float a_pre = ar[dk] + (dr ? __ldg(&dr[dk]) : 0.0f);
                    const float sp = (a_pre > 20.0f) ? a_pre : log1pf(expf(a_pre));
                    s_dec[dk] = expf(neg_exp_a * sp);
                }
            } else {
                const float a_pre = a_in[static_cast<size_t>(m) * H_v + hv] +
                                    (dt_bias ? __ldg(&dt_bias[hv]) : 0.0f);
                const float sp  = (a_pre > 20.0f) ? a_pre : log1pf(expf(a_pre));
                const float dec = expf(neg_exp_a * sp);
                for (uint32_t dk = tid; dk < D_k; dk += 128u) {
                    s_q[dk] *= inv_q;
                    s_k[dk] *= inv_k;
                    s_dec[dk] = dec;
                }
            }
            __syncthreads();

            /* 2. State decay & pred = S^T @ k */
            float pred_p = 0.0f;
            if (use_smem) {
                for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                    const float sv = s_S[dk][lane] * s_dec[dk];
                    s_S[dk][lane] = sv;
                    pred_p = fmaf(s_k[dk], sv, pred_p);
                }
            } else if (dv < D_v) {
                for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                    const size_t idx = static_cast<size_t>(dk) * D_v + dv;
                    const float sv = g_S[idx] * s_dec[dk];
                    g_S[idx] = sv;
                    pred_p = fmaf(s_k[dk], sv, pred_p);
                }
            }
            s_pred_p[warp][lane] = pred_p;
            __syncthreads();

            if (warp == 0u) {
                const float pred = (s_pred_p[0][lane] + s_pred_p[1][lane]) +
                                   (s_pred_p[2][lane] + s_pred_p[3][lane]);
                s_delta[lane] = s_beta * (s_v[lane] - pred);
            }
            __syncthreads();

            /* 3. Rank-1 state update S += k @ delta^T & y = S^T @ q */
            const float del = s_delta[lane];
            float y_p = 0.0f;
            if (use_smem) {
                float* sl_S = (state_slots != nullptr && dv < D_v)
                            ? (state_slots + (static_cast<size_t>(m) * H_v + hv) * D_k * D_v) : nullptr;
                for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                    const float sv = fmaf(s_k[dk], del, s_S[dk][lane]);
                    s_S[dk][lane] = sv;
                    if (sl_S != nullptr) sl_S[static_cast<size_t>(dk) * D_v + dv] = sv;
                    y_p = fmaf(s_q[dk], sv, y_p);
                }
            } else if (dv < D_v) {
                float* sl_S = (state_slots != nullptr)
                            ? (state_slots + (static_cast<size_t>(m) * H_v + hv) * D_k * D_v) : nullptr;
                for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                    const size_t idx = static_cast<size_t>(dk) * D_v + dv;
                    const float sv = fmaf(s_k[dk], del, g_S[idx]);
                    g_S[idx] = sv;
                    if (sl_S != nullptr) sl_S[idx] = sv;
                    y_p = fmaf(s_q[dk], sv, y_p);
                }
            }
            s_y_p[warp][lane] = y_p;
            __syncthreads();

            if (warp == 0u && dv < D_v) {
                const float yv = (s_y_p[0][lane] + s_y_p[1][lane]) +
                                 (s_y_p[2][lane] + s_y_p[3][lane]);
                y_raw_out[(static_cast<size_t>(m) * H_v + hv) * D_v + dv] = yv;
            }
            __syncthreads();
        }

        if (use_smem && dv < D_v) {
            for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                g_S[static_cast<size_t>(dk) * D_v + dv] = s_S[dk][lane];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Separate q/k/v Causal Conv1d + SiLU supporting arbitrary asymmetric k_dim (e.g. GDP num_householder=3:
 *   q_dim = H_k*D_k = 3072, k_dim = H_k*H_r*D_k = 9216, v_dim = H_v*H_r*D_v = 4608).
 *   Grid = (q_dim + k_dim + v_dim + 255) / 256, Block = 256. 0 spills, Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_m5_conv1d_gdp_qkv_silu_pdl(
    const float* __restrict__ q_in,     /* [M, q_dim] */
    const float* __restrict__ k_in,     /* [M, k_dim] */
    const float* __restrict__ v_in,     /* [M, v_dim] */
    const float* __restrict__ q_conv_w, /* [q_dim, K_c] nullable */
    const float* __restrict__ k_conv_w, /* [k_dim, K_c] nullable */
    const float* __restrict__ v_conv_w, /* [v_dim, K_c] nullable */
    const float* __restrict__ q_conv_b, /* [q_dim] nullable */
    const float* __restrict__ k_conv_b, /* [k_dim] nullable */
    const float* __restrict__ v_conv_b, /* [v_dim] nullable */
    float*       __restrict__ q_st,     /* [q_dim, K_c - 1] in-place */
    float*       __restrict__ k_st,     /* [k_dim, K_c - 1] in-place */
    float*       __restrict__ v_st,     /* [v_dim, K_c - 1] in-place */
    float*       __restrict__ qkv_out,  /* [M, q_dim + k_dim + v_dim] */
    uint32_t M, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim,
    uint32_t conv_k, uint32_t apply_silu,
    float*       __restrict__ q_st_slots = nullptr, /* [M, q_dim, K_c - 1] optional per-token snapshot */
    float*       __restrict__ k_st_slots = nullptr, /* [M, k_dim, K_c - 1] optional per-token snapshot */
    float*       __restrict__ v_st_slots = nullptr) /* [M, v_dim, K_c - 1] optional per-token snapshot */
{
    BE_PDL_ENTRY();
    const uint32_t tot_dim = q_dim + k_dim + v_dim;
    const uint32_t ch = blockIdx.x * 256u + threadIdx.x;

    if (ch < tot_dim && M > 0u && conv_k >= 1u && conv_k <= kM5MaxConvK) {
        const bool is_q = (ch < q_dim);
        const bool is_k = (!is_q && ch < q_dim + k_dim);
        const uint32_t lc     = is_q ? ch : (is_k ? (ch - q_dim) : (ch - q_dim - k_dim));
        const uint32_t in_str = is_q ? q_dim : (is_k ? k_dim : v_dim);
        const float*   src    = is_q ? q_in : (is_k ? k_in : v_in);
        const float*   cw     = is_q ? q_conv_w : (is_k ? k_conv_w : v_conv_w);
        const float*   cb     = is_q ? q_conv_b : (is_k ? k_conv_b : v_conv_b);
        float*         st_ptr = is_q ? q_st : (is_k ? k_st : v_st);
        float*         sl_ptr = is_q ? q_st_slots : (is_k ? k_st_slots : v_st_slots);

        if (cw == nullptr || conv_k <= 1u) {
            const float bv = cb ? __ldg(&cb[lc]) : 0.0f;
            const float w0 = cw ? __ldg(&cw[lc]) : 1.0f;
            for (uint32_t m = 0u; m < M; ++m) {
                const float x = src[static_cast<size_t>(m) * in_str + lc] * w0 + bv;
                qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(x) : x;
            }
        } else {
            const uint32_t km1 = conv_k - 1u;
            const float* wrow = cw + static_cast<size_t>(lc) * conv_k;
            float*       srow = st_ptr + static_cast<size_t>(lc) * km1;
            const float  bv   = cb ? __ldg(&cb[lc]) : 0.0f;

            if (conv_k == 4u) {
                const float w0 = __ldg(&wrow[0]), w1 = __ldg(&wrow[1]);
                const float w2 = __ldg(&wrow[2]), w3 = __ldg(&wrow[3]);
                float c0 = srow[0], c1 = srow[1], c2 = srow[2];
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    const float acc = fmaf(c0, w0, fmaf(c1, w1, fmaf(c2, w2, fmaf(x, w3, bv))));
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    c0 = c1; c1 = c2; c2 = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * 3u;
                        dst_s[0] = c0; dst_s[1] = c1; dst_s[2] = c2;
                    }
                }
                srow[0] = c0; srow[1] = c1; srow[2] = c2;
            } else if (conv_k == 3u) {
                const float w0 = __ldg(&wrow[0]), w1 = __ldg(&wrow[1]), w2 = __ldg(&wrow[2]);
                float c0 = srow[0], c1 = srow[1];
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    const float acc = fmaf(c0, w0, fmaf(c1, w1, fmaf(x, w2, bv)));
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    c0 = c1; c1 = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * 2u;
                        dst_s[0] = c0; dst_s[1] = c1;
                    }
                }
                srow[0] = c0; srow[1] = c1;
            } else {
                for (uint32_t m = 0u; m < M; ++m) {
                    const float x = src[static_cast<size_t>(m) * in_str + lc];
                    float acc = bv;
                    for (uint32_t j = 0u; j < km1; ++j) acc = fmaf(srow[j], __ldg(&wrow[j]), acc);
                    acc = fmaf(x, __ldg(&wrow[km1]), acc);
                    qkv_out[static_cast<size_t>(m) * tot_dim + ch] = apply_silu ? silu_f32(acc) : acc;
                    for (uint32_t j = 0u; j + 1u < km1; ++j) srow[j] = srow[j + 1u];
                    srow[km1 - 1u] = x;
                    if (sl_ptr != nullptr) {
                        float* dst_s = sl_ptr + (static_cast<size_t>(m) * in_str + lc) * km1;
                        for (uint32_t j = 0u; j < km1; ++j) dst_s[j] = srow[j];
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Spill Strict-PDL Gated DeltaProduct (GDP, `num_householder = H_r >= 1`) Recurrence:
 *   Head-major layout matching official checkpoint:
 *     q: [M, H_k, D_k], k: [M, H_k, H_r, D_k], v: [M, H_v, H_r, D_v] packed in `qkv`
 *     b_in: [M, H_v, H_r], a_in: [M, H_v]
 *   For each token m and head hv:
 *     1. S = exp(clamp(-exp(A_log[hv]) * softplus(a_in[m,hv] + dt_bias[hv]), lower_bound, 0)) * S
 *     2. for j in 0..H_r-1:
 *          k_j = L2Norm(k[m, hk, j, :], 1e-6)
 *          S  += sigmoid(b[m, hv, j]) * outer(k_j, v[m, hv, j, :] - S^T k_j)
 *     3. y[m, hv, :] = S^T (L2Norm(q[m, hk, :], 1e-6) * rsqrt(D_k))
 *   Grid = dim3((D_v + 31) / 32, H_v), Block = 128. 0 spills, strictly Law-7 0-ULP across ALL M! */
__global__ __launch_bounds__(128, 2)
void k_m5_gdp_decode_step_pdl(
    const float* __restrict__ qkv,       /* [M, H_k*D_k + H_k*H_r*D_k + H_v*H_r*D_v] */
    const float* __restrict__ a_in,      /* [M, H_v] */
    const float* __restrict__ b_in,      /* [M, H_v * H_r] */
    const float* __restrict__ a_log,     /* [H_v] */
    const float* __restrict__ dt_bias,   /* [H_v] nullable */
    float*       __restrict__ state,     /* [H_v, D_k, D_v] in-place */
    float*       __restrict__ y_raw_out, /* [M, H_v, D_v] */
    uint32_t M, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v,
    uint32_t H_r, float decay_lower_bound = 0.0f,
    float*       __restrict__ state_slots = nullptr) /* [M, H_v, D_k, D_v] optional per-token snapshot */
{
    BE_PDL_ENTRY();
    __shared__ float s_S[128][33]; /* 16,896 B bank-conflict-free SMEM state tile for D_k <= 128 */
    __shared__ float s_q[kM5MaxHeadDim];
    __shared__ float s_k[kM5MaxHeadDim];
    __shared__ float s_v[32];
    __shared__ float s_delta[32];
    __shared__ float s_pred_p[4][33];
    __shared__ float s_y_p[4][33];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_alpha;
    __shared__ float s_beta;

    const uint32_t v_tile = blockIdx.x;
    const uint32_t hv     = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t dv     = v_tile * 32u + lane;

    if (hv < H_v && M > 0u && H_r > 0u && H_k > 0u && (H_v % H_k) == 0u &&
        D_k > 0u && D_k <= kM5MaxHeadDim && D_v > 0u && D_v <= kM5MaxHeadDim)
    {
        const uint32_t hk        = hv / (H_v / H_k);
        const uint32_t q_dim     = H_k * D_k;
        const uint32_t k_dim     = H_k * H_r * D_k;
        const uint32_t conv_dim  = q_dim + k_dim + H_v * H_r * D_v;
        const float    neg_exp_a = -expf(__ldg(&a_log[hv]));
        const float    dtb_h     = dt_bias ? __ldg(&dt_bias[hv]) : 0.0f;
        const float    scale_q   = rsqrtf(static_cast<float>(D_k));
        const bool     use_smem  = (D_k <= 128u);
        float* g_S = state + static_cast<size_t>(hv) * D_k * D_v;

        if (use_smem) {
            for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                s_S[dk][lane] = (dv < D_v) ? g_S[static_cast<size_t>(dk) * D_v + dv] : 0.0f;
            }
            __syncthreads();
        }

        for (uint32_t m = 0u; m < M; ++m) {
            const float* row = qkv + static_cast<size_t>(m) * conv_dim;
            const float* qr  = row + hk * D_k;

            /* 1. Cooperatively load & L2-normalize q + compute scalar decay alpha ONCE per token */
            float q_sq = 0.0f;
            for (uint32_t dk = tid; dk < D_k; dk += 128u) {
                const float qv = qr[dk];
                s_q[dk] = qv;
                q_sq = fmaf(qv, qv, q_sq);
            }
            const float wq = warp_reduce_sum(q_sq);
            if (lane == 0u) s_red_q[warp] = wq;
            if (tid == 0u) {
                const float a_pre = a_in[static_cast<size_t>(m) * H_v + hv] + dtb_h;
                const float sp    = (a_pre > 20.0f) ? a_pre : log1pf(expf(a_pre));
                float g_log       = neg_exp_a * sp;
                if (decay_lower_bound < 0.0f) g_log = fmaxf(g_log, decay_lower_bound);
                s_alpha = expf(g_log);
            }
            __syncthreads();

            const float tot_q = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
            const float inv_q = rsqrtf(tot_q + 1e-6f) * scale_q;
            for (uint32_t dk = tid; dk < D_k; dk += 128u) s_q[dk] *= inv_q;

            const float alpha = s_alpha;
            if (use_smem) {
                for (uint32_t dk = warp; dk < D_k; dk += 4u) s_S[dk][lane] *= alpha;
            } else if (dv < D_v) {
                for (uint32_t dk = warp; dk < D_k; dk += 4u) g_S[static_cast<size_t>(dk) * D_v + dv] *= alpha;
            }
            __syncthreads();

            /* 2. Sequential H_r Householder delta updates (j = 0 .. H_r - 1); last step fuses y = S^T q! */
            for (uint32_t j = 0u; j < H_r; ++j) {
                const float* kr = row + q_dim + (static_cast<size_t>(hk) * H_r + j) * D_k;
                const float* vr = row + q_dim + k_dim + (static_cast<size_t>(hv) * H_r + j) * D_v;

                float k_sq = 0.0f;
                for (uint32_t dk = tid; dk < D_k; dk += 128u) {
                    const float kv = kr[dk];
                    s_k[dk] = kv;
                    k_sq = fmaf(kv, kv, k_sq);
                }
                const float wk = warp_reduce_sum(k_sq);
                if (lane == 0u) s_red_k[warp] = wk;
                if (tid < 32u) {
                    s_v[tid] = (v_tile * 32u + tid < D_v) ? vr[v_tile * 32u + tid] : 0.0f;
                }
                if (tid == 0u) {
                    s_beta = sigmoid_f32(b_in[(static_cast<size_t>(m) * H_v + hv) * H_r + j]);
                }
                __syncthreads();

                const float tot_k = (s_red_k[0] + s_red_k[1]) + (s_red_k[2] + s_red_k[3]);
                const float inv_k = rsqrtf(tot_k + 1e-6f);
                for (uint32_t dk = tid; dk < D_k; dk += 128u) s_k[dk] *= inv_k;
                __syncthreads();

                float pred_p = 0.0f;
                if (use_smem) {
                    for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                        pred_p = fmaf(s_k[dk], s_S[dk][lane], pred_p);
                    }
                } else if (dv < D_v) {
                    for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                        pred_p = fmaf(s_k[dk], g_S[static_cast<size_t>(dk) * D_v + dv], pred_p);
                    }
                }
                s_pred_p[warp][lane] = pred_p;
                __syncthreads();

                if (warp == 0u) {
                    const float pred = (s_pred_p[0][lane] + s_pred_p[1][lane]) +
                                       (s_pred_p[2][lane] + s_pred_p[3][lane]);
                    s_delta[lane] = s_beta * (s_v[lane] - pred);
                }
                __syncthreads();

                const float del = s_delta[lane];
                const bool last_j = (j + 1u == H_r);
                float* sl_S = (last_j && state_slots != nullptr && dv < D_v)
                            ? (state_slots + (static_cast<size_t>(m) * H_v + hv) * D_k * D_v) : nullptr;
                float y_p = 0.0f;
                if (use_smem) {
                    for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                        const float sv = fmaf(s_k[dk], del, s_S[dk][lane]);
                        s_S[dk][lane] = sv;
                        if (sl_S != nullptr) sl_S[static_cast<size_t>(dk) * D_v + dv] = sv;
                        if (last_j) y_p = fmaf(s_q[dk], sv, y_p);
                    }
                } else if (dv < D_v) {
                    for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                        const size_t idx = static_cast<size_t>(dk) * D_v + dv;
                        const float sv = fmaf(s_k[dk], del, g_S[idx]);
                        g_S[idx] = sv;
                        if (sl_S != nullptr) sl_S[idx] = sv;
                        if (last_j) y_p = fmaf(s_q[dk], sv, y_p);
                    }
                }
                if (last_j) {
                    s_y_p[warp][lane] = y_p;
                }
                __syncthreads();

                if (last_j && warp == 0u && dv < D_v) {
                    const float yv = (s_y_p[0][lane] + s_y_p[1][lane]) +
                                     (s_y_p[2][lane] + s_y_p[3][lane]);
                    y_raw_out[(static_cast<size_t>(m) * H_v + hv) * D_v + dv] = yv;
                }
                __syncthreads();
            }
        }

        if (use_smem && dv < D_v) {
            for (uint32_t dk = warp; dk < D_k; dk += 4u) {
                g_S[static_cast<size_t>(dk) * D_v + dv] = s_S[dk][lane];
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 2B: Chunked Tensor-Core WY-16 Prefill for Gated DeltaProduct (GDP, H_r=1..4)
 *   Maps C=16 tokens x H_r Householder steps into L = 16 * H_r <= 64 virtual steps
 *   with exact Ozaki-3P BF16-HiLo (`mma_m16n8k16_bf16`) intra-chunk solve &
 *   SMEM-resident inter-chunk recurrence! 0 spills, 0 __half2, strict single-exit PDL.
 * ============================================================================ */
static constexpr uint32_t kM5GdpWyBT  = 16u;
static constexpr uint32_t kM5GdpMaxHr = 4u;
static constexpr uint32_t kM5GdpMaxL  = kM5GdpWyBT * kM5GdpMaxHr; /* 64 */
static constexpr uint32_t kM5GdpLd16  = 24u;
static constexpr uint32_t kM5GdpLd32  = 40u;
static constexpr uint32_t kM5GdpLd64  = 72u;

/* Phase 1: Parallel Per-Chunk Intra-Chunk WY Decomposition (Grid = [n_chunks, H_v], Block = 128) */
__global__ __launch_bounds__(128, 2)
void k_m5_gdp_wy16_phase1_tc_pdl(
    const float* __restrict__ qkv,       /* [M_tot, H_k*D_k + H_k*H_r*D_k + H_v*H_r*D_v] */
    const float* __restrict__ a_in,      /* [M_tot, H_v] */
    const float* __restrict__ b_in,      /* [M_tot, H_v * H_r] */
    const float* __restrict__ a_log,     /* [H_v] */
    const float* __restrict__ dt_bias,   /* [H_v] nullable */
    float*       __restrict__ w_out,     /* [H_v, n_chunks, 64, 128] */
    float*       __restrict__ u_out,     /* [H_v, n_chunks, 64, 128] */
    float*       __restrict__ q_dec_out, /* [H_v, n_chunks, 16, 128] */
    float*       __restrict__ k_end_out, /* [H_v, n_chunks, 64, 128] */
    float*       __restrict__ p_out,     /* [H_v, n_chunks, 16, 64]  */
    float*       __restrict__ keep_out,  /* [H_v, n_chunks] */
    uint32_t m_start, uint32_t m_end,
    uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v,
    uint32_t H_r, uint32_t n_chunks, float decay_lower_bound)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float    s_A[kM5GdpMaxL][kM5GdpMaxL + 1u]; /* 16,640 B */
    __shared__ __align__(16) uint16_t s_kv_hi[kM5GdpMaxL][kM5GdpLd64];  /*  9,216 B */
    __shared__ __align__(16) uint16_t s_kv_lo[kM5GdpMaxL][kM5GdpLd64];  /*  9,216 B */
    __shared__ __align__(16) union {
        struct {
            uint16_t hi[16][kM5GdpLd64]; /* 2,304 B */
            uint16_t lo[16][kM5GdpLd64]; /* 2,304 B */
        } mat16;
        float blk[16][kM5GdpMaxL];       /* 4,096 B */
    } s_aux;
    __shared__ float s_G_tok[kM5GdpWyBT];
    __shared__ float s_G_step[kM5GdpMaxL];
    __shared__ float s_beta[kM5GdpMaxL];
    __shared__ float s_inv_q[kM5GdpWyBT];
    __shared__ float s_inv_k[kM5GdpMaxL];
    __shared__ float s_wsum[4];

    const uint32_t c_idx = blockIdx.x;
    const uint32_t hv    = blockIdx.y;
    const uint32_t t0    = m_start + c_idx * kM5GdpWyBT;

    if (hv < H_v && c_idx < n_chunks && t0 < m_end &&
        H_r >= 1u && H_r <= kM5GdpMaxHr && H_k > 0u && (H_v % H_k) == 0u &&
        D_k > 0u && D_k <= 128u && D_v > 0u && D_v <= 128u)
    {
        const uint32_t bt       = ((m_end - t0) < kM5GdpWyBT) ? (m_end - t0) : kM5GdpWyBT;
        const uint32_t L_act    = bt * H_r;
        const uint32_t L_blk    = kM5GdpWyBT * H_r;
        const uint32_t hk       = hv / (H_v / H_k);
        const uint32_t q_dim    = H_k * D_k;
        const uint32_t k_dim    = H_k * H_r * D_k;
        const uint32_t conv_dim = q_dim + k_dim + H_v * H_r * D_v;

        const uint32_t tid   = threadIdx.x;
        const uint32_t warp  = tid >> 5u;
        const uint32_t lane  = tid & 31u;
        const uint32_t g     = lane >> 2u;
        const uint32_t t2    = (lane & 3u) << 1u;
        const float    neg_ea = -expf(__ldg(&a_log[hv]));
        const float    dtb_h  = dt_bias ? __ldg(&dt_bias[hv]) : 0.0f;
        const float    sc_q   = rsqrtf(static_cast<float>(D_k));

        /* 1. Compute cumulative log-decay G_tok[0..bt-1], G_step[0..L_blk-1], beta[0..L_blk-1], keep */
        if (tid == 0u) {
            float g_acc = 0.0f;
            for (uint32_t i = 0u; i < kM5GdpWyBT; ++i) {
                if (i < bt) {
                    const float a_pre = __ldg(&a_in[static_cast<size_t>(t0 + i) * H_v + hv]) + dtb_h;
                    const float sp    = (a_pre > 20.0f) ? a_pre : log1pf(expf(a_pre));
                    float g_log       = neg_ea * sp;
                    if (decay_lower_bound < 0.0f) g_log = fmaxf(g_log, decay_lower_bound);
                    g_acc += g_log;
                }
                s_G_tok[i] = g_acc;
                for (uint32_t j = 0u; j < H_r; ++j) {
                    const uint32_t s = i * H_r + j;
                    s_G_step[s] = g_acc;
                    s_beta[s]   = (i < bt)
                        ? sigmoid_f32(__ldg(&b_in[(static_cast<size_t>(t0 + i) * H_v + hv) * H_r + j]))
                        : 0.0f;
                }
            }
            keep_out[static_cast<size_t>(hv) * n_chunks + c_idx] = expf(s_G_tok[bt - 1u]);
        }
        __syncthreads();

        /* 2. L2 norms for Q[0..bt-1] and K[0..L_act-1] + emit Q_dec[16, 128] & K_end[64, 128] */
        const size_t off_16x128 = (static_cast<size_t>(hv) * n_chunks + c_idx) * (16ULL * 128ULL);
        const size_t off_64x128 = (static_cast<size_t>(hv) * n_chunks + c_idx) * (64ULL * 128ULL);
        const size_t off_16x64  = (static_cast<size_t>(hv) * n_chunks + c_idx) * (16ULL * 64ULL);
        const float  g_last     = s_G_tok[bt - 1u];

        for (uint32_t i = 0u; i < kM5GdpWyBT; ++i) {
            float qv = 0.0f;
            if (i < bt && tid < D_k) {
                qv = __ldg(&qkv[static_cast<size_t>(t0 + i) * conv_dim + hk * D_k + tid]);
            }
            const float wq = warp_reduce_sum(qv * qv);
            if (lane == 0u) s_wsum[warp] = wq;
            __syncthreads();
            const float qsq = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
            const float iq  = (i < bt) ? (rsqrtf(qsq + 1e-6f) * sc_q) : 0.0f;
            if (tid == 0u) s_inv_q[i] = iq;
            q_dec_out[off_16x128 + static_cast<size_t>(i) * 128ULL + tid] =
                (i < bt && tid < D_k) ? (qv * iq * expf(s_G_tok[i])) : 0.0f;
            __syncthreads();
        }

        for (uint32_t i = 0u; i < kM5GdpWyBT; ++i) {
            for (uint32_t j = 0u; j < H_r; ++j) {
                const uint32_t s = i * H_r + j;
                float kv = 0.0f;
                if (i < bt && tid < D_k) {
                    kv = __ldg(&qkv[static_cast<size_t>(t0 + i) * conv_dim + q_dim +
                                    (static_cast<size_t>(hk) * H_r + j) * D_k + tid]);
                }
                const float wk = warp_reduce_sum(kv * kv);
                if (lane == 0u) s_wsum[warp] = wk;
                __syncthreads();
                const float ksq = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
                const float ik  = (i < bt) ? rsqrtf(ksq + 1e-6f) : 0.0f;
                if (tid == 0u) s_inv_k[s] = ik;
                k_end_out[off_64x128 + static_cast<size_t>(s) * 128ULL + tid] =
                    (i < bt && tid < D_k) ? (kv * ik * expf(g_last - s_G_tok[i])) : 0.0f;
                __syncthreads();
            }
        }

        /* 3. Compute lower-triangular A[L_blk, L_blk] and P[16, L_blk] via Ozaki 3-pass BF16 TC */
        const uint32_t n_dh = (D_k > 64u) ? 2u : 1u;
        const uint32_t n_n8 = L_blk >> 3u; /* 2 * H_r */
        for (uint32_t dh = 0u; dh < n_dh; ++dh) {
            const uint32_t d_base = dh * 64u;
            /* Load K_norm[0..L_blk-1, d_base..d_base+63] into s_kv_hi/lo */
            const uint32_t tot_k_pairs = L_blk * 32u;
            for (uint32_t idx = tid; idx < tot_k_pairs; idx += 128u) {
                const uint32_t s  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                const uint32_t d0 = d_base + c2;
                float v0 = 0.0f, v1 = 0.0f;
                if (s < L_act) {
                    const uint32_t ti = s / H_r;
                    const uint32_t jj = s - ti * H_r;
                    const float ik = s_inv_k[s];
                    const float* kr = qkv + static_cast<size_t>(t0 + ti) * conv_dim + q_dim +
                                      (static_cast<size_t>(hk) * H_r + jj) * D_k;
                    if (d0 + 0u < D_k) v0 = __ldg(&kr[d0 + 0u]) * ik;
                    if (d0 + 1u < D_k) v1 = __ldg(&kr[d0 + 1u]) * ik;
                }
                m5_split2_bf16_hilo(v0, v1, s_kv_hi[s], s_kv_lo[s], c2);
            }
            /* Load Q_norm[0..15, d_base..d_base+63] into s_aux.mat16 */
            for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
                const uint32_t i  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                const uint32_t d0 = d_base + c2;
                float v0 = 0.0f, v1 = 0.0f;
                if (i < bt) {
                    const float iq = s_inv_q[i];
                    const float* qr = qkv + static_cast<size_t>(t0 + i) * conv_dim + hk * D_k;
                    if (d0 + 0u < D_k) v0 = __ldg(&qr[d0 + 0u]) * iq;
                    if (d0 + 1u < D_k) v1 = __ldg(&qr[d0 + 1u]) * iq;
                }
                m5_split2_bf16_hilo(v0, v1, s_aux.mat16.hi[i], s_aux.mat16.lo[i], c2);
            }
            __syncthreads();

            /* 3a. Lower-triangular A = K @ K^T (only bc <= br!) */
            for (uint32_t br = 0u; br < H_r; ++br) {
                const uint32_t r_off   = br * 16u;
                const uint32_t max_n8  = (br + 1u) * 2u;
                for (uint32_t n8 = warp; n8 < max_n8; n8 += 4u) {
                    const uint32_t c_off = n8 * 8u;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma unroll
                    for (uint32_t k0 = 0u; k0 < 64u; k0 += 16u) {
                        uint32_t ah[4], al[4], bh[2], bl[2];
                        m5_ldmatrix_x4(ah, &s_kv_hi[r_off + (lane & 15u)][k0 + ((lane >> 4u) << 3u)]);
                        m5_ldmatrix_x4(al, &s_kv_lo[r_off + (lane & 15u)][k0 + ((lane >> 4u) << 3u)]);
                        m5_ldmatrix_x2(bh, &s_kv_hi[c_off + (lane & 7u)][k0 + (((lane >> 3u) & 1u) << 3u)]);
                        m5_ldmatrix_x2(bl, &s_kv_lo[c_off + (lane & 7u)][k0 + (((lane >> 3u) & 1u) << 3u)]);
                        m5_mma3_bf16(d0, d1, d2, d3, ah, al, bh, bl);
                    }
                    const uint32_t r0 = r_off + g, r1 = r0 + 8u;
                    const uint32_t c0 = c_off + t2, c1 = c0 + 1u;
                    if (dh == 0u) {
                        s_A[r0][c0] = d0; s_A[r0][c1] = d1;
                        s_A[r1][c0] = d2; s_A[r1][c1] = d3;
                    } else {
                        s_A[r0][c0] += d0; s_A[r0][c1] += d1;
                        s_A[r1][c0] += d2; s_A[r1][c1] += d3;
                    }
                }
            }

            /* 3b. P[16, L_blk] = Q @ K^T */
            for (uint32_t n8 = warp; n8 < n_n8; n8 += 4u) {
                const uint32_t c_off = n8 * 8u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (uint32_t k0 = 0u; k0 < 64u; k0 += 16u) {
                    uint32_t ah[4], al[4], bh[2], bl[2];
                    m5_ldmatrix_x4(ah, &s_aux.mat16.hi[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                    m5_ldmatrix_x4(al, &s_aux.mat16.lo[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                    m5_ldmatrix_x2(bh, &s_kv_hi[c_off + (lane & 7u)][k0 + (((lane >> 3u) & 1u) << 3u)]);
                    m5_ldmatrix_x2(bl, &s_kv_lo[c_off + (lane & 7u)][k0 + (((lane >> 3u) & 1u) << 3u)]);
                    m5_mma3_bf16(d0, d1, d2, d3, ah, al, bh, bl);
                }
                const uint32_t r0 = g, r1 = g + 8u;
                const uint32_t c0 = c_off + t2, c1 = c0 + 1u;
                float* pr0 = p_out + off_16x64 + static_cast<size_t>(r0) * 64ULL;
                float* pr1 = p_out + off_16x64 + static_cast<size_t>(r1) * 64ULL;
                if (dh == 0u) {
                    pr0[c0] = d0; pr0[c1] = d1;
                    pr1[c0] = d2; pr1[c1] = d3;
                } else {
                    pr0[c0] += d0; pr0[c1] += d1;
                    pr1[c0] += d2; pr1[c1] += d3;
                }
            }
            __syncthreads();
        }

        /* 3c. Apply causal masks & decay scales to A[L_blk, L_blk] and P[16, L_blk] */
        for (uint32_t idx = tid; idx < L_blk * L_blk; idx += 128u) {
            const uint32_t r = idx / L_blk;
            const uint32_t c = idx - r * L_blk;
            if (r > c && r < L_act) {
                s_A[r][c] = s_A[r][c] * s_beta[r] * expf(s_G_step[r] - s_G_step[c]);
            } else {
                s_A[r][c] = (r == c) ? 1.0f : 0.0f;
            }
        }
        for (uint32_t idx = tid; idx < 16u * 64u; idx += 128u) {
            const uint32_t r = idx >> 6u;
            const uint32_t c = idx & 63u;
            float* dst = p_out + off_16x64 + static_cast<size_t>(r) * 64ULL + c;
            if (r < bt && c < (r + 1u) * H_r) {
                *dst = (*dst) * expf(s_G_tok[r] - s_G_step[c]);
            } else {
                *dst = 0.0f;
            }
        }
        __syncthreads();

        /* 4. Exact Unit Lower-Triangular Block-16 Inversion: s_A <- T = (I + A)^{-1} */
        if (warp < H_r && lane < 16u) {
            const uint32_t b = warp * 16u;
            for (uint32_t r = 1u; r < 16u; ++r) {
                float acc = 0.0f;
                if (lane < r) {
                    acc = -s_A[b + r][b + lane];
                    for (uint32_t m = lane + 1u; m < r; ++m) {
                        acc = fmaf(-s_A[b + r][b + m], s_A[b + m][b + lane], acc);
                    }
                }
                __syncwarp(0x0000FFFFu);
                if (lane < r) s_A[b + r][b + lane] = acc;
                __syncwarp(0x0000FFFFu);
            }
        }
        __syncthreads();

        for (uint32_t br = 1u; br < H_r; ++br) {
            const uint32_t r_off  = br * 16u;
            const uint32_t n_cols = br * 16u;
            for (uint32_t idx = tid; idx < 16u * n_cols; idx += 128u) {
                const uint32_t r = idx / n_cols;
                const uint32_t c = idx - r * n_cols;
                float s = 0.0f;
                for (uint32_t k = 0u; k <= r; ++k) {
                    s = fmaf(-s_A[r_off + r][r_off + k], s_A[r_off + k][c], s);
                }
                s_aux.blk[r][c] = s;
            }
            __syncthreads();

            for (uint32_t idx = tid; idx < 16u * n_cols; idx += 128u) {
                const uint32_t r = idx / n_cols;
                const uint32_t c = idx - r * n_cols;
                float s = 0.0f;
                for (uint32_t k = c; k < n_cols; ++k) {
                    s = fmaf(s_aux.blk[r][k], s_A[k][c], s);
                }
                s_A[r_off + r][c] = s;
            }
            __syncthreads();
        }

        /* 5. Ozaki 3-Pass TC W = (T * diag(beta * exp(G))) @ K_norm -> w_out [64, 128]
         *    and U = (T * diag(beta)) @ V -> u_out [64, 128] */
        for (uint32_t mode = 0u; mode < 2u; ++mode) {
            const bool is_u      = (mode == 1u);
            const uint32_t d_lim = is_u ? D_v : D_k;
            float* dst_mat       = (is_u ? u_out : w_out) + off_64x128;

            for (uint32_t dh = 0u; dh < 2u; ++dh) {
                const uint32_t d_base = dh * 64u;
                if (d_base >= d_lim) {
                    const uint32_t tot_z = L_blk * 32u;
                    for (uint32_t idx = tid; idx < tot_z; idx += 128u) {
                        const uint32_t s  = idx >> 5u;
                        const uint32_t c2 = (idx & 31u) << 1u;
                        *reinterpret_cast<float2*>(&dst_mat[static_cast<size_t>(s) * 128ULL + d_base + c2]) = make_float2(0.0f, 0.0f);
                    }
                    continue;
                }
                const uint32_t tot_pairs = L_blk * 32u;
                for (uint32_t idx = tid; idx < tot_pairs; idx += 128u) {
                    const uint32_t s  = idx >> 5u;
                    const uint32_t c2 = (idx & 31u) << 1u;
                    const uint32_t d0 = d_base + c2;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (s < L_act) {
                        const uint32_t ti = s / H_r;
                        const uint32_t jj = s - ti * H_r;
                        const float* row  = qkv + static_cast<size_t>(t0 + ti) * conv_dim;
                        if (is_u) {
                            const float* vr = row + q_dim + k_dim + (static_cast<size_t>(hv) * H_r + jj) * D_v;
                            if (d0 + 0u < D_v) v0 = __ldg(&vr[d0 + 0u]);
                            if (d0 + 1u < D_v) v1 = __ldg(&vr[d0 + 1u]);
                        } else {
                            const float* kr = row + q_dim + (static_cast<size_t>(hk) * H_r + jj) * D_k;
                            const float ik = s_inv_k[s];
                            if (d0 + 0u < D_k) v0 = __ldg(&kr[d0 + 0u]) * ik;
                            if (d0 + 1u < D_k) v1 = __ldg(&kr[d0 + 1u]) * ik;
                        }
                    }
                    m5_split2_bf16_hilo(v0, v1, s_kv_hi[s], s_kv_lo[s], c2);
                }
                __syncthreads();

                const uint32_t n_warp = warp * 16u;
                for (uint32_t br = 0u; br < H_r; ++br) {
                    const uint32_t r_off    = br * 16u;
                    const uint32_t k_lim_br = (br + 1u) * 16u;
                    for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
                        const uint32_t r  = idx >> 5u;
                        const uint32_t c2 = (idx & 31u) << 1u;
                        float tv0 = 0.0f, tv1 = 0.0f;
                        if (r_off + r < L_act && c2 < k_lim_br) {
                            const float sc0 = is_u ? s_beta[c2 + 0u] : (s_beta[c2 + 0u] * expf(s_G_step[c2 + 0u]));
                            const float sc1 = is_u ? s_beta[c2 + 1u] : (s_beta[c2 + 1u] * expf(s_G_step[c2 + 1u]));
                            tv0 = (c2 + 0u <= r_off + r) ? (s_A[r_off + r][c2 + 0u] * sc0) : 0.0f;
                            tv1 = (c2 + 1u <= r_off + r) ? (s_A[r_off + r][c2 + 1u] * sc1) : 0.0f;
                        }
                        m5_split2_bf16_hilo(tv0, tv1, s_aux.mat16.hi[r], s_aux.mat16.lo[r], c2);
                    }
                    __syncthreads();

                    float o0_a = 0.0f, o1_a = 0.0f, o2_a = 0.0f, o3_a = 0.0f;
                    float o0_b = 0.0f, o1_b = 0.0f, o2_b = 0.0f, o3_b = 0.0f;
                    for (uint32_t k0 = 0u; k0 < k_lim_br; k0 += 16u) {
                        uint32_t tah[4], tal[4], bh0[2], bl0[2], bh1[2], bl1[2];
                        m5_ldmatrix_x4(tah, &s_aux.mat16.hi[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                        m5_ldmatrix_x4(tal, &s_aux.mat16.lo[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                        m5_ldmatrix_x2_trans(bh0, &s_kv_hi[k0 + (lane & 15u)][n_warp]);
                        m5_ldmatrix_x2_trans(bl0, &s_kv_lo[k0 + (lane & 15u)][n_warp]);
                        m5_ldmatrix_x2_trans(bh1, &s_kv_hi[k0 + (lane & 15u)][n_warp + 8u]);
                        m5_ldmatrix_x2_trans(bl1, &s_kv_lo[k0 + (lane & 15u)][n_warp + 8u]);
                        m5_mma3_bf16(o0_a, o1_a, o2_a, o3_a, tah, tal, bh0, bl0);
                        m5_mma3_bf16(o0_b, o1_b, o2_b, o3_b, tah, tal, bh1, bl1);
                    }
                    const uint32_t gr0 = r_off + g, gr1 = gr0 + 8u;
                    const uint32_t gc0 = d_base + n_warp + t2, gc1 = gc0 + 8u;
                    *reinterpret_cast<float2*>(&dst_mat[static_cast<size_t>(gr0) * 128ULL + gc0]) = make_float2(o0_a, o1_a);
                    *reinterpret_cast<float2*>(&dst_mat[static_cast<size_t>(gr1) * 128ULL + gc0]) = make_float2(o2_a, o3_a);
                    *reinterpret_cast<float2*>(&dst_mat[static_cast<size_t>(gr0) * 128ULL + gc1]) = make_float2(o0_b, o1_b);
                    *reinterpret_cast<float2*>(&dst_mat[static_cast<size_t>(gr1) * 128ULL + gc1]) = make_float2(o2_b, o3_b);
                    __syncthreads();
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Phase 2: Inter-Chunk S[128, 32] SMEM-Resident Ozaki-3P TC State Propagation & Output Readout.
 *   Grid = [ceil(D_v / 32), H_v], Block = 128. 31.0 KiB SMEM, 0 stack, 0 spills across all 4 arches! */
__global__ __launch_bounds__(128, 2)
void k_m5_gdp_wy16_phase2_tc_pdl(
    const float* __restrict__ w_in,      /* [H_v, n_chunks, 64, 128] */
    const float* __restrict__ u_in,      /* [H_v, n_chunks, 64, 128] */
    const float* __restrict__ q_dec_in,  /* [H_v, n_chunks, 16, 128] */
    const float* __restrict__ k_end_in,  /* [H_v, n_chunks, 64, 128] */
    const float* __restrict__ p_in,      /* [H_v, n_chunks, 16, 64]  */
    const float* __restrict__ keep_in,   /* [H_v, n_chunks] */
    float*       __restrict__ state,     /* [H_v, D_k, D_v] in/out */
    float*       __restrict__ y_raw_out, /* [M_tot, H_v, D_v] */
    uint32_t m_start, uint32_t m_end,
    uint32_t H_v, uint32_t D_k, uint32_t D_v, uint32_t H_r, uint32_t n_chunks)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float s_S[128][33]; /* 16,896 B */
    __shared__ __align__(16) union {
        struct {
            uint16_t sh[16][kM5GdpLd32];          /* 1,280 B */
            uint16_t sl[16][kM5GdpLd32];          /* 1,280 B */
            uint16_t wh[kM5GdpMaxL][kM5GdpLd16];  /* 3,072 B */
            uint16_t wl[kM5GdpMaxL][kM5GdpLd16];  /* 3,072 B */
            uint16_t qh[16][kM5GdpLd16];          /*   768 B */
            uint16_t ql[16][kM5GdpLd16];          /*   768 B */
        } a; /* 10,240 B */
        struct {
            uint16_t dh[kM5GdpMaxL][kM5GdpLd32];  /* 5,120 B */
            uint16_t dl[kM5GdpMaxL][kM5GdpLd32];  /* 5,120 B */
            uint16_t ph[16][kM5GdpLd64];          /* 2,304 B */
            uint16_t pl[16][kM5GdpLd64];          /* 2,304 B */
        } b; /* 14,848 B */
    } s_u;

    const uint32_t vt     = blockIdx.x;
    const uint32_t hv     = blockIdx.y;
    const uint32_t v_col0 = vt * 32u;

    if (hv < H_v && v_col0 < D_v && n_chunks > 0u && D_k <= 128u && H_r >= 1u && H_r <= kM5GdpMaxHr) {
        const uint32_t tid    = threadIdx.x;
        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t2     = (lane & 3u) << 1u;
        const uint32_t w_col0 = warp * 8u;
        const uint32_t lc0    = w_col0 + t2;
        const uint32_t gc0    = v_col0 + lc0;
        const uint32_t L_blk  = kM5GdpWyBT * H_r;

        float* g_S = state + static_cast<size_t>(hv) * D_k * D_v;
        for (uint32_t idx = tid; idx < 128u * 32u; idx += 128u) {
            const uint32_t r = idx >> 5u;
            const uint32_t c = idx & 31u;
            s_S[r][c] = (r < D_k && v_col0 + c < D_v) ? g_S[static_cast<size_t>(r) * D_v + v_col0 + c] : 0.0f;
        }
        __syncthreads();

        const size_t h_64x128 = static_cast<size_t>(hv) * n_chunks * (64ULL * 128ULL);
        const size_t h_16x128 = static_cast<size_t>(hv) * n_chunks * (16ULL * 128ULL);
        const size_t h_16x64  = static_cast<size_t>(hv) * n_chunks * (16ULL * 64ULL);

        for (uint32_t c_idx = 0u; c_idx < n_chunks; ++c_idx) {
            const uint32_t t0    = m_start + c_idx * kM5GdpWyBT;
            const uint32_t bt    = ((m_end - t0) < kM5GdpWyBT) ? (m_end - t0) : kM5GdpWyBT;
            const uint32_t L_act = bt * H_r;
            const size_t c64x128 = h_64x128 + static_cast<size_t>(c_idx) * (64ULL * 128ULL);
            const size_t c16x128 = h_16x128 + static_cast<size_t>(c_idx) * (16ULL * 128ULL);
            const size_t c16x64  = h_16x64  + static_cast<size_t>(c_idx) * (16ULL * 64ULL);

            /* 1. Compute WS[L_blk, 32] = W @ S AND Y_inter[16, 32] = Q_dec @ S in ONE S-pass! */
            float wd0[kM5GdpMaxHr] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wd1[kM5GdpMaxHr] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wd2[kM5GdpMaxHr] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wd3[kM5GdpMaxHr] = {0.0f, 0.0f, 0.0f, 0.0f};
            float yd0 = 0.0f, yd1 = 0.0f, yd2 = 0.0f, yd3 = 0.0f;

            const float* w_c = w_in + c64x128;
            const float* q_c = q_dec_in + c16x128;
            const uint32_t w_f4_tot = L_blk * 4u; /* L_blk rows x 16 cols / 4 */
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                if (ks >= D_k) break;
                #pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t idx = tid + k * 128u;
                    const uint32_t r   = idx >> 4u;
                    const uint32_t c2  = (idx & 15u) << 1u;
                    m5_split2_bf16_hilo(s_S[ks + r][c2], s_S[ks + r][c2 + 1u], s_u.a.sh[r], s_u.a.sl[r], c2);
                }
                for (uint32_t idx = tid; idx < w_f4_tot; idx += 128u) {
                    const uint32_t r  = idx >> 2u;
                    const uint32_t c4 = (idx & 3u) << 2u;
                    const size_t off  = static_cast<size_t>(r) * 128ULL + ks + c4;
                    m5_split4_bf16_hilo(__ldg(reinterpret_cast<const float4*>(&w_c[off])), s_u.a.wh[r], s_u.a.wl[r], c4);
                }
                if (tid < 64u) {
                    const uint32_t r  = tid >> 2u;
                    const uint32_t c4 = (tid & 3u) << 2u;
                    const size_t off  = static_cast<size_t>(r) * 128ULL + ks + c4;
                    m5_split4_bf16_hilo(__ldg(reinterpret_cast<const float4*>(&q_c[off])), s_u.a.qh[r], s_u.a.ql[r], c4);
                }
                __syncthreads();

                uint32_t bsh[2], bsl[2];
                m5_ldmatrix_x2_trans(bsh, &s_u.a.sh[lane & 15u][w_col0]);
                m5_ldmatrix_x2_trans(bsl, &s_u.a.sl[lane & 15u][w_col0]);
                {
                    uint32_t qh[4], ql[4];
                    m5_ldmatrix_x4(qh, &s_u.a.qh[lane & 15u][(lane >> 4u) << 3u]);
                    m5_ldmatrix_x4(ql, &s_u.a.ql[lane & 15u][(lane >> 4u) << 3u]);
                    m5_mma3_bf16(yd0, yd1, yd2, yd3, qh, ql, bsh, bsl);
                }
                #pragma unroll
                for (uint32_t rb = 0u; rb < kM5GdpMaxHr; ++rb) {
                    if (rb < H_r) {
                        uint32_t wh[4], wl[4];
                        m5_ldmatrix_x4(wh, &s_u.a.wh[rb * 16u + (lane & 15u)][(lane >> 4u) << 3u]);
                        m5_ldmatrix_x4(wl, &s_u.a.wl[rb * 16u + (lane & 15u)][(lane >> 4u) << 3u]);
                        m5_mma3_bf16(wd0[rb], wd1[rb], wd2[rb], wd3[rb], wh, wl, bsh, bsl);
                    }
                }
                __syncthreads();
            }

            /* 2. Delta = U - WS -> split directly into s_u.b.{dh, dl} */
            const float* u_c = u_in + c64x128;
            #pragma unroll
            for (uint32_t rb = 0u; rb < kM5GdpMaxHr; ++rb) {
                if (rb < H_r) {
                    const uint32_t r0 = rb * 16u + g;
                    const uint32_t r1 = r0 + 8u;
                    const float d0v = (r0 < L_act && gc0 + 0u < D_v) ? (__ldg(&u_c[static_cast<size_t>(r0) * 128ULL + gc0 + 0u]) - wd0[rb]) : 0.0f;
                    const float d1v = (r0 < L_act && gc0 + 1u < D_v) ? (__ldg(&u_c[static_cast<size_t>(r0) * 128ULL + gc0 + 1u]) - wd1[rb]) : 0.0f;
                    const float d2v = (r1 < L_act && gc0 + 0u < D_v) ? (__ldg(&u_c[static_cast<size_t>(r1) * 128ULL + gc0 + 0u]) - wd2[rb]) : 0.0f;
                    const float d3v = (r1 < L_act && gc0 + 1u < D_v) ? (__ldg(&u_c[static_cast<size_t>(r1) * 128ULL + gc0 + 1u]) - wd3[rb]) : 0.0f;
                    m5_split2_bf16_hilo(d0v, d1v, s_u.b.dh[r0], s_u.b.dl[r0], lc0);
                    m5_split2_bf16_hilo(d2v, d3v, s_u.b.dh[r1], s_u.b.dl[r1], lc0);
                }
            }
            __syncthreads();

            /* 3. Y[16, 32] = Y_inter + P[16, L_blk] @ Delta[L_blk, 32] */
            const float* p_c = p_in + c16x64;
            #pragma unroll
            for (uint32_t k = 0u; k < 2u; ++k) {
                const uint32_t idx = tid + k * 128u;
                const uint32_t r   = idx >> 4u;
                const uint32_t c4  = (idx & 15u) << 2u;
                float4 pv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (c4 < L_blk) {
                    pv = __ldg(reinterpret_cast<const float4*>(&p_c[static_cast<size_t>(r) * 64ULL + c4]));
                }
                m5_split4_bf16_hilo(pv, s_u.b.ph[r], s_u.b.pl[r], c4);
            }
            __syncthreads();

            for (uint32_t k0 = 0u; k0 < L_blk; k0 += 16u) {
                uint32_t ph[4], pl[4], bdh[2], bdl[2];
                m5_ldmatrix_x4(ph, &s_u.b.ph[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                m5_ldmatrix_x4(pl, &s_u.b.pl[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                m5_ldmatrix_x2_trans(bdh, &s_u.b.dh[k0 + (lane & 15u)][w_col0]);
                m5_ldmatrix_x2_trans(bdl, &s_u.b.dl[k0 + (lane & 15u)][w_col0]);
                m5_mma3_bf16(yd0, yd1, yd2, yd3, ph, pl, bdh, bdl);
            }
            {
                const uint32_t r0 = g, r1 = g + 8u;
                if (r0 < bt) {
                    float* yr0 = y_raw_out + (static_cast<size_t>(t0 + r0) * H_v + hv) * D_v;
                    if (gc0 + 0u < D_v) yr0[gc0 + 0u] = yd0;
                    if (gc0 + 1u < D_v) yr0[gc0 + 1u] = yd1;
                }
                if (r1 < bt) {
                    float* yr1 = y_raw_out + (static_cast<size_t>(t0 + r1) * H_v + hv) * D_v;
                    if (gc0 + 0u < D_v) yr1[gc0 + 0u] = yd2;
                    if (gc0 + 1u < D_v) yr1[gc0 + 1u] = yd3;
                }
            }
            __syncthreads();

            /* 4. State update: S[128, 32] = keep * S + K_end^T[128, L_blk] @ Delta[L_blk, 32] */
            const float keep = __ldg(&keep_in[static_cast<size_t>(hv) * n_chunks + c_idx]);
            const float* k_c = k_end_in + c64x128;
            const uint32_t k_f4_tot = L_blk * 4u;
            for (uint32_t r0 = 0u; r0 < D_k; r0 += 16u) {
                for (uint32_t idx = tid; idx < k_f4_tot; idx += 128u) {
                    const uint32_t t_  = idx >> 2u;
                    const uint32_t dl4 = (idx & 3u) << 2u;
                    const float4 kv = __ldg(reinterpret_cast<const float4*>(&k_c[static_cast<size_t>(t_) * 128ULL + r0 + dl4]));
                    const uint32_t h01 = pack_bf16x2_u32(kv.x, kv.y);
                    const uint32_t h23 = pack_bf16x2_u32(kv.z, kv.w);
                    const uint32_t l01 = pack_bf16x2_u32(
                        __fadd_rn(kv.x, -__uint_as_float(h01 << 16u)),
                        __fadd_rn(kv.y, -__uint_as_float(h01 & 0xFFFF0000u)));
                    const uint32_t l23 = pack_bf16x2_u32(
                        __fadd_rn(kv.z, -__uint_as_float(h23 << 16u)),
                        __fadd_rn(kv.w, -__uint_as_float(h23 & 0xFFFF0000u)));
                    s_u.b.ph[dl4 + 0u][t_] = static_cast<uint16_t>(h01 & 0xFFFFu);
                    s_u.b.ph[dl4 + 1u][t_] = static_cast<uint16_t>(h01 >> 16u);
                    s_u.b.ph[dl4 + 2u][t_] = static_cast<uint16_t>(h23 & 0xFFFFu);
                    s_u.b.ph[dl4 + 3u][t_] = static_cast<uint16_t>(h23 >> 16u);
                    s_u.b.pl[dl4 + 0u][t_] = static_cast<uint16_t>(l01 & 0xFFFFu);
                    s_u.b.pl[dl4 + 1u][t_] = static_cast<uint16_t>(l01 >> 16u);
                    s_u.b.pl[dl4 + 2u][t_] = static_cast<uint16_t>(l23 & 0xFFFFu);
                    s_u.b.pl[dl4 + 3u][t_] = static_cast<uint16_t>(l23 >> 16u);
                }
                __syncthreads();

                float s0 = s_S[r0 + g][lc0 + 0u]      * keep;
                float s1 = s_S[r0 + g][lc0 + 1u]      * keep;
                float s2 = s_S[r0 + g + 8u][lc0 + 0u] * keep;
                float s3 = s_S[r0 + g + 8u][lc0 + 1u] * keep;
                for (uint32_t k0 = 0u; k0 < L_blk; k0 += 16u) {
                    uint32_t kh[4], kl[4], bdh[2], bdl[2];
                    m5_ldmatrix_x4(kh, &s_u.b.ph[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                    m5_ldmatrix_x4(kl, &s_u.b.pl[lane & 15u][k0 + ((lane >> 4u) << 3u)]);
                    m5_ldmatrix_x2_trans(bdh, &s_u.b.dh[k0 + (lane & 15u)][w_col0]);
                    m5_ldmatrix_x2_trans(bdl, &s_u.b.dl[k0 + (lane & 15u)][w_col0]);
                    m5_mma3_bf16(s0, s1, s2, s3, kh, kl, bdh, bdl);
                }
                s_S[r0 + g][lc0 + 0u]      = s0;
                s_S[r0 + g][lc0 + 1u]      = s1;
                s_S[r0 + g + 8u][lc0 + 0u] = s2;
                s_S[r0 + g + 8u][lc0 + 1u] = s3;
                __syncthreads();
            }
        }

        for (uint32_t idx = tid; idx < 128u * 32u; idx += 128u) {
            const uint32_t r = idx >> 5u;
            const uint32_t c = idx & 31u;
            if (r < D_k && v_col0 + c < D_v) {
                g_S[static_cast<size_t>(r) * D_v + v_col0 + c] = s_S[r][c];
            }
        }
    }
    BE_PDL_TAIL();
}

struct M5GdpWyScratch {
    float*   d_w      = nullptr;
    float*   d_u      = nullptr;
    float*   d_q_dec  = nullptr;
    float*   d_k_end  = nullptr;
    float*   d_p      = nullptr;
    float*   d_keep   = nullptr;
    uint32_t stripe_m = 0u;
    uint32_t hv_cap   = 0u;

    bool ensure(uint32_t max_m, uint32_t H_v) {
        /* Cap stripe_m so Phase 1 -> Phase 2 working set fits in GB10 24 MiB L2!
         * Per chunk per head: (3 * 64*128 + 16*128 + 16*64) * 4 = 110.6 KiB.
         * At H_v = 24: 4 chunks (stripe_m = 64) = 10.4 MiB <= 24 MiB L2!
         * At H_v = 48: 2 chunks (stripe_m = 32) = 10.4 MiB <= 24 MiB L2! */
        const uint32_t l2_chunks = (H_v >= 32u) ? 2u : ((H_v >= 16u) ? 4u : 8u);
        const uint32_t l2_cap    = l2_chunks * kM5GdpWyBT;
        const uint32_t capped    = (max_m < l2_cap) ? max_m : l2_cap;
        const uint32_t want_m    = ((capped + kM5GdpWyBT - 1u) / kM5GdpWyBT) * kM5GdpWyBT;
        const uint32_t sm        = (want_m < kM5GdpWyBT) ? kM5GdpWyBT : want_m;
        if (d_w && sm <= stripe_m && H_v <= hv_cap) return true;
        free_all();
        const uint32_t nc     = sm / kM5GdpWyBT;
        const size_t n64x128  = static_cast<size_t>(H_v) * nc * (64ULL * 128ULL);
        const size_t n16x128  = static_cast<size_t>(H_v) * nc * (16ULL * 128ULL);
        const size_t n16x64   = static_cast<size_t>(H_v) * nc * (16ULL * 64ULL);
        if (cudaMalloc(&d_w,     n64x128 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_u,     n64x128 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_q_dec, n16x128 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_k_end, n64x128 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_p,     n16x64  * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_keep,  static_cast<size_t>(H_v) * nc * sizeof(float)) != cudaSuccess) {
            free_all();
            return false;
        }
        stripe_m = sm;
        hv_cap   = H_v;
        return true;
    }

    void free_all() {
        auto cf = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_keep); cf(d_p); cf(d_k_end); cf(d_q_dec); cf(d_u); cf(d_w);
        stripe_m = hv_cap = 0u;
    }
};

static inline cudaError_t launch_m5_gdp_wy16_prefill(
    const float* d_qkv,
    const float* d_a_in,
    const float* d_b_in,
    const float* d_a_log,
    const float* d_dt_bias,
    float*       d_state,
    float*       d_y_raw_out,
    M5GdpWyScratch& sc,
    uint32_t M, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v,
    uint32_t H_r, float decay_lower_bound,
    cudaStream_t stream = nullptr, bool enable_pdl = true, uint32_t* out_launches = nullptr)
{
    if (M == 0u || H_k == 0u || H_v == 0u || (H_v % H_k) != 0u ||
        H_r == 0u || H_r > kM5GdpMaxHr || D_k == 0u || D_k > 128u || D_v == 0u || D_v > 128u ||
        !d_qkv || !d_a_in || !d_b_in || !d_a_log || !d_state || !d_y_raw_out) {
        return cudaErrorInvalidValue;
    }
    if (!sc.ensure(M, H_v)) return cudaErrorMemoryAllocation;

    const uint32_t v_tiles = (D_v + 31u) >> 5u;
    uint32_t launches = 0u;
    for (uint32_t m0 = 0u; m0 < M; m0 += sc.stripe_m) {
        const uint32_t cur_m    = ((M - m0) < sc.stripe_m) ? (M - m0) : sc.stripe_m;
        const uint32_t n_chunks = (cur_m + kM5GdpWyBT - 1u) / kM5GdpWyBT;
        cudaError_t err = m5_pdl_launch(
            stream, dim3(n_chunks, H_v), dim3(128u), 0u, enable_pdl,
            k_m5_gdp_wy16_phase1_tc_pdl,
            d_qkv, d_a_in, d_b_in, d_a_log, d_dt_bias,
            sc.d_w, sc.d_u, sc.d_q_dec, sc.d_k_end, sc.d_p, sc.d_keep,
            m0, m0 + cur_m, H_k, H_v, D_k, D_v, H_r, n_chunks, decay_lower_bound);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(
            stream, dim3(v_tiles, H_v), dim3(128u), 0u, enable_pdl,
            k_m5_gdp_wy16_phase2_tc_pdl,
            sc.d_w, sc.d_u, sc.d_q_dec, sc.d_k_end, sc.d_p, sc.d_keep,
            d_state, d_y_raw_out,
            m0, m0 + cur_m, H_v, D_k, D_v, H_r, n_chunks);
        if (err != cudaSuccess) return err;
        launches += 2u;
    }
    if (out_launches) *out_launches = launches;
    return cudaSuccess;
}

/* Per-Head RMSNorm + SiLU / Sigmoid Output Gate (supports D_v up to 256, including odd D_v).
 *   norm_before_gate == 1 (default): RMSNorm(y) * gate(z)
 *   norm_before_gate == 0 (mamba2):  RMSNorm(y * gate(z)) * norm_w
 * Grid = dim3(M, H_v), Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_m5_gdn_post_norm_gate_pdl(
    const float* __restrict__ y_raw,  /* [M, H_v, D_v] */
    const float* __restrict__ z_gate, /* [M, H_v, D_v] nullable */
    const float* __restrict__ norm_w, /* [D_v] or [H_v, D_v] nullable */
    float*       __restrict__ out,    /* [M, H_v, D_v] */
    uint32_t M, uint32_t H_v, uint32_t D_v, float rms_eps, uint32_t z_sig, uint32_t norm_per_head,
    uint32_t norm_before_gate = 1u)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[4];
    __shared__ float s_gy[kM5MaxHeadDim];
    const uint32_t m    = blockIdx.x;
    const uint32_t hv   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && hv < H_v && D_v > 0u && D_v <= kM5MaxHeadDim) {
        const size_t base = (static_cast<size_t>(m) * H_v + hv) * D_v;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D_v; d += 128u) {
            float yv = y_raw[base + d];
            if (norm_before_gate == 0u && z_gate != nullptr) {
                const float zv = z_gate[base + d];
                yv *= (z_sig != 0u) ? sigmoid_f32(zv) : silu_f32(zv);
                s_gy[d] = yv;
            }
            sq = fmaf(yv, yv, sq);
        }
        const float ws = warp_reduce_sum(sq);
        if (lane == 0u) s_wsum[warp] = ws;
        __syncthreads();
        const float tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        const float inv_rms = rsqrtf(tot / static_cast<float>(D_v) + rms_eps);
        const float* nw_row = norm_w ? (norm_per_head ? (norm_w + static_cast<size_t>(hv) * D_v) : norm_w) : nullptr;
        for (uint32_t d = tid; d < D_v; d += 128u) {
            const float nw = nw_row ? __ldg(&nw_row[d]) : 1.0f;
            if (norm_before_gate == 0u) {
                const float gy = (z_gate != nullptr) ? s_gy[d] : y_raw[base + d];
                out[base + d] = gy * inv_rms * nw;
            } else {
                float r = y_raw[base + d] * inv_rms * nw;
                if (z_gate != nullptr) {
                    const float zv = z_gate[base + d];
                    r *= (z_sig != 0u) ? sigmoid_f32(zv) : silu_f32(zv);
                }
                out[base + d] = r;
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 3: `*` Full Sparse Attention (`NoPE`, MQA `n_kv_heads=1`, `HD=256`,
 *          FP8 E4M3 g32 KV Cache + FP8 DSA Indexer `topk=2048`)
 * ============================================================================ */

/* Optional Per-Head RMSNorm on Q (when q_norm_w != nullptr), Grid = dim3(H_q, M), Block = 256 */
__global__ __launch_bounds__(256, 4)
void k_m5_head_rmsnorm_pdl(
    float*       __restrict__ x,      /* [M, H, HD] in-place */
    const float* __restrict__ norm_w, /* [HD] */
    uint32_t M, uint32_t H, uint32_t HD, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[8];
    const uint32_t h    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && h < H && HD > 0u) {
        float* row = x + (static_cast<size_t>(m) * H + h) * HD;
        float sq = 0.0f;
        for (uint32_t d = tid; d < HD; d += 256u) {
            const float v = row[d];
            sq = fmaf(v, v, sq);
        }
        const float ws = warp_reduce_sum(sq);
        if (lane == 0u) s_wsum[warp] = ws;
        __syncthreads();
        const float tot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                          ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
        const float inv_rms = rsqrtf(tot / static_cast<float>(HD) + eps);
        for (uint32_t d = tid; d < HD; d += 256u) {
            const float nw = norm_w ? __ldg(&norm_w[d]) : 1.0f;
            row[d] = row[d] * inv_rms * nw;
        }
    }
    BE_PDL_TAIL();
}

/* Write K [M, H_kv, HD] & V [M, H_kv, HD] into FP8 E4M3 group-32 cache AND/OR BF16 cache.
 * Grid = dim3(H_kv * n_groups, M), Block = 32 (1 warp per 32-dim group -> 0 SMEM, 0 spills!). */
__global__ __launch_bounds__(32, 8)
void k_m5_kv_write_fp8_pdl(
    const float*   __restrict__ k_in,    /* [M, H_kv, HD] */
    const float*   __restrict__ v_in,    /* [M, H_kv, HD] */
    uint8_t*       __restrict__ k_fp8,   /* [max_ctx, H_kv, HD] nullable */
    float*         __restrict__ k_sc,    /* [max_ctx, H_kv, n_groups] nullable */
    uint8_t*       __restrict__ v_fp8,   /* [max_ctx, H_kv, HD] nullable */
    float*         __restrict__ v_sc,    /* [max_ctx, H_kv, n_groups] nullable */
    __nv_bfloat16* __restrict__ k_bf16,  /* [max_ctx, H_kv, HD] nullable */
    __nv_bfloat16* __restrict__ v_bf16,  /* [max_ctx, H_kv, HD] nullable */
    uint32_t M, uint32_t H_kv, uint32_t HD,
    uint32_t pos0_host, uint32_t max_ctx,
    const int32_t* __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    const uint32_t n_groups = (HD + 31u) >> 5u;
    const uint32_t m        = blockIdx.y;
    const uint32_t hg       = blockIdx.x;
    const uint32_t lane     = threadIdx.x;

    if (m < M && hg < H_kv * n_groups) {
        const uint32_t h   = hg / n_groups;
        const uint32_t g   = hg - h * n_groups;
        const uint32_t d   = (g << 5u) + lane;
        const uint32_t pos = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;

        if (pos < max_ctx) {
            const size_t src_base = (static_cast<size_t>(m) * H_kv + h) * HD;
            const size_t dst_base = (static_cast<size_t>(pos) * H_kv + h) * HD;
            const size_t sc_idx   = (static_cast<size_t>(pos) * H_kv + h) * n_groups + g;

            const float kv = (d < HD) ? k_in[src_base + d] : 0.0f;
            const float vv = (d < HD) ? v_in[src_base + d] : 0.0f;

            if (k_fp8 != nullptr && k_sc != nullptr) {
                const float kamax = warp_reduce_max(fabsf(kv));
                const float ksc   = (kamax > 0.0f) ? (kamax / 448.0f) : 1.0f;
                const float kinv  = (kamax > 0.0f) ? (448.0f / kamax) : 0.0f;
                if (d < HD) k_fp8[dst_base + d] = f32_to_fp8_e4m3(kv * kinv);
                if (lane == 0u) k_sc[sc_idx] = ksc;
            }
            if (v_fp8 != nullptr && v_sc != nullptr) {
                const float vamax = warp_reduce_max(fabsf(vv));
                const float vsc   = (vamax > 0.0f) ? (vamax / 448.0f) : 1.0f;
                const float vinv  = (vamax > 0.0f) ? (448.0f / vamax) : 0.0f;
                if (d < HD) v_fp8[dst_base + d] = f32_to_fp8_e4m3(vv * vinv);
                if (lane == 0u) v_sc[sc_idx] = vsc;
            }
            if (k_bf16 != nullptr && d < HD) k_bf16[dst_base + d] = f32_to_bf16_rn_exact(kv);
            if (v_bf16 != nullptr && d < HD) v_bf16[dst_base + d] = f32_to_bf16_rn_exact(vv);
        }
    }
    BE_PDL_TAIL();
}

/* DSA Indexer Key Norm (RMSNorm when k_norm_b == nullptr, LayerNorm when k_norm_b != nullptr)
 * + FP8 E4M3 Cache Write (`k_ix_fp8 [max_ctx, D_ix]` + `k_ix_sc [max_ctx]`).
 * Grid = M, Block = 128. CUDA-Graph safe via d_pos_dev. */
__global__ __launch_bounds__(128, 4)
void k_m5_dsa_k_norm_write_fp8_pdl(
    const float*   __restrict__ k_ix_in,   /* [M, D_ix] */
    const float*   __restrict__ k_norm_w,  /* [D_ix] nullable */
    const float*   __restrict__ k_norm_b,  /* [D_ix] nullable -> RMSNorm if null, LayerNorm if non-null */
    uint8_t*       __restrict__ k_ix_fp8,  /* [max_ctx, D_ix] */
    float*         __restrict__ k_ix_sc,   /* [max_ctx] */
    uint32_t M, uint32_t D_ix, uint32_t pos0_host, uint32_t max_ctx,
    float eps, const int32_t* __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    __shared__ float s_red[4];
    const uint32_t m    = blockIdx.x;
    const uint32_t d    = threadIdx.x;
    const uint32_t warp = d >> 5u;
    const uint32_t lane = d & 31u;

    if (m < M && D_ix > 0u && D_ix <= kM5MaxDsaDim) {
        const uint32_t pos = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const float x = (d < D_ix) ? k_ix_in[static_cast<size_t>(m) * D_ix + d] : 0.0f;

        float mean = 0.0f;
        if (k_norm_b != nullptr) {
            const float ws = warp_reduce_sum(x);
            if (lane == 0u) s_red[warp] = ws;
            __syncthreads();
            mean = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) / static_cast<float>(D_ix);
            __syncthreads();
        }
        const float diff = (d < D_ix) ? (x - mean) : 0.0f;
        const float vs   = warp_reduce_sum(diff * diff);
        if (lane == 0u) s_red[warp] = vs;
        __syncthreads();
        const float var = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) / static_cast<float>(D_ix);
        __syncthreads();

        const float nw = (k_norm_w && d < D_ix) ? __ldg(&k_norm_w[d]) : 1.0f;
        const float nb = (k_norm_b && d < D_ix) ? __ldg(&k_norm_b[d]) : 0.0f;
        const float kn = (d < D_ix) ? (diff * rsqrtf(var + eps) * nw + nb) : 0.0f;

        const float wm = warp_reduce_max(fabsf(kn));
        if (lane == 0u) s_red[warp] = wm;
        __syncthreads();
        const float amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        const float sc   = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
        const float inv  = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

        if (pos < max_ctx) {
            if (d < D_ix) k_ix_fp8[static_cast<size_t>(pos) * D_ix + d] = f32_to_fp8_e4m3(kn * inv);
            if (d == 0u)  k_ix_sc[pos] = sc;
        }
    }
    BE_PDL_TAIL();
}

/* DSA Token-Level FP8 Indexer Scoring Kernel:
 *   score[m, t] = sum_{ih=0}^{H_ix-1} w_ix[m, ih] * max(dot(Q_ix[m, ih], K_ix_fp8[t]), 0.0f)
 *   for causal t <= pos_q, else -inf.
 *   Grid = dim3((score_stride + 3) / 4, M), Block = 128 (4 warps, 1 warp per key t).
 *   Supports H_ix <= 32 (4 Nano, 8 Flash) and D_ix <= 128 (128). Strictly Law-7 0-ULP! */
__device__ __forceinline__ void m5_dsa_score_fp8_body(
    float (&s_q)[kM5MaxDsaHeads][kM5MaxDsaDim],
    float (&s_w)[kM5MaxDsaHeads],
    const float*   __restrict__ q_ix,
    const float*   __restrict__ w_ix,
    const uint8_t* __restrict__ k_ix_fp8,
    const float*   __restrict__ k_ix_sc,
    float*         __restrict__ scores_out,
    uint32_t M, uint32_t H_ix, uint32_t D_ix,
    uint32_t pos0_host, uint32_t score_stride,
    const int32_t* __restrict__ d_pos_dev,
    float weights_scale,
    uint32_t top_k_skip)
{
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t t    = blockIdx.x * 4u + warp;

    if (m < M && H_ix > 0u && H_ix <= kM5MaxDsaHeads && D_ix > 0u && D_ix <= kM5MaxDsaDim) {
        const uint32_t pos_q = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        if (top_k_skip == 0u || pos_q + 1u > top_k_skip) {
            const float* qm = q_ix + static_cast<size_t>(m) * H_ix * D_ix;
            const uint32_t q_tot = H_ix * D_ix;
            for (uint32_t i = tid; i < q_tot; i += 128u) {
                const uint32_t ih = i / D_ix;
                const uint32_t dd = i - ih * D_ix;
                s_q[ih][dd] = qm[i];
            }
            if (tid < H_ix) s_w[tid] = w_ix[static_cast<size_t>(m) * H_ix + tid] * weights_scale;
            __syncthreads();

            if (t < score_stride) {
                if (t <= pos_q) {
                    const float sc = __ldg(&k_ix_sc[t]);
                    const uint8_t* kr = k_ix_fp8 + static_cast<size_t>(t) * D_ix;
                    const uint32_t c0 = lane << 2u;
                    const float k0 = (c0 + 0u < D_ix) ? (fp8_e4m3_to_f32(__ldg(&kr[c0 + 0u])) * sc) : 0.0f;
                    const float k1 = (c0 + 1u < D_ix) ? (fp8_e4m3_to_f32(__ldg(&kr[c0 + 1u])) * sc) : 0.0f;
                    const float k2 = (c0 + 2u < D_ix) ? (fp8_e4m3_to_f32(__ldg(&kr[c0 + 2u])) * sc) : 0.0f;
                    const float k3 = (c0 + 3u < D_ix) ? (fp8_e4m3_to_f32(__ldg(&kr[c0 + 3u])) * sc) : 0.0f;

                    float total = 0.0f;
                    for (uint32_t ih = 0u; ih < H_ix; ++ih) {
                        float p = 0.0f;
                        if (c0 + 0u < D_ix) p = fmaf(s_q[ih][c0 + 0u], k0, p);
                        if (c0 + 1u < D_ix) p = fmaf(s_q[ih][c0 + 1u], k1, p);
                        if (c0 + 2u < D_ix) p = fmaf(s_q[ih][c0 + 2u], k2, p);
                        if (c0 + 3u < D_ix) p = fmaf(s_q[ih][c0 + 3u], k3, p);
                        const float dot = warp_reduce_sum(p);
                        if (lane == 0u && dot > 0.0f) {
                            total = fmaf(dot, s_w[ih], total);
                        }
                    }
                    if (lane == 0u) scores_out[static_cast<size_t>(m) * score_stride + t] = total;
                } else if (lane == 0u) {
                    scores_out[static_cast<size_t>(m) * score_stride + t] = -CUDART_INF_F;
                }
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(128, 2)
void k_m5_dsa_score_fp8_pdl(
    const float*   __restrict__ q_ix,       /* [M, H_ix, D_ix] */
    const float*   __restrict__ w_ix,       /* [M, H_ix] */
    const uint8_t* __restrict__ k_ix_fp8,   /* [max_ctx, D_ix] */
    const float*   __restrict__ k_ix_sc,    /* [max_ctx] */
    float*         __restrict__ scores_out, /* [M, score_stride] */
    uint32_t M, uint32_t H_ix, uint32_t D_ix,
    uint32_t pos0_host, uint32_t score_stride,
    const int32_t* __restrict__ d_pos_dev = nullptr,
    float weights_scale = 1.0f)
{
    BE_PDL_ENTRY();
    __shared__ float s_q[kM5MaxDsaHeads][kM5MaxDsaDim]; /* 16 KiB */
    __shared__ float s_w[kM5MaxDsaHeads];
    m5_dsa_score_fp8_body(s_q, s_w, q_ix, w_ix, k_ix_fp8, k_ix_sc, scores_out,
                          M, H_ix, D_ix, pos0_host, score_stride, d_pos_dev, weights_scale, 0u);
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 2)
void k_m5_dsa_score_fp8_skip_pdl(
    const float*   __restrict__ q_ix,
    const float*   __restrict__ w_ix,
    const uint8_t* __restrict__ k_ix_fp8,
    const float*   __restrict__ k_ix_sc,
    float*         __restrict__ scores_out,
    uint32_t M, uint32_t H_ix, uint32_t D_ix,
    uint32_t pos0_host, uint32_t score_stride,
    const int32_t* __restrict__ d_pos_dev,
    float weights_scale,
    uint32_t top_k_skip)
{
    BE_PDL_ENTRY();
    __shared__ float s_q[kM5MaxDsaHeads][kM5MaxDsaDim]; /* 16 KiB */
    __shared__ float s_w[kM5MaxDsaHeads];
    m5_dsa_score_fp8_body(s_q, s_w, q_ix, w_ix, k_ix_fp8, k_ix_sc, scores_out,
                          M, H_ix, D_ix, pos0_host, score_stride, d_pos_dev, weights_scale, top_k_skip);
    BE_PDL_TAIL();
}

__device__ __forceinline__ uint32_t m5_score_sort_key(float score) {
    const uint32_t u   = __float_as_uint(score);
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return 0u;
    if (mag == 0u) return 0x80000000u;
    return u ^ ((u >> 31u) ? 0xFFFFFFFFu : 0x80000000u);
}

/* Exact Deterministic 4-Pass 8-Bit Radix Top-K Selection (strictly ascending token order,
 * deterministic lowest-index tie-breaking, optional skip_offset pinning recent tokens).
 * Grid = M, Block = 256. 0 spills, Law-7 0-ULP! */
__global__ __launch_bounds__(256, 2)
void k_m5_dsa_radix_topk_pdl(
    const float*   __restrict__ scores,     /* [M, score_stride] */
    int32_t*       __restrict__ topk_out,   /* [M, top_k] ascending */
    uint32_t M, uint32_t pos0_host, uint32_t score_stride,
    uint32_t top_k, uint32_t skip_offset,
    const int32_t* __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    __shared__ int      hist[256];
    __shared__ uint32_t cutoff;
    __shared__ int      need;
    __shared__ int      done;
    __shared__ int      n_higher[8];
    __shared__ int      n_tied[8];
    __shared__ int      off_higher[8];
    __shared__ int      off_tied[8];
    __shared__ int      total_higher;

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    if (m < M && top_k > 0u) {
        const uint32_t pos_q  = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const uint32_t kv_len = pos_q + 1u;
        int32_t* dst = topk_out + static_cast<size_t>(m) * top_k;

        if (kv_len <= top_k) {
            for (uint32_t i = tid; i < top_k; i += 256u) {
                dst[i] = (i < kv_len) ? static_cast<int32_t>(i) : -1;
            }
        } else {
            const float* sc = scores + static_cast<size_t>(m) * score_stride;
            const uint32_t eff_skip = (skip_offset < top_k && skip_offset < kv_len) ? skip_offset : 0u;
            const uint32_t n_cand   = kv_len - eff_skip;
            const uint32_t k_sel    = top_k - eff_skip;

            if (tid == 0u) {
                cutoff = 0u;
                need   = static_cast<int>(k_sel);
                done   = 0;
            }
            __syncthreads();

            for (int pass = 0; pass < 4; ++pass) {
                if (!done) {
                    const int shift = 24 - pass * 8;
                    const uint32_t pmask = (pass == 0) ? 0u : (~0u << (shift + 8));
                    hist[tid] = 0;
                    __syncthreads();

                    for (uint32_t t = tid; t < n_cand; t += 256u) {
                        const uint32_t key = m5_score_sort_key(sc[t]);
                        if ((key & pmask) == cutoff) {
                            atomicAdd(&hist[(key >> shift) & 255u], 1);
                        }
                    }
                    __syncthreads();

                    if (tid == 0u) {
                        uint32_t cur_cut = cutoff;
                        int cur_need = need;
                        int is_done  = 0;
                        for (int bin = 255; bin >= 0; --bin) {
                            const int cnt = hist[bin];
                            if (cnt >= cur_need) {
                                cur_cut |= static_cast<uint32_t>(bin) << shift;
                                if (cnt == cur_need) is_done = 1;
                                break;
                            }
                            cur_need -= cnt;
                        }
                        cutoff = cur_cut;
                        need   = cur_need;
                        done   = is_done;
                    }
                }
                __syncthreads();
            }

            const uint32_t cut_val  = cutoff;
            const uint32_t chunk    = (n_cand + 7u) >> 3u;
            const uint32_t w_beg    = warp * chunk;
            const uint32_t w_end    = (w_beg + chunk < n_cand) ? (w_beg + chunk) : n_cand;
            const uint32_t earlier  = (1u << lane) - 1u;

            /* Pass A: count strictly higher and equal-to-cutoff tokens per warp (ascending ranges!) */
            int hi_c = 0, eq_c = 0;
            for (uint32_t base = w_beg; base < w_end; base += 32u) {
                const uint32_t t = base + lane;
                const bool ok = (t < w_end);
                const uint32_t key = ok ? m5_score_sort_key(sc[t]) : 0u;
                hi_c += __popc(__ballot_sync(0xFFFFFFFFu, ok && (key > cut_val)));
                eq_c += __popc(__ballot_sync(0xFFFFFFFFu, ok && (key == cut_val)));
            }
            if (lane == 0u) {
                n_higher[warp] = hi_c;
                n_tied[warp]   = eq_c;
            }
            __syncthreads();

            if (tid == 0u) {
                int sh = 0, st = 0;
                for (int w = 0; w < 8; ++w) {
                    off_higher[w] = sh;
                    off_tied[w]   = st;
                    sh += n_higher[w];
                    st += n_tied[w];
                }
                total_higher = sh;
            }
            __syncthreads();

            /* Pass B: emit strictly ascending selected tokens (lowest-index tie-break for key == cut_val) */
            const int max_tied_take = static_cast<int>(k_sel) - total_higher;
            int my_tie_seen = off_tied[warp];
            int my_out_base = off_higher[warp];
            /* Count how many tied tokens before this warp were accepted */
            const int prev_tied_accepted = (my_tie_seen < max_tied_take) ? my_tie_seen : max_tied_take;
            int out_cursor = my_out_base + ((prev_tied_accepted > 0) ? prev_tied_accepted : 0);

            for (uint32_t base = w_beg; base < w_end; base += 32u) {
                const uint32_t t = base + lane;
                const bool ok = (t < w_end);
                const uint32_t key = ok ? m5_score_sort_key(sc[t]) : 0u;
                const bool is_hi = ok && (key > cut_val);
                const bool is_eq = ok && (key == cut_val);
                const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
                const int tie_rank = my_tie_seen + __popc(eq_mask & earlier);
                const bool take = is_hi || (is_eq && tie_rank < max_tied_take);
                const uint32_t take_mask = __ballot_sync(0xFFFFFFFFu, take);
                if (take) {
                    const int pos_out = out_cursor + __popc(take_mask & earlier);
                    if (pos_out < static_cast<int>(k_sel)) {
                        dst[pos_out] = static_cast<int32_t>(t);
                    }
                }
                out_cursor  += __popc(take_mask);
                my_tie_seen += __popc(eq_mask);
            }
            __syncthreads();

            /* Append pinned most-recent `eff_skip` tokens in ascending order */
            for (uint32_t i = tid; i < eff_skip; i += 256u) {
                dst[k_sel + i] = static_cast<int32_t>(n_cand + i);
            }
        }
        __syncthreads();
    }
    BE_PDL_TAIL();
}

/* 8-Head-Sharing SMEM NoPE MQA/GQA Sparse/Dense Attention — Split-KV Phase 1:
 *   Grid = dim3(num_splits, H_kv * groups_per_kv, M), Block = 256 (8 warps = up to 8 Q heads
 *   sharing ONE cooperatively loaded BK=4 SMEM K/V tile -> 8x lower KV cache DRAM traffic!).
 *   Supports FP8 E4M3 g32 KV AND BF16 KV, HD <= 256 (including 256 & odd HD), sparse topk_idx
 *   AND dense causal, and writes directly to `out_direct` when num_splits == 1!
 *   Strictly Law-7 0-ULP for fixed num_splits across M=1..16! */
__global__ __launch_bounds__(256, 2)
void k_m5_mqa_sparse_attn_split_pdl(
    const float*         __restrict__ q_in,       /* [M, H_q, HD] */
    const uint8_t*       __restrict__ k_fp8,      /* [max_ctx, H_kv, HD] nullable */
    const float*         __restrict__ k_sc,       /* [max_ctx, H_kv, n_groups] nullable */
    const uint8_t*       __restrict__ v_fp8,      /* [max_ctx, H_kv, HD] nullable */
    const float*         __restrict__ v_sc,       /* [max_ctx, H_kv, n_groups] nullable */
    const __nv_bfloat16* __restrict__ k_bf16,     /* [max_ctx, H_kv, HD] nullable */
    const __nv_bfloat16* __restrict__ v_bf16,     /* [max_ctx, H_kv, HD] nullable */
    const int32_t*       __restrict__ topk_idx,   /* [M, top_k] nullable */
    float*               __restrict__ partial_out,/* [M, H_q, num_splits, 2 + HD] nullable if num_splits==1 */
    float*               __restrict__ direct_out, /* [M, H_q, HD] used when num_splits==1 */
    uint32_t M, uint32_t H_q, uint32_t H_kv, uint32_t HD,
    uint32_t pos0_host, uint32_t top_k, uint32_t num_splits, float attn_scale,
    const int32_t*       __restrict__ d_pos_dev = nullptr)
{
    BE_PDL_ENTRY();
    __shared__ float   s_k[4][kM5MaxHeadDim]; /* 4 KiB */
    __shared__ float   s_v[4][kM5MaxHeadDim]; /* 4 KiB */
    __shared__ int32_t s_tok[4];

    const uint32_t sp   = blockIdx.x;
    const uint32_t blk_h= blockIdx.y;
    const uint32_t m    = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && sp < num_splits && H_kv > 0u && H_q >= H_kv && (H_q % H_kv) == 0u &&
        HD > 0u && HD <= kM5MaxHeadDim)
    {
        const uint32_t g_sz    = H_q / H_kv;
        const uint32_t c_per_kv= (g_sz + 7u) >> 3u;
        const uint32_t h_kv    = blk_h / c_per_kv;
        const uint32_t h_blk   = blk_h - h_kv * c_per_kv;
        const uint32_t h_q_rel = h_blk * 8u + warp;
        const bool     h_valid = (h_kv < H_kv) && (h_q_rel < g_sz);
        const uint32_t h_q     = h_kv * g_sz + h_q_rel;

        const uint32_t pos_q   = (d_pos_dev ? static_cast<uint32_t>(d_pos_dev[0]) : pos0_host) + m;
        const uint32_t kv_len  = pos_q + 1u;
        const bool     sparse  = (topk_idx != nullptr) && (top_k > 0u) && (kv_len > top_k);
        const uint32_t n_act   = sparse ? top_k : kv_len;
        const int32_t* tk_row  = sparse ? (topk_idx + static_cast<size_t>(m) * top_k) : nullptr;
        const uint32_t n_grp   = (HD + 31u) >> 5u;

        /* Partition [0..n_act) deterministically across num_splits */
        const uint32_t chunk = (n_act + num_splits - 1u) / num_splits;
        const uint32_t j_beg = sp * chunk;
        const uint32_t j_end = (j_beg + chunk < n_act) ? (j_beg + chunk) : n_act;

        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
        if (h_valid) {
            const float* qr = q_in + (static_cast<size_t>(m) * H_q + h_q) * HD;
            if (lane +   0u < HD) q0 = qr[lane +   0u];
            if (lane +  32u < HD) q1 = qr[lane +  32u];
            if (lane +  64u < HD) q2 = qr[lane +  64u];
            if (lane +  96u < HD) q3 = qr[lane +  96u];
            if (lane + 128u < HD) q4 = qr[lane + 128u];
            if (lane + 160u < HD) q5 = qr[lane + 160u];
            if (lane + 192u < HD) q6 = qr[lane + 192u];
            if (lane + 224u < HD) q7 = qr[lane + 224u];
        }

        float m_cur = -CUDART_INF_F;
        float l_cur = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (uint32_t j0 = j_beg; j0 < j_end; j0 += 4u) {
            const uint32_t cnt = (j_end - j0 < 4u) ? (j_end - j0) : 4u;
            if (tid < 4u) {
                if (tid < cnt) {
                    const int32_t t = sparse ? tk_row[j0 + tid] : static_cast<int32_t>(j0 + tid);
                    s_tok[tid] = (t >= 0 && static_cast<uint32_t>(t) <= pos_q) ? t : -1;
                } else {
                    s_tok[tid] = -1;
                }
            }
            __syncthreads();

            /* Cooperatively load BK <= 4 K/V vectors into SMEM (256 threads cover all HD <= 256!) */
            for (uint32_t b = 0u; b < cnt; ++b) {
                const int32_t t = s_tok[b];
                float kv = 0.0f, vv = 0.0f;
                if (t >= 0 && tid < HD) {
                    const size_t base = (static_cast<size_t>(t) * H_kv + h_kv) * HD;
                    if (k_bf16 != nullptr && v_bf16 != nullptr) {
                        kv = bf16_to_f32_exact(__ldg(&k_bf16[base + tid]));
                        vv = bf16_to_f32_exact(__ldg(&v_bf16[base + tid]));
                    } else if (k_fp8 != nullptr && k_sc != nullptr && v_fp8 != nullptr && v_sc != nullptr) {
                        const size_t sidx = (static_cast<size_t>(t) * H_kv + h_kv) * n_grp + (tid >> 5u);
                        kv = fp8_e4m3_to_f32(__ldg(&k_fp8[base + tid])) * __ldg(&k_sc[sidx]);
                        vv = fp8_e4m3_to_f32(__ldg(&v_fp8[base + tid])) * __ldg(&v_sc[sidx]);
                    }
                }
                if (tid < kM5MaxHeadDim) {
                    s_k[b][tid] = kv;
                    s_v[b][tid] = vv;
                }
            }
            __syncthreads();

            if (h_valid) {
                for (uint32_t b = 0u; b < cnt; ++b) {
                    if (s_tok[b] < 0) continue;
                    float dot = 0.0f;
                    dot = fmaf(q0, s_k[b][lane +   0u], dot);
                    dot = fmaf(q1, s_k[b][lane +  32u], dot);
                    dot = fmaf(q2, s_k[b][lane +  64u], dot);
                    dot = fmaf(q3, s_k[b][lane +  96u], dot);
                    dot = fmaf(q4, s_k[b][lane + 128u], dot);
                    dot = fmaf(q5, s_k[b][lane + 160u], dot);
                    dot = fmaf(q6, s_k[b][lane + 192u], dot);
                    dot = fmaf(q7, s_k[b][lane + 224u], dot);
                    const float score = warp_reduce_sum(dot) * attn_scale;

                    const float m_new = fmaxf(m_cur, score);
                    const float alpha = (l_cur > 0.0f) ? expf(m_cur - m_new) : 0.0f;
                    const float p     = expf(score - m_new);
                    l_cur = fmaf(l_cur, alpha, p);
                    m_cur = m_new;

                    a0 = fmaf(a0, alpha, p * s_v[b][lane +   0u]);
                    a1 = fmaf(a1, alpha, p * s_v[b][lane +  32u]);
                    a2 = fmaf(a2, alpha, p * s_v[b][lane +  64u]);
                    a3 = fmaf(a3, alpha, p * s_v[b][lane +  96u]);
                    a4 = fmaf(a4, alpha, p * s_v[b][lane + 128u]);
                    a5 = fmaf(a5, alpha, p * s_v[b][lane + 160u]);
                    a6 = fmaf(a6, alpha, p * s_v[b][lane + 192u]);
                    a7 = fmaf(a7, alpha, p * s_v[b][lane + 224u]);
                }
            }
            __syncthreads();
        }

        if (h_valid) {
            if (num_splits == 1u && direct_out != nullptr) {
                const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
                float* dst = direct_out + (static_cast<size_t>(m) * H_q + h_q) * HD;
                if (lane +   0u < HD) dst[lane +   0u] = a0 * inv_l;
                if (lane +  32u < HD) dst[lane +  32u] = a1 * inv_l;
                if (lane +  64u < HD) dst[lane +  64u] = a2 * inv_l;
                if (lane +  96u < HD) dst[lane +  96u] = a3 * inv_l;
                if (lane + 128u < HD) dst[lane + 128u] = a4 * inv_l;
                if (lane + 160u < HD) dst[lane + 160u] = a5 * inv_l;
                if (lane + 192u < HD) dst[lane + 192u] = a6 * inv_l;
                if (lane + 224u < HD) dst[lane + 224u] = a7 * inv_l;
            } else if (partial_out != nullptr) {
                const size_t p_stride = static_cast<size_t>(2u + HD);
                float* dst = partial_out + ((static_cast<size_t>(m) * H_q + h_q) * num_splits + sp) * p_stride;
                if (lane == 0u) { dst[0] = m_cur; dst[1] = l_cur; }
                float* adst = dst + 2u;
                if (lane +   0u < HD) adst[lane +   0u] = a0;
                if (lane +  32u < HD) adst[lane +  32u] = a1;
                if (lane +  64u < HD) adst[lane +  64u] = a2;
                if (lane +  96u < HD) adst[lane +  96u] = a3;
                if (lane + 128u < HD) adst[lane + 128u] = a4;
                if (lane + 160u < HD) adst[lane + 160u] = a5;
                if (lane + 192u < HD) adst[lane + 192u] = a6;
                if (lane + 224u < HD) adst[lane + 224u] = a7;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Split-KV Deterministic Reduce Phase 2: Grid = dim3(H_q, M), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_m5_mqa_split_reduce_pdl(
    const float* __restrict__ partial_in, /* [M, H_q, num_splits, 2 + HD] */
    float*       __restrict__ out,        /* [M, H_q, HD] */
    uint32_t M, uint32_t H_q, uint32_t HD, uint32_t num_splits)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t d = threadIdx.x;

    if (m < M && h < H_q && d < HD && num_splits > 0u) {
        const size_t p_stride = static_cast<size_t>(2u + HD);
        const float* base = partial_in + (static_cast<size_t>(m) * H_q + h) * num_splits * p_stride;

        float m_max = -CUDART_INF_F;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const float ls = base[s * p_stride + 1u];
            if (ls > 0.0f) m_max = fmaxf(m_max, base[s * p_stride + 0u]);
        }

        float l_tot = 0.0f;
        float acc   = 0.0f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const float ms = base[s * p_stride + 0u];
            const float ls = base[s * p_stride + 1u];
            if (ls > 0.0f) {
                const float w = expf(ms - m_max);
                l_tot = fmaf(ls, w, l_tot);
                acc   = fmaf(base[s * p_stride + 2u + d], w, acc);
            }
        }
        out[(static_cast<size_t>(m) * H_q + h) * HD + d] = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 4: `E` Latent MoE Native Roofline Kernels (`MXFP4` + `BF16` + Router)
 *   - Router: NORMALIZED_SIGMOID + load_balancing_bias in score space, routed_scale=3.16
 *   - M=1..16: 0-sync Dedup + Cooperative Weight-Sharing Law-7 0-ULP Decode/Verify
 *   - M>=17:   0-sync GPU Group Plan + Grouped BF16 TC `mma.m16n8k16` Prefill
 * ============================================================================ */

struct M5MoeMxfp4Proj {
    uint32_t E = 0u, N = 0u, K = 0u;
    uint32_t row_offset = 0u;
    uint32_t stride_n   = 0u;
    const uint32_t* d_w = nullptr; /* [E, stride_n, K/8] packed E2M1 nibbles (also valid for U8 [E, stride_n, K/2]) */
    const uint8_t*  d_s = nullptr; /* [E, stride_n, K/32] UE8M0 block-32 scales */

    __host__ __device__ __forceinline__ uint32_t eff_stride_n() const {
        return (stride_n != 0u) ? stride_n : N;
    }
};

struct M5MoeBf16Proj {
    uint32_t E = 0u, N = 0u, K = 0u;
    uint32_t row_offset = 0u;
    uint32_t stride_n   = 0u;
    const __nv_bfloat16* d_w = nullptr; /* [E, stride_n, K] */

    __host__ __device__ __forceinline__ uint32_t eff_stride_n() const {
        return (stride_n != 0u) ? stride_n : N;
    }
};

/* NORMALIZED_SIGMOID + load_balancing_bias Router (supports E <= 2048, top_k <= 32).
 *   p[e]     = sigmoid(logits[m, e])
 *   score[e] = (bias_on_logits ? logits[m, e] : p[e]) + (bias ? bias[e] : 0)
 *   Select top_k experts by descending score[e] (lowest expert id tie-break),
 *   w[k]     = (p[id_k] / (sum_j p[id_j] + 1e-20f)) * routed_scale.
 * Grid = M, Block = 256. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_router_norm_sigmoid_pdl(
    const float* __restrict__ logits,       /* [M, E] */
    const float* __restrict__ lb_bias,      /* [E] nullable */
    int32_t*     __restrict__ top_ids,      /* [M, top_k] */
    float*       __restrict__ top_w,        /* [M, top_k] */
    uint32_t M, uint32_t E, uint32_t top_k, float routed_scale,
    uint32_t bias_on_logits = 0u)
{
    BE_PDL_ENTRY();
    __shared__ float    s_p[kM5MaxRouterE];
    __shared__ float    s_sc[kM5MaxRouterE];
    __shared__ float    s_best_v[8];
    __shared__ int32_t  s_best_i[8];
    __shared__ int32_t  s_sel_i[kM5MaxTopK];
    __shared__ float    s_sel_p[kM5MaxTopK];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && E > 0u && E <= kM5MaxRouterE && top_k > 0u && top_k <= kM5MaxTopK && top_k <= E) {
        const float* row = logits + static_cast<size_t>(m) * E;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float lg = row[e];
            const float p  = sigmoid_f32(lg);
            const float b  = lb_bias ? __ldg(&lb_bias[e]) : 0.0f;
            s_p[e]  = p;
            s_sc[e] = (bias_on_logits ? lg : p) + b;
        }
        __syncthreads();

        for (uint32_t k = 0u; k < top_k; ++k) {
            float   bv = -CUDART_INF_F;
            int32_t bi = static_cast<int32_t>(E);
            for (uint32_t e = tid; e < E; e += 256u) {
                const float v = s_sc[e];
                if (v > bv || (v == bv && static_cast<int32_t>(e) < bi)) {
                    bv = v;
                    bi = static_cast<int32_t>(e);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                s_best_v[warp] = bv;
                s_best_i[warp] = bi;
            }
            __syncthreads();

            if (tid == 0u) {
                float   gv = s_best_v[0];
                int32_t gi = s_best_i[0];
                for (uint32_t w = 1u; w < 8u; ++w) {
                    if (s_best_v[w] > gv || (s_best_v[w] == gv && s_best_i[w] < gi)) {
                        gv = s_best_v[w];
                        gi = s_best_i[w];
                    }
                }
                s_sel_i[k] = gi;
                s_sel_p[k] = s_p[gi];
                s_sc[gi]   = -CUDART_INF_F;
            }
            __syncthreads();
        }

        if (tid == 0u) {
            float sum_p = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) sum_p += s_sel_p[k];
            const float mul = routed_scale / (sum_p + 1e-20f);
            int32_t* dst_i = top_ids + static_cast<size_t>(m) * top_k;
            float*   dst_w = top_w   + static_cast<size_t>(m) * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                dst_i[k] = s_sel_i[k];
                dst_w[k] = s_sel_p[k] * mul;
            }
        }
    }
    BE_PDL_TAIL();
}

/* 0-Sync On-Device Route Deduplicator for M=1..16 Cooperative Weight Sharing (C in [1..8]).
 * Grid = 1, Block = 256. Supports M*top_k <= 256. EP filters [ep_start, ep_end). */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_dedup_m16_pdl(
    const int32_t* __restrict__ top_ids, /* [M * top_k] */
    int32_t*       __restrict__ u_exp,   /* [M * top_k] local expert id */
    uint32_t*      __restrict__ u_cnt,   /* [M * top_k] multiplicity in [1..8] */
    uint32_t*      __restrict__ u_slots, /* [M * top_k, 8] slot indices (m*top_k + k) */
    uint32_t*      __restrict__ num_u,   /* [1] */
    uint32_t M, uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    __shared__ int32_t s_ids[256];
    __shared__ uint8_t s_visited[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t n_slots = M * top_k;

    if (n_slots <= 256u) {
        if (tid < n_slots) {
            s_ids[tid]     = top_ids[tid];
            s_visited[tid] = 0u;
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t nu = 0u;
            for (uint32_t i = 0u; i < n_slots; ++i) {
                if (s_visited[i]) continue;
                const int32_t eid = s_ids[i];
                if (eid < static_cast<int32_t>(ep_start) || eid >= static_cast<int32_t>(ep_end)) {
                    s_visited[i] = 1u;
                    continue;
                }
                const int32_t loc_e = eid - static_cast<int32_t>(ep_start);
                uint32_t c = 0u;
                for (uint32_t j = i; j < n_slots; ++j) {
                    if (!s_visited[j] && s_ids[j] == eid) {
                        if (c == 0u) {
                            u_exp[nu] = loc_e;
                        }
                        u_slots[nu * 8u + c] = j;
                        s_visited[j] = 1u;
                        ++c;
                        if (c == 8u) {
                            u_cnt[nu] = 8u;
                            ++nu;
                            c = 0u;
                        }
                    }
                }
                if (c > 0u) {
                    u_cnt[nu] = c;
                    ++nu;
                }
            }
            num_u[0] = nu;
        }
    }
    BE_PDL_TAIL();
}

/* Native Roofline OCP MXFP4 (E2M1 + UE8M0 g32) Fused Gate+Up+SwiGLU for M=1..16 (Law-7 0-ULP!).
 * Grid = dim3((N + 3) / 4, max_u), Block = 128 (4 warps = 4 output rows/CTA).
 * Streaming LDG.128.EF (`load_u4_l1_noalloc`), exact same FMA order for C=1 and C=2..8! */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_mxfp4_gu_swiglu_pdl(
    M5MoeMxfp4Proj gate,
    M5MoeMxfp4Proj up,
    const float*    __restrict__ x_in,    /* [M, K] */
    const int32_t*  __restrict__ u_exp,   /* [max_u] */
    const uint32_t* __restrict__ u_cnt,   /* [max_u] */
    const uint32_t* __restrict__ u_slots, /* [max_u, 8] */
    const uint32_t* __restrict__ num_u,   /* [1] */
    float*          __restrict__ act_out, /* [M * top_k, N] */
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    const uint32_t u    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (u < num_u[0] && row < gate.N && (gate.K & 31u) == 0u) {
        const uint32_t loc_e = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c     = u_cnt[u];
        const uint32_t K     = gate.K;
        const uint32_t n4    = K >> 5u;
        const uint32_t wpr   = K >> 3u;
        const uint32_t gpr   = K >> 5u;

        const size_t gr = static_cast<size_t>(loc_e) * gate.eff_stride_n() + gate.row_offset + row;
        const size_t ur = static_cast<size_t>(loc_e) * up.eff_stride_n()   + up.row_offset   + row;
        const uint4*   wg4 = reinterpret_cast<const uint4*>(gate.d_w + gr * wpr);
        const uint4*   wu4 = reinterpret_cast<const uint4*>(up.d_w   + ur * wpr);
        const uint8_t* sg  = gate.d_s + gr * gpr;
        const uint8_t* su  = up.d_s   + ur * gpr;

        if (c == 1u) {
            const uint32_t sl  = u_slots[u * 8u];
            const uint32_t tok = sl / top_k;
            const float4*  x4  = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(tok) * K);
            float ag = 0.0f, au = 0.0f;
            for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                const uint4 vg = load_u4_l1_noalloc(wg4, i4);
                const uint4 vu = load_u4_l1_noalloc(wu4, i4);
                const float scg = decode_ue8m0_f32(__ldg(&sg[i4]));
                const float scu = decode_ue8m0_f32(__ldg(&su[i4]));
                const uint32_t x0 = i4 << 3u;
                const float4 a0 = __ldg(&x4[x0 + 0u]), a1 = __ldg(&x4[x0 + 1u]);
                const float4 a2 = __ldg(&x4[x0 + 2u]), a3 = __ldg(&x4[x0 + 3u]);
                const float4 a4 = __ldg(&x4[x0 + 4u]), a5 = __ldg(&x4[x0 + 5u]);
                const float4 a6 = __ldg(&x4[x0 + 6u]), a7 = __ldg(&x4[x0 + 7u]);
                ag += m5_dot_fp4_u32_8(vg.x, a0, a1, scg);
                ag += m5_dot_fp4_u32_8(vg.y, a2, a3, scg);
                ag += m5_dot_fp4_u32_8(vg.z, a4, a5, scg);
                ag += m5_dot_fp4_u32_8(vg.w, a6, a7, scg);
                au += m5_dot_fp4_u32_8(vu.x, a0, a1, scu);
                au += m5_dot_fp4_u32_8(vu.y, a2, a3, scu);
                au += m5_dot_fp4_u32_8(vu.z, a4, a5, scu);
                au += m5_dot_fp4_u32_8(vu.w, a6, a7, scu);
            }
            ag = warp_reduce_sum(ag);
            au = warp_reduce_sum(au);
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl) * gate.N + row] = silu_f32(ag) * au;
            }
        } else {
            /* C in [2..8]: process in 4-slot register passes so 0 spills across ALL 4 Blackwell arches! */
            for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
                const uint32_t pc = (c - p0 < 4u) ? (c - p0) : 4u;
                const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
                const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
                const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
                const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
                const float4* x4_0 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl0 / top_k) * K);
                const float4* x4_1 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl1 / top_k) * K);
                const float4* x4_2 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl2 / top_k) * K);
                const float4* x4_3 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl3 / top_k) * K);

                float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

                for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                    const uint4 vg = load_u4_l1_noalloc(wg4, i4);
                    const uint4 vu = load_u4_l1_noalloc(wu4, i4);
                    const float scg = decode_ue8m0_f32(__ldg(&sg[i4]));
                    const float scu = decode_ue8m0_f32(__ldg(&su[i4]));
                    #pragma unroll 1
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wdg = (q == 0u) ? vg.x : ((q == 1u) ? vg.y : ((q == 2u) ? vg.z : vg.w));
                        const uint32_t wdu = (q == 0u) ? vu.x : ((q == 1u) ? vu.y : ((q == 2u) ? vu.z : vu.w));
                        const float2 g01 = m5_cvt_e2m1x2_f32x2( wdg         & 0xFFu);
                        const float2 g23 = m5_cvt_e2m1x2_f32x2((wdg >>  8u) & 0xFFu);
                        const float2 g45 = m5_cvt_e2m1x2_f32x2((wdg >> 16u) & 0xFFu);
                        const float2 g67 = m5_cvt_e2m1x2_f32x2((wdg >> 24u) & 0xFFu);
                        const float2 u01 = m5_cvt_e2m1x2_f32x2( wdu         & 0xFFu);
                        const float2 u23 = m5_cvt_e2m1x2_f32x2((wdu >>  8u) & 0xFFu);
                        const float2 u45 = m5_cvt_e2m1x2_f32x2((wdu >> 16u) & 0xFFu);
                        const float2 u67 = m5_cvt_e2m1x2_f32x2((wdu >> 24u) & 0xFFu);
                        const float g0 = g01.x, g1 = g01.y, g2 = g23.x, g3 = g23.y;
                        const float g4 = g45.x, g5 = g45.y, g6 = g67.x, g7 = g67.y;
                        const float u0 = u01.x, u1 = u01.y, u2 = u23.x, u3 = u23.y;
                        const float u4 = u45.x, u5 = u45.y, u6 = u67.x, u7 = u67.y;
                        const uint32_t xo = (i4 << 3u) + (q << 1u);
                        {
                            const float4 a0 = __ldg(&x4_0[xo]), a1 = __ldg(&x4_0[xo + 1u]);
                            ag0 += m5_dot_fp4_pre8(g0, g1, g2, g3, g4, g5, g6, g7, a0, a1, scg);
                            au0 += m5_dot_fp4_pre8(u0, u1, u2, u3, u4, u5, u6, u7, a0, a1, scu);
                        }
                        if (pc > 1u) {
                            const float4 a0 = __ldg(&x4_1[xo]), a1 = __ldg(&x4_1[xo + 1u]);
                            ag1 += m5_dot_fp4_pre8(g0, g1, g2, g3, g4, g5, g6, g7, a0, a1, scg);
                            au1 += m5_dot_fp4_pre8(u0, u1, u2, u3, u4, u5, u6, u7, a0, a1, scu);
                        }
                        if (pc > 2u) {
                            const float4 a0 = __ldg(&x4_2[xo]), a1 = __ldg(&x4_2[xo + 1u]);
                            ag2 += m5_dot_fp4_pre8(g0, g1, g2, g3, g4, g5, g6, g7, a0, a1, scg);
                            au2 += m5_dot_fp4_pre8(u0, u1, u2, u3, u4, u5, u6, u7, a0, a1, scu);
                        }
                        if (pc > 3u) {
                            const float4 a0 = __ldg(&x4_3[xo]), a1 = __ldg(&x4_3[xo + 1u]);
                            ag3 += m5_dot_fp4_pre8(g0, g1, g2, g3, g4, g5, g6, g7, a0, a1, scg);
                            au3 += m5_dot_fp4_pre8(u0, u1, u2, u3, u4, u5, u6, u7, a0, a1, scu);
                        }
                    }
                }
                ag0 = warp_reduce_sum(ag0); au0 = warp_reduce_sum(au0);
                ag1 = warp_reduce_sum(ag1); au1 = warp_reduce_sum(au1);
                ag2 = warp_reduce_sum(ag2); au2 = warp_reduce_sum(au2);
                ag3 = warp_reduce_sum(ag3); au3 = warp_reduce_sum(au3);
                if (lane == 0u) {
                    act_out[static_cast<size_t>(sl0) * gate.N + row] = silu_f32(ag0) * au0;
                    if (pc > 1u) act_out[static_cast<size_t>(sl1) * gate.N + row] = silu_f32(ag1) * au1;
                    if (pc > 2u) act_out[static_cast<size_t>(sl2) * gate.N + row] = silu_f32(ag2) * au2;
                    if (pc > 3u) act_out[static_cast<size_t>(sl3) * gate.N + row] = silu_f32(ag3) * au3;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native Roofline OCP MXFP4 (E2M1 + UE8M0 g32) MoE Down-Proj for M=1..16 (Law-7 0-ULP!). */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_mxfp4_down_pdl(
    M5MoeMxfp4Proj down,
    const float*    __restrict__ act_in,   /* [M * top_k, K] */
    const int32_t*  __restrict__ u_exp,    /* [max_u] */
    const uint32_t* __restrict__ u_cnt,    /* [max_u] */
    const uint32_t* __restrict__ u_slots,  /* [max_u, 8] */
    const uint32_t* __restrict__ num_u,    /* [1] */
    float*          __restrict__ down_out) /* [M * top_k, N] */
{
    BE_PDL_ENTRY();
    const uint32_t u    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (u < num_u[0] && row < down.N && (down.K & 31u) == 0u) {
        const uint32_t loc_e = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c     = u_cnt[u];
        const uint32_t K     = down.K;
        const uint32_t n4    = K >> 5u;
        const uint32_t wpr   = K >> 3u;
        const uint32_t gpr   = K >> 5u;

        const size_t dr = static_cast<size_t>(loc_e) * down.eff_stride_n() + down.row_offset + row;
        const uint4*   wd4 = reinterpret_cast<const uint4*>(down.d_w + dr * wpr);
        const uint8_t* sd  = down.d_s + dr * gpr;

        if (c == 1u) {
            const uint32_t sl = u_slots[u * 8u];
            const float4*  x4 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl) * K);
            float acc = 0.0f;
            for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                const uint4 vd = m5_ld_stream_u4_l256(wd4, i4);
                const float sc = decode_ue8m0_f32(__ldg(&sd[i4]));
                const uint32_t x0 = i4 << 3u;
                acc += m5_dot_fp4_u32_8(vd.x, __ldg(&x4[x0 + 0u]), __ldg(&x4[x0 + 1u]), sc);
                acc += m5_dot_fp4_u32_8(vd.y, __ldg(&x4[x0 + 2u]), __ldg(&x4[x0 + 3u]), sc);
                acc += m5_dot_fp4_u32_8(vd.z, __ldg(&x4[x0 + 4u]), __ldg(&x4[x0 + 5u]), sc);
                acc += m5_dot_fp4_u32_8(vd.w, __ldg(&x4[x0 + 6u]), __ldg(&x4[x0 + 7u]), sc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0u) down_out[static_cast<size_t>(sl) * down.N + row] = acc;
        } else {
            for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
                const uint32_t pc = (c - p0 < 4u) ? (c - p0) : 4u;
                const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
                const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
                const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
                const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
                const float4* x4_0 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl0) * K);
                const float4* x4_1 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl1) * K);
                const float4* x4_2 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl2) * K);
                const float4* x4_3 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl3) * K);

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                    const uint4 vd = m5_ld_stream_u4_l256(wd4, i4);
                    const float sc = decode_ue8m0_f32(__ldg(&sd[i4]));
                    #pragma unroll 1
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wd = (q == 0u) ? vd.x : ((q == 1u) ? vd.y : ((q == 2u) ? vd.z : vd.w));
                        const float2 w01 = m5_cvt_e2m1x2_f32x2( wd         & 0xFFu);
                        const float2 w23 = m5_cvt_e2m1x2_f32x2((wd >>  8u) & 0xFFu);
                        const float2 w45 = m5_cvt_e2m1x2_f32x2((wd >> 16u) & 0xFFu);
                        const float2 w67 = m5_cvt_e2m1x2_f32x2((wd >> 24u) & 0xFFu);
                        const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;
                        const float w4 = w45.x, w5 = w45.y, w6 = w67.x, w7 = w67.y;
                        const uint32_t xo = (i4 << 3u) + (q << 1u);
                        a0 += m5_dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(&x4_0[xo]), __ldg(&x4_0[xo + 1u]), sc);
                        if (pc > 1u) a1 += m5_dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(&x4_1[xo]), __ldg(&x4_1[xo + 1u]), sc);
                        if (pc > 2u) a2 += m5_dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(&x4_2[xo]), __ldg(&x4_2[xo + 1u]), sc);
                        if (pc > 3u) a3 += m5_dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(&x4_3[xo]), __ldg(&x4_3[xo + 1u]), sc);
                    }
                }
                a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
                a2 = warp_reduce_sum(a2); a3 = warp_reduce_sum(a3);
                if (lane == 0u) {
                    down_out[static_cast<size_t>(sl0) * down.N + row] = a0;
                    if (pc > 1u) down_out[static_cast<size_t>(sl1) * down.N + row] = a1;
                    if (pc > 2u) down_out[static_cast<size_t>(sl2) * down.N + row] = a2;
                    if (pc > 3u) down_out[static_cast<size_t>(sl3) * down.N + row] = a3;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native 3D BF16 MoE Fused Gate+Up+SwiGLU for M=1..16 (Law-7 0-ULP, supports arbitrary odd K/N!). */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_bf16_gu_swiglu_pdl(
    M5MoeBf16Proj gate,
    M5MoeBf16Proj up,
    const float*    __restrict__ x_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ num_u,
    float*          __restrict__ act_out,
    uint32_t top_k)
{
    BE_PDL_ENTRY();
    const uint32_t u    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (u < num_u[0] && row < gate.N) {
        const uint32_t loc_e = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c     = u_cnt[u];
        const uint32_t K     = gate.K;
        const size_t gr = static_cast<size_t>(loc_e) * gate.eff_stride_n() + gate.row_offset + row;
        const size_t ur = static_cast<size_t>(loc_e) * up.eff_stride_n()   + up.row_offset   + row;
        const __nv_bfloat16* wg = gate.d_w + gr * K;
        const __nv_bfloat16* wu = up.d_w   + ur * K;

        for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
            const uint32_t pc = (c - p0 < 4u) ? (c - p0) : 4u;
            const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
            const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
            const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
            const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
            const float* x0 = x_in + static_cast<size_t>(sl0 / top_k) * K;
            const float* x1 = x_in + static_cast<size_t>(sl1 / top_k) * K;
            const float* x2 = x_in + static_cast<size_t>(sl2 / top_k) * K;
            const float* x3 = x_in + static_cast<size_t>(sl3 / top_k) * K;

            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                const float g = bf16_to_f32_exact(__ldg(&wg[k]));
                const float v = bf16_to_f32_exact(__ldg(&wu[k]));
                const float v0 = __ldg(&x0[k]);
                ag0 = fmaf(g, v0, ag0); au0 = fmaf(v, v0, au0);
                if (pc > 1u) { const float vx = __ldg(&x1[k]); ag1 = fmaf(g, vx, ag1); au1 = fmaf(v, vx, au1); }
                if (pc > 2u) { const float vx = __ldg(&x2[k]); ag2 = fmaf(g, vx, ag2); au2 = fmaf(v, vx, au2); }
                if (pc > 3u) { const float vx = __ldg(&x3[k]); ag3 = fmaf(g, vx, ag3); au3 = fmaf(v, vx, au3); }
            }
            ag0 = warp_reduce_sum(ag0); au0 = warp_reduce_sum(au0);
            ag1 = warp_reduce_sum(ag1); au1 = warp_reduce_sum(au1);
            ag2 = warp_reduce_sum(ag2); au2 = warp_reduce_sum(au2);
            ag3 = warp_reduce_sum(ag3); au3 = warp_reduce_sum(au3);
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl0) * gate.N + row] = silu_f32(ag0) * au0;
                if (pc > 1u) act_out[static_cast<size_t>(sl1) * gate.N + row] = silu_f32(ag1) * au1;
                if (pc > 2u) act_out[static_cast<size_t>(sl2) * gate.N + row] = silu_f32(ag2) * au2;
                if (pc > 3u) act_out[static_cast<size_t>(sl3) * gate.N + row] = silu_f32(ag3) * au3;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native 3D BF16 MoE Down-Proj for M=1..16 (Law-7 0-ULP, supports arbitrary odd K/N!). */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_bf16_down_pdl(
    M5MoeBf16Proj down,
    const float*    __restrict__ act_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ num_u,
    float*          __restrict__ down_out)
{
    BE_PDL_ENTRY();
    const uint32_t u    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (u < num_u[0] && row < down.N) {
        const uint32_t loc_e = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c     = u_cnt[u];
        const uint32_t K     = down.K;
        const size_t dr = static_cast<size_t>(loc_e) * down.eff_stride_n() + down.row_offset + row;
        const __nv_bfloat16* wd = down.d_w + dr * K;

        for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
            const uint32_t pc = (c - p0 < 4u) ? (c - p0) : 4u;
            const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
            const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
            const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
            const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
            const float* x0 = act_in + static_cast<size_t>(sl0) * K;
            const float* x1 = act_in + static_cast<size_t>(sl1) * K;
            const float* x2 = act_in + static_cast<size_t>(sl2) * K;
            const float* x3 = act_in + static_cast<size_t>(sl3) * K;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                const float w = bf16_to_f32_exact(__ldg(&wd[k]));
                a0 = fmaf(w, __ldg(&x0[k]), a0);
                if (pc > 1u) a1 = fmaf(w, __ldg(&x1[k]), a1);
                if (pc > 2u) a2 = fmaf(w, __ldg(&x2[k]), a2);
                if (pc > 3u) a3 = fmaf(w, __ldg(&x3[k]), a3);
            }
            a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
            a2 = warp_reduce_sum(a2); a3 = warp_reduce_sum(a3);
            if (lane == 0u) {
                down_out[static_cast<size_t>(sl0) * down.N + row] = a0;
                if (pc > 1u) down_out[static_cast<size_t>(sl1) * down.N + row] = a1;
                if (pc > 2u) down_out[static_cast<size_t>(sl2) * down.N + row] = a2;
                if (pc > 3u) down_out[static_cast<size_t>(sl3) * down.N + row] = a3;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic Weighted MoE Output Reduction (strictly k=0..top_k-1, EP-filtered, 0-ULP Law-7!).
 * Grid = dim3((L_out + 255) / 256, M), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_m5_moe_weighted_reduce_pdl(
    const float*   __restrict__ down_slots, /* [M * top_k, L_out] */
    const int32_t* __restrict__ top_ids,    /* [M, top_k] */
    const float*   __restrict__ top_w,      /* [M, top_k] */
    float*         __restrict__ y_out,      /* [M, L_out] */
    uint32_t M, uint32_t top_k, uint32_t L_out, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (m < M && c < L_out) {
        const size_t base = static_cast<size_t>(m) * top_k;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = top_ids[base + k];
            if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                acc = fmaf(down_slots[(base + k) * L_out + c], top_w[base + k], acc);
            }
        }
        y_out[static_cast<size_t>(m) * L_out + c] = acc;
    }
    BE_PDL_TAIL();
}

/* Zero-Sync GPU-Native Group Plan & BM=64 Tile Scheduler for M>=17 TC MoE Prefill.
 * Grid = 1, Block = 256. Supports E_loc <= 1024. */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_group_plan_pdl(
    const int32_t* __restrict__ top_ids,     /* [M * top_k] */
    int32_t*       __restrict__ sorted_tok,  /* [M * top_k] */
    int32_t*       __restrict__ sorted_slot, /* [M * top_k] original route slot (m*top_k + k) */
    int32_t*       __restrict__ tile_exp,    /* [max_tiles] */
    uint32_t*      __restrict__ tile_m0,     /* [max_tiles] */
    uint32_t*      __restrict__ tile_mc,     /* [max_tiles] */
    uint32_t*      __restrict__ num_tiles,   /* [1] */
    uint32_t M, uint32_t top_k, uint32_t ep_start, uint32_t E_loc, uint32_t max_tiles)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[1024];
    __shared__ uint32_t s_cur[1024];

    const uint32_t tid = threadIdx.x;
    const uint32_t n_slots = M * top_k;
    const uint32_t ep_end  = ep_start + E_loc;

    if (E_loc > 0u && E_loc <= 1024u) {
        for (uint32_t e = tid; e < E_loc; e += 256u) s_cnt[e] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < n_slots; i += 256u) {
            const int32_t eid = top_ids[i];
            if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                atomicAdd(&s_cnt[static_cast<uint32_t>(eid) - ep_start], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t off = 0u;
            uint32_t nt  = 0u;
            for (uint32_t e = 0u; e < E_loc; ++e) {
                const uint32_t c = s_cnt[e];
                s_cur[e] = off;
                for (uint32_t t0 = 0u; t0 < c && nt < max_tiles; t0 += kM5TcBM) {
                    const uint32_t tc = (c - t0 < kM5TcBM) ? (c - t0) : kM5TcBM;
                    tile_exp[nt] = static_cast<int32_t>(e);
                    tile_m0[nt]  = off + t0;
                    tile_mc[nt]  = tc;
                    ++nt;
                }
                off += c;
            }
            num_tiles[0] = nt;
        }
        __syncthreads();

        for (uint32_t i = tid; i < n_slots; i += 256u) {
            const int32_t eid = top_ids[i];
            if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
                const uint32_t le  = static_cast<uint32_t>(eid) - ep_start;
                const uint32_t dst = atomicAdd(&s_cur[le], 1u);
                sorted_tok[dst]  = static_cast<int32_t>(i / top_k);
                sorted_slot[dst] = static_cast<int32_t>(i);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core (`mma.m16n8k16`) MXFP4 Fused Gate+Up+SwiGLU Prefill!
 *   BM=64, BN=64, BK=64, Block=256 (8 warps = 4 M-warps x 2 N-warps; 27.6 KiB SMEM, 0 spills!).
 *   Grid = dim3((N + 63) / 64, max_tiles). */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_mxfp4_tc_gu_pdl(
    M5MoeMxfp4Proj gate,
    M5MoeMxfp4Proj up,
    const float*    __restrict__ x_in,       /* [M, K] */
    const int32_t*  __restrict__ sorted_tok, /* [total] */
    const int32_t*  __restrict__ tile_exp,   /* [max_tiles] */
    const uint32_t* __restrict__ tile_m0,    /* [max_tiles] */
    const uint32_t* __restrict__ tile_mc,    /* [max_tiles] */
    const uint32_t* __restrict__ num_tiles,  /* [1] */
    float*          __restrict__ act_sorted) /* [total, N] */
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A [kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_Bg[kM5TcBN][kM5TcLd];
    __shared__ __align__(16) uint16_t s_Bu[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_tok[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < gate.N && (gate.K & 31u) == 0u) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = gate.K;
        const uint32_t wpr   = K >> 3u;
        const uint32_t gpr   = K >> 5u;

        if (tid < kM5TcBM) {
            s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        }
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;  /* 0..3 */
        const uint32_t warp_n = warp & 1u;   /* 0..1 */
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;

        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float cg0[4] = {0, 0, 0, 0}, cg1[4] = {0, 0, 0, 0}, cg2[4] = {0, 0, 0, 0}, cg3[4] = {0, 0, 0, 0};
        float cu0[4] = {0, 0, 0, 0}, cu1[4] = {0, 0, 0, 0}, cu2[4] = {0, 0, 0, 0}, cu3[4] = {0, 0, 0, 0};

        const size_t e_g_base = static_cast<size_t>(loc_e) * gate.eff_stride_n() + gate.row_offset;
        const size_t e_u_base = static_cast<size_t>(loc_e) * up.eff_stride_n()   + up.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            /* 1. Cooperatively load A[64, 64] FP32 -> BF16 (256 threads x 8 float2 = 4096 elems) */
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;         /* 0..63 */
                const uint32_t c2 = (idx & 31u) << 1u; /* 0..62 step 2 */
                const int32_t tok = s_tok[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (tok >= 0 && (k0 + c2 + 1u) < K) {
                    const float2 f2 = *reinterpret_cast<const float2*>(
                        x_in + static_cast<size_t>(tok) * K + k0 + c2);
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);
            }

            /* 2. Cooperatively stream & dequantize MXFP4 Bg[64, 64] & Bu[64, 64] -> BF16
             *    64 rows x 2 groups of 32 = 128 groups (tid 0..127 -> gate, tid 128..255 -> up!) */
            {
                const bool is_up = (tid >= 128u);
                const uint32_t lt = tid & 127u;
                const uint32_t r  = lt >> 1u;      /* 0..63 */
                const uint32_t g2 = lt & 1u;       /* 0 or 1 (32-col group inside BK=64) */
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g2 << 5u);
                uint16_t* dst = is_up ? &s_Bu[r][g2 << 5u] : &s_Bg[r][g2 << 5u];
                if (gn < gate.N && gk < K) {
                    const size_t row_abs = (is_up ? e_u_base : e_g_base) + gn;
                    const uint32_t* wbase = is_up ? up.d_w : gate.d_w;
                    const uint8_t*  sbase = is_up ? up.d_s : gate.d_s;
                    const uint4* w4p = reinterpret_cast<const uint4*>(wbase + row_abs * wpr);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 5u);
                    const float sc = decode_ue8m0_f32(__ldg(&sbase[row_abs * gpr + (gk >> 5u)]));
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wd = (q == 0u) ? v.x : ((q == 1u) ? v.y : ((q == 2u) ? v.z : v.w));
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 0u]) = m5_e2m1x2_scale_bf16x2( wd         & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 2u]) = m5_e2m1x2_scale_bf16x2((wd >>  8u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 4u]) = m5_e2m1x2_scale_bf16x2((wd >> 16u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 6u]) = m5_e2m1x2_scale_bf16x2((wd >> 24u) & 0xFFu, sc);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t z = 0u; z < 16u; ++z) *reinterpret_cast<uint32_t*>(&dst[z * 2u]) = 0u;
                }
            }
            __syncthreads();

            /* 3. 4x k-step BF16 Tensor-Core MMA `m16n8k16` */
            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rbg[2], rbu[2];
                    const uint32_t br = wn0 + (ns << 3u) + b_ldm_r;
                    m5_ldmatrix_x2(rbg, &s_Bg[br][kk + b_ldm_c]);
                    m5_ldmatrix_x2(rbu, &s_Bu[br][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(cg0[ns], cg1[ns], cg2[ns], cg3[ns], ra[0], ra[1], ra[2], ra[3], rbg[0], rbg[1]);
                    mma_m16n8k16_bf16(cu0[ns], cu1[ns], cu2[ns], cu3[ns], ra[0], ra[1], ra[2], ra[3], rbu[0], rbu[1]);
                }
            }
            __syncthreads();
        }

        /* 4. Epilogue: silu(gate) * up -> act_sorted[m0 + r, n0 + c] */
        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t c0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t c1 = c0 + 1u;
            if (r0 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r0) * gate.N;
                if (c0 < gate.N) dr[c0] = silu_f32(cg0[ns]) * cu0[ns];
                if (c1 < gate.N) dr[c1] = silu_f32(cg1[ns]) * cu1[ns];
            }
            if (r1 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r1) * gate.N;
                if (c0 < gate.N) dr[c0] = silu_f32(cg2[ns]) * cu2[ns];
                if (c1 < gate.N) dr[c1] = silu_f32(cg3[ns]) * cu3[ns];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core (`mma.m16n8k16`) MXFP4 MoE Down-Proj Prefill (ATOMIC-FREE!).
 *   Writes deterministically to down_slots[sorted_slot[m0 + r], col] (0 atomicAdd -> 0 NONDET_ATOMG_F32!),
 *   followed by deterministic k_m5_moe_weighted_reduce_pdl. BM=64, BN=64, BK=64, 18.4 KiB SMEM, 0 spills! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_mxfp4_tc_down_pdl(
    M5MoeMxfp4Proj down,
    const float*    __restrict__ act_sorted,  /* [total, K] */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const int32_t*  __restrict__ tile_exp,    /* [max_tiles] */
    const uint32_t* __restrict__ tile_m0,     /* [max_tiles] */
    const uint32_t* __restrict__ tile_mc,     /* [max_tiles] */
    const uint32_t* __restrict__ num_tiles,   /* [1] */
    float*          __restrict__ down_slots)  /* [M * top_k, N] direct coalesced stores */
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_B[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_slot[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < down.N && (down.K & 31u) == 0u) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = down.K;
        const uint32_t wpr   = K >> 3u;
        const uint32_t gpr   = K >> 5u;

        if (tid < kM5TcBM) {
            s_slot[tid] = (tid < mc) ? sorted_slot[m0 + tid] : -1;
        }
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;
        const uint32_t warp_n = warp & 1u;
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;

        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
        const size_t e_base = static_cast<size_t>(loc_e) * down.eff_stride_n() + down.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                float v0 = 0.0f, v1 = 0.0f;
                if (r < mc && (k0 + c2 + 1u) < K) {
                    const float2 f2 = *reinterpret_cast<const float2*>(
                        act_sorted + static_cast<size_t>(m0 + r) * K + k0 + c2);
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);
            }

            if (tid < 128u) {
                const uint32_t r  = tid >> 1u;
                const uint32_t g2 = tid & 1u;
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g2 << 5u);
                uint16_t* dst = &s_B[r][g2 << 5u];
                if (gn < down.N && gk < K) {
                    const size_t row_abs = e_base + gn;
                    const uint4* w4p = reinterpret_cast<const uint4*>(down.d_w + row_abs * wpr);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 5u);
                    const float sc = decode_ue8m0_f32(__ldg(&down.d_s[row_abs * gpr + (gk >> 5u)]));
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wd = (q == 0u) ? v.x : ((q == 1u) ? v.y : ((q == 2u) ? v.z : v.w));
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 0u]) = m5_e2m1x2_scale_bf16x2( wd         & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 2u]) = m5_e2m1x2_scale_bf16x2((wd >>  8u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 4u]) = m5_e2m1x2_scale_bf16x2((wd >> 16u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 6u]) = m5_e2m1x2_scale_bf16x2((wd >> 24u) & 0xFFu, sc);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t z = 0u; z < 16u; ++z) *reinterpret_cast<uint32_t*>(&dst[z * 2u]) = 0u;
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    m5_ldmatrix_x2(rb, &s_B[wn0 + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            __syncthreads();
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        const int32_t sl0 = (r0 < mc) ? s_slot[r0] : -1;
        const int32_t sl1 = (r1 < mc) ? s_slot[r1] : -1;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t col1 = col0 + 1u;
            if (sl0 >= 0) {
                float* dst = down_slots + static_cast<size_t>(sl0) * down.N;
                if (col0 < down.N) dst[col0] = c0[ns];
                if (col1 < down.N) dst[col1] = c1[ns];
            }
            if (sl1 >= 0) {
                float* dst = down_slots + static_cast<size_t>(sl1) * down.N;
                if (col0 < down.N) dst[col0] = c2[ns];
                if (col1 < down.N) dst[col1] = c3[ns];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core (`mma.m16n8k16`) BF16 Fused Gate+Up+SwiGLU Prefill! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_bf16_tc_gu_pdl(
    M5MoeBf16Proj gate,
    M5MoeBf16Proj up,
    const float*    __restrict__ x_in,
    const int32_t*  __restrict__ sorted_tok,
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ act_sorted)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A [kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_Bg[kM5TcBN][kM5TcLd];
    __shared__ __align__(16) uint16_t s_Bu[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_tok[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < gate.N) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = gate.K;

        if (tid < kM5TcBM) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t wr0    = (warp >> 1u) * 16u;
        const uint32_t wn0    = (warp & 1u) * 32u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float cg0[4] = {0, 0, 0, 0}, cg1[4] = {0, 0, 0, 0}, cg2[4] = {0, 0, 0, 0}, cg3[4] = {0, 0, 0, 0};
        float cu0[4] = {0, 0, 0, 0}, cu1[4] = {0, 0, 0, 0}, cu2[4] = {0, 0, 0, 0}, cu3[4] = {0, 0, 0, 0};

        const size_t e_g_base = static_cast<size_t>(loc_e) * gate.eff_stride_n() + gate.row_offset;
        const size_t e_u_base = static_cast<size_t>(loc_e) * up.eff_stride_n()   + up.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                const int32_t tok = s_tok[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (tok >= 0) {
                    const float* xr = x_in + static_cast<size_t>(tok) * K;
                    if (k0 + c2 + 0u < K) v0 = xr[k0 + c2 + 0u];
                    if (k0 + c2 + 1u < K) v1 = xr[k0 + c2 + 1u];
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);

                const uint32_t gn = n0 + r;
                uint16_t g0 = 0u, g1 = 0u, u0 = 0u, u1 = 0u;
                if (gn < gate.N) {
                    const uint16_t* gp = reinterpret_cast<const uint16_t*>(gate.d_w + (e_g_base + gn) * K);
                    const uint16_t* up_p = reinterpret_cast<const uint16_t*>(up.d_w + (e_u_base + gn) * K);
                    if (k0 + c2 + 0u < K) { g0 = __ldg(&gp[k0 + c2 + 0u]); u0 = __ldg(&up_p[k0 + c2 + 0u]); }
                    if (k0 + c2 + 1u < K) { g1 = __ldg(&gp[k0 + c2 + 1u]); u1 = __ldg(&up_p[k0 + c2 + 1u]); }
                }
                s_Bg[r][c2 + 0u] = g0; s_Bg[r][c2 + 1u] = g1;
                s_Bu[r][c2 + 0u] = u0; s_Bu[r][c2 + 1u] = u1;
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rbg[2], rbu[2];
                    const uint32_t br = wn0 + (ns << 3u) + b_ldm_r;
                    m5_ldmatrix_x2(rbg, &s_Bg[br][kk + b_ldm_c]);
                    m5_ldmatrix_x2(rbu, &s_Bu[br][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(cg0[ns], cg1[ns], cg2[ns], cg3[ns], ra[0], ra[1], ra[2], ra[3], rbg[0], rbg[1]);
                    mma_m16n8k16_bf16(cu0[ns], cu1[ns], cu2[ns], cu3[ns], ra[0], ra[1], ra[2], ra[3], rbu[0], rbu[1]);
                }
            }
            __syncthreads();
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t c0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t c1 = c0 + 1u;
            if (r0 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r0) * gate.N;
                if (c0 < gate.N) dr[c0] = silu_f32(cg0[ns]) * cu0[ns];
                if (c1 < gate.N) dr[c1] = silu_f32(cg1[ns]) * cu1[ns];
            }
            if (r1 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r1) * gate.N;
                if (c0 < gate.N) dr[c0] = silu_f32(cg2[ns]) * cu2[ns];
                if (c1 < gate.N) dr[c1] = silu_f32(cg3[ns]) * cu3[ns];
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core (`mma.m16n8k16`) BF16 MoE Down-Proj Prefill (ATOMIC-FREE!). */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_bf16_tc_down_pdl(
    M5MoeBf16Proj down,
    const float*    __restrict__ act_sorted,
    const int32_t*  __restrict__ sorted_slot,
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ down_slots)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_B[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_slot[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < down.N) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = down.K;

        if (tid < kM5TcBM) {
            s_slot[tid] = (tid < mc) ? sorted_slot[m0 + tid] : -1;
        }
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t wr0    = (warp >> 1u) * 16u;
        const uint32_t wn0    = (warp & 1u) * 32u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
        const size_t e_base = static_cast<size_t>(loc_e) * down.eff_stride_n() + down.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                float v0 = 0.0f, v1 = 0.0f;
                if (r < mc) {
                    const float* ar = act_sorted + static_cast<size_t>(m0 + r) * K;
                    if (k0 + c2 + 0u < K) v0 = ar[k0 + c2 + 0u];
                    if (k0 + c2 + 1u < K) v1 = ar[k0 + c2 + 1u];
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);

                const uint32_t gn = n0 + r;
                uint16_t b0 = 0u, b1 = 0u;
                if (gn < down.N) {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(down.d_w + (e_base + gn) * K);
                    if (k0 + c2 + 0u < K) b0 = __ldg(&bp[k0 + c2 + 0u]);
                    if (k0 + c2 + 1u < K) b1 = __ldg(&bp[k0 + c2 + 1u]);
                }
                s_B[r][c2 + 0u] = b0; s_B[r][c2 + 1u] = b1;
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    m5_ldmatrix_x2(rb, &s_B[wn0 + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            __syncthreads();
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        const int32_t sl0 = (r0 < mc) ? s_slot[r0] : -1;
        const int32_t sl1 = (r1 < mc) ? s_slot[r1] : -1;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t col1 = col0 + 1u;
            if (sl0 >= 0) {
                float* dst = down_slots + static_cast<size_t>(sl0) * down.N;
                if (col0 < down.N) dst[col0] = c0[ns];
                if (col1 < down.N) dst[col1] = c1[ns];
            }
            if (sl1 >= 0) {
                float* dst = down_slots + static_cast<size_t>(sl1) * down.N;
                if (col0 < down.N) dst[col0] = c2[ns];
                if (col1 < down.N) dst[col1] = c3[ns];
            }
        }
    }
    BE_PDL_TAIL();
}

__device__ __forceinline__ float m5_clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
    const float v = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(x * inv_clamp_scale)) : x;
    return v * v;
}

__device__ __forceinline__ float m5_qwarp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

/* Dedicated Ultra-Low-Register M==1 Non-Gated 2-Matrix OCP MXFP4 (w1 -> clamped_relu2) Kernel:
 *   Quarter-warp (8 lanes/row, 16 rows/CTA -> 8*16B = 128B full cache-line loads at K=768 & K=1536,
 *   ZERO idle lanes, ZERO dedup launch, <=48 regs for maximum DRAM MLP on GB10!).
 *   Exact same lane/reduction order as k_m5_moe_mxfp4_w1_relu2_pdl -> strict Law-7 0-ULP!
 *   Grid = dim3((N + 15) / 16, top_k), Block = 128. */
__global__ __launch_bounds__(128, 6)
void k_m5_moe_mxfp4_w1_relu2_m1_pdl(
    M5MoeMxfp4Proj w1,
    const float*   __restrict__ x_in,    /* [1, K] */
    const int32_t* __restrict__ top_ids, /* [top_k] */
    float*         __restrict__ act_out, /* [top_k, N] */
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end,
    float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    const uint32_t k   = blockIdx.y;
    const uint32_t qw  = threadIdx.x >> 3u; /* 0..15 quarter-warp */
    const uint32_t l8  = threadIdx.x & 7u;  /* 0..7 lane in quarter-warp */
    const uint32_t row = blockIdx.x * 16u + qw;

    if (k < top_k && row < w1.N && (w1.K & 31u) == 0u) {
        const int32_t eid = top_ids[k];
        if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
            const uint32_t loc_e = static_cast<uint32_t>(eid) - ep_start;
            const uint32_t K     = w1.K;
            const uint32_t n4    = K >> 5u;
            const uint32_t wpr   = K >> 3u;
            const uint32_t gpr   = K >> 5u;
            const size_t   wr    = static_cast<size_t>(loc_e) * w1.eff_stride_n() + w1.row_offset + row;
            const uint4*   w4    = reinterpret_cast<const uint4*>(w1.d_w + wr * wpr);
            const uint8_t* sw    = w1.d_s + wr * gpr;
            const float4*  x4    = reinterpret_cast<const float4*>(x_in);

            float acc = 0.0f;
            for (uint32_t i4 = l8; i4 < n4; i4 += 8u) {
                const uint4 vw = m5_ld_stream_u4_l256(w4, i4);
                const float sc = decode_ue8m0_f32(__ldg(&sw[i4]));
                const uint32_t x0 = i4 << 3u;
                acc += m5_dot_fp4_u32_8(vw.x, __ldg(&x4[x0 + 0u]), __ldg(&x4[x0 + 1u]), sc);
                acc += m5_dot_fp4_u32_8(vw.y, __ldg(&x4[x0 + 2u]), __ldg(&x4[x0 + 3u]), sc);
                acc += m5_dot_fp4_u32_8(vw.z, __ldg(&x4[x0 + 4u]), __ldg(&x4[x0 + 5u]), sc);
                acc += m5_dot_fp4_u32_8(vw.w, __ldg(&x4[x0 + 6u]), __ldg(&x4[x0 + 7u]), sc);
            }
            acc = m5_qwarp_reduce_sum(acc);
            if (l8 == 0u) {
                act_out[static_cast<size_t>(k) * w1.N + row] = m5_clamped_relu2(acc, clamp_scale, inv_clamp_scale);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Dedicated Ultra-Low-Register M==1 OCP MXFP4 Down-Proj Kernel:
 *   Warp (32 lanes/row, 4 rows/CTA), ZERO dedup launch, <=48 regs for 6+ CTAs/SM DRAM MLP!
 *   Exact same lane/reduction order as k_m5_moe_mxfp4_down_pdl -> strict Law-7 0-ULP!
 *   Grid = dim3((N + 3) / 4, top_k), Block = 128. */
__global__ __launch_bounds__(128, 6)
void k_m5_moe_mxfp4_down_m1_pdl(
    M5MoeMxfp4Proj down,
    const float*   __restrict__ act_in,   /* [top_k, K] */
    const int32_t* __restrict__ top_ids,  /* [top_k] */
    float*         __restrict__ down_out, /* [top_k, N] */
    uint32_t top_k, uint32_t ep_start, uint32_t ep_end)
{
    BE_PDL_ENTRY();
    const uint32_t k    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (k < top_k && row < down.N && (down.K & 31u) == 0u) {
        const int32_t eid = top_ids[k];
        if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
            const uint32_t loc_e = static_cast<uint32_t>(eid) - ep_start;
            const uint32_t K     = down.K;
            const uint32_t n4    = K >> 5u;
            const uint32_t wpr   = K >> 3u;
            const uint32_t gpr   = K >> 5u;
            const size_t   dr    = static_cast<size_t>(loc_e) * down.eff_stride_n() + down.row_offset + row;
            const uint4*   wd4   = reinterpret_cast<const uint4*>(down.d_w + dr * wpr);
            const uint8_t* sd    = down.d_s + dr * gpr;
            const float4*  x4    = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(k) * K);

            float acc = 0.0f;
            for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                const uint4 vd = m5_ld_stream_u4_l256(wd4, i4);
                const float sc = decode_ue8m0_f32(__ldg(&sd[i4]));
                const uint32_t x0 = i4 << 3u;
                acc += m5_dot_fp4_u32_8(vd.x, __ldg(&x4[x0 + 0u]), __ldg(&x4[x0 + 1u]), sc);
                acc += m5_dot_fp4_u32_8(vd.y, __ldg(&x4[x0 + 2u]), __ldg(&x4[x0 + 3u]), sc);
                acc += m5_dot_fp4_u32_8(vd.z, __ldg(&x4[x0 + 4u]), __ldg(&x4[x0 + 5u]), sc);
                acc += m5_dot_fp4_u32_8(vd.w, __ldg(&x4[x0 + 6u]), __ldg(&x4[x0 + 7u]), sc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0u) {
                down_out[static_cast<size_t>(k) * down.N + row] = acc;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native Roofline Non-Gated 2-Matrix OCP MXFP4 (w1 -> clamped_relu2) MoE for M=2..16 (Law-7 0-ULP!).
 *   Quarter-warp (8 lanes/row, 16 rows/CTA) keeps 100% coalesced 128B cache-line loads at K=768 (24 groups)
 *   & K=1536 (48 groups), 0 spills across all 4 Blackwell arches, streaming LDG.128.EF!
 *   Grid = dim3((N + 15) / 16, max_u), Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_mxfp4_w1_relu2_pdl(
    M5MoeMxfp4Proj w1,
    const float*    __restrict__ x_in,    /* [M, K] */
    const int32_t*  __restrict__ u_exp,   /* [max_u] */
    const uint32_t* __restrict__ u_cnt,   /* [max_u] */
    const uint32_t* __restrict__ u_slots, /* [max_u, 8] */
    const uint32_t* __restrict__ num_u,   /* [1] */
    float*          __restrict__ act_out, /* [M * top_k, N] */
    uint32_t top_k, float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    const uint32_t u   = blockIdx.y;
    const uint32_t qw  = threadIdx.x >> 3u; /* 0..15 quarter-warp */
    const uint32_t l8  = threadIdx.x & 7u;  /* 0..7 lane in quarter-warp */
    const uint32_t row = blockIdx.x * 16u + qw;

    if (u < num_u[0] && w1.N > 0u && (w1.K & 31u) == 0u) {
        const uint32_t safe_row = (row < w1.N) ? row : (w1.N - 1u);
        const uint32_t loc_e    = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c        = u_cnt[u];
        const uint32_t K        = w1.K;
        const uint32_t n4       = K >> 5u;
        const uint32_t wpr      = K >> 3u;
        const uint32_t gpr      = K >> 5u;

        const size_t wr = static_cast<size_t>(loc_e) * w1.eff_stride_n() + w1.row_offset + safe_row;
        const uint4*   w4 = reinterpret_cast<const uint4*>(w1.d_w + wr * wpr);
        const uint8_t* sw = w1.d_s + wr * gpr;

        if (c == 1u) {
            const uint32_t sl  = u_slots[u * 8u];
            const uint32_t tok = sl / top_k;
            const float4*  x4  = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(tok) * K);
            float acc = 0.0f;
            for (uint32_t i4 = l8; i4 < n4; i4 += 8u) {
                const uint4 vw = m5_ld_stream_u4_l256(w4, i4);
                const float sc = decode_ue8m0_f32(__ldg(&sw[i4]));
                const uint32_t x0 = i4 << 3u;
                acc += m5_dot_fp4_u32_8(vw.x, __ldg(&x4[x0 + 0u]), __ldg(&x4[x0 + 1u]), sc);
                acc += m5_dot_fp4_u32_8(vw.y, __ldg(&x4[x0 + 2u]), __ldg(&x4[x0 + 3u]), sc);
                acc += m5_dot_fp4_u32_8(vw.z, __ldg(&x4[x0 + 4u]), __ldg(&x4[x0 + 5u]), sc);
                acc += m5_dot_fp4_u32_8(vw.w, __ldg(&x4[x0 + 6u]), __ldg(&x4[x0 + 7u]), sc);
            }
            acc = m5_qwarp_reduce_sum(acc);
            if (l8 == 0u && row < w1.N) {
                act_out[static_cast<size_t>(sl) * w1.N + row] = m5_clamped_relu2(acc, clamp_scale, inv_clamp_scale);
            }
        } else {
            for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
                const uint32_t pc  = (c - p0 < 4u) ? (c - p0) : 4u;
                const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
                const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
                const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
                const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
                const float4* x4_0 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl0 / top_k) * K);
                const float4* x4_1 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl1 / top_k) * K);
                const float4* x4_2 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl2 / top_k) * K);
                const float4* x4_3 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl3 / top_k) * K);

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t i4 = l8; i4 < n4; i4 += 8u) {
                    const uint4 vw = m5_ld_stream_u4_l256(w4, i4);
                    const float sc = decode_ue8m0_f32(__ldg(&sw[i4]));
                    #pragma unroll 1
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wd = (q == 0u) ? vw.x : ((q == 1u) ? vw.y : ((q == 2u) ? vw.z : vw.w));
                        const float2 f01 = m5_cvt_e2m1x2_f32x2( wd         & 0xFFu);
                        const float2 f23 = m5_cvt_e2m1x2_f32x2((wd >>  8u) & 0xFFu);
                        const float2 f45 = m5_cvt_e2m1x2_f32x2((wd >> 16u) & 0xFFu);
                        const float2 f67 = m5_cvt_e2m1x2_f32x2((wd >> 24u) & 0xFFu);
                        const float f0 = f01.x, f1 = f01.y, f2 = f23.x, f3 = f23.y;
                        const float f4 = f45.x, f5 = f45.y, f6 = f67.x, f7 = f67.y;
                        const uint32_t xo = (i4 << 3u) + (q << 1u);
                        a0 += m5_dot_fp4_pre8(f0, f1, f2, f3, f4, f5, f6, f7, __ldg(&x4_0[xo]), __ldg(&x4_0[xo + 1u]), sc);
                        if (pc > 1u) a1 += m5_dot_fp4_pre8(f0, f1, f2, f3, f4, f5, f6, f7, __ldg(&x4_1[xo]), __ldg(&x4_1[xo + 1u]), sc);
                        if (pc > 2u) a2 += m5_dot_fp4_pre8(f0, f1, f2, f3, f4, f5, f6, f7, __ldg(&x4_2[xo]), __ldg(&x4_2[xo + 1u]), sc);
                        if (pc > 3u) a3 += m5_dot_fp4_pre8(f0, f1, f2, f3, f4, f5, f6, f7, __ldg(&x4_3[xo]), __ldg(&x4_3[xo + 1u]), sc);
                    }
                }
                a0 = m5_qwarp_reduce_sum(a0); a1 = m5_qwarp_reduce_sum(a1);
                a2 = m5_qwarp_reduce_sum(a2); a3 = m5_qwarp_reduce_sum(a3);
                if (l8 == 0u && row < w1.N) {
                    act_out[static_cast<size_t>(sl0) * w1.N + row] = m5_clamped_relu2(a0, clamp_scale, inv_clamp_scale);
                    if (pc > 1u) act_out[static_cast<size_t>(sl1) * w1.N + row] = m5_clamped_relu2(a1, clamp_scale, inv_clamp_scale);
                    if (pc > 2u) act_out[static_cast<size_t>(sl2) * w1.N + row] = m5_clamped_relu2(a2, clamp_scale, inv_clamp_scale);
                    if (pc > 3u) act_out[static_cast<size_t>(sl3) * w1.N + row] = m5_clamped_relu2(a3, clamp_scale, inv_clamp_scale);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core (`mma.m16n8k16`) Non-Gated MXFP4 w1 + clamped_relu2 Prefill!
 *   BM=64, BN=64, BK=64, Block=256, 18.4 KiB SMEM (2x occupancy vs gated GU!), 0 spills! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_mxfp4_tc_w1_relu2_pdl(
    M5MoeMxfp4Proj w1,
    const float*    __restrict__ x_in,       /* [M, K] */
    const int32_t*  __restrict__ sorted_tok, /* [total] */
    const int32_t*  __restrict__ tile_exp,   /* [max_tiles] */
    const uint32_t* __restrict__ tile_m0,    /* [max_tiles] */
    const uint32_t* __restrict__ tile_mc,    /* [max_tiles] */
    const uint32_t* __restrict__ num_tiles,  /* [1] */
    float*          __restrict__ act_sorted, /* [total, N] */
    float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_B[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_tok[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < w1.N && (w1.K & 31u) == 0u) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = w1.K;
        const uint32_t wpr   = K >> 3u;
        const uint32_t gpr   = K >> 5u;

        if (tid < kM5TcBM) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t wr0    = (warp >> 1u) * 16u;
        const uint32_t wn0    = (warp & 1u) * 32u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
        const size_t e_base = static_cast<size_t>(loc_e) * w1.eff_stride_n() + w1.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                const int32_t tok = s_tok[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (tok >= 0 && (k0 + c2 + 1u) < K) {
                    const float2 f2 = *reinterpret_cast<const float2*>(
                        x_in + static_cast<size_t>(tok) * K + k0 + c2);
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);
            }

            if (tid < 128u) {
                const uint32_t r  = tid >> 1u;
                const uint32_t g2 = tid & 1u;
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g2 << 5u);
                uint16_t* dst = &s_B[r][g2 << 5u];
                if (gn < w1.N && gk < K) {
                    const size_t row_abs = e_base + gn;
                    const uint4* w4p = reinterpret_cast<const uint4*>(w1.d_w + row_abs * wpr);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 5u);
                    const float sc = decode_ue8m0_f32(__ldg(&w1.d_s[row_abs * gpr + (gk >> 5u)]));
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t wd = (q == 0u) ? v.x : ((q == 1u) ? v.y : ((q == 2u) ? v.z : v.w));
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 0u]) = m5_e2m1x2_scale_bf16x2( wd         & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 2u]) = m5_e2m1x2_scale_bf16x2((wd >>  8u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 4u]) = m5_e2m1x2_scale_bf16x2((wd >> 16u) & 0xFFu, sc);
                        *reinterpret_cast<uint32_t*>(&dst[q * 8u + 6u]) = m5_e2m1x2_scale_bf16x2((wd >> 24u) & 0xFFu, sc);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t z = 0u; z < 16u; ++z) *reinterpret_cast<uint32_t*>(&dst[z * 2u]) = 0u;
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    m5_ldmatrix_x2(rb, &s_B[wn0 + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            __syncthreads();
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t col1 = col0 + 1u;
            if (r0 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r0) * w1.N;
                if (col0 < w1.N) dr[col0] = m5_clamped_relu2(c0[ns], clamp_scale, inv_clamp_scale);
                if (col1 < w1.N) dr[col1] = m5_clamped_relu2(c1[ns], clamp_scale, inv_clamp_scale);
            }
            if (r1 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r1) * w1.N;
                if (col0 < w1.N) dr[col0] = m5_clamped_relu2(c2[ns], clamp_scale, inv_clamp_scale);
                if (col1 < w1.N) dr[col1] = m5_clamped_relu2(c3[ns], clamp_scale, inv_clamp_scale);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native 3D Non-Gated BF16 w1 + clamped_relu2 MoE for M=1..16 (Law-7 0-ULP, odd K/N safe!). */
__global__ __launch_bounds__(128, 4)
void k_m5_moe_bf16_w1_relu2_pdl(
    M5MoeBf16Proj w1,
    const float*    __restrict__ x_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ num_u,
    float*          __restrict__ act_out,
    uint32_t top_k, float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    const uint32_t u    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (u < num_u[0] && row < w1.N) {
        const uint32_t loc_e = static_cast<uint32_t>(u_exp[u]);
        const uint32_t c     = u_cnt[u];
        const uint32_t K     = w1.K;
        const size_t wr = static_cast<size_t>(loc_e) * w1.eff_stride_n() + w1.row_offset + row;
        const __nv_bfloat16* wg = w1.d_w + wr * K;

        for (uint32_t p0 = 0u; p0 < c; p0 += 4u) {
            const uint32_t pc  = (c - p0 < 4u) ? (c - p0) : 4u;
            const uint32_t sl0 = u_slots[u * 8u + p0 + 0u];
            const uint32_t sl1 = (pc > 1u) ? u_slots[u * 8u + p0 + 1u] : sl0;
            const uint32_t sl2 = (pc > 2u) ? u_slots[u * 8u + p0 + 2u] : sl0;
            const uint32_t sl3 = (pc > 3u) ? u_slots[u * 8u + p0 + 3u] : sl0;
            const float* x0 = x_in + static_cast<size_t>(sl0 / top_k) * K;
            const float* x1 = x_in + static_cast<size_t>(sl1 / top_k) * K;
            const float* x2 = x_in + static_cast<size_t>(sl2 / top_k) * K;
            const float* x3 = x_in + static_cast<size_t>(sl3 / top_k) * K;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                const float g = bf16_to_f32_exact(__ldg(&wg[k]));
                a0 = fmaf(g, __ldg(&x0[k]), a0);
                if (pc > 1u) a1 = fmaf(g, __ldg(&x1[k]), a1);
                if (pc > 2u) a2 = fmaf(g, __ldg(&x2[k]), a2);
                if (pc > 3u) a3 = fmaf(g, __ldg(&x3[k]), a3);
            }
            a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
            a2 = warp_reduce_sum(a2); a3 = warp_reduce_sum(a3);
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl0) * w1.N + row] = m5_clamped_relu2(a0, clamp_scale, inv_clamp_scale);
                if (pc > 1u) act_out[static_cast<size_t>(sl1) * w1.N + row] = m5_clamped_relu2(a1, clamp_scale, inv_clamp_scale);
                if (pc > 2u) act_out[static_cast<size_t>(sl2) * w1.N + row] = m5_clamped_relu2(a2, clamp_scale, inv_clamp_scale);
                if (pc > 3u) act_out[static_cast<size_t>(sl3) * w1.N + row] = m5_clamped_relu2(a3, clamp_scale, inv_clamp_scale);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-Sync Grouped BF16 Tensor-Core Non-Gated BF16 w1 + clamped_relu2 Prefill! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_bf16_tc_w1_relu2_pdl(
    M5MoeBf16Proj w1,
    const float*    __restrict__ x_in,
    const int32_t*  __restrict__ sorted_tok,
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ act_sorted,
    float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[kM5TcBM][kM5TcLd];
    __shared__ __align__(16) uint16_t s_B[kM5TcBN][kM5TcLd];
    __shared__ int32_t s_tok[kM5TcBM];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kM5TcBN;

    if (t_idx < num_tiles[0] && n0 < w1.N) {
        const uint32_t loc_e = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0    = tile_m0[t_idx];
        const uint32_t mc    = tile_mc[t_idx];
        const uint32_t K     = w1.K;

        if (tid < kM5TcBM) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t wr0    = (warp >> 1u) * 16u;
        const uint32_t wn0    = (warp & 1u) * 32u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
        const size_t e_base = static_cast<size_t>(loc_e) * w1.eff_stride_n() + w1.row_offset;

        for (uint32_t k0 = 0u; k0 < K; k0 += kM5TcBK) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2 = (idx & 31u) << 1u;
                const int32_t tok = s_tok[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (tok >= 0) {
                    const float* xr = x_in + static_cast<size_t>(tok) * K;
                    if (k0 + c2 + 0u < K) v0 = xr[k0 + c2 + 0u];
                    if (k0 + c2 + 1u < K) v1 = xr[k0 + c2 + 1u];
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2]) = pack_bf16x2_u32(v0, v1);

                const uint32_t gn = n0 + r;
                uint16_t b0 = 0u, b1 = 0u;
                if (gn < w1.N) {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(w1.d_w + (e_base + gn) * K);
                    if (k0 + c2 + 0u < K) b0 = __ldg(&bp[k0 + c2 + 0u]);
                    if (k0 + c2 + 1u < K) b1 = __ldg(&bp[k0 + c2 + 1u]);
                }
                s_B[r][c2 + 0u] = b0; s_B[r][c2 + 1u] = b1;
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < kM5TcBK; kk += 16u) {
                uint32_t ra[4];
                m5_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    m5_ldmatrix_x2(rb, &s_B[wn0 + (ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            __syncthreads();
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col0 = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t col1 = col0 + 1u;
            if (r0 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r0) * w1.N;
                if (col0 < w1.N) dr[col0] = m5_clamped_relu2(c0[ns], clamp_scale, inv_clamp_scale);
                if (col1 < w1.N) dr[col1] = m5_clamped_relu2(c1[ns], clamp_scale, inv_clamp_scale);
            }
            if (r1 < mc) {
                float* dr = act_sorted + static_cast<size_t>(m0 + r1) * w1.N;
                if (col0 < w1.N) dr[col0] = m5_clamped_relu2(c2[ns], clamp_scale, inv_clamp_scale);
                if (col1 < w1.N) dr[col1] = m5_clamped_relu2(c3[ns], clamp_scale, inv_clamp_scale);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 5: Utility & MTP-3 Helper Kernels (all strict single-exit PDL, 0 spills)
 * ============================================================================ */

__global__ __launch_bounds__(256, 4)
void k_m5_add_inplace_pdl(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) dst[i] += src[i];
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_m5_swiglu_pdl(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) out[i] = silu_f32(gate[i]) * up[i];
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_m5_clamped_relu2_pdl(
    const float* __restrict__ in,
    float*       __restrict__ out,
    size_t n, float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) out[i] = m5_clamped_relu2(in[i], clamp_scale, inv_clamp_scale);
    BE_PDL_TAIL();
}

/* Exact Row-Wise LayerNorm (mean + variance + weight + bias, supports odd D & any eps).
 * Grid = M, Block = 256. 0 spills, strict single-exit PDL, Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_m5_layernorm_rows_pdl(
    const float* __restrict__ x,
    const float* __restrict__ w, /* nullable */
    const float* __restrict__ b, /* nullable */
    float*       __restrict__ y,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && D > 0u) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float*       yr = y + static_cast<size_t>(m) * D;
        float sm = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) sm += xr[d];
        const float wm = warp_reduce_sum(sm);
        if (lane == 0u) s_wsum[warp] = wm;
        __syncthreads();
        const float mean = (((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                            ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]))) / static_cast<float>(D);
        __syncthreads();

        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float diff = xr[d] - mean;
            sq = fmaf(diff, diff, sq);
        }
        const float wv = warp_reduce_sum(sq);
        if (lane == 0u) s_wsum[warp] = wv;
        __syncthreads();
        const float var = (((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                           ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]))) / static_cast<float>(D);
        const float inv_std = rsqrtf(var + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float nw = w ? __ldg(&w[d]) : 1.0f;
            const float nb = b ? __ldg(&b[d]) : 0.0f;
            yr[d] = fmaf((xr[d] - mean) * inv_std, nw, nb);
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_m5_rmsnorm_rows_pdl(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float*       __restrict__ y,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && D > 0u) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float*       yr = y + static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float v = xr[d];
            sq = fmaf(v, v, sq);
        }
        const float ws = warp_reduce_sum(sq);
        if (lane == 0u) s_wsum[warp] = ws;
        __syncthreads();
        const float tot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                          ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
        const float inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float nw = w ? __ldg(&w[d]) : 1.0f;
            yr[d] = xr[d] * inv_rms * nw;
        }
    }
    BE_PDL_TAIL();
}

/* Fused MTP-3 Input Norm & Concat: out[m, 0..D-1] = RMSNorm(emb, enorm), out[m, D..2D-1] = RMSNorm(h, hnorm).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_m5_concat_eh_norm_pdl(
    const float* __restrict__ emb,    /* [M, D] */
    const float* __restrict__ h_prev, /* [M, D] */
    const float* __restrict__ enorm,  /* [D] nullable */
    const float* __restrict__ hnorm,  /* [D] nullable */
    float*       __restrict__ out_2d, /* [M, 2*D] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float s_we[8];
    __shared__ float s_wh[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && D > 0u) {
        const float* er = emb    + static_cast<size_t>(m) * D;
        const float* hr = h_prev + static_cast<size_t>(m) * D;
        float*       dr = out_2d + static_cast<size_t>(m) * (2u * D);
        float sq_e = 0.0f, sq_h = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float ev = er[d], hv = hr[d];
            sq_e = fmaf(ev, ev, sq_e);
            sq_h = fmaf(hv, hv, sq_h);
        }
        const float rwe = warp_reduce_sum(sq_e);
        const float rwh = warp_reduce_sum(sq_h);
        if (lane == 0u) { s_we[warp] = rwe; s_wh[warp] = rwh; }
        __syncthreads();
        const float te = ((s_we[0] + s_we[1]) + (s_we[2] + s_we[3])) + ((s_we[4] + s_we[5]) + (s_we[6] + s_we[7]));
        const float th = ((s_wh[0] + s_wh[1]) + (s_wh[2] + s_wh[3])) + ((s_wh[4] + s_wh[5]) + (s_wh[6] + s_wh[7]));
        const float inv_e = rsqrtf(te / static_cast<float>(D) + eps);
        const float inv_h = rsqrtf(th / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float ew = enorm ? __ldg(&enorm[d]) : 1.0f;
            const float hw = hnorm ? __ldg(&hnorm[d]) : 1.0f;
            dr[d]     = er[d] * inv_e * ew;
            dr[D + d] = hr[d] * inv_h * hw;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_m5_embed_mxfp8_pdl(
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
        const float sc = decode_ue8m0_f32(__ldg(&ue8m0_scales[tok * gpr + (c >> 5u)]));
        const float v  = fp8_e4m3_to_f32(__ldg(&w_fp8[tok * H + c]));
        out[static_cast<size_t>(m) * H + c] = v * sc * scale;
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4)
void k_m5_slice_cols_pdl(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    uint32_t M, uint32_t full_K, uint32_t col_off, uint32_t loc_K)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (m < M && c < loc_K) {
        dst[static_cast<size_t>(m) * loc_K + c] = src[static_cast<size_t>(m) * full_K + col_off + c];
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 6: Blackwell Native OMMA.SF (`QMMA.SF.16832.F32.E4M3.E2M1.E8` on sm_120a/121a,
 *          `mma.m16n8k32.e4m3` fallback on sm_100a/103a) Grouped MXFP4 MoE Prefill
 *   - 2-Bucket Zero-Sync Plan: BM=32 (`cnt <= 32`) + BM=64 (`cnt > 32`)
 *   - BN=128 (2-mat ReLU2 & Down) / BN=64 (3-mat SwiGLU), BK=64
 *   - Register-prefetched double-buffered SMEM (0 cp.async, 1 barrier/k-tile, 0 bank conflicts)
 *   - Fused ClampedReLU2/SwiGLU -> MXFP8 (E4M3 + UE8M0 g32) warp-shuffle epilogue (3.88x less DRAM!)
 *   - 0 spills, 0 stack, 0 __half2, strict single-exit PDL across ALL 4 Blackwell arches!
 * ============================================================================ */

static constexpr uint32_t kM5SfMaxGroupE = 2048u;

/* Fast 1-warp-per-32-group FP32 -> OCP MXFP8 (E4M3 + UE8M0 g32) activation quantizer.
 * Grid = dim3(K >> 5, M), Block = 32. 0 SMEM, 0 spills, strict single-exit PDL! */
__global__ __launch_bounds__(32, 8)
void k_m5_quant_f32_to_mxfp8_pdl(
    const float* __restrict__ x_in,   /* [M, K] */
    uint8_t*     __restrict__ x_fp8,  /* [M, K] */
    uint8_t*     __restrict__ x_sc,   /* [M, K / 32] UE8M0 */
    uint32_t M, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t gpr  = K >> 5u;

    if (m < M && g < gpr) {
        const size_t base = static_cast<size_t>(m) * K + (static_cast<size_t>(g) << 5u);
        const float v     = x_in[base + lane];
        const float amax  = warp_reduce_max(fabsf(v));
        const uint8_t sc  = (amax > 0.0f) ? ceil_pow2_ue8m0(amax * (1.0f / 448.0f)) : 127u;
        const float inv_s = (amax > 0.0f) ? (1.0f / decode_ue8m0_f32(sc)) : 0.0f;
        x_fp8[base + lane] = f32_to_fp8_e4m3(v * inv_s);
        if (lane == 0u) {
            x_sc[static_cast<size_t>(m) * gpr + g] = sc;
        }
    }
    BE_PDL_TAIL();
}

/* Streaming L1-bypass + L2 256B prefetch 128-bit load for cold MoE weight matrices */
__device__ __forceinline__ uint4 m5_load_u4_na_l2_256(const uint4* ptr, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr + idx));
    return v;
#else
    return load_u4_l1_noalloc(ptr, idx);
#endif
}

__device__ __forceinline__ uint32_t m5_swz128_u4(uint32_t r, uint32_t c16) {
    return c16 ^ (r & 7u);
}

/* Cached SM-count-scaled persistent CTA count for Blackwell OMMA.SF MoE prefill (3 CTAs/SM on GB10). */
static inline uint32_t m5_sf_persistent_ctas(uint32_t ctas_per_sm = 3u) {
    static int s_dev = -1;
    static uint32_t s_sms = 48u;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev != s_dev) {
        int sm_cnt = 48;
        if (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm_cnt > 0) {
            s_sms = static_cast<uint32_t>(sm_cnt);
        }
        s_dev = dev;
    }
    return s_sms * ctas_per_sm;
}

/* Zero-Sync Unified Persistent BM=64 GPU Group Plan (E_loc <= 2048).
 * Emits packed tile metadata uint4{loc_e, m0, mc, 0} into tile_meta + resets persistent atomic counters
 * in d_plan_hdr[4] = {n_tiles, ctr_w1=0, ctr_dn=0, 0} -> ZERO extra counter memset launches!
 * Grid = 1, Block = 256. 16 KiB SMEM, 0 spills, strict single-exit PDL! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_group_plan_u64_pdl(
    const int32_t* __restrict__ top_ids,     /* [M * top_k] */
    int32_t*       __restrict__ sorted_tok,  /* [M * top_k] */
    int32_t*       __restrict__ sorted_slot, /* [M * top_k] */
    uint4*         __restrict__ tile_meta,   /* [max_tiles] {loc_e, m0, mc, 0} */
    uint32_t*      __restrict__ plan_hdr,    /* [4]: [0]=nt, [1]=ctr_w1=0, [2]=ctr_dn=0, [3]=0 */
    uint32_t M, uint32_t top_k, uint32_t ep_start, uint32_t E_loc,
    uint32_t max_tiles)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[kM5SfMaxGroupE];
    __shared__ uint32_t s_off[kM5SfMaxGroupE];
    const uint32_t tid   = threadIdx.x;
    const uint32_t total = M * top_k;

    if (E_loc > 0u && E_loc <= kM5SfMaxGroupE) {
        for (uint32_t e = tid; e < E_loc; e += 256u) s_cnt[e] = 0u;
        __syncthreads();

        for (uint32_t idx = tid; idx < total; idx += 256u) {
            const int32_t gid = top_ids[idx];
            const int32_t loc = gid - static_cast<int32_t>(ep_start);
            if (loc >= 0 && static_cast<uint32_t>(loc) < E_loc) {
                atomicAdd(&s_cnt[static_cast<uint32_t>(loc)], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t run = 0u, nt = 0u;
            for (uint32_t e = 0u; e < E_loc; ++e) {
                const uint32_t c = s_cnt[e];
                s_off[e] = run;
                for (uint32_t off = 0u; off < c; off += 64u) {
                    if (nt < max_tiles) {
                        const uint32_t mc = (c - off < 64u) ? (c - off) : 64u;
                        tile_meta[nt++] = make_uint4(e, run + off, mc, 0u);
                    }
                }
                run += c;
                s_cnt[e] = 0u;
            }
            plan_hdr[0] = nt;
            plan_hdr[1] = 0u;
            plan_hdr[2] = 0u;
            plan_hdr[3] = 0u;
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < total; idx += 256u) {
            const int32_t gid = top_ids[idx];
            const int32_t loc = gid - static_cast<int32_t>(ep_start);
            if (loc >= 0 && static_cast<uint32_t>(loc) < E_loc) {
                const uint32_t pos = s_off[static_cast<uint32_t>(loc)] +
                                     atomicAdd(&s_cnt[static_cast<uint32_t>(loc)], 1u);
                sorted_tok[pos]  = static_cast<int32_t>(idx / top_k);
                sorted_slot[pos] = static_cast<int32_t>(idx);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Helper: execute 1 k-slice (ks in {0, 1, 2, 3}) of m16n8k32 FP8 x MXFP4-E2M1 MMA across 4 arches */
template <int KS>
__device__ __forceinline__ void m5_sf_mma_step_u32(
    float& c0, float& c1, float& c2, float& c3,
    const uint32_t (&ra)[4],
    uint32_t b_u16_0, uint32_t b_u16_1,
    uint32_t sa_sf, uint32_t sb_sf,
    uint32_t a_sc_row0, uint32_t a_sc_row1,
    uint32_t b_sc_col0, uint32_t b_sc_col1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void)a_sc_row0; (void)a_sc_row1; (void)b_sc_col0; (void)b_sc_col1;
    const uint32_t rb0 = m5_unpack_e2m1_4_to_b52(b_u16_0);
    const uint32_t rb1 = m5_unpack_e2m1_4_to_b52(b_u16_1);
    m5_mma_mxf8f4_m16n8k32_sf<KS, 0, KS, 0>(
        c0, c1, c2, c3, ra[0], ra[1], ra[2], ra[3], rb0, rb1, sa_sf, sb_sf);
#else
    (void)sa_sf; (void)sb_sf;
    const uint32_t rb0 = m5_unpack_e2m1_4_to_e4m3(b_u16_0);
    const uint32_t rb1 = m5_unpack_e2m1_4_to_e4m3(b_u16_1);
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    mma_m16n8k32_e4m3(p0, p1, p2, p3, ra[0], ra[1], ra[2], ra[3], rb0, rb1);
    constexpr uint32_t sh = static_cast<uint32_t>(KS) * 8u;
    const float fa0 = decode_ue8m0_f32(static_cast<uint8_t>((a_sc_row0 >> sh) & 0xFFu));
    const float fa1 = decode_ue8m0_f32(static_cast<uint8_t>((a_sc_row1 >> sh) & 0xFFu));
    const float fb0 = decode_ue8m0_f32(static_cast<uint8_t>((b_sc_col0 >> sh) & 0xFFu));
    const float fb1 = decode_ue8m0_f32(static_cast<uint8_t>((b_sc_col1 >> sh) & 0xFFu));
    c0 = fmaf(p0, fa0 * fb0, c0);
    c1 = fmaf(p1, fa0 * fb1, c1);
    c2 = fmaf(p2, fa1 * fb0, c2);
    c3 = fmaf(p3, fa1 * fb1, c3);
#endif
}

/* Helper: quantize 32 consecutive FP32 outputs (owned by 4 lanes t=0..3 across 4 n-subtiles)
 * directly to OCP MXFP8 (E4M3 + UE8M0 g32) with ZERO SMEM + 3-shuffle 4x4 u16 transpose ->
 * ONE full 32B-sector STG.E.64 (uint2) write (0 RFO, 4x fewer stores, warp-convergent)! */
__device__ __forceinline__ void m5_sf_store_mxfp8_row32(
    bool row_valid,
    float a0, float a1, float a2, float a3,
    float a4, float a5, float a6, float a7,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sc,
    uint32_t col_base, uint32_t N, uint32_t t)
{
    float am = row_valid
        ? fmaxf(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7))))
        : 0.0f;
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    const uint8_t sc_u8 = (am > 0.0f) ? ceil_pow2_ue8m0(am * (1.0f / 448.0f)) : 127u;
    const float inv_sc  = (am > 0.0f) ? (1.0f / decode_ue8m0_f32(sc_u8)) : 0.0f;

    const uint32_t p0 = static_cast<uint32_t>(f32_to_fp8_e4m3(a0 * inv_sc)) |
                       (static_cast<uint32_t>(f32_to_fp8_e4m3(a1 * inv_sc)) << 8u);
    const uint32_t p1 = static_cast<uint32_t>(f32_to_fp8_e4m3(a2 * inv_sc)) |
                       (static_cast<uint32_t>(f32_to_fp8_e4m3(a3 * inv_sc)) << 8u);
    const uint32_t p2 = static_cast<uint32_t>(f32_to_fp8_e4m3(a4 * inv_sc)) |
                       (static_cast<uint32_t>(f32_to_fp8_e4m3(a5 * inv_sc)) << 8u);
    const uint32_t p3 = static_cast<uint32_t>(f32_to_fp8_e4m3(a6 * inv_sc)) |
                       (static_cast<uint32_t>(f32_to_fp8_e4m3(a7 * inv_sc)) << 8u);

    const uint32_t odd  = t & 1u;
    const uint32_t v0   = odd ? p1 : p0;
    const uint32_t w0   = __shfl_xor_sync(0xFFFFFFFFu, odd ? p0 : p1, 1);
    const uint32_t a    = odd ? (w0 | (v0 << 16u)) : (v0 | (w0 << 16u));

    const uint32_t v1   = odd ? p3 : p2;
    const uint32_t w1   = __shfl_xor_sync(0xFFFFFFFFu, odd ? p2 : p3, 1);
    const uint32_t b    = odd ? (w1 | (v1 << 16u)) : (v1 | (w1 << 16u));

    const uint32_t hi2  = (t & 2u) != 0u;
    const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, hi2 ? a : b, 2);
    const uint32_t lo32 = hi2 ? peer : a;
    const uint32_t hi32 = hi2 ? b    : peer;

    if (row_valid && (col_base + 31u < N)) {
        *reinterpret_cast<uint2*>(dst_fp8 + col_base + (t << 3u)) = make_uint2(lo32, hi32);
        if (t == 0u) dst_sc[col_base >> 5u] = sc_u8;
    }
}

/* Blackwell Native Persistent OMMA.SF 2-Matrix Non-Gated MXFP4 (`w1 -> clamped_relu2 -> MXFP8`) Prefill!
 * Unified BM=64, BN=64, BK=128 (64B/row contiguous L2::256B weight bursts + aligned u32 scales),
 * 256 threads (3 CTAs/SM on sm_120a/121a, 2 CTAs/SM on sm_100a/103a), <=79 regs, 26.8 KiB SMEM,
 * overlapped register prefetch, 0 empty CTAs, 0 cp.async, 0 spills, strict single-exit PDL! */
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, 3)
#else
__launch_bounds__(256, 2)
#endif
void k_m5_moe_mxfp4_tc_w1_relu2_sf_pdl(
    M5MoeMxfp4Proj w1,
    const uint8_t*  __restrict__ x_fp8,      /* [M, K] */
    const uint8_t*  __restrict__ x_sc,       /* [M, K / 32] */
    const int32_t*  __restrict__ sorted_tok, /* [total] */
    const uint4*    __restrict__ tile_meta,  /* [max_tiles] {loc_e, m0, mc, 0} */
    const uint32_t* __restrict__ num_tiles,  /* [1] */
    uint32_t*       __restrict__ d_ctr,      /* [1] persistent dynamic work stealer */
    uint8_t*        __restrict__ act_fp8,    /* [total, N] */
    uint8_t*        __restrict__ act_sc,     /* [total, N / 32] */
    float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    constexpr uint32_t BM = 64u, BN = 64u, NS = 4u;

    __shared__ __align__(16) uint8_t  s_A [2][BM][128];
    __shared__ __align__(16) uint32_t s_B [2][BN][18]; /* 16 u32s (64B) + 8B pad -> 0 bank conflicts! */
    __shared__ uint32_t s_As[2][BM];
    __shared__ uint32_t s_Bs[2][BN];
    __shared__ int32_t  s_tok[BM];
    __shared__ uint32_t s_work;

    const uint32_t tid   = threadIdx.x;
    const uint32_t nt    = num_tiles[0];
    const uint32_t n_blk = (w1.N + BN - 1u) >> 6u;
    const uint32_t total_work = nt * n_blk;

    if (total_work > 0u && w1.N > 0u && (w1.K & 31u) == 0u && (w1.N & 31u) == 0u) {
        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;
        const uint32_t warp_n = warp & 1u;
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const uint32_t K      = w1.K;
        const uint32_t wpr    = K >> 3u;
        const uint32_t gpr    = K >> 5u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_h = lane >> 4u;
        const uint32_t a_r0   = tid >> 3u;      /* 0..31 */
        const uint32_t a_r1   = a_r0 + 32u;     /* 32..63 */
        const uint32_t a_c    = tid & 7u;       /* 0..7 (128B/row) */
        const uint32_t b_r    = tid >> 2u;      /* 0..63 */
        const uint32_t b_c4   = tid & 3u;       /* 0..3 (64B/row contiguous!) */

        for (;;) {
            if (tid == 0u) s_work = atomicAdd(d_ctr, 1u);
            __syncthreads();
            const uint32_t wid = s_work;
            if (wid >= total_work) break;

            const uint32_t t_idx = wid / n_blk;
            const uint32_t n0    = (wid - t_idx * n_blk) * BN;
            const uint4 meta     = tile_meta[t_idx];
            const uint32_t loc_e = meta.x;
            const uint32_t m0    = meta.y;
            const uint32_t mc    = meta.z;
            const size_t e_base  = static_cast<size_t>(loc_e) * w1.eff_stride_n() + w1.row_offset;

            if (tid < BM) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
            __syncthreads();

            const int32_t  t0   = s_tok[a_r0];
            const int32_t  t1   = s_tok[a_r1];
            const uint8_t* a_p0 = (t0 >= 0) ? (x_fp8 + static_cast<size_t>(t0) * K) : nullptr;
            const uint8_t* a_p1 = (t1 >= 0) ? (x_fp8 + static_cast<size_t>(t1) * K) : nullptr;
            const uint8_t* as_p = (tid < BM && s_tok[tid] >= 0) ? (x_sc + static_cast<size_t>(s_tok[tid]) * gpr) : nullptr;
            const uint4*   b_p  = ((n0 + b_r) < w1.N) ? reinterpret_cast<const uint4*>(w1.d_w + (e_base + n0 + b_r) * wpr) : nullptr;
            const uint8_t* bs_p = (tid < BN && (n0 + tid) < w1.N) ? (w1.d_s + (e_base + n0 + tid) * gpr) : nullptr;

            auto fetch_regs = [&](uint32_t k0, uint4& av0, uint4& av1, uint4& bv, uint32_t& asc, uint32_t& bsc) {
                const uint32_t gk = k0 + (a_c << 4u);
                const uint32_t g0 = k0 >> 5u;
                av0 = (a_p0 != nullptr && gk < K) ? *reinterpret_cast<const uint4*>(a_p0 + gk) : make_uint4(0u, 0u, 0u, 0u);
                av1 = (a_p1 != nullptr && gk < K) ? *reinterpret_cast<const uint4*>(a_p1 + gk) : make_uint4(0u, 0u, 0u, 0u);
                bv  = (b_p  != nullptr && (g0 + b_c4) < gpr) ? m5_load_u4_na_l2_256(b_p, g0 + b_c4) : make_uint4(0u, 0u, 0u, 0u);
                asc = 0x7F7F7F7Fu;
                if (as_p != nullptr && g0 < gpr) {
                    if (g0 + 3u < gpr && ((reinterpret_cast<uintptr_t>(as_p + g0) & 3ULL) == 0ULL)) {
                        asc = __ldg(reinterpret_cast<const uint32_t*>(as_p + g0));
                    } else {
                        const uint32_t s0 = static_cast<uint32_t>(__ldg(&as_p[g0]));
                        const uint32_t s1 = (g0 + 1u < gpr) ? static_cast<uint32_t>(__ldg(&as_p[g0 + 1u])) : 127u;
                        const uint32_t s2 = (g0 + 2u < gpr) ? static_cast<uint32_t>(__ldg(&as_p[g0 + 2u])) : 127u;
                        const uint32_t s3 = (g0 + 3u < gpr) ? static_cast<uint32_t>(__ldg(&as_p[g0 + 3u])) : 127u;
                        asc = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
                    }
                }
                bsc = 0x7F7F7F7Fu;
                if (bs_p != nullptr && g0 < gpr) {
                    if (g0 + 3u < gpr && ((reinterpret_cast<uintptr_t>(bs_p + g0) & 3ULL) == 0ULL)) {
                        bsc = __ldg(reinterpret_cast<const uint32_t*>(bs_p + g0));
                    } else {
                        const uint32_t s0 = static_cast<uint32_t>(__ldg(&bs_p[g0]));
                        const uint32_t s1 = (g0 + 1u < gpr) ? static_cast<uint32_t>(__ldg(&bs_p[g0 + 1u])) : 127u;
                        const uint32_t s2 = (g0 + 2u < gpr) ? static_cast<uint32_t>(__ldg(&bs_p[g0 + 2u])) : 127u;
                        const uint32_t s3 = (g0 + 3u < gpr) ? static_cast<uint32_t>(__ldg(&bs_p[g0 + 3u])) : 127u;
                        bsc = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
                    }
                }
            };

            auto put_smem = [&](uint32_t stg, const uint4& av0, const uint4& av1, const uint4& bv, uint32_t asc, uint32_t bsc) {
                *reinterpret_cast<uint4*>(&s_A[stg][a_r0][m5_swz128_u4(a_r0, a_c) << 4u]) = av0;
                *reinterpret_cast<uint4*>(&s_A[stg][a_r1][m5_swz128_u4(a_r1, a_c) << 4u]) = av1;
                uint32_t* bdst = &s_B[stg][b_r][b_c4 << 2u];
                bdst[0] = bv.x; bdst[1] = bv.y; bdst[2] = bv.z; bdst[3] = bv.w;
                if (tid < BM) s_As[stg][tid] = asc;
                if (tid < BN) s_Bs[stg][tid] = bsc;
            };

            float c0[NS] = {0, 0, 0, 0}, c1[NS] = {0, 0, 0, 0}, c2[NS] = {0, 0, 0, 0}, c3[NS] = {0, 0, 0, 0};
            uint4 av0, av1, bv;
            uint32_t asc = 0x7F7F7F7Fu, bsc = 0x7F7F7F7Fu;
            fetch_regs(0u, av0, av1, bv, asc, bsc);
            put_smem(0u, av0, av1, bv, asc, bsc);
            __syncthreads();

            const bool warp_active = (wr0 < mc);
            uint32_t stg = 0u;
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                const uint32_t k_next = k0 + 128u;
                if (k_next < K) fetch_regs(k_next, av0, av1, bv, asc, bsc);

                if (warp_active) {
                    const uint32_t as_r0 = s_As[stg][wr0 + g];
                    const uint32_t as_r1 = s_As[stg][wr0 + g + 8u];
                    const uint32_t sa_sf = (t == 0u) ? as_r0 : ((t == 1u) ? as_r1 : 0u);
                    auto do_ks = [&](auto ks_tag) {
                        constexpr int KS = decltype(ks_tag)::value;
                        if (k0 + static_cast<uint32_t>(KS) * 32u >= K) return;
                        uint32_t ra[4];
                        m5_ldmatrix_x4_u8(ra, &s_A[stg][a_ldm_r][m5_swz128_u4(a_ldm_r, (static_cast<uint32_t>(KS) << 1u) | a_ldm_h) << 4u]);
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < NS; ++ns) {
                            const uint32_t br = wn0 + (ns << 3u) + g;
                            const uint16_t* bp = reinterpret_cast<const uint16_t*>(&s_B[stg][br][0]);
                            const uint32_t sb_sf = (t == 0u) ? s_Bs[stg][br] : 0u;
                            const uint32_t col_sc = wn0 + (ns << 3u) + (t << 1u);
                            m5_sf_mma_step_u32<KS>(
                                c0[ns], c1[ns], c2[ns], c3[ns], ra,
                                bp[KS * 8 + t], bp[KS * 8 + 4 + t], sa_sf, sb_sf,
                                as_r0, as_r1, s_Bs[stg][col_sc], s_Bs[stg][col_sc + 1u]);
                        }
                    };
                    do_ks(std::integral_constant<int, 0>{});
                    do_ks(std::integral_constant<int, 1>{});
                    do_ks(std::integral_constant<int, 2>{});
                    do_ks(std::integral_constant<int, 3>{});
                }

                if (k_next < K) {
                    stg ^= 1u;
                    put_smem(stg, av0, av1, bv, asc, bsc);
                    __syncthreads();
                }
            }

            if (warp_active) {
                const uint32_t r0 = wr0 + g;
                const uint32_t r1 = r0 + 8u;
                const bool v0 = (r0 < mc);
                const bool v1 = (r1 < mc);
                const uint32_t n_gpr = w1.N >> 5u;
                const uint32_t col_base = n0 + wn0;
                m5_sf_store_mxfp8_row32(
                    v0,
                    v0 ? m5_clamped_relu2(c0[0], clamp_scale, inv_clamp_scale) : 0.0f,
                    v0 ? m5_clamped_relu2(c1[0], clamp_scale, inv_clamp_scale) : 0.0f,
                    v0 ? m5_clamped_relu2(c0[1], clamp_scale, inv_clamp_scale) : 0.0f,
                    v0 ? m5_clamped_relu2(c1[1], clamp_scale, inv_clamp_scale) : 0.0f,
                    v0 ? m5_clamped_relu2(c0[2], clamp_scale, inv_clamp_scale) : 0.0f,
                    v0 ? m5_clamped_relu2(c1[2], clamp_scale, inv_clamp_scale) : 0.0f,
                    v0 ? m5_clamped_relu2(c0[3], clamp_scale, inv_clamp_scale) : 0.0f,
                    v0 ? m5_clamped_relu2(c1[3], clamp_scale, inv_clamp_scale) : 0.0f,
                    act_fp8 + static_cast<size_t>(m0 + (v0 ? r0 : 0u)) * w1.N,
                    act_sc  + static_cast<size_t>(m0 + (v0 ? r0 : 0u)) * n_gpr,
                    col_base, w1.N, t);
                m5_sf_store_mxfp8_row32(
                    v1,
                    v1 ? m5_clamped_relu2(c2[0], clamp_scale, inv_clamp_scale) : 0.0f,
                    v1 ? m5_clamped_relu2(c3[0], clamp_scale, inv_clamp_scale) : 0.0f,
                    v1 ? m5_clamped_relu2(c2[1], clamp_scale, inv_clamp_scale) : 0.0f,
                    v1 ? m5_clamped_relu2(c3[1], clamp_scale, inv_clamp_scale) : 0.0f,
                    v1 ? m5_clamped_relu2(c2[2], clamp_scale, inv_clamp_scale) : 0.0f,
                    v1 ? m5_clamped_relu2(c3[2], clamp_scale, inv_clamp_scale) : 0.0f,
                    v1 ? m5_clamped_relu2(c2[3], clamp_scale, inv_clamp_scale) : 0.0f,
                    v1 ? m5_clamped_relu2(c3[3], clamp_scale, inv_clamp_scale) : 0.0f,
                    act_fp8 + static_cast<size_t>(m0 + (v1 ? r1 : 0u)) * w1.N,
                    act_sc  + static_cast<size_t>(m0 + (v1 ? r1 : 0u)) * n_gpr,
                    col_base, w1.N, t);
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* Blackwell Native Persistent OMMA.SF 3-Matrix Gated MXFP4 (`gate, up -> SwiGLU -> MXFP8`) Prefill!
 * Unified BM=64, BN=64, BK=64, Block=256 (L2::256B weight bursts + 32B-sector STG.E.64 MXFP8 epilogue).
 * 19.5 KiB SMEM, 0 empty CTAs, 0 cp.async, 0 spills across all 4 arches, strict single-exit PDL! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_mxfp4_tc_gu_swiglu_sf_pdl(
    M5MoeMxfp4Proj gate,
    M5MoeMxfp4Proj up,
    const uint8_t*  __restrict__ x_fp8,      /* [M, K] */
    const uint8_t*  __restrict__ x_sc,       /* [M, K / 32] */
    const int32_t*  __restrict__ sorted_tok, /* [total] */
    const uint4*    __restrict__ tile_meta,  /* [max_tiles] */
    const uint32_t* __restrict__ num_tiles,  /* [1] */
    uint32_t*       __restrict__ d_ctr,      /* [1] persistent dynamic work stealer */
    uint8_t*        __restrict__ act_fp8,    /* [total, N] */
    uint8_t*        __restrict__ act_sc)     /* [total, N / 32] */
{
    BE_PDL_ENTRY();
    constexpr uint32_t BM = 64u, BN = 64u, NS = 4u;

    __shared__ __align__(16) uint8_t  s_A [2][BM][64];
    __shared__ __align__(16) uint32_t s_Bg[2][BN][10];
    __shared__ __align__(16) uint32_t s_Bu[2][BN][10];
    __shared__ uint16_t s_As [2][BM];
    __shared__ uint16_t s_Bgs[2][BN];
    __shared__ uint16_t s_Bus[2][BN];
    __shared__ int32_t  s_tok[BM];
    __shared__ uint32_t s_work;

    const uint32_t tid   = threadIdx.x;
    const uint32_t nt    = num_tiles[0];
    const uint32_t n_blk = (gate.N + BN - 1u) >> 6u;
    const uint32_t total_work = nt * n_blk;

    if (total_work > 0u && gate.N > 0u && (gate.K & 31u) == 0u && (gate.N & 31u) == 0u) {
        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;
        const uint32_t warp_n = warp & 1u;
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const uint32_t K      = gate.K;
        const uint32_t wpr    = K >> 3u;
        const uint32_t gpr    = K >> 5u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_h = lane >> 4u;
        const uint32_t a_r    = tid >> 2u;
        const uint32_t a_c16  = tid & 3u;
        const uint32_t b_id   = tid & 127u;
        const uint32_t b_r    = b_id >> 1u;
        const uint32_t b_g2   = b_id & 1u;

        for (;;) {
            if (tid == 0u) s_work = atomicAdd(d_ctr, 1u);
            __syncthreads();
            const uint32_t wid = s_work;
            if (wid >= total_work) break;

            const uint32_t t_idx = wid / n_blk;
            const uint32_t n0    = (wid - t_idx * n_blk) * BN;
            const uint4 meta     = tile_meta[t_idx];
            const uint32_t loc_e = meta.x;
            const uint32_t m0    = meta.y;
            const uint32_t mc    = meta.z;
            const size_t eg_base = static_cast<size_t>(loc_e) * gate.eff_stride_n() + gate.row_offset;
            const size_t eu_base = static_cast<size_t>(loc_e) * up.eff_stride_n()   + up.row_offset;

            if (tid < BM) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
            __syncthreads();

            const int32_t  a_tok  = s_tok[a_r];
            const uint8_t* a_row  = (a_tok >= 0) ? (x_fp8 + static_cast<size_t>(a_tok) * K) : nullptr;
            const uint8_t* a_srow = (tid < BM && s_tok[tid] >= 0) ? (x_sc + static_cast<size_t>(s_tok[tid]) * gpr) : nullptr;
            const uint32_t b_gn   = n0 + b_r;
            const uint4*   bg_w4p = (b_gn < gate.N) ? reinterpret_cast<const uint4*>(gate.d_w + (eg_base + b_gn) * wpr) : nullptr;
            const uint4*   bu_w4p = (b_gn < up.N)   ? reinterpret_cast<const uint4*>(up.d_w   + (eu_base + b_gn) * wpr) : nullptr;
            const uint8_t* bg_sr  = (tid < BN && (n0 + tid) < gate.N) ? (gate.d_s + (eg_base + n0 + tid) * gpr) : nullptr;
            const uint8_t* bu_sr  = (tid < BN && (n0 + tid) < up.N)   ? (up.d_s   + (eu_base + n0 + tid) * gpr) : nullptr;

            auto load_tile = [&](uint32_t stg, uint32_t k0) {
                const uint32_t gk_a = k0 + (a_c16 << 4u);
                const uint4 av = (a_row != nullptr && gk_a < K)
                               ? *reinterpret_cast<const uint4*>(a_row + gk_a)
                               : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_A[stg][a_r][m5_swz64_u4(a_r, a_c16) << 4u]) = av;

                const uint32_t gk32_b = (k0 >> 5u) + b_g2;
                const uint4 bv = (tid < 128u)
                    ? ((bg_w4p != nullptr && gk32_b < gpr) ? m5_load_u4_na_l2_256(bg_w4p, gk32_b) : make_uint4(0u, 0u, 0u, 0u))
                    : ((bu_w4p != nullptr && gk32_b < gpr) ? m5_load_u4_na_l2_256(bu_w4p, gk32_b) : make_uint4(0u, 0u, 0u, 0u));
                uint32_t* dst = (tid < 128u) ? &s_Bg[stg][b_r][b_g2 << 2u] : &s_Bu[stg][b_r][b_g2 << 2u];
                dst[0] = bv.x; dst[1] = bv.y; dst[2] = bv.z; dst[3] = bv.w;

                const uint32_t g0 = k0 >> 5u;
                if (tid < BM) {
                    uint16_t sc = 0x7F7Fu;
                    if (a_srow != nullptr && g0 < gpr) {
                        const uint16_t s0 = static_cast<uint16_t>(__ldg(&a_srow[g0]));
                        const uint16_t s1 = (g0 + 1u < gpr) ? static_cast<uint16_t>(__ldg(&a_srow[g0 + 1u])) : 127u;
                        sc = s0 | static_cast<uint16_t>(s1 << 8u);
                    }
                    s_As[stg][tid] = sc;
                }
                if (tid < BN) {
                    uint16_t scg = 0x7F7Fu, scu = 0x7F7Fu;
                    if (bg_sr != nullptr && g0 < gpr) {
                        const uint16_t s0 = static_cast<uint16_t>(__ldg(&bg_sr[g0]));
                        const uint16_t s1 = (g0 + 1u < gpr) ? static_cast<uint16_t>(__ldg(&bg_sr[g0 + 1u])) : 127u;
                        scg = s0 | static_cast<uint16_t>(s1 << 8u);
                    }
                    if (bu_sr != nullptr && g0 < gpr) {
                        const uint16_t s0 = static_cast<uint16_t>(__ldg(&bu_sr[g0]));
                        const uint16_t s1 = (g0 + 1u < gpr) ? static_cast<uint16_t>(__ldg(&bu_sr[g0 + 1u])) : 127u;
                        scu = s0 | static_cast<uint16_t>(s1 << 8u);
                    }
                    s_Bgs[stg][tid] = scg;
                    s_Bus[stg][tid] = scu;
                }
            };

            float cg0[NS] = {0, 0, 0, 0}, cg1[NS] = {0, 0, 0, 0}, cg2[NS] = {0, 0, 0, 0}, cg3[NS] = {0, 0, 0, 0};
            float cu0[NS] = {0, 0, 0, 0}, cu1[NS] = {0, 0, 0, 0}, cu2[NS] = {0, 0, 0, 0}, cu3[NS] = {0, 0, 0, 0};

            load_tile(0u, 0u);
            __syncthreads();

            const bool warp_active = (wr0 < mc);
            uint32_t stg = 0u;
            for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
                if (warp_active) {
                    const uint32_t as_r0 = static_cast<uint32_t>(s_As[stg][wr0 + g]);
                    const uint32_t as_r1 = static_cast<uint32_t>(s_As[stg][wr0 + g + 8u]);
                    const uint32_t sa_sf = (t == 0u) ? as_r0 : ((t == 1u) ? as_r1 : 0u);
                    {
                        uint32_t ra[4];
                        m5_ldmatrix_x4_u8(ra, &s_A[stg][a_ldm_r][m5_swz64_u4(a_ldm_r, a_ldm_h) << 4u]);
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < NS; ++ns) {
                            const uint32_t br = wn0 + (ns << 3u) + g;
                            const uint16_t* gp   = reinterpret_cast<const uint16_t*>(&s_Bg[stg][br][0]);
                            const uint16_t* up_p = reinterpret_cast<const uint16_t*>(&s_Bu[stg][br][0]);
                            const uint32_t sbg = (t == 0u) ? static_cast<uint32_t>(s_Bgs[stg][br]) : 0u;
                            const uint32_t sbu = (t == 0u) ? static_cast<uint32_t>(s_Bus[stg][br]) : 0u;
                            const uint32_t c0i = wn0 + (ns << 3u) + (t << 1u);
                            m5_sf_mma_step_u32<0>(cg0[ns], cg1[ns], cg2[ns], cg3[ns], ra, gp[t], gp[4u + t], sa_sf, sbg,
                                                  as_r0, as_r1, s_Bgs[stg][c0i], s_Bgs[stg][c0i + 1u]);
                            m5_sf_mma_step_u32<0>(cu0[ns], cu1[ns], cu2[ns], cu3[ns], ra, up_p[t], up_p[4u + t], sa_sf, sbu,
                                                  as_r0, as_r1, s_Bus[stg][c0i], s_Bus[stg][c0i + 1u]);
                        }
                    }
                    if (k0 + 32u < K) {
                        uint32_t ra[4];
                        m5_ldmatrix_x4_u8(ra, &s_A[stg][a_ldm_r][m5_swz64_u4(a_ldm_r, 2u | a_ldm_h) << 4u]);
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < NS; ++ns) {
                            const uint32_t br = wn0 + (ns << 3u) + g;
                            const uint16_t* gp   = reinterpret_cast<const uint16_t*>(&s_Bg[stg][br][0]);
                            const uint16_t* up_p = reinterpret_cast<const uint16_t*>(&s_Bu[stg][br][0]);
                            const uint32_t sbg = (t == 0u) ? static_cast<uint32_t>(s_Bgs[stg][br]) : 0u;
                            const uint32_t sbu = (t == 0u) ? static_cast<uint32_t>(s_Bus[stg][br]) : 0u;
                            const uint32_t c0i = wn0 + (ns << 3u) + (t << 1u);
                            m5_sf_mma_step_u32<1>(cg0[ns], cg1[ns], cg2[ns], cg3[ns], ra, gp[8u + t], gp[12u + t], sa_sf, sbg,
                                                  as_r0, as_r1, s_Bgs[stg][c0i], s_Bgs[stg][c0i + 1u]);
                            m5_sf_mma_step_u32<1>(cu0[ns], cu1[ns], cu2[ns], cu3[ns], ra, up_p[8u + t], up_p[12u + t], sa_sf, sbu,
                                                  as_r0, as_r1, s_Bus[stg][c0i], s_Bus[stg][c0i + 1u]);
                        }
                    }
                }
                if (k0 + 64u < K) {
                    stg ^= 1u;
                    load_tile(stg, k0 + 64u);
                    __syncthreads();
                }
            }

            if (warp_active) {
                const uint32_t r0 = wr0 + g;
                const uint32_t r1 = r0 + 8u;
                const bool v0 = (r0 < mc);
                const bool v1 = (r1 < mc);
                const uint32_t n_gpr = gate.N >> 5u;
                const uint32_t col_base = n0 + wn0;
                m5_sf_store_mxfp8_row32(
                    v0,
                    v0 ? (silu_f32(cg0[0]) * cu0[0]) : 0.0f,
                    v0 ? (silu_f32(cg1[0]) * cu1[0]) : 0.0f,
                    v0 ? (silu_f32(cg0[1]) * cu0[1]) : 0.0f,
                    v0 ? (silu_f32(cg1[1]) * cu1[1]) : 0.0f,
                    v0 ? (silu_f32(cg0[2]) * cu0[2]) : 0.0f,
                    v0 ? (silu_f32(cg1[2]) * cu1[2]) : 0.0f,
                    v0 ? (silu_f32(cg0[3]) * cu0[3]) : 0.0f,
                    v0 ? (silu_f32(cg1[3]) * cu1[3]) : 0.0f,
                    act_fp8 + static_cast<size_t>(m0 + (v0 ? r0 : 0u)) * gate.N,
                    act_sc  + static_cast<size_t>(m0 + (v0 ? r0 : 0u)) * n_gpr,
                    col_base, gate.N, t);
                m5_sf_store_mxfp8_row32(
                    v1,
                    v1 ? (silu_f32(cg2[0]) * cu2[0]) : 0.0f,
                    v1 ? (silu_f32(cg3[0]) * cu3[0]) : 0.0f,
                    v1 ? (silu_f32(cg2[1]) * cu2[1]) : 0.0f,
                    v1 ? (silu_f32(cg3[1]) * cu3[1]) : 0.0f,
                    v1 ? (silu_f32(cg2[2]) * cu2[2]) : 0.0f,
                    v1 ? (silu_f32(cg3[2]) * cu3[2]) : 0.0f,
                    v1 ? (silu_f32(cg2[3]) * cu2[3]) : 0.0f,
                    v1 ? (silu_f32(cg3[3]) * cu3[3]) : 0.0f,
                    act_fp8 + static_cast<size_t>(m0 + (v1 ? r1 : 0u)) * gate.N,
                    act_sc  + static_cast<size_t>(m0 + (v1 ? r1 : 0u)) * n_gpr,
                    col_base, gate.N, t);
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* Blackwell Native Persistent OMMA.SF MXFP4 MoE Down-Proj Prefill (`act_fp8 x down_mxfp4 -> down_slots`, ATOMIC-FREE!).
 * Unified BM=64, BN=64, BK=128 (64B/row contiguous L2::256B weight bursts + aligned u32 scales),
 * vectorized float2 (32B-sector STG.E.64, 0 RFO) deterministic stores to down_slots -> ZERO ATOMG_F32!
 * 256 threads (3 CTAs/SM on sm_120a/121a), <=80 regs, 26.8 KiB SMEM, 0 cp.async, 0 spills, strict PDL! */
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, 3)
#else
__launch_bounds__(256, 2)
#endif
void k_m5_moe_mxfp4_tc_down_sf_pdl(
    M5MoeMxfp4Proj down,
    const uint8_t*  __restrict__ act_fp8,     /* [total, K] */
    const uint8_t*  __restrict__ act_sc,      /* [total, K / 32] */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const uint4*    __restrict__ tile_meta,   /* [max_tiles] */
    const uint32_t* __restrict__ num_tiles,   /* [1] */
    uint32_t*       __restrict__ d_ctr,       /* [1] persistent dynamic work stealer */
    float*          __restrict__ down_slots)  /* [M * top_k, N] deterministic STG.E.64 output */
{
    BE_PDL_ENTRY();
    constexpr uint32_t BM = 64u, BN = 64u, NS = 4u;

    __shared__ __align__(16) uint8_t  s_A [2][BM][128];
    __shared__ __align__(16) uint32_t s_B [2][BN][18];
    __shared__ uint32_t s_As[2][BM];
    __shared__ uint32_t s_Bs[2][BN];
    __shared__ int32_t  s_slot[BM];
    __shared__ uint32_t s_work;

    const uint32_t tid   = threadIdx.x;
    const uint32_t nt    = num_tiles[0];
    const uint32_t n_blk = (down.N + BN - 1u) >> 6u;
    const uint32_t total_work = nt * n_blk;

    if (total_work > 0u && down.N > 0u && (down.K & 31u) == 0u) {
        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u;
        const uint32_t warp_n = warp & 1u;
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;
        const uint32_t g      = lane >> 2u;
        const uint32_t t      = lane & 3u;
        const uint32_t K      = down.K;
        const uint32_t wpr    = K >> 3u;
        const uint32_t gpr    = K >> 5u;
        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_h = lane >> 4u;
        const uint32_t a_r0   = tid >> 3u;
        const uint32_t a_r1   = a_r0 + 32u;
        const uint32_t a_c    = tid & 7u;
        const uint32_t b_r    = tid >> 2u;
        const uint32_t b_c4   = tid & 3u;

        for (;;) {
            if (tid == 0u) s_work = atomicAdd(d_ctr, 1u);
            __syncthreads();
            const uint32_t wid = s_work;
            if (wid >= total_work) break;

            const uint32_t t_idx = wid / n_blk;
            const uint32_t n0    = (wid - t_idx * n_blk) * BN;
            const uint4 meta     = tile_meta[t_idx];
            const uint32_t loc_e = meta.x;
            const uint32_t m0    = meta.y;
            const uint32_t mc    = meta.z;
            const size_t e_base  = static_cast<size_t>(loc_e) * down.eff_stride_n() + down.row_offset;

            if (tid < BM) s_slot[tid] = (tid < mc) ? sorted_slot[m0 + tid] : -1;
            __syncthreads();

            const uint8_t* a_p0 = (a_r0 < mc) ? (act_fp8 + static_cast<size_t>(m0 + a_r0) * K) : nullptr;
            const uint8_t* a_p1 = (a_r1 < mc) ? (act_fp8 + static_cast<size_t>(m0 + a_r1) * K) : nullptr;
            const uint8_t* as_p = (tid < mc)  ? (act_sc  + static_cast<size_t>(m0 + tid)  * gpr) : nullptr;
            const uint4*   b_p  = ((n0 + b_r) < down.N) ? reinterpret_cast<const uint4*>(down.d_w + (e_base + n0 + b_r) * wpr) : nullptr;
            const uint8_t* bs_p = (tid < BN && (n0 + tid) < down.N) ? (down.d_s + (e_base + n0 + tid) * gpr) : nullptr;

            auto fetch_regs = [&](uint32_t k0, uint4& av0, uint4& av1, uint4& bv, uint32_t& asc, uint32_t& bsc) {
                const uint32_t gk = k0 + (a_c << 4u);
                const uint32_t g0 = k0 >> 5u;
                av0 = (a_p0 != nullptr && gk < K) ? *reinterpret_cast<const uint4*>(a_p0 + gk) : make_uint4(0u, 0u, 0u, 0u);
                av1 = (a_p1 != nullptr && gk < K) ? *reinterpret_cast<const uint4*>(a_p1 + gk) : make_uint4(0u, 0u, 0u, 0u);
                bv  = (b_p  != nullptr && (g0 + b_c4) < gpr) ? m5_load_u4_na_l2_256(b_p, g0 + b_c4) : make_uint4(0u, 0u, 0u, 0u);
                asc = 0x7F7F7F7Fu;
                if (as_p != nullptr && g0 < gpr) {
                    if (g0 + 3u < gpr && ((reinterpret_cast<uintptr_t>(as_p + g0) & 3ULL) == 0ULL)) {
                        asc = __ldg(reinterpret_cast<const uint32_t*>(as_p + g0));
                    } else {
                        const uint32_t s0 = static_cast<uint32_t>(__ldg(&as_p[g0]));
                        const uint32_t s1 = (g0 + 1u < gpr) ? static_cast<uint32_t>(__ldg(&as_p[g0 + 1u])) : 127u;
                        const uint32_t s2 = (g0 + 2u < gpr) ? static_cast<uint32_t>(__ldg(&as_p[g0 + 2u])) : 127u;
                        const uint32_t s3 = (g0 + 3u < gpr) ? static_cast<uint32_t>(__ldg(&as_p[g0 + 3u])) : 127u;
                        asc = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
                    }
                }
                bsc = 0x7F7F7F7Fu;
                if (bs_p != nullptr && g0 < gpr) {
                    if (g0 + 3u < gpr && ((reinterpret_cast<uintptr_t>(bs_p + g0) & 3ULL) == 0ULL)) {
                        bsc = __ldg(reinterpret_cast<const uint32_t*>(bs_p + g0));
                    } else {
                        const uint32_t s0 = static_cast<uint32_t>(__ldg(&bs_p[g0]));
                        const uint32_t s1 = (g0 + 1u < gpr) ? static_cast<uint32_t>(__ldg(&bs_p[g0 + 1u])) : 127u;
                        const uint32_t s2 = (g0 + 2u < gpr) ? static_cast<uint32_t>(__ldg(&bs_p[g0 + 2u])) : 127u;
                        const uint32_t s3 = (g0 + 3u < gpr) ? static_cast<uint32_t>(__ldg(&bs_p[g0 + 3u])) : 127u;
                        bsc = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
                    }
                }
            };

            auto put_smem = [&](uint32_t stg, const uint4& av0, const uint4& av1, const uint4& bv, uint32_t asc, uint32_t bsc) {
                *reinterpret_cast<uint4*>(&s_A[stg][a_r0][m5_swz128_u4(a_r0, a_c) << 4u]) = av0;
                *reinterpret_cast<uint4*>(&s_A[stg][a_r1][m5_swz128_u4(a_r1, a_c) << 4u]) = av1;
                uint32_t* bdst = &s_B[stg][b_r][b_c4 << 2u];
                bdst[0] = bv.x; bdst[1] = bv.y; bdst[2] = bv.z; bdst[3] = bv.w;
                if (tid < BM) s_As[stg][tid] = asc;
                if (tid < BN) s_Bs[stg][tid] = bsc;
            };

            float c0[NS] = {0, 0, 0, 0}, c1[NS] = {0, 0, 0, 0}, c2[NS] = {0, 0, 0, 0}, c3[NS] = {0, 0, 0, 0};
            uint4 av0, av1, bv;
            uint32_t asc = 0x7F7F7F7Fu, bsc = 0x7F7F7F7Fu;
            fetch_regs(0u, av0, av1, bv, asc, bsc);
            put_smem(0u, av0, av1, bv, asc, bsc);
            __syncthreads();

            const bool warp_active = (wr0 < mc);
            uint32_t stg = 0u;
            for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
                const uint32_t k_next = k0 + 128u;
                if (k_next < K) fetch_regs(k_next, av0, av1, bv, asc, bsc);

                if (warp_active) {
                    const uint32_t as_r0 = s_As[stg][wr0 + g];
                    const uint32_t as_r1 = s_As[stg][wr0 + g + 8u];
                    const uint32_t sa_sf = (t == 0u) ? as_r0 : ((t == 1u) ? as_r1 : 0u);
                    auto do_ks = [&](auto ks_tag) {
                        constexpr int KS = decltype(ks_tag)::value;
                        if (k0 + static_cast<uint32_t>(KS) * 32u >= K) return;
                        uint32_t ra[4];
                        m5_ldmatrix_x4_u8(ra, &s_A[stg][a_ldm_r][m5_swz128_u4(a_ldm_r, (static_cast<uint32_t>(KS) << 1u) | a_ldm_h) << 4u]);
                        #pragma unroll
                        for (uint32_t ns = 0u; ns < NS; ++ns) {
                            const uint32_t br = wn0 + (ns << 3u) + g;
                            const uint16_t* bp = reinterpret_cast<const uint16_t*>(&s_B[stg][br][0]);
                            const uint32_t sb_sf = (t == 0u) ? s_Bs[stg][br] : 0u;
                            const uint32_t col_sc = wn0 + (ns << 3u) + (t << 1u);
                            m5_sf_mma_step_u32<KS>(
                                c0[ns], c1[ns], c2[ns], c3[ns], ra,
                                bp[KS * 8 + t], bp[KS * 8 + 4 + t], sa_sf, sb_sf,
                                as_r0, as_r1, s_Bs[stg][col_sc], s_Bs[stg][col_sc + 1u]);
                        }
                    };
                    do_ks(std::integral_constant<int, 0>{});
                    do_ks(std::integral_constant<int, 1>{});
                    do_ks(std::integral_constant<int, 2>{});
                    do_ks(std::integral_constant<int, 3>{});
                }

                if (k_next < K) {
                    stg ^= 1u;
                    put_smem(stg, av0, av1, bv, asc, bsc);
                    __syncthreads();
                }
            }

            if (warp_active) {
                const uint32_t t2  = t << 1u;
                const uint32_t r0  = wr0 + g;
                const uint32_t r1  = r0 + 8u;
                const int32_t  sl0 = (r0 < mc) ? s_slot[r0] : -1;
                const int32_t  sl1 = (r1 < mc) ? s_slot[r1] : -1;
                const bool even_n  = ((down.N & 1u) == 0u);
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS; ++ns) {
                    const uint32_t col0 = n0 + wn0 + (ns << 3u) + t2;
                    const uint32_t col1 = col0 + 1u;
                    if (sl0 >= 0) {
                        float* dst = down_slots + static_cast<size_t>(sl0) * down.N;
                        if (even_n && col1 < down.N) {
                            *reinterpret_cast<float2*>(dst + col0) = make_float2(c0[ns], c1[ns]);
                        } else {
                            if (col0 < down.N) dst[col0] = c0[ns];
                            if (col1 < down.N) dst[col1] = c1[ns];
                        }
                    }
                    if (sl1 >= 0) {
                        float* dst = down_slots + static_cast<size_t>(sl1) * down.N;
                        if (even_n && col1 < down.N) {
                            *reinterpret_cast<float2*>(dst + col0) = make_float2(c2[ns], c3[ns]);
                        } else {
                            if (col0 < down.N) dst[col0] = c2[ns];
                            if (col1 < down.N) dst[col1] = c3[ns];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 7: 2-Bit Exact-Rescore Proxy LM Head (`M5Proxy2LmHead`, ~226 MB for V=262144!)
 *          + Rule-0 Online Adaptive MTP Depth (`M5AdaptiveMtpState`, ZERO hard cap!)
 * ============================================================================ */

static constexpr uint32_t kM5Proxy2Ctas     = 96u;   /* 2x 48-SM GB10 -> 0% tail-wave imbalance */
static constexpr uint32_t kM5Proxy2HwPerCta = 16u;   /* 256 threads = 16 half-warps */
static constexpr uint32_t kM5Proxy2NumCands = kM5Proxy2Ctas * kM5Proxy2HwPerCta * 2u; /* 3072 */
static constexpr uint32_t kM5Proxy2TopK     = 64u;   /* exact BF16 rescore over Top-64 proxy hits */

/* Build 2-bit L2-optimal symmetric Lloyd-Max g64 proxy shadow from BF16 output.weight [V, K].
 * Levels {-3, -1, +1, +3} = 2*q - 3, byte-interleaved 4-plane packing -> 1 uint4 per 64 weights!
 * Grid = dim3((V + 7) / 8), Block = 256 (1 warp per row). 0 __half2, 0 spills! */
__global__ __launch_bounds__(256, 4)
void k_m5_proxy2_build_pdl(
    const __nv_bfloat16* __restrict__ d_w_bf16, /* [V, K] */
    uint4*               __restrict__ d_w_q2,   /* [V, K / 64] (16 B per 64 weights) */
    __nv_bfloat16*       __restrict__ d_w_sc,   /* [V, K / 64] BF16 group scale */
    uint32_t V, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t n_g  = K >> 6u;

    if (row < V && (K & 63u) == 0u) {
        const __nv_bfloat16* wr = d_w_bf16 + static_cast<size_t>(row) * K;
        uint4*         qd = d_w_q2 + static_cast<size_t>(row) * n_g;
        __nv_bfloat16* sd = d_w_sc + static_cast<size_t>(row) * n_g;

        for (uint32_t g = 0u; g < n_g; ++g) {
            const uint32_t base = g << 6u;
            /* Each lane holds 2 weights: idx0 = lane, idx1 = lane + 32 */
            const float w0 = bf16_to_f32_exact(__ldg(&wr[base + lane]));
            const float w1 = bf16_to_f32_exact(__ldg(&wr[base + lane + 32u]));

            const float sq  = warp_reduce_sum(fmaf(w0, w0, w1 * w1));
            const float rms = sqrtf(sq * (1.0f / 64.0f));
            const float thr = rms * 0.9816f; /* optimal Gaussian midpoint between +-1 and +-3 */

            auto quant1 = [thr](float w) -> uint32_t {
                if (w >= thr)  return 3u;
                if (w >= 0.0f) return 2u;
                if (w >= -thr) return 1u;
                return 0u;
            };
            const uint32_t q0 = quant1(w0);
            const uint32_t q1 = quant1(w1);

            /* L2-optimal closed-form group scale: sum(w * (2q - 3)) / sum((2q - 3)^2) */
            const float c0 = static_cast<float>(static_cast<int32_t>(q0 * 2u) - 3);
            const float c1 = static_cast<float>(static_cast<int32_t>(q1 * 2u) - 3);
            const float num = warp_reduce_sum(fmaf(w0, c0, w1 * c1));
            const float den = warp_reduce_sum(fmaf(c0, c0, c1 * c1));
            const float sc  = (den > 0.0f) ? (num / den) : 0.0f;

            /* Pack 64 2-bit codes into 4 uint32_t words (each word = 16 codes in 4 byte-interleaved planes) */
            /* Lane l in [0..31]: word 0 = idx 0..15, word 1 = idx 16..31, word 2 = idx 32..47, word 3 = idx 48..63 */
            const uint32_t b_lo = (lane & 3u) << 3u;         /* byte 0..3 -> bit shift 0,8,16,24 */
            const uint32_t p_lo = ((lane >> 2u) & 3u) << 1u; /* plane 0..3 -> bit shift 0,2,4,6 */
            const uint32_t sh   = b_lo + p_lo;

            const uint32_t m0 = (lane < 16u)  ? (q0 << sh) : 0u;
            const uint32_t m1 = (lane >= 16u) ? (q0 << sh) : 0u;
            const uint32_t m2 = (lane < 16u)  ? (q1 << sh) : 0u;
            const uint32_t m3 = (lane >= 16u) ? (q1 << sh) : 0u;

            auto warp_or = [](uint32_t v) -> uint32_t {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v |= __shfl_xor_sync(0xFFFFFFFFu, v, off);
                return v;
            };
            const uint32_t wd0 = warp_or(m0);
            const uint32_t wd1 = warp_or(m1);
            const uint32_t wd2 = warp_or(m2);
            const uint32_t wd3 = warp_or(m3);

            if (lane == 0u) {
                qd[g] = make_uint4(wd0, wd1, wd2, wd3);
                sd[g] = f32_to_bf16_rn_exact(sc);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Quantize activation x [M, K] -> INT8-g64 (x_q8 [M, K/4], x_sc [M, K/64], x_sum [M, K/64]).
 * Grid = dim3(K / 64, M), Block = 32 (1 warp per 64-group). 0 SMEM, 0 spills! */
__global__ __launch_bounds__(32, 8)
void k_m5_proxy2_quant_x_pdl(
    const float* __restrict__ d_x,     /* [M, K] */
    int32_t*     __restrict__ d_x_q8,  /* [M, K / 4] packed int8x4 */
    float*       __restrict__ d_x_sc,  /* [M, K / 64] */
    int32_t*     __restrict__ d_x_sum, /* [M, K / 64] sum of 64 int8 values */
    uint32_t M, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t g    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_g  = K >> 6u;

    if (m < M && g < n_g) {
        const float* xr = d_x + static_cast<size_t>(m) * K + (static_cast<size_t>(g) << 6u);
        const float v0 = xr[lane * 2u + 0u];
        const float v1 = xr[lane * 2u + 1u];
        const float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q0 = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(v0 * inv, -127.0f), 127.0f)));
        const int32_t q1 = static_cast<int32_t>(__float2int_rn(fminf(fmaxf(v1 * inv, -127.0f), 127.0f)));
        const int32_t q2 = __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
        const int32_t q3 = __shfl_xor_sync(0xFFFFFFFFu, q1, 1);

        const int32_t gsum = static_cast<int32_t>(warp_reduce_sum(static_cast<float>(q0 + q1)));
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
    BE_PDL_TAIL();
}

/* Streaming 2-Bit Proxy Scan: 96 CTAs x 16 half-warps = 1,536 half-warps x Top-2 = 3,072 candidates!
 * Reads ONLY 226.5 MB for V=262,144, K=3,072 (7.1x smaller than 1.61 GB BF16)!
 * Grid = dim3(kM5Proxy2Ctas, M), Block = 256. 0 spills! */
__global__ __launch_bounds__(256, 3)
void k_m5_proxy2_scan_pdl(
    const uint4*         __restrict__ d_w_q2,    /* [V, K / 64] */
    const __nv_bfloat16* __restrict__ d_w_sc,    /* [V, K / 64] */
    const int32_t*       __restrict__ d_x_q8,    /* [M, K / 4] */
    const float*         __restrict__ d_x_sc,    /* [M, K / 64] */
    const int32_t*       __restrict__ d_x_sum,   /* [M, K / 64] */
    float*               __restrict__ d_cval,    /* [M, kM5Proxy2NumCands] */
    int32_t*             __restrict__ d_cid,     /* [M, kM5Proxy2NumCands] */
    uint32_t M, uint32_t V, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ int32_t s_xq8[2048]; /* caches up to K=8192 INT8 activations in 8 KiB SMEM! */
    __shared__ float   s_xsc[128];
    __shared__ int32_t s_xsm[128];

    const uint32_t m     = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t hw    = tid >> 4u;  /* 0..15 half-warp */
    const uint32_t l16   = tid & 15u;  /* 0..15 lane in half-warp */
    const uint32_t hw_id = blockIdx.x * kM5Proxy2HwPerCta + hw;
    const uint32_t tot_hw= gridDim.x * kM5Proxy2HwPerCta;
    const uint32_t n_g   = K >> 6u;
    const uint32_t k4    = K >> 2u;

    if (m < M && (K & 63u) == 0u) {
        const int32_t* xq_g = d_x_q8  + static_cast<size_t>(m) * k4;
        const float*   xs_g = d_x_sc  + static_cast<size_t>(m) * n_g;
        const int32_t* xm_g = d_x_sum + static_cast<size_t>(m) * n_g;
        const bool use_smem = (K <= 8192u);
        if (use_smem) {
            for (uint32_t i = tid; i < k4; i += 256u) s_xq8[i] = xq_g[i];
            for (uint32_t i = tid; i < n_g; i += 256u) { s_xsc[i] = xs_g[i]; s_xsm[i] = xm_g[i]; }
        }
        __syncthreads();

        float   b0_v = -CUDART_INF_F, b1_v = -CUDART_INF_F;
        int32_t b0_i = -1,            b1_i = -1;

        const uint32_t pair_hw0 = blockIdx.x * kM5Proxy2HwPerCta + (hw & ~1u);
        for (uint32_t r_base = pair_hw0; r_base < V; r_base += tot_hw) {
            const uint32_t row = r_base + (hw & 1u);
            float acc = 0.0f;
            if (row < V) {
                const uint4*         wq_r = d_w_q2 + static_cast<size_t>(row) * n_g;
                const __nv_bfloat16* ws_r = d_w_sc + static_cast<size_t>(row) * n_g;

                for (uint32_t g = l16; g < n_g; g += 16u) {
                    const uint4 qw = load_u4_l1_noalloc(wq_r, g);
                    const float wsc = bf16_to_f32_exact(__ldg(&ws_r[g]));
                    const uint32_t xb = g << 4u;
                    int32_t di = 0;

                    auto dp4_word = [&](uint32_t wd, uint32_t o) {
                        const int32_t x0 = use_smem ? s_xq8[xb + o + 0u] : __ldg(&xq_g[xb + o + 0u]);
                        const int32_t x1 = use_smem ? s_xq8[xb + o + 1u] : __ldg(&xq_g[xb + o + 1u]);
                        const int32_t x2 = use_smem ? s_xq8[xb + o + 2u] : __ldg(&xq_g[xb + o + 2u]);
                        const int32_t x3 = use_smem ? s_xq8[xb + o + 3u] : __ldg(&xq_g[xb + o + 3u]);
                        di = __dp4a(static_cast<int32_t>( wd        & 0x03030303u), x0, di);
                        di = __dp4a(static_cast<int32_t>((wd >> 2u) & 0x03030303u), x1, di);
                        di = __dp4a(static_cast<int32_t>((wd >> 4u) & 0x03030303u), x2, di);
                        di = __dp4a(static_cast<int32_t>((wd >> 6u) & 0x03030303u), x3, di);
                    };
                    dp4_word(qw.x,  0u);
                    dp4_word(qw.y,  4u);
                    dp4_word(qw.z,  8u);
                    dp4_word(qw.w, 12u);

                    const float   xsc = use_smem ? s_xsc[g] : __ldg(&xs_g[g]);
                    const int32_t xsm = use_smem ? s_xsm[g] : __ldg(&xm_g[g]);
                    acc = fmaf(static_cast<float>(2 * di - 3 * xsm), xsc * wsc, acc);
                }
            }
            /* Warp-convergent 16-lane half-warp reduce */
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);

            if (row < V && l16 == 0u) {
                const int32_t rid = static_cast<int32_t>(row);
                if (acc > b0_v || (acc == b0_v && (b0_i < 0 || rid < b0_i))) {
                    b1_v = b0_v; b1_i = b0_i;
                    b0_v = acc;  b0_i = rid;
                } else if (acc > b1_v || (acc == b1_v && (b1_i < 0 || rid < b1_i))) {
                    b1_v = acc;  b1_i = rid;
                }
            }
        }

        if (l16 == 0u) {
            const size_t base = static_cast<size_t>(m) * kM5Proxy2NumCands + static_cast<size_t>(hw_id) * 2u;
            d_cval[base + 0u] = b0_v; d_cid[base + 0u] = b0_i;
            d_cval[base + 1u] = b1_v; d_cid[base + 1u] = b1_i;
        }
    }
    BE_PDL_TAIL();
}

/* Exact BF16 Top-64 Rescore & Argmax over 3,072 Proxy Candidates (~384 KB DRAM, < 10 us!).
 * Grid = M, Block = 256. 0 spills, strict single-exit PDL! */
__global__ __launch_bounds__(256, 2)
void k_m5_proxy2_rescore_bf16_pdl(
    const __nv_bfloat16* __restrict__ d_w_bf16,    /* [V, K] */
    const float*         __restrict__ d_x,         /* [M, K] */
    const float*         __restrict__ d_cval,      /* [M, kM5Proxy2NumCands] */
    const int32_t*       __restrict__ d_cid,       /* [M, kM5Proxy2NumCands] */
    int32_t*             __restrict__ d_argmax_out,/* [M] */
    uint32_t M, uint32_t V, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ float   s_v[kM5Proxy2NumCands];  /* 12 KiB */
    __shared__ int32_t s_id[kM5Proxy2NumCands]; /* 12 KiB */
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_wp[8];
    __shared__ int32_t s_top[kM5Proxy2TopK];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && V > 0u && K > 0u) {
        const size_t cbase = static_cast<size_t>(m) * kM5Proxy2NumCands;
        for (uint32_t i = tid; i < kM5Proxy2NumCands; i += 256u) {
            s_v[i]  = d_cval[cbase + i];
            s_id[i] = d_cid[cbase + i];
        }
        __syncthreads();

        /* Select Top-64 proxy candidates deterministically */
        for (uint32_t k = 0u; k < kM5Proxy2TopK; ++k) {
            float   bv = -CUDART_INF_F;
            int32_t bi = -1;
            int32_t bp = -1;
            for (uint32_t i = tid; i < kM5Proxy2NumCands; i += 256u) {
                const int32_t id = s_id[i];
                const float   v  = s_v[i];
                if (id >= 0 && (v > bv || (v == bv && (bi < 0 || id < bi)))) {
                    bv = v; bi = id; bp = static_cast<int32_t>(i);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
                if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {
                    bv = ov; bi = oi; bp = op;
                }
            }
            if (lane == 0u) { s_wv[warp] = bv; s_wi[warp] = bi; s_wp[warp] = bp; }
            __syncthreads();
            if (tid == 0u) {
                float   gv = -CUDART_INF_F;
                int32_t gi = -1, gp = -1;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    if (s_wi[w] >= 0 && (s_wv[w] > gv || (s_wv[w] == gv && (gi < 0 || s_wi[w] < gi)))) {
                        gv = s_wv[w]; gi = s_wi[w]; gp = s_wp[w];
                    }
                }
                s_top[k] = gi;
                if (gp >= 0) { s_id[gp] = -1; s_v[gp] = -CUDART_INF_F; }
            }
            __syncthreads();
        }

        /* Exact BF16 dot-product rescore across all Top-64 candidates (8 warps x 8 rows!) */
        const float* xr = d_x + static_cast<size_t>(m) * K;
        const bool fast_u4 = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(d_w_bf16) & 15ULL) == 0ULL);
        const uint32_t n8 = K >> 3u;
        float   best_v = -CUDART_INF_F;
        int32_t best_i = -1;

        for (uint32_t ci = warp; ci < kM5Proxy2TopK; ci += 8u) {
            const int32_t row = s_top[ci];
            if (row < 0 || static_cast<uint32_t>(row) >= V) continue;
            const __nv_bfloat16* wr = d_w_bf16 + static_cast<size_t>(row) * K;
            float acc = 0.0f;
            if (fast_u4) {
                const uint4*  w4 = reinterpret_cast<const uint4*>(wr);
                const float4* x4 = reinterpret_cast<const float4*>(xr);
                for (uint32_t i8 = lane; i8 < n8; i8 += 32u) {
                    const uint4 q = load_u4_l1_noalloc(w4, i8);
                    float wd[8];
                    unpack_bf16x8_u4(q, wd);
                    const float4 a0 = __ldg(&x4[(i8 << 1u) + 0u]);
                    const float4 a1 = __ldg(&x4[(i8 << 1u) + 1u]);
                    acc = fmaf(wd[0], a0.x, acc); acc = fmaf(wd[1], a0.y, acc);
                    acc = fmaf(wd[2], a0.z, acc); acc = fmaf(wd[3], a0.w, acc);
                    acc = fmaf(wd[4], a1.x, acc); acc = fmaf(wd[5], a1.y, acc);
                    acc = fmaf(wd[6], a1.z, acc); acc = fmaf(wd[7], a1.w, acc);
                }
            } else {
                for (uint32_t k = lane; k < K; k += 32u) {
                    acc = fmaf(bf16_to_f32_exact(__ldg(&wr[k])), __ldg(&xr[k]), acc);
                }
            }
            const float dot = warp_reduce_sum(acc);
            if (lane == 0u && (dot > best_v || (dot == best_v && (best_i < 0 || row < best_i)))) {
                best_v = dot;
                best_i = row;
            }
        }
        if (lane == 0u) { s_wv[warp] = best_v; s_wi[warp] = best_i; }
        __syncthreads();
        if (tid == 0u) {
            float   gv = -CUDART_INF_F;
            int32_t gi = 0;
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (s_wi[w] >= 0 && (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi))) {
                    gv = s_wv[w]; gi = s_wi[w];
                }
            }
            d_argmax_out[m] = gi;
        }
    }
    BE_PDL_TAIL();
}

/* Self-contained GPU-resident 2-Bit Exact-Rescore Proxy LM Head (ideal for fast MTP drafting). */
struct M5Proxy2LmHead {
    static constexpr uint32_t kMaxM = 16u;
    uint32_t V = 0u, K = 0u;
    const __nv_bfloat16* d_target_bf16 = nullptr;

    uint4*         d_w_q2 = nullptr; /* [V, K / 64] (~201 MB for V=262144, K=3072) */
    __nv_bfloat16* d_w_sc = nullptr; /* [V, K / 64] (~25 MB) */
    int32_t*       d_x_q8 = nullptr; /* [kMaxM, K / 4] */
    float*         d_x_sc = nullptr; /* [kMaxM, K / 64] */
    int32_t*       d_x_sum= nullptr; /* [kMaxM, K / 64] */
    float*         d_cval = nullptr; /* [kMaxM, kM5Proxy2NumCands] */
    int32_t*       d_cid  = nullptr; /* [kMaxM, kM5Proxy2NumCands] */

    size_t shadow_bytes() const {
        if (V == 0u || K == 0u) return 0u;
        const size_t n_g = static_cast<size_t>(V) * (K >> 6u);
        return n_g * (sizeof(uint4) + sizeof(__nv_bfloat16));
    }

    void destroy() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_w_q2); cf(d_w_sc); cf(d_x_q8); cf(d_x_sc); cf(d_x_sum); cf(d_cval); cf(d_cid);
        V = K = 0u;
        d_target_bf16 = nullptr;
    }

    cudaError_t build_bf16(
        const __nv_bfloat16* d_w, uint32_t vocab, uint32_t hidden, cudaStream_t stream = nullptr)
    {
        destroy();
        if (!d_w || vocab == 0u || hidden == 0u || (hidden & 63u) != 0u) return cudaErrorInvalidValue;
        V = vocab; K = hidden; d_target_bf16 = d_w;
        const size_t n_g = static_cast<size_t>(V) * (K >> 6u);
        auto al = [](auto** p, size_t n) { return cudaMalloc(p, n * sizeof(**p)); };
        cudaError_t err = cudaSuccess;
        if ((err = al(&d_w_q2,  n_g))                                        != cudaSuccess) goto fail;
        if ((err = al(&d_w_sc,  n_g))                                        != cudaSuccess) goto fail;
        if ((err = al(&d_x_q8,  static_cast<size_t>(kMaxM) * (K >> 2u)))     != cudaSuccess) goto fail;
        if ((err = al(&d_x_sc,  static_cast<size_t>(kMaxM) * (K >> 6u)))     != cudaSuccess) goto fail;
        if ((err = al(&d_x_sum, static_cast<size_t>(kMaxM) * (K >> 6u)))     != cudaSuccess) goto fail;
        if ((err = al(&d_cval,  static_cast<size_t>(kMaxM) * kM5Proxy2NumCands)) != cudaSuccess) goto fail;
        if ((err = al(&d_cid,   static_cast<size_t>(kMaxM) * kM5Proxy2NumCands)) != cudaSuccess) goto fail;

        err = m5_pdl_launch(stream, dim3((V + 7u) >> 3u), dim3(256u), 0u, false,
            k_m5_proxy2_build_pdl, d_w, d_w_q2, d_w_sc, V, K);
        if (err != cudaSuccess) goto fail;
        return cudaSuccess;
    fail:
        destroy();
        return err;
    }

    cudaError_t run_argmax(
        const float* d_x, uint32_t M, int32_t* d_argmax_out,
        cudaStream_t stream = nullptr, bool enable_pdl = true) const
    {
        if (!d_target_bf16 || !d_w_q2 || !d_x || !d_argmax_out || M == 0u || M > kMaxM) {
            return cudaErrorInvalidValue;
        }
        cudaError_t err = m5_pdl_launch(stream, dim3(K >> 6u, M), dim3(32u), 0u, enable_pdl,
            k_m5_proxy2_quant_x_pdl, d_x, d_x_q8, d_x_sc, d_x_sum, M, K);
        if (err != cudaSuccess) return err;
        err = m5_pdl_launch(stream, dim3(kM5Proxy2Ctas, M), dim3(256u), 0u, enable_pdl,
            k_m5_proxy2_scan_pdl, d_w_q2, d_w_sc, d_x_q8, d_x_sc, d_x_sum, d_cval, d_cid, M, V, K);
        if (err != cudaSuccess) return err;
        return m5_pdl_launch(stream, dim3(M), dim3(256u), 0u, enable_pdl,
            k_m5_proxy2_rescore_bf16_pdl, d_target_bf16, d_x, d_cval, d_cid, d_argmax_out, M, V, K);
    }
};

/* Rule-0 Online Adaptive MTP Depth Controller (NO hard cap when max_depth > 3!). */
struct M5AdaptiveMtpState {
    uint32_t cur_k          = 0u;
    uint32_t full_streak    = 0u;
    uint32_t low_streak     = 0u;
    float    ema_rate       = 0.5f;
    uint64_t total_steps    = 0u;
    uint64_t total_drafted  = 0u;
    uint64_t total_accepted = 0u;

    void reset() {
        cur_k = full_streak = low_streak = 0u;
        ema_rate = 0.5f;
        total_steps = total_drafted = total_accepted = 0u;
    }
};

static inline uint32_t m5_mtp_choose_k(
    M5AdaptiveMtpState& st,
    uint32_t max_depth,
    uint32_t env_override_k = 0u,
    uint32_t seed_k = 0u)
{
    if (max_depth == 0u) return 0u;
    if (env_override_k > 0u) {
        const uint32_t k = (env_override_k > max_depth) ? max_depth : env_override_k;
        st.cur_k = k;
        return k;
    }
    if (st.cur_k == 0u) {
        const uint32_t def_seed = (seed_k > 0u) ? seed_k : ((max_depth >= 2u) ? 2u : 1u);
        st.cur_k = (def_seed > max_depth) ? max_depth : def_seed;
    }
    if (st.cur_k > max_depth) st.cur_k = max_depth;
    if (st.cur_k < 1u) st.cur_k = 1u;
    return st.cur_k;
}

static inline void m5_mtp_observe(
    M5AdaptiveMtpState& st,
    uint32_t k_used,
    uint32_t n_accepted,
    uint32_t max_depth)
{
    if (k_used == 0u || max_depth == 0u) return;
    if (n_accepted > k_used) n_accepted = k_used;
    st.total_steps    += 1u;
    st.total_drafted  += k_used;
    st.total_accepted += n_accepted;

    const float rate = static_cast<float>(n_accepted) / static_cast<float>(k_used);
    st.ema_rate = (st.total_steps == 1u) ? rate : (0.65f * st.ema_rate + 0.35f * rate);

    if (n_accepted == k_used) {
        st.full_streak += 1u;
        st.low_streak   = 0u;
        if (st.full_streak >= 2u && st.cur_k < max_depth) {
            st.cur_k += 1u;
            st.full_streak = 0u;
        }
    } else if (n_accepted == 0u) {
        st.full_streak = 0u;
        st.low_streak += 1u;
        if (st.cur_k > 1u) {
            st.cur_k = (st.cur_k > 2u && st.ema_rate < 0.35f) ? 1u : (st.cur_k - 1u);
        }
    } else if (rate < 0.45f) {
        st.full_streak = 0u;
        st.low_streak += 1u;
        if (st.low_streak >= 2u && st.cur_k > 1u) {
            st.cur_k -= 1u;
            st.low_streak = 0u;
        }
    } else {
        st.full_streak = 0u;
        st.low_streak  = 0u;
    }
    if (st.cur_k > max_depth) st.cur_k = max_depth;
    if (st.cur_k < 1u) st.cur_k = 1u;
}

/* ============================================================================
 * SUITE 8: Strata NVMe Slot-Indirect 0-ULP MXFP4 Kernels + Native 3D EXL3 2-Mat ReLU2
 * ============================================================================ */

struct M5StrataMxfp4Layout {
    uint32_t L = 0u, I = 0u;
    uint32_t is_relu2 = 0u;
    size_t   w1_w_off   = 0u; /* gate_w or w1_w */
    size_t   w1_s_off   = 0u; /* gate_s or w1_s */
    size_t   up_w_off   = 0u; /* 0 if is_relu2 */
    size_t   up_s_off   = 0u;
    size_t   down_w_off = 0u;
    size_t   down_s_off = 0u;
    size_t   expert_bytes = 0u; /* 4096-byte aligned for O_DIRECT */

    static inline size_t align_up(size_t v, size_t a) { return (v + a - 1u) & ~(a - 1u); }

    static inline M5StrataMxfp4Layout make(uint32_t L_dim, uint32_t I_dim, bool relu2) {
        M5StrataMxfp4Layout o{};
        o.L = L_dim; o.I = I_dim; o.is_relu2 = relu2 ? 1u : 0u;
        const size_t w1_wb = static_cast<size_t>(I_dim) * (L_dim >> 1u);
        const size_t w1_sb = static_cast<size_t>(I_dim) * (L_dim >> 5u);
        const size_t dn_wb = static_cast<size_t>(L_dim) * (I_dim >> 1u);
        const size_t dn_sb = static_cast<size_t>(L_dim) * (I_dim >> 5u);
        size_t off = 0u;
        o.w1_w_off = off; off = align_up(off + w1_wb, 256u);
        o.w1_s_off = off; off = align_up(off + w1_sb, 256u);
        if (!relu2) {
            o.up_w_off = off; off = align_up(off + w1_wb, 256u);
            o.up_s_off = off; off = align_up(off + w1_sb, 256u);
        }
        o.down_w_off = off; off = align_up(off + dn_wb, 256u);
        o.down_s_off = off; off = align_up(off + dn_sb, 256u);
        o.expert_bytes = align_up(off, 4096u);
        return o;
    }
};

/* Strata NVMe Slot-Indirect 2-Matrix MXFP4 (`w1 -> clamped_relu2`):
 * Indexes `d_active_ptrs[sl]` directly from `SparkStrataGpuPool::resolve_layer_batch`!
 * Exact same quarter-warp FMA & reduction order as `k_m5_moe_mxfp4_w1_relu2_m1_pdl` -> 0-ULP vs VRAM!
 * Grid = dim3((I + 15) / 16, M * top_k), Block = 128. */
__global__ __launch_bounds__(128, 6)
void k_m5_strata_mxfp4_w1_relu2_pdl(
    const uint8_t* const* __restrict__ d_active_ptrs, /* [M * top_k] from SparkStrataGpuPool */
    M5StrataMxfp4Layout lay,
    const float*   __restrict__ x_in,    /* [M, L] */
    float*         __restrict__ act_out, /* [M * top_k, I] */
    uint32_t M, uint32_t top_k,
    float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    const uint32_t sl  = blockIdx.y;
    const uint32_t qw  = threadIdx.x >> 3u;
    const uint32_t l8  = threadIdx.x & 7u;
    const uint32_t row = blockIdx.x * 16u + qw;

    if (sl < M * top_k && row < lay.I && (lay.L & 31u) == 0u) {
        const uint8_t* base = d_active_ptrs[sl];
        if (base != nullptr) {
            const uint32_t K   = lay.L;
            const uint32_t n4  = K >> 5u;
            const uint32_t wb  = K >> 1u;
            const uint32_t sb  = K >> 5u;
            const uint4*   w4  = reinterpret_cast<const uint4*>(base + lay.w1_w_off + static_cast<size_t>(row) * wb);
            const uint8_t* sw  = base + lay.w1_s_off + static_cast<size_t>(row) * sb;
            const float4*  x4  = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl / top_k) * K);

            float acc = 0.0f;
            for (uint32_t i4 = l8; i4 < n4; i4 += 8u) {
                const uint4 vw = load_u4_l1_noalloc(w4, i4);
                const float sc = decode_ue8m0_f32(__ldg(&sw[i4]));
                const uint32_t x0 = i4 << 3u;
                acc += m5_dot_fp4_u32_8(vw.x, __ldg(&x4[x0 + 0u]), __ldg(&x4[x0 + 1u]), sc);
                acc += m5_dot_fp4_u32_8(vw.y, __ldg(&x4[x0 + 2u]), __ldg(&x4[x0 + 3u]), sc);
                acc += m5_dot_fp4_u32_8(vw.z, __ldg(&x4[x0 + 4u]), __ldg(&x4[x0 + 5u]), sc);
                acc += m5_dot_fp4_u32_8(vw.w, __ldg(&x4[x0 + 6u]), __ldg(&x4[x0 + 7u]), sc);
            }
            acc = m5_qwarp_reduce_sum(acc);
            if (l8 == 0u) {
                act_out[static_cast<size_t>(sl) * lay.I + row] = m5_clamped_relu2(acc, clamp_scale, inv_clamp_scale);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Strata NVMe Slot-Indirect 3-Matrix MXFP4 (`gate, up -> SwiGLU`):
 * Exact same warp FMA & reduction order as `k_m5_moe_mxfp4_gu_swiglu_pdl` -> 0-ULP vs VRAM!
 * Grid = dim3((I + 3) / 4, M * top_k), Block = 128. */
__global__ __launch_bounds__(128, 6)
void k_m5_strata_mxfp4_gu_swiglu_pdl(
    const uint8_t* const* __restrict__ d_active_ptrs,
    M5StrataMxfp4Layout lay,
    const float*   __restrict__ x_in,
    float*         __restrict__ act_out,
    uint32_t M, uint32_t top_k)
{
    BE_PDL_ENTRY();
    const uint32_t sl   = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (sl < M * top_k && row < lay.I && (lay.L & 31u) == 0u) {
        const uint8_t* base = d_active_ptrs[sl];
        if (base != nullptr) {
            const uint32_t K  = lay.L;
            const uint32_t n4 = K >> 5u;
            const uint32_t wb = K >> 1u;
            const uint32_t sb = K >> 5u;
            const uint4*   wg4 = reinterpret_cast<const uint4*>(base + lay.w1_w_off + static_cast<size_t>(row) * wb);
            const uint8_t* sg  = base + lay.w1_s_off + static_cast<size_t>(row) * sb;
            const uint4*   wu4 = reinterpret_cast<const uint4*>(base + lay.up_w_off + static_cast<size_t>(row) * wb);
            const uint8_t* su  = base + lay.up_s_off + static_cast<size_t>(row) * sb;
            const float4*  x4  = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl / top_k) * K);

            float ag = 0.0f, au = 0.0f;
            for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                const uint4 vg  = load_u4_l1_noalloc(wg4, i4);
                const uint4 vu  = load_u4_l1_noalloc(wu4, i4);
                const float scg = decode_ue8m0_f32(__ldg(&sg[i4]));
                const float scu = decode_ue8m0_f32(__ldg(&su[i4]));
                const uint32_t x0 = i4 << 3u;
                const float4 a0 = __ldg(&x4[x0 + 0u]), a1 = __ldg(&x4[x0 + 1u]);
                const float4 a2 = __ldg(&x4[x0 + 2u]), a3 = __ldg(&x4[x0 + 3u]);
                const float4 a4 = __ldg(&x4[x0 + 4u]), a5 = __ldg(&x4[x0 + 5u]);
                const float4 a6 = __ldg(&x4[x0 + 6u]), a7 = __ldg(&x4[x0 + 7u]);
                ag += m5_dot_fp4_u32_8(vg.x, a0, a1, scg);
                ag += m5_dot_fp4_u32_8(vg.y, a2, a3, scg);
                ag += m5_dot_fp4_u32_8(vg.z, a4, a5, scg);
                ag += m5_dot_fp4_u32_8(vg.w, a6, a7, scg);
                au += m5_dot_fp4_u32_8(vu.x, a0, a1, scu);
                au += m5_dot_fp4_u32_8(vu.y, a2, a3, scu);
                au += m5_dot_fp4_u32_8(vu.z, a4, a5, scu);
                au += m5_dot_fp4_u32_8(vu.w, a6, a7, scu);
            }
            ag = warp_reduce_sum(ag);
            au = warp_reduce_sum(au);
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl) * lay.I + row] = silu_f32(ag) * au;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Strata NVMe Slot-Indirect MXFP4 Down-Proj:
 * Exact same warp FMA & reduction order as `k_m5_moe_mxfp4_down_m1_pdl` -> 0-ULP vs VRAM!
 * Grid = dim3((L + 3) / 4, M * top_k), Block = 128. */
__global__ __launch_bounds__(128, 6)
void k_m5_strata_mxfp4_down_pdl(
    const uint8_t* const* __restrict__ d_active_ptrs,
    M5StrataMxfp4Layout lay,
    const float*   __restrict__ act_in,
    float*         __restrict__ down_out,
    uint32_t M, uint32_t top_k)
{
    BE_PDL_ENTRY();
    const uint32_t sl   = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;

    if (sl < M * top_k && row < lay.L && (lay.I & 31u) == 0u) {
        const uint8_t* base = d_active_ptrs[sl];
        if (base != nullptr) {
            const uint32_t K  = lay.I;
            const uint32_t n4 = K >> 5u;
            const uint32_t wb = K >> 1u;
            const uint32_t sb = K >> 5u;
            const uint4*   wd4 = reinterpret_cast<const uint4*>(base + lay.down_w_off + static_cast<size_t>(row) * wb);
            const uint8_t* sd  = base + lay.down_s_off + static_cast<size_t>(row) * sb;
            const float4*  x4  = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl) * K);

            float acc = 0.0f;
            for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                const uint4 vd = load_u4_l1_noalloc(wd4, i4);
                const float sc = decode_ue8m0_f32(__ldg(&sd[i4]));
                const uint32_t x0 = i4 << 3u;
                acc += m5_dot_fp4_u32_8(vd.x, __ldg(&x4[x0 + 0u]), __ldg(&x4[x0 + 1u]), sc);
                acc += m5_dot_fp4_u32_8(vd.y, __ldg(&x4[x0 + 2u]), __ldg(&x4[x0 + 3u]), sc);
                acc += m5_dot_fp4_u32_8(vd.z, __ldg(&x4[x0 + 4u]), __ldg(&x4[x0 + 5u]), sc);
                acc += m5_dot_fp4_u32_8(vd.w, __ldg(&x4[x0 + 6u]), __ldg(&x4[x0 + 7u]), sc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0u) {
                down_out[static_cast<size_t>(sl) * lay.L + row] = acc;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Native 3D EXL3 2-Matrix Non-Gated ReLU2 (`w1 -> FWHT-128 -> sv -> clamped_relu2 -> optional down_su + FWHT-128`).
 * Self-contained, supports ALL EXL3 bit-widths (bits2 = 2..16: 1.5, 2.5, 3.0, 4.0 bpw) & QTIP/MCG/MUL1,
 * strict Law-7 0-ULP for ALL M = 1..16 (and M >= 17 fallback), 0 __half2, 0 spills! */
__device__ __forceinline__ float m5_exl3_fp16_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

__device__ __forceinline__ float m5_exl3_decode_codebook(uint16_t state, uint32_t variant) {
    const uint32_t x = static_cast<uint32_t>(state);
    if (variant == 2u) {
        const uint32_t p = x * 0x83dcd12du;
        const uint32_t biased_bits = __dp4a(p, 0x01010101u, 0x4B000000u);
        const float v = fmaf(__uint_as_float(biased_bits), 0.00676727294921875f, -56771.453125f);
        return __half2float(__float2half_rn(v));
    }
    const uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
    const uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
    const float f0 = m5_exl3_fp16_to_f32(static_cast<uint16_t>(h & 0xFFFFu));
    const float f1 = m5_exl3_fp16_to_f32(static_cast<uint16_t>(h >> 16u));
    return __half2float(__float2half_rn(f0 + f1));
}

__device__ __forceinline__ float m5_exl3_fwht128_warp(float v, uint32_t lane) {
    #pragma unroll
    for (uint32_t st = 1u; st < 32u; st <<= 1u) {
        const float partner = __shfl_xor_sync(0xFFFFFFFFu, v, static_cast<int>(st));
        v = ((lane & st) == 0u) ? (v + partner) : (partner - v);
    }
    return v;
}

__device__ __forceinline__ float m5_exl3_fwht128_cross(const float* s_buf128, uint32_t ltid) {
    const uint32_t lw   = ltid >> 5u;
    const uint32_t lane = ltid & 31u;
    const float x0 = s_buf128[lane];
    const float x1 = s_buf128[32u + lane];
    const float x2 = s_buf128[64u + lane];
    const float x3 = s_buf128[96u + lane];
    const float a  = ((lw & 1u) != 0u) ? (x0 - x1) : (x0 + x1);
    const float b  = ((lw & 1u) != 0u) ? (x2 - x3) : (x2 + x3);
    return ((lw & 2u) != 0u) ? (a - b) : (a + b);
}

/* Grid = dim3(N_pad / 128, M * top_k), Block = 256. Law-7 0-ULP for ALL M! */
__global__ __launch_bounds__(256, 2)
void k_m5_moe_exl3_w1_relu2_pdl(
    const uint16_t* __restrict__ w1_trellis,  /* [E_loc, tk, tn, 8*bits2] */
    const float*    __restrict__ w1_sv,       /* [E_loc, N] nullable */
    const int32_t*  __restrict__ top_ids,     /* [M * top_k] */
    const float*    __restrict__ x_rot,       /* [M (or M*top_k), K_pad] */
    float*          __restrict__ act_out,     /* [M * top_k, N] nullable */
    const float*    __restrict__ down_su,     /* [N] or [E_loc, N] nullable */
    uint32_t        down_su_per_expert,
    float*          __restrict__ act_rot_out, /* [M * top_k, N_pad] nullable */
    uint32_t M, uint32_t top_k, uint32_t E_loc,
    uint32_t N, uint32_t N_pad, uint32_t K_pad,
    uint32_t bits2, uint32_t variant, uint32_t w1_su_per_expert,
    uint32_t ep_start, uint32_t ep_end,
    float clamp_scale, float inv_clamp_scale)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) union {
        uint32_t ring[8][65];
        float    red[8][4][17];
        float    fwht[128];
    } s_mem;

    const uint32_t tn_base = blockIdx.x << 3u;
    const uint32_t ms      = blockIdx.y;
    const uint32_t tk      = K_pad >> 4u;
    const uint32_t tn      = N_pad >> 4u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5u;
    const uint32_t tg      = warp >> 2u;
    const uint32_t kw      = warp & 3u;
    const uint32_t lane    = tid & 31u;
    const uint32_t k_off   = (lane & 3u) << 1u;

    if (ms < M * top_k && tn_base < tn && bits2 >= 2u && bits2 <= 16u) {
        const uint32_t d   = (tn_base << 4u) + (tid & 127u);
        const int32_t  gid = top_ids[ms];
        const bool active_e = (gid >= static_cast<int32_t>(ep_start) &&
                               gid <  static_cast<int32_t>(ep_end) &&
                               (static_cast<uint32_t>(gid) - ep_start) < E_loc);
        if (!active_e) {
            if (tid < 128u) {
                if (d < N && act_out != nullptr) act_out[static_cast<size_t>(ms) * N + d] = 0.0f;
                if (act_rot_out != nullptr) act_rot_out[static_cast<size_t>(ms) * N_pad + d] = 0.0f;
            }
        } else {
            const uint32_t local_e  = static_cast<uint32_t>(gid) - ep_start;
            const uint32_t words    = bits2 << 3u;
            const uint32_t n_u32    = bits2 << 2u;
            const uint32_t ring_bits= bits2 << 7u;
            const size_t tile_stride_u16 = static_cast<size_t>(tn) * words;
            const size_t exp_stride_u16  = static_cast<size_t>(tk) * tile_stride_u16;
            const uint16_t* tw_base = w1_trellis + static_cast<size_t>(local_e) * exp_stride_u16;
            const uint32_t x_row = (w1_su_per_expert != 0u) ? ms : (ms / top_k);
            const float* xm = x_rot + static_cast<size_t>(x_row) * K_pad;

            float a0[4] = {0, 0, 0, 0};
            float a1[4] = {0, 0, 0, 0};

            for (uint32_t tk_idx = kw; tk_idx < tk; tk_idx += 4u) {
                const uint32_t kb = (tk_idx << 4u) + k_off;
                const float2 xa = __ldg(reinterpret_cast<const float2*>(xm + kb));
                const float2 xb = __ldg(reinterpret_cast<const float2*>(xm + kb + 8u));
                const size_t row_off = static_cast<size_t>(tk_idx) * tile_stride_u16
                                     + static_cast<size_t>(tn_base + (tg << 2u)) * words;
                #pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint16_t* tile_u16 = tw_base + row_off + static_cast<size_t>(t) * words;
                    uint32_t* s_ring = s_mem.ring[warp];
                    if ((reinterpret_cast<uintptr_t>(tile_u16) & 15ULL) == 0ULL) {
                        if (lane < bits2) {
                            const uint4 v = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(tile_u16), lane);
                            const uint32_t o = lane << 2u;
                            s_ring[o + 0u] = v.x; s_ring[o + 1u] = v.y; s_ring[o + 2u] = v.z; s_ring[o + 3u] = v.w;
                        }
                    } else {
                        for (uint32_t i = lane; i < n_u32; i += 32u) {
                            const uint32_t lo = static_cast<uint32_t>(__ldg(&tile_u16[(i << 1u) + 0u]));
                            const uint32_t hi = static_cast<uint32_t>(__ldg(&tile_u16[(i << 1u) + 1u]));
                            s_ring[i] = lo | (hi << 16u);
                        }
                    }
                    __syncwarp();
                    if (lane == 0u) s_ring[n_u32] = s_ring[0];
                    __syncwarp();

                    const uint32_t i_base = lane << 3u;
                    float w[8];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t end   = ((i_base + j + 1u) * bits2) >> 1u;
                        const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
                        const uint32_t wi    = start >> 5u;
                        const uint32_t bit   = start & 31u;
                        const uint16_t st    = static_cast<uint16_t>(__funnelshift_l(s_ring[wi + 1u], s_ring[wi], bit) >> 16u);
                        w[j] = m5_exl3_decode_codebook(st, variant);
                    }
                    __syncwarp();
                    a0[t] = fmaf(w[0], xa.x, fmaf(w[1], xa.y, fmaf(w[2], xb.x, fmaf(w[3], xb.y, a0[t]))));
                    a1[t] = fmaf(w[4], xa.x, fmaf(w[5], xa.y, fmaf(w[6], xb.x, fmaf(w[7], xb.y, a1[t]))));
                }
            }
            __syncthreads();

            const uint32_t tc0 = lane >> 2u;
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint32_t tl = (tg << 2u) + t;
                a0[t] += __shfl_xor_sync(0xFFFFFFFFu, a0[t], 1);
                a0[t] += __shfl_xor_sync(0xFFFFFFFFu, a0[t], 2);
                a1[t] += __shfl_xor_sync(0xFFFFFFFFu, a1[t], 1);
                a1[t] += __shfl_xor_sync(0xFFFFFFFFu, a1[t], 2);
                if ((lane & 3u) == 0u) {
                    s_mem.red[tl][kw][tc0]      = a0[t];
                    s_mem.red[tl][kw][tc0 + 8u] = a1[t];
                }
            }
            __syncthreads();

            float val = 0.0f;
            if (tid < 128u) {
                const uint32_t tl = tid >> 4u;
                const uint32_t tc = tid & 15u;
                val = ((s_mem.red[tl][0][tc] + s_mem.red[tl][1][tc]) + s_mem.red[tl][2][tc]) + s_mem.red[tl][3][tc];
            }
            __syncthreads();

            if (tid < 128u) s_mem.fwht[tid] = m5_exl3_fwht128_warp(val, lane);
            __syncthreads();
            float act = 0.0f;
            if (tid < 128u) {
                val = m5_exl3_fwht128_cross(s_mem.fwht, tid);
                const float sc = (w1_sv && d < N) ? __ldg(&w1_sv[static_cast<size_t>(local_e) * N + d]) : 1.0f;
                act = m5_clamped_relu2(val * (sc * (1.0f / 128.0f)), clamp_scale, inv_clamp_scale);
                if (d < N && act_out != nullptr) act_out[static_cast<size_t>(ms) * N + d] = act;
            }
            if (act_rot_out != nullptr) {
                __syncthreads();
                if (tid < 128u) {
                    float rv = 0.0f;
                    if (d < N) {
                        const float su_v = down_su
                            ? __ldg(&down_su[down_su_per_expert ? (static_cast<size_t>(local_e) * N + d) : static_cast<size_t>(d)])
                            : 1.0f;
                        rv = act * su_v;
                    }
                    s_mem.fwht[tid] = m5_exl3_fwht128_warp(rv, lane);
                }
                __syncthreads();
                if (tid < 128u) {
                    act_rot_out[static_cast<size_t>(ms) * N_pad + d] = m5_exl3_fwht128_cross(s_mem.fwht, tid);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * Host-Side Launch Wrappers & Scratch Manager for Latent MoE (MXFP4 & BF16)
 * ============================================================================ */

struct M5MoeScratch {
    int32_t*  d_top_ids    = nullptr; /* [M, top_k] */
    float*    d_top_w      = nullptr; /* [M, top_k] */
    int32_t*  d_u_exp      = nullptr; /* [256] */
    uint32_t* d_u_cnt      = nullptr; /* [256] */
    uint32_t* d_u_slots    = nullptr; /* [256 * 8] */
    uint32_t* d_num_u      = nullptr; /* [1] */
    float*    d_act        = nullptr; /* [M * top_k, I_loc] */
    float*    d_down_slots = nullptr; /* [M * top_k, L_out] (M <= 16) */

    /* Prefill (M >= 17) zero-sync grouped TC scratch (legacy BF16 TC + Blackwell OMMA.SF) */
    int32_t*  d_sorted_tok  = nullptr; /* [M * top_k] */
    int32_t*  d_sorted_slot = nullptr; /* [M * top_k] */
    int32_t*  d_tile_exp    = nullptr; /* [max_tiles] */
    uint32_t* d_tile_m0     = nullptr; /* [max_tiles] */
    uint32_t* d_tile_mc     = nullptr; /* [max_tiles] */
    uint32_t* d_num_tiles   = nullptr; /* [1] */

    /* Blackwell OMMA.SF 2-bucket MXFP8 activation + tile metadata scratch */
    uint8_t*  d_x_fp8       = nullptr; /* [M, L_in] */
    uint8_t*  d_x_sc        = nullptr; /* [M, L_in / 32] */
    uint8_t*  d_act_fp8     = nullptr; /* [M * top_k, I_loc] */
    uint8_t*  d_act_sc      = nullptr; /* [M * top_k, I_loc / 32] */
    uint4*    d_b32_meta    = nullptr; /* [max_b32] */
    uint4*    d_b64_meta    = nullptr; /* [max_b64] */
    uint32_t* d_b_counts    = nullptr; /* [2] */

    size_t cap_mk     = 0u;
    size_t cap_act    = 0u;
    size_t cap_down   = 0u;
    size_t cap_tiles  = 0u;
    size_t cap_x_fp8  = 0u;
    size_t cap_act_f8 = 0u;
    size_t cap_b32    = 0u;
    size_t cap_b64    = 0u;

    bool ensure(uint32_t M, uint32_t top_k, uint32_t I_loc, uint32_t L_out, uint32_t E_loc) {
        const size_t n_mk = static_cast<size_t>(M) * top_k;
        if (!d_u_exp) {
            if (cudaMalloc(&d_u_exp,     256ULL * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_u_cnt,     256ULL * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_u_slots,   256ULL * 8ULL * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_num_u,     sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_num_tiles, sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_b_counts,  8ULL * sizeof(uint32_t)) != cudaSuccess) {
                free_all();
                return false;
            }
        }
        if (n_mk > cap_mk) {
            if (d_top_ids)     cudaFree(d_top_ids);
            if (d_top_w)       cudaFree(d_top_w);
            if (d_sorted_tok)  cudaFree(d_sorted_tok);
            if (d_sorted_slot) cudaFree(d_sorted_slot);
            if (cudaMalloc(&d_top_ids,     n_mk * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_top_w,       n_mk * sizeof(float))   != cudaSuccess ||
                cudaMalloc(&d_sorted_tok,  n_mk * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_sorted_slot, n_mk * sizeof(int32_t)) != cudaSuccess) {
                free_all();
                return false;
            }
            cap_mk = n_mk;
        }
        const size_t need_act = n_mk * I_loc;
        if (need_act > cap_act) {
            if (d_act) cudaFree(d_act);
            if (cudaMalloc(&d_act, need_act * sizeof(float)) != cudaSuccess) { free_all(); return false; }
            cap_act = need_act;
        }
        const size_t need_down = n_mk * L_out;
        if (need_down > cap_down) {
            if (d_down_slots) cudaFree(d_down_slots);
            if (cudaMalloc(&d_down_slots, need_down * sizeof(float)) != cudaSuccess) { free_all(); return false; }
            cap_down = need_down;
        }
        if (M > 16u) {
            const size_t need_tiles = static_cast<size_t>(E_loc) + (n_mk / kM5TcBM) + 16u;
            if (need_tiles > cap_tiles) {
                if (d_tile_exp) cudaFree(d_tile_exp);
                if (d_tile_m0)  cudaFree(d_tile_m0);
                if (d_tile_mc)  cudaFree(d_tile_mc);
                if (cudaMalloc(&d_tile_exp, need_tiles * sizeof(int32_t))  != cudaSuccess ||
                    cudaMalloc(&d_tile_m0,  need_tiles * sizeof(uint32_t)) != cudaSuccess ||
                    cudaMalloc(&d_tile_mc,  need_tiles * sizeof(uint32_t)) != cudaSuccess) {
                    free_all();
                    return false;
                }
                cap_tiles = need_tiles;
            }
            const size_t need_b32 = static_cast<size_t>(E_loc) + 4u;
            if (need_b32 > cap_b32) {
                if (d_b32_meta) cudaFree(d_b32_meta);
                if (cudaMalloc(&d_b32_meta, need_b32 * sizeof(uint4)) != cudaSuccess) { free_all(); return false; }
                cap_b32 = need_b32;
            }
            const size_t need_b64 = static_cast<size_t>(E_loc) + (n_mk / 64u) + 16u;
            if (need_b64 > cap_b64) {
                if (d_b64_meta) cudaFree(d_b64_meta);
                if (cudaMalloc(&d_b64_meta, need_b64 * sizeof(uint4)) != cudaSuccess) { free_all(); return false; }
                cap_b64 = need_b64;
            }
            const size_t need_x8 = static_cast<size_t>(M) * L_out;
            if (need_x8 > cap_x_fp8) {
                if (d_x_fp8) cudaFree(d_x_fp8);
                if (d_x_sc)  cudaFree(d_x_sc);
                if (cudaMalloc(&d_x_fp8, need_x8) != cudaSuccess ||
                    cudaMalloc(&d_x_sc,  (need_x8 + 31u) >> 5u) != cudaSuccess) {
                    free_all();
                    return false;
                }
                cap_x_fp8 = need_x8;
            }
            if (need_act > cap_act_f8) {
                if (d_act_fp8) cudaFree(d_act_fp8);
                if (d_act_sc)  cudaFree(d_act_sc);
                if (cudaMalloc(&d_act_fp8, need_act) != cudaSuccess ||
                    cudaMalloc(&d_act_sc,  (need_act + 31u) >> 5u) != cudaSuccess) {
                    free_all();
                    return false;
                }
                cap_act_f8 = need_act;
            }
        }
        return true;
    }

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_top_ids); cf(d_top_w); cf(d_u_exp); cf(d_u_cnt); cf(d_u_slots); cf(d_num_u);
        cf(d_act); cf(d_down_slots);
        cf(d_sorted_tok); cf(d_sorted_slot); cf(d_tile_exp); cf(d_tile_m0); cf(d_tile_mc); cf(d_num_tiles);
        cf(d_x_fp8); cf(d_x_sc); cf(d_act_fp8); cf(d_act_sc); cf(d_b32_meta); cf(d_b64_meta); cf(d_b_counts);
        cap_mk = cap_act = cap_down = cap_tiles = cap_x_fp8 = cap_act_f8 = cap_b32 = cap_b64 = 0u;
    }
};

/* Unified MXFP4 3D MoE Forward: M=1..16 (Law-7 0-ULP Cooperative) + M>=17 (Grouped BF16 TC Prefill). */
static inline cudaError_t launch_m5_moe_mxfp4_forward(
    const M5MoeMxfp4Proj& gate,
    const M5MoeMxfp4Proj& up,
    const M5MoeMxfp4Proj& down,
    const float* d_x_in,
    const float* d_router_logits,
    const float* d_lb_bias,
    float*       d_y_out,
    M5MoeScratch& sc,
    uint32_t M, uint32_t E_global, uint32_t top_k, float routed_scale,
    uint32_t ep_start, uint32_t ep_end,
    bool pre_routed, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    const uint32_t eff_end = (ep_start == 0u && ep_end == 0u) ? gate.E : ep_end;
    const uint32_t E_loc   = (eff_end > ep_start) ? (eff_end - ep_start) : 0u;
    if (M == 0u || E_loc == 0u || !sc.ensure(M, top_k, gate.N, down.N, E_loc)) return cudaErrorInvalidValue;

    uint32_t launches = 0u;
    cudaError_t err = cudaSuccess;
    if (!pre_routed) {
        err = m5_pdl_launch(stream, dim3(M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_router_norm_sigmoid_pdl,
            d_router_logits, d_lb_bias, sc.d_top_ids, sc.d_top_w, M, E_global, top_k, routed_scale, 0u);
        if (err != cudaSuccess) return err;
        ++launches;
    }

    if (M <= 16u && (M * top_k) <= 256u) {
        const uint32_t max_u = M * top_k;
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_dedup_m16_pdl,
            sc.d_top_ids, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, M, top_k, ep_start, eff_end);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((gate.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_gu_swiglu_pdl,
            gate, up, d_x_in, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_act, top_k);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_down_pdl,
            down, sc.d_act, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    } else if ((gate.K & 31u) == 0u && (gate.N & 31u) == 0u && (down.K & 31u) == 0u && E_loc <= kM5SfMaxGroupE) {
        /* Blackwell Native Persistent OMMA.SF (`QMMA.SF.16832.F32.E4M3.E2M1.E8` / sm_100a E4M3) Prefill! */
        const uint32_t max_u64 = static_cast<uint32_t>(sc.cap_b64);
        const uint32_t ctas_2  = m5_sf_persistent_ctas(2u);
        const uint32_t ctas_3  = m5_sf_persistent_ctas(3u);
        err = m5_pdl_launch(stream, dim3(gate.K >> 5u, M), dim3(32u), 0u, enable_pdl,
            k_m5_quant_f32_to_mxfp8_pdl, d_x_in, sc.d_x_fp8, sc.d_x_sc, M, gate.K);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_group_plan_u64_pdl,
            sc.d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_b64_meta, sc.d_b_counts, M, top_k, ep_start, E_loc, max_u64);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3(ctas_2), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_gu_swiglu_sf_pdl,
            gate, up, sc.d_x_fp8, sc.d_x_sc, sc.d_sorted_tok, sc.d_b64_meta,
            sc.d_b_counts + 0u, sc.d_b_counts + 1u, sc.d_act_fp8, sc.d_act_sc);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3(ctas_3), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_down_sf_pdl,
            down, sc.d_act_fp8, sc.d_act_sc, sc.d_sorted_slot,
            sc.d_b64_meta, sc.d_b_counts + 0u, sc.d_b_counts + 2u, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 5u;
    } else {
        const uint32_t max_tiles = static_cast<uint32_t>(sc.cap_tiles);
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, ep_start, E_loc, max_tiles);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((gate.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_gu_pdl,
            gate, up, d_x_in, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_down_pdl,
            down, sc.d_act, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    }

    if (out_launches) *out_launches = launches;
    return cudaSuccess;
}

/* Unified BF16 3D MoE Forward: M=1..16 (Law-7 0-ULP Cooperative) + M>=17 (Grouped BF16 TC Prefill). */
static inline cudaError_t launch_m5_moe_bf16_forward(
    const M5MoeBf16Proj& gate,
    const M5MoeBf16Proj& up,
    const M5MoeBf16Proj& down,
    const float* d_x_in,
    const float* d_router_logits,
    const float* d_lb_bias,
    float*       d_y_out,
    M5MoeScratch& sc,
    uint32_t M, uint32_t E_global, uint32_t top_k, float routed_scale,
    uint32_t ep_start, uint32_t ep_end,
    bool pre_routed, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    const uint32_t eff_end = (ep_start == 0u && ep_end == 0u) ? gate.E : ep_end;
    const uint32_t E_loc   = (eff_end > ep_start) ? (eff_end - ep_start) : 0u;
    if (M == 0u || E_loc == 0u || !sc.ensure(M, top_k, gate.N, down.N, E_loc)) return cudaErrorInvalidValue;

    uint32_t launches = 0u;
    cudaError_t err = cudaSuccess;
    if (!pre_routed) {
        err = m5_pdl_launch(stream, dim3(M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_router_norm_sigmoid_pdl,
            d_router_logits, d_lb_bias, sc.d_top_ids, sc.d_top_w, M, E_global, top_k, routed_scale, 0u);
        if (err != cudaSuccess) return err;
        ++launches;
    }

    if (M <= 16u && (M * top_k) <= 256u) {
        const uint32_t max_u = M * top_k;
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_dedup_m16_pdl,
            sc.d_top_ids, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, M, top_k, ep_start, eff_end);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((gate.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_bf16_gu_swiglu_pdl,
            gate, up, d_x_in, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_act, top_k);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_bf16_down_pdl,
            down, sc.d_act, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    } else {
        const uint32_t max_tiles = static_cast<uint32_t>(sc.cap_tiles);
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, ep_start, E_loc, max_tiles);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((gate.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_bf16_tc_gu_pdl,
            gate, up, d_x_in, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_bf16_tc_down_pdl,
            down, sc.d_act, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    }

    if (out_launches) *out_launches = launches;
    return cudaSuccess;
}

/* Unified Non-Gated 2-Matrix MXFP4 (`w1 -> clamped_relu2 -> w2`) MoE Forward:
 *   M=1..16 (Law-7 0-ULP Half-Warp Cooperative) + M>=17 (Grouped BF16 TC Prefill). */
static inline cudaError_t launch_m5_moe_mxfp4_relu2_forward(
    const M5MoeMxfp4Proj& w1,
    const M5MoeMxfp4Proj& down,
    const float* d_x_in,
    const float* d_router_logits,
    const float* d_lb_bias,
    float*       d_y_out,
    M5MoeScratch& sc,
    uint32_t M, uint32_t E_global, uint32_t top_k, float routed_scale,
    float clamp_scale, uint32_t bias_on_logits,
    uint32_t ep_start, uint32_t ep_end,
    bool pre_routed, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    const uint32_t eff_end = (ep_start == 0u && ep_end == 0u) ? w1.E : ep_end;
    const uint32_t E_loc   = (eff_end > ep_start) ? (eff_end - ep_start) : 0u;
    if (M == 0u || E_loc == 0u || !sc.ensure(M, top_k, w1.N, down.N, E_loc)) return cudaErrorInvalidValue;

    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    uint32_t launches = 0u;
    cudaError_t err = cudaSuccess;
    if (!pre_routed) {
        err = m5_pdl_launch(stream, dim3(M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_router_norm_sigmoid_pdl,
            d_router_logits, d_lb_bias, sc.d_top_ids, sc.d_top_w, M, E_global, top_k, routed_scale, bias_on_logits);
        if (err != cudaSuccess) return err;
        ++launches;
    }

    if (M == 1u && top_k <= 256u) {
        /* Ultra-low-register M==1 direct path: skips dedup launch, <=48 regs -> maximum DRAM MLP!
         * Strictly Law-7 0-ULP identical to M=2..16 quarter-warp + warp path! */
        err = m5_pdl_launch(stream, dim3((w1.N + 15u) >> 4u, top_k), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_w1_relu2_m1_pdl,
            w1, d_x_in, sc.d_top_ids, sc.d_act, top_k, ep_start, eff_end, clamp_scale, inv_clamp);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 3u) >> 2u, top_k), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_down_m1_pdl,
            down, sc.d_act, sc.d_top_ids, sc.d_down_slots, top_k, ep_start, eff_end);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, 1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, 1u, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 3u;
    } else if (M <= 16u && (M * top_k) <= 256u) {
        const uint32_t max_u = M * top_k;
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_dedup_m16_pdl,
            sc.d_top_ids, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, M, top_k, ep_start, eff_end);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((w1.N + 15u) >> 4u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_w1_relu2_pdl,
            w1, d_x_in, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_act, top_k, clamp_scale, inv_clamp);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_mxfp4_down_pdl,
            down, sc.d_act, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    } else if ((w1.K & 31u) == 0u && (w1.N & 31u) == 0u && (down.K & 31u) == 0u && E_loc <= kM5SfMaxGroupE) {
        /* Blackwell Native Persistent BK=128 OMMA.SF (`QMMA.SF.16832.F32.E4M3.E2M1.E8` / sm_100a E4M3) Prefill! */
        const uint32_t max_u64 = static_cast<uint32_t>(sc.cap_b64);
        const uint32_t ctas_3  = m5_sf_persistent_ctas(3u);
        err = m5_pdl_launch(stream, dim3(w1.K >> 5u, M), dim3(32u), 0u, enable_pdl,
            k_m5_quant_f32_to_mxfp8_pdl, d_x_in, sc.d_x_fp8, sc.d_x_sc, M, w1.K);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_group_plan_u64_pdl,
            sc.d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_b64_meta, sc.d_b_counts, M, top_k, ep_start, E_loc, max_u64);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3(ctas_3), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_w1_relu2_sf_pdl,
            w1, sc.d_x_fp8, sc.d_x_sc, sc.d_sorted_tok, sc.d_b64_meta,
            sc.d_b_counts + 0u, sc.d_b_counts + 1u, sc.d_act_fp8, sc.d_act_sc, clamp_scale, inv_clamp);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3(ctas_3), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_down_sf_pdl,
            down, sc.d_act_fp8, sc.d_act_sc, sc.d_sorted_slot,
            sc.d_b64_meta, sc.d_b_counts + 0u, sc.d_b_counts + 2u, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 5u;
    } else {
        const uint32_t max_tiles = static_cast<uint32_t>(sc.cap_tiles);
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, ep_start, E_loc, max_tiles);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((w1.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_w1_relu2_pdl,
            w1, d_x_in, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act,
            clamp_scale, inv_clamp);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_mxfp4_tc_down_pdl,
            down, sc.d_act, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    }

    if (out_launches) *out_launches = launches;
    return cudaSuccess;
}

/* Legacy Wave-21B Grouped BF16 TC 2-Matrix MXFP4 Prefill (retained for head-to-head ABBA benchmarking). */
static inline cudaError_t launch_m5_moe_mxfp4_relu2_legacy_bf16_tc(
    const M5MoeMxfp4Proj& w1,
    const M5MoeMxfp4Proj& down,
    const float* d_x_in,
    const float* d_router_logits,
    const float* d_lb_bias,
    float*       d_y_out,
    M5MoeScratch& sc,
    uint32_t M, uint32_t E_global, uint32_t top_k, float routed_scale,
    float clamp_scale, uint32_t bias_on_logits,
    uint32_t ep_start, uint32_t ep_end,
    bool pre_routed, bool enable_pdl, cudaStream_t stream)
{
    const uint32_t eff_end = (ep_start == 0u && ep_end == 0u) ? w1.E : ep_end;
    const uint32_t E_loc   = (eff_end > ep_start) ? (eff_end - ep_start) : 0u;
    if (M == 0u || E_loc == 0u || !sc.ensure(M, top_k, w1.N, down.N, E_loc)) return cudaErrorInvalidValue;
    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    cudaError_t err = cudaSuccess;
    if (!pre_routed) {
        err = m5_pdl_launch(stream, dim3(M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_router_norm_sigmoid_pdl,
            d_router_logits, d_lb_bias, sc.d_top_ids, sc.d_top_w, M, E_global, top_k, routed_scale, bias_on_logits);
        if (err != cudaSuccess) return err;
    }
    const uint32_t max_tiles = static_cast<uint32_t>(sc.cap_tiles);
    err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
        k_m5_moe_group_plan_pdl,
        sc.d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
        sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
        M, top_k, ep_start, E_loc, max_tiles);
    if (err != cudaSuccess) return err;
    err = m5_pdl_launch(stream, dim3((w1.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
        k_m5_moe_mxfp4_tc_w1_relu2_pdl,
        w1, d_x_in, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act,
        clamp_scale, inv_clamp);
    if (err != cudaSuccess) return err;
    err = m5_pdl_launch(stream, dim3((down.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
        k_m5_moe_mxfp4_tc_down_pdl,
        down, sc.d_act, sc.d_sorted_slot,
        sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
    if (err != cudaSuccess) return err;
    return m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
        k_m5_moe_weighted_reduce_pdl,
        sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
}

/* Unified Non-Gated 2-Matrix BF16 (`w1 -> clamped_relu2 -> w2`) MoE Forward. */
static inline cudaError_t launch_m5_moe_bf16_relu2_forward(
    const M5MoeBf16Proj& w1,
    const M5MoeBf16Proj& down,
    const float* d_x_in,
    const float* d_router_logits,
    const float* d_lb_bias,
    float*       d_y_out,
    M5MoeScratch& sc,
    uint32_t M, uint32_t E_global, uint32_t top_k, float routed_scale,
    float clamp_scale, uint32_t bias_on_logits,
    uint32_t ep_start, uint32_t ep_end,
    bool pre_routed, bool enable_pdl, cudaStream_t stream, uint32_t* out_launches = nullptr)
{
    const uint32_t eff_end = (ep_start == 0u && ep_end == 0u) ? w1.E : ep_end;
    const uint32_t E_loc   = (eff_end > ep_start) ? (eff_end - ep_start) : 0u;
    if (M == 0u || E_loc == 0u || !sc.ensure(M, top_k, w1.N, down.N, E_loc)) return cudaErrorInvalidValue;

    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    uint32_t launches = 0u;
    cudaError_t err = cudaSuccess;
    if (!pre_routed) {
        err = m5_pdl_launch(stream, dim3(M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_router_norm_sigmoid_pdl,
            d_router_logits, d_lb_bias, sc.d_top_ids, sc.d_top_w, M, E_global, top_k, routed_scale, bias_on_logits);
        if (err != cudaSuccess) return err;
        ++launches;
    }

    if (M <= 16u && (M * top_k) <= 256u) {
        const uint32_t max_u = M * top_k;
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_dedup_m16_pdl,
            sc.d_top_ids, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, M, top_k, ep_start, eff_end);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((w1.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_bf16_w1_relu2_pdl,
            w1, d_x_in, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_act, top_k, clamp_scale, inv_clamp);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 3u) >> 2u, max_u), dim3(128u), 0u, enable_pdl,
            k_m5_moe_bf16_down_pdl,
            down, sc.d_act, sc.d_u_exp, sc.d_u_cnt, sc.d_u_slots, sc.d_num_u, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    } else {
        const uint32_t max_tiles = static_cast<uint32_t>(sc.cap_tiles);
        err = m5_pdl_launch(stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_m5_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, ep_start, E_loc, max_tiles);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((w1.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_bf16_tc_w1_relu2_pdl,
            w1, d_x_in, sc.d_sorted_tok, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act,
            clamp_scale, inv_clamp);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + kM5TcBN - 1u) / kM5TcBN, max_tiles), dim3(256u), 0u, enable_pdl,
            k_m5_moe_bf16_tc_down_pdl,
            down, sc.d_act, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        if (err != cudaSuccess) return err;

        err = m5_pdl_launch(stream, dim3((down.N + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
            k_m5_moe_weighted_reduce_pdl,
            sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_y_out, M, top_k, down.N, ep_start, eff_end);
        if (err != cudaSuccess) return err;
        launches += 4u;
    }

    if (out_launches) *out_launches = launches;
    return cudaSuccess;
}

/* ============================================================================
 * SUITE 9 (Wave 26C): High-Roofline Mistral-5 Cold Prefill & Fused BF16 GEMV
 *   1. Blackwell BF16 TC MQA NoPE Attention (`k_m5_mqa_tc_attn_prefill_pdl`,
 *      H_q=16, H_kv=1, HD=256, supports BOTH dense causal AND sparse topk[m, K]!)
 *   2. Blackwell BF16 TC DSA Indexer Scorer (`k_m5_dsa_score_fp8_tc_pdl`,
 *      BQ=16 x BK=64 -> 1024x fewer CTAs than scalar scorer!)
 *   3. Fused Multi-Output L2::256B Streaming BF16 GEMV (`k_m5_bf16_gemv_multi_pdl`,
 *      M=1..4 exact Law-7 0-ULP, up to 6 fused outputs + optional clamped_relu2!)
 * ============================================================================ */

/* Blackwell BF16 Tensor-Core MQA NoPE Attention Prefill (`H_q=16, H_kv=1, HD=256`):
 *   - 1 CTA per token `m` (all 16 Q-heads of token `m` form M_mma = 16 -> shares ONE
 *     K/V sequence for BOTH dense causal AND sparse `topk_idx[m, top_k]` with 0 divergence!)
 *   - 4 warps (128 threads), each warp owns 64 cols of HD=256 -> only 32 FP32 O-regs/thread!
 *   - 28.2 KiB SMEM, 0 spills across sm_100a..sm_121a, FP32 online softmax, strict single-exit PDL! */
__global__ __launch_bounds__(128, 3)
void k_m5_mqa_tc_attn_prefill_pdl(
    const float*         __restrict__ q_in,      /* [M, 16, 256] */
    const uint8_t*       __restrict__ k_fp8,     /* [max_ctx, 1, 256] nullable */
    const float*         __restrict__ k_sc,      /* [max_ctx, 1, 8] nullable */
    const uint8_t*       __restrict__ v_fp8,     /* [max_ctx, 1, 256] nullable */
    const float*         __restrict__ v_sc,      /* [max_ctx, 1, 8] nullable */
    const __nv_bfloat16* __restrict__ k_bf16,    /* [max_ctx, 1, 256] nullable */
    const __nv_bfloat16* __restrict__ v_bf16,    /* [max_ctx, 1, 256] nullable */
    const int32_t*       __restrict__ topk_idx,  /* [M, top_k] nullable */
    float*               __restrict__ out,       /* [M, 16, 256] */
    uint32_t M, uint32_t pos0_host, uint32_t top_k, float attn_scale)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_kv[4][32][72]; /* 18,432 B: 4 warps x 32 keys x 64 cols (+8 pad) */
    __shared__ __align__(16) float    s_S[4][16][32];  /*  8,192 B: partial S_w[16, 32] */
    __shared__ __align__(16) uint16_t s_P[16][40];     /*  1,280 B: BF16 P[16, 32] (+8 pad) */
    __shared__ int32_t s_tok[32];
    __shared__ float   s_m[16];
    __shared__ float   s_l[16];
    __shared__ float   s_alpha[16];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u; /* 0..3 -> cols [warp*64 .. warp*64+63] */
    const uint32_t lane = tid & 31u;

    if (m < M) {
        const uint32_t pos_q  = pos0_host + m;
        const uint32_t kv_len = pos_q + 1u;
        const bool     sparse = (topk_idx != nullptr) && (top_k > 0u) && (kv_len > top_k);
        const uint32_t n_act  = sparse ? top_k : kv_len;
        const int32_t* tk_row = sparse ? (topk_idx + static_cast<size_t>(m) * top_k) : nullptr;
        const bool     use_bf = (k_bf16 != nullptr && v_bf16 != nullptr);

        if (tid < 16u) { s_m[tid] = -CUDART_INF_F; s_l[tid] = 0.0f; s_alpha[tid] = 0.0f; }

        /* 1. Load Q[m, 0..15, warp*64..+63] into s_kv[warp][0..15][0..63] -> 4 ldmatrix_x4 into regs! */
        const float* qm = q_in + static_cast<size_t>(m) * (16u * 256u);
        const uint32_t d_base = warp * 64u;
        const uint32_t c2 = lane << 1u;
        const uint32_t sc_off = (warp << 1u) + (lane >> 4u);
        #pragma unroll
        for (uint32_t h = 0u; h < 16u; ++h) {
            const float2 q2 = __ldg(reinterpret_cast<const float2*>(qm + h * 256u + d_base + c2));
            *reinterpret_cast<uint32_t*>(&s_kv[warp][h][c2]) = pack_bf16x2_u32(q2.x, q2.y);
        }
        __syncthreads();

        uint32_t rq[4][4];
        const uint32_t a_r = lane & 15u;
        const uint32_t a_h = (lane >> 4u) << 3u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            m5_ldmatrix_x4(rq[ks], &s_kv[warp][a_r][ks * 16u + a_h]);
        }
        __syncthreads();

        float o0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float o1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float o2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float o3[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        const uint32_t g  = lane >> 2u;        /* 0..7 */
        const uint32_t t2 = (lane & 3u) << 1u; /* 0,2,4,6 */
        const uint32_t b_r = lane & 7u;
        const uint32_t b_c = ((lane >> 3u) & 1u) << 3u;

        for (uint32_t j0 = 0u; j0 < n_act; j0 += 32u) {
            const uint32_t cnt = (n_act - j0 < 32u) ? (n_act - j0) : 32u;
            if (tid < 32u) {
                if (tid < cnt) {
                    const int32_t t = sparse ? tk_row[j0 + tid] : static_cast<int32_t>(j0 + tid);
                    s_tok[tid] = (t >= 0 && static_cast<uint32_t>(t) <= pos_q) ? t : -1;
                } else {
                    s_tok[tid] = -1;
                }
            }
            __syncthreads();

            /* 2. Stage K[j0..j0+31, warp*64..+63] via coalesced 16-bit FP8x2 + hardware cvt.e4m3x2 */
            for (uint32_t r = 0u; r < 32u; ++r) {
                const int32_t t = (r < cnt) ? s_tok[r] : -1;
                uint32_t kp = 0u;
                if (t >= 0) {
                    const size_t kb = static_cast<size_t>(t) * 256u + d_base + c2;
                    if (use_bf) {
                        kp = __ldg(reinterpret_cast<const uint32_t*>(k_bf16 + kb));
                    } else {
                        const float sc = __ldg(&k_sc[static_cast<size_t>(t) * 8u + sc_off]);
                        const uint32_t p16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(k_fp8 + kb)));
                        kp = m5_fp8x2_scale_bf16x2(p16, sc);
                    }
                }
                *reinterpret_cast<uint32_t*>(&s_kv[warp][r][c2]) = kp;
            }
            __syncthreads();

            /* 3. Partial S_w[16, 32] = Q_w[16, 64] @ K_w^T[64, 32] */
            float sp0[4] = {0, 0, 0, 0}, sp1[4] = {0, 0, 0, 0};
            float sp2[4] = {0, 0, 0, 0}, sp3[4] = {0, 0, 0, 0};
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rk[2];
                    m5_ldmatrix_x2(rk, &s_kv[warp][ns * 8u + b_r][ks * 16u + b_c]);
                    mma_m16n8k16_bf16(sp0[ns], sp1[ns], sp2[ns], sp3[ns],
                                      rq[ks][0], rq[ks][1], rq[ks][2], rq[ks][3], rk[0], rk[1]);
                }
            }
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t c0 = ns * 8u + t2;
                s_S[warp][g     ][c0     ] = sp0[ns];
                s_S[warp][g     ][c0 + 1u] = sp1[ns];
                s_S[warp][g + 8u][c0     ] = sp2[ns];
                s_S[warp][g + 8u][c0 + 1u] = sp3[ns];
            }
            __syncthreads();

            /* 4. Exact FP32 Online Softmax across 16 Q-heads (4 heads/warp, 32 lanes = 32 keys!) */
            const bool k_valid = (lane < cnt) && (s_tok[lane] >= 0);
            #pragma unroll
            for (uint32_t hr = 0u; hr < 4u; ++hr) {
                const uint32_t h = warp * 4u + hr;
                const float raw  = ((s_S[0][h][lane] + s_S[1][h][lane]) +
                                    (s_S[2][h][lane] + s_S[3][h][lane])) * attn_scale;
                const float sc   = k_valid ? raw : -CUDART_INF_F;
                const float mt   = warp_reduce_max(sc);
                const float m_old = s_m[h];
                const float m_new = fmaxf(m_old, mt);
                const float l_old = s_l[h];
                const float alpha = (l_old > 0.0f && m_new > -CUDART_INF_F) ? expf(m_old - m_new) : 0.0f;
                const float pv    = (k_valid && m_new > -CUDART_INF_F) ? expf(sc - m_new) : 0.0f;
                const float lt    = warp_reduce_sum(pv);
                s_P[h][lane] = f32_to_bf16_bits_rn(pv);
                if (lane == 0u) {
                    s_alpha[h] = alpha;
                    s_m[h]     = m_new;
                    s_l[h]     = fmaf(l_old, alpha, lt);
                }
            }
            __syncthreads();

            /* 5. Rescale O_w + Stage V[j0..j0+31, warp*64..+63] via coalesced 16-bit FP8x2 + hardware cvt.e4m3x2 */
            const float a_r0 = s_alpha[g];
            const float a_r1 = s_alpha[g + 8u];
            #pragma unroll
            for (uint32_t ns = 0u; ns < 8u; ++ns) {
                o0[ns] *= a_r0; o1[ns] *= a_r0;
                o2[ns] *= a_r1; o3[ns] *= a_r1;
            }
            for (uint32_t r = 0u; r < 32u; ++r) {
                const int32_t t = (r < cnt) ? s_tok[r] : -1;
                uint32_t vp = 0u;
                if (t >= 0) {
                    const size_t vb = static_cast<size_t>(t) * 256u + d_base + c2;
                    if (use_bf) {
                        vp = __ldg(reinterpret_cast<const uint32_t*>(v_bf16 + vb));
                    } else {
                        const float sc = __ldg(&v_sc[static_cast<size_t>(t) * 8u + sc_off]);
                        const uint32_t p16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(v_fp8 + vb)));
                        vp = m5_fp8x2_scale_bf16x2(p16, sc);
                    }
                }
                *reinterpret_cast<uint32_t*>(&s_kv[warp][r][c2]) = vp;
            }
            __syncthreads();

            /* 6. O_w[16, 64] += P[16, 32] @ V_w[32, 64] via ldmatrix.trans */
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t rp[4];
                m5_ldmatrix_x4(rp, &s_P[a_r][ks * 16u + a_h]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 8u; ++ns) {
                    uint32_t rv[2];
                    m5_ldmatrix_x2_trans(rv, &s_kv[warp][ks * 16u + a_r][ns * 8u]);
                    mma_m16n8k16_bf16(o0[ns], o1[ns], o2[ns], o3[ns], rp[0], rp[1], rp[2], rp[3], rv[0], rv[1]);
                }
            }
            __syncthreads();
        }

        /* 7. Epilogue normalize & store out[m, 16, 256] */
        const float inv0 = (s_l[g     ] > 0.0f) ? (1.0f / s_l[g     ]) : 0.0f;
        const float inv1 = (s_l[g + 8u] > 0.0f) ? (1.0f / s_l[g + 8u]) : 0.0f;
        float* dst_r0 = out + (static_cast<size_t>(m) * 16u + g     ) * 256u + d_base;
        float* dst_r1 = out + (static_cast<size_t>(m) * 16u + g + 8u) * 256u + d_base;
        #pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) {
            const uint32_t c0 = ns * 8u + t2;
            dst_r0[c0     ] = o0[ns] * inv0;
            dst_r0[c0 + 1u] = o1[ns] * inv0;
            dst_r1[c0     ] = o2[ns] * inv1;
            dst_r1[c0 + 1u] = o3[ns] * inv1;
        }
    }
    BE_PDL_TAIL();
}

/* Blackwell BF16 Tensor-Core DSA Indexer Scorer (`D_ix=128, H_ix <= 32`, M >= 17):
 *   Grid = dim3((score_stride + 63) / 64, (M + 15) / 16), Block = 128 (4 warps).
 *   1024x fewer CTAs than scalar k_m5_dsa_score_fp8_pdl + Tensor-Core ReLU dot product!
 *   21.9 KiB SMEM, 0 spills across all 4 arches, strict single-exit PDL! */
__global__ __launch_bounds__(128, 3)
void k_m5_dsa_score_fp8_tc_pdl(
    const float*   __restrict__ q_ix,       /* [M, H_ix, 128] */
    const float*   __restrict__ w_ix,       /* [M, H_ix] */
    const uint8_t* __restrict__ k_ix_fp8,   /* [max_ctx, 128] */
    const float*   __restrict__ k_ix_sc,    /* [max_ctx] */
    float*         __restrict__ scores_out, /* [M, score_stride] */
    uint32_t M, uint32_t H_ix, uint32_t pos0_host, uint32_t score_stride,
    float weights_scale = 1.0f)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_K[64][136]; /* 17,408 B */
    __shared__ __align__(16) uint16_t s_Q[16][136]; /*  4,352 B */
    __shared__ float s_w[16];

    const uint32_t t0   = blockIdx.x * 64u;
    const uint32_t m0   = blockIdx.y * 16u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m0 < M && t0 < score_stride && H_ix > 0u && H_ix <= kM5MaxDsaHeads) {
        const uint32_t max_pos_q = pos0_host + ((m0 + 15u < M) ? (m0 + 15u) : (M - 1u));
        if (t0 > max_pos_q) {
            for (uint32_t idx = tid; idx < 16u * 64u; idx += 128u) {
                const uint32_t lm = idx >> 6u;
                const uint32_t lt = idx & 63u;
                if (m0 + lm < M && t0 + lt < score_stride) {
                    scores_out[static_cast<size_t>(m0 + lm) * score_stride + (t0 + lt)] = -CUDART_INF_F;
                }
            }
        } else {
            const uint32_t c4 = lane << 2u;
            for (uint32_t rb = 0u; rb < 64u; rb += 4u) {
                const uint32_t r  = rb + warp;
                const uint32_t gt = t0 + r;
                uint32_t lo = 0u, hi = 0u;
                if (gt < score_stride && gt <= max_pos_q) {
                    const float sc = __ldg(&k_ix_sc[gt]);
                    const uint32_t p32 = __ldg(reinterpret_cast<const uint32_t*>(k_ix_fp8 + static_cast<size_t>(gt) * 128u + c4));
                    lo = m5_fp8x2_scale_bf16x2(p32 & 0xFFFFu, sc);
                    hi = m5_fp8x2_scale_bf16x2(p32 >> 16u,    sc);
                }
                *reinterpret_cast<uint32_t*>(&s_K[r][c4 + 0u]) = lo;
                *reinterpret_cast<uint32_t*>(&s_K[r][c4 + 2u]) = hi;
            }
            __syncthreads();

            float tot0[2] = {0.0f, 0.0f}, tot1[2] = {0.0f, 0.0f};
            float tot2[2] = {0.0f, 0.0f}, tot3[2] = {0.0f, 0.0f};
            const uint32_t a_r = lane & 15u;
            const uint32_t a_h = (lane >> 4u) << 3u;
            const uint32_t b_r = lane & 7u;
            const uint32_t b_c = ((lane >> 3u) & 1u) << 3u;
            const uint32_t g   = lane >> 2u;
            const uint32_t t2  = (lane & 3u) << 1u;

            for (uint32_t ih = 0u; ih < H_ix; ++ih) {
                for (uint32_t lm = 0u; lm < 16u; ++lm) {
                    const uint32_t gm = m0 + lm;
                    s_Q[lm][tid] = (gm < M)
                        ? f32_to_bf16_bits_rn(q_ix[(static_cast<size_t>(gm) * H_ix + ih) * 128u + tid])
                        : static_cast<uint16_t>(0u);
                }
                if (tid < 16u) {
                    const uint32_t gm = m0 + tid;
                    s_w[tid] = (gm < M) ? (w_ix[static_cast<size_t>(gm) * H_ix + ih] * weights_scale) : 0.0f;
                }
                __syncthreads();

                float d0[2] = {0.0f, 0.0f}, d1[2] = {0.0f, 0.0f};
                float d2[2] = {0.0f, 0.0f}, d3[2] = {0.0f, 0.0f};
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    uint32_t rq[4];
                    m5_ldmatrix_x4(rq, &s_Q[a_r][ks * 16u + a_h]);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < 2u; ++ns) {
                        uint32_t rk[2];
                        m5_ldmatrix_x2(rk, &s_K[warp * 16u + ns * 8u + b_r][ks * 16u + b_c]);
                        mma_m16n8k16_bf16(d0[ns], d1[ns], d2[ns], d3[ns],
                                          rq[0], rq[1], rq[2], rq[3], rk[0], rk[1]);
                    }
                }
                const float w0 = s_w[g];
                const float w1 = s_w[g + 8u];
                #pragma unroll
                for (uint32_t ns = 0u; ns < 2u; ++ns) {
                    if (d0[ns] > 0.0f) tot0[ns] = fmaf(d0[ns], w0, tot0[ns]);
                    if (d1[ns] > 0.0f) tot1[ns] = fmaf(d1[ns], w0, tot1[ns]);
                    if (d2[ns] > 0.0f) tot2[ns] = fmaf(d2[ns], w1, tot2[ns]);
                    if (d3[ns] > 0.0f) tot3[ns] = fmaf(d3[ns], w1, tot3[ns]);
                }
                __syncthreads();
            }

            const uint32_t gm0 = m0 + g;
            const uint32_t gm1 = m0 + g + 8u;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 2u; ++ns) {
                const uint32_t gt0 = t0 + warp * 16u + ns * 8u + t2;
                const uint32_t gt1 = gt0 + 1u;
                if (gm0 < M) {
                    const uint32_t pq0 = pos0_host + gm0;
                    if (gt0 < score_stride) scores_out[static_cast<size_t>(gm0) * score_stride + gt0] = (gt0 <= pq0) ? tot0[ns] : -CUDART_INF_F;
                    if (gt1 < score_stride) scores_out[static_cast<size_t>(gm0) * score_stride + gt1] = (gt1 <= pq0) ? tot1[ns] : -CUDART_INF_F;
                }
                if (gm1 < M) {
                    const uint32_t pq1 = pos0_host + gm1;
                    if (gt0 < score_stride) scores_out[static_cast<size_t>(gm1) * score_stride + gt0] = (gt0 <= pq1) ? tot2[ns] : -CUDART_INF_F;
                    if (gt1 < score_stride) scores_out[static_cast<size_t>(gm1) * score_stride + gt1] = (gt1 <= pq1) ? tot3[ns] : -CUDART_INF_F;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Wave 26C: Fused Multi-Output L2::256B Streaming BF16 GEMV (up to 6 outputs, M=1..4 exact Law-7 0-ULP!):
 *   - 4 warps/CTA x 2 rows/warp = 8 output rows/CTA, 4 CTAs/SM, 0 spills across sm_100a..sm_121a!
 *   - Non-volatile L2::256B streaming 128-bit weight loads (`m5_ld_stream_u4_l256`) + `float4` X loads!
 *   - Optional per-output bias & `clamped_relu2` epilogue (fuses 6 GDP projs -> 1 launch,
 *     fuses sh_gate/mlp_gate + clamped_relu2 -> 1 launch, fuses latent_down + router -> 1 launch!) */
struct M5Bf16MultiDesc {
    const __nv_bfloat16* w[6];
    float*               y[6];
    const float*         bias[6];
    uint32_t             n[6];
    uint32_t             n_off[7];
    uint32_t             num_outs;
    uint32_t             K;
    uint32_t             relu2_mask;
    float                clamp_scale;
    float                inv_clamp_scale;
};

template <uint32_t M_EXACT>
__global__ __launch_bounds__(128, 4)
void k_m5_bf16_gemv_multi_pdl(
    const __grid_constant__ M5Bf16MultiDesc desc,
    const float* __restrict__ x) /* [M_EXACT, K] */
{
    BE_PDL_ENTRY();
    const uint32_t warp   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t g_row0 = (blockIdx.x * 4u + warp) * 2u;
    const uint32_t tot_n  = desc.n_off[desc.num_outs];
    const uint32_t K      = desc.K;
    const uint32_t k8     = ((K & 7u) == 0u) ? (K >> 3u) : 0u;

    if (g_row0 < tot_n && K > 0u) {
        auto find_out = [&](uint32_t gr, uint32_t& oi, uint32_t& lr) {
            oi = 0u;
            #pragma unroll
            for (uint32_t i = 0u; i < 6u; ++i) {
                if (i < desc.num_outs && gr >= desc.n_off[i]) oi = i;
            }
            lr = gr - desc.n_off[oi];
        };

        uint32_t o0 = 0u, lr0 = 0u;
        find_out(g_row0, o0, lr0);
        const bool has_r1 = (g_row0 + 1u < tot_n);
        uint32_t o1 = o0, lr1 = lr0;
        if (has_r1) find_out(g_row0 + 1u, o1, lr1);

        const __nv_bfloat16* wr0 = desc.w[o0] + static_cast<size_t>(lr0) * K;
        const __nv_bfloat16* wr1 = has_r1 ? (desc.w[o1] + static_cast<size_t>(lr1) * K) : wr0;
        const bool w_aligned = (k8 > 0u) &&
                               ((reinterpret_cast<uintptr_t>(wr0) & 15ULL) == 0ULL) &&
                               (!has_r1 || ((reinterpret_cast<uintptr_t>(wr1) & 15ULL) == 0ULL));
        const uint32_t eff_k8 = w_aligned ? k8 : 0u;
        const uint4* w4_0 = reinterpret_cast<const uint4*>(wr0);
        const uint4* w4_1 = reinterpret_cast<const uint4*>(wr1);

        float a0[M_EXACT], a1[M_EXACT];
        #pragma unroll
        for (uint32_t m = 0u; m < M_EXACT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

        const bool x_aligned = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL);
        for (uint32_t c8 = lane; c8 < eff_k8; c8 += 32u) {
            const uint4 v0 = m5_ld_stream_u4_l256(w4_0, c8);
            const uint4 v1 = has_r1 ? m5_ld_stream_u4_l256(w4_1, c8) : make_uint4(0u, 0u, 0u, 0u);

            const float f00 = __uint_as_float((v0.x & 0xFFFFu) << 16u), f01 = __uint_as_float(v0.x & 0xFFFF0000u);
            const float f02 = __uint_as_float((v0.y & 0xFFFFu) << 16u), f03 = __uint_as_float(v0.y & 0xFFFF0000u);
            const float f04 = __uint_as_float((v0.z & 0xFFFFu) << 16u), f05 = __uint_as_float(v0.z & 0xFFFF0000u);
            const float f06 = __uint_as_float((v0.w & 0xFFFFu) << 16u), f07 = __uint_as_float(v0.w & 0xFFFF0000u);

            const float f10 = __uint_as_float((v1.x & 0xFFFFu) << 16u), f11 = __uint_as_float(v1.x & 0xFFFF0000u);
            const float f12 = __uint_as_float((v1.y & 0xFFFFu) << 16u), f13 = __uint_as_float(v1.y & 0xFFFF0000u);
            const float f14 = __uint_as_float((v1.z & 0xFFFFu) << 16u), f15 = __uint_as_float(v1.z & 0xFFFF0000u);
            const float f16 = __uint_as_float((v1.w & 0xFFFFu) << 16u), f17 = __uint_as_float(v1.w & 0xFFFF0000u);

            const uint32_t xb = c8 << 3u;
            #pragma unroll
            for (uint32_t m = 0u; m < M_EXACT; ++m) {
                const float* xr = x + static_cast<size_t>(m) * K;
                float4 x0, x1;
                if (x_aligned) {
                    const float4* x4 = reinterpret_cast<const float4*>(xr);
                    x0 = __ldg(&x4[(c8 << 1u) + 0u]);
                    x1 = __ldg(&x4[(c8 << 1u) + 1u]);
                } else {
                    x0 = make_float4(__ldg(&xr[xb + 0u]), __ldg(&xr[xb + 1u]), __ldg(&xr[xb + 2u]), __ldg(&xr[xb + 3u]));
                    x1 = make_float4(__ldg(&xr[xb + 4u]), __ldg(&xr[xb + 5u]), __ldg(&xr[xb + 6u]), __ldg(&xr[xb + 7u]));
                }
                a0[m] = fmaf(f00, x0.x, a0[m]); a0[m] = fmaf(f01, x0.y, a0[m]);
                a0[m] = fmaf(f02, x0.z, a0[m]); a0[m] = fmaf(f03, x0.w, a0[m]);
                a0[m] = fmaf(f04, x1.x, a0[m]); a0[m] = fmaf(f05, x1.y, a0[m]);
                a0[m] = fmaf(f06, x1.z, a0[m]); a0[m] = fmaf(f07, x1.w, a0[m]);
                if (has_r1) {
                    a1[m] = fmaf(f10, x0.x, a1[m]); a1[m] = fmaf(f11, x0.y, a1[m]);
                    a1[m] = fmaf(f12, x0.z, a1[m]); a1[m] = fmaf(f13, x0.w, a1[m]);
                    a1[m] = fmaf(f14, x1.x, a1[m]); a1[m] = fmaf(f15, x1.y, a1[m]);
                    a1[m] = fmaf(f16, x1.z, a1[m]); a1[m] = fmaf(f17, x1.w, a1[m]);
                }
            }
        }
        for (uint32_t c = (eff_k8 << 3u) + lane; c < K; c += 32u) {
            const float w0v = bf16_to_f32_exact(__ldg(&wr0[c]));
            const float w1v = has_r1 ? bf16_to_f32_exact(__ldg(&wr1[c])) : 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < M_EXACT; ++m) {
                const float xv = __ldg(&x[static_cast<size_t>(m) * K + c]);
                a0[m] = fmaf(w0v, xv, a0[m]);
                if (has_r1) a1[m] = fmaf(w1v, xv, a1[m]);
            }
        }

        const float b0 = desc.bias[o0] ? __ldg(&desc.bias[o0][lr0]) : 0.0f;
        const float b1 = (has_r1 && desc.bias[o1]) ? __ldg(&desc.bias[o1][lr1]) : 0.0f;
        const bool  r2_0 = ((desc.relu2_mask >> o0) & 1u) != 0u;
        const bool  r2_1 = ((desc.relu2_mask >> o1) & 1u) != 0u;

        #pragma unroll
        for (uint32_t m = 0u; m < M_EXACT; ++m) {
            float s0 = warp_reduce_sum(a0[m]);
            float s1 = has_r1 ? warp_reduce_sum(a1[m]) : 0.0f;
            if (lane == 0u) {
                s0 += b0;
                if (r2_0) s0 = m5_clamped_relu2(s0, desc.clamp_scale, desc.inv_clamp_scale);
                desc.y[o0][static_cast<size_t>(m) * desc.n[o0] + lr0] = s0;
                if (has_r1) {
                    s1 += b1;
                    if (r2_1) s1 = m5_clamped_relu2(s1, desc.clamp_scale, desc.inv_clamp_scale);
                    desc.y[o1][static_cast<size_t>(m) * desc.n[o1] + lr1] = s1;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

static inline cudaError_t launch_m5_bf16_gemv_multi(
    const M5Bf16MultiDesc& desc, const float* d_x, uint32_t M,
    bool enable_pdl, cudaStream_t stream)
{
    if (M == 0u || M > 4u || desc.num_outs == 0u || desc.num_outs > 6u) return cudaErrorInvalidValue;
    const uint32_t tot_n = desc.n_off[desc.num_outs];
    if (tot_n == 0u || desc.K == 0u) return cudaErrorInvalidValue;
    const dim3 grid((tot_n + 7u) >> 3u);
    if (M == 1u) return m5_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_m5_bf16_gemv_multi_pdl<1u>, desc, d_x);
    if (M == 2u) return m5_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_m5_bf16_gemv_multi_pdl<2u>, desc, d_x);
    if (M == 3u) return m5_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_m5_bf16_gemv_multi_pdl<3u>, desc, d_x);
    return m5_pdl_launch(stream, grid, dim3(128u), 0u, enable_pdl, k_m5_bf16_gemv_multi_pdl<4u>, desc, d_x);
}

} // namespace bloodengine::spark::mistral5

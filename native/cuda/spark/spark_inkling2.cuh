/*
 * spark_inkling2.cuh — Zero-Spill 4-Arch Blackwell CUDA Kernel Suite for Inkling-2-Mini
 *                      (`inkling2_loop`: 3-Pass Recurrent Looped Transformer + `AttnRes` +
 *                       `LoopCD` + Custom Relative-Bias Sink Attention + Interleaved SiTU MoE +
 *                       Native `mtp.safetensors` RNN-Hidden Drafter).
 *
 * All kernels satisfy:
 *   - 4-Arch Blackwell (`sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`):
 *     0 warnings (`-Werror=all-warnings`), 0 bytes stack frame, 0 bytes spills, 0 `__half2`
 *   - Strict single-exit Programmatic Dependent Launch (`BE_PDL_ENTRY()` / `BE_PDL_TAIL()`)
 *   - Non-volatile `LDG.128.NA` (`load_u4_l1_noalloc`) streaming weight loads
 *   - Law-7 `0-ULP` exact parity across `M = 1..16` (decode == speculative verify)
 *   - Dynamic-position (`d_start_pos`) CUDA Graph capture support (`M = 1..16`)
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

namespace bloodengine::spark::inkling2 {

using namespace bloodengine::cuda_math;

static constexpr uint32_t kInk2MaxResSrc   = 6u;
static constexpr uint32_t kInk2MaxTopK     = 16u;
static constexpr uint32_t kInk2MaxRouterE  = 512u;
static constexpr uint32_t kInk2MaxConvK    = 4u;
static constexpr uint32_t kInk2MaxHeadDim  = 128u;
static constexpr uint32_t kInk2MaxRelDim   = 32u;
static constexpr uint32_t kInk2MaxSplits   = 16u;
static constexpr uint32_t kInk2TcBM        = 64u;
static constexpr uint32_t kInk2TcBN        = 64u;
static constexpr uint32_t kInk2TcBK        = 64u;
static constexpr uint32_t kInk2TcLd        = 72u; /* 144B: 16B aligned, 0-bank-conflict ldmatrix */

template <typename KernelFn, typename... Args>
static inline cudaError_t ink2_pdl_launch(
    cudaStream_t stream, dim3 grid, dim3 block, size_t smem_bytes, bool enable_pdl,
    KernelFn kernel, Args... args)
{
    if (enable_pdl) {
        return be_launch_pdl(stream, grid, block, smem_bytes, true, kernel, args...);
    }
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    return cudaGetLastError();
}

/* Exact bitwise E4M3FN byte -> FP32 (0 stack, 0 __half2, exact subnormals & NaN->0) */
__device__ __forceinline__ float ink2_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24u;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3u) & 0xFu;
    const uint32_t man  = static_cast<uint32_t>(b) & 0x7u;
    if (exp == 0u) {
        const float mag = static_cast<float>(man) * 0.001953125f; /* man * 2^-9 */
        return __uint_as_float(__float_as_uint(mag) | sign);
    }
    if (exp == 15u && man == 7u) return 0.0f;
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (man << 20u));
}

/* Exact UE8M0 byte -> FP32 (code 0 -> 2^-127 subnormal, c -> 2^(c-127)) */
__device__ __forceinline__ float ink2_ue8m0_to_f32(uint8_t e) {
    return __uint_as_float((e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u));
}

/* Exact E2M1 nibble -> FP32 (branchless 0-SMEM register LUT: [0,1,2,3,4,6,8,12]*0.5) */
__device__ __forceinline__ float ink2_e2m1_to_f32(uint32_t q) {
    const uint32_t mag2 = (0xC8643210u >> ((q & 7u) << 2u)) & 0xFu;
    const float v = static_cast<float>(mag2) * 0.5f;
    return (q & 8u) ? -v : v;
}

/* Exact FP32 -> E4M3FN byte (hardware PTX on sm_89+, exact clamp [-448, 448], 0 __half2) */
__device__ __forceinline__ uint8_t ink2_f32_to_e4m3(float v) {
    const float c = fminf(fmaxf(v, -448.0f), 448.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out16 = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out16) : "f"(0.0f), "f"(c));
    return static_cast<uint8_t>(out16 & 0xFFu);
#else
    __nv_fp8_e4m3 q(c);
    uint8_t b = 0u;
    memcpy(&b, &q, 1);
    return b;
#endif
}

__device__ __forceinline__ uint32_t ink2_pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t out = 0u;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    return static_cast<uint32_t>(f32_to_bf16_bits_rn(a)) |
           (static_cast<uint32_t>(f32_to_bf16_bits_rn(b)) << 16u);
#endif
}

__device__ __forceinline__ float ink2_situ_f32(
    float g, float u, float gate_cap, float inv_gcap, float up_cap, float inv_ucap)
{
    const float sg = sigmoid_f32(g);
    const float gc = (gate_cap > 0.0f) ? (gate_cap * tanhf(g * inv_gcap)) : g;
    const float uc = (up_cap   > 0.0f) ? (up_cap   * tanhf(u * inv_ucap)) : u;
    return gc * sg * uc;
}

__device__ __forceinline__ float ink2_block_sum_256(float v) {
    __shared__ float s_ws[8];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const float ws = warp_reduce_sum(v);
    if (lane == 0u) s_ws[warp] = ws;
    __syncthreads();
    const float tot = ((s_ws[0] + s_ws[1]) + (s_ws[2] + s_ws[3])) +
                      ((s_ws[4] + s_ws[5]) + (s_ws[6] + s_ws[7]));
    __syncthreads();
    return tot;
}

__device__ __forceinline__ void ink2_ldmatrix_x4(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void ink2_ldmatrix_x2(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

__device__ __forceinline__ void ink2_ldmatrix_x2_trans(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

/* ============================================================================
 * SUITE 1: Embedding + Norm, Residual Utilities, AttnRes Mixing,
 *          Loop Controllers & LoopCD
 * ============================================================================ */

/* Fused Embedding Lookup (BF16/F16/F32) + embed_norm RMSNorm (no sqrt(D) scale).
 * Grid = M, Block = 256. Law-7 0-ULP for all M. */
__global__ __launch_bounds__(256, 4)
void k_ink2_embed_rmsnorm_pdl(
    const void*    __restrict__ embed_w,   /* [V, D] */
    const float*   __restrict__ norm_w,    /* [D] nullable */
    const int32_t* __restrict__ ids,       /* [M] */
    float*         __restrict__ out,       /* [M, D] */
    uint32_t M, uint32_t D, uint32_t dtype, /* 0=F32, 1=BF16, 2=F16 */
    float eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m < M && D > 0u) {
        const size_t tok = static_cast<size_t>(ids[m]);
        const size_t row_off = tok * D;
        float* dst = out + static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            float v = 0.0f;
            if (dtype == 0u)      v = reinterpret_cast<const float*>(embed_w)[row_off + d];
            else if (dtype == 1u) v = bf16_to_f32_exact(reinterpret_cast<const __nv_bfloat16*>(embed_w)[row_off + d]);
            else                  v = __half2float(reinterpret_cast<const __half*>(embed_w)[row_off + d]);
            dst[d] = v;
            sq = fmaf(v, v, sq);
        }
        const float tot = ink2_block_sum_256(sq);
        const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float nw = norm_w ? __ldg(&norm_w[d]) : 1.0f;
            dst[d] = dst[d] * inv * nw;
        }
    }
    BE_PDL_TAIL();
}

/* General RMSNorm across M rows of width D (supports odd D). Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_rmsnorm_rows_pdl(
    const float* __restrict__ x,
    const float* __restrict__ gamma, /* nullable -> 1.0 */
    float*       __restrict__ y,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m < M && D > 0u) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float*       yr = y + static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float v = xr[d];
            sq = fmaf(v, v, sq);
        }
        const float tot = ink2_block_sum_256(sq);
        const float inv = rsqrtf(tot / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float nw = gamma ? __ldg(&gamma[d]) : 1.0f;
            yr[d] = xr[d] * inv * nw;
        }
    }
    BE_PDL_TAIL();
}

/* Elementwise FP32 add: out[i] = a[i] + b[i]. Grid = ceil(n/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_add_f32_pdl(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float*       __restrict__ out,
    size_t n)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
    BE_PDL_TAIL();
}

/* Capture one target tap [M, D] into [M, n_taps, D] at tap_slot. Grid = (ceil(D/256), M), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_capture_tap_pdl(
    const float* __restrict__ src,
    float*       __restrict__ tap_buf,
    uint32_t M, uint32_t D, uint32_t n_taps, uint32_t tap_slot)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (m < M && d < D && tap_slot < n_taps) {
        tap_buf[(static_cast<size_t>(m) * n_taps + tap_slot) * D + d] =
            src[static_cast<size_t>(m) * D + d];
    }
    BE_PDL_TAIL();
}

/* Fused 1-Kernel AttnRes Depth-Attention Residual Pooling (+ optional fused RMSNorm):
 *   For up to num_src in [1..6] sources x_n[m, D] and Q in {1, 3} queries q[q_idx, D]:
 *     x_hat_n = rms(x_n)  (eps = 1e-6)
 *     p_{q,n} = softmax_n( (q_vec . x_hat_n) / sqrt(D) )
 *     mix_q   = sum_n p_{q,n} * x_hat_n     (attn_res_normalize_values = true)
 *     out_q   = gamma_q ? rmsw(mix_q, gamma_q, norm_eps) : mix_q
 *   Computes all Q mixes (1 for local/MLP/output, 3 for global Q/K/V) in ONE kernel pass,
 *   sharing the source RMS computation across all Q queries!
 *   Grid = M, Block = 256. Strictly Law-7 0-ULP across ALL M! */
__global__ __launch_bounds__(256, 4)
void k_ink2_attn_res_mix_pdl(
    const float* __restrict__ s0,
    const float* __restrict__ s1,
    const float* __restrict__ s2,
    const float* __restrict__ s3,
    const float* __restrict__ s4,
    const float* __restrict__ s5,
    uint32_t num_src,
    const float* __restrict__ queries, /* [Q, D] F32 */
    uint32_t Q,                        /* 1 or 3 */
    const float* __restrict__ g0,      /* nullable [D] */
    const float* __restrict__ g1,      /* nullable [D] */
    const float* __restrict__ g2,      /* nullable [D] */
    float*       __restrict__ o0,      /* [M, D] */
    float*       __restrict__ o1,      /* nullable [M, D] */
    float*       __restrict__ o2,      /* nullable [M, D] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    __shared__ const float* s_ptrs[kInk2MaxResSrc];
    __shared__ const float* s_gam[3];
    __shared__ float*       s_out[3];
    __shared__ float        s_inv[kInk2MaxResSrc];
    __shared__ float        s_logit[kInk2MaxResSrc];
    __shared__ float        s_coef[kInk2MaxResSrc];

    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (m < M && D > 0u && num_src > 0u && num_src <= kInk2MaxResSrc && Q > 0u && Q <= 3u) {
        const size_t row_off = static_cast<size_t>(m) * D;
        if (tid == 0u) {
            s_ptrs[0] = s0 ? (s0 + row_off) : nullptr;
            s_ptrs[1] = s1 ? (s1 + row_off) : nullptr;
            s_ptrs[2] = s2 ? (s2 + row_off) : nullptr;
            s_ptrs[3] = s3 ? (s3 + row_off) : nullptr;
            s_ptrs[4] = s4 ? (s4 + row_off) : nullptr;
            s_ptrs[5] = s5 ? (s5 + row_off) : nullptr;
            s_gam[0]  = g0; s_gam[1] = g1; s_gam[2] = g2;
            s_out[0]  = o0 ? (o0 + row_off) : nullptr;
            s_out[1]  = o1 ? (o1 + row_off) : nullptr;
            s_out[2]  = o2 ? (o2 + row_off) : nullptr;
        }
        __syncthreads();

        const float inv_D = 1.0f / static_cast<float>(D);
        const float inv_sqrt_D = rsqrtf(static_cast<float>(D));

        /* 1. Compute inv_rms(x_n) ONCE for every source n = 0 .. num_src-1 */
        for (uint32_t s = 0u; s < num_src; ++s) {
            const float* xp = s_ptrs[s];
            float sq = 0.0f;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float v = xp[d];
                sq = fmaf(v, v, sq);
            }
            const float tot = ink2_block_sum_256(sq);
            if (tid == 0u) s_inv[s] = rsqrtf(tot * inv_D + eps);
            __syncthreads();
        }

        /* 2. For each query q in [0..Q-1], compute softmax weights + normalized value mix + optional norm */
        for (uint32_t q = 0u; q < Q; ++q) {
            const float* qp = queries + static_cast<size_t>(q) * D;
            for (uint32_t s = 0u; s < num_src; ++s) {
                const float* xp = s_ptrs[s];
                float dot = 0.0f;
                for (uint32_t d = tid; d < D; d += 256u) {
                    dot = fmaf(__ldg(&qp[d]), xp[d], dot);
                }
                const float tot = ink2_block_sum_256(dot);
                if (tid == 0u) s_logit[s] = tot * s_inv[s] * inv_sqrt_D;
                __syncthreads();
            }

            if (tid == 0u) {
                float mx = s_logit[0];
                for (uint32_t s = 1u; s < num_src; ++s) mx = fmaxf(mx, s_logit[s]);
                float sum_e = 0.0f;
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float e = expf(s_logit[s] - mx);
                    s_coef[s] = e;
                    sum_e += e;
                }
                const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(num_src));
                for (uint32_t s = 0u; s < num_src; ++s) {
                    s_coef[s] = (s_coef[s] * inv_sum) * s_inv[s];
                }
            }
            __syncthreads();

            float* dst = s_out[q];
            const float* gam = s_gam[q];

            float sq_mix = 0.0f;
            for (uint32_t d = tid; d < D; d += 256u) {
                float acc = 0.0f;
                for (uint32_t s = 0u; s < num_src; ++s) {
                    const float* xp = s_ptrs[s];
                    acc = fmaf(s_coef[s], xp[d], acc);
                }
                dst[d] = acc;
                if (gam != nullptr) sq_mix = fmaf(acc, acc, sq_mix);
            }
            if (gam != nullptr) {
                const float tot_m = ink2_block_sum_256(sq_mix);
                const float inv_m = rsqrtf(tot_m * inv_D + eps);
                for (uint32_t d = tid; d < D; d += 256u) {
                    dst[d] = dst[d] * inv_m * __ldg(&gam[d]);
                }
            }
            __syncthreads();
        }
    }
    BE_PDL_TAIL();
}

/* Loop Controller Step 1: Build cat[m, 0..2D-1] = concat(rms(dest[m]), rms(msg[m])).
 * Grid = M, Block = 256. Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_ink2_ctrl_concat_rms_pdl(
    const float* __restrict__ dest, /* [M, D] */
    const float* __restrict__ msg,  /* [M, D] */
    float*       __restrict__ cat,  /* [M, 2*D] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m < M && D > 0u) {
        const float* dr = dest + static_cast<size_t>(m) * D;
        const float* mr = msg  + static_cast<size_t>(m) * D;
        float*       cr = cat  + static_cast<size_t>(m) * (2ULL * D);
        const float inv_D = 1.0f / static_cast<float>(D);

        float sq_d = 0.0f, sq_m = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float vd = dr[d];
            const float vm = mr[d];
            sq_d = fmaf(vd, vd, sq_d);
            sq_m = fmaf(vm, vm, sq_m);
        }
        const float inv_d = rsqrtf(ink2_block_sum_256(sq_d) * inv_D + eps);
        const float inv_m = rsqrtf(ink2_block_sum_256(sq_m) * inv_D + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            cr[d]     = dr[d] * inv_d;
            cr[D + d] = mr[d] * inv_m;
        }
    }
    BE_PDL_TAIL();
}

/* Loop Controller Step 3: Fused gain_w*h, forget_w*h & blend = (1 - tanh(f))*dest + tanh(g)*msg.
 * Streams gain_w & forget_w [D, R] BF16 across all SMs via LDG.128.NA while reusing weights for up to 8 tokens!
 * Grid = dim3((D + 3) / 4, (M + 7) / 8), Block = 128 (4 warps = 4 output rows d per CTA).
 * Law-7 0-ULP for ALL M! Supports arbitrary R (64 in Inkling-2-Mini, odd R in unit tests). */
__global__ __launch_bounds__(128, 4)
void k_ink2_ctrl_gf_blend_pdl(
    const __nv_bfloat16* __restrict__ gain_w,   /* [D, R] BF16 */
    const __nv_bfloat16* __restrict__ forget_w, /* [D, R] BF16 */
    const float*         __restrict__ h,        /* [M, R] F32 */
    const float*         __restrict__ dest,     /* [M, D] F32 */
    const float*         __restrict__ msg,      /* [M, D] F32 */
    float*               __restrict__ out,      /* [M, D] F32 */
    uint32_t M, uint32_t D, uint32_t R)
{
    BE_PDL_ENTRY();
    __shared__ float s_h[8][256]; /* supports R <= 256 */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = blockIdx.x * 4u + warp;
    const uint32_t m0   = blockIdx.y * 8u;

    if (m0 < M && R > 0u && R <= 256u) {
        const uint32_t mc = min(8u, M - m0);
        for (uint32_t idx = tid; idx < mc * R; idx += 128u) {
            const uint32_t mm = idx / R;
            const uint32_t rr = idx - mm * R;
            s_h[mm][rr] = h[static_cast<size_t>(m0 + mm) * R + rr];
        }
        __syncthreads();

        if (d < D) {
            const __nv_bfloat16* gw = gain_w   + static_cast<size_t>(d) * R;
            const __nv_bfloat16* fw = forget_w + static_cast<size_t>(d) * R;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

            const uint32_t r8 = R >> 3u;
            const bool aligned = ((R & 7u) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(gw) & 15ULL) == 0ULL) &&
                                 ((reinterpret_cast<uintptr_t>(fw) & 15ULL) == 0ULL);
            if (aligned) {
                const uint4* gw4 = reinterpret_cast<const uint4*>(gw);
                const uint4* fw4 = reinterpret_cast<const uint4*>(fw);
                for (uint32_t c8 = lane; c8 < r8; c8 += 32u) {
                    const uint4 gv = load_u4_l1_noalloc(gw4, c8);
                    const uint4 fv = load_u4_l1_noalloc(fw4, c8);
                    const uint32_t b = c8 << 3u;
                    const float gw_0 = __uint_as_float((gv.x & 0xFFFFu) << 16u), gw_1 = __uint_as_float(gv.x & 0xFFFF0000u);
                    const float gw_2 = __uint_as_float((gv.y & 0xFFFFu) << 16u), gw_3 = __uint_as_float(gv.y & 0xFFFF0000u);
                    const float gw_4 = __uint_as_float((gv.z & 0xFFFFu) << 16u), gw_5 = __uint_as_float(gv.z & 0xFFFF0000u);
                    const float gw_6 = __uint_as_float((gv.w & 0xFFFFu) << 16u), gw_7 = __uint_as_float(gv.w & 0xFFFF0000u);
                    const float fw_0 = __uint_as_float((fv.x & 0xFFFFu) << 16u), fw_1 = __uint_as_float(fv.x & 0xFFFF0000u);
                    const float fw_2 = __uint_as_float((fv.y & 0xFFFFu) << 16u), fw_3 = __uint_as_float(fv.y & 0xFFFF0000u);
                    const float fw_4 = __uint_as_float((fv.z & 0xFFFFu) << 16u), fw_5 = __uint_as_float(fv.z & 0xFFFF0000u);
                    const float fw_6 = __uint_as_float((fv.w & 0xFFFFu) << 16u), fw_7 = __uint_as_float(fv.w & 0xFFFF0000u);
                    auto acc8 = [&](const float* sh, float& ga, float& fa) {
                        const float h0 = sh[b + 0u], h1 = sh[b + 1u], h2 = sh[b + 2u], h3 = sh[b + 3u];
                        const float h4 = sh[b + 4u], h5 = sh[b + 5u], h6 = sh[b + 6u], h7 = sh[b + 7u];
                        ga = fmaf(gw_0, h0, ga); ga = fmaf(gw_1, h1, ga); ga = fmaf(gw_2, h2, ga); ga = fmaf(gw_3, h3, ga);
                        ga = fmaf(gw_4, h4, ga); ga = fmaf(gw_5, h5, ga); ga = fmaf(gw_6, h6, ga); ga = fmaf(gw_7, h7, ga);
                        fa = fmaf(fw_0, h0, fa); fa = fmaf(fw_1, h1, fa); fa = fmaf(fw_2, h2, fa); fa = fmaf(fw_3, h3, fa);
                        fa = fmaf(fw_4, h4, fa); fa = fmaf(fw_5, h5, fa); fa = fmaf(fw_6, h6, fa); fa = fmaf(fw_7, h7, fa);
                    };
                    if (mc > 0u) acc8(s_h[0], g0, f0);
                    if (mc > 1u) acc8(s_h[1], g1, f1);
                    if (mc > 2u) acc8(s_h[2], g2, f2);
                    if (mc > 3u) acc8(s_h[3], g3, f3);
                    if (mc > 4u) acc8(s_h[4], g4, f4);
                    if (mc > 5u) acc8(s_h[5], g5, f5);
                    if (mc > 6u) acc8(s_h[6], g6, f6);
                    if (mc > 7u) acc8(s_h[7], g7, f7);
                }
            } else {
                for (uint32_t r = lane; r < R; r += 32u) {
                    const float gv = bf16_to_f32_exact(gw[r]);
                    const float fv = bf16_to_f32_exact(fw[r]);
                    if (mc > 0u) { const float hv = s_h[0][r]; g0 = fmaf(gv, hv, g0); f0 = fmaf(fv, hv, f0); }
                    if (mc > 1u) { const float hv = s_h[1][r]; g1 = fmaf(gv, hv, g1); f1 = fmaf(fv, hv, f1); }
                    if (mc > 2u) { const float hv = s_h[2][r]; g2 = fmaf(gv, hv, g2); f2 = fmaf(fv, hv, f2); }
                    if (mc > 3u) { const float hv = s_h[3][r]; g3 = fmaf(gv, hv, g3); f3 = fmaf(fv, hv, f3); }
                    if (mc > 4u) { const float hv = s_h[4][r]; g4 = fmaf(gv, hv, g4); f4 = fmaf(fv, hv, f4); }
                    if (mc > 5u) { const float hv = s_h[5][r]; g5 = fmaf(gv, hv, g5); f5 = fmaf(fv, hv, f5); }
                    if (mc > 6u) { const float hv = s_h[6][r]; g6 = fmaf(gv, hv, g6); f6 = fmaf(fv, hv, f6); }
                    if (mc > 7u) { const float hv = s_h[7][r]; g7 = fmaf(gv, hv, g7); f7 = fmaf(fv, hv, f7); }
                }
            }

            auto emit = [&](uint32_t mm, float ga, float fa) {
                const float gs = warp_reduce_sum(ga);
                const float fs = warp_reduce_sum(fa);
                if (lane == 0u) {
                    const size_t idx = static_cast<size_t>(m0 + mm) * D + d;
                    const float gv = tanhf(gs);
                    const float fv = tanhf(fs);
                    out[idx] = fmaf(1.0f - fv, dest[idx], gv * msg[idx]);
                }
            };
            if (mc > 0u) emit(0u, g0, f0);
            if (mc > 1u) emit(1u, g1, f1);
            if (mc > 2u) emit(2u, g2, f2);
            if (mc > 3u) emit(3u, g3, f3);
            if (mc > 4u) emit(4u, g4, f4);
            if (mc > 5u) emit(5u, g5, f5);
            if (mc > 6u) emit(6u, g6, f6);
            if (mc > 7u) emit(7u, g7, f7);
        }
    }
    BE_PDL_TAIL();
}

/* Prefill Controller Fused Blend + RMSNorm (pairs with cuBLASLt BF16 TC gain_h / forget_h for M >= 17!).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_ctrl_blend_norm_pdl(
    const float* __restrict__ g_raw,  /* [M, D] = gain_w * h */
    const float* __restrict__ f_raw,  /* [M, D] = forget_w * h */
    const float* __restrict__ dest,   /* [M, D] */
    const float* __restrict__ msg,    /* [M, D] */
    const float* __restrict__ gamma,  /* [D] nullable */
    float*       __restrict__ out,    /* [M, D] */
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m < M && D > 0u) {
        const size_t base = static_cast<size_t>(m) * D;
        float* dst = out + base;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float gv = tanhf(g_raw[base + d]);
            const float fv = tanhf(f_raw[base + d]);
            const float bv = fmaf(1.0f - fv, dest[base + d], gv * msg[base + d]);
            dst[d] = bv;
            sq = fmaf(bv, bv, sq);
        }
        const float inv = rsqrtf(ink2_block_sum_256(sq) / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            const float nw = gamma ? __ldg(&gamma[d]) : 1.0f;
            dst[d] = dst[d] * inv * nw;
        }
    }
    BE_PDL_TAIL();
}

/* LoopCD-Hidden: h[i] = h[i] + omega * (h[i] - h_ref[i]) in FP32. Grid = ceil(n/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_loopcd_blend_pdl(
    float*       __restrict__ h,
    const float* __restrict__ h_ref,
    size_t n, float omega)
{
    BE_PDL_ENTRY();
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < n) {
        const float hf = h[i];
        const float hr = h_ref[i];
        h[i] = fmaf(omega, hf - hr, hf);
    }
    BE_PDL_TAIL();
}

/* LoopCD-Logits & LoopCD-LogitsAdaptive (with -inf / non-finite padded vocab guard!).
 *   adaptive == 0: z_out[j] = z_f[j] + omega * (z_f[j] - z_r[j])
 *   adaptive == 1: omega_eff = omega * (1 - clamp(p1 - p2, 0, 1)) where p1 >= p2 are top-2 softmax probs of z_f
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_loopcd_logits_pdl(
    float*       __restrict__ z_final, /* [M, V] in-place */
    const float* __restrict__ z_ref,   /* [M, V] */
    uint32_t M, uint32_t V, float omega, uint32_t adaptive)
{
    BE_PDL_ENTRY();
    __shared__ float s_wmax1[8];
    __shared__ float s_wmax2[8];
    __shared__ uint32_t s_widx1[8];
    __shared__ float s_omega_eff;

    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && V > 0u) {
        float*       zf = z_final + static_cast<size_t>(m) * V;
        const float* zr = z_ref   + static_cast<size_t>(m) * V;

        float eff = omega;
        if (adaptive != 0u) {
            float t1 = -CUDART_INF_F, t2 = -CUDART_INF_F;
            uint32_t i1 = 0xFFFFFFFFu;
            for (uint32_t j = tid; j < V; j += 256u) {
                const float v = zf[j];
                if (isfinite(v)) {
                    if (v > t1) { t2 = t1; t1 = v; i1 = j; }
                    else if (v > t2) { t2 = v; }
                }
            }
            /* Warp-level top-2 merge */
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float o1 = __shfl_xor_sync(0xFFFFFFFFu, t1, off);
                const float o2 = __shfl_xor_sync(0xFFFFFFFFu, t2, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
                if (oi != i1) {
                    if (o1 > t1) {
                        const float cand2 = fmaxf(t1, o2);
                        t1 = o1; i1 = oi; t2 = cand2;
                    } else {
                        t2 = fmaxf(t2, o1);
                    }
                } else {
                    t2 = fmaxf(t2, o2);
                }
            }
            if (lane == 0u) { s_wmax1[warp] = t1; s_wmax2[warp] = t2; s_widx1[warp] = i1; }
            __syncthreads();
            if (tid == 0u) {
                float b1 = s_wmax1[0], b2 = s_wmax2[0];
                uint32_t bi = s_widx1[0];
                for (uint32_t w = 1u; w < 8u; ++w) {
                    const float c1 = s_wmax1[w], c2 = s_wmax2[w];
                    const uint32_t ci = s_widx1[w];
                    if (ci != bi) {
                        if (c1 > b1) { b2 = fmaxf(b1, c2); b1 = c1; bi = ci; }
                        else { b2 = fmaxf(b2, c1); }
                    } else {
                        b2 = fmaxf(b2, c2);
                    }
                }
                s_wmax1[0] = b1;
                s_wmax2[0] = b2;
            }
            __syncthreads();
            const float top1 = s_wmax1[0];
            const float top2 = s_wmax2[0];
            float dsum = 0.0f;
            if (isfinite(top1)) {
                for (uint32_t j = tid; j < V; j += 256u) {
                    const float v = zf[j];
                    if (isfinite(v)) dsum += expf(v - top1);
                }
            }
            const float denom = fmaxf(ink2_block_sum_256(dsum), 1e-30f);
            if (tid == 0u) {
                const float p1 = isfinite(top1) ? (1.0f / denom) : 0.0f;
                const float p2 = (isfinite(top1) && isfinite(top2)) ? (expf(top2 - top1) / denom) : 0.0f;
                const float margin = fminf(fmaxf(p1 - p2, 0.0f), 1.0f);
                s_omega_eff = omega * (1.0f - margin);
            }
            __syncthreads();
            eff = s_omega_eff;
        }

        for (uint32_t j = tid; j < V; j += 256u) {
            const float vf = zf[j];
            const float vr = zr[j];
            if (isfinite(vf) && isfinite(vr)) {
                zf[j] = fmaf(eff, vf - vr, vf);
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 2: Causal Short Convolutions (W = 4, Static & Dynamic) +
 *          Optional Fused Residual Add + Zero-Replay State History Journal
 * ============================================================================ */

/* Decode / Verify M <= 16 single-launch causal short conv (K = 4):
 *   Static  (dyn == nullptr): taps[c*4 + 0..3] oldest-first (taps[c*4+3] = current), div sqrt(5)
 *   Dynamic (dyn != nullptr): taps[c*4 + 0..3] newest-first (lag 0..3),
 *                             dyn[(t*H_kv + c/head_dim)*4 + lag], div sqrt(9) = 3.0f
 *   Optional add_res[t, c] added OUTSIDE the division!
 *   Optional state_hist[t * 3 * C + s * C + c] saves post-step-t conv state for zero-replay rollback!
 * Grid = ceil(C / 256), Block = 256. Strictly Law-7 0-ULP across ALL M! */
__global__ __launch_bounds__(256, 4)
void k_ink2_sconv_m16_pdl(
    const float* __restrict__ x,          /* [M, C] */
    const float* __restrict__ taps,       /* [C, 4] */
    const float* __restrict__ dyn,        /* nullable: [M, H_kv, 4] */
    const float* __restrict__ add_res,    /* nullable: [M, C] */
    float*       __restrict__ state,      /* [3, C] oldest-first: s[0]=t-3, s[1]=t-2, s[2]=t-1 */
    float*       __restrict__ state_hist, /* nullable: base ptr at visit's conv_off in [M_hist, hist_stride] */
    float*       __restrict__ y,          /* [M, C] */
    uint32_t M, uint32_t C, uint32_t head_dim, uint32_t H_kv, size_t hist_stride = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < C && M > 0u) {
        const size_t h_st = (hist_stride != 0u) ? hist_stride : (3ULL * C);
        float s0 = state[0ULL * C + c]; /* t - 3 */
        float s1 = state[1ULL * C + c]; /* t - 2 */
        float s2 = state[2ULL * C + c]; /* t - 1 */

        const float w0 = __ldg(&taps[static_cast<size_t>(c) * 4ULL + 0u]);
        const float w1 = __ldg(&taps[static_cast<size_t>(c) * 4ULL + 1u]);
        const float w2 = __ldg(&taps[static_cast<size_t>(c) * 4ULL + 2u]);
        const float w3 = __ldg(&taps[static_cast<size_t>(c) * 4ULL + 3u]);

        if (dyn == nullptr) {
            constexpr float kInvSqrt5 = 0.44721359549995793f;
            for (uint32_t t = 0u; t < M; ++t) {
                const size_t idx = static_cast<size_t>(t) * C + c;
                const float x0 = x[idx];
                float acc = w0 * s0;
                acc = fmaf(w1, s1, acc);
                acc = fmaf(w2, s2, acc);
                acc = fmaf(w3, x0, acc);
                float out_v = (acc + x0) * kInvSqrt5;
                if (add_res != nullptr) out_v += add_res[idx];
                y[idx] = out_v;
                s0 = s1;
                s1 = s2;
                s2 = x0;
                if (state_hist != nullptr) {
                    const size_t hbase = static_cast<size_t>(t) * h_st;
                    state_hist[hbase + 0ULL * C + c] = s0;
                    state_hist[hbase + 1ULL * C + c] = s1;
                    state_hist[hbase + 2ULL * C + c] = s2;
                }
            }
        } else {
            constexpr float kInv3 = 0.3333333333333333f;
            const uint32_t h = (head_dim > 0u) ? (c / head_dim) : 0u;
            for (uint32_t t = 0u; t < M; ++t) {
                const size_t idx = static_cast<size_t>(t) * C + c;
                const float x0 = x[idx];
                const size_t doff = (static_cast<size_t>(t) * H_kv + h) * 4ULL;
                const float d0 = dyn[doff + 0u]; /* lag 0 (current) */
                const float d1 = dyn[doff + 1u]; /* lag 1 (t - 1)   */
                const float d2 = dyn[doff + 2u]; /* lag 2 (t - 2)   */
                const float d3 = dyn[doff + 3u]; /* lag 3 (t - 3)   */
                /* w0..w3 are lag 0..3 (newest first) */
                float acc = (w3 + d3) * s0;
                acc = fmaf(w2 + d2, s1, acc);
                acc = fmaf(w1 + d1, s2, acc);
                acc = fmaf(w0 + d0, x0, acc);
                float out_v = (acc + x0) * kInv3;
                if (add_res != nullptr) out_v += add_res[idx];
                y[idx] = out_v;
                s0 = s1;
                s1 = s2;
                s2 = x0;
                if (state_hist != nullptr) {
                    const size_t hbase = static_cast<size_t>(t) * h_st;
                    state_hist[hbase + 0ULL * C + c] = s0;
                    state_hist[hbase + 1ULL * C + c] = s1;
                    state_hist[hbase + 2ULL * C + c] = s2;
                }
            }
        }
        state[0ULL * C + c] = s0;
        state[1ULL * C + c] = s1;
        state[2ULL * C + c] = s2;
    }
    BE_PDL_TAIL();
}

/* Prefill M >= 17 parallel-across-T causal short conv (0-ULP bit-identical FMA order to k_ink2_sconv_m16_pdl!).
 * Does NOT mutate `state`; follow with `k_ink2_sconv_state_tail_pdl`.
 * Grid = dim3(ceil(C / 256), ceil(M / 16)), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_sconv_prefill_pdl(
    const float* __restrict__ x,       /* [M, C] */
    const float* __restrict__ taps,    /* [C, 4] */
    const float* __restrict__ dyn,     /* nullable: [M, H_kv, 4] */
    const float* __restrict__ add_res, /* nullable: [M, C] */
    const float* __restrict__ state,   /* [3, C] read-only */
    float*       __restrict__ y,       /* [M, C] */
    uint32_t M, uint32_t C, uint32_t head_dim, uint32_t H_kv)
{
    BE_PDL_ENTRY();
    const uint32_t c  = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t0 = blockIdx.y * 16u;
    if (c < C && t0 < M) {
        const uint32_t t1 = min(M, t0 + 16u);
        const float w0 = __ldg(&taps[static_cast<size_t>(c) * 4ULL + 0u]);
        const float w1 = __ldg(&taps[static_cast<size_t>(c) * 4ULL + 1u]);
        const float w2 = __ldg(&taps[static_cast<size_t>(c) * 4ULL + 2u]);
        const float w3 = __ldg(&taps[static_cast<size_t>(c) * 4ULL + 3u]);

        auto fetch = [&](int32_t pos) -> float {
            if (pos < 0) return state[static_cast<size_t>(pos + 3) * C + c];
            return x[static_cast<size_t>(pos) * C + c];
        };

        float s0 = fetch(static_cast<int32_t>(t0) - 3);
        float s1 = fetch(static_cast<int32_t>(t0) - 2);
        float s2 = fetch(static_cast<int32_t>(t0) - 1);

        if (dyn == nullptr) {
            constexpr float kInvSqrt5 = 0.44721359549995793f;
            for (uint32_t t = t0; t < t1; ++t) {
                const size_t idx = static_cast<size_t>(t) * C + c;
                const float x0 = x[idx];
                float acc = w0 * s0;
                acc = fmaf(w1, s1, acc);
                acc = fmaf(w2, s2, acc);
                acc = fmaf(w3, x0, acc);
                float out_v = (acc + x0) * kInvSqrt5;
                if (add_res != nullptr) out_v += add_res[idx];
                y[idx] = out_v;
                s0 = s1; s1 = s2; s2 = x0;
            }
        } else {
            constexpr float kInv3 = 0.3333333333333333f;
            const uint32_t h = (head_dim > 0u) ? (c / head_dim) : 0u;
            for (uint32_t t = t0; t < t1; ++t) {
                const size_t idx = static_cast<size_t>(t) * C + c;
                const float x0 = x[idx];
                const size_t doff = (static_cast<size_t>(t) * H_kv + h) * 4ULL;
                const float d0 = dyn[doff + 0u];
                const float d1 = dyn[doff + 1u];
                const float d2 = dyn[doff + 2u];
                const float d3 = dyn[doff + 3u];
                float acc = (w3 + d3) * s0;
                acc = fmaf(w2 + d2, s1, acc);
                acc = fmaf(w1 + d1, s2, acc);
                acc = fmaf(w0 + d0, x0, acc);
                float out_v = (acc + x0) * kInv3;
                if (add_res != nullptr) out_v += add_res[idx];
                y[idx] = out_v;
                s0 = s1; s1 = s2; s2 = x0;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Update [3, C] conv state from last 3 raw inputs of [state, x[0..M-1]]. Grid = ceil(C/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_sconv_state_tail_pdl(
    const float* __restrict__ x,     /* [M, C] */
    float*       __restrict__ state, /* [3, C] */
    uint32_t M, uint32_t C)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < C && M > 0u) {
        const float old0 = state[0ULL * C + c];
        const float old1 = state[1ULL * C + c];
        const float old2 = state[2ULL * C + c];
        auto at = [&](uint32_t pos) -> float {
            if (pos == 0u) return old0;
            if (pos == 1u) return old1;
            if (pos == 2u) return old2;
            return x[static_cast<size_t>(pos - 3u) * C + c];
        };
        state[0ULL * C + c] = at(M + 0u);
        state[1ULL * C + c] = at(M + 1u);
        state[2ULL * C + c] = at(M + 2u);
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 3: Inkling-2 Custom Attention (NoPE + L2 Clip + Global tau + Value RMS +
 *          Relative Bias [d_rel, extent] + Sink Logit + Output Gate + SWA/Global)
 * ============================================================================ */

/* Fused Q/R L2-clip (+ global log-scale tau) + K L2-clip + V per-head RMSNorm + KV Cache Write.
 *   qgrs layout: [M, qgrs_stride] where Q is at col 0, G at col H_q*HD, R at col 2*H_q*HD, S at col 2*H_q*HD + H_q*d_rel.
 *   Grid = dim3(H_q + H_kv, M), Block = 128 (4 warps).
 *     blockIdx.x < H_q: clips Q head h and R head h (applies tau on global layers), writes q_out & r_out.
 *     blockIdx.x >= H_q: clips K head kvh, RMS-norms V head kvh (no gamma), writes FP8 g32 or BF16 KV cache.
 *   100% CUDA-Graph safe via dynamic `d_start_pos`! Law-7 0-ULP! */
__global__ __launch_bounds__(128, 4)
void k_ink2_qkrv_prep_kv_write_pdl(
    const float*   __restrict__ qgrs,        /* [M, qgrs_stride] */
    const float*   __restrict__ k_conv,      /* [M, H_kv * HD] */
    const float*   __restrict__ v_conv,      /* [M, H_kv * HD] */
    const float*   __restrict__ q_clip_sc,   /* [H_q, HD] nullable -> 1.0 */
    const float*   __restrict__ r_clip_sc,   /* [H_q, d_rel] nullable -> 1.0 */
    float*         __restrict__ q_out,       /* [M, H_q * HD] */
    float*         __restrict__ r_out,       /* [M, H_q * d_rel] */
    uint8_t*       __restrict__ k_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    float*         __restrict__ k_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    uint8_t*       __restrict__ v_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    float*         __restrict__ v_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    __nv_bfloat16* __restrict__ k_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    __nv_bfloat16* __restrict__ v_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    uint32_t M, uint32_t H_q, uint32_t H_kv, uint32_t HD, uint32_t d_rel, uint32_t qgrs_stride,
    uint32_t start_pos, uint32_t kv_cap, uint32_t ring_mask, /* 0 if linear, (cap-1) if power-of-2 ring */
    uint32_t is_global, float qk_clip, float rel_clip, uint32_t log_floor, float log_alpha, float eps,
    const int32_t* __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[4];

    const uint32_t m    = blockIdx.y;
    const uint32_t blk  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && HD > 0u && HD <= kInk2MaxHeadDim) {
        const uint32_t base_pos = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t pos = base_pos + m;

        if (blk < H_q) {
            const uint32_t h = blk;
            float tau = 1.0f;
            if (is_global != 0u && log_floor > 0u && (pos + 1u) > log_floor) {
                tau = 1.0f + log_alpha * logf(static_cast<float>(pos + 1u) / static_cast<float>(log_floor));
            }

            /* 1. Clip Q head h */
            const float* q_src = qgrs + static_cast<size_t>(m) * qgrs_stride + static_cast<size_t>(h) * HD;
            float*       q_dst = q_out + (static_cast<size_t>(m) * H_q + h) * HD;
            const float* qsc   = q_clip_sc ? (q_clip_sc + static_cast<size_t>(h) * HD) : nullptr;
            float q_val = 0.0f;
            if (tid < HD) {
                q_val = q_src[tid] * (qsc ? __ldg(&qsc[tid]) : 1.0f);
            }
            float qsq = warp_reduce_sum(q_val * q_val);
            if (lane == 0u) s_wsum[warp] = qsq;
            __syncthreads();
            const float q_norm = sqrtf((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]));
            const float q_fac = fminf(qk_clip / (q_norm + 1e-6f), 1.0f) * tau;
            if (tid < HD) {
                q_dst[tid] = q_val * q_fac;
            }

            /* 2. Clip R head h (d_rel <= 32, warp 0 handles all d_rel elements) */
            if (warp == 0u && d_rel > 0u && d_rel <= kInk2MaxRelDim) {
                const size_t r_off = static_cast<size_t>(m) * qgrs_stride + 2ULL * H_q * HD + static_cast<size_t>(h) * d_rel;
                const float* r_src = qgrs + r_off;
                float*       r_dst = r_out + (static_cast<size_t>(m) * H_q + h) * d_rel;
                const float* rsc   = r_clip_sc ? (r_clip_sc + static_cast<size_t>(h) * d_rel) : nullptr;
                float rv = 0.0f;
                if (lane < d_rel) {
                    rv = r_src[lane] * (rsc ? __ldg(&rsc[lane]) : 1.0f);
                }
                const float r_norm = sqrtf(warp_reduce_sum(rv * rv));
                const float r_fac = fminf(rel_clip / (r_norm + 1e-6f), 1.0f) * tau;
                if (lane < d_rel) {
                    r_dst[lane] = rv * r_fac;
                }
            }
        } else if (blk < H_q + H_kv) {
            const uint32_t kvh = blk - H_q;
            const uint32_t slot = (ring_mask != 0u) ? (pos & ring_mask) : pos;
            if (slot < kv_cap) {
                const float* ks = k_conv + (static_cast<size_t>(m) * H_kv + kvh) * HD;
                const float* vs = v_conv + (static_cast<size_t>(m) * H_kv + kvh) * HD;

                /* 1. K L2 clip (scale = 1) */
                const float kv = (tid < HD) ? ks[tid] : 0.0f;
                const float ksq = warp_reduce_sum(kv * kv);
                if (lane == 0u) s_wsum[warp] = ksq;
                __syncthreads();
                const float k_norm = sqrtf((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]));
                __syncthreads();
                const float k_fac = fminf(qk_clip / (k_norm + 1e-6f), 1.0f);
                const float k_fin = kv * k_fac;

                /* 2. V per-head RMSNorm (no gamma) */
                const float vv = (tid < HD) ? vs[tid] : 0.0f;
                const float vsq = warp_reduce_sum(vv * vv);
                if (lane == 0u) s_wsum[warp] = vsq;
                __syncthreads();
                const float v_tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
                __syncthreads();
                const float v_inv = rsqrtf(v_tot / static_cast<float>(HD) + eps);
                const float v_fin = vv * v_inv;

                const size_t kv_base = (static_cast<size_t>(slot) * H_kv + kvh) * HD;
                if (k_bf16 != nullptr && v_bf16 != nullptr) {
                    if (tid < HD) {
                        k_bf16[kv_base + tid] = f32_to_bf16_rn_exact(k_fin);
                        v_bf16[kv_base + tid] = f32_to_bf16_rn_exact(v_fin);
                    }
                } else if (k_fp8 != nullptr && v_fp8 != nullptr) {
                    /* Group-32 FP8 E4M3 quantization: each warp handles one 32-elem group! */
                    const uint32_t n_grp = (HD + 31u) >> 5u;
                    const size_t sc_base = (static_cast<size_t>(slot) * H_kv + kvh) * n_grp;
                    if (warp < n_grp) {
                        const float ka = (tid < HD) ? fabsf(k_fin) : 0.0f;
                        const float km = warp_reduce_max(ka);
                        const float kscale = fmaxf(km / 448.0f, 1e-12f);
                        const float kinv = 1.0f / kscale;
                        if (lane == 0u) k_sc[sc_base + warp] = kscale;
                        if (tid < HD) k_fp8[kv_base + tid] = ink2_f32_to_e4m3(k_fin * kinv);

                        const float va = (tid < HD) ? fabsf(v_fin) : 0.0f;
                        const float vm = warp_reduce_max(va);
                        const float vscale = fmaxf(vm / 448.0f, 1e-12f);
                        const float vinv = 1.0f / vscale;
                        if (lane == 0u) v_sc[sc_base + warp] = vscale;
                        if (tid < HD) v_fp8[kv_base + tid] = ink2_f32_to_e4m3(v_fin * vinv);
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Split-KV Inkling-2 Attention (NoPE + on-the-fly L1-cached Relative Bias + Sink + Output Gate):
 *   Grid = dim3(num_splits, H_q, M), Block = 128 (4 warps, 32 lanes per warp; HD <= 128 -> 4 elems/lane!).
 *   - num_splits == 1 (Prefill M >= 17): initializes online softmax with sink logit, divides by l,
 *     multiplies by sigmoid(G[m, h, d]), writes directly to `attn_out[M, H_q, HD]`!
 *   - num_splits > 1 (Decode/Verify M = 1..16, e.g. num_splits = 8): writes partial `(m_s, l_s, o_s[HD])`
 *     for deterministic sink+gate merge in `k_ink2_attn_reduce_gate_pdl` -> STRICT Law-7 0-ULP!
 *   - `rel_proj_T` is BF16 [rel_extent, d_rel] (32 KB for Inkling-2-Mini -> 100% L1/L2 resident!). */
__global__ __launch_bounds__(128, 4)
void k_ink2_attn_split_pdl(
    const float*         __restrict__ q_ready,     /* [M, H_q, HD] */
    const float*         __restrict__ r_ready,     /* [M, H_q, d_rel] */
    const float*         __restrict__ qgrs,        /* [M, qgrs_stride] for G and S */
    const __nv_bfloat16* __restrict__ rel_proj_T,  /* [rel_extent, d_rel] BF16 */
    const uint8_t*       __restrict__ k_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    const float*         __restrict__ k_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    const uint8_t*       __restrict__ v_fp8,       /* nullable: [kv_cap, H_kv, HD] */
    const float*         __restrict__ v_sc,        /* nullable: [kv_cap, H_kv, HD/32] */
    const __nv_bfloat16* __restrict__ k_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    const __nv_bfloat16* __restrict__ v_bf16,      /* nullable: [kv_cap, H_kv, HD] */
    float*               __restrict__ partial_out, /* nullable: [M, H_q, num_splits, 2 + HD] */
    float*               __restrict__ attn_out,    /* nullable: [M, H_q, HD] */
    uint32_t M, uint32_t H_q, uint32_t H_kv, uint32_t HD, uint32_t d_rel, uint32_t rel_extent,
    uint32_t qgrs_stride, uint32_t window, uint32_t ring_mask,
    uint32_t start_pos, uint32_t num_splits, float qk_scale,
    const int32_t*       __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];
    __shared__ float s_wo[4][kInk2MaxHeadDim];
    __shared__ float s_e4m3[256];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sp   = blockIdx.x;
    const uint32_t h    = blockIdx.y;
    const uint32_t m    = blockIdx.z;

    if (k_bf16 == nullptr) {
        s_e4m3[tid]        = ink2_e4m3_to_f32(static_cast<uint8_t>(tid));
        s_e4m3[tid + 128u] = ink2_e4m3_to_f32(static_cast<uint8_t>(tid + 128u));
        __syncthreads();
    }

    if (m < M && h < H_q && sp < num_splits && HD > 0u && HD <= kInk2MaxHeadDim) {
        const uint32_t base_pos = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t qpos = base_pos + m;
        const uint32_t hi   = qpos + 1u;
        const uint32_t lo   = (window > 0u && hi > window) ? (hi - window) : 0u;
        const uint32_t span = hi - lo;

        const uint32_t per_sp = (span + num_splits - 1u) / num_splits;
        const uint32_t j_lo   = lo + min(span, sp * per_sp);
        const uint32_t j_hi   = lo + min(span, (sp + 1u) * per_sp);

        const uint32_t group = H_q / H_kv;
        const uint32_t kvh   = h / group;
        const uint32_t n_grp = (HD + 31u) >> 5u;

        /* Load Q[m, h, 0..HD-1] (4 elems per lane: d = lane, lane+32, lane+64, lane+96) */
        const float* qr = q_ready + (static_cast<size_t>(m) * H_q + h) * HD;
        const float q0 = (lane +  0u < HD) ? qr[lane +  0u] : 0.0f;
        const float q1 = (lane + 32u < HD) ? qr[lane + 32u] : 0.0f;
        const float q2 = (lane + 64u < HD) ? qr[lane + 64u] : 0.0f;
        const float q3 = (lane + 96u < HD) ? qr[lane + 96u] : 0.0f;

        /* Load R[m, h, 0..d_rel-1] (1 elem per lane < d_rel) */
        const float* rr = r_ready + (static_cast<size_t>(m) * H_q + h) * d_rel;
        const float rv = (lane < d_rel) ? rr[lane] : 0.0f;

        float wm = -CUDART_INF_F;
        float wl = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        const bool use_bf16 = (k_bf16 != nullptr && v_bf16 != nullptr);

        for (uint32_t j = j_lo + warp; j < j_hi; j += 4u) {
            const uint32_t slot = (ring_mask != 0u) ? (j & ring_mask) : j;
            const size_t kv_off = (static_cast<size_t>(slot) * H_kv + kvh) * HD;

            float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;

            if (use_bf16) {
                const __nv_bfloat16* kp = k_bf16 + kv_off;
                const __nv_bfloat16* vp = v_bf16 + kv_off;
                if (lane +  0u < HD) { k0 = bf16_to_f32_exact(kp[lane +  0u]); v0 = bf16_to_f32_exact(vp[lane +  0u]); }
                if (lane + 32u < HD) { k1 = bf16_to_f32_exact(kp[lane + 32u]); v1 = bf16_to_f32_exact(vp[lane + 32u]); }
                if (lane + 64u < HD) { k2 = bf16_to_f32_exact(kp[lane + 64u]); v2 = bf16_to_f32_exact(vp[lane + 64u]); }
                if (lane + 96u < HD) { k3 = bf16_to_f32_exact(kp[lane + 96u]); v3 = bf16_to_f32_exact(vp[lane + 96u]); }
            } else {
                const uint8_t* kp = k_fp8 + kv_off;
                const uint8_t* vp = v_fp8 + kv_off;
                const size_t sc_off = (static_cast<size_t>(slot) * H_kv + kvh) * n_grp;
                if (lane +  0u < HD) {
                    k0 = s_e4m3[kp[lane +  0u]] * k_sc[sc_off + 0u];
                    v0 = s_e4m3[vp[lane +  0u]] * v_sc[sc_off + 0u];
                }
                if (lane + 32u < HD) {
                    k1 = s_e4m3[kp[lane + 32u]] * k_sc[sc_off + 1u];
                    v1 = s_e4m3[vp[lane + 32u]] * v_sc[sc_off + 1u];
                }
                if (lane + 64u < HD) {
                    k2 = s_e4m3[kp[lane + 64u]] * k_sc[sc_off + 2u];
                    v2 = s_e4m3[vp[lane + 64u]] * v_sc[sc_off + 2u];
                }
                if (lane + 96u < HD) {
                    k3 = s_e4m3[kp[lane + 96u]] * k_sc[sc_off + 3u];
                    v3 = s_e4m3[vp[lane + 96u]] * v_sc[sc_off + 3u];
                }
            }

            float qk_p = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
            const float qk = warp_reduce_sum(qk_p);

            const uint32_t dist = qpos - j;
            float rb_p = 0.0f;
            if (dist < rel_extent && lane < d_rel && rel_proj_T != nullptr) {
                rb_p = rv * bf16_to_f32_exact(__ldg(&rel_proj_T[static_cast<size_t>(dist) * d_rel + lane]));
            }
            const float rb = (dist < rel_extent) ? warp_reduce_sum(rb_p) : 0.0f;
            const float sc = fmaf(qk, qk_scale, rb);

            const float m_new = fmaxf(wm, sc);
            const float alpha = (wl > 0.0f) ? expf(wm - m_new) : 0.0f;
            const float w     = expf(sc - m_new);
            wl = fmaf(wl, alpha, w);
            o0 = fmaf(o0, alpha, w * v0);
            o1 = fmaf(o1, alpha, w * v1);
            o2 = fmaf(o2, alpha, w * v2);
            o3 = fmaf(o3, alpha, w * v3);
            wm = m_new;
        }

        /* Store 4 warp partials in SMEM & merge in fixed deterministic order w = 0..3 */
        if (lane == 0u) {
            s_wm[warp] = wm;
            s_wl[warp] = wl;
        }
        if (lane +  0u < HD) s_wo[warp][lane +  0u] = o0;
        if (lane + 32u < HD) s_wo[warp][lane + 32u] = o1;
        if (lane + 64u < HD) s_wo[warp][lane + 64u] = o2;
        if (lane + 96u < HD) s_wo[warp][lane + 96u] = o3;
        __syncthreads();

        if (tid < HD) {
            float fm = -CUDART_INF_F;
            float fl = 0.0f;
            float fo = 0.0f;
            if (num_splits == 1u) {
                const size_t s_off = static_cast<size_t>(m) * qgrs_stride + 2ULL * H_q * HD + static_cast<size_t>(H_q) * d_rel + h;
                fm = qgrs[s_off];
                fl = 1.0f;
            }
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const float l_w = s_wl[w];
                if (l_w > 0.0f) {
                    const float m_w = s_wm[w];
                    const float mn = fmaxf(fm, m_w);
                    const float a_f = (fl > 0.0f) ? expf(fm - mn) : 0.0f;
                    const float a_w = expf(m_w - mn);
                    fl = fmaf(fl, a_f, l_w * a_w);
                    fo = fmaf(fo, a_f, s_wo[w][tid] * a_w);
                    fm = mn;
                }
            }
            if (num_splits == 1u) {
                const size_t g_off = static_cast<size_t>(m) * qgrs_stride + static_cast<size_t>(H_q) * HD + static_cast<size_t>(h) * HD + tid;
                const float gate = sigmoid_f32(qgrs[g_off]);
                attn_out[(static_cast<size_t>(m) * H_q + h) * HD + tid] = (fl > 0.0f ? (fo / fl) : 0.0f) * gate;
            } else {
                const size_t pbase = ((static_cast<size_t>(m) * H_q + h) * num_splits + sp) * (2ULL + HD);
                if (tid == 0u) {
                    partial_out[pbase + 0u] = fm;
                    partial_out[pbase + 1u] = fl;
                }
                partial_out[pbase + 2u + tid] = fo;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic Split-KV Reduce + Sink Logit + Fused Output Gate (`sigmoid(G)`).
 * Grid = dim3(H_q, M), Block = 128. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(128, 4)
void k_ink2_attn_reduce_gate_pdl(
    const float* __restrict__ partial_out, /* [M, H_q, num_splits, 2 + HD] */
    const float* __restrict__ qgrs,        /* [M, qgrs_stride] for G and S */
    float*       __restrict__ attn_out,    /* [M, H_q, HD] */
    uint32_t M, uint32_t H_q, uint32_t HD, uint32_t d_rel,
    uint32_t qgrs_stride, uint32_t num_splits)
{
    BE_PDL_ENTRY();
    const uint32_t h   = blockIdx.x;
    const uint32_t m   = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    if (m < M && h < H_q && tid < HD && num_splits > 0u) {
        const size_t s_off = static_cast<size_t>(m) * qgrs_stride + 2ULL * H_q * HD + static_cast<size_t>(H_q) * d_rel + h;
        float fm = qgrs[s_off];
        float fl = 1.0f;
        float fo = 0.0f;

        const size_t mh_base = (static_cast<size_t>(m) * H_q + h) * num_splits * (2ULL + HD);
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            const size_t pbase = mh_base + static_cast<size_t>(sp) * (2ULL + HD);
            const float l_s = partial_out[pbase + 1u];
            if (l_s > 0.0f) {
                const float m_s = partial_out[pbase + 0u];
                const float mn  = fmaxf(fm, m_s);
                const float a_f = expf(fm - mn);
                const float a_s = expf(m_s - mn);
                fl = fmaf(fl, a_f, l_s * a_s);
                fo = fmaf(fo, a_f, partial_out[pbase + 2u + tid] * a_s);
                fm = mn;
            }
        }
        const size_t g_off = static_cast<size_t>(m) * qgrs_stride + static_cast<size_t>(H_q) * HD + static_cast<size_t>(h) * HD + tid;
        const float gate = sigmoid_f32(qgrs[g_off]);
        attn_out[(static_cast<size_t>(m) * H_q + h) * HD + tid] = (fl > 0.0f ? (fo / fl) : 0.0f) * gate;
    }
    BE_PDL_TAIL();
}

/* Blackwell BF16 Tensor-Core Flash Attention Prefill (BM=64, BN=32, HD=128, Block=256 = 4 warp_m x 2 warp_d):
 *   - 64x KV reuse + hardware mma.m16n8k16 for BOTH S=Q@K^T and O+=P@V!
 *   - Direct register-to-MMA P handoff (ZERO s_P SMEM!), ldmatrix.x2.trans on V,
 *     SMEM-cached relative-bias window s_rel[96][16], exact sink init + sigmoid output gate!
 *   - Total SMEM = 34.3 KB (fits 48 KB default carveout, 0 spills across all 4 Blackwell arches!).
 * Grid = dim3(H_q, ceil(M / 64)), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_attn_prefill_tc_pdl(
    const float*         __restrict__ q_ready,     /* [M, H_q, 128] */
    const float*         __restrict__ r_ready,     /* [M, H_q, d_rel] */
    const float*         __restrict__ qgrs,        /* [M, qgrs_stride] for G and S */
    const __nv_bfloat16* __restrict__ rel_proj_T,  /* [rel_extent, d_rel] BF16 */
    const uint8_t*       __restrict__ k_fp8,       /* nullable: [kv_cap, H_kv, 128] */
    const float*         __restrict__ k_sc,        /* nullable: [kv_cap, H_kv, 4] */
    const uint8_t*       __restrict__ v_fp8,       /* nullable: [kv_cap, H_kv, 128] */
    const float*         __restrict__ v_sc,        /* nullable: [kv_cap, H_kv, 4] */
    const __nv_bfloat16* __restrict__ k_bf16,      /* nullable: [kv_cap, H_kv, 128] */
    const __nv_bfloat16* __restrict__ v_bf16,      /* nullable: [kv_cap, H_kv, 128] */
    float*               __restrict__ attn_out,    /* [M, H_q, 128] */
    uint32_t M, uint32_t H_q, uint32_t H_kv, uint32_t d_rel, uint32_t rel_extent,
    uint32_t qgrs_stride, uint32_t window, uint32_t ring_mask,
    uint32_t start_pos, float qk_scale)
{
    BE_PDL_ENTRY();
    static constexpr uint32_t kBM = 64u;
    static constexpr uint32_t kBN = 32u;
    static constexpr uint32_t kHD = 128u;
    static constexpr uint32_t kLd = 136u; /* 272B, 16B aligned, 0-BC ldmatrix */

    __shared__ __align__(16) uint16_t s_Q [kBM][kLd];
    __shared__ __align__(16) uint16_t s_KV[kBN][kLd];
    __shared__ float s_R[kBM][16];
    __shared__ uint16_t s_rel[96][16];
    __shared__ float s_e4m3[256];

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t warp_m = warp >> 1u; /* 0..3 -> 16 query rows */
    const uint32_t warp_d = warp & 1u;  /* 0..1 -> 64 D cols */
    const uint32_t h      = blockIdx.x;
    const uint32_t m0     = blockIdx.y * kBM;

    if (k_bf16 == nullptr) {
        s_e4m3[tid] = ink2_e4m3_to_f32(static_cast<uint8_t>(tid));
    }

    if (h < H_q && m0 < M && d_rel <= 16u) {
        const uint32_t mc  = min(kBM, M - m0);
        const uint32_t kvh = h / (H_q / H_kv);
        const bool use_bf16 = (k_bf16 != nullptr && v_bf16 != nullptr);

        /* 1. Cooperatively load Q[64, 128] FP32 -> BF16 & R[64, 16] FP32 */
        for (uint32_t idx = tid; idx < kBM * (kHD >> 1u); idx += 256u) {
            const uint32_t r  = idx >> 6u;         /* 0..63 */
            const uint32_t c2 = (idx & 63u) << 1u; /* 0..126 step 2 */
            float v0 = 0.0f, v1 = 0.0f;
            if (r < mc) {
                const float2 f2 = *reinterpret_cast<const float2*>(
                    q_ready + (static_cast<size_t>(m0 + r) * H_q + h) * kHD + c2);
                v0 = f2.x; v1 = f2.y;
            }
            *reinterpret_cast<uint32_t*>(&s_Q[r][c2]) = ink2_pack_bf16x2(v0, v1);
        }
        for (uint32_t idx = tid; idx < kBM * 16u; idx += 256u) {
            const uint32_t r = idx >> 4u;
            const uint32_t c = idx & 15u;
            s_R[r][c] = (r < mc && c < d_rel) ? r_ready[(static_cast<size_t>(m0 + r) * H_q + h) * d_rel + c] : 0.0f;
        }
        __syncthreads();

        const uint32_t wr0 = warp_m * 16u;
        const uint32_t wd0 = warp_d * 64u;
        const uint32_t g   = lane >> 2u;       /* 0..7 */
        const uint32_t t2  = (lane & 3u) << 1u;/* 0,2,4,6 */
        const uint32_t r0  = wr0 + g;
        const uint32_t r1  = r0 + 8u;
        const uint32_t qpos0 = start_pos + m0 + r0;
        const uint32_t qpos1 = start_pos + m0 + r1;

        /* Initialize online softmax with Sink logit (zero value) */
        const size_t s_base = 2ULL * H_q * kHD + static_cast<size_t>(H_q) * d_rel + h;
        float m_r0 = (r0 < mc) ? qgrs[static_cast<size_t>(m0 + r0) * qgrs_stride + s_base] : 0.0f;
        float m_r1 = (r1 < mc) ? qgrs[static_cast<size_t>(m0 + r1) * qgrs_stride + s_base] : 0.0f;
        float l_r0 = 1.0f;
        float l_r1 = 1.0f;

        float o0[8] = {0,0,0,0,0,0,0,0};
        float o1[8] = {0,0,0,0,0,0,0,0};
        float o2[8] = {0,0,0,0,0,0,0,0};
        float o3[8] = {0,0,0,0,0,0,0,0};

        const uint32_t j_hi_cta = start_pos + m0 + mc;
        const uint32_t first_q  = start_pos + m0;
        const uint32_t j_lo_cta = (window > 0u && (first_q + 1u) > window) ? (first_q + 1u - window) : 0u;
        const uint32_t j_lo_aln = j_lo_cta & ~31u;

        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;
        const uint32_t vt_r    = lane & 15u;

        for (uint32_t j0 = j_lo_aln; j0 < j_hi_cta; j0 += kBN) {
            /* A. Load K[32, 128] -> s_KV (256 threads x 16 elems = 4096 elems) */
            {
                const uint32_t j_rel = tid >> 3u;       /* 0..31 */
                const uint32_t g8    = tid & 7u;        /* 0..7 (16 elems each) */
                const uint32_t j     = j0 + j_rel;
                uint16_t* dst = &s_KV[j_rel][g8 << 4u];
                if (j < j_hi_cta) {
                    const uint32_t slot = (ring_mask != 0u) ? (j & ring_mask) : j;
                    const size_t koff = (static_cast<size_t>(slot) * H_kv + kvh) * kHD + (g8 << 4u);
                    if (use_bf16) {
                        const uint4* kp4 = reinterpret_cast<const uint4*>(k_bf16 + koff);
                        *reinterpret_cast<uint4*>(&dst[0]) = __ldg(kp4 + 0u);
                        *reinterpret_cast<uint4*>(&dst[8]) = __ldg(kp4 + 1u);
                    } else {
                        const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(k_fp8 + koff));
                        const float sc = __ldg(&k_sc[(static_cast<size_t>(slot) * H_kv + kvh) * 4u + (g8 >> 1u)]);
                        auto dec4 = [&](uint32_t wd, uint32_t off) {
                            *reinterpret_cast<uint32_t*>(&dst[off + 0u]) = ink2_pack_bf16x2(s_e4m3[ wd         & 0xFFu] * sc, s_e4m3[(wd >>  8u) & 0xFFu] * sc);
                            *reinterpret_cast<uint32_t*>(&dst[off + 2u]) = ink2_pack_bf16x2(s_e4m3[(wd >> 16u) & 0xFFu] * sc, s_e4m3[(wd >> 24u) & 0xFFu] * sc);
                        };
                        dec4(v4.x, 0u); dec4(v4.y, 4u); dec4(v4.z, 8u); dec4(v4.w, 12u);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            /* B. Preload relative-bias window into s_rel[96][16] (dist in [d_base .. d_base + 95]) */
            const int32_t d_base = static_cast<int32_t>(first_q) - static_cast<int32_t>(j0 + kBN - 1u);
            const bool any_rel = (rel_proj_T != nullptr) && (d_rel > 0u) &&
                                 (static_cast<int32_t>(j_hi_cta) - 1 - static_cast<int32_t>(j0) >= 0) &&
                                 (d_base < static_cast<int32_t>(rel_extent));
            if (any_rel) {
                for (uint32_t idx = tid; idx < 96u * 8u; idx += 256u) {
                    const uint32_t dr = idx >> 3u;
                    const uint32_t c2 = (idx & 7u) << 1u;
                    const int32_t dist = d_base + static_cast<int32_t>(dr);
                    uint32_t v = 0u;
                    if (dist >= 0 && static_cast<uint32_t>(dist) < rel_extent && c2 < d_rel) {
                        const uint16_t* rp = reinterpret_cast<const uint16_t*>(rel_proj_T + static_cast<size_t>(dist) * d_rel);
                        const uint32_t lo16 = __ldg(&rp[c2]);
                        const uint32_t hi16 = (c2 + 1u < d_rel) ? __ldg(&rp[c2 + 1u]) : 0u;
                        v = lo16 | (hi16 << 16u);
                    }
                    *reinterpret_cast<uint32_t*>(&s_rel[dr][c2]) = v;
                }
            }
            __syncthreads();

            /* C. S[16, 32] = Q[16, 128] @ K[32, 128]^T via 8x4 hardware mma.m16n8k16 */
            float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0}, s2[4] = {0,0,0,0}, s3[4] = {0,0,0,0};
            #pragma unroll
            for (uint32_t kk = 0u; kk < kHD; kk += 16u) {
                uint32_t ra[4];
                ink2_ldmatrix_x4(ra, &s_Q[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    ink2_ldmatrix_x2(rb, &s_KV[(ns << 3u) + b_ldm_r][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(s0[ns], s1[ns], s2[ns], s3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }

            /* D. Scale QK, add relative bias, causal/window mask, online softmax + rescale O */
            auto add_bias_mask = [&](uint32_t r_loc, uint32_t qpos, uint32_t j_key, float qk_val) -> float {
                if (r_loc >= mc || j_key > qpos) return -CUDART_INF_F;
                const uint32_t dist = qpos - j_key;
                if (window > 0u && dist >= window) return -CUDART_INF_F;
                float rb = 0.0f;
                if (any_rel && dist < rel_extent) {
                    const uint32_t dr = static_cast<uint32_t>(static_cast<int32_t>(dist) - d_base);
                    #pragma unroll
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        const float tv = __uint_as_float(static_cast<uint32_t>(s_rel[dr][c]) << 16u);
                        rb = fmaf(s_R[r_loc][c], tv, rb);
                    }
                }
                return fmaf(qk_val, qk_scale, rb);
            };

            float row_m0 = -CUDART_INF_F, row_m1 = -CUDART_INF_F;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t jk0 = j0 + (ns << 3u) + t2;
                const uint32_t jk1 = jk0 + 1u;
                s0[ns] = add_bias_mask(r0, qpos0, jk0, s0[ns]);
                s1[ns] = add_bias_mask(r0, qpos0, jk1, s1[ns]);
                s2[ns] = add_bias_mask(r1, qpos1, jk0, s2[ns]);
                s3[ns] = add_bias_mask(r1, qpos1, jk1, s3[ns]);
                row_m0 = fmaxf(row_m0, fmaxf(s0[ns], s1[ns]));
                row_m1 = fmaxf(row_m1, fmaxf(s2[ns], s3[ns]));
            }
            /* Reduce max across the 4 lanes (t=0..3) owning each row */
            row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xFFFFFFFFu, row_m0, 1));
            row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xFFFFFFFFu, row_m0, 2));
            row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xFFFFFFFFu, row_m1, 1));
            row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xFFFFFFFFu, row_m1, 2));

            const float m_new0 = fmaxf(m_r0, row_m0);
            const float m_new1 = fmaxf(m_r1, row_m1);
            const float al0    = expf(m_r0 - m_new0);
            const float al1    = expf(m_r1 - m_new1);
            m_r0 = m_new0;
            m_r1 = m_new1;

            float sum_p0 = 0.0f, sum_p1 = 0.0f;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                s0[ns] = (s0[ns] > -1e30f) ? expf(s0[ns] - m_new0) : 0.0f;
                s1[ns] = (s1[ns] > -1e30f) ? expf(s1[ns] - m_new0) : 0.0f;
                s2[ns] = (s2[ns] > -1e30f) ? expf(s2[ns] - m_new1) : 0.0f;
                s3[ns] = (s3[ns] > -1e30f) ? expf(s3[ns] - m_new1) : 0.0f;
                sum_p0 += s0[ns] + s1[ns];
                sum_p1 += s2[ns] + s3[ns];
            }
            sum_p0 += __shfl_xor_sync(0xFFFFFFFFu, sum_p0, 1);
            sum_p0 += __shfl_xor_sync(0xFFFFFFFFu, sum_p0, 2);
            sum_p1 += __shfl_xor_sync(0xFFFFFFFFu, sum_p1, 1);
            sum_p1 += __shfl_xor_sync(0xFFFFFFFFu, sum_p1, 2);
            l_r0 = fmaf(l_r0, al0, sum_p0);
            l_r1 = fmaf(l_r1, al1, sum_p1);

            #pragma unroll
            for (uint32_t nd = 0u; nd < 8u; ++nd) {
                o0[nd] *= al0; o1[nd] *= al0;
                o2[nd] *= al1; o3[nd] *= al1;
            }

            /* E. Load V[32, 128] -> s_KV (overwrites K after sync!) */
            __syncthreads();
            {
                const uint32_t j_rel = tid >> 3u;
                const uint32_t g8    = tid & 7u;
                const uint32_t j     = j0 + j_rel;
                uint16_t* dst = &s_KV[j_rel][g8 << 4u];
                if (j < j_hi_cta) {
                    const uint32_t slot = (ring_mask != 0u) ? (j & ring_mask) : j;
                    const size_t voff = (static_cast<size_t>(slot) * H_kv + kvh) * kHD + (g8 << 4u);
                    if (use_bf16) {
                        const uint4* vp4 = reinterpret_cast<const uint4*>(v_bf16 + voff);
                        *reinterpret_cast<uint4*>(&dst[0]) = __ldg(vp4 + 0u);
                        *reinterpret_cast<uint4*>(&dst[8]) = __ldg(vp4 + 1u);
                    } else {
                        const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(v_fp8 + voff));
                        const float sc = __ldg(&v_sc[(static_cast<size_t>(slot) * H_kv + kvh) * 4u + (g8 >> 1u)]);
                        auto dec4 = [&](uint32_t wd, uint32_t off) {
                            *reinterpret_cast<uint32_t*>(&dst[off + 0u]) = ink2_pack_bf16x2(s_e4m3[ wd         & 0xFFu] * sc, s_e4m3[(wd >>  8u) & 0xFFu] * sc);
                            *reinterpret_cast<uint32_t*>(&dst[off + 2u]) = ink2_pack_bf16x2(s_e4m3[(wd >> 16u) & 0xFFu] * sc, s_e4m3[(wd >> 24u) & 0xFFu] * sc);
                        };
                        dec4(v4.x, 0u); dec4(v4.y, 4u); dec4(v4.z, 8u); dec4(v4.w, 12u);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            /* F. O[16, 64] += P[16, 32] @ V[32, 64] via direct register-to-MMA P + ldmatrix.x2.trans V! */
            const uint32_t pa0[4] = {
                ink2_pack_bf16x2(s0[0], s1[0]), ink2_pack_bf16x2(s2[0], s3[0]),
                ink2_pack_bf16x2(s0[1], s1[1]), ink2_pack_bf16x2(s2[1], s3[1])
            };
            const uint32_t pa1[4] = {
                ink2_pack_bf16x2(s0[2], s1[2]), ink2_pack_bf16x2(s2[2], s3[2]),
                ink2_pack_bf16x2(s0[3], s1[3]), ink2_pack_bf16x2(s2[3], s3[3])
            };
            #pragma unroll
            for (uint32_t nd = 0u; nd < 8u; ++nd) {
                const uint32_t d_col = wd0 + (nd << 3u);
                uint32_t rb0[2], rb1[2];
                ink2_ldmatrix_x2_trans(rb0, &s_KV[0u  + vt_r][d_col]);
                ink2_ldmatrix_x2_trans(rb1, &s_KV[16u + vt_r][d_col]);
                mma_m16n8k16_bf16(o0[nd], o1[nd], o2[nd], o3[nd], pa0[0], pa0[1], pa0[2], pa0[3], rb0[0], rb0[1]);
                mma_m16n8k16_bf16(o0[nd], o1[nd], o2[nd], o3[nd], pa1[0], pa1[1], pa1[2], pa1[3], rb1[0], rb1[1]);
            }
            __syncthreads();
        }

        /* G. Epilogue: divide by l and multiply by sigmoid(G) */
        const float inv_l0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
        const float inv_l1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
        const size_t g_off0 = static_cast<size_t>(m0 + r0) * qgrs_stride + static_cast<size_t>(H_q) * kHD + static_cast<size_t>(h) * kHD;
        const size_t g_off1 = static_cast<size_t>(m0 + r1) * qgrs_stride + static_cast<size_t>(H_q) * kHD + static_cast<size_t>(h) * kHD;
        #pragma unroll
        for (uint32_t nd = 0u; nd < 8u; ++nd) {
            const uint32_t c0 = wd0 + (nd << 3u) + t2;
            const uint32_t c1 = c0 + 1u;
            if (r0 < mc) {
                const float g0 = sigmoid_f32(qgrs[g_off0 + c0]);
                const float g1 = sigmoid_f32(qgrs[g_off0 + c1]);
                attn_out[(static_cast<size_t>(m0 + r0) * H_q + h) * kHD + c0] = (o0[nd] * inv_l0) * g0;
                attn_out[(static_cast<size_t>(m0 + r0) * H_q + h) * kHD + c1] = (o1[nd] * inv_l0) * g1;
            }
            if (r1 < mc) {
                const float g0 = sigmoid_f32(qgrs[g_off1 + c0]);
                const float g1 = sigmoid_f32(qgrs[g_off1 + c1]);
                attn_out[(static_cast<size_t>(m0 + r1) * H_q + h) * kHD + c0] = (o2[nd] * inv_l1) * g0;
                attn_out[(static_cast<size_t>(m0 + r1) * H_q + h) * kHD + c1] = (o3[nd] * inv_l1) * g1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 4: Inkling-2 MoE (128E, top_k=8, Sigmoid+Bias Router, SiTU(4, 25),
 *          Interleaved w13, Native NVFP4 / MXFP8 / BF16,
 *          Law-7 0-ULP M=1..16 Cooperative Decode + Blackwell TC Prefill)
 * ============================================================================ */

enum Ink2MoeCodec : uint32_t {
    INK2_MOE_NONE  = 0u,
    INK2_MOE_NVFP4 = 1u, /* U8 packed E2M1 [E, N, K/2] + F8_E4M3/U8 [E, N, K/16] + F32 outer[E] */
    INK2_MOE_MXFP8 = 2u, /* F8_E4M3 U8 [E, N, K] + UE8M0 U8 [E, N, K/32] */
    INK2_MOE_BF16  = 3u, /* BF16 [E, N, K] */
};

struct Ink2MoeProj {
    Ink2MoeCodec codec = INK2_MOE_NONE;
    uint32_t E = 0u, N = 0u, K = 0u; /* For w13: N = 2*I (interleaved: 2j=gate, 2j+1=up); for w2: N = D, K = I */
    const void*  d_w     = nullptr;
    const void*  d_s     = nullptr;
    const float* d_outer = nullptr; /* [E] F32 = amax[e] / denom (NVFP4 only) */
};

struct Ink2MoeScratch {
    int32_t*  d_top_ids     = nullptr; /* [M * top_k] */
    float*    d_top_w       = nullptr; /* [M * top_k] */
    float*    d_act         = nullptr; /* [M * top_k, I] */
    float*    d_down_slots  = nullptr; /* [M * top_k, D] */
    /* M <= 16 on-device deduplication */
    int32_t*  d_u_exp       = nullptr; /* [16 * top_k] */
    uint32_t* d_u_off       = nullptr; /* [16 * top_k] */
    uint32_t* d_u_cnt       = nullptr; /* [16 * top_k] */
    uint32_t* d_u_slots     = nullptr; /* [16 * top_k] */
    uint32_t* d_u_num       = nullptr; /* [1] */
    /* M >= 17 TC grouped prefill */
    int32_t*  d_sorted_tok  = nullptr; /* [M * top_k] */
    int32_t*  d_sorted_slot = nullptr; /* [M * top_k] */
    int32_t*  d_tile_exp    = nullptr; /* [max_tiles] */
    uint32_t* d_tile_m0     = nullptr; /* [max_tiles] */
    uint32_t* d_tile_mc     = nullptr; /* [max_tiles] */
    uint32_t* d_num_tiles   = nullptr; /* [1] */
    uint32_t* d_exp_counts  = nullptr; /* [E] */
    uint32_t* d_exp_offs    = nullptr; /* [E] */

    size_t cap_mk = 0u, cap_act = 0u, cap_down = 0u, cap_tiles = 0u, cap_e = 0u;
    bool   dedup_ready = false;

    bool ensure(uint32_t M, uint32_t top_k, uint32_t I, uint32_t D, uint32_t E) {
        const size_t mk = static_cast<size_t>(M) * top_k;
        auto re = [](auto*& p, size_t elems) -> bool {
            if (p) { cudaFree(p); p = nullptr; }
            return cudaMalloc(&p, elems * sizeof(*p)) == cudaSuccess;
        };
        if (mk > cap_mk) {
            if (!re(d_top_ids, mk) || !re(d_top_w, mk) ||
                !re(d_sorted_tok, mk) || !re(d_sorted_slot, mk)) return false;
            cap_mk = mk;
        }
        const size_t na = mk * I;
        if (na > cap_act) {
            if (!re(d_act, na)) return false;
            cap_act = na;
        }
        const size_t nd = mk * D;
        if (nd > cap_down) {
            if (!re(d_down_slots, nd)) return false;
            cap_down = nd;
        }
        if (!dedup_ready) {
            const size_t dm = 16ULL * kInk2MaxTopK;
            if (!re(d_u_exp, dm) || !re(d_u_off, dm) || !re(d_u_cnt, dm) ||
                !re(d_u_slots, dm) || !re(d_u_num, 1u) || !re(d_num_tiles, 1u)) return false;
            dedup_ready = true;
        }
        const size_t mt = mk / kInk2TcBM + E + 4u;
        if (mt > cap_tiles) {
            if (!re(d_tile_exp, mt) || !re(d_tile_m0, mt) || !re(d_tile_mc, mt)) return false;
            cap_tiles = mt;
        }
        if (E > cap_e) {
            if (!re(d_exp_counts, E) || !re(d_exp_offs, E)) return false;
            cap_e = E;
        }
        return true;
    }

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_top_ids); cf(d_top_w); cf(d_act); cf(d_down_slots);
        cf(d_u_exp); cf(d_u_off); cf(d_u_cnt); cf(d_u_slots); cf(d_u_num);
        cf(d_sorted_tok); cf(d_sorted_slot); cf(d_tile_exp); cf(d_tile_m0); cf(d_tile_mc);
        cf(d_num_tiles); cf(d_exp_counts); cf(d_exp_offs);
        cap_mk = cap_act = cap_down = cap_tiles = cap_e = 0u;
        dedup_ready = false;
    }
};

/* Router: select top_k largest (sigmoid(logit) + bias) breaking ties to LOWER index,
 * weights = unbiased sigmoid / (sum_sel(sigmoid) + 1e-20f) * route_scale.
 * Grid = M, Block = 256. Strictly Law-7 0-ULP! */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_router_pdl(
    const float* __restrict__ logits,  /* [M, E] */
    const float* __restrict__ bias,    /* [E] nullable */
    int32_t*     __restrict__ top_ids, /* [M, top_k] */
    float*       __restrict__ top_w,   /* [M, top_k] */
    uint32_t M, uint32_t E, uint32_t top_k, float route_scale)
{
    BE_PDL_ENTRY();
    __shared__ float s_sig[kInk2MaxRouterE];
    __shared__ float s_key[kInk2MaxRouterE];
    __shared__ float s_sel_sig[kInk2MaxTopK];

    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    if (m < M && E > 0u && E <= kInk2MaxRouterE && top_k > 0u && top_k <= kInk2MaxTopK) {
        const float* lg = logits + static_cast<size_t>(m) * E;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float sig = sigmoid_f32(lg[e]);
            const float b   = bias ? __ldg(&bias[e]) : 0.0f;
            s_sig[e] = sig;
            s_key[e] = sig + b;
        }
        __syncthreads();

        if (tid == 0u) {
            int32_t* id_out = top_ids + static_cast<size_t>(m) * top_k;
            float*   w_out  = top_w   + static_cast<size_t>(m) * top_k;
            float sum_s = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                float best_v = -CUDART_INF_F;
                uint32_t best_e = 0u;
                for (uint32_t e = 0u; e < E; ++e) {
                    const float kv = s_key[e];
                    if (kv > best_v) { /* strict '>' breaks ties to lower index! */
                        best_v = kv;
                        best_e = e;
                    }
                }
                id_out[k] = static_cast<int32_t>(best_e);
                const float sv = s_sig[best_e];
                s_sel_sig[k] = sv;
                sum_s += sv;
                s_key[best_e] = -CUDART_INF_F;
            }
            const float mult = route_scale / (sum_s + 1e-20f);
            for (uint32_t k = 0u; k < top_k; ++k) {
                w_out[k] = s_sel_sig[k] * mult;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Zero-sync on-device deduplication of M*top_k expert slots for M <= 16. Grid = 1, Block = 1. */
__global__ __launch_bounds__(32, 1)
void k_ink2_moe_dedup_m16_pdl(
    const int32_t* __restrict__ top_ids, /* [M * top_k] */
    int32_t*       __restrict__ u_exp,
    uint32_t*      __restrict__ u_off,
    uint32_t*      __restrict__ u_cnt,
    uint32_t*      __restrict__ u_slots,
    uint32_t*      __restrict__ u_num,
    uint32_t M, uint32_t top_k)
{
    BE_PDL_ENTRY();
    __shared__ int32_t  s_exp[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_cur[256];

    if (threadIdx.x == 0u) {
        const uint32_t total = M * top_k;
        uint32_t n_u = 0u;
        for (uint32_t sl = 0u; sl < total; ++sl) {
            const int32_t eid = top_ids[sl];
            uint32_t found = n_u;
            for (uint32_t u = 0u; u < n_u; ++u) {
                if (s_exp[u] == eid) { found = u; break; }
            }
            if (found == n_u) {
                s_exp[n_u] = eid;
                s_cnt[n_u] = 1u;
                ++n_u;
            } else {
                s_cnt[found] += 1u;
            }
        }
        uint32_t run = 0u;
        for (uint32_t u = 0u; u < n_u; ++u) {
            u_exp[u] = s_exp[u];
            u_off[u] = run;
            u_cnt[u] = s_cnt[u];
            s_cur[u] = run;
            run += s_cnt[u];
        }
        for (uint32_t sl = 0u; sl < total; ++sl) {
            const int32_t eid = top_ids[sl];
            for (uint32_t u = 0u; u < n_u; ++u) {
                if (s_exp[u] == eid) {
                    u_slots[s_cur[u]++] = sl;
                    break;
                }
            }
        }
        u_num[0] = n_u;
    }
    BE_PDL_TAIL();
}

/* Helper: Direct-L1/L2 NVFP4 32-element dual (gate + up) dot across C in {1, 2} rows.
 * ZERO SMEM, ZERO barriers, shared float4 __ldg on x, <=64 regs (2x occupancy!), STRICT Law-7 0-ULP! */
template <uint32_t C>
__device__ __forceinline__ void ink2_nvfp4_dot32_dual_c(
    uint4 wgv, uint16_t sg_pair, uint4 wuv, uint16_t su_pair,
    uint32_t g32,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    float& ag0, float& ag1, float& au0, float& au1)
{
    const float sg0 = ink2_e4m3_to_f32(static_cast<uint8_t>(sg_pair & 0xFFu));
    const float sg1 = ink2_e4m3_to_f32(static_cast<uint8_t>(sg_pair >> 8u));
    const float su0 = ink2_e4m3_to_f32(static_cast<uint8_t>(su_pair & 0xFFu));
    const float su1 = ink2_e4m3_to_f32(static_cast<uint8_t>(su_pair >> 8u));
    const uint32_t f4_base = g32 << 3u;

    #pragma unroll 1
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t wgd = (q == 0u) ? wgv.x : ((q == 1u) ? wgv.y : ((q == 2u) ? wgv.z : wgv.w));
        const uint32_t wud = (q == 0u) ? wuv.x : ((q == 1u) ? wuv.y : ((q == 2u) ? wuv.z : wuv.w));
        const float scg = (q < 2u) ? sg0 : sg1;
        const float scu = (q < 2u) ? su0 : su1;
        const uint32_t f4_off = f4_base + (q << 1u);
        #pragma unroll 1
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t sh = h << 4u;
            const float g0 = ink2_e2m1_to_f32((wgd >> (sh +  0u)) & 15u);
            const float g1 = ink2_e2m1_to_f32((wgd >> (sh +  4u)) & 15u);
            const float g2 = ink2_e2m1_to_f32((wgd >> (sh +  8u)) & 15u);
            const float g3 = ink2_e2m1_to_f32((wgd >> (sh + 12u)) & 15u);
            const float u0 = ink2_e2m1_to_f32((wud >> (sh +  0u)) & 15u);
            const float u1 = ink2_e2m1_to_f32((wud >> (sh +  4u)) & 15u);
            const float u2 = ink2_e2m1_to_f32((wud >> (sh +  8u)) & 15u);
            const float u3 = ink2_e2m1_to_f32((wud >> (sh + 12u)) & 15u);
            const float4 xa = __ldg(x0 + f4_off + h);
            ag0 = fmaf(fmaf(g3, xa.w, fmaf(g2, xa.z, fmaf(g1, xa.y, g0 * xa.x))), scg, ag0);
            au0 = fmaf(fmaf(u3, xa.w, fmaf(u2, xa.z, fmaf(u1, xa.y, u0 * xa.x))), scu, au0);
            if constexpr (C >= 2u) {
                const float4 xb = __ldg(x1 + f4_off + h);
                ag1 = fmaf(fmaf(g3, xb.w, fmaf(g2, xb.z, fmaf(g1, xb.y, g0 * xb.x))), scg, ag1);
                au1 = fmaf(fmaf(u3, xb.w, fmaf(u2, xb.z, fmaf(u1, xb.y, u0 * xb.x))), scu, au1);
            }
        }
    }
}

/* Helper: Direct-L1/L2 NVFP4 32-element single-row dot across C in {1, 2} rows. */
template <uint32_t C>
__device__ __forceinline__ void ink2_nvfp4_dot32_single_c(
    uint4 w4, uint16_t s_pair, uint32_t g32,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    float& a0, float& a1)
{
    const float sc0 = ink2_e4m3_to_f32(static_cast<uint8_t>(s_pair & 0xFFu));
    const float sc1 = ink2_e4m3_to_f32(static_cast<uint8_t>(s_pair >> 8u));
    const uint32_t f4_base = g32 << 3u;

    #pragma unroll 1
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t wd = (q == 0u) ? w4.x : ((q == 1u) ? w4.y : ((q == 2u) ? w4.z : w4.w));
        const float sc = (q < 2u) ? sc0 : sc1;
        const uint32_t f4_off = f4_base + (q << 1u);
        #pragma unroll 1
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t sh = h << 4u;
            const float w0 = ink2_e2m1_to_f32((wd >> (sh +  0u)) & 15u);
            const float w1 = ink2_e2m1_to_f32((wd >> (sh +  4u)) & 15u);
            const float w2 = ink2_e2m1_to_f32((wd >> (sh +  8u)) & 15u);
            const float w3 = ink2_e2m1_to_f32((wd >> (sh + 12u)) & 15u);
            const float4 xa = __ldg(x0 + f4_off + h);
            a0 = fmaf(fmaf(w3, xa.w, fmaf(w2, xa.z, fmaf(w1, xa.y, w0 * xa.x))), sc, a0);
            if constexpr (C >= 2u) {
                const float4 xb = __ldg(x1 + f4_off + h);
                a1 = fmaf(fmaf(w3, xb.w, fmaf(w2, xb.z, fmaf(w1, xb.y, w0 * xb.x))), sc, a1);
            }
        }
    }
}

/* NVFP4 Zero-SMEM, Zero-Barrier Cooperative Law-7 0-ULP Interleaved w13 + SiTU Decode/Verify (M <= 16).
 *   Grid = dim3(ceil(I / 4), M * top_k), Block = 128 (4 warps = 4 channels j -> 8 adjacent rows).
 *   Direct L1/L2 float4 __ldg on x_in + LDG.128.NA on weights + branchless register E2M1 -> 0 SMEM, <=64 regs, 0 spills! */
__global__ __launch_bounds__(128, 8)
void k_ink2_moe_nvfp4_w13_situ_pdl(
    Ink2MoeProj w13,                        /* [E, 2*I, K/2] U8, scales [E, 2*I, K/16] U8, outer[E] */
    const float*    __restrict__ x_in,      /* [M, K] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ act_out,   /* [M * top_k, I] */
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j    = blockIdx.x * 4u + warp;
    const uint32_t u_id = blockIdx.y;
    const uint32_t I    = w13.N >> 1u;
    const uint32_t K    = w13.K;

    if (u_id < u_num[0] && j < I && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g32 = K >> 5u;
        const uint32_t k_b   = K >> 1u;
        const uint32_t k_g   = K >> 4u;
        const float outer    = (w13.d_outer != nullptr) ? __ldg(&w13.d_outer[eid]) : 1.0f;
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;

        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const size_t ru = rg + 1ULL;
        const uint4* wg4    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + rg * k_b);
        const uint4* wu4    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + ru * k_b);
        const uint16_t* sg2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w13.d_s) + rg * k_g);
        const uint16_t* su2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w13.d_s) + ru * k_g);

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t c_now = min(2u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl0 / top_k) * K);
            const float4* x1 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl1 / top_k) * K);

            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;

            if (c_now == 1u) {
                #pragma unroll 1
                for (uint32_t g = lane; g < n_g32; g += 32u) {
                    ink2_nvfp4_dot32_dual_c<1u>(
                        load_u4_l1_noalloc(wg4, g), __ldg(&sg2[g]),
                        load_u4_l1_noalloc(wu4, g), __ldg(&su2[g]),
                        g, x0, x1, ag0, ag1, au0, au1);
                }
            } else {
                #pragma unroll 1
                for (uint32_t g = lane; g < n_g32; g += 32u) {
                    ink2_nvfp4_dot32_dual_c<2u>(
                        load_u4_l1_noalloc(wg4, g), __ldg(&sg2[g]),
                        load_u4_l1_noalloc(wu4, g), __ldg(&su2[g]),
                        g, x0, x1, ag0, ag1, au0, au1);
                }
            }

            const float gv0 = warp_reduce_sum(ag0) * outer;
            const float uv0 = warp_reduce_sum(au0) * outer;
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl0) * I + j] =
                    ink2_situ_f32(gv0, uv0, gate_cap, inv_gcap, up_cap, inv_ucap);
            }
            if (c_now > 1u) {
                const float gv1 = warp_reduce_sum(ag1) * outer;
                const float uv1 = warp_reduce_sum(au1) * outer;
                if (lane == 0u) {
                    act_out[static_cast<size_t>(sl1) * I + j] =
                        ink2_situ_f32(gv1, uv1, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* NVFP4 Zero-SMEM, Zero-Barrier Cooperative Law-7 0-ULP w2 (Down) Decode/Verify (M <= 16).
 * Grid = dim3(ceil(D / 4), M * top_k), Block = 128. */
__global__ __launch_bounds__(128, 8)
void k_ink2_moe_nvfp4_w2_pdl(
    Ink2MoeProj w2,                         /* [E, D, I/2] U8, scales [E, D, I/16] U8, outer[E] */
    const float*    __restrict__ act_in,    /* [M * top_k, I] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ down_out)  /* [M * top_k, D] */
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t u_id = blockIdx.y;
    const uint32_t D    = w2.N;
    const uint32_t K    = w2.K;

    if (u_id < u_num[0] && row < D && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g32 = K >> 5u;
        const uint32_t k_b   = K >> 1u;
        const uint32_t k_g   = K >> 4u;
        const float outer    = (w2.d_outer != nullptr) ? __ldg(&w2.d_outer[eid]) : 1.0f;

        const size_t r_abs  = static_cast<size_t>(eid) * D + row;
        const uint4* w4p    = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * k_b);
        const uint16_t* sp2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * k_g);

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t c_now = min(2u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl0) * K);
            const float4* x1 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl1) * K);

            float a0 = 0.0f, a1 = 0.0f;
            if (c_now == 1u) {
                #pragma unroll 1
                for (uint32_t g = lane; g < n_g32; g += 32u) {
                    ink2_nvfp4_dot32_single_c<1u>(load_u4_l1_noalloc(w4p, g), __ldg(&sp2[g]), g, x0, x1, a0, a1);
                }
            } else {
                #pragma unroll 1
                for (uint32_t g = lane; g < n_g32; g += 32u) {
                    ink2_nvfp4_dot32_single_c<2u>(load_u4_l1_noalloc(w4p, g), __ldg(&sp2[g]), g, x0, x1, a0, a1);
                }
            }

            const float r0 = warp_reduce_sum(a0) * outer;
            if (lane == 0u) down_out[static_cast<size_t>(sl0) * D + row] = r0;
            if (c_now > 1u) {
                const float r1 = warp_reduce_sum(a1) * outer;
                if (lane == 0u) down_out[static_cast<size_t>(sl1) * D + row] = r1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Helper: Direct-L1/L2 MXFP8 16-element dual (gate + up) dot across C in {1, 2} rows. */
template <uint32_t C>
__device__ __forceinline__ void ink2_mxfp8_dot16_dual_c(
    uint4 wgv, float scg, uint4 wuv, float scu, uint32_t g16,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    const float (&s_e4m3)[256],
    float& ag0, float& ag1, float& au0, float& au1)
{
    const uint32_t f4_base = g16 << 2u;
    #pragma unroll 1
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t wgd = (q == 0u) ? wgv.x : ((q == 1u) ? wgv.y : ((q == 2u) ? wgv.z : wgv.w));
        const uint32_t wud = (q == 0u) ? wuv.x : ((q == 1u) ? wuv.y : ((q == 2u) ? wuv.z : wuv.w));
        const float g0 = s_e4m3[ wgd         & 0xFFu], g1 = s_e4m3[(wgd >>  8u) & 0xFFu];
        const float g2 = s_e4m3[(wgd >> 16u) & 0xFFu], g3 = s_e4m3[(wgd >> 24u) & 0xFFu];
        const float u0 = s_e4m3[ wud         & 0xFFu], u1 = s_e4m3[(wud >>  8u) & 0xFFu];
        const float u2 = s_e4m3[(wud >> 16u) & 0xFFu], u3 = s_e4m3[(wud >> 24u) & 0xFFu];
        const float4 xa = __ldg(x0 + f4_base + q);
        ag0 = fmaf(fmaf(g3, xa.w, fmaf(g2, xa.z, fmaf(g1, xa.y, g0 * xa.x))), scg, ag0);
        au0 = fmaf(fmaf(u3, xa.w, fmaf(u2, xa.z, fmaf(u1, xa.y, u0 * xa.x))), scu, au0);
        if constexpr (C >= 2u) {
            const float4 xb = __ldg(x1 + f4_base + q);
            ag1 = fmaf(fmaf(g3, xb.w, fmaf(g2, xb.z, fmaf(g1, xb.y, g0 * xb.x))), scg, ag1);
            au1 = fmaf(fmaf(u3, xb.w, fmaf(u2, xb.z, fmaf(u1, xb.y, u0 * xb.x))), scu, au1);
        }
    }
}

/* Helper: Direct-L1/L2 MXFP8 16-element single-row dot across C in {1, 2} rows. */
template <uint32_t C>
__device__ __forceinline__ void ink2_mxfp8_dot16_single_c(
    uint4 w4, float sc, uint32_t g16,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    const float (&s_e4m3)[256],
    float& a0, float& a1)
{
    const uint32_t f4_base = g16 << 2u;
    #pragma unroll 1
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t wd = (q == 0u) ? w4.x : ((q == 1u) ? w4.y : ((q == 2u) ? w4.z : w4.w));
        const float f0 = s_e4m3[ wd         & 0xFFu], f1 = s_e4m3[(wd >>  8u) & 0xFFu];
        const float f2 = s_e4m3[(wd >> 16u) & 0xFFu], f3 = s_e4m3[(wd >> 24u) & 0xFFu];
        const float4 xa = __ldg(x0 + f4_base + q);
        a0 = fmaf(fmaf(f3, xa.w, fmaf(f2, xa.z, fmaf(f1, xa.y, f0 * xa.x))), sc, a0);
        if constexpr (C >= 2u) {
            const float4 xb = __ldg(x1 + f4_base + q);
            a1 = fmaf(fmaf(f3, xb.w, fmaf(f2, xb.z, fmaf(f1, xb.y, f0 * xb.x))), sc, a1);
        }
    }
}

/* MXFP8 Zero-K-Barrier Cooperative Law-7 0-ULP Interleaved w13 + SiTU Decode/Verify (M <= 16).
 * Grid = dim3(ceil(I / 4), M * top_k), Block = 128. 1 KB SMEM, LDG.128.NA, <=64 regs, 0 spills! */
__global__ __launch_bounds__(128, 8)
void k_ink2_moe_mxfp8_w13_situ_pdl(
    Ink2MoeProj w13,                        /* [E, 2*I, K] F8_E4M3 U8, scales [E, 2*I, K/32] UE8M0 */
    const float*    __restrict__ x_in,      /* [M, K] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ act_out,   /* [M * top_k, I] */
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    __shared__ float s_e4m3[256];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t j    = blockIdx.x * 4u + warp;
    const uint32_t u_id = blockIdx.y;
    const uint32_t I    = w13.N >> 1u;
    const uint32_t K    = w13.K;

    s_e4m3[tid]        = ink2_e4m3_to_f32(static_cast<uint8_t>(tid));
    s_e4m3[tid + 128u] = ink2_e4m3_to_f32(static_cast<uint8_t>(tid + 128u));
    __syncthreads();

    if (u_id < u_num[0] && j < I && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g16 = K >> 4u;
        const uint32_t k_g   = K >> 5u;
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;

        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const size_t ru = rg + 1ULL;
        const uint4* wg4  = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + rg * K);
        const uint4* wu4  = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w13.d_w) + ru * K);
        const uint8_t* sg = reinterpret_cast<const uint8_t*>(w13.d_s) + rg * k_g;
        const uint8_t* su = reinterpret_cast<const uint8_t*>(w13.d_s) + ru * k_g;

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t c_now = min(2u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl0 / top_k) * K);
            const float4* x1 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(sl1 / top_k) * K);

            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;

            if (c_now == 1u) {
                #pragma unroll 1
                for (uint32_t g = lane; g < n_g16; g += 32u) {
                    ink2_mxfp8_dot16_dual_c<1u>(
                        load_u4_l1_noalloc(wg4, g), ink2_ue8m0_to_f32(__ldg(&sg[g >> 1u])),
                        load_u4_l1_noalloc(wu4, g), ink2_ue8m0_to_f32(__ldg(&su[g >> 1u])),
                        g, x0, x1, s_e4m3, ag0, ag1, au0, au1);
                }
            } else {
                #pragma unroll 1
                for (uint32_t g = lane; g < n_g16; g += 32u) {
                    ink2_mxfp8_dot16_dual_c<2u>(
                        load_u4_l1_noalloc(wg4, g), ink2_ue8m0_to_f32(__ldg(&sg[g >> 1u])),
                        load_u4_l1_noalloc(wu4, g), ink2_ue8m0_to_f32(__ldg(&su[g >> 1u])),
                        g, x0, x1, s_e4m3, ag0, ag1, au0, au1);
                }
            }

            const float gv0 = warp_reduce_sum(ag0);
            const float uv0 = warp_reduce_sum(au0);
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl0) * I + j] =
                    ink2_situ_f32(gv0, uv0, gate_cap, inv_gcap, up_cap, inv_ucap);
            }
            if (c_now > 1u) {
                const float gv1 = warp_reduce_sum(ag1);
                const float uv1 = warp_reduce_sum(au1);
                if (lane == 0u) {
                    act_out[static_cast<size_t>(sl1) * I + j] =
                        ink2_situ_f32(gv1, uv1, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* MXFP8 Zero-K-Barrier Cooperative Law-7 0-ULP w2 (Down) Decode/Verify (M <= 16).
 * Grid = dim3(ceil(D / 4), M * top_k), Block = 128. */
__global__ __launch_bounds__(128, 8)
void k_ink2_moe_mxfp8_w2_pdl(
    Ink2MoeProj w2,                         /* [E, D, I] F8_E4M3 U8, scales [E, D, I/32] UE8M0 */
    const float*    __restrict__ act_in,    /* [M * top_k, I] */
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ down_out)  /* [M * top_k, D] */
{
    BE_PDL_ENTRY();
    __shared__ float s_e4m3[256];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t u_id = blockIdx.y;
    const uint32_t D    = w2.N;
    const uint32_t K    = w2.K;

    s_e4m3[tid]        = ink2_e4m3_to_f32(static_cast<uint8_t>(tid));
    s_e4m3[tid + 128u] = ink2_e4m3_to_f32(static_cast<uint8_t>(tid + 128u));
    __syncthreads();

    if (u_id < u_num[0] && row < D && (K & 31u) == 0u) {
        const uint32_t eid   = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off   = u_off[u_id];
        const uint32_t cnt   = u_cnt[u_id];
        const uint32_t n_g16 = K >> 4u;
        const uint32_t k_g   = K >> 5u;

        const size_t r_abs = static_cast<size_t>(eid) * D + row;
        const uint4* w4p   = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * K);
        const uint8_t* sp  = reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * k_g;

        for (uint32_t s0 = 0u; s0 < cnt; s0 += 2u) {
            const uint32_t c_now = min(2u, cnt - s0);
            const uint32_t sl0 = u_slots[off + s0 + 0u];
            const uint32_t sl1 = (c_now > 1u) ? u_slots[off + s0 + 1u] : sl0;

            const float4* x0 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl0) * K);
            const float4* x1 = reinterpret_cast<const float4*>(act_in + static_cast<size_t>(sl1) * K);

            float a0 = 0.0f, a1 = 0.0f;
            if (c_now == 1u) {
                #pragma unroll 1
                for (uint32_t g = lane; g < n_g16; g += 32u) {
                    ink2_mxfp8_dot16_single_c<1u>(load_u4_l1_noalloc(w4p, g), ink2_ue8m0_to_f32(__ldg(&sp[g >> 1u])), g, x0, x1, s_e4m3, a0, a1);
                }
            } else {
                #pragma unroll 1
                for (uint32_t g = lane; g < n_g16; g += 32u) {
                    ink2_mxfp8_dot16_single_c<2u>(load_u4_l1_noalloc(w4p, g), ink2_ue8m0_to_f32(__ldg(&sp[g >> 1u])), g, x0, x1, s_e4m3, a0, a1);
                }
            }

            const float r0 = warp_reduce_sum(a0);
            if (lane == 0u) down_out[static_cast<size_t>(sl0) * D + row] = r0;
            if (c_now > 1u) {
                const float r1 = warp_reduce_sum(a1);
                if (lane == 0u) down_out[static_cast<size_t>(sl1) * D + row] = r1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* BF16 Interleaved w13 + SiTU Decode/Verify (supports arbitrary odd D & I!).
 * Grid = dim3(ceil(I / 8), M * top_k), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_bf16_w13_situ_pdl(
    Ink2MoeProj w13,
    const float*    __restrict__ x_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ act_out,
    uint32_t top_k, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t j    = blockIdx.x * 8u + warp;
    const uint32_t u_id = blockIdx.y;
    const uint32_t I    = w13.N >> 1u;
    const uint32_t K    = w13.K;

    if (u_id < u_num[0] && j < I) {
        const uint32_t eid = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off = u_off[u_id];
        const uint32_t cnt = u_cnt[u_id];
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;
        const size_t rg = static_cast<size_t>(eid) * w13.N + 2ULL * j;
        const __nv_bfloat16* wg = reinterpret_cast<const __nv_bfloat16*>(w13.d_w) + rg * K;
        const __nv_bfloat16* wu = wg + K;

        for (uint32_t s = 0u; s < cnt; ++s) {
            const uint32_t sl = u_slots[off + s];
            const float* xr = x_in + static_cast<size_t>(sl / top_k) * K;
            float ag = 0.0f, au = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                const float xv = xr[k];
                ag = fmaf(bf16_to_f32_exact(__ldg(&wg[k])), xv, ag);
                au = fmaf(bf16_to_f32_exact(__ldg(&wu[k])), xv, au);
            }
            const float gv = warp_reduce_sum(ag);
            const float uv = warp_reduce_sum(au);
            if (lane == 0u) {
                act_out[static_cast<size_t>(sl) * I + j] =
                    ink2_situ_f32(gv, uv, gate_cap, inv_gcap, up_cap, inv_ucap);
            }
        }
    }
    BE_PDL_TAIL();
}

/* BF16 w2 (Down) Decode/Verify (supports arbitrary odd D & I!).
 * Grid = dim3(ceil(D / 8), M * top_k), Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_bf16_w2_pdl(
    Ink2MoeProj w2,
    const float*    __restrict__ act_in,
    const int32_t*  __restrict__ u_exp,
    const uint32_t* __restrict__ u_off,
    const uint32_t* __restrict__ u_cnt,
    const uint32_t* __restrict__ u_slots,
    const uint32_t* __restrict__ u_num,
    float*          __restrict__ down_out)
{
    BE_PDL_ENTRY();
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t u_id = blockIdx.y;
    const uint32_t D    = w2.N;
    const uint32_t K    = w2.K;

    if (u_id < u_num[0] && row < D) {
        const uint32_t eid = static_cast<uint32_t>(u_exp[u_id]);
        const uint32_t off = u_off[u_id];
        const uint32_t cnt = u_cnt[u_id];
        const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(w2.d_w) +
                                  (static_cast<size_t>(eid) * D + row) * K;
        for (uint32_t s = 0u; s < cnt; ++s) {
            const uint32_t sl = u_slots[off + s];
            const float* xr = act_in + static_cast<size_t>(sl) * K;
            float a = 0.0f;
            for (uint32_t k = lane; k < K; k += 32u) {
                a = fmaf(bf16_to_f32_exact(__ldg(&wr[k])), xr[k], a);
            }
            const float r = warp_reduce_sum(a);
            if (lane == 0u) down_out[static_cast<size_t>(sl) * D + row] = r;
        }
    }
    BE_PDL_TAIL();
}

/* Deterministic Weighted MoE Reduce across k = 0..top_k-1. Grid = dim3(ceil(D / 256), M), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_moe_weighted_reduce_pdl(
    const float* __restrict__ down_slots, /* [M * top_k, D] */
    const float* __restrict__ top_w,      /* [M, top_k] */
    float*       __restrict__ out,        /* [M, D] */
    uint32_t M, uint32_t top_k, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m < M && d < D) {
        float acc = 0.0f;
        const size_t base_k = static_cast<size_t>(m) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            acc = fmaf(top_w[base_k + k], down_slots[(base_k + k) * D + d], acc);
        }
        out[static_cast<size_t>(m) * D + d] = acc;
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * SUITE 4B: Expert-Grouped Blackwell BF16 Tensor Core Prefill (M >= 17)
 *           Single-Pass Interleaved w13 + Register-Fused SiTU(d0, d1)!
 * ============================================================================ */

/* Zero-sync GPU histogram & BM=64 tile planner for M >= 17 expert-grouped TC prefill.
 * Grid = 1, Block = 256. */
__global__ __launch_bounds__(256, 2)
void k_ink2_moe_group_plan_pdl(
    const int32_t* __restrict__ top_ids,      /* [M * top_k] */
    uint32_t*      __restrict__ exp_counts,   /* [E] */
    uint32_t*      __restrict__ exp_offs,     /* [E] */
    int32_t*       __restrict__ sorted_tok,   /* [M * top_k] */
    int32_t*       __restrict__ sorted_slot,  /* [M * top_k] */
    int32_t*       __restrict__ tile_exp,     /* [max_tiles] */
    uint32_t*      __restrict__ tile_m0,      /* [max_tiles] */
    uint32_t*      __restrict__ tile_mc,      /* [max_tiles] */
    uint32_t*      __restrict__ num_tiles,    /* [1] */
    uint32_t M, uint32_t top_k, uint32_t E)
{
    BE_PDL_ENTRY();
    const uint32_t tid   = threadIdx.x;
    const uint32_t total = M * top_k;
    for (uint32_t e = tid; e < E; e += 256u) exp_counts[e] = 0u;
    __syncthreads();

    for (uint32_t sl = tid; sl < total; sl += 256u) {
        const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
        if (eid < E) atomicAdd(&exp_counts[eid], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t run = 0u;
        uint32_t nt  = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t c = exp_counts[e];
            exp_offs[e] = run;
            exp_counts[e] = 0u; /* reuse as write cursor */
            for (uint32_t off = 0u; off < c; off += kInk2TcBM) {
                tile_exp[nt] = static_cast<int32_t>(e);
                tile_m0[nt]  = run + off;
                tile_mc[nt]  = min(kInk2TcBM, c - off);
                ++nt;
            }
            run += c;
        }
        num_tiles[0] = nt;
    }
    __syncthreads();

    for (uint32_t sl = tid; sl < total; sl += 256u) {
        const uint32_t eid = static_cast<uint32_t>(top_ids[sl]);
        if (eid < E) {
            const uint32_t dst = exp_offs[eid] + atomicAdd(&exp_counts[eid], 1u);
            sorted_tok[dst]  = static_cast<int32_t>(sl / top_k);
            sorted_slot[dst] = static_cast<int32_t>(sl);
        }
    }
    BE_PDL_TAIL();
}

/* Expert-Grouped Blackwell BF16 TC Interleaved w13 + Register-Fused SiTU (NVFP4 & MXFP8 & BF16!).
 *   ONE single BM=64 x BN=64 x BK=64 MMA pass over interleaved rows [2*j0 .. 2*j0 + 63]:
 *   MMA outputs (c0, c1) = (gate j, up j) for row r0 and (c2, c3) = (gate j, up j) for row r1
 *   directly in the SAME thread's registers -> register-fused SiTU with HALF the SMEM & registers!
 *   Grid = dim3(ceil(2*I / 64), max_tiles), Block = 256. */
template <Ink2MoeCodec Codec>
__global__ __launch_bounds__(256, 3)
void k_ink2_moe_tc_w13_situ_pdl(
    Ink2MoeProj w13,
    const float*    __restrict__ x_in,        /* [M, K] */
    const int32_t*  __restrict__ sorted_tok,  /* [total] */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ act_out,     /* [total, I] indexed by sorted_slot! */
    float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[kInk2TcBM][kInk2TcLd];
    __shared__ __align__(16) uint16_t s_B[kInk2TcBN][kInk2TcLd];
    __shared__ int32_t s_tok[kInk2TcBM];
    __shared__ float   s_e4m3[256];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kInk2TcBN; /* even row index into w13 [2*I] */
    const uint32_t I     = w13.N >> 1u;

    if constexpr (Codec != INK2_MOE_BF16) {
        s_e4m3[tid] = ink2_e4m3_to_f32(static_cast<uint8_t>(tid));
        __syncthreads();
    }

    if (t_idx < num_tiles[0] && n0 < w13.N && (w13.K & 31u) == 0u) {
        const uint32_t eid = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0  = tile_m0[t_idx];
        const uint32_t mc  = tile_mc[t_idx];
        const uint32_t K   = w13.K;

        if (tid < kInk2TcBM) s_tok[tid] = (tid < mc) ? sorted_tok[m0 + tid] : -1;
        __syncthreads();

        const uint32_t warp   = tid >> 5u;
        const uint32_t lane   = tid & 31u;
        const uint32_t warp_m = warp >> 1u; /* 0..3 */
        const uint32_t warp_n = warp & 1u;  /* 0..1 */
        const uint32_t wr0    = warp_m * 16u;
        const uint32_t wn0    = warp_n * 32u;

        const uint32_t a_ldm_r = wr0 + (lane & 15u);
        const uint32_t a_ldm_c = (lane >> 4u) << 3u;
        const uint32_t b_ldm_r = lane & 7u;
        const uint32_t b_ldm_c = ((lane >> 3u) & 1u) << 3u;

        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const size_t e_base = static_cast<size_t>(eid) * w13.N;
        const float outer = (Codec == INK2_MOE_NVFP4 && w13.d_outer != nullptr) ? __ldg(&w13.d_outer[eid]) : 1.0f;

        for (uint32_t k0 = 0u; k0 < K; k0 += kInk2TcBK) {
            /* 1. Load A[64, 64] FP32 -> BF16 */
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2_i = (idx & 31u) << 1u;
                const int32_t tok = s_tok[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (tok >= 0 && (k0 + c2_i + 1u) < K) {
                    const float2 f2 = *reinterpret_cast<const float2*>(
                        x_in + static_cast<size_t>(tok) * K + k0 + c2_i);
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2_i]) = ink2_pack_bf16x2(v0, v1);
            }

            /* 2. Stream & decode B[64, 64] -> BF16 */
            if constexpr (Codec == INK2_MOE_NVFP4) {
                /* 256 threads = 64 rows x 4 groups of 16 */
                const uint32_t r  = tid >> 2u;       /* 0..63 */
                const uint32_t g4 = tid & 3u;        /* 0..3 (16-col group inside BK=64) */
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g4 << 4u);
                uint16_t* dst = &s_B[r][g4 << 4u];
                if (gn < w13.N && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint2* w2p = reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(w13.d_w) + r_abs * (K >> 1u));
                    const uint2 v = load_u2_l1_noalloc(w2p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w13.d_s) + r_abs * (K >> 4u) + (gk >> 4u));
                    const float sc = s_e4m3[sb];
                    const uint32_t w0 = v.x, w1 = v.y;
                    #pragma unroll 1
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        const uint32_t ww = h ? w1 : w0;
                        const uint32_t off = h << 3u;
                        *reinterpret_cast<uint32_t*>(&dst[off + 0u]) = ink2_pack_bf16x2(ink2_e2m1_to_f32( ww         & 15u) * sc, ink2_e2m1_to_f32((ww >>  4u) & 15u) * sc);
                        *reinterpret_cast<uint32_t*>(&dst[off + 2u]) = ink2_pack_bf16x2(ink2_e2m1_to_f32((ww >>  8u) & 15u) * sc, ink2_e2m1_to_f32((ww >> 12u) & 15u) * sc);
                        *reinterpret_cast<uint32_t*>(&dst[off + 4u]) = ink2_pack_bf16x2(ink2_e2m1_to_f32((ww >> 16u) & 15u) * sc, ink2_e2m1_to_f32((ww >> 20u) & 15u) * sc);
                        *reinterpret_cast<uint32_t*>(&dst[off + 6u]) = ink2_pack_bf16x2(ink2_e2m1_to_f32((ww >> 24u) & 15u) * sc, ink2_e2m1_to_f32((ww >> 28u) & 15u) * sc);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t z = 0u; z < 8u; ++z) *reinterpret_cast<uint32_t*>(&dst[z * 2u]) = 0u;
                }
            } else if constexpr (Codec == INK2_MOE_MXFP8) {
                /* 256 threads = 64 rows x 4 chunks of 16 bytes (each 16 bytes inside ONE 32-elem UE8M0 group) */
                const uint32_t r  = tid >> 2u;
                const uint32_t g4 = tid & 3u;
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g4 << 4u);
                uint16_t* dst = &s_B[r][g4 << 4u];
                if (gn < w13.N && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint8_t*>(w13.d_w) + r_abs * K);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w13.d_s) + r_abs * (K >> 5u) + (gk >> 5u));
                    const float sc = ink2_ue8m0_to_f32(sb);
                    auto dec4 = [&](uint32_t wd, uint32_t d_off) {
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 0u]) = ink2_pack_bf16x2(
                            s_e4m3[ wd         & 0xFFu] * sc, s_e4m3[(wd >>  8u) & 0xFFu] * sc);
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 2u]) = ink2_pack_bf16x2(
                            s_e4m3[(wd >> 16u) & 0xFFu] * sc, s_e4m3[(wd >> 24u) & 0xFFu] * sc);
                    };
                    dec4(v.x, 0u); dec4(v.y, 4u); dec4(v.z, 8u); dec4(v.w, 12u);
                } else {
                    #pragma unroll
                    for (uint32_t z = 0u; z < 8u; ++z) *reinterpret_cast<uint32_t*>(&dst[z * 2u]) = 0u;
                }
            } else {
                /* BF16: 256 threads x 8 uint32 (16 BF16) = 4096 elems */
                const uint32_t r  = tid >> 2u;
                const uint32_t g4 = tid & 3u;
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g4 << 4u);
                uint16_t* dst = &s_B[r][g4 << 4u];
                if (gn < w13.N && gk < K) {
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const __nv_bfloat16*>(w13.d_w) + (e_base + gn) * K);
                    const uint4 a = load_u4_l1_noalloc(w4p, (gk >> 3u) + 0u);
                    const uint4 b = load_u4_l1_noalloc(w4p, (gk >> 3u) + 1u);
                    *reinterpret_cast<uint4*>(&dst[0]) = a;
                    *reinterpret_cast<uint4*>(&dst[8]) = b;
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            /* 3. 4x k-step BF16 Tensor-Core MMA `m16n8k16` */
            #pragma unroll
            for (uint32_t kk = 0u; kk < kInk2TcBK; kk += 16u) {
                uint32_t ra[4];
                ink2_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    const uint32_t br = wn0 + (ns << 3u) + b_ldm_r;
                    ink2_ldmatrix_x2(rb, &s_B[br][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            __syncthreads();
        }

        /* 4. Epilogue: (c0, c1) = (gate, up) for r0, (c2, c3) = (gate, up) for r1 -> register-fused SiTU! */
        const float inv_gcap = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_ucap = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;
        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        const int32_t sl0 = (r0 < mc) ? sorted_slot[m0 + r0] : -1;
        const int32_t sl1 = (r1 < mc) ? sorted_slot[m0 + r1] : -1;

        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col_even = n0 + wn0 + (ns << 3u) + t2;
            const uint32_t j = col_even >> 1u;
            if (j < I) {
                if (sl0 >= 0) {
                    act_out[static_cast<size_t>(sl0) * I + j] =
                        ink2_situ_f32(c0[ns] * outer, c1[ns] * outer, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
                if (sl1 >= 0) {
                    act_out[static_cast<size_t>(sl1) * I + j] =
                        ink2_situ_f32(c2[ns] * outer, c3[ns] * outer, gate_cap, inv_gcap, up_cap, inv_ucap);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Expert-Grouped Blackwell BF16 TC w2 (Down) Prefill (NVFP4 & MXFP8 & BF16!).
 * Writes directly to `down_out[sorted_slot, D]`. Grid = dim3(ceil(D / 64), max_tiles), Block = 256. */
template <Ink2MoeCodec Codec>
__global__ __launch_bounds__(256, 3)
void k_ink2_moe_tc_w2_pdl(
    Ink2MoeProj w2,
    const float*    __restrict__ act_in,      /* [total, I] indexed by sorted_slot */
    const int32_t*  __restrict__ sorted_slot, /* [total] */
    const int32_t*  __restrict__ tile_exp,
    const uint32_t* __restrict__ tile_m0,
    const uint32_t* __restrict__ tile_mc,
    const uint32_t* __restrict__ num_tiles,
    float*          __restrict__ down_out)    /* [total, D] indexed by sorted_slot */
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_A[kInk2TcBM][kInk2TcLd];
    __shared__ __align__(16) uint16_t s_B[kInk2TcBN][kInk2TcLd];
    __shared__ int32_t s_sl[kInk2TcBM];
    __shared__ float   s_e4m3[256];

    const uint32_t tid   = threadIdx.x;
    const uint32_t t_idx = blockIdx.y;
    const uint32_t n0    = blockIdx.x * kInk2TcBN;
    const uint32_t D     = w2.N;

    if constexpr (Codec != INK2_MOE_BF16) {
        s_e4m3[tid] = ink2_e4m3_to_f32(static_cast<uint8_t>(tid));
        __syncthreads();
    }

    if (t_idx < num_tiles[0] && n0 < D && (w2.K & 31u) == 0u) {
        const uint32_t eid = static_cast<uint32_t>(tile_exp[t_idx]);
        const uint32_t m0  = tile_m0[t_idx];
        const uint32_t mc  = tile_mc[t_idx];
        const uint32_t K   = w2.K;

        if (tid < kInk2TcBM) s_sl[tid] = (tid < mc) ? sorted_slot[m0 + tid] : -1;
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

        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const size_t e_base = static_cast<size_t>(eid) * D;
        const float outer = (Codec == INK2_MOE_NVFP4 && w2.d_outer != nullptr) ? __ldg(&w2.d_outer[eid]) : 1.0f;

        for (uint32_t k0 = 0u; k0 < K; k0 += kInk2TcBK) {
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t r  = idx >> 5u;
                const uint32_t c2_i = (idx & 31u) << 1u;
                const int32_t sl = s_sl[r];
                float v0 = 0.0f, v1 = 0.0f;
                if (sl >= 0 && (k0 + c2_i + 1u) < K) {
                    const float2 f2 = *reinterpret_cast<const float2*>(
                        act_in + static_cast<size_t>(sl) * K + k0 + c2_i);
                    v0 = f2.x; v1 = f2.y;
                }
                *reinterpret_cast<uint32_t*>(&s_A[r][c2_i]) = ink2_pack_bf16x2(v0, v1);
            }

            if constexpr (Codec == INK2_MOE_NVFP4) {
                const uint32_t r  = tid >> 2u;
                const uint32_t g4 = tid & 3u;
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g4 << 4u);
                uint16_t* dst = &s_B[r][g4 << 4u];
                if (gn < D && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint2* w2p = reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * (K >> 1u));
                    const uint2 v = load_u2_l1_noalloc(w2p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * (K >> 4u) + (gk >> 4u));
                    const float sc = s_e4m3[sb];
                    const uint32_t w0 = v.x, w1 = v.y;
                    #pragma unroll 1
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        const uint32_t ww = h ? w1 : w0;
                        const uint32_t off = h << 3u;
                        *reinterpret_cast<uint32_t*>(&dst[off + 0u]) = ink2_pack_bf16x2(ink2_e2m1_to_f32( ww         & 15u) * sc, ink2_e2m1_to_f32((ww >>  4u) & 15u) * sc);
                        *reinterpret_cast<uint32_t*>(&dst[off + 2u]) = ink2_pack_bf16x2(ink2_e2m1_to_f32((ww >>  8u) & 15u) * sc, ink2_e2m1_to_f32((ww >> 12u) & 15u) * sc);
                        *reinterpret_cast<uint32_t*>(&dst[off + 4u]) = ink2_pack_bf16x2(ink2_e2m1_to_f32((ww >> 16u) & 15u) * sc, ink2_e2m1_to_f32((ww >> 20u) & 15u) * sc);
                        *reinterpret_cast<uint32_t*>(&dst[off + 6u]) = ink2_pack_bf16x2(ink2_e2m1_to_f32((ww >> 24u) & 15u) * sc, ink2_e2m1_to_f32((ww >> 28u) & 15u) * sc);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t z = 0u; z < 8u; ++z) *reinterpret_cast<uint32_t*>(&dst[z * 2u]) = 0u;
                }
            } else if constexpr (Codec == INK2_MOE_MXFP8) {
                const uint32_t r  = tid >> 2u;
                const uint32_t g4 = tid & 3u;
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g4 << 4u);
                uint16_t* dst = &s_B[r][g4 << 4u];
                if (gn < D && gk < K) {
                    const size_t r_abs = e_base + gn;
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint8_t*>(w2.d_w) + r_abs * K);
                    const uint4 v = load_u4_l1_noalloc(w4p, gk >> 4u);
                    const uint8_t sb = __ldg(reinterpret_cast<const uint8_t*>(w2.d_s) + r_abs * (K >> 5u) + (gk >> 5u));
                    const float sc = ink2_ue8m0_to_f32(sb);
                    auto dec4 = [&](uint32_t wd, uint32_t d_off) {
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 0u]) = ink2_pack_bf16x2(
                            s_e4m3[ wd         & 0xFFu] * sc, s_e4m3[(wd >>  8u) & 0xFFu] * sc);
                        *reinterpret_cast<uint32_t*>(&dst[d_off + 2u]) = ink2_pack_bf16x2(
                            s_e4m3[(wd >> 16u) & 0xFFu] * sc, s_e4m3[(wd >> 24u) & 0xFFu] * sc);
                    };
                    dec4(v.x, 0u); dec4(v.y, 4u); dec4(v.z, 8u); dec4(v.w, 12u);
                } else {
                    #pragma unroll
                    for (uint32_t z = 0u; z < 8u; ++z) *reinterpret_cast<uint32_t*>(&dst[z * 2u]) = 0u;
                }
            } else {
                const uint32_t r  = tid >> 2u;
                const uint32_t g4 = tid & 3u;
                const uint32_t gn = n0 + r;
                const uint32_t gk = k0 + (g4 << 4u);
                uint16_t* dst = &s_B[r][g4 << 4u];
                if (gn < D && gk < K) {
                    const uint4* w4p = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const __nv_bfloat16*>(w2.d_w) + (e_base + gn) * K);
                    const uint4 a = load_u4_l1_noalloc(w4p, (gk >> 3u) + 0u);
                    const uint4 b = load_u4_l1_noalloc(w4p, (gk >> 3u) + 1u);
                    *reinterpret_cast<uint4*>(&dst[0]) = a;
                    *reinterpret_cast<uint4*>(&dst[8]) = b;
                } else {
                    *reinterpret_cast<uint4*>(&dst[0]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&dst[8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < kInk2TcBK; kk += 16u) {
                uint32_t ra[4];
                ink2_ldmatrix_x4(ra, &s_A[a_ldm_r][kk + a_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t rb[2];
                    const uint32_t br = wn0 + (ns << 3u) + b_ldm_r;
                    ink2_ldmatrix_x2(rb, &s_B[br][kk + b_ldm_c]);
                    mma_m16n8k16_bf16(c0[ns], c1[ns], c2[ns], c3[ns], ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                }
            }
            __syncthreads();
        }

        const uint32_t g  = lane >> 2u;
        const uint32_t t2 = (lane & 3u) << 1u;
        const uint32_t r0 = wr0 + g;
        const uint32_t r1 = r0 + 8u;
        const int32_t sl0 = (r0 < mc) ? s_sl[r0] : -1;
        const int32_t sl1 = (r1 < mc) ? s_sl[r1] : -1;

        #pragma unroll
        for (uint32_t ns = 0u; ns < 4u; ++ns) {
            const uint32_t col = n0 + wn0 + (ns << 3u) + t2;
            if (sl0 >= 0) {
                if (col + 0u < D) down_out[static_cast<size_t>(sl0) * D + col + 0u] = c0[ns] * outer;
                if (col + 1u < D) down_out[static_cast<size_t>(sl0) * D + col + 1u] = c1[ns] * outer;
            }
            if (sl1 >= 0) {
                if (col + 0u < D) down_out[static_cast<size_t>(sl1) * D + col + 0u] = c2[ns] * outer;
                if (col + 1u < D) down_out[static_cast<size_t>(sl1) * D + col + 1u] = c3[ns] * outer;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Host launcher for Inkling-2 MoE (NVFP4 / MXFP8 / BF16, Law-7 0-ULP M<=16 & TC M>=17). */
static inline cudaError_t launch_ink2_moe_forward(
    const Ink2MoeProj& w13,
    const Ink2MoeProj& w2,
    const float* d_x,
    const float* d_router_logits,
    const float* d_router_bias,
    float*       d_out,
    Ink2MoeScratch& sc,
    uint32_t M, uint32_t E, uint32_t top_k,
    float route_scale, float gate_cap, float up_cap,
    bool force_exact_decode, bool enable_pdl, cudaStream_t stream,
    uint32_t* out_launches = nullptr)
{
    const uint32_t I = w13.N >> 1u;
    const uint32_t D = w2.N;
    if (!sc.ensure(M, top_k, I, D, E)) return cudaErrorMemoryAllocation;

    uint32_t nl = 0u;
    cudaError_t err = ink2_pdl_launch(
        stream, dim3(M), dim3(256u), 0u, enable_pdl,
        k_ink2_moe_router_pdl,
        d_router_logits, d_router_bias, sc.d_top_ids, sc.d_top_w,
        M, E, top_k, route_scale);
    if (err != cudaSuccess) return err;
    ++nl;

    const bool use_tc = (!force_exact_decode) && (M >= 17u) &&
                        ((w13.K & 31u) == 0u) && ((w2.K & 31u) == 0u);
    if (!use_tc) {
        if (M <= 16u) {
            err = ink2_pdl_launch(
                stream, dim3(1u), dim3(32u), 0u, enable_pdl,
                k_ink2_moe_dedup_m16_pdl,
                sc.d_top_ids, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, M, top_k);
            if (err != cudaSuccess) return err;
            ++nl;

            const uint32_t max_u = M * top_k;
            const dim3 g13_q((I + 3u) >> 2u, max_u);
            const dim3 g2_q ((D + 3u) >> 2u, max_u);
            const dim3 g13_b((I + 7u) >> 3u, max_u);
            const dim3 g2_b ((D + 7u) >> 3u, max_u);
            if (w13.codec == INK2_MOE_NVFP4) {
                err = ink2_pdl_launch(stream, g13_q, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_nvfp4_w13_situ_pdl, w13, d_x, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_act, top_k, gate_cap, up_cap);
            } else if (w13.codec == INK2_MOE_MXFP8) {
                err = ink2_pdl_launch(stream, g13_q, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_mxfp8_w13_situ_pdl, w13, d_x, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_act, top_k, gate_cap, up_cap);
            } else {
                err = ink2_pdl_launch(stream, g13_b, dim3(256u), 0u, enable_pdl,
                    k_ink2_moe_bf16_w13_situ_pdl, w13, d_x, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_act, top_k, gate_cap, up_cap);
            }
            if (err != cudaSuccess) return err;
            ++nl;

            if (w2.codec == INK2_MOE_NVFP4) {
                err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_nvfp4_w2_pdl, w2, sc.d_act, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_down_slots);
            } else if (w2.codec == INK2_MOE_MXFP8) {
                err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl,
                    k_ink2_moe_mxfp8_w2_pdl, w2, sc.d_act, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_down_slots);
            } else {
                err = ink2_pdl_launch(stream, g2_b, dim3(256u), 0u, enable_pdl,
                    k_ink2_moe_bf16_w2_pdl, w2, sc.d_act, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt,
                    sc.d_u_slots, sc.d_u_num, sc.d_down_slots);
            }
            if (err != cudaSuccess) return err;
            ++nl;
        } else {
            /* Exact decode fallback for M > 16 when force_exact_decode or odd K: chunk in slices of 16 */
            for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
                const uint32_t mc = (M - m0 < 16u) ? (M - m0) : 16u;
                err = ink2_pdl_launch(
                    stream, dim3(1u), dim3(32u), 0u, enable_pdl,
                    k_ink2_moe_dedup_m16_pdl,
                    sc.d_top_ids + static_cast<size_t>(m0) * top_k,
                    sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, mc, top_k);
                if (err != cudaSuccess) return err;
                const uint32_t max_u = mc * top_k;
                const dim3 g13_q((I + 3u) >> 2u, max_u);
                const dim3 g2_q ((D + 3u) >> 2u, max_u);
                const dim3 g13_b((I + 7u) >> 3u, max_u);
                const dim3 g2_b ((D + 7u) >> 3u, max_u);
                float* act_p  = sc.d_act        + static_cast<size_t>(m0) * top_k * I;
                float* down_p = sc.d_down_slots + static_cast<size_t>(m0) * top_k * D;
                const float* xp = d_x + static_cast<size_t>(m0) * w13.K;
                if (w13.codec == INK2_MOE_NVFP4)
                    err = ink2_pdl_launch(stream, g13_q, dim3(128u), 0u, enable_pdl, k_ink2_moe_nvfp4_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
                else if (w13.codec == INK2_MOE_MXFP8)
                    err = ink2_pdl_launch(stream, g13_q, dim3(128u), 0u, enable_pdl, k_ink2_moe_mxfp8_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
                else
                    err = ink2_pdl_launch(stream, g13_b, dim3(256u), 0u, enable_pdl, k_ink2_moe_bf16_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
                if (err != cudaSuccess) return err;
                if (w2.codec == INK2_MOE_NVFP4)
                    err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl, k_ink2_moe_nvfp4_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
                else if (w2.codec == INK2_MOE_MXFP8)
                    err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl, k_ink2_moe_mxfp8_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
                else
                    err = ink2_pdl_launch(stream, g2_b, dim3(256u), 0u, enable_pdl, k_ink2_moe_bf16_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
                if (err != cudaSuccess) return err;
                nl += 3u;
            }
        }
    } else {
        /* Expert-Grouped Blackwell BF16 TC Prefill */
        err = ink2_pdl_launch(
            stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_exp_counts, sc.d_exp_offs,
            sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, E);
        if (err != cudaSuccess) return err;
        ++nl;

        const uint32_t max_tiles = (M * top_k) / kInk2TcBM + E;
        const dim3 g13((w13.N + kInk2TcBN - 1u) / kInk2TcBN, max_tiles);
        const dim3 g2 ((D     + kInk2TcBN - 1u) / kInk2TcBN, max_tiles);

        if (w13.codec == INK2_MOE_NVFP4) {
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_NVFP4>,
                w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                sc.d_act, gate_cap, up_cap);
        } else if (w13.codec == INK2_MOE_MXFP8) {
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_MXFP8>,
                w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                sc.d_act, gate_cap, up_cap);
        } else {
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_BF16>,
                w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
                sc.d_act, gate_cap, up_cap);
        }
        if (err != cudaSuccess) return err;
        ++nl;

        if (w2.codec == INK2_MOE_NVFP4) {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w2_pdl<INK2_MOE_NVFP4>,
                w2, sc.d_act, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        } else if (w2.codec == INK2_MOE_MXFP8) {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w2_pdl<INK2_MOE_MXFP8>,
                w2, sc.d_act, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        } else {
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl,
                k_ink2_moe_tc_w2_pdl<INK2_MOE_BF16>,
                w2, sc.d_act, sc.d_sorted_slot,
                sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        }
        if (err != cudaSuccess) return err;
        ++nl;
    }

    err = ink2_pdl_launch(
        stream, dim3((D + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
        k_ink2_moe_weighted_reduce_pdl, sc.d_down_slots, sc.d_top_w, d_out, M, top_k, D);
    if (err != cudaSuccess) return err;
    ++nl;
    if (out_launches) *out_launches += nl;
    return cudaSuccess;
}

/* ============================================================================
 * SUITE 5: Native MTP / DSpark Drafter Kernels (`mtp.safetensors`:
 *          3-layer dense RoPE-1e6 transformer + RNN-Hidden Markov Head)
 * ============================================================================ */

/* Fuse 4 target taps [M, 4, D] with softmax weights alpha[0..3] + RMSNorm(dflare_norm).
 * Grid = M, Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_fuse_norm_pdl(
    const float* __restrict__ taps,   /* [M, 4, D] */
    const float* __restrict__ gamma,  /* [D] */
    float*       __restrict__ out,    /* [M, D] */
    float a0, float a1, float a2, float a3,
    uint32_t M, uint32_t D, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m < M && D > 0u) {
        const float* t0 = taps + (static_cast<size_t>(m) * 4ULL + 0u) * D;
        const float* t1 = taps + (static_cast<size_t>(m) * 4ULL + 1u) * D;
        const float* t2 = taps + (static_cast<size_t>(m) * 4ULL + 2u) * D;
        const float* t3 = taps + (static_cast<size_t>(m) * 4ULL + 3u) * D;
        float* dst = out + static_cast<size_t>(m) * D;
        float sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float v = fmaf(a0, t0[d], fmaf(a1, t1[d], fmaf(a2, t2[d], a3 * t3[d])));
            dst[d] = v;
            sq = fmaf(v, v, sq);
        }
        const float inv = rsqrtf(ink2_block_sum_256(sq) / static_cast<float>(D) + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            dst[d] = dst[d] * inv * __ldg(&gamma[d]);
        }
    }
    BE_PDL_TAIL();
}

/* Per-head RMSNorm + NeoX half-split RoPE (theta = 1e6, 0-stack be_sincosf_zerostack) + optional BF16 KV store.
 * Grid = dim3(H, M), Block = 128. */
__global__ __launch_bounds__(128, 4)
void k_ink2_mtp_head_norm_rope_pdl(
    float*         __restrict__ x,           /* [M, H, HD] in-place (if kv_bf16 == nullptr) or read */
    const float*   __restrict__ v_in,        /* nullable: [M, H, HD] for simultaneous V store */
    const float*   __restrict__ norm_w,      /* [HD] */
    __nv_bfloat16* __restrict__ k_kv_bf16,   /* nullable: [max_seq, H, HD] */
    __nv_bfloat16* __restrict__ v_kv_bf16,   /* nullable: [max_seq, H, HD] */
    uint32_t M, uint32_t H, uint32_t HD,
    uint32_t start_pos, uint32_t max_seq, float theta, float eps,
    const int32_t* __restrict__ d_start_pos)
{
    BE_PDL_ENTRY();
    __shared__ float s_wsum[4];
    __shared__ float s_n[kInk2MaxHeadDim];

    const uint32_t h    = blockIdx.x;
    const uint32_t m    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m < M && h < H && HD > 0u && HD <= kInk2MaxHeadDim && (HD & 1u) == 0u) {
        const uint32_t base_pos = (d_start_pos != nullptr) ? static_cast<uint32_t>(__ldg(d_start_pos)) : start_pos;
        const uint32_t pos = base_pos + m;
        float* xr = x + (static_cast<size_t>(m) * H + h) * HD;

        const float xv = (tid < HD) ? xr[tid] : 0.0f;
        const float ws = warp_reduce_sum(xv * xv);
        if (lane == 0u) s_wsum[warp] = ws;
        __syncthreads();
        const float tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        const float inv = rsqrtf(tot / static_cast<float>(HD) + eps);
        if (tid < HD) s_n[tid] = xv * inv * __ldg(&norm_w[tid]);
        __syncthreads();

        const uint32_t half = HD >> 1u;
        if (tid < half) {
            const float x0 = s_n[tid];
            const float x1 = s_n[tid + half];
            const float inv_freq = powf(theta, -2.0f * static_cast<float>(tid) / static_cast<float>(HD));
            float sv = 0.0f, cv = 1.0f;
            be_sincosf_zerostack(static_cast<float>(pos) * inv_freq, &sv, &cv);
            const float r0 = fmaf(x0, cv, -x1 * sv);
            const float r1 = fmaf(x1, cv,  x0 * sv);
            if (k_kv_bf16 != nullptr) {
                if (pos < max_seq) {
                    const size_t dst = (static_cast<size_t>(pos) * H + h) * HD;
                    k_kv_bf16[dst + tid]        = f32_to_bf16_rn_exact(r0);
                    k_kv_bf16[dst + tid + half] = f32_to_bf16_rn_exact(r1);
                    if (v_kv_bf16 != nullptr && v_in != nullptr) {
                        const float* vr = v_in + (static_cast<size_t>(m) * H + h) * HD;
                        v_kv_bf16[dst + tid]        = f32_to_bf16_rn_exact(vr[tid]);
                        v_kv_bf16[dst + tid + half] = f32_to_bf16_rn_exact(vr[tid + half]);
                    }
                }
            } else {
                xr[tid]        = r0;
                xr[tid + half] = r1;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Initialize 8-row MTP block: row 0 = anchor_emb_norm[D], rows 1..B-1 = mask_embed[D].
 * Grid = dim3(ceil(D / 256), B), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_init_block_pdl(
    const float* __restrict__ anchor_row, /* [D] */
    const float* __restrict__ mask_embed, /* [D] */
    float*       __restrict__ block_x,    /* [B, D] */
    uint32_t B, uint32_t D)
{
    BE_PDL_ENTRY();
    const uint32_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (b < B && d < D) {
        block_x[static_cast<size_t>(b) * D + d] = (b == 0u) ? anchor_row[d] : __ldg(&mask_embed[d]);
    }
    BE_PDL_TAIL();
}

/* Non-causal MTP Block Attention: B query rows attend to [first..ctx_len) context BF16 KV + [0..B) block FP32 KV.
 * Grid = dim3(H_q, B), Block = 128 (4 warps, HD <= 128). 100% GPU-resident! */
__global__ __launch_bounds__(128, 4)
void k_ink2_mtp_noncausal_attn_pdl(
    const float*         __restrict__ q_blk,    /* [B, H_q, HD] */
    const float*         __restrict__ k_blk,    /* [B, H_kv, HD] */
    const float*         __restrict__ v_blk,    /* [B, H_kv, HD] */
    const __nv_bfloat16* __restrict__ k_ctx,    /* [max_seq, H_kv, HD] */
    const __nv_bfloat16* __restrict__ v_ctx,    /* [max_seq, H_kv, HD] */
    float*               __restrict__ out_blk,  /* [B, H_q, HD] */
    uint32_t B, uint32_t H_q, uint32_t H_kv, uint32_t HD,
    uint32_t ctx_len, uint32_t window, float scale,
    const int32_t*       __restrict__ d_ctx_len)
{
    BE_PDL_ENTRY();
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];
    __shared__ float s_wo[4][kInk2MaxHeadDim];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t h    = blockIdx.x;
    const uint32_t b    = blockIdx.y;

    if (b < B && h < H_q && HD > 0u && HD <= kInk2MaxHeadDim) {
        const uint32_t C = (d_ctx_len != nullptr) ? static_cast<uint32_t>(__ldg(d_ctx_len)) : ctx_len;
        const uint32_t first = (window > 0u && C > window) ? (C - window) : 0u;
        const uint32_t n_ctx = (C > first) ? (C - first) : 0u;
        const uint32_t kv_tot = n_ctx + B;

        const uint32_t kvh = h / (H_q / H_kv);
        const float* qr = q_blk + (static_cast<size_t>(b) * H_q + h) * HD;
        const float q0 = (lane +  0u < HD) ? qr[lane +  0u] : 0.0f;
        const float q1 = (lane + 32u < HD) ? qr[lane + 32u] : 0.0f;
        const float q2 = (lane + 64u < HD) ? qr[lane + 64u] : 0.0f;
        const float q3 = (lane + 96u < HD) ? qr[lane + 96u] : 0.0f;

        float wm = -CUDART_INF_F;
        float wl = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (uint32_t idx = warp; idx < kv_tot; idx += 4u) {
            float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (idx < n_ctx) {
                const uint32_t pos = first + idx;
                const size_t off = (static_cast<size_t>(pos) * H_kv + kvh) * HD;
                const __nv_bfloat16* kp = k_ctx + off;
                const __nv_bfloat16* vp = v_ctx + off;
                if (lane +  0u < HD) { k0 = bf16_to_f32_exact(kp[lane +  0u]); v0 = bf16_to_f32_exact(vp[lane +  0u]); }
                if (lane + 32u < HD) { k1 = bf16_to_f32_exact(kp[lane + 32u]); v1 = bf16_to_f32_exact(vp[lane + 32u]); }
                if (lane + 64u < HD) { k2 = bf16_to_f32_exact(kp[lane + 64u]); v2 = bf16_to_f32_exact(vp[lane + 64u]); }
                if (lane + 96u < HD) { k3 = bf16_to_f32_exact(kp[lane + 96u]); v3 = bf16_to_f32_exact(vp[lane + 96u]); }
            } else {
                const uint32_t bi = idx - n_ctx;
                const size_t off = (static_cast<size_t>(bi) * H_kv + kvh) * HD;
                const float* kp = k_blk + off;
                const float* vp = v_blk + off;
                if (lane +  0u < HD) { k0 = kp[lane +  0u]; v0 = vp[lane +  0u]; }
                if (lane + 32u < HD) { k1 = kp[lane + 32u]; v1 = vp[lane + 32u]; }
                if (lane + 64u < HD) { k2 = kp[lane + 64u]; v2 = vp[lane + 64u]; }
                if (lane + 96u < HD) { k3 = kp[lane + 96u]; v3 = vp[lane + 96u]; }
            }
            const float sc = warp_reduce_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)))) * scale;
            const float mn = fmaxf(wm, sc);
            const float al = (wl > 0.0f) ? expf(wm - mn) : 0.0f;
            const float w  = expf(sc - mn);
            wl = fmaf(wl, al, w);
            o0 = fmaf(o0, al, w * v0);
            o1 = fmaf(o1, al, w * v1);
            o2 = fmaf(o2, al, w * v2);
            o3 = fmaf(o3, al, w * v3);
            wm = mn;
        }

        if (lane == 0u) { s_wm[warp] = wm; s_wl[warp] = wl; }
        if (lane +  0u < HD) s_wo[warp][lane +  0u] = o0;
        if (lane + 32u < HD) s_wo[warp][lane + 32u] = o1;
        if (lane + 64u < HD) s_wo[warp][lane + 64u] = o2;
        if (lane + 96u < HD) s_wo[warp][lane + 96u] = o3;
        __syncthreads();

        if (tid < HD) {
            float fm = -CUDART_INF_F, fl = 0.0f, fo = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const float l_w = s_wl[w];
                if (l_w > 0.0f) {
                    const float m_w = s_wm[w];
                    const float mn = fmaxf(fm, m_w);
                    const float a_f = (fl > 0.0f) ? expf(fm - mn) : 0.0f;
                    const float a_w = expf(m_w - mn);
                    fl = fmaf(fl, a_f, l_w * a_w);
                    fo = fmaf(fo, a_f, s_wo[w][tid] * a_w);
                    fm = mn;
                }
            }
            out_blk[(static_cast<size_t>(b) * H_q + h) * HD + tid] = (fl > 0.0f) ? (fo / fl) : 0.0f;
        }
    }
    BE_PDL_TAIL();
}

/* Dense SiLU MLP activation: out[i] = silu(gate[i]) * up[i]. Grid = ceil(n/256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_swiglu_pdl(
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

/* Markov RNN Step Input Builder (100% GPU-resident, zero host sync):
 *   input = concat(state[R], markov_w1[*d_prev_tok][R], hidden[(step+1)*D], f_rnn[D]) -> [2*R + 2*D]
 * Grid = ceil((2*R + 2*D) / 256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_markov_prep_pdl(
    const float*         __restrict__ state,      /* [R] */
    const __nv_bfloat16* __restrict__ markov_w1,  /* [V, R] BF16 */
    const int32_t*       __restrict__ d_prev_tok, /* [1] */
    const float*         __restrict__ hidden_row, /* [D] */
    const float*         __restrict__ f_rnn,      /* [D] */
    float*               __restrict__ rnn_in,     /* [2*R + 2*D] */
    uint32_t R, uint32_t D, uint32_t V)
{
    BE_PDL_ENTRY();
    const uint32_t tot = 2u * R + 2u * D;
    const uint32_t i   = blockIdx.x * 256u + threadIdx.x;
    if (i < tot) {
        float v = 0.0f;
        if (i < R) {
            v = state[i];
        } else if (i < 2u * R) {
            int32_t pt = __ldg(d_prev_tok);
            if (pt < 0) pt = 0;
            if (static_cast<uint32_t>(pt) >= V) pt = static_cast<int32_t>(V - 1u);
            v = bf16_to_f32_exact(markov_w1[static_cast<size_t>(pt) * R + (i - R)]);
        } else if (i < 2u * R + D) {
            v = hidden_row[i - 2u * R];
        } else {
            v = f_rnn[i - (2u * R + D)];
        }
        rnn_in[i] = v;
    }
    BE_PDL_TAIL();
}

/* Markov RNN GRU-style State Update + Latent:
 *   gate = sigmoid(raw[c]), cand = tanh(raw[R + c]),
 *   state[c] = gate * state[c] + (1 - gate) * cand,
 *   latent[c] = tanh(raw[2*R + c]).
 * Grid = ceil(R / 256), Block = 256. */
__global__ __launch_bounds__(256, 4)
void k_ink2_mtp_markov_gru_pdl(
    const float* __restrict__ raw,    /* [3*R] */
    float*       __restrict__ state,  /* [R] in-place */
    float*       __restrict__ latent, /* [R] */
    uint32_t R)
{
    BE_PDL_ENTRY();
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < R) {
        const float g    = sigmoid_f32(raw[c]);
        const float cand = tanhf(raw[R + c]);
        const float st   = state[c];
        state[c]  = fmaf(g, st, (1.0f - g) * cand);
        latent[c] = tanhf(raw[2u * R + c]);
    }
    BE_PDL_TAIL();
}

/* 1-thread GPU store: copies *d_argmax -> d_draft_out[step] and *d_prev_tok. */
__global__ __launch_bounds__(32, 1)
void k_ink2_mtp_store_draft_pdl(
    const int32_t* __restrict__ d_argmax,
    int32_t*       __restrict__ d_draft_out,
    int32_t*       __restrict__ d_prev_tok,
    uint32_t step)
{
    BE_PDL_ENTRY();
    if (threadIdx.x == 0u) {
        const int32_t tok = d_argmax[0];
        d_draft_out[step] = tok;
        d_prev_tok[0]     = tok;
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::inkling2

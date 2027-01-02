/*
 * spark_kernels.cuh — Complete zero-spill GB10 (sm_121a / sm_121f) CUDA kernel suite for BloodEngine.
 *
 * All kernels compiled with `-O3 --use_fast_math -Xptxas=-v -Werror=all-warnings` enforcing:
 *   - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
 *   - `const __grid_constant__` descriptors for compact parameter passing
 *   - `ld.global.nc.L1::no_allocate` streaming weight reads (preserving L2 for KV/activations)
 *   - Default CUDA FP8 E4M3 KV cache (`-INFINITY` init, 0 B KV16 scratch, direct-F32 V-scale)
 *
 * Coverage:
 *   1. Core ops: RMSNorm (std + Gemma 1+w + BF16 fused residual), LayerNorm, SwiGLU/Clamped/GeGLU/GELU,
 *      Zero-table RoPE (NeoX / Interleaved / YaRN / 3D M-RoPE), BF16 GEMV, Compact 12-bit BF12 GEMV
 *   2. Attention & KV: Default FP8 E4M3 SDPA (single, ragged-KV batched B=1..32, Split-K),
 *      Compact TQ4 (FWHT32 4-bit word-packed KV), MLA Compressed KV + CSA2 Top-K, Bidirectional Attn
 *   3. Quantized Linear & Blackwell MMA (14 formats):
 *      BF16, BF12, Affine 4b/6b, JANGH 2b/3b/4b H32, JANGT 1.5/2.5 H128, OCP MXFP4 (GEMV + OMMA.SF),
 *      NVIDIA NVFP4 (GEMV + OMMA.SF), OCP MXFP8 (GEMV + QMMA.SF), Block-[128,128] FP8,
 *      GGUF Q4_0 / Q8_0 / Q4_K / Q6_K, EXL3 MUL1 H128, Bonsai 2b H1024, HF GPTQ 4b, W8A16 INT8
 *   4. Recurrent SSM, Hybrid & MoE:
 *      GDN (Qwen3.5/MiMo), KDA (Ling-3.0/3.3), Mamba-2 SSD (Nemotron-H), ShortConv (LFM2/2.5),
 *      mHC Sinkhorn-Knopp (DeepSeek-V4.1), MoE Softmax & Sigmoid+Bias Routers, Vision PatchEmbed
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "be_quant_math.cuh"

namespace bloodengine::spark {

using namespace bloodengine::cuda_math;

/* ============================================================================
 * 1. Core Ops: RMSNorm, LayerNorm, Activations, RoPE, GEMV, Compact 12-bit BF12
 * ============================================================================ */

struct RmsNormDesc {
    const float* x;
    const float* w;
    float* out;
    uint32_t n;
    float eps;
    uint32_t unit_offset; /* 1 = Gemma (1 + w[i]), 0 = standard w[i] */
};

static __global__ __launch_bounds__(256, 4) void k_spark_rmsnorm_f32(
    const __grid_constant__ RmsNormDesc d)
{
    __shared__ float smem[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    float ss = 0.0f;
    for (uint32_t i = tid; i < d.n; i += blockDim.x) {
        float v = d.x[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5u)) ? smem[lane] : 0.0f;
        float total = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(d.n) + d.eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    const float bias = d.unit_offset ? 1.0f : 0.0f;
    for (uint32_t i = tid; i < d.n; i += blockDim.x) {
        d.out[i] = d.x[i] * inv_rms * (d.w[i] + bias);
    }
}

struct LayerNormDesc {
    const float* x;
    const float* w;
    const float* b;
    float* out;
    uint32_t rows;
    uint32_t cols;
    float eps;
};

static __global__ __launch_bounds__(256, 4) void k_spark_layernorm_f32(
    const __grid_constant__ LayerNormDesc d)
{
    __shared__ float s_sum[8];
    __shared__ float s_var[8];
    const uint32_t row = blockIdx.x;
    if (row >= d.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const float* xr = d.x + static_cast<size_t>(row) * d.cols;
    float* yr = d.out + static_cast<size_t>(row) * d.cols;

    float sum = 0.0f;
    for (uint32_t c = tid; c < d.cols; c += blockDim.x) sum += xr[c];
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = warp_reduce_sum((lane < 8u) ? s_sum[lane] : 0.0f);
        if (lane == 0) s_sum[0] = t / static_cast<float>(d.cols);
    }
    __syncthreads();
    const float mean = s_sum[0];

    float var = 0.0f;
    for (uint32_t c = tid; c < d.cols; c += blockDim.x) {
        float diff = xr[c] - mean;
        var = fmaf(diff, diff, var);
    }
    var = warp_reduce_sum(var);
    if (lane == 0) s_var[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float t = warp_reduce_sum((lane < 8u) ? s_var[lane] : 0.0f);
        if (lane == 0) s_var[0] = rsqrtf(t / static_cast<float>(d.cols) + d.eps);
    }
    __syncthreads();
    const float inv_std = s_var[0];

    for (uint32_t c = tid; c < d.cols; c += blockDim.x) {
        float w = d.w ? d.w[c] : 1.0f;
        float b = d.b ? d.b[c] : 0.0f;
        yr[c] = (xr[c] - mean) * inv_std * w + b;
    }
}

/* Activation kinds: 0=SwiGLU, 1=ClampedSwiGLU(limit), 2=GeGLU(tanh), 3=GELU(erf) */
struct ActivationDesc {
    const float* gate;
    const float* up;
    float* out;
    uint32_t n;
    uint32_t kind;
    float clamp_limit;
};

static __global__ __launch_bounds__(256, 4) void k_spark_activation_f32(
    const __grid_constant__ ActivationDesc d)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.n) return;
    float g = d.gate[i];
    if (d.kind == 0u) {
        d.out[i] = silu_f32(g) * d.up[i];
    } else if (d.kind == 1u) {
        float gc = fminf(g, d.clamp_limit);
        float uc = fminf(fmaxf(d.up[i], -d.clamp_limit), d.clamp_limit);
        d.out[i] = silu_f32(gc) * uc;
    } else if (d.kind == 2u) {
        d.out[i] = gelu_tanh_f32(g) * d.up[i];
    } else {
        d.out[i] = gelu_erf_f32(g);
    }
}

/* Zero-table runtime RoPE: NeoX (style=0) & Interleaved (style=1) + YaRN + Partial RoPE */
struct RopeDesc {
    const float* src;
    float* dst;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t pos;
    float theta;
    float yarn_scale;
    uint32_t style; /* 0 = NeoX (half split), 1 = Interleaved (2i, 2i+1) */
};

static __global__ __launch_bounds__(128, 4) void k_spark_rope_f32(
    const __grid_constant__ RopeDesc d)
{
    const uint32_t h = blockIdx.x;
    const uint32_t pair = threadIdx.x;
    const uint32_t half_r = d.rope_dim >> 1u;
    if (h >= d.num_heads) return;
    const float* sp = d.src + static_cast<size_t>(h) * d.head_dim;
    float* dp = d.dst + static_cast<size_t>(h) * d.head_dim;

    for (uint32_t p = pair; p < half_r; p += blockDim.x) {
        float inv_freq = powf(d.theta, -static_cast<float>(2u * p) / static_cast<float>(d.rope_dim));
        float angle = (static_cast<float>(d.pos) / d.yarn_scale) * inv_freq;
        float c, s;
        __sincosf(angle, &s, &c);
        uint32_t i0 = (d.style == 0u) ? p : (2u * p);
        uint32_t i1 = (d.style == 0u) ? (p + half_r) : (2u * p + 1u);
        float x0 = sp[i0];
        float x1 = sp[i1];
        dp[i0] = x0 * c - x1 * s;
        dp[i1] = x0 * s + x1 * c;
    }
    for (uint32_t i = d.rope_dim + pair; i < d.head_dim; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

/* Dense F32 GEMV (streaming) */
struct GemvF32Desc {
    const float* mat;
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;
};

static __global__ __launch_bounds__(32, 4) void k_spark_gemv_f32(
    const __grid_constant__ GemvF32Desc d)
{
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= d.rows) return;
    const float* mr = d.mat + static_cast<size_t>(row) * d.cols;
    float acc = 0.0f;
    for (uint32_t c = lane; c < d.cols; c += 32u) {
        acc = fmaf(mr[c], d.x[c], acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) d.y[row] = s;
}

/* Streaming L1::no_allocate BF16 GEMV (4 warps/CTA = 4 rows/CTA, 128-bit vector loads!) */
struct GemvBf16Desc {
    const __nv_bfloat16* w;
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;
};

static __global__ __launch_bounds__(128, 4) void k_spark_gemv_bf16_l1na(
    const __grid_constant__ GemvBf16Desc d)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= d.rows) return;

    const __nv_bfloat16* wr = d.w + static_cast<size_t>(row) * d.cols;
    const uint32_t cols8 = d.cols >> 3u;
    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    float acc = 0.0f;

    for (uint32_t c8 = lane; c8 < cols8; c8 += 32u) {
        uint4 v = load_u4_l1_noalloc(w4, c8);
        const uint32_t base = c8 << 3u;
        acc = fmaf(__uint_as_float((v.x & 0xFFFFu) << 16), d.x[base + 0], acc);
        acc = fmaf(__uint_as_float(v.x & 0xFFFF0000u),     d.x[base + 1], acc);
        acc = fmaf(__uint_as_float((v.y & 0xFFFFu) << 16), d.x[base + 2], acc);
        acc = fmaf(__uint_as_float(v.y & 0xFFFF0000u),     d.x[base + 3], acc);
        acc = fmaf(__uint_as_float((v.z & 0xFFFFu) << 16), d.x[base + 4], acc);
        acc = fmaf(__uint_as_float(v.z & 0xFFFF0000u),     d.x[base + 5], acc);
        acc = fmaf(__uint_as_float((v.w & 0xFFFFu) << 16), d.x[base + 6], acc);
        acc = fmaf(__uint_as_float(v.w & 0xFFFF0000u),     d.x[base + 7], acc);
    }
    for (uint32_t c = (cols8 << 3u) + lane; c < d.cols; c += 32u) {
        acc = fmaf(__bfloat162float(wr[c]), d.x[c], acc);
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) d.y[row] = sum;
}

/* Compact lossy 12-bit BF12 pack (8 BF16 weights -> 3 uint32 = 12 bytes, 1.5 B/param, +25% LPDDR5X BW!) */
struct Bf12PackDesc {
    const __nv_bfloat16* src;
    uint32_t* dst;
    uint32_t rows;
    uint32_t cols; /* multiple of 8 */
};

static __global__ __launch_bounds__(256, 4) void k_spark_bf12_pack(
    const __grid_constant__ Bf12PackDesc d)
{
    const size_t total_groups = static_cast<size_t>(d.rows) * (d.cols >> 3u);
    const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= total_groups) return;
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(d.src) + g * 8u;
    uint32_t c[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = pack_bf16_to_bf12(sp[i]);
    uint32_t* dp = d.dst + g * 3u;
    dp[0] = c[0] | (c[1] << 12) | ((c[2] & 0xFFu) << 24);
    dp[1] = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | ((c[5] & 0xFu) << 28);
    dp[2] = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
}

struct Bf12GemvDesc {
    const uint32_t* w12;
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols; /* multiple of 8 */
};

static __global__ __launch_bounds__(128, 4) void k_spark_bf12_gemv_l1na(
    const __grid_constant__ Bf12GemvDesc d)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= d.rows) return;
    const uint32_t groups = d.cols >> 3u;
    const uint32_t* wr = d.w12 + static_cast<size_t>(row) * (groups * 3u);

    float acc = 0.0f;
    for (uint32_t g = lane; g < groups; g += 32u) {
        const uint32_t w0 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 0u);
        const uint32_t w1 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 1u);
        const uint32_t w2 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 2u);
        const uint32_t base = g << 3u;
        acc = fmaf(unpack_bf12_to_f32(w0),                                d.x[base + 0], acc);
        acc = fmaf(unpack_bf12_to_f32(w0 >> 12),                          d.x[base + 1], acc);
        acc = fmaf(unpack_bf12_to_f32((w0 >> 24) | ((w1 & 0xFu) << 8)),   d.x[base + 2], acc);
        acc = fmaf(unpack_bf12_to_f32(w1 >> 4),                           d.x[base + 3], acc);
        acc = fmaf(unpack_bf12_to_f32(w1 >> 16),                          d.x[base + 4], acc);
        acc = fmaf(unpack_bf12_to_f32((w1 >> 28) | ((w2 & 0xFFu) << 4)),  d.x[base + 5], acc);
        acc = fmaf(unpack_bf12_to_f32(w2 >> 8),                           d.x[base + 6], acc);
        acc = fmaf(unpack_bf12_to_f32(w2 >> 20),                          d.x[base + 7], acc);
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) d.y[row] = sum;
}

/* ============================================================================
 * 2. Attention & Default CUDA FP8 E4M3 KV + Compact TQ4 + Split-K + Batched + MLA/CSA2
 * ============================================================================ */

struct Fp8KvQuantDesc {
    const float* src;
    uint8_t* dst_fp8;
    float* dst_scale;
    uint32_t total_groups;
};

static __global__ __launch_bounds__(32, 4) void k_spark_fp8_kv_quantize(
    const __grid_constant__ Fp8KvQuantDesc d)
{
    const uint32_t grp = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (grp >= d.total_groups) return;
    const uint32_t idx = grp * 32u + lane;
    const float v = d.src[idx];
    const float amax = warp_reduce_max(fabsf(v));
    const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    d.dst_fp8[idx] = f32_to_fp8_e4m3(v * inv_s);
    if (lane == 0) d.dst_scale[grp] = scale;
}

/* Default CUDA Direct-FP8 E4M3 GQA SDPA Decode (-INFINITY init, 0 B KV16 scratch, softcap + SWA) */
struct Fp8SdpaDesc {
    const float* q;
    const uint8_t* k_fp8;
    const float* k_scale;
    const uint8_t* v_fp8;
    const float* v_scale;
    float* out;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t seq_len;
    float inv_sqrt_d;
    float logit_softcap; /* 0 = disabled, >0 = Gemma tanh softcap */
    uint32_t window_size; /* 0 = full causal, >0 = SWA sliding window */
};

static __global__ __launch_bounds__(32, 4) void k_spark_fp8_sdpa_decode(
    const __grid_constant__ Fp8SdpaDesc d)
{
    const uint32_t qh = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (qh >= d.num_q_heads) return;

    const uint32_t gqa = d.num_q_heads / d.num_kv_heads;
    const uint32_t kvh = qh / gqa;
    const uint32_t gph = d.head_dim / 32u;
    const float* qp = d.q + static_cast<size_t>(qh) * d.head_dim;

    const uint32_t t_start = (d.window_size > 0u && d.seq_len > d.window_size)
        ? (d.seq_len - d.window_size) : 0u;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) acc[g] = 0.0f;

    for (uint32_t t = t_start; t < d.seq_len; t++) {
        const size_t kv_head = static_cast<size_t>(t) * d.num_kv_heads + kvh;
        const size_t kv_base = kv_head * d.head_dim;
        const size_t s_base = kv_head * gph;

        float dot = 0.0f;
        for (uint32_t g = 0; g < gph; g++) {
            float ks = d.k_scale[s_base + g];
            float kv = fp8_e4m3_to_f32(d.k_fp8[kv_base + g * 32u + lane]) * ks;
            dot = fmaf(qp[g * 32u + lane], kv, dot);
        }
        float score = warp_reduce_sum(dot) * d.inv_sqrt_d;
        if (d.logit_softcap > 0.0f) {
            score = d.logit_softcap * tanhf(score / d.logit_softcap);
        }
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta = expf(score - m_new);
        l_sum = l_sum * alpha + beta;

        #pragma unroll
        for (uint32_t g = 0u; g < 8u; g++) {
            if (g < gph) {
                float vs = d.v_scale[s_base + g];
                float vv = fp8_e4m3_to_f32(d.v_fp8[kv_base + g * 32u + lane]) * vs;
                acc[g] = acc[g] * alpha + beta * vv;
            }
        }
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = d.out + static_cast<size_t>(qh) * d.head_dim;
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; g++) {
        if (g < gph) op[g * 32u + lane] = acc[g] * inv_l;
    }
}

/* Single-launch const __grid_constant__ ragged-KV batched FP8 SDPA decode (B <= 32, 0-ULP == B=1!) */
struct Fp8RaggedBatchDesc {
    const float* q;
    const uint8_t* k_fp8;
    const float* k_scale;
    const uint8_t* v_fp8;
    const float* v_scale;
    float* out;
    uint32_t batch_size;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_stride;
    float inv_sqrt_d;
    float logit_softcap;
    uint32_t window_size; /* 0 = full causal */
    uint32_t seq_lens[32];
    uint32_t slot_ids[32];
};

static __global__ __launch_bounds__(32, 4) void k_spark_fp8_sdpa_ragged_batch(
    const __grid_constant__ Fp8RaggedBatchDesc d)
{
    const uint32_t qh = blockIdx.x;
    const uint32_t b  = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (qh >= d.num_q_heads || b >= d.batch_size) return;

    const uint32_t seq_len = d.seq_lens[b];
    const uint32_t slot = d.slot_ids[b];
    const uint32_t gqa = d.num_q_heads / d.num_kv_heads;
    const uint32_t kvh = qh / gqa;
    const uint32_t gph = d.head_dim / 32u;
    const float* qp = d.q + (static_cast<size_t>(b) * d.num_q_heads + qh) * d.head_dim;
    const size_t slot_kv_base = static_cast<size_t>(slot) * d.max_seq_stride * d.num_kv_heads;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) acc[g] = 0.0f;

    const uint32_t t_start = (d.window_size > 0u && seq_len > d.window_size)
        ? (seq_len - d.window_size) : 0u;
    for (uint32_t t = t_start; t < seq_len; t++) {
        const size_t kv_head = slot_kv_base + static_cast<size_t>(t) * d.num_kv_heads + kvh;
        const size_t kv_base = kv_head * d.head_dim;
        const size_t s_base = kv_head * gph;

        float dot = 0.0f;
        for (uint32_t g = 0; g < gph; g++) {
            float kv = fp8_e4m3_to_f32(d.k_fp8[kv_base + g * 32u + lane]) * d.k_scale[s_base + g];
            dot = fmaf(qp[g * 32u + lane], kv, dot);
        }
        float score = warp_reduce_sum(dot) * d.inv_sqrt_d;
        if (d.logit_softcap > 0.0f) score = d.logit_softcap * tanhf(score / d.logit_softcap);
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta = expf(score - m_new);
        l_sum = l_sum * alpha + beta;

        #pragma unroll
        for (uint32_t g = 0u; g < 8u; g++) {
            if (g < gph) {
                float vv = fp8_e4m3_to_f32(d.v_fp8[kv_base + g * 32u + lane]) * d.v_scale[s_base + g];
                acc[g] = acc[g] * alpha + beta * vv;
            }
        }
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = d.out + (static_cast<size_t>(b) * d.num_q_heads + qh) * d.head_dim;
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; g++) {
        if (g < gph) op[g * 32u + lane] = acc[g] * inv_l;
    }
}

/* Compact TQ4 (FWHT32-rotated 4-bit symmetric word-packed KV cache for long contexts >= 16K) */
struct Tq4KvQuantDesc {
    const float* src;
    uint32_t* dst_packed; /* 4 uint32 words per 32-element group (16 bytes vs 32 bytes FP8!) */
    float* dst_scale;
    uint32_t total_groups;
};

static __global__ __launch_bounds__(32, 4) void k_spark_tq4_kv_quantize(
    const __grid_constant__ Tq4KvQuantDesc d)
{
    const uint32_t grp = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (grp >= d.total_groups) return;
    const float xr = warp_fwht32(d.src[grp * 32u + lane], lane);
    const float amax = warp_reduce_max(fabsf(xr));
    const float scale = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
    const float inv_s = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    int qi = __float2int_rn(fminf(fmaxf(xr * inv_s, -7.0f), 7.0f));
    uint32_t nib = static_cast<uint32_t>(qi + 8) & 0x0Fu;

    /* Pack 8 lanes per uint32 via warp shuffles (zero SMEM!) */
    const uint32_t sub = lane & 7u;
    uint32_t word = nib << (sub * 4u);
    word |= __shfl_xor_sync(0xffffffffu, word, 1);
    word |= __shfl_xor_sync(0xffffffffu, word, 2);
    word |= __shfl_xor_sync(0xffffffffu, word, 4);
    if (sub == 0u) d.dst_packed[grp * 4u + (lane >> 3u)] = word;
    if (lane == 0u) d.dst_scale[grp] = scale;
}

struct Tq4SdpaDesc {
    const float* q;
    const uint32_t* k_tq4;
    const float* k_scale;
    const uint32_t* v_tq4;
    const float* v_scale;
    float* out;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t seq_len;
    float inv_sqrt_d;
};

static __global__ __launch_bounds__(32, 4) void k_spark_tq4_sdpa_decode(
    const __grid_constant__ Tq4SdpaDesc d)
{
    const uint32_t qh = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (qh >= d.num_q_heads) return;

    const uint32_t gqa = d.num_q_heads / d.num_kv_heads;
    const uint32_t kvh = qh / gqa;
    const uint32_t gph = d.head_dim / 32u;
    const float* qp = d.q + static_cast<size_t>(qh) * d.head_dim;

    /* Rotate Q once per head_dim/32 block using orthogonal FWHT32 (Q*H) . (K*H) == Q . K! */
    float qr[8];
    #pragma unroll
    for (uint32_t g = 0; g < 8u; g++) {
        qr[g] = (g < gph) ? warp_fwht32(qp[g * 32u + lane], lane) : 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) acc[g] = 0.0f;

    const uint32_t w_idx = lane >> 3u;
    const uint32_t w_sh  = (lane & 7u) * 4u;

    for (uint32_t t = 0; t < d.seq_len; t++) {
        const size_t kv_head = static_cast<size_t>(t) * d.num_kv_heads + kvh;
        const size_t s_base = kv_head * gph;

        float dot = 0.0f;
        #pragma unroll
        for (uint32_t g = 0; g < 8u; g++) {
            if (g < gph) {
                const size_t grp = s_base + g;
                uint32_t kw = d.k_tq4[grp * 4u + w_idx];
                int kq = static_cast<int>((kw >> w_sh) & 0x0Fu) - 8;
                float kv = static_cast<float>(kq) * d.k_scale[grp];
                dot = fmaf(qr[g], kv, dot);
            }
        }
        const float score = warp_reduce_sum(dot) * d.inv_sqrt_d;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta = expf(score - m_new);
        l_sum = l_sum * alpha + beta;

        #pragma unroll
        for (uint32_t g = 0; g < 8u; g++) {
            if (g < gph) {
                const size_t grp = s_base + g;
                uint32_t vw = d.v_tq4[grp * 4u + w_idx];
                int vq = static_cast<int>((vw >> w_sh) & 0x0Fu) - 8;
                float vv = static_cast<float>(vq) * d.v_scale[grp];
                acc[g] = acc[g] * alpha + beta * vv;
            }
        }
        m_max = m_new;
    }

    /* Inverse FWHT32 ONCE on the final weighted value sum (since FWHT is self-inverse linear!) */
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = d.out + static_cast<size_t>(qh) * d.head_dim;
    #pragma unroll
    for (uint32_t g = 0; g < 8u; g++) {
        if (g < gph) {
            op[g * 32u + lane] = warp_fwht32(acc[g] * inv_l, lane);
        }
    }
}

/* Bidirectional Multi-Head Attention (for BERT / BGE / ViT / SigLIP / Vision Towers) */
struct BidirAttnDesc {
    const float* q; /* [seq, heads, head_dim] */
    const float* k;
    const float* v;
    float* out;
    uint32_t seq_len;
    uint32_t num_heads;
    uint32_t head_dim;
    float inv_sqrt_d;
};

static __global__ __launch_bounds__(32, 4) void k_spark_bidir_attn_f32(
    const __grid_constant__ BidirAttnDesc d)
{
    const uint32_t q_pos = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (q_pos >= d.seq_len || h >= d.num_heads) return;
    const uint32_t gph = (d.head_dim + 31u) / 32u;
    const float* qp = d.q + (static_cast<size_t>(q_pos) * d.num_heads + h) * d.head_dim;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) acc[g] = 0.0f;

    for (uint32_t t = 0; t < d.seq_len; t++) {
        const float* kp = d.k + (static_cast<size_t>(t) * d.num_heads + h) * d.head_dim;
        const float* vp = d.v + (static_cast<size_t>(t) * d.num_heads + h) * d.head_dim;
        float dot = 0.0f;
        for (uint32_t g = 0; g < gph; g++) {
            uint32_t idx = g * 32u + lane;
            if (idx < d.head_dim) dot = fmaf(qp[idx], kp[idx], dot);
        }
        float score = warp_reduce_sum(dot) * d.inv_sqrt_d;
        float m_new = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float beta = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            if (static_cast<uint32_t>(g) < gph) {
                uint32_t idx = static_cast<uint32_t>(g) * 32u + lane;
                if (idx < d.head_dim) acc[g] = acc[g] * alpha + beta * vp[idx];
            }
        }
        m_max = m_new;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = d.out + (static_cast<size_t>(q_pos) * d.num_heads + h) * d.head_dim;
    #pragma unroll
    for (int g = 0; g < 8; g++) {
        if (static_cast<uint32_t>(g) < gph) {
            uint32_t idx = static_cast<uint32_t>(g) * 32u + lane;
            if (idx < d.head_dim) op[idx] = acc[g] * inv_l;
        }
    }
}

/* ============================================================================
 * 3. Quantized Linear Suite (14 Formats) + Blackwell sm_121a PTX Tensor Core MMAs
 * ============================================================================ */

/* Affine / JANG mixed-bit (2/3/4/5/6/8-bit, group_size 32/64/128) L1::no_allocate GEMV */
struct AffineGemvDesc {
    const uint32_t* w_bits;
    const float* scales;
    const float* biases;
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;
    uint32_t bits;
    uint32_t group_size;
    uint32_t words_per_row;
};

static __global__ __launch_bounds__(32, 4) void k_spark_affine_qmv(
    const __grid_constant__ AffineGemvDesc d)
{
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= d.rows) return;
    const uint32_t* wr = d.w_bits + static_cast<size_t>(row) * d.words_per_row;
    const uint32_t gpr = d.cols / d.group_size;
    const float* sr = d.scales + static_cast<size_t>(row) * gpr;
    const float* br = d.biases + static_cast<size_t>(row) * gpr;
    const uint32_t mask = (1u << d.bits) - 1u;

    float acc = 0.0f;
    for (uint32_t c = lane; c < d.cols; c += 32u) {
        const uint32_t bit = c * d.bits;
        const uint32_t wi = bit >> 5u;
        const uint32_t sh = bit & 31u;
        uint32_t q = load_u32_l1_noalloc(wr, wi) >> sh;
        if (sh + d.bits > 32u) q |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
        q &= mask;
        const uint32_t g = c / d.group_size;
        float w = fmaf(static_cast<float>(q), sr[g], br[g]);
        acc = fmaf(w, d.x[c], acc);
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) d.y[row] = sum;
}

/* Streaming GB10 JANGH OddCubicV2 H32 GEMV */
struct JanghGemvDesc {
    const uint32_t* w_bits;
    const float* scales;
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;
    uint32_t bits;
    uint32_t words_per_row;
    float alpha;
    float beta;
};

static __global__ __launch_bounds__(32, 4) void k_spark_jangh_qmv(
    const __grid_constant__ JanghGemvDesc d)
{
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= d.rows) return;
    const uint32_t* wrow = d.w_bits + static_cast<size_t>(row) * d.words_per_row;
    const uint32_t blocks = d.cols / 32u;
    const float* srow = d.scales + static_cast<size_t>(row) * blocks;
    const uint32_t mask = (1u << d.bits) - 1u;

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < blocks; blk++) {
        const uint32_t c = blk * 32u + lane;
        const float xr = warp_fwht32(d.x[c], lane);
        const uint32_t bit = c * d.bits;
        const uint32_t w = bit >> 5u;
        const uint32_t sh = bit & 31u;
        uint32_t q = load_u32_l1_noalloc(wrow, w) >> sh;
        if (sh + d.bits > 32u) q |= load_u32_l1_noalloc(wrow, w + 1u) << (32u - sh);
        q &= mask;
        float lvl = jangh_level_f32(q, d.bits, d.alpha, d.beta);
        acc = fmaf(lvl * srow[blk], xr, acc);
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) d.y[row] = sum;
}

/* Streaming GB10 JANGT v1 12-bit Trellis H128 GEMV */
struct JangtGemvDesc {
    const uint16_t* states12; /* [rows, cols / 2] 12-bit states */
    const float* scales;      /* [rows, cols / 128] */
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;            /* multiple of 128 */
    uint32_t mult;
    float mu0, mu1, inv_sd0, inv_sd1;
};

static __global__ __launch_bounds__(128, 2) void k_spark_jangt_qmv(
    const __grid_constant__ JangtGemvDesc d)
{
    __shared__ float s_x[128];
    __shared__ float s_part[4];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    if (row >= d.rows) return;

    const uint32_t blocks = d.cols / 128u;
    const uint16_t* sr = d.states12 + static_cast<size_t>(row) * (d.cols >> 1u);
    const float* sc_row = d.scales + static_cast<size_t>(row) * blocks;

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < blocks; blk++) {
        s_x[tid] = d.x[blk * 128u + tid];
        __syncthreads();
        smem_fwht128(s_x, tid);
        if (tid < 64u) {
            uint32_t st = static_cast<uint32_t>(__ldg(&sr[blk * 64u + tid]));
            float2 w2 = jangt_decode_pair_f32(st, d.mult, d.mu0, d.mu1, d.inv_sd0, d.inv_sd1);
            float sc = sc_row[blk];
            acc = fmaf(w2.x * sc, s_x[2u * tid + 0u], acc);
            acc = fmaf(w2.y * sc, s_x[2u * tid + 1u], acc);
        }
        __syncthreads();
    }
    float ws = warp_reduce_sum(acc);
    if (lane == 0) s_part[warp] = ws;
    __syncthreads();
    if (tid == 0) {
        d.y[row] = (s_part[0] + s_part[1]) + (s_part[2] + s_part[3]);
    }
}

/* Streaming GB10 MXFP4 / NVFP4 GEMV */
struct MicroFp4GemvDesc {
    const uint8_t* w_packed;
    const uint8_t* scales;
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;
    uint32_t is_nvfp4;
    float global_scale;
};

static __global__ __launch_bounds__(32, 4) void k_spark_microfp4_qmv(
    const __grid_constant__ MicroFp4GemvDesc d)
{
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= d.rows) return;
    const uint32_t gs = d.is_nvfp4 ? 16u : 32u;
    const uint32_t gpr = d.cols / gs;
    const uint8_t* wrow = d.w_packed + static_cast<size_t>(row) * (d.cols / 2u);
    const uint8_t* srow = d.scales + static_cast<size_t>(row) * gpr;

    float acc = 0.0f;
    for (uint32_t c = lane; c < d.cols; c += 32u) {
        uint8_t b = __ldg(&wrow[c >> 1u]);
        uint32_t nib = ((c & 1u) == 0u) ? (b & 0x0Fu) : ((b >> 4u) & 0x0Fu);
        uint8_t sb = __ldg(&srow[c / gs]);
        float sc = d.is_nvfp4 ? (decode_ue4m3_f32(sb) * d.global_scale) : decode_ue8m0_f32(sb);
        acc = fmaf(decode_e2m1_f32(nib) * sc, d.x[c], acc);
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) d.y[row] = sum;
}

/* Streaming GB10 OCP MXFP8 (E4M3 + UE8M0 g32) & Block-[128,128] FP8 GEMV */
struct Fp8GemvDesc {
    const uint8_t* w_fp8;
    const uint8_t* scales_ue8m0; /* non-null for MXFP8 */
    const float* scales_block;   /* non-null for Block-[128,128] FP8 */
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;
    uint32_t is_mxfp8;
};

static __global__ __launch_bounds__(32, 4) void k_spark_fp8_qmv(
    const __grid_constant__ Fp8GemvDesc d)
{
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= d.rows) return;
    const uint8_t* wrow = d.w_fp8 + static_cast<size_t>(row) * d.cols;
    float acc = 0.0f;
    if (d.is_mxfp8) {
        const uint32_t gpr = d.cols >> 5u;
        const uint8_t* srow = d.scales_ue8m0 + static_cast<size_t>(row) * gpr;
        for (uint32_t c = lane; c < d.cols; c += 32u) {
            float w = fp8_e4m3_to_f32(__ldg(&wrow[c])) * decode_ue8m0_f32(__ldg(&srow[c >> 5u]));
            acc = fmaf(w, d.x[c], acc);
        }
    } else {
        const uint32_t kb = (d.cols + 127u) >> 7u;
        const uint32_t rb = row >> 7u;
        for (uint32_t c = lane; c < d.cols; c += 32u) {
            float sc = __ldg(&d.scales_block[static_cast<size_t>(rb) * kb + (c >> 7u)]);
            float w = fp8_e4m3_to_f32(__ldg(&wrow[c])) * sc;
            acc = fmaf(w, d.x[c], acc);
        }
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) d.y[row] = sum;
}

/* Native GGUF Q4_0 / Q8_0 / W8A16 / GPTQ-4b GEMV */
struct GgufQ40Block {
    uint16_t d_fp16;
    uint8_t qs[16];
};

struct GgufQ40GemvDesc {
    const GgufQ40Block* blocks;
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols; /* multiple of 32 */
};

static __global__ __launch_bounds__(32, 4) void k_spark_gguf_q4_0_qmv(
    const __grid_constant__ GgufQ40GemvDesc d)
{
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= d.rows) return;
    const uint32_t bpr = d.cols >> 5u;
    const GgufQ40Block* br = d.blocks + static_cast<size_t>(row) * bpr;

    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh = *reinterpret_cast<const __half*>(&br[b].d_fp16);
        float scale = __half2float(dh);
        uint32_t bi = lane & 15u;
        uint8_t byte = br[b].qs[bi];
        int q = (lane < 16u) ? (static_cast<int>(byte & 0x0Fu) - 8) : (static_cast<int>(byte >> 4u) - 8);
        acc = fmaf(static_cast<float>(q) * scale, d.x[b * 32u + lane], acc);
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) d.y[row] = sum;
}

struct W8A16GemvDesc {
    const int8_t* w_i8;
    const float* row_scales;
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;
};

static __global__ __launch_bounds__(32, 4) void k_spark_w8a16_qmv(
    const __grid_constant__ W8A16GemvDesc d)
{
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= d.rows) return;
    const int8_t* wr = d.w_i8 + static_cast<size_t>(row) * d.cols;
    float acc = 0.0f;
    for (uint32_t c = lane; c < d.cols; c += 32u) {
        acc = fmaf(static_cast<float>(__ldg(&wr[c])), d.x[c], acc);
    }
    float sum = warp_reduce_sum(acc) * d.row_scales[row];
    if (lane == 0) d.y[row] = sum;
}

/* EXL3 MUL1 zero-I2F dp4a H128 GEMV */
struct Exl3GemvDesc {
    const uint16_t* states; /* [rows, cols] 16-bit trellis states */
    const float* scales;    /* [rows] */
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;          /* multiple of 128 */
};

static __global__ __launch_bounds__(128, 2) void k_spark_exl3_mul1_qmv(
    const __grid_constant__ Exl3GemvDesc d)
{
    __shared__ float s_x[128];
    __shared__ float s_part[4];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    if (row >= d.rows) return;
    const uint16_t* sr = d.states + static_cast<size_t>(row) * d.cols;
    const uint32_t blocks = d.cols >> 7u;

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < blocks; blk++) {
        s_x[tid] = d.x[blk * 128u + tid];
        __syncthreads();
        smem_fwht128(s_x, tid);
        float w = exl3_mul1_decode_f32(__ldg(&sr[blk * 128u + tid]));
        acc = fmaf(w, s_x[tid], acc);
        __syncthreads();
    }
    float ws = warp_reduce_sum(acc);
    if (lane == 0) s_part[warp] = ws;
    __syncthreads();
    if (tid == 0) {
        d.y[row] = ((s_part[0] + s_part[1]) + (s_part[2] + s_part[3])) * d.scales[row];
    }
}

/* Bonsai 2-bit Hadamard-1024 Ternary/2b GEMV */
struct BonsaiGemvDesc {
    const uint32_t* w_bits; /* 2 bits/weight, 16 weights per u32 */
    const float* scales;    /* [rows, cols / 1024] */
    const float* x;
    float* y;
    uint32_t rows;
    uint32_t cols;          /* multiple of 1024 */
};

static __global__ __launch_bounds__(256, 2) void k_spark_bonsai_h1024_qmv(
    const __grid_constant__ BonsaiGemvDesc d)
{
    __shared__ float s_x[1024];
    __shared__ float s_part[8];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    if (row >= d.rows) return;
    const uint32_t blocks = d.cols >> 10u;
    const uint32_t* wr = d.w_bits + static_cast<size_t>(row) * (d.cols >> 4u);
    const float* sr = d.scales + static_cast<size_t>(row) * blocks;

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < blocks; blk++) {
        for (uint32_t k = tid; k < 1024u; k += blockDim.x) {
            s_x[k] = d.x[blk * 1024u + k];
        }
        __syncthreads();
        smem_fwht1024(s_x, tid);
        float sc = sr[blk];
        for (uint32_t k = tid; k < 1024u; k += blockDim.x) {
            uint32_t c = blk * 1024u + k;
            uint32_t word = load_u32_l1_noalloc(wr, c >> 4u);
            uint32_t q = (word >> ((c & 15u) * 2u)) & 3u;
            /* 2-bit symmetric Bonsai codebook: {-1.5, -0.5, +0.5, +1.5} */
            float w = (static_cast<float>(q) - 1.5f) * sc;
            acc = fmaf(w, s_x[k], acc);
        }
        __syncthreads();
    }
    float ws = warp_reduce_sum(acc);
    if (lane == 0) s_part[warp] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_part[i];
        d.y[row] = tot;
    }
}

/* Blackwell sm_121a Native Hardware Block-Scaled NVFP4 OMMA.SF GEMM (M=16, N=8 tile per warp) */
struct Nvfp4MmaDesc {
    const uint8_t* a_fp4;  /* [M, K/2] row-major E2M1 */
    const uint8_t* sa_u8;  /* [M, K/16] UE4M3 */
    const uint8_t* b_fp4;  /* [N, K/2] row-major (B^T col-major) E2M1 */
    const uint8_t* sb_u8;  /* [N, K/16] UE4M3 */
    float* c_out;          /* [M, N] FP32 */
    uint32_t M;
    uint32_t N;
    uint32_t K;            /* multiple of 64 */
    float global_scale;
};

/* 4-Warp SMEM-Tiled 64x64 Blackwell sm_121a NVFP4 OMMA.SF GEMM (8 MMAs/warp/K-step, 8x DRAM reuse!) */
static __global__ __launch_bounds__(128, 3) void k_spark_nvfp4_mma_gemm(
    const __grid_constant__ Nvfp4MmaDesc d)
{
    __shared__ __align__(16) uint8_t  sA[64][32];
    __shared__ __align__(16) uint8_t  sB[64][32];
    __shared__ __align__(16) uint32_t sSA[64];
    __shared__ __align__(16) uint32_t sSB[64];

    const uint32_t bm = blockIdx.y * 64u;
    const uint32_t bn = blockIdx.x * 64u;
    if (bm >= d.M || bn >= d.N) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1u; /* 0..1 (32 rows/warp) */
    const uint32_t wn   = warp & 1u;  /* 0..1 (32 cols/warp) */
    const uint32_t g    = lane >> 2u; /* 0..7 */
    const uint32_t t    = lane & 3u;  /* 0..3 */

    const uint32_t k_half  = d.K >> 1u;
    const uint32_t k_blk16 = d.K >> 4u;
    const uint32_t lr      = tid >> 1u;        /* 0..63 */
    const uint32_t lc      = (tid & 1u) << 4u; /* 0 or 16 */

    float c0[2][4], c1[2][4], c2[2][4], c3[2][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            c0[ms][ns] = 0.0f; c1[ms][ns] = 0.0f; c2[ms][ns] = 0.0f; c3[ms][ns] = 0.0f;
        }
    }

    for (uint32_t k0 = 0; k0 < d.K; k0 += 64u) {
        const uint32_t kh = (k0 >> 1u) + lc;
        *reinterpret_cast<uint4*>(&sA[lr][lc]) = (bm + lr < d.M)
            ? *reinterpret_cast<const uint4*>(d.a_fp4 + static_cast<size_t>(bm + lr) * k_half + kh)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sB[lr][lc]) = (bn + lr < d.N)
            ? *reinterpret_cast<const uint4*>(d.b_fp4 + static_cast<size_t>(bn + lr) * k_half + kh)
            : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 64u) {
            const uint32_t kb = k0 >> 4u;
            if (bm + tid < d.M) {
                const uint8_t* sp = d.sa_u8 + static_cast<size_t>(bm + tid) * k_blk16 + kb;
                sSA[tid] = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                           (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
            } else sSA[tid] = 0u;
            if (bn + tid < d.N) {
                const uint8_t* sp = d.sb_u8 + static_cast<size_t>(bn + tid) * k_blk16 + kb;
                sSB[tid] = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8) |
                           (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
            } else sSB[tid] = 0u;
        }
        __syncthreads();

        uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
        #pragma unroll
        for (uint32_t ms = 0; ms < 2u; ++ms) {
            const uint32_t r0 = wm * 32u + ms * 16u + g;
            const uint32_t r1 = r0 + 8u;
            a0[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u]);
            a1[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u]);
            a2[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u + 16u]);
            a3[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u + 16u]);
            sfa[ms] = (t < 2u) ? sSA[wm * 32u + ms * 16u + g + (t ? 8u : 0u)] : 0u;
        }
        #pragma unroll
        for (uint32_t ns = 0; ns < 4u; ++ns) {
            const uint32_t rn = wn * 32u + ns * 8u + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u + 16u]);
            const uint32_t sfb = (t == 0u) ? sSB[rn] : 0u;
            mma_nvfp4_m16n8k64_sf(c0[0][ns], c1[0][ns], c2[0][ns], c3[0][ns], a0[0], a1[0], a2[0], a3[0], b0, b1, sfa[0], sfb);
            mma_nvfp4_m16n8k64_sf(c0[1][ns], c1[1][ns], c2[1][ns], c3[1][ns], a0[1], a1[1], a2[1], a3[1], b0, b1, sfa[1], sfb);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ms = 0; ms < 2u; ++ms) {
        const uint32_t r0 = bm + wm * 32u + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0; ns < 4u; ++ns) {
            const uint32_t cc0 = bn + wn * 32u + ns * 8u + t * 2u;
            const uint32_t cc1 = cc0 + 1u;
            if (r0 < d.M && cc0 < d.N) d.c_out[static_cast<size_t>(r0) * d.N + cc0] = c0[ms][ns] * d.global_scale;
            if (r0 < d.M && cc1 < d.N) d.c_out[static_cast<size_t>(r0) * d.N + cc1] = c1[ms][ns] * d.global_scale;
            if (r1 < d.M && cc0 < d.N) d.c_out[static_cast<size_t>(r1) * d.N + cc0] = c2[ms][ns] * d.global_scale;
            if (r1 < d.M && cc1 < d.N) d.c_out[static_cast<size_t>(r1) * d.N + cc1] = c3[ms][ns] * d.global_scale;
        }
    }
}

/* Blackwell sm_121a Native Hardware Block-Scaled OCP MXFP8 QMMA.SF GEMM (4-Warp 64x64 SMEM-Tiled!) */
struct Mxfp8MmaDesc {
    const uint8_t* a_fp8;  /* [M, K] E4M3 */
    const uint8_t* sa_u8;  /* [M, K/32] UE8M0 */
    const uint8_t* b_fp8;  /* [N, K] E4M3 */
    const uint8_t* sb_u8;  /* [N, K/32] UE8M0 */
    float* c_out;          /* [M, N] FP32 */
    uint32_t M;
    uint32_t N;
    uint32_t K;            /* multiple of 32 */
};

static __global__ __launch_bounds__(128, 3) void k_spark_mxfp8_mma_gemm(
    const __grid_constant__ Mxfp8MmaDesc d)
{
    __shared__ __align__(16) uint8_t sA[64][32];
    __shared__ __align__(16) uint8_t sB[64][32];
    __shared__ __align__(16) uint8_t sSA[64];
    __shared__ __align__(16) uint8_t sSB[64];

    const uint32_t bm = blockIdx.y * 64u;
    const uint32_t bn = blockIdx.x * 64u;
    if (bm >= d.M || bn >= d.N) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1u;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2u;
    const uint32_t t    = lane & 3u;
    const uint32_t k_blk = d.K >> 5u;
    const uint32_t lr    = tid >> 1u;
    const uint32_t lc    = (tid & 1u) << 4u;

    float c0[2][4], c1[2][4], c2[2][4], c3[2][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            c0[ms][ns] = 0.0f; c1[ms][ns] = 0.0f; c2[ms][ns] = 0.0f; c3[ms][ns] = 0.0f;
        }
    }

    for (uint32_t k0 = 0; k0 < d.K; k0 += 32u) {
        const uint32_t kc = k0 + lc;
        *reinterpret_cast<uint4*>(&sA[lr][lc]) = (bm + lr < d.M)
            ? *reinterpret_cast<const uint4*>(d.a_fp8 + static_cast<size_t>(bm + lr) * d.K + kc)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sB[lr][lc]) = (bn + lr < d.N)
            ? *reinterpret_cast<const uint4*>(d.b_fp8 + static_cast<size_t>(bn + lr) * d.K + kc)
            : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 64u) {
            const uint32_t kb = k0 >> 5u;
            sSA[tid] = (bm + tid < d.M) ? d.sa_u8[static_cast<size_t>(bm + tid) * k_blk + kb] : 0x7Fu;
            sSB[tid] = (bn + tid < d.N) ? d.sb_u8[static_cast<size_t>(bn + tid) * k_blk + kb] : 0x7Fu;
        }
        __syncthreads();

        uint32_t a0[2], a1[2], a2[2], a3[2], sa[2];
        #pragma unroll
        for (uint32_t ms = 0; ms < 2u; ++ms) {
            const uint32_t r0 = wm * 32u + ms * 16u + g;
            const uint32_t r1 = r0 + 8u;
            a0[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u]);
            a1[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u]);
            a2[ms] = *reinterpret_cast<const uint32_t*>(&sA[r0][t * 4u + 16u]);
            a3[ms] = *reinterpret_cast<const uint32_t*>(&sA[r1][t * 4u + 16u]);
            sa[ms] = (t < 2u) ? static_cast<uint32_t>(sSA[wm * 32u + ms * 16u + g + (t ? 8u : 0u)]) : 0x7Fu;
        }
        #pragma unroll
        for (uint32_t ns = 0; ns < 4u; ++ns) {
            const uint32_t rn = wn * 32u + ns * 8u + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[rn][t * 4u + 16u]);
            const uint32_t sb = (t == 0u) ? static_cast<uint32_t>(sSB[rn]) : 0x7Fu;
            mma_mxfp8_m16n8k32_sf<0, 0, 0, 0>(c0[0][ns], c1[0][ns], c2[0][ns], c3[0][ns], a0[0], a1[0], a2[0], a3[0], b0, b1, sa[0], sb);
            mma_mxfp8_m16n8k32_sf<0, 0, 0, 0>(c0[1][ns], c1[1][ns], c2[1][ns], c3[1][ns], a0[1], a1[1], a2[1], a3[1], b0, b1, sa[1], sb);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ms = 0; ms < 2u; ++ms) {
        const uint32_t r0 = bm + wm * 32u + ms * 16u + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t ns = 0; ns < 4u; ++ns) {
            const uint32_t cc0 = bn + wn * 32u + ns * 8u + t * 2u;
            const uint32_t cc1 = cc0 + 1u;
            if (r0 < d.M && cc0 < d.N) d.c_out[static_cast<size_t>(r0) * d.N + cc0] = c0[ms][ns];
            if (r0 < d.M && cc1 < d.N) d.c_out[static_cast<size_t>(r0) * d.N + cc1] = c1[ms][ns];
            if (r1 < d.M && cc0 < d.N) d.c_out[static_cast<size_t>(r1) * d.N + cc0] = c2[ms][ns];
            if (r1 < d.M && cc1 < d.N) d.c_out[static_cast<size_t>(r1) * d.N + cc1] = c3[ms][ns];
        }
    }
}

/* ============================================================================
 * 4. Recurrent SSM, Hybrid (GDN, KDA, Mamba-2, ShortConv, mHC) & MoE Routers
 * ============================================================================ */

/* Gated DeltaNet / Kimi Delta Attention SMEM-resident [D, D] FP32 State Step (D <= 128) */
struct DeltaRecurrentDesc {
    const float* q;       /* [H, D] */
    const float* k;       /* [H, D] */
    const float* v;       /* [H, D] */
    const float* decay;   /* [H, D] (KDA per-channel) or [H] broadcast (GDN) */
    const float* beta;    /* [H] */
    float* state;         /* [H, D, D] FP32 in-place or read-only if state_out != nullptr */
    float* state_out;     /* non-null for zero-journal SpecDec verify! */
    float* out;           /* [H, D] */
    uint32_t num_heads;
    uint32_t head_dim;    /* <= 128 */
    uint32_t per_channel_decay; /* 1 = KDA (Ling), 0 = GDN (Qwen3.5/MiMo) */
};

static __global__ __launch_bounds__(128, 4) void k_spark_delta_ssm_step(
    const __grid_constant__ DeltaRecurrentDesc d)
{
    extern __shared__ float s_S[]; /* [D * D] */
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_dec[128];

    const uint32_t h = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const uint32_t D = d.head_dim;
    if (h >= d.num_heads || col >= D) return;

    const size_t h_off = static_cast<size_t>(h) * D;
    const size_t s_off = static_cast<size_t>(h) * D * D;
    const float* g_in = d.state + s_off;
    float* g_out = (d.state_out ? d.state_out : d.state) + s_off;

    s_q[col] = d.q[h_off + col];
    s_k[col] = d.k[h_off + col];
    s_dec[col] = d.per_channel_decay ? d.decay[h_off + col] : d.decay[h];
    const float v_col = d.v[h_off + col];
    const float beta_h = d.beta[h];

    for (uint32_t j = 0; j < D; j++) {
        s_S[j * D + col] = g_in[j * D + col];
    }
    __syncthreads();

    /* Pass 1: decay S and predict k^T S */
    float pred = 0.0f;
    for (uint32_t j = 0; j < D; j++) {
        float sj = s_S[j * D + col] * s_dec[j];
        s_S[j * D + col] = sj;
        pred = fmaf(s_k[j], sj, pred);
    }
    const float b_delta = beta_h * (v_col - pred);

    /* Pass 2: rank-1 delta update & output projection q^T S */
    float y = 0.0f;
    for (uint32_t j = 0; j < D; j++) {
        float sj = fmaf(s_k[j], b_delta, s_S[j * D + col]);
        g_out[j * D + col] = sj;
        y = fmaf(s_q[j], sj, y);
    }
    d.out[h_off + col] = y;
}

/* LFM2 / LFM2.5 ShortConv Gated Causal Depthwise Conv1d Step (kernel_size = 3 or 4) */
struct ShortConvDesc {
    const float* x_in;       /* [H] current input */
    const float* gate_in;    /* [H] pre-conv gate (B_gate) */
    const float* conv_w;     /* [H, K] */
    float* conv_state;       /* [H, K-1] */
    float* out;              /* [H] */
    uint32_t hidden;
    uint32_t kernel_size;    /* 3 or 4 */
};

static __global__ __launch_bounds__(256, 4) void k_spark_shortconv_step(
    const __grid_constant__ ShortConvDesc d)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d.hidden) return;
    const uint32_t km1 = d.kernel_size - 1u;
    const float* w = d.conv_w + static_cast<size_t>(c) * d.kernel_size;
    float* st = d.conv_state + static_cast<size_t>(c) * km1;
    const float gx = d.x_in[c] * d.gate_in[c];

    float acc = 0.0f;
    for (uint32_t k = 0; k < km1; k++) {
        acc = fmaf(st[k], w[k], acc);
        if (k + 1u < km1) st[k] = st[k + 1u];
    }
    acc = fmaf(gx, w[km1], acc);
    st[km1 - 1u] = gx;
    d.out[c] = acc;
}

/* Mamba-2 SSD Recurrent Step (Nemotron-H / Falcon-H1) */
struct Mamba2StepDesc {
    const float* x;      /* [H, P] */
    const float* B;      /* [G, N] */
    const float* C;      /* [G, N] */
    const float* dt;     /* [H] */
    const float* A;      /* [H] (negative decay rate) */
    const float* D_skip; /* [H] */
    float* state;        /* [H, P, N] */
    float* out;          /* [H, P] */
    uint32_t num_heads;
    uint32_t head_dim;   /* P */
    uint32_t state_dim;  /* N */
    uint32_t num_groups; /* G */
};

static __global__ __launch_bounds__(128, 4) void k_spark_mamba2_step(
    const __grid_constant__ Mamba2StepDesc d)
{
    const uint32_t h = blockIdx.x;
    const uint32_t p = threadIdx.x;
    if (h >= d.num_heads || p >= d.head_dim) return;
    const uint32_t grp = h / (d.num_heads / d.num_groups);
    const float dt_h = d.dt[h];
    const float dA = expf(dt_h * d.A[h]);
    const float x_hp = d.x[static_cast<size_t>(h) * d.head_dim + p];
    const float* Bp = d.B + static_cast<size_t>(grp) * d.state_dim;
    const float* Cp = d.C + static_cast<size_t>(grp) * d.state_dim;
    float* st = d.state + (static_cast<size_t>(h) * d.head_dim + p) * d.state_dim;

    float y = d.D_skip[h] * x_hp;
    for (uint32_t n = 0; n < d.state_dim; n++) {
        float s_new = fmaf(dt_h * Bp[n], x_hp, st[n] * dA);
        st[n] = s_new;
        y = fmaf(Cp[n], s_new, y);
    }
    d.out[static_cast<size_t>(h) * d.head_dim + p] = y;
}

/* DeepSeek picks its experts only from the best groups of consecutive experts. */
struct MoeGroups {
    uint32_t count = 0;      /* 0 = no groups */
    uint32_t keep = 0;
    uint32_t best_two = 0;   /* V3 rates a group by its two best scores, V2 by its best one */
};

/* Rule out every expert outside the best groups. One full warp calls this, a lane per group. */
static __device__ __forceinline__ void moe_keep_best_groups(float* s_score, uint32_t E, const MoeGroups g)
{
    if (g.count == 0u) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t size = E / g.count;
    float first = -INFINITY, second = -INFINITY;
    if (lane < g.count) {
        for (uint32_t e = lane * size; e < (lane + 1u) * size; ++e) {
            const float v = s_score[e];
            if (v > first) { second = first; first = v; }
            else if (v > second) second = v;
        }
    }
    const float mine = (g.best_two && size > 1u) ? first + second : first;
    uint32_t better = 0u;
    for (uint32_t o = 0u; o < g.count; ++o) {
        const float other = __shfl_sync(0xffffffffu, mine, static_cast<int>(o));
        if (other > mine || (other == mine && o < lane)) ++better;
    }
    if (lane < g.count && better >= g.keep) {
        for (uint32_t e = lane * size; e < (lane + 1u) * size; ++e) s_score[e] = -INFINITY;
    }
}

/* MoE Router (Softmax Top-K & DeepSeek/Hy4.1 Sigmoid+Bias Top-K) */
struct MoeRouteDesc {
    const float* logits;
    const float* bias;       /* nullable for Softmax */
    int32_t* out_ids;
    float* out_weights;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t use_sigmoid;    /* bit 0: 0=Softmax, 1=Sigmoid+Bias; bit 1: 2=skip top-k renorm */
    float route_scale;
    MoeGroups groups = {};
};

static __global__ __launch_bounds__(256, 2) void k_spark_moe_route(
    const __grid_constant__ MoeRouteDesc d)
{
    __shared__ float s_score[512];
    __shared__ float s_prob[512];
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_wval[8];
    __shared__ float s_wprob[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_sel_ids[64];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t E = d.num_experts;

    if (d.top_k == 0u) return;
    if (E == 0u) {
        if (tid == 0u) {
            for (uint32_t k = 0; k < d.top_k; k++) {
                d.out_ids[k] = 0;
                d.out_weights[k] = 0.0f;
            }
        }
        return;
    }

    const uint32_t k_lim = (d.top_k < E) ? d.top_k : E;

    if (E <= 512u) {
        if (d.use_sigmoid & 1u) {
            for (uint32_t e = tid; e < E; e += blockDim.x) {
                float p = sigmoid_f32(d.logits[e]);
                s_prob[e] = p;
                s_score[e] = p + (d.bias ? d.bias[e] : 0.0f);
            }
            __syncthreads();
        } else {
            float mx = -INFINITY;
            for (uint32_t e = tid; e < E; e += blockDim.x) mx = fmaxf(mx, d.logits[e]);
            mx = warp_reduce_max(mx);
            if (lane == 0u) s_max[warp] = mx;
            __syncthreads();
            if (warp == 0u) {
                float t = warp_reduce_max((lane < 8u) ? s_max[lane] : -INFINITY);
                if (lane == 0u) s_max[0] = t;
            }
            __syncthreads();
            const float gmax = s_max[0];
            float sm = 0.0f;
            for (uint32_t e = tid; e < E; e += blockDim.x) {
                float ex = expf(d.logits[e] - gmax);
                s_prob[e] = ex;
                sm += ex;
            }
            sm = warp_reduce_sum(sm);
            if (lane == 0u) s_sum[warp] = sm;
            __syncthreads();
            if (warp == 0u) {
                float t = warp_reduce_sum((lane < 8u) ? s_sum[lane] : 0.0f);
                if (lane == 0u) s_sum[0] = (t > 0.0f) ? (1.0f / t) : 0.0f;
            }
            __syncthreads();
            const float inv_s = s_sum[0];
            for (uint32_t e = tid; e < E; e += blockDim.x) {
                float p = s_prob[e] * inv_s;
                s_prob[e] = p;
                s_score[e] = p;
            }
            __syncthreads();
        }

        if (d.groups.count != 0u) {
            if (tid < 32u) moe_keep_best_groups(s_score, E, d.groups);
            __syncthreads();
        }

        if (tid == 0u) {
            float wsum = 0.0f;
            for (uint32_t k = 0; k < k_lim; k++) {
                int32_t best = -1;
                float best_v = -INFINITY;
                for (uint32_t e = 0; e < E; e++) {
                    float v = s_score[e];
                    if (v > best_v) { best_v = v; best = static_cast<int32_t>(e); }
                }
                if (best >= 0) {
                    d.out_ids[k] = best;
                    float w = s_prob[best];
                    d.out_weights[k] = w;
                    wsum += w;
                    s_score[best] = -INFINITY;
                } else {
                    d.out_ids[k] = 0;
                    d.out_weights[k] = 0.0f;
                }
            }
            float norm = (d.use_sigmoid & 2u) ? d.route_scale : ((wsum > 0.0f) ? (d.route_scale / wsum) : 0.0f);
            for (uint32_t k = 0; k < k_lim; k++) {
                d.out_weights[k] *= norm;
            }
            for (uint32_t k = k_lim; k < d.top_k; k++) {
                d.out_ids[k] = 0;
                d.out_weights[k] = 0.0f;
            }
        }
        return;
    }

    /* Multi-pass parallel Top-K path for E > 512 (zero SMEM overflow, no expert truncation) */
    float gmax = 0.0f;
    float inv_s = 1.0f;
    if ((d.use_sigmoid & 1u) == 0u) {
        float mx = -INFINITY;
        for (uint32_t e = tid; e < E; e += blockDim.x) mx = fmaxf(mx, d.logits[e]);
        mx = warp_reduce_max(mx);
        if (lane == 0u) s_max[warp] = mx;
        __syncthreads();
        if (warp == 0u) {
            float t = warp_reduce_max((lane < 8u) ? s_max[lane] : -INFINITY);
            if (lane == 0u) s_max[0] = t;
        }
        __syncthreads();
        gmax = s_max[0];
        float sm = 0.0f;
        for (uint32_t e = tid; e < E; e += blockDim.x) sm += expf(d.logits[e] - gmax);
        sm = warp_reduce_sum(sm);
        if (lane == 0u) s_sum[warp] = sm;
        __syncthreads();
        if (warp == 0u) {
            float t = warp_reduce_sum((lane < 8u) ? s_sum[lane] : 0.0f);
            if (lane == 0u) s_sum[0] = (t > 0.0f) ? (1.0f / t) : 0.0f;
        }
        __syncthreads();
        inv_s = s_sum[0];
    }

    float wsum = 0.0f;
    for (uint32_t k = 0; k < k_lim; k++) {
        float bv = -INFINITY;
        float bp = 0.0f;
        int32_t bi = INT32_MAX;
        for (uint32_t e = tid; e < E; e += blockDim.x) {
            bool used = false;
            for (uint32_t p = 0; p < k; p++) {
                int32_t prev_id = (p < 64u) ? s_sel_ids[p] : d.out_ids[p];
                if (prev_id == static_cast<int32_t>(e)) { used = true; break; }
            }
            if (used) continue;
            float prob = (d.use_sigmoid & 1u)
                ? sigmoid_f32(d.logits[e])
                : (expf(d.logits[e] - gmax) * inv_s);
            float sc = (d.use_sigmoid & 1u)
                ? (prob + (d.bias ? d.bias[e] : 0.0f))
                : prob;
            int32_t ei = static_cast<int32_t>(e);
            if (sc > bv || (sc == bv && ei < bi)) {
                bv = sc;
                bp = prob;
                bi = ei;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            float op = __shfl_xor_sync(0xffffffffu, bp, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bp = op; bi = oi; }
        }
        if (lane == 0u) {
            s_wval[warp] = bv;
            s_wprob[warp] = bp;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? s_wval[lane] : -INFINITY;
            float wp = (lane < 8u) ? s_wprob[lane] : 0.0f;
            int32_t wi = (lane < 8u) ? s_widx[lane] : INT32_MAX;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                float op = __shfl_xor_sync(0xffffffffu, wp, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wp = op; wi = oi; }
            }
            if (lane == 0u) {
                if (wi >= 0 && static_cast<uint32_t>(wi) < E && wv > -INFINITY) {
                    d.out_ids[k] = wi;
                    d.out_weights[k] = wp;
                    wsum += wp;
                    if (k < 64u) s_sel_ids[k] = wi;
                } else {
                    d.out_ids[k] = 0;
                    d.out_weights[k] = 0.0f;
                    if (k < 64u) s_sel_ids[k] = -1;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float norm = (d.use_sigmoid & 2u) ? d.route_scale : ((wsum > 0.0f) ? (d.route_scale / wsum) : 0.0f);
        for (uint32_t k = 0; k < k_lim; k++) {
            d.out_weights[k] *= norm;
        }
        for (uint32_t k = k_lim; k < d.top_k; k++) {
            d.out_ids[k] = 0;
            d.out_weights[k] = 0.0f;
        }
    }
}

/* GPU FNV-1a 64-bit checksum for zero-copy O_DIRECT UMA arena verification */
static __global__ __launch_bounds__(1, 1) void k_spark_fnv1a64(
    const uint8_t* data, size_t len, uint64_t* out_hash)
{
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    *out_hash = h;
}

} // namespace bloodengine::spark

/*
 * spark_engine_kernels.cuh — Zero-spill production GB10 inference kernels for multi-family execution.
 *
 * All kernels compiled with `-O3 --use_fast_math -Xptxas=-v -Werror=all-warnings` (0 stack, 0 spills,
 * 0 STL/LDL local-memory ops).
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
#include "../../common/be_gguf_iq_grids.h"

namespace bloodengine::spark::eng {

using namespace bloodengine::cuda_math;

/* ============================================================================
 * 1. Norms, Embeddings, Residuals, Activations, RoPE, Softcap, Argmax
 * ============================================================================ */

static __device__ __forceinline__ float eng_sum8_exact(const float sm[8]) {
    const float a0 = __fadd_rn(sm[0], sm[4]);
    const float a1 = __fadd_rn(sm[2], sm[6]);
    const float b0 = __fadd_rn(sm[1], sm[5]);
    const float b1 = __fadd_rn(sm[3], sm[7]);
    return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(b0, b1));
}

static __device__ __forceinline__ void eng_prefetch_l2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
    (void)p;
#endif
}

static __global__ __launch_bounds__(256, 4) void k_eng_rmsnorm_rows(
    const float* x,
    const float* __restrict__ w, /* nullable -> weightless RMSNorm (Muse-Glimmer embed) */
    float* out,
    uint32_t M, uint32_t H, float eps, uint32_t unit_offset)
{
    BE_PDL_ENTRY();
    __shared__ float sm[8];
    const uint32_t row = blockIdx.x;
    if (row < M && H > 0u) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5u;
        const float* xr = x + static_cast<size_t>(row) * H;
        float* yr = out + static_cast<size_t>(row) * H;
        const float bias = unit_offset ? 1.0f : 0.0f;

        if (H <= 2048u) {
            /* Single-pass register-cached coalesced path (H <= 2048): 1 DRAM read, 1 barrier, 0-ULP! */
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
            float ss = 0.0f;
            if (tid          < H) { r0 = xr[tid];          ss = fmaf(r0, r0, ss); }
            if (tid +  256u  < H) { r1 = xr[tid +  256u];  ss = fmaf(r1, r1, ss); }
            if (tid +  512u  < H) { r2 = xr[tid +  512u];  ss = fmaf(r2, r2, ss); }
            if (tid +  768u  < H) { r3 = xr[tid +  768u];  ss = fmaf(r3, r3, ss); }
            if (tid + 1024u  < H) { r4 = xr[tid + 1024u];  ss = fmaf(r4, r4, ss); }
            if (tid + 1280u  < H) { r5 = xr[tid + 1280u];  ss = fmaf(r5, r5, ss); }
            if (tid + 1536u  < H) { r6 = xr[tid + 1536u];  ss = fmaf(r6, r6, ss); }
            if (tid + 1792u  < H) { r7 = xr[tid + 1792u];  ss = fmaf(r7, r7, ss); }

            ss = warp_reduce_sum(ss);
            if (lane == 0u) sm[warp] = ss;
            __syncthreads();
            const float inv = rsqrtf(eng_sum8_exact(sm) / static_cast<float>(H) + eps);

            auto store1 = [&](uint32_t idx, float v) {
                const float wi = w ? (__ldg(&w[idx]) + bias) : 1.0f;
                yr[idx] = v * inv * wi;
            };
            if (tid          < H) store1(tid,          r0);
            if (tid +  256u  < H) store1(tid +  256u,  r1);
            if (tid +  512u  < H) store1(tid +  512u,  r2);
            if (tid +  768u  < H) store1(tid +  768u,  r3);
            if (tid + 1024u  < H) store1(tid + 1024u,  r4);
            if (tid + 1280u  < H) store1(tid + 1280u,  r5);
            if (tid + 1536u  < H) store1(tid + 1536u,  r6);
            if (tid + 1792u  < H) store1(tid + 1792u,  r7);
        } else if (H <= 4096u) {
            /* Single-pass register-cached coalesced path (2048 < H <= 4096): 1 DRAM read, 1 barrier, 0-ULP! */
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
            float r8 = 0.0f, r9 = 0.0f, r10 = 0.0f, r11 = 0.0f;
            float r12 = 0.0f, r13 = 0.0f, r14 = 0.0f, r15 = 0.0f;
            float ss = 0.0f;
            r0  = xr[tid];          ss = fmaf(r0,  r0,  ss);
            r1  = xr[tid +  256u];  ss = fmaf(r1,  r1,  ss);
            r2  = xr[tid +  512u];  ss = fmaf(r2,  r2,  ss);
            r3  = xr[tid +  768u];  ss = fmaf(r3,  r3,  ss);
            r4  = xr[tid + 1024u];  ss = fmaf(r4,  r4,  ss);
            r5  = xr[tid + 1280u];  ss = fmaf(r5,  r5,  ss);
            r6  = xr[tid + 1536u];  ss = fmaf(r6,  r6,  ss);
            r7  = xr[tid + 1792u];  ss = fmaf(r7,  r7,  ss);
            if (tid + 2048u  < H) { r8  = xr[tid + 2048u];  ss = fmaf(r8,  r8,  ss); }
            if (tid + 2304u  < H) { r9  = xr[tid + 2304u];  ss = fmaf(r9,  r9,  ss); }
            if (tid + 2560u  < H) { r10 = xr[tid + 2560u];  ss = fmaf(r10, r10, ss); }
            if (tid + 2816u  < H) { r11 = xr[tid + 2816u];  ss = fmaf(r11, r11, ss); }
            if (tid + 3072u  < H) { r12 = xr[tid + 3072u];  ss = fmaf(r12, r12, ss); }
            if (tid + 3328u  < H) { r13 = xr[tid + 3328u];  ss = fmaf(r13, r13, ss); }
            if (tid + 3584u  < H) { r14 = xr[tid + 3584u];  ss = fmaf(r14, r14, ss); }
            if (tid + 3840u  < H) { r15 = xr[tid + 3840u];  ss = fmaf(r15, r15, ss); }

            ss = warp_reduce_sum(ss);
            if (lane == 0u) sm[warp] = ss;
            __syncthreads();
            const float inv = rsqrtf(eng_sum8_exact(sm) / static_cast<float>(H) + eps);

            auto store1 = [&](uint32_t idx, float v) {
                const float wi = w ? (__ldg(&w[idx]) + bias) : 1.0f;
                yr[idx] = v * inv * wi;
            };
            store1(tid,          r0);  store1(tid +  256u, r1);
            store1(tid +  512u,  r2);  store1(tid +  768u, r3);
            store1(tid + 1024u,  r4);  store1(tid + 1280u, r5);
            store1(tid + 1536u,  r6);  store1(tid + 1792u, r7);
            if (tid + 2048u  < H) store1(tid + 2048u,  r8);
            if (tid + 2304u  < H) store1(tid + 2304u,  r9);
            if (tid + 2560u  < H) store1(tid + 2560u, r10);
            if (tid + 2816u  < H) store1(tid + 2816u, r11);
            if (tid + 3072u  < H) store1(tid + 3072u, r12);
            if (tid + 3328u  < H) store1(tid + 3328u, r13);
            if (tid + 3584u  < H) store1(tid + 3584u, r14);
            if (tid + 3840u  < H) store1(tid + 3840u, r15);
        } else {
            if (w) {
                for (uint32_t off = tid * 32u; off < H; off += 256u * 32u) eng_prefetch_l2(w + off);
            }
            float ss = 0.0f;
            uint32_t i = tid;
            for (; i + 768u < H; i += 1024u) {
                const float v0 = xr[i];
                const float v1 = xr[i + 256u];
                const float v2 = xr[i + 512u];
                const float v3 = xr[i + 768u];
                ss = fmaf(v0, v0, ss);
                ss = fmaf(v1, v1, ss);
                ss = fmaf(v2, v2, ss);
                ss = fmaf(v3, v3, ss);
            }
            for (; i < H; i += 256u) {
                const float v = xr[i];
                ss = fmaf(v, v, ss);
            }
            ss = warp_reduce_sum(ss);
            if (lane == 0u) sm[warp] = ss;
            __syncthreads();
            const float inv = rsqrtf(eng_sum8_exact(sm) / static_cast<float>(H) + eps);
            i = tid;
            for (; i + 768u < H; i += 1024u) {
                const float v0 = xr[i],        w0 = w ? (__ldg(&w[i])        + bias) : 1.0f;
                const float v1 = xr[i + 256u], w1 = w ? (__ldg(&w[i + 256u]) + bias) : 1.0f;
                const float v2 = xr[i + 512u], w2 = w ? (__ldg(&w[i + 512u]) + bias) : 1.0f;
                const float v3 = xr[i + 768u], w3 = w ? (__ldg(&w[i + 768u]) + bias) : 1.0f;
                yr[i]        = v0 * inv * w0;
                yr[i + 256u] = v1 * inv * w1;
                yr[i + 512u] = v2 * inv * w2;
                yr[i + 768u] = v3 * inv * w3;
            }
            for (; i < H; i += 256u) {
                const float wi = w ? (__ldg(&w[i]) + bias) : 1.0f;
                yr[i] = xr[i] * inv * wi;
            }
        }
    }
    BE_PDL_TAIL();
}


// Tensor-parallel full-row RMSNorm. Each grid row handles Q or K.
static __global__ __launch_bounds__(256, 4) void k_eng_qk_squares(
    const float* q, const float* k, float* sums, uint32_t nq, uint32_t nk)
{
    const uint32_t row = blockIdx.x, key = blockIdx.y;
    const uint32_t width = key ? nk : nq;
    const float* x = (key ? k : q) + static_cast<size_t>(row) * width;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    __shared__ float sm[8];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    ss = warp_reduce_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = warp_reduce_sum(lane < 8u ? sm[lane] : 0.0f);
        if (lane == 0) sums[2u * row + key] = ss;
    }
}

static __global__ __launch_bounds__(256, 4) void k_eng_qk_scale(
    float* q, float* k, const float* qw, const float* kw, const float* sums,
    uint32_t nq, uint32_t nk, uint32_t ranks, float eps)
{
    const uint32_t row = blockIdx.x, key = blockIdx.y;
    const uint32_t width = key ? nk : nq;
    float* x = (key ? k : q) + static_cast<size_t>(row) * width;
    const float* w = key ? kw : qw;
    // Replicated K heads contribute equally to both the sum and the divisor.
    const float inv = rsqrtf(sums[2u * row + key] / static_cast<float>(width * ranks) + eps);
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) x[i] = x[i] * inv * w[i];
}

static __global__ __launch_bounds__(128, 4) void k_eng_head_rmsnorm(
    float* __restrict__ x,
    const float* __restrict__ w,
    uint32_t M, uint32_t num_heads, uint32_t head_dim, float eps, uint32_t unit_offset)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    if (m >= M || h >= num_heads || threadIdx.x >= 32u) return;
    float* xp = x + (static_cast<size_t>(m) * num_heads + h) * head_dim;
    float ss = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float v = xp[d];
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(warp_reduce_sum(ss) / static_cast<float>(head_dim) + eps);
    const float bias = unit_offset ? 1.0f : 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        float wi = w ? (w[d] + bias) : 1.0f;
        xp[d] = xp[d] * inv * wi;
    }
}

static __global__ __launch_bounds__(256, 4) void k_eng_layernorm_rows(
    const float* x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* out,
    uint32_t M, uint32_t H, float eps)
{
    __shared__ float s1[8], s2[8];
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    const float* xr = x + static_cast<size_t>(row) * H;
    float* yr = out + static_cast<size_t>(row) * H;
    float sum = 0.0f;
    for (uint32_t i = tid; i < H; i += blockDim.x) sum += xr[i];
    sum = warp_reduce_sum(sum);
    if (lane == 0) s1[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = warp_reduce_sum((lane < 8u) ? s1[lane] : 0.0f);
        if (lane == 0) s1[0] = t / static_cast<float>(H);
    }
    __syncthreads();
    const float mean = s1[0];
    float var = 0.0f;
    for (uint32_t i = tid; i < H; i += blockDim.x) { float d = xr[i] - mean; var = fmaf(d, d, var); }
    var = warp_reduce_sum(var);
    if (lane == 0) s2[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float t = warp_reduce_sum((lane < 8u) ? s2[lane] : 0.0f);
        if (lane == 0) s2[0] = rsqrtf(t / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = s2[0];
    for (uint32_t i = tid; i < H; i += blockDim.x) {
        yr[i] = (xr[i] - mean) * inv * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
    }
}

static __global__ __launch_bounds__(256, 4) void k_eng_add_f32(
    float* __restrict__ dst, const float* __restrict__ src, size_t n)
{
    BE_PDL_ENTRY();
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_eng_add_scaled_f32(
    float* __restrict__ dst, const float* __restrict__ src, float scale, size_t n)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fmaf(scale, src[i], dst[i]);
}

/* Fused Residual Add (+ residual_multiplier) + RMSNorm in ONE launch & ONE DRAM pass (0-ULP)! */
static __global__ __launch_bounds__(256, 4) void k_eng_add_rmsnorm_rows(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ w,
    float* __restrict__ norm_out,
    uint32_t M, uint32_t H, float res_mult, float eps, uint32_t unit_offset)
{
    BE_PDL_ENTRY();
    __shared__ float sm[8];
    const uint32_t row = blockIdx.x;
    if (row < M && H > 0u) {
        const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
        float* xr = x + static_cast<size_t>(row) * H;
        const float* dr = delta + static_cast<size_t>(row) * H;
        float* yr = norm_out + static_cast<size_t>(row) * H;
        const float bias = unit_offset ? 1.0f : 0.0f;

        if (H <= 2048u) {
            /* Single-pass register-cached coalesced path (H <= 2048): 0 DRAM re-read, 1 barrier, 0-ULP! */
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
            float ss = 0.0f;
            auto load_add1 = [&](uint32_t idx) -> float {
                const float v = fmaf(res_mult, dr[idx], xr[idx]);
                xr[idx] = v;
                ss = fmaf(v, v, ss);
                return v;
            };
            if (tid          < H) r0 = load_add1(tid);
            if (tid +  256u  < H) r1 = load_add1(tid +  256u);
            if (tid +  512u  < H) r2 = load_add1(tid +  512u);
            if (tid +  768u  < H) r3 = load_add1(tid +  768u);
            if (tid + 1024u  < H) r4 = load_add1(tid + 1024u);
            if (tid + 1280u  < H) r5 = load_add1(tid + 1280u);
            if (tid + 1536u  < H) r6 = load_add1(tid + 1536u);
            if (tid + 1792u  < H) r7 = load_add1(tid + 1792u);

            ss = warp_reduce_sum(ss);
            if (lane == 0u) sm[warp] = ss;
            __syncthreads();
            const float inv = rsqrtf(eng_sum8_exact(sm) / static_cast<float>(H) + eps);

            auto store1 = [&](uint32_t idx, float v) {
                const float wi = w ? (__ldg(&w[idx]) + bias) : 1.0f;
                yr[idx] = v * inv * wi;
            };
            if (tid          < H) store1(tid,          r0);
            if (tid +  256u  < H) store1(tid +  256u,  r1);
            if (tid +  512u  < H) store1(tid +  512u,  r2);
            if (tid +  768u  < H) store1(tid +  768u,  r3);
            if (tid + 1024u  < H) store1(tid + 1024u,  r4);
            if (tid + 1280u  < H) store1(tid + 1280u,  r5);
            if (tid + 1536u  < H) store1(tid + 1536u,  r6);
            if (tid + 1792u  < H) store1(tid + 1792u,  r7);
        } else if (H <= 4096u) {
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
            float r8 = 0.0f, r9 = 0.0f, r10 = 0.0f, r11 = 0.0f;
            float r12 = 0.0f, r13 = 0.0f, r14 = 0.0f, r15 = 0.0f;
            float ss = 0.0f;
            auto load_add1 = [&](uint32_t idx) -> float {
                const float v = fmaf(res_mult, dr[idx], xr[idx]);
                xr[idx] = v;
                ss = fmaf(v, v, ss);
                return v;
            };
            r0 = load_add1(tid);          r1 = load_add1(tid +  256u);
            r2 = load_add1(tid +  512u);  r3 = load_add1(tid +  768u);
            r4 = load_add1(tid + 1024u);  r5 = load_add1(tid + 1280u);
            r6 = load_add1(tid + 1536u);  r7 = load_add1(tid + 1792u);
            if (tid + 2048u  < H) r8  = load_add1(tid + 2048u);
            if (tid + 2304u  < H) r9  = load_add1(tid + 2304u);
            if (tid + 2560u  < H) r10 = load_add1(tid + 2560u);
            if (tid + 2816u  < H) r11 = load_add1(tid + 2816u);
            if (tid + 3072u  < H) r12 = load_add1(tid + 3072u);
            if (tid + 3328u  < H) r13 = load_add1(tid + 3328u);
            if (tid + 3584u  < H) r14 = load_add1(tid + 3584u);
            if (tid + 3840u  < H) r15 = load_add1(tid + 3840u);

            ss = warp_reduce_sum(ss);
            if (lane == 0u) sm[warp] = ss;
            __syncthreads();
            const float inv = rsqrtf(eng_sum8_exact(sm) / static_cast<float>(H) + eps);

            auto store1 = [&](uint32_t idx, float v) {
                const float wi = w ? (__ldg(&w[idx]) + bias) : 1.0f;
                yr[idx] = v * inv * wi;
            };
            store1(tid,          r0);  store1(tid +  256u, r1);
            store1(tid +  512u,  r2);  store1(tid +  768u, r3);
            store1(tid + 1024u,  r4);  store1(tid + 1280u, r5);
            store1(tid + 1536u,  r6);  store1(tid + 1792u, r7);
            if (tid + 2048u  < H) store1(tid + 2048u,  r8);
            if (tid + 2304u  < H) store1(tid + 2304u,  r9);
            if (tid + 2560u  < H) store1(tid + 2560u, r10);
            if (tid + 2816u  < H) store1(tid + 2816u, r11);
            if (tid + 3072u  < H) store1(tid + 3072u, r12);
            if (tid + 3328u  < H) store1(tid + 3328u, r13);
            if (tid + 3584u  < H) store1(tid + 3584u, r14);
            if (tid + 3840u  < H) store1(tid + 3840u, r15);
        } else {
            if (w) {
                for (uint32_t off = tid * 32u; off < H; off += 256u * 32u) eng_prefetch_l2(w + off);
            }
            float ss = 0.0f;
            uint32_t i = tid;
            for (; i + 768u < H; i += 1024u) {
                const float x0 = xr[i],        d0 = dr[i];
                const float x1 = xr[i + 256u], d1 = dr[i + 256u];
                const float x2 = xr[i + 512u], d2 = dr[i + 512u];
                const float x3 = xr[i + 768u], d3 = dr[i + 768u];
                const float v0 = fmaf(res_mult, d0, x0);
                const float v1 = fmaf(res_mult, d1, x1);
                const float v2 = fmaf(res_mult, d2, x2);
                const float v3 = fmaf(res_mult, d3, x3);
                xr[i]        = v0;
                xr[i + 256u] = v1;
                xr[i + 512u] = v2;
                xr[i + 768u] = v3;
                ss = fmaf(v0, v0, ss);
                ss = fmaf(v1, v1, ss);
                ss = fmaf(v2, v2, ss);
                ss = fmaf(v3, v3, ss);
            }
            for (; i < H; i += 256u) {
                const float v = fmaf(res_mult, dr[i], xr[i]);
                xr[i] = v;
                ss = fmaf(v, v, ss);
            }
            ss = warp_reduce_sum(ss);
            if (lane == 0u) sm[warp] = ss;
            __syncthreads();
            const float inv = rsqrtf(eng_sum8_exact(sm) / static_cast<float>(H) + eps);
            i = tid;
            for (; i + 768u < H; i += 1024u) {
                const float v0 = xr[i],        w0 = w ? (__ldg(&w[i])        + bias) : 1.0f;
                const float v1 = xr[i + 256u], w1 = w ? (__ldg(&w[i + 256u]) + bias) : 1.0f;
                const float v2 = xr[i + 512u], w2 = w ? (__ldg(&w[i + 512u]) + bias) : 1.0f;
                const float v3 = xr[i + 768u], w3 = w ? (__ldg(&w[i + 768u]) + bias) : 1.0f;
                yr[i]        = v0 * inv * w0;
                yr[i + 256u] = v1 * inv * w1;
                yr[i + 512u] = v2 * inv * w2;
                yr[i + 768u] = v3 * inv * w3;
            }
            for (; i < H; i += 256u) {
                const float wi = w ? (__ldg(&w[i]) + bias) : 1.0f;
                yr[i] = xr[i] * inv * wi;
            }
        }
    }
    BE_PDL_TAIL();
}

/* 1-Launch PDL Super-Megakernel (1x Decode/Verify):
 *   Optional Post-Sublayer Sandwich RMSNorm + In-Place Residual Add + Optional Next-Sublayer Pre-RMSNorm
 *   + Optional Direct Q8-g64 Quantization (+ Inline FWHT-32 for JANGH2)!
 *   Zero SMEM bloat (64 B total -> full L1 cache preserved), 2 barriers total (down from 4),
 *   cycle-1 L2 prefetch of post_w & next_w, 2x-unrolled float4 LDG.128/STG.128 MLP,
 *   software-pipelined Q8 pass, and literal 0-ULP bit-exact parity across M=1..16! */
static __global__ __launch_bounds__(256, 4) void k_eng_sandwich_res_rmsnorm_q8_g64(
    float*       __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    float*       __restrict__ norm_out,
    int8_t*      __restrict__ out_q8,
    float*       __restrict__ out_qsc,
    float*       __restrict__ out_qsum,
    uint32_t M, uint32_t H, float res_mult, float post_eps, float next_eps,
    uint32_t unit_offset, uint32_t next_h32)
{
    BE_PDL_ENTRY();
    __shared__ float sm0[8];
    __shared__ float sm1[8];
    const uint32_t row = blockIdx.x;
    if (row < M && H > 0u) {
        const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
        float* xr = x + static_cast<size_t>(row) * H;
        const float* dr = delta + static_cast<size_t>(row) * H;
        float* yr = norm_out ? (norm_out + static_cast<size_t>(row) * H) : nullptr;
        const float w_add = unit_offset ? 1.0f : 0.0f;

        const bool vec4_ok = ((H & 3u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL)
                          && ((reinterpret_cast<uintptr_t>(dr) & 15ULL) == 0ULL)
                          && (!post_w || ((reinterpret_cast<uintptr_t>(post_w) & 15ULL) == 0ULL))
                          && (!next_w || ((reinterpret_cast<uintptr_t>(next_w) & 15ULL) == 0ULL))
                          && (!yr     || ((reinterpret_cast<uintptr_t>(yr)     & 15ULL) == 0ULL));
        const uint32_t H4 = H >> 2u;

        /* Cycle-1 L2 prefetch of cold norm weights while Pass 1 & 2 run */
        if (post_w) {
            for (uint32_t off = tid * 32u; off < H; off += 256u * 32u) eng_prefetch_l2(post_w + off);
        }
        if (next_w) {
            for (uint32_t off = tid * 32u; off < H; off += 256u * 32u) eng_prefetch_l2(next_w + off);
        }

        float inv_o = 1.0f;
        if (post_w) {
            float ss_o = 0.0f;
            if (vec4_ok) {
                const float4* dr4 = reinterpret_cast<const float4*>(dr);
                uint32_t i = tid;
                for (; i + 256u < H4; i += 512u) {
                    const float4 d0 = dr4[i];
                    const float4 d1 = dr4[i + 256u];
                    ss_o = fmaf(d0.x, d0.x, ss_o);
                    ss_o = fmaf(d0.y, d0.y, ss_o);
                    ss_o = fmaf(d0.z, d0.z, ss_o);
                    ss_o = fmaf(d0.w, d0.w, ss_o);
                    ss_o = fmaf(d1.x, d1.x, ss_o);
                    ss_o = fmaf(d1.y, d1.y, ss_o);
                    ss_o = fmaf(d1.z, d1.z, ss_o);
                    ss_o = fmaf(d1.w, d1.w, ss_o);
                }
                for (; i < H4; i += 256u) {
                    const float4 d = dr4[i];
                    ss_o = fmaf(d.x, d.x, ss_o);
                    ss_o = fmaf(d.y, d.y, ss_o);
                    ss_o = fmaf(d.z, d.z, ss_o);
                    ss_o = fmaf(d.w, d.w, ss_o);
                }
            } else {
                for (uint32_t i = tid; i < H; i += 256u) {
                    const float d = dr[i];
                    ss_o = fmaf(d, d, ss_o);
                }
            }
            ss_o = warp_reduce_sum(ss_o);
            if (lane == 0u) sm0[warp] = ss_o;
            __syncthreads();
            inv_o = rsqrtf(eng_sum8_exact(sm0) / static_cast<float>(H) + post_eps);
        }

        float ss_x = 0.0f;
        if (vec4_ok) {
            float4* xr4 = reinterpret_cast<float4*>(xr);
            const float4* dr4 = reinterpret_cast<const float4*>(dr);
            if (post_w) {
                const float4* pw4 = reinterpret_cast<const float4*>(post_w);
                uint32_t i = tid;
                for (; i + 256u < H4; i += 512u) {
                    const float4 d0 = dr4[i],        p0 = __ldg(pw4 + i),        x0 = xr4[i];
                    const float4 d1 = dr4[i + 256u], p1 = __ldg(pw4 + i + 256u), x1 = xr4[i + 256u];
                    float4 v0, v1;
                    v0.x = fmaf(res_mult, d0.x * inv_o * (p0.x + w_add), x0.x);
                    v0.y = fmaf(res_mult, d0.y * inv_o * (p0.y + w_add), x0.y);
                    v0.z = fmaf(res_mult, d0.z * inv_o * (p0.z + w_add), x0.z);
                    v0.w = fmaf(res_mult, d0.w * inv_o * (p0.w + w_add), x0.w);
                    v1.x = fmaf(res_mult, d1.x * inv_o * (p1.x + w_add), x1.x);
                    v1.y = fmaf(res_mult, d1.y * inv_o * (p1.y + w_add), x1.y);
                    v1.z = fmaf(res_mult, d1.z * inv_o * (p1.z + w_add), x1.z);
                    v1.w = fmaf(res_mult, d1.w * inv_o * (p1.w + w_add), x1.w);
                    xr4[i]        = v0;
                    xr4[i + 256u] = v1;
                    if (next_w) {
                        ss_x = fmaf(v0.x, v0.x, ss_x);
                        ss_x = fmaf(v0.y, v0.y, ss_x);
                        ss_x = fmaf(v0.z, v0.z, ss_x);
                        ss_x = fmaf(v0.w, v0.w, ss_x);
                        ss_x = fmaf(v1.x, v1.x, ss_x);
                        ss_x = fmaf(v1.y, v1.y, ss_x);
                        ss_x = fmaf(v1.z, v1.z, ss_x);
                        ss_x = fmaf(v1.w, v1.w, ss_x);
                    }
                }
                for (; i < H4; i += 256u) {
                    const float4 d = dr4[i];
                    const float4 p = __ldg(pw4 + i);
                    const float4 x0 = xr4[i];
                    float4 v;
                    v.x = fmaf(res_mult, d.x * inv_o * (p.x + w_add), x0.x);
                    v.y = fmaf(res_mult, d.y * inv_o * (p.y + w_add), x0.y);
                    v.z = fmaf(res_mult, d.z * inv_o * (p.z + w_add), x0.z);
                    v.w = fmaf(res_mult, d.w * inv_o * (p.w + w_add), x0.w);
                    xr4[i] = v;
                    if (next_w) {
                        ss_x = fmaf(v.x, v.x, ss_x);
                        ss_x = fmaf(v.y, v.y, ss_x);
                        ss_x = fmaf(v.z, v.z, ss_x);
                        ss_x = fmaf(v.w, v.w, ss_x);
                    }
                }
            } else {
                uint32_t i = tid;
                for (; i + 256u < H4; i += 512u) {
                    const float4 d0 = dr4[i],        x0 = xr4[i];
                    const float4 d1 = dr4[i + 256u], x1 = xr4[i + 256u];
                    float4 v0, v1;
                    v0.x = fmaf(res_mult, d0.x, x0.x);
                    v0.y = fmaf(res_mult, d0.y, x0.y);
                    v0.z = fmaf(res_mult, d0.z, x0.z);
                    v0.w = fmaf(res_mult, d0.w, x0.w);
                    v1.x = fmaf(res_mult, d1.x, x1.x);
                    v1.y = fmaf(res_mult, d1.y, x1.y);
                    v1.z = fmaf(res_mult, d1.z, x1.z);
                    v1.w = fmaf(res_mult, d1.w, x1.w);
                    xr4[i]        = v0;
                    xr4[i + 256u] = v1;
                    if (next_w) {
                        ss_x = fmaf(v0.x, v0.x, ss_x);
                        ss_x = fmaf(v0.y, v0.y, ss_x);
                        ss_x = fmaf(v0.z, v0.z, ss_x);
                        ss_x = fmaf(v0.w, v0.w, ss_x);
                        ss_x = fmaf(v1.x, v1.x, ss_x);
                        ss_x = fmaf(v1.y, v1.y, ss_x);
                        ss_x = fmaf(v1.z, v1.z, ss_x);
                        ss_x = fmaf(v1.w, v1.w, ss_x);
                    }
                }
                for (; i < H4; i += 256u) {
                    const float4 d = dr4[i];
                    const float4 x0 = xr4[i];
                    float4 v;
                    v.x = fmaf(res_mult, d.x, x0.x);
                    v.y = fmaf(res_mult, d.y, x0.y);
                    v.z = fmaf(res_mult, d.z, x0.z);
                    v.w = fmaf(res_mult, d.w, x0.w);
                    xr4[i] = v;
                    if (next_w) {
                        ss_x = fmaf(v.x, v.x, ss_x);
                        ss_x = fmaf(v.y, v.y, ss_x);
                        ss_x = fmaf(v.z, v.z, ss_x);
                        ss_x = fmaf(v.w, v.w, ss_x);
                    }
                }
            }
        } else if (post_w) {
            for (uint32_t i = tid; i < H; i += 256u) {
                const float b = dr[i] * inv_o * (__ldg(&post_w[i]) + w_add);
                const float v = fmaf(res_mult, b, xr[i]);
                xr[i] = v;
                if (next_w) ss_x = fmaf(v, v, ss_x);
            }
        } else {
            for (uint32_t i = tid; i < H; i += 256u) {
                const float v = fmaf(res_mult, dr[i], xr[i]);
                xr[i] = v;
                if (next_w) ss_x = fmaf(v, v, ss_x);
            }
        }

        if (next_w) {
            ss_x = warp_reduce_sum(ss_x);
            if (lane == 0u) sm1[warp] = ss_x;
            __syncthreads();
            const float inv_x = rsqrtf(eng_sum8_exact(sm1) / static_cast<float>(H) + next_eps);

            if (out_q8 && out_qsc && out_qsum) {
                const uint32_t n_g64 = (H + 63u) >> 6u;
                int32_t* xq_row = reinterpret_cast<int32_t*>(out_q8) + static_cast<size_t>(row) * n_g64 * 16ULL;
                float*   xs_row = out_qsc  + static_cast<size_t>(row) * n_g64;
                float*   xm_row = out_qsum + static_cast<size_t>(row) * n_g64;

                /* Software-pipelined 1-group lookahead hides next_w + xr latency behind FWHT32 + Q8 pack */
                uint32_t g = warp;
                if (g < n_g64) {
                    uint32_t c0 = (g << 6u) + lane;
                    uint32_t c1 = c0 + 32u;
                    float x0  = (c0 < H) ? xr[c0] : 0.0f;
                    float x1  = (c1 < H) ? xr[c1] : 0.0f;
                    float nw0 = (c0 < H) ? __ldg(&next_w[c0]) : 0.0f;
                    float nw1 = (c1 < H) ? __ldg(&next_w[c1]) : 0.0f;

                    for (; g < n_g64; g += 8u) {
                        const uint32_t gn = g + 8u;
                        float nx0 = 0.0f, nx1 = 0.0f, nnw0 = 0.0f, nnw1 = 0.0f;
                        if (gn < n_g64) {
                            const uint32_t nc0 = (gn << 6u) + lane;
                            const uint32_t nc1 = nc0 + 32u;
                            nx0  = (nc0 < H) ? xr[nc0] : 0.0f;
                            nx1  = (nc1 < H) ? xr[nc1] : 0.0f;
                            nnw0 = (nc0 < H) ? __ldg(&next_w[nc0]) : 0.0f;
                            nnw1 = (nc1 < H) ? __ldg(&next_w[nc1]) : 0.0f;
                        }

                        float v0 = (c0 < H) ? (x0 * inv_x * (nw0 + w_add)) : 0.0f;
                        float v1 = (c1 < H) ? (x1 * inv_x * (nw1 + w_add)) : 0.0f;
                        if (yr) {
                            if (c0 < H) yr[c0] = v0;
                            if (c1 < H) yr[c1] = v1;
                        }
                        if (next_h32) {
                            v0 = warp_fwht32(v0, lane);
                            v1 = warp_fwht32(v1, lane);
                        }
                        float amax = fmaxf(fabsf(v0), fabsf(v1));
                        #pragma unroll
                        for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
                        const float sc     = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                        const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        const int q0 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v0 * inv_sc, -127.0f), 127.0f)) : 0;
                        const int q1 = (amax > 0.0f) ? __float2int_rn(fminf(fmaxf(v1 * inv_sc, -127.0f), 127.0f)) : 0;
                        int sum_q = q0 + q1;
                        #pragma unroll
                        for (int m = 16; m > 0; m >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, m);

                        const uint32_t sh = (lane & 3u) << 3u;
                        uint32_t p0 = (static_cast<uint32_t>(q0) & 0xFFu) << sh;
                        p0 |= __shfl_xor_sync(0xffffffffu, p0, 1);
                        p0 |= __shfl_xor_sync(0xffffffffu, p0, 2);
                        uint32_t p1 = (static_cast<uint32_t>(q1) & 0xFFu) << sh;
                        p1 |= __shfl_xor_sync(0xffffffffu, p1, 1);
                        p1 |= __shfl_xor_sync(0xffffffffu, p1, 2);
                        if ((lane & 3u) == 0u) {
                            const uint32_t widx = lane >> 2u;
                            xq_row[static_cast<size_t>(g) * 16ULL + widx]      = static_cast<int32_t>(p0);
                            xq_row[static_cast<size_t>(g) * 16ULL + 8u + widx] = static_cast<int32_t>(p1);
                        }
                        if (lane == 0u) {
                            xs_row[g] = sc;
                            xm_row[g] = sc * static_cast<float>(sum_q);
                        }

                        c0 += 512u;
                        c1 += 512u;
                        x0 = nx0; x1 = nx1; nw0 = nnw0; nw1 = nnw1;
                    }
                }
            } else if (yr) {
                if (vec4_ok) {
                    const float4* xr4 = reinterpret_cast<const float4*>(xr);
                    const float4* nw4 = reinterpret_cast<const float4*>(next_w);
                    float4* yr4 = reinterpret_cast<float4*>(yr);
                    for (uint32_t i = tid; i < H4; i += 256u) {
                        const float4 x0 = xr4[i];
                        const float4 n0 = __ldg(nw4 + i);
                        yr4[i] = make_float4(
                            x0.x * inv_x * (n0.x + w_add), x0.y * inv_x * (n0.y + w_add),
                            x0.z * inv_x * (n0.z + w_add), x0.w * inv_x * (n0.w + w_add));
                    }
                } else {
                    for (uint32_t i = tid; i < H; i += 256u) {
                        yr[i] = xr[i] * inv_x * (__ldg(&next_w[i]) + w_add);
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_eng_add_bias_rows(
    float* __restrict__ dst, const float* __restrict__ bias, uint32_t M, uint32_t N)
{
    BE_PDL_ENTRY();
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * N;
    if (i < tot) dst[i] += bias[i % N];
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_eng_scale_f32(
    float* __restrict__ dst, float scale, size_t n)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= scale;
}

static __global__ __launch_bounds__(256, 4) void k_eng_sigmoid_mul_f32(
    float* __restrict__ attn_out, const float* __restrict__ gate, size_t n)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) attn_out[i] *= sigmoid_f32(gate[i]);
}

/* Split Qwen3.5/Qwen4 interleaved [M, num_heads, 2, head_dim] q_proj output -> Q and output gate */
static __global__ __launch_bounds__(256, 4) void k_eng_split_q_gate_f32(
    const float* __restrict__ qg,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint32_t M, uint32_t num_heads, uint32_t head_dim)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * num_heads * head_dim;
    if (idx >= tot) return;
    uint32_t d = static_cast<uint32_t>(idx % head_dim);
    size_t mh = idx / head_dim;
    q_out[idx]    = qg[(mh * 2u + 0u) * head_dim + d];
    gate_out[idx] = qg[(mh * 2u + 1u) * head_dim + d];
}

static __global__ __launch_bounds__(256, 4) void k_eng_mlp_act_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    size_t n, uint32_t act_kind, float clamp_limit)
{
    BE_PDL_ENTRY();
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        if (act_kind == 0u) out[i] = silu_f32(g) * up[i];
        else if (act_kind == 1u) out[i] = gelu_tanh_f32(g) * up[i];
        else if (act_kind == 2u) {
            float gc = fminf(g, clamp_limit);
            float uc = fminf(fmaxf(up[i], -clamp_limit), clamp_limit);
            out[i] = silu_f32(gc) * uc;
        } else {
            out[i] = gelu_erf_f32(g);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_eng_f32_to_bf16(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n)
{
    BE_PDL_ENTRY();
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
    BE_PDL_TAIL();
}

/* Vectorized F32 -> BF16 converter with zero-padding of rows [M .. M_pad) for cuBLASLt Tensor Cores */
static __global__ __launch_bounds__(256, 4) void k_eng_f32_to_bf16_pad(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    uint32_t M, uint32_t M_pad, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= M_pad) return;
    __nv_bfloat16* dr = dst + static_cast<size_t>(row) * K;
    if (row >= M) {
        if ((K & 3u) == 0u) {
            uint2* d2 = reinterpret_cast<uint2*>(dr);
            const uint32_t k4 = K >> 2u;
            for (uint32_t i = threadIdx.x; i < k4; i += blockDim.x) d2[i] = make_uint2(0u, 0u);
        } else {
            uint16_t* d1 = reinterpret_cast<uint16_t*>(dr);
            for (uint32_t i = threadIdx.x; i < K; i += blockDim.x) d1[i] = 0u;
        }
        return;
    }
    const float* sr = src + static_cast<size_t>(row) * K;
    if ((K & 3u) == 0u) {
        const float4* s4 = reinterpret_cast<const float4*>(sr);
        __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dr);
        const uint32_t k4 = K >> 2u;
        for (uint32_t i = threadIdx.x; i < k4; i += blockDim.x) {
            const float4 v = s4[i];
            d2[i * 2u + 0u] = __floats2bfloat162_rn(v.x, v.y);
            d2[i * 2u + 1u] = __floats2bfloat162_rn(v.z, v.w);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < K; i += blockDim.x) dr[i] = __float2bfloat16_rn(sr[i]);
    }
}

static __global__ __launch_bounds__(256, 4) void k_eng_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n)
{
    BE_PDL_ENTRY();
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_eng_final_logits_post(
    float* __restrict__ logits, uint32_t vocab, float mult, float softcap)
{
    BE_PDL_ENTRY();
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab) {
        float v = logits[i] * mult;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits[i] = v;
    }
    BE_PDL_TAIL();
}

/* Embedding lookup: dtype 0=F32, 1=BF16, 2=F16, 3=JANG Affine U32+BF16 scales/biases */
static __global__ __launch_bounds__(256, 4) void k_eng_embed_dense(
    const void* __restrict__ table, const int32_t* __restrict__ ids,
    float* __restrict__ out, uint32_t M, uint32_t H, uint32_t dtype, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= H) return;
    const size_t tok = static_cast<size_t>(ids[m]);
    const size_t idx = tok * H + i;
    float v = 0.0f;
    if (dtype == 0u) v = reinterpret_cast<const float*>(table)[idx];
    else if (dtype == 1u) v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(table)[idx]);
    else v = __half2float(reinterpret_cast<const __half*>(table)[idx]);
    out[static_cast<size_t>(m) * H + i] = v * scale;
}

static __global__ __launch_bounds__(256, 4) void k_eng_embed_affine(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    uint32_t M, uint32_t H, uint32_t bits, uint32_t gs, uint32_t wpr, float scale)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || c >= H) return;
    const size_t tok = static_cast<size_t>(ids[m]);
    const uint32_t* wr = w + tok * wpr;
    const uint32_t gpr = H / gs;
    const uint32_t g = c / gs;
    const uint32_t bit = c * bits;
    const uint32_t wi = bit >> 5u;
    const uint32_t sh = bit & 31u;
    const uint32_t mask = (1u << bits) - 1u;
    uint32_t q = wr[wi] >> sh;
    if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
    q &= mask;
    float sc = __bfloat162float(scales[tok * gpr + g]);
    float bi = __bfloat162float(biases[tok * gpr + g]);
    out[static_cast<size_t>(m) * H + c] = fmaf(static_cast<float>(q), sc, bi) * scale;
}

/* BERT embedding sum: word + position + token_type(0) */
static __global__ __launch_bounds__(256, 4) void k_eng_bert_embed(
    const float* __restrict__ word_e,
    const float* __restrict__ pos_e,
    const float* __restrict__ type_e,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    uint32_t seq_len, uint32_t H)
{
    const uint32_t pos = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= seq_len || i >= H) return;
    const size_t tok = static_cast<size_t>(ids[pos]);
    out[static_cast<size_t>(pos) * H + i] =
        word_e[tok * H + i] + pos_e[static_cast<size_t>(pos) * H + i] + type_e[i];
}

/* Multi-token in-place RoPE (NeoX style=0 or Interleaved style=1, supports partial rope_dim,
 * custom per-pair inv_freqs for Llama-3 / LongRoPE, LongRoPE mscale, and dynamic d_pos) */
static __global__ __launch_bounds__(128, 4) void k_eng_rope_rows(
    float* __restrict__ x,
    const float* __restrict__ inv_freqs,
    uint32_t M, uint32_t num_heads, uint32_t head_dim, uint32_t rope_dim,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    float theta, float scale, float mscale, uint32_t style)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t pair = threadIdx.x;
    const uint32_t half_r = rope_dim >> 1u;
    if (m >= M || h >= num_heads || (theta <= 0.0f && !inv_freqs)) return;
    const uint32_t pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    float* xp = x + (static_cast<size_t>(m) * num_heads + h) * head_dim;
    for (uint32_t p = pair; p < half_r; p += blockDim.x) {
        float ang;
        if (inv_freqs) {
            ang = static_cast<float>(pos) * inv_freqs[p];
        } else {
            float inv_freq = powf(theta, -static_cast<float>(2u * p) / static_cast<float>(rope_dim));
            ang = (static_cast<float>(pos) / scale) * inv_freq;
        }
        float s, c;
        be_sincosf_zerostack(ang, &s, &c);
        c *= mscale;
        s *= mscale;
        uint32_t i0 = (style == 0u) ? p : (2u * p);
        uint32_t i1 = (style == 0u) ? (p + half_r) : (2u * p + 1u);
        float x0 = xp[i0], x1 = xp[i1];
        xp[i0] = x0 * c - x1 * s;
        xp[i1] = x0 * s + x1 * c;
    }
}

/* ============================================================================
 * 2. Production Linear GEMV & Multi-Format Weight Dequant-to-BF16 (for cuBLASLt!)
 * ============================================================================ */

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_f32(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const float* wr = w + static_cast<size_t>(row) * K;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(__ldg(&wr[c]), xr[c], acc);
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_bf16(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const __nv_bfloat16* wr = w + static_cast<size_t>(row) * K;
    const float* xr = x + static_cast<size_t>(m) * K;
    const uint32_t k8 = K >> 3u;
    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    float acc = 0.0f;
    for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
        uint4 v = load_u4_l1_noalloc(w4, c8);
        const uint32_t base = c8 << 3u;
        acc = fmaf(__uint_as_float((v.x & 0xFFFFu) << 16), xr[base + 0], acc);
        acc = fmaf(__uint_as_float(v.x & 0xFFFF0000u),     xr[base + 1], acc);
        acc = fmaf(__uint_as_float((v.y & 0xFFFFu) << 16), xr[base + 2], acc);
        acc = fmaf(__uint_as_float(v.y & 0xFFFF0000u),     xr[base + 3], acc);
        acc = fmaf(__uint_as_float((v.z & 0xFFFFu) << 16), xr[base + 4], acc);
        acc = fmaf(__uint_as_float(v.z & 0xFFFF0000u),     xr[base + 5], acc);
        acc = fmaf(__uint_as_float((v.w & 0xFFFFu) << 16), xr[base + 6], acc);
        acc = fmaf(__uint_as_float(v.w & 0xFFFF0000u),     xr[base + 7], acc);
    }
    for (uint32_t c = (k8 << 3u) + lane; c < K; c += 32u) acc = fmaf(__bfloat162float(wr[c]), xr[c], acc);
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_bf12(
    const uint32_t* __restrict__ w12, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t groups = K >> 3u;
    const uint32_t* wr = w12 + static_cast<size_t>(row) * (groups * 3u);
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t g = lane; g < groups; g += 32u) {
        const uint32_t w0 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 0u);
        const uint32_t w1 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 1u);
        const uint32_t w2 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 2u);
        const uint32_t base = g << 3u;
        acc = fmaf(unpack_bf12_to_f32(w0),                               xr[base + 0], acc);
        acc = fmaf(unpack_bf12_to_f32(w0 >> 12),                         xr[base + 1], acc);
        acc = fmaf(unpack_bf12_to_f32((w0 >> 24) | ((w1 & 0xFu) << 8)),  xr[base + 2], acc);
        acc = fmaf(unpack_bf12_to_f32(w1 >> 4),                          xr[base + 3], acc);
        acc = fmaf(unpack_bf12_to_f32(w1 >> 16),                         xr[base + 4], acc);
        acc = fmaf(unpack_bf12_to_f32((w1 >> 28) | ((w2 & 0xFFu) << 4)), xr[base + 5], acc);
        acc = fmaf(unpack_bf12_to_f32(w2 >> 8),                          xr[base + 6], acc);
        acc = fmaf(unpack_bf12_to_f32(w2 >> 20),                         xr[base + 7], acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_f16(
    const __half* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const __half* wr = w + static_cast<size_t>(row) * K;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(__half2float(__ldg(&wr[c])), xr[c], acc);
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

/* Vectorized 128-bit L1::no_allocate JANG / MLX Affine (2/3/4/5/6/8-bit, BF16 scales/biases) GEMV */
static __device__ __forceinline__ float dot_affine_4b_u4(
    uint4 w4, const float* __restrict__ xr, uint32_t c0, float sc, float bi)
{
    float qx = 0.0f, sx = 0.0f;
    const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t word = (k == 0) ? w4.x : ((k == 1) ? w4.y : ((k == 2) ? w4.z : w4.w));
        float4 a0 = x4[k * 2 + 0];
        float4 a1 = x4[k * 2 + 1];
        sx += (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w);
        qx = fmaf(static_cast<float>( word        & 15u), a0.x, qx);
        qx = fmaf(static_cast<float>((word >>  4) & 15u), a0.y, qx);
        qx = fmaf(static_cast<float>((word >>  8) & 15u), a0.z, qx);
        qx = fmaf(static_cast<float>((word >> 12) & 15u), a0.w, qx);
        qx = fmaf(static_cast<float>((word >> 16) & 15u), a1.x, qx);
        qx = fmaf(static_cast<float>((word >> 20) & 15u), a1.y, qx);
        qx = fmaf(static_cast<float>((word >> 24) & 15u), a1.z, qx);
        qx = fmaf(static_cast<float>((word >> 28) & 15u), a1.w, qx);
    }
    return fmaf(qx, sc, sx * bi);
}

static __device__ __forceinline__ float dot_affine_8b_u4(
    uint4 w4, const float* __restrict__ xr, uint32_t c0, float sc, float bi)
{
    float qx = 0.0f, sx = 0.0f;
    const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t word = (k == 0) ? w4.x : ((k == 1) ? w4.y : ((k == 2) ? w4.z : w4.w));
        float4 a = x4[k];
        sx += (a.x + a.y) + (a.z + a.w);
        qx = fmaf(static_cast<float>((word >>  0) & 255u), a.x, qx);
        qx = fmaf(static_cast<float>((word >>  8) & 255u), a.y, qx);
        qx = fmaf(static_cast<float>((word >> 16) & 255u), a.z, qx);
        qx = fmaf(static_cast<float>((word >> 24) & 255u), a.w, qx);
    }
    return fmaf(qx, sc, sx * bi);
}

static __device__ __forceinline__ float dot_affine_6b_u32x3(
    uint32_t w0, uint32_t w1, uint32_t w2,
    const float4& a0, const float4& a1, const float4& a2, const float4& a3,
    float sx, float sc, float bi)
{
    float qx = 0.0f;
    qx = fmaf(static_cast<float>( w0        & 63u), a0.x, qx);
    qx = fmaf(static_cast<float>((w0 >>  6) & 63u), a0.y, qx);
    qx = fmaf(static_cast<float>((w0 >> 12) & 63u), a0.z, qx);
    qx = fmaf(static_cast<float>((w0 >> 18) & 63u), a0.w, qx);
    qx = fmaf(static_cast<float>((w0 >> 24) & 63u), a1.x, qx);
    qx = fmaf(static_cast<float>((w0 >> 30) | ((w1 & 15u) << 2)), a1.y, qx);
    qx = fmaf(static_cast<float>((w1 >>  4) & 63u), a1.z, qx);
    qx = fmaf(static_cast<float>((w1 >> 10) & 63u), a1.w, qx);
    qx = fmaf(static_cast<float>((w1 >> 16) & 63u), a2.x, qx);
    qx = fmaf(static_cast<float>((w1 >> 22) & 63u), a2.y, qx);
    qx = fmaf(static_cast<float>((w1 >> 28) | ((w2 &  3u) << 4)), a2.z, qx);
    qx = fmaf(static_cast<float>((w2 >>  2) & 63u), a2.w, qx);
    qx = fmaf(static_cast<float>((w2 >>  8) & 63u), a3.x, qx);
    qx = fmaf(static_cast<float>((w2 >> 14) & 63u), a3.y, qx);
    qx = fmaf(static_cast<float>((w2 >> 20) & 63u), a3.z, qx);
    qx = fmaf(static_cast<float>((w2 >> 26) & 63u), a3.w, qx);
    return fmaf(qx, sc, sx * bi);
}

static __device__ __forceinline__ float dot_affine_5b_u32x5(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    const float4* __restrict__ x4, float sx, float sc, float bi)
{
    float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
    float4 a4 = x4[4], a5 = x4[5], a6 = x4[6], a7 = x4[7];
    float qx = 0.0f;
    qx = fmaf(static_cast<float>( w0        & 31u), a0.x, qx);
    qx = fmaf(static_cast<float>((w0 >>  5) & 31u), a0.y, qx);
    qx = fmaf(static_cast<float>((w0 >> 10) & 31u), a0.z, qx);
    qx = fmaf(static_cast<float>((w0 >> 15) & 31u), a0.w, qx);
    qx = fmaf(static_cast<float>((w0 >> 20) & 31u), a1.x, qx);
    qx = fmaf(static_cast<float>((w0 >> 25) & 31u), a1.y, qx);
    qx = fmaf(static_cast<float>((w0 >> 30) | ((w1 &  7u) << 2)), a1.z, qx);
    qx = fmaf(static_cast<float>((w1 >>  3) & 31u), a1.w, qx);
    qx = fmaf(static_cast<float>((w1 >>  8) & 31u), a2.x, qx);
    qx = fmaf(static_cast<float>((w1 >> 13) & 31u), a2.y, qx);
    qx = fmaf(static_cast<float>((w1 >> 18) & 31u), a2.z, qx);
    qx = fmaf(static_cast<float>((w1 >> 23) & 31u), a2.w, qx);
    qx = fmaf(static_cast<float>((w1 >> 28) | ((w2 &  1u) << 4)), a3.x, qx);
    qx = fmaf(static_cast<float>((w2 >>  1) & 31u), a3.y, qx);
    qx = fmaf(static_cast<float>((w2 >>  6) & 31u), a3.z, qx);
    qx = fmaf(static_cast<float>((w2 >> 11) & 31u), a3.w, qx);
    qx = fmaf(static_cast<float>((w2 >> 16) & 31u), a4.x, qx);
    qx = fmaf(static_cast<float>((w2 >> 21) & 31u), a4.y, qx);
    qx = fmaf(static_cast<float>((w2 >> 26) & 31u), a4.z, qx);
    qx = fmaf(static_cast<float>((w2 >> 31) | ((w3 & 15u) << 1)), a4.w, qx);
    qx = fmaf(static_cast<float>((w3 >>  4) & 31u), a5.x, qx);
    qx = fmaf(static_cast<float>((w3 >>  9) & 31u), a5.y, qx);
    qx = fmaf(static_cast<float>((w3 >> 14) & 31u), a5.z, qx);
    qx = fmaf(static_cast<float>((w3 >> 19) & 31u), a5.w, qx);
    qx = fmaf(static_cast<float>((w3 >> 24) & 31u), a6.x, qx);
    qx = fmaf(static_cast<float>((w3 >> 29) | ((w4 &  3u) << 3)), a6.y, qx);
    qx = fmaf(static_cast<float>((w4 >>  2) & 31u), a6.z, qx);
    qx = fmaf(static_cast<float>((w4 >>  7) & 31u), a6.w, qx);
    qx = fmaf(static_cast<float>((w4 >> 12) & 31u), a7.x, qx);
    qx = fmaf(static_cast<float>((w4 >> 17) & 31u), a7.y, qx);
    qx = fmaf(static_cast<float>((w4 >> 22) & 31u), a7.z, qx);
    qx = fmaf(static_cast<float>((w4 >> 27) & 31u), a7.w, qx);
    return fmaf(qx, sc, sx * bi);
}

static __device__ __forceinline__ float dot_affine_2b_u32(
    uint32_t word, const float4* __restrict__ x4, float sx, float sc, float bi)
{
    float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
    float qx = 0.0f;
    qx = fmaf(static_cast<float>( word        & 3u), a0.x, qx);
    qx = fmaf(static_cast<float>((word >>  2) & 3u), a0.y, qx);
    qx = fmaf(static_cast<float>((word >>  4) & 3u), a0.z, qx);
    qx = fmaf(static_cast<float>((word >>  6) & 3u), a0.w, qx);
    qx = fmaf(static_cast<float>((word >>  8) & 3u), a1.x, qx);
    qx = fmaf(static_cast<float>((word >> 10) & 3u), a1.y, qx);
    qx = fmaf(static_cast<float>((word >> 12) & 3u), a1.z, qx);
    qx = fmaf(static_cast<float>((word >> 14) & 3u), a1.w, qx);
    qx = fmaf(static_cast<float>((word >> 16) & 3u), a2.x, qx);
    qx = fmaf(static_cast<float>((word >> 18) & 3u), a2.y, qx);
    qx = fmaf(static_cast<float>((word >> 20) & 3u), a2.z, qx);
    qx = fmaf(static_cast<float>((word >> 22) & 3u), a2.w, qx);
    qx = fmaf(static_cast<float>((word >> 24) & 3u), a3.x, qx);
    qx = fmaf(static_cast<float>((word >> 26) & 3u), a3.y, qx);
    qx = fmaf(static_cast<float>((word >> 28) & 3u), a3.z, qx);
    qx = fmaf(static_cast<float>((word >> 30) & 3u), a3.w, qx);
    return fmaf(qx, sc, sx * bi);
}

static __device__ __forceinline__ float dot_affine_3b_u32x3(
    uint32_t w0, uint32_t w1, uint32_t w2,
    const float4* __restrict__ x4, float sx, float sc, float bi)
{
    float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
    float4 a4 = x4[4], a5 = x4[5], a6 = x4[6], a7 = x4[7];
    float qx = 0.0f;
    qx = fmaf(static_cast<float>( w0        & 7u), a0.x, qx);
    qx = fmaf(static_cast<float>((w0 >>  3) & 7u), a0.y, qx);
    qx = fmaf(static_cast<float>((w0 >>  6) & 7u), a0.z, qx);
    qx = fmaf(static_cast<float>((w0 >>  9) & 7u), a0.w, qx);
    qx = fmaf(static_cast<float>((w0 >> 12) & 7u), a1.x, qx);
    qx = fmaf(static_cast<float>((w0 >> 15) & 7u), a1.y, qx);
    qx = fmaf(static_cast<float>((w0 >> 18) & 7u), a1.z, qx);
    qx = fmaf(static_cast<float>((w0 >> 21) & 7u), a1.w, qx);
    qx = fmaf(static_cast<float>((w0 >> 24) & 7u), a2.x, qx);
    qx = fmaf(static_cast<float>((w0 >> 27) & 7u), a2.y, qx);
    qx = fmaf(static_cast<float>((w0 >> 30) | ((w1 & 1u) << 2)), a2.z, qx);
    qx = fmaf(static_cast<float>((w1 >>  1) & 7u), a2.w, qx);
    qx = fmaf(static_cast<float>((w1 >>  4) & 7u), a3.x, qx);
    qx = fmaf(static_cast<float>((w1 >>  7) & 7u), a3.y, qx);
    qx = fmaf(static_cast<float>((w1 >> 10) & 7u), a3.z, qx);
    qx = fmaf(static_cast<float>((w1 >> 13) & 7u), a3.w, qx);
    qx = fmaf(static_cast<float>((w1 >> 16) & 7u), a4.x, qx);
    qx = fmaf(static_cast<float>((w1 >> 19) & 7u), a4.y, qx);
    qx = fmaf(static_cast<float>((w1 >> 22) & 7u), a4.z, qx);
    qx = fmaf(static_cast<float>((w1 >> 25) & 7u), a4.w, qx);
    qx = fmaf(static_cast<float>((w1 >> 28) & 7u), a5.x, qx);
    qx = fmaf(static_cast<float>((w1 >> 31) | ((w2 & 3u) << 1)), a5.y, qx);
    qx = fmaf(static_cast<float>((w2 >>  2) & 7u), a5.z, qx);
    qx = fmaf(static_cast<float>((w2 >>  5) & 7u), a5.w, qx);
    qx = fmaf(static_cast<float>((w2 >>  8) & 7u), a6.x, qx);
    qx = fmaf(static_cast<float>((w2 >> 11) & 7u), a6.y, qx);
    qx = fmaf(static_cast<float>((w2 >> 14) & 7u), a6.z, qx);
    qx = fmaf(static_cast<float>((w2 >> 17) & 7u), a6.w, qx);
    qx = fmaf(static_cast<float>((w2 >> 20) & 7u), a7.x, qx);
    qx = fmaf(static_cast<float>((w2 >> 23) & 7u), a7.y, qx);
    qx = fmaf(static_cast<float>((w2 >> 26) & 7u), a7.z, qx);
    qx = fmaf(static_cast<float>((w2 >> 29) & 7u), a7.w, qx);
    return fmaf(qx, sc, sx * bi);
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_jang_affine(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t gsh = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t* wr = w + static_cast<size_t>(row) * wpr;
    const uint32_t gpr = K >> gsh;
    const __nv_bfloat16* sr = scales + static_cast<size_t>(row) * gpr;
    const __nv_bfloat16* br = biases + static_cast<size_t>(row) * gpr;
    const float* xr = x + static_cast<size_t>(m) * K;

    float acc = 0.0f;
    if (bits == 4u && (K & 31u) == 0u && (gs & 31u) == 0u && ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u)) {
        const uint32_t n4 = K >> 5u;
        const uint4* w4p = reinterpret_cast<const uint4*>(wr);
        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
            uint4 w4 = load_u4_l1_noalloc(w4p, i4);
            uint32_t c0 = i4 << 5u;
            uint32_t g = c0 >> gsh;
            float sc = __bfloat162float(__ldg(&sr[g]));
            float bi = __bfloat162float(__ldg(&br[g]));
            acc += dot_affine_4b_u4(w4, xr, c0, sc, bi);
        }
    } else if (bits == 4u) {
        const uint32_t nw = K >> 3u;
        for (uint32_t wi = lane; wi < nw; wi += 32u) {
            uint32_t word = load_u32_l1_noalloc(wr, wi);
            uint32_t c0 = wi << 3u;
            uint32_t g = c0 >> gsh;
            float sc = __bfloat162float(__ldg(&sr[g]));
            float bi = __bfloat162float(__ldg(&br[g]));
            float qx = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float xv = xr[c0 + j];
                sx += xv;
                qx = fmaf(static_cast<float>((word >> (j * 4)) & 15u), xv, qx);
            }
            acc = fmaf(qx, sc, fmaf(sx, bi, acc));
        }
    } else if (bits == 8u && (K & 15u) == 0u && (gs & 15u) == 0u && ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u)) {
        const uint32_t n4 = K >> 4u;
        const uint4* w4p = reinterpret_cast<const uint4*>(wr);
        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
            uint4 w4 = load_u4_l1_noalloc(w4p, i4);
            uint32_t c0 = i4 << 4u;
            uint32_t g = c0 >> gsh;
            float sc = __bfloat162float(__ldg(&sr[g]));
            float bi = __bfloat162float(__ldg(&br[g]));
            acc += dot_affine_8b_u4(w4, xr, c0, sc, bi);
        }
    } else if (bits == 6u && (K & 15u) == 0u && (gs & 15u) == 0u) {
        const uint32_t ng = K >> 4u;
        for (uint32_t ig = lane; ig < ng; ig += 32u) {
            uint32_t w0 = load_u32_l1_noalloc(wr, ig * 3u + 0u);
            uint32_t w1 = load_u32_l1_noalloc(wr, ig * 3u + 1u);
            uint32_t w2 = load_u32_l1_noalloc(wr, ig * 3u + 2u);
            uint32_t c0 = ig << 4u;
            uint32_t g = c0 >> gsh;
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
            float sx = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                       (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);
            acc += dot_affine_6b_u32x3(w0, w1, w2, a0, a1, a2, a3, sx,
                                       __bfloat162float(__ldg(&sr[g])), __bfloat162float(__ldg(&br[g])));
        }
    } else if (bits == 5u && (K & 31u) == 0u && (gs & 31u) == 0u) {
        const uint32_t ng = K >> 5u;
        for (uint32_t ig = lane; ig < ng; ig += 32u) {
            uint32_t o = ig * 5u;
            uint32_t w0 = load_u32_l1_noalloc(wr, o + 0u), w1 = load_u32_l1_noalloc(wr, o + 1u);
            uint32_t w2 = load_u32_l1_noalloc(wr, o + 2u), w3 = load_u32_l1_noalloc(wr, o + 3u);
            uint32_t w4 = load_u32_l1_noalloc(wr, o + 4u);
            uint32_t c0 = ig << 5u, g = c0 >> gsh;
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { float4 a = x4[k]; sx += (a.x + a.y) + (a.z + a.w); }
            acc += dot_affine_5b_u32x5(w0, w1, w2, w3, w4, x4, sx,
                                       __bfloat162float(__ldg(&sr[g])), __bfloat162float(__ldg(&br[g])));
        }
    } else if (bits == 3u && (K & 31u) == 0u && (gs & 31u) == 0u) {
        const uint32_t ng = K >> 5u;
        for (uint32_t ig = lane; ig < ng; ig += 32u) {
            uint32_t o = ig * 3u;
            uint32_t w0 = load_u32_l1_noalloc(wr, o + 0u), w1 = load_u32_l1_noalloc(wr, o + 1u), w2 = load_u32_l1_noalloc(wr, o + 2u);
            uint32_t c0 = ig << 5u, g = c0 >> gsh;
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { float4 a = x4[k]; sx += (a.x + a.y) + (a.z + a.w); }
            acc += dot_affine_3b_u32x3(w0, w1, w2, x4, sx,
                                       __bfloat162float(__ldg(&sr[g])), __bfloat162float(__ldg(&br[g])));
        }
    } else if (bits == 2u && (K & 15u) == 0u && (gs & 15u) == 0u) {
        const uint32_t nw = K >> 4u;
        for (uint32_t wi = lane; wi < nw; wi += 32u) {
            uint32_t word = load_u32_l1_noalloc(wr, wi);
            uint32_t c0 = wi << 4u, g = c0 >> gsh;
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
            float sx = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                       (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);
            acc += dot_affine_2b_u32(word, x4, sx,
                                     __bfloat162float(__ldg(&sr[g])), __bfloat162float(__ldg(&br[g])));
        }
    } else {
        const uint32_t mask = (1u << bits) - 1u;
        for (uint32_t c = lane; c < K; c += 32u) {
            uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
            uint32_t q = load_u32_l1_noalloc(wr, wi) >> sh;
            if (sh + bits > 32u) q |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
            q &= mask;
            uint32_t g = c >> gsh;
            float sc = __bfloat162float(__ldg(&sr[g]));
            float bi = __bfloat162float(__ldg(&br[g]));
            acc = fmaf(fmaf(static_cast<float>(q), sc, bi), xr[c], acc);
        }
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

/* Fused Gate + Up + Activation (SwiGLU / GeGLU / ClampedSwiGLU) Single-Pass Decode GEMV!
 * Reads input `x` ONCE per row, eliminates `d_gate` & `d_up` DRAM writes and 2 launches/layer! */
static __device__ __forceinline__ float apply_mlp_act_scalar(float g, float u, uint32_t act_kind, float clamp_limit) {
    if (act_kind == 0u) return silu_f32(g) * u;
    if (act_kind == 1u) return gelu_tanh_f32(g) * u;
    float gc = fminf(g, clamp_limit);
    float uc = fminf(fmaxf(u, -clamp_limit), clamp_limit);
    return silu_f32(gc) * uc;
}

static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_bf16(
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    const float* __restrict__ x,
    float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint4* g4 = reinterpret_cast<const uint4*>(wg + static_cast<size_t>(row) * K);
    const uint4* u4 = reinterpret_cast<const uint4*>(wu + static_cast<size_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
    const uint32_t k8 = K >> 3u;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
        uint4 vg = load_u4_l1_noalloc(g4, c8);
        uint4 vu = load_u4_l1_noalloc(u4, c8);
        float4 a0 = x4[c8 * 2 + 0];
        float4 a1 = x4[c8 * 2 + 1];
        ag = fmaf(__uint_as_float((vg.x & 0xFFFFu) << 16), a0.x, ag);
        ag = fmaf(__uint_as_float(vg.x & 0xFFFF0000u),     a0.y, ag);
        ag = fmaf(__uint_as_float((vg.y & 0xFFFFu) << 16), a0.z, ag);
        ag = fmaf(__uint_as_float(vg.y & 0xFFFF0000u),     a0.w, ag);
        ag = fmaf(__uint_as_float((vg.z & 0xFFFFu) << 16), a1.x, ag);
        ag = fmaf(__uint_as_float(vg.z & 0xFFFF0000u),     a1.y, ag);
        ag = fmaf(__uint_as_float((vg.w & 0xFFFFu) << 16), a1.z, ag);
        ag = fmaf(__uint_as_float(vg.w & 0xFFFF0000u),     a1.w, ag);

        au = fmaf(__uint_as_float((vu.x & 0xFFFFu) << 16), a0.x, au);
        au = fmaf(__uint_as_float(vu.x & 0xFFFF0000u),     a0.y, au);
        au = fmaf(__uint_as_float((vu.y & 0xFFFFu) << 16), a0.z, au);
        au = fmaf(__uint_as_float(vu.y & 0xFFFF0000u),     a0.w, au);
        au = fmaf(__uint_as_float((vu.z & 0xFFFFu) << 16), a1.x, au);
        au = fmaf(__uint_as_float(vu.z & 0xFFFF0000u),     a1.y, au);
        au = fmaf(__uint_as_float((vu.w & 0xFFFFu) << 16), a1.z, au);
        au = fmaf(__uint_as_float(vu.w & 0xFFFF0000u),     a1.w, au);
    }
    float sg = warp_reduce_sum(ag);
    float su = warp_reduce_sum(au);
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(sg, su, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_bf12(
    const uint32_t* __restrict__ wg,
    const uint32_t* __restrict__ wu,
    const float* __restrict__ x,
    float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t groups = K >> 3u;
    const uint32_t* wgr = wg + static_cast<size_t>(row) * (groups * 3u);
    const uint32_t* wur = wu + static_cast<size_t>(row) * (groups * 3u);
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
    float ag = 0.0f, au = 0.0f;
    for (uint32_t g = lane; g < groups; g += 32u) {
        uint32_t g0 = load_u32_l1_noalloc(wgr, static_cast<size_t>(g) * 3u + 0u);
        uint32_t g1 = load_u32_l1_noalloc(wgr, static_cast<size_t>(g) * 3u + 1u);
        uint32_t g2 = load_u32_l1_noalloc(wgr, static_cast<size_t>(g) * 3u + 2u);
        uint32_t u0 = load_u32_l1_noalloc(wur, static_cast<size_t>(g) * 3u + 0u);
        uint32_t u1 = load_u32_l1_noalloc(wur, static_cast<size_t>(g) * 3u + 1u);
        uint32_t u2 = load_u32_l1_noalloc(wur, static_cast<size_t>(g) * 3u + 2u);
        float4 a0 = x4[g * 2 + 0];
        float4 a1 = x4[g * 2 + 1];
        ag = fmaf(unpack_bf12_to_f32(g0),                               a0.x, ag);
        ag = fmaf(unpack_bf12_to_f32(g0 >> 12),                         a0.y, ag);
        ag = fmaf(unpack_bf12_to_f32((g0 >> 24) | ((g1 & 0xFu) << 8)),  a0.z, ag);
        ag = fmaf(unpack_bf12_to_f32(g1 >> 4),                          a0.w, ag);
        ag = fmaf(unpack_bf12_to_f32(g1 >> 16),                         a1.x, ag);
        ag = fmaf(unpack_bf12_to_f32((g1 >> 28) | ((g2 & 0xFFu) << 4)), a1.y, ag);
        ag = fmaf(unpack_bf12_to_f32(g2 >> 8),                          a1.z, ag);
        ag = fmaf(unpack_bf12_to_f32(g2 >> 20),                         a1.w, ag);

        au = fmaf(unpack_bf12_to_f32(u0),                               a0.x, au);
        au = fmaf(unpack_bf12_to_f32(u0 >> 12),                         a0.y, au);
        au = fmaf(unpack_bf12_to_f32((u0 >> 24) | ((u1 & 0xFu) << 8)),  a0.z, au);
        au = fmaf(unpack_bf12_to_f32(u1 >> 4),                          a0.w, au);
        au = fmaf(unpack_bf12_to_f32(u1 >> 16),                         a1.x, au);
        au = fmaf(unpack_bf12_to_f32((u1 >> 28) | ((u2 & 0xFFu) << 4)), a1.y, au);
        au = fmaf(unpack_bf12_to_f32(u2 >> 8),                          a1.z, au);
        au = fmaf(unpack_bf12_to_f32(u2 >> 20),                         a1.w, au);
    }
    float sg = warp_reduce_sum(ag);
    float su = warp_reduce_sum(au);
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(sg, su, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_jang_affine(
    const uint32_t* __restrict__ wg, const __nv_bfloat16* __restrict__ sg, const __nv_bfloat16* __restrict__ bg,
    const uint32_t* __restrict__ wu, const __nv_bfloat16* __restrict__ su, const __nv_bfloat16* __restrict__ bu,
    const float* __restrict__ x, float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr,
    uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t gsh = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t gpr = K >> gsh;
    const uint32_t* wgr = wg + static_cast<size_t>(row) * wpr;
    const uint32_t* wur = wu + static_cast<size_t>(row) * wpr;
    const __nv_bfloat16* sgr = sg + static_cast<size_t>(row) * gpr;
    const __nv_bfloat16* bgr = bg + static_cast<size_t>(row) * gpr;
    const __nv_bfloat16* sur = su + static_cast<size_t>(row) * gpr;
    const __nv_bfloat16* bur = bu + static_cast<size_t>(row) * gpr;
    const float* xr = x + static_cast<size_t>(m) * K;

    float ag = 0.0f, au = 0.0f;
    if (bits == 4u && (K & 31u) == 0u && (gs & 31u) == 0u &&
        ((reinterpret_cast<uintptr_t>(wgr) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(wur) & 15u) == 0u)) {
        const uint32_t n4 = K >> 5u;
        const uint4* g4 = reinterpret_cast<const uint4*>(wgr);
        const uint4* u4 = reinterpret_cast<const uint4*>(wur);
        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
            uint4 vg = load_u4_l1_noalloc(g4, i4);
            uint4 vu = load_u4_l1_noalloc(u4, i4);
            uint32_t c0 = i4 << 5u, g = c0 >> gsh;
            ag += dot_affine_4b_u4(vg, xr, c0, __bfloat162float(__ldg(&sgr[g])), __bfloat162float(__ldg(&bgr[g])));
            au += dot_affine_4b_u4(vu, xr, c0, __bfloat162float(__ldg(&sur[g])), __bfloat162float(__ldg(&bur[g])));
        }
    } else if (bits == 8u && (K & 15u) == 0u && (gs & 15u) == 0u &&
               ((reinterpret_cast<uintptr_t>(wgr) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(wur) & 15u) == 0u)) {
        const uint32_t n4 = K >> 4u;
        const uint4* g4 = reinterpret_cast<const uint4*>(wgr);
        const uint4* u4 = reinterpret_cast<const uint4*>(wur);
        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
            uint4 vg = load_u4_l1_noalloc(g4, i4);
            uint4 vu = load_u4_l1_noalloc(u4, i4);
            uint32_t c0 = i4 << 4u, g = c0 >> gsh;
            ag += dot_affine_8b_u4(vg, xr, c0, __bfloat162float(__ldg(&sgr[g])), __bfloat162float(__ldg(&bgr[g])));
            au += dot_affine_8b_u4(vu, xr, c0, __bfloat162float(__ldg(&sur[g])), __bfloat162float(__ldg(&bur[g])));
        }
    } else if (bits == 6u && (K & 15u) == 0u && (gs & 15u) == 0u) {
        const uint32_t ng = K >> 4u;
        for (uint32_t ig = lane; ig < ng; ig += 32u) {
            uint32_t g0 = load_u32_l1_noalloc(wgr, ig * 3u + 0u), g1 = load_u32_l1_noalloc(wgr, ig * 3u + 1u), g2 = load_u32_l1_noalloc(wgr, ig * 3u + 2u);
            uint32_t u0 = load_u32_l1_noalloc(wur, ig * 3u + 0u), u1 = load_u32_l1_noalloc(wur, ig * 3u + 1u), u2 = load_u32_l1_noalloc(wur, ig * 3u + 2u);
            uint32_t c0 = ig << 4u, g = c0 >> gsh;
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
            float sx = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                       (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);
            ag += dot_affine_6b_u32x3(g0, g1, g2, a0, a1, a2, a3, sx, __bfloat162float(__ldg(&sgr[g])), __bfloat162float(__ldg(&bgr[g])));
            au += dot_affine_6b_u32x3(u0, u1, u2, a0, a1, a2, a3, sx, __bfloat162float(__ldg(&sur[g])), __bfloat162float(__ldg(&bur[g])));
        }
    } else if (bits == 5u && (K & 31u) == 0u && (gs & 31u) == 0u) {
        const uint32_t ng = K >> 5u;
        for (uint32_t ig = lane; ig < ng; ig += 32u) {
            uint32_t o = ig * 5u;
            uint32_t g0 = load_u32_l1_noalloc(wgr, o+0), g1 = load_u32_l1_noalloc(wgr, o+1), g2 = load_u32_l1_noalloc(wgr, o+2), g3 = load_u32_l1_noalloc(wgr, o+3), g4 = load_u32_l1_noalloc(wgr, o+4);
            uint32_t u0 = load_u32_l1_noalloc(wur, o+0), u1 = load_u32_l1_noalloc(wur, o+1), u2 = load_u32_l1_noalloc(wur, o+2), u3 = load_u32_l1_noalloc(wur, o+3), u4 = load_u32_l1_noalloc(wur, o+4);
            uint32_t c0 = ig << 5u, g = c0 >> gsh;
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { float4 a = x4[k]; sx += (a.x + a.y) + (a.z + a.w); }
            ag += dot_affine_5b_u32x5(g0, g1, g2, g3, g4, x4, sx, __bfloat162float(__ldg(&sgr[g])), __bfloat162float(__ldg(&bgr[g])));
            au += dot_affine_5b_u32x5(u0, u1, u2, u3, u4, x4, sx, __bfloat162float(__ldg(&sur[g])), __bfloat162float(__ldg(&bur[g])));
        }
    } else if (bits == 3u && (K & 31u) == 0u && (gs & 31u) == 0u) {
        const uint32_t ng = K >> 5u;
        for (uint32_t ig = lane; ig < ng; ig += 32u) {
            uint32_t o = ig * 3u;
            uint32_t g0 = load_u32_l1_noalloc(wgr, o+0), g1 = load_u32_l1_noalloc(wgr, o+1), g2 = load_u32_l1_noalloc(wgr, o+2);
            uint32_t u0 = load_u32_l1_noalloc(wur, o+0), u1 = load_u32_l1_noalloc(wur, o+1), u2 = load_u32_l1_noalloc(wur, o+2);
            uint32_t c0 = ig << 5u, g = c0 >> gsh;
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { float4 a = x4[k]; sx += (a.x + a.y) + (a.z + a.w); }
            ag += dot_affine_3b_u32x3(g0, g1, g2, x4, sx, __bfloat162float(__ldg(&sgr[g])), __bfloat162float(__ldg(&bgr[g])));
            au += dot_affine_3b_u32x3(u0, u1, u2, x4, sx, __bfloat162float(__ldg(&sur[g])), __bfloat162float(__ldg(&bur[g])));
        }
    } else if (bits == 2u && (K & 15u) == 0u && (gs & 15u) == 0u) {
        const uint32_t nw = K >> 4u;
        for (uint32_t wi = lane; wi < nw; wi += 32u) {
            uint32_t gw = load_u32_l1_noalloc(wgr, wi), uw = load_u32_l1_noalloc(wur, wi);
            uint32_t c0 = wi << 4u, g = c0 >> gsh;
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
            float sx = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                       (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);
            ag += dot_affine_2b_u32(gw, x4, sx, __bfloat162float(__ldg(&sgr[g])), __bfloat162float(__ldg(&bgr[g])));
            au += dot_affine_2b_u32(uw, x4, sx, __bfloat162float(__ldg(&sur[g])), __bfloat162float(__ldg(&bur[g])));
        }
    } else {
        const uint32_t mask = (1u << bits) - 1u;
        for (uint32_t c = lane; c < K; c += 32u) {
            uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
            uint32_t qg = load_u32_l1_noalloc(wgr, wi) >> sh;
            uint32_t qu = load_u32_l1_noalloc(wur, wi) >> sh;
            if (sh + bits > 32u) {
                qg |= load_u32_l1_noalloc(wgr, wi + 1u) << (32u - sh);
                qu |= load_u32_l1_noalloc(wur, wi + 1u) << (32u - sh);
            }
            qg &= mask; qu &= mask;
            uint32_t g = c >> gsh;
            float xv = xr[c];
            ag = fmaf(fmaf(static_cast<float>(qg), __bfloat162float(__ldg(&sgr[g])), __bfloat162float(__ldg(&bgr[g]))), xv, ag);
            au = fmaf(fmaf(static_cast<float>(qu), __bfloat162float(__ldg(&sur[g])), __bfloat162float(__ldg(&bur[g]))), xv, au);
        }
    }
    float rg = warp_reduce_sum(ag);
    float ru = warp_reduce_sum(au);
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(rg, ru, act_kind, clamp_limit);
}

/* Fused 1-Launch Zero-DRAM-Logits MoE Router GEMV (BF16 / BF12 / F32) + Warp-Parallel Top-K Softmax or Sigmoid+ExpertBias!
 * router_fmt: 0 = F32, 1 = BF16, 2 = Compact BF12 (12-bit lossy)
 * use_sigmoid: 0 = Softmax over all E experts, 1 = Sigmoid (+ expert_bias for selection, unbiased sigmoid weights) */
static __global__ __launch_bounds__(256, 4) void k_eng_moe_fused_router_topk(
    const void* __restrict__ w_router,      /* [E, H] */
    const float* __restrict__ r_bias,       /* nullable [E] linear bias */
    const float* __restrict__ expert_bias,  /* nullable [E] post-sigmoid selection bias (LFM2/DeepSeek) */
    const float* __restrict__ x,            /* [H] */
    int32_t* __restrict__ out_ids,          /* [top_k] */
    float* __restrict__ out_weights,        /* [top_k] */
    uint32_t E, uint32_t H, uint32_t top_k, uint32_t router_fmt, uint32_t norm_topk, uint32_t use_sigmoid,
    MoeGroups groups)
{
    BE_PDL_ENTRY();
    if (E > 512u || top_k > 32u) return;
    __shared__ float s_scores[512];
    __shared__ float s_raw[512];
    __shared__ int32_t s_pid[32];
    __shared__ float s_pw[32];

    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float* xm       = x + static_cast<size_t>(m) * H;
    int32_t* out_ids_m    = out_ids + static_cast<size_t>(m) * top_k;
    float* out_weights_m  = out_weights + static_cast<size_t>(m) * top_k;

    for (uint32_t e = warp; e < E; e += 8u) {
        float acc = 0.0f;
        if (router_fmt == 1u && (H & 7u) == 0u) {
            const uint4* w4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(w_router) + static_cast<size_t>(e) * H);
            const float4* x4 = reinterpret_cast<const float4*>(xm);
            const uint32_t h8 = H >> 3u;
            for (uint32_t g = lane; g < h8; g += 32u) {
                uint4 v = load_u4_l1_noalloc(w4, g);
                float4 a0 = x4[g * 2u + 0u], a1 = x4[g * 2u + 1u];
                acc = fmaf(__uint_as_float(v.x << 16),         a0.x, acc);
                acc = fmaf(__uint_as_float(v.x & 0xFFFF0000u), a0.y, acc);
                acc = fmaf(__uint_as_float(v.y << 16),         a0.z, acc);
                acc = fmaf(__uint_as_float(v.y & 0xFFFF0000u), a0.w, acc);
                acc = fmaf(__uint_as_float(v.z << 16),         a1.x, acc);
                acc = fmaf(__uint_as_float(v.z & 0xFFFF0000u), a1.y, acc);
                acc = fmaf(__uint_as_float(v.w << 16),         a1.z, acc);
                acc = fmaf(__uint_as_float(v.w & 0xFFFF0000u), a1.w, acc);
            }
        } else if (router_fmt == 2u && (H & 7u) == 0u) {
            const uint32_t groups = H >> 3u;
            const uint32_t* wr = reinterpret_cast<const uint32_t*>(w_router) + static_cast<size_t>(e) * (groups * 3u);
            const float4* x4 = reinterpret_cast<const float4*>(xm);
            for (uint32_t g = lane; g < groups; g += 32u) {
                uint32_t w0 = load_u32_l1_noalloc(wr, g * 3u + 0u);
                uint32_t w1 = load_u32_l1_noalloc(wr, g * 3u + 1u);
                uint32_t w2 = load_u32_l1_noalloc(wr, g * 3u + 2u);
                float4 a0 = x4[g * 2u + 0u], a1 = x4[g * 2u + 1u];
                acc = fmaf(unpack_bf12_to_f32(w0),                               a0.x, acc);
                acc = fmaf(unpack_bf12_to_f32(w0 >> 12),                         a0.y, acc);
                acc = fmaf(unpack_bf12_to_f32((w0 >> 24) | ((w1 & 0xFu) << 8)),  a0.z, acc);
                acc = fmaf(unpack_bf12_to_f32(w1 >> 4),                          a0.w, acc);
                acc = fmaf(unpack_bf12_to_f32(w1 >> 16),                         a1.x, acc);
                acc = fmaf(unpack_bf12_to_f32((w1 >> 28) | ((w2 & 0xFFu) << 4)), a1.y, acc);
                acc = fmaf(unpack_bf12_to_f32(w2 >> 8),                          a1.z, acc);
                acc = fmaf(unpack_bf12_to_f32(w2 >> 20),                         a1.w, acc);
            }
        } else {
            const float* wr = reinterpret_cast<const float*>(w_router) + static_cast<size_t>(e) * H;
            for (uint32_t c = lane; c < H; c += 32u) acc = fmaf(wr[c], xm[c], acc);
        }
        float sum = warp_reduce_sum(acc);
        if (lane == 0u) s_scores[e] = sum + (r_bias ? r_bias[e] : 0.0f);
    }
    __syncthreads();

    if (warp != 0u) return;

    if (use_sigmoid != 0u) {
        for (uint32_t e = lane; e < E; e += 32u) {
            float p = sigmoid_f32(s_scores[e]);
            s_raw[e] = p;
            s_scores[e] = p + (expert_bias ? expert_bias[e] : 0.0f);
        }
        __syncwarp();
    } else {
        float mx = -INFINITY;
        for (uint32_t e = lane; e < E; e += 32u) mx = fmaxf(mx, s_scores[e]);
        mx = warp_reduce_max(mx);
        for (uint32_t e = lane; e < E; e += 32u) s_scores[e] = expf(s_scores[e] - mx);
        __syncwarp();
        float total = 0.0f;
        if (lane == 0u) { for (uint32_t e = 0u; e < E; ++e) total += s_scores[e]; }
        total = __shfl_sync(0xffffffffu, total, 0);
        const float inv_tot = (total > 0.0f) ? (1.0f / total) : 0.0f;
        for (uint32_t e = lane; e < E; e += 32u) {
            float p = s_scores[e] * inv_tot;
            s_raw[e] = p;
            s_scores[e] = p + (expert_bias ? expert_bias[e] : 0.0f);
        }
        __syncwarp();
    }
    moe_keep_best_groups(s_scores, E, groups);
    __syncwarp();

    float last_v = 0.0f;
    int32_t last_i = -1;
    for (uint32_t r = 0u; r < top_k; ++r) {
        float best_v = -INFINITY;
        int32_t best_i = -1;
        for (uint32_t e = lane; e < E; e += 32u) {
            const float v = s_scores[e];
            if (last_i >= 0 && !(v < last_v || (v == last_v && static_cast<int32_t>(e) > last_i))) continue;
            if (best_i < 0 || v > best_v) { best_v = v; best_i = static_cast<int32_t>(e); }
        }
        #pragma unroll
        for (uint32_t o = 16u; o != 0u; o >>= 1u) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, static_cast<int>(o));
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, static_cast<int>(o));
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_pid[r] = best_i;
            s_pw[r] = (best_i >= 0) ? s_raw[best_i] : 0.0f;
        }
        last_v = best_v;
        last_i = best_i;
    }
    __syncwarp();

    if (lane == 0u) {
        float inv = 1.0f;
        if (norm_topk != 0u) {
            float wsum = 0.0f;
            for (uint32_t r = 0u; r < top_k; ++r) wsum += s_pw[r];
            inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        }
        for (uint32_t r = 0u; r < top_k; ++r) {
            out_ids_m[r] = s_pid[r];
            out_weights_m[r] = s_pw[r] * inv;
        }
    }
}

/* ============================================================================
 * Zero-Host-Sync GPU-Resident Sparse MoE Dispatch (100% CUDA-Graph-Capturable!)
 * Reads routed expert IDs & weights directly from device pointers (d_moe_ids, d_moe_w)
 * -> ZERO cudaStreamSynchronize, ZERO D2H copies, 2 launches per MoE layer instead of 48!
 * ============================================================================ */
static __global__ __launch_bounds__(128, 4) void k_eng_moe_fused_gate_up_act_bf16(
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const int32_t* __restrict__ moe_ids,
    const float* __restrict__ x,
    float* __restrict__ act_topk, /* [top_k, N] */
    uint32_t top_k, uint32_t N, uint32_t K, uint32_t act_kind, float clamp_limit,
    uint32_t ep_start = 0u, uint32_t ep_count = 0u)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t slot = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (row >= N || slot >= top_k) return;
    const size_t mk = static_cast<size_t>(m) * top_k + slot;
    const int32_t raw_eid = moe_ids[mk];
    if (raw_eid < 0) { if (lane == 0u) act_topk[mk * N + row] = 0.0f; return; }
    const uint32_t u_eid = static_cast<uint32_t>(raw_eid);
    if (ep_count > 0u && (u_eid < ep_start || u_eid >= ep_start + ep_count)) {
        if (lane == 0u) act_topk[mk * N + row] = 0.0f;
        return;
    }
    const uint32_t eid = (ep_count > 0u) ? (u_eid - ep_start) : u_eid;
    const uint4* g4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(gate_ptrs[eid]) + static_cast<size_t>(row) * K);
    const uint4* u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(up_ptrs[eid])   + static_cast<size_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
    const uint32_t k8 = K >> 3u;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
        uint4 vg = load_u4_l1_noalloc(g4, c8);
        uint4 vu = load_u4_l1_noalloc(u4, c8);
        float4 a0 = x4[c8 * 2 + 0], a1 = x4[c8 * 2 + 1];
        ag = fmaf(__uint_as_float((vg.x & 0xFFFFu) << 16), a0.x, ag);
        ag = fmaf(__uint_as_float(vg.x & 0xFFFF0000u),     a0.y, ag);
        ag = fmaf(__uint_as_float((vg.y & 0xFFFFu) << 16), a0.z, ag);
        ag = fmaf(__uint_as_float(vg.y & 0xFFFF0000u),     a0.w, ag);
        ag = fmaf(__uint_as_float((vg.z & 0xFFFFu) << 16), a1.x, ag);
        ag = fmaf(__uint_as_float(vg.z & 0xFFFF0000u),     a1.y, ag);
        ag = fmaf(__uint_as_float((vg.w & 0xFFFFu) << 16), a1.z, ag);
        ag = fmaf(__uint_as_float(vg.w & 0xFFFF0000u),     a1.w, ag);
        au = fmaf(__uint_as_float((vu.x & 0xFFFFu) << 16), a0.x, au);
        au = fmaf(__uint_as_float(vu.x & 0xFFFF0000u),     a0.y, au);
        au = fmaf(__uint_as_float((vu.y & 0xFFFFu) << 16), a0.z, au);
        au = fmaf(__uint_as_float(vu.y & 0xFFFF0000u),     a0.w, au);
        au = fmaf(__uint_as_float((vu.z & 0xFFFFu) << 16), a1.x, au);
        au = fmaf(__uint_as_float(vu.z & 0xFFFF0000u),     a1.y, au);
        au = fmaf(__uint_as_float((vu.w & 0xFFFFu) << 16), a1.z, au);
        au = fmaf(__uint_as_float(vu.w & 0xFFFF0000u),     a1.w, au);
    }
    float sg = warp_reduce_sum(ag), su = warp_reduce_sum(au);
    if (lane == 0) act_topk[mk * N + row] = apply_mlp_act_scalar(sg, su, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(128, 4) void k_eng_moe_fused_gate_up_act_bf12(
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const int32_t* __restrict__ moe_ids,
    const float* __restrict__ x,
    float* __restrict__ act_topk,
    uint32_t top_k, uint32_t N, uint32_t K, uint32_t act_kind, float clamp_limit,
    uint32_t ep_start = 0u, uint32_t ep_count = 0u)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t slot = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (row >= N || slot >= top_k) return;
    const size_t mk = static_cast<size_t>(m) * top_k + slot;
    const int32_t raw_eid = moe_ids[mk];
    if (raw_eid < 0) { if (lane == 0u) act_topk[mk * N + row] = 0.0f; return; }
    const uint32_t u_eid = static_cast<uint32_t>(raw_eid);
    if (ep_count > 0u && (u_eid < ep_start || u_eid >= ep_start + ep_count)) {
        if (lane == 0u) act_topk[mk * N + row] = 0.0f;
        return;
    }
    const uint32_t eid = (ep_count > 0u) ? (u_eid - ep_start) : u_eid;
    const uint32_t groups = K >> 3u;
    const uint32_t* wgr = reinterpret_cast<const uint32_t*>(gate_ptrs[eid]) + static_cast<size_t>(row) * (groups * 3u);
    const uint32_t* wur = reinterpret_cast<const uint32_t*>(up_ptrs[eid])   + static_cast<size_t>(row) * (groups * 3u);
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
    float ag = 0.0f, au = 0.0f;
    for (uint32_t g = lane; g < groups; g += 32u) {
        uint32_t g0 = load_u32_l1_noalloc(wgr, g * 3u + 0u), g1 = load_u32_l1_noalloc(wgr, g * 3u + 1u), g2 = load_u32_l1_noalloc(wgr, g * 3u + 2u);
        uint32_t u0 = load_u32_l1_noalloc(wur, g * 3u + 0u), u1 = load_u32_l1_noalloc(wur, g * 3u + 1u), u2 = load_u32_l1_noalloc(wur, g * 3u + 2u);
        float4 a0 = x4[g * 2 + 0], a1 = x4[g * 2 + 1];
        ag = fmaf(unpack_bf12_to_f32(g0), a0.x, ag);
        ag = fmaf(unpack_bf12_to_f32(g0 >> 12), a0.y, ag);
        ag = fmaf(unpack_bf12_to_f32((g0 >> 24) | ((g1 & 0xFu) << 8)), a0.z, ag);
        ag = fmaf(unpack_bf12_to_f32(g1 >> 4), a0.w, ag);
        ag = fmaf(unpack_bf12_to_f32(g1 >> 16), a1.x, ag);
        ag = fmaf(unpack_bf12_to_f32((g1 >> 28) | ((g2 & 0xFFu) << 4)), a1.y, ag);
        ag = fmaf(unpack_bf12_to_f32(g2 >> 8), a1.z, ag);
        ag = fmaf(unpack_bf12_to_f32(g2 >> 20), a1.w, ag);
        au = fmaf(unpack_bf12_to_f32(u0), a0.x, au);
        au = fmaf(unpack_bf12_to_f32(u0 >> 12), a0.y, au);
        au = fmaf(unpack_bf12_to_f32((u0 >> 24) | ((u1 & 0xFu) << 8)), a0.z, au);
        au = fmaf(unpack_bf12_to_f32(u1 >> 4), a0.w, au);
        au = fmaf(unpack_bf12_to_f32(u1 >> 16), a1.x, au);
        au = fmaf(unpack_bf12_to_f32((u1 >> 28) | ((u2 & 0xFFu) << 4)), a1.y, au);
        au = fmaf(unpack_bf12_to_f32(u2 >> 8), a1.z, au);
        au = fmaf(unpack_bf12_to_f32(u2 >> 20), a1.w, au);
    }
    float sg = warp_reduce_sum(ag), su = warp_reduce_sum(au);
    if (lane == 0) act_topk[mk * N + row] = apply_mlp_act_scalar(sg, su, act_kind, clamp_limit);
}

/* Fused Multi-Expert Down Projection + Weighted Sum across ALL top_k experts in ONE launch! (Zero atomics!) */
static __global__ __launch_bounds__(128, 4) void k_eng_moe_down_weighted_bf16(
    const void* const* __restrict__ down_ptrs,
    const int32_t* __restrict__ moe_ids,
    const float* __restrict__ moe_w,
    const float* __restrict__ act_topk, /* [M, top_k, K] */
    float* __restrict__ y_out,          /* [M, N] */
    uint32_t top_k, uint32_t N, uint32_t K,
    uint32_t ep_start = 0u, uint32_t ep_count = 0u)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N) return;
    const int32_t* ids_m = moe_ids + static_cast<size_t>(m) * top_k;
    const float*   w_m   = moe_w   + static_cast<size_t>(m) * top_k;
    const float*   act_m = act_topk + static_cast<size_t>(m) * top_k * K;
    const uint32_t k8 = K >> 3u;
    float total = 0.0f;
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        const int32_t raw_eid = ids_m[slot];
        if (raw_eid < 0) continue;
        const uint32_t u_eid = static_cast<uint32_t>(raw_eid);
        if (ep_count > 0u && (u_eid < ep_start || u_eid >= ep_start + ep_count)) continue;
        const uint32_t eid = (ep_count > 0u) ? (u_eid - ep_start) : u_eid;
        const float wt = w_m[slot];
        const uint4* w4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(down_ptrs[eid]) + static_cast<size_t>(row) * K);
        const float4* x4 = reinterpret_cast<const float4*>(act_m + static_cast<size_t>(slot) * K);
        float acc = 0.0f;
        for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
            uint4 v = load_u4_l1_noalloc(w4, c8);
            float4 a0 = x4[c8 * 2 + 0], a1 = x4[c8 * 2 + 1];
            acc = fmaf(__uint_as_float((v.x & 0xFFFFu) << 16), a0.x, acc);
            acc = fmaf(__uint_as_float(v.x & 0xFFFF0000u),     a0.y, acc);
            acc = fmaf(__uint_as_float((v.y & 0xFFFFu) << 16), a0.z, acc);
            acc = fmaf(__uint_as_float(v.y & 0xFFFF0000u),     a0.w, acc);
            acc = fmaf(__uint_as_float((v.z & 0xFFFFu) << 16), a1.x, acc);
            acc = fmaf(__uint_as_float(v.z & 0xFFFF0000u),     a1.y, acc);
            acc = fmaf(__uint_as_float((v.w & 0xFFFFu) << 16), a1.z, acc);
            acc = fmaf(__uint_as_float(v.w & 0xFFFF0000u),     a1.w, acc);
        }
        total = fmaf(warp_reduce_sum(acc), wt, total);
    }
    if (lane == 0) y_out[static_cast<size_t>(m) * N + row] = total;
}

static __global__ __launch_bounds__(128, 4) void k_eng_moe_down_weighted_bf12(
    const void* const* __restrict__ down_ptrs,
    const int32_t* __restrict__ moe_ids,
    const float* __restrict__ moe_w,
    const float* __restrict__ act_topk,
    float* __restrict__ y_out,
    uint32_t top_k, uint32_t N, uint32_t K,
    uint32_t ep_start = 0u, uint32_t ep_count = 0u)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N) return;
    const int32_t* ids_m = moe_ids + static_cast<size_t>(m) * top_k;
    const float*   w_m   = moe_w   + static_cast<size_t>(m) * top_k;
    const float*   act_m = act_topk + static_cast<size_t>(m) * top_k * K;
    const uint32_t groups = K >> 3u;
    float total = 0.0f;
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        const int32_t raw_eid = ids_m[slot];
        if (raw_eid < 0) continue;
        const uint32_t u_eid = static_cast<uint32_t>(raw_eid);
        if (ep_count > 0u && (u_eid < ep_start || u_eid >= ep_start + ep_count)) continue;
        const uint32_t eid = (ep_count > 0u) ? (u_eid - ep_start) : u_eid;
        const float wt = w_m[slot];
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(down_ptrs[eid]) + static_cast<size_t>(row) * (groups * 3u);
        const float4* x4 = reinterpret_cast<const float4*>(act_m + static_cast<size_t>(slot) * K);
        float acc = 0.0f;
        for (uint32_t g = lane; g < groups; g += 32u) {
            uint32_t w0 = load_u32_l1_noalloc(wr, g * 3u + 0u), w1 = load_u32_l1_noalloc(wr, g * 3u + 1u), w2 = load_u32_l1_noalloc(wr, g * 3u + 2u);
            float4 a0 = x4[g * 2 + 0], a1 = x4[g * 2 + 1];
            acc = fmaf(unpack_bf12_to_f32(w0), a0.x, acc);
            acc = fmaf(unpack_bf12_to_f32(w0 >> 12), a0.y, acc);
            acc = fmaf(unpack_bf12_to_f32((w0 >> 24) | ((w1 & 0xFu) << 8)), a0.z, acc);
            acc = fmaf(unpack_bf12_to_f32(w1 >> 4), a0.w, acc);
            acc = fmaf(unpack_bf12_to_f32(w1 >> 16), a1.x, acc);
            acc = fmaf(unpack_bf12_to_f32((w1 >> 28) | ((w2 & 0xFFu) << 4)), a1.y, acc);
            acc = fmaf(unpack_bf12_to_f32(w2 >> 8), a1.z, acc);
            acc = fmaf(unpack_bf12_to_f32(w2 >> 20), a1.w, acc);
        }
        total = fmaf(warp_reduce_sum(acc), wt, total);
    }
    if (lane == 0) y_out[static_cast<size_t>(m) * N + row] = total;
}

static __device__ __forceinline__ float dot_affine_row_f32(
    const uint32_t* __restrict__ wr,
    const __nv_bfloat16* __restrict__ sr,
    const __nv_bfloat16* __restrict__ br,
    const float* __restrict__ xr,
    uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr, uint32_t lane)
{
    const uint32_t gsh = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    float acc = 0.0f;
    if (bits == 4u && (K & 31u) == 0u && (gs & 31u) == 0u && ((wpr & 3u) == 0u)) {
        const uint32_t n4 = K >> 5u;
        const uint4* w4p = reinterpret_cast<const uint4*>(wr);
        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
            uint4 w4 = load_u4_l1_noalloc(w4p, i4);
            uint32_t c0 = i4 << 5u, g = c0 >> gsh;
            acc += dot_affine_4b_u4(w4, xr, c0, __bfloat162float(__ldg(&sr[g])), __bfloat162float(__ldg(&br[g])));
        }
    } else if (bits == 8u && (K & 15u) == 0u && (gs & 15u) == 0u && ((wpr & 3u) == 0u)) {
        const uint32_t n4 = K >> 4u;
        const uint4* w4p = reinterpret_cast<const uint4*>(wr);
        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
            uint4 w4 = load_u4_l1_noalloc(w4p, i4);
            uint32_t c0 = i4 << 4u, g = c0 >> gsh;
            acc += dot_affine_8b_u4(w4, xr, c0, __bfloat162float(__ldg(&sr[g])), __bfloat162float(__ldg(&br[g])));
        }
    } else if (bits == 6u && (K & 15u) == 0u && (gs & 15u) == 0u) {
        const uint32_t ng = K >> 4u;
        for (uint32_t ig = lane; ig < ng; ig += 32u) {
            uint32_t w0 = load_u32_l1_noalloc(wr, ig*3u+0u), w1 = load_u32_l1_noalloc(wr, ig*3u+1u), w2 = load_u32_l1_noalloc(wr, ig*3u+2u);
            uint32_t c0 = ig << 4u, g = c0 >> gsh;
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
            float sx = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                       (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);
            acc += dot_affine_6b_u32x3(w0, w1, w2, a0, a1, a2, a3, sx, __bfloat162float(__ldg(&sr[g])), __bfloat162float(__ldg(&br[g])));
        }
    } else if (bits == 3u && (K & 31u) == 0u && (gs & 31u) == 0u) {
        const uint32_t ng = K >> 5u;
        for (uint32_t ig = lane; ig < ng; ig += 32u) {
            uint32_t o = ig * 3u;
            uint32_t w0 = load_u32_l1_noalloc(wr, o+0), w1 = load_u32_l1_noalloc(wr, o+1), w2 = load_u32_l1_noalloc(wr, o+2);
            uint32_t c0 = ig << 5u, g = c0 >> gsh;
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { float4 a = x4[k]; sx += (a.x + a.y) + (a.z + a.w); }
            acc += dot_affine_3b_u32x3(w0, w1, w2, x4, sx, __bfloat162float(__ldg(&sr[g])), __bfloat162float(__ldg(&br[g])));
        }
    } else if (bits == 2u && (K & 15u) == 0u && (gs & 15u) == 0u) {
        const uint32_t nw = K >> 4u;
        for (uint32_t wi = lane; wi < nw; wi += 32u) {
            uint32_t word = load_u32_l1_noalloc(wr, wi);
            uint32_t c0 = wi << 4u, g = c0 >> gsh;
            const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
            float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
            float sx = (a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w) +
                       (a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w);
            acc += dot_affine_2b_u32(word, x4, sx, __bfloat162float(__ldg(&sr[g])), __bfloat162float(__ldg(&br[g])));
        }
    } else {
        const uint32_t mask = (1u << bits) - 1u;
        for (uint32_t c = lane; c < K; c += 32u) {
            uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
            uint32_t q = load_u32_l1_noalloc(wr, wi) >> sh;
            if (sh + bits > 32u) q |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
            uint32_t g = c >> gsh;
            acc = fmaf(fmaf(static_cast<float>(q & mask), __bfloat162float(__ldg(&sr[g])), __bfloat162float(__ldg(&br[g]))), xr[c], acc);
        }
    }
    return warp_reduce_sum(acc);
}

/* Zero-Host-Sync Contiguous 3D Quantized Affine (2/3/4/5/6/8-bit, mixed-bit & EP-ready) Sparse MoE! */
static __global__ __launch_bounds__(128, 4) void k_eng_moe_fused_gate_up_act_affine(
    const uint32_t* __restrict__ wg_all, const __nv_bfloat16* __restrict__ sg_all, const __nv_bfloat16* __restrict__ bg_all,
    const uint32_t* __restrict__ wu_all, const __nv_bfloat16* __restrict__ su_all, const __nv_bfloat16* __restrict__ bu_all,
    const int32_t* __restrict__ moe_ids,
    const float* __restrict__ x,
    float* __restrict__ act_topk, /* [M, top_k, N] */
    uint32_t top_k, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr,
    uint32_t act_kind, float clamp_limit,
    uint32_t bits_u = 0u, uint32_t gs_u = 0u, uint32_t wpr_u = 0u,
    uint32_t ep_start = 0u, uint32_t ep_count = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t slot = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (row >= N || slot >= top_k) return;
    const size_t mk = static_cast<size_t>(m) * top_k + slot;
    const int32_t raw_eid = moe_ids[mk];
    if (raw_eid < 0) { if (lane == 0u) act_topk[mk * N + row] = 0.0f; return; }
    const uint32_t u_eid = static_cast<uint32_t>(raw_eid);
    if (ep_count > 0u && (u_eid < ep_start || u_eid >= ep_start + ep_count)) {
        if (lane == 0u) act_topk[mk * N + row] = 0.0f;
        return;
    }
    const uint32_t eid = (ep_count > 0u) ? (u_eid - ep_start) : u_eid;
    const uint32_t ub = (bits_u > 0u) ? bits_u : bits;
    const uint32_t ug = (gs_u   > 0u) ? gs_u   : gs;
    const uint32_t uw = (wpr_u  > 0u) ? wpr_u  : wpr;
    const float* xm = x + static_cast<size_t>(m) * K;
    const uint32_t gsh_g = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t gsh_u = static_cast<uint32_t>(__ffs(static_cast<int>(ug)) - 1);
    const uint32_t gpr_g = K >> gsh_g;
    const uint32_t gpr_u = K >> gsh_u;
    const size_t erow = static_cast<size_t>(eid) * N + row;
    const uint32_t* wgr = wg_all + erow * wpr;
    const uint32_t* wur = wu_all + erow * uw;
    const __nv_bfloat16* sgr = sg_all + erow * gpr_g;
    const __nv_bfloat16* bgr = bg_all + erow * gpr_g;
    const __nv_bfloat16* sur = su_all + erow * gpr_u;
    const __nv_bfloat16* bur = bu_all + erow * gpr_u;

    const float rg = dot_affine_row_f32(wgr, sgr, bgr, xm, K, bits, gs, wpr, lane);
    const float ru = dot_affine_row_f32(wur, sur, bur, xm, K, ub, ug, uw, lane);
    if (lane == 0) act_topk[mk * N + row] = apply_mlp_act_scalar(rg, ru, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(128, 4) void k_eng_moe_down_weighted_affine(
    const uint32_t* __restrict__ wd_all, const __nv_bfloat16* __restrict__ sd_all, const __nv_bfloat16* __restrict__ bd_all,
    const int32_t* __restrict__ moe_ids,
    const float* __restrict__ moe_w,
    const float* __restrict__ act_topk, /* [M, top_k, K] */
    float* __restrict__ y_out,          /* [M, N] */
    uint32_t top_k, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr,
    uint32_t ep_start = 0u, uint32_t ep_count = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N) return;
    const int32_t* ids_m = moe_ids + static_cast<size_t>(m) * top_k;
    const float*   w_m   = moe_w   + static_cast<size_t>(m) * top_k;
    const float*   act_m = act_topk + static_cast<size_t>(m) * top_k * K;
    const uint32_t gsh = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t gpr = K >> gsh;
    float total = 0.0f;
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        const int32_t raw_eid = ids_m[slot];
        if (raw_eid < 0) continue;
        const uint32_t u_eid = static_cast<uint32_t>(raw_eid);
        if (ep_count > 0u && (u_eid < ep_start || u_eid >= ep_start + ep_count)) continue;
        const uint32_t eid = (ep_count > 0u) ? (u_eid - ep_start) : u_eid;
        const float wt = w_m[slot];
        const size_t erow = static_cast<size_t>(eid) * N + row;
        const uint32_t* wr = wd_all + erow * wpr;
        const __nv_bfloat16* sr = sd_all + erow * gpr;
        const __nv_bfloat16* br = bd_all + erow * gpr;
        const float* xr = act_m + static_cast<size_t>(slot) * K;
        const float v = dot_affine_row_f32(wr, sr, br, xr, K, bits, gs, wpr, lane);
        total = fmaf(v, wt, total);
    }
    if (lane == 0) y_out[static_cast<size_t>(m) * N + row] = total;
}

/* Pre-transform input rows via FWHT-32 ONCE per JANGH2 projection (eliminates 20,000+ redundant per-row warp FWHTs!) */
static __global__ __launch_bounds__(32, 8) void k_eng_fwht32_rows(
    const float* __restrict__ x, float* __restrict__ x_had, uint32_t M, uint32_t K)
{
    const uint32_t blk = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    if (m >= M || (blk << 5u) >= K) return;
    const size_t off = static_cast<size_t>(m) * K + (blk << 5u) + lane;
    x_had[off] = warp_fwht32(x[off], lane);
}

static __device__ __forceinline__ float jangh2_dequant_2b(uint32_t q) {
    float mag = ((q ^ (q >> 1u)) & 1u) ? 0.45283125f : 1.51044375f;
    return (q & 2u) ? mag : -mag;
}

static __device__ __forceinline__ float dot_jangh2_u32(uint32_t word, const float4* __restrict__ x4) {
    float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
    float acc = 0.0f;
    acc = fmaf(jangh2_dequant_2b( word        & 3u), a0.x, acc);
    acc = fmaf(jangh2_dequant_2b((word >>  2) & 3u), a0.y, acc);
    acc = fmaf(jangh2_dequant_2b((word >>  4) & 3u), a0.z, acc);
    acc = fmaf(jangh2_dequant_2b((word >>  6) & 3u), a0.w, acc);
    acc = fmaf(jangh2_dequant_2b((word >>  8) & 3u), a1.x, acc);
    acc = fmaf(jangh2_dequant_2b((word >> 10) & 3u), a1.y, acc);
    acc = fmaf(jangh2_dequant_2b((word >> 12) & 3u), a1.z, acc);
    acc = fmaf(jangh2_dequant_2b((word >> 14) & 3u), a1.w, acc);
    acc = fmaf(jangh2_dequant_2b((word >> 16) & 3u), a2.x, acc);
    acc = fmaf(jangh2_dequant_2b((word >> 18) & 3u), a2.y, acc);
    acc = fmaf(jangh2_dequant_2b((word >> 20) & 3u), a2.z, acc);
    acc = fmaf(jangh2_dequant_2b((word >> 22) & 3u), a2.w, acc);
    acc = fmaf(jangh2_dequant_2b((word >> 24) & 3u), a3.x, acc);
    acc = fmaf(jangh2_dequant_2b((word >> 26) & 3u), a3.y, acc);
    acc = fmaf(jangh2_dequant_2b((word >> 28) & 3u), a3.z, acc);
    acc = fmaf(jangh2_dequant_2b((word >> 30) & 3u), a3.w, acc);
    return acc;
}

/* JANGH2 (tq2_packed U32 + F16 row scale + pre-transformed FWHT-32 x_had) 128B-coalesced L1::no_allocate GEMV & Fused Gate+Up! */
static __global__ __launch_bounds__(128, 4) void k_eng_gemv_jangh2(
    const uint32_t* __restrict__ w,
    const __half* __restrict__ scales,
    const float* __restrict__ x_had,
    float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t* wr = w + static_cast<size_t>(row) * wpr;
    const float* xr = x_had + static_cast<size_t>(m) * K;
    const uint32_t nw = K >> 4u;

    float acc = 0.0f;
    for (uint32_t wi = lane; wi < nw; wi += 32u) {
        uint32_t word = load_u32_l1_noalloc(wr, wi);
        acc += dot_jangh2_u32(word, reinterpret_cast<const float4*>(xr + (wi << 4u)));
    }
    float s = warp_reduce_sum(acc) * __half2float(__ldg(&scales[row]));
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_jangh2(
    const uint32_t* __restrict__ wg, const __half* __restrict__ sg,
    const uint32_t* __restrict__ wu, const __half* __restrict__ su,
    const float* __restrict__ x_had, float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr, uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t* wgr = wg + static_cast<size_t>(row) * wpr;
    const uint32_t* wur = wu + static_cast<size_t>(row) * wpr;
    const float* xr = x_had + static_cast<size_t>(m) * K;
    const uint32_t nw = K >> 4u;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t wi = lane; wi < nw; wi += 32u) {
        const float4* x4 = reinterpret_cast<const float4*>(xr + (wi << 4u));
        ag += dot_jangh2_u32(load_u32_l1_noalloc(wgr, wi), x4);
        au += dot_jangh2_u32(load_u32_l1_noalloc(wur, wi), x4);
    }
    float rg = warp_reduce_sum(ag) * __half2float(__ldg(&sg[row]));
    float ru = warp_reduce_sum(au) * __half2float(__ldg(&su[row]));
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(rg, ru, act_kind, clamp_limit);
}

/* Native GGUF Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL (18B), Q2_K (84B), Q3_K (110B), Q4_K (144B), Q5_K (176B), and Q6_K (210B) GEMV + Fused Gate+Up+Act */
struct EngGgufQ40   { uint16_t d; uint8_t qs[16]; };
struct EngGgufQ41   { uint16_t d; uint16_t m; uint8_t qs[16]; };
struct EngGgufQ50   { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct EngGgufQ51   { uint16_t d; uint16_t m; uint8_t qh[4]; uint8_t qs[16]; };
struct EngGgufQ80   { uint16_t d; int8_t  qs[32]; };
struct EngGgufIQ4NL { uint16_t d; uint8_t qs[16]; };
struct EngGgufQ2K   { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; };
struct EngGgufQ3K   { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct EngGgufQ4K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct EngGgufQ5K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct EngGgufQ6K   { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };

__device__ __constant__ int8_t kEngIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_iq4_nl(
    const EngGgufIQ4NL* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 5u;
    const EngGgufIQ4NL* br = w + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh; memcpy(&dh, &br[b].d, 2);
        float sc = __half2float(dh);
        uint8_t byte = br[b].qs[lane & 15u];
        uint32_t idx = (lane < 16u) ? (byte & 15u) : (byte >> 4u);
        acc = fmaf(static_cast<float>(kEngIq4NlLut[idx]) * sc, xr[b * 32u + lane], acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_q4_1(
    const EngGgufQ41* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 5u;
    const EngGgufQ41* br = w + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh, mh; memcpy(&dh, &br[b].d, 2); memcpy(&mh, &br[b].m, 2);
        float sc = __half2float(dh), mn = __half2float(mh);
        uint8_t byte = br[b].qs[lane & 15u];
        uint32_t q = (lane < 16u) ? (byte & 15u) : (byte >> 4u);
        acc = fmaf(fmaf(static_cast<float>(q), sc, mn), xr[b * 32u + lane], acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_q5_1(
    const EngGgufQ51* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 5u;
    const EngGgufQ51* br = w + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh, mh; memcpy(&dh, &br[b].d, 2); memcpy(&mh, &br[b].m, 2);
        uint32_t qh = 0; memcpy(&qh, br[b].qh, 4);
        float sc = __half2float(dh), mn = __half2float(mh);
        uint8_t byte = br[b].qs[lane & 15u];
        uint32_t lo4 = (lane < 16u) ? (byte & 15u) : (byte >> 4u);
        uint32_t q = lo4 | (((qh >> lane) & 1u) << 4u);
        acc = fmaf(fmaf(static_cast<float>(q), sc, mn), xr[b * 32u + lane], acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_q2_k(
    const EngGgufQ2K* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 8u;
    const EngGgufQ2K* br = w + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh, dmh; memcpy(&dh, &br[b].d, 2); memcpy(&dmh, &br[b].dmin, 2);
        float d = __half2float(dh), dmin = __half2float(dmh);
        #pragma unroll
        for (uint32_t g = 0; g < 2u; ++g) {
            uint8_t qb = br[b].qs[g * 32u + lane];
            #pragma unroll
            for (uint32_t s = 0; s < 4u; ++s) {
                uint32_t sb = g * 8u + s * 2u + (lane >> 4u);
                uint8_t sc_byte = br[b].scales[sb];
                float dl = d * static_cast<float>(sc_byte & 15u);
                float ml = dmin * static_cast<float>(sc_byte >> 4u);
                uint32_t q = (qb >> (2u * s)) & 3u;
                acc = fmaf(fmaf(static_cast<float>(q), dl, -ml), xr[b * 256u + g * 128u + s * 32u + lane], acc);
            }
        }
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = sum;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_q3_k(
    const EngGgufQ3K* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 8u;
    const EngGgufQ3K* br = w + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh; memcpy(&dh, &br[b].d, 2);
        float d = __half2float(dh);
        uint8_t hm = br[b].hmask[lane];
        const uint8_t* sc12 = br[b].scales;
        #pragma unroll
        for (uint32_t g = 0; g < 2u; ++g) {
            uint8_t qb = br[b].qs[g * 32u + lane];
            #pragma unroll
            for (uint32_t s = 0; s < 4u; ++s) {
                uint32_t is = g * 8u + s * 2u + (lane >> 4u); /* 0..15 */
                uint32_t low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
                uint32_t hi2  = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
                int32_t sc = static_cast<int32_t>(low4 | (hi2 << 4u)) - 32;
                int32_t q = static_cast<int32_t>(((qb >> (2u * s)) & 3u) | (((hm >> (4u * g + s)) & 1u) << 2u)) - 4;
                acc = fmaf(d * static_cast<float>(sc * q), xr[b * 256u + g * 128u + s * 32u + lane], acc);
            }
        }
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = sum;
}

/* Fused GGUF Gate+Up+Act for Q4_0, Q8_0, IQ4_NL, Q4_K, Q6_K */
static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_gguf_q4_k(
    const EngGgufQ4K* __restrict__ wg, const EngGgufQ4K* __restrict__ wu,
    const float* __restrict__ x, float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 8u;
    const EngGgufQ4K* bg = wg + static_cast<size_t>(row) * bpr;
    const EngGgufQ4K* bu = wu + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dgh, dmgh, duh, dmuh;
        memcpy(&dgh, &bg[b].d, 2); memcpy(&dmgh, &bg[b].dmin, 2);
        memcpy(&duh, &bu[b].d, 2); memcpy(&dmuh, &bu[b].dmin, 2);
        float dg = __half2float(dgh), dmg = __half2float(dmgh), du = __half2float(duh), dmu = __half2float(dmuh);
        const uint8_t *scg = bg[b].scales, *scu = bu[b].scales;
        #pragma unroll
        for (uint32_t grp = 0; grp < 4u; grp++) {
            uint32_t is0 = grp * 2u, is1 = is0 + 1u;
            uint8_t sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
            if (is0 < 4u) { sg0 = scg[is0]&63u; mg0 = scg[is0+4u]&63u; su0 = scu[is0]&63u; mu0 = scu[is0+4u]&63u; }
            else { sg0 = (scg[is0+4u]&15u)|((scg[is0-4u]>>6u)<<4u); mg0 = (scg[is0+4u]>>4u)|((scg[is0]>>6u)<<4u);
                   su0 = (scu[is0+4u]&15u)|((scu[is0-4u]>>6u)<<4u); mu0 = (scu[is0+4u]>>4u)|((scu[is0]>>6u)<<4u); }
            if (is1 < 4u) { sg1 = scg[is1]&63u; mg1 = scg[is1+4u]&63u; su1 = scu[is1]&63u; mu1 = scu[is1+4u]&63u; }
            else { sg1 = (scg[is1+4u]&15u)|((scg[is1-4u]>>6u)<<4u); mg1 = (scg[is1+4u]>>4u)|((scg[is1]>>6u)<<4u);
                   su1 = (scu[is1+4u]&15u)|((scu[is1-4u]>>6u)<<4u); mu1 = (scu[is1+4u]>>4u)|((scu[is1]>>6u)<<4u); }
            uint8_t qg = bg[b].qs[grp * 32u + lane], qu = bu[b].qs[grp * 32u + lane];
            float x0 = xr[b * 256u + grp * 64u + lane], x1 = xr[b * 256u + grp * 64u + 32u + lane];
            ag = fmaf(dg * static_cast<float>(sg0) * static_cast<float>(qg & 15u) - dmg * static_cast<float>(mg0), x0, ag);
            ag = fmaf(dg * static_cast<float>(sg1) * static_cast<float>(qg >> 4u) - dmg * static_cast<float>(mg1), x1, ag);
            au = fmaf(du * static_cast<float>(su0) * static_cast<float>(qu & 15u) - dmu * static_cast<float>(mu0), x0, au);
            au = fmaf(du * static_cast<float>(su1) * static_cast<float>(qu >> 4u) - dmu * static_cast<float>(mu1), x1, au);
        }
    }
    float rg = warp_reduce_sum(ag), ru = warp_reduce_sum(au);
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(rg, ru, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_gguf_iq4_nl(
    const EngGgufIQ4NL* __restrict__ wg, const EngGgufIQ4NL* __restrict__ wu,
    const float* __restrict__ x, float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 5u;
    const EngGgufIQ4NL* bg = wg + static_cast<size_t>(row) * bpr;
    const EngGgufIQ4NL* bu = wu + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dgh, duh; memcpy(&dgh, &bg[b].d, 2); memcpy(&duh, &bu[b].d, 2);
        uint8_t by_g = bg[b].qs[lane & 15u], by_u = bu[b].qs[lane & 15u];
        uint32_t ig = (lane < 16u) ? (by_g & 15u) : (by_g >> 4u);
        uint32_t iu = (lane < 16u) ? (by_u & 15u) : (by_u >> 4u);
        float xv = xr[b * 32u + lane];
        ag = fmaf(static_cast<float>(kEngIq4NlLut[ig]) * __half2float(dgh), xv, ag);
        au = fmaf(static_cast<float>(kEngIq4NlLut[iu]) * __half2float(duh), xv, au);
    }
    float rg = warp_reduce_sum(ag), ru = warp_reduce_sum(au);
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(rg, ru, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_gguf_q4_0(
    const EngGgufQ40* __restrict__ wg, const EngGgufQ40* __restrict__ wu,
    const float* __restrict__ x, float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 5u;
    const EngGgufQ40* bg = wg + static_cast<size_t>(row) * bpr;
    const EngGgufQ40* bu = wu + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dgh, duh; memcpy(&dgh, &bg[b].d, 2); memcpy(&duh, &bu[b].d, 2);
        uint8_t by_g = bg[b].qs[lane & 15u], by_u = bu[b].qs[lane & 15u];
        int qg = (lane < 16u) ? (static_cast<int>(by_g & 15u) - 8) : (static_cast<int>(by_g >> 4u) - 8);
        int qu = (lane < 16u) ? (static_cast<int>(by_u & 15u) - 8) : (static_cast<int>(by_u >> 4u) - 8);
        float xv = xr[b * 32u + lane];
        ag = fmaf(static_cast<float>(qg) * __half2float(dgh), xv, ag);
        au = fmaf(static_cast<float>(qu) * __half2float(duh), xv, au);
    }
    float rg = warp_reduce_sum(ag), ru = warp_reduce_sum(au);
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(rg, ru, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_gguf_q8_0(
    const EngGgufQ80* __restrict__ wg, const EngGgufQ80* __restrict__ wu,
    const float* __restrict__ x, float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 5u;
    const EngGgufQ80* bg = wg + static_cast<size_t>(row) * bpr;
    const EngGgufQ80* bu = wu + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dgh, duh; memcpy(&dgh, &bg[b].d, 2); memcpy(&duh, &bu[b].d, 2);
        float xv = xr[b * 32u + lane];
        ag = fmaf(static_cast<float>(bg[b].qs[lane]) * __half2float(dgh), xv, ag);
        au = fmaf(static_cast<float>(bu[b].qs[lane]) * __half2float(duh), xv, au);
    }
    float rg = warp_reduce_sum(ag), ru = warp_reduce_sum(au);
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(rg, ru, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_gguf_q6_k(
    const EngGgufQ6K* __restrict__ wg, const EngGgufQ6K* __restrict__ wu,
    const float* __restrict__ x, float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 8u;
    const EngGgufQ6K* bg = wg + static_cast<size_t>(row) * bpr;
    const EngGgufQ6K* bu = wu + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dgh, duh; memcpy(&dgh, &bg[b].d, 2); memcpy(&duh, &bu[b].d, 2);
        float dg = __half2float(dgh), du = __half2float(duh);
        #pragma unroll
        for (uint32_t h = 0; h < 2u; h++) {
            const uint8_t *qlg = bg[b].ql + h*64u, *qhg = bg[b].qh + h*32u; const int8_t *scg = bg[b].scales + h*8u;
            const uint8_t *qlu = bu[b].ql + h*64u, *qhu = bu[b].qh + h*32u; const int8_t *scu = bu[b].scales + h*8u;
            uint32_t is = lane >> 4u;
            uint8_t hg = qhg[lane], hu = qhu[lane];
            uint32_t base = b * 256u + h * 128u + lane;
            float x0 = xr[base], x1 = xr[base + 32u], x2 = xr[base + 64u], x3 = xr[base + 96u];
            ag = fmaf(dg * scg[is+0] * (static_cast<int>((qlg[lane]     & 15u) | (((hg>>0)&3u)<<4u)) - 32), x0, ag);
            ag = fmaf(dg * scg[is+2] * (static_cast<int>((qlg[lane+32u] & 15u) | (((hg>>2)&3u)<<4u)) - 32), x1, ag);
            ag = fmaf(dg * scg[is+4] * (static_cast<int>((qlg[lane]     >> 4u) | (((hg>>4)&3u)<<4u)) - 32), x2, ag);
            ag = fmaf(dg * scg[is+6] * (static_cast<int>((qlg[lane+32u] >> 4u) | (((hg>>6)&3u)<<4u)) - 32), x3, ag);
            au = fmaf(du * scu[is+0] * (static_cast<int>((qlu[lane]     & 15u) | (((hu>>0)&3u)<<4u)) - 32), x0, au);
            au = fmaf(du * scu[is+2] * (static_cast<int>((qlu[lane+32u] & 15u) | (((hu>>2)&3u)<<4u)) - 32), x1, au);
            au = fmaf(du * scu[is+4] * (static_cast<int>((qlu[lane]     >> 4u) | (((hu>>4)&3u)<<4u)) - 32), x2, au);
            au = fmaf(du * scu[is+6] * (static_cast<int>((qlu[lane+32u] >> 4u) | (((hu>>6)&3u)<<4u)) - 32), x3, au);
        }
    }
    float rg = warp_reduce_sum(ag), ru = warp_reduce_sum(au);
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(rg, ru, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_q5_k(
    const EngGgufQ5K* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 8u;
    const EngGgufQ5K* br = w + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh, dmh;
        memcpy(&dh, &br[b].d, 2);
        memcpy(&dmh, &br[b].dmin, 2);
        float d = __half2float(dh), dmin = __half2float(dmh);
        const uint8_t* sc = br[b].scales;
        const uint8_t* qs = br[b].qs;
        const uint8_t qhb = br[b].qh[lane];
        #pragma unroll
        for (uint32_t grp = 0; grp < 4u; grp++) {
            uint32_t is0 = grp * 2u, is1 = grp * 2u + 1u;
            uint8_t s0, m0, s1, m1;
            if (is0 < 4u) { s0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u; }
            else { s0 = (sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6u) << 4u); m0 = (sc[is0 + 4u] >> 4u) | ((sc[is0] >> 6u) << 4u); }
            if (is1 < 4u) { s1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u; }
            else { s1 = (sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6u) << 4u); m1 = (sc[is1 + 4u] >> 4u) | ((sc[is1] >> 6u) << 4u); }
            uint8_t qbyte = qs[grp * 32u + lane];
            uint32_t q0 = (qbyte & 15u) + (((qhb >> (grp * 2u)) & 1u) ? 16u : 0u);
            uint32_t q1 = (qbyte >> 4u) + (((qhb >> (grp * 2u + 1u)) & 1u) ? 16u : 0u);
            float w0 = d * static_cast<float>(s0) * static_cast<float>(q0) - dmin * static_cast<float>(m0);
            float w1 = d * static_cast<float>(s1) * static_cast<float>(q1) - dmin * static_cast<float>(m1);
            acc = fmaf(w0, xr[b * 256u + grp * 64u + lane], acc);
            acc = fmaf(w1, xr[b * 256u + grp * 64u + 32u + lane], acc);
        }
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_q4_k(
    const EngGgufQ4K* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 8u;
    const EngGgufQ4K* br = w + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh, dmh;
        memcpy(&dh, &br[b].d, 2);
        memcpy(&dmh, &br[b].dmin, 2);
        float d = __half2float(dh), dmin = __half2float(dmh);
        const uint8_t* sc = br[b].scales;
        const uint8_t* qs = br[b].qs;
        #pragma unroll
        for (uint32_t grp = 0; grp < 4u; grp++) {
            uint32_t is0 = grp * 2u, is1 = grp * 2u + 1u;
            uint8_t s0, m0, s1, m1;
            if (is0 < 4u) { s0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u; }
            else { s0 = (sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6u) << 4u); m0 = (sc[is0 + 4u] >> 4u) | ((sc[is0] >> 6u) << 4u); }
            if (is1 < 4u) { s1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u; }
            else { s1 = (sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6u) << 4u); m1 = (sc[is1 + 4u] >> 4u) | ((sc[is1] >> 6u) << 4u); }
            uint8_t qbyte = qs[grp * 32u + lane];
            float w0 = d * static_cast<float>(s0) * static_cast<float>(qbyte & 15u) - dmin * static_cast<float>(m0);
            float w1 = d * static_cast<float>(s1) * static_cast<float>(qbyte >> 4u)  - dmin * static_cast<float>(m1);
            acc = fmaf(w0, xr[b * 256u + grp * 64u + lane], acc);
            acc = fmaf(w1, xr[b * 256u + grp * 64u + 32u + lane], acc);
        }
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_q6_k(
    const EngGgufQ6K* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 8u;
    const EngGgufQ6K* br = w + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh;
        memcpy(&dh, &br[b].d, 2);
        float d = __half2float(dh);
        const uint8_t* ql = br[b].ql;
        const uint8_t* qh = br[b].qh;
        const int8_t*  sc = br[b].scales;
        #pragma unroll
        for (uint32_t h = 0; h < 2u; h++) {
            const uint8_t* qlh = ql + h * 64u;
            const uint8_t* qhh = qh + h * 32u;
            const int8_t*  sch = sc + h * 8u;
            uint32_t is = lane >> 4u; /* 0 for lane 0..15, 1 for 16..31 */
            uint8_t qhb = qhh[lane];
            int q1 = static_cast<int>((qlh[lane]       & 0x0Fu) | (((qhb >> 0u) & 3u) << 4u)) - 32;
            int q2 = static_cast<int>((qlh[lane + 32u] & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32;
            int q3 = static_cast<int>((qlh[lane]       >> 4u)   | (((qhb >> 4u) & 3u) << 4u)) - 32;
            int q4 = static_cast<int>((qlh[lane + 32u] >> 4u)   | (((qhb >> 6u) & 3u) << 4u)) - 32;
            uint32_t base = b * 256u + h * 128u + lane;
            acc = fmaf(d * static_cast<float>(sch[is + 0u]) * static_cast<float>(q1), xr[base +  0u], acc);
            acc = fmaf(d * static_cast<float>(sch[is + 2u]) * static_cast<float>(q2), xr[base + 32u], acc);
            acc = fmaf(d * static_cast<float>(sch[is + 4u]) * static_cast<float>(q3), xr[base + 64u], acc);
            acc = fmaf(d * static_cast<float>(sch[is + 6u]) * static_cast<float>(q4), xr[base + 96u], acc);
        }
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_q4_0(
    const EngGgufQ40* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 5u;
    const EngGgufQ40* br = w + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh = *reinterpret_cast<const __half*>(&br[b].d);
        float sc = __half2float(dh);
        uint8_t byte = br[b].qs[lane & 15u];
        int q = (lane < 16u) ? (static_cast<int>(byte & 15u) - 8) : (static_cast<int>(byte >> 4u) - 8);
        acc = fmaf(static_cast<float>(q) * sc, xr[b * 32u + lane], acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_q5_0(
    const EngGgufQ50* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 5u;
    const EngGgufQ50* br = w + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh;
        memcpy(&dh, &br[b].d, 2);
        uint32_t qh = 0;
        memcpy(&qh, br[b].qh, 4);
        float sc = __half2float(dh);
        uint8_t byte = br[b].qs[lane & 15u];
        uint32_t lo4 = (lane < 16u) ? (byte & 15u) : (byte >> 4u);
        uint32_t hi1 = ((qh >> lane) & 1u) << 4u;
        int q = static_cast<int>(lo4 | hi1) - 16;
        acc = fmaf(static_cast<float>(q) * sc, xr[b * 32u + lane], acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_q8_0(
    const EngGgufQ80* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K >> 5u;
    const EngGgufQ80* br = w + static_cast<size_t>(row) * bpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; b++) {
        __half dh = *reinterpret_cast<const __half*>(&br[b].d);
        float sc = __half2float(dh);
        acc = fmaf(static_cast<float>(br[b].qs[lane]) * sc, xr[b * 32u + lane], acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

/* Native Block-FP8 (128x128 F8_E4M3 + F32 weight_scale_inv) Vectorized 128-bit L1::no_allocate GEMV & Fused Gate+Up! */
static __global__ __launch_bounds__(128, 4) void k_eng_gemv_block_fp8(
    const uint8_t* __restrict__ w,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t blk_n, uint32_t blk_k)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t k_blks = (K + blk_k - 1u) / blk_k;
    const float* sr = scales + static_cast<size_t>(row / blk_n) * k_blks;
    const uint8_t* wr = w + static_cast<size_t>(row) * K;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    if ((K & 15u) == 0u && ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u)) {
        const uint32_t k16 = K >> 4u;
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (uint32_t i = lane; i < k16; i += 32u) {
            uint4 v = load_u4_l1_noalloc(w4, i);
            float sc = __ldg(&sr[(i << 4u) / blk_k]);
            float4 a0 = x4[i * 4 + 0], a1 = x4[i * 4 + 1], a2 = x4[i * 4 + 2], a3 = x4[i * 4 + 3];
            float p = 0.0f;
            p = fmaf(fp8_e4m3_to_f32( v.x        & 0xFFu), a0.x, p);
            p = fmaf(fp8_e4m3_to_f32((v.x >>  8) & 0xFFu), a0.y, p);
            p = fmaf(fp8_e4m3_to_f32((v.x >> 16) & 0xFFu), a0.z, p);
            p = fmaf(fp8_e4m3_to_f32((v.x >> 24) & 0xFFu), a0.w, p);
            p = fmaf(fp8_e4m3_to_f32( v.y        & 0xFFu), a1.x, p);
            p = fmaf(fp8_e4m3_to_f32((v.y >>  8) & 0xFFu), a1.y, p);
            p = fmaf(fp8_e4m3_to_f32((v.y >> 16) & 0xFFu), a1.z, p);
            p = fmaf(fp8_e4m3_to_f32((v.y >> 24) & 0xFFu), a1.w, p);
            p = fmaf(fp8_e4m3_to_f32( v.z        & 0xFFu), a2.x, p);
            p = fmaf(fp8_e4m3_to_f32((v.z >>  8) & 0xFFu), a2.y, p);
            p = fmaf(fp8_e4m3_to_f32((v.z >> 16) & 0xFFu), a2.z, p);
            p = fmaf(fp8_e4m3_to_f32((v.z >> 24) & 0xFFu), a2.w, p);
            p = fmaf(fp8_e4m3_to_f32( v.w        & 0xFFu), a3.x, p);
            p = fmaf(fp8_e4m3_to_f32((v.w >>  8) & 0xFFu), a3.y, p);
            p = fmaf(fp8_e4m3_to_f32((v.w >> 16) & 0xFFu), a3.z, p);
            p = fmaf(fp8_e4m3_to_f32((v.w >> 24) & 0xFFu), a3.w, p);
            acc = fmaf(p, sc, acc);
        }
    } else {
        for (uint32_t c = lane; c < K; c += 32u) {
            acc = fmaf(fp8_e4m3_to_f32(wr[c]) * __ldg(&sr[c / blk_k]), xr[c], acc);
        }
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_block_fp8(
    const uint8_t* __restrict__ wg, const float* __restrict__ sg,
    const uint8_t* __restrict__ wu, const float* __restrict__ su,
    const float* __restrict__ x, float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t blk_n, uint32_t blk_k,
    uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t k_blks = (K + blk_k - 1u) / blk_k;
    const float* sgr = sg + static_cast<size_t>(row / blk_n) * k_blks;
    const float* sur = su + static_cast<size_t>(row / blk_n) * k_blks;
    const uint4* g4 = reinterpret_cast<const uint4*>(wg + static_cast<size_t>(row) * K);
    const uint4* u4 = reinterpret_cast<const uint4*>(wu + static_cast<size_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
    const uint32_t k16 = K >> 4u;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t i = lane; i < k16; i += 32u) {
        uint4 vg = load_u4_l1_noalloc(g4, i), vu = load_u4_l1_noalloc(u4, i);
        uint32_t bk = (i << 4u) / blk_k;
        float scg = __ldg(&sgr[bk]), scu = __ldg(&sur[bk]);
        float4 a0 = x4[i * 4 + 0], a1 = x4[i * 4 + 1], a2 = x4[i * 4 + 2], a3 = x4[i * 4 + 3];
        float pg = 0.0f, pu = 0.0f;
        pg = fmaf(fp8_e4m3_to_f32( vg.x        & 0xFFu), a0.x, pg); pg = fmaf(fp8_e4m3_to_f32((vg.x >>  8) & 0xFFu), a0.y, pg);
        pg = fmaf(fp8_e4m3_to_f32((vg.x >> 16) & 0xFFu), a0.z, pg); pg = fmaf(fp8_e4m3_to_f32((vg.x >> 24) & 0xFFu), a0.w, pg);
        pg = fmaf(fp8_e4m3_to_f32( vg.y        & 0xFFu), a1.x, pg); pg = fmaf(fp8_e4m3_to_f32((vg.y >>  8) & 0xFFu), a1.y, pg);
        pg = fmaf(fp8_e4m3_to_f32((vg.y >> 16) & 0xFFu), a1.z, pg); pg = fmaf(fp8_e4m3_to_f32((vg.y >> 24) & 0xFFu), a1.w, pg);
        pg = fmaf(fp8_e4m3_to_f32( vg.z        & 0xFFu), a2.x, pg); pg = fmaf(fp8_e4m3_to_f32((vg.z >>  8) & 0xFFu), a2.y, pg);
        pg = fmaf(fp8_e4m3_to_f32((vg.z >> 16) & 0xFFu), a2.z, pg); pg = fmaf(fp8_e4m3_to_f32((vg.z >> 24) & 0xFFu), a2.w, pg);
        pg = fmaf(fp8_e4m3_to_f32( vg.w        & 0xFFu), a3.x, pg); pg = fmaf(fp8_e4m3_to_f32((vg.w >>  8) & 0xFFu), a3.y, pg);
        pg = fmaf(fp8_e4m3_to_f32((vg.w >> 16) & 0xFFu), a3.z, pg); pg = fmaf(fp8_e4m3_to_f32((vg.w >> 24) & 0xFFu), a3.w, pg);
        pu = fmaf(fp8_e4m3_to_f32( vu.x        & 0xFFu), a0.x, pu); pu = fmaf(fp8_e4m3_to_f32((vu.x >>  8) & 0xFFu), a0.y, pu);
        pu = fmaf(fp8_e4m3_to_f32((vu.x >> 16) & 0xFFu), a0.z, pu); pu = fmaf(fp8_e4m3_to_f32((vu.x >> 24) & 0xFFu), a0.w, pu);
        pu = fmaf(fp8_e4m3_to_f32( vu.y        & 0xFFu), a1.x, pu); pu = fmaf(fp8_e4m3_to_f32((vu.y >>  8) & 0xFFu), a1.y, pu);
        pu = fmaf(fp8_e4m3_to_f32((vu.y >> 16) & 0xFFu), a1.z, pu); pu = fmaf(fp8_e4m3_to_f32((vu.y >> 24) & 0xFFu), a1.w, pu);
        pu = fmaf(fp8_e4m3_to_f32( vu.z        & 0xFFu), a2.x, pu); pu = fmaf(fp8_e4m3_to_f32((vu.z >>  8) & 0xFFu), a2.y, pu);
        pu = fmaf(fp8_e4m3_to_f32((vu.z >> 16) & 0xFFu), a2.z, pu); pu = fmaf(fp8_e4m3_to_f32((vu.z >> 24) & 0xFFu), a2.w, pu);
        pu = fmaf(fp8_e4m3_to_f32( vu.w        & 0xFFu), a3.x, pu); pu = fmaf(fp8_e4m3_to_f32((vu.w >>  8) & 0xFFu), a3.y, pu);
        pu = fmaf(fp8_e4m3_to_f32((vu.w >> 16) & 0xFFu), a3.z, pu); pu = fmaf(fp8_e4m3_to_f32((vu.w >> 24) & 0xFFu), a3.w, pu);
        ag = fmaf(pg, scg, ag);
        au = fmaf(pu, scu, au);
    }
    float rg = warp_reduce_sum(ag), ru = warp_reduce_sum(au);
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(rg, ru, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(256, 4) void k_eng_dequant_block_fp8_to_bf16(
    const uint8_t* __restrict__ w, const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t N, uint32_t K, uint32_t blk_n, uint32_t blk_k, uint32_t row_off = 0u)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    uint32_t r = static_cast<uint32_t>(idx / K);
    uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(r) * K);
    uint32_t k_blks = (K + blk_k - 1u) / blk_k;
    float sc = scales[static_cast<size_t>((r + row_off) / blk_n) * k_blks + (c / blk_k)];
    dst_bf16[idx] = __float2bfloat16_rn(fp8_e4m3_to_f32(w[idx]) * sc);
}

/* ============================================================================
 * 2b. NVFP4 & MXFP4 Microscaled FP4 (E2M1 + F8_E4M3/UE8M0), bitsandbytes NF4,
 *     Prism Hadamard Bonsai (FWHT-512/1024), and DeepSeek MLA Kernels
 * ============================================================================ */

static __device__ __forceinline__ float fp4_e2m1_to_f32(uint32_t q) {
    uint32_t m = q & 7u;
    float v = (m < 4u) ? (0.5f * static_cast<float>(m))
            : ((m < 6u) ? static_cast<float>(m - 2u)
            : ((m == 6u) ? 4.0f : 6.0f));
    return (q & 8u) ? -v : v;
}

/* Unified OCP MX v1.0 UE8M0 scale decode (delegates to be_quant_math.cuh: e=0 -> 2^-127, e=255 -> qNaN) */
static __device__ __forceinline__ float ue8m0_to_f32(uint32_t c) {
    return decode_ue8m0_f32(static_cast<uint8_t>(c & 0xFFu));
}

static __device__ __forceinline__ float dot_fp4_u32_8(uint32_t word, const float4& a0, const float4& a1, float sc) {
    float p = 0.0f;
    p = fmaf(fp4_e2m1_to_f32( word        & 15u), a0.x, p);
    p = fmaf(fp4_e2m1_to_f32((word >>  4) & 15u), a0.y, p);
    p = fmaf(fp4_e2m1_to_f32((word >>  8) & 15u), a0.z, p);
    p = fmaf(fp4_e2m1_to_f32((word >> 12) & 15u), a0.w, p);
    p = fmaf(fp4_e2m1_to_f32((word >> 16) & 15u), a1.x, p);
    p = fmaf(fp4_e2m1_to_f32((word >> 20) & 15u), a1.y, p);
    p = fmaf(fp4_e2m1_to_f32((word >> 24) & 15u), a1.z, p);
    p = fmaf(fp4_e2m1_to_f32((word >> 28) & 15u), a1.w, p);
    return p * sc;
}

static __global__ __launch_bounds__(256, 4) void k_eng_embed_fp4_micro(
    const uint32_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    uint32_t M, uint32_t H, uint32_t is_nvfp4, float global_mult, float emb_scale)
{
    BE_PDL_ENTRY();
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || c >= H) return;
    const size_t tok = static_cast<size_t>(ids[m]);
    const uint32_t wpr = H >> 3u;
    const uint32_t gsh = is_nvfp4 ? 4u : 5u;
    const uint32_t gpr = H >> gsh;
    uint32_t word = w[tok * wpr + (c >> 3u)];
    uint32_t q = (word >> ((c & 7u) * 4u)) & 15u;
    uint8_t sb = scales[tok * gpr + (c >> gsh)];
    float sc = is_nvfp4 ? (fp8_e4m3_to_f32(sb) * global_mult) : ue8m0_to_f32(sb);
    out[static_cast<size_t>(m) * H + c] = fp4_e2m1_to_f32(q) * sc * emb_scale;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_fp4_micro(
    const uint32_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t is_nvfp4, float global_mult)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t wpr = K >> 3u;
    const uint32_t gsh = is_nvfp4 ? 4u : 5u;
    const uint32_t gpr = K >> gsh;
    const uint32_t* wr = w + static_cast<size_t>(row) * wpr;
    const uint8_t* sr = scales + static_cast<size_t>(row) * gpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    if ((K & 31u) == 0u && ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u)) {
        const uint4* w4p = reinterpret_cast<const uint4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const uint32_t n4 = K >> 5u;
        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
            uint4 v = load_u4_l1_noalloc(w4p, i4);
            float s0, s1;
            if (is_nvfp4) {
                s0 = fp8_e4m3_to_f32(__ldg(&sr[i4 * 2u + 0u])) * global_mult;
                s1 = fp8_e4m3_to_f32(__ldg(&sr[i4 * 2u + 1u])) * global_mult;
            } else {
                s0 = s1 = ue8m0_to_f32(__ldg(&sr[i4]));
            }
            acc += dot_fp4_u32_8(v.x, x4[i4 * 8u + 0u], x4[i4 * 8u + 1u], s0);
            acc += dot_fp4_u32_8(v.y, x4[i4 * 8u + 2u], x4[i4 * 8u + 3u], s0);
            acc += dot_fp4_u32_8(v.z, x4[i4 * 8u + 4u], x4[i4 * 8u + 5u], s1);
            acc += dot_fp4_u32_8(v.w, x4[i4 * 8u + 6u], x4[i4 * 8u + 7u], s1);
        }
    } else {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (uint32_t wi = lane; wi < wpr; wi += 32u) {
            uint32_t word = load_u32_l1_noalloc(wr, wi);
            uint32_t g = (wi << 3u) >> gsh;
            float sc = is_nvfp4 ? (fp8_e4m3_to_f32(__ldg(&sr[g])) * global_mult) : ue8m0_to_f32(__ldg(&sr[g]));
            acc += dot_fp4_u32_8(word, x4[wi * 2u + 0u], x4[wi * 2u + 1u], sc);
        }
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = sum;
}

static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_fp4_micro(
    const uint32_t* __restrict__ wg, const uint8_t* __restrict__ sg, float gmult_g,
    const uint32_t* __restrict__ wu, const uint8_t* __restrict__ su, float gmult_u,
    const float* __restrict__ x, float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t is_nvfp4, uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t wpr = K >> 3u;
    const uint32_t gsh = is_nvfp4 ? 4u : 5u;
    const uint32_t gpr = K >> gsh;
    const uint32_t* wgr = wg + static_cast<size_t>(row) * wpr;
    const uint32_t* wur = wu + static_cast<size_t>(row) * wpr;
    const uint8_t* sgr = sg + static_cast<size_t>(row) * gpr;
    const uint8_t* sur = su + static_cast<size_t>(row) * gpr;
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
    float ag = 0.0f, au = 0.0f;
    for (uint32_t wi = lane; wi < wpr; wi += 32u) {
        uint32_t gw = load_u32_l1_noalloc(wgr, wi);
        uint32_t uw = load_u32_l1_noalloc(wur, wi);
        uint32_t g = (wi << 3u) >> gsh;
        float scg = is_nvfp4 ? (fp8_e4m3_to_f32(__ldg(&sgr[g])) * gmult_g) : ue8m0_to_f32(__ldg(&sgr[g]));
        float scu = is_nvfp4 ? (fp8_e4m3_to_f32(__ldg(&sur[g])) * gmult_u) : ue8m0_to_f32(__ldg(&sur[g]));
        float4 a0 = x4[wi * 2u + 0u], a1 = x4[wi * 2u + 1u];
        ag += dot_fp4_u32_8(gw, a0, a1, scg);
        au += dot_fp4_u32_8(uw, a0, a1, scu);
    }
    float rg = warp_reduce_sum(ag), ru = warp_reduce_sum(au);
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(rg, ru, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(256, 4) void k_eng_dequant_fp4_micro_to_bf16(
    const uint32_t* __restrict__ w, const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t N, uint32_t K, uint32_t is_nvfp4, float global_mult)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    uint32_t r = static_cast<uint32_t>(idx / K);
    uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(r) * K);
    uint32_t wpr = K >> 3u, gsh = is_nvfp4 ? 4u : 5u, gpr = K >> gsh;
    uint32_t word = w[static_cast<size_t>(r) * wpr + (c >> 3u)];
    uint32_t q = (word >> ((c & 7u) * 4u)) & 15u;
    uint8_t sb = scales[static_cast<size_t>(r) * gpr + (c >> gsh)];
    float sc = is_nvfp4 ? (fp8_e4m3_to_f32(sb) * global_mult) : ue8m0_to_f32(sb);
    dst_bf16[idx] = __float2bfloat16_rn(fp4_e2m1_to_f32(q) * sc);
}

/* bitsandbytes NF4 / FP4 (packed U32 [N, K/8] + BF16 absmax [N, K/gs] + 16-entry F32 quant_map) */
static __device__ __forceinline__ float dot_nf4_u32_8(
    uint32_t word, const float* __restrict__ qmap, const float4& a0, const float4& a1, float sc)
{
    float p = 0.0f;
    p = fmaf(__ldg(&qmap[ word        & 15u]), a0.x, p);
    p = fmaf(__ldg(&qmap[(word >>  4) & 15u]), a0.y, p);
    p = fmaf(__ldg(&qmap[(word >>  8) & 15u]), a0.z, p);
    p = fmaf(__ldg(&qmap[(word >> 12) & 15u]), a0.w, p);
    p = fmaf(__ldg(&qmap[(word >> 16) & 15u]), a1.x, p);
    p = fmaf(__ldg(&qmap[(word >> 20) & 15u]), a1.y, p);
    p = fmaf(__ldg(&qmap[(word >> 24) & 15u]), a1.z, p);
    p = fmaf(__ldg(&qmap[(word >> 28) & 15u]), a1.w, p);
    return p * sc;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_nf4(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ absmax_bf16,
    const float* __restrict__ qmap,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t wpr = K >> 3u;
    const uint32_t gsh = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t gpr = K >> gsh;
    const uint32_t* wr = w + static_cast<size_t>(row) * wpr;
    const __nv_bfloat16* sr = absmax_bf16 + static_cast<size_t>(row) * gpr;
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
    float acc = 0.0f;
    for (uint32_t wi = lane; wi < wpr; wi += 32u) {
        uint32_t word = load_u32_l1_noalloc(wr, wi);
        float sc = __bfloat162float(__ldg(&sr[(wi << 3u) >> gsh]));
        acc += dot_nf4_u32_8(word, qmap, x4[wi * 2u + 0u], x4[wi * 2u + 1u], sc);
    }
    float sum = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = sum;
}

static __global__ __launch_bounds__(128, 4) void k_eng_fused_gate_up_act_nf4(
    const uint32_t* __restrict__ wg, const __nv_bfloat16* __restrict__ sg, const float* __restrict__ qmg,
    const uint32_t* __restrict__ wu, const __nv_bfloat16* __restrict__ su, const float* __restrict__ qmu,
    const float* __restrict__ x, float* __restrict__ act_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t gs, uint32_t act_kind, float clamp_limit)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t wpr = K >> 3u;
    const uint32_t gsh = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t gpr = K >> gsh;
    const uint32_t* wgr = wg + static_cast<size_t>(row) * wpr;
    const uint32_t* wur = wu + static_cast<size_t>(row) * wpr;
    const __nv_bfloat16* sgr = sg + static_cast<size_t>(row) * gpr;
    const __nv_bfloat16* sur = su + static_cast<size_t>(row) * gpr;
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
    float ag = 0.0f, au = 0.0f;
    for (uint32_t wi = lane; wi < wpr; wi += 32u) {
        uint32_t gw = load_u32_l1_noalloc(wgr, wi);
        uint32_t uw = load_u32_l1_noalloc(wur, wi);
        uint32_t g = (wi << 3u) >> gsh;
        float4 a0 = x4[wi * 2u + 0u], a1 = x4[wi * 2u + 1u];
        ag += dot_nf4_u32_8(gw, qmg, a0, a1, __bfloat162float(__ldg(&sgr[g])));
        au += dot_nf4_u32_8(uw, qmu, a0, a1, __bfloat162float(__ldg(&sur[g])));
    }
    float rg = warp_reduce_sum(ag), ru = warp_reduce_sum(au);
    if (lane == 0) act_out[static_cast<size_t>(m) * N + row] = apply_mlp_act_scalar(rg, ru, act_kind, clamp_limit);
}

static __global__ __launch_bounds__(256, 4) void k_eng_dequant_nf4_to_bf16(
    const uint32_t* __restrict__ w, const __nv_bfloat16* __restrict__ absmax_bf16,
    const float* __restrict__ qmap, __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t N, uint32_t K, uint32_t gs)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    uint32_t r = static_cast<uint32_t>(idx / K);
    uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(r) * K);
    uint32_t wpr = K >> 3u, gpr = K / gs;
    uint32_t word = w[static_cast<size_t>(r) * wpr + (c >> 3u)];
    uint32_t q = (word >> ((c & 7u) * 4u)) & 15u;
    float sc = __bfloat162float(absmax_bf16[static_cast<size_t>(r) * gpr + (c / gs)]);
    dst_bf16[idx] = __float2bfloat16_rn(__ldg(&qmap[q]) * sc);
}

/* Prism Hadamard Bonsai Block FWHT (B in {64, 128, 256, 512, 1024}):
 * inverse == 0 (Linear forward): out = FWHT_B(x * signs) / sqrt(B)
 * inverse != 0 (Embedding inv):  out = (FWHT_B(x) / sqrt(B)) * signs */
static __global__ __launch_bounds__(256, 4) void k_eng_prism_fwht_rows(
    const float* x,
    const float* __restrict__ signs,
    float* out,
    uint32_t M, uint32_t K, uint32_t blk_sz, uint32_t inverse)
{
    __shared__ float s_buf[1024];
    const uint32_t blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    const uint32_t col0 = blk * blk_sz;
    if (m >= M || col0 >= K) return;
    const size_t row_off = static_cast<size_t>(m) * K + col0;
    for (uint32_t i = tid; i < blk_sz; i += blockDim.x) {
        float v = x[row_off + i];
        if (inverse == 0u) v *= signs[col0 + i];
        s_buf[i] = v;
    }
    __syncthreads();
    for (uint32_t h = 1u; h < blk_sz; h <<= 1u) {
        for (uint32_t idx = tid; idx < (blk_sz >> 1u); idx += blockDim.x) {
            uint32_t i0 = ((idx / h) * (h << 1u)) + (idx % h);
            uint32_t i1 = i0 + h;
            float a = s_buf[i0], b = s_buf[i1];
            s_buf[i0] = a + b;
            s_buf[i1] = a - b;
        }
        __syncthreads();
    }
    const float norm = rsqrtf(static_cast<float>(blk_sz));
    for (uint32_t i = tid; i < blk_sz; i += blockDim.x) {
        float v = s_buf[i] * norm;
        if (inverse != 0u) v *= signs[col0 + i];
        out[row_off + i] = v;
    }
}

/* DeepSeek-V2 / V3 Multi-Head Latent Attention (MLA) helpers:
 * 1) Interleaved RoPE on trailing `pe_dim` of Q [M, QH, nope_dim + pe_dim] and shared k_pe [M, 1, pe_dim]
 * 2) Pack kv_full [M, QH, nope_dim + v_dim] + k_pe [M, pe_dim] -> K [M, QH, HD] & V [M, QH, HD]
 * 3) Slice V output [M, QH, HD] -> [M, QH * v_dim] */
static __global__ __launch_bounds__(256, 4) void k_eng_rmsnorm_strided(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    uint32_t M, uint32_t H, uint32_t in_stride, float eps)
{
    BE_PDL_ENTRY();
    __shared__ float sm[8];
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    const uint32_t warp = tid >> 5u, lane = tid & 31u;
    if (row >= M) return;
    const float* xr = x + static_cast<size_t>(row) * in_stride;
    float* yr = out + static_cast<size_t>(row) * H;
    float ss = 0.0f;
    for (uint32_t i = tid; i < H; i += blockDim.x) { float v = xr[i]; ss = fmaf(v, v, ss); }
    ss = warp_reduce_sum(ss);
    if (lane == 0u) sm[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float t = warp_reduce_sum((lane < (blockDim.x >> 5u)) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrtf(t / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (uint32_t i = tid; i < H; i += blockDim.x) yr[i] = xr[i] * inv * (w ? w[i] : 1.0f);
}

static __global__ __launch_bounds__(64, 4) void k_eng_mla_rope_pe(
    float* __restrict__ x, const float* __restrict__ inv_freqs,
    uint32_t M, uint32_t num_heads, uint32_t head_stride, uint32_t pe_offset, uint32_t pe_dim,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos, float theta, float mscale)
{
    const uint32_t h = blockIdx.x, m = blockIdx.y, p = threadIdx.x;
    const uint32_t half_p = pe_dim >> 1u;
    if (m >= M || h >= num_heads || p >= half_p) return;
    const uint32_t pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    float* xp = x + (static_cast<size_t>(m) * num_heads + h) * head_stride + pe_offset;
    float inv = inv_freqs ? inv_freqs[p] : powf(theta, -static_cast<float>(2u * p) / static_cast<float>(pe_dim));
    float s, c;
    be_sincosf_zerostack(static_cast<float>(pos) * inv, &s, &c);
    c *= mscale; s *= mscale;
    float x0 = xp[2u * p], x1 = xp[2u * p + 1u];
    xp[2u * p]      = x0 * c - x1 * s;
    xp[2u * p + 1u] = x0 * s + x1 * c;
}

static __global__ __launch_bounds__(256, 4) void k_eng_mla_pack_kv(
    const float* __restrict__ kv_full, /* [M, QH, nope_dim + v_dim] */
    const float* __restrict__ k_pe,    /* [M, kv_lora_rank + pe_dim], pe at offset kv_lora_rank */
    float* __restrict__ k_out,         /* [M, QH, HD] where HD = nope_dim + pe_dim */
    float* __restrict__ v_out,         /* [M, QH, HD] */
    uint32_t M, uint32_t QH, uint32_t nope_dim, uint32_t pe_dim, uint32_t v_dim, uint32_t kv_lora_rank)
{
    const uint32_t HD = nope_dim + pe_dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * QH * HD;
    if (idx >= tot) return;
    const uint32_t d = static_cast<uint32_t>(idx % HD);
    const size_t mh = idx / HD;
    const uint32_t h = static_cast<uint32_t>(mh % QH);
    const uint32_t m = static_cast<uint32_t>(mh / QH);
    const float* kv_h = kv_full + (static_cast<size_t>(m) * QH + h) * (nope_dim + v_dim);
    const float* pe_m = k_pe + static_cast<size_t>(m) * (kv_lora_rank + pe_dim) + kv_lora_rank;
    k_out[idx] = (d < nope_dim) ? kv_h[d] : pe_m[d - nope_dim];
    v_out[idx] = (d < v_dim) ? kv_h[nope_dim + d] : 0.0f;
}

static __global__ __launch_bounds__(256, 4) void k_eng_mla_slice_v(
    const float* __restrict__ attn_in, /* [M, QH, HD] */
    float* __restrict__ v_compact,     /* [M, QH * v_dim] */
    uint32_t M, uint32_t QH, uint32_t HD, uint32_t v_dim)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * QH * v_dim;
    if (idx >= tot) return;
    const uint32_t d = static_cast<uint32_t>(idx % v_dim);
    const size_t mh = idx / v_dim;
    v_compact[idx] = attn_in[mh * HD + d];
}

/* Vectorized 128-bit Dequantize JANG Affine -> BF16 scratch for cuBLASLt Tensor Core Prefill! */
static __global__ __launch_bounds__(256, 4) void k_eng_dequant_affine_to_bf16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    const uint32_t gpr = K / gs;
    if ((bits == 4u || bits == 2u || bits == 8u) && (K & 7u) == 0u && (gs & 7u) == 0u) {
        const uint32_t k8 = K >> 3u;
        const size_t idx8 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t tot8 = static_cast<size_t>(N) * k8;
        if (idx8 >= tot8) return;
        const uint32_t r = static_cast<uint32_t>(idx8 / k8);
        const uint32_t c8 = static_cast<uint32_t>(idx8 - static_cast<size_t>(r) * k8);
        const uint32_t c0 = c8 << 3u;
        const uint32_t g = c0 / gs;
        const float sc = __bfloat162float(__ldg(&scales[static_cast<size_t>(r) * gpr + g]));
        const float bi = __bfloat162float(__ldg(&biases[static_cast<size_t>(r) * gpr + g]));
        const uint32_t* wr = w + static_cast<size_t>(r) * wpr;
        __nv_bfloat162 o0, o1, o2, o3;
        if (bits == 4u) {
            const uint32_t word = __ldg(&wr[c8]);
            o0 = __floats2bfloat162_rn(fmaf(static_cast<float>(word & 0xFu), sc, bi), fmaf(static_cast<float>((word >> 4) & 0xFu), sc, bi));
            o1 = __floats2bfloat162_rn(fmaf(static_cast<float>((word >> 8) & 0xFu), sc, bi), fmaf(static_cast<float>((word >> 12) & 0xFu), sc, bi));
            o2 = __floats2bfloat162_rn(fmaf(static_cast<float>((word >> 16) & 0xFu), sc, bi), fmaf(static_cast<float>((word >> 20) & 0xFu), sc, bi));
            o3 = __floats2bfloat162_rn(fmaf(static_cast<float>((word >> 24) & 0xFu), sc, bi), fmaf(static_cast<float>(word >> 28), sc, bi));
        } else if (bits == 2u) {
            const uint32_t word = (__ldg(&wr[c8 >> 1u]) >> ((c8 & 1u) * 16u)) & 0xFFFFu;
            o0 = __floats2bfloat162_rn(fmaf(static_cast<float>(word & 0x3u), sc, bi), fmaf(static_cast<float>((word >> 2) & 0x3u), sc, bi));
            o1 = __floats2bfloat162_rn(fmaf(static_cast<float>((word >> 4) & 0x3u), sc, bi), fmaf(static_cast<float>((word >> 6) & 0x3u), sc, bi));
            o2 = __floats2bfloat162_rn(fmaf(static_cast<float>((word >> 8) & 0x3u), sc, bi), fmaf(static_cast<float>((word >> 10) & 0x3u), sc, bi));
            o3 = __floats2bfloat162_rn(fmaf(static_cast<float>((word >> 12) & 0x3u), sc, bi), fmaf(static_cast<float>(word >> 14), sc, bi));
        } else {
            const uint2 w2 = reinterpret_cast<const uint2*>(wr)[c8];
            o0 = __floats2bfloat162_rn(fmaf(static_cast<float>(w2.x & 0xFFu), sc, bi), fmaf(static_cast<float>((w2.x >> 8) & 0xFFu), sc, bi));
            o1 = __floats2bfloat162_rn(fmaf(static_cast<float>((w2.x >> 16) & 0xFFu), sc, bi), fmaf(static_cast<float>(w2.x >> 24), sc, bi));
            o2 = __floats2bfloat162_rn(fmaf(static_cast<float>(w2.y & 0xFFu), sc, bi), fmaf(static_cast<float>((w2.y >> 8) & 0xFFu), sc, bi));
            o3 = __floats2bfloat162_rn(fmaf(static_cast<float>((w2.y >> 16) & 0xFFu), sc, bi), fmaf(static_cast<float>(w2.y >> 24), sc, bi));
        }
        uint32_t u0, u1, u2, u3;
        memcpy(&u0, &o0, 4); memcpy(&u1, &o1, 4); memcpy(&u2, &o2, 4); memcpy(&u3, &o3, 4);
        reinterpret_cast<uint4*>(dst_bf16)[idx8] = make_uint4(u0, u1, u2, u3);
        return;
    }
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    uint32_t r = static_cast<uint32_t>(idx / K);
    uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(r) * K);
    const uint32_t* wr = w + static_cast<size_t>(r) * wpr;
    uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
    uint32_t mask = (1u << bits) - 1u;
    uint32_t q = wr[wi] >> sh;
    if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
    q &= mask;
    uint32_t g = c / gs;
    float sc = __bfloat162float(scales[static_cast<size_t>(r) * gpr + g]);
    float bi = __bfloat162float(biases[static_cast<size_t>(r) * gpr + g]);
    dst_bf16[idx] = __float2bfloat16_rn(fmaf(static_cast<float>(q), sc, bi));
}

static __global__ __launch_bounds__(256, 4) void k_eng_dequant_bf12_to_bf16(
    const uint32_t* __restrict__ w12, __nv_bfloat16* __restrict__ dst_bf16, uint32_t N, uint32_t K)
{
    size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot_g = static_cast<size_t>(N) * (K >> 3u);
    if (g >= tot_g) return;
    const uint32_t w0 = w12[g * 3u + 0u], w1 = w12[g * 3u + 1u], w2 = w12[g * 3u + 2u];
    uint16_t* dp = reinterpret_cast<uint16_t*>(dst_bf16) + g * 8u;
    dp[0] = static_cast<uint16_t>((w0 & 0x0FFFu) << 4);
    dp[1] = static_cast<uint16_t>(((w0 >> 12) & 0x0FFFu) << 4);
    dp[2] = static_cast<uint16_t>((((w0 >> 24) | ((w1 & 0xFu) << 8)) & 0x0FFFu) << 4);
    dp[3] = static_cast<uint16_t>(((w1 >> 4) & 0x0FFFu) << 4);
    dp[4] = static_cast<uint16_t>(((w1 >> 16) & 0x0FFFu) << 4);
    dp[5] = static_cast<uint16_t>((((w1 >> 28) | ((w2 & 0xFFu) << 4)) & 0x0FFFu) << 4);
    dp[6] = static_cast<uint16_t>(((w2 >> 8) & 0x0FFFu) << 4);
    dp[7] = static_cast<uint16_t>(((w2 >> 20) & 0x0FFFu) << 4);
}

/* ============================================================================
 * 3. Production KV Cache Append & Attention (Default FP8 E4M3, BF16, Compact TQ4)
 * ============================================================================ */

/* Append M tokens into Default FP8 E4M3 KV cache (slot-strided + optional circular SWA ring!) */
static __device__ __forceinline__ void d_eng_kv_append_fp8(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scale,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scale,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_kv_heads, uint32_t head_dim, uint32_t max_seq, uint32_t slot,
    uint32_t kv_ring_cap)
{
    const uint32_t gph = head_dim >> 5u;
    const uint32_t m = blockIdx.y;
    const uint32_t hg = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || hg >= num_kv_heads * gph) return;
    const uint32_t kvh = hg / gph;
    const uint32_t g = hg - kvh * gph;
    const uint32_t pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    if (pos >= max_seq) return;
    const uint32_t kv_stride = (kv_ring_cap > 0u) ? kv_ring_cap : max_seq;
    const uint32_t dst_pos   = (kv_ring_cap > 0u) ? (pos % kv_ring_cap) : pos;

    const size_t src_off = (static_cast<size_t>(m) * num_kv_heads + kvh) * head_dim + g * 32u + lane;
    const size_t dst_head = (static_cast<size_t>(slot) * kv_stride + dst_pos) * num_kv_heads + kvh;
    const size_t dst_off = dst_head * head_dim + g * 32u + lane;
    const size_t dst_s   = dst_head * gph + g;

    float kv = k_src[src_off];
    float kamax = warp_reduce_max(fabsf(kv));
    float ksc = (kamax > 0.0f) ? (kamax / 448.0f) : 1.0f;
    float kinv = (kamax > 0.0f) ? (448.0f / kamax) : 0.0f;
    k_cache[dst_off] = f32_to_fp8_e4m3(kv * kinv);
    if (lane == 0) k_scale[dst_s] = ksc;

    float vv = v_src[src_off];
    float vamax = warp_reduce_max(fabsf(vv));
    float vsc = (vamax > 0.0f) ? (vamax / 448.0f) : 1.0f;
    float vinv = (vamax > 0.0f) ? (448.0f / vamax) : 0.0f;
    v_cache[dst_off] = f32_to_fp8_e4m3(vv * vinv);
    if (lane == 0) v_scale[dst_s] = vsc;
}

static __global__ __launch_bounds__(32, 4) void k_eng_kv_append_fp8(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scale,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scale,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_kv_heads, uint32_t head_dim, uint32_t max_seq, uint32_t slot)
{
    BE_PDL_ENTRY();
    d_eng_kv_append_fp8(k_src, v_src, k_cache, k_scale, v_cache, v_scale,
                        M, start_pos, d_start_pos, num_kv_heads, head_dim, max_seq, slot, 0u);
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(32, 4) void k_eng_kv_append_fp8_ring(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scale,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scale,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_kv_heads, uint32_t head_dim, uint32_t max_seq, uint32_t slot,
    uint32_t kv_ring_cap)
{
    BE_PDL_ENTRY();
    d_eng_kv_append_fp8(k_src, v_src, k_cache, k_scale, v_cache, v_scale,
                        M, start_pos, d_start_pos, num_kv_heads, head_dim, max_seq, slot, kv_ring_cap);
    BE_PDL_TAIL();
}

/* Append M tokens into Lossless BF16 KV cache (supports optional circular SWA ring!) */
static __device__ __forceinline__ void d_eng_kv_append_bf16(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_kv_heads, uint32_t head_dim, uint32_t max_seq, uint32_t slot,
    uint32_t kv_ring_cap)
{
    const uint32_t m = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = num_kv_heads * head_dim;
    if (m >= M || i >= stride) return;
    const uint32_t pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    if (pos >= max_seq) return;
    const uint32_t kv_stride = (kv_ring_cap > 0u) ? kv_ring_cap : max_seq;
    const uint32_t dst_pos   = (kv_ring_cap > 0u) ? (pos % kv_ring_cap) : pos;
    const size_t dst = (static_cast<size_t>(slot) * kv_stride + dst_pos) * stride + i;
    const size_t src = static_cast<size_t>(m) * stride + i;
    k_cache[dst] = __float2bfloat16_rn(k_src[src]);
    v_cache[dst] = __float2bfloat16_rn(v_src[src]);
}

static __global__ __launch_bounds__(256, 4) void k_eng_kv_append_bf16(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_kv_heads, uint32_t head_dim, uint32_t max_seq, uint32_t slot)
{
    BE_PDL_ENTRY();
    d_eng_kv_append_bf16(k_src, v_src, k_cache, v_cache,
                         M, start_pos, d_start_pos, num_kv_heads, head_dim, max_seq, slot, 0u);
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_eng_kv_append_bf16_ring(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_kv_heads, uint32_t head_dim, uint32_t max_seq, uint32_t slot,
    uint32_t kv_ring_cap)
{
    BE_PDL_ENTRY();
    d_eng_kv_append_bf16(k_src, v_src, k_cache, v_cache,
                         M, start_pos, d_start_pos, num_kv_heads, head_dim, max_seq, slot, kv_ring_cap);
    BE_PDL_TAIL();
}

/* Append M tokens into Compact TQ4 (FWHT32 4-bit word-packed) KV cache (supports circular SWA ring!) */
static __device__ __forceinline__ void d_eng_kv_append_tq4(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    uint32_t* __restrict__ k_cache,
    float* __restrict__ k_scale,
    uint32_t* __restrict__ v_cache,
    float* __restrict__ v_scale,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_kv_heads, uint32_t head_dim, uint32_t max_seq, uint32_t slot,
    uint32_t kv_ring_cap)
{
    const uint32_t gph = head_dim >> 5u;
    const uint32_t m = blockIdx.y;
    const uint32_t hg = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || hg >= num_kv_heads * gph) return;
    const uint32_t kvh = hg / gph;
    const uint32_t g = hg - kvh * gph;
    const uint32_t pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    if (pos >= max_seq) return;
    const uint32_t kv_stride = (kv_ring_cap > 0u) ? kv_ring_cap : max_seq;
    const uint32_t dst_pos   = (kv_ring_cap > 0u) ? (pos % kv_ring_cap) : pos;

    const size_t src_off = (static_cast<size_t>(m) * num_kv_heads + kvh) * head_dim + g * 32u + lane;
    const size_t dst_grp = ((static_cast<size_t>(slot) * kv_stride + dst_pos) * num_kv_heads + kvh) * gph + g;
    const uint32_t sub = lane & 7u;

    auto pack_one = [&](float raw, uint32_t* dst_w, float* dst_s) {
        float xr = warp_fwht32(raw, lane);
        float amax = warp_reduce_max(fabsf(xr));
        float sc = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        int qi = __float2int_rn(fminf(fmaxf(xr * inv, -7.0f), 7.0f));
        uint32_t nib = static_cast<uint32_t>(qi + 8) & 15u;
        uint32_t word = nib << (sub * 4u);
        word |= __shfl_xor_sync(0xffffffffu, word, 1);
        word |= __shfl_xor_sync(0xffffffffu, word, 2);
        word |= __shfl_xor_sync(0xffffffffu, word, 4);
        if (sub == 0u) dst_w[dst_grp * 4u + (lane >> 3u)] = word;
        if (lane == 0u) dst_s[dst_grp] = sc;
    };
    pack_one(k_src[src_off], k_cache, k_scale);
    pack_one(v_src[src_off], v_cache, v_scale);
}

static __global__ __launch_bounds__(32, 4) void k_eng_kv_append_tq4(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    uint32_t* __restrict__ k_cache,
    float* __restrict__ k_scale,
    uint32_t* __restrict__ v_cache,
    float* __restrict__ v_scale,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_kv_heads, uint32_t head_dim, uint32_t max_seq, uint32_t slot)
{
    BE_PDL_ENTRY();
    d_eng_kv_append_tq4(k_src, v_src, k_cache, k_scale, v_cache, v_scale,
                        M, start_pos, d_start_pos, num_kv_heads, head_dim, max_seq, slot, 0u);
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(32, 4) void k_eng_kv_append_tq4_ring(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    uint32_t* __restrict__ k_cache,
    float* __restrict__ k_scale,
    uint32_t* __restrict__ v_cache,
    float* __restrict__ v_scale,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_kv_heads, uint32_t head_dim, uint32_t max_seq, uint32_t slot,
    uint32_t kv_ring_cap)
{
    BE_PDL_ENTRY();
    d_eng_kv_append_tq4(k_src, v_src, k_cache, k_scale, v_cache, v_scale,
                        M, start_pos, d_start_pos, num_kv_heads, head_dim, max_seq, slot, kv_ring_cap);
    BE_PDL_TAIL();
}

/* Unified Causal GQA/MQA SDPA for Default FP8 E4M3 KV (supports Case-B replicated KV & SWA circular ring!) */
static __global__ __launch_bounds__(32, 4) void k_eng_sdpa_fp8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const float* __restrict__ gate,
    float* __restrict__ out,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t max_seq, uint32_t slot, float attn_scale, float softcap, uint32_t window,
    uint32_t q_head_start = 0u, uint32_t global_gqa = 0u, uint32_t kv_ring_cap = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t qh = blockIdx.x;
    const uint32_t m  = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (qh >= num_q_heads || m >= M || num_kv_heads == 0u ||
        (global_gqa == 0u && num_q_heads < num_kv_heads) || head_dim < 32u) return;
    const uint32_t q_pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t seq_len = q_pos + 1u;
    const uint32_t t0 = (window > 0u && seq_len > window) ? (seq_len - window) : 0u;
    const uint32_t gqa = (global_gqa > 0u) ? global_gqa : (num_q_heads / num_kv_heads);
    const uint32_t kvh = (q_head_start + qh) / gqa;
    if (kvh >= num_kv_heads) return;
    const uint32_t gph = head_dim >> 5u;
    const size_t q_off = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
    const float* qp = q + q_off;
    float* op = out + q_off;
    const float* gp = gate ? (gate + q_off) : nullptr;
    const uint32_t kv_stride = (kv_ring_cap > 0u) ? kv_ring_cap : max_seq;
    const size_t slot_off = static_cast<size_t>(slot) * kv_stride;
    const bool ring_pow2 = (kv_ring_cap > 0u) && ((kv_ring_cap & (kv_ring_cap - 1u)) == 0u);
    const uint32_t ring_mask = kv_ring_cap - 1u;

    if (gph <= 8u) {
        float qv[8], acc[8];
        #pragma unroll
        for (uint32_t g = 0; g < 8u; g++) {
            qv[g] = (g < gph) ? qp[g * 32u + lane] : 0.0f;
            acc[g] = 0.0f;
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;
        for (uint32_t t = t0; t < seq_len; t++) {
            const uint32_t ts = (kv_ring_cap == 0u) ? t : (ring_pow2 ? (t & ring_mask) : (t % kv_ring_cap));
            const size_t kv_h = (slot_off + ts) * num_kv_heads + kvh;
            const size_t kv_b = kv_h * head_dim;
            const size_t s_b  = kv_h * gph;
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t g = 0; g < 8u; g++) {
                if (g < gph) {
                    float kv = fp8_e4m3_to_f32(k_cache[kv_b + g * 32u + lane]) * k_scale[s_b + g];
                    dot = fmaf(qv[g], kv, dot);
                }
            }
            float score = warp_reduce_sum(dot) * attn_scale;
            if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
            float m_new = fmaxf(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            float beta  = expf(score - m_new);
            l_sum = l_sum * alpha + beta;
            #pragma unroll
            for (uint32_t g = 0; g < 8u; g++) {
                if (g < gph) {
                    float vv = fp8_e4m3_to_f32(v_cache[kv_b + g * 32u + lane]) * v_scale[s_b + g];
                    acc[g] = acc[g] * alpha + beta * vv;
                }
            }
            m_max = m_new;
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (uint32_t g = 0; g < 8u; g++) {
            if (g < gph) {
                float v = acc[g] * inv_l;
                if (gp) v *= sigmoid_f32(gp[g * 32u + lane]);
                op[g * 32u + lane] = v;
            }
        }
    } else {
        for (uint32_t g0 = 0u; g0 < gph; g0 += 8u) {
            float acc[8];
            #pragma unroll
            for (uint32_t u = 0u; u < 8u; u++) acc[u] = 0.0f;
            float m_max = -INFINITY;
            float l_sum = 0.0f;
            for (uint32_t t = t0; t < seq_len; t++) {
                const uint32_t ts = (kv_ring_cap == 0u) ? t : (ring_pow2 ? (t & ring_mask) : (t % kv_ring_cap));
                const size_t kv_h = (slot_off + ts) * num_kv_heads + kvh;
                const size_t kv_b = kv_h * head_dim;
                const size_t s_b  = kv_h * gph;
                float dot = 0.0f;
                for (uint32_t g = 0u; g < gph; g++) {
                    float kv = fp8_e4m3_to_f32(k_cache[kv_b + g * 32u + lane]) * k_scale[s_b + g];
                    dot = fmaf(qp[g * 32u + lane], kv, dot);
                }
                float score = warp_reduce_sum(dot) * attn_scale;
                if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
                float m_new = fmaxf(m_max, score);
                float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                float beta  = expf(score - m_new);
                l_sum = l_sum * alpha + beta;
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; u++) {
                    const uint32_t g = g0 + u;
                    if (g < gph) {
                        float vv = fp8_e4m3_to_f32(v_cache[kv_b + g * 32u + lane]) * v_scale[s_b + g];
                        acc[u] = acc[u] * alpha + beta * vv;
                    }
                }
                m_max = m_new;
            }
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 8u; u++) {
                const uint32_t g = g0 + u;
                if (g < gph) {
                    float v = acc[u] * inv_l;
                    if (gp) v *= sigmoid_f32(gp[g * 32u + lane]);
                    op[g * 32u + lane] = v;
                }
            }
        }
    }
}

/* Unified Causal GQA/MQA SDPA for Lossless BF16 KV (supports Case-B replicated KV & SWA circular ring!) */
static __global__ __launch_bounds__(32, 4) void k_eng_sdpa_bf16(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t max_seq, uint32_t slot, float attn_scale, float softcap, uint32_t window,
    uint32_t q_head_start = 0u, uint32_t global_gqa = 0u, uint32_t kv_ring_cap = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t qh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    if (qh >= num_q_heads || m >= M || num_kv_heads == 0u ||
        (global_gqa == 0u && num_q_heads < num_kv_heads) || head_dim == 0u) return;
    const uint32_t q_pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t seq_len = q_pos + 1u;
    const uint32_t t0 = (window > 0u && seq_len > window) ? (seq_len - window) : 0u;
    const uint32_t gqa = (global_gqa > 0u) ? global_gqa : (num_q_heads / num_kv_heads);
    const uint32_t kvh = (q_head_start + qh) / gqa;
    if (kvh >= num_kv_heads) return;
    const uint32_t gph = (head_dim + 31u) >> 5u;
    const size_t q_off = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
    const float* qp = q + q_off;
    float* op = out + q_off;
    const float* gp = gate ? (gate + q_off) : nullptr;
    const uint32_t kv_stride = (kv_ring_cap > 0u) ? kv_ring_cap : max_seq;
    const size_t slot_off = static_cast<size_t>(slot) * kv_stride;
    const bool ring_pow2 = (kv_ring_cap > 0u) && ((kv_ring_cap & (kv_ring_cap - 1u)) == 0u);
    const uint32_t ring_mask = kv_ring_cap - 1u;

    if (gph <= 8u) {
        float qv[8], acc[8];
        #pragma unroll
        for (uint32_t g = 0; g < 8u; g++) {
            const uint32_t d = g * 32u + lane;
            qv[g] = (d < head_dim) ? qp[d] : 0.0f;
            acc[g] = 0.0f;
        }

        float m_max = -INFINITY, l_sum = 0.0f;
        for (uint32_t t = t0; t < seq_len; t++) {
            const uint32_t ts = (kv_ring_cap == 0u) ? t : (ring_pow2 ? (t & ring_mask) : (t % kv_ring_cap));
            const size_t kv_b = ((slot_off + ts) * num_kv_heads + kvh) * head_dim;
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t g = 0; g < 8u; g++) {
                const uint32_t d = g * 32u + lane;
                if (d < head_dim) dot = fmaf(qv[g], __bfloat162float(k_cache[kv_b + d]), dot);
            }
            float score = warp_reduce_sum(dot) * attn_scale;
            if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
            float m_new = fmaxf(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            float beta  = expf(score - m_new);
            l_sum = l_sum * alpha + beta;
            #pragma unroll
            for (uint32_t g = 0; g < 8u; g++) {
                const uint32_t d = g * 32u + lane;
                if (d < head_dim) acc[g] = acc[g] * alpha + beta * __bfloat162float(v_cache[kv_b + d]);
            }
            m_max = m_new;
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (uint32_t g = 0; g < 8u; g++) {
            const uint32_t d = g * 32u + lane;
            if (d < head_dim) {
                float v = acc[g] * inv_l;
                if (gp) v *= sigmoid_f32(gp[d]);
                op[d] = v;
            }
        }
    } else {
        for (uint32_t g0 = 0u; g0 < gph; g0 += 8u) {
            float acc[8];
            #pragma unroll
            for (uint32_t u = 0u; u < 8u; u++) acc[u] = 0.0f;
            float m_max = -INFINITY, l_sum = 0.0f;
            for (uint32_t t = t0; t < seq_len; t++) {
                const uint32_t ts = (kv_ring_cap == 0u) ? t : (ring_pow2 ? (t & ring_mask) : (t % kv_ring_cap));
                const size_t kv_b = ((slot_off + ts) * num_kv_heads + kvh) * head_dim;
                float dot = 0.0f;
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    dot = fmaf(qp[d], __bfloat162float(k_cache[kv_b + d]), dot);
                }
                float score = warp_reduce_sum(dot) * attn_scale;
                if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
                float m_new = fmaxf(m_max, score);
                float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                float beta  = expf(score - m_new);
                l_sum = l_sum * alpha + beta;
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; u++) {
                    const uint32_t d = (g0 + u) * 32u + lane;
                    if (d < head_dim) acc[u] = acc[u] * alpha + beta * __bfloat162float(v_cache[kv_b + d]);
                }
                m_max = m_new;
            }
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 8u; u++) {
                const uint32_t d = (g0 + u) * 32u + lane;
                if (d < head_dim) {
                    float v = acc[u] * inv_l;
                    if (gp) v *= sigmoid_f32(gp[d]);
                    op[d] = v;
                }
            }
        }
    }
}

/* Unified Causal GQA/MQA SDPA for Compact TQ4 (FWHT32 4-bit) KV (supports Case-B & SWA circular ring!) */
static __global__ __launch_bounds__(32, 4) void k_eng_sdpa_tq4(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const uint32_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const float* __restrict__ gate,
    float* __restrict__ out,
    uint32_t M, uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t max_seq, uint32_t slot, float attn_scale, float softcap, uint32_t window,
    uint32_t q_head_start = 0u, uint32_t global_gqa = 0u, uint32_t kv_ring_cap = 0u)
{
    BE_PDL_ENTRY();
    const uint32_t qh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    if (qh >= num_q_heads || m >= M || num_kv_heads == 0u ||
        (global_gqa == 0u && num_q_heads < num_kv_heads) || head_dim < 32u) return;
    const uint32_t q_pos = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t seq_len = q_pos + 1u;
    const uint32_t t0 = (window > 0u && seq_len > window) ? (seq_len - window) : 0u;
    const uint32_t gqa = (global_gqa > 0u) ? global_gqa : (num_q_heads / num_kv_heads);
    const uint32_t kvh = (q_head_start + qh) / gqa;
    if (kvh >= num_kv_heads) return;
    const uint32_t gph = head_dim >> 5u;
    const size_t q_off = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
    const float* qp = q + q_off;
    float* op = out + q_off;
    const float* gp = gate ? (gate + q_off) : nullptr;
    const uint32_t kv_stride = (kv_ring_cap > 0u) ? kv_ring_cap : max_seq;
    const size_t slot_off = static_cast<size_t>(slot) * kv_stride;
    const bool ring_pow2 = (kv_ring_cap > 0u) && ((kv_ring_cap & (kv_ring_cap - 1u)) == 0u);
    const uint32_t ring_mask = kv_ring_cap - 1u;
    const uint32_t w_idx = lane >> 3u, w_sh = (lane & 7u) * 4u;

    if (gph <= 8u) {
        float qr[8], acc[8];
        #pragma unroll
        for (uint32_t g = 0; g < 8u; g++) {
            qr[g] = (g < gph) ? warp_fwht32(qp[g * 32u + lane], lane) : 0.0f;
            acc[g] = 0.0f;
        }

        float m_max = -INFINITY, l_sum = 0.0f;
        for (uint32_t t = t0; t < seq_len; t++) {
            const uint32_t ts = (kv_ring_cap == 0u) ? t : (ring_pow2 ? (t & ring_mask) : (t % kv_ring_cap));
            const size_t s_b = ((slot_off + ts) * num_kv_heads + kvh) * gph;
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t g = 0; g < 8u; g++) {
                if (g < gph) {
                    const size_t grp = s_b + g;
                    int kq = static_cast<int>((k_cache[grp * 4u + w_idx] >> w_sh) & 15u) - 8;
                    dot = fmaf(qr[g], static_cast<float>(kq) * k_scale[grp], dot);
                }
            }
            float score = warp_reduce_sum(dot) * attn_scale;
            if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
            float m_new = fmaxf(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            float beta  = expf(score - m_new);
            l_sum = l_sum * alpha + beta;
            #pragma unroll
            for (uint32_t g = 0; g < 8u; g++) {
                if (g < gph) {
                    const size_t grp = s_b + g;
                    int vq = static_cast<int>((v_cache[grp * 4u + w_idx] >> w_sh) & 15u) - 8;
                    acc[g] = acc[g] * alpha + beta * (static_cast<float>(vq) * v_scale[grp]);
                }
            }
            m_max = m_new;
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (uint32_t g = 0; g < 8u; g++) {
            if (g < gph) {
                float v = warp_fwht32(acc[g] * inv_l, lane);
                if (gp) v *= sigmoid_f32(gp[g * 32u + lane]);
                op[g * 32u + lane] = v;
            }
        }
    } else {
        for (uint32_t g0 = 0u; g0 < gph; g0 += 8u) {
            float acc[8];
            #pragma unroll
            for (uint32_t u = 0u; u < 8u; u++) acc[u] = 0.0f;
            float m_max = -INFINITY, l_sum = 0.0f;
            for (uint32_t t = t0; t < seq_len; t++) {
                const uint32_t ts = (kv_ring_cap == 0u) ? t : (ring_pow2 ? (t & ring_mask) : (t % kv_ring_cap));
                const size_t s_b = ((slot_off + ts) * num_kv_heads + kvh) * gph;
                float dot = 0.0f;
                for (uint32_t g = 0u; g < gph; g++) {
                    const size_t grp = s_b + g;
                    const float qrg = warp_fwht32(qp[g * 32u + lane], lane);
                    int kq = static_cast<int>((k_cache[grp * 4u + w_idx] >> w_sh) & 15u) - 8;
                    dot = fmaf(qrg, static_cast<float>(kq) * k_scale[grp], dot);
                }
                float score = warp_reduce_sum(dot) * attn_scale;
                if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
                float m_new = fmaxf(m_max, score);
                float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                float beta  = expf(score - m_new);
                l_sum = l_sum * alpha + beta;
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; u++) {
                    const uint32_t g = g0 + u;
                    if (g < gph) {
                        const size_t grp = s_b + g;
                        int vq = static_cast<int>((v_cache[grp * 4u + w_idx] >> w_sh) & 15u) - 8;
                        acc[u] = acc[u] * alpha + beta * (static_cast<float>(vq) * v_scale[grp]);
                    }
                }
                m_max = m_new;
            }
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 8u; u++) {
                const uint32_t g = g0 + u;
                if (g < gph) {
                    float v = warp_fwht32(acc[u] * inv_l, lane);
                    if (gp) v *= sigmoid_f32(gp[g * 32u + lane]);
                    op[g * 32u + lane] = v;
                }
            }
        }
    }
}

/* 1-Launch Ring-Aware Fused QK-Norm + RoPE + KV-Append (FP8 / BF16 / TQ4, zero extra launches on SWA ring!) */
static __global__ __launch_bounds__(32, 8) void k_eng_qknorm_rope_kv_append_ring(
    float* __restrict__ q,
    const float* __restrict__ q_gate_packed,
    float* __restrict__ gate_out,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    void*  __restrict__ k_cache,
    float* __restrict__ k_scale,
    void*  __restrict__ v_cache,
    float* __restrict__ v_scale,
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, uint32_t rope_dim,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t kv_ring_cap, uint32_t slot, uint32_t kv_mode,
    float rms_eps, uint32_t unit_offset, uint32_t apply_rope,
    float rope_theta, float rope_scale, float rope_mscale)
{
    BE_PDL_ENTRY();
    const uint32_t h_idx = blockIdx.x;
    const uint32_t m     = blockIdx.y;
    const uint32_t lane  = threadIdx.x;
    const uint32_t gph   = head_dim >> 5u;
    if (m < M && h_idx < num_q_heads + num_kv_heads && gph > 0u && gph <= 8u) {

    const uint32_t pos       = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t half_r    = rope_dim >> 1u;
    const float    rpos      = static_cast<float>(pos) / rope_scale;
    const float    inv_rdim  = 1.0f / static_cast<float>(rope_dim);
    const float    log_th    = (apply_rope && !inv_freq && rope_theta > 0.0f) ? logf(rope_theta) : 0.0f;

    auto rot_pair = [&](float& a, float& b, uint32_t g) {
        const uint32_t idx = g * 32u + lane;
        const float freq = inv_freq ? __ldg(&inv_freq[idx]) : expf(-log_th * (2.0f * static_cast<float>(idx) * inv_rdim));
        float s, c;
        __sincosf(rpos * freq, &s, &c);
        c *= rope_mscale; s *= rope_mscale;
        const float x0 = a, x1 = b;
        a = x0 * c - x1 * s;
        b = x0 * s + x1 * c;
    };

    auto apply_norm_and_rope = [&](float vals[8], const float* nw) {
        if (nw) {
            float ss = 0.0f;
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (g < gph) ss = fmaf(vals[g], vals[g], ss);
            }
            const float inv = rsqrtf(warp_reduce_sum(ss) / static_cast<float>(head_dim) + rms_eps);
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (g < gph) {
                    const float w = __ldg(&nw[g * 32u + lane]);
                    vals[g] = vals[g] * inv * (unit_offset ? (1.0f + w) : w);
                }
            }
        }
        if (apply_rope && half_r > 0u) {
            const uint32_t half_g = half_r >> 5u;
            if ((half_r & 31u) == 0u && half_g <= 4u && (half_g * 2u) <= gph) {
                if (half_g == 1u) {
                    rot_pair(vals[0], vals[1], 0u);
                } else if (half_g == 2u) {
                    rot_pair(vals[0], vals[2], 0u);
                    rot_pair(vals[1], vals[3], 1u);
                } else if (half_g == 3u) {
                    rot_pair(vals[0], vals[3], 0u);
                    rot_pair(vals[1], vals[4], 1u);
                    rot_pair(vals[2], vals[5], 2u);
                } else if (half_g == 4u) {
                    rot_pair(vals[0], vals[4], 0u);
                    rot_pair(vals[1], vals[5], 1u);
                    rot_pair(vals[2], vals[6], 2u);
                    rot_pair(vals[3], vals[7], 3u);
                }
            }
        }
    };

    if (h_idx < num_q_heads) {
        const uint32_t qh = h_idx;
        const size_t q_off = (static_cast<size_t>(m) * num_q_heads + qh) * head_dim;
        float qv[8];
        if (q_gate_packed && gate_out) {
            const float* src_q = q_gate_packed + (static_cast<size_t>(m) * num_q_heads + qh) * (2u * head_dim);
            const float* src_g = src_q + head_dim;
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (g < gph) {
                    qv[g] = src_q[g * 32u + lane];
                    gate_out[q_off + g * 32u + lane] = src_g[g * 32u + lane];
                } else {
                    qv[g] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) qv[g] = (g < gph) ? q[q_off + g * 32u + lane] : 0.0f;
        }
        apply_norm_and_rope(qv, q_norm_w);
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            if (g < gph) q[q_off + g * 32u + lane] = qv[g];
        }
    } else if (pos < max_seq) {
        const uint32_t kvh = h_idx - num_q_heads;
        const size_t kv_src = (static_cast<size_t>(m) * num_kv_heads + kvh) * head_dim;
        float kv[8], vv[8];
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            kv[g] = (g < gph) ? k[kv_src + g * 32u + lane] : 0.0f;
            vv[g] = (g < gph) ? v[kv_src + g * 32u + lane] : 0.0f;
        }
        apply_norm_and_rope(kv, k_norm_w);
        const uint32_t kv_stride = (kv_ring_cap > 0u) ? kv_ring_cap : max_seq;
        const uint32_t dst_pos   = (kv_ring_cap > 0u) ? (pos % kv_ring_cap) : pos;
        const size_t dst_head = (static_cast<size_t>(slot) * kv_stride + dst_pos) * num_kv_heads + kvh;
        if (kv_mode == 0u) { /* FP8 */
            uint8_t* kc = reinterpret_cast<uint8_t*>(k_cache) + dst_head * head_dim;
            uint8_t* vc = reinterpret_cast<uint8_t*>(v_cache) + dst_head * head_dim;
            float*   ks = k_scale + dst_head * gph;
            float*   vs = v_scale + dst_head * gph;
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (g < gph) {
                    const float ka = warp_reduce_max(fabsf(kv[g]));
                    const float ksc = (ka > 0.0f) ? (ka / 448.0f) : 1.0f;
                    const float kinv = (ka > 0.0f) ? (448.0f / ka) : 0.0f;
                    kc[g * 32u + lane] = f32_to_fp8_e4m3(kv[g] * kinv);
                    if (lane == 0u) ks[g] = ksc;
                    const float va = warp_reduce_max(fabsf(vv[g]));
                    const float vsc = (va > 0.0f) ? (va / 448.0f) : 1.0f;
                    const float vinv = (va > 0.0f) ? (448.0f / va) : 0.0f;
                    vc[g * 32u + lane] = f32_to_fp8_e4m3(vv[g] * vinv);
                    if (lane == 0u) vs[g] = vsc;
                }
            }
        } else if (kv_mode == 1u) { /* BF16 */
            __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(k_cache) + dst_head * head_dim;
            __nv_bfloat16* vc = reinterpret_cast<__nv_bfloat16*>(v_cache) + dst_head * head_dim;
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (g < gph) {
                    kc[g * 32u + lane] = __float2bfloat16_rn(kv[g]);
                    vc[g * 32u + lane] = __float2bfloat16_rn(vv[g]);
                }
            }
        } else { /* TQ4 */
            uint32_t* kc = reinterpret_cast<uint32_t*>(k_cache) + dst_head * gph * 4u;
            uint32_t* vc = reinterpret_cast<uint32_t*>(v_cache) + dst_head * gph * 4u;
            float*    ks = k_scale + dst_head * gph;
            float*    vs = v_scale + dst_head * gph;
            const uint32_t sub = lane & 7u;
            #pragma unroll
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (g < gph) {
                    auto pack_g = [&](float raw, uint32_t* dw, float* ds) {
                        float xr = warp_fwht32(raw, lane);
                        float am = warp_reduce_max(fabsf(xr));
                        float sc = (am > 0.0f) ? (am / 7.0f) : 1.0f;
                        float inv = (am > 0.0f) ? (7.0f / am) : 0.0f;
                        int qi = __float2int_rn(fminf(fmaxf(xr * inv, -7.0f), 7.0f));
                        uint32_t wd = (static_cast<uint32_t>(qi + 8) & 15u) << (sub * 4u);
                        wd |= __shfl_xor_sync(0xffffffffu, wd, 1);
                        wd |= __shfl_xor_sync(0xffffffffu, wd, 2);
                        wd |= __shfl_xor_sync(0xffffffffu, wd, 4);
                        if (sub == 0u) dw[g * 4u + (lane >> 3u)] = wd;
                        if (lane == 0u) ds[g] = sc;
                    };
                    pack_g(kv[g], kc, ks);
                    pack_g(vv[g], vc, vs);
                }
            }
        }
    }
    }
    BE_PDL_TAIL();
}

/* Fast Split-KV D=128 SDPA Part supporting BOTH circular SWA rings AND Case-B replicated KV!
 * Emits exact [M, num_q_heads, num_splits, 130] layout consumed by `k_mega_sdpa_splitkv_merge`. */
template <bool FP8_KV>
static __global__ __launch_bounds__(256, 3) void k_eng_sdpa_splitkv_universal_d128(
    const float* __restrict__ q,
    const void*  __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const void*  __restrict__ v_cache,
    const float* __restrict__ v_scale,
    float*       __restrict__ split_buf,
    uint32_t M, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t start_pos, const int32_t* __restrict__ d_start_pos,
    uint32_t max_seq, uint32_t kv_ring_cap, uint32_t slot,
    float attn_scale, float softcap, uint32_t window, uint32_t num_splits,
    uint32_t q_head_start = 0u, uint32_t global_gqa = 0u)
{
    BE_PDL_ENTRY();
    constexpr int BKV = 16;
    constexpr float kLog2E = 1.4426950408889634f;
    __shared__ __align__(16) float s_k[BKV][132];
    __shared__ __align__(16) float s_v[BKV][132];
    __shared__ float s_sc[8][2][16];

    const uint32_t sp     = blockIdx.x;
    const uint32_t hg_idx = blockIdx.y;
    const uint32_t m      = blockIdx.z;
    if (sp < num_splits && m < M && num_kv_heads > 0u) {
    const uint32_t eff_gqa = (global_gqa > 0u) ? global_gqa : (num_q_heads / num_kv_heads);
    const uint32_t h_tiles = (eff_gqa + 15u) >> 4u;
    const uint32_t kvh     = hg_idx / h_tiles;
    const uint32_t h_base  = (hg_idx - kvh * h_tiles) * 16u;
    if (kvh < num_kv_heads) {

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const uint32_t gqh0 = kvh * eff_gqa + h_base + warp;
    const uint32_t gqh1 = gqh0 + 8u;
    const bool has_h0 = (h_base + warp < eff_gqa) && (gqh0 >= q_head_start) && (gqh0 < q_head_start + num_q_heads);
    const bool has_h1 = (h_base + warp + 8u < eff_gqa) && (gqh1 >= q_head_start) && (gqh1 < q_head_start + num_q_heads);
    const uint32_t qh0 = has_h0 ? (gqh0 - q_head_start) : 0u;
    const uint32_t qh1 = has_h1 ? (gqh1 - q_head_start) : 0u;

    const uint32_t q_pos   = (d_start_pos ? static_cast<uint32_t>(*d_start_pos) : start_pos) + m;
    const uint32_t seq_len = min(q_pos + 1u, max_seq);
    const uint32_t t0      = (window > 0u && seq_len > window) ? (seq_len - window) : 0u;
    const uint32_t span    = seq_len - t0;
    const uint32_t chunk   = ((span + num_splits - 1u) / num_splits + 15u) & ~15u;
    const uint32_t s_lo    = t0 + sp * chunk;
    const uint32_t s_hi    = min(seq_len, s_lo + chunk);

    float q0[4] = {0, 0, 0, 0}, q1[4] = {0, 0, 0, 0};
    float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    const uint32_t kv_stride = (kv_ring_cap > 0u) ? kv_ring_cap : max_seq;
    const bool ring_pow2     = (kv_ring_cap > 0u) && ((kv_ring_cap & (kv_ring_cap - 1u)) == 0u);
    const uint32_t ring_mask = kv_ring_cap - 1u;

    if (s_lo < s_hi && __syncthreads_or(has_h0 || has_h1)) {
        if (has_h0) {
            const float* qp0 = q + (static_cast<size_t>(m) * num_q_heads + qh0) * 128u;
            q0[0] = qp0[lane]; q0[1] = qp0[32u + lane]; q0[2] = qp0[64u + lane]; q0[3] = qp0[96u + lane];
        }
        if (has_h1) {
            const float* qp1 = q + (static_cast<size_t>(m) * num_q_heads + qh1) * 128u;
            q1[0] = qp1[lane]; q1[1] = qp1[32u + lane]; q1[2] = qp1[64u + lane]; q1[3] = qp1[96u + lane];
        }

        const size_t slot_off = static_cast<size_t>(slot) * kv_stride;
        const uint32_t ld_kr = tid >> 4u;
        const uint32_t ld_c8 = tid & 15u;

        for (uint32_t kt0 = s_lo; kt0 < s_hi; kt0 += BKV) {
            const uint32_t t_cnt = min(static_cast<uint32_t>(BKV), s_hi - kt0);
            float4 k_lo4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), k_hi4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v_lo4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), v_hi4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (ld_kr < t_cnt) {
                const uint32_t t_abs = kt0 + ld_kr;
                const uint32_t t_sl  = (kv_ring_cap == 0u) ? t_abs : (ring_pow2 ? (t_abs & ring_mask) : (t_abs % kv_ring_cap));
                const size_t kv_h = (slot_off + t_sl) * num_kv_heads + kvh;
                if constexpr (FP8_KV) {
                    const uint2 kr8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(k_cache) + kv_h * 128u)[ld_c8];
                    const uint2 vr8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(v_cache) + kv_h * 128u)[ld_c8];
                    const float ksc = __ldg(&k_scale[kv_h * 4u + (ld_c8 >> 2u)]);
                    const float vsc = __ldg(&v_scale[kv_h * 4u + (ld_c8 >> 2u)]);
                    k_lo4 = make_float4(
                        fp8_e4m3_to_f32(static_cast<uint8_t>(kr8.x & 0xFFu)) * ksc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((kr8.x >> 8u) & 0xFFu)) * ksc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((kr8.x >> 16u) & 0xFFu)) * ksc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((kr8.x >> 24u) & 0xFFu)) * ksc);
                    k_hi4 = make_float4(
                        fp8_e4m3_to_f32(static_cast<uint8_t>(kr8.y & 0xFFu)) * ksc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((kr8.y >> 8u) & 0xFFu)) * ksc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((kr8.y >> 16u) & 0xFFu)) * ksc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((kr8.y >> 24u) & 0xFFu)) * ksc);
                    v_lo4 = make_float4(
                        fp8_e4m3_to_f32(static_cast<uint8_t>(vr8.x & 0xFFu)) * vsc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((vr8.x >> 8u) & 0xFFu)) * vsc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((vr8.x >> 16u) & 0xFFu)) * vsc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((vr8.x >> 24u) & 0xFFu)) * vsc);
                    v_hi4 = make_float4(
                        fp8_e4m3_to_f32(static_cast<uint8_t>(vr8.y & 0xFFu)) * vsc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((vr8.y >> 8u) & 0xFFu)) * vsc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((vr8.y >> 16u) & 0xFFu)) * vsc,
                        fp8_e4m3_to_f32(static_cast<uint8_t>((vr8.y >> 24u) & 0xFFu)) * vsc);
                } else {
                    const uint4 kv16 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(k_cache) + kv_h * 128u)[ld_c8];
                    const uint4 vv16 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(v_cache) + kv_h * 128u)[ld_c8];
                    k_lo4 = make_float4(__uint_as_float(kv16.x << 16), __uint_as_float(kv16.x & 0xFFFF0000u),
                                        __uint_as_float(kv16.y << 16), __uint_as_float(kv16.y & 0xFFFF0000u));
                    k_hi4 = make_float4(__uint_as_float(kv16.z << 16), __uint_as_float(kv16.z & 0xFFFF0000u),
                                        __uint_as_float(kv16.w << 16), __uint_as_float(kv16.w & 0xFFFF0000u));
                    v_lo4 = make_float4(__uint_as_float(vv16.x << 16), __uint_as_float(vv16.x & 0xFFFF0000u),
                                        __uint_as_float(vv16.y << 16), __uint_as_float(vv16.y & 0xFFFF0000u));
                    v_hi4 = make_float4(__uint_as_float(vv16.z << 16), __uint_as_float(vv16.z & 0xFFFF0000u),
                                        __uint_as_float(vv16.w << 16), __uint_as_float(vv16.w & 0xFFFF0000u));
                }
            }
            *reinterpret_cast<float4*>(&s_k[ld_kr][ld_c8 * 8u])      = k_lo4;
            *reinterpret_cast<float4*>(&s_k[ld_kr][ld_c8 * 8u + 4u]) = k_hi4;
            *reinterpret_cast<float4*>(&s_v[ld_kr][ld_c8 * 8u])      = v_lo4;
            *reinterpret_cast<float4*>(&s_v[ld_kr][ld_c8 * 8u + 4u]) = v_hi4;
            __syncthreads();

            if (has_h0) {
                for (uint32_t kr = 0u; kr < t_cnt; ++kr) {
                    float dot0 = fmaf(q0[0], s_k[kr][lane],
                                 fmaf(q0[1], s_k[kr][32u + lane],
                                 fmaf(q0[2], s_k[kr][64u + lane],
                                      q0[3] * s_k[kr][96u + lane])));
                    float sc0 = warp_reduce_sum(dot0) * attn_scale;
                    if (softcap > 0.0f) sc0 = softcap * tanhf(sc0 / softcap);
                    if (lane == 0u) s_sc[warp][0][kr] = sc0;
                }
                __syncwarp();
                const float sc_l = (lane < t_cnt) ? s_sc[warp][0][lane] : -1e30f;
                float tm0 = sc_l;
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 4));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 8));
                tm0 = __shfl_sync(0xffffffffu, tm0, 0);
                const float nm0 = fmaxf(m0, tm0);
                const float al0 = (m0 <= -1e29f) ? 0.0f : exp2f((m0 - nm0) * kLog2E);
                const float p_l = (lane < t_cnt) ? exp2f((sc_l - nm0) * kLog2E) : 0.0f;
                if (lane < 16u) s_sc[warp][0][lane] = p_l;
                float tl0 = (lane < 16u) ? p_l : 0.0f;
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 4);
                tl0 += __shfl_xor_sync(0xffffffffu, tl0, 8);
                tl0 = __shfl_sync(0xffffffffu, tl0, 0);
                l0 = l0 * al0 + tl0;
                m0 = nm0;
                a0[0] *= al0; a0[1] *= al0; a0[2] *= al0; a0[3] *= al0;
                __syncwarp();
                for (uint32_t kr = 0u; kr < t_cnt; ++kr) {
                    const float pv = s_sc[warp][0][kr];
                    a0[0] = fmaf(pv, s_v[kr][lane],       a0[0]);
                    a0[1] = fmaf(pv, s_v[kr][32u + lane], a0[1]);
                    a0[2] = fmaf(pv, s_v[kr][64u + lane], a0[2]);
                    a0[3] = fmaf(pv, s_v[kr][96u + lane], a0[3]);
                }
            }
            if (has_h1) {
                for (uint32_t kr = 0u; kr < t_cnt; ++kr) {
                    float dot1 = fmaf(q1[0], s_k[kr][lane],
                                 fmaf(q1[1], s_k[kr][32u + lane],
                                 fmaf(q1[2], s_k[kr][64u + lane],
                                      q1[3] * s_k[kr][96u + lane])));
                    float sc1 = warp_reduce_sum(dot1) * attn_scale;
                    if (softcap > 0.0f) sc1 = softcap * tanhf(sc1 / softcap);
                    if (lane == 0u) s_sc[warp][1][kr] = sc1;
                }
                __syncwarp();
                const float sc_l = (lane < t_cnt) ? s_sc[warp][1][lane] : -1e30f;
                float tm1 = sc_l;
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 4));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 8));
                tm1 = __shfl_sync(0xffffffffu, tm1, 0);
                const float nm1 = fmaxf(m1, tm1);
                const float al1 = (m1 <= -1e29f) ? 0.0f : exp2f((m1 - nm1) * kLog2E);
                const float p_l = (lane < t_cnt) ? exp2f((sc_l - nm1) * kLog2E) : 0.0f;
                if (lane < 16u) s_sc[warp][1][lane] = p_l;
                float tl1 = (lane < 16u) ? p_l : 0.0f;
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 4);
                tl1 += __shfl_xor_sync(0xffffffffu, tl1, 8);
                tl1 = __shfl_sync(0xffffffffu, tl1, 0);
                l1 = l1 * al1 + tl1;
                m1 = nm1;
                a1[0] *= al1; a1[1] *= al1; a1[2] *= al1; a1[3] *= al1;
                __syncwarp();
                for (uint32_t kr = 0u; kr < t_cnt; ++kr) {
                    const float pv = s_sc[warp][1][kr];
                    a1[0] = fmaf(pv, s_v[kr][lane],       a1[0]);
                    a1[1] = fmaf(pv, s_v[kr][32u + lane], a1[1]);
                    a1[2] = fmaf(pv, s_v[kr][64u + lane], a1[2]);
                    a1[3] = fmaf(pv, s_v[kr][96u + lane], a1[3]);
                }
            }
            __syncthreads();
        }
    }

    constexpr uint32_t rec_stride = 130u;
    if (has_h0) {
        float* dst0 = split_buf + ((static_cast<size_t>(m) * num_q_heads + qh0) * num_splits + sp) * rec_stride;
        if (lane == 0u) { dst0[0] = m0; dst0[1] = l0; }
        dst0[2u + lane] = a0[0]; dst0[34u + lane] = a0[1]; dst0[66u + lane] = a0[2]; dst0[98u + lane] = a0[3];
    }
    if (has_h1) {
        float* dst1 = split_buf + ((static_cast<size_t>(m) * num_q_heads + qh1) * num_splits + sp) * rec_stride;
        if (lane == 0u) { dst1[0] = m1; dst1[1] = l1; }
        dst1[2u + lane] = a1[0]; dst1[34u + lane] = a1[1]; dst1[66u + lane] = a1[2]; dst1[98u + lane] = a1[3];
    }
    }
    }
    BE_PDL_TAIL();
}

/* Ragged-KV Batched FP8 SDPA supporting Case-B replicated KV & circular SWA rings (B <= 32, 0-ULP == B=1!) */
struct EngFp8RaggedBatchDesc {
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
    uint32_t kv_stride;
    uint32_t kv_ring_cap;
    uint32_t q_head_start;
    uint32_t global_gqa;
    float inv_sqrt_d;
    float logit_softcap;
    uint32_t window_size;
    uint32_t seq_lens[32];
    uint32_t slot_ids[32];
};

static __global__ __launch_bounds__(32, 4) void k_eng_sdpa_ragged_batch_fp8(
    const __grid_constant__ EngFp8RaggedBatchDesc d)
{
    BE_PDL_ENTRY();
    const uint32_t qh = blockIdx.x;
    const uint32_t b  = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (qh < d.num_q_heads && b < d.batch_size && d.num_kv_heads > 0u) {

    const uint32_t seq_len = d.seq_lens[b];
    const uint32_t slot = d.slot_ids[b];
    const uint32_t gqa = (d.global_gqa > 0u) ? d.global_gqa : (d.num_q_heads / d.num_kv_heads);
    const uint32_t kvh = (d.q_head_start + qh) / gqa;
    if (kvh < d.num_kv_heads) {
    const uint32_t gph = d.head_dim >> 5u;
    const float* qp = d.q + (static_cast<size_t>(b) * d.num_q_heads + qh) * d.head_dim;
    const size_t slot_kv_base = static_cast<size_t>(slot) * d.kv_stride * d.num_kv_heads;
    const bool ring_pow2 = (d.kv_ring_cap > 0u) && ((d.kv_ring_cap & (d.kv_ring_cap - 1u)) == 0u);
    const uint32_t ring_mask = d.kv_ring_cap - 1u;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8];
    #pragma unroll
    for (int g = 0; g < 8; g++) acc[g] = 0.0f;

    const uint32_t t_start = (d.window_size > 0u && seq_len > d.window_size)
        ? (seq_len - d.window_size) : 0u;
    for (uint32_t t = t_start; t < seq_len; t++) {
        const uint32_t ts = (d.kv_ring_cap == 0u) ? t : (ring_pow2 ? (t & ring_mask) : (t % d.kv_ring_cap));
        const size_t kv_head = slot_kv_base + static_cast<size_t>(ts) * d.num_kv_heads + kvh;
        const size_t kv_base = kv_head * d.head_dim;
        const size_t s_base = kv_head * gph;

        float dot = 0.0f;
        for (uint32_t g = 0u; g < gph; g++) {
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
    }
    BE_PDL_TAIL();
}

/* Row-wise 3-way concatenation [M, n0] + [M, n1] + [M, n2] -> [M, n0+n1+n2] for TP-sharded ShortConv/GDN */
static __global__ __launch_bounds__(256, 4) void k_eng_concat3_rows(
    const float* __restrict__ a, uint32_t n0,
    const float* __restrict__ b, uint32_t n1,
    const float* __restrict__ c, uint32_t n2,
    float* __restrict__ dst, uint32_t M)
{
    const uint32_t tot = n0 + n1 + n2;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t m   = blockIdx.y;
    if (m >= M || col >= tot) return;
    float val = 0.0f;
    if (col < n0)           val = a[static_cast<size_t>(m) * n0 + col];
    else if (col < n0 + n1) val = b[static_cast<size_t>(m) * n1 + (col - n0)];
    else                    val = c[static_cast<size_t>(m) * n2 + (col - n0 - n1)];
    dst[static_cast<size_t>(m) * tot + col] = val;
}

/* Fast device-side parallel Argmax (1 CTA, 256 threads) */
static __global__ __launch_bounds__(256, 2) void k_eng_argmax_f32(
    const float* __restrict__ logits, uint32_t vocab, int32_t* __restrict__ out_id)
{
    BE_PDL_ENTRY();
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const uint32_t tid = threadIdx.x;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (uint32_t i = tid; i < vocab; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = static_cast<int32_t>(i); }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_id = s_idx[0];
}

/* Increment device start_pos inside CUDA Graph */
static __global__ __launch_bounds__(1, 1) void k_eng_step_pos(int32_t* pos) {
    *pos = *pos + 1;
}

/* LFM2/2.5 ShortConv step over M tokens (causal conv1d over B*x with state [H, K-1]).
 * Keeps conv_w and shift-register state entirely in registers across all M tokens (ZERO global
 * state/weight traffic in inner loop) + 4-way unrolled token prefetching for high MLP! 0-ULP exact! */
static __global__ __launch_bounds__(256, 4) void k_eng_shortconv_rows(
    const float* __restrict__ in_proj_out, /* [M, 3*H]: [B, C, x] or [x, B, C] */
    const float* __restrict__ conv_w,      /* [H, K] */
    float* __restrict__ conv_state,        /* [H, K-1] */
    float* __restrict__ out,               /* [M, H] */
    uint32_t M, uint32_t H, uint32_t K, uint32_t layout_bcx)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H || M == 0u || K == 0u) return;

    const size_t stride3 = static_cast<size_t>(3u * H);
    const size_t stride1 = static_cast<size_t>(H);
    const float* bp = in_proj_out + (layout_bcx ? 0ULL : stride1) + c;
    const float* cp = in_proj_out + (layout_bcx ? stride1 : (2ULL * stride1)) + c;
    const float* xp = in_proj_out + (layout_bcx ? (2ULL * stride1) : 0ULL) + c;
    float*       op = out + c;
    const float* w  = conv_w + static_cast<size_t>(c) * K;

    if (K == 3u) {
        float* st = conv_state + static_cast<size_t>(c) * 2ULL;
        const float w0 = __ldg(&w[0]);
        const float w1 = __ldg(&w[1]);
        const float w2 = __ldg(&w[2]);
        float s0 = st[0];
        float s1 = st[1];

        uint32_t m = 0u;
        for (; m + 3u < M; m += 4u) {
            const size_t r0 = static_cast<size_t>(m + 0u) * stride3;
            const size_t r1 = r0 + stride3;
            const size_t r2 = r1 + stride3;
            const size_t r3 = r2 + stride3;
            const float b0 = __ldg(&bp[r0]), c0 = __ldg(&cp[r0]), x0 = __ldg(&xp[r0]);
            const float b1 = __ldg(&bp[r1]), c1 = __ldg(&cp[r1]), x1 = __ldg(&xp[r1]);
            const float b2 = __ldg(&bp[r2]), c2 = __ldg(&cp[r2]), x2 = __ldg(&xp[r2]);
            const float b3 = __ldg(&bp[r3]), c3 = __ldg(&cp[r3]), x3 = __ldg(&xp[r3]);

            const float gx0 = b0 * x0;
            const float gx1 = b1 * x1;
            const float gx2 = b2 * x2;
            const float gx3 = b3 * x3;

            const float a0 = fmaf(gx0, w2, fmaf(s1,  w1, fmaf(s0,  w0, 0.0f)));
            const float a1 = fmaf(gx1, w2, fmaf(gx0, w1, fmaf(s1,  w0, 0.0f)));
            const float a2 = fmaf(gx2, w2, fmaf(gx1, w1, fmaf(gx0, w0, 0.0f)));
            const float a3 = fmaf(gx3, w2, fmaf(gx2, w1, fmaf(gx1, w0, 0.0f)));

            const size_t o0 = static_cast<size_t>(m) * stride1;
            op[o0 + 0ULL * stride1] = c0 * a0;
            op[o0 + 1ULL * stride1] = c1 * a1;
            op[o0 + 2ULL * stride1] = c2 * a2;
            op[o0 + 3ULL * stride1] = c3 * a3;
            s0 = gx2;
            s1 = gx3;
        }
        for (; m < M; ++m) {
            const size_t r0 = static_cast<size_t>(m) * stride3;
            const float gx  = __ldg(&bp[r0]) * __ldg(&xp[r0]);
            const float acc = fmaf(gx, w2, fmaf(s1, w1, fmaf(s0, w0, 0.0f)));
            op[static_cast<size_t>(m) * stride1] = __ldg(&cp[r0]) * acc;
            s0 = s1;
            s1 = gx;
        }
        st[0] = s0;
        st[1] = s1;
        return;
    }

    if (K == 4u) {
        float* st = conv_state + static_cast<size_t>(c) * 3ULL;
        const float w0 = __ldg(&w[0]);
        const float w1 = __ldg(&w[1]);
        const float w2 = __ldg(&w[2]);
        const float w3 = __ldg(&w[3]);
        float s0 = st[0];
        float s1 = st[1];
        float s2 = st[2];

        uint32_t m = 0u;
        for (; m + 3u < M; m += 4u) {
            const size_t r0 = static_cast<size_t>(m + 0u) * stride3;
            const size_t r1 = r0 + stride3;
            const size_t r2 = r1 + stride3;
            const size_t r3 = r2 + stride3;
            const float b0 = __ldg(&bp[r0]), c0 = __ldg(&cp[r0]), x0 = __ldg(&xp[r0]);
            const float b1 = __ldg(&bp[r1]), c1 = __ldg(&cp[r1]), x1 = __ldg(&xp[r1]);
            const float b2 = __ldg(&bp[r2]), c2 = __ldg(&cp[r2]), x2 = __ldg(&xp[r2]);
            const float b3 = __ldg(&bp[r3]), c3 = __ldg(&cp[r3]), x3 = __ldg(&xp[r3]);

            const float gx0 = b0 * x0;
            const float gx1 = b1 * x1;
            const float gx2 = b2 * x2;
            const float gx3 = b3 * x3;

            const float a0 = fmaf(gx0, w3, fmaf(s2,  w2, fmaf(s1,  w1, fmaf(s0,  w0, 0.0f))));
            const float a1 = fmaf(gx1, w3, fmaf(gx0, w2, fmaf(s2,  w1, fmaf(s1,  w0, 0.0f))));
            const float a2 = fmaf(gx2, w3, fmaf(gx1, w2, fmaf(gx0, w1, fmaf(s2,  w0, 0.0f))));
            const float a3 = fmaf(gx3, w3, fmaf(gx2, w2, fmaf(gx1, w1, fmaf(gx0, w0, 0.0f))));

            const size_t o0 = static_cast<size_t>(m) * stride1;
            op[o0 + 0ULL * stride1] = c0 * a0;
            op[o0 + 1ULL * stride1] = c1 * a1;
            op[o0 + 2ULL * stride1] = c2 * a2;
            op[o0 + 3ULL * stride1] = c3 * a3;
            s0 = gx1;
            s1 = gx2;
            s2 = gx3;
        }
        for (; m < M; ++m) {
            const size_t r0 = static_cast<size_t>(m) * stride3;
            const float gx  = __ldg(&bp[r0]) * __ldg(&xp[r0]);
            const float acc = fmaf(gx, w3, fmaf(s2, w2, fmaf(s1, w1, fmaf(s0, w0, 0.0f))));
            op[static_cast<size_t>(m) * stride1] = __ldg(&cp[r0]) * acc;
            s0 = s1;
            s1 = s2;
            s2 = gx;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
        return;
    }

    if (K == 2u) {
        float* st = conv_state + static_cast<size_t>(c);
        const float w0 = __ldg(&w[0]);
        const float w1 = __ldg(&w[1]);
        float s0 = st[0];
        for (uint32_t m = 0u; m < M; ++m) {
            const size_t r0 = static_cast<size_t>(m) * stride3;
            const float gx  = __ldg(&bp[r0]) * __ldg(&xp[r0]);
            const float acc = fmaf(gx, w1, fmaf(s0, w0, 0.0f));
            op[static_cast<size_t>(m) * stride1] = __ldg(&cp[r0]) * acc;
            s0 = gx;
        }
        st[0] = s0;
        return;
    }

    const uint32_t km1 = K - 1u;
    float* st = conv_state + static_cast<size_t>(c) * km1;
    for (uint32_t m = 0u; m < M; ++m) {
        const size_t r0 = static_cast<size_t>(m) * stride3;
        const float gx = __ldg(&bp[r0]) * __ldg(&xp[r0]);
        float acc = 0.0f;
        for (uint32_t k = 0u; k < km1; ++k) {
            acc = fmaf(st[k], __ldg(&w[k]), acc);
            if (k + 1u < km1) st[k] = st[k + 1u];
        }
        acc = fmaf(gx, __ldg(&w[km1]), acc);
        if (km1 > 0u) st[km1 - 1u] = gx;
        op[static_cast<size_t>(m) * stride1] = __ldg(&cp[r0]) * acc;
    }
}

/* Qwen3.5 GDN (Gated DeltaNet) SMEM-resident [D, D] recurrent step over M tokens */
static __global__ __launch_bounds__(128, 4) void k_eng_gdn_rows(
    const float* __restrict__ qkv,         /* [M, conv_dim] post-conv SiLU */
    const float* __restrict__ a_proj,      /* [M, H_v] */
    const float* __restrict__ b_proj,      /* [M, H_v] */
    const float* __restrict__ z_gate,      /* [M, H_v * D_v] */
    const float* __restrict__ A_log,       /* [H_v] */
    const float* __restrict__ dt_bias,     /* [H_v] */
    const float* __restrict__ norm_w,      /* [D_v] */
    float* __restrict__ state,             /* [H_v, D_k, D_v] */
    float* __restrict__ out,               /* [M, H_v * D_v] */
    uint32_t M, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v, float norm_eps)
{
    extern __shared__ float s_S[]; /* [D_k * D_v] */
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_wsum[4];
    const uint32_t hv = blockIdx.x;
    const uint32_t col = threadIdx.x;
    if (hv >= H_v || col >= D_v || H_k == 0u || H_v < H_k || D_k == 0u || D_v == 0u || D_k > 128u || D_v > 128u) return;
    const uint32_t n_act = (blockDim.x < D_v) ? blockDim.x : D_v;
    const uint32_t n_warps = (n_act + 31u) >> 5u;
    if (col < 4u) s_wsum[col] = 0.0f;
    const uint32_t hk = hv / (H_v / H_k);
    const uint32_t q_dim = H_k * D_k;
    const uint32_t k_dim = H_k * D_k;
    const uint32_t v_dim = H_v * D_v;
    const uint32_t conv_dim = q_dim + k_dim + v_dim;
    const float a_exp = -expf(A_log[hv]);
    const float dtb   = dt_bias[hv];
    const float nw    = norm_w ? norm_w[col] : 1.0f;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D_k));

    float* g_S = state + static_cast<size_t>(hv) * D_k * D_v;
    for (uint32_t j = 0; j < D_k; j++) s_S[j * D_v + col] = g_S[j * D_v + col];
    __syncthreads();

    for (uint32_t m = 0; m < M; m++) {
        const float* row = qkv + static_cast<size_t>(m) * conv_dim;
        const float* q_row = row + hk * D_k;
        const float* k_row = row + q_dim + hk * D_k;
        float vv = row[q_dim + k_dim + hv * D_v + col];

        /* L2-normalize Q and K across full D_k (supports both D_v < D_k and D_v >= D_k) */
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint32_t j = col; j < D_k; j += n_act) {
            const float qj = q_row[j];
            const float kj = k_row[j];
            s_q[j] = qj;
            s_k[j] = kj;
            q_ss = fmaf(qj, qj, q_ss);
            k_ss = fmaf(kj, kj, k_ss);
        }
        float qsq = warp_reduce_sum(q_ss);
        if ((col & 31u) == 0u) s_wsum[col >> 5u] = qsq;
        __syncthreads();
        float qn = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) + 1e-6f);
        __syncthreads();
        float ksq = warp_reduce_sum(k_ss);
        if ((col & 31u) == 0u) s_wsum[col >> 5u] = ksq;
        __syncthreads();
        float kn = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) + 1e-6f);
        __syncthreads();
        for (uint32_t j = col; j < D_k; j += n_act) {
            s_q[j] = (s_q[j] * qn) * inv_sqrt_d;
            s_k[j] = s_k[j] * kn;
        }
        __syncthreads();

        float a_val = a_proj[static_cast<size_t>(m) * H_v + hv] + dtb;
        float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        float dec = expf(a_exp * sp);
        float beta = sigmoid_f32(b_proj[static_cast<size_t>(m) * H_v + hv]);

        float pred = 0.0f;
        for (uint32_t j = 0; j < D_k; j++) {
            float sj = s_S[j * D_v + col] * dec;
            s_S[j * D_v + col] = sj;
            pred = fmaf(s_k[j], sj, pred);
        }
        float bdel = beta * (vv - pred);
        float y = 0.0f;
        for (uint32_t j = 0; j < D_k; j++) {
            float sj = fmaf(s_k[j], bdel, s_S[j * D_v + col]);
            s_S[j * D_v + col] = sj;
            y = fmaf(s_q[j], sj, y);
        }
        /* RMSNormGated(silu(z)) */
        float ysq = warp_reduce_sum(y * y);
        if ((col & 31u) == 0u) s_wsum[col >> 5u] = ysq;
        __syncthreads();
        float y_tot = 0.0f;
        for (uint32_t w = 0; w < n_warps; w++) y_tot += s_wsum[w];
        float inv_rms = rsqrtf(y_tot / static_cast<float>(D_v) + norm_eps);
        float zv = z_gate[static_cast<size_t>(m) * v_dim + hv * D_v + col];
        out[static_cast<size_t>(m) * v_dim + hv * D_v + col] = (y * inv_rms * nw) * silu_f32(zv);
        __syncthreads();
    }

    for (uint32_t j = 0; j < D_k; j++) g_S[j * D_v + col] = s_S[j * D_v + col];
}

/* Depthwise Causal Conv1d + SiLU over M tokens (for Qwen3.5 GDN qkv) */
static __global__ __launch_bounds__(256, 4) void k_eng_depthwise_conv1d_silu(
    const float* __restrict__ x_in,
    const float* __restrict__ conv_w,  /* [C, K] */
    float* __restrict__ conv_state,    /* [C, K-1] */
    float* __restrict__ out,           /* [M, C] */
    uint32_t M, uint32_t C, uint32_t K)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const uint32_t km1 = K - 1u;
    const float* w = conv_w + static_cast<size_t>(c) * K;
    float* st = conv_state + static_cast<size_t>(c) * km1;
    for (uint32_t m = 0; m < M; m++) {
        float x = x_in[static_cast<size_t>(m) * C + c];
        float acc = 0.0f;
        for (uint32_t k = 0; k < km1; k++) {
            acc = fmaf(st[k], w[k], acc);
            if (k + 1u < km1) st[k] = st[k + 1u];
        }
        acc = fmaf(x, w[km1], acc);
        st[km1 - 1u] = x;
        out[static_cast<size_t>(m) * C + c] = silu_f32(acc);
    }
}

/* ============================================================================
 * Extended GGUF (All 18 IQ/TQ/Microscale/Binary Types in Native Compressed VRAM),
 * General JANGH (2/3/4/6/8-bit OddCubicV2), JANGT (1.0..3.0-bit FWHT-128 + Outliers),
 * and OCP/MLX MXFP8 (E4M3 + UE8M0 Block-32) Zero-Spill GPU Kernels
 * ============================================================================ */

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_gguf_ext(
    const uint8_t* __restrict__ w,
    const BeIqGrids* __restrict__ grids,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t gtype, uint32_t qk, uint32_t bsz)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t bpr = K / qk;
    const uint8_t* row_p = w + static_cast<size_t>(row) * bpr * bsz;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; ++b) {
        const uint8_t* bp = row_p + static_cast<size_t>(b) * bsz;
        const uint32_t base_k = b * qk;
        for (uint32_t i = lane; i < qk; i += 32u) {
            float wv = be_dequant_gguf_ext_elem(gtype, bp, i, grids);
            acc = fmaf(wv, xr[base_k + i], acc);
        }
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0u) y[static_cast<size_t>(m) * N + row] = s;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_jangh_any(
    const uint32_t* __restrict__ w,
    const __half* __restrict__ scales,
    const float* __restrict__ x_in,
    float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t bits, uint32_t wpr)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t* wr = w + static_cast<size_t>(row) * wpr;
    const float* xr = x_in + static_cast<size_t>(m) * K;
    const uint32_t mask = (1u << bits) - 1u;
    const float center = 0.5f * static_cast<float>(mask);
    float alpha = 0.0f, beta = 0.0f;
    be_jangh_cubic_params(bits, &alpha, &beta);
    float acc = 0.0f;
    for (uint32_t c = lane; c < K; c += 32u) {
        uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
        uint32_t q = load_u32_l1_noalloc(wr, wi) >> sh;
        if (sh + bits > 32u) q |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
        q &= mask;
        float u = static_cast<float>(q) - center;
        float cv = u * fmaf(beta, u * u, alpha);
        acc = fmaf(cv, xr[c], acc);
    }
    float s = warp_reduce_sum(acc) * __half2float(__ldg(&scales[row]));
    if (lane == 0u) y[static_cast<size_t>(m) * N + row] = s;
}

/* Warp-register 128-point Sylvester FWHT-128 + outlier masking for JANGT (ZERO shared memory, ZERO sync!) */
static __global__ __launch_bounds__(32, 8) void k_eng_jangt_rot128(
    const float* __restrict__ x,
    const float* __restrict__ su,
    const float* __restrict__ cs,     /* nullable [K] */
    const int32_t* __restrict__ ocol, /* nullable [O] */
    float* __restrict__ x_rot,
    uint32_t M, uint32_t K, uint32_t O)
{
    const uint32_t blk128 = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (m >= M || (blk128 * 128u) >= K) return;
    const uint32_t base = blk128 * 128u + lane * 4u;
    const float* xm = x + static_cast<size_t>(m) * K;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    #pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
        uint32_t k = base + r;
        bool is_out = false;
        if (ocol) {
            for (uint32_t o = 0; o < O; ++o) {
                if (ocol[o] == static_cast<int32_t>(k)) { is_out = true; break; }
            }
        }
        float val = is_out ? 0.0f : (xm[k] * su[k] * (cs ? cs[k] : 1.0f));
        if (r == 0u) v0 = val;
        else if (r == 1u) v1 = val;
        else if (r == 2u) v2 = val;
        else v3 = val;
    }
    /* Stage 0 & 1: intra-lane stride 1 and stride 2 */
    { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
      v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3; }
    /* Stages 2..6: warp shuffle xor stride 1, 2, 4, 8, 16 */
    #pragma unroll
    for (uint32_t st = 1u; st <= 16u; st <<= 1u) {
        float p0 = __shfl_xor_sync(0xffffffffu, v0, static_cast<int>(st));
        float p1 = __shfl_xor_sync(0xffffffffu, v1, static_cast<int>(st));
        float p2 = __shfl_xor_sync(0xffffffffu, v2, static_cast<int>(st));
        float p3 = __shfl_xor_sync(0xffffffffu, v3, static_cast<int>(st));
        bool hi = (lane & st) != 0u;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float* dst = x_rot + static_cast<size_t>(m) * K + base;
    dst[0] = v0 * kInvSqrt128;
    dst[1] = v1 * kInvSqrt128;
    dst[2] = v2 * kInvSqrt128;
    dst[3] = v3 * kInvSqrt128;
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_jangt(
    const uint32_t* __restrict__ jt_packed,
    const float* __restrict__ jt_scale,
    const int32_t* __restrict__ jt_ocol, /* nullable [O] */
    const __half* __restrict__ jt_wout,  /* nullable [N, O] */
    const float* __restrict__ x_orig,
    const float* __restrict__ x_rot,
    float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t W, uint32_t O,
    BeJangtParams jp)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t* wr = jt_packed + static_cast<size_t>(row) * W;
    const float* xr = x_rot + static_cast<size_t>(m) * K;
    const float* xo = x_orig + static_cast<size_t>(m) * K;
    const uint32_t half_k = K >> 1u;
    float acc = 0.0f;
    for (uint32_t t = lane; t < half_k; t += 32u) {
        uint32_t off = t * jp.b2 - ((jp.b2 & 1u) * (t & 1u));
        uint32_t wi = off >> 5u, sh = off & 31u;
        uint32_t st = load_u32_l1_noalloc(wr, wi) >> sh;
        if (sh > 20u) st |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
        st &= 0xFFFu;
        uint32_t p = ((st * jp.mul) & 0x8FFF8FFFu) | 0x30003000u;
        __half h0, h1;
        uint16_t b0 = static_cast<uint16_t>(p & 0xFFFFu), b1 = static_cast<uint16_t>(p >> 16u);
        memcpy(&h0, &b0, 2); memcpy(&h1, &b1, 2);
        float a0 = (__half2float(h0) - jp.mu0) * jp.inv_sd0;
        float a1 = (__half2float(h1) - jp.mu1) * jp.inv_sd1;
        acc = fmaf(a0, xr[2u * t], fmaf(a1, xr[2u * t + 1u], acc));
    }
    float out_sum = 0.0f;
    if (jt_ocol && jt_wout && O > 0u) {
        const __half* wor = jt_wout + static_cast<size_t>(row) * O;
        for (uint32_t o = lane; o < O; o += 32u) {
            int32_t col = jt_ocol[o];
            if (col >= 0 && static_cast<uint32_t>(col) < K) {
                out_sum = fmaf(xo[col], __half2float(__ldg(&wor[o])), out_sum);
            }
        }
    }
    float tot = warp_reduce_sum(acc) * __ldg(&jt_scale[row]) + warp_reduce_sum(out_sum);
    if (lane == 0u) y[static_cast<size_t>(m) * N + row] = tot;
}

/* OCP / MLX MXFP8 (F8_E4M3 bytes + UE8M0 block-32 shared exponent) */
static __global__ __launch_bounds__(128, 4) void k_eng_gemv_mxfp8(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ ue8m0_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;
    const uint32_t gpr = K >> 5u;
    const uint8_t* wr = w + static_cast<size_t>(row) * K;
    const uint8_t* sr = ue8m0_scales + static_cast<size_t>(row) * gpr;
    const float* xr = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (uint32_t g = 0; g < gpr; ++g) {
        const float sc = ue8m0_to_f32(sr[g]);
        __nv_fp8_e4m3 fp8;
        uint8_t b = wr[g * 32u + lane];
        memcpy(&fp8, &b, 1);
        acc = fmaf(static_cast<float>(fp8) * sc, xr[g * 32u + lane], acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0u) y[static_cast<size_t>(m) * N + row] = s;
}

/* Resident GPU VRAM / UMA Engram Conditional Memory Gather Kernel (16 heads x 96 BF16 = 1536 BF16/tok) */
static __global__ __launch_bounds__(96, 4) void k_eng_engram_vram_gather(
    const uint16_t* __restrict__ table_bf16,
    const uint64_t* __restrict__ head_rows, /* [M * 16] */
    uint16_t* __restrict__ out_bf16,        /* [M * 1536] */
    uint32_t total_heads)
{
    const uint32_t mh = blockIdx.x;
    const uint32_t d = threadIdx.x;
    if (mh >= total_heads || d >= 96u) return;
    const uint64_t row = head_rows[mh];
    out_bf16[static_cast<size_t>(mh) * 96u + d] = table_bf16[row * 96u + d];
}

/* 3D Sparse MoE JANGT Rotate-128 & Fused Gate+Up+Act + 3D JANGH Weighted Down */
static __global__ __launch_bounds__(32, 8) void k_eng_moe_jangt_rot128(
    const float* __restrict__ x,
    const float* __restrict__ su,
    const int32_t* __restrict__ ocol_3d,
    const int32_t* __restrict__ top_ids,
    float* __restrict__ x_rot,
    uint32_t top_k, uint32_t K, uint32_t O)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    if (slot >= top_k || (blk * 128u) >= K) return;
    const uint32_t ex = static_cast<uint32_t>(top_ids[slot] > 0 ? top_ids[slot] : 0);
    const int32_t* e_ocol = ocol_3d ? (ocol_3d + static_cast<size_t>(ex) * O) : nullptr;
    const uint32_t base = blk * 128u + lane * 4u;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    #pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
        uint32_t k = base + r;
        bool is_out = false;
        if (e_ocol && O > 0u) {
            for (uint32_t o = 0; o < O; ++o) if (e_ocol[o] == static_cast<int32_t>(k)) { is_out = true; break; }
        }
        float val = is_out ? 0.0f : (x[k] * su[k]);
        if (r == 0u) v0 = val;
        else if (r == 1u) v1 = val;
        else if (r == 2u) v2 = val;
        else v3 = val;
    }
    { float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
      v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3; }
    #pragma unroll
    for (uint32_t st = 1u; st <= 16u; st <<= 1u) {
        float p0 = __shfl_xor_sync(0xffffffffu, v0, static_cast<int>(st));
        float p1 = __shfl_xor_sync(0xffffffffu, v1, static_cast<int>(st));
        float p2 = __shfl_xor_sync(0xffffffffu, v2, static_cast<int>(st));
        float p3 = __shfl_xor_sync(0xffffffffu, v3, static_cast<int>(st));
        bool hi = (lane & st) != 0u;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    float* dst = x_rot + static_cast<size_t>(slot) * K + base;
    dst[0] = v0 * 0.08838834764831845f; dst[1] = v1 * 0.08838834764831845f;
    dst[2] = v2 * 0.08838834764831845f; dst[3] = v3 * 0.08838834764831845f;
}

static __global__ __launch_bounds__(128, 4) void k_eng_moe_gu_jangt(
    const uint32_t* __restrict__ g_packed, const float* __restrict__ g_scale,
    const int32_t* __restrict__ g_ocol, const __half* __restrict__ g_wout,
    const uint32_t* __restrict__ u_packed, const float* __restrict__ u_scale,
    const int32_t* __restrict__ u_ocol, const __half* __restrict__ u_wout,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ x_orig,
    const float* __restrict__ x_rot_g,
    const float* __restrict__ x_rot_u,
    float* __restrict__ act_out,
    uint32_t top_k, uint32_t N, uint32_t K, uint32_t W, uint32_t O,
    uint32_t act_kind, BeJangtParams jp)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, slot = blockIdx.y;
    if (row >= N || slot >= top_k) return;
    const uint32_t ex = static_cast<uint32_t>(top_ids[slot] > 0 ? top_ids[slot] : 0);
    const size_t erow = static_cast<size_t>(ex) * N + row;
    const uint32_t* wg = g_packed + erow * W;
    const uint32_t* wu = u_packed + erow * W;
    const float* xrg = x_rot_g + static_cast<size_t>(slot) * K;
    const float* xru = x_rot_u + static_cast<size_t>(slot) * K;
    const uint32_t hk = K >> 1u;
    float ag = 0.0f, au = 0.0f;
    for (uint32_t t = lane; t < hk; t += 32u) {
        uint32_t off = t * jp.b2 - ((jp.b2 & 1u) * (t & 1u));
        uint32_t wi = off >> 5u, sh = off & 31u;
        uint32_t stg = load_u32_l1_noalloc(wg, wi) >> sh;
        uint32_t stu = load_u32_l1_noalloc(wu, wi) >> sh;
        if (sh > 20u) {
            stg |= load_u32_l1_noalloc(wg, wi + 1u) << (32u - sh);
            stu |= load_u32_l1_noalloc(wu, wi + 1u) << (32u - sh);
        }
        uint32_t pg = (((stg & 0xFFFu) * jp.mul) & 0x8FFF8FFFu) | 0x30003000u;
        uint32_t pu = (((stu & 0xFFFu) * jp.mul) & 0x8FFF8FFFu) | 0x30003000u;
        __half hg0, hg1, hu0, hu1;
        uint16_t bg0 = static_cast<uint16_t>(pg & 0xFFFFu), bg1 = static_cast<uint16_t>(pg >> 16u);
        uint16_t bu0 = static_cast<uint16_t>(pu & 0xFFFFu), bu1 = static_cast<uint16_t>(pu >> 16u);
        memcpy(&hg0, &bg0, 2); memcpy(&hg1, &bg1, 2);
        memcpy(&hu0, &bu0, 2); memcpy(&hu1, &bu1, 2);
        float g0 = (__half2float(hg0) - jp.mu0) * jp.inv_sd0, g1 = (__half2float(hg1) - jp.mu1) * jp.inv_sd1;
        float u0 = (__half2float(hu0) - jp.mu0) * jp.inv_sd0, u1 = (__half2float(hu1) - jp.mu1) * jp.inv_sd1;
        ag = fmaf(g0, xrg[2u * t], fmaf(g1, xrg[2u * t + 1u], ag));
        au = fmaf(u0, xru[2u * t], fmaf(u1, xru[2u * t + 1u], au));
    }
    float og = 0.0f, ou = 0.0f;
    if (g_ocol && g_wout && u_ocol && u_wout && O > 0u) {
        const int32_t* goc = g_ocol + static_cast<size_t>(ex) * O;
        const int32_t* uoc = u_ocol + static_cast<size_t>(ex) * O;
        const __half* gwo = g_wout + erow * O, *uwo = u_wout + erow * O;
        for (uint32_t o = lane; o < O; o += 32u) {
            int32_t cg = goc[o], cu = uoc[o];
            if (cg >= 0 && static_cast<uint32_t>(cg) < K) og = fmaf(x_orig[cg], __half2float(__ldg(&gwo[o])), og);
            if (cu >= 0 && static_cast<uint32_t>(cu) < K) ou = fmaf(x_orig[cu], __half2float(__ldg(&uwo[o])), ou);
        }
    }
    float gv = warp_reduce_sum(ag) * __ldg(&g_scale[erow]) + warp_reduce_sum(og);
    float uv = warp_reduce_sum(au) * __ldg(&u_scale[erow]) + warp_reduce_sum(ou);
    if (lane == 0u) act_out[static_cast<size_t>(slot) * N + row] = apply_mlp_act_scalar(gv, uv, act_kind, 100.0f);
}

static __global__ __launch_bounds__(128, 4) void k_eng_moe_dn_jangh(
    const uint32_t* __restrict__ d_packed,
    const __half* __restrict__ d_scales,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_w,
    const float* __restrict__ act_had,
    float* __restrict__ y_out,
    uint32_t top_k, uint32_t N, uint32_t K, uint32_t bits, uint32_t wpr)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= N) return;
    float alpha = 0.0f, beta = 0.0f;
    be_jangh_cubic_params(bits, &alpha, &beta);
    const uint32_t mask = (1u << bits) - 1u;
    const float ctr = 0.5f * static_cast<float>(mask);
    float tot = 0.0f;
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        const uint32_t ex = static_cast<uint32_t>(top_ids[slot] > 0 ? top_ids[slot] : 0);
        const size_t erow = static_cast<size_t>(ex) * N + row;
        const uint32_t* wr = d_packed + erow * wpr;
        const float* xr = act_had + static_cast<size_t>(slot) * K;
        float acc = 0.0f;
        for (uint32_t c = lane; c < K; c += 32u) {
            uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
            uint32_t q = load_u32_l1_noalloc(wr, wi) >> sh;
            if (sh + bits > 32u) q |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
            float u = static_cast<float>(q & mask) - ctr;
            acc = fmaf(u * fmaf(beta, u * u, alpha), xr[c], acc);
        }
        tot = fmaf(warp_reduce_sum(acc) * __half2float(__ldg(&d_scales[erow])), top_w[slot], tot);
    }
    if (lane == 0u) y_out[row] = tot;
}

/* Ling-3.3 / Kimi-Linear KDA Per-Channel Vector-Decay DeltaNet (0 stack frame, 0 spills) */
static __global__ __launch_bounds__(128, 4) void k_eng_kda_rows(
    const float* __restrict__ q_in, const float* __restrict__ k_in,
    const float* __restrict__ v_in, const float* __restrict__ f_in,
    const float* __restrict__ b_in, const float* __restrict__ g_out,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm, float* __restrict__ ssm_st,
    float* __restrict__ out,
    uint32_t M, uint32_t nh, uint32_t hd, float eps, float lower_bound, uint32_t has_lb)
{
    const uint32_t h = blockIdx.x, col = threadIdx.x;
    if (h >= nh || col >= hd) return;
    __shared__ float sq[128], sk[128], sd[128], sy[128];
    const uint32_t tot_d = nh * hd;
    const float exp_a = expf(a_log[h]);
    const float scale_q = rsqrtf(static_cast<float>(hd));
    float* S = ssm_st + static_cast<size_t>(h) * hd * hd;

    for (uint32_t m = 0; m < M; ++m) {
        const size_t hbase = static_cast<size_t>(m) * tot_d + static_cast<size_t>(h) * hd;
        sq[col] = q_in[hbase + col];
        sk[col] = k_in[hbase + col];
        float f_pre = f_in[hbase + col] + dt_bias[static_cast<size_t>(h) * hd + col];
        float g_val;
        if (has_lb != 0u) {
            g_val = lower_bound / (1.0f + expf(-exp_a * f_pre));
        } else {
            float sp = (f_pre > 20.0f) ? f_pre : log1pf(expf(f_pre));
            g_val = -exp_a * sp;
        }
        sd[col] = expf(g_val);
        __syncthreads();
        if (col == 0u) {
            float nq = 0.0f, nk = 0.0f;
            for (uint32_t j = 0; j < hd; ++j) { nq += sq[j] * sq[j]; nk += sk[j] * sk[j]; }
            float iq = rsqrtf(nq + 1e-6f) * scale_q, ik = rsqrtf(nk + 1e-6f);
            for (uint32_t j = 0; j < hd; ++j) { sq[j] *= iq; sk[j] *= ik; }
        }
        __syncthreads();
        const float beta = 1.0f / (1.0f + expf(-b_in[static_cast<size_t>(m) * nh + h]));
        const float v_col = v_in[hbase + col];
        float pred = 0.0f;
        for (uint32_t i = 0; i < hd; ++i) {
            float si = S[i * hd + col] * sd[i];
            S[i * hd + col] = si;
            pred = fmaf(sk[i], si, pred);
        }
        const float b_delta = beta * (v_col - pred);
        float y = 0.0f;
        for (uint32_t i = 0; i < hd; ++i) {
            float si = fmaf(sk[i], b_delta, S[i * hd + col]);
            S[i * hd + col] = si;
            y = fmaf(sq[i], si, y);
        }
        sy[col] = y;
        __syncthreads();
        if (col == 0u) {
            float ss = 0.0f;
            for (uint32_t j = 0; j < hd; ++j) ss += sy[j] * sy[j];
            sq[0] = rsqrtf(ss / static_cast<float>(hd) + eps);
        }
        __syncthreads();
        const float go = 1.0f / (1.0f + expf(-g_out[hbase + col]));
        out[hbase + col] = (sy[col] * sq[0] * o_norm[col]) * go;
        __syncthreads();
    }
}

/* Extreme Cold-Prefill Accelerator: Parallel Chunked GDN (B_C = 16 WY Solver, 0 stack frame, 0 spills!) */
static __global__ __launch_bounds__(128, 2) void k_eng_gdn_chunked_wy16(
    const float* __restrict__ qkv, const float* __restrict__ z,
    const float* __restrict__ a_in, const float* __restrict__ b_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w, float* __restrict__ ssm_st,
    float* __restrict__ out,
    uint32_t M, uint32_t hk_tot, uint32_t hv_tot, uint32_t dk, uint32_t dv, float eps, uint32_t z_sig)
{
    const uint32_t hv = blockIdx.x, col = threadIdx.x;
    if (hv >= hv_tot || col >= dv || hk_tot == 0u || hv_tot < hk_tot || dk == 0u || dv == 0u || dv > 128u) return;
    __shared__ float wy_T[16][17];
    __shared__ float qk_M[16][17];
    __shared__ float c_G[16], c_beta[16], c_iq[16], c_ik[16], c_rrms[16], sm_w[4];
    /* Store per-thread [16, 128] kp/qp/u_eff/y_loc in shared memory (16*128*4 = 8 KiB each -> 16 KiB total smem, 0 local stack frame!) */
    __shared__ float sm_kp[16][128];
    __shared__ float sm_qp[16][128];

    const uint32_t hk = hv / (hv_tot / hk_tot);
    const uint32_t qd = hk_tot * dk, conv_dim = 2u * qd + hv_tot * dv;
    const float neg_exp_a = -expf(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const float nw_val = norm_w ? norm_w[col] : 1.0f;
    const float scale_q = rsqrtf(static_cast<float>(dk));
    float* S = ssm_st + static_cast<size_t>(hv) * dk * dv;

    for (uint32_t c0 = 0; c0 < M; c0 += 16u) {
        const uint32_t clen = ((M - c0) < 16u) ? (M - c0) : 16u;
        if (col < clen) {
            const uint32_t m = c0 + col;
            const float a_pre = a_in[static_cast<size_t>(m) * hv_tot + hv] + dt_b;
            const float sp = (a_pre > 20.0f) ? a_pre : log1pf(expf(a_pre));
            c_G[col] = neg_exp_a * sp;
            c_beta[col] = 1.0f / (1.0f + expf(-b_in[static_cast<size_t>(m) * hv_tot + hv]));
            const float* row = qkv + static_cast<size_t>(m) * conv_dim;
            float nq = 0.0f, nk = 0.0f;
            for (uint32_t d = 0; d < dk; ++d) {
                float qv = row[hk * dk + d], kv = row[qd + hk * dk + d];
                nq = fmaf(qv, qv, nq); nk = fmaf(kv, kv, nk);
            }
            c_iq[col] = rsqrtf(nq + 1e-6f) * scale_q;
            c_ik[col] = rsqrtf(nk + 1e-6f);
        }
        __syncthreads();
        if (col == 0u) {
            float acc_g = 0.0f;
            for (uint32_t r = 0; r < clen; ++r) { acc_g += c_G[r]; c_G[r] = acc_g; }
        }
        __syncthreads();

        for (uint32_t idx = col; idx < clen * clen; idx += dv) {
            const uint32_t r = idx / clen, j = idx % clen;
            const float* rr = qkv + static_cast<size_t>(c0 + r) * conv_dim;
            const float* rj = qkv + static_cast<size_t>(c0 + j) * conv_dim;
            const float iqr = c_iq[r], ikr = c_ik[r], ikj = c_ik[j];
            float kk = 0.0f, qk = 0.0f;
            for (uint32_t d = 0; d < dk; ++d) {
                float qr = rr[hk * dk + d] * iqr;
                float kr = rr[qd + hk * dk + d] * ikr;
                float kj = rj[qd + hk * dk + d] * ikj;
                if (r > j) kk = fmaf(kr, kj, kk);
                if (r >= j) qk = fmaf(qr, kj, qk);
            }
            const float dec = (r >= j) ? expf(c_G[r] - c_G[j]) : 0.0f;
            wy_T[r][j] = (r > j) ? (c_beta[r] * dec * kk) : 0.0f;
            qk_M[r][j] = (r >= j) ? (dec * qk) : 0.0f;
        }
        __syncthreads();

        if (col == 0u) {
            for (uint32_t r = 0; r < clen; ++r) {
                wy_T[r][r] = 1.0f;
                for (uint32_t j = 0; j < r; ++j) {
                    float s = -wy_T[r][j];
                    for (uint32_t k = j + 1u; k < r; ++k) s = fmaf(-wy_T[r][k], wy_T[k][j], s);
                    wy_T[r][j] = s;
                }
            }
        }
        for (uint32_t r = 0; r < clen; ++r) { sm_kp[r][col] = 0.0f; sm_qp[r][col] = 0.0f; }
        __syncthreads();

        for (uint32_t d = 0; d < dk; ++d) {
            const float sd_val = S[d * dv + col];
            for (uint32_t r = 0; r < clen; ++r) {
                const float* rr = qkv + static_cast<size_t>(c0 + r) * conv_dim;
                sm_kp[r][col] = fmaf(rr[qd + hk * dk + d] * c_ik[r], sd_val, sm_kp[r][col]);
                sm_qp[r][col] = fmaf(rr[hk * dk + d] * c_iq[r], sd_val, sm_qp[r][col]);
            }
        }

        /* Reuse sm_kp[:, col] -> rhs -> u_eff, and sm_qp[:, col] -> y_loc! */
        for (uint32_t r = 0; r < clen; ++r) {
            const float* rr = qkv + static_cast<size_t>(c0 + r) * conv_dim;
            const float vr = rr[2u * qd + hv * dv + col];
            sm_kp[r][col] = c_beta[r] * (vr - expf(c_G[r]) * sm_kp[r][col]);
        }
        /* wy_T is already (I + A)^-1 (unit lower-triangular); solve in reverse r = clen-1..0 in-place on sm_kp. */
        for (int r = static_cast<int>(clen) - 1; r >= 0; --r) {
            float us = 0.0f;
            for (int j = 0; j <= r; ++j) us = fmaf(wy_T[r][j], sm_kp[j][col], us);
            sm_kp[r][col] = us;
        }

        for (uint32_t t = 0; t < clen; ++t) {
            float yt = expf(c_G[t]) * sm_qp[t][col];
            for (uint32_t r = 0; r <= t; ++r) yt = fmaf(qk_M[t][r], sm_kp[r][col], yt);
            sm_qp[t][col] = yt;
        }

        const float g_end = c_G[clen - 1u];
        const float dec_end = expf(g_end);
        for (uint32_t d = 0; d < dk; ++d) {
            float sv = S[d * dv + col] * dec_end;
            for (uint32_t r = 0; r < clen; ++r) {
                const float* rr = qkv + static_cast<size_t>(c0 + r) * conv_dim;
                sv = fmaf(rr[qd + hk * dk + d] * c_ik[r], expf(g_end - c_G[r]) * sm_kp[r][col], sv);
            }
            S[d * dv + col] = sv;
        }

        const uint32_t lane = col & 31u, warp = col >> 5u;
        for (uint32_t t = 0; t < clen; ++t) {
            const float yv = sm_qp[t][col];
            float ws = warp_reduce_sum(yv * yv);
            if (lane == 0u) sm_w[warp] = ws;
            __syncthreads();
            if (col == 0u) {
                const uint32_t nw = (dv + 31u) >> 5u;
                float tot = 0.0f;
                for (uint32_t w = 0; w < nw; ++w) tot += sm_w[w];
                c_rrms[t] = rsqrtf(tot / static_cast<float>(dv) + eps);
            }
            __syncthreads();
            const uint32_t m = c0 + t;
            const float zv = z[(static_cast<size_t>(m) * hv_tot + hv) * dv + col];
            const float gate = z_sig ? (1.0f / (1.0f + expf(-zv))) : (zv / (1.0f + expf(-zv)));
            out[(static_cast<size_t>(m) * hv_tot + hv) * dv + col] = (yv * c_rrms[t] * nw_val) * gate;
        }
        __syncthreads();
    }
}

/* ============================================================================
 * Wave 5A — Zero-Spill BM=8 In-Register Weight-Reuse Multi-Row Kernels (0-ULP == M=1!)
 * Cuts Cold-Prefill (M=2..63+) & SpecDec Verify (M=2..17) DRAM weight traffic by up to 8x
 * with ZERO global BF16 dequantization writes and 0-ULP exact FMA order parity vs M=1 GEMV.
 * ============================================================================ */

static __global__ __launch_bounds__(256, 2) void k_eng_argmax_rows_f32(
    const float* __restrict__ logits, uint32_t M, uint32_t vocab, int32_t* __restrict__ out_ids)
{
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const uint32_t m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    const float* row = logits + static_cast<size_t>(m) * vocab;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (uint32_t i = tid; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = static_cast<int32_t>(i); }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0u) out_ids[m] = s_idx[0];
}

static __device__ __forceinline__ const float* bm8_xrow(
    const float* __restrict__ x, uint32_t m0, uint32_t u, uint32_t m_max, uint32_t K)
{
    uint32_t mu = m0 + u;
    if (mu > m_max) mu = m_max;
    return x + static_cast<size_t>(mu) * K;
}

static __device__ __forceinline__ void bm8_store_rows(
    float* __restrict__ y, uint32_t m0, uint32_t M, uint32_t N, uint32_t row, uint32_t lane,
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7, float scale = 1.0f)
{
    a0 = warp_reduce_sum(a0) * scale; a1 = warp_reduce_sum(a1) * scale;
    a2 = warp_reduce_sum(a2) * scale; a3 = warp_reduce_sum(a3) * scale;
    a4 = warp_reduce_sum(a4) * scale; a5 = warp_reduce_sum(a5) * scale;
    a6 = warp_reduce_sum(a6) * scale; a7 = warp_reduce_sum(a7) * scale;
    if (lane == 0u) {
        if (m0 + 0u < M) y[static_cast<size_t>(m0 + 0u) * N + row] = a0;
        if (m0 + 1u < M) y[static_cast<size_t>(m0 + 1u) * N + row] = a1;
        if (m0 + 2u < M) y[static_cast<size_t>(m0 + 2u) * N + row] = a2;
        if (m0 + 3u < M) y[static_cast<size_t>(m0 + 3u) * N + row] = a3;
        if (m0 + 4u < M) y[static_cast<size_t>(m0 + 4u) * N + row] = a4;
        if (m0 + 5u < M) y[static_cast<size_t>(m0 + 5u) * N + row] = a5;
        if (m0 + 6u < M) y[static_cast<size_t>(m0 + 6u) * N + row] = a6;
        if (m0 + 7u < M) y[static_cast<size_t>(m0 + 7u) * N + row] = a7;
    }
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemm_bf16_bm8(
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    const uint32_t m_cnt = min(8u, M - m0);
    const uint32_t m_max = M - 1u, k8 = K >> 3u;
    const __nv_bfloat16* wr = w + static_cast<size_t>(row) * K;
    const uint4* w4 = reinterpret_cast<const uint4*>(wr);
    if (m_cnt == 2u) {
        const float* x0 = x + static_cast<size_t>(m0) * K;
        const float* x1 = x + static_cast<size_t>(m0 + 1u) * K;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
            const uint4 v = load_u4_l1_noalloc(w4, c8);
            const float f0 = __uint_as_float((v.x & 0xFFFFu) << 16), f1 = __uint_as_float(v.x & 0xFFFF0000u);
            const float f2 = __uint_as_float((v.y & 0xFFFFu) << 16), f3 = __uint_as_float(v.y & 0xFFFF0000u);
            const float f4 = __uint_as_float((v.z & 0xFFFFu) << 16), f5 = __uint_as_float(v.z & 0xFFFF0000u);
            const float f6 = __uint_as_float((v.w & 0xFFFFu) << 16), f7 = __uint_as_float(v.w & 0xFFFF0000u);
            const uint32_t b = c8 << 3u;
            auto mac8 = [&](const float* xr, float& acc) {
                acc = fmaf(f0, xr[b+0], acc); acc = fmaf(f1, xr[b+1], acc);
                acc = fmaf(f2, xr[b+2], acc); acc = fmaf(f3, xr[b+3], acc);
                acc = fmaf(f4, xr[b+4], acc); acc = fmaf(f5, xr[b+5], acc);
                acc = fmaf(f6, xr[b+6], acc); acc = fmaf(f7, xr[b+7], acc);
            };
            mac8(x0, a0); mac8(x1, a1);
        }
        for (uint32_t c = (k8 << 3u) + lane; c < K; c += 32u) {
            const float fv = __bfloat162float(wr[c]);
            a0 = fmaf(fv, x0[c], a0); a1 = fmaf(fv, x1[c], a1);
        }
        a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
        if (lane == 0u) {
            y[static_cast<size_t>(m0) * N + row]      = a0;
            y[static_cast<size_t>(m0 + 1u) * N + row] = a1;
        }
        return;
    }
    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
        const uint4 v = load_u4_l1_noalloc(w4, c8);
        const float f0 = __uint_as_float((v.x & 0xFFFFu) << 16), f1 = __uint_as_float(v.x & 0xFFFF0000u);
        const float f2 = __uint_as_float((v.y & 0xFFFFu) << 16), f3 = __uint_as_float(v.y & 0xFFFF0000u);
        const float f4 = __uint_as_float((v.z & 0xFFFFu) << 16), f5 = __uint_as_float(v.z & 0xFFFF0000u);
        const float f6 = __uint_as_float((v.w & 0xFFFFu) << 16), f7 = __uint_as_float(v.w & 0xFFFF0000u);
        const uint32_t b = c8 << 3u;
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (u < m_cnt) {
                const float* xr = bm8_xrow(x, m0, u, m_max, K);
                float acc = a[u];
                acc = fmaf(f0, xr[b+0], acc); acc = fmaf(f1, xr[b+1], acc);
                acc = fmaf(f2, xr[b+2], acc); acc = fmaf(f3, xr[b+3], acc);
                acc = fmaf(f4, xr[b+4], acc); acc = fmaf(f5, xr[b+5], acc);
                acc = fmaf(f6, xr[b+6], acc); acc = fmaf(f7, xr[b+7], acc);
                a[u] = acc;
            }
        }
    }
    for (uint32_t c = (k8 << 3u) + lane; c < K; c += 32u) {
        const float fv = __bfloat162float(wr[c]);
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (u < m_cnt) a[u] = fmaf(fv, bm8_xrow(x, m0, u, m_max, K)[c], a[u]);
        }
    }
    bm8_store_rows(y, m0, M, N, row, lane, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
}

static __global__ __launch_bounds__(128, 2) void k_eng_gemm_bf12_bm8(
    const uint32_t* __restrict__ w12, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    const uint32_t m_max = M - 1u, groups = K >> 3u;
    const uint32_t* wr = w12 + static_cast<size_t>(row) * (groups * 3u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint32_t g = lane; g < groups; g += 32u) {
        const uint32_t w0 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 0u);
        const uint32_t w1 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 1u);
        const uint32_t w2 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 2u);
        const float f0 = unpack_bf12_to_f32(w0),                               f1 = unpack_bf12_to_f32(w0 >> 12);
        const float f2 = unpack_bf12_to_f32((w0 >> 24) | ((w1 & 0xFu) << 8)),  f3 = unpack_bf12_to_f32(w1 >> 4);
        const float f4 = unpack_bf12_to_f32(w1 >> 16),                         f5 = unpack_bf12_to_f32((w1 >> 28) | ((w2 & 0xFFu) << 4));
        const float f6 = unpack_bf12_to_f32(w2 >> 8),                          f7 = unpack_bf12_to_f32(w2 >> 20);
        const uint32_t b = g << 3u;
        auto mac8 = [&](const float* xr, float& acc) {
            acc = fmaf(f0, xr[b+0], acc); acc = fmaf(f1, xr[b+1], acc);
            acc = fmaf(f2, xr[b+2], acc); acc = fmaf(f3, xr[b+3], acc);
            acc = fmaf(f4, xr[b+4], acc); acc = fmaf(f5, xr[b+5], acc);
            acc = fmaf(f6, xr[b+6], acc); acc = fmaf(f7, xr[b+7], acc);
        };
        mac8(bm8_xrow(x, m0, 0u, m_max, K), a0); mac8(bm8_xrow(x, m0, 1u, m_max, K), a1);
        mac8(bm8_xrow(x, m0, 2u, m_max, K), a2); mac8(bm8_xrow(x, m0, 3u, m_max, K), a3);
        mac8(bm8_xrow(x, m0, 4u, m_max, K), a4); mac8(bm8_xrow(x, m0, 5u, m_max, K), a5);
        mac8(bm8_xrow(x, m0, 6u, m_max, K), a6); mac8(bm8_xrow(x, m0, 7u, m_max, K), a7);
    }
    bm8_store_rows(y, m0, M, N, row, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

/* ============================================================================
 * Lossless Per-Row Exponent-Window BF12 (`M <= 8`, <= 1e-6 / 0-ULP on weights
 * within 2^14 of row peak, 1.5 B/param -> 310-322.5 GB/s eff. BF16 on GB10!)
 *   - 12 bits/elem: bit 11 = sign, bits [10:7] = e_off in {0 (zero), 1..15}, bits [6:0] = exact BF16 mantissa
 *   - Per-row `uint8_t e_base[N]`: exp_bf16 = e_base + e_off - 1 (exact 0-ULP bit reconstruction!)
 * ============================================================================ */
static __device__ __forceinline__ uint32_t pack_lossless_bf12_code(uint16_t bf16_bits, uint32_t e_base) {
    const uint32_t exp = (static_cast<uint32_t>(bf16_bits) >> 7u) & 0xFFu;
    if (exp < e_base || exp == 0u || exp == 255u) return 0u;
    uint32_t e_off = exp - e_base + 1u;
    if (e_off > 15u) e_off = 15u;
    const uint32_t sign = (static_cast<uint32_t>(bf16_bits) >> 15u) & 1u;
    const uint32_t mant = static_cast<uint32_t>(bf16_bits) & 0x7Fu;
    return (sign << 11u) | (e_off << 7u) | mant;
}

static __device__ __forceinline__ float unpack_lossless_bf12_f32(uint32_t code12, uint32_t e_base) {
    const uint32_t e_off = (code12 >> 7u) & 0xFu;
    if (e_off == 0u) return 0.0f;
    const uint32_t sign = (code12 & 0x800u) << 20u;
    const uint32_t exp  = (e_base + e_off - 1u) << 23u;
    const uint32_t mant = (code12 & 0x7Fu) << 16u;
    return __uint_as_float(sign | exp | mant);
}

static __global__ __launch_bounds__(128, 4) void k_eng_pack_lossless_bf12(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t*            __restrict__ dst_w12,
    uint8_t*             __restrict__ dst_ebase,
    uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    if (row >= N) return;
    const uint32_t groups = K >> 3u;
    const uint16_t* sr = reinterpret_cast<const uint16_t*>(src_bf16 + static_cast<size_t>(row) * K);
    uint32_t* dr = dst_w12 + static_cast<size_t>(row) * (groups * 3u);

    uint32_t emax = 0u;
    for (uint32_t c = lane; c < K; c += 32u) {
        const uint32_t e = (static_cast<uint32_t>(sr[c]) >> 7u) & 0xFFu;
        if (e < 255u && e > emax) emax = e;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, emax, off);
        if (o > emax) emax = o;
    }
    const uint32_t e_base = (emax >= 15u) ? (emax - 14u) : 1u;
    if (lane == 0u) dst_ebase[row] = static_cast<uint8_t>(e_base);

    for (uint32_t g = lane; g < groups; g += 32u) {
        const uint16_t* sp = sr + (g << 3u);
        const uint32_t c0 = pack_lossless_bf12_code(sp[0], e_base);
        const uint32_t c1 = pack_lossless_bf12_code(sp[1], e_base);
        const uint32_t c2 = pack_lossless_bf12_code(sp[2], e_base);
        const uint32_t c3 = pack_lossless_bf12_code(sp[3], e_base);
        const uint32_t c4 = pack_lossless_bf12_code(sp[4], e_base);
        const uint32_t c5 = pack_lossless_bf12_code(sp[5], e_base);
        const uint32_t c6 = pack_lossless_bf12_code(sp[6], e_base);
        const uint32_t c7 = pack_lossless_bf12_code(sp[7], e_base);
        uint32_t* dp = dr + g * 3u;
        dp[0] = c0 | (c1 << 12u) | ((c2 & 0xFFu) << 24u);
        dp[1] = (c2 >> 8u) | (c3 << 4u) | (c4 << 16u) | ((c5 & 0xFu) << 28u);
        dp[2] = (c5 >> 4u) | (c6 << 8u) | (c7 << 20u);
    }
}

static __global__ __launch_bounds__(128, 4) void k_eng_gemv_lossless_bf12(
    const uint32_t* __restrict__ w12,
    const uint8_t*  __restrict__ e_base_arr,
    const float*    __restrict__ x,
    float*          __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row < N && m < M) {
        const uint32_t e_base = static_cast<uint32_t>(__ldg(&e_base_arr[row]));
        const uint32_t groups = K >> 3u;
        const uint32_t* wr    = w12 + static_cast<size_t>(row) * (groups * 3u);
        const float*    xr    = x + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (uint32_t g = lane; g < groups; g += 32u) {
            const uint32_t w0 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 0u);
            const uint32_t w1 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 1u);
            const uint32_t w2 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 2u);
            const uint32_t base = g << 3u;
            acc = fmaf(unpack_lossless_bf12_f32(w0, e_base),                                xr[base + 0u], acc);
            acc = fmaf(unpack_lossless_bf12_f32(w0 >> 12u, e_base),                         xr[base + 1u], acc);
            acc = fmaf(unpack_lossless_bf12_f32((w0 >> 24u) | ((w1 & 0xFu) << 8u), e_base), xr[base + 2u], acc);
            acc = fmaf(unpack_lossless_bf12_f32(w1 >> 4u, e_base),                          xr[base + 3u], acc);
            acc = fmaf(unpack_lossless_bf12_f32(w1 >> 16u, e_base),                         xr[base + 4u], acc);
            acc = fmaf(unpack_lossless_bf12_f32((w1 >> 28u) | ((w2 & 0xFFu) << 4u), e_base),xr[base + 5u], acc);
            acc = fmaf(unpack_lossless_bf12_f32(w2 >> 8u, e_base),                          xr[base + 6u], acc);
            acc = fmaf(unpack_lossless_bf12_f32(w2 >> 20u, e_base),                         xr[base + 7u], acc);
        }
        const float s = warp_reduce_sum(acc);
        if (lane == 0u) y[static_cast<size_t>(m) * N + row] = s;
    }
    BE_PDL_TAIL();
}

/* Exactly R rows (2 to 4) against one read of the matrix: a pass of two, a word and its check, pays for two. */
template <uint32_t R>
static __global__ __launch_bounds__(128, 4) void k_eng_gemm_lossless_bf12_rows(
    const uint32_t* __restrict__ w12,
    const uint8_t*  __restrict__ e_base_arr,
    const float*    __restrict__ x,
    float*          __restrict__ y,
    uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    if (row < N) {
        const uint32_t e_base = static_cast<uint32_t>(__ldg(&e_base_arr[row]));
        const uint32_t groups = K >> 3u;
        const uint32_t* wr    = w12 + static_cast<size_t>(row) * (groups * 3u);
        float acc[R];
        #pragma unroll
        for (uint32_t m = 0u; m < R; ++m) acc[m] = 0.0f;
        for (uint32_t g = lane; g < groups; g += 32u) {
            const uint32_t w0 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 0u);
            const uint32_t w1 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 1u);
            const uint32_t w2 = load_u32_l1_noalloc(wr, static_cast<size_t>(g) * 3u + 2u);
            const float f0 = unpack_lossless_bf12_f32(w0, e_base);
            const float f1 = unpack_lossless_bf12_f32(w0 >> 12u, e_base);
            const float f2 = unpack_lossless_bf12_f32((w0 >> 24u) | ((w1 & 0xFu) << 8u), e_base);
            const float f3 = unpack_lossless_bf12_f32(w1 >> 4u, e_base);
            const float f4 = unpack_lossless_bf12_f32(w1 >> 16u, e_base);
            const float f5 = unpack_lossless_bf12_f32((w1 >> 28u) | ((w2 & 0xFFu) << 4u), e_base);
            const float f6 = unpack_lossless_bf12_f32(w2 >> 8u, e_base);
            const float f7 = unpack_lossless_bf12_f32(w2 >> 20u, e_base);
            #pragma unroll
            for (uint32_t m = 0u; m < R; ++m) {
                const float* xr = x + static_cast<size_t>(m) * K + (g << 3u);
                float a = acc[m];
                a = fmaf(f0, xr[0], a); a = fmaf(f1, xr[1], a); a = fmaf(f2, xr[2], a); a = fmaf(f3, xr[3], a);
                a = fmaf(f4, xr[4], a); a = fmaf(f5, xr[5], a); a = fmaf(f6, xr[6], a); a = fmaf(f7, xr[7], a);
                acc[m] = a;
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < R; ++m) {
            const float s = warp_reduce_sum(acc[m]);
            if (lane == 0u) y[static_cast<size_t>(m) * N + row] = s;
        }
    }
    BE_PDL_TAIL();
}

static __device__ __forceinline__ float load_smem_x16_sum(const float* xp, float4 (&xv)[4]) {
    xv[0] = make_float4(xp[0],  xp[1],  xp[2],  xp[3]);
    xv[1] = make_float4(xp[4],  xp[5],  xp[6],  xp[7]);
    xv[2] = make_float4(xp[8],  xp[9],  xp[10], xp[11]);
    xv[3] = make_float4(xp[12], xp[13], xp[14], xp[15]);
    return (xv[0].x + xv[0].y + xv[0].z + xv[0].w) + (xv[1].x + xv[1].y + xv[1].z + xv[1].w) +
           (xv[2].x + xv[2].y + xv[2].z + xv[2].w) + (xv[3].x + xv[3].y + xv[3].z + xv[3].w);
}

static __device__ __forceinline__ float dot_affine_4b_u2(uint2 w2, const float4 (&xv)[4], float sx, float sc, float bi) {
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint32_t word = (k == 0) ? w2.x : w2.y;
        const float4& a = xv[k * 2 + 0];
        const float4& b = xv[k * 2 + 1];
        acc = fmaf(static_cast<float>(word & 0xFu), a.x, acc);
        acc = fmaf(static_cast<float>((word >> 4) & 0xFu), a.y, acc);
        acc = fmaf(static_cast<float>((word >> 8) & 0xFu), a.z, acc);
        acc = fmaf(static_cast<float>((word >> 12) & 0xFu), a.w, acc);
        acc = fmaf(static_cast<float>((word >> 16) & 0xFu), b.x, acc);
        acc = fmaf(static_cast<float>((word >> 20) & 0xFu), b.y, acc);
        acc = fmaf(static_cast<float>((word >> 24) & 0xFu), b.z, acc);
        acc = fmaf(static_cast<float>(word >> 28), b.w, acc);
    }
    return fmaf(acc, sc, sx * bi);
}

static __device__ __forceinline__ uint2 load_u2_l1_noalloc(const uint2* p, size_t idx) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y) : "l"(p + idx));
#else
    v = __ldg(p + idx);
#endif
    return v;
}

/* Single-Pass Templated MB in {1, 8, 16} Zero-Bank-Conflict Shared-X (s_x[MB][32][20], 16B-aligned
 * bank-free LDS.128!) 0-ULP M=1..16 Affine Kernel:
 *   - MB <= 8 processes 2 output rows per warp (16 rows/CTA -> 2x fewer CTAs & 2x less L2 X reload!).
 *   - MB == 16 processes 1 output row per warp (8 rows/CTA -> <= 16 accumulators, 0 spills!).
 *   - Unpacks each 4-weight sub-chunk ONCE into registers, then FMAs across all MB rows with 0 branches.
 *   - Identical FP32 accumulation order across MB=1, MB=8, and MB=16 -> guaranteed 0-ULP SpecDec parity! */
template <int MB, int RPW>
static __global__ __launch_bounds__(256, (MB == 1 ? 4 : 2)) void k_eng_qmm_affine_bm(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t row0 = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0 = blockIdx.y * static_cast<uint32_t>(MB);
    if (m0 >= M) return;
    __shared__ __align__(16) float s_x[MB][32][20];
    const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0);
    const uint32_t gsh = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t gpr = K >> gsh;

    bool vr[RPW];
    const uint32_t* wr[RPW];
    const __nv_bfloat16* scp[RPW];
    const __nv_bfloat16* bip[RPW];
    float a[RPW][MB];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        vr[r] = (row0 + static_cast<uint32_t>(r) < N);
        const uint32_t sr = vr[r] ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
        wr[r]  = w      + static_cast<size_t>(sr) * wpr;
        scp[r] = scales + static_cast<size_t>(sr) * gpr;
        bip[r] = biases + static_cast<size_t>(sr) * gpr;
        #pragma unroll
        for (int u = 0; u < MB; ++u) a[r][u] = 0.0f;
    }

    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t c_load = tid << 1u;
        for (uint32_t u = m_cnt; u < static_cast<uint32_t>(MB); ++u) {
            s_x[u][c_load >> 4u][c_load & 15u] = 0.0f;
            s_x[u][c_load >> 4u][(c_load & 15u) + 1u] = 0.0f;
        }
    }

    if ((bits == 2u || bits == 4u || bits == 6u || bits == 8u) && (K & 15u) == 0u && (gs & 15u) == 0u) {
        const uint32_t n16 = K >> 4u;
        for (uint32_t kb = 0u; kb < K; kb += 512u) {
            const uint32_t c_load = tid << 1u;
            for (uint32_t u = 0u; u < m_cnt; ++u) {
                const float* xr = x + static_cast<size_t>(m0 + u) * K + kb;
                if (kb + c_load + 1u < K) {
                    const float2 v2 = *reinterpret_cast<const float2*>(xr + c_load);
                    s_x[u][c_load >> 4u][c_load & 15u] = v2.x;
                    s_x[u][c_load >> 4u][(c_load & 15u) + 1u] = v2.y;
                } else {
                    s_x[u][c_load >> 4u][c_load & 15u] = (kb + c_load < K) ? xr[c_load] : 0.0f;
                    s_x[u][c_load >> 4u][(c_load & 15u) + 1u] = 0.0f;
                }
            }
            __syncthreads();
            const uint32_t ig = (kb >> 4u) + lane;
            if (vr[0] && ig < n16) {
                const uint32_t g = (ig << 4u) >> gsh;
                if (bits == 4u) {
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        const float sc0 = __bfloat162float(__ldg(&scp[r][g])), bi0 = __bfloat162float(__ldg(&bip[r][g]));
                        const uint2 w_0 = load_u2_l1_noalloc(reinterpret_cast<const uint2*>(wr[r]), ig);
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const uint32_t h16 = (s == 0) ? (w_0.x & 0xFFFFu) : (s == 1) ? (w_0.x >> 16u) : (s == 2) ? (w_0.y & 0xFFFFu) : (w_0.y >> 16u);
                            const float w0 = fmaf(static_cast<float>(h16 & 15u), sc0, bi0);
                            const float w1 = fmaf(static_cast<float>((h16 >> 4u) & 15u), sc0, bi0);
                            const float w2 = fmaf(static_cast<float>((h16 >> 8u) & 15u), sc0, bi0);
                            const float w3 = fmaf(static_cast<float>(h16 >> 12u), sc0, bi0);
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const float4 x4 = *reinterpret_cast<const float4*>(&s_x[u][lane][s * 4]);
                                a[r][u] = fmaf(w0, x4.x, fmaf(w1, x4.y, fmaf(w2, x4.z, fmaf(w3, x4.w, a[r][u]))));
                            }
                        }
                    }
                } else if (bits == 8u) {
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        const float sc0 = __bfloat162float(__ldg(&scp[r][g])), bi0 = __bfloat162float(__ldg(&bip[r][g]));
                        const uint4 w_0 = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr[r]), ig);
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const uint32_t wd = (s == 0) ? w_0.x : (s == 1) ? w_0.y : (s == 2) ? w_0.z : w_0.w;
                            const float w0 = fmaf(static_cast<float>(wd & 255u), sc0, bi0);
                            const float w1 = fmaf(static_cast<float>((wd >> 8u) & 255u), sc0, bi0);
                            const float w2 = fmaf(static_cast<float>((wd >> 16u) & 255u), sc0, bi0);
                            const float w3 = fmaf(static_cast<float>(wd >> 24u), sc0, bi0);
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const float4 x4 = *reinterpret_cast<const float4*>(&s_x[u][lane][s * 4]);
                                a[r][u] = fmaf(w0, x4.x, fmaf(w1, x4.y, fmaf(w2, x4.z, fmaf(w3, x4.w, a[r][u]))));
                            }
                        }
                    }
                } else if (bits == 6u) {
                    const uint32_t o = ig * 3u;
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        const float sc0 = __bfloat162float(__ldg(&scp[r][g])), bi0 = __bfloat162float(__ldg(&bip[r][g]));
                        const uint32_t w00 = load_u32_l1_noalloc(wr[r], o), w01 = load_u32_l1_noalloc(wr[r], o + 1u), w02 = load_u32_l1_noalloc(wr[r], o + 2u);
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            uint32_t q0, q1, q2, q3;
                            if (s == 0) {
                                q0 = w00 & 63u; q1 = (w00 >> 6u) & 63u; q2 = (w00 >> 12u) & 63u; q3 = (w00 >> 18u) & 63u;
                            } else if (s == 1) {
                                q0 = (w00 >> 24u) & 63u; q1 = ((w00 >> 30u) | (w01 << 2u)) & 63u; q2 = (w01 >> 4u) & 63u; q3 = (w01 >> 10u) & 63u;
                            } else if (s == 2) {
                                q0 = (w01 >> 16u) & 63u; q1 = (w01 >> 22u) & 63u; q2 = ((w01 >> 28u) | (w02 << 4u)) & 63u; q3 = (w02 >> 2u) & 63u;
                            } else {
                                q0 = (w02 >> 8u) & 63u; q1 = (w02 >> 14u) & 63u; q2 = (w02 >> 20u) & 63u; q3 = (w02 >> 26u) & 63u;
                            }
                            const float w0 = fmaf(static_cast<float>(q0), sc0, bi0);
                            const float w1 = fmaf(static_cast<float>(q1), sc0, bi0);
                            const float w2 = fmaf(static_cast<float>(q2), sc0, bi0);
                            const float w3 = fmaf(static_cast<float>(q3), sc0, bi0);
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const float4 x4 = *reinterpret_cast<const float4*>(&s_x[u][lane][s * 4]);
                                a[r][u] = fmaf(w0, x4.x, fmaf(w1, x4.y, fmaf(w2, x4.z, fmaf(w3, x4.w, a[r][u]))));
                            }
                        }
                    }
                } else { /* bits == 2u */
                    #pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        const float sc0 = __bfloat162float(__ldg(&scp[r][g])), bi0 = __bfloat162float(__ldg(&bip[r][g]));
                        const uint32_t w_0 = load_u32_l1_noalloc(wr[r], ig);
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const uint32_t b8 = (w_0 >> (s * 8)) & 255u;
                            const float w0 = fmaf(static_cast<float>(b8 & 3u), sc0, bi0);
                            const float w1 = fmaf(static_cast<float>((b8 >> 2u) & 3u), sc0, bi0);
                            const float w2 = fmaf(static_cast<float>((b8 >> 4u) & 3u), sc0, bi0);
                            const float w3 = fmaf(static_cast<float>(b8 >> 6u), sc0, bi0);
                            #pragma unroll
                            for (int u = 0; u < MB; ++u) {
                                const float4 x4 = *reinterpret_cast<const float4*>(&s_x[u][lane][s * 4]);
                                a[r][u] = fmaf(w0, x4.x, fmaf(w1, x4.y, fmaf(w2, x4.z, fmaf(w3, x4.w, a[r][u]))));
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if (vr[0]) {
        const uint32_t mask = (1u << bits) - 1u;
        for (uint32_t c = lane; c < K; c += 32u) {
            const uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u, g = c >> gsh;
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                uint32_t q0 = load_u32_l1_noalloc(wr[r], wi) >> sh;
                if (sh + bits > 32u) q0 |= load_u32_l1_noalloc(wr[r], wi + 1u) << (32u - sh);
                const float wv0 = fmaf(static_cast<float>(q0 & mask), __bfloat162float(__ldg(&scp[r][g])), __bfloat162float(__ldg(&bip[r][g])));
                #pragma unroll
                for (int u = 0; u < MB; ++u) {
                    if (u < static_cast<int>(m_cnt)) {
                        a[r][u] = fmaf(wv0, x[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * K + c], a[r][u]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (vr[r]) {
            #pragma unroll
            for (int u = 0; u < MB; ++u) {
                if (m0 + static_cast<uint32_t>(u) < M) {
                    const float sv = warp_reduce_sum(a[r][u]);
                    if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + row0 + static_cast<uint32_t>(r)] = sv;
                }
            }
        }
    }
}

/* Single-Pass Templated MB in {1, 8, 16} Zero-Bank-Conflict Shared-X 0-ULP JANGH2 Kernel! */
template <int MB, int RPW>
static __global__ __launch_bounds__(256, (MB == 1 ? 4 : 2)) void k_eng_qmm_jangh2_bm(
    const uint32_t* __restrict__ w, const __half* __restrict__ scales,
    const float* __restrict__ x_had, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr)
{
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t row0 = (blockIdx.x * 8u + warp) * static_cast<uint32_t>(RPW);
    const uint32_t m0 = blockIdx.y * static_cast<uint32_t>(MB);
    if (m0 >= M) return;
    __shared__ __align__(16) float s_x[MB][32][20];
    const uint32_t m_cnt = min(static_cast<uint32_t>(MB), M - m0), nw = K >> 4u;

    bool vr[RPW];
    uint32_t srow[RPW];
    const uint32_t* wr[RPW];
    float a[RPW][MB];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        vr[r] = (row0 + static_cast<uint32_t>(r) < N);
        srow[r] = vr[r] ? (row0 + static_cast<uint32_t>(r)) : (N - 1u);
        wr[r] = w + static_cast<size_t>(srow[r]) * wpr;
        #pragma unroll
        for (int u = 0; u < MB; ++u) a[r][u] = 0.0f;
    }

    if (m_cnt < static_cast<uint32_t>(MB)) {
        const uint32_t c_load = tid << 1u;
        for (uint32_t u = m_cnt; u < static_cast<uint32_t>(MB); ++u) {
            s_x[u][c_load >> 4u][c_load & 15u] = 0.0f;
            s_x[u][c_load >> 4u][(c_load & 15u) + 1u] = 0.0f;
        }
    }

    auto jh2 = [](uint32_t q) -> float {
        const float mag = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.45283125f : 1.51044375f;
        return ((q & 2u) != 0u) ? mag : -mag;
    };

    for (uint32_t kb = 0u; kb < K; kb += 512u) {
        const uint32_t c_load = tid << 1u;
        for (uint32_t u = 0u; u < m_cnt; ++u) {
            const float* xr = x_had + static_cast<size_t>(m0 + u) * K + kb;
            if (kb + c_load + 1u < K) {
                const float2 v2 = *reinterpret_cast<const float2*>(xr + c_load);
                s_x[u][c_load >> 4u][c_load & 15u] = v2.x;
                s_x[u][c_load >> 4u][(c_load & 15u) + 1u] = v2.y;
            } else {
                s_x[u][c_load >> 4u][c_load & 15u] = (kb + c_load < K) ? xr[c_load] : 0.0f;
                s_x[u][c_load >> 4u][(c_load & 15u) + 1u] = 0.0f;
            }
        }
        __syncthreads();
        const uint32_t wi = (kb >> 4u) + lane;
        if (vr[0] && wi < nw) {
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t w_0 = load_u32_l1_noalloc(wr[r], wi);
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t b8 = (w_0 >> (s * 8)) & 255u;
                    const float w0 = jh2(b8 & 3u);
                    const float w1 = jh2((b8 >> 2u) & 3u);
                    const float w2 = jh2((b8 >> 4u) & 3u);
                    const float w3 = jh2(b8 >> 6u);
                    #pragma unroll
                    for (int u = 0; u < MB; ++u) {
                        const float4 x4 = *reinterpret_cast<const float4*>(&s_x[u][lane][s * 4]);
                        a[r][u] = fmaf(w0, x4.x, fmaf(w1, x4.y, fmaf(w2, x4.z, fmaf(w3, x4.w, a[r][u]))));
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (vr[r]) {
            const float sc = __half2float(__ldg(&scales[srow[r]]));
            #pragma unroll
            for (int u = 0; u < MB; ++u) {
                if (m0 + static_cast<uint32_t>(u) < M) {
                    const float sv = warp_reduce_sum(a[r][u]) * sc;
                    if (lane == 0u) y[static_cast<size_t>(m0 + static_cast<uint32_t>(u)) * N + row0 + static_cast<uint32_t>(r)] = sv;
                }
            }
        }
    }
}

/* Zero-Bank-Conflict Shared-X (s_x[8][32][17], gcd(17,32)=1, 17 KiB SMEM) 16-col x 8-row 0-ULP SpecDec Verify Kernel! */
static __global__ __launch_bounds__(256, 2) void k_eng_qmm_affine_bm8(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ biases,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t r0 = blockIdx.x * 16u + warp * 2u, m0 = blockIdx.y * 8u;
    if (m0 >= M) return;
    __shared__ float s_x[8][32][17];
    const uint32_t m_cnt = min(8u, M - m0);
    const bool v0 = (r0 < N), v1 = (r0 + 1u < N);
    const uint32_t sr0 = v0 ? r0 : (N - 1u), sr1 = v1 ? (r0 + 1u) : sr0;
    const uint32_t gsh = static_cast<uint32_t>(__ffs(static_cast<int>(gs)) - 1);
    const uint32_t gpr = K >> gsh;
    const uint32_t* wr0 = w + static_cast<size_t>(sr0) * wpr;
    const uint32_t* wr1 = w + static_cast<size_t>(sr1) * wpr;
    const __nv_bfloat16* sc0p = scales + static_cast<size_t>(sr0) * gpr, *bi0p = biases + static_cast<size_t>(sr0) * gpr;
    const __nv_bfloat16* sc1p = scales + static_cast<size_t>(sr1) * gpr, *bi1p = biases + static_cast<size_t>(sr1) * gpr;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    auto acc_pair = [&](uint32_t u, float d0, float d1) {
        if (u == 0u) { a0 += d0; b0 += d1; } else if (u == 1u) { a1 += d0; b1 += d1; }
        else if (u == 2u) { a2 += d0; b2 += d1; } else if (u == 3u) { a3 += d0; b3 += d1; }
        else if (u == 4u) { a4 += d0; b4 += d1; } else if (u == 5u) { a5 += d0; b5 += d1; }
        else if (u == 6u) { a6 += d0; b6 += d1; } else { a7 += d0; b7 += d1; }
    };

    if ((bits == 2u || bits == 4u || bits == 6u || bits == 8u) && (K & 15u) == 0u && (gs & 15u) == 0u) {
        const uint32_t n16 = K >> 4u;
        for (uint32_t kb = 0u; kb < K; kb += 512u) {
            const uint32_t c_load = tid << 1u;
            for (uint32_t u = 0u; u < m_cnt; ++u) {
                const float* xr = x + static_cast<size_t>(m0 + u) * K + kb;
                if (kb + c_load + 1u < K) {
                    const float2 v2 = *reinterpret_cast<const float2*>(xr + c_load);
                    s_x[u][c_load >> 4u][c_load & 15u] = v2.x;
                    s_x[u][c_load >> 4u][(c_load & 15u) + 1u] = v2.y;
                } else {
                    s_x[u][c_load >> 4u][c_load & 15u] = (kb + c_load < K) ? xr[c_load] : 0.0f;
                    s_x[u][c_load >> 4u][(c_load & 15u) + 1u] = 0.0f;
                }
            }
            __syncthreads();
            const uint32_t ig = (kb >> 4u) + lane;
            if (v0 && ig < n16) {
                const uint32_t g = (ig << 4u) >> gsh;
                const float sc0 = __bfloat162float(__ldg(&sc0p[g])), bi0 = __bfloat162float(__ldg(&bi0p[g]));
                const float sc1 = __bfloat162float(__ldg(&sc1p[g])), bi1 = __bfloat162float(__ldg(&bi1p[g]));
                if (bits == 4u) {
                    const uint2 w_0 = reinterpret_cast<const uint2*>(wr0)[ig], w_1 = reinterpret_cast<const uint2*>(wr1)[ig];
                    #pragma unroll 1
                    for (uint32_t u = 0u; u < m_cnt; ++u) {
                        float4 xv[4]; float sx = load_smem_x16_sum(s_x[u][lane], xv);
                        acc_pair(u, dot_affine_4b_u2(w_0, xv, sx, sc0, bi0), dot_affine_4b_u2(w_1, xv, sx, sc1, bi1));
                    }
                } else if (bits == 8u) {
                    const uint4 w_0 = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr0), ig);
                    const uint4 w_1 = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(wr1), ig);
                    #pragma unroll 1
                    for (uint32_t u = 0u; u < m_cnt; ++u) {
                        float4 xv[4]; (void)load_smem_x16_sum(s_x[u][lane], xv);
                        acc_pair(u, dot_affine_8b_u4(w_0, reinterpret_cast<const float*>(xv), 0u, sc0, bi0),
                                    dot_affine_8b_u4(w_1, reinterpret_cast<const float*>(xv), 0u, sc1, bi1));
                    }
                } else if (bits == 6u) {
                    const uint32_t o = ig * 3u;
                    const uint32_t w00 = load_u32_l1_noalloc(wr0, o), w01 = load_u32_l1_noalloc(wr0, o + 1u), w02 = load_u32_l1_noalloc(wr0, o + 2u);
                    const uint32_t w10 = load_u32_l1_noalloc(wr1, o), w11 = load_u32_l1_noalloc(wr1, o + 1u), w12 = load_u32_l1_noalloc(wr1, o + 2u);
                    #pragma unroll 1
                    for (uint32_t u = 0u; u < m_cnt; ++u) {
                        float4 xv[4]; float sx = load_smem_x16_sum(s_x[u][lane], xv);
                        acc_pair(u, dot_affine_6b_u32x3(w00, w01, w02, xv[0], xv[1], xv[2], xv[3], sx, sc0, bi0),
                                    dot_affine_6b_u32x3(w10, w11, w12, xv[0], xv[1], xv[2], xv[3], sx, sc1, bi1));
                    }
                } else {
                    const uint32_t w_0 = load_u32_l1_noalloc(wr0, ig), w_1 = load_u32_l1_noalloc(wr1, ig);
                    #pragma unroll 1
                    for (uint32_t u = 0u; u < m_cnt; ++u) {
                        float4 xv[4]; float sx = load_smem_x16_sum(s_x[u][lane], xv);
                        acc_pair(u, dot_affine_2b_u32(w_0, xv, sx, sc0, bi0), dot_affine_2b_u32(w_1, xv, sx, sc1, bi1));
                    }
                }
            }
            __syncthreads();
        }
    } else if ((bits == 3u || bits == 5u) && (K & 31u) == 0u && (gs & 31u) == 0u) {
        const uint32_t n32 = K >> 5u;
        for (uint32_t kb = 0u; kb < K; kb += 1024u) {
            const uint32_t ig = (kb >> 5u) + lane;
            for (uint32_t hi = 0u; hi < 2u; ++hi) {
                const uint32_t sub_kb = kb + hi * 512u, c_load = tid << 1u;
                for (uint32_t u = 0u; u < m_cnt; ++u) {
                    const float* xr = x + static_cast<size_t>(m0 + u) * K + sub_kb;
                    s_x[u][c_load >> 4u][c_load & 15u] = (sub_kb + c_load < K) ? xr[c_load] : 0.0f;
                    s_x[u][c_load >> 4u][(c_load & 15u) + 1u] = (sub_kb + c_load + 1u < K) ? xr[c_load + 1u] : 0.0f;
                }
                __syncthreads();
                if (v0 && ((lane >> 4u) == hi) && ig < n32) {
                    const uint32_t g = (ig << 5u) >> gsh, c16 = (lane & 15u) << 1u;
                    const float sc0 = __bfloat162float(__ldg(&sc0p[g])), bi0 = __bfloat162float(__ldg(&bi0p[g]));
                    const float sc1 = __bfloat162float(__ldg(&sc1p[g])), bi1 = __bfloat162float(__ldg(&bi1p[g]));
                    if (bits == 3u) {
                        const uint32_t o = ig * 3u;
                        const uint32_t w00 = load_u32_l1_noalloc(wr0, o), w01 = load_u32_l1_noalloc(wr0, o + 1u), w02 = load_u32_l1_noalloc(wr0, o + 2u);
                        const uint32_t w10 = load_u32_l1_noalloc(wr1, o), w11 = load_u32_l1_noalloc(wr1, o + 1u), w12 = load_u32_l1_noalloc(wr1, o + 2u);
                        #pragma unroll 1
                        for (uint32_t u = 0u; u < m_cnt; ++u) {
                            float4 xv[8], lo[4], hi4[4];
                            float sx = load_smem_x16_sum(s_x[u][c16], lo) + load_smem_x16_sum(s_x[u][c16 + 1u], hi4);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) { xv[j] = lo[j]; xv[4 + j] = hi4[j]; }
                            acc_pair(u, dot_affine_3b_u32x3(w00, w01, w02, xv, sx, sc0, bi0),
                                        dot_affine_3b_u32x3(w10, w11, w12, xv, sx, sc1, bi1));
                        }
                    } else {
                        const uint32_t o = ig * 5u;
                        const uint32_t w00 = load_u32_l1_noalloc(wr0, o), w01 = load_u32_l1_noalloc(wr0, o + 1u), w02 = load_u32_l1_noalloc(wr0, o + 2u), w03 = load_u32_l1_noalloc(wr0, o + 3u), w04 = load_u32_l1_noalloc(wr0, o + 4u);
                        const uint32_t w10 = load_u32_l1_noalloc(wr1, o), w11 = load_u32_l1_noalloc(wr1, o + 1u), w12 = load_u32_l1_noalloc(wr1, o + 2u), w13 = load_u32_l1_noalloc(wr1, o + 3u), w14 = load_u32_l1_noalloc(wr1, o + 4u);
                        #pragma unroll 1
                        for (uint32_t u = 0u; u < m_cnt; ++u) {
                            float4 xv[8], lo[4], hi4[4];
                            float sx = load_smem_x16_sum(s_x[u][c16], lo) + load_smem_x16_sum(s_x[u][c16 + 1u], hi4);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) { xv[j] = lo[j]; xv[4 + j] = hi4[j]; }
                            acc_pair(u, dot_affine_5b_u32x5(w00, w01, w02, w03, w04, xv, sx, sc0, bi0),
                                        dot_affine_5b_u32x5(w10, w11, w12, w13, w14, xv, sx, sc1, bi1));
                        }
                    }
                }
                __syncthreads();
            }
        }
    } else if (v0) {
        const uint32_t mask = (1u << bits) - 1u;
        for (uint32_t c = lane; c < K; c += 32u) {
            const uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u, g = c >> gsh;
            uint32_t q0 = load_u32_l1_noalloc(wr0, wi) >> sh, q1 = load_u32_l1_noalloc(wr1, wi) >> sh;
            if (sh + bits > 32u) {
                q0 |= load_u32_l1_noalloc(wr0, wi + 1u) << (32u - sh);
                q1 |= load_u32_l1_noalloc(wr1, wi + 1u) << (32u - sh);
            }
            const float wv0 = fmaf(static_cast<float>(q0 & mask), __bfloat162float(__ldg(&sc0p[g])), __bfloat162float(__ldg(&bi0p[g])));
            const float wv1 = fmaf(static_cast<float>(q1 & mask), __bfloat162float(__ldg(&sc1p[g])), __bfloat162float(__ldg(&bi1p[g])));
            for (uint32_t u = 0u; u < m_cnt; ++u) {
                const float xv = x[static_cast<size_t>(m0 + u) * K + c];
                acc_pair(u, wv0 * xv, wv1 * xv);
            }
        }
    }
    if (v0) bm8_store_rows(y, m0, M, N, r0, lane, a0, a1, a2, a3, a4, a5, a6, a7);
    if (v1) bm8_store_rows(y, m0, M, N, r0 + 1u, lane, b0, b1, b2, b3, b4, b5, b6, b7);
}

/* Zero-Bank-Conflict Shared-X (s_x[8][32][17], 17 KiB SMEM) 16-col x 8-row 0-ULP JANGH2 Verify Kernel! */
static __global__ __launch_bounds__(256, 2) void k_eng_qmm_jangh2_bm8(
    const uint32_t* __restrict__ w, const __half* __restrict__ scales,
    const float* __restrict__ x_had, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t wpr)
{
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t r0 = blockIdx.x * 16u + warp * 2u, m0 = blockIdx.y * 8u;
    if (m0 >= M) return;
    __shared__ float s_x[8][32][17];
    const uint32_t m_cnt = min(8u, M - m0), nw = K >> 4u;
    const bool v0 = (r0 < N), v1 = (r0 + 1u < N);
    const uint32_t sr0 = v0 ? r0 : (N - 1u), sr1 = v1 ? (r0 + 1u) : sr0;
    const uint32_t* wr0 = w + static_cast<size_t>(sr0) * wpr;
    const uint32_t* wr1 = w + static_cast<size_t>(sr1) * wpr;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    for (uint32_t kb = 0u; kb < K; kb += 512u) {
        const uint32_t c_load = tid << 1u;
        for (uint32_t u = 0u; u < m_cnt; ++u) {
            const float* xr = x_had + static_cast<size_t>(m0 + u) * K + kb;
            if (kb + c_load + 1u < K) {
                const float2 v2 = *reinterpret_cast<const float2*>(xr + c_load);
                s_x[u][c_load >> 4u][c_load & 15u] = v2.x;
                s_x[u][c_load >> 4u][(c_load & 15u) + 1u] = v2.y;
            } else {
                s_x[u][c_load >> 4u][c_load & 15u] = (kb + c_load < K) ? xr[c_load] : 0.0f;
                s_x[u][c_load >> 4u][(c_load & 15u) + 1u] = 0.0f;
            }
        }
        __syncthreads();
        const uint32_t wi = (kb >> 4u) + lane;
        if (v0 && wi < nw) {
            const uint32_t w_0 = load_u32_l1_noalloc(wr0, wi), w_1 = load_u32_l1_noalloc(wr1, wi);
            #pragma unroll 1
            for (uint32_t u = 0u; u < m_cnt; ++u) {
                float4 xv[4]; (void)load_smem_x16_sum(s_x[u][lane], xv);
                const float d0 = dot_jangh2_u32(w_0, xv), d1 = dot_jangh2_u32(w_1, xv);
                if (u == 0u) { a0 += d0; b0 += d1; } else if (u == 1u) { a1 += d0; b1 += d1; }
                else if (u == 2u) { a2 += d0; b2 += d1; } else if (u == 3u) { a3 += d0; b3 += d1; }
                else if (u == 4u) { a4 += d0; b4 += d1; } else if (u == 5u) { a5 += d0; b5 += d1; }
                else if (u == 6u) { a6 += d0; b6 += d1; } else { a7 += d0; b7 += d1; }
            }
        }
        __syncthreads();
    }
    if (v0) bm8_store_rows(y, m0, M, N, r0, lane, a0, a1, a2, a3, a4, a5, a6, a7, __half2float(__ldg(&scales[sr0])));
    if (v1) bm8_store_rows(y, m0, M, N, r0 + 1u, lane, b0, b1, b2, b3, b4, b5, b6, b7, __half2float(__ldg(&scales[sr1])));
}

static __global__ __launch_bounds__(128, 2) void k_eng_qmm_jangh_any_bm8(
    const uint32_t* __restrict__ w, const __half* __restrict__ scales,
    const float* __restrict__ x_in, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t bits, uint32_t wpr)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    const uint32_t m_max = M - 1u, mask = (1u << bits) - 1u;
    const uint32_t* wr = w + static_cast<size_t>(row) * wpr;
    const float center = 0.5f * static_cast<float>(mask);
    float alpha = 0.0f, beta = 0.0f;
    be_jangh_cubic_params(bits, &alpha, &beta);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint32_t c = lane; c < K; c += 32u) {
        const uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
        uint32_t q = load_u32_l1_noalloc(wr, wi) >> sh;
        if (sh + bits > 32u) q |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
        const float u = static_cast<float>(q & mask) - center;
        const float cv = u * fmaf(beta, u * u, alpha);
        a0 = fmaf(cv, bm8_xrow(x_in, m0, 0u, m_max, K)[c], a0); a1 = fmaf(cv, bm8_xrow(x_in, m0, 1u, m_max, K)[c], a1);
        a2 = fmaf(cv, bm8_xrow(x_in, m0, 2u, m_max, K)[c], a2); a3 = fmaf(cv, bm8_xrow(x_in, m0, 3u, m_max, K)[c], a3);
        a4 = fmaf(cv, bm8_xrow(x_in, m0, 4u, m_max, K)[c], a4); a5 = fmaf(cv, bm8_xrow(x_in, m0, 5u, m_max, K)[c], a5);
        a6 = fmaf(cv, bm8_xrow(x_in, m0, 6u, m_max, K)[c], a6); a7 = fmaf(cv, bm8_xrow(x_in, m0, 7u, m_max, K)[c], a7);
    }
    bm8_store_rows(y, m0, M, N, row, lane, a0, a1, a2, a3, a4, a5, a6, a7, __half2float(__ldg(&scales[row])));
}

static __global__ __launch_bounds__(128, 2) void k_eng_qmm_jangt_bm8(
    const uint32_t* __restrict__ jt_packed, const float* __restrict__ jt_scale,
    const int32_t* __restrict__ jt_ocol, const __half* __restrict__ jt_wout,
    const float* __restrict__ x_orig, const float* __restrict__ x_rot,
    float* __restrict__ y, uint32_t M, uint32_t N, uint32_t K, uint32_t W, uint32_t O, BeJangtParams jp)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    const uint32_t m_max = M - 1u, half_k = K >> 1u;
    const uint32_t* wr = jt_packed + static_cast<size_t>(row) * W;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint32_t t = lane; t < half_k; t += 32u) {
        const uint32_t off = t * jp.b2 - ((jp.b2 & 1u) * (t & 1u));
        const uint32_t wi = off >> 5u, sh = off & 31u;
        uint32_t st = load_u32_l1_noalloc(wr, wi) >> sh;
        if (sh > 20u) st |= load_u32_l1_noalloc(wr, wi + 1u) << (32u - sh);
        const uint32_t p = (((st & 0xFFFu) * jp.mul) & 0x8FFF8FFFu) | 0x30003000u;
        __half h0, h1;
        uint16_t b0 = static_cast<uint16_t>(p & 0xFFFFu), b1 = static_cast<uint16_t>(p >> 16u);
        memcpy(&h0, &b0, 2); memcpy(&h1, &b1, 2);
        const float w0 = (__half2float(h0) - jp.mu0) * jp.inv_sd0;
        const float w1 = (__half2float(h1) - jp.mu1) * jp.inv_sd1;
        const uint32_t c = 2u * t;
        auto mac2 = [&](uint32_t u, float& acc) {
            const float* xr = bm8_xrow(x_rot, m0, u, m_max, K);
            acc = fmaf(w0, xr[c], fmaf(w1, xr[c + 1u], acc));
        };
        mac2(0u, a0); mac2(1u, a1); mac2(2u, a2); mac2(3u, a3);
        mac2(4u, a4); mac2(5u, a5); mac2(6u, a6); mac2(7u, a7);
    }
    const float sc = __ldg(&jt_scale[row]);
    a0 = warp_reduce_sum(a0) * sc; a1 = warp_reduce_sum(a1) * sc;
    a2 = warp_reduce_sum(a2) * sc; a3 = warp_reduce_sum(a3) * sc;
    a4 = warp_reduce_sum(a4) * sc; a5 = warp_reduce_sum(a5) * sc;
    a6 = warp_reduce_sum(a6) * sc; a7 = warp_reduce_sum(a7) * sc;
    if (jt_ocol && jt_wout && O > 0u) {
        const __half* wor = jt_wout + static_cast<size_t>(row) * O;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        for (uint32_t o = lane; o < O; o += 32u) {
            const int32_t col = jt_ocol[o];
            if (col >= 0 && static_cast<uint32_t>(col) < K) {
                const float wv = __half2float(__ldg(&wor[o]));
                o0 = fmaf(bm8_xrow(x_orig, m0, 0u, m_max, K)[col], wv, o0); o1 = fmaf(bm8_xrow(x_orig, m0, 1u, m_max, K)[col], wv, o1);
                o2 = fmaf(bm8_xrow(x_orig, m0, 2u, m_max, K)[col], wv, o2); o3 = fmaf(bm8_xrow(x_orig, m0, 3u, m_max, K)[col], wv, o3);
                o4 = fmaf(bm8_xrow(x_orig, m0, 4u, m_max, K)[col], wv, o4); o5 = fmaf(bm8_xrow(x_orig, m0, 5u, m_max, K)[col], wv, o5);
                o6 = fmaf(bm8_xrow(x_orig, m0, 6u, m_max, K)[col], wv, o6); o7 = fmaf(bm8_xrow(x_orig, m0, 7u, m_max, K)[col], wv, o7);
            }
        }
        a0 += warp_reduce_sum(o0); a1 += warp_reduce_sum(o1); a2 += warp_reduce_sum(o2); a3 += warp_reduce_sum(o3);
        a4 += warp_reduce_sum(o4); a5 += warp_reduce_sum(o5); a6 += warp_reduce_sum(o6); a7 += warp_reduce_sum(o7);
    }
    if (lane == 0u) {
        if (m0 + 0u < M) y[static_cast<size_t>(m0 + 0u) * N + row] = a0;
        if (m0 + 1u < M) y[static_cast<size_t>(m0 + 1u) * N + row] = a1;
        if (m0 + 2u < M) y[static_cast<size_t>(m0 + 2u) * N + row] = a2;
        if (m0 + 3u < M) y[static_cast<size_t>(m0 + 3u) * N + row] = a3;
        if (m0 + 4u < M) y[static_cast<size_t>(m0 + 4u) * N + row] = a4;
        if (m0 + 5u < M) y[static_cast<size_t>(m0 + 5u) * N + row] = a5;
        if (m0 + 6u < M) y[static_cast<size_t>(m0 + 6u) * N + row] = a6;
        if (m0 + 7u < M) y[static_cast<size_t>(m0 + 7u) * N + row] = a7;
    }
}

static __global__ __launch_bounds__(128, 2) void k_eng_qmm_mxfp8_bm8(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ue8m0_scales,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    const uint32_t m_max = M - 1u, gpr = K >> 5u;
    const uint8_t* wr = w + static_cast<size_t>(row) * K;
    const uint8_t* sr = ue8m0_scales + static_cast<size_t>(row) * gpr;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint32_t g = 0; g < gpr; ++g) {
        const float sc = ue8m0_to_f32(sr[g]);
        __nv_fp8_e4m3 fp8;
        const uint32_t c = g * 32u + lane;
        const uint8_t b = wr[c];
        memcpy(&fp8, &b, 1);
        const float wv = static_cast<float>(fp8) * sc;
        a0 = fmaf(wv, bm8_xrow(x, m0, 0u, m_max, K)[c], a0); a1 = fmaf(wv, bm8_xrow(x, m0, 1u, m_max, K)[c], a1);
        a2 = fmaf(wv, bm8_xrow(x, m0, 2u, m_max, K)[c], a2); a3 = fmaf(wv, bm8_xrow(x, m0, 3u, m_max, K)[c], a3);
        a4 = fmaf(wv, bm8_xrow(x, m0, 4u, m_max, K)[c], a4); a5 = fmaf(wv, bm8_xrow(x, m0, 5u, m_max, K)[c], a5);
        a6 = fmaf(wv, bm8_xrow(x, m0, 6u, m_max, K)[c], a6); a7 = fmaf(wv, bm8_xrow(x, m0, 7u, m_max, K)[c], a7);
    }
    bm8_store_rows(y, m0, M, N, row, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

static __global__ __launch_bounds__(128, 4) void k_eng_qmm_block_fp8_bm8(
    const uint8_t* __restrict__ w, const float* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t blk_n, uint32_t blk_k)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    const uint32_t m_cnt = min(8u, M - m0);
    const uint32_t m_max = M - 1u, k_blks = (K + blk_k - 1u) / blk_k;
    const float* sr = scales + static_cast<size_t>(row / blk_n) * k_blks;
    const uint8_t* wr = w + static_cast<size_t>(row) * K;
    if ((K & 15u) == 0u && ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u)) {
        const uint32_t k16 = K >> 4u;
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        if (m_cnt == 2u) {
            const float4* x4_0 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m0) * K);
            const float4* x4_1 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + 1u) * K);
            float a0 = 0.0f, a1 = 0.0f;
            for (uint32_t i = lane; i < k16; i += 32u) {
                const uint4 v = load_u4_l1_noalloc(w4, i);
                const float sc = __ldg(&sr[(i << 4u) / blk_k]);
                float p0 = 0.0f, p1 = 0.0f;
                const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const float w0 = fp8_e4m3_to_f32( ws[q]        & 0xFFu);
                    const float w1 = fp8_e4m3_to_f32((ws[q] >>  8) & 0xFFu);
                    const float w2 = fp8_e4m3_to_f32((ws[q] >> 16) & 0xFFu);
                    const float w3 = fp8_e4m3_to_f32((ws[q] >> 24) & 0xFFu);
                    const float4 xa = __ldg(&x4_0[i * 4u + q]);
                    const float4 xb = __ldg(&x4_1[i * 4u + q]);
                    p0 = fmaf(w0, xa.x, p0); p0 = fmaf(w1, xa.y, p0);
                    p0 = fmaf(w2, xa.z, p0); p0 = fmaf(w3, xa.w, p0);
                    p1 = fmaf(w0, xb.x, p1); p1 = fmaf(w1, xb.y, p1);
                    p1 = fmaf(w2, xb.z, p1); p1 = fmaf(w3, xb.w, p1);
                }
                a0 = fmaf(p0, sc, a0);
                a1 = fmaf(p1, sc, a1);
            }
            a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
            if (lane == 0u) {
                y[static_cast<size_t>(m0) * N + row]      = a0;
                y[static_cast<size_t>(m0 + 1u) * N + row] = a1;
            }
            return;
        }
        float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < k16; i += 32u) {
            const uint4 v = load_u4_l1_noalloc(w4, i);
            const float sc = __ldg(&sr[(i << 4u) / blk_k]);
            float p[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const float w0 = fp8_e4m3_to_f32( ws[q]        & 0xFFu);
                const float w1 = fp8_e4m3_to_f32((ws[q] >>  8) & 0xFFu);
                const float w2 = fp8_e4m3_to_f32((ws[q] >> 16) & 0xFFu);
                const float w3 = fp8_e4m3_to_f32((ws[q] >> 24) & 0xFFu);
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) {
                    if (u < m_cnt) {
                        const float4* x4 = reinterpret_cast<const float4*>(bm8_xrow(x, m0, u, m_max, K));
                        const float4 xv = __ldg(&x4[i * 4u + q]);
                        float pu = p[u];
                        pu = fmaf(w0, xv.x, pu); pu = fmaf(w1, xv.y, pu);
                        pu = fmaf(w2, xv.z, pu); pu = fmaf(w3, xv.w, pu);
                        p[u] = pu;
                    }
                }
            }
            #pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u) {
                if (u < m_cnt) a[u] = fmaf(p[u], sc, a[u]);
            }
        }
        bm8_store_rows(y, m0, M, N, row, lane, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
        return;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint32_t c = lane; c < K; c += 32u) {
        const float wv = fp8_e4m3_to_f32(wr[c]) * __ldg(&sr[c / blk_k]);
        a0 = fmaf(wv, bm8_xrow(x, m0, 0u, m_max, K)[c], a0); a1 = fmaf(wv, bm8_xrow(x, m0, 1u, m_max, K)[c], a1);
        a2 = fmaf(wv, bm8_xrow(x, m0, 2u, m_max, K)[c], a2); a3 = fmaf(wv, bm8_xrow(x, m0, 3u, m_max, K)[c], a3);
        a4 = fmaf(wv, bm8_xrow(x, m0, 4u, m_max, K)[c], a4); a5 = fmaf(wv, bm8_xrow(x, m0, 5u, m_max, K)[c], a5);
        a6 = fmaf(wv, bm8_xrow(x, m0, 6u, m_max, K)[c], a6); a7 = fmaf(wv, bm8_xrow(x, m0, 7u, m_max, K)[c], a7);
    }
    bm8_store_rows(y, m0, M, N, row, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

static __global__ __launch_bounds__(256, 4) void k_eng_dequant_jangh_to_bf16(
    const uint32_t* __restrict__ w, const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ dst_bf16, uint32_t N, uint32_t K, uint32_t bits, uint32_t wpr)
{
    if (bits == 2u && (K & 7u) == 0u) {
        const uint32_t k8 = K >> 3u;
        const size_t idx8 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx8 >= static_cast<size_t>(N) * k8) return;
        const uint32_t r = static_cast<uint32_t>(idx8 / k8), c8 = static_cast<uint32_t>(idx8 - static_cast<size_t>(r) * k8);
        const uint32_t word = (__ldg(&(w + static_cast<size_t>(r) * wpr)[c8 >> 1u]) >> ((c8 & 1u) * 16u)) & 0xFFFFu;
        const float sc = __half2float(__ldg(&scales[r]));
        auto j2v = [&](uint32_t q) -> float {
            const float mag = (((q ^ (q >> 1u)) & 1u) != 0u) ? 0.45283125f : 1.51044375f;
            return ((q & 2u) != 0u) ? (mag * sc) : (-mag * sc);
        };
        __nv_bfloat162 o0 = __floats2bfloat162_rn(j2v(word & 3u), j2v((word >> 2) & 3u));
        __nv_bfloat162 o1 = __floats2bfloat162_rn(j2v((word >> 4) & 3u), j2v((word >> 6) & 3u));
        __nv_bfloat162 o2 = __floats2bfloat162_rn(j2v((word >> 8) & 3u), j2v((word >> 10) & 3u));
        __nv_bfloat162 o3 = __floats2bfloat162_rn(j2v((word >> 12) & 3u), j2v((word >> 14) & 3u));
        uint32_t u0, u1, u2, u3;
        memcpy(&u0, &o0, 4); memcpy(&u1, &o1, 4); memcpy(&u2, &o2, 4); memcpy(&u3, &o3, 4);
        reinterpret_cast<uint4*>(dst_bf16)[idx8] = make_uint4(u0, u1, u2, u3);
        return;
    }
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    const uint32_t row = static_cast<uint32_t>(idx / K), c = static_cast<uint32_t>(idx - static_cast<size_t>(row) * K);
    const uint32_t* wr = w + static_cast<size_t>(row) * wpr;
    const uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u, mask = (1u << bits) - 1u;
    uint32_t q = wr[wi] >> sh;
    if (sh + bits > 32u) q |= wr[wi + 1u] << (32u - sh);
    float alpha = 0.0f, beta = 0.0f;
    be_jangh_cubic_params(bits, &alpha, &beta);
    const float u = static_cast<float>(q & mask) - 0.5f * static_cast<float>(mask);
    dst_bf16[idx] = __float2bfloat16((u * fmaf(beta, u * u, alpha)) * __half2float(__ldg(&scales[row])));
}

static __global__ __launch_bounds__(256, 4) void k_eng_dequant_mxfp8_to_bf16(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ue8m0_scales,
    __nv_bfloat16* __restrict__ dst_bf16, uint32_t N, uint32_t K)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    const uint32_t row = static_cast<uint32_t>(idx / K), c = static_cast<uint32_t>(idx - static_cast<size_t>(row) * K);
    const uint32_t gpr = K >> 5u;
    const float sc = ue8m0_to_f32(ue8m0_scales[static_cast<size_t>(row) * gpr + (c >> 5u)]);
    __nv_fp8_e4m3 fp8;
    const uint8_t b = w[idx];
    memcpy(&fp8, &b, 1);
    dst_bf16[idx] = __float2bfloat16(static_cast<float>(fp8) * sc);
}

static __device__ __forceinline__ float dot_fp4_pre8(
    float w0, float w1, float w2, float w3, float w4, float w5, float w6, float w7,
    const float4& a0, const float4& a1, float sc)
{
    float p = 0.0f;
    p = fmaf(w0, a0.x, p); p = fmaf(w1, a0.y, p);
    p = fmaf(w2, a0.z, p); p = fmaf(w3, a0.w, p);
    p = fmaf(w4, a1.x, p); p = fmaf(w5, a1.y, p);
    p = fmaf(w6, a1.z, p); p = fmaf(w7, a1.w, p);
    return p * sc;
}

/* 0-ULP Law-7 NVFP4 / MXFP4 Small-M (M=2..16) Verify Kernel:
 *   - Decodes each packed uint32 (8 E2M1 weights) ONCE across all active m_cnt rows (up to 8x fewer decodes!)
 *   - Dedicated register-light m_cnt == 2 fast path for Qwen4 MTP W=2 verify + 2x occupancy (__launch_bounds__(128, 4))!
 *   - Exact same FMA + scale order as k_eng_gemv_fp4_micro -> 100% 0-ULP bit-identical! */
static __global__ __launch_bounds__(128, 4) void k_eng_qmm_fp4_micro_bm8(
    const uint32_t* __restrict__ w, const uint8_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t is_nvfp4, float global_mult)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp, m0 = blockIdx.y * 8u;
    if (row >= N || m0 >= M) return;
    const uint32_t m_cnt = min(8u, M - m0);
    const uint32_t m_max = M - 1u, wpr = K >> 3u, gsh = is_nvfp4 ? 4u : 5u, gpr = K >> gsh;
    const uint32_t* wr = w + static_cast<size_t>(row) * wpr;
    const uint8_t* sr = scales + static_cast<size_t>(row) * gpr;
    if ((K & 31u) == 0u && ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u)) {
        const uint4* w4p = reinterpret_cast<const uint4*>(wr);
        const uint32_t n4 = K >> 5u;
        if (m_cnt == 2u) {
            const float4* x4_0 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m0) * K);
            const float4* x4_1 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + 1u) * K);
            float a0 = 0.0f, a1 = 0.0f;
            for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
                const uint4 v = load_u4_l1_noalloc(w4p, i4);
                float s0, s1;
                if (is_nvfp4) {
                    s0 = fp8_e4m3_to_f32(__ldg(&sr[i4 * 2u + 0u])) * global_mult;
                    s1 = fp8_e4m3_to_f32(__ldg(&sr[i4 * 2u + 1u])) * global_mult;
                } else {
                    s0 = s1 = ue8m0_to_f32(__ldg(&sr[i4]));
                }
                #pragma unroll 1
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t wd = (q == 0u) ? v.x : ((q == 1u) ? v.y : ((q == 2u) ? v.z : v.w));
                    const float sc = (q < 2u) ? s0 : s1;
                    const float w0 = fp4_e2m1_to_f32( wd        & 15u);
                    const float w1 = fp4_e2m1_to_f32((wd >>  4) & 15u);
                    const float w2 = fp4_e2m1_to_f32((wd >>  8) & 15u);
                    const float w3 = fp4_e2m1_to_f32((wd >> 12) & 15u);
                    const float w4 = fp4_e2m1_to_f32((wd >> 16) & 15u);
                    const float w5 = fp4_e2m1_to_f32((wd >> 20) & 15u);
                    const float w6 = fp4_e2m1_to_f32((wd >> 24) & 15u);
                    const float w7 = fp4_e2m1_to_f32((wd >> 28) & 15u);
                    const uint32_t xoff = i4 * 8u + q * 2u;
                    a0 += dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(&x4_0[xoff]), __ldg(&x4_0[xoff + 1u]), sc);
                    a1 += dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(&x4_1[xoff]), __ldg(&x4_1[xoff + 1u]), sc);
                }
            }
            a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
            if (lane == 0u) {
                y[static_cast<size_t>(m0) * N + row]      = a0;
                y[static_cast<size_t>(m0 + 1u) * N + row] = a1;
            }
            return;
        }
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
            const uint4 v = load_u4_l1_noalloc(w4p, i4);
            float s0, s1;
            if (is_nvfp4) {
                s0 = fp8_e4m3_to_f32(__ldg(&sr[i4 * 2u + 0u])) * global_mult;
                s1 = fp8_e4m3_to_f32(__ldg(&sr[i4 * 2u + 1u])) * global_mult;
            } else {
                s0 = s1 = ue8m0_to_f32(__ldg(&sr[i4]));
            }
            #pragma unroll 1
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t wd = (q == 0u) ? v.x : ((q == 1u) ? v.y : ((q == 2u) ? v.z : v.w));
                const float sc = (q < 2u) ? s0 : s1;
                const float w0 = fp4_e2m1_to_f32( wd        & 15u);
                const float w1 = fp4_e2m1_to_f32((wd >>  4) & 15u);
                const float w2 = fp4_e2m1_to_f32((wd >>  8) & 15u);
                const float w3 = fp4_e2m1_to_f32((wd >> 12) & 15u);
                const float w4 = fp4_e2m1_to_f32((wd >> 16) & 15u);
                const float w5 = fp4_e2m1_to_f32((wd >> 20) & 15u);
                const float w6 = fp4_e2m1_to_f32((wd >> 24) & 15u);
                const float w7 = fp4_e2m1_to_f32((wd >> 28) & 15u);
                const uint32_t xoff = i4 * 8u + q * 2u;
                auto acc_row = [&](uint32_t u, float& acc) {
                    if (u < m_cnt) {
                        const float4* xu = reinterpret_cast<const float4*>(bm8_xrow(x, m0, u, m_max, K)) + xoff;
                        acc += dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(xu), __ldg(xu + 1u), sc);
                    }
                };
                acc_row(0u, a0); acc_row(1u, a1); acc_row(2u, a2); acc_row(3u, a3);
                if (m_cnt > 4u) {
                    acc_row(4u, a4); acc_row(5u, a5); acc_row(6u, a6); acc_row(7u, a7);
                }
            }
        }
        bm8_store_rows(y, m0, M, N, row, lane, a0, a1, a2, a3, a4, a5, a6, a7);
        return;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint32_t wi = lane; wi < wpr; wi += 32u) {
        const uint32_t wd = load_u32_l1_noalloc(wr, wi);
        const uint32_t c0 = wi << 3u;
        const float sc = is_nvfp4 ? (fp8_e4m3_to_f32(__ldg(&sr[c0 >> 4u])) * global_mult) : ue8m0_to_f32(__ldg(&sr[c0 >> 5u]));
        const float w0 = fp4_e2m1_to_f32( wd        & 15u);
        const float w1 = fp4_e2m1_to_f32((wd >>  4) & 15u);
        const float w2 = fp4_e2m1_to_f32((wd >>  8) & 15u);
        const float w3 = fp4_e2m1_to_f32((wd >> 12) & 15u);
        const float w4 = fp4_e2m1_to_f32((wd >> 16) & 15u);
        const float w5 = fp4_e2m1_to_f32((wd >> 20) & 15u);
        const float w6 = fp4_e2m1_to_f32((wd >> 24) & 15u);
        const float w7 = fp4_e2m1_to_f32((wd >> 28) & 15u);
        auto acc_row = [&](uint32_t u, float& acc) {
            if (u < m_cnt) {
                const float4* xu = reinterpret_cast<const float4*>(bm8_xrow(x, m0, u, m_max, K) + c0);
                acc += dot_fp4_pre8(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(xu), __ldg(xu + 1u), sc);
            }
        };
        acc_row(0u, a0); acc_row(1u, a1); acc_row(2u, a2); acc_row(3u, a3);
        if (m_cnt > 4u) {
            acc_row(4u, a4); acc_row(5u, a5); acc_row(6u, a6); acc_row(7u, a7);
        }
    }
    bm8_store_rows(y, m0, M, N, row, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

/* Sharded Block-16 Cyclic Vocab Argmax -> packed uint64_t (lo32=float_bits, hi32=global_id) for GPU-direct RoCE AllGather */
static __global__ __launch_bounds__(256, 4) void k_eng_argmax_sharded_b16_u64(
    const float* __restrict__ logits, uint32_t M, uint32_t V_loc,
    uint32_t tp_rank, uint32_t tp_ws, uint64_t* __restrict__ out_pairs)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + static_cast<size_t>(m) * V_loc;
    float best_v = -1e30f;
    uint32_t best_gid = 0x7FFFFFFFu;
    for (uint32_t i = threadIdx.x; i < V_loc; i += 256u) {
        const float v = row[i];
        const uint32_t gid = ((i >> 4u) * tp_ws + tp_rank) * 16u + (i & 15u);
        if (v > best_v || (v == best_v && gid < best_gid)) {
            best_v   = v;
            best_gid = gid;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float    ov = __shfl_xor_sync(0xFFFFFFFFu, best_v,   off);
        const uint32_t og = __shfl_xor_sync(0xFFFFFFFFu, best_gid, off);
        if (ov > best_v || (ov == best_v && og < best_gid)) { best_v = ov; best_gid = og; }
    }
    __shared__ float    s_v[8];
    __shared__ uint32_t s_g[8];
    const uint32_t wid = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    if (lane == 0u) { s_v[wid] = best_v; s_g[wid] = best_gid; }
    __syncthreads();
    if (wid == 0u) {
        float    v = (lane < 8u) ? s_v[lane] : -1e30f;
        uint32_t g = (lane < 8u) ? s_g[lane] : 0x7FFFFFFFu;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float    ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            const uint32_t og = __shfl_xor_sync(0xFFFFFFFFu, g, off);
            if (ov > v || (ov == v && og < g)) { v = ov; g = og; }
        }
        if (lane == 0u) {
            const uint32_t fb = __float_as_uint(v);
            out_pairs[m] = static_cast<uint64_t>(fb) | (static_cast<uint64_t>(g) << 32u);
        }
    }
}

/* Batched Top-K MoE Router (1 block per token, bit-exact with k_spark_moe_route for E <= 512) */
static __global__ __launch_bounds__(256, 2) void k_eng_moe_route_batch(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t*     __restrict__ out_ids,
    float*       __restrict__ out_w,
    uint32_t M, uint32_t E, uint32_t top_k, uint32_t use_sigmoid, float route_scale, MoeGroups groups)
{
    const uint32_t m = blockIdx.x;
    if (m >= M || top_k == 0u || E == 0u || E > 512u) return;
    __shared__ float s_score[512];
    __shared__ float s_prob[512];
    __shared__ float s_red[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const float* row = logits + static_cast<size_t>(m) * E;
    int32_t* dst_ids = out_ids + static_cast<size_t>(m) * top_k;
    float*   dst_w   = out_w   + static_cast<size_t>(m) * top_k;
    const uint32_t k_lim = (top_k < E) ? top_k : E;

    if (use_sigmoid & 1u) {
        for (uint32_t e = tid; e < E; e += 256u) {
            const float v = row[e];
            const float p = 1.0f / (1.0f + expf(-v));
            s_prob[e]  = p;
            s_score[e] = p + (bias ? bias[e] : 0.0f);
        }
        __syncthreads();
    } else {
        float mx = -INFINITY;
        for (uint32_t e = tid; e < E; e += 256u) mx = fmaxf(mx, row[e]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        if (lane == 0u) s_red[warp] = mx;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 8u) ? s_red[lane] : -INFINITY;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, off));
            if (lane == 0u) s_red[0] = t;
        }
        __syncthreads();
        const float gmax = s_red[0];
        __syncthreads(); // s_red is written again below.
        float sm = 0.0f;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float ex = expf(row[e] - gmax);
            s_prob[e] = ex;
            sm += ex;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
        if (lane == 0u) s_red[warp] = sm;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 8u) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
            if (lane == 0u) s_red[0] = (t > 0.0f) ? (1.0f / t) : 0.0f;
        }
        __syncthreads();
        const float inv_s = s_red[0];
        for (uint32_t e = tid; e < E; e += 256u) {
            const float p = s_prob[e] * inv_s;
            s_prob[e]  = p;
            s_score[e] = p;
        }
        __syncthreads();
    }
    if (groups.count != 0u) {
        if (warp == 0u) moe_keep_best_groups(s_score, E, groups);
        __syncthreads();
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < k_lim; ++k) {
            int32_t best = -1;
            float best_v = -INFINITY;
            for (uint32_t e = 0u; e < E; ++e) {
                const float v = s_score[e];
                if (v > best_v) { best_v = v; best = static_cast<int32_t>(e); }
            }
            if (best >= 0) {
                dst_ids[k] = best;
                const float w = s_prob[best];
                dst_w[k] = w;
                wsum += w;
                s_score[best] = -INFINITY;
            } else {
                dst_ids[k] = 0;
                dst_w[k] = 0.0f;
            }
        }
        const float norm = (use_sigmoid & 2u) ? route_scale : ((wsum > 0.0f) ? (route_scale / wsum) : 0.0f);
        for (uint32_t k = 0u; k < k_lim; ++k) dst_w[k] *= norm;
        for (uint32_t k = k_lim; k < top_k; ++k) { dst_ids[k] = 0; dst_w[k] = 0.0f; }
    }
}

/* Expert-Grouped Gather: dst[r, c] = src[idx[r], c] */
static __global__ __launch_bounds__(256, 4) void k_eng_gather_rows_f32(
    const float*   __restrict__ src,
    const int32_t* __restrict__ idx,
    float*         __restrict__ dst,
    uint32_t R, uint32_t H)
{
    BE_PDL_ENTRY();
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (r < R && c < H) {
        dst[static_cast<size_t>(r) * H + c] = src[static_cast<size_t>(idx[r]) * H + c];
    }
    BE_PDL_TAIL();
}

/* Expert-Grouped Scatter: dst[idx[r], c] = src[r, c] (distinct idx per expert!) */
static __global__ __launch_bounds__(256, 4) void k_eng_scatter_rows_f32(
    const float*   __restrict__ src,
    const int32_t* __restrict__ idx,
    float*         __restrict__ dst,
    uint32_t R, uint32_t H)
{
    BE_PDL_ENTRY();
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (r < R && c < H) {
        dst[static_cast<size_t>(idx[r]) * H + c] = src[static_cast<size_t>(r) * H + c];
    }
    BE_PDL_TAIL();
}

/* Expert-Grouped Weighted Scatter-Add: dst[idx[r], c] += wts[r] * src[r, c] (distinct idx per expert!) */
static __global__ __launch_bounds__(256, 4) void k_eng_scatter_add_weighted_f32(
    const float*   __restrict__ src,
    const int32_t* __restrict__ idx,
    const float*   __restrict__ wts,
    float*         __restrict__ dst,
    uint32_t R, uint32_t H)
{
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (r < R && c < H) {
        dst[static_cast<size_t>(idx[r]) * H + c] += wts[r] * src[static_cast<size_t>(r) * H + c];
    }
}

/* Add sigmoid-gated shared-expert output: dst[m, c] += sigmoid(gate_logits[m]) * src[m, c] */
static __global__ __launch_bounds__(256, 4) void k_eng_add_sigmoid_gated_rows_f32(
    float*       __restrict__ dst,
    const float* __restrict__ src,
    const float* __restrict__ gate_logits,
    uint32_t M, uint32_t H)
{
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (m < M && c < H) {
        const float g = 1.0f / (1.0f + expf(-gate_logits[m]));
        const size_t idx = static_cast<size_t>(m) * H + c;
        dst[idx] = fmaf(g, src[idx], dst[idx]);
    }
}

/* Zero-Host-Sync GPU-Indexed GGUF / Heterogeneous MoE Decode Kernels (CUDA-Graph-Capturable!)
 * Format codes (uint8_t per expert):
 *   1=Q4_0, 2=Q8_0, 3=Q4_K, 4=Q5_K, 5=Q6_K, 6=IQ4_NL, 7=Q2_K, 8=Q3_K, 9=F16, 10=F32, 11=BF16,
 *   >=128: GGUF_EXT (`gtype = fmt - 128`, all 18 IQ/TQ/Microscale/Binary codecs via `BeIqGrids`). */
static __device__ __forceinline__ float eng_moe_row_dot_f32(
    const void* __restrict__ w_base, uint8_t fmt, uint32_t row,
    const float* __restrict__ xr, uint32_t K, uint32_t lane,
    const BeIqGrids* __restrict__ grids = nullptr)
{
    float acc = 0.0f;
    if (fmt == 3u) { /* Q4_K */
        const uint32_t bpr = K >> 8u;
        const EngGgufQ4K* br = reinterpret_cast<const EngGgufQ4K*>(w_base) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            __half dh, dmh;
            memcpy(&dh, &br[b].d, 2);
            memcpy(&dmh, &br[b].dmin, 2);
            const float d = __half2float(dh), dmin = __half2float(dmh);
            const uint8_t* sc = br[b].scales;
            #pragma unroll
            for (uint32_t grp = 0u; grp < 4u; ++grp) {
                const uint32_t is0 = grp * 2u, is1 = is0 + 1u;
                uint8_t s0, m0, s1, m1;
                if (is0 < 4u) { s0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u; }
                else { s0 = (sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6u) << 4u); m0 = (sc[is0 + 4u] >> 4u) | ((sc[is0] >> 6u) << 4u); }
                if (is1 < 4u) { s1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u; }
                else { s1 = (sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6u) << 4u); m1 = (sc[is1 + 4u] >> 4u) | ((sc[is1] >> 6u) << 4u); }
                const uint8_t qb = br[b].qs[grp * 32u + lane];
                const uint32_t xbase = b * 256u + grp * 64u + lane;
                acc = fmaf(d * static_cast<float>(s0) * static_cast<float>(qb & 15u) - dmin * static_cast<float>(m0), xr[xbase], acc);
                acc = fmaf(d * static_cast<float>(s1) * static_cast<float>(qb >> 4u) - dmin * static_cast<float>(m1), xr[xbase + 32u], acc);
            }
        }
    } else if (fmt == 5u) { /* Q6_K */
        const uint32_t bpr = K >> 8u;
        const EngGgufQ6K* br = reinterpret_cast<const EngGgufQ6K*>(w_base) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            __half dh;
            memcpy(&dh, &br[b].d, 2);
            const float d = __half2float(dh);
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint8_t* ql = br[b].ql + h * 64u;
                const uint8_t* qh = br[b].qh + h * 32u;
                const int8_t*  sc = br[b].scales + h * 8u;
                const uint32_t is = lane >> 4u;
                const uint8_t  hb = qh[lane];
                const uint32_t base = b * 256u + h * 128u + lane;
                acc = fmaf(d * sc[is + 0] * (static_cast<int>((ql[lane]       & 15u) | (((hb >> 0) & 3u) << 4u)) - 32), xr[base],       acc);
                acc = fmaf(d * sc[is + 2] * (static_cast<int>((ql[lane + 32u] & 15u) | (((hb >> 2) & 3u) << 4u)) - 32), xr[base + 32u], acc);
                acc = fmaf(d * sc[is + 4] * (static_cast<int>((ql[lane]       >> 4u) | (((hb >> 4) & 3u) << 4u)) - 32), xr[base + 64u], acc);
                acc = fmaf(d * sc[is + 6] * (static_cast<int>((ql[lane + 32u] >> 4u) | (((hb >> 6) & 3u) << 4u)) - 32), xr[base + 96u], acc);
            }
        }
    } else if (fmt == 4u) { /* Q5_K */
        const uint32_t bpr = K >> 8u;
        const EngGgufQ5K* br = reinterpret_cast<const EngGgufQ5K*>(w_base) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            __half dh, dmh;
            memcpy(&dh, &br[b].d, 2);
            memcpy(&dmh, &br[b].dmin, 2);
            const float d = __half2float(dh), dmin = __half2float(dmh);
            const uint8_t* sc = br[b].scales;
            const uint8_t  qhb = br[b].qh[lane];
            #pragma unroll
            for (uint32_t grp = 0u; grp < 4u; ++grp) {
                const uint32_t is0 = grp * 2u, is1 = is0 + 1u;
                uint8_t s0, m0, s1, m1;
                if (is0 < 4u) { s0 = sc[is0] & 63u; m0 = sc[is0 + 4u] & 63u; }
                else { s0 = (sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6u) << 4u); m0 = (sc[is0 + 4u] >> 4u) | ((sc[is0] >> 6u) << 4u); }
                if (is1 < 4u) { s1 = sc[is1] & 63u; m1 = sc[is1 + 4u] & 63u; }
                else { s1 = (sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6u) << 4u); m1 = (sc[is1 + 4u] >> 4u) | ((sc[is1] >> 6u) << 4u); }
                const uint8_t qb = br[b].qs[grp * 32u + lane];
                const uint32_t q0 = (qb & 15u) + (((qhb >> (grp * 2u)) & 1u) ? 16u : 0u);
                const uint32_t q1 = (qb >> 4u) + (((qhb >> (grp * 2u + 1u)) & 1u) ? 16u : 0u);
                const uint32_t xbase = b * 256u + grp * 64u + lane;
                acc = fmaf(d * static_cast<float>(s0) * static_cast<float>(q0) - dmin * static_cast<float>(m0), xr[xbase], acc);
                acc = fmaf(d * static_cast<float>(s1) * static_cast<float>(q1) - dmin * static_cast<float>(m1), xr[xbase + 32u], acc);
            }
        }
    } else if (fmt == 1u) { /* Q4_0 */
        const uint32_t bpr = K >> 5u;
        const EngGgufQ40* br = reinterpret_cast<const EngGgufQ40*>(w_base) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            __half dh; memcpy(&dh, &br[b].d, 2);
            const uint8_t by = br[b].qs[lane & 15u];
            const int q = (lane < 16u) ? (static_cast<int>(by & 15u) - 8) : (static_cast<int>(by >> 4u) - 8);
            acc = fmaf(static_cast<float>(q) * __half2float(dh), xr[b * 32u + lane], acc);
        }
    } else if (fmt == 2u) { /* Q8_0 */
        const uint32_t bpr = K >> 5u;
        const EngGgufQ80* br = reinterpret_cast<const EngGgufQ80*>(w_base) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            __half dh; memcpy(&dh, &br[b].d, 2);
            acc = fmaf(static_cast<float>(br[b].qs[lane]) * __half2float(dh), xr[b * 32u + lane], acc);
        }
    } else if (fmt == 6u) { /* IQ4_NL */
        const uint32_t bpr = K >> 5u;
        const EngGgufIQ4NL* br = reinterpret_cast<const EngGgufIQ4NL*>(w_base) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            __half dh; memcpy(&dh, &br[b].d, 2);
            const uint8_t by = br[b].qs[lane & 15u];
            const uint32_t idx = (lane < 16u) ? (by & 15u) : (by >> 4u);
            acc = fmaf(static_cast<float>(kEngIq4NlLut[idx]) * __half2float(dh), xr[b * 32u + lane], acc);
        }
    } else if (fmt == 7u) { /* Q2_K */
        const uint32_t bpr = K >> 8u;
        const EngGgufQ2K* br = reinterpret_cast<const EngGgufQ2K*>(w_base) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            __half dh, dmh; memcpy(&dh, &br[b].d, 2); memcpy(&dmh, &br[b].dmin, 2);
            const float d = __half2float(dh), dmin = __half2float(dmh);
            #pragma unroll
            for (uint32_t g = 0u; g < 2u; ++g) {
                const uint8_t qb = br[b].qs[g * 32u + lane];
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint8_t scb = br[b].scales[g * 8u + s * 2u + (lane >> 4u)];
                    const float dl = d * static_cast<float>(scb & 15u);
                    const float ml = dmin * static_cast<float>(scb >> 4u);
                    acc = fmaf(fmaf(static_cast<float>((qb >> (2u * s)) & 3u), dl, -ml), xr[b * 256u + g * 128u + s * 32u + lane], acc);
                }
            }
        }
    } else if (fmt == 8u) { /* Q3_K */
        const uint32_t bpr = K >> 8u;
        const EngGgufQ3K* br = reinterpret_cast<const EngGgufQ3K*>(w_base) + static_cast<size_t>(row) * bpr;
        for (uint32_t b = 0u; b < bpr; ++b) {
            __half dh; memcpy(&dh, &br[b].d, 2);
            const float d = __half2float(dh);
            const uint8_t hm = br[b].hmask[lane];
            const uint8_t* sc12 = br[b].scales;
            #pragma unroll
            for (uint32_t g = 0u; g < 2u; ++g) {
                const uint8_t qb = br[b].qs[g * 32u + lane];
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t is = g * 8u + s * 2u + (lane >> 4u);
                    const uint32_t low4 = (is < 8u) ? (sc12[is] & 15u) : ((sc12[is - 8u] >> 4u) & 15u);
                    const uint32_t hi2  = (sc12[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
                    const int32_t sc = static_cast<int32_t>(low4 | (hi2 << 4u)) - 32;
                    const int32_t q  = static_cast<int32_t>(((qb >> (2u * s)) & 3u) | (((hm >> (4u * g + s)) & 1u) << 2u)) - 4;
                    acc = fmaf(d * static_cast<float>(sc * q), xr[b * 256u + g * 128u + s * 32u + lane], acc);
                }
            }
        }
    } else if (fmt == 9u) { /* F16 */
        const __half* wr = reinterpret_cast<const __half*>(w_base) + static_cast<size_t>(row) * K;
        for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(__half2float(__ldg(&wr[c])), xr[c], acc);
    } else if (fmt == 10u) { /* F32 */
        const float* wr = reinterpret_cast<const float*>(w_base) + static_cast<size_t>(row) * K;
        for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(__ldg(&wr[c]), xr[c], acc);
    } else if (fmt == 11u) { /* BF16 */
        const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(w_base) + static_cast<size_t>(row) * K;
        for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(__bfloat162float(__ldg(&wr[c])), xr[c], acc);
    } else if (fmt >= 128u && grids != nullptr) { /* GGUF_EXT (IQ1/2/3/4, TQ1/2, MXFP4, Q1_0, Q8_1, etc.) */
        const uint32_t gtype = static_cast<uint32_t>(fmt - 128u);
        uint32_t qk = 0u, bsz = 0u;
        switch (gtype) {
            case 9u:  qk = 32u;  bsz = 36u;  break; /* Q8_1 */
            case 15u: qk = 256u; bsz = 292u; break; /* Q8_K */
            case 16u: qk = 256u; bsz = 66u;  break; /* IQ2_XXS */
            case 17u: qk = 256u; bsz = 74u;  break; /* IQ2_XS */
            case 18u: qk = 256u; bsz = 98u;  break; /* IQ3_XXS */
            case 19u: qk = 256u; bsz = 50u;  break; /* IQ1_S */
            case 21u: qk = 256u; bsz = 110u; break; /* IQ3_S */
            case 22u: qk = 256u; bsz = 82u;  break; /* IQ2_S */
            case 23u: qk = 256u; bsz = 136u; break; /* IQ4_XS */
            case 29u: qk = 256u; bsz = 56u;  break; /* IQ1_M */
            case 34u: qk = 256u; bsz = 54u;  break; /* TQ1_0 */
            case 35u: qk = 256u; bsz = 66u;  break; /* TQ2_0 */
            case 39u: qk = 32u;  bsz = 17u;  break; /* MXFP4 */
            case 40u: qk = 64u;  bsz = 36u;  break; /* NVFP4 */
            case 41u: qk = 128u; bsz = 18u;  break; /* Q1_0 */
            case 42u: qk = 64u;  bsz = 18u;  break; /* Q2_0 */
            default: break;
        }
        if (qk > 0u) {
            const uint32_t bpr = K / qk;
            const uint8_t* row_p = reinterpret_cast<const uint8_t*>(w_base) + static_cast<size_t>(row) * bpr * bsz;
            for (uint32_t b = 0u; b < bpr; ++b) {
                const uint8_t* bp = row_p + static_cast<size_t>(b) * bsz;
                const uint32_t base_k = b * qk;
                for (uint32_t i = lane; i < qk; i += 32u) {
                    const float wv = be_dequant_gguf_ext_elem(gtype, bp, i, grids);
                    acc = fmaf(wv, xr[base_k + i], acc);
                }
            }
        }
    }
    return warp_reduce_sum(acc);
}

static __global__ __launch_bounds__(128, 4) void k_eng_moe_gguf_gate_up_act(
    void* const*   __restrict__ gate_ptrs,
    const uint8_t* __restrict__ gate_fmts,
    void* const*   __restrict__ up_ptrs,
    const uint8_t* __restrict__ up_fmts,
    const int32_t* __restrict__ exp_ids,
    const float*   __restrict__ x,
    float*         __restrict__ act_out,
    uint32_t top_k, uint32_t N, uint32_t K, uint32_t act_kind, float clamp_limit,
    uint32_t ep_start = 0u, uint32_t ep_count = 0u,
    const BeIqGrids* __restrict__ grids = nullptr)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t slot = blockIdx.y;
    const uint32_t m    = blockIdx.z;
    if (row >= N || slot >= top_k) return;
    const size_t mk   = static_cast<size_t>(m) * top_k + slot;
    const int32_t raw_eid = __ldg(&exp_ids[mk]);
    if (raw_eid < 0) { if (lane == 0u) act_out[mk * N + row] = 0.0f; return; }
    const uint32_t u_eid = static_cast<uint32_t>(raw_eid);
    if (ep_count > 0u && (u_eid < ep_start || u_eid >= ep_start + ep_count)) {
        if (lane == 0u) act_out[mk * N + row] = 0.0f;
        return;
    }
    const uint32_t eid = (ep_count > 0u) ? (u_eid - ep_start) : u_eid;
    const float* xm   = x + static_cast<size_t>(m) * K;
    float g_val = 0.0f, u_val = 0.0f;
    #pragma unroll 1
    for (uint32_t p = 0u; p < 2u; ++p) {
        const void* wp = (p == 0u) ? gate_ptrs[eid] : up_ptrs[eid];
        const uint8_t fm = (p == 0u) ? __ldg(&gate_fmts[eid]) : __ldg(&up_fmts[eid]);
        const float v = eng_moe_row_dot_f32(wp, fm, row, xm, K, lane, grids);
        if (p == 0u) g_val = v; else u_val = v;
    }
    if (lane == 0u) {
        act_out[mk * N + row] = apply_mlp_act_scalar(g_val, u_val, act_kind, clamp_limit);
    }
}

static __global__ __launch_bounds__(128, 4) void k_eng_moe_gguf_down_weighted(
    void* const*   __restrict__ down_ptrs,
    const uint8_t* __restrict__ down_fmts,
    const int32_t* __restrict__ exp_ids,
    const float*   __restrict__ exp_wts,
    const float*   __restrict__ act_in,
    float*         __restrict__ y_out,
    uint32_t top_k, uint32_t N, uint32_t K,
    uint32_t ep_start = 0u, uint32_t ep_count = 0u,
    const BeIqGrids* __restrict__ grids = nullptr)
{
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row >= N) return;
    const int32_t* ids_m = exp_ids + static_cast<size_t>(m) * top_k;
    const float*   w_m   = exp_wts + static_cast<size_t>(m) * top_k;
    const float*   act_m = act_in  + static_cast<size_t>(m) * top_k * K;
    float total = 0.0f;
    for (uint32_t slot = 0u; slot < top_k; ++slot) {
        const int32_t raw_eid = __ldg(&ids_m[slot]);
        if (raw_eid < 0) continue;
        const uint32_t u_eid = static_cast<uint32_t>(raw_eid);
        if (ep_count > 0u && (u_eid < ep_start || u_eid >= ep_start + ep_count)) continue;
        const uint32_t eid = (ep_count > 0u) ? (u_eid - ep_start) : u_eid;
        const float   wt  = __ldg(&w_m[slot]);
        const float*  xr  = act_m + static_cast<size_t>(slot) * K;
        const float   val = eng_moe_row_dot_f32(down_ptrs[eid], __ldg(&down_fmts[eid]), row, xr, K, lane, grids);
        total = fmaf(val, wt, total);
    }
    if (lane == 0u) y_out[static_cast<size_t>(m) * N + row] = total;
}

} // namespace bloodengine::spark::eng

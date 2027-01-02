// BloodEngine HIP backend: Qwen4 hybrid (MoE / Gated DeltaNet / mHC) decode operators for
// CDNA2 (gfx90a, wave64).
// Licensed under the MIT License.
//
// Design rules: wave64 cross-lane reductions via DPP-friendly shuffles, no dynamically indexed
// private arrays (every register array is indexed by unrolled compile-time constants), zero
// scratch. Only the router (tiny reduction slots) and the DeltaNet step (normalised q/k
// broadcast) use LDS.
#include <hip/hip_runtime.h>

#include <float.h>
#include <math.h>

#include "qwen4_ops.h"

namespace {

constexpr uint32_t kWave = 64u;
constexpr uint32_t kThreads = BE_HIP_Q4_THREADS;
constexpr uint32_t kWavesPerBlock = kThreads / kWave;
constexpr uint32_t kMaxEltBlocks = 4096u;

// ---------------------------------------------------------------------------------------------
// Shared device helpers
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float q4_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float q4_silu(float x) { return x * q4_sigmoid(x); }

__device__ __forceinline__ float q4_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float q4_bf16(uint32_t bits16) {
    return __uint_as_float(bits16 << 16);
}

// Result valid in lane 0.
__device__ __forceinline__ float q4_wave_sum(float v) {
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) v += __shfl_down(v, off, 64);
    return v;
}

// Result valid in every lane.
__device__ __forceinline__ float q4_wave_allsum(float v) {
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) v += __shfl_xor(v, off, 64);
    return v;
}

__device__ __forceinline__ float q4_wave_allmax(float v) {
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 64));
    return v;
}

__device__ __forceinline__ uint32_t q4_wave_id() {
    return __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
}

int32_t q4_launch_check() { return hipGetLastError() == hipSuccess ? 0 : -3; }

bool q4_aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }

uint32_t q4_elt_grid(size_t n) {
    const size_t b = (n + kThreads - 1u) / kThreads;
    return static_cast<uint32_t>(b < kMaxEltBlocks ? b : kMaxEltBlocks);
}

// ---------------------------------------------------------------------------------------------
// 1. F32 GEMV: one wave64 per row, 4 rows per workgroup, no LDS.
// ---------------------------------------------------------------------------------------------

template <bool VEC>
__global__ __launch_bounds__(kThreads) void q4_gemv_f32_kernel(const float* __restrict__ w,
                                                               const float* __restrict__ x,
                                                               float* __restrict__ y, uint32_t N,
                                                               uint32_t K) {
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t row = blockIdx.x * kWavesPerBlock + q4_wave_id();
    if (row >= N) return;
    const float* __restrict__ wr = w + static_cast<size_t>(row) * K;
    float acc;
    if (VEC) {
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(wr);
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        const uint32_t n4 = K >> 2;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 2
        for (uint32_t i = lane; i < n4; i += kWave) {
            const float4 wv = w4[i];
            const float4 xv = x4[i];
            a0 = fmaf(wv.x, xv.x, a0);
            a1 = fmaf(wv.y, xv.y, a1);
            a2 = fmaf(wv.z, xv.z, a2);
            a3 = fmaf(wv.w, xv.w, a3);
        }
        for (uint32_t i = (n4 << 2) + lane; i < K; i += kWave) a0 = fmaf(wr[i], x[i], a0);
        acc = (a0 + a1) + (a2 + a3);
    } else {
        float a0 = 0.0f, a1 = 0.0f;
        uint32_t i = lane;
        for (; i + kWave < K; i += 2u * kWave) {
            a0 = fmaf(wr[i], x[i], a0);
            a1 = fmaf(wr[i + kWave], x[i + kWave], a1);
        }
        if (i < K) a0 = fmaf(wr[i], x[i], a0);
        acc = a0 + a1;
    }
    acc = q4_wave_sum(acc);
    if (lane == 0u) y[row] = acc;
}

// ---------------------------------------------------------------------------------------------
// 2. BF16 GEMV: one wave64 per row, 8 BF16 (one uint4) per lane per step.
// ---------------------------------------------------------------------------------------------

template <bool VEC>
__global__ __launch_bounds__(kThreads) void q4_gemv_bf16_kernel(const uint16_t* __restrict__ w,
                                                                const float* __restrict__ x,
                                                                float* __restrict__ y, uint32_t N,
                                                                uint32_t K) {
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t row = blockIdx.x * kWavesPerBlock + q4_wave_id();
    if (row >= N) return;
    const uint16_t* __restrict__ wr = w + static_cast<size_t>(row) * K;
    float acc;
    if (VEC) {
        const uint4* __restrict__ w8 = reinterpret_cast<const uint4*>(wr);
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        const uint32_t n8 = K >> 3;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 2
        for (uint32_t i = lane; i < n8; i += kWave) {
            const uint4 u = w8[i];
            const float4 xa = x4[2u * i];
            const float4 xb = x4[2u * i + 1u];
            a0 = fmaf(q4_bf16(u.x & 0xFFFFu), xa.x, a0);
            a1 = fmaf(__uint_as_float(u.x & 0xFFFF0000u), xa.y, a1);
            a2 = fmaf(q4_bf16(u.y & 0xFFFFu), xa.z, a2);
            a3 = fmaf(__uint_as_float(u.y & 0xFFFF0000u), xa.w, a3);
            a0 = fmaf(q4_bf16(u.z & 0xFFFFu), xb.x, a0);
            a1 = fmaf(__uint_as_float(u.z & 0xFFFF0000u), xb.y, a1);
            a2 = fmaf(q4_bf16(u.w & 0xFFFFu), xb.z, a2);
            a3 = fmaf(__uint_as_float(u.w & 0xFFFF0000u), xb.w, a3);
        }
        for (uint32_t i = (n8 << 3) + lane; i < K; i += kWave)
            a0 = fmaf(q4_bf16(wr[i]), x[i], a0);
        acc = (a0 + a1) + (a2 + a3);
    } else {
        float a0 = 0.0f, a1 = 0.0f;
        uint32_t i = lane;
        for (; i + kWave < K; i += 2u * kWave) {
            a0 = fmaf(q4_bf16(wr[i]), x[i], a0);
            a1 = fmaf(q4_bf16(wr[i + kWave]), x[i + kWave], a1);
        }
        if (i < K) a0 = fmaf(q4_bf16(wr[i]), x[i], a0);
        acc = a0 + a1;
    }
    acc = q4_wave_sum(acc);
    if (lane == 0u) y[row] = acc;
}

// ---------------------------------------------------------------------------------------------
// 3. MoE softmax + exact top-k router: one 256-thread workgroup, 4 logits per thread.
// ---------------------------------------------------------------------------------------------

constexpr uint32_t kRouterPerThread = BE_HIP_MOE_MAX_EXPERTS / kThreads;
constexpr uint32_t kNoIdx = 0xFFFFFFFFu;

// (va, ia) beats (vb, ib): larger value, then lower index; kNoIdx never wins.
__device__ __forceinline__ bool q4_key_better(float va, uint32_t ia, float vb, uint32_t ib) {
    return ia != kNoIdx && (ib == kNoIdx || va > vb || (va == vb && ia < ib));
}

__global__ __launch_bounds__(kThreads) void q4_topk_router_kernel(const float* __restrict__ logits,
                                                                  uint32_t n, uint32_t top_k,
                                                                  uint32_t renorm,
                                                                  int32_t* __restrict__ ids,
                                                                  float* __restrict__ wts) {
    __shared__ float s_max[kWavesPerBlock];
    __shared__ float s_sum[kWavesPerBlock];
    __shared__ float s_bv[2][kWavesPerBlock];
    __shared__ uint32_t s_bi[2][kWavesPerBlock];
    __shared__ float s_sel[BE_HIP_MOE_MAX_TOPK];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = tid / kWave;

    float v[kRouterPerThread];
    float m = -INFINITY;
#pragma unroll
    for (uint32_t i = 0; i < kRouterPerThread; ++i) {
        const uint32_t idx = tid + i * kThreads;
        float l = idx < n ? logits[idx] : -INFINITY;
        if (l != l) l = -INFINITY;
        l = fminf(l, FLT_MAX);
        v[i] = l;
        m = fmaxf(m, l);
    }
    m = q4_wave_allmax(m);
    if (lane == 0u) s_max[wave] = m;
    __syncthreads();
    m = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    if (m == -INFINITY) m = 0.0f;  // every logit is -inf: all probabilities become 0

    float p[kRouterPerThread];
    float s = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kRouterPerThread; ++i) {
        const uint32_t idx = tid + i * kThreads;
        p[i] = idx < n ? expf(v[i] - m) : 0.0f;
        s += p[i];
    }
    s = q4_wave_allsum(s);
    if (lane == 0u) s_sum[wave] = s;
    __syncthreads();
    s = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kRouterPerThread; ++i) p[i] *= inv;

    uint32_t taken = 0u;
    for (uint32_t r = 0; r < top_k; ++r) {
        float bv = -INFINITY;
        uint32_t bi = kNoIdx;
#pragma unroll
        for (uint32_t i = 0; i < kRouterPerThread; ++i) {
            const uint32_t idx = tid + i * kThreads;
            if (idx < n && ((taken >> i) & 1u) == 0u && q4_key_better(v[i], idx, bv, bi)) {
                bv = v[i];
                bi = idx;
            }
        }
#pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(bi), off, 64));
            if (q4_key_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        const uint32_t buf = r & 1u;
        if (lane == 0u) {
            s_bv[buf][wave] = bv;
            s_bi[buf][wave] = bi;
        }
        __syncthreads();
        float wv = s_bv[buf][0];
        uint32_t wi = s_bi[buf][0];
#pragma unroll
        for (uint32_t k = 1; k < kWavesPerBlock; ++k) {
            if (q4_key_better(s_bv[buf][k], s_bi[buf][k], wv, wi)) {
                wv = s_bv[buf][k];
                wi = s_bi[buf][k];
            }
        }
        if (wi != kNoIdx && (wi % kThreads) == tid) {
            const uint32_t slot = wi / kThreads;
            float pw = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < kRouterPerThread; ++i) {
                if (slot == i) {
                    taken |= 1u << i;
                    pw = p[i];
                }
            }
            s_sel[r] = pw;
            ids[r] = static_cast<int32_t>(wi);
        }
    }
    __syncthreads();
    if (tid < top_k) {
        float out = s_sel[tid];
        if (renorm != 0u) {
            float sum = 0.0f;
            for (uint32_t r = 0; r < top_k; ++r) sum += s_sel[r];
            if (sum > 0.0f) out = out / sum;
        }
        wts[tid] = out;
    }
}

// ---------------------------------------------------------------------------------------------
// 4. Grouped MoE Q8_0 GEMV (single launch, grid.y = top_k slots).
//
// Each wave64 owns MR consecutive rows of one expert and walks K in 1024-weight steps: lane l
// owns 16 consecutive weights (half of Q8_0 block l/2). The lane's 16 x values are loaded once
// per step and reused by all MR rows. Full 16-weight groups use the unsigned-byte bias identity
//   sum(q * x) = sum((q ^ 0x80) * x) - 128 * sum(x)
// so each byte converts with v_cvt_f32_ubyte{0..3} and pairs accumulate with v_pk_fma_f32.
// Groups crossing K use an exact signed-byte masked path. Zero LDS, zero barriers.
// ---------------------------------------------------------------------------------------------

constexpr uint32_t kQ8Step = kWave * 16u;

typedef float q4_f32x2 __attribute__((ext_vector_type(2)));

template <uint32_t MR>
struct Q4MoeCfg {
    static constexpr uint32_t kWaves = MR == 1u ? 4u : 2u;
    static constexpr uint32_t kBlock = kWave * kWaves;
    static constexpr uint32_t kRows = kWaves * MR;
};

__device__ __forceinline__ float q4_h2f(uint16_t h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

template <bool XA>
__device__ __forceinline__ float4 q4_ld_x4(const float* __restrict__ p) {
    if (XA) return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

struct Q4XGroup {
    float4 a, b, c, d;
    float bias;  // -128 * sum of the 16 x values
};

template <bool XA>
__device__ __forceinline__ Q4XGroup q4_load_xgroup(const float* __restrict__ xp) {
    Q4XGroup g;
    g.a = q4_ld_x4<XA>(xp);
    g.b = q4_ld_x4<XA>(xp + 4);
    g.c = q4_ld_x4<XA>(xp + 8);
    g.d = q4_ld_x4<XA>(xp + 12);
    const float s = ((g.a.x + g.a.y) + (g.a.z + g.a.w)) + ((g.b.x + g.b.y) + (g.b.z + g.b.w)) +
                    ((g.c.x + g.c.y) + (g.c.z + g.c.w)) + ((g.d.x + g.d.y) + (g.d.z + g.d.w));
    g.bias = -128.0f * s;
    return g;
}

__device__ __forceinline__ q4_f32x2 q4_pk_fma4_ubyte(uint32_t q4bytes, float4 xv, q4_f32x2 acc) {
    const uint32_t ub = q4bytes ^ 0x80808080u;
    const q4_f32x2 lo = {static_cast<float>(ub & 0xFFu), static_cast<float>((ub >> 8) & 0xFFu)};
    const q4_f32x2 hi = {static_cast<float>((ub >> 16) & 0xFFu), static_cast<float>(ub >> 24)};
    const q4_f32x2 xl = {xv.x, xv.y};
    const q4_f32x2 xh = {xv.z, xv.w};
    acc = __builtin_elementwise_fma(lo, xl, acc);
    acc = __builtin_elementwise_fma(hi, xh, acc);
    return acc;
}

__device__ __forceinline__ float q4_dot16_ubyte(const int4 q, const Q4XGroup& g) {
    q4_f32x2 acc = {0.0f, 0.0f};
    acc = q4_pk_fma4_ubyte(static_cast<uint32_t>(q.x), g.a, acc);
    acc = q4_pk_fma4_ubyte(static_cast<uint32_t>(q.y), g.b, acc);
    acc = q4_pk_fma4_ubyte(static_cast<uint32_t>(q.z), g.c, acc);
    acc = q4_pk_fma4_ubyte(static_cast<uint32_t>(q.w), g.d, acc);
    return (acc.x + acc.y) + g.bias;
}

__device__ __forceinline__ float q4_dot16_masked(const int4 q, const float* __restrict__ x,
                                                 uint32_t col0, uint32_t K) {
    const uint32_t words[4] = {static_cast<uint32_t>(q.x), static_cast<uint32_t>(q.y),
                               static_cast<uint32_t>(q.z), static_cast<uint32_t>(q.w)};
    float acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        if (col0 + j < K) {
            const int8_t b = static_cast<int8_t>((words[j >> 2] >> (8u * (j & 3u))) & 0xFFu);
            acc = fmaf(static_cast<float>(b), x[col0 + j], acc);
        }
    }
    return acc;
}

template <uint32_t MR, bool XA>
__device__ __forceinline__ void q4_moe_rows(const int8_t* const (&rq)[MR],
                                            const uint16_t* const (&rs)[MR],
                                            const float* __restrict__ x, float* __restrict__ y,
                                            uint32_t row0, uint32_t N, uint32_t K, uint32_t lane) {
    const uint32_t lane_col = lane * 16u;
    const uint32_t lane_blk = lane >> 1;
    float acc[MR];
#pragma unroll
    for (uint32_t r = 0; r < MR; ++r) acc[r] = 0.0f;

    const uint32_t full_end = K - (K % kQ8Step);
    uint32_t base = 0u;
    if (full_end != 0u) {
        // One-step-ahead prefetch of all MR rows; on the final step the prefetch harmlessly
        // re-reads the current step so the loop body stays branch-free.
        int4 qc[MR];
        float sc[MR];
#pragma unroll
        for (uint32_t r = 0; r < MR; ++r) {
            qc[r] = *reinterpret_cast<const int4*>(rq[r] + lane_col);
            sc[r] = q4_h2f(rs[r][lane_blk]);
        }
        for (;;) {
            const Q4XGroup g = q4_load_xgroup<XA>(x + base + lane_col);
            const uint32_t next = base + kQ8Step;
            const bool more = next < full_end;
            const uint32_t pf = more ? next : base;
            int4 qn[MR];
            float sn[MR];
#pragma unroll
            for (uint32_t r = 0; r < MR; ++r) {
                qn[r] = *reinterpret_cast<const int4*>(rq[r] + pf + lane_col);
                sn[r] = q4_h2f(rs[r][(pf >> 5) + lane_blk]);
            }
#pragma unroll
            for (uint32_t r = 0; r < MR; ++r) {
                acc[r] = fmaf(sc[r], q4_dot16_ubyte(qc[r], g), acc[r]);
                qc[r] = qn[r];
                sc[r] = sn[r];
            }
            base = next;
            if (!more) break;
        }
    }
    const uint32_t col0 = base + lane_col;
    if (col0 < K) {
        const uint32_t blk = col0 >> 5;
        if (col0 + 16u <= K) {
            const Q4XGroup g = q4_load_xgroup<XA>(x + col0);
#pragma unroll
            for (uint32_t r = 0; r < MR; ++r) {
                const int4 q = *reinterpret_cast<const int4*>(rq[r] + col0);
                acc[r] = fmaf(q4_h2f(rs[r][blk]), q4_dot16_ubyte(q, g), acc[r]);
            }
        } else {
#pragma unroll
            for (uint32_t r = 0; r < MR; ++r) {
                const int4 q = *reinterpret_cast<const int4*>(rq[r] + col0);
                acc[r] = fmaf(q4_h2f(rs[r][blk]), q4_dot16_masked(q, x, col0, K), acc[r]);
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0; r < MR; ++r) {
        const float v = q4_wave_sum(acc[r]);
        if (lane == 0u && row0 + r < N) y[row0 + r] = v;
    }
}

template <uint32_t MR, bool XA>
__global__ __launch_bounds__(Q4MoeCfg<MR>::kBlock) __attribute__((amdgpu_waves_per_eu(4)))
void q4_moe_q8_0_soa_kernel(const int8_t* __restrict__ qs3, const uint16_t* __restrict__ sc3,
                            const float* __restrict__ x, const int32_t* __restrict__ expert_ids,
                            uint32_t n_experts, uint32_t N, uint32_t K, uint32_t x_per_expert,
                            float* __restrict__ y) {
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t row0 = blockIdx.x * Q4MoeCfg<MR>::kRows + q4_wave_id() * MR;
    if (row0 >= N) return;
    const uint32_t slot = blockIdx.y;
    float* __restrict__ ys = y + static_cast<size_t>(slot) * N;
    const int32_t e = expert_ids[slot];
    if (e < 0 || static_cast<uint32_t>(e) >= n_experts) {
        if (lane < MR && row0 + lane < N) ys[row0 + lane] = 0.0f;
        return;
    }
    const uint32_t nb = (K + 31u) / 32u;
    const size_t e_rows = static_cast<size_t>(e) * N;
    const float* __restrict__ xs = x_per_expert ? x + static_cast<size_t>(slot) * K : x;
    const int8_t* rq[MR];
    const uint16_t* rs[MR];
#pragma unroll
    for (uint32_t r = 0; r < MR; ++r) {
        const size_t rr = e_rows + min(row0 + r, N - 1u);  // clamp tail rows; stores are masked
        rq[r] = qs3 + rr * nb * 32u;
        rs[r] = sc3 + rr * nb;
    }
    q4_moe_rows<MR, XA>(rq, rs, xs, ys, row0, N, K, lane);
}

template <uint32_t MR, bool XA>
void q4_launch_moe(const int8_t* qs, const uint16_t* sc, const float* x, const int32_t* ids,
                   uint32_t top_k, uint32_t n_experts, uint32_t N, uint32_t K, uint32_t xpe,
                   float* y, hipStream_t s) {
    const dim3 grid((N + Q4MoeCfg<MR>::kRows - 1u) / Q4MoeCfg<MR>::kRows, top_k);
    hipLaunchKernelGGL((q4_moe_q8_0_soa_kernel<MR, XA>), grid, dim3(Q4MoeCfg<MR>::kBlock), 0, s,
                       qs, sc, x, ids, n_experts, N, K, xpe, y);
}

// ---------------------------------------------------------------------------------------------
// 5. MoE weighted combine (+ optional sigmoid-gated shared expert).
// ---------------------------------------------------------------------------------------------

__global__ __launch_bounds__(kThreads) void q4_moe_reduce_kernel(
    const float* __restrict__ outs, const float* __restrict__ wts, uint32_t top_k, uint32_t hidden,
    const float* __restrict__ shexp, const float* __restrict__ gate_logit, float* __restrict__ out) {
    const float g = shexp ? (gate_logit ? q4_sigmoid(*gate_logit) : 1.0f) : 0.0f;
    for (size_t d = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x; d < hidden;
         d += static_cast<size_t>(gridDim.x) * kThreads) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k)
            acc = fmaf(wts[k], outs[static_cast<size_t>(k) * hidden + d], acc);
        if (shexp) acc = fmaf(g, shexp[d], acc);
        out[d] = acc;
    }
}

// ---------------------------------------------------------------------------------------------
// 6. Causal depthwise conv1d + rolling state + optional SiLU. One thread per channel; the
//    K_conv window lives in registers (K_conv is a template parameter).
// ---------------------------------------------------------------------------------------------

template <uint32_t KC>
__global__ __launch_bounds__(kThreads) void q4_conv1d_kernel(const float* x,
                                                             const float* __restrict__ w,
                                                             float* __restrict__ state, float* y,
                                                             uint32_t M, uint32_t C,
                                                             uint32_t apply_silu) {
    const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= C) return;
    float wk[KC];
    float win[KC];
#pragma unroll
    for (uint32_t k = 0; k < KC; ++k) wk[k] = w[static_cast<size_t>(c) * KC + k];
#pragma unroll
    for (uint32_t k = 0; k + 1u < KC; ++k) win[k] = state[static_cast<size_t>(k) * C + c];
    for (uint32_t m = 0; m < M; ++m) {
        const size_t at = static_cast<size_t>(m) * C + c;
        win[KC - 1u] = x[at];
        float acc = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < KC; ++k) acc = fmaf(wk[k], win[k], acc);
        y[at] = apply_silu ? q4_silu(acc) : acc;
#pragma unroll
        for (uint32_t k = 0; k + 1u < KC; ++k) win[k] = win[k + 1u];
    }
#pragma unroll
    for (uint32_t k = 0; k + 1u < KC; ++k) state[static_cast<size_t>(k) * C + c] = win[k];
}

template <uint32_t KC>
void q4_launch_conv(const float* x, const float* w, float* st, float* y, uint32_t M, uint32_t C,
                    uint32_t silu, hipStream_t s) {
    hipLaunchKernelGGL(q4_conv1d_kernel<KC>, dim3((C + kThreads - 1u) / kThreads), dim3(kThreads),
                       0, s, x, w, st, y, M, C, silu);
}

// ---------------------------------------------------------------------------------------------
// 7. Gated DeltaNet recurrence. Grid (H_v, ceil(D_v / 64)), one wave64 per (value head,
//    64-column tile); each lane owns one state column. Normalised q/k are broadcast via LDS.
// ---------------------------------------------------------------------------------------------

constexpr uint32_t kGdnKPerLane = BE_HIP_GDN_MAX_DK / kWave;
constexpr uint32_t kGdnChunk = 8u;

__global__ __launch_bounds__(kWave) void q4_gdn_recurrence_kernel(
    const float* __restrict__ qkv, const float* __restrict__ a_proj,
    const float* __restrict__ b_proj, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ state, float* __restrict__ out_y,
    uint32_t M, uint32_t H_k, uint32_t H_v, uint32_t D_k, uint32_t D_v, uint32_t tiled_v,
    float l2_eps) {
    __shared__ __align__(16) float s_q[BE_HIP_GDN_MAX_DK];
    __shared__ __align__(16) float s_k[BE_HIP_GDN_MAX_DK];

    const uint32_t lane = threadIdx.x;
    const uint32_t hv = blockIdx.x;
    const uint32_t col = blockIdx.y * kWave + lane;
    const bool live = col < D_v;
    const uint32_t hk = tiled_v ? (hv % H_k) : (hv / (H_v / H_k));
    const size_t row_stride = 2u * static_cast<size_t>(H_k) * D_k + static_cast<size_t>(H_v) * D_v;
    const size_t q_off = static_cast<size_t>(hk) * D_k;
    const size_t k_off = static_cast<size_t>(H_k) * D_k + q_off;
    const size_t v_off = 2u * static_cast<size_t>(H_k) * D_k + static_cast<size_t>(hv) * D_v;
    const float neg_a = -expf(A_log[hv]);
    const float dtb = dt_bias[hv];
    const float inv_sqrt_dk = 1.0f / sqrtf(static_cast<float>(D_k));
    // Per-head state base (wave-uniform) + 32-bit per-lane offsets (host checks D_k*D_v < 2^31).
    float* __restrict__ hs = state + static_cast<size_t>(hv) * D_k * D_v;
    const uint32_t lcol = live ? col : 0u;
    const uint32_t dk_main = D_k - (D_k % kGdnChunk);

    for (uint32_t m = 0; m < M; ++m) {
        const float* __restrict__ row = qkv + static_cast<size_t>(m) * row_stride;
        float qv[kGdnKPerLane], kv[kGdnKPerLane];
        float qq = 0.0f, kk = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < kGdnKPerLane; ++i) {
            const uint32_t j = lane + i * kWave;
            qv[i] = j < D_k ? row[q_off + j] : 0.0f;
            kv[i] = j < D_k ? row[k_off + j] : 0.0f;
            qq = fmaf(qv[i], qv[i], qq);
            kk = fmaf(kv[i], kv[i], kk);
        }
        qq = q4_wave_allsum(qq);
        kk = q4_wave_allsum(kk);
        const float qs = inv_sqrt_dk / sqrtf(qq + l2_eps);
        const float ks = 1.0f / sqrtf(kk + l2_eps);
        __syncthreads();  // previous token's LDS readers are done
#pragma unroll
        for (uint32_t i = 0; i < kGdnKPerLane; ++i) {
            const uint32_t j = lane + i * kWave;
            if (j < D_k) {
                s_q[j] = qv[i] * qs;
                s_k[j] = kv[i] * ks;
            }
        }
        __syncthreads();

        const size_t gi = static_cast<size_t>(m) * H_v + hv;
        const float dec = expf(neg_a * q4_softplus(a_proj[gi] + dtb));
        const float beta = q4_sigmoid(b_proj[gi]);
        if (live) {
            const float v = row[v_off + col];
            // Pass 1: pred = sum_j k[j] * (S[j] * dec).
            float p0 = 0.0f, p1 = 0.0f;
            uint32_t j0 = 0;
            uint32_t o = lcol;
            for (; j0 < dk_main; j0 += kGdnChunk) {
                float sv[kGdnChunk];
#pragma unroll
                for (uint32_t u = 0; u < kGdnChunk; ++u) {
                    sv[u] = hs[o];
                    o += D_v;
                }
                const float4 ka = *reinterpret_cast<const float4*>(s_k + j0);
                const float4 kb = *reinterpret_cast<const float4*>(s_k + j0 + 4u);
                p0 = fmaf(ka.x, sv[0] * dec, p0);
                p1 = fmaf(ka.y, sv[1] * dec, p1);
                p0 = fmaf(ka.z, sv[2] * dec, p0);
                p1 = fmaf(ka.w, sv[3] * dec, p1);
                p0 = fmaf(kb.x, sv[4] * dec, p0);
                p1 = fmaf(kb.y, sv[5] * dec, p1);
                p0 = fmaf(kb.z, sv[6] * dec, p0);
                p1 = fmaf(kb.w, sv[7] * dec, p1);
            }
            for (; j0 < D_k; ++j0, o += D_v) p0 = fmaf(s_k[j0], hs[o] * dec, p0);
            const float delta = beta * (v - (p0 + p1));

            // Pass 2: single write per state element, fused output dot.
            float y0 = 0.0f, y1 = 0.0f;
            j0 = 0;
            o = lcol;
            for (; j0 < dk_main; j0 += kGdnChunk) {
                const uint32_t ob = o;
                float sv[kGdnChunk];
#pragma unroll
                for (uint32_t u = 0; u < kGdnChunk; ++u) {
                    sv[u] = hs[o];
                    o += D_v;
                }
                const float4 ka = *reinterpret_cast<const float4*>(s_k + j0);
                const float4 kb = *reinterpret_cast<const float4*>(s_k + j0 + 4u);
                const float4 qa = *reinterpret_cast<const float4*>(s_q + j0);
                const float4 qb = *reinterpret_cast<const float4*>(s_q + j0 + 4u);
                const float kvec[kGdnChunk] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
                const float qvec[kGdnChunk] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
                for (uint32_t u = 0; u < kGdnChunk; ++u) {
                    const float sj = fmaf(kvec[u], delta, sv[u] * dec);
                    sv[u] = sj;
                    if (u & 1u) y1 = fmaf(qvec[u], sj, y1);
                    else y0 = fmaf(qvec[u], sj, y0);
                }
#pragma unroll
                for (uint32_t u = 0, os = ob; u < kGdnChunk; ++u, os += D_v) hs[os] = sv[u];
            }
            for (; j0 < D_k; ++j0, o += D_v) {
                const float sj = fmaf(s_k[j0], delta, hs[o] * dec);
                hs[o] = sj;
                y0 = fmaf(s_q[j0], sj, y0);
            }
            out_y[gi * D_v + col] = y0 + y1;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 8. Per-head gated RMSNorm: one wave64 per (token, head) row.
// ---------------------------------------------------------------------------------------------

__global__ __launch_bounds__(kThreads) void q4_gated_rmsnorm_kernel(
    const float* y_in, const float* __restrict__ z, const float* __restrict__ w, float* out,
    uint32_t rows, uint32_t D, float eps, uint32_t z_sigmoid) {
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t row = blockIdx.x * kWavesPerBlock + q4_wave_id();
    if (row >= rows) return;
    const size_t base = static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (uint32_t d = lane; d < D; d += kWave) {
        const float v = y_in[base + d];
        ss = fmaf(v, v, ss);
    }
    ss = q4_wave_allsum(ss);
    const float r = 1.0f / sqrtf(ss / static_cast<float>(D) + eps);
    for (uint32_t d = lane; d < D; d += kWave) {
        const float zv = z[base + d];
        const float g = z_sigmoid ? q4_sigmoid(zv) : q4_silu(zv);
        out[base + d] = (y_in[base + d] * r) * w[d] * g;
    }
}

// ---------------------------------------------------------------------------------------------
// 9. mHC 4-stream kernels.
// ---------------------------------------------------------------------------------------------

// One 256-thread workgroup per (token, stream) row.
__global__ __launch_bounds__(kThreads) void q4_mhc_rmsnorm_kernel(const float* h,
                                                                  const float* __restrict__ w,
                                                                  float* u, uint32_t D,
                                                                  uint32_t hc, float eps,
                                                                  uint32_t unit_offset) {
    __shared__ float s_part[kWavesPerBlock];
    const uint32_t row = blockIdx.x;  // m * hc + s
    const uint32_t stream = row % hc;
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const size_t base = static_cast<size_t>(row) * D;
    const float* __restrict__ ws = w + static_cast<size_t>(stream) * D;
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += kThreads) {
        const float v = h[base + d];
        ss = fmaf(v, v, ss);
    }
    ss = q4_wave_allsum(ss);
    if (lane == 0u) s_part[threadIdx.x / kWave] = ss;
    __syncthreads();
    ss = (s_part[0] + s_part[1]) + (s_part[2] + s_part[3]);
    const float r = 1.0f / sqrtf(ss / static_cast<float>(D) + eps);
    const float off = unit_offset ? 1.0f : 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += kThreads)
        u[base + d] = (h[base + d] * r) * (off + ws[d]);
}

__global__ __launch_bounds__(kThreads) void q4_mhc_scale_silu_kernel(float* __restrict__ a,
                                                                     uint32_t n, float hc) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * kThreads)
        a[i] = q4_silu(a[i] / hc);
}

__global__ __launch_bounds__(kThreads) void q4_mhc_sigmoid_mix_kernel(
    const float* __restrict__ m_pre, const float* __restrict__ u, float* __restrict__ x_out,
    uint32_t M, uint32_t D, uint32_t hc) {
    const size_t total = static_cast<size_t>(M) * D;
    const float fhc = static_cast<float>(hc);
    for (size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * kThreads) {
        const size_t m = i / D;
        const size_t d = i - m * D;
        const size_t base = m * hc * D + d;
        float acc = 0.0f;
        for (uint32_t s = 0; s < hc; ++s) {
            const size_t at = base + static_cast<size_t>(s) * D;
            acc = fmaf(q4_sigmoid(m_pre[at]), u[at], acc);
        }
        x_out[i] = acc / fhc;
    }
}

__global__ __launch_bounds__(kThreads) void q4_mhc_inject_add_kernel(
    float* __restrict__ h, const float* __restrict__ inj_pre, const float* __restrict__ block_out,
    uint32_t M, uint32_t D, uint32_t hc) {
    const size_t total = static_cast<size_t>(M) * hc * D;
    const float fhc = static_cast<float>(hc);
    for (size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * kThreads) {
        const size_t ms = i / D;  // m * hc + s
        const size_t d = i - ms * D;
        const size_t m = ms / hc;
        const float g = 2.0f * q4_sigmoid(inj_pre[ms] / fhc);
        h[i] = fmaf(g, block_out[m * D + d], h[i]);
    }
}

// ---------------------------------------------------------------------------------------------
// 10. x *= sigmoid(gate).
// ---------------------------------------------------------------------------------------------

__global__ __launch_bounds__(kThreads) void q4_mul_sigmoid_gate_kernel(
    float* __restrict__ x, const float* __restrict__ gate, uint32_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * kThreads)
        x[i] *= q4_sigmoid(gate[i]);
}

bool q4_divides(uint32_t a, uint32_t b) { return b != 0u && (a % b) == 0u; }

}  // namespace

// =============================================================================================
// Launchers
// =============================================================================================

extern "C" int32_t be_hip_gemv_f32_f32(const float* d_w, const float* d_x, float* d_y, uint32_t N,
                                       uint32_t K, void* hip_stream) {
    if (N == 0u) return 0;
    if (!d_y || (K != 0u && (!d_w || !d_x))) return -1;
    const hipStream_t s = static_cast<hipStream_t>(hip_stream);
    if (K == 0u) return hipMemsetAsync(d_y, 0, static_cast<size_t>(N) * 4u, s) == hipSuccess ? 0 : -3;
    const dim3 grid((N + kWavesPerBlock - 1u) / kWavesPerBlock);
    if ((K & 3u) == 0u && q4_aligned16(d_w) && q4_aligned16(d_x))
        hipLaunchKernelGGL(q4_gemv_f32_kernel<true>, grid, dim3(kThreads), 0, s, d_w, d_x, d_y, N, K);
    else
        hipLaunchKernelGGL(q4_gemv_f32_kernel<false>, grid, dim3(kThreads), 0, s, d_w, d_x, d_y, N, K);
    return q4_launch_check();
}

extern "C" int32_t be_hip_gemv_bf16_f32(const uint16_t* d_w_bf16, const float* d_x, float* d_y,
                                        uint32_t N, uint32_t K, void* hip_stream) {
    if (N == 0u) return 0;
    if (!d_y || (K != 0u && (!d_w_bf16 || !d_x))) return -1;
    const hipStream_t s = static_cast<hipStream_t>(hip_stream);
    if (K == 0u) return hipMemsetAsync(d_y, 0, static_cast<size_t>(N) * 4u, s) == hipSuccess ? 0 : -3;
    const dim3 grid((N + kWavesPerBlock - 1u) / kWavesPerBlock);
    if ((K & 7u) == 0u && q4_aligned16(d_w_bf16) && q4_aligned16(d_x))
        hipLaunchKernelGGL(q4_gemv_bf16_kernel<true>, grid, dim3(kThreads), 0, s, d_w_bf16, d_x, d_y,
                           N, K);
    else
        hipLaunchKernelGGL(q4_gemv_bf16_kernel<false>, grid, dim3(kThreads), 0, s, d_w_bf16, d_x,
                           d_y, N, K);
    return q4_launch_check();
}

extern "C" int32_t be_hip_moe_topk_router_f32(const float* d_logits, uint32_t n_experts,
                                              uint32_t top_k, uint32_t renorm,
                                              int32_t* d_topk_ids, float* d_topk_weights,
                                              void* hip_stream) {
    if (!d_logits || !d_topk_ids || !d_topk_weights) return -1;
    if (n_experts == 0u || n_experts > BE_HIP_MOE_MAX_EXPERTS) return -1;
    if (top_k == 0u || top_k > BE_HIP_MOE_MAX_TOPK || top_k > n_experts) return -1;
    hipLaunchKernelGGL(q4_topk_router_kernel, dim3(1), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_logits, n_experts, top_k, renorm,
                       d_topk_ids, d_topk_weights);
    return q4_launch_check();
}

extern "C" int32_t be_hip_moe_gemv_q8_0_soa_f32(const int8_t* d_qs_3d, const uint16_t* d_scales_3d,
                                                const float* d_x, const int32_t* d_expert_ids,
                                                uint32_t top_k, uint32_t n_experts, uint32_t N,
                                                uint32_t K, uint32_t x_per_expert, float* d_y,
                                                void* hip_stream) {
    if (N == 0u || top_k == 0u) return 0;
    if (top_k > BE_HIP_MOE_MAX_SLOTS || !d_expert_ids || !d_y) return -1;
    const hipStream_t s = static_cast<hipStream_t>(hip_stream);
    if (K == 0u) {
        return hipMemsetAsync(d_y, 0, static_cast<size_t>(top_k) * N * 4u, s) == hipSuccess ? 0 : -3;
    }
    if (!d_qs_3d || !d_scales_3d || !d_x || n_experts == 0u) return -1;
    if (!q4_aligned16(d_qs_3d)) return -2;
    if ((reinterpret_cast<uintptr_t>(d_x) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_scales_3d) & 1u) != 0u)
        return -2;
    const bool xa = q4_aligned16(d_x) && (x_per_expert == 0u || (K & 3u) == 0u);
    const bool wide = N >= 256u;
    if (wide && xa)
        q4_launch_moe<4, true>(d_qs_3d, d_scales_3d, d_x, d_expert_ids, top_k, n_experts, N, K,
                               x_per_expert, d_y, s);
    else if (wide)
        q4_launch_moe<4, false>(d_qs_3d, d_scales_3d, d_x, d_expert_ids, top_k, n_experts, N, K,
                                x_per_expert, d_y, s);
    else if (xa)
        q4_launch_moe<1, true>(d_qs_3d, d_scales_3d, d_x, d_expert_ids, top_k, n_experts, N, K,
                               x_per_expert, d_y, s);
    else
        q4_launch_moe<1, false>(d_qs_3d, d_scales_3d, d_x, d_expert_ids, top_k, n_experts, N, K,
                                x_per_expert, d_y, s);
    return q4_launch_check();
}

extern "C" int32_t be_hip_moe_weighted_reduce_f32(const float* d_expert_outs,
                                                  const float* d_weights, uint32_t top_k,
                                                  uint32_t hidden, const float* d_shexp_out,
                                                  const float* d_shexp_gate_logit, float* d_out,
                                                  void* hip_stream) {
    if (hidden == 0u) return 0;
    if (!d_out || (top_k != 0u && (!d_expert_outs || !d_weights))) return -1;
    hipLaunchKernelGGL(q4_moe_reduce_kernel, dim3(q4_elt_grid(hidden)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_expert_outs, d_weights, top_k,
                       hidden, d_shexp_out, d_shexp_gate_logit, d_out);
    return q4_launch_check();
}

extern "C" int32_t be_hip_gdn_conv1d_silu_f32(const float* d_x, const float* d_w, float* d_state,
                                              float* d_y, uint32_t M, uint32_t C, uint32_t K_conv,
                                              uint32_t apply_silu, void* hip_stream) {
    if (K_conv == 0u || K_conv > BE_HIP_GDN_MAX_KCONV) return -1;
    if (M == 0u || C == 0u) return 0;
    if (!d_x || !d_w || !d_y || (K_conv > 1u && !d_state)) return -1;
    const hipStream_t s = static_cast<hipStream_t>(hip_stream);
    switch (K_conv) {
        case 1u: q4_launch_conv<1>(d_x, d_w, d_state, d_y, M, C, apply_silu, s); break;
        case 2u: q4_launch_conv<2>(d_x, d_w, d_state, d_y, M, C, apply_silu, s); break;
        case 3u: q4_launch_conv<3>(d_x, d_w, d_state, d_y, M, C, apply_silu, s); break;
        case 4u: q4_launch_conv<4>(d_x, d_w, d_state, d_y, M, C, apply_silu, s); break;
        case 5u: q4_launch_conv<5>(d_x, d_w, d_state, d_y, M, C, apply_silu, s); break;
        case 6u: q4_launch_conv<6>(d_x, d_w, d_state, d_y, M, C, apply_silu, s); break;
        case 7u: q4_launch_conv<7>(d_x, d_w, d_state, d_y, M, C, apply_silu, s); break;
        default: q4_launch_conv<8>(d_x, d_w, d_state, d_y, M, C, apply_silu, s); break;
    }
    return q4_launch_check();
}

extern "C" int32_t be_hip_gdn_recurrence_f32(const float* d_qkv, const float* d_a_proj,
                                             const float* d_b_proj, const float* d_A_log,
                                             const float* d_dt_bias, float* d_state,
                                             float* d_out_y, uint32_t M, uint32_t H_k,
                                             uint32_t H_v, uint32_t D_k, uint32_t D_v,
                                             uint32_t tiled_v, float l2_eps, void* hip_stream) {
    if (H_k == 0u || H_v == 0u || D_k == 0u || D_v == 0u) return -1;
    if (D_k > BE_HIP_GDN_MAX_DK || !q4_divides(H_v, H_k)) return -1;
    if (static_cast<uint64_t>(D_k) * D_v >= 0x80000000ull) return -1;
    if (!(l2_eps >= 0.0f)) return -1;
    if (M == 0u) return 0;
    if (!d_qkv || !d_a_proj || !d_b_proj || !d_A_log || !d_dt_bias || !d_state || !d_out_y) return -1;
    const dim3 grid(H_v, (D_v + kWave - 1u) / kWave);
    if (grid.y > 65535u) return -1;
    hipLaunchKernelGGL(q4_gdn_recurrence_kernel, grid, dim3(kWave), 0,
                       static_cast<hipStream_t>(hip_stream), d_qkv, d_a_proj, d_b_proj, d_A_log,
                       d_dt_bias, d_state, d_out_y, M, H_k, H_v, D_k, D_v, tiled_v, l2_eps);
    return q4_launch_check();
}

extern "C" int32_t be_hip_gdn_gated_rmsnorm_f32(const float* d_y_in, const float* d_z_gate,
                                                const float* d_norm_w, float* d_out_y, uint32_t M,
                                                uint32_t H_v, uint32_t D_v, float eps,
                                                uint32_t z_sigmoid, void* hip_stream) {
    if (M == 0u || H_v == 0u || D_v == 0u) return 0;
    if (!d_y_in || !d_z_gate || !d_norm_w || !d_out_y) return -1;
    const uint64_t rows = static_cast<uint64_t>(M) * H_v;
    if (rows > 0xFFFFFFFFull) return -1;
    const uint32_t r32 = static_cast<uint32_t>(rows);
    hipLaunchKernelGGL(q4_gated_rmsnorm_kernel, dim3((r32 + kWavesPerBlock - 1u) / kWavesPerBlock),
                       dim3(kThreads), 0, static_cast<hipStream_t>(hip_stream), d_y_in, d_z_gate,
                       d_norm_w, d_out_y, r32, D_v, eps, z_sigmoid);
    return q4_launch_check();
}

extern "C" int32_t be_hip_mhc_rmsnorm_f32(const float* d_h, const float* d_norm_w, float* d_u_flat,
                                          uint32_t M, uint32_t D, uint32_t hc_count, float eps,
                                          uint32_t unit_offset, void* hip_stream) {
    if (hc_count == 0u) return -1;
    if (M == 0u || D == 0u) return 0;
    if (!d_h || !d_norm_w || !d_u_flat) return -1;
    const uint64_t rows = static_cast<uint64_t>(M) * hc_count;
    if (rows > 0x7FFFFFFFull) return -1;
    hipLaunchKernelGGL(q4_mhc_rmsnorm_kernel, dim3(static_cast<uint32_t>(rows)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_h, d_norm_w, d_u_flat, D, hc_count,
                       eps, unit_offset);
    return q4_launch_check();
}

extern "C" int32_t be_hip_mhc_scale_silu_f32(float* d_a, uint32_t total_elems, uint32_t hc_count,
                                             void* hip_stream) {
    if (hc_count == 0u) return -1;
    if (total_elems == 0u) return 0;
    if (!d_a) return -1;
    hipLaunchKernelGGL(q4_mhc_scale_silu_kernel, dim3(q4_elt_grid(total_elems)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_a, total_elems,
                       static_cast<float>(hc_count));
    return q4_launch_check();
}

extern "C" int32_t be_hip_mhc_sigmoid_mix_f32(const float* d_m_pre, const float* d_u,
                                              float* d_x_out, uint32_t M, uint32_t D,
                                              uint32_t hc_count, void* hip_stream) {
    if (hc_count == 0u) return -1;
    if (M == 0u || D == 0u) return 0;
    if (!d_m_pre || !d_u || !d_x_out) return -1;
    hipLaunchKernelGGL(q4_mhc_sigmoid_mix_kernel,
                       dim3(q4_elt_grid(static_cast<size_t>(M) * D)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_m_pre, d_u, d_x_out, M, D,
                       hc_count);
    return q4_launch_check();
}

extern "C" int32_t be_hip_mhc_inject_add_f32(float* d_h, const float* d_inj_pre,
                                             const float* d_block_out, uint32_t M, uint32_t D,
                                             uint32_t hc_count, void* hip_stream) {
    if (hc_count == 0u) return -1;
    if (M == 0u || D == 0u) return 0;
    if (!d_h || !d_inj_pre || !d_block_out) return -1;
    hipLaunchKernelGGL(q4_mhc_inject_add_kernel,
                       dim3(q4_elt_grid(static_cast<size_t>(M) * hc_count * D)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_h, d_inj_pre, d_block_out, M, D,
                       hc_count);
    return q4_launch_check();
}

extern "C" int32_t be_hip_mul_sigmoid_gate_f32(float* d_x, const float* d_gate, uint32_t n,
                                               void* hip_stream) {
    if (n == 0u) return 0;
    if (!d_x || !d_gate) return -1;
    hipLaunchKernelGGL(q4_mul_sigmoid_gate_kernel, dim3(q4_elt_grid(n)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_x, d_gate, n);
    return q4_launch_check();
}

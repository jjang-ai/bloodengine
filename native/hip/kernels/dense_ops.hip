// BloodEngine HIP backend: dense transformer decode operators for CDNA2 (gfx90a, wave64).
// Licensed under the MIT License.
//
// Every kernel runs 256-thread workgroups (4 x wave64). Reductions use wave64 xor butterflies
// (bitwise identical result on every lane) plus a fixed-order 4-entry LDS merge, so results are
// deterministic run to run. No dynamic indexing of private arrays: zero scratch, zero spills.
#include <hip/hip_runtime.h>

#include <math.h>

#include "dense_ops.h"

namespace {

constexpr uint32_t kThreads = BE_HIP_DENSE_THREADS;
constexpr uint32_t kWave = 64u;
constexpr uint32_t kWaves = kThreads / kWave;
constexpr uint32_t kSdpaDimsPerLane = BE_HIP_SDPA_MAX_HEAD_DIM / kWave;
constexpr uint32_t kMaxGrid = 1024u;

static_assert(kWaves == 4u, "kernels assume 4 wave64s per workgroup");
static_assert(kSdpaDimsPerLane == 4u, "sdpa assumes 4 head dims per lane");

__device__ __forceinline__ float be_dev_h2f(uint16_t h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

__device__ __forceinline__ float be_wave_sum(float v) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, static_cast<int>(kWave));
    return v;
}

// Block-wide sum broadcast to all threads. Uses `red[kWaves]`; call at most once per kernel.
__device__ __forceinline__ float be_block_sum(float v, float* red) {
    v = be_wave_sum(v);
    if ((threadIdx.x & (kWave - 1u)) == 0u) red[threadIdx.x / kWave] = v;
    __syncthreads();
    return (red[0] + red[1]) + (red[2] + red[3]);
}

// ---------------------------------------------------------------------------------------------
// Embedding: fp16 scale x int8 is exact in fp32 (11 + 8 significant bits).
__global__ __launch_bounds__(kThreads) void be_embed_q8_0_soa_kernel(
    const int8_t* __restrict__ qs, const uint16_t* __restrict__ sc, uint32_t token,
    uint32_t hidden, float* __restrict__ out) {
    const size_t blk0 = static_cast<size_t>(token) * ((hidden + 31u) / 32u);
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < hidden; i += gridDim.x * kThreads) {
        const size_t b = blk0 + (i >> 5);
        out[i] = be_dev_h2f(sc[b]) * static_cast<float>(qs[b * 32u + (i & 31u)]);
    }
}

// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void be_rmsnorm_kernel(const float* x,
                                                              const float* __restrict__ w,
                                                              float* out, uint32_t n, float eps) {
    __shared__ float red[kWaves];
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) ss = fmaf(x[i], x[i], ss);
    const float inv = rsqrtf(be_block_sum(ss, red) / static_cast<float>(n) + eps);
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) out[i] = x[i] * inv * w[i];
}

// ---------------------------------------------------------------------------------------------
// One workgroup per head: blocks [0, n_heads) are Q heads, [n_heads, n_heads + n_kv) are K heads.
// The angle pos * base^(-2i/rope_dims) is formed and evaluated in fp64 so high positions do not
// drift; only the final cos/sin are rounded to fp32.
__global__ __launch_bounds__(kThreads) void be_qk_norm_rope_kv_kernel(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ kc,
    float* __restrict__ vc, uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t rope_dims,
    uint32_t pos, double neg_log_base_over_half, float eps) {
    __shared__ float red[kWaves];
    const bool is_q = blockIdx.x < n_heads;
    const uint32_t h = is_q ? blockIdx.x : blockIdx.x - n_heads;
    float* x = (is_q ? q : k) + static_cast<size_t>(h) * hd;
    const float* nw = is_q ? qn : kn;
    float* kdst = is_q ? nullptr : kc + (static_cast<size_t>(pos) * n_kv + h) * hd;

    float inv = 1.0f;
    if (nw != nullptr) {  // uniform across the workgroup
        float ss = 0.0f;
        for (uint32_t i = threadIdx.x; i < hd; i += kThreads) ss = fmaf(x[i], x[i], ss);
        inv = rsqrtf(be_block_sum(ss, red) / static_cast<float>(hd) + eps);
    }

    const uint32_t half = rope_dims >> 1;
    for (uint32_t i = threadIdx.x; i < half; i += kThreads) {
        float a = x[i];
        float b = x[i + half];
        if (nw != nullptr) {
            a = a * inv * nw[i];
            b = b * inv * nw[i + half];
        }
        const double ang =
            static_cast<double>(pos) * exp(static_cast<double>(i) * neg_log_base_over_half);
        double sd, cd;
        sincos(ang, &sd, &cd);
        const float s = static_cast<float>(sd);
        const float c = static_cast<float>(cd);
        const float ra = a * c - b * s;
        const float rb = a * s + b * c;
        x[i] = ra;
        x[i + half] = rb;
        if (kdst != nullptr) {
            kdst[i] = ra;
            kdst[i + half] = rb;
        }
    }
    for (uint32_t i = rope_dims + threadIdx.x; i < hd; i += kThreads) {
        float a = x[i];
        if (nw != nullptr) a = a * inv * nw[i];
        x[i] = a;
        if (kdst != nullptr) kdst[i] = a;
    }
    if (!is_q) {
        const float* vs = v + static_cast<size_t>(h) * hd;
        float* vd = vc + (static_cast<size_t>(pos) * n_kv + h) * hd;
        for (uint32_t i = threadIdx.x; i < hd; i += kThreads) vd[i] = vs[i];
    }
}

// ---------------------------------------------------------------------------------------------
// One workgroup per query head. Wave w walks timesteps t = w, w+4, ...; lane l owns head dims
// l + 64j (j < 4). Each wave keeps an online softmax (m, l, acc); the 4 waves are merged exactly
// through 4128 B of LDS.
__global__ __launch_bounds__(kThreads) void be_sdpa_decode_kernel(
    const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc,
    float* __restrict__ out, uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t seq,
    float scale) {
    __shared__ float s_m[kWaves];
    __shared__ float s_l[kWaves];
    __shared__ float s_acc[kWaves][BE_HIP_SDPA_MAX_HEAD_DIM];

    const uint32_t h = blockIdx.x;
    const uint32_t kvh = h / (n_heads / n_kv);
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = threadIdx.x / kWave;
    const size_t row_stride = static_cast<size_t>(n_kv) * hd;
    const float* kb = kc + static_cast<size_t>(kvh) * hd;
    const float* vb = vc + static_cast<size_t>(kvh) * hd;

    float qr[kSdpaDimsPerLane];
    float acc[kSdpaDimsPerLane];
#pragma unroll
    for (uint32_t j = 0; j < kSdpaDimsPerLane; ++j) {
        const uint32_t d = lane + j * kWave;
        qr[j] = d < hd ? q[static_cast<size_t>(h) * hd + d] : 0.0f;
        acc[j] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;
    for (uint32_t t = wave; t < seq; t += kWaves) {
        const float* kr = kb + static_cast<size_t>(t) * row_stride;
        const float* vr = vb + static_cast<size_t>(t) * row_stride;
        float p = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < kSdpaDimsPerLane; ++j) {
            const uint32_t d = lane + j * kWave;
            if (d < hd) p = fmaf(qr[j], kr[d], p);
        }
        const float s = be_wave_sum(p) * scale;
        const float mn = fmaxf(m, s);
        const float corr = expf(m - mn);
        const float e = expf(s - mn);
        l = fmaf(l, corr, e);
#pragma unroll
        for (uint32_t j = 0; j < kSdpaDimsPerLane; ++j) {
            const uint32_t d = lane + j * kWave;
            if (d < hd) acc[j] = fmaf(e, vr[d], acc[j] * corr);
        }
        m = mn;
    }

    if (lane == 0u) {
        s_m[wave] = m;
        s_l[wave] = l;
    }
    __syncthreads();
    const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float wscale = (m == -INFINITY) ? 0.0f : expf(m - gm);
#pragma unroll
    for (uint32_t j = 0; j < kSdpaDimsPerLane; ++j) {
        const uint32_t d = lane + j * kWave;
        if (d < hd) s_acc[wave][d] = acc[j] * wscale;
    }
    float gl = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kWaves; ++w) {
        if (s_m[w] != -INFINITY) gl = fmaf(s_l[w], expf(s_m[w] - gm), gl);
    }
    __syncthreads();
    const float inv_l = 1.0f / gl;
    for (uint32_t d = threadIdx.x; d < hd; d += kThreads) {
        const float sum = (s_acc[0][d] + s_acc[1][d]) + (s_acc[2][d] + s_acc[3][d]);
        out[static_cast<size_t>(h) * hd + d] = sum * inv_l;
    }
}

// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void be_swiglu_kernel(const float* gate, const float* up,
                                                             float* out, uint32_t n) {
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < n; i += gridDim.x * kThreads) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ __launch_bounds__(kThreads) void be_add_kernel(float* __restrict__ dst,
                                                          const float* __restrict__ src,
                                                          uint32_t n) {
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < n; i += gridDim.x * kThreads) {
        dst[i] += src[i];
    }
}

// ---------------------------------------------------------------------------------------------
// Argmax candidate order: NaN and empty (idx < 0) candidates never win; larger value wins;
// equal values resolve to the lower index. This is a total order, so the reduction tree shape
// cannot change the result.
__device__ __forceinline__ bool be_arg_better(float v, int32_t i, float bv, int32_t bi) {
    if (i < 0 || __builtin_isnan(v)) return false;
    if (bi < 0) return true;
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ void be_arg_wave_reduce(float& bv, int32_t& bi) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, static_cast<int>(kWave));
        const int32_t oi = __shfl_xor(bi, off, static_cast<int>(kWave));
        if (be_arg_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
}

__global__ __launch_bounds__(kThreads) void be_argmax_stage1_kernel(
    const float* __restrict__ x, uint32_t n, float* __restrict__ pv, int32_t* __restrict__ pi) {
    __shared__ float s_v[kWaves];
    __shared__ int32_t s_i[kWaves];
    float bv = -INFINITY;
    int32_t bi = -1;
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < n; i += gridDim.x * kThreads) {
        const float v = x[i];
        if (be_arg_better(v, static_cast<int32_t>(i), bv, bi)) {
            bv = v;
            bi = static_cast<int32_t>(i);
        }
    }
    be_arg_wave_reduce(bv, bi);
    if ((threadIdx.x & (kWave - 1u)) == 0u) {
        s_v[threadIdx.x / kWave] = bv;
        s_i[threadIdx.x / kWave] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
#pragma unroll
        for (uint32_t w = 1; w < kWaves; ++w) {
            if (be_arg_better(s_v[w], s_i[w], bv, bi)) {
                bv = s_v[w];
                bi = s_i[w];
            }
        }
        pv[blockIdx.x] = bv;
        pi[blockIdx.x] = bi;
    }
}

__global__ __launch_bounds__(kWave) void be_argmax_stage2_kernel(const float* __restrict__ pv,
                                                                 const int32_t* __restrict__ pi,
                                                                 uint32_t nparts,
                                                                 int32_t* __restrict__ out) {
    float bv = -INFINITY;
    int32_t bi = -1;
    if (threadIdx.x < nparts) {
        bv = pv[threadIdx.x];
        bi = pi[threadIdx.x];
    }
    be_arg_wave_reduce(bv, bi);
    if (threadIdx.x == 0u) *out = bi < 0 ? 0 : bi;
}

static_assert(BE_HIP_ARGMAX_MAX_SPLITS <= kWave, "argmax stage 2 is a single wave64");

// ---------------------------------------------------------------------------------------------
int32_t be_dense_launch_check() { return hipGetLastError() == hipSuccess ? 0 : -3; }

uint32_t be_dense_grid(uint32_t n) {
    const uint32_t g = (n + kThreads - 1u) / kThreads;
    return g < kMaxGrid ? g : kMaxGrid;
}

}  // namespace

extern "C" int32_t be_hip_embed_q8_0_soa_f32(const int8_t* d_qs, const uint16_t* d_scales,
                                             uint32_t token_id, uint32_t hidden, float* d_out,
                                             void* hip_stream) {
    if (hidden == 0u) return 0;
    if (!d_qs || !d_scales || !d_out) return -1;
    hipLaunchKernelGGL(be_embed_q8_0_soa_kernel, dim3(be_dense_grid(hidden)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_qs, d_scales, token_id, hidden,
                       d_out);
    return be_dense_launch_check();
}

extern "C" int32_t be_hip_rmsnorm_f32(const float* d_x, const float* d_w, float* d_out, uint32_t n,
                                      float eps, void* hip_stream) {
    if (n == 0u) return 0;
    if (!d_x || !d_w || !d_out || !(eps >= 0.0f)) return -1;
    hipLaunchKernelGGL(be_rmsnorm_kernel, dim3(1), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_x, d_w, d_out, n, eps);
    return be_dense_launch_check();
}

extern "C" int32_t be_hip_qk_norm_rope_kv_f32(float* d_q, float* d_k, const float* d_v,
                                              const float* d_q_norm, const float* d_k_norm,
                                              float* d_k_cache, float* d_v_cache,
                                              uint32_t n_heads, uint32_t n_kv_heads,
                                              uint32_t head_dim, uint32_t rope_dims, uint32_t pos,
                                              float rope_freq_base, float eps,
                                              void* hip_stream) {
    if (n_heads == 0u && n_kv_heads == 0u) return 0;
    if (head_dim == 0u || (rope_dims & 1u) != 0u || rope_dims > head_dim) return -1;
    if (!(rope_freq_base > 0.0f) || !isfinite(rope_freq_base) || !(eps >= 0.0f)) return -1;
    if (n_heads != 0u && !d_q) return -1;
    if (n_kv_heads != 0u && (!d_k || !d_v || !d_k_cache || !d_v_cache)) return -1;
    if (static_cast<uint64_t>(n_heads) + n_kv_heads > 0x7FFFFFFFull) return -1;
    const double neg_log_base_over_half =
        rope_dims ? -2.0 * log(static_cast<double>(rope_freq_base)) / rope_dims : 0.0;
    hipLaunchKernelGGL(be_qk_norm_rope_kv_kernel, dim3(n_heads + n_kv_heads), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_q, d_k, d_v, d_q_norm, d_k_norm,
                       d_k_cache, d_v_cache, n_heads, n_kv_heads, head_dim, rope_dims, pos,
                       neg_log_base_over_half, eps);
    return be_dense_launch_check();
}

extern "C" int32_t be_hip_sdpa_decode_f32(const float* d_q, const float* d_k_cache,
                                          const float* d_v_cache, float* d_out, uint32_t n_heads,
                                          uint32_t n_kv_heads, uint32_t head_dim,
                                          uint32_t seq_len, float scale, void* hip_stream) {
    if (n_heads == 0u) return 0;
    if (!d_q || !d_k_cache || !d_v_cache || !d_out) return -1;
    if (n_kv_heads == 0u || n_heads % n_kv_heads != 0u) return -1;
    if (head_dim == 0u || head_dim > BE_HIP_SDPA_MAX_HEAD_DIM || seq_len == 0u) return -1;
    if (!isfinite(scale)) return -1;
    hipLaunchKernelGGL(be_sdpa_decode_kernel, dim3(n_heads), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_q, d_k_cache, d_v_cache, d_out,
                       n_heads, n_kv_heads, head_dim, seq_len, scale);
    return be_dense_launch_check();
}

extern "C" int32_t be_hip_swiglu_f32(const float* d_gate, const float* d_up, float* d_out,
                                     uint32_t n, void* hip_stream) {
    if (n == 0u) return 0;
    if (!d_gate || !d_up || !d_out) return -1;
    hipLaunchKernelGGL(be_swiglu_kernel, dim3(be_dense_grid(n)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_gate, d_up, d_out, n);
    return be_dense_launch_check();
}

extern "C" int32_t be_hip_add_f32(float* d_dst, const float* d_src, uint32_t n, void* hip_stream) {
    if (n == 0u) return 0;
    if (!d_dst || !d_src) return -1;
    hipLaunchKernelGGL(be_add_kernel, dim3(be_dense_grid(n)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_dst, d_src, n);
    return be_dense_launch_check();
}

extern "C" int32_t be_hip_argmax_f32(const float* d_logits, uint32_t n, float* d_scratch_val,
                                     int32_t* d_scratch_idx, int32_t* d_out_idx,
                                     void* hip_stream) {
    if (!d_logits || !d_scratch_val || !d_scratch_idx || !d_out_idx) return -1;
    if (n == 0u || n > 0x7FFFFFFFu) return -1;
    // ~8 elements per thread before splitting further; at most 64 workgroups.
    uint32_t splits = (n + kThreads * 8u - 1u) / (kThreads * 8u);
    if (splits > BE_HIP_ARGMAX_MAX_SPLITS) splits = BE_HIP_ARGMAX_MAX_SPLITS;
    const hipStream_t s = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(be_argmax_stage1_kernel, dim3(splits), dim3(kThreads), 0, s, d_logits, n,
                       d_scratch_val, d_scratch_idx);
    if (be_dense_launch_check() != 0) return -3;
    hipLaunchKernelGGL(be_argmax_stage2_kernel, dim3(1), dim3(kWave), 0, s, d_scratch_val,
                       d_scratch_idx, splits, d_out_idx);
    return be_dense_launch_check();
}

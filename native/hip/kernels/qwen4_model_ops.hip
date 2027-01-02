// BloodEngine HIP backend: Qwen4 single-token model operators for gfx90a (wave64).
// Licensed under the MIT License.
#include <hip/hip_runtime.h>

#include <math.h>
#include <stddef.h>

#include "qwen4_model_ops.h"

namespace {

constexpr uint32_t kWave = 64;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kMaxBlocks = 4096;
constexpr size_t kMaxFloats = SIZE_MAX / sizeof(float);

uint32_t element_grid(size_t count) {
    const size_t blocks = (count + kThreads - 1) / kThreads;
    return static_cast<uint32_t>(blocks < kMaxBlocks ? blocks : kMaxBlocks);
}

int32_t launch_status() { return hipGetLastError() == hipSuccess ? 0 : -3; }

__global__ __launch_bounds__(kThreads) void tile_embed_kernel(
    const float* __restrict__ x, float* __restrict__ h, uint32_t D, size_t count) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x; i < count;
         i += gridDim.x * kThreads) {
        h[i] = x[i % D];
    }
}

__global__ __launch_bounds__(kThreads) void split_q_gate_kernel(
    const float* __restrict__ q_proj, float* __restrict__ q, float* __restrict__ gate,
    uint32_t head_dim, size_t count) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x; i < count;
         i += gridDim.x * kThreads) {
        const size_t offset = i + (i / head_dim) * head_dim;
        q[i] = q_proj[offset];
        gate[i] = q_proj[offset + head_dim];
    }
}

// Broadcast the four wave sums to the block. The second barrier protects LDS reuse.
__device__ __forceinline__ float block_sum(float value, float* wave_sums) {
#pragma unroll
    for (int delta = kWave / 2; delta > 0; delta >>= 1) {
        value += __shfl_down(value, delta, kWave);
    }
    const uint32_t thread = threadIdx.x;
    if (thread % kWave == 0) wave_sums[thread / kWave] = value;
    __syncthreads();
    const float sum = (wave_sums[0] + wave_sums[1]) + (wave_sums[2] + wave_sums[3]);
    __syncthreads();
    return sum;
}

__global__ __launch_bounds__(kThreads) void ple_apply_kernel(
    const float* __restrict__ e_kv_k, const float* __restrict__ e_v, float* __restrict__ h,
    const float* __restrict__ norm_key, const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv, const float* __restrict__ conv_w,
    float* __restrict__ conv_st, uint32_t D, size_t channels, uint32_t conv_k,
    uint32_t dilation, float eps, float uo) {
    __shared__ float wave_sums[kThreads / kWave];
    const size_t woff = static_cast<size_t>(blockIdx.x) * D;
    const float width = static_cast<float>(D);

    float sk = 0.0f;
    float sq = 0.0f;
    float sv = 0.0f;
    for (size_t d = threadIdx.x; d < D; d += kThreads) {
        const float k = e_kv_k[woff + d];
        const float q = h[woff + d];
        const float v = e_v[d];
        sk = fmaf(k, k, sk);
        sq = fmaf(q, q, sq);
        sv = fmaf(v, v, sv);
    }
    const float inv_k = rsqrtf(block_sum(sk, wave_sums) / width + eps);
    const float inv_q = rsqrtf(block_sum(sq, wave_sums) / width + eps);
    const float mean_v2 = block_sum(sv, wave_sums) / width;

    float dot = 0.0f;
    for (size_t d = threadIdx.x; d < D; d += kThreads) {
        const size_t ch = woff + d;
        const float key = e_kv_k[ch] * inv_k * (norm_key[ch] + uo);
        const float query = h[ch] * inv_q * (norm_query[ch] + uo);
        dot = fmaf(key, query, dot);
    }
    const float a = block_sum(dot, wave_sums) * rsqrtf(width);
    const float sa = a == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(a), 1e-6f)), a);
    const float gate = 1.0f / (1.0f + expf(-sa));
    const float inv_vc = rsqrtf(gate * gate * mean_v2 + eps);

    const uint32_t newest = conv_k - 1;
    const size_t hist_len = static_cast<size_t>(newest) * dilation;
    const size_t tap_stride = static_cast<size_t>(dilation) * channels;
    for (size_t d = threadIdx.x; d < D; d += kThreads) {
        const size_t ch = woff + d;
        const float gd = gate * e_v[d];
        const float ud = gd * inv_vc * (norm_conv[ch] + uo);
        const float* cw = conv_w + ch * conv_k;
        float cacc = ud * cw[newest];
        for (uint32_t k = 0; k < newest; ++k) {
            cacc = fmaf(conv_st[k * tap_stride + ch], cw[k], cacc);
        }
        if (hist_len != 0) {
            for (size_t row = 1; row < hist_len; ++row) {
                conv_st[(row - 1) * channels + ch] = conv_st[row * channels + ch];
            }
            conv_st[(hist_len - 1) * channels + ch] = ud;
        }
        h[ch] += gd + cacc / (1.0f + expf(-cacc));
    }
}

}  // namespace

extern "C" int32_t be_hip_tile_embed_f32(const float* d_x, float* d_h, uint32_t D,
                                         uint32_t hc_count, void* hip_stream) {
    if (D == 0 || hc_count == 0) return 0;
    const size_t count = static_cast<size_t>(D) * hc_count;
    if (!d_x || !d_h || count > kMaxFloats) return -1;
    hipLaunchKernelGGL(tile_embed_kernel, dim3(element_grid(count)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_x, d_h, D, count);
    return launch_status();
}

extern "C" int32_t be_hip_split_q_gate_f32(const float* d_q_proj, float* d_q, float* d_gate,
                                           uint32_t n_heads, uint32_t head_dim, void* hip_stream) {
    if (n_heads == 0 || head_dim == 0) return 0;
    const size_t count = static_cast<size_t>(n_heads) * head_dim;
    if (!d_q_proj || !d_q || !d_gate || count > kMaxFloats / 2) return -1;
    hipLaunchKernelGGL(split_q_gate_kernel, dim3(element_grid(count)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_q_proj, d_q, d_gate, head_dim, count);
    return launch_status();
}

extern "C" int32_t be_hip_ple_apply_f32(
    const float* d_e_kv_k, const float* d_e_v, float* d_h, const float* d_norm_key,
    const float* d_norm_query, const float* d_norm_conv, const float* d_conv_w, float* d_conv_st,
    uint32_t D, uint32_t hc_count, uint32_t conv_k, uint32_t dilation, float eps,
    uint32_t unit_offset, void* hip_stream) {
    if (D == 0 || hc_count == 0) return 0;
    if (conv_k == 0 || conv_k > 8 || dilation == 0) return -1;
    if (!d_e_kv_k || !d_e_v || !d_h || !d_norm_key || !d_norm_query || !d_norm_conv ||
        !d_conv_w || (conv_k > 1 && !d_conv_st)) return -1;
    const size_t channels = static_cast<size_t>(D) * hc_count;
    const size_t hist_len = static_cast<size_t>(conv_k - 1) * dilation;
    if (channels > kMaxFloats / conv_k || hist_len > kMaxFloats / channels) return -1;
    hipLaunchKernelGGL(ple_apply_kernel, dim3(hc_count), dim3(kThreads), 0,
                       static_cast<hipStream_t>(hip_stream), d_e_kv_k, d_e_v, d_h, d_norm_key,
                       d_norm_query, d_norm_conv, d_conv_w, d_conv_st, D, channels, conv_k,
                       dilation, eps, unit_offset ? 1.0f : 0.0f);
    return launch_status();
}

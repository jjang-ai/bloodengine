// BloodEngine HIP backend: Q8_0 GEMV for wave32 RDNA (gfx1201, Radeon AI PRO R9700 / RX 9070 XT).
// Licensed under the MIT License.

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

constexpr uint32_t kWave = 32u;
constexpr uint32_t kLaneWeights = 8u;               // weights per lane per step
constexpr uint32_t kStep = kWave * kLaneWeights;    // 256 weights per wave step
constexpr uint32_t kBlockBytes = 34u;               // fp16 scale + 32 int8
constexpr uint32_t kRowsPerBlock = 4u;              // waves per workgroup

__device__ __forceinline__ float be_f16_to_f32(uint16_t h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

__device__ __forceinline__ float be_wave_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ void be_load8_i8(const uint8_t* p, float* out) {
    uint32_t w0 = 0u, w1 = 0u;
    __builtin_memcpy(&w0, p, 4);
    __builtin_memcpy(&w1, p + 4, 4);
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        out[j] = static_cast<float>(static_cast<int8_t>((w0 >> (8u * j)) & 0xFFu));
        out[4u + j] = static_cast<float>(static_cast<int8_t>((w1 >> (8u * j)) & 0xFFu));
    }
}

__device__ __forceinline__ float be_dot8_masked(const uint8_t* q, const float* __restrict__ x,
                                                uint32_t col0, uint32_t K) {
    float acc = 0.0f;
    for (uint32_t j = 0u; j < kLaneWeights; ++j) {
        const uint32_t col = col0 + j;
        if (col < K) {
            const float w = static_cast<float>(static_cast<int8_t>(q[j]));
            acc = fmaf(w, x[col], acc);
        }
    }
    return acc;
}

__global__ void be_q8_0_gemv_wave32_kernel(const uint8_t* __restrict__ w,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           uint32_t N, uint32_t K, uint32_t nblocks) {
    const uint32_t row = blockIdx.x * kRowsPerBlock + threadIdx.x / kWave;
    const uint32_t lane = threadIdx.x % kWave;
    if (row >= N) {
        return;
    }

    const uint8_t* row_w = w + static_cast<uint64_t>(row) * nblocks * kBlockBytes;
    float acc = 0.0f;

    for (uint32_t step0 = 0u; step0 < K; step0 += kStep) {
        const uint32_t col0 = step0 + lane * kLaneWeights;
        if (col0 >= K) {
            break;
        }
        const uint32_t blk = step0 / 32u + lane / 4u;
        const uint8_t* block = row_w + static_cast<uint64_t>(blk) * kBlockBytes;
        const float d = be_f16_to_f32(block[0] | (static_cast<uint16_t>(block[1]) << 8));
        const uint8_t* q = block + 2u + (lane % 4u) * kLaneWeights;

        if (col0 + kLaneWeights <= K) {
            float wf[kLaneWeights];
            be_load8_i8(q, wf);
            const float4 xv0 = *reinterpret_cast<const float4*>(x + col0);
            const float4 xv1 = *reinterpret_cast<const float4*>(x + col0 + 4u);
            acc = fmaf(d * wf[0], xv0.x, acc);
            acc = fmaf(d * wf[1], xv0.y, acc);
            acc = fmaf(d * wf[2], xv0.z, acc);
            acc = fmaf(d * wf[3], xv0.w, acc);
            acc = fmaf(d * wf[4], xv1.x, acc);
            acc = fmaf(d * wf[5], xv1.y, acc);
            acc = fmaf(d * wf[6], xv1.z, acc);
            acc = fmaf(d * wf[7], xv1.w, acc);
        } else {
            acc = fmaf(d, be_dot8_masked(q, x, col0, K), acc);
        }
    }

    acc = be_wave_sum(acc);
    if (lane == 0u) {
        y[row] = acc;
    }
}

}  // namespace

extern "C" int32_t be_hip_gemv_q8_0_wave32_packed_f32(const void* d_w, const float* d_x,
                                                      float* d_y, uint32_t N, uint32_t K,
                                                      void* hip_stream) {
    if (N == 0u || K == 0u) {
        return 0;
    }
    if (!d_w || !d_x || !d_y) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) {
        return -2;
    }
    const uint32_t nblocks = (K + 31u) / 32u;
    const uint32_t grid = (N + kRowsPerBlock - 1u) / kRowsPerBlock;
    const hipStream_t s = static_cast<hipStream_t>(hip_stream);
    hipLaunchKernelGGL(be_q8_0_gemv_wave32_kernel, dim3(grid), dim3(kWave * kRowsPerBlock), 0, s,
                       reinterpret_cast<const uint8_t*>(d_w), d_x, d_y, N, K, nblocks);
    return hipGetLastError() == hipSuccess ? 0 : -3;
}

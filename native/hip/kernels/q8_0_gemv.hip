// BloodEngine HIP backend: Q8_0 GEMV kernels for CDNA2 (gfx90a, wave64).
// Licensed under the MIT License.
//
// Each wave64 owns MR consecutive output rows (MR = 1, 4 or 8) and walks K in 1024-weight
// steps: lane l owns 16 consecutive weights, i.e. half of Q8_0 block (l >> 1). The 64 B x
// slice is loaded once per step and shared by all MR rows. Zero LDS, zero barriers.
//
// Hot loop uses a bias trick: q = ub - 128 with ub = q ^ 0x80 in [0, 255], so
//   sum(q * x) = sum(ub * x) - 128 * sum(x)
// which lets gfx90a convert with v_cvt_f32_ubyte{0..3} and accumulate with v_pk_fma_f32.
// The final partial chunk (col < K masking) uses the exact signed-byte path.
#include <hip/hip_runtime.h>

#include "q8_0_gemv.h"

namespace {

constexpr uint32_t kWave = 64u;
constexpr uint32_t kChunk = kWave * 16u;  // 1024 weights per wave step

__device__ __forceinline__ float be_dev_h2f(uint16_t h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

__device__ __forceinline__ float be_dot16_full(const int4 q, const float* __restrict__ xp) {
    const float4* x4 = reinterpret_cast<const float4*>(xp);
    const int32_t w[4] = {q.x, q.y, q.z, q.w};
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 xv = x4[i];
        const uint32_t u = static_cast<uint32_t>(w[i]);
        acc = fmaf(static_cast<float>(static_cast<int8_t>(u & 0xFFu)), xv.x, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)), xv.y, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)), xv.z, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>(u >> 24)), xv.w, acc);
    }
    return acc;
}

__device__ __forceinline__ float be_dot16_masked(const int4 q, const float* __restrict__ x,
                                                 uint32_t col0, uint32_t K) {
    const int32_t w[4] = {q.x, q.y, q.z, q.w};
    float acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        const uint32_t col = col0 + j;
        if (col < K) {
            const uint32_t u = static_cast<uint32_t>(w[j >> 2]);
            const float wv = static_cast<float>(static_cast<int8_t>((u >> (8u * (j & 3u))) & 0xFFu));
            acc = fmaf(wv, x[col], acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float be_wave_sum(float v) {
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) v += __shfl_down(v, off, 64);
    return v;
}

typedef float f32x2 __attribute__((ext_vector_type(2)));

// 16 x values of one lane for the current K-step plus their -128 * sum (shared by all rows).
struct BeXTile {
    float4 x0, x1, x2, x3;
    float bias;
};

__device__ __forceinline__ BeXTile be_load_xtile(const float* __restrict__ xp) {
    const float4* x4 = reinterpret_cast<const float4*>(xp);
    BeXTile t;
    t.x0 = x4[0];
    t.x1 = x4[1];
    t.x2 = x4[2];
    t.x3 = x4[3];
    const float s = ((t.x0.x + t.x0.y) + (t.x0.z + t.x0.w)) + ((t.x1.x + t.x1.y) + (t.x1.z + t.x1.w)) +
                    ((t.x2.x + t.x2.y) + (t.x2.z + t.x2.w)) + ((t.x3.x + t.x3.y) + (t.x3.z + t.x3.w));
    t.bias = -128.0f * s;
    return t;
}

__device__ __forceinline__ f32x2 be_pk_dot4_biased(uint32_t u, float4 xv, f32x2 acc) {
    const uint32_t ub = u ^ 0x80808080u;
    const f32x2 w0 = {static_cast<float>(ub & 0xFFu), static_cast<float>((ub >> 8) & 0xFFu)};
    const f32x2 w1 = {static_cast<float>((ub >> 16) & 0xFFu), static_cast<float>(ub >> 24)};
    const f32x2 xa = {xv.x, xv.y};
    const f32x2 xb = {xv.z, xv.w};
    acc = __builtin_elementwise_fma(w0, xa, acc);
    acc = __builtin_elementwise_fma(w1, xb, acc);
    return acc;
}

// sum_j q_j * x_j for 16 full weights, via the unsigned-byte bias trick.
__device__ __forceinline__ float be_dot16_biased(const int4 q, const BeXTile& t) {
    f32x2 acc = {0.0f, 0.0f};
    acc = be_pk_dot4_biased(static_cast<uint32_t>(q.x), t.x0, acc);
    acc = be_pk_dot4_biased(static_cast<uint32_t>(q.y), t.x1, acc);
    acc = be_pk_dot4_biased(static_cast<uint32_t>(q.z), t.x2, acc);
    acc = be_pk_dot4_biased(static_cast<uint32_t>(q.w), t.x3, acc);
    return (acc.x + acc.y) + t.bias;
}

__device__ __forceinline__ int4 be_load16_unaligned(const uint8_t* p) {
    uint32_t w[4];
    __builtin_memcpy(w, p, 16);
    return make_int4(static_cast<int32_t>(w[0]), static_cast<int32_t>(w[1]),
                     static_cast<int32_t>(w[2]), static_cast<int32_t>(w[3]));
}

// Row-layout accessors. `row` pointers are wave-uniform; `blk` is the lane's Q8_0 block index.
struct BeSoaRow {
    const int8_t* __restrict__ q;
    const uint16_t* __restrict__ s;
    __device__ __forceinline__ int4 load_q(uint32_t col0, uint32_t /*blk*/, uint32_t /*half*/) const {
        return *reinterpret_cast<const int4*>(q + col0);
    }
    __device__ __forceinline__ float load_s(uint32_t blk) const { return be_dev_h2f(s[blk]); }
};

struct BePackedRow {
    const uint8_t* __restrict__ w;
    __device__ __forceinline__ int4 load_q(uint32_t /*col0*/, uint32_t blk, uint32_t half) const {
        return be_load16_unaligned(w + static_cast<size_t>(blk) * BE_Q8_0_BLOCK_BYTES + 2u + half);
    }
    __device__ __forceinline__ float load_s(uint32_t blk) const {
        uint16_t dh;
        __builtin_memcpy(&dh, w + static_cast<size_t>(blk) * BE_Q8_0_BLOCK_BYTES, 2);
        return be_dev_h2f(dh);
    }
};

template <uint32_t MR, typename RowT>
__device__ __forceinline__ void be_gemv_rows(const RowT (&rows)[MR], const float* __restrict__ x,
                                             float* __restrict__ y, uint32_t row0, uint32_t N,
                                             uint32_t K, uint32_t lane) {
    const uint32_t nb = (K + 31u) / 32u;
    const uint32_t lane_off = lane * 16u;
    const uint32_t lane_blk = lane >> 1;
    const uint32_t lane_half = (lane & 1u) * 16u;

    float sum[MR];
#pragma unroll
    for (uint32_t r = 0; r < MR; ++r) sum[r] = 0.0f;

    uint32_t base = 0;
    const uint32_t full_end = K & ~(kChunk - 1u);
    if (base < full_end) {
        // Software pipeline: weights/scales for row 0 of the next step are in flight while the
        // current step converts + FMAs; rows 1..MR-1 are issued one row ahead of their use.
        int4 q_cur = rows[0].load_q(lane_off, lane_blk, lane_half);
        float s_cur = rows[0].load_s(lane_blk);
        for (;;) {
            const uint32_t col0 = base + lane_off;
            const uint32_t blk = (base >> 5) + lane_blk;
            const BeXTile t = be_load_xtile(x + col0);
            const uint32_t next = base + kChunk;
            const bool more = next < full_end;
#pragma unroll
            for (uint32_t r = 0; r < MR; ++r) {
                int4 q_next;
                float s_next;
                if (r + 1u < MR) {
                    q_next = rows[r + 1u].load_q(col0, blk, lane_half);
                    s_next = rows[r + 1u].load_s(blk);
                } else {
                    // Branch-free prefetch (re-reads the current step on the last iteration) so
                    // the vmcnt counters stay exact and no s_waitcnt vmcnt(0) is forced.
                    const uint32_t pf = more ? next : base;
                    const uint32_t nblk = (pf >> 5) + lane_blk;
                    q_next = rows[0].load_q(pf + lane_off, nblk, lane_half);
                    s_next = rows[0].load_s(nblk);
                }
                sum[r] = fmaf(s_cur, be_dot16_biased(q_cur, t), sum[r]);
                q_cur = q_next;
                s_cur = s_next;
            }
            base = next;
            if (!more) break;
        }
    }
    if (base < K) {
        const uint32_t bi = (base >> 5) + lane_blk;
        if (bi < nb) {
            const uint32_t col0 = base + lane_off;
#pragma unroll
            for (uint32_t r = 0; r < MR; ++r) {
                const int4 q = rows[r].load_q(col0, bi, lane_half);
                const float s = rows[r].load_s(bi);
                const float d = (col0 + 16u <= K) ? be_dot16_full(q, x + col0)
                                                  : be_dot16_masked(q, x, col0, K);
                sum[r] = fmaf(s, d, sum[r]);
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0; r < MR; ++r) {
        const float v = be_wave_sum(sum[r]);
        if (lane == 0 && row0 + r < N) y[row0 + r] = v;
    }
}

template <uint32_t MR>
struct BeGemvCfg {
    static constexpr uint32_t kWaves = MR == 1u ? 4u : 2u;
    static constexpr uint32_t kThreads = kWave * kWaves;
    static constexpr uint32_t kRows = kWaves * MR;
};

// First row of this wave; wave-uniform (forced to SGPR so row bases live in scalar registers).
template <uint32_t MR>
__device__ __forceinline__ uint32_t be_wave_row0() {
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
    return blockIdx.x * BeGemvCfg<MR>::kRows + wave * MR;
}

template <uint32_t MR>
__global__ __launch_bounds__(BeGemvCfg<MR>::kThreads) __attribute__((amdgpu_waves_per_eu(4)))
void be_q8_0_gemv_soa_kernel(const int8_t* __restrict__ qs, const uint16_t* __restrict__ scales,
                             const float* __restrict__ x, float* __restrict__ y, uint32_t N,
                             uint32_t K) {
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t row0 = be_wave_row0<MR>();
    if (row0 >= N) return;
    const uint32_t nb = (K + 31u) / 32u;
    BeSoaRow rows[MR];
#pragma unroll
    for (uint32_t r = 0; r < MR; ++r) {
        const uint32_t rr = min(row0 + r, N - 1u);  // clamp tail rows; their stores are masked
        rows[r].q = qs + static_cast<size_t>(rr) * nb * 32u;
        rows[r].s = scales + static_cast<size_t>(rr) * nb;
    }
    be_gemv_rows<MR>(rows, x, y, row0, N, K, lane);
}

template <uint32_t MR>
__global__ __launch_bounds__(BeGemvCfg<MR>::kThreads) __attribute__((amdgpu_waves_per_eu(4)))
void be_q8_0_gemv_packed_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                float* __restrict__ y, uint32_t N, uint32_t K) {
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t row0 = be_wave_row0<MR>();
    if (row0 >= N) return;
    const uint32_t nb = (K + 31u) / 32u;
    BePackedRow rows[MR];
#pragma unroll
    for (uint32_t r = 0; r < MR; ++r) {
        const uint32_t rr = min(row0 + r, N - 1u);
        rows[r].w = w + static_cast<size_t>(rr) * nb * BE_Q8_0_BLOCK_BYTES;
    }
    be_gemv_rows<MR>(rows, x, y, row0, N, K, lane);
}

int32_t be_q8_launch_check() {
    return hipGetLastError() == hipSuccess ? 0 : -3;
}

// Rows per wave: MR=1 keeps small N spread across CUs; MR=4/8 share each x slice across rows.
uint32_t be_q8_pick_mr(uint32_t N) { return N < 512u ? 1u : (N < 8192u ? 4u : 8u); }

template <uint32_t MR>
dim3 be_q8_grid(uint32_t N) {
    return dim3((N + BeGemvCfg<MR>::kRows - 1u) / BeGemvCfg<MR>::kRows);
}

template <uint32_t MR>
void be_q8_launch_packed(const uint8_t* w, const float* x, float* y, uint32_t N, uint32_t K,
                         hipStream_t s) {
    hipLaunchKernelGGL(be_q8_0_gemv_packed_kernel<MR>, be_q8_grid<MR>(N),
                       dim3(BeGemvCfg<MR>::kThreads), 0, s, w, x, y, N, K);
}

template <uint32_t MR>
void be_q8_launch_soa(const int8_t* qs, const uint16_t* sc, const float* x, float* y, uint32_t N,
                      uint32_t K, hipStream_t s) {
    hipLaunchKernelGGL(be_q8_0_gemv_soa_kernel<MR>, be_q8_grid<MR>(N),
                       dim3(BeGemvCfg<MR>::kThreads), 0, s, qs, sc, x, y, N, K);
}

}  // namespace

extern "C" int32_t be_hip_gemv_q8_0_packed_f32(const be_q8_0_block_t* d_w, const float* d_x,
                                               float* d_y, uint32_t N, uint32_t K,
                                               void* hip_stream) {
    if (N == 0u || K == 0u) return 0;
    if (!d_w || !d_x || !d_y) return -1;
    if ((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) return -2;
    const uint8_t* w = reinterpret_cast<const uint8_t*>(d_w);
    const hipStream_t s = static_cast<hipStream_t>(hip_stream);
    switch (be_q8_pick_mr(N)) {
        case 1u: be_q8_launch_packed<1>(w, d_x, d_y, N, K, s); break;
        case 4u: be_q8_launch_packed<4>(w, d_x, d_y, N, K, s); break;
        default: be_q8_launch_packed<8>(w, d_x, d_y, N, K, s); break;
    }
    return be_q8_launch_check();
}

extern "C" int32_t be_hip_gemv_q8_0_soa_f32(const int8_t* d_qs, const uint16_t* d_scales,
                                            const float* d_x, float* d_y, uint32_t N, uint32_t K,
                                            void* hip_stream) {
    if (N == 0u || K == 0u) return 0;
    if (!d_qs || !d_scales || !d_x || !d_y) return -1;
    if (((reinterpret_cast<uintptr_t>(d_x) | reinterpret_cast<uintptr_t>(d_qs)) & 15u) != 0u) return -2;
    const hipStream_t s = static_cast<hipStream_t>(hip_stream);
    switch (be_q8_pick_mr(N)) {
        case 1u: be_q8_launch_soa<1>(d_qs, d_scales, d_x, d_y, N, K, s); break;
        case 4u: be_q8_launch_soa<4>(d_qs, d_scales, d_x, d_y, N, K, s); break;
        default: be_q8_launch_soa<8>(d_qs, d_scales, d_x, d_y, N, K, s); break;
    }
    return be_q8_launch_check();
}

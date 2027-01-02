"""Dense NVFP4 and MXFP4: run the DP4A kernel for 1 to 16 rows on the CPU against a plain product."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

cuda = Path(__file__).resolve().parents[1]
text = (cuda / "spark/spark_exl3_gguf.cuh").read_text()


def part(start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


KERNELS = (
    part("static __device__ __forceinline__ void gguf_warp_quant_g32_store(", "inline cudaError_t launch_gguf_quant_x_q8_g32(")
    + part("static __device__ __forceinline__ int gguf_dp4a_4(", "\n}\n") + "\n}\n"
    + part("static __device__ __forceinline__ int32_t gguf_mxfp4_lut4(", "/* Expand 4 high bits")
    + part("template <int MB>\nstruct GgufB32Smem {", "template <int MB>\nstruct GgufB32MinSmem")
    + part("template <int MB>\nstatic __device__ __forceinline__ void gguf_b32_zero_unused(", "template <int MB>\nstatic __device__ __forceinline__ void gguf_b32_load_smem(")
    + part("template <int MB>\nstatic __device__ __forceinline__ void gguf_b32_load_smem(", "\n}\n") + "\n}\n"
    + part("static __device__ __forceinline__ void fp4_unpack8_i8(", "inline cudaError_t launch_gguf_dp4a_q4_0(")
)

CPP = r"""
#include <algorithm>
#include <barrier>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <type_traits>
#include <vector>
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __align__(n) __attribute__((aligned(n)))
#define __shared__ static
#define BE_PDL_ENTRY()
#define BE_PDL_TAIL() block_end.arrive_and_wait()
using std::min;
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
static int4 make_int4(int a, int b, int c, int d) { return {a, b, c, d}; }
struct dim3 { unsigned x, y; dim3(unsigned a = 1, unsigned b = 1) : x(a), y(b) {} };
static thread_local dim3 blockIdx, threadIdx;
constexpr int T = 256;
static std::barrier<> all(T), block_end(T);
static std::barrier<> warp_bar[8] = {std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
                                     std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32)};
static uint32_t box[T];
static void __syncthreads() { all.arrive_and_wait(); }
template <class V> V __shfl_xor_sync(unsigned, V v, int d) {
    const unsigned t = threadIdx.x; auto& b = warp_bar[t >> 5];
    memcpy(&box[t], &v, 4); b.arrive_and_wait(); memcpy(&v, &box[t ^ d], 4); b.arrive_and_wait();
    return v;
}
static float warp_max_f32(float v) { for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, d)); return v; }
static float warp_sum_f32(float v) { for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d); return v; }
static int warp_sum_i32(int v) { for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d); return v; }
static int __float2int_rn(float f) { return int(std::nearbyintf(f)); }
template <class V> V __ldg(const V* p) { return *p; }
static uint4 ld_stream_u4_l256(const uint4* p, size_t i) { return p[i]; }
static int __dp4a(int a, int b, int c) { for (int i = 0; i < 4; ++i) c += int(int8_t(a >> (8 * i))) * int(int8_t(b >> (8 * i))); return c; }
/* As the PTX manual has it: bits 0 to 2 of each selector pick a byte, bit 3 spreads its sign. */
static uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    const uint64_t v = (uint64_t(b) << 32) | a; uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned k = (s >> (4 * i)) & 15; uint32_t c = uint32_t(v >> (8 * (k & 7))) & 255;
        if (k & 8) c = (c & 128) ? 255 : 0;
        r |= c << (8 * i);
    }
    return r;
}
static float e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7; const float v = e ? std::ldexp(8.0f + m, e - 10) : std::ldexp(float(m), -9);
    return (b & 128) ? -v : v;
}
namespace bloodengine::cuda_math {
static float fp8_e4m3_to_f32(uint8_t b) { return e4m3(b); }
static float decode_ue8m0_f32(uint8_t b) { return std::ldexp(1.0f, int(b) - 127); }
}
using cudaError_t = int; using cudaStream_t = void*;
constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1;
template <class K, class... A> int be_launch_pdl(cudaStream_t, dim3 grid, dim3 block, size_t, bool, K kernel, A... a) {
    assert(block.x == T);
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < T; ++t) pool.emplace_back([=] {
        for (unsigned y = 0; y < grid.y; ++y) for (unsigned x = 0; x < grid.x; ++x) { blockIdx = {x, y}; threadIdx = {t, 0}; kernel(a...); }
    });
    for (auto& t : pool) t.join();
    return 0;
}
""" + KERNELS + r"""
static float e2m1(unsigned q) { static const float v[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; return (q & 8) ? -v[q & 7] : v[q & 7]; }
template <class V> V* aligned(size_t n) { return static_cast<V*>(aligned_alloc(64, (n * sizeof(V) + 63) / 64 * 64)); }
int main() {
    const uint32_t N = 37, K = 1120, gK = K / 32;   /* rows that don't fill a block, groups that don't fill a warp */
    for (bool nv : {true, false}) {
        const uint32_t gs = nv ? 16 : 32; const float mult = nv ? 0.0173f : 9.0f;   /* MXFP4 has no factor */
        auto* w = aligned<uint32_t>(N * K / 8); auto* s = aligned<uint8_t>(N * K / gs);
        srand(5);
        for (uint32_t i = 0; i < N * K / 8; ++i) w[i] = uint32_t(rand()) ^ (uint32_t(rand()) << 9);
        for (uint32_t i = 0; i < N * K / gs; ++i) s[i] = nv ? uint8_t(rand() % 0x78) : uint8_t(118 + rand() % 8);
        auto* x = aligned<float>(16 * K); auto* xq = aligned<int8_t>(16 * K); auto* xs = aligned<float>(16 * gK); auto* xsum = aligned<float>(16 * gK);
        for (uint32_t i = 0; i < 16 * K; ++i) x[i] = (rand() / float(RAND_MAX) - 0.5f) * (1 + i / 32 % 7);
        std::vector<float> one(N);
        for (uint32_t M : {1u, 2u, 4u, 5u, 8u, 11u, 16u}) {
            std::vector<float> y(16 * N, 77.0f);
            be_launch_pdl(nullptr, dim3((gK + 7) / 8, M), dim3(T), 0, true, k_gguf_quant_x_q8_g32, x, xq, xs, xsum, M, K);
            assert(launch_fp4_micro_dp4a(w, s, nv, mult, xq, xs, y.data(), M, N, K) == 0);
            double err = 0, size = 0;
            for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
                double exact = 0, abs = 0, step = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    const size_t at = size_t(n) * K + k;
                    const float sc = nv ? e4m3(s[at / gs]) * mult : std::ldexp(1.0f, int(s[at / gs]) - 127);
                    const double v = e2m1((w[at / 8] >> (4 * (k % 8))) & 15) * sc;
                    exact += v * xs[m * gK + k / 32] * xq[m * K + k]; abs += std::fabs(v * xs[m * gK + k / 32] * xq[m * K + k]);
                    step += v * (x[m * K + k] - xs[m * gK + k / 32] * xq[m * K + k]);
                }
                const float got = y[m * N + n];
                assert(std::fabs(got - exact) <= 1e-6 * abs + 1e-30);      /* the sum itself is exact but for F32 rounding */
                err += step * step; size += (exact + step) * (exact + step);
                if (m == 0) { if (M == 1) one[n] = got; else assert(got == one[n]); }   /* same bits beside any other rows */
            }
            for (uint32_t i = M * N; i < 16 * N; ++i) assert(y[i] == 77.0f);
            if (M == 16) printf("%s: rounding the input to 8 bits moves the result by %.2f%%\n", nv ? "NVFP4" : "MXFP4", 100 * std::sqrt(err / size));
            assert(std::sqrt(err / size) < 0.02);
        }
        assert(launch_fp4_micro_dp4a(w, s, nv, mult, xq, xs, one.data(), 17, N, K) != 0);
        assert(launch_fp4_micro_dp4a(w, s, nv, mult, xq, xs, one.data(), 1, N, K - 16) != 0);
    }
    puts("dense FP4 writing: all right");
}
"""

with TemporaryDirectory() as td:
    src, exe = Path(td, "t.cpp"), Path(td, "t")
    src.write_text(CPP)
    subprocess.run(["g++", "-O2", "-std=c++20", "-pthread", "-w", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)

"""Run Spark's grouped expert kernels on the CPU and check values and alignment."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import cuda_include_dir

code = (Path(__file__).resolve().parents[1] / "spark/spark_fp8_int8_prefill.cuh").read_text()


def cut(start, end="\n}\n"):
    at = code.index(start)
    return code[at:code.index(end, at) + len(end)]


source = r'''
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <cuda_bf16.h>
#undef __shared__
#undef __global__
#undef __device__
#undef __forceinline__
#undef __launch_bounds__
#define __shared__ static
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __ldg(p) (*(p))
#include <pthread.h>
using std::min;
struct Index { uint32_t x, y; };
static thread_local Index threadIdx, blockIdx;
static pthread_barrier_t block, warps[4];
static void __syncthreads() { pthread_barrier_wait(&block); }
static void sync_warp() { pthread_barrier_wait(&warps[threadIdx.x / 32]); }
static float __shfl_xor_sync(unsigned, float v, int mask) {
    static float all[128];
    all[threadIdx.x] = v; sync_warp();
    v = all[threadIdx.x ^ mask]; sync_warp();
    return v;
}
struct PfPdlGuard { PfPdlGuard() {} };
struct __nv_fp8_e4m3 { uint8_t bits; };
enum { MAT_BF16, MAT_BF12, MAT_JANG_AFFINE, MAT_FP4_MICRO, MAT_BLOCK_FP8 };
static uint8_t pack(float v) {
    for (int i = 0; i < 256; ++i) {
        const int e = (i >> 3) & 15, m = i & 7;
        const float x = e ? std::ldexp(1 + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
        if ((i & 127) != 127 && (i & 128 ? -x : x) == v) return i;
    }
    abort();
}
static float unpack(uint8_t i) {
    const int e = (i >> 3) & 15, m = i & 7;
    const float x = e ? std::ldexp(1 + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
    return i & 128 ? -x : x;
}
static uint32_t pf_pack4_fp8(float a, float b, float c, float d) {
    return pack(a) | pack(b) << 8 | pack(c) << 16 | uint32_t(pack(d)) << 24;
}
static uint4 load_u4_l1_noalloc(const uint4* p, size_t i) { return p[i]; }
static uint2 load_u2_l1_noalloc(const uint2* p, size_t i) { return p[i]; }
static uint32_t load_u32_l1_noalloc(const uint32_t* p, size_t i) { return p[i]; }
static void unpack_bf16x8_u4(uint4 raw, float* out) {
    __nv_bfloat16 v[8];
    memcpy(v, &raw, 16);
    for (int i = 0; i < 8; ++i) out[i] = __bfloat162float(v[i]);
}
static void pf_bf12_unpack8_f32(uint32_t, uint32_t, uint32_t, float*) { abort(); }
static float fp8_e4m3_to_f32(uint8_t) { abort(); }
static float decode_ue8m0_f32(uint8_t) { abort(); }
static float decode_e2m1_f32(uint32_t) { abort(); }
static float pf_mlp_act_eval(float gate, float up, uint32_t, float) { return gate + 2 * up; }
// Multiply two 16x32 and 8x32 tiles with the register layout of mma.m16n8k32.
static void mma_m16n8k32_e4m3(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1,
                               uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    static uint8_t all_a[4][16][32], all_b[4][8][32];
    const unsigned w = threadIdx.x / 32, g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
    memcpy(&all_a[w][g][t * 4], &a0, 4); memcpy(&all_a[w][g + 8][t * 4], &a1, 4);
    memcpy(&all_a[w][g][t * 4 + 16], &a2, 4); memcpy(&all_a[w][g + 8][t * 4 + 16], &a3, 4);
    memcpy(&all_b[w][g][t * 4], &b0, 4); memcpy(&all_b[w][g][t * 4 + 16], &b1, 4);
    sync_warp();
    auto dot = [&](int row, int col) {
        float sum = 0;
        for (int k = 0; k < 32; ++k) sum += unpack(all_a[w][row][k]) * unpack(all_b[w][col][k]);
        return sum;
    };
    c0 = dot(g, t * 2); c1 = dot(g, t * 2 + 1); c2 = dot(g + 8, t * 2); c3 = dot(g + 8, t * 2 + 1);
    sync_warp();
}
''' + cut("struct SparkMoeTile16", "};\n") + cut("static __device__ __forceinline__ void pf_unpack_expert_row32_to_fp8(") \
    + cut("__global__ __launch_bounds__(128, 3) void k_fp8pf_moe_tc_gu_swiglu_e4m3(") \
    + cut("__global__ __launch_bounds__(128, 3) void k_fp8pf_moe_tc_down_e4m3(") + r'''
template <class F> static void launch(uint32_t columns, uint32_t tiles, F kernel) {
    for (uint32_t y = 0; y < tiles; ++y) for (uint32_t x = 0; x < columns; ++x) {
        std::vector<std::thread> threads;
        for (uint32_t t = 0; t < 128; ++t)
            threads.emplace_back([=] { threadIdx = {t, 0}; blockIdx = {x, y}; kernel(); });
        for (auto& thread : threads) thread.join();
    }
}
int main() {
    pthread_barrier_init(&block, nullptr, 128);
    for (auto& warp : warps) pthread_barrier_init(&warp, nullptr, 32);
    constexpr uint32_t M = 17, K = 2, E = 3, H = 64, I = 96, P = M * K;
    // Weights of one and minus one survive the FP8 conversion exactly.
    auto sign = [](uint32_t a, uint32_t b) { return (a * 137 + b * 31 + a * b) % 7 < 3 ? -1.f : 1.f; };
    alignas(16) static __nv_bfloat16 gate[E][I * H], up[E][I * H], down[E][H * I];
    const void *gates[E], *ups[E], *downs[E];
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t i = 0; i < I * H; ++i) {
            gate[e][i] = __float2bfloat16(sign(i / H + e, i % H));
            up[e][i] = __float2bfloat16(sign(i / H + 5, i % H + e));
            down[e][i] = __float2bfloat16(sign(i / I + e, i % I + 3));
        }
        gates[e] = gate[e]; ups[e] = up[e]; downs[e] = down[e];
    }
    alignas(16) static __nv_fp8_e4m3 x[M * H], mid_q[P * I];
    float sx[M], smid[P], route[P];
    for (uint32_t i = 0; i < M * H; ++i) x[i].bits = pack(sign(i / H, i % H + 11));
    for (uint32_t i = 0; i < P * I; ++i) mid_q[i].bits = pack(sign(i / I + 7, i % I));
    for (uint32_t m = 0; m < M; ++m) sx[m] = 1.f + m;
    // Expert 0 gets every token, so it needs a full tile and a tile of one. The rest share the others.
    std::vector<int32_t> sorted; std::vector<SparkMoeTile16> tiles;
    auto expert = [](uint32_t pair) { return pair % 2 ? 1 + pair / 2 % 2 : 0; };
    for (uint32_t e = 0; e < E; ++e) {
        const size_t first = sorted.size();
        for (uint32_t p = 0; p < P; ++p) if (expert(p) == e) sorted.push_back(p);
        for (size_t at = first; at < sorted.size(); at += 16)
            tiles.push_back({int(e), int(at), int(min<size_t>(16, sorted.size() - at)), 0});
    }
    for (uint32_t p = 0; p < P; ++p) { smid[p] = 1 + p % 3; route[p] = p % 2 ? 0.25f : 0.75f; }
    const uint32_t count = tiles.size();
    std::vector<float> mid(P * I, NAN), out(P * H, NAN);
    launch(I / 32, count, [&] {
        k_fp8pf_moe_tc_gu_swiglu_e4m3(x, sx, sorted.data(), tiles.data(), &count, gates, ups,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            mid.data(), K, I, H, MAT_BF16, 0, 0, 0, 0, 0);
    });
    launch(H / 32, count, [&] {
        k_fp8pf_moe_tc_down_e4m3(mid_q, smid, route, sorted.data(), tiles.data(), &count, downs,
            nullptr, nullptr, nullptr, nullptr, out.data(), H, I, MAT_BF16, 0, 0, 0);
    });
    for (uint32_t p = 0; p < P; ++p) {
        const uint32_t e = expert(p), m = p / K;
        for (uint32_t i = 0; i < I; ++i) {
            float want = 0;
            for (uint32_t h = 0; h < H; ++h)
                want += unpack(x[m * H + h].bits) * (__bfloat162float(gate[e][i * H + h]) + 2 * __bfloat162float(up[e][i * H + h]));
            if (std::abs(mid[p * I + i] - want * sx[m]) > 0.01f) { printf("middle %u,%u: %g, not %g\n", p, i, mid[p * I + i], want * sx[m]); return 1; }
        }
        for (uint32_t h = 0; h < H; ++h) {
            float want = 0;
            for (uint32_t i = 0; i < I; ++i) want += unpack(mid_q[p * I + i].bits) * __bfloat162float(down[e][h * I + i]);
            want *= smid[p] * route[p];
            if (std::abs(out[p * H + h] - want) > 0.01f) { printf("output %u,%u: %g, not %g\n", p, h, out[p * H + h], want); return 1; }
        }
    }
}
'''
with TemporaryDirectory() as directory:
    tmp = Path(directory)
    (tmp / "moe.cpp").write_text(source)
    # The GPU traps on a misaligned 8-byte write. The sanitizer does the same here.
    subprocess.run(["c++", "-std=c++17", "-O1", "-fsanitize=alignment", "-fno-sanitize-recover=all", "-pthread",
                    "-I" + str(cuda_include_dir()), tmp / "moe.cpp", "-o", tmp / "moe"], check=True)
    subprocess.run([tmp / "moe"], check=True)

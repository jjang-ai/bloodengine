"""The 4-bit copy of DeepSeek's dense weights: run the builder and the kernels that read it on the CPU, against plain sums."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

text = (Path(__file__).resolve().parents[1] / "spark" / "spark_ds41.cuh").read_text()


def part(start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


CODE = (part("__device__ __forceinline__ float ds41_mxfp8_dot16_bf16(", "/* Dense weights of the kernels below")
        + part("/* Dense weights of the kernels below", "/* 8c. 1-Launch")
        + part("/* 8d. Fused Shared-Expert", "/* Direct GPU unpack of packed Engram"))

HEAD = r"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
using std::max; using std::min;
#define __global__ static
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __ldg(p) (*(p))
#define DS41_PDL_ENTRY()
#define DS41_PDL_TAIL()
template <class T> T bits(const void* p) { T t; memcpy(&t, p, sizeof t); return t; }
struct uint2 { uint32_t x, y; }; struct uint4 { uint32_t x, y, z, w; }; struct float2 { float x, y; };
static uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }
static float __uint_as_float(uint32_t u) { return bits<float>(&u); }
static uint32_t __float_as_uint(float f) { return bits<uint32_t>(&f); }
struct __nv_bfloat16 { uint16_t x; }; struct __nv_bfloat162 { __nv_bfloat16 x, y; };
static float __bfloat162float(__nv_bfloat16 v) { return __uint_as_float(uint32_t(v.x) << 16); }
static __nv_bfloat16 __float2bfloat16(float f) {
    const uint32_t u = __float_as_uint(f), h = u >> 16, r = u & 0xFFFFu;
    return {uint16_t(h + (r > 0x8000u || (r == 0x8000u && (h & 1u))))};
}
static __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return {__float2bfloat16(a), __float2bfloat16(b)}; }
struct __half2 { _Float16 x, y; };
static __half2 __floats2half2_rn(float a, float b) { return {_Float16(a), _Float16(b)}; }
static __half2 __hadd2(__half2 a, __half2 b) { return {_Float16(a.x + b.x), _Float16(a.y + b.y)}; }
static float2 __half22float2(__half2 h) { return {float(h.x), float(h.y)}; }

struct Dim { unsigned x, y, z; };
static Dim blockIdx;
static thread_local Dim threadIdx;
static std::unique_ptr<std::barrier<>> warp_bar[8], block_bar;
static uint32_t box[256];
static void __syncthreads() { block_bar->arrive_and_wait(); }
template <class T> T __shfl_xor_sync(unsigned, T v, int d) {
    const unsigned t = threadIdx.x;
    memcpy(&box[t], &v, 4); warp_bar[t / 32]->arrive_and_wait();
    memcpy(&v, &box[t ^ d], 4); warp_bar[t / 32]->arrive_and_wait();
    return v;
}
static float ds41_warp_sum_f32(float v) { for (int d = 1; d < 32; d <<= 1) v += __shfl_xor_sync(~0u, v, d); return v; }
template <class F> void run(const std::vector<int>& blocks, int threads, F f) {
    for (int w = 0; w < threads / 32; ++w) warp_bar[w] = std::make_unique<std::barrier<>>(32);
    block_bar = std::make_unique<std::barrier<>>(threads);
    std::vector<std::thread> pool;
    auto next = std::barrier(threads);
    for (int t = 0; t < threads; ++t) pool.emplace_back([&, t] {
        threadIdx.x = t;
        for (int b : blocks) {
            next.arrive_and_wait();
            if (t == 0) blockIdx.x = b;
            next.arrive_and_wait();
            f();
        }
    });
    for (auto& t : pool) t.join();
}

static float ds41_fp8_e4m3_to_f32(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
    return b & 128 ? -v : v;
}
static float ds41_ue8m0_to_f32(uint8_t s) { return std::ldexp(1.0f, int(s) - 127); }
static uint4 ds41_ld_stream_u4(const void* p) { return bits<uint4>(p); }
static __half2 ds41_e4m3x2_to_h2(uint16_t e) { return __floats2half2_rn(ds41_fp8_e4m3_to_f32(e & 255), ds41_fp8_e4m3_to_f32(e >> 8)); }
static float ds41_swiglu_clamp_f32(float g, float u, float limit) { return max(-limit, min(limit, g / (1.0f + std::exp(-g)))) * u; }
static void ds41_sincos_exact_nostack(double a, double* s, double* c) { *s = std::sin(a); *c = std::cos(a); }
struct Ds41GraphStepMeta { int start_pos; };
constexpr int kOGroupInDim = 4096, kQkRopeHeadDim = 64;
"""

MAIN = r"""
static std::vector<int> upto(int n) { std::vector<int> v(n); for (int i = 0; i < n; ++i) v[i] = i; return v; }
struct Mat {
    int N, K; std::vector<uint8_t> w, s, s4; std::vector<uint32_t> w4; std::vector<float> full, four;
    const uint8_t* p4() const { return reinterpret_cast<const uint8_t*>(w4.data()); }
    Mat(int n, int k, const std::vector<int>& rows) : N(n), K(k), w(size_t(n) * k), s(w.size() / 32), s4(s.size()), w4(w.size() / 8), full(w.size()), four(w.size()) {
        for (size_t g = 0; g < s.size(); ++g) {
            s[g] = uint8_t(127 - 12 + rand() % 7);
            for (int i = 0; i < 32; ++i) {
                float u = 0; for (int q = 0; q < 6; ++q) u += rand() / float(RAND_MAX) - 0.5f; /* bell-shaped, as real weights */
                int b = min(126, max(0, int(40 + 8 * std::log2(std::fabs(u) * 8 + 1e-3f)))) | (u < 0 ? 128 : 0);
                if (g % 11 == 3) b = 0;                 /* a group of zeros */
                if (g % 7 == 5 && i == 9) b = 76;      /* one large weight */
                w[g * 32 + i] = uint8_t(b);
                full[g * 32 + i] = ds41_fp8_e4m3_to_f32(uint8_t(b)) * ds41_ue8m0_to_f32(s[g]);
            }
        }
        run(rows, 256, [&] { k_ds41_dense_w4_build(w.data(), s.data(), w4.data(), s4.data(), N, K); });
        double err = 0, plain = 0, all = 0;
        for (int row : rows) for (size_t g = size_t(row) * K / 32; g < size_t(row + 1) * K / 32; ++g) {
            float am = 0;
            for (int i = 0; i < 32; ++i) am = max(am, std::fabs(full[g * 32 + i]));
            for (int i = 0; i < 32; ++i) {
                const int r = i & 7;
                const int code = (w4[g * 4 + i / 8] >> ((r / 2) * 4 + (r & 1) * 16)) & 15;
                const float v = full[g * 32 + i], q = (code - 8) * std::ldexp(1.0f + (s4[g] & 7) / 8.0f, s4[g] / 8 - 24);
                four[g * 32 + i] = q;
                const float sc = am / 7, p = am > 0 ? std::rint(v / sc) * sc : 0;
                err += (v - q) * (v - q); plain += (v - p) * (v - p); all += v * v;
                if (am == 0 && q != 0) { printf("a zero became %g\n", q); exit(1); }
            }
        }
        printf("%4d x %4d: error %.2f%% of the weights, %.2f%% when the largest weight sets the scale\n", N, K, 100 * std::sqrt(err / all), 100 * std::sqrt(plain / all));
        if (!(err < 0.97 * plain)) exit(2);
    }
};
static int bad = 0;
static void same(const char* what, float got, double want, double size) {
    if (std::fabs(got - want) > 0.005 * size + 1e-6) { if (bad++ < 5) printf("%s: %g, should be %g\n", what, got, want); }
}

int main() {
    srand(3);
    const int D = 1056, N0 = 6, N1 = 4, M = 3; /* rows that don't fill the last block, columns that don't fill the last pass */
    std::vector<int> some, rows4; /* blocks of four rows out of 1,028, the last one in the second output group */
    for (int k : {0, 255, 256}) { some.push_back(k); for (int i = 0; i < 4; ++i) rows4.push_back(k * 4 + i); }
    Mat a(N0, D, upto(N0)), b(N1, D, upto(N1)), o(1028, kOGroupInDim, rows4);
    std::vector<__nv_bfloat16> x(size_t(M) * 2 * kOGroupInDim), y(M * 1028), z(M * 1028);
    for (auto& v : x) v = __float2bfloat16(rand() / float(RAND_MAX) * 2 - 1);
    auto sum = [&](const float* w, const __nv_bfloat16* in, int K, double& size) {
        double t = 0, q = 0;
        for (int k = 0; k < K; ++k) { const double p = double(w[k]) * __bfloat162float(in[k]); t += p; q += p * p; }
        size = std::sqrt(q) + std::fabs(t);
        return t;
    };
    for (int rows : {1, M}) {
        auto check = [&](const char* what, const Mat& m, const __nv_bfloat16* out, bool four) {
            for (int r = 0; r < rows; ++r) for (int n = 0; n < m.N; ++n) {
                double size, t = sum((four ? m.four : m.full).data() + size_t(n) * m.K, x.data() + size_t(r) * m.K, m.K, size);
                same(what, __bfloat162float(out[r * m.N + n]), t, size);
            }
        };
        for (int four = 0; four < 2; ++four) {
            const uint8_t *aw = four ? a.p4() : a.w.data(), *as = four ? a.s4.data() : a.s.data();
            const uint8_t *bw = four ? b.p4() : b.w.data(), *bs = four ? b.s4.data() : b.s.data();
            auto dual = [&](auto k) { run(upto(3), 128, [&] { k(x.data(), aw, as, nullptr, y.data(), N0, 2, bw, bs, nullptr, z.data(), N1, rows, D); }); };
            if (four) rows == 1 ? dual(k_ds41_mxfp8_dual_gemv_bf16<1, true>) : dual(k_ds41_mxfp8_dual_gemv_bf16<8, true>);
            else      rows == 1 ? dual(k_ds41_mxfp8_dual_gemv_bf16<1>) : dual(k_ds41_mxfp8_dual_gemv_bf16<8>);
            check("two in one", a, y.data(), four); check("two in one", b, z.data(), four);
            auto one = [&](auto k) { run(upto(2), 128, [&] { k(x.data(), aw, as, nullptr, y.data(), nullptr, nullptr, 0, 0, rows, N0, D, 1, nullptr); }); };
            if (four) rows == 1 ? one(k_ds41_mxfp8_stream_gemv_bf16<1, false, false, true>) : one(k_ds41_mxfp8_stream_gemv_bf16<8, false, false, true>);
            else      rows == 1 ? one(k_ds41_mxfp8_stream_gemv_bf16<1, false, false>) : one(k_ds41_mxfp8_stream_gemv_bf16<8, false, false>);
            check("one", a, y.data(), four);
        }
        /* Two output groups: rows from 1024 on read the second group of inputs. */
        auto grouped = [&](auto k) { run(some, 128, [&] { k(x.data(), o.p4(), o.s4.data(), nullptr, y.data(), nullptr, nullptr, 0, 0, rows, 1028, 0, 2, nullptr); }); };
        rows == 1 ? grouped(k_ds41_mxfp8_stream_gemv_bf16<1, false, true, true>) : grouped(k_ds41_mxfp8_stream_gemv_bf16<8, false, true, true>);
        for (int r = 0; r < rows; ++r) for (int n : rows4) {
            double size, t = sum(o.four.data() + size_t(n) * 4096, x.data() + (2 * r + n / 1024) * 4096, 4096, size);
            same("grouped", __bfloat162float(y[r * 1028 + n]), t, size);
        }
        Mat u(N0, D, upto(N0));
        auto swiglu = [&](auto k) { run(upto(2), 128, [&] { k(x.data(), a.p4(), a.s4.data(), nullptr, u.p4(), u.s4.data(), nullptr, y.data(), rows, N0, D, 10.0f); }); };
        rows == 1 ? swiglu(k_ds41_mxfp8_dual_swiglu_gemv_bf16<1, true>) : swiglu(k_ds41_mxfp8_dual_swiglu_gemv_bf16<8, true>);
        for (int r = 0; r < rows; ++r) for (int n = 0; n < N0; ++n) {
            double sg, su;
            const double g = sum(a.four.data() + n * D, x.data() + r * D, D, sg), t = sum(u.four.data() + n * D, x.data() + r * D, D, su);
            same("gate and up", __bfloat162float(y[r * N0 + n]), ds41_swiglu_clamp_f32(float(g), float(t), 10.0f), 2 * (sg + 1) * (su + 1));
        }
    }
    printf(bad ? "%d wrong\n" : "4-bit copy: all sums right\n", bad);
    return bad != 0;
}
"""

with TemporaryDirectory() as tmp:
    cpp = Path(tmp) / "t.cpp"
    cpp.write_text(HEAD + CODE + MAIN)
    subprocess.run(["c++", "-std=c++20", "-O2", "-pthread", "-Wno-unknown-pragmas", "-Wno-format-security", "-Wno-format-extra-args",
                    str(cpp), "-o", tmp + "/t"], check=True)
    subprocess.run([tmp + "/t"], check=True)

# Prefix-cache identity must salt effective d_dense_w4 allocation so W4 and native MXFP8 snapshots never collide.
eng_src = (Path(__file__).resolve().parents[1] / "spark" / "spark_engine.cu").read_text()
assert "e->ds41_rt->d_dense_w4 != nullptr" in eng_src and "0x5734445334315734ULL" in eng_src, \
    "spark_engine.cu must salt prefix_model with effective ds41_rt->d_dense_w4 state"

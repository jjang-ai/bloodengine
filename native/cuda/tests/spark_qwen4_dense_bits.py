"""BE_QWEN4_DENSE_BITS: run the packer kernel on the CPU and the host code around it."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

spark = Path(__file__).resolve().parents[1] / "spark"
q4, rt = (spark / "spark_qwen4.cuh").read_text(), (spark / "spark_frontier_qwen4.cuh").read_text()


def part(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


KERNEL = part(q4, "/* Load-time BF16 [N, K] -> JANG Affine gs=64 packer", "inline cudaError_t launch_q4_pack_bf16_to_affine_g64(")
HOST = part(rt, "/* BE_QWEN4_DENSE_BITS=8: change", "static inline uint32_t q4_dtype_code(")

CPP = r"""
#include <barrier>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <thread>
#include <vector>
#define __global__ static
#define __launch_bounds__(...)
#define __restrict__
using std::isfinite;
struct __nv_bfloat16 { uint16_t x; };
static float __bfloat162float(__nv_bfloat16 v) { uint32_t u = uint32_t(v.x) << 16; float f; memcpy(&f, &u, 4); return f; }
static __nv_bfloat16 __float2bfloat16_rn(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return {0x7FC0};
    const uint32_t h = u >> 16, r = u & 0xFFFFu;
    return {uint16_t(h + (r > 0x8000u || (r == 0x8000u && (h & 1u))))};
}
struct Dim { unsigned x; };
static Dim blockIdx;
static thread_local Dim threadIdx;
static std::barrier<> bar(32);
static uint32_t box[32];
template <class T> T __shfl_xor_sync(unsigned, T v, int d) {
    const unsigned t = threadIdx.x & 31;
    memcpy(&box[t], &v, 4); bar.arrive_and_wait();
    memcpy(&v, &box[t ^ d], 4); bar.arrive_and_wait();
    return v;
}
""" + KERNEL + r"""
using cudaError_t = int; using cudaStream_t = void*;
constexpr int cudaSuccess = 0;
static std::set<void*> live; static int fail_at = -1;
template <class T> int cudaMalloc(T** p, size_t n) {
    if (fail_at > 0 && --fail_at == 0) { *p = nullptr; return 2; }
    *p = static_cast<T*>(calloc(1, n)); live.insert(*p); return 0;
}
static int cudaFree(void* p) { assert(live.erase(p)); free(p); return 0; }
static int cudaStreamSynchronize(void*) { return 0; }
enum { MAT_BF16 = 1, MAT_JANG_AFFINE, MAT_EXL3 };
struct BeMatrix { int kind = MAT_BF16; uint32_t N = 0, K = 0, bits = 0, gs = 0, wpr = 0; float *d_signs = nullptr, *d_bias = nullptr, *d_fp8_sw = nullptr;
    void *d_w = nullptr, *d_s = nullptr, *d_b = nullptr; uint64_t bytes = 0; };
static int sw_calls = 0;
static void q4_precompute_affine_sw(BeMatrix&, void*) { ++sw_calls; }
namespace bloodengine::spark::qwen4 {
static int launch_q4_pack_bf16_to_affine_g64(const __nv_bfloat16* x, uint32_t* w, __nv_bfloat16* s, __nv_bfloat16* b, uint32_t N, uint32_t K, uint32_t bits, void*) {
    const unsigned groups = N * (K / 64), blocks = (groups + 7) / 8;
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < 32; ++t) pool.emplace_back([=] {
        for (unsigned bl = 0; bl < blocks; ++bl) for (unsigned warp = 0; warp < 8; ++warp) {
            threadIdx.x = warp * 32 + t;
            bar.arrive_and_wait(); if (t == 0) blockIdx.x = bl; bar.arrive_and_wait();
            k_q4_pack_bf16_to_affine_g64<8>(x, w, s, b, N, K);
        }
    });
    for (auto& t : pool) t.join();
    return 0;
}
}
""" + HOST + r"""
static BeMatrix make(uint32_t N, uint32_t K) {
    BeMatrix m; m.N = N; m.K = K; m.bytes = uint64_t(N) * K * 2;
    __nv_bfloat16* p; cudaMalloc(&p, m.bytes); m.d_w = p;
    srand(7);
    for (uint32_t i = 0; i < N * K; ++i) {
        float u = 0; for (int q = 0; q < 6; ++q) u += rand() / float(RAND_MAX) - 0.5f;
        u *= 0.05f;
        if (i / 64 % 9 == 4) u = 0.25f;                     /* one value */
        if (i / 64 % 9 == 5) u = 0.0f;                      /* zeros */
        if (i / 64 % 9 == 6 && i % 64 == 9) u = NAN;
        if (i / 64 % 9 == 7) u = std::fabs(u) + 1.0f;       /* far from zero */
        p[i] = __float2bfloat16_rn(u);
    }
    return m;
}
int main() {
    const uint32_t N = 5, K = 320;
    for (int bits : {8}) {
        setenv("BE_QWEN4_DENSE_BITS", std::to_string(bits).c_str(), 1);
        BeMatrix ref = make(N, K), m = make(N, K);
        uint64_t total = m.bytes, saved = 0; uint32_t count = 0;
        assert(q4_maybe_pack_dense(m, nullptr, total, saved, count));
        assert(m.kind == MAT_JANG_AFFINE && int(m.bits) == bits && m.gs == 64 && m.wpr == K * bits / 32 && count == 1);
        assert(m.bytes == N * (K * bits / 8 + K / 64 * 4) && saved == ref.bytes - m.bytes && total == m.bytes);
        const auto* w = static_cast<uint32_t*>(m.d_w); const auto* s = static_cast<__nv_bfloat16*>(m.d_s); const auto* b = static_cast<__nv_bfloat16*>(m.d_b);
        double err = 0, all = 0;
        for (uint32_t i = 0; i < N * K; ++i) {
            const uint32_t at = i % K * bits, sh = at & 31; const uint32_t* wp = w + i / K * m.wpr + at / 32;
            uint32_t q = wp[0] >> sh;
            if (sh + bits > 32) q |= wp[1] << (32 - sh);
            q &= (1u << bits) - 1;
            const float sc = __bfloat162float(s[i / 64]), v = q * sc + __bfloat162float(b[i / 64]);
            float want = __bfloat162float(static_cast<__nv_bfloat16*>(ref.d_w)[i]);
            if (!isfinite(want)) want = 0;
            if (i / 64 % 9 == 4 || i / 64 % 9 == 5) assert(v == want);
            /* half a step, and one step at the top where the rounded scale can fall short */
            assert(std::fabs(v - want) <= sc * 1.01f + 1e-7f);
            err += (v - want) * (v - want); all += want * want;
        }
        err = std::sqrt(err / all);
        printf("%d bits: error %.3f%% of the weights\n", bits, err * 100);
        assert(err < 0.003);
        for (void* p : {ref.d_w, m.d_w, m.d_s, m.d_b}) cudaFree(p);
    }
    assert(sw_calls == 1);
    {   /* beside: the BF16 matrix stays, the 8-bit one goes next to it */
        setenv("BE_QWEN4_DENSE_BITS", "8", 1);
        BeMatrix m = make(N, K), b; void* w = m.d_w; uint64_t t = m.bytes, sv = 0; uint32_t c = 0;
        assert(q4_maybe_pack_dense(m, nullptr, t, sv, c, &b));
        assert(m.kind == MAT_BF16 && m.d_w == w && b.kind == MAT_JANG_AFFINE && b.N == N && b.K == K && b.bits == 8);
        assert(t == m.bytes + b.bytes && sv == 0 && c == 1);
        for (void* p : {m.d_w, b.d_w, b.d_s, b.d_b}) cudaFree(p);
    }
    uint64_t total = 0, saved = 0; uint32_t count = 0;
    for (const char* v : {"", "0", "1", "4", "6", "16"}) { setenv("BE_QWEN4_DENSE_BITS", v, 1); BeMatrix m = make(2, 64); assert(!q4_maybe_pack_dense(m, nullptr, total, saved, count)); cudaFree(m.d_w); }
    unsetenv("BE_QWEN4_DENSE_BITS"); assert(q4_dense_bits() == 0);
    setenv("BE_QWEN4_DENSE_BITS", "8", 1);
    { BeMatrix m = make(2, 96); assert(!q4_maybe_pack_dense(m, nullptr, total, saved, count)); cudaFree(m.d_w); }
    for (int at = 1; at <= 3; ++at) { BeMatrix m = make(2, 64); void* w = m.d_w; fail_at = at; assert(!q4_maybe_pack_dense(m, nullptr, total, saved, count)); fail_at = -1; assert(m.kind == MAT_BF16 && m.d_w == w && !m.d_s); cudaFree(w); }
    assert(live.empty() && count == 0 && saved == 0);
    {   /* every set of changed matrices has a tag of its own, and none is 0 */
        std::set<uint64_t> tags;
        for (uint32_t set = 1; set < 4096; ++set) {
            uint64_t tag = 0;
            for (uint32_t i = 0; i < 12; ++i) if (set >> i & 1) tag = q4_dense_tag(tag, i + 1);
            assert(tag != 0 && tags.insert(tag).second);
        }
    }
    puts("Qwen4 dense bits: all right");
}
"""

with TemporaryDirectory() as td:
    src, exe = Path(td, "t.cpp"), Path(td, "t")
    src.write_text(CPP.replace("#include <set>", "#include <set>\n#include <string>"))
    subprocess.run(["g++", "-O2", "-std=c++20", "-pthread", "-w", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)

"""TQ4 chat memory: what the cache writer packs, the reader for prompts gets back in BF16. Runs both kernels on the CPU.

Then attention over the unpacked values against attention in FP64 over the packed words decoded by hand, for odd lengths,
restored prefixes and a sliding window."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

cuda = Path(__file__).resolve().parents[1]
kernels, maths = (cuda / "spark/spark_engine_kernels.cuh").read_text(), (cuda / "common/be_quant_math.cuh").read_text()


def part(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


FWHT = part(maths, "__device__ __forceinline__ float warp_fwht32(", "/* Block-128 normalized")
APPEND = part(kernels, "__device__ __forceinline__ void d_eng_kv_append_tq4(", "/* Unified Causal")
UNPACK = part(kernels, "static __global__ __launch_bounds__(256, 4) void k_eng_tq4_unpack_bf16(", "/* Unified Causal")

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
#include <vector>
#define __global__
#define __device__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define BE_PDL_ENTRY()
#define BE_PDL_TAIL()
struct __nv_bfloat16 { uint16_t x; };
static float value(__nv_bfloat16 v) { uint32_t u = uint32_t(v.x) << 16; float f; memcpy(&f, &u, 4); return f; }
static __nv_bfloat16 __float2bfloat16_rn(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    const uint32_t h = u >> 16, r = u & 0xFFFFu;
    return {uint16_t(h + (r > 0x8000u || (r == 0x8000u && (h & 1u))))};
}
static int __float2int_rn(float f) { return int(std::nearbyintf(f)); }
struct Dim { unsigned x, y; };
static thread_local Dim blockIdx, threadIdx;
static std::barrier<> bar(32);
static uint32_t box[32];
template <class T> T __shfl_xor_sync(unsigned, T v, int d) {
    const unsigned t = threadIdx.x & 31;
    memcpy(&box[t], &v, 4); bar.arrive_and_wait();
    memcpy(&v, &box[t ^ d], 4); bar.arrive_and_wait();
    return v;
}
static float warp_reduce_max(float v) { for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, d)); return v; }
""" + FWHT + APPEND + UNPACK + r"""
template <class F> void warps(unsigned nx, unsigned ny, unsigned threads, F f) {
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < 32; ++t) pool.emplace_back([=] {
        for (unsigned y = 0; y < ny; ++y) for (unsigned x = 0; x < nx; ++x) for (unsigned w = 0; w < threads / 32; ++w) {
            blockIdx = {x, y}; threadIdx = {w * 32 + t, 0}; f();
        }
    });
    for (auto& t : pool) t.join();
}
/* The decoding by hand: 4 bits minus 8, times the scale of the group, through the 32-point Hadamard transform. */
static std::vector<double> decode(const std::vector<uint32_t>& w, const std::vector<float>& s) {
    std::vector<double> out(s.size() * 32);
    for (size_t g = 0; g < s.size(); ++g) for (int i = 0; i < 32; ++i) {
        double sum = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = int(w[g * 4 + j / 8] >> (j % 8 * 4) & 15) - 8;
            sum += (__builtin_popcount(i & j) & 1) ? -q : q;
        }
        out[g * 32 + i] = sum * s[g] / std::sqrt(32.0);
    }
    return out;
}
/* With `picks`, Qwen4's sparse reading: only the blocks of 4 positions with the best sum of scores, and the newest one.
 * The engine picks them with keys of their own, so both sides of the comparison read the same blocks: `seen` is filled once. */
template <class Key, class Value> static std::vector<double> attend(const double* q, uint32_t from, uint32_t to, uint32_t HD, uint32_t picks, std::vector<char>& seen, Key key, Value val) {
    std::vector<double> dots, out(HD, 0.0);
    const bool pick = seen.empty() && picks;
    if (seen.empty()) seen.assign(to / 4 + 1, picks == 0);
    if (pick) {
        std::vector<std::pair<double, uint32_t>> order;
        for (uint32_t b = 0; b < seen.size(); ++b) {
            double d = 0;
            for (uint32_t p = b * 4; p < std::min(b * 4 + 4, to + 1); ++p) for (uint32_t i = 0; i < HD; ++i) d += q[i] * key(p, i);
            order.push_back({b + 1 == seen.size() ? -1e300 : -d, b});
        }
        std::sort(order.begin(), order.end());
        for (uint32_t n = 0; n < std::min<size_t>(picks, order.size()); ++n) seen[order[n].second] = 1;
    }
    double top = -1e300, sum = 0;
    for (uint32_t p = from; p <= to; ++p) {
        double d = 0;
        for (uint32_t i = 0; i < HD; ++i) d += q[i] * key(p, i);
        dots.push_back(seen[p / 4] ? d / std::sqrt(double(HD)) : -1e300); top = std::max(top, dots.back());
    }
    for (double& d : dots) sum += d = d > -1e299 ? std::exp(d - top) : 0.0;
    for (uint32_t p = from; p <= to; ++p) for (uint32_t i = 0; i < HD; ++i) out[i] += dots[p - from] / sum * val(p, i);
    return out;
}
static void attention(uint32_t total, uint32_t prefix, uint32_t win, uint32_t picks = 0) {
    const uint32_t HD = 64, KVH = 1, MAX = total + 3, rows = total - prefix;
    const size_t groups = size_t(MAX) * 2 * KVH * HD / 32;
    std::vector<float> k(size_t(total) * HD), v(k.size()), ks(groups), vs(groups);
    std::vector<uint32_t> kw(groups * 4), vw(groups * 4);
    srand(total + prefix);
    for (auto* a : {&k, &v}) for (auto& e : *a) e = (rand() / float(RAND_MAX) - 0.5f) * 4.0f;
    /* the prefix is written first, the rest by the pass that reads */
    for (auto [at, n] : {std::pair{0u, prefix}, std::pair{prefix, rows}})
        if (n) warps(KVH * HD / 32, n, 32, [=, &k, &v, &kw, &ks, &vw, &vs] { k_eng_kv_append_tq4(k.data() + size_t(at) * HD, v.data() + size_t(at) * HD, kw.data(), ks.data(), vw.data(), vs.data(), n, at, nullptr, KVH, HD, MAX, 1); });
    const uint32_t t0 = (win && prefix + 1 > win) ? prefix + 1 - win : 0, n = total - t0;   /* as the engine does */
    std::vector<__nv_bfloat16> ko(size_t(MAX) * HD, {0x7FC0}), vo(ko);
    warps(unsigned((size_t(n) * HD + 255) / 256), 1, 256, [&] { k_eng_tq4_unpack_bf16(kw.data(), ks.data(), vw.data(), vs.data(), ko.data(), vo.data(), t0, n, KVH, HD, MAX, 1); });
    const auto kd = decode(kw, ks), vd = decode(vw, vs);
    const size_t slot = size_t(MAX) * HD;
    for (size_t i = size_t(t0) * HD; i < size_t(total) * HD; ++i) {
        assert(std::fabs(value(ko[i]) - kd[slot + i]) <= std::fabs(kd[slot + i]) * 0.004 + 1e-6);   /* BF16 rounding only */
        assert(std::fabs(value(vo[i]) - vd[slot + i]) <= std::fabs(vd[slot + i]) * 0.004 + 1e-6);
    }
    double err = 0, all = 0;
    for (uint32_t m = prefix; m < total; m += (m + 20 < total ? 7 : 1)) {
        std::vector<double> q(HD);
        for (auto& e : q) e = (rand() / double(RAND_MAX) - 0.5) * 3;
        const uint32_t from = (win && m + 1 > win) ? m + 1 - win : 0;
        std::vector<char> seen;
        const auto want = attend(q.data(), from, m, HD, picks, seen, [&](uint32_t p, uint32_t i) { return kd[slot + size_t(p) * HD + i]; }, [&](uint32_t p, uint32_t i) { return vd[slot + size_t(p) * HD + i]; });
        const auto got = attend(q.data(), from, m, HD, picks, seen, [&](uint32_t p, uint32_t i) { return value(ko[size_t(p) * HD + i]); }, [&](uint32_t p, uint32_t i) { return value(vo[size_t(p) * HD + i]); });
        for (uint32_t i = 0; i < HD; ++i) { assert(std::isfinite(got[i])); err += (got[i] - want[i]) * (got[i] - want[i]); all += want[i] * want[i]; }
    }
    printf("attention, %u positions after a prefix of %u, window %u, %u blocks picked: %.3f%% off FP64\n", rows, prefix, win, picks, 100 * std::sqrt(err / all));
    assert(std::sqrt(err / all) < 0.01);
}
int main() {
    for (uint32_t win : {0u, 128u}) {
        attention(137, 0, win); attention(317, 137, win); attention(1025, 317, win); attention(1025, 1008, win);
        attention(1025, 1024, win);   /* a full hit: only the last word is read again */
    }
    attention(2317, 2051, 0, 64);     /* past the length from which Qwen4 picks blocks: a partial hit, */
    attention(2053, 2052, 0, 64);     /* a full one */
    attention(2317, 2051, 0);
    for (uint32_t HD : {64u, 128u, 256u}) {
        const uint32_t KVH = 3, MAX = 29, SLOT = 1, M = 23, AT = 4, T0 = 7, gph = HD / 32;
        const size_t per = size_t(KVH) * HD, groups = size_t(MAX) * 2 * KVH * gph;
        std::vector<float> k(M * per), v(M * per), ks(groups), vs(groups);
        std::vector<uint32_t> kw(groups * 4), vw(groups * 4);
        srand(3);
        for (auto* a : {&k, &v}) for (auto& e : *a) e = (rand() / float(RAND_MAX) - 0.5f) * 4.0f;
        for (int i = 0; i < 32; ++i) k[9 * per + i] = 0.0f;   /* an empty group */
        warps(KVH * gph, M, 32, [&] { k_eng_kv_append_tq4(k.data(), v.data(), kw.data(), ks.data(), vw.data(), vs.data(), M, AT, nullptr, KVH, HD, MAX, SLOT); });
        const uint32_t n = AT + M - T0;
        std::vector<__nv_bfloat16> ko(MAX * per, {0x7FC0}), vo(MAX * per, {0x7FC0});
        warps(unsigned((n * per + 255) / 256), 1, 256, [&] { k_eng_tq4_unpack_bf16(kw.data(), ks.data(), vw.data(), vs.data(), ko.data(), vo.data(), T0, n, KVH, HD, MAX, SLOT); });
        for (int which = 0; which < 2; ++which) {
            const auto& in = which ? v : k; const auto& out = which ? vo : ko; const auto& sc = which ? vs : ks;
            double err = 0, all = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                const size_t pos = i / per;
                if (pos < T0 || pos >= AT + M) { assert(out[i].x == 0x7FC0); continue; }   /* nothing outside the range */
                const float want = in[i - AT * per], got = value(out[i]);
                /* 32 values half a step off at most, in a transform that keeps lengths, then BF16 rounding */
                assert(std::fabs(got - want) <= sc[(size_t(SLOT) * MAX * per + i) / 32] * 0.5f * 5.66f + std::fabs(want) * 0.01f + 1e-6f);
                err += (got - want) * (got - want); all += want * want;
            }
            err = std::sqrt(err / all);
            printf("heads of %u, %s: %.1f%% off\n", HD, which ? "V" : "K", err * 100);
            assert(err < 0.12);
        }
    }
    puts("TQ4 reading: all right");
}
"""

with TemporaryDirectory() as td:
    src, exe = Path(td, "t.cpp"), Path(td, "t")
    src.write_text(CPP)
    subprocess.run(["g++", "-O2", "-std=c++20", "-pthread", "-w", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)

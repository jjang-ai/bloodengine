/* Attention while a long prompt is read, four question heads per K/V head (Qwen3, Llama 3, SmolLM3):
 * 16 words a K/V read against 32. Checks both against plain sums first, then times them.
 * Build and run it with bench_gqa4_long_prompt.sh, which cuts the two kernels out of the engine's header. */
#include "be_gguf_iq_grids.h"
#include "spark_kernels.cuh"
#include "gqa4_cut.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace bloodengine::spark::prefill;
#define CK(c) do { if ((c) != cudaSuccess) { printf("FAIL %s line %d\n", #c, __LINE__); return 1; } } while (0)

static float e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? std::ldexp(8.0f + m, e - 10) : std::ldexp(float(m), -9);
    return (b & 128u) ? -v : v;
}

int main() {
    constexpr uint32_t HD = 128u;
    struct Case { uint32_t start, M, QH, KVH, window; bool gate, timed; } cases[] = {
        {0u, 17u, 4u, 1u, 0u, false, false},   {37u, 70u, 8u, 2u, 0u, true, false}, {600u, 64u, 24u, 2u, 0u, false, false},
        {900u, 90u, 8u, 2u, 200u, false, false}, {30000u, 2048u, 32u, 8u, 0u, false, true}, {62000u, 2048u, 32u, 8u, 0u, false, true} };
    bool good = true;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    for (const auto& c : cases) for (int fp8 = 1; fp8 >= 0; --fp8) {
        const uint32_t S = c.start + c.M, gqa = c.QH / c.KVH;
        const size_t nkv = size_t(S) * c.KVH * HD, nq = size_t(c.M) * c.QH * HD;
        std::vector<uint8_t> k8(fp8 ? nkv : 1u), v8(k8.size());
        std::vector<float> ks(fp8 ? nkv / 32u : 1u), vs(ks.size()), gate(nq), a(nq), b(nq);
        std::vector<__nv_bfloat16> kb(fp8 ? 1u : nkv), vb(kb.size()), q(nq);
        if (fp8) {
            for (auto& x : k8) { x = static_cast<uint8_t>(rng()); if ((x & 127u) == 127u) x = 0u; }
            for (auto& x : v8) { x = static_cast<uint8_t>(rng()); if ((x & 127u) == 127u) x = 0u; }
            for (auto& x : ks) x = 0.01f * (1.0f + 0.3f * nd(rng));
            for (auto& x : vs) x = 0.01f * (1.0f + 0.3f * nd(rng));
        } else {
            for (auto& x : kb) x = __float2bfloat16(nd(rng));
            for (auto& x : vb) x = __float2bfloat16(nd(rng));
        }
        for (auto& x : q) x = __float2bfloat16(nd(rng));
        for (auto& x : gate) x = nd(rng);
        void *dk, *dv; float *dks, *dvs, *dg, *dy; __nv_bfloat16* dq;
        const size_t kvb = fp8 ? nkv : nkv * 2u;
        CK(cudaMalloc(&dk, kvb)); CK(cudaMemcpy(dk, fp8 ? (void*)k8.data() : (void*)kb.data(), kvb, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dv, kvb)); CK(cudaMemcpy(dv, fp8 ? (void*)v8.data() : (void*)vb.data(), kvb, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dks, ks.size() * 4)); CK(cudaMemcpy(dks, ks.data(), ks.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dvs, vs.size() * 4)); CK(cudaMemcpy(dvs, vs.data(), vs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dq, nq * 2)); CK(cudaMemcpy(dq, q.data(), nq * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dg, nq * 4)); CK(cudaMemcpy(dg, gate.data(), nq * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dy, nq * 4));
        cudaStream_t st; CK(cudaStreamCreate(&st));
        const float scale = 1.0f / std::sqrt(float(HD));
        const float* g = c.gate ? dg : nullptr;
        const auto run = [&](bool wide) {
            const dim3 g16((c.M + 15u) >> 4u, c.KVH * (gqa >> 2u)), g32((c.M + 31u) >> 5u, c.KVH * (gqa >> 2u));
            if (wide && fp8) k_gqa_tc_flash_prefill_d128<4, true, false, 0><<<g32, 256, 0, st>>>(dq, dk, dks, dv, dvs, g, dy, nullptr, c.M, c.QH, c.KVH, c.start, S, 0u, scale, 0.0f, c.window);
            else if (wide)   k_gqa_tc_flash_prefill_d128<4, false, false, 0><<<g32, 256, 0, st>>>(dq, dk, nullptr, dv, nullptr, g, dy, nullptr, c.M, c.QH, c.KVH, c.start, S, 0u, scale, 0.0f, c.window);
            else if (fp8)    k_spark_tc_flash_prefill<128, true><<<g16, 128, 0, st>>>(dq, dk, dks, dv, dvs, g, dy, c.M, c.QH, c.KVH, c.start, S, 0u, scale, 0.0f, c.window);
            else             k_spark_tc_flash_prefill<128, false><<<g16, 128, 0, st>>>(dq, dk, nullptr, dv, nullptr, g, dy, c.M, c.QH, c.KVH, c.start, S, 0u, scale, 0.0f, c.window);
        };
        for (int wide = 0; wide < 2; ++wide) {
            CK(cudaMemset(dy, 0xFF, nq * 4)); /* a value nobody wrote stays NaN */
            run(wide != 0); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy((wide ? b : a).data(), dy, nq * 4, cudaMemcpyDeviceToHost));
        }
        double worst[2] = {0.0, 0.0};
        std::vector<double> p(S);
        for (uint32_t m = 0u; m < c.M; m += c.timed ? 683u : 1u) for (uint32_t h = 0u; h < c.QH; h += c.timed ? 13u : 1u) {
            const uint32_t hi = c.start + m + 1u, lo = (c.window && hi > c.window) ? hi - c.window : 0u, kh = h / gqa;
            const size_t qo = (size_t(m) * c.QH + h) * HD;
            const auto kv = [&](bool key, uint32_t pos, uint32_t d) {
                const size_t i = (size_t(pos) * c.KVH + kh) * HD + d;
                if (!fp8) return double(__bfloat162float(key ? kb[i] : vb[i]));
                return double(e4m3(key ? k8[i] : v8[i])) * (key ? ks : vs)[i >> 5];
            };
            double top = -1e300, sum = 0.0, rms = 0.0;
            for (uint32_t k = lo; k < hi; ++k) {
                double s = 0.0;
                for (uint32_t d = 0u; d < HD; ++d) s += double(__bfloat162float(q[qo + d])) * kv(true, k, d);
                p[k] = s * scale; top = std::max(top, p[k]);
            }
            for (uint32_t k = lo; k < hi; ++k) { p[k] = std::exp(p[k] - top); sum += p[k]; }
            double err[2] = {0.0, 0.0};
            for (uint32_t d = 0u; d < HD; ++d) {
                double y = 0.0;
                for (uint32_t k = lo; k < hi; ++k) y += p[k] * kv(false, k, d);
                y /= sum;
                if (c.gate) y /= 1.0 + std::exp(-double(gate[qo + d]));
                rms += y * y;
                err[0] += (a[qo + d] - y) * (a[qo + d] - y); err[1] += (b[qo + d] - y) * (b[qo + d] - y);
            }
            for (int i = 0; i < 2; ++i) { const double r = std::sqrt(err[i] / rms); if (!(r <= worst[i])) worst[i] = r; }
        }
        for (size_t i = 0; i < nq; ++i) if (std::isnan(b[i])) { printf("NOT WRITTEN at %zu\n", i); good = false; break; }
        const bool ok = worst[1] <= 0.05 && worst[1] <= 2.0 * worst[0] + 0.002;
        good = good && ok;
        printf("%s start %u rows %u heads %u/%u window %u: error 16-wide %.4f, 32-wide %.4f%s\n", fp8 ? "fp8 " : "bf16",
               c.start, c.M, c.QH, c.KVH, c.window, worst[0], worst[1], ok ? "" : "  WRONG NUMBERS");
        if (c.timed) {
            std::vector<double> times[2];
            for (int rep = 0; rep < 6; ++rep) for (int wide = 0; wide < 2; ++wide) {
                const auto t0 = std::chrono::steady_clock::now();
                run(wide != 0); CK(cudaStreamSynchronize(st));
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (rep) times[wide].push_back(ms); /* the first run only warms up */
            }
            for (auto& t : times) std::sort(t.begin(), t.end());
            printf("    one layer, 2,048 words, median of 5: 16-wide %.2f ms, 32-wide %.2f ms, %.2fx\n", times[0][2], times[1][2], times[0][2] / times[1][2]);
        }
        CK(cudaStreamDestroy(st));
        for (void* ptr : {dk, dv, (void*)dks, (void*)dvs, (void*)dq, (void*)dg, (void*)dy}) CK(cudaFree(ptr));
    }
    printf("%s\n", good ? "ALL RIGHT" : "WRONG");
    return good ? 0 : 1;
}

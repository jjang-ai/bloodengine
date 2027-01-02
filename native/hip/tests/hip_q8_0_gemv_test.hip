// BloodEngine HIP backend: Q8_0 GEMV correctness suite + HBM benchmark (gfx90a).
// Licensed under the MIT License.
//
// Default: correctness vs exact CPU FP64 reference for packed and SoA kernels.
// --bench [--device N] [--warmup W] [--iters I] [--probes P] [--stream-gbps G]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "q8_0_gemv.h"

#define HIP_OK(expr)                                                                    \
    do {                                                                                \
        hipError_t e_ = (expr);                                                         \
        if (e_ != hipSuccess) {                                                         \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_),     \
                         __FILE__, __LINE__);                                           \
            std::exit(2);                                                               \
        }                                                                               \
    } while (0)

namespace {

enum class Pattern { Random, NegScale, ZeroScale, TinyScale, LargeScale, AllMax, AllMin };

const char* pattern_name(Pattern p) {
    switch (p) {
        case Pattern::Random: return "random";
        case Pattern::NegScale: return "neg-scale";
        case Pattern::ZeroScale: return "zero-scale";
        case Pattern::TinyScale: return "tiny-scale";
        case Pattern::LargeScale: return "large-scale";
        case Pattern::AllMax: return "all+127";
        case Pattern::AllMin: return "all-128";
    }
    return "?";
}

struct Rng {
    uint64_t s;
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<uint32_t>(s >> 32);
    }
    float unit() { return (next() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }
};

void fill(std::vector<be_q8_0_block_t>& w, std::vector<float>& x, Pattern p, uint64_t seed) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 1u};
    for (auto& b : w) {
        float sc = 0.01f * (0.25f + std::fabs(r.unit()));
        if (p == Pattern::Random && (r.next() & 1u)) sc = -sc;
        if (p == Pattern::NegScale) sc = -sc;
        if (p == Pattern::ZeroScale) sc = (r.next() & 1u) ? 0.0f : -0.0f;
        if (p == Pattern::TinyScale) sc = std::ldexp(1.0f + r.unit() * 0.5f, -20);  // subnormal f16
        if (p == Pattern::LargeScale) sc = 60000.0f * r.unit();
        b.d_f16 = be_f32_to_f16(sc);
        for (int i = 0; i < 32; ++i) {
            int8_t q = static_cast<int8_t>(r.next() >> 24);
            if (p == Pattern::AllMax) q = 127;
            if (p == Pattern::AllMin) q = -128;
            b.qs[i] = q;
        }
    }
    for (auto& v : x) v = r.unit();
}

// Exact FP64 reference; also returns sum |terms| for a conditioning-aware tolerance.
void cpu_ref(const std::vector<be_q8_0_block_t>& w, const std::vector<float>& x, uint32_t N,
             uint32_t K, std::vector<double>& y, std::vector<double>& mag) {
    const uint32_t nb = be_q8_0_nblocks(K);
    y.assign(N, 0.0);
    mag.assign(N, 0.0);
    for (uint32_t r = 0; r < N; ++r) {
        double acc = 0.0, m = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const be_q8_0_block_t& blk = w[static_cast<size_t>(r) * nb + b];
            const double d = be_f16_to_f64(blk.d_f16);
            double part = 0.0, pm = 0.0;
            const uint32_t lim = std::min(32u, K - b * 32u);
            for (uint32_t i = 0; i < lim; ++i) {
                const double t = static_cast<double>(blk.qs[i]) * static_cast<double>(x[b * 32u + i]);
                part += t;
                pm += std::fabs(t);
            }
            acc += d * part;
            m += std::fabs(d) * pm;
        }
        y[r] = acc;
        mag[r] = m;
    }
}

struct DevBufs {
    be_q8_0_block_t* w = nullptr;
    int8_t* qs = nullptr;
    uint16_t* sc = nullptr;
    float* x = nullptr;
    float* y = nullptr;
    void upload(const std::vector<be_q8_0_block_t>& hw, const std::vector<float>& hx, uint32_t N,
                uint32_t K) {
        const size_t nb = be_q8_0_nblocks(K);
        std::vector<int8_t> hq(static_cast<size_t>(N) * nb * 32);
        std::vector<uint16_t> hs(static_cast<size_t>(N) * nb);
        be_q8_0_repack_to_soa(hw.data(), hq.data(), hs.data(), N, nb);
        HIP_OK(hipMalloc(&w, hw.size() * sizeof(be_q8_0_block_t)));
        HIP_OK(hipMalloc(&qs, hq.size()));
        HIP_OK(hipMalloc(&sc, hs.size() * 2));
        HIP_OK(hipMalloc(&x, hx.size() * 4));
        HIP_OK(hipMalloc(&y, static_cast<size_t>(N) * 4));
        HIP_OK(hipMemcpy(w, hw.data(), hw.size() * sizeof(be_q8_0_block_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(qs, hq.data(), hq.size(), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(sc, hs.data(), hs.size() * 2, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    }
    ~DevBufs() {
        (void)hipFree(w); (void)hipFree(qs); (void)hipFree(sc); (void)hipFree(x); (void)hipFree(y);
    }
};

int32_t run_kernel(bool soa, DevBufs& b, uint32_t N, uint32_t K, hipStream_t s) {
    return soa ? be_hip_gemv_q8_0_soa_f32(b.qs, b.sc, b.x, b.y, N, K, s)
               : be_hip_gemv_q8_0_packed_f32(b.w, b.x, b.y, N, K, s);
}

bool check_shape(uint32_t N, uint32_t K, Pattern p, uint64_t seed) {
    const uint32_t nb = be_q8_0_nblocks(K);
    std::vector<be_q8_0_block_t> hw(static_cast<size_t>(N) * nb);
    std::vector<float> hx(K);
    fill(hw, hx, p, seed);
    std::vector<double> ref, mag;
    cpu_ref(hw, hx, N, K, ref, mag);
    DevBufs b;
    b.upload(hw, hx, N, K);
    bool ok = true;
    for (int soa = 0; soa < 2; ++soa) {
        HIP_OK(hipMemset(b.y, 0xFF, static_cast<size_t>(N) * 4));  // NaN poison
        const int32_t rc = run_kernel(soa != 0, b, N, K, nullptr);
        HIP_OK(hipDeviceSynchronize());
        std::vector<float> hy(N);
        HIP_OK(hipMemcpy(hy.data(), b.y, static_cast<size_t>(N) * 4, hipMemcpyDeviceToHost));
        double max_abs = 0.0, max_rel = 0.0;
        uint32_t bad = 0;
        for (uint32_t r = 0; r < N; ++r) {
            const double err = std::fabs(static_cast<double>(hy[r]) - ref[r]);
            const double rel = err / std::max(std::fabs(ref[r]), 1e-30);
            // fp32 accumulation bound, scaled by sum |terms| (well-conditioned rows: ~1e-5 rel).
            const double tol = 1e-5 * (1.0 + mag[r]);
            if (!(err <= tol)) ++bad;
            if (!std::isfinite(err)) max_abs = INFINITY;
            max_abs = std::max(max_abs, err);
            if (std::fabs(ref[r]) > 1e-30) max_rel = std::max(max_rel, rel);
        }
        const bool pass = rc == 0 && bad == 0;
        std::printf("%-6s N=%-6u K=%-5u %-11s max_abs_err=%.3e max_rel_err=%.3e %s\n",
                    soa ? "soa" : "packed", N, K, pattern_name(p), max_abs, max_rel,
                    pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }
    return ok;
}

int correctness() {
    const uint32_t shapes[][2] = {
        {1, 32},      {7, 32},       {137, 32},     {137, 96},     {137, 137},   {317, 317},
        {1025, 1025}, {317, 2048},   {137, 4096},   {4097, 128},   {4097, 2048}, {2048, 2048},
        {4096, 2048}, {6144, 2048},  {12288, 4096}, {5120, 5120},  {16384, 5120},
        {151936, 2048}, {3, 1},      {5, 4097},
    };
    bool ok = true;
    uint64_t seed = 1;
    for (const auto& s : shapes) ok = check_shape(s[0], s[1], Pattern::Random, seed++) && ok;
    const Pattern edge[] = {Pattern::NegScale, Pattern::ZeroScale, Pattern::TinyScale,
                            Pattern::LargeScale, Pattern::AllMax,   Pattern::AllMin};
    for (Pattern p : edge) {
        ok = check_shape(137, 317, p, seed++) && ok;
        ok = check_shape(64, 2048, p, seed++) && ok;
    }
    std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}

int bench(int warmup, int iters, int probes, double stream_gbps) {
    const uint32_t shapes[][2] = {
        {4096, 4096}, {12288, 4096}, {16384, 5120}, {32768, 4096}, {151936, 2048}};
    hipStream_t s;
    HIP_OK(hipStreamCreate(&s));
    hipEvent_t e0, e1;
    HIP_OK(hipEventCreate(&e0));
    HIP_OK(hipEventCreate(&e1));
    std::printf("%-6s %7s %5s %10s %10s %9s %8s %8s\n", "kernel", "N", "K", "median_us",
                "best_us", "GB/s", "%STREAM", "%1638");
    for (const auto& sh : shapes) {
        const uint32_t N = sh[0], K = sh[1], nb = be_q8_0_nblocks(K);
        std::vector<be_q8_0_block_t> hw(static_cast<size_t>(N) * nb);
        std::vector<float> hx(K);
        fill(hw, hx, Pattern::Random, N ^ K);
        DevBufs b;
        b.upload(hw, hx, N, K);
        const double bytes = static_cast<double>(N) * nb * 34.0 + K * 4.0 + N * 4.0;
        for (int soa = 0; soa < 2; ++soa) {
            for (int i = 0; i < warmup; ++i)
                if (run_kernel(soa != 0, b, N, K, s) != 0) return 3;
            HIP_OK(hipStreamSynchronize(s));
            std::vector<double> us;
            for (int p = 0; p < probes; ++p) {
                HIP_OK(hipEventRecord(e0, s));
                for (int i = 0; i < iters; ++i) (void)run_kernel(soa != 0, b, N, K, s);
                HIP_OK(hipEventRecord(e1, s));
                HIP_OK(hipEventSynchronize(e1));
                float ms = 0.0f;
                HIP_OK(hipEventElapsedTime(&ms, e0, e1));
                us.push_back(1000.0 * ms / iters);
            }
            std::sort(us.begin(), us.end());
            const double med = us[us.size() / 2], best = us.front();
            const double gbps = bytes / (med * 1e-6) / 1e9;
            std::printf("%-6s %7u %5u %10.2f %10.2f %9.1f %7.1f%% %7.1f%%\n",
                        soa ? "soa" : "packed", N, K, med, best, gbps,
                        100.0 * gbps / stream_gbps, 100.0 * gbps / 1638.0);
        }
    }
    HIP_OK(hipEventDestroy(e0));
    HIP_OK(hipEventDestroy(e1));
    HIP_OK(hipStreamDestroy(s));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    int device = 0, warmup = 10, iters = 50, probes = 5;
    double stream_gbps = 1433.34;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(64); }
            return argv[++i];
        };
        if (a == "--bench") do_bench = true;
        else if (a == "--device") device = std::atoi(val("--device"));
        else if (a == "--warmup") warmup = std::atoi(val("--warmup"));
        else if (a == "--iters") iters = std::max(1, std::atoi(val("--iters")));
        else if (a == "--probes") probes = std::max(3, std::atoi(val("--probes")));
        else if (a == "--stream-gbps") stream_gbps = std::atof(val("--stream-gbps"));
        else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); return 64; }
    }
    HIP_OK(hipSetDevice(device));
    return do_bench ? bench(warmup, iters, probes, stream_gbps) : correctness();
}

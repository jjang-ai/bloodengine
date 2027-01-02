// BloodEngine HIP backend: Q8_0 wave32 GEMV correctness and bandwidth test (gfx1201).
// Licensed under the MIT License.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" int32_t be_hip_gemv_q8_0_wave32_packed_f32(const void* d_w, const float* d_x, float* d_y,
                                                      uint32_t N, uint32_t K, void* hip_stream);

namespace {

constexpr uint32_t kBlockBytes = 34u;

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

void sync_ok() { hip_ok(hipDeviceSynchronize(), "hipDeviceSynchronize"); }

// fp32 -> IEEE binary16 round to nearest even; test scales stay in the normal range.
uint16_t f32_to_f16(float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t expo = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (expo == 0u) {
        return static_cast<uint16_t>(sign);
    }
    const int e = static_cast<int>(expo) - 127 + 15;
    if (e <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (e >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t half_mant = mant >> 13;
    if ((mant >> 12) & 1u) {
        half_mant += 1u;
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (half_mant & 0x3FFu));
}

struct Q8Matrix {
    std::vector<uint8_t> bytes;
    uint32_t n = 0, k = 0, nblocks = 0;
};

// Deterministic weights: every 32-weight block gets a per-row scale of 2^-8..2^-4 and int8 codes.
Q8Matrix build_matrix(uint32_t n, uint32_t k, uint32_t seed) {
    Q8Matrix m;
    m.n = n;
    m.k = k;
    m.nblocks = (k + 31u) / 32u;
    m.bytes.assign(static_cast<size_t>(n) * m.nblocks * kBlockBytes, 0u);
    uint32_t state = seed | 1u;
    auto next = [&state]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    for (uint32_t r = 0u; r < n; ++r) {
        for (uint32_t b = 0u; b < m.nblocks; ++b) {
            uint8_t* blk = &m.bytes[(static_cast<size_t>(r) * m.nblocks + b) * kBlockBytes];
            const float scale = std::ldexp(1.0f, -4 - static_cast<int>(next() % 5u));
            const uint16_t h = f32_to_f16(scale);
            blk[0] = static_cast<uint8_t>(h & 0xFFu);
            blk[1] = static_cast<uint8_t>(h >> 8);
            for (uint32_t j = 0u; j < 32u; ++j) {
                blk[2u + j] = static_cast<uint8_t>((next() >> 11) & 0xFFu);
            }
        }
    }
    return m;
}

float half_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t expo = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0u;
    if (expo == 0u) {
        bits = sign;
    } else {
        bits = sign | ((expo + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

std::vector<double> reference(const Q8Matrix& m, const std::vector<float>& x) {
    std::vector<double> y(m.n, 0.0);
    for (uint32_t r = 0u; r < m.n; ++r) {
        double acc = 0.0;
        for (uint32_t b = 0u; b < m.nblocks; ++b) {
            const uint8_t* blk = &m.bytes[(static_cast<size_t>(r) * m.nblocks + b) * kBlockBytes];
            const double d = static_cast<double>(half_to_f32(static_cast<uint16_t>(blk[0] | (blk[1] << 8))));
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint32_t col = b * 32u + j;
                if (col >= m.k) {
                    break;
                }
                const double q = static_cast<double>(static_cast<int8_t>(blk[2u + j]));
                acc += d * q * static_cast<double>(x[col]);
            }
        }
        y[r] = acc;
    }
    return y;
}

int check_shape(uint32_t n, uint32_t k) {
    const Q8Matrix m = build_matrix(n, k, n * 7919u + k);
    std::vector<float> x(k);
    uint32_t state = 0x9E3779B9u ^ (k * 2654435761u);
    for (uint32_t i = 0u; i < k; ++i) {
        state = state * 1664525u + 1013904223u;
        x[i] = static_cast<float>(static_cast<int32_t>(state) >> 20) / 1024.0f;
    }
    const std::vector<double> ref = reference(m, x);

    void* d_w = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    std::vector<float> y(n, 0.0f);
    hip_ok(hipMalloc(&d_w, m.bytes.size()), "hipMalloc");
    hip_ok(hipMalloc(&d_x, x.size() * sizeof(float)), "hipMalloc");
    hip_ok(hipMalloc(&d_y, n * sizeof(float)), "hipMalloc");
    hip_ok(hipMemcpy(d_w, m.bytes.data(), m.bytes.size(), hipMemcpyHostToDevice), "hipMemcpy");
    hip_ok(hipMemcpy(d_x, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy");
    hip_ok(hipMemset(d_y, 0, n * sizeof(float)), "hipMemset");

    const int32_t rc = be_hip_gemv_q8_0_wave32_packed_f32(d_w, d_x, d_y, n, k, nullptr);
    sync_ok();
    hip_ok(hipMemcpy(y.data(), d_y, n * sizeof(float), hipMemcpyDeviceToHost), "hipMemcpy");

    double worst = 0.0;
    double worst_rel = 0.0;
    for (uint32_t r = 0u; r < n; ++r) {
        const double abs_err = std::fabs(static_cast<double>(y[r]) - ref[r]);
        worst = std::max(worst, abs_err);
        const double denom = std::max(1.0, std::fabs(ref[r]));
        worst_rel = std::max(worst_rel, abs_err / denom);
    }
    // fp32 accumulation over at most 4097 terms: allow 1e-4 relative.
    const bool ok = rc == 0 && worst_rel < 1e-4;
    std::printf("  %s N=%u K=%u rc=%d max_abs=%.3e max_rel=%.3e (got y[0]=%.6f want %.6f)\n",
                ok ? "ok  " : "FAIL", n, k, rc, worst, worst_rel, y[0], ref[0]);
    hip_ok(hipFree(d_w), "hipFree");
    hip_ok(hipFree(d_x), "hipFree");
    hip_ok(hipFree(d_y), "hipFree");
    return ok ? 0 : 1;
}

int bench_shape(uint32_t n, uint32_t k) {
    const Q8Matrix m = build_matrix(n, k, 12345u);
    std::vector<float> x(k, 1.0f);
    void* d_w = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    hip_ok(hipMalloc(&d_w, m.bytes.size()), "hipMalloc");
    hip_ok(hipMalloc(&d_x, x.size() * sizeof(float)), "hipMalloc");
    hip_ok(hipMalloc(&d_y, n * sizeof(float)), "hipMalloc");
    hip_ok(hipMemcpy(d_w, m.bytes.data(), m.bytes.size(), hipMemcpyHostToDevice), "hipMemcpy");
    hip_ok(hipMemcpy(d_x, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy");
    for (int i = 0; i < 10; ++i) {
        be_hip_gemv_q8_0_wave32_packed_f32(d_w, d_x, d_y, n, k, nullptr);
    }
    sync_ok();

    hipEvent_t e0 = nullptr;
    hipEvent_t e1 = nullptr;
    hip_ok(hipEventCreate(&e0), "hipEventCreate");
    hip_ok(hipEventCreate(&e1), "hipEventCreate");
    std::vector<double> gbs;
    for (int i = 0; i < 40; ++i) {
        hip_ok(hipEventRecord(e0), "hipEventRecord");
        be_hip_gemv_q8_0_wave32_packed_f32(d_w, d_x, d_y, n, k, nullptr);
        hip_ok(hipEventRecord(e1), "hipEventRecord");
        hip_ok(hipEventSynchronize(e1), "hipEventSynchronize");
        float ms = 0.0f;
        hip_ok(hipEventElapsedTime(&ms, e0, e1), "hipEventElapsedTime");
        const double bytes = static_cast<double>(m.bytes.size()) + static_cast<double>(k) * 4.0 +
                             static_cast<double>(n) * 4.0;
        gbs.push_back(bytes / (ms * 1.0e6));
    }
    std::sort(gbs.begin(), gbs.end());
    std::printf("  bench N=%u K=%u (%.1f MiB packed): %.1f GB/s median, %.1f GB/s best\n", n, k,
                static_cast<double>(m.bytes.size()) / 1048576.0, gbs[gbs.size() / 2], gbs.back());
    hip_ok(hipFree(d_w), "hipFree");
    hip_ok(hipFree(d_x), "hipFree");
    hip_ok(hipFree(d_y), "hipFree");
    return 0;
}

}  // namespace

int main() {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess) {
        std::printf("no HIP device\n");
        return 77;
    }
    std::printf("device: %s (%s), %d CUs reported, wave%d\n", prop.name, prop.gcnArchName,
                prop.multiProcessorCount, prop.warpSize);

    int failures = 0;
    failures += check_shape(1u, 137u);
    failures += check_shape(7u, 317u);
    failures += check_shape(64u, 1025u);
    failures += check_shape(128u, 4097u);
    failures += check_shape(256u, 4096u);
    failures += check_shape(15u, 32u);
    failures += check_shape(3u, 31u);
    if (failures != 0) {
        std::printf("FAILED %d shapes\n", failures);
        return 1;
    }
    bench_shape(4096u, 4096u);
    bench_shape(4096u, 16384u);
    std::printf("all shapes match the fp64 reference\n");
    return 0;
}

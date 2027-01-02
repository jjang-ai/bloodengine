// BloodEngine HIP backend: Qwen4 hybrid (MoE / GDN / mHC) operator correctness suite + benchmark.
// Licensed under the MIT License.
//
// Default: every kernel family vs an exact CPU FP64 reference over odd / unaligned shapes and
// Qwen4-35B-A3B production shapes.
// --bench [--device N] [--warmup W] [--iters I] [--probes P] [--stream-gbps G]:
//   grouped MoE Q8_0 GEMV (256E top-8, 2048->512 and 512->2048) and the GDN recurrent step
//   (32 x 128 x 128 state). Peak device footprint stays below 512 MiB.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "q8_0_gemv.h"
#include "qwen4_ops.h"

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

// Qwen4-35B-A3B production dimensions.
constexpr uint32_t kHidden = 2048, kInter = 512, kExperts = 256, kTopK = 8;
constexpr uint32_t kHk = 16, kHv = 32, kDk = 128, kDv = 128, kConvC = 8192, kHc = 4, kRank = 256;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) {}
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<uint32_t>(s >> 32);
    }
    float unit() { return (next() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }  // [-1, 1)
};

std::vector<float> rand_vec(size_t n, uint64_t seed, float scale = 1.0f) {
    Rng r(seed);
    std::vector<float> v(n);
    for (auto& x : v) x = scale * r.unit();
    return v;
}

// ------------------------------------------------------------------ device buffer helpers
template <typename T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t count, size_t pad = 0) { alloc(count, pad); }
    Dev(const std::vector<T>& h, size_t pad = 0) {
        alloc(h.size(), pad);
        if (!h.empty()) HIP_OK(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    void alloc(size_t count, size_t pad) {
        n = count;
        HIP_OK(hipMalloc(&p, (count + pad + 1) * sizeof(T)));
    }
    std::vector<T> get() const {
        std::vector<T> h(n);
        if (n) HIP_OK(hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return h;
    }
    void poison() { HIP_OK(hipMemset(p, 0xFF, n * sizeof(T))); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { (void)hipFree(p); }
};

// Uploads `h` at a +1-element offset so the device pointer is 4-byte but not 16-byte aligned.
template <typename T>
struct DevShifted {
    Dev<T> raw;
    T* p;
    explicit DevShifted(const std::vector<T>& h) : raw(h.size() + 1) {
        p = raw.p + 1;
        if (!h.empty()) HIP_OK(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
};

// ------------------------------------------------------------------ comparison / reporting
int g_fail = 0, g_total = 0;

// |gpu - ref| <= atol + rtol * (|ref| + mag)   (mag: optional conditioning term, e.g. sum|terms|)
bool compare(const char* what, const std::vector<float>& got, const std::vector<double>& ref,
             double atol, double rtol, const std::vector<double>* mag = nullptr, int32_t rc = 0) {
    double max_abs = 0.0, max_rel = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double err = std::fabs(g - ref[i]);
        const double scale = std::fabs(ref[i]) + (mag ? (*mag)[i] : 0.0);
        if (!(err <= atol + rtol * scale)) ++bad;
        max_abs = std::isfinite(err) ? std::max(max_abs, err) : INFINITY;
        if (std::fabs(ref[i]) > 1e-30) max_rel = std::max(max_rel, err / std::fabs(ref[i]));
    }
    const bool pass = rc == 0 && bad == 0 && got.size() == ref.size();
    ++g_total;
    if (!pass) ++g_fail;
    std::printf("%-58s n=%-8zu max_abs=%.3e max_rel=%.3e rc=%d %s\n", what, ref.size(), max_abs,
                max_rel, rc, pass ? "PASS" : "FAIL");
    return pass;
}

void expect_rc(const char* what, int32_t got, int32_t want) {
    ++g_total;
    const bool pass = got == want;
    if (!pass) ++g_fail;
    std::printf("%-58s rc=%d want=%d %s\n", what, got, want, pass ? "PASS" : "FAIL");
}

double sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu64(double x) { return x * sig64(x); }
double softplus64(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }
double bf16_64(uint16_t h) {
    const uint32_t b = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
uint16_t f32_to_bf16_rne(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return static_cast<uint16_t>(b >> 16);
}

// ================================================================== 1 / 2. dense GEMV
void test_gemv_f32(uint32_t N, uint32_t K, bool shifted, uint64_t seed) {
    const auto w = rand_vec(static_cast<size_t>(N) * K, seed, 0.5f);
    const auto x = rand_vec(K, seed + 7);
    std::vector<double> ref(N), mag(N);
    for (uint32_t r = 0; r < N; ++r) {
        double a = 0.0, m = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            const double t = static_cast<double>(w[static_cast<size_t>(r) * K + k]) * x[k];
            a += t;
            m += std::fabs(t);
        }
        ref[r] = a;
        mag[r] = m;
    }
    Dev<float> dy(N);
    dy.poison();
    int32_t rc;
    if (shifted) {
        DevShifted<float> dw(w), dx(x);
        rc = be_hip_gemv_f32_f32(dw.p, dx.p, dy.p, N, K, nullptr);
        HIP_OK(hipDeviceSynchronize());
    } else {
        Dev<float> dw(w), dx(x);
        rc = be_hip_gemv_f32_f32(dw.p, dx.p, dy.p, N, K, nullptr);
        HIP_OK(hipDeviceSynchronize());
    }
    char name[128];
    std::snprintf(name, sizeof name, "gemv_f32 N=%u K=%u%s", N, K, shifted ? " unaligned" : "");
    compare(name, dy.get(), ref, 1e-6, 1e-5, &mag, rc);
}

void test_gemv_bf16(uint32_t N, uint32_t K, bool shifted, uint64_t seed) {
    const auto wf = rand_vec(static_cast<size_t>(N) * K, seed, 0.5f);
    std::vector<uint16_t> w(wf.size());
    for (size_t i = 0; i < wf.size(); ++i) w[i] = f32_to_bf16_rne(wf[i]);
    const auto x = rand_vec(K, seed + 11);
    std::vector<double> ref(N), mag(N);
    for (uint32_t r = 0; r < N; ++r) {
        double a = 0.0, m = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            const double t = bf16_64(w[static_cast<size_t>(r) * K + k]) * x[k];
            a += t;
            m += std::fabs(t);
        }
        ref[r] = a;
        mag[r] = m;
    }
    Dev<float> dy(N);
    dy.poison();
    int32_t rc;
    if (shifted) {
        DevShifted<uint16_t> dw(w);
        DevShifted<float> dx(x);
        rc = be_hip_gemv_bf16_f32(dw.p, dx.p, dy.p, N, K, nullptr);
        HIP_OK(hipDeviceSynchronize());
    } else {
        Dev<uint16_t> dw(w);
        Dev<float> dx(x);
        rc = be_hip_gemv_bf16_f32(dw.p, dx.p, dy.p, N, K, nullptr);
        HIP_OK(hipDeviceSynchronize());
    }
    char name[128];
    std::snprintf(name, sizeof name, "gemv_bf16 N=%u K=%u%s", N, K, shifted ? " unaligned" : "");
    compare(name, dy.get(), ref, 1e-6, 1e-5, &mag, rc);
}

// ================================================================== 3. router
enum class LogitPattern { Random, Ties, NonFinite };

void test_router(uint32_t n, uint32_t top_k, uint32_t renorm, LogitPattern pat, uint64_t seed) {
    Rng r(seed);
    std::vector<float> lg(n);
    for (uint32_t i = 0; i < n; ++i) {
        lg[i] = 4.0f * r.unit();
        if (pat == LogitPattern::Ties) lg[i] = 0.25f * static_cast<float>(r.next() % 5u);
    }
    if (pat == LogitPattern::NonFinite && n >= 8) {
        lg[1] = NAN;
        lg[n / 2] = -INFINITY;
        lg[n - 1] = -INFINITY;
        lg[n / 3] = 3.5f;
        lg[n / 3 + 1] = 3.5f;
    }
    // FP64 reference with the kernel's sanitisation: NaN -> -inf, +inf -> FLT_MAX.
    std::vector<double> v(n);
    double m = -INFINITY;
    for (uint32_t i = 0; i < n; ++i) {
        double x = lg[i];
        if (std::isnan(x)) x = -INFINITY;
        x = std::min(x, static_cast<double>(FLT_MAX));
        v[i] = x;
        m = std::max(m, x);
    }
    if (m == -INFINITY) m = 0.0;
    double s = 0.0;
    std::vector<double> p(n);
    for (uint32_t i = 0; i < n; ++i) s += (p[i] = std::exp(v[i] - m));
    for (auto& x : p) x = s > 0.0 ? x / s : 0.0;
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    // Selection key is the (sanitised, float) logit; ties -> lowest index.
    std::stable_sort(order.begin(), order.end(),
                     [&](uint32_t a, uint32_t b) { return v[a] > v[b]; });
    std::vector<double> wref(top_k);
    double ws = 0.0;
    for (uint32_t k = 0; k < top_k; ++k) ws += (wref[k] = p[order[k]]);
    if (renorm && ws > 0.0)
        for (auto& x : wref) x /= ws;

    Dev<float> dl(lg);
    Dev<int32_t> di(top_k);
    Dev<float> dw(top_k);
    di.poison();
    dw.poison();
    const int32_t rc = be_hip_moe_topk_router_f32(dl.p, n, top_k, renorm, di.p, dw.p, nullptr);
    HIP_OK(hipDeviceSynchronize());
    const auto ids = di.get();
    uint32_t id_bad = 0;
    for (uint32_t k = 0; k < top_k; ++k)
        if (ids[k] != static_cast<int32_t>(order[k])) ++id_bad;
    const char* pn = pat == LogitPattern::Random ? "random" : (pat == LogitPattern::Ties ? "ties" : "nonfinite");
    char name[128];
    std::snprintf(name, sizeof name, "router ids n=%u k=%u renorm=%u %s", n, top_k, renorm, pn);
    ++g_total;
    if (id_bad || rc) ++g_fail;
    std::printf("%-58s mismatches=%u rc=%d %s\n", name, id_bad, rc, (id_bad || rc) ? "FAIL" : "PASS");
    std::snprintf(name, sizeof name, "router wts n=%u k=%u renorm=%u %s", n, top_k, renorm, pn);
    compare(name, dw.get(), wref, 1e-7, 2e-6, nullptr, rc);
}

// ================================================================== 4. grouped MoE Q8_0 GEMV
struct Q8Experts {
    uint32_t E, N, K, nb;
    std::vector<int8_t> qs;
    std::vector<uint16_t> sc;
    Q8Experts(uint32_t e, uint32_t n, uint32_t k, uint64_t seed)
        : E(e), N(n), K(k), nb(be_q8_0_nblocks(k)),
          qs(static_cast<size_t>(e) * n * nb * 32), sc(static_cast<size_t>(e) * n * nb) {
        Rng r(seed);
        for (auto& q : qs) q = static_cast<int8_t>(r.next() >> 24);
        for (auto& s : sc) s = be_f32_to_f16(0.01f * (0.25f + std::fabs(r.unit())) * ((r.next() & 1u) ? -1.0f : 1.0f));
    }
    // FP64 dot of expert row with x (only the first K weights of each row are meaningful).
    void row_ref(uint32_t e, uint32_t n, const float* x, double& y, double& mag) const {
        const size_t row = static_cast<size_t>(e) * N + n;
        y = 0.0;
        mag = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const double d = be_f16_to_f64(sc[row * nb + b]);
            double part = 0.0, pm = 0.0;
            for (uint32_t i = 0; i < 32u && b * 32u + i < K; ++i) {
                const double t = static_cast<double>(qs[(row * nb + b) * 32 + i]) * x[b * 32u + i];
                part += t;
                pm += std::fabs(t);
            }
            y += d * part;
            mag += std::fabs(d) * pm;
        }
    }
};

void test_moe_q8(uint32_t E, uint32_t N, uint32_t K, const std::vector<int32_t>& ids,
                 uint32_t xpe, bool shifted_x, uint64_t seed) {
    const uint32_t top_k = static_cast<uint32_t>(ids.size());
    Q8Experts w(E, N, K, seed);
    const auto x = rand_vec(static_cast<size_t>(xpe ? top_k : 1u) * K, seed + 3);
    std::vector<double> ref(static_cast<size_t>(top_k) * N), mag(ref.size());
    for (uint32_t k = 0; k < top_k; ++k) {
        const float* xs = x.data() + (xpe ? static_cast<size_t>(k) * K : 0u);
        for (uint32_t n = 0; n < N; ++n) {
            double y = 0.0, m = 0.0;
            if (ids[k] >= 0 && static_cast<uint32_t>(ids[k]) < E) w.row_ref(static_cast<uint32_t>(ids[k]), n, xs, y, m);
            ref[static_cast<size_t>(k) * N + n] = y;
            mag[static_cast<size_t>(k) * N + n] = m;
        }
    }
    Dev<int8_t> dq(w.qs);
    Dev<uint16_t> ds(w.sc);
    Dev<int32_t> di(ids);
    Dev<float> dy(static_cast<size_t>(top_k) * N);
    dy.poison();
    int32_t rc;
    if (shifted_x) {
        DevShifted<float> dx(x);
        rc = be_hip_moe_gemv_q8_0_soa_f32(dq.p, ds.p, dx.p, di.p, top_k, E, N, K, xpe, dy.p, nullptr);
        HIP_OK(hipDeviceSynchronize());
    } else {
        Dev<float> dx(x);
        rc = be_hip_moe_gemv_q8_0_soa_f32(dq.p, ds.p, dx.p, di.p, top_k, E, N, K, xpe, dy.p, nullptr);
        HIP_OK(hipDeviceSynchronize());
    }
    char name[128];
    std::snprintf(name, sizeof name, "moe_q8_0 E=%u N=%u K=%u top%u xpe=%u%s", E, N, K, top_k, xpe,
                  shifted_x ? " unaligned-x" : "");
    compare(name, dy.get(), ref, 1e-6, 1e-5, &mag, rc);
}

std::vector<int32_t> distinct_ids(uint32_t E, uint32_t k, uint64_t seed) {
    Rng r(seed);
    std::vector<int32_t> ids;
    while (ids.size() < k) {
        const int32_t e = static_cast<int32_t>(r.next() % E);
        if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
    }
    return ids;
}

// ================================================================== 5. weighted reduce
void test_reduce(uint32_t top_k, uint32_t hidden, bool shexp, bool gate, uint64_t seed) {
    const auto outs = rand_vec(static_cast<size_t>(top_k) * hidden, seed);
    const auto wts = rand_vec(top_k, seed + 1);
    const auto sh = rand_vec(hidden, seed + 2);
    const std::vector<float> gl = {1.75f * Rng(seed + 3).unit()};
    std::vector<double> ref(hidden), mag(hidden);
    const double g = gate ? sig64(gl[0]) : 1.0;
    for (uint32_t d = 0; d < hidden; ++d) {
        double a = 0.0, m = 0.0;
        for (uint32_t k = 0; k < top_k; ++k) {
            const double t = static_cast<double>(wts[k]) * outs[static_cast<size_t>(k) * hidden + d];
            a += t;
            m += std::fabs(t);
        }
        if (shexp) {
            a += g * sh[d];
            m += std::fabs(g * sh[d]);
        }
        ref[d] = a;
        mag[d] = m;
    }
    Dev<float> dO(outs), dW(wts), dS(sh), dG(gl), dOut(hidden);
    dOut.poison();
    const int32_t rc = be_hip_moe_weighted_reduce_f32(dO.p, dW.p, top_k, hidden, shexp ? dS.p : nullptr,
                                                      gate ? dG.p : nullptr, dOut.p, nullptr);
    HIP_OK(hipDeviceSynchronize());
    char name[128];
    std::snprintf(name, sizeof name, "moe_reduce top%u hidden=%u shexp=%d gate=%d", top_k, hidden,
                  shexp ? 1 : 0, gate ? 1 : 0);
    compare(name, dOut.get(), ref, 1e-7, 1e-6, &mag, rc);
}

// ================================================================== 6. conv1d
void test_conv(uint32_t M, uint32_t C, uint32_t Kc, uint32_t silu, uint64_t seed) {
    const auto x = rand_vec(static_cast<size_t>(M) * C, seed);
    const auto w = rand_vec(static_cast<size_t>(C) * Kc, seed + 1, 0.5f);
    const auto st0 = rand_vec(static_cast<size_t>(Kc - 1) * C, seed + 2);
    std::vector<double> yref(static_cast<size_t>(M) * C), sref(st0.size()), ymag(yref.size());
    for (uint32_t c = 0; c < C; ++c) {
        std::vector<double> win(Kc);
        for (uint32_t k = 0; k + 1 < Kc; ++k) win[k] = st0[static_cast<size_t>(k) * C + c];
        for (uint32_t m = 0; m < M; ++m) {
            win[Kc - 1] = x[static_cast<size_t>(m) * C + c];
            double a = 0.0, mg = 0.0;
            for (uint32_t k = 0; k < Kc; ++k) {
                a += static_cast<double>(w[static_cast<size_t>(c) * Kc + k]) * win[k];
                mg += std::fabs(static_cast<double>(w[static_cast<size_t>(c) * Kc + k]) * win[k]);
            }
            yref[static_cast<size_t>(m) * C + c] = silu ? silu64(a) : a;
            ymag[static_cast<size_t>(m) * C + c] = mg;
            for (uint32_t k = 0; k + 1 < Kc; ++k) win[k] = win[k + 1];
        }
        for (uint32_t k = 0; k + 1 < Kc; ++k) sref[static_cast<size_t>(k) * C + c] = win[k];
    }
    Dev<float> dx(x), dw(w), ds(st0), dy(yref.size());
    dy.poison();
    const int32_t rc = be_hip_gdn_conv1d_silu_f32(dx.p, dw.p, Kc > 1 ? ds.p : nullptr, dy.p, M, C, Kc,
                                                  silu, nullptr);
    HIP_OK(hipDeviceSynchronize());
    char name[128];
    std::snprintf(name, sizeof name, "conv1d M=%u C=%u K=%u silu=%u y", M, C, Kc, silu);
    compare(name, dy.get(), yref, 1e-7, 2e-6, &ymag, rc);
    if (Kc > 1) {
        std::snprintf(name, sizeof name, "conv1d M=%u C=%u K=%u silu=%u state", M, C, Kc, silu);
        compare(name, ds.get(), sref, 0.0, 0.0, nullptr, rc);  // pure data movement: bit-exact
    }
}

// ================================================================== 7. GDN recurrence
void test_gdn(uint32_t M, uint32_t Hk, uint32_t Hv, uint32_t Dk, uint32_t Dv, uint32_t tiled,
              uint64_t seed) {
    const float eps = 1e-6f;
    const size_t stride = 2ull * Hk * Dk + static_cast<size_t>(Hv) * Dv;
    const auto qkv = rand_vec(M * stride, seed);
    const auto a = rand_vec(static_cast<size_t>(M) * Hv, seed + 1, 3.0f);
    const auto b = rand_vec(static_cast<size_t>(M) * Hv, seed + 2, 3.0f);
    const auto alog = rand_vec(Hv, seed + 3, 1.0f);
    const auto dtb = rand_vec(Hv, seed + 4, 1.0f);
    const auto st0 = rand_vec(static_cast<size_t>(Hv) * Dk * Dv, seed + 5, 0.2f);
    std::vector<double> S(st0.begin(), st0.end());
    std::vector<double> yref(static_cast<size_t>(M) * Hv * Dv);
    const double inv_sqrt_dk = 1.0 / std::sqrt(static_cast<double>(Dk));
    for (uint32_t m = 0; m < M; ++m) {
        const float* row = qkv.data() + m * stride;
        for (uint32_t hv = 0; hv < Hv; ++hv) {
            const uint32_t hk = tiled ? hv % Hk : hv / (Hv / Hk);
            const float* q = row + static_cast<size_t>(hk) * Dk;
            const float* k = row + static_cast<size_t>(Hk) * Dk + static_cast<size_t>(hk) * Dk;
            const float* v = row + 2ull * Hk * Dk + static_cast<size_t>(hv) * Dv;
            double qq = 0.0, kk = 0.0;
            for (uint32_t j = 0; j < Dk; ++j) {
                qq += static_cast<double>(q[j]) * q[j];
                kk += static_cast<double>(k[j]) * k[j];
            }
            const double qs = inv_sqrt_dk / std::sqrt(qq + eps), ks = 1.0 / std::sqrt(kk + eps);
            const size_t gi = static_cast<size_t>(m) * Hv + hv;
            const double dec = std::exp(-std::exp(static_cast<double>(alog[hv])) *
                                        softplus64(static_cast<double>(a[gi]) + dtb[hv]));
            const double beta = sig64(b[gi]);
            double* Sh = S.data() + static_cast<size_t>(hv) * Dk * Dv;
            for (uint32_t c = 0; c < Dv; ++c) {
                double pred = 0.0;
                for (uint32_t j = 0; j < Dk; ++j) pred += k[j] * ks * Sh[static_cast<size_t>(j) * Dv + c] * dec;
                const double delta = beta * (v[c] - pred);
                double y = 0.0;
                for (uint32_t j = 0; j < Dk; ++j) {
                    double& sj = Sh[static_cast<size_t>(j) * Dv + c];
                    sj = sj * dec + k[j] * ks * delta;
                    y += q[j] * qs * sj;
                }
                yref[gi * Dv + c] = y;
            }
        }
    }
    Dev<float> dqkv(qkv), da(a), db(b), dal(alog), ddt(dtb), dst(st0), dy(yref.size());
    dy.poison();
    const int32_t rc = be_hip_gdn_recurrence_f32(dqkv.p, da.p, db.p, dal.p, ddt.p, dst.p, dy.p, M, Hk,
                                                 Hv, Dk, Dv, tiled, eps, nullptr);
    HIP_OK(hipDeviceSynchronize());
    char name[128];
    std::snprintf(name, sizeof name, "gdn M=%u Hk=%u Hv=%u Dk=%u Dv=%u tiled=%u y", M, Hk, Hv, Dk, Dv, tiled);
    compare(name, dy.get(), yref, 2e-5, 2e-4, nullptr, rc);
    std::snprintf(name, sizeof name, "gdn M=%u Hk=%u Hv=%u Dk=%u Dv=%u tiled=%u state", M, Hk, Hv, Dk, Dv, tiled);
    compare(name, dst.get(), S, 2e-5, 2e-4, nullptr, rc);
}

// ================================================================== 8. gated RMSNorm
void test_gated_rms(uint32_t M, uint32_t H, uint32_t D, uint32_t zsig, bool in_place, uint64_t seed) {
    const float eps = 1e-6f;
    const size_t n = static_cast<size_t>(M) * H * D;
    const auto y = rand_vec(n, seed, 2.0f);
    const auto z = rand_vec(n, seed + 1, 4.0f);
    const auto w = rand_vec(D, seed + 2, 1.5f);
    std::vector<double> ref(n);
    for (size_t r = 0; r < static_cast<size_t>(M) * H; ++r) {
        double ss = 0.0;
        for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(y[r * D + d]) * y[r * D + d];
        const double inv = 1.0 / std::sqrt(ss / D + eps);
        for (uint32_t d = 0; d < D; ++d) {
            const double zv = z[r * D + d];
            ref[r * D + d] = y[r * D + d] * inv * w[d] * (zsig ? sig64(zv) : silu64(zv));
        }
    }
    Dev<float> dy(y), dz(z), dw(w), dout(n);
    dout.poison();
    float* out = in_place ? dy.p : dout.p;
    const int32_t rc = be_hip_gdn_gated_rmsnorm_f32(dy.p, dz.p, dw.p, out, M, H, D, eps, zsig, nullptr);
    HIP_OK(hipDeviceSynchronize());
    char name[128];
    std::snprintf(name, sizeof name, "gated_rmsnorm M=%u H=%u D=%u zsig=%u%s", M, H, D, zsig,
                  in_place ? " in-place" : "");
    compare(name, in_place ? dy.get() : dout.get(), ref, 1e-6, 5e-6, nullptr, rc);
}

// ================================================================== 9. mHC
void test_mhc_rmsnorm(uint32_t M, uint32_t D, uint32_t hc, uint32_t unit, uint64_t seed) {
    const float eps = 1e-6f;
    const size_t n = static_cast<size_t>(M) * hc * D;
    const auto h = rand_vec(n, seed, 3.0f);
    const auto w = rand_vec(static_cast<size_t>(hc) * D, seed + 1, 0.5f);
    std::vector<double> ref(n);
    for (size_t r = 0; r < static_cast<size_t>(M) * hc; ++r) {
        const size_t s = r % hc;
        double ss = 0.0;
        for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(h[r * D + d]) * h[r * D + d];
        const double inv = 1.0 / std::sqrt(ss / D + eps);
        for (uint32_t d = 0; d < D; ++d)
            ref[r * D + d] = h[r * D + d] * inv * ((unit ? 1.0 : 0.0) + w[s * D + d]);
    }
    Dev<float> dh(h), dw(w), du(n);
    du.poison();
    const int32_t rc = be_hip_mhc_rmsnorm_f32(dh.p, dw.p, du.p, M, D, hc, eps, unit, nullptr);
    HIP_OK(hipDeviceSynchronize());
    char name[128];
    std::snprintf(name, sizeof name, "mhc_rmsnorm M=%u D=%u hc=%u unit=%u", M, D, hc, unit);
    compare(name, du.get(), ref, 1e-6, 5e-6, nullptr, rc);
}

void test_mhc_scale_silu(uint32_t n, uint32_t hc, uint64_t seed) {
    const auto a = rand_vec(n, seed, 12.0f);
    std::vector<double> ref(n);
    for (uint32_t i = 0; i < n; ++i) ref[i] = silu64(static_cast<double>(a[i]) / hc);
    Dev<float> da(a);
    const int32_t rc = be_hip_mhc_scale_silu_f32(da.p, n, hc, nullptr);
    HIP_OK(hipDeviceSynchronize());
    char name[128];
    std::snprintf(name, sizeof name, "mhc_scale_silu n=%u hc=%u", n, hc);
    compare(name, da.get(), ref, 1e-7, 2e-6, nullptr, rc);
}

void test_mhc_mix(uint32_t M, uint32_t D, uint32_t hc, uint64_t seed) {
    const size_t n = static_cast<size_t>(M) * hc * D;
    const auto mp = rand_vec(n, seed, 6.0f);
    const auto u = rand_vec(n, seed + 1, 2.0f);
    std::vector<double> ref(static_cast<size_t>(M) * D), mag(ref.size());
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t d = 0; d < D; ++d) {
            double a = 0.0, mg = 0.0;
            for (uint32_t s = 0; s < hc; ++s) {
                const size_t at = (static_cast<size_t>(m) * hc + s) * D + d;
                const double t = sig64(mp[at]) * u[at];
                a += t;
                mg += std::fabs(t);
            }
            ref[static_cast<size_t>(m) * D + d] = a / hc;
            mag[static_cast<size_t>(m) * D + d] = mg / hc;
        }
    Dev<float> dm(mp), du(u), dx(ref.size());
    dx.poison();
    const int32_t rc = be_hip_mhc_sigmoid_mix_f32(dm.p, du.p, dx.p, M, D, hc, nullptr);
    HIP_OK(hipDeviceSynchronize());
    char name[128];
    std::snprintf(name, sizeof name, "mhc_sigmoid_mix M=%u D=%u hc=%u", M, D, hc);
    compare(name, dx.get(), ref, 1e-7, 2e-6, &mag, rc);
}

void test_mhc_inject(uint32_t M, uint32_t D, uint32_t hc, uint64_t seed) {
    const size_t n = static_cast<size_t>(M) * hc * D;
    const auto h = rand_vec(n, seed, 2.0f);
    const auto inj = rand_vec(static_cast<size_t>(M) * hc, seed + 1, 8.0f);
    const auto bo = rand_vec(static_cast<size_t>(M) * D, seed + 2, 2.0f);
    std::vector<double> ref(n), mag(n);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t s = 0; s < hc; ++s) {
            const double g = 2.0 * sig64(static_cast<double>(inj[static_cast<size_t>(m) * hc + s]) / hc);
            for (uint32_t d = 0; d < D; ++d) {
                const size_t at = (static_cast<size_t>(m) * hc + s) * D + d;
                const double t = g * bo[static_cast<size_t>(m) * D + d];
                ref[at] = h[at] + t;
                mag[at] = std::fabs(h[at]) + std::fabs(t);
            }
        }
    Dev<float> dh(h), di(inj), db(bo);
    const int32_t rc = be_hip_mhc_inject_add_f32(dh.p, di.p, db.p, M, D, hc, nullptr);
    HIP_OK(hipDeviceSynchronize());
    char name[128];
    std::snprintf(name, sizeof name, "mhc_inject_add M=%u D=%u hc=%u", M, D, hc);
    compare(name, dh.get(), ref, 1e-7, 2e-6, &mag, rc);
}

// ================================================================== 10. sigmoid gate
void test_mul_gate(uint32_t n, uint64_t seed) {
    const auto x = rand_vec(n, seed, 3.0f);
    const auto g = rand_vec(n, seed + 1, 30.0f);
    std::vector<double> ref(n);
    for (uint32_t i = 0; i < n; ++i) ref[i] = x[i] * sig64(g[i]);
    Dev<float> dx(x), dg(g);
    const int32_t rc = be_hip_mul_sigmoid_gate_f32(dx.p, dg.p, n, nullptr);
    HIP_OK(hipDeviceSynchronize());
    char name[128];
    std::snprintf(name, sizeof name, "mul_sigmoid_gate n=%u", n);
    compare(name, dx.get(), ref, 1e-30, 2e-6, nullptr, rc);
}

// ================================================================== argument validation
void test_args() {
    float* f = reinterpret_cast<float*>(static_cast<uintptr_t>(256));
    int32_t* ip = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(256));
    const int8_t* q_mis = reinterpret_cast<const int8_t*>(static_cast<uintptr_t>(264));
    const uint16_t* s_ok = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(256));
    expect_rc("args gemv_f32 null x", be_hip_gemv_f32_f32(f, nullptr, f, 4, 4, nullptr), -1);
    expect_rc("args gemv_f32 N=0 no-op", be_hip_gemv_f32_f32(nullptr, nullptr, nullptr, 0, 4, nullptr), 0);
    expect_rc("args gemv_bf16 null w", be_hip_gemv_bf16_f32(nullptr, f, f, 4, 4, nullptr), -1);
    expect_rc("args router top_k=0", be_hip_moe_topk_router_f32(f, 8, 0, 0, ip, f, nullptr), -1);
    expect_rc("args router top_k>n", be_hip_moe_topk_router_f32(f, 4, 5, 0, ip, f, nullptr), -1);
    expect_rc("args router top_k=33", be_hip_moe_topk_router_f32(f, 256, 33, 0, ip, f, nullptr), -1);
    expect_rc("args router n=1025", be_hip_moe_topk_router_f32(f, 1025, 8, 0, ip, f, nullptr), -1);
    expect_rc("args moe qs misaligned",
              be_hip_moe_gemv_q8_0_soa_f32(q_mis, s_ok, f, ip, 8, 256, 512, 2048, 0, f, nullptr), -2);
    expect_rc("args moe null ids",
              be_hip_moe_gemv_q8_0_soa_f32(nullptr, s_ok, f, nullptr, 8, 256, 512, 2048, 0, f, nullptr), -1);
    expect_rc("args conv K_conv=9", be_hip_gdn_conv1d_silu_f32(f, f, f, f, 1, 8, 9, 1, nullptr), -1);
    expect_rc("args conv K_conv=0", be_hip_gdn_conv1d_silu_f32(f, f, f, f, 1, 8, 0, 1, nullptr), -1);
    expect_rc("args conv null state K=4", be_hip_gdn_conv1d_silu_f32(f, f, nullptr, f, 1, 8, 4, 1, nullptr), -1);
    expect_rc("args gdn D_k=257",
              be_hip_gdn_recurrence_f32(f, f, f, f, f, f, f, 1, 1, 1, 257, 8, 0, 1e-6f, nullptr), -1);
    expect_rc("args gdn H_v%H_k",
              be_hip_gdn_recurrence_f32(f, f, f, f, f, f, f, 1, 3, 4, 8, 8, 0, 1e-6f, nullptr), -1);
    expect_rc("args mhc hc=0", be_hip_mhc_rmsnorm_f32(f, f, f, 1, 8, 0, 1e-6f, 0, nullptr), -1);
    expect_rc("args mhc_scale hc=0", be_hip_mhc_scale_silu_f32(f, 8, 0, nullptr), -1);
    expect_rc("args mul_gate null", be_hip_mul_sigmoid_gate_f32(f, nullptr, 8, nullptr), -1);
}

int correctness() {
    uint64_t seed = 1;
    test_args();

    const uint32_t odd[] = {1, 137, 317, 1025, 4097};
    // 1 / 2: dense GEMV (odd shapes, unaligned pointers, production router / gates / bf16 proj).
    for (uint32_t N : {1u, 137u, 317u})
        for (uint32_t K : odd) {
            test_gemv_f32(N, K, false, seed++);
            test_gemv_bf16(N, K, false, seed++);
        }
    for (uint32_t K : {1024u, 4096u, 137u}) {
        test_gemv_f32(137, K, true, seed++);
        test_gemv_bf16(137, K, true, seed++);
    }
    test_gemv_f32(1025, 4097, false, seed++);
    test_gemv_bf16(4097, 1025, false, seed++);
    test_gemv_f32(kExperts, kHidden, false, seed++);         // MoE router
    test_gemv_f32(1, kHidden, false, seed++);                // shared-expert gate
    test_gemv_bf16(2 * kHv, kHidden, false, seed++);         // ssm_beta_alpha
    test_gemv_bf16(kRank, kHc * kHidden, false, seed++);     // hc down (hc*H -> rank)
    test_gemv_bf16(kHc * kHidden, kRank, false, seed++);     // hc up (rank -> hc*H)
    test_gemv_bf16(kHc * kHc + kHc, kHc * kHidden, false, seed++);  // output_hc mixer logits

    // 3: router.
    for (uint32_t renorm : {0u, 1u}) {
        test_router(1, 1, renorm, LogitPattern::Random, seed++);
        test_router(137, 5, renorm, LogitPattern::Random, seed++);
        test_router(317, 32, renorm, LogitPattern::Ties, seed++);
        test_router(1024, 32, renorm, LogitPattern::Random, seed++);
        test_router(kExperts, kTopK, renorm, LogitPattern::Random, seed++);
        test_router(kExperts, kTopK, renorm, LogitPattern::Ties, seed++);
        test_router(kExperts, kTopK, renorm, LogitPattern::NonFinite, seed++);
    }

    // 4: grouped MoE Q8_0 GEMV.
    for (uint32_t xpe : {0u, 1u}) {
        test_moe_q8(3, 1, 1, {2, 0}, xpe, false, seed++);
        test_moe_q8(5, 137, 317, {4, 1, 4}, xpe, false, seed++);            // duplicate expert
        test_moe_q8(4, 317, 1025, {3, -1, 0, 7}, xpe, false, seed++);       // invalid ids -> 0
        test_moe_q8(2, 1025, 137, {1, 0}, xpe, true, seed++);
        test_moe_q8(3, 4097, 1025, {2, 1}, xpe, xpe != 0u, seed++);
        test_moe_q8(6, 255, 4097, {5, 0, 3}, xpe, false, seed++);
        test_moe_q8(6, 256, 4096, {5, 0, 3}, xpe, true, seed++);
    }
    // Production (one 264 MiB expert tensor resident at a time).
    test_moe_q8(kExperts, kInter, kHidden, distinct_ids(kExperts, kTopK, seed), 0, false, seed + 1);
    seed += 2;
    test_moe_q8(kExperts, kHidden, kInter, distinct_ids(kExperts, kTopK, seed), 1, false, seed + 1);
    seed += 2;

    // 5: weighted reduce.
    for (uint32_t hidden : odd) {
        test_reduce(1, hidden, false, false, seed++);
        test_reduce(3, hidden, true, true, seed++);
    }
    test_reduce(kTopK, kHidden, true, true, seed++);
    test_reduce(kTopK, kHidden, true, false, seed++);
    test_reduce(kTopK, kHidden, false, false, seed++);

    // 6: conv1d.
    for (uint32_t silu : {0u, 1u}) {
        test_conv(1, 1, 1, silu, seed++);
        test_conv(1, 137, 4, silu, seed++);
        test_conv(7, 317, 4, silu, seed++);
        test_conv(3, 1025, 8, silu, seed++);
        test_conv(5, 4097, 2, silu, seed++);
        test_conv(2, 137, 3, silu, seed++);
        test_conv(1, kConvC, 4, silu, seed++);
        test_conv(7, kConvC, 4, silu, seed++);
    }

    // 7: GDN recurrence.
    for (uint32_t tiled : {0u, 1u}) {
        test_gdn(1, 1, 1, 1, 1, tiled, seed++);
        test_gdn(3, 2, 6, 137, 67, tiled, seed++);
        test_gdn(2, 3, 3, 256, 317, tiled, seed++);
        test_gdn(4, 1, 2, 9, 1025, tiled, seed++);
        test_gdn(1, kHk, kHv, kDk, kDv, tiled, seed++);
        test_gdn(7, kHk, kHv, kDk, kDv, tiled, seed++);
    }

    // 8: gated RMSNorm.
    for (uint32_t zsig : {0u, 1u}) {
        test_gated_rms(1, 1, 1, zsig, false, seed++);
        test_gated_rms(3, 5, 137, zsig, false, seed++);
        test_gated_rms(2, 3, 1025, zsig, true, seed++);
        test_gated_rms(1, kHv, kDv, zsig, false, seed++);
        test_gated_rms(7, kHv, kDv, zsig, true, seed++);
    }

    // 9: mHC.
    for (uint32_t unit : {0u, 1u}) {
        test_mhc_rmsnorm(1, 1, 1, unit, seed++);
        test_mhc_rmsnorm(3, 137, kHc, unit, seed++);
        test_mhc_rmsnorm(2, 4097, 3, unit, seed++);
        test_mhc_rmsnorm(1, kHidden, kHc, unit, seed++);
        test_mhc_rmsnorm(7, kHidden, kHc, unit, seed++);
    }
    for (uint32_t n : odd) test_mhc_scale_silu(n, kHc, seed++);
    test_mhc_scale_silu(kRank, kHc, seed++);
    test_mhc_scale_silu(7 * kRank, 3, seed++);
    for (uint32_t D : odd) {
        test_mhc_mix(1, D, kHc, seed++);
        test_mhc_inject(1, D, kHc, seed++);
    }
    test_mhc_mix(7, kHidden, kHc, seed++);
    test_mhc_mix(2, 317, 3, seed++);
    test_mhc_inject(7, kHidden, kHc, seed++);
    test_mhc_inject(2, 317, 3, seed++);

    // 10: sigmoid gate.
    for (uint32_t n : odd) test_mul_gate(n, seed++);
    test_mul_gate(kHv * kDv * 8, seed++);

    std::printf("%d / %d checks passed: %s\n", g_total - g_fail, g_total,
                g_fail ? "SOME FAILED" : "ALL PASS");
    return g_fail ? 1 : 0;
}

// ================================================================== benchmark
struct Timer {
    hipStream_t s;
    hipEvent_t e0, e1;
    Timer() {
        HIP_OK(hipStreamCreate(&s));
        HIP_OK(hipEventCreate(&e0));
        HIP_OK(hipEventCreate(&e1));
    }
    ~Timer() {
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
        (void)hipStreamDestroy(s);
    }
    template <typename F>
    void run(const char* label, double bytes, int warmup, int iters, int probes, double stream_gbps,
             F&& launch) {
        for (int i = 0; i < warmup; ++i)
            if (launch(s) != 0) {
                std::fprintf(stderr, "%s: launch failed\n", label);
                std::exit(3);
            }
        HIP_OK(hipStreamSynchronize(s));
        std::vector<double> us;
        for (int p = 0; p < probes; ++p) {
            HIP_OK(hipEventRecord(e0, s));
            for (int i = 0; i < iters; ++i) (void)launch(s);
            HIP_OK(hipEventRecord(e1, s));
            HIP_OK(hipEventSynchronize(e1));
            float ms = 0.0f;
            HIP_OK(hipEventElapsedTime(&ms, e0, e1));
            us.push_back(1000.0 * ms / iters);
        }
        std::sort(us.begin(), us.end());
        const double med = us[us.size() / 2], best = us.front();
        const double gbps = bytes / (med * 1e-6) / 1e9;
        std::printf("%-44s %10.2f %10.2f %9.1f %7.1f%%\n", label, med, best, gbps,
                    100.0 * gbps / stream_gbps);
    }
};

int bench(int warmup, int iters, int probes, double stream_gbps) {
    Timer t;
    std::printf("%-44s %10s %10s %9s %8s\n", "kernel (Qwen4-35B-A3B decode)", "median_us", "best_us",
                "GB/s", "%STREAM");
    const std::vector<int32_t> ids = distinct_ids(kExperts, kTopK, 77);
    Dev<int32_t> dids(ids);
    // Grouped MoE Q8_0 GEMV: one expert tensor resident at a time (264 MiB each).
    const struct { uint32_t N, K, xpe; const char* label; } moe[] = {
        {kInter, kHidden, 0u, "moe_q8_0 gate/up 256E top8 2048->512"},
        {kHidden, kInter, 1u, "moe_q8_0 down    256E top8 512->2048"},
    };
    for (const auto& c : moe) {
        const uint32_t nb = be_q8_0_nblocks(c.K);
        const size_t nq = static_cast<size_t>(kExperts) * c.N * nb * 32;
        Dev<int8_t> dq(nq);
        Dev<uint16_t> ds(static_cast<size_t>(kExperts) * c.N * nb);
        HIP_OK(hipMemset(dq.p, 0x35, nq));
        HIP_OK(hipMemset(ds.p, 0x1C, ds.n * 2));  // fp16 0x1C1C ~ 3.9e-3
        Dev<float> dx(rand_vec(static_cast<size_t>(c.xpe ? kTopK : 1u) * c.K, 5));
        Dev<float> dy(static_cast<size_t>(kTopK) * c.N);
        const double bytes = static_cast<double>(kTopK) * c.N * nb * 34.0 +
                             4.0 * (c.xpe ? kTopK : 1u) * c.K + 4.0 * kTopK * c.N;
        t.run(c.label, bytes, warmup, iters, probes, stream_gbps, [&](hipStream_t s) {
            return be_hip_moe_gemv_q8_0_soa_f32(dq.p, ds.p, dx.p, dids.p, kTopK, kExperts, c.N, c.K,
                                                c.xpe, dy.p, s);
        });
    }
    // GDN recurrent step: 32 x 128 x 128 FP32 state (read + write once per step).
    {
        const size_t stride = 2ull * kHk * kDk + static_cast<size_t>(kHv) * kDv;
        Dev<float> dqkv(rand_vec(stride, 1)), da(rand_vec(kHv, 2)), db(rand_vec(kHv, 3));
        Dev<float> dal(rand_vec(kHv, 4)), ddt(rand_vec(kHv, 5));
        Dev<float> dst(rand_vec(static_cast<size_t>(kHv) * kDk * kDv, 6, 0.1f));
        Dev<float> dy(static_cast<size_t>(kHv) * kDv);
        const double bytes = 2.0 * 4.0 * kHv * kDk * kDv + 4.0 * stride + 4.0 * kHv * kDv;
        for (uint32_t tiled : {0u, 1u}) {
            t.run(tiled ? "gdn_recurrence M=1 32x128x128 tiled_v=1" : "gdn_recurrence M=1 32x128x128 tiled_v=0",
                  bytes, warmup, iters, probes, stream_gbps, [&](hipStream_t s) {
                      return be_hip_gdn_recurrence_f32(dqkv.p, da.p, db.p, dal.p, ddt.p, dst.p, dy.p, 1,
                                                       kHk, kHv, kDk, kDv, tiled, 1e-6f, s);
                  });
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    int device = 0, warmup = 10, iters = 50, probes = 5;
    double stream_gbps = 1352.7;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(64);
            }
            return argv[++i];
        };
        if (a == "--bench") do_bench = true;
        else if (a == "--device") device = std::atoi(val("--device"));
        else if (a == "--warmup") warmup = std::max(0, std::atoi(val("--warmup")));
        else if (a == "--iters") iters = std::max(1, std::atoi(val("--iters")));
        else if (a == "--probes") probes = std::max(1, std::atoi(val("--probes")));
        else if (a == "--stream-gbps") stream_gbps = std::atof(val("--stream-gbps"));
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 64;
        }
    }
    HIP_OK(hipSetDevice(device));
    return do_bench ? bench(warmup, iters, probes, stream_gbps) : correctness();
}

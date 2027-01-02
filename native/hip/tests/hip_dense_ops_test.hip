// BloodEngine HIP backend: dense decode operator correctness suite (gfx90a).
// Licensed under the MIT License.
//
// Verifies every dense_ops.h launcher against CPU FP64 references on aligned and odd shapes.
// Usage: hip_dense_ops_test [--device N]
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "dense_ops.h"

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

int g_failures = 0;
int g_checks = 0;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1u) {}
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<uint32_t>(s >> 32);
    }
    float unit() { return (next() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }
};

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        HIP_OK(hipMalloc(reinterpret_cast<void**>(&p), (count ? count : 1) * sizeof(T)));
    }
    DevBuf(const std::vector<T>& h) : DevBuf(h.size()) { upload(h); }
    ~DevBuf() { (void)hipFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& h) {
        HIP_OK(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> h(n);
        HIP_OK(hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return h;
    }
};

void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("  FAIL %s\n", what.c_str());
    }
}

// |got - ref| <= atol + rtol * |ref| for every element; reports the worst offender.
void expect_close(const std::vector<float>& got, const std::vector<double>& ref, double atol,
                  double rtol, const std::string& what) {
    ++g_checks;
    double worst = 0.0;
    size_t worst_i = 0;
    bool ok = got.size() == ref.size();
    for (size_t i = 0; ok && i < ref.size(); ++i) {
        const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
        const double lim = atol + rtol * std::fabs(ref[i]);
        if (!(err <= lim)) ok = false;
        const double ratio = (lim > 0.0) ? (err / lim) : (err > 0.0 ? INFINITY : 0.0);
        if (!(ratio <= worst)) {
            worst = ratio;
            worst_i = i;
        }
    }
    if (!ok) {
        ++g_failures;
        std::printf("  FAIL %s: idx %zu got %.9g ref %.9g (err/limit %.3g)\n", what.c_str(),
                    worst_i, worst_i < got.size() ? got[worst_i] : 0.0f,
                    worst_i < ref.size() ? ref[worst_i] : 0.0, worst);
    } else {
        std::printf("  ok   %s (worst err/limit %.3g)\n", what.c_str(), worst);
    }
}

std::vector<float> rand_vec(size_t n, uint64_t seed, float amp = 1.0f) {
    Rng r(seed);
    std::vector<float> v(n);
    for (auto& x : v) x = r.unit() * amp;
    return v;
}

const uint32_t kOddSizes[] = {1u, 137u, 317u, 1024u, 1025u, 2048u, 4097u};

// ---------------------------------------------------------------------------------------------
double h2d(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u, expo = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
    double v = expo == 0u ? std::ldexp(static_cast<double>(mant), -24)
                          : std::ldexp(static_cast<double>(mant | 0x400u), static_cast<int>(expo) - 25);
    return sign ? -v : v;
}

void test_embed() {
    std::printf("embed_q8_0_soa\n");
    for (uint32_t hidden : kOddSizes) {
        const uint32_t vocab = 5u, nb = (hidden + 31u) / 32u;
        Rng r(hidden);
        std::vector<int8_t> qs(static_cast<size_t>(vocab) * nb * 32u);
        std::vector<uint16_t> sc(static_cast<size_t>(vocab) * nb);
        for (auto& q : qs) q = static_cast<int8_t>(r.next() & 0xFFu);
        // finite halves of both signs incl. subnormals and zero (exponent field < 31).
        for (auto& s : sc) s = static_cast<uint16_t>(r.next() % 0x7C00u | ((r.next() & 1u) << 15));
        DevBuf<int8_t> dq(qs);
        DevBuf<uint16_t> ds(sc);
        for (uint32_t tok : {0u, 2u, vocab - 1u}) {
            DevBuf<float> out(hidden);
            expect(be_hip_embed_q8_0_soa_f32(dq.p, ds.p, tok, hidden, out.p, nullptr) == 0,
                   "embed launch");
            HIP_OK(hipDeviceSynchronize());
            const auto got = out.download();
            std::vector<double> ref(hidden);
            for (uint32_t i = 0; i < hidden; ++i) {
                const size_t b = static_cast<size_t>(tok) * nb + i / 32u;
                ref[i] = h2d(sc[b]) * qs[b * 32u + i % 32u];
            }
            expect_close(got, ref, 0.0, 0.0,
                         "embed hidden=" + std::to_string(hidden) + " tok=" + std::to_string(tok));
        }
    }
}

// ---------------------------------------------------------------------------------------------
void ref_rmsnorm(const float* x, const float* w, double* out, uint32_t n, double eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const double inv = 1.0 / std::sqrt(ss / n + eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

void test_rmsnorm() {
    std::printf("rmsnorm\n");
    for (uint32_t n : kOddSizes) {
        for (float amp : {1.0f, 100.0f}) {
            const auto x = rand_vec(n, n * 3u + 1u, amp);
            const auto w = rand_vec(n, n * 5u + 2u, 2.0f);
            DevBuf<float> dx(x), dw(w), dout(n);
            const float eps = 1e-6f;
            expect(be_hip_rmsnorm_f32(dx.p, dw.p, dout.p, n, eps, nullptr) == 0, "rmsnorm launch");
            // in-place variant
            expect(be_hip_rmsnorm_f32(dx.p, dw.p, dx.p, n, eps, nullptr) == 0, "rmsnorm inplace");
            HIP_OK(hipDeviceSynchronize());
            std::vector<double> ref(n);
            ref_rmsnorm(x.data(), w.data(), ref.data(), n, eps);
            const std::string tag = " n=" + std::to_string(n) + " amp=" + std::to_string(int(amp));
            expect_close(dout.download(), ref, 1e-6, 2e-6, "rmsnorm" + tag);
            expect_close(dx.download(), ref, 1e-6, 2e-6, "rmsnorm inplace" + tag);
        }
    }
}

// ---------------------------------------------------------------------------------------------
void ref_norm_rope(std::vector<double>& x, const float* nw, uint32_t rope_dims, uint32_t pos,
                   double base, double eps) {
    const size_t hd = x.size();
    if (nw) {
        double ss = 0.0;
        for (double v : x) ss += v * v;
        const double inv = 1.0 / std::sqrt(ss / hd + eps);
        for (size_t i = 0; i < hd; ++i) x[i] = x[i] * inv * nw[i];
    }
    const uint32_t half = rope_dims / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        const double ang = pos * std::pow(base, -2.0 * i / rope_dims);
        const double c = std::cos(ang), s = std::sin(ang);
        const double a = x[i], b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

struct QkCase {
    uint32_t nh, nkv, hd, rd, pos;
    float base;
    bool qn, kn;
};

void test_qk_norm_rope_kv() {
    std::printf("qk_norm_rope_kv\n");
    const QkCase cases[] = {
        {16, 8, 128, 128, 0, 1000000.0f, true, true},
        {16, 8, 128, 128, 1, 1000000.0f, true, true},
        {16, 8, 128, 128, 4096, 1000000.0f, true, true},
        {16, 8, 128, 128, 317, 10000.0f, false, false},
        {16, 8, 128, 64, 1025, 10000.0f, true, false},
        {4, 1, 64, 64, 131071, 10000.0f, false, true},
        {3, 1, 137, 64, 137, 500000.0f, true, true},
        {2, 2, 256, 256, 4097, 1000000.0f, true, true},
        {1, 1, 80, 0, 9, 10000.0f, true, true},
    };
    const float eps = 1e-6f;
    for (const auto& c : cases) {
        const size_t qn = static_cast<size_t>(c.nh) * c.hd, kn = static_cast<size_t>(c.nkv) * c.hd;
        const size_t cache_n = (static_cast<size_t>(c.pos) + 1u) * kn;
        const auto q = rand_vec(qn, c.pos + 11u, 3.0f);
        const auto k = rand_vec(kn, c.pos + 12u, 3.0f);
        const auto v = rand_vec(kn, c.pos + 13u);
        const auto qw = rand_vec(c.hd, c.hd + 14u, 2.0f);
        const auto kw = rand_vec(c.hd, c.hd + 15u, 2.0f);
        const std::vector<float> sentinel(cache_n, 7.25f);
        DevBuf<float> dq(q), dk(k), dv(v), dqw(qw), dkw(kw), dkc(sentinel), dvc(sentinel);
        expect(be_hip_qk_norm_rope_kv_f32(dq.p, dk.p, dv.p, c.qn ? dqw.p : nullptr,
                                          c.kn ? dkw.p : nullptr, dkc.p, dvc.p, c.nh, c.nkv, c.hd,
                                          c.rd, c.pos, c.base, eps, nullptr) == 0,
               "qk launch");
        HIP_OK(hipDeviceSynchronize());

        std::vector<double> rq(qn), rk(kn);
        for (uint32_t h = 0; h < c.nh; ++h) {
            std::vector<double> x(q.begin() + h * c.hd, q.begin() + (h + 1) * c.hd);
            ref_norm_rope(x, c.qn ? qw.data() : nullptr, c.rd, c.pos, c.base, eps);
            std::copy(x.begin(), x.end(), rq.begin() + h * c.hd);
        }
        for (uint32_t h = 0; h < c.nkv; ++h) {
            std::vector<double> x(k.begin() + h * c.hd, k.begin() + (h + 1) * c.hd);
            ref_norm_rope(x, c.kn ? kw.data() : nullptr, c.rd, c.pos, c.base, eps);
            std::copy(x.begin(), x.end(), rk.begin() + h * c.hd);
        }
        char tag[160];
        std::snprintf(tag, sizeof tag, " nh=%u nkv=%u hd=%u rd=%u pos=%u qn=%d kn=%d", c.nh, c.nkv,
                      c.hd, c.rd, c.pos, c.qn, c.kn);
        // fp32 cos/sin rounding (<= 6e-8 rel) on O(1..10) values.
        expect_close(dq.download(), rq, 2e-6, 2e-6, std::string("q") + tag);
        expect_close(dk.download(), rk, 2e-6, 2e-6, std::string("k") + tag);

        const auto kc = dkc.download(), vc = dvc.download();
        const size_t row = static_cast<size_t>(c.pos) * kn;
        std::vector<float> kc_row(kc.begin() + row, kc.end()), vc_row(vc.begin() + row, vc.end());
        std::vector<double> rv(v.begin(), v.end());
        expect_close(kc_row, rk, 2e-6, 2e-6, std::string("k_cache") + tag);
        expect_close(vc_row, rv, 0.0, 0.0, std::string("v_cache") + tag);
        bool untouched = true;
        for (size_t i = 0; i < row; ++i) untouched &= kc[i] == 7.25f && vc[i] == 7.25f;
        expect(untouched, std::string("cache rows < pos untouched") + tag);
    }
}

// ---------------------------------------------------------------------------------------------
struct SdpaCase {
    uint32_t nh, nkv, hd, seq;
    float qamp;
};

void test_sdpa() {
    std::printf("sdpa_decode\n");
    const SdpaCase cases[] = {
        {16, 8, 128, 1, 1.0f},    {16, 8, 128, 137, 1.0f},  {16, 8, 128, 317, 4.0f},
        {16, 8, 128, 1025, 1.0f}, {16, 8, 128, 4097, 2.0f}, {16, 8, 128, 3, 1.0f},
        {4, 4, 256, 137, 1.0f},   {8, 2, 80, 317, 8.0f},    {6, 3, 137, 1025, 1.0f},
        {2, 1, 1, 5, 1.0f},       {1, 1, 64, 4097, 16.0f},
    };
    for (const auto& c : cases) {
        const size_t kvn = static_cast<size_t>(c.seq) * c.nkv * c.hd;
        const auto q = rand_vec(static_cast<size_t>(c.nh) * c.hd, c.seq + c.hd, c.qamp);
        const auto kc = rand_vec(kvn, c.seq * 7u + 1u);
        const auto vc = rand_vec(kvn, c.seq * 7u + 2u);
        DevBuf<float> dq(q), dk(kc), dv(vc), dout(static_cast<size_t>(c.nh) * c.hd);
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.hd));
        expect(be_hip_sdpa_decode_f32(dq.p, dk.p, dv.p, dout.p, c.nh, c.nkv, c.hd, c.seq, scale,
                                      nullptr) == 0,
               "sdpa launch");
        HIP_OK(hipDeviceSynchronize());

        std::vector<double> ref(static_cast<size_t>(c.nh) * c.hd, 0.0);
        std::vector<double> sc(c.seq);
        const uint32_t group = c.nh / c.nkv;
        for (uint32_t h = 0; h < c.nh; ++h) {
            const uint32_t kvh = h / group;
            double mx = -INFINITY;
            for (uint32_t t = 0; t < c.seq; ++t) {
                const float* kr = kc.data() + (static_cast<size_t>(t) * c.nkv + kvh) * c.hd;
                double d = 0.0;
                for (uint32_t i = 0; i < c.hd; ++i) d += static_cast<double>(q[h * c.hd + i]) * kr[i];
                sc[t] = d * scale;
                mx = std::max(mx, sc[t]);
            }
            double den = 0.0;
            for (uint32_t t = 0; t < c.seq; ++t) den += (sc[t] = std::exp(sc[t] - mx));
            for (uint32_t t = 0; t < c.seq; ++t) {
                const float* vr = vc.data() + (static_cast<size_t>(t) * c.nkv + kvh) * c.hd;
                for (uint32_t i = 0; i < c.hd; ++i) ref[h * c.hd + i] += sc[t] / den * vr[i];
            }
        }
        char tag[128];
        std::snprintf(tag, sizeof tag, "sdpa nh=%u nkv=%u hd=%u seq=%u qamp=%g", c.nh, c.nkv, c.hd,
                      c.seq, c.qamp);
        expect_close(dout.download(), ref, 2e-6, 1e-4, tag);
    }
}

// ---------------------------------------------------------------------------------------------
void test_swiglu_add() {
    std::printf("swiglu / add\n");
    std::vector<uint32_t> sizes(std::begin(kOddSizes), std::end(kOddSizes));
    sizes.push_back(151936u);
    sizes.push_back(1000003u);  // > grid cap * 256: exercises the grid-stride loop
    for (uint32_t n : sizes) {
        auto g = rand_vec(n, n + 21u, 12.0f);
        const auto u = rand_vec(n, n + 22u, 3.0f);
        if (n > 4u) {
            g[0] = 90.0f;   // exp(-g) underflow side
            g[1] = -90.0f;  // exp(-g) overflow -> silu -> -0
            g[2] = 0.0f;
        }
        DevBuf<float> dg(g), du(u), dout(n);
        expect(be_hip_swiglu_f32(dg.p, du.p, dout.p, n, nullptr) == 0, "swiglu launch");
        expect(be_hip_add_f32(dg.p, du.p, n, nullptr) == 0, "add launch");
        HIP_OK(hipDeviceSynchronize());
        std::vector<double> rs(n), ra(n);
        for (uint32_t i = 0; i < n; ++i) {
            const double gd = g[i];
            rs[i] = gd / (1.0 + std::exp(-gd)) * u[i];
            ra[i] = static_cast<double>(static_cast<float>(gd + u[i]));  // fp32 add is exact-rounded
        }
        expect_close(dout.download(), rs, 1e-6, 4e-6, "swiglu n=" + std::to_string(n));
        expect_close(dg.download(), ra, 0.0, 0.0, "add n=" + std::to_string(n));
    }
}

// ---------------------------------------------------------------------------------------------
int32_t ref_argmax(const std::vector<float>& x) {
    int32_t bi = -1;
    float bv = 0.0f;
    for (size_t i = 0; i < x.size(); ++i) {
        if (std::isnan(x[i])) continue;
        if (bi < 0 || x[i] > bv) {
            bv = x[i];
            bi = static_cast<int32_t>(i);
        }
    }
    return bi < 0 ? 0 : bi;
}

void test_argmax() {
    std::printf("argmax\n");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    struct Case {
        std::string name;
        std::vector<float> x;
    };
    std::vector<Case> cases;
    for (uint32_t n : {1u, 137u, 317u, 1025u, 4097u, 151936u, 1000003u}) {
        cases.push_back({"random n=" + std::to_string(n), rand_vec(n, n + 31u, 20.0f)});
    }
    {
        auto x = rand_vec(151936u, 41u, 5.0f);
        x[100000] = 9.0f;
        x[77] = 9.0f;
        x[150000] = 9.0f;
        cases.push_back({"tie lowest index (77)", x});
        x[20] = nan;
        x[151935] = nan;
        cases.push_back({"tie + NaN", x});
    }
    {
        auto x = rand_vec(151936u, 42u, 5.0f);
        x[151935] = 50.0f;
        cases.push_back({"max at last index", x});
        for (size_t i = 0; i < x.size(); i += 3) x[i] = nan;
        cases.push_back({"1/3 NaN", x});
    }
    {
        std::vector<float> x(151936u, 1.0f);
        cases.push_back({"all equal -> 0", x});
        x[0] = nan;
        cases.push_back({"all equal, x[0]=NaN -> 1", x});
    }
    {
        std::vector<float> x(151936u, -inf);
        cases.push_back({"all -inf -> 0", x});
        x[4097] = -3.0e38f;
        cases.push_back({"all -inf but one", x});
        x[9] = inf;
        x[8] = nan;
        cases.push_back({"+inf wins", x});
    }
    cases.push_back({"all NaN -> 0", std::vector<float>(4097u, nan)});
    {
        std::vector<float> x(137u, nan);
        x[136] = -1.0f;
        cases.push_back({"single non-NaN at end", x});
    }
    {
        std::vector<float> x(151936u, 0.0f);
        x[5] = -0.0f;
        cases.push_back({"+0 == -0 tie -> 0", x});
    }

    DevBuf<float> sv(BE_HIP_ARGMAX_MAX_SPLITS);
    DevBuf<int32_t> si(BE_HIP_ARGMAX_MAX_SPLITS), out(1);
    for (const auto& c : cases) {
        DevBuf<float> dx(c.x);
        expect(be_hip_argmax_f32(dx.p, static_cast<uint32_t>(c.x.size()), sv.p, si.p, out.p,
                                 nullptr) == 0,
               "argmax launch");
        HIP_OK(hipDeviceSynchronize());
        const int32_t got = out.download()[0], ref = ref_argmax(c.x);
        ++g_checks;
        if (got != ref) {
            ++g_failures;
            std::printf("  FAIL argmax %s: got %d ref %d\n", c.name.c_str(), got, ref);
        } else {
            std::printf("  ok   argmax %s -> %d\n", c.name.c_str(), got);
        }
    }
}

// ---------------------------------------------------------------------------------------------
void test_invalid_args() {
    std::printf("invalid arguments\n");
    float f = 0.0f;
    float* pf = &f;  // host pointer: never dereferenced because validation must reject first
    int32_t i = 0;
    expect(be_hip_embed_q8_0_soa_f32(nullptr, nullptr, 0, 32, pf, nullptr) < 0, "embed null");
    expect(be_hip_rmsnorm_f32(nullptr, pf, pf, 8, 1e-6f, nullptr) < 0, "rmsnorm null");
    expect(be_hip_rmsnorm_f32(pf, pf, pf, 8, -1.0f, nullptr) < 0, "rmsnorm eps<0");
    expect(be_hip_qk_norm_rope_kv_f32(pf, pf, pf, nullptr, nullptr, pf, pf, 1, 1, 64, 63, 0,
                                      1e4f, 1e-6f, nullptr) < 0,
           "qk odd rope_dims");
    expect(be_hip_qk_norm_rope_kv_f32(pf, pf, pf, nullptr, nullptr, pf, pf, 1, 1, 64, 66, 0,
                                      1e4f, 1e-6f, nullptr) < 0,
           "qk rope_dims > head_dim");
    expect(be_hip_qk_norm_rope_kv_f32(pf, pf, pf, nullptr, nullptr, pf, pf, 1, 1, 64, 64, 0,
                                      0.0f, 1e-6f, nullptr) < 0,
           "qk base <= 0");
    expect(be_hip_qk_norm_rope_kv_f32(pf, pf, pf, nullptr, nullptr, nullptr, pf, 1, 1, 64, 64, 0,
                                      1e4f, 1e-6f, nullptr) < 0,
           "qk null cache");
    expect(be_hip_sdpa_decode_f32(pf, pf, pf, pf, 16, 6, 128, 4, 1.0f, nullptr) < 0,
           "sdpa nh % nkv");
    expect(be_hip_sdpa_decode_f32(pf, pf, pf, pf, 4, 4, 257, 4, 1.0f, nullptr) < 0,
           "sdpa head_dim > 256");
    expect(be_hip_sdpa_decode_f32(pf, pf, pf, pf, 4, 4, 64, 0, 1.0f, nullptr) < 0, "sdpa seq 0");
    expect(be_hip_swiglu_f32(pf, nullptr, pf, 4, nullptr) < 0, "swiglu null");
    expect(be_hip_add_f32(nullptr, pf, 4, nullptr) < 0, "add null");
    expect(be_hip_argmax_f32(pf, 0, pf, &i, &i, nullptr) < 0, "argmax n=0");
    expect(be_hip_argmax_f32(pf, 4, nullptr, &i, &i, nullptr) < 0, "argmax null scratch");
    expect(be_hip_add_f32(nullptr, nullptr, 0, nullptr) == 0, "add n=0 no-op");
}

}  // namespace

int main(int argc, char** argv) {
    int device = 0;
    for (int a = 1; a < argc; ++a) {
        if (std::strcmp(argv[a], "--device") == 0 && a + 1 < argc) {
            device = std::atoi(argv[++a]);
        } else {
            std::fprintf(stderr, "usage: %s [--device N]\n", argv[0]);
            return 2;
        }
    }
    HIP_OK(hipSetDevice(device));
    hipDeviceProp_t prop;
    HIP_OK(hipGetDeviceProperties(&prop, device));
    std::printf("device %d: %s (%s)\n", device, prop.name, prop.gcnArchName);

    test_invalid_args();
    test_embed();
    test_rmsnorm();
    test_qk_norm_rope_kv();
    test_sdpa();
    test_swiglu_add();
    test_argmax();

    std::printf("%s: %d/%d checks passed\n", g_failures ? "FAIL" : "PASS", g_checks - g_failures,
                g_checks);
    return g_failures ? 1 : 0;
}

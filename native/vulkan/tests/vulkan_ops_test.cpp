/*
 * vulkan_ops_test.cpp — every compute shader against the same sum in FP64, at even and odd sizes.
 *
 * Licensed under the MIT License.
 */
#include "dense_model.h"

#include <cmath>
#include <functional>

using namespace bloodengine::vulkan;

static int g_failed = 0;
static uint32_t g_seed = 1;

static double rnd() { /* in [-1, 1) */
    g_seed = g_seed * 1664525u + 1013904223u;
    return static_cast<double>(g_seed) / 2147483648.0 - 1.0;
}
static std::vector<float> noise(size_t n, double scale = 1.0) {
    std::vector<float> v(n);
    for (float& f : v) f = static_cast<float>(rnd() * scale);
    return v;
}
static uint16_t to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return static_cast<uint16_t>(u >> 16); }
static float from_bf16(uint16_t h) { const uint32_t u = static_cast<uint32_t>(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }

static void check(const std::string& name, const std::vector<float>& got, const std::vector<double>& want, double tol) {
    double err = 0.0;
    for (size_t i = 0; i < want.size(); ++i) { const double d = std::fabs(got[i] - want[i]); if (!(d <= err)) err = d; }
    const bool ok = err <= tol;
    if (!ok) ++g_failed;
    std::printf("%s %-34s largest error %.2e\n", ok ? "ok  " : "FAIL", name.c_str(), err);
}

struct Bench {
    Context ctx;
    std::vector<Buf> bufs;
    ~Bench() { clear(); }
    void clear() { for (Buf& b : bufs) ctx.free(b); bufs.clear(); }
    template <typename T> Buf in(const std::vector<T>& v) { Buf b = out(v.size() * sizeof(T)); ctx.upload(b, 0, v.data(), v.size() * sizeof(T)); return b; }
    Buf out(size_t bytes) { bufs.push_back(ctx.alloc(bytes, Mem::Device)); return bufs.back(); }
    void run(const std::function<void(VkCommandBuffer, VkDescriptorPool)>& f) {
        VkDescriptorPool pool = ctx.new_pool(64);
        VkCommandBuffer cb = ctx.new_cmd();
        ctx.begin(cb, true);
        f(cb, pool);
        ctx.end_submit_wait(cb);
        ctx.free_cmd(cb);
        ctx.free_pool(pool);
    }
    std::vector<float> read(const Buf& b, size_t n) {
        Buf r = ctx.alloc(n * 4, Mem::Readback);
        VkCommandBuffer cb = ctx.new_cmd();
        ctx.begin(cb, true);
        ctx.barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        ctx.copy(cb, b, r, n * 4);
        ctx.barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        ctx.end_submit_wait(cb);
        ctx.invalidate(r);
        std::vector<float> v(n);
        std::memcpy(v.data(), r.mapped, n * 4);
        ctx.free_cmd(cb);
        ctx.free(r);
        return v;
    }
};

static void rmsnorm(Bench& t, uint32_t M, uint32_t D, uint32_t x_row0) {
    const auto x = noise(size_t(M + x_row0) * D, 2.0), w = noise(D);
    const Buf bx = t.in(x), bw = t.in(w), by = t.out(size_t(M) * D * 4);
    const struct { uint32_t M, D, unit; float eps; uint32_t row0; } pc{M, D, 0, 1e-6f, x_row0};
    t.run([&](auto cb, auto pool) { t.ctx.dispatch(cb, pool, PIPE_RMSNORM, {&bx, &bw, &by}, &pc, sizeof(pc), M); });
    std::vector<double> want;
    for (uint32_t m = x_row0; m < x_row0 + M; ++m) {
        double ss = 0.0;
        for (uint32_t d = 0; d < D; ++d) ss += double(x[m * D + d]) * x[m * D + d];
        for (uint32_t d = 0; d < D; ++d) want.push_back(x[m * D + d] * double(w[d]) / std::sqrt(ss / D + 1e-6));
    }
    check("rmsnorm " + std::to_string(M) + "x" + std::to_string(D), t.read(by, want.size()), want, 2e-6);
    t.clear();
}

static double from_e4m3(uint8_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    if (e == 15u && m == 7u) return NAN;
    const double v = e == 0u ? std::ldexp(double(m), -9) : std::ldexp(8.0 + m, int(e) - 10);
    return (b & 128u) ? -v : v;
}

/* Weights in every format, plain and packed, cut into two row ranges, with a bias. */
static void linear(Bench& t, uint32_t fmt, uint32_t bits, uint32_t M, uint32_t N, uint32_t K, uint32_t gs) {
    const auto x = noise(size_t(M + 1) * K), bias = noise(N);
    std::vector<double> w(size_t(N) * K);
    std::vector<uint32_t> packed;
    std::vector<uint16_t> half, s, b;
    std::vector<float> full, sc;
    std::vector<uint8_t> fp8;
    Matrix m;
    m.N = N; m.K = K; m.fmt = fmt; m.bits = bits;
    size_t row_bytes = 0;
    if (fmt == FMT_AFFINE) {
        m.gs = gs; m.gpr = K / gs; m.wpr = K * bits / 32; m.sb_fmt = FMT_BF16;
        packed.assign(size_t(N) * m.wpr, 0);
        for (uint32_t i = 0; i < N * m.gpr; ++i) { s.push_back(to_bf16(float(rnd() * 0.1))); b.push_back(to_bf16(float(rnd()))); }
        for (uint32_t n = 0; n < N; ++n) for (uint32_t k = 0; k < K; ++k) {
            const uint32_t q = uint32_t((rnd() + 1.0) * (1u << (bits - 1))) & ((1u << bits) - 1u), bit = k * bits, at = n * m.wpr + bit / 32;
            packed[at] |= q << (bit % 32);
            if (bit % 32 + bits > 32) packed[at + 1] |= q >> (32 - bit % 32);
            const uint32_t g = n * m.gpr + k / gs;
            w[size_t(n) * K + k] = double(q) * from_bf16(s[g]) + from_bf16(b[g]);
        }
        row_bytes = m.wpr * 4;
    } else if (fmt == FMT_FP8) {
        m.gs = K; m.gpr = 1; m.sb_fmt = FMT_F32;
        for (uint32_t n = 0; n < N; ++n) {
            sc.push_back(float(rnd() * 0.01));
            for (uint32_t k = 0; k < K; ++k) {
                uint32_t q = uint32_t((rnd() + 1.0) * 128.0) & 0xFFu;
                if (q == 0x7Fu || q == 0xFFu) q = 0x7Eu; /* no NaN in a sum */
                fp8.push_back(uint8_t(q));
                w[size_t(n) * K + k] = from_e4m3(uint8_t(q)) * sc[n];
            }
        }
        row_bytes = K;
    } else {
        full = noise(w.size());
        for (size_t i = 0; i < w.size(); ++i) {
            if (fmt == FMT_F32) w[i] = full[i];
            else if (fmt == FMT_BF16) { half.push_back(to_bf16(full[i])); w[i] = from_bf16(half[i]); }
            else { /* FP16 1.mantissa x 2^-1, or a subnormal now and then */
                const uint32_t f = uint32_t((full[i] + 1.0f) * 511.0f), sign = i & 1, sub = i % 7 == 0;
                half.push_back(uint16_t(sign << 15 | (sub ? 0u : 14u << 10) | f));
                w[i] = (sign ? -1.0 : 1.0) * (sub ? std::ldexp(double(f), -24) : std::ldexp(1024.0 + f, -11));
            }
        }
        row_bytes = K * (fmt == FMT_F32 ? 4 : 2);
    }
    const uint8_t* src = fmt == FMT_AFFINE ? reinterpret_cast<uint8_t*>(packed.data()) : fmt == FMT_FP8 ? fp8.data() : fmt == FMT_F32 ? reinterpret_cast<uint8_t*>(full.data()) : reinterpret_cast<uint8_t*>(half.data());
    for (uint32_t r = 0; r < N; r += N / 2 + 1) {
        const uint32_t n = std::min(N / 2 + 1, N - r);
        Matrix::Part p;
        p.row0 = r; p.rows = n;
        p.w = t.in(std::vector<uint8_t>(src + r * row_bytes, src + (r + n) * row_bytes));
        if (fmt == FMT_AFFINE) {
            p.s = t.in(std::vector<uint16_t>(s.begin() + r * m.gpr, s.begin() + (r + n) * m.gpr));
            p.b = t.in(std::vector<uint16_t>(b.begin() + r * m.gpr, b.begin() + (r + n) * m.gpr));
        } else if (fmt == FMT_FP8) {
            p.s = t.in(std::vector<float>(sc.begin() + r, sc.begin() + r + n));
        }
        m.parts.push_back(p);
    }
    m.bias = t.in(bias);
    const Buf bx = t.in(x), by = t.out(size_t(M) * N * 4);
    t.run([&](auto cb, auto pool) { record_linear(t.ctx, cb, pool, m, bx, by, M, 1); });
    std::vector<double> want;
    for (uint32_t i = 1; i <= M; ++i) for (uint32_t n = 0; n < N; ++n) {
        double a = bias[n];
        for (uint32_t k = 0; k < K; ++k) a += w[size_t(n) * K + k] * x[i * K + k];
        want.push_back(a);
    }
    const char* names[] = {"bf16", "fp16", "fp32", "affine", "fp8"};
    check(std::string("linear ") + names[fmt] + (bits ? std::to_string(bits) : "") + " " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K), t.read(by, want.size()), want, 1e-4);
    t.clear();
}

/* Two chats in one step: rotate, write both caches, then attend with and without a window. */
static void attention(Bench& t, uint32_t Hq, uint32_t Hkv, uint32_t Hd, uint32_t start, uint32_t window) {
    const uint32_t M = 3, seq = start + M, half = Hd / 2;
    std::vector<double> inv(half);
    for (uint32_t d = 0; d < half; ++d) inv[d] = std::pow(10000.0, -2.0 * d / Hd);
    const auto q = noise(2 * M * Hq * Hd, 2.0), k = noise(2 * M * Hkv * Hd, 2.0), v = noise(2 * M * Hkv * Hd);
    std::vector<uint32_t> rows;
    std::vector<float> rope(2 * M * Hd);
    for (uint32_t r = 0; r < 2 * M; ++r) { rows.insert(rows.end(), {0u, start + r % M, 0u, 0u}); fill_rope_row(inv, start + r % M, rope.data() + r * Hd); }
    const Buf bq = t.in(q), bk = t.in(k), bv = t.in(v), br = t.in(rows), bt = t.in(rope), by = t.out(q.size() * 4);
    std::vector<std::vector<float>> kc, vc;
    std::vector<Buf> bkc, bvc;
    for (int s = 0; s < 2; ++s) {
        kc.push_back(noise(size_t(seq) * Hkv * Hd, 2.0)); vc.push_back(noise(size_t(seq) * Hkv * Hd));
        bkc.push_back(t.in(kc[s])); bvc.push_back(t.in(vc[s]));
    }
    t.run([&](auto cb, auto pool) {
        for (uint32_t s = 0; s < 2; ++s) {
            const uint32_t pc[5] = {M, s * M, Hq, Hkv, Hd};
            t.ctx.dispatch(cb, pool, PIPE_ROPE_KV, {&bq, &bk, &bv, &bkc[s], &bvc[s], &br, &bt}, pc, sizeof(pc), Hq + Hkv, M);
        }
        t.ctx.compute_barrier(cb);
        for (uint32_t s = 0; s < 2; ++s) {
            const struct { uint32_t M, row0, Hq, Hkv, Hd, window; float scale; } pc{M, s * M, Hq, Hkv, Hd, window, float(1.0 / std::sqrt(double(Hd)))};
            t.ctx.dispatch(cb, pool, PIPE_SDPA, {&bq, &bkc[s], &bvc[s], &by, &br}, &pc, sizeof(pc), Hq, M);
        }
    });
    auto turned = [&](const float* a, uint32_t pos, uint32_t d) {
        const uint32_t i = d % half;
        const double c = std::cos(pos * inv[i]), s = std::sin(pos * inv[i]);
        return d < half ? a[i] * c - a[i + half] * s : a[i + half] * c + a[i] * s;
    };
    std::vector<double> want;
    for (uint32_t r = 0; r < 2 * M; ++r) {
        const uint32_t s = r / M, pos = start + r % M, from = window && pos + 1 > window ? pos + 1 - window : 0;
        for (uint32_t h = 0; h < Hq; ++h) {
            const uint32_t g = h / (Hq / Hkv);
            std::vector<double> w, y(Hd, 0.0);
            double mx = -1e300, sum = 0.0;
            for (uint32_t p = from; p <= pos; ++p) {
                double dot = 0.0;
                for (uint32_t d = 0; d < Hd; ++d) {
                    const double key = p >= start ? turned(&k[((s * M + p - start) * Hkv + g) * Hd], p, d) : kc[s][(size_t(p) * Hkv + g) * Hd + d];
                    dot += turned(&q[(r * Hq + h) * Hd], pos, d) * key;
                }
                w.push_back(dot / std::sqrt(double(Hd)));
                mx = std::max(mx, w.back());
            }
            for (double& a : w) sum += a = std::exp(a - mx);
            for (uint32_t p = from; p <= pos; ++p) for (uint32_t d = 0; d < Hd; ++d) {
                y[d] += w[p - from] / sum * (p >= start ? v[((s * M + p - start) * Hkv + g) * Hd + d] : vc[s][(size_t(p) * Hkv + g) * Hd + d]);
            }
            want.insert(want.end(), y.begin(), y.end());
        }
    }
    check("attention pos " + std::to_string(start) + " heads " + std::to_string(Hq) + "/" + std::to_string(Hkv) + "x" + std::to_string(Hd) + " window " + std::to_string(window), t.read(by, want.size()), want, 1e-5);
    t.clear();
}

/* Tiled FP32 attention against FP64: awkward row counts, head dims, GQA, windows and positions past 1,024. */
static void attention_tiled(Bench& t, uint32_t M, uint32_t Hq, uint32_t Hkv, uint32_t Hd, uint32_t start, uint32_t window) {
    const uint32_t seq = start + M;
    const auto q = noise(size_t(M) * Hq * Hd, 2.0), kc = noise(size_t(seq) * Hkv * Hd, 2.0), vc = noise(size_t(seq) * Hkv * Hd);
    std::vector<uint32_t> rows;
    for (uint32_t m = 0; m < M; ++m) rows.insert(rows.end(), {0u, start + m, 0u, 0u});
    const Buf bq = t.in(q), bkc = t.in(kc), bvc = t.in(vc), br = t.in(rows), by = t.out(q.size() * 4);
    const struct { uint32_t M, row0, Hq, Hkv, Hd, window; float scale; } pc{M, 0, Hq, Hkv, Hd, window, float(1.0 / std::sqrt(double(Hd)))};
    t.run([&](auto cb, auto pool) { t.ctx.dispatch(cb, pool, PIPE_SDPA_TILED, {&bq, &bkc, &bvc, &by, &br}, &pc, sizeof(pc), Hq, (M + 15u) / 16u); });
    std::vector<double> want;
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t pos = start + m;
        const uint32_t from = window && pos + 1 > window ? pos + 1 - window : 0;
        for (uint32_t h = 0; h < Hq; ++h) {
            const uint32_t g = h / (Hq / Hkv);
            std::vector<double> w, y(Hd, 0.0);
            double mx = -1e300, sum = 0.0;
            for (uint32_t p = from; p <= pos; ++p) {
                double dot = 0.0;
                for (uint32_t d = 0; d < Hd; ++d) dot += double(q[(m * Hq + h) * Hd + d]) * kc[(size_t(p) * Hkv + g) * Hd + d];
                w.push_back(dot / std::sqrt(double(Hd)));
                mx = std::max(mx, w.back());
            }
            for (double& a : w) sum += a = std::exp(a - mx);
            for (uint32_t p = from; p <= pos; ++p) for (uint32_t d = 0; d < Hd; ++d)
                y[d] += w[p - from] / sum * vc[(size_t(p) * Hkv + g) * Hd + d];
            want.insert(want.end(), y.begin(), y.end());
        }
    }
    check("attention tiled rows " + std::to_string(M) + " heads " + std::to_string(Hq) + "/" + std::to_string(Hkv) +
          "x" + std::to_string(Hd) + " pos " + std::to_string(start) + " window " + std::to_string(window),
          t.read(by, want.size()), want, 1e-5);
    t.clear();
}

/* Tiled attention pieces + sdpa_join against FP64: single-prompt pieces, odd positions and a mid-context window. */
static void attention_tiled_parts(Bench& t, uint32_t Hq, uint32_t Hkv, uint32_t Hd, uint32_t pos0, uint32_t pos1, uint32_t window) {
    if (!t.ctx.sdpa_parts) return;
    const uint32_t pos[2] = {pos0, pos1};
    const auto q = noise(2 * Hq * Hd, 2.0);
    const std::vector<uint32_t> rows = {0u, pos0, 0u, 0u, 0u, pos1, 0u, 0u};
    std::vector<double> kc[2], vc[2];
    Buf bk[2], bv[2];
    for (int s = 0; s < 2; ++s) {
        const size_t n = size_t(pos[s] + 1) * Hkv * Hd;
        const auto kw = noise(n, 2.0), vw = noise(n);
        kc[s].assign(kw.begin(), kw.end()); vc[s].assign(vw.begin(), vw.end());
        bk[s] = t.in(kw); bv[s] = t.in(vw);
    }
    const Buf bq = t.in(q), br = t.in(rows), by = t.out(q.size() * 4), bp = t.out(size_t(2) * Hq * t.ctx.sdpa_parts * (Hd + 2) * 4);
    const float scale = float(1.0 / std::sqrt(double(Hd)));
    t.run([&](auto cb, auto pool) {
        for (uint32_t s = 0; s < 2; ++s) {
            const struct { uint32_t M, row0, Hq, Hkv, Hd, window; float scale; } pc{1, s, Hq, Hkv, Hd, window, scale};
            t.ctx.dispatch(cb, pool, PIPE_SDPA_TILED_PARTS, {&bq, &bk[s], &bv[s], &bp, &br}, &pc, sizeof(pc), Hq, t.ctx.sdpa_parts);
        }
        t.ctx.compute_barrier(cb);
        const uint32_t pc[3] = {2, Hq, Hd};
        t.ctx.dispatch(cb, pool, PIPE_SDPA_JOIN, {&bp, &by}, pc, sizeof(pc), Hq, 2);
    });
    std::vector<double> want;
    for (uint32_t s = 0; s < 2; ++s) for (uint32_t h = 0; h < Hq; ++h) {
        const uint32_t g = h / (Hq / Hkv), from = window && pos[s] + 1 > window ? pos[s] + 1 - window : 0;
        std::vector<double> w, y(Hd, 0.0);
        double mx = -1e300, sum = 0.0;
        for (uint32_t p = from; p <= pos[s]; ++p) {
            double dot = 0.0;
            for (uint32_t d = 0; d < Hd; ++d) dot += q[(s * Hq + h) * Hd + d] * kc[s][(size_t(p) * Hkv + g) * Hd + d];
            w.push_back(dot * scale);
            mx = std::max(mx, w.back());
        }
        for (double& a : w) sum += a = std::exp(a - mx);
        for (uint32_t p = from; p <= pos[s]; ++p) for (uint32_t d = 0; d < Hd; ++d) y[d] += w[p - from] / sum * vc[s][(size_t(p) * Hkv + g) * Hd + d];
        want.insert(want.end(), y.begin(), y.end());
    }
    check("attention tiled pieces pos " + std::to_string(pos0) + "+" + std::to_string(pos1) + " window " + std::to_string(window),
          t.read(by, want.size()), want, 1e-5);
    t.clear();
}

static double from_fp16(uint32_t h) {
    const int e = int(h >> 10) & 31;
    const double f = h & 1023u, v = e == 0 ? std::ldexp(f, -24) : std::ldexp(1024.0 + f, e - 25);
    return (h & 0x8000u) ? -v : v;
}

/* FP16 chat memory. The driver chooses how a value is rounded, so the line says what this one did: every stored
 * value has to be a neighbour of the exact one. Then attention reads known FP16 values, which must be exact. */
static void fp16_memory(Bench& t) {
    const uint32_t M = 7, H = 2, Hd = 62, n = M * H * Hd;
    std::vector<float> q(n, 0.0f), k = noise(n, 2.0), v = noise(n);
    for (uint32_t i = 0; i < n; i += 9) { k[i] *= 1e-5f; v[i] *= 1e-5f; } /* below FP16's normal range */
    std::vector<uint32_t> rows;
    std::vector<float> still;                                             /* no rotation, so K is stored as it came */
    for (uint32_t m = 0; m < M; ++m) { rows.insert(rows.end(), {0u, m, 0u, 0u}); for (uint32_t d = 0; d < Hd / 2; ++d) still.insert(still.end(), {1.0f, 0.0f}); }
    const Buf bq = t.in(q), bk = t.in(k), bv = t.in(v), br = t.in(rows), bt = t.in(still), bkc = t.out(n * 2), bvc = t.out(n * 2);
    const uint32_t pc[5] = {M, 0, H, H, Hd};
    t.run([&](auto cb, auto pool) { t.ctx.dispatch(cb, pool, PIPE_ROPE_KV_F16, {&bq, &bk, &bv, &bkc, &bvc, &br, &bt}, pc, sizeof(pc), 2 * H, M); });
    for (int which = 0; which < 2; ++which) {
        const std::vector<float> words = t.read(which ? bvc : bkc, n / 2);
        int both = 0, nearest = 0, zero = 0, flushed = 0, wrong = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t w; std::memcpy(&w, &words[i / 2], 4);
            const double x = which ? v[i] : k[i], got = from_fp16((i & 1u) ? w >> 16 : w & 0xFFFFu);
            const double step = std::ldexp(1.0, std::max(x == 0.0 ? -14 : std::ilogb(x), -14) - 10);
            const bool closest = std::fabs(got - x) <= step / 2;
            const bool inward = got * x >= 0.0 && std::fabs(got) <= std::fabs(x) && std::fabs(x) - std::fabs(got) < step;
            if (closest && inward) ++both;
            else if (closest) ++nearest;
            else if (inward) ++zero;
            else if (got == 0.0 && std::fabs(x) < std::ldexp(1.0, -14)) ++flushed;
            else { if (wrong < 4) std::printf("  %s[%u]: got %.9g for %.9g\n", which ? "V" : "K", i, got, x); ++wrong; }
        }
        if (wrong) ++g_failed;
        std::printf("%s %-34s only nearest %d, only toward zero %d, either %d, small ones dropped %d, wrong %d\n", wrong ? "FAIL" : "ok  ",
                    which ? "fp16 memory, V rounding" : "fp16 memory, K rounding", nearest, zero, both, flushed, wrong);
    }

    std::vector<uint32_t> kw(n / 2), vw(n / 2);
    std::vector<double> ke(n), ve(n);
    for (uint32_t i = 0; i < n; ++i) { /* any FP16 value between 2^-4 and 2 */
        const auto any = [&](std::vector<uint32_t>& w, std::vector<double>& exact) {
            const uint32_t h = (rnd() < 0.0 ? 0x8000u : 0u) | (11u + uint32_t(std::fabs(rnd()) * 4.99)) << 10 | uint32_t(std::fabs(rnd()) * 1023.0);
            w[i / 2] |= h << (16u * (i & 1u));
            exact[i] = from_fp16(h);
        };
        any(kw, ke); any(vw, ve);
    }
    const auto ask = noise(n, 2.0);
    const Buf ba = t.in(ask), bkw = t.in(kw), bvw = t.in(vw), by = t.out(n * 4);
    const struct { uint32_t M, row0, Hq, Hkv, Hd, window; float scale; } at{M, 0, H, H, Hd, 0, float(1.0 / std::sqrt(double(Hd)))};
    t.run([&](auto cb, auto pool) { t.ctx.dispatch(cb, pool, PIPE_SDPA_F16, {&ba, &bkw, &bvw, &by, &br}, &at, sizeof(at), H, M); });
    std::vector<double> want;
    for (uint32_t m = 0; m < M; ++m) for (uint32_t h = 0; h < H; ++h) {
        std::vector<double> w(m + 1, 0.0), y(Hd, 0.0);
        double sum = 0.0;
        for (uint32_t p = 0; p <= m; ++p) {
            for (uint32_t d = 0; d < Hd; ++d) w[p] += ask[(m * H + h) * Hd + d] * ke[(p * H + h) * Hd + d] / std::sqrt(double(Hd));
            sum += w[p] = std::exp(w[p]);
        }
        for (uint32_t p = 0; p <= m; ++p) for (uint32_t d = 0; d < Hd; ++d) y[d] += w[p] / sum * ve[(p * H + h) * Hd + d];
        want.insert(want.end(), y.begin(), y.end());
    }
    check("fp16 memory, attention", t.read(by, n), want, 1e-5);
    t.clear();
}

/* Two chats with one new row each: every chat's context is cut into pieces, and a second shader joins them. */
static void attention_parts(Bench& t, uint32_t Hq, uint32_t Hkv, uint32_t Hd, uint32_t pos0, uint32_t pos1, uint32_t window, bool fp16) {
    if (!t.ctx.sdpa_parts) return;
    const uint32_t pos[2] = {pos0, pos1};
    const auto q = noise(2 * Hq * Hd, 2.0);
    const std::vector<uint32_t> rows = {0u, pos0, 0u, 0u, 0u, pos1, 0u, 0u};
    std::vector<double> kc[2], vc[2];
    Buf bk[2], bv[2];
    for (int s = 0; s < 2; ++s) {
        const size_t n = size_t(pos[s] + 1) * Hkv * Hd;
        for (const bool key : {true, false}) {
            std::vector<double>& exact = (key ? kc : vc)[s];
            Buf& buf = (key ? bk : bv)[s];
            if (fp16) { /* any FP16 value between 2^-4 and 2 */
                std::vector<uint32_t> w((n + 1) / 2, 0u);
                for (size_t i = 0; i < n; ++i) {
                    const uint32_t h = (rnd() < 0.0 ? 0x8000u : 0u) | (11u + uint32_t(std::fabs(rnd()) * 4.99)) << 10 | uint32_t(std::fabs(rnd()) * 1023.0);
                    w[i / 2] |= h << (16u * (i & 1u));
                    exact.push_back(from_fp16(h));
                }
                buf = t.in(w);
            } else {
                const auto w = noise(n, key ? 2.0 : 1.0);
                exact.assign(w.begin(), w.end());
                buf = t.in(w);
            }
        }
    }
    const Buf bq = t.in(q), br = t.in(rows), by = t.out(q.size() * 4), bp = t.out(size_t(2) * Hq * t.ctx.sdpa_parts * (Hd + 2) * 4);
    const float scale = float(1.0 / std::sqrt(double(Hd)));
    t.run([&](auto cb, auto pool) {
        for (uint32_t s = 0; s < 2; ++s) {
            const struct { uint32_t M, row0, Hq, Hkv, Hd, window; float scale; } pc{1, s, Hq, Hkv, Hd, window, scale};
            t.ctx.dispatch(cb, pool, fp16 ? PIPE_SDPA_PARTS_F16 : PIPE_SDPA_PARTS, {&bq, &bk[s], &bv[s], &bp, &br}, &pc, sizeof(pc), Hq, t.ctx.sdpa_parts);
        }
        t.ctx.compute_barrier(cb);
        const uint32_t pc[3] = {2, Hq, Hd};
        t.ctx.dispatch(cb, pool, PIPE_SDPA_JOIN, {&bp, &by}, pc, sizeof(pc), Hq, 2);
    });
    std::vector<double> want;
    for (uint32_t s = 0; s < 2; ++s) for (uint32_t h = 0; h < Hq; ++h) {
        const uint32_t g = h / (Hq / Hkv), from = window && pos[s] + 1 > window ? pos[s] + 1 - window : 0;
        std::vector<double> w, y(Hd, 0.0);
        double mx = -1e300, sum = 0.0;
        for (uint32_t p = from; p <= pos[s]; ++p) {
            double dot = 0.0;
            for (uint32_t d = 0; d < Hd; ++d) dot += q[(s * Hq + h) * Hd + d] * kc[s][(size_t(p) * Hkv + g) * Hd + d];
            w.push_back(dot * scale);
            mx = std::max(mx, w.back());
        }
        for (double& a : w) sum += a = std::exp(a - mx);
        for (uint32_t p = from; p <= pos[s]; ++p) for (uint32_t d = 0; d < Hd; ++d) y[d] += w[p - from] / sum * vc[s][(size_t(p) * Hkv + g) * Hd + d];
        want.insert(want.end(), y.begin(), y.end());
    }
    check(std::string("attention in pieces") + (fp16 ? ", fp16" : "") + " pos " + std::to_string(pos0) + "+" + std::to_string(pos1) + " window " + std::to_string(window), t.read(by, want.size()), want, 1e-5);
    t.clear();
}

/* All 256 codes of F8_E4M3, one per output row: N=256, K=1, x=1. Each code stands alone, so the two NaN codes can't poison the others. */
static void fp8_codes(Bench& t) {
    std::vector<uint8_t> w(256);
    for (uint32_t i = 0; i < 256; ++i) w[i] = uint8_t(i);
    const std::vector<float> x(1, 1.0f), one(256, 1.0f);
    Matrix m;
    m.N = 256; m.K = 1; m.fmt = FMT_FP8; m.gs = 1; m.gpr = 1; m.sb_fmt = FMT_F32;
    Matrix::Part p;
    p.rows = 256; p.w = t.in(w); p.s = t.in(one);
    m.parts.push_back(p);
    const Buf bx = t.in(x), by = t.out(256 * 4);
    t.run([&](auto cb, auto pool) { record_linear(t.ctx, cb, pool, m, bx, by, 1, 0); });
    const std::vector<float> got = t.read(by, 256);
    int bad = 0;
    for (uint32_t i = 0; i < 256; ++i) {
        const double want = from_e4m3(uint8_t(i));
        const bool ok = std::isnan(want) ? std::isnan(got[i]) : (!std::isnan(got[i]) && got[i] == float(want));
        if (!ok) { if (bad < 4) std::printf("  code 0x%02X: got %.9g, want %.9g\n", i, got[i], want); ++bad; }
    }
    if (bad) ++g_failed;
    std::printf("%s %-34s %d of 256 codes wrong\n", bad ? "FAIL" : "ok  ", "fp8 e4m3 codes (256)", bad);
    t.clear();
}

/* Stacked MoE expert weights cut across mid-expert row parts, testing odd output widths, both x_per_choice modes, and all splitk/fallback formats against FP64. */
static void expert_linear(Bench& t, uint32_t fmt, uint32_t bits, uint32_t sb_fmt,
                          uint32_t M, uint32_t E, uint32_t chosen, uint32_t rows, uint32_t K, uint32_t gs, bool x_per_choice) {
    const uint32_t total_N = E * rows;
    const uint32_t x_rows = x_per_choice ? M * chosen : M;
    const auto x = noise(size_t(x_rows) * K);
    std::vector<uint32_t> ids(M * chosen);
    for (uint32_t c = 0; c < M * chosen; ++c) ids[c] = (c + 1u) % E;

    std::vector<double> w(size_t(total_N) * K);
    std::vector<uint32_t> packed;
    std::vector<uint16_t> half, s16, b16;
    std::vector<float> full, s32, b32;
    std::vector<uint8_t> fp8;
    Matrix m;
    m.N = total_N; m.K = K; m.fmt = fmt; m.bits = bits; m.sb_fmt = sb_fmt;
    size_t row_bytes = 0;
    if (fmt == FMT_AFFINE) {
        m.gs = gs; m.gpr = K / gs; m.wpr = K * bits / 32;
        packed.assign(size_t(total_N) * m.wpr, 0);
        for (uint32_t i = 0; i < total_N * m.gpr; ++i) {
            if (sb_fmt == FMT_F32) {
                s32.push_back(float(rnd() * 0.1));
                b32.push_back(float(rnd()));
            } else if (sb_fmt == FMT_F16) {
                const auto mk16 = [&](double scale) {
                    const uint32_t f = uint32_t((rnd() + 1.0) * 511.0), sign = (i + uint32_t(scale > 0.5)) & 1u;
                    const uint32_t exp = scale < 0.5 ? 11u : 14u;
                    return uint16_t(sign << 15 | exp << 10 | f);
                };
                s16.push_back(mk16(0.1));
                b16.push_back(mk16(1.0));
            } else {
                s16.push_back(to_bf16(float(rnd() * 0.1)));
                b16.push_back(to_bf16(float(rnd())));
            }
        }
        for (uint32_t n = 0; n < total_N; ++n) for (uint32_t k = 0; k < K; ++k) {
            const uint32_t q = uint32_t((rnd() + 1.0) * (1u << (bits - 1))) & ((1u << bits) - 1u), bit = k * bits, at = n * m.wpr + bit / 32;
            packed[at] |= q << (bit % 32);
            if (bit % 32 + bits > 32) packed[at + 1] |= q >> (32 - bit % 32);
            const uint32_t g = n * m.gpr + k / gs;
            const double sv = sb_fmt == FMT_F32 ? double(s32[g]) : sb_fmt == FMT_F16 ? from_fp16(s16[g]) : double(from_bf16(s16[g]));
            const double bv = sb_fmt == FMT_F32 ? double(b32[g]) : sb_fmt == FMT_F16 ? from_fp16(b16[g]) : double(from_bf16(b16[g]));
            w[size_t(n) * K + k] = double(q) * sv + bv;
        }
        row_bytes = m.wpr * 4;
    } else if (fmt == FMT_FP8) {
        m.gs = K; m.gpr = 1; m.sb_fmt = FMT_F32;
        for (uint32_t n = 0; n < total_N; ++n) {
            s32.push_back(float(rnd() * 0.01));
            for (uint32_t k = 0; k < K; ++k) {
                uint32_t q = uint32_t((rnd() + 1.0) * 128.0) & 0xFFu;
                if (q == 0x7Fu || q == 0xFFu) q = 0x7Eu;
                fp8.push_back(uint8_t(q));
                w[size_t(n) * K + k] = from_e4m3(uint8_t(q)) * s32[n];
            }
        }
        row_bytes = K;
    } else {
        full = noise(w.size());
        for (size_t i = 0; i < w.size(); ++i) {
            if (fmt == FMT_F32) w[i] = full[i];
            else if (fmt == FMT_BF16) { half.push_back(to_bf16(full[i])); w[i] = from_bf16(half[i]); }
            else {
                const uint32_t f = uint32_t((full[i] + 1.0f) * 511.0f), sign = i & 1, sub = i % 7 == 0;
                half.push_back(uint16_t(sign << 15 | (sub ? 0u : 14u << 10) | f));
                w[i] = (sign ? -1.0 : 1.0) * (sub ? std::ldexp(double(f), -24) : std::ldexp(1024.0 + f, -11));
            }
        }
        row_bytes = K * (fmt == FMT_F32 ? 4 : 2);
    }

    const uint8_t* src = fmt == FMT_AFFINE ? reinterpret_cast<const uint8_t*>(packed.data())
                       : fmt == FMT_FP8    ? fp8.data()
                       : fmt == FMT_F32    ? reinterpret_cast<const uint8_t*>(full.data())
                                           : reinterpret_cast<const uint8_t*>(half.data());
    /* Cut across mid-expert row boundaries so active experts straddle Matrix::Part edges. */
    const uint32_t stride = std::max<uint32_t>(1u, rows + rows / 2u + 1u);
    for (uint32_t r = 0; r < total_N; r += stride) {
        const uint32_t n = std::min(stride, total_N - r);
        Matrix::Part p;
        p.row0 = r; p.rows = n;
        p.w = t.in(std::vector<uint8_t>(src + r * row_bytes, src + (r + n) * row_bytes));
        if (fmt == FMT_AFFINE) {
            if (sb_fmt == FMT_F32) {
                p.s = t.in(std::vector<float>(s32.begin() + r * m.gpr, s32.begin() + (r + n) * m.gpr));
                p.b = t.in(std::vector<float>(b32.begin() + r * m.gpr, b32.begin() + (r + n) * m.gpr));
            } else {
                p.s = t.in(std::vector<uint16_t>(s16.begin() + r * m.gpr, s16.begin() + (r + n) * m.gpr));
                p.b = t.in(std::vector<uint16_t>(b16.begin() + r * m.gpr, b16.begin() + (r + n) * m.gpr));
            }
        } else if (fmt == FMT_FP8) {
            p.s = t.in(std::vector<float>(s32.begin() + r, s32.begin() + r + n));
        }
        m.parts.push_back(p);
    }
    const Buf bx = t.in(x), bids = t.in(ids), by = t.out(size_t(M) * chosen * rows * 4);
    t.run([&](auto cb, auto pool) { record_expert_linear(t.ctx, cb, pool, m, bx, by, bids, M, chosen, rows, x_per_choice); });

    std::vector<double> want;
    want.reserve(size_t(M) * chosen * rows);
    for (uint32_t c = 0; c < M * chosen; ++c) {
        const uint32_t xr = x_per_choice ? c : c / chosen;
        const uint32_t wbase = ids[c] * rows;
        for (uint32_t n = 0; n < rows; ++n) {
            double a = 0.0;
            for (uint32_t k = 0; k < K; ++k) a += w[size_t(wbase + n) * K + k] * x[size_t(xr) * K + k];
            want.push_back(a);
        }
    }
    const char* names[] = {"bf16", "fp16", "fp32", "affine", "fp8"};
    const std::string tag = std::string("expert ") + names[fmt] + (bits ? std::to_string(bits) : "")
                          + (x_per_choice ? " per-c " : " shared ") + std::to_string(rows) + "x" + std::to_string(K);
    check(tag, t.read(by, want.size()), want, 2e-4);
    t.clear();
}

/* Direct VK_KHR_cooperative_matrix (F16*F16+F32) check against FP64: exercises interior direct coopMatStore (M=64, N=64, y_scale=1), sC_tail edge/scaled tiles, all 5 weight formats, BF16/FP16/FP32 affine scale formats, and non-zero row0/y_stride part splits. */
static void coopmat_linear(Bench& t, uint32_t fmt, uint32_t bits, uint32_t M, uint32_t N, uint32_t K, uint32_t gs, float y_scale, uint32_t sb_fmt = FMT_BF16, uint32_t row0 = 0, uint32_t y_stride = 0) {
    if (!t.ctx.coopmat_ready) return;
    if (y_stride == 0) y_stride = row0 + N;
    const auto x = noise(size_t(M + 1) * K);
    std::vector<double> w(size_t(N) * K);
    std::vector<uint32_t> packed;
    std::vector<uint16_t> half, s16, b16;
    std::vector<float> s32, b32;
    Matrix m;
    m.N = N; m.K = K; m.fmt = fmt; m.bits = bits;
    size_t row_bytes = 0;
    if (fmt == FMT_AFFINE) {
        m.gs = gs; m.gpr = K / gs; m.wpr = K * bits / 32; m.sb_fmt = sb_fmt;
        packed.assign(size_t(N) * m.wpr, 0);
        std::vector<double> sd(size_t(N) * m.gpr), bd(size_t(N) * m.gpr);
        for (size_t i = 0; i < sd.size(); ++i) {
            const float sv = float(rnd() * 0.05), bv = float(rnd() * 0.25);
            if (sb_fmt == FMT_F32) { s32.push_back(sv); b32.push_back(bv); sd[i] = sv; bd[i] = bv; }
            else if (sb_fmt == FMT_F16) {
                const uint32_t sf = uint32_t((rnd() + 1.0) * 511.0), bf = uint32_t((rnd() + 1.0) * 511.0);
                const uint16_t sh = uint16_t((10u << 10) | sf), bh = uint16_t(((i & 1) << 15) | (12u << 10) | bf);
                s16.push_back(sh); b16.push_back(bh);
                sd[i] = std::ldexp(1024.0 + sf, -15);
                bd[i] = ((i & 1) ? -1.0 : 1.0) * std::ldexp(1024.0 + bf, -13);
            } else {
                const uint16_t sh = to_bf16(sv), bh = to_bf16(bv);
                s16.push_back(sh); b16.push_back(bh);
                sd[i] = from_bf16(sh); bd[i] = from_bf16(bh);
            }
        }
        for (uint32_t n = 0; n < N; ++n) for (uint32_t k = 0; k < K; ++k) {
            const uint32_t q = uint32_t((rnd() + 1.0) * (1u << (bits - 1))) & ((1u << bits) - 1u), bit = k * bits, at = n * m.wpr + bit / 32;
            packed[at] |= q << (bit % 32);
            if (bit % 32 + bits > 32) packed[at + 1] |= q >> (32 - bit % 32);
            const uint32_t g = n * m.gpr + k / gs;
            w[size_t(n) * K + k] = double(q) * sd[g] + bd[g];
        }
        row_bytes = m.wpr * 4;
    } else {
        const auto full = noise(w.size());
        for (size_t i = 0; i < w.size(); ++i) {
            if (fmt == FMT_BF16) { half.push_back(to_bf16(full[i])); w[i] = from_bf16(half[i]); }
            else {
                const uint32_t f = uint32_t((full[i] + 1.0f) * 511.0f), sign = i & 1, sub = i % 7 == 0;
                half.push_back(uint16_t(sign << 15 | (sub ? 0u : 14u << 10) | f));
                w[i] = (sign ? -1.0 : 1.0) * (sub ? std::ldexp(double(f), -24) : std::ldexp(1024.0 + f, -11));
            }
        }
        row_bytes = K * 2;
    }
    const uint8_t* src = fmt == FMT_AFFINE ? reinterpret_cast<const uint8_t*>(packed.data()) : reinterpret_cast<const uint8_t*>(half.data());
    Matrix::Part part;
    part.row0 = row0; part.rows = N;
    part.w = t.in(std::vector<uint8_t>(src, src + size_t(N) * row_bytes));
    if (fmt == FMT_AFFINE) {
        if (sb_fmt == FMT_F32) { part.s = t.in(s32); part.b = t.in(b32); }
        else { part.s = t.in(s16); part.b = t.in(b16); }
    }
    std::vector<float> y_init(size_t(M) * y_stride, -7.5f);
    const Buf bx = t.in(x), by = t.in(y_init);
    const Buf& bs = fmt == FMT_AFFINE ? part.s : part.w;
    const Buf& bb = fmt == FMT_AFFINE ? part.b : part.w;
    const struct { uint32_t M, N, K, fmt, bits, gs, wpr, gpr, sb_fmt, y_stride, row0, x_row0; float y_scale; } pc{
        M, N, K, m.fmt, m.bits, m.gs, m.wpr, m.gpr, m.sb_fmt, y_stride, row0, 1, y_scale};
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_LINEAR_COOPMAT, {&bx, &part.w, &bs, &bb, &by}, &pc, sizeof(pc), (N + 63u) / 64u, (M + 63u) / 64u);
    });
    std::vector<double> want(size_t(M) * y_stride, -7.5);
    for (uint32_t i = 0; i < M; ++i) for (uint32_t n = 0; n < N; ++n) {
        double a = 0.0;
        for (uint32_t k = 0; k < K; ++k) a += w[size_t(n) * K + k] * x[(i + 1) * K + k];
        want[size_t(i) * y_stride + row0 + n] = a * double(y_scale);
    }
    const char* names[] = {"bf16", "fp16", "fp32", "affine", "fp8"};
    const double tol = fmt == FMT_AFFINE && bits == 8 ? 5e-2 : 2e-2;
    check(std::string("coopmat ") + names[fmt] + (bits ? std::to_string(bits) : "") + " " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K), t.read(by, want.size()), want, tol);
    t.clear();
}

static void small_ones(Bench& t) {
    const uint32_t n = 777;
    const auto g = noise(n, 9.0), u = noise(n);
    const Buf bg = t.in(g), bu = t.in(u), by = t.out(n * 4);
    t.run([&](auto cb, auto pool) { t.ctx.dispatch(cb, pool, PIPE_SWIGLU, {&bg, &bu, &by}, &n, 4, (n + 255) / 256); });
    std::vector<double> want(n), sum(n);
    for (uint32_t i = 0; i < n; ++i) { want[i] = double(g[i]) / (1.0 + std::exp(-double(g[i]))) * u[i]; sum[i] = double(g[i]) + u[i]; }
    check("swiglu", t.read(by, n), want, 3e-6);
    t.run([&](auto cb, auto pool) { t.ctx.dispatch(cb, pool, PIPE_GEGLU, {&bg, &bu, &by}, &n, 4, (n + 255) / 256); });
    for (uint32_t i = 0; i < n; ++i) {
        const double x = g[i];
        want[i] = 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / std::acos(-1.0)) * (x + 0.044715 * x * x * x))) * u[i];
    }
    check("geglu", t.read(by, n), want, 3e-6);
    const struct { uint32_t count; float mult; } res{n, 1.0f};
    t.run([&](auto cb, auto pool) { t.ctx.dispatch(cb, pool, PIPE_RESIDUAL_ADD, {&bg, &bu}, &res, sizeof(res), (n + 255) / 256); });
    check("residual add", t.read(bg, n), sum, 1e-6);
    /* Ties go to the lowest token, and a row without a number gives -1. */
    std::vector<float> l(3 * n, -5.0f);
    l[700] = l[300] = 2.0f;
    l[n + 776] = -4.0f;
    for (uint32_t i = 2 * n; i < 3 * n; ++i) l[i] = NAN;
    const Buf bl = t.in(l), bt = t.out(12);
    const uint32_t pc[2] = {n, 3};
    t.run([&](auto cb, auto pool) { t.ctx.dispatch(cb, pool, PIPE_ARGMAX, {&bl, &bt}, pc, sizeof(pc), 3); });
    const auto raw = t.read(bt, 3);
    int32_t tok[3];
    std::memcpy(tok, raw.data(), 12);
    check("argmax", {float(tok[0]), float(tok[1]), float(tok[2])}, {300, 776, -1}, 0.0);
    t.clear();
}

int main() {
    try {
#if defined(_WIN32)
        if (!std::getenv("BE_VULKAN_COOPMAT")) _putenv_s("BE_VULKAN_COOPMAT", "1");
#else
        setenv("BE_VULKAN_COOPMAT", "1", 0);
#endif
        Bench t;
        std::printf("device: %.*s, buffers up to %llu MiB\n", int(t.ctx.info.name_len), reinterpret_cast<const char*>(t.ctx.info.name), static_cast<unsigned long long>(t.ctx.max_buffer >> 20));
        std::printf("caps:   %s\n", t.ctx.caps.summary().c_str());
        if (t.ctx.caps.api_version < VK_API_VERSION_1_1) throw std::runtime_error("caps: api_version < 1.1");
        if (t.ctx.caps.subgroup_size != 0 && (t.ctx.caps.subgroup_size & (t.ctx.caps.subgroup_size - 1)) != 0)
            throw std::runtime_error("caps: subgroup_size is not a power of two");
        if (t.ctx.caps.subgroup_size_control && t.ctx.caps.min_subgroup_size > t.ctx.caps.max_subgroup_size)
            throw std::runtime_error("caps: invalid subgroup size control range");
        for (const auto& s : t.ctx.caps.coop_shapes) {
            if (s.M == 0 || s.N == 0 || s.K == 0) throw std::runtime_error("caps: zero cooperative matrix dimension");
        }
        rmsnorm(t, 2, 64, 0);
        rmsnorm(t, 3, 1027, 2);
        linear(t, FMT_BF16, 0, 3, 17, 75, 0);
        linear(t, FMT_F16, 0, 3, 65, 75, 0);
        linear(t, FMT_F32, 0, 1, 64, 130, 0);
        linear(t, FMT_FP8, 0, 2, 17, 75, 0);
        fp8_codes(t);
        linear(t, FMT_BF16, 0, 3, 67, 136, 0);
        linear(t, FMT_BF16, 0, 1, 67, 136, 0);
        linear(t, FMT_AFFINE, 4, 1, 67, 192, 64);
        linear(t, FMT_BF16, 0, 1, 67, 520, 0);
        linear(t, FMT_AFFINE, 4, 1, 67, 1088, 64);
        linear(t, FMT_AFFINE, 8, 1, 67, 192, 32);    /* the layout Q8_0 files are loaded into */
        linear(t, FMT_AFFINE, 8, 7, 67, 320, 32);
        linear(t, FMT_AFFINE, 8, 5, 67, 192, 16);
        linear(t, FMT_F16,  0, 5, 67, 136, 0);       /* splitk FP16, TM=4 + tail */
        linear(t, FMT_F16,  0, 1, 13, 136, 0);       /* splitk FP16, M=1 odd N */
        linear(t, FMT_F16,  0, 5, 19, 520, 0);       /* splitk FP16 multi-wrap (v > 32) */
        linear(t, FMT_AFFINE, 6, 5, 67, 192, 16);    /* splitk Q6_K (gs=16), TM=4 + tail */
        linear(t, FMT_AFFINE, 6, 1, 13, 128, 32);    /* splitk 6-bit (gs=32), M=1 odd N */
        linear(t, FMT_AFFINE, 6, 5, 19, 2112, 16);   /* splitk Q6_K multi-wrap (chunks64 > 32) */
        linear(t, FMT_AFFINE, 6, 2, 13, 96, 32);     /* 6-bit K % 64 != 0 scalar fallback */
        linear(t, FMT_BF16, 0, 5, 67, 136, 0);       /* wide reads */
        linear(t, FMT_AFFINE, 4, 2, 67, 192, 32);    /* wide reads */
        linear(t, FMT_AFFINE, 4, 2, 67, 192, 16);    /* groups too small for them */
        for (const uint32_t bits : {2u, 3u, 4u, 5u, 6u, 8u}) linear(t, FMT_AFFINE, bits, 2, 67, 192, bits == 5 ? 32 : 64);
        /* Direct expert_linear checks: odd output widths (rem 1/2/3), both x_per_choice modes, mid-expert parts, all splitk & fallback formats. */
        expert_linear(t, FMT_BF16,   0, FMT_BF16, 3, 5, 2, 67, 136,  0, false);
        expert_linear(t, FMT_BF16,   0, FMT_BF16, 3, 5, 2, 13, 136,  0, true);
        expert_linear(t, FMT_BF16,   0, FMT_BF16, 2, 4, 2, 18,  75,  0, false); /* K % 8 != 0 fallback */
        expert_linear(t, FMT_F16,    0, FMT_BF16, 3, 5, 2, 67, 136,  0, false);
        expert_linear(t, FMT_F16,    0, FMT_BF16, 3, 5, 2, 18, 136,  0, true);
        expert_linear(t, FMT_F16,    0, FMT_BF16, 2, 4, 2,  1, 136,  0, true);  /* 1-row tail */
        expert_linear(t, FMT_AFFINE, 4, FMT_BF16, 3, 5, 2, 67, 192, 32, false);
        expert_linear(t, FMT_AFFINE, 4, FMT_F16,  3, 5, 2, 13, 192, 64, true);
        expert_linear(t, FMT_AFFINE, 4, FMT_BF16, 2, 4, 2, 18, 192, 16, false); /* gs < 32 fallback */
        expert_linear(t, FMT_AFFINE, 8, FMT_BF16, 3, 5, 2, 67, 192, 64, false);
        expert_linear(t, FMT_AFFINE, 8, FMT_F16,  3, 5, 2, 13, 192, 16, true);
        expert_linear(t, FMT_AFFINE, 8, FMT_F32,  2, 5, 2, 18, 192, 32, false);
        expert_linear(t, FMT_FP8,    0, FMT_F32,  2, 4, 2, 13, 136,  0, true);  /* FP8 fallback */
        attention(t, 4, 2, 16, 0, 0);
        attention(t, 3, 1, 62, 1023, 0);
        attention(t, 2, 2, 128, 2100, 0);
        attention(t, 2, 1, 32, 2100, 1025);
        for (const bool fp16 : {false, true}) {
            attention_parts(t, 4, 2, 16, 0, 136, 0, fp16);
            attention_parts(t, 3, 1, 62, 316, 1024, 0, fp16);
            attention_parts(t, 2, 2, 128, 63, 4096, 0, fp16);
            attention_parts(t, 2, 1, 32, 2100, 700, 1025, fp16);
        }
        attention_tiled(t, 1, 4, 2, 64, 3, 0);
        attention_tiled(t, 15, 4, 2, 64, 16, 0);
        attention_tiled(t, 16, 4, 1, 64, 32, 0);
        attention_tiled(t, 17, 4, 2, 64, 48, 0);
        attention_tiled(t, 16, 4, 2, 8, 5, 0);
        attention_tiled(t, 16, 4, 2, 40, 1100, 0);
        attention_tiled(t, 16, 4, 1, 128, 1024, 37);
        attention_tiled(t, 16, 4, 2, 64, 1200, 40);
        attention_tiled_parts(t, 4, 2, 16, 0, 136, 0);
        attention_tiled_parts(t, 3, 1, 64, 316, 1024, 0);
        attention_tiled_parts(t, 2, 2, 128, 63, 4096, 0);
        attention_tiled_parts(t, 2, 1, 32, 2100, 700, 1025);
        fp16_memory(t);
        if (t.ctx.coopmat_ready) {
            std::printf("coopmat: %ux%ux%u sg=%u\n", t.ctx.cm_m, t.ctx.cm_n, t.ctx.cm_k, t.ctx.cm_sg);
            coopmat_linear(t, FMT_BF16,   0, 64, 64, 128,  0, 1.0f);  /* interior direct coopMatStore */
            coopmat_linear(t, FMT_BF16,   0, 64, 64, 128,  0, 1.0f, FMT_BF16, 1, 67); /* full 64x64 tile with unaligned row0/y_stride -> sC_tail */
            coopmat_linear(t, FMT_BF16,   0, 71, 67, 160,  0, 0.5f);  /* boundary + y_scale != 1 */
            coopmat_linear(t, FMT_F16,    0, 71, 67, 160,  0, 1.0f);
            coopmat_linear(t, FMT_AFFINE, 4, 71, 67, 192, 32, 1.0f);
            coopmat_linear(t, FMT_AFFINE, 6, 71, 67, 192, 16, 1.0f);
            coopmat_linear(t, FMT_AFFINE, 8, 71, 67, 192, 32, 1.0f);
            coopmat_linear(t, FMT_AFFINE, 4, 71, 67, 192, 32, 1.0f, FMT_F32);           /* GGUF Q4_K_M fp32 scales */
            coopmat_linear(t, FMT_AFFINE, 8, 16, 33,  32, 16, 1.0f, FMT_F16, 13, 75);   /* pure edge tile + non-zero row0/y_stride */
        }
        small_ones(t);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf(g_failed ? "%d shader checks FAILED\n" : "all shader checks passed\n", g_failed);
    return g_failed ? 1 : 0;
}

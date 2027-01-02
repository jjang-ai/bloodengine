/*
 * vulkan_vision_ops_test.cpp — Vulkan 1.1 vision compute shaders (LayerNorm, GELU-tanh,
 * bidirectional full SDPA, 2D spatial avg-pool, embedding scatter, and bidirectional
 * image-span support in sdpa_causal) verified against FP64 references at even and odd shapes.
 *
 * Licensed under the MIT License.
 */
#include "vk_context.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace bloodengine::vulkan;

static int g_failed = 0;
static uint32_t g_seed = 42;

static double rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return static_cast<double>(g_seed) / 2147483648.0 - 1.0;
}
static std::vector<float> noise(size_t n, double scale = 1.0, double bias = 0.0) {
    std::vector<float> v(n);
    for (float& f : v) f = static_cast<float>(rnd() * scale + bias);
    return v;
}

static void check(const std::string& name, const std::vector<float>& got, const std::vector<double>& want, double tol) {
    if (got.size() != want.size()) {
        ++g_failed;
        std::printf("FAIL %-56s size %zu != %zu\n", name.c_str(), got.size(), want.size());
        return;
    }
    double err = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i])) {
            err = INFINITY;
            break;
        }
        const double d = std::fabs(double(got[i]) - want[i]);
        if (!(d <= err)) err = d;
    }
    const bool ok = err <= tol;
    if (!ok) ++g_failed;
    std::printf("%s %-56s largest error %.2e\n", ok ? "ok  " : "FAIL", name.c_str(), err);
}

struct Bench {
    Context ctx;
    std::vector<Buf> bufs;
    ~Bench() { clear(); }
    void clear() { for (Buf& b : bufs) ctx.free(b); bufs.clear(); }
    template <typename T> Buf in(const std::vector<T>& v) {
        Buf b = out(v.size() * sizeof(T));
        ctx.upload(b, 0, v.data(), v.size() * sizeof(T));
        return b;
    }
    Buf out(size_t bytes) { bufs.push_back(ctx.alloc(bytes, Mem::Device)); return bufs.back(); }
    void run(const std::function<void(VkCommandBuffer, VkDescriptorPool)>& f) {
        VkDescriptorPool pool = ctx.new_pool(32);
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
        ctx.barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        ctx.copy(cb, b, r, n * 4);
        ctx.barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        ctx.end_submit_wait(cb);
        ctx.invalidate(r);
        std::vector<float> v(n);
        std::memcpy(v.data(), r.mapped, n * 4);
        ctx.free_cmd(cb);
        ctx.free(r);
        return v;
    }
};

static void test_layernorm(Bench& b, uint32_t M, uint32_t D, bool has_bias, double shift, float eps) {
    auto x = noise(size_t(M) * D, 1.5, shift);
    auto w = noise(D, 1.0, 0.5);
    auto bias = noise(D, 0.5);
    std::vector<double> want(size_t(M) * D);
    for (uint32_t m = 0; m < M; ++m) {
        double mean = 0.0;
        for (uint32_t d = 0; d < D; ++d) mean += double(x[size_t(m) * D + d]);
        mean /= double(D);
        double var = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            const double diff = double(x[size_t(m) * D + d]) - mean;
            var += diff * diff;
        }
        var /= double(D);
        const double inv = 1.0 / std::sqrt(var + double(eps));
        for (uint32_t d = 0; d < D; ++d) {
            const double bv = has_bias ? double(bias[d]) : 0.0;
            want[size_t(m) * D + d] = (double(x[size_t(m) * D + d]) - mean) * inv * double(w[d]) + bv;
        }
    }
    Buf bx = b.in(x), bw = b.in(w), bb = b.in(bias), by = b.out(want.size() * 4);
    const struct { uint32_t M, D, has_bias; float eps; } pc{M, D, has_bias ? 1u : 0u, eps};
    b.run([&](VkCommandBuffer cb, VkDescriptorPool pool) {
        b.ctx.dispatch(cb, pool, PIPE_VISION_LAYERNORM, {&bx, &bw, &bb, &by}, &pc, sizeof(pc), M);
    });
    char label[96];
    std::snprintf(label, sizeof(label), "vision_layernorm %ux%u bias=%d shift=%.0f", M, D, int(has_bias), shift);
    check(label, b.read(by, want.size()), want, 2e-5);
    b.clear();
}

static void test_gelu_tanh(Bench& b, uint32_t M, uint32_t D) {
    const size_t count = size_t(M) * D;
    auto x = noise(count, 4.0);
    if (count >= 7) {
        x[0] = -100.0f; x[1] = -20.0f; x[2] = -1.0f; x[3] = 0.0f;
        x[4] = 1.0f; x[5] = 20.0f; x[6] = 100.0f;
    }
    Buf bx = b.in(x), by = b.out(count * 4);
    const uint32_t pc[2] = {M, D};
    b.run([&](VkCommandBuffer cb, VkDescriptorPool pool) {
        b.ctx.dispatch(cb, pool, PIPE_VISION_GELU_TANH, {&bx, &by}, pc, sizeof(pc), (D + 255) / 256, M);
    });
    const auto got = b.read(by, count);
    constexpr double c0 = 0.7978845608028654;
    double err = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(got[i])) { err = INFINITY; break; }
        const double v = double(x[i]);
        const double t = c0 * (v + 0.044715 * v * v * v);
        const double want = 0.5 * v * (1.0 + std::tanh(t));
        const double d = std::fabs(double(got[i]) - want);
        if (!(d <= err)) err = d;
    }
    char label[96];
    std::snprintf(label, sizeof(label), "vision_gelu_tanh %ux%u", M, D);
    const bool ok = err <= 2e-5;
    if (!ok) ++g_failed;
    std::printf("%s %-56s largest error %.2e\n", ok ? "ok  " : "FAIL", label, err);
    b.clear();
}

static void test_sdpa_full(Bench& b, uint32_t N, uint32_t H, uint32_t Hd, uint32_t chunk = 0) {
    const size_t total = size_t(N) * H * Hd;
    auto q = noise(total, 0.7), k = noise(total, 0.7), v = noise(total, 0.7);
    const double scale = 1.0 / std::sqrt(double(Hd));
    std::vector<double> want(total, 0.0);
    std::vector<double> scores(N);
    const size_t stride = size_t(H) * Hd;
    for (uint32_t m = 0; m < N; ++m) {
        for (uint32_t h = 0; h < H; ++h) {
            const size_t qb = m * stride + size_t(h) * Hd;
            double mx = -1e300;
            for (uint32_t t = 0; t < N; ++t) {
                const size_t kb = t * stride + size_t(h) * Hd;
                double dot = 0.0;
                for (uint32_t d = 0; d < Hd; ++d) dot += double(q[qb + d]) * double(k[kb + d]);
                scores[t] = dot * scale;
                if (scores[t] > mx) mx = scores[t];
            }
            double sum = 0.0;
            for (uint32_t t = 0; t < N; ++t) sum += (scores[t] = std::exp(scores[t] - mx));
            for (uint32_t d = 0; d < Hd; ++d) {
                double acc = 0.0;
                for (uint32_t t = 0; t < N; ++t) acc += scores[t] * double(v[t * stride + size_t(h) * Hd + d]);
                want[qb + d] = acc / sum;
            }
        }
    }
    Buf bq = b.in(q), bk = b.in(k), bv = b.in(v), by = b.out(total * 4);
    const uint32_t step = chunk ? chunk : N;
    for (uint32_t r0 = 0; r0 < N; r0 += step) {
        const uint32_t rows = std::min(step, N - r0);
        const struct { uint32_t N, H, Hd; float scale; uint32_t row0; } pc{N, H, Hd, static_cast<float>(scale), r0};
        b.run([&](VkCommandBuffer cb, VkDescriptorPool pool) {
            b.ctx.dispatch(cb, pool, PIPE_VISION_SDPA_FULL, {&bq, &bk, &bv, &by}, &pc, sizeof(pc), H, rows);
        });
    }
    char label[96];
    if (chunk) std::snprintf(label, sizeof(label), "vision_sdpa_full N=%u H=%u Hd=%u chunk=%u", N, H, Hd, chunk);
    else std::snprintf(label, sizeof(label), "vision_sdpa_full N=%u H=%u Hd=%u", N, H, Hd);
    check(label, b.read(by, total), want, 2e-5);
    b.clear();
}

static void test_avgpool2d(Bench& b, uint32_t gh, uint32_t gw, uint32_t D, uint32_t k) {
    auto x = noise(size_t(gh) * gw * D, 2.0);
    const uint32_t oh = gh / k, ow = gw / k;
    std::vector<double> want(size_t(oh) * ow * D, 0.0);
    for (uint32_t oy = 0; oy < oh; ++oy) {
        for (uint32_t ox = 0; ox < ow; ++ox) {
            for (uint32_t d = 0; d < D; ++d) {
                double s = 0.0;
                for (uint32_t ky = 0; ky < k; ++ky) {
                    for (uint32_t kx = 0; kx < k; ++kx) {
                        s += double(x[(size_t(oy * k + ky) * gw + (ox * k + kx)) * D + d]);
                    }
                }
                want[(size_t(oy) * ow + ox) * D + d] = s / double(k * k);
            }
        }
    }
    Buf bx = b.in(x), by = b.out(want.size() * 4);
    const struct { uint32_t gh, gw, D, k, ow; } pc{gh, gw, D, k, ow};
    b.run([&](VkCommandBuffer cb, VkDescriptorPool pool) {
        b.ctx.dispatch(cb, pool, PIPE_VISION_AVGPOOL2D, {&bx, &by}, &pc, sizeof(pc), (D + 63) / 64, oh * ow);
    });
    char label[96];
    std::snprintf(label, sizeof(label), "vision_avgpool2d %ux%u D=%u k=%u", gh, gw, D, k);
    check(label, b.read(by, want.size()), want, 1e-5);
    b.clear();
}

static void test_scatter(Bench& b, uint32_t M, uint32_t H) {
    auto x = noise(size_t(M) * H, 1.0);
    std::vector<uint32_t> rows(size_t(M) * 4, 0u);
    uint32_t n_img = 0;
    for (uint32_t m = 0; m < M; ++m) {
        rows[4 * m + 1] = m;
        if ((m >= 3 && m < 10) || (m >= 19 && m < 24)) rows[4 * m + 3] = ++n_img;
    }
    auto img = noise(size_t(n_img) * H, 2.0, 3.0);
    std::vector<double> want(size_t(M) * H);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t idx1 = rows[4 * m + 3];
        for (uint32_t k = 0; k < H; ++k) {
            want[size_t(m) * H + k] = idx1 ? double(img[size_t(idx1 - 1) * H + k]) : double(x[size_t(m) * H + k]);
        }
    }
    Buf br = b.in(rows), bi = b.in(img), bx = b.in(x);
    const uint32_t pc[2] = {M, H};
    b.run([&](VkCommandBuffer cb, VkDescriptorPool pool) {
        b.ctx.dispatch(cb, pool, PIPE_VISION_SCATTER, {&br, &bi, &bx}, pc, sizeof(pc), (H + 63) / 64, M);
    });
    char label[96];
    std::snprintf(label, sizeof(label), "vision_scatter_emb M=%u H=%u imgs=%u", M, H, n_img);
    check(label, b.read(bx, want.size()), want, 0.0);
    b.clear();
}

static void test_causal_bidirectional_span(Bench& b) {
    /* Sequence of 11 tokens: [0..2] text, [3..7] bidirectional image span (end=8), [8..10] text. */
    const uint32_t M = 11, Hq = 4, Hkv = 2, Hd = 20, win = 8;
    const double scale = 1.0 / std::sqrt(double(Hd));
    auto q = noise(size_t(M) * Hq * Hd, 0.7);
    auto k = noise(size_t(M) * Hkv * Hd, 0.7);
    auto v = noise(size_t(M) * Hkv * Hd, 0.7);
    std::vector<uint32_t> rows(size_t(M) * 4, 0u);
    for (uint32_t m = 0; m < M; ++m) {
        rows[4 * m + 1] = m;
        rows[4 * m + 2] = (m >= 3 && m < 8) ? 8u : 0u;
    }
    std::vector<double> want(size_t(M) * Hq * Hd, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t pos1 = m + 1;
        const uint32_t end = std::max(pos1, rows[4 * m + 2]);
        const uint32_t t0 = (pos1 > win) ? pos1 - win : 0u;
        for (uint32_t hq = 0; hq < Hq; ++hq) {
            const uint32_t hkv = hq / (Hq / Hkv);
            const size_t qb = (size_t(m) * Hq + hq) * Hd;
            std::vector<double> sc(end - t0);
            double mx = -1e300;
            for (uint32_t t = t0; t < end; ++t) {
                const size_t kb = (size_t(t) * Hkv + hkv) * Hd;
                double dot = 0.0;
                for (uint32_t d = 0; d < Hd; ++d) dot += double(q[qb + d]) * double(k[kb + d]);
                sc[t - t0] = dot * scale;
                if (sc[t - t0] > mx) mx = sc[t - t0];
            }
            double sum = 0.0;
            for (double& s : sc) sum += (s = std::exp(s - mx));
            for (uint32_t d = 0; d < Hd; ++d) {
                double acc = 0.0;
                for (uint32_t t = t0; t < end; ++t) acc += sc[t - t0] * double(v[(size_t(t) * Hkv + hkv) * Hd + d]);
                want[qb + d] = acc / sum;
            }
        }
    }
    Buf bq = b.in(q), bk = b.in(k), bv = b.in(v), by = b.out(want.size() * 4), br = b.in(rows);
    const struct { uint32_t M, row0, Hq, Hkv, Hd, window; float scale; } pc{M, 0, Hq, Hkv, Hd, win, static_cast<float>(scale)};
    b.run([&](VkCommandBuffer cb, VkDescriptorPool pool) {
        b.ctx.dispatch(cb, pool, PIPE_SDPA, {&bq, &bk, &bv, &by, &br}, &pc, sizeof(pc), Hq, M);
    });
    check("sdpa_causal bidirectional image span + window", b.read(by, want.size()), want, 2e-5);
    b.clear();
}

int main() {
    try {
        Bench b;
        std::printf("device: %.*s\n", static_cast<int>(b.ctx.info.name_len), reinterpret_cast<const char*>(b.ctx.info.name));
        test_layernorm(b, 1, 64, true, 0.0, 1e-6f);
        test_layernorm(b, 13, 67, true, 50.0, 1e-6f);
        test_layernorm(b, 137, 317, false, -25.0, 1e-5f);
        test_layernorm(b, 17, 1152, true, 10.0, 1e-6f);

        test_gelu_tanh(b, 1, 1);
        test_gelu_tanh(b, 1, 67);
        test_gelu_tanh(b, 13, 79);
        test_gelu_tanh(b, 65, 63);
        test_gelu_tanh(b, 4096, 4304);

        test_sdpa_full(b, 1, 1, 16);
        test_sdpa_full(b, 17, 3, 37);
        test_sdpa_full(b, 137, 4, 72, 64);
        test_sdpa_full(b, 1025, 2, 64, 256);

        test_avgpool2d(b, 4, 4, 67, 2);
        test_avgpool2d(b, 9, 9, 131, 3);
        test_avgpool2d(b, 64, 64, 64, 4);

        test_scatter(b, 37, 67);
        test_causal_bidirectional_span(b);

        if (g_failed) {
            std::printf("%d vision shader check(s) FAILED\n", g_failed);
            return 1;
        }
        std::printf("all vision shader checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}

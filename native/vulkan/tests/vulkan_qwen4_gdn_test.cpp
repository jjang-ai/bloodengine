/*
 * vulkan_qwen4_gdn_test.cpp — Qwen4 conv1d/SiLU, Gated DeltaNet recurrence, and gated RMSNorm shaders
 * verified against FP64 references at even and odd shapes, plus the composed conv1d -> GDN -> norm block.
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
static std::vector<double> to_d(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }

static void check(const std::string& name, const std::vector<float>& got, const std::vector<double>& want, double tol) {
    if (got.size() != want.size()) {
        ++g_failed;
        std::printf("FAIL %-52s size %zu != %zu\n", name.c_str(), got.size(), want.size());
        return;
    }
    double err = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = std::fabs(double(got[i]) - want[i]);
        if (!(d <= err)) err = d;
    }
    const bool ok = err <= tol;
    if (!ok) ++g_failed;
    std::printf("%s %-52s largest error %.2e\n", ok ? "ok  " : "FAIL", name.c_str(), err);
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

/* ---------------- FP64 references ---------------- */

static double silu_f64(double x) {
    return x >= 0.0 ? x / (1.0 + std::exp(-x)) : x * std::exp(x) / (1.0 + std::exp(x));
}
static double sigmoid_f64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

static std::vector<double> conv1d_silu_ref(const std::vector<float>& x, const std::vector<float>& w,
                                           const std::vector<double>& state_in, uint32_t M, uint32_t C, uint32_t K,
                                           uint32_t apply_silu, std::vector<double>& state_out) {
    state_out = state_in;
    std::vector<double> y(size_t(M) * C, 0.0);
    std::vector<double> hist(K > 1 ? K - 1 : 0, 0.0);
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t k = 0; k + 1 < K; ++k) hist[k] = state_in[size_t(k) * C + c];
        for (uint32_t m = 0; m < M; ++m) {
            const double xv = double(x[size_t(m) * C + c]);
            double acc = 0.0;
            for (uint32_t k = 0; k + 1 < K; ++k) acc += hist[k] * double(w[size_t(c) * K + k]);
            acc += xv * double(w[size_t(c) * K + (K - 1)]);
            y[size_t(m) * C + c] = apply_silu ? silu_f64(acc) : acc;
            if (K > 1) {
                for (uint32_t k = 0; k + 2 < K; ++k) hist[k] = hist[k + 1];
                hist[K - 2] = xv;
            }
        }
        for (uint32_t k = 0; k + 1 < K; ++k) state_out[size_t(k) * C + c] = hist[k];
    }
    return y;
}

struct GdnShape {
    uint32_t Hk, Hv, Dk, Dv, tiled_v;
};

static void gdn_ref(const std::vector<double>& qkv, const std::vector<float>& a_proj,
                    const std::vector<float>& b_proj, const std::vector<float>& A_log,
                    const std::vector<float>& dt_bias, std::vector<double>& state, uint32_t M,
                    const GdnShape& s, float l2_eps, std::vector<double>& out) {
    const uint32_t q_dim = s.Hk * s.Dk;
    const uint32_t v_dim = s.Hv * s.Dv;
    const uint32_t conv_dim = 2u * q_dim + v_dim;
    const double eps = double(l2_eps);
    const double inv_sqrt_dk = 1.0 / std::sqrt(double(s.Dk));
    out.assign(size_t(M) * v_dim, 0.0);
    std::vector<double> qv(s.Dk), kv(s.Dk);
    for (uint32_t hv = 0; hv < s.Hv; ++hv) {
        const uint32_t hk = s.tiled_v ? (hv % s.Hk) : (hv / (s.Hv / s.Hk));
        const double neg_exp_a = -std::exp(double(A_log[hv]));
        const double dtb = double(dt_bias[hv]);
        for (uint32_t m = 0; m < M; ++m) {
            const size_t row = size_t(m) * conv_dim;
            double q_ss = 0.0, k_ss = 0.0;
            for (uint32_t j = 0; j < s.Dk; ++j) {
                const double qj = qkv[row + size_t(hk) * s.Dk + j];
                const double kj = qkv[row + q_dim + size_t(hk) * s.Dk + j];
                qv[j] = qj;
                kv[j] = kj;
                q_ss += qj * qj;
                k_ss += kj * kj;
            }
            const double qn = 1.0 / std::sqrt(q_ss + eps) * inv_sqrt_dk;
            const double kn = 1.0 / std::sqrt(k_ss + eps);
            for (uint32_t j = 0; j < s.Dk; ++j) { qv[j] *= qn; kv[j] *= kn; }
            const double a_val = double(a_proj[size_t(m) * s.Hv + hv]) + dtb;
            const double sp = (a_val > 20.0) ? a_val : ((a_val < -20.0) ? std::exp(a_val) : std::log1p(std::exp(a_val)));
            const double dec = std::exp(neg_exp_a * sp);
            const double beta = sigmoid_f64(double(b_proj[size_t(m) * s.Hv + hv]));
            for (uint32_t col = 0; col < s.Dv; ++col) {
                const size_t sbase = (size_t(hv) * s.Dk) * s.Dv + col;
                double pred = 0.0;
                for (uint32_t j = 0; j < s.Dk; ++j) {
                    const size_t idx = sbase + size_t(j) * s.Dv;
                    const double sj = state[idx] * dec;
                    state[idx] = sj;
                    pred += kv[j] * sj;
                }
                const double vv = qkv[row + 2u * q_dim + size_t(hv) * s.Dv + col];
                const double bdel = beta * (vv - pred);
                double yv = 0.0;
                for (uint32_t j = 0; j < s.Dk; ++j) {
                    const size_t idx = sbase + size_t(j) * s.Dv;
                    const double sj = kv[j] * bdel + state[idx];
                    state[idx] = sj;
                    yv += qv[j] * sj;
                }
                out[size_t(m) * v_dim + size_t(hv) * s.Dv + col] = yv;
            }
        }
    }
}

static std::vector<double> gated_rmsnorm_ref(const std::vector<double>& y_in, const std::vector<double>& z_gate,
                                             const std::vector<float>& w, uint32_t M, uint32_t Hv, uint32_t Dv,
                                             float eps, uint32_t z_sigmoid) {
    std::vector<double> out(size_t(M) * Hv * Dv, 0.0);
    const double e = double(eps);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t hv = 0; hv < Hv; ++hv) {
            const size_t base = (size_t(m) * Hv + hv) * Dv;
            double ss = 0.0;
            for (uint32_t d = 0; d < Dv; ++d) { const double v = y_in[base + d]; ss += v * v; }
            const double inv_rms = 1.0 / std::sqrt(ss / double(Dv) + e);
            for (uint32_t d = 0; d < Dv; ++d) {
                const double gv = z_sigmoid ? sigmoid_f64(z_gate[base + d]) : silu_f64(z_gate[base + d]);
                out[base + d] = (y_in[base + d] * inv_rms * double(w[d])) * gv;
            }
        }
    }
    return out;
}

/* ---------------- conv1d_silu ---------------- */

static void conv1d(Bench& t, uint32_t M, uint32_t C, uint32_t K, uint32_t silu, bool zero_state) {
    const auto x = noise(size_t(M) * C, 2.0);
    const auto w = noise(size_t(C) * K);
    auto st = noise(size_t(K - 1) * C, 0.5);
    if (zero_state) std::fill(st.begin(), st.end(), 0.0f);
    const Buf bx = t.in(x), bw = t.in(w), bs = t.in(st), by = t.out(size_t(M) * C * 4);
    const struct { uint32_t M, C, K_conv, apply_silu; } pc{M, C, K, silu};
    static_assert(sizeof(pc) == 16, "conv1d push constants must be 16 bytes");
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_CONV1D_SILU, {&bx, &bw, &bs, &by}, &pc, sizeof(pc), (C + 63u) / 64u);
    });
    std::vector<double> st_out;
    const auto want = conv1d_silu_ref(x, w, to_d(st), M, C, K, silu, st_out);
    const std::string name = "conv1d M=" + std::to_string(M) + " C=" + std::to_string(C) + " K=" + std::to_string(K) +
                             " silu=" + std::to_string(silu) + (zero_state ? " zero-state" : "");
    check(name + " y", t.read(by, want.size()), want, 2e-5);
    check(name + " state", t.read(bs, st_out.size()), st_out, 1e-6);
    t.clear();
}

static void conv1d_continuity(Bench& t, uint32_t C, uint32_t K, uint32_t silu) {
    const uint32_t M = 22, P = 17;
    const auto x = noise(size_t(M) * C, 2.0);
    const auto w = noise(size_t(C) * K);
    const auto st0 = noise(size_t(K - 1) * C, 0.5);
    const Buf bw = t.in(w);
    const uint32_t gx = (C + 63u) / 64u;

    const Buf bx = t.in(x), bs0 = t.in(st0), by = t.out(size_t(M) * C * 4);
    const struct { uint32_t M, C, K_conv, apply_silu; } pc{M, C, K, silu};
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_CONV1D_SILU, {&bx, &bw, &bs0, &by}, &pc, sizeof(pc), gx);
    });
    const auto single_y = t.read(by, size_t(M) * C);
    const auto single_state = t.read(bs0, size_t(K - 1) * C);

    const Buf bx_pre = t.in(std::vector<float>(x.begin(), x.begin() + size_t(P) * C));
    const Buf bs = t.in(st0), by_pre = t.out(size_t(P) * C * 4);
    const struct { uint32_t M, C, K_conv, apply_silu; } pcp{P, C, K, silu}, pcd{1, C, K, silu};
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_CONV1D_SILU, {&bx_pre, &bw, &bs, &by_pre}, &pcp, sizeof(pcp), gx);
    });
    std::vector<float> split_y = t.read(by_pre, size_t(P) * C);
    for (uint32_t r = P; r < M; ++r) {
        const Buf bxr = t.in(std::vector<float>(x.begin() + size_t(r) * C, x.begin() + size_t(r + 1) * C));
        const Buf byr = t.out(size_t(C) * 4);
        t.run([&](auto cb, auto pool) {
            t.ctx.dispatch(cb, pool, PIPE_QWEN4_CONV1D_SILU, {&bxr, &bw, &bs, &byr}, &pcd, sizeof(pcd), gx);
        });
        const auto yr = t.read(byr, size_t(C));
        split_y.insert(split_y.end(), yr.begin(), yr.end());
    }
    const auto split_state = t.read(bs, size_t(K - 1) * C);

    std::vector<double> st_out;
    const auto want_y = conv1d_silu_ref(x, w, to_d(st0), M, C, K, silu, st_out);
    const std::string name = "conv1d continuity C=" + std::to_string(C) + " K=" + std::to_string(K) +
                             " silu=" + std::to_string(silu);
    check(name + " single vs fp64", single_y, want_y, 2e-5);
    check(name + " split vs fp64", split_y, want_y, 2e-5);
    check(name + " split vs single y", single_y, to_d(split_y), 1e-6);
    check(name + " single state", single_state, st_out, 1e-6);
    check(name + " split state", split_state, st_out, 1e-6);
    check(name + " split vs single state", single_state, to_d(split_state), 1e-6);
    t.clear();
}

/* ---------------- gdn_recurrence ---------------- */

static void dispatch_gdn(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool, const Buf& bqkv,
                         const Buf& ba, const Buf& bb, const Buf& balog, const Buf& bdt, const Buf& bstate,
                         const Buf& bout, uint32_t M, const GdnShape& s) {
    const struct { uint32_t M, H_k, H_v, D_k, D_v, tiled_v; float l2_eps; } pc{
        M, s.Hk, s.Hv, s.Dk, s.Dv, s.tiled_v, 1e-6f};
    static_assert(sizeof(pc) == 28, "gdn push constants must be 28 bytes");
    ctx.dispatch(cb, pool, PIPE_QWEN4_GDN_RECURRENCE, {&bqkv, &ba, &bb, &balog, &bdt, &bstate, &bout},
                 &pc, sizeof(pc), s.Hv);
}

struct GdnInputs {
    std::vector<float> qkv, a_proj, b_proj, A_log, dt_bias, state;
};

static GdnInputs make_gdn_inputs(uint32_t M, const GdnShape& s, bool extreme) {
    const uint32_t conv_dim = 2u * s.Hk * s.Dk + s.Hv * s.Dv;
    GdnInputs in;
    in.qkv = noise(size_t(M) * conv_dim, 2.0);
    in.a_proj = noise(size_t(M) * s.Hv);
    in.b_proj = noise(size_t(M) * s.Hv);
    in.A_log = noise(s.Hv);
    in.dt_bias = noise(s.Hv);
    in.state = noise(size_t(s.Hv) * s.Dk * s.Dv, 0.5);
    if (extreme) {
        static const float hot[5] = {30.0f, -30.0f, 25.5f, -25.5f, 0.0f};
        for (size_t i = 0; i < in.a_proj.size(); ++i) in.a_proj[i] = hot[i % 5];
        std::fill(in.dt_bias.begin(), in.dt_bias.end(), 0.0f);
    }
    return in;
}

static void gdn(Bench& t, uint32_t M, const GdnShape& s, bool extreme) {
    const GdnInputs in = make_gdn_inputs(M, s, extreme);
    const Buf bqkv = t.in(in.qkv), ba = t.in(in.a_proj), bb = t.in(in.b_proj), balog = t.in(in.A_log);
    const Buf bdt = t.in(in.dt_bias), bst = t.in(in.state);
    const uint32_t v_dim = s.Hv * s.Dv;
    const Buf bout = t.out(size_t(M) * v_dim * 4);
    t.run([&](auto cb, auto pool) {
        dispatch_gdn(t.ctx, cb, pool, bqkv, ba, bb, balog, bdt, bst, bout, M, s);
    });
    std::vector<double> state = to_d(in.state), want;
    gdn_ref(to_d(in.qkv), in.a_proj, in.b_proj, in.A_log, in.dt_bias, state, M, s, 1e-6f, want);
    const std::string name = "gdn M=" + std::to_string(M) + " Hk/Hv=" + std::to_string(s.Hk) + "/" + std::to_string(s.Hv) +
                             " Dk/Dv=" + std::to_string(s.Dk) + "/" + std::to_string(s.Dv) +
                             " tiled_v=" + std::to_string(s.tiled_v) + (extreme ? " extreme" : "");
    check(name + " out", t.read(bout, want.size()), want, 1e-4);
    check(name + " state", t.read(bst, state.size()), state, 2e-4);
    t.clear();
}

static void gdn_continuity(Bench& t, const GdnShape& s) {
    const uint32_t M = 22, P = 17;
    const GdnInputs in = make_gdn_inputs(M, s, false);
    const uint32_t conv_dim = 2u * s.Hk * s.Dk + s.Hv * s.Dv;
    const uint32_t v_dim = s.Hv * s.Dv;

    const Buf bqkv = t.in(in.qkv), ba = t.in(in.a_proj), bb = t.in(in.b_proj), balog = t.in(in.A_log), bdt = t.in(in.dt_bias);
    const Buf bst_single = t.in(in.state), bout_single = t.out(size_t(M) * v_dim * 4);
    t.run([&](auto cb, auto pool) {
        dispatch_gdn(t.ctx, cb, pool, bqkv, ba, bb, balog, bdt, bst_single, bout_single, M, s);
    });
    const auto single_out = t.read(bout_single, size_t(M) * v_dim);
    const auto single_state = t.read(bst_single, in.state.size());

    const Buf bst = t.in(in.state), bout_pre = t.out(size_t(P) * v_dim * 4);
    t.run([&](auto cb, auto pool) {
        dispatch_gdn(t.ctx, cb, pool, bqkv, ba, bb, balog, bdt, bst, bout_pre, P, s);
    });
    std::vector<float> split_out = t.read(bout_pre, size_t(P) * v_dim);
    for (uint32_t r = P; r < M; ++r) {
        const Buf bq = t.in(std::vector<float>(in.qkv.begin() + size_t(r) * conv_dim, in.qkv.begin() + size_t(r + 1) * conv_dim));
        const Buf bar = t.in(std::vector<float>(in.a_proj.begin() + size_t(r) * s.Hv, in.a_proj.begin() + size_t(r + 1) * s.Hv));
        const Buf bbr = t.in(std::vector<float>(in.b_proj.begin() + size_t(r) * s.Hv, in.b_proj.begin() + size_t(r + 1) * s.Hv));
        const Buf bo = t.out(size_t(v_dim) * 4);
        t.run([&](auto cb, auto pool) {
            dispatch_gdn(t.ctx, cb, pool, bq, bar, bbr, balog, bdt, bst, bo, 1, s);
        });
        const auto yr = t.read(bo, size_t(v_dim));
        split_out.insert(split_out.end(), yr.begin(), yr.end());
    }
    const auto split_state = t.read(bst, in.state.size());

    std::vector<double> state_ref = to_d(in.state), want_out;
    gdn_ref(to_d(in.qkv), in.a_proj, in.b_proj, in.A_log, in.dt_bias, state_ref, M, s, 1e-6f, want_out);
    const std::string name = "gdn continuity Hk/Hv=" + std::to_string(s.Hk) + "/" + std::to_string(s.Hv) +
                             " Dk/Dv=" + std::to_string(s.Dk) + "/" + std::to_string(s.Dv);
    check(name + " single vs fp64", single_out, want_out, 1e-4);
    check(name + " split vs fp64", split_out, want_out, 1e-4);
    check(name + " split vs single out", single_out, to_d(split_out), 1e-6);
    check(name + " single state", single_state, state_ref, 2e-4);
    check(name + " split state", split_state, state_ref, 2e-4);
    check(name + " split vs single state", single_state, to_d(split_state), 1e-6);
    t.clear();
}

/* ---------------- gated RMSNorm ---------------- */

static void gated_rmsnorm(Bench& t, uint32_t M, uint32_t Hv, uint32_t Dv, uint32_t z_sigmoid) {
    const size_t n = size_t(M) * Hv * Dv;
    const auto y = noise(n, 2.0), z = noise(n, 2.0), w = noise(Dv);
    const Buf by = t.in(y), bz = t.in(z), bw = t.in(w), bo = t.out(n * 4);
    const struct { uint32_t M, H_v, D_v; float eps; uint32_t z_sigmoid; } pc{M, Hv, Dv, 1e-6f, z_sigmoid};
    static_assert(sizeof(pc) == 20, "gated rmsnorm push constants must be 20 bytes");
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_GATED_RMSNORM, {&by, &bz, &bw, &bo}, &pc, sizeof(pc), Hv, M);
    });
    const auto want = gated_rmsnorm_ref(to_d(y), to_d(z), w, M, Hv, Dv, 1e-6f, z_sigmoid);
    const std::string name = "gated_rmsnorm M=" + std::to_string(M) + " Hv=" + std::to_string(Hv) +
                             " Dv=" + std::to_string(Dv) + " z_sigmoid=" + std::to_string(z_sigmoid);
    check(name, t.read(bo, want.size()), want, 1e-5);
    t.clear();
}

/* ---------------- Composed conv1d_silu -> gdn_recurrence -> gated_rmsnorm ---------------- */

struct BlockData {
    std::vector<float> x, convw, convst0, a_proj, b_proj, A_log, dt_bias, gst0, z, nw;
};

static BlockData make_block_data(uint32_t M, const GdnShape& g, uint32_t K_conv) {
    const uint32_t conv_dim = 2u * g.Hk * g.Dk + g.Hv * g.Dv;
    const uint32_t v_dim = g.Hv * g.Dv;
    BlockData d;
    d.x = noise(size_t(M) * conv_dim, 2.0);
    d.convw = noise(size_t(conv_dim) * K_conv);
    d.convst0 = noise(size_t(K_conv - 1) * conv_dim, 0.5);
    d.a_proj = noise(size_t(M) * g.Hv);
    d.b_proj = noise(size_t(M) * g.Hv);
    d.A_log = noise(g.Hv);
    d.dt_bias = noise(g.Hv);
    d.gst0 = noise(size_t(g.Hv) * g.Dk * g.Dv, 0.5);
    d.z = noise(size_t(M) * v_dim, 2.0);
    d.nw = noise(g.Dv);
    return d;
}

static std::vector<float> rows_of(const std::vector<float>& v, uint32_t r0, uint32_t rows, uint32_t width) {
    return std::vector<float>(v.begin() + size_t(r0) * width, v.begin() + size_t(r0 + rows) * width);
}

static void dispatch_composed(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool, const Buf& bx,
                              const Buf& bconvw, const Buf& bconvstate, const Buf& bqkv, const Buf& ba,
                              const Buf& bb, const Buf& balog, const Buf& bdt, const Buf& bgstate,
                              const Buf& bmid, const Buf& bz, const Buf& bnw, const Buf& bout, uint32_t M,
                              const GdnShape& g, uint32_t K_conv) {
    const uint32_t conv_dim = 2u * g.Hk * g.Dk + g.Hv * g.Dv;
    const struct { uint32_t M, C, K_conv, apply_silu; } pcc{M, conv_dim, K_conv, 1u};
    ctx.dispatch(cb, pool, PIPE_QWEN4_CONV1D_SILU, {&bx, &bconvw, &bconvstate, &bqkv}, &pcc, sizeof(pcc),
                 (conv_dim + 63u) / 64u);
    ctx.compute_barrier(cb);
    dispatch_gdn(ctx, cb, pool, bqkv, ba, bb, balog, bdt, bgstate, bmid, M, g);
    ctx.compute_barrier(cb);
    const struct { uint32_t M, H_v, D_v; float eps; uint32_t z_sigmoid; } pcn{M, g.Hv, g.Dv, 1e-6f, 1u};
    ctx.dispatch(cb, pool, PIPE_QWEN4_GATED_RMSNORM, {&bmid, &bz, &bnw, &bout}, &pcn, sizeof(pcn), g.Hv, M);
}

static void composed_ref(const BlockData& d, uint32_t M, const GdnShape& g, uint32_t K_conv,
                         std::vector<double>& conv_state, std::vector<double>& gstate,
                         std::vector<double>& out) {
    const uint32_t conv_dim = 2u * g.Hk * g.Dk + g.Hv * g.Dv;
    const auto qkv = conv1d_silu_ref(d.x, d.convw, to_d(d.convst0), M, conv_dim, K_conv, 1u, conv_state);
    gstate = to_d(d.gst0);
    std::vector<double> y;
    gdn_ref(qkv, d.a_proj, d.b_proj, d.A_log, d.dt_bias, gstate, M, g, 1e-6f, y);
    out = gated_rmsnorm_ref(y, to_d(d.z), d.nw, M, g.Hv, g.Dv, 1e-6f, 1u);
}

static std::string shape_name(const GdnShape& g) {
    return " Hk/Hv=" + std::to_string(g.Hk) + "/" + std::to_string(g.Hv) +
           " Dk/Dv=" + std::to_string(g.Dk) + "/" + std::to_string(g.Dv);
}

static void composed(Bench& t, uint32_t M, const GdnShape& g, uint32_t K_conv) {
    const uint32_t conv_dim = 2u * g.Hk * g.Dk + g.Hv * g.Dv;
    const uint32_t v_dim = g.Hv * g.Dv;
    const BlockData d = make_block_data(M, g, K_conv);
    const Buf bx = t.in(d.x), bconvw = t.in(d.convw), bconvst = t.in(d.convst0);
    const Buf ba = t.in(d.a_proj), bb = t.in(d.b_proj), balog = t.in(d.A_log), bdt = t.in(d.dt_bias);
    const Buf bgst = t.in(d.gst0), bz = t.in(d.z), bnw = t.in(d.nw);
    const Buf bqkv = t.out(size_t(M) * conv_dim * 4), bmid = t.out(size_t(M) * v_dim * 4), bout = t.out(size_t(M) * v_dim * 4);
    t.run([&](auto cb, auto pool) {
        dispatch_composed(t.ctx, cb, pool, bx, bconvw, bconvst, bqkv, ba, bb, balog, bdt, bgst, bmid, bz, bnw, bout, M, g, K_conv);
    });
    std::vector<double> conv_state, gstate, want;
    composed_ref(d, M, g, K_conv, conv_state, gstate, want);
    const std::string name = "composed M=" + std::to_string(M) + shape_name(g);
    check(name + " out", t.read(bout, want.size()), want, 3e-5);
    check(name + " conv state", t.read(bconvst, conv_state.size()), conv_state, 1e-6);
    check(name + " gdn state", t.read(bgst, gstate.size()), gstate, 2e-4);
    t.clear();
}

static void composed_split(Bench& t, uint32_t P, uint32_t steps, const GdnShape& g, uint32_t K_conv) {
    const uint32_t M = P + steps;
    const uint32_t conv_dim = 2u * g.Hk * g.Dk + g.Hv * g.Dv;
    const uint32_t v_dim = g.Hv * g.Dv;
    const BlockData d = make_block_data(M, g, K_conv);
    const Buf bconvw = t.in(d.convw), balog = t.in(d.A_log), bdt = t.in(d.dt_bias), bnw = t.in(d.nw);

    // single-pass run over all M rows
    const Buf bx = t.in(d.x), ba = t.in(d.a_proj), bb = t.in(d.b_proj), bz = t.in(d.z);
    const Buf bconvst = t.in(d.convst0), bgst = t.in(d.gst0);
    const Buf bqkv = t.out(size_t(M) * conv_dim * 4), bmid = t.out(size_t(M) * v_dim * 4), bout = t.out(size_t(M) * v_dim * 4);
    t.run([&](auto cb, auto pool) {
        dispatch_composed(t.ctx, cb, pool, bx, bconvw, bconvst, bqkv, ba, bb, balog, bdt, bgst, bmid, bz, bnw, bout, M, g, K_conv);
    });
    const auto single_out = t.read(bout, size_t(M) * v_dim);
    const auto single_convst = t.read(bconvst, d.convst0.size());
    const auto single_gst = t.read(bgst, d.gst0.size());

    // P-row prefill, then single-row decode steps sharing the rolling conv and GDN states
    const Buf spx = t.in(rows_of(d.x, 0, P, conv_dim));
    const Buf spa = t.in(rows_of(d.a_proj, 0, P, g.Hv)), spb = t.in(rows_of(d.b_proj, 0, P, g.Hv));
    const Buf spz = t.in(rows_of(d.z, 0, P, v_dim));
    const Buf spconvst = t.in(d.convst0), spgst = t.in(d.gst0);
    const Buf spqkv = t.out(size_t(P) * conv_dim * 4), spmid = t.out(size_t(P) * v_dim * 4), spout = t.out(size_t(P) * v_dim * 4);
    t.run([&](auto cb, auto pool) {
        dispatch_composed(t.ctx, cb, pool, spx, bconvw, spconvst, spqkv, spa, spb, balog, bdt, spgst, spmid, spz, bnw, spout, P, g, K_conv);
    });
    std::vector<float> split_out = t.read(spout, size_t(P) * v_dim);
    for (uint32_t r = P; r < M; ++r) {
        const Buf dx = t.in(rows_of(d.x, r, 1, conv_dim));
        const Buf da = t.in(rows_of(d.a_proj, r, 1, g.Hv)), db = t.in(rows_of(d.b_proj, r, 1, g.Hv));
        const Buf dz = t.in(rows_of(d.z, r, 1, v_dim));
        const Buf dqkv = t.out(size_t(conv_dim) * 4), dmid = t.out(size_t(v_dim) * 4), dout = t.out(size_t(v_dim) * 4);
        t.run([&](auto cb, auto pool) {
            dispatch_composed(t.ctx, cb, pool, dx, bconvw, spconvst, dqkv, da, db, balog, bdt, spgst, dmid, dz, bnw, dout, 1, g, K_conv);
        });
        const auto yr = t.read(dout, size_t(v_dim));
        split_out.insert(split_out.end(), yr.begin(), yr.end());
    }
    const auto split_convst = t.read(spconvst, d.convst0.size());
    const auto split_gst = t.read(spgst, d.gst0.size());

    std::vector<double> conv_state, gstate, want;
    composed_ref(d, M, g, K_conv, conv_state, gstate, want);
    const std::string name = "composed split " + std::to_string(P) + "+" + std::to_string(steps) + shape_name(g);
    check(name + " split vs fp64", split_out, want, 3e-5);
    check(name + " single vs fp64", single_out, want, 3e-5);
    check(name + " split vs single out", single_out, to_d(split_out), 1e-6);
    check(name + " single conv state", single_convst, conv_state, 1e-6);
    check(name + " split conv state", split_convst, conv_state, 1e-6);
    check(name + " split vs single conv state", single_convst, to_d(split_convst), 1e-6);
    check(name + " single gdn state", single_gst, gstate, 2e-4);
    check(name + " split gdn state", split_gst, gstate, 2e-4);
    check(name + " split vs single gdn state", single_gst, to_d(split_gst), 1e-6);
    t.clear();
}

/* ---------------- Hyper-connection and helper shaders ---------------- */

static std::vector<double> hc_norm_ref(const std::vector<float>& x, const std::vector<float>& w,
                                       uint32_t M, uint32_t hc, uint32_t D, float eps) {
    std::vector<double> y(size_t(M) * hc * D, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s = 0; s < hc; ++s) {
            const size_t base = (size_t(m) * hc + s) * D;
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) { const double v = x[base + d]; ss += v * v; }
            const double inv = 1.0 / std::sqrt(ss / double(D) + double(eps));
            for (uint32_t d = 0; d < D; ++d) {
                y[base + d] = double(x[base + d]) * inv * (1.0 + double(w[size_t(s) * D + d]));
            }
        }
    }
    return y;
}

static void hc_norm(Bench& t, uint32_t M, uint32_t hc, uint32_t D) {
    const size_t n = size_t(M) * hc * D;
    const auto x = noise(n, 2.0), w = noise(size_t(hc) * D, 0.5);
    const Buf bx = t.in(x), bw = t.in(w), by = t.out(n * 4);
    const struct { uint32_t M, hc_count, D; float eps; } pc{M, hc, D, 1e-6f};
    static_assert(sizeof(pc) == 16, "hc_norm push constants must be 16 bytes");
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_HC_NORM, {&bx, &bw, &by}, &pc, sizeof(pc), hc, M);
    });
    const auto want = hc_norm_ref(x, w, M, hc, D, 1e-6f);
    const std::string name = "hc_norm M=" + std::to_string(M) + " hc=" + std::to_string(hc) + " D=" + std::to_string(D);
    check(name, t.read(by, want.size()), want, 3e-6);
    t.clear();
}

static std::vector<double> hc_mix_ref(const std::vector<float>& normed, const std::vector<float>& mix_raw,
                                      uint32_t M, uint32_t hc, uint32_t D) {
    std::vector<double> y(size_t(M) * D, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t s = 0; s < hc; ++s) {
                const size_t i = (size_t(m) * hc + s) * D + d;
                acc += sigmoid_f64(double(mix_raw[i])) * double(normed[i]);
            }
            y[size_t(m) * D + d] = acc / double(hc);
        }
    }
    return y;
}

static void hc_mix(Bench& t, uint32_t M, uint32_t hc, uint32_t D) {
    const size_t n = size_t(M) * hc * D;
    const auto normed = noise(n, 2.0);
    auto mix_raw = noise(n, 2.0);
    if (mix_raw.size() >= 2) { mix_raw[0] = 100.0f; mix_raw[1] = -100.0f; }
    const Buf bn = t.in(normed), bm = t.in(mix_raw), by = t.out(size_t(M) * D * 4);
    const struct { uint32_t M, hc_count, D; } pc{M, hc, D};
    static_assert(sizeof(pc) == 12, "hc_mix push constants must be 12 bytes");
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_HC_MIX, {&bn, &bm, &by}, &pc, sizeof(pc), (D + 63u) / 64u, M);
    });
    const auto want = hc_mix_ref(normed, mix_raw, M, hc, D);
    const std::string name = "hc_mix M=" + std::to_string(M) + " hc=" + std::to_string(hc) + " D=" + std::to_string(D);
    check(name, t.read(by, want.size()), want, 3e-6);
    t.clear();
}

static std::vector<double> hc_inject_ref(const std::vector<float>& hyper0, const std::vector<float>& sub,
                                         const std::vector<float>& inj, uint32_t M, uint32_t hc, uint32_t D, float scale) {
    std::vector<double> y = to_d(hyper0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s = 0; s < hc; ++s) {
            const double w_s = 2.0 * sigmoid_f64(double(inj[size_t(m) * hc + s]) * double(scale));
            for (uint32_t d = 0; d < D; ++d) {
                y[(size_t(m) * hc + s) * D + d] += double(sub[size_t(m) * D + d]) * w_s;
            }
        }
    }
    return y;
}

static void hc_inject(Bench& t, uint32_t M, uint32_t hc, uint32_t D, float scale) {
    const auto hvec = noise(size_t(M) * hc * D, 1.0);
    const auto sub = noise(size_t(M) * D, 2.0);
    auto inj = noise(size_t(M) * hc, 2.0);
    if (!inj.empty()) { inj[0] = 100.0f; if (inj.size() > 1) inj[1] = -100.0f; }
    const Buf bh = t.in(hvec), bs = t.in(sub), bi = t.in(inj);
    const struct { uint32_t M, hc_count, D; float scale; } pc{M, hc, D, scale};
    static_assert(sizeof(pc) == 16, "hc_inject push constants must be 16 bytes");
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_HC_INJECT, {&bh, &bs, &bi}, &pc, sizeof(pc), (D + 63u) / 64u, M);
    });
    const auto want = hc_inject_ref(hvec, sub, inj, M, hc, D, scale);
    const std::string name = "hc_inject M=" + std::to_string(M) + " hc=" + std::to_string(hc) + " D=" + std::to_string(D) +
                             " scale=" + std::to_string(scale);
    check(name, t.read(bh, want.size()), want, 3e-6);
    t.clear();
}

static void act_repeat(Bench& t, uint32_t M, uint32_t hc, uint32_t D) {
    const auto b = noise(size_t(M) * D, 2.0);
    const std::vector<float> zero1(1, 0.0f);
    const Buf ba = t.out(size_t(M) * hc * D * 4), bb = t.in(b), bc = t.in(zero1);
    const struct { uint32_t mode, n0, n1, n2; } pc{0u, M, hc, D};
    static_assert(sizeof(pc) == 16, "act_add push constants must be 16 bytes");
    const uint32_t gx = (M * hc * D + 63u) / 64u;
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_ACT_ADD, {&ba, &bb, &bc}, &pc, sizeof(pc), gx);
    });
    std::vector<double> want(size_t(M) * hc * D);
    for (uint32_t m = 0; m < M; ++m) for (uint32_t s = 0; s < hc; ++s) for (uint32_t d = 0; d < D; ++d) {
        want[(size_t(m) * hc + s) * D + d] = double(b[size_t(m) * D + d]);
    }
    const std::string name = "act_add repeat M=" + std::to_string(M) + " hc=" + std::to_string(hc) + " D=" + std::to_string(D);
    check(name, t.read(ba, want.size()), want, 0.0);
    t.clear();
}

static void act_silu(Bench& t, uint32_t n) {
    auto a = noise(n, 2.0);
    if (n >= 4) { a[0] = 100.0f; a[1] = -100.0f; a[2] = 0.0f; a[3] = -0.0f; }
    const std::vector<float> zero1(1, 0.0f);
    const Buf ba = t.in(a), bd = t.in(zero1);
    const struct { uint32_t mode, n0, n1, n2; } pc{1u, n, 0u, 0u};
    const uint32_t gx = (n + 63u) / 64u;
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_ACT_ADD, {&ba, &bd, &bd}, &pc, sizeof(pc), gx);
    });
    std::vector<double> want(n);
    for (uint32_t i = 0; i < n; ++i) want[i] = silu_f64(double(a[i]));
    check("act_add silu n=" + std::to_string(n), t.read(ba, want.size()), want, 2e-5);
    t.clear();
}

static void act_gated_add(Bench& t, uint32_t M, uint32_t D) {
    const auto a = noise(size_t(M) * D), b = noise(size_t(M) * D);
    auto c = noise(M);
    if (!c.empty()) c[0] = 100.0f;
    const Buf ba = t.in(a), bb = t.in(b), bc = t.in(c);
    const struct { uint32_t mode, n0, n1, n2; } pc{2u, M, D, 0u};
    const uint32_t gx = (M * D + 63u) / 64u;
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_ACT_ADD, {&ba, &bb, &bc}, &pc, sizeof(pc), gx);
    });
    std::vector<double> want(size_t(M) * D);
    for (uint32_t m = 0; m < M; ++m) {
        const double g = sigmoid_f64(double(c[m]));
        for (uint32_t d = 0; d < D; ++d) want[size_t(m) * D + d] = double(a[size_t(m) * D + d]) + g * double(b[size_t(m) * D + d]);
    }
    const std::string name = "act_add gated M=" + std::to_string(M) + " D=" + std::to_string(D);
    check(name, t.read(ba, want.size()), want, 3e-6);
    t.clear();
}

/* ---------------- Qwen4 QSA / indexer shaders ---------------- */

static std::vector<double> make_inv_freq(uint32_t rotary_dim, double theta) {
    std::vector<double> inv(rotary_dim / 2);
    for (uint32_t d = 0; d < rotary_dim / 2; ++d) {
        inv[d] = std::pow(theta, -2.0 * static_cast<double>(d) / static_cast<double>(rotary_dim));
    }
    return inv;
}

static std::vector<float> make_rope_table(const std::vector<double>& inv, double pos0, double pos_step,
                                          uint32_t rows, uint32_t rotary_dim) {
    std::vector<float> out(size_t(rows) * rotary_dim);
    for (uint32_t m = 0; m < rows; ++m) {
        const double pos = pos0 + static_cast<double>(m) * pos_step;
        for (size_t d = 0; d < inv.size(); ++d) {
            const double a = pos * inv[d];
            out[size_t(m) * rotary_dim + 2 * d] = static_cast<float>(std::cos(a));
            out[size_t(m) * rotary_dim + 2 * d + 1] = static_cast<float>(std::sin(a));
        }
    }
    return out;
}

/* RMSNorm from FP64 x with (1 + w), then split-half partial RoPE at pos. */
static void norm_rope_head(const std::vector<double>& x, const std::vector<double>& w,
                           const std::vector<double>& inv, double pos, uint32_t Hd, uint32_t rotary_dim,
                           std::vector<double>& out) {
    out.assign(Hd, 0.0);
    double ss = 0.0;
    for (uint32_t d = 0; d < Hd; ++d) ss += x[d] * x[d];
    const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(Hd) + 1e-6);
    std::vector<double> y(Hd);
    for (uint32_t d = 0; d < Hd; ++d) y[d] = x[d] * inv_rms * (1.0 + w[d]);
    const uint32_t half = rotary_dim / 2;
    for (uint32_t d = 0; d < half; ++d) {
        const double a = pos * inv[d];
        const double c = std::cos(a), s = std::sin(a);
        out[d] = y[d] * c - y[d + half] * s;
        out[d + half] = y[d + half] * c + y[d] * s;
    }
    for (uint32_t d = rotary_dim; d < Hd; ++d) out[d] = y[d];
}

static std::vector<float> slice_rows(const std::vector<float>& v, uint32_t r0, uint32_t rows, uint32_t width) {
    return std::vector<float>(v.begin() + size_t(r0) * width, v.begin() + size_t(r0 + rows) * width);
}

static std::vector<int32_t> read_ints(Bench& t, const Buf& b, size_t n) {
    const auto f = t.read(b, n);
    std::vector<int32_t> v(n);
    std::memcpy(v.data(), f.data(), n * 4);
    return v;
}

static void check_ints(const std::string& name, const std::vector<int32_t>& got, const std::vector<int32_t>& want) {
    if (got == want) {
        std::printf("ok   %-52s exact\n", name.c_str());
        return;
    }
    ++g_failed;
    size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
    const int gv = at < got.size() ? got[at] : -999;
    const int wv = at < want.size() ? want[at] : -999;
    std::printf("FAIL %-52s mismatch at %zu: got %d want %d\n", name.c_str(), at, gv, wv);
}

/* ---- qwen4_qsa_prep_q ---- */

static void qsa_prep_q(Bench& t, uint32_t M, uint32_t Hq, uint32_t Hd, uint32_t rotary_dim, uint32_t pos0) {
    const auto inv = make_inv_freq(rotary_dim, 10007.0);
    const auto rope = make_rope_table(inv, static_cast<double>(pos0), 1.0, M, rotary_dim);
    const auto qg = noise(size_t(M) * Hq * 2 * Hd, 2.0);
    const auto nw = noise(Hd, 0.5);
    Buf bqg = t.in(qg), bnw = t.in(nw), brope = t.in(rope);
    Buf bqrot = t.out(size_t(M) * Hq * Hd * 4), bgate = t.out(size_t(M) * Hq * Hd * 4);
    const struct { uint32_t M, Hq, Hd, rotary_dim; float eps; } pc{M, Hq, Hd, rotary_dim, 1e-6f};
    static_assert(sizeof(pc) == 20, "qsa_prep_q push constants must be 20 bytes");
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_QSA_PREP_Q, {&bqg, &bnw, &brope, &bqrot, &bgate}, &pc, sizeof(pc), Hq, M);
    });
    const auto nwd = to_d(nw);
    std::vector<double> want_rot(size_t(M) * Hq * Hd, 0.0), want_gate(size_t(M) * Hq * Hd, 0.0);
    std::vector<double> x(Hd), y;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < Hq; ++h) {
            const size_t gb = (size_t(m) * Hq + h) * 2u * Hd;
            const size_t ob = (size_t(m) * Hq + h) * Hd;
            for (uint32_t d = 0; d < Hd; ++d) {
                x[d] = double(qg[gb + d]);
                want_gate[ob + d] = double(qg[gb + Hd + d]);
            }
            norm_rope_head(x, nwd, inv, double(pos0 + m), Hd, rotary_dim, y);
            for (uint32_t d = 0; d < Hd; ++d) want_rot[ob + d] = y[d];
        }
    }
    const std::string name = "qsa_prep_q M=" + std::to_string(M) + " Hq=" + std::to_string(Hq) + " Hd=" + std::to_string(Hd) +
                             " rot=" + std::to_string(rotary_dim) + " pos=" + std::to_string(pos0);
    check(name + " q_rot", t.read(bqrot, want_rot.size()), want_rot, 2e-5);
    check(name + " gate", t.read(bgate, want_gate.size()), want_gate, 0.0);
    t.clear();
}

/* ---- qwen4_qsa_prep_kv ---- */

static void qsa_prep_kv(Bench& t, uint32_t M, uint32_t start_pos, uint32_t Hkv, uint32_t Hd, uint32_t rotary_dim, uint32_t max_seq) {
    const auto inv = make_inv_freq(rotary_dim, 10007.0);
    const auto rope = make_rope_table(inv, static_cast<double>(start_pos), 1.0, M, rotary_dim);
    const auto kp = noise(size_t(M) * Hkv * Hd, 2.0);
    const auto vp = noise(size_t(M) * Hkv * Hd, 2.0);
    const auto nw = noise(Hd, 0.5);
    const auto kc0 = noise(size_t(max_seq) * Hkv * Hd, 2.0);
    const auto vc0 = noise(size_t(max_seq) * Hkv * Hd, 2.0);
    Buf bkp = t.in(kp), bvp = t.in(vp), bnw = t.in(nw), brope = t.in(rope);
    Buf bkc = t.in(kc0), bvc = t.in(vc0);
    const struct { uint32_t M, start_pos, Hkv, Hd, rotary_dim; float eps; } pc{M, start_pos, Hkv, Hd, rotary_dim, 1e-6f};
    static_assert(sizeof(pc) == 24, "qsa_prep_kv push constants must be 24 bytes");
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_QSA_PREP_KV, {&bkp, &bvp, &bnw, &brope, &bkc, &bvc}, &pc, sizeof(pc), Hkv, M);
    });
    const auto nwd = to_d(nw);
    auto want_k = to_d(kc0), want_v = to_d(vc0);
    std::vector<double> x(Hd), y;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < Hkv; ++h) {
            const size_t src = (size_t(m) * Hkv + h) * Hd;
            const size_t dst = (size_t(start_pos + m) * Hkv + h) * Hd;
            for (uint32_t d = 0; d < Hd; ++d) { x[d] = double(kp[src + d]); want_v[dst + d] = double(vp[src + d]); }
            norm_rope_head(x, nwd, inv, double(start_pos + m), Hd, rotary_dim, y);
            for (uint32_t d = 0; d < Hd; ++d) want_k[dst + d] = y[d];
        }
    }
    const std::string name = "qsa_prep_kv M=" + std::to_string(M) + " start=" + std::to_string(start_pos) +
                             " Hkv=" + std::to_string(Hkv) + " Hd=" + std::to_string(Hd) + " rot=" + std::to_string(rotary_dim);
    check(name + " k_cache", t.read(bkc, want_k.size()), want_k, 2e-5);
    check(name + " v_cache", t.read(bvc, want_v.size()), want_v, 0.0);
    t.clear();
}

/* ---- qwen4_idx_prep_qk / qwen4_idx_pool ---- */

static void dispatch_prep_qk(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool,
                             const Buf& qk, const Buf& nw, const Buf& rope, const Buf& qrot, const Buf& kraw,
                             uint32_t M, uint32_t start_pos, uint32_t idx_hq, uint32_t idx_hd, uint32_t rotary_dim) {
    const struct { uint32_t M, start_pos, idx_hq, idx_hd, rotary_dim; float eps; } pc{
        M, start_pos, idx_hq, idx_hd, rotary_dim, 1e-6f};
    static_assert(sizeof(pc) == 24, "idx prep push constants must be 24 bytes");
    ctx.dispatch(cb, pool, PIPE_QWEN4_IDX_PREP_QK, {&qk, &nw, &rope, &qrot, &kraw}, &pc, sizeof(pc), idx_hq + 1u, M);
}

static void dispatch_idx_pool(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool,
                              const Buf& raw, const Buf& nw, const Buf& block_rope, const Buf& pool_out,
                              uint32_t b_begin, uint32_t b_count, uint32_t compress, uint32_t idx_hd, uint32_t rotary_dim) {
    const struct { uint32_t b_begin, b_count, compress_ratio, idx_hd, rotary_dim; float eps; } pc{
        b_begin, b_count, compress, idx_hd, rotary_dim, 1e-6f};
    static_assert(sizeof(pc) == 24, "idx pool push constants must be 24 bytes");
    ctx.dispatch(cb, pool, PIPE_QWEN4_IDX_POOL, {&raw, &nw, &block_rope, &pool_out}, &pc, sizeof(pc), b_count);
}

static void idx_prep(Bench& t, uint32_t M, uint32_t start_pos, uint32_t idx_hq, uint32_t idx_hd, uint32_t rotary_dim, uint32_t max_seq) {
    const auto inv = make_inv_freq(rotary_dim, 10007.0);
    const auto qk = noise(size_t(M) * (idx_hq + 1u) * idx_hd, 2.0);
    const auto nw = noise(idx_hd, 0.5);
    const auto raw0 = noise(size_t(max_seq) * idx_hd, 2.0);
    Buf bqk = t.in(qk), bnw = t.in(nw), brope = t.in(make_rope_table(inv, static_cast<double>(start_pos), 1.0, M, rotary_dim));
    Buf braw = t.in(raw0), bqrot = t.out(size_t(M) * idx_hq * idx_hd * 4);
    t.run([&](auto cb, auto pool) { dispatch_prep_qk(t.ctx, cb, pool, bqk, bnw, brope, bqrot, braw, M, start_pos, idx_hq, idx_hd, rotary_dim); });
    const auto qkd = to_d(qk), nwd = to_d(nw);
    std::vector<double> want_q(size_t(M) * idx_hq * idx_hd, 0.0), want_raw = to_d(raw0);
    std::vector<double> x(idx_hd), y;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < idx_hq; ++h) {
            const size_t qb = (size_t(m) * (idx_hq + 1u) + h) * idx_hd;
            for (uint32_t d = 0; d < idx_hd; ++d) x[d] = qkd[qb + d];
            norm_rope_head(x, nwd, inv, double(start_pos + m), idx_hd, rotary_dim, y);
            const size_t ob = (size_t(m) * idx_hq + h) * idx_hd;
            for (uint32_t d = 0; d < idx_hd; ++d) want_q[ob + d] = y[d];
        }
        const size_t kb = (size_t(m) * (idx_hq + 1u) + idx_hq) * idx_hd;
        const size_t dst = size_t(start_pos + m) * idx_hd;
        for (uint32_t d = 0; d < idx_hd; ++d) want_raw[dst + d] = qkd[kb + d];
    }
    const std::string name = "idx_prep_qk M=" + std::to_string(M) + " start=" + std::to_string(start_pos) +
                             " idx_hq=" + std::to_string(idx_hq) + " idx_hd=" + std::to_string(idx_hd) +
                             " rot=" + std::to_string(rotary_dim);
    check(name + " idx_q_rot", t.read(bqrot, want_q.size()), want_q, 2e-5);
    check(name + " idx_k_raw", t.read(braw, want_raw.size()), want_raw, 0.0);
    t.clear();
}

static void idx_pool(Bench& t, uint32_t b_begin, uint32_t b_count, uint32_t compress, uint32_t idx_hd,
                     uint32_t rotary_dim, uint32_t max_seq, uint32_t max_blocks) {
    const auto inv = make_inv_freq(rotary_dim, 10007.0);
    const auto raw = noise(size_t(max_seq) * idx_hd, 2.0);
    const auto nw = noise(idx_hd, 0.5);
    const auto pool0 = noise(size_t(max_blocks) * idx_hd, 2.0);
    const auto brope = make_rope_table(inv, double(b_begin) * compress, double(compress), b_count, rotary_dim);
    Buf braw = t.in(raw), bnw = t.in(nw), bbrope = t.in(brope), bpool = t.in(pool0);
    t.run([&](auto cb, auto pool) {
        dispatch_idx_pool(t.ctx, cb, pool, braw, bnw, bbrope, bpool, b_begin, b_count, compress, idx_hd, rotary_dim);
    });
    const auto rawd = to_d(raw), nwd = to_d(nw);
    auto want = to_d(pool0);
    std::vector<double> mean(idx_hd), y;
    for (uint32_t bi = 0; bi < b_count; ++bi) {
        const uint32_t b = b_begin + bi;
        std::fill(mean.begin(), mean.end(), 0.0);
        for (uint32_t j = 0; j < compress; ++j) {
            const size_t rb = size_t(b * compress + j) * idx_hd;
            for (uint32_t d = 0; d < idx_hd; ++d) mean[d] += rawd[rb + d];
        }
        for (double& v : mean) v /= static_cast<double>(compress);
        norm_rope_head(mean, nwd, inv, double(b * compress), idx_hd, rotary_dim, y);
        const size_t dst = size_t(b) * idx_hd;
        for (uint32_t d = 0; d < idx_hd; ++d) want[dst + d] = y[d];
    }
    const std::string name = "idx_pool b=" + std::to_string(b_begin) + "+" + std::to_string(b_count) +
                             " c=" + std::to_string(compress) + " idx_hd=" + std::to_string(idx_hd) +
                             " rot=" + std::to_string(rotary_dim);
    check(name, t.read(bpool, want.size()), want, 2e-5);
    t.clear();
}

static void idx_prep_pool_chunks(Bench& t) {
    const uint32_t M = 11, idx_hq = 3, idx_hd = 40, rotary_dim = 16, compress = 4, max_seq = 32, max_blocks = 8;
    const auto inv = make_inv_freq(rotary_dim, 10007.0);
    const auto qk = noise(size_t(M) * (idx_hq + 1u) * idx_hd, 2.0);
    const auto nw = noise(idx_hd, 0.5);
    const auto raw0 = noise(size_t(max_seq) * idx_hd, 2.0);
    const auto pool0 = noise(size_t(max_blocks) * idx_hd, 2.0);

    const auto qkd = to_d(qk), nwd = to_d(nw);
    std::vector<double> want_qrot(size_t(M) * idx_hq * idx_hd, 0.0), want_raw = to_d(raw0);
    std::vector<double> x(idx_hd), y;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < idx_hq; ++h) {
            const size_t qb = (size_t(m) * (idx_hq + 1u) + h) * idx_hd;
            for (uint32_t d = 0; d < idx_hd; ++d) x[d] = qkd[qb + d];
            norm_rope_head(x, nwd, inv, double(m), idx_hd, rotary_dim, y);
            const size_t ob = (size_t(m) * idx_hq + h) * idx_hd;
            for (uint32_t d = 0; d < idx_hd; ++d) want_qrot[ob + d] = y[d];
        }
        const size_t kb = (size_t(m) * (idx_hq + 1u) + idx_hq) * idx_hd;
        const size_t dst = size_t(m) * idx_hd;
        for (uint32_t d = 0; d < idx_hd; ++d) want_raw[dst + d] = qkd[kb + d];
    }
    std::vector<double> want_pool = to_d(pool0);
    std::vector<double> mean(idx_hd);
    for (uint32_t b = 0; b < 2u; ++b) {
        std::fill(mean.begin(), mean.end(), 0.0);
        for (uint32_t j = 0; j < compress; ++j) {
            const size_t rb = size_t(b * compress + j) * idx_hd;
            for (uint32_t d = 0; d < idx_hd; ++d) mean[d] += want_raw[rb + d];
        }
        for (double& v : mean) v /= static_cast<double>(compress);
        norm_rope_head(mean, nwd, inv, double(b * compress), idx_hd, rotary_dim, y);
        const size_t dst = size_t(b) * idx_hd;
        for (uint32_t d = 0; d < idx_hd; ++d) want_pool[dst + d] = y[d];
    }

    /* single pass over all 11 tokens */
    Buf sqk = t.in(qk), snw = t.in(nw), srope = t.in(make_rope_table(inv, 0.0, 1.0, M, rotary_dim));
    Buf sraw = t.in(raw0), spool = t.in(pool0);
    Buf sqrot = t.out(size_t(M) * idx_hq * idx_hd * 4);
    Buf sbr = t.in(make_rope_table(inv, 0.0, double(compress), 2, rotary_dim));
    t.run([&](auto cb, auto pool) {
        dispatch_prep_qk(t.ctx, cb, pool, sqk, snw, srope, sqrot, sraw, M, 0, idx_hq, idx_hd, rotary_dim);
        t.ctx.compute_barrier(cb);
        dispatch_idx_pool(t.ctx, cb, pool, sraw, snw, sbr, spool, 0, 2, compress, idx_hd, rotary_dim);
    });
    const auto single_qrot = t.read(sqrot, want_qrot.size());
    const auto single_raw = t.read(sraw, want_raw.size());
    const auto single_pool = t.read(spool, want_pool.size());
    check("idx prep/pool single q_rot", single_qrot, want_qrot, 2e-5);
    check("idx prep/pool single raw", single_raw, want_raw, 0.0);
    check("idx prep/pool single pool", single_pool, want_pool, 2e-5);

    /* chunked: 5 tokens then 6 tokens sharing raw and pool caches */
    Buf craw = t.in(raw0), cpool = t.in(pool0);
    Buf cqk1 = t.in(slice_rows(qk, 0, 5, (idx_hq + 1u) * idx_hd));
    Buf crope1 = t.in(make_rope_table(inv, 0.0, 1.0, 5, rotary_dim));
    Buf cbr1 = t.in(make_rope_table(inv, 0.0, double(compress), 1, rotary_dim));
    Buf cqrot1 = t.out(size_t(5) * idx_hq * idx_hd * 4);
    t.run([&](auto cb, auto pool) {
        dispatch_prep_qk(t.ctx, cb, pool, cqk1, snw, crope1, cqrot1, craw, 5, 0, idx_hq, idx_hd, rotary_dim);
        t.ctx.compute_barrier(cb);
        dispatch_idx_pool(t.ctx, cb, pool, craw, snw, cbr1, cpool, 0, 1, compress, idx_hd, rotary_dim);
    });
    const auto cq1 = t.read(cqrot1, size_t(5) * idx_hq * idx_hd);

    Buf cqk2 = t.in(slice_rows(qk, 5, 6, (idx_hq + 1u) * idx_hd));
    Buf crope2 = t.in(make_rope_table(inv, 5.0, 1.0, 6, rotary_dim));
    Buf cbr2 = t.in(make_rope_table(inv, 4.0, double(compress), 1, rotary_dim));
    Buf cqrot2 = t.out(size_t(6) * idx_hq * idx_hd * 4);
    t.run([&](auto cb, auto pool) {
        dispatch_prep_qk(t.ctx, cb, pool, cqk2, snw, crope2, cqrot2, craw, 6, 5, idx_hq, idx_hd, rotary_dim);
        t.ctx.compute_barrier(cb);
        dispatch_idx_pool(t.ctx, cb, pool, craw, snw, cbr2, cpool, 1, 1, compress, idx_hd, rotary_dim);
    });
    const auto cq2 = t.read(cqrot2, size_t(6) * idx_hq * idx_hd);
    std::vector<float> chunk_qrot = cq1;
    chunk_qrot.insert(chunk_qrot.end(), cq2.begin(), cq2.end());
    const auto chunk_raw = t.read(craw, want_raw.size());
    const auto chunk_pool = t.read(cpool, want_pool.size());
    const std::string cn = "idx prep/pool chunks 5+6";
    check(cn + " q_rot vs fp64", chunk_qrot, want_qrot, 2e-5);
    check(cn + " raw vs fp64", chunk_raw, want_raw, 0.0);
    check(cn + " pool vs fp64", chunk_pool, want_pool, 2e-5);
    check(cn + " q_rot vs single", single_qrot, to_d(chunk_qrot), 1e-7);
    check(cn + " raw vs single", single_raw, to_d(chunk_raw), 0.0);
    check(cn + " pool vs single", single_pool, to_d(chunk_pool), 1e-7);
    t.clear();
}

/* ---- qwen4_idx_score ---- */

static void idx_score(Bench& t, uint32_t M, uint32_t start_pos, uint32_t idx_hq, uint32_t idx_hd,
                      uint32_t compress, uint32_t max_blocks) {
    const auto q = noise(size_t(M) * idx_hq * idx_hd, 2.0);
    const auto kp = noise(size_t(max_blocks) * idx_hd, 2.0);
    Buf bq = t.in(q), bk = t.in(kp), bs = t.out(size_t(M) * max_blocks * 4);
    const std::vector<float> zeros(size_t(M) * max_blocks, 0.0f);
    t.ctx.upload(bs, 0, zeros.data(), zeros.size() * 4);
    const float inv_sqrt = static_cast<float>(1.0 / std::sqrt(static_cast<double>(idx_hd)));
    const struct { uint32_t M, start_pos, idx_hq, idx_hd, compress_ratio, max_blocks; float inv_sqrt_hd; } pc{
        M, start_pos, idx_hq, idx_hd, compress, max_blocks, inv_sqrt};
    static_assert(sizeof(pc) == 28, "idx score push constants must be 28 bytes");
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_IDX_SCORE, {&bq, &bk, &bs}, &pc, sizeof(pc), (max_blocks + 63u) / 64u, M);
    });
    const auto qd = to_d(q), kd = to_d(kp);
    std::vector<double> want(size_t(M) * max_blocks, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(idx_hd));
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t ncb = (start_pos + m + 1u) / compress;
        for (uint32_t b = 0; b < ncb; ++b) {
            double sum = 0.0;
            for (uint32_t h = 0; h < idx_hq; ++h) {
                const size_t qb = (size_t(m) * idx_hq + h) * idx_hd;
                const size_t kb = size_t(b) * idx_hd;
                double dot = 0.0;
                for (uint32_t d = 0; d < idx_hd; ++d) dot += qd[qb + d] * kd[kb + d];
                sum += std::max(0.0, dot);
            }
            want[size_t(m) * max_blocks + b] = sum * scale;
        }
    }
    const double tol = 2e-5 + 2e-6 * double(idx_hd) * double(idx_hq);
    const std::string name = "idx_score M=" + std::to_string(M) + " start=" + std::to_string(start_pos) +
                             " idx_hq=" + std::to_string(idx_hq) + " idx_hd=" + std::to_string(idx_hd) +
                             " c=" + std::to_string(compress) + " blocks=" + std::to_string(max_blocks);
    check(name, t.read(bs, want.size()), want, tol);
    t.clear();
}

/* ---- qwen4_idx_topk ---- */

static void idx_topk(Bench& t, const std::string& label, const std::vector<float>& scores, uint32_t M,
                     uint32_t start_pos, uint32_t compress, uint32_t block_top_k, uint32_t max_blocks) {
    Buf bs = t.in(scores);
    Buf bt = t.out(size_t(M) * block_top_k * 4);
    const struct { uint32_t M, start_pos, compress_ratio, block_top_k, max_blocks; } pc{
        M, start_pos, compress, block_top_k, max_blocks};
    static_assert(sizeof(pc) == 20, "idx topk push constants must be 20 bytes");
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_IDX_TOPK, {&bs, &bt}, &pc, sizeof(pc), M);
    });
    std::vector<float> mut = scores;
    std::vector<int32_t> want(size_t(M) * block_top_k, -1);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t ncb = (start_pos + m + 1u) / compress;
        if (ncb <= block_top_k) {
            for (uint32_t k = 0; k < block_top_k; ++k) want[size_t(m) * block_top_k + k] = k < ncb ? static_cast<int32_t>(k) : -1;
            continue;
        }
        for (uint32_t k = 0; k < block_top_k; ++k) {
            float best_v = -1.0f;
            int32_t best_b = -1;
            for (uint32_t b = 0; b < ncb; ++b) {
                const float v = mut[size_t(m) * max_blocks + b];
                if (v < 0.0f) continue;
                if (best_b < 0 || v > best_v || (v == best_v && static_cast<int32_t>(b) < best_b)) {
                    best_v = v;
                    best_b = static_cast<int32_t>(b);
                }
            }
            want[size_t(m) * block_top_k + k] = best_b;
            if (best_b >= 0) mut[size_t(m) * max_blocks + static_cast<uint32_t>(best_b)] = -1.0f;
        }
    }
    check_ints("idx_topk " + label, read_ints(t, bt, want.size()), want);
    check("idx_topk " + label + " scores marked", t.read(bs, mut.size()), to_d(mut), 0.0);
    t.clear();
}

static void idx_topk_cases(Bench& t) {
    {
        const uint32_t M = 7, max_blocks = 8;
        auto s = noise(size_t(M) * max_blocks, 1.0);
        for (float& v : s) v = std::fabs(v);
        idx_topk(t, "dense fill", s, M, 0, 4, 4, max_blocks);
    }
    {
        const uint32_t M = 5, max_blocks = 20;
        auto s = noise(size_t(M) * max_blocks, 1.0);
        for (float& v : s) v = std::fabs(v);
        idx_topk(t, "dense k=16", s, M, 0, 4, 16, max_blocks);
    }
    {
        auto s = noise(8, 1.0);
        for (float& v : s) v = std::fabs(v);
        idx_topk(t, "boundary ncb==k", s, 1, 15, 4, 4, 8);
    }
    {
        std::vector<float> s(size_t(3) * 8, 0.0f);
        idx_topk(t, "sparse zero ties", s, 3, 16, 4, 2, 8);
    }
    {
        std::vector<float> s(size_t(2) * 8, 0.0f);
        const float row0[8] = {1.0f, 3.0f, 3.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = 0; i < 8; ++i) s[i] = row0[i];
        for (uint32_t i = 0; i < 8; ++i) s[8 + i] = 5.0f;
        idx_topk(t, "sparse equal positive ties", s, 2, 23, 4, 5, 8);
    }
    {
        std::vector<float> s(size_t(1) * 8, 0.0f);
        idx_topk(t, "sparse k=3 zeros ncb=4", s, 1, 18, 4, 3, 8);
    }
    {
        const uint32_t M = 2, max_blocks = 200;
        auto s = noise(size_t(M) * max_blocks, 1.0);
        for (size_t i = 0; i < s.size(); ++i) {
            s[i] = std::fabs(s[i]);
            if (i % 13u == 0u) s[i] = 0.0f;
        }
        idx_topk(t, "sparse strided ncb>64 k=16", s, M, 149, 1, 16, max_blocks);
    }
}

/* ---- qwen4_qsa_sdpa ---- */

static std::vector<uint32_t> pick_blocks(uint32_t ncb, uint32_t k) {
    std::vector<uint32_t> a(ncb);
    for (uint32_t i = 0; i < ncb; ++i) a[i] = i;
    uint32_t s = 0x9E3779B9u ^ (ncb * 2654435761u) ^ (k * 40503u);
    for (uint32_t i = ncb; i > 1u; --i) {
        s = s * 1664525u + 1013904223u;
        const uint32_t j = (s >> 8u) % i;
        std::swap(a[i - 1u], a[j]);
    }
    a.resize(k);
    return a;
}

static void sdpa_ref(const std::vector<float>& q, const std::vector<float>& kc, const std::vector<float>& vc,
                     const std::vector<float>& gate, const std::vector<int32_t>& tb,
                     uint32_t M, uint32_t start_pos, uint32_t Hq, uint32_t Hkv, uint32_t Hd,
                     uint32_t compress, uint32_t block_top_k, uint32_t sparse, uint32_t max_seq, float scale,
                     std::vector<double>& out) {
    out.assign(size_t(M) * Hq * Hd, 0.0);
    const uint32_t stride = Hkv * Hd;
    std::vector<uint32_t> toks;
    std::vector<double> weights, acc(Hd);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t q_pos = start_pos + m;
        const uint32_t end = q_pos + 1u;
        const uint32_t ncb = end / compress;
        const bool use_sparse = sparse != 0u && ncb > block_top_k;
        toks.clear();
        if (!use_sparse) {
            for (uint32_t t = 0; t < end; ++t) toks.push_back(t);
        } else {
            for (uint32_t bi = 0; bi < block_top_k; ++bi) {
                const int32_t blk = tb[size_t(m) * block_top_k + bi];
                if (blk < 0) continue;
                for (uint32_t off = 0; off < compress; ++off) {
                    const uint32_t t = static_cast<uint32_t>(blk) * compress + off;
                    if (t <= q_pos && t < max_seq) toks.push_back(t);
                }
            }
            for (uint32_t t = ncb * compress; t < end; ++t) {
                if (t < max_seq) toks.push_back(t);
            }
        }
        weights.resize(toks.size());
        for (uint32_t hq = 0; hq < Hq; ++hq) {
            const uint32_t hkv = hq / (Hq / Hkv);
            const size_t qb = (size_t(m) * Hq + hq) * Hd;
            double mx = -1e300;
            for (size_t i = 0; i < toks.size(); ++i) {
                const uint32_t t = toks[i];
                const size_t kb = size_t(t) * stride + size_t(hkv) * Hd;
                double dot = 0.0;
                for (uint32_t d = 0; d < Hd; ++d) dot += double(q[qb + d]) * double(kc[kb + d]);
                const double v = dot * double(scale);
                weights[i] = v;
                if (v > mx) mx = v;
            }
            double sum = 0.0;
            for (double& w : weights) { w = std::exp(w - mx); sum += w; }
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t i = 0; i < toks.size(); ++i) {
                const uint32_t t = toks[i];
                const size_t vb = size_t(t) * stride + size_t(hkv) * Hd;
                for (uint32_t d = 0; d < Hd; ++d) acc[d] += weights[i] * double(vc[vb + d]);
            }
            for (uint32_t d = 0; d < Hd; ++d) {
                out[qb + d] = (acc[d] / sum) * sigmoid_f64(double(gate[qb + d]));
            }
        }
    }
}

static void qsa_sdpa(Bench& t, const std::string& label, uint32_t M, uint32_t start_pos, uint32_t Hq, uint32_t Hkv,
                     uint32_t Hd, uint32_t compress, uint32_t block_top_k, uint32_t sparse, uint32_t max_seq,
                     bool extreme, int32_t neg_one_at = -1) {
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(Hd)));
    const auto q = noise(size_t(M) * Hq * Hd, 2.0);
    const auto kc = noise(size_t(max_seq) * Hkv * Hd, 2.0);
    const auto vc = noise(size_t(max_seq) * Hkv * Hd, 2.0);
    auto gate = noise(size_t(M) * Hq * Hd, 2.0);
    if (extreme) {
        static const float hot[6] = {30.0f, -30.0f, 25.5f, -25.5f, 100.0f, -100.0f};
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < Hq; ++h) {
                const size_t b = (size_t(m) * Hq + h) * Hd;
                for (uint32_t d = 0; d < 6u && d < Hd; ++d) gate[b + d] = hot[d];
            }
        }
    }
    std::vector<int32_t> tb(size_t(M) * block_top_k, -1);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t ncb = (start_pos + m + 1u) / compress;
        if (sparse != 0u && ncb > block_top_k) {
            const auto picks = pick_blocks(ncb, block_top_k);
            for (uint32_t bi = 0; bi < block_top_k; ++bi) tb[size_t(m) * block_top_k + bi] = static_cast<int32_t>(picks[bi]);
            if (neg_one_at >= 0 && static_cast<uint32_t>(neg_one_at) < block_top_k) {
                tb[size_t(m) * block_top_k + static_cast<uint32_t>(neg_one_at)] = -1;
            }
        }
    }
    Buf bq = t.in(q), bkc = t.in(kc), bvc = t.in(vc), bgate = t.in(gate), btb = t.in(tb);
    Buf bout = t.out(size_t(M) * Hq * Hd * 4);
    const struct { uint32_t M, start_pos, Hq, Hkv, Hd, compress_ratio, block_top_k, sparse; float scale; } pc{
        M, start_pos, Hq, Hkv, Hd, compress, block_top_k, sparse, scale};
    static_assert(sizeof(pc) == 36, "qsa_sdpa push constants must be 36 bytes");
    t.run([&](auto cb, auto pool) {
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_QSA_SDPA, {&bq, &bkc, &bvc, &bgate, &btb, &bout}, &pc, sizeof(pc), Hq, M);
    });
    std::vector<double> want;
    sdpa_ref(q, kc, vc, gate, tb, M, start_pos, Hq, Hkv, Hd, compress, block_top_k, sparse, max_seq, scale, want);
    const double tol = 1e-4 + 5e-7 * double(Hd);
    check("qsa_sdpa " + label, t.read(bout, want.size()), want, tol);
    t.clear();
}

static void qsa_sdpa_cases(Bench& t) {
    qsa_sdpa(t, "dense sparse=0", 7, 0, 6, 2, 32, 4, 2, 0, 32, false);
    qsa_sdpa(t, "dense extreme gate Hd40", 3, 40, 2, 1, 40, 4, 16, 0, 64, true);
    qsa_sdpa(t, "sparse=1 but ncb<=k", 5, 2, 4, 2, 16, 4, 4, 1, 32, false);
    qsa_sdpa(t, "sparse tails 0..3", 8, 17, 6, 2, 32, 4, 3, 1, 64, true);
    qsa_sdpa(t, "sparse Hd256 GQA", 5, 18, 4, 1, 256, 4, 2, 1, 64, true);
    qsa_sdpa(t, "dense Hd512", 2, 3, 1, 1, 512, 4, 2, 0, 16, false);
    qsa_sdpa(t, "sparse with -1 block", 2, 20, 2, 1, 32, 4, 3, 1, 64, false, 1);
    qsa_sdpa(t, "tiled dense 1031 tokens", 1, 1030, 1, 1, 16, 4, 4, 0, 1100, false);
    qsa_sdpa(t, "tiled sparse 1201 tokens", 1, 1204, 2, 1, 16, 4, 300, 1, 1300, true);
}

/* ---- composed QSA block: prep_q + prep_kv + idx_prep_qk + idx_pool + idx_score + idx_topk + sdpa ---- */

struct QsaCase {
    uint32_t M, Hq, Hkv, Hd, rotary_dim, idx_hq, idx_hd, compress, block_top_k, max_seq, max_blocks;
    std::vector<double> inv;
    std::vector<float> q_gate, k_proj, v_proj, idx_qk, q_norm_w, k_norm_w, idx_q_norm_w, idx_k_norm_w;
};

static std::vector<float> run_qsa_chunk(Bench& t, const QsaCase& c, uint32_t start, uint32_t len,
                                        const Buf& kcache, const Buf& vcache, const Buf& kraw, const Buf& kpool) {
    const uint32_t w_qg = c.Hq * 2u * c.Hd, w_kv = c.Hkv * c.Hd, w_iqk = (c.idx_hq + 1u) * c.idx_hd;
    const auto rope = make_rope_table(c.inv, static_cast<double>(start), 1.0, len, c.rotary_dim);
    const uint32_t b_begin = start / c.compress;
    const uint32_t b_end = (start + len) / c.compress;
    const uint32_t b_count = b_end - b_begin;
    Buf bqg = t.in(slice_rows(c.q_gate, start, len, w_qg));
    Buf bkp = t.in(slice_rows(c.k_proj, start, len, w_kv));
    Buf bvp = t.in(slice_rows(c.v_proj, start, len, w_kv));
    Buf biqk = t.in(slice_rows(c.idx_qk, start, len, w_iqk));
    Buf brope = t.in(rope);
    Buf bqn = t.in(c.q_norm_w), bkn = t.in(c.k_norm_w);
    Buf biqn = t.in(c.idx_q_norm_w), bikn = t.in(c.idx_k_norm_w);
    const std::vector<float> zero1(1, 0.0f);
    Buf bbrope = t.in(zero1);
    if (b_count > 0) {
        bbrope = t.in(make_rope_table(c.inv, static_cast<double>(b_begin) * c.compress,
                                      static_cast<double>(c.compress), b_count, c.rotary_dim));
    }
    Buf bdummy = t.in(zero1);
    Buf bqrot = t.out(size_t(len) * c.Hq * c.Hd * 4);
    Buf bgate = t.out(size_t(len) * c.Hq * c.Hd * 4);
    Buf biqrot = t.out(size_t(len) * c.idx_hq * c.idx_hd * 4);
    Buf bscores = t.out(size_t(len) * c.max_blocks * 4);
    Buf btop = t.out(size_t(len) * c.block_top_k * 4);
    Buf bout = t.out(size_t(len) * c.Hq * c.Hd * 4);
    const bool sparse_step = (start + len) / c.compress > c.block_top_k;
    t.run([&](VkCommandBuffer cb, VkDescriptorPool pool) {
        const struct { uint32_t M, Hq, Hd, rotary_dim; float eps; } p_q{len, c.Hq, c.Hd, c.rotary_dim, 1e-6f};
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_QSA_PREP_Q, {&bqg, &bqn, &brope, &bqrot, &bgate}, &p_q, sizeof(p_q), c.Hq, len);
        const struct { uint32_t M, start_pos, Hkv, Hd, rotary_dim; float eps; } p_kv{len, start, c.Hkv, c.Hd, c.rotary_dim, 1e-6f};
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_QSA_PREP_KV, {&bkp, &bvp, &bkn, &brope, &kcache, &vcache}, &p_kv, sizeof(p_kv), c.Hkv, len);
        const struct { uint32_t M, start_pos, idx_hq, idx_hd, rotary_dim; float eps; } p_iq{len, start, c.idx_hq, c.idx_hd, c.rotary_dim, 1e-6f};
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_IDX_PREP_QK, {&biqk, &biqn, &brope, &biqrot, &kraw}, &p_iq, sizeof(p_iq), c.idx_hq + 1u, len);
        t.ctx.compute_barrier(cb);
        if (b_count > 0) {
            const struct { uint32_t b_begin, b_count, compress_ratio, idx_hd, rotary_dim; float eps; } p_pool{
                b_begin, b_count, c.compress, c.idx_hd, c.rotary_dim, 1e-6f};
            t.ctx.dispatch(cb, pool, PIPE_QWEN4_IDX_POOL, {&kraw, &bikn, &bbrope, &kpool}, &p_pool, sizeof(p_pool), b_count);
            t.ctx.compute_barrier(cb);
        }
        if (c.max_blocks > 0) {
            const struct { uint32_t M, start_pos, idx_hq, idx_hd, compress_ratio, max_blocks; float inv_sqrt_hd; } p_sc{
                len, start, c.idx_hq, c.idx_hd, c.compress, c.max_blocks,
                static_cast<float>(1.0 / std::sqrt(static_cast<double>(c.idx_hd)))};
            t.ctx.dispatch(cb, pool, PIPE_QWEN4_IDX_SCORE, {&biqrot, &kpool, &bscores}, &p_sc, sizeof(p_sc),
                           (c.max_blocks + 63u) / 64u, len);
            t.ctx.compute_barrier(cb);
            const struct { uint32_t M, start_pos, compress_ratio, block_top_k, max_blocks; } p_tk{
                len, start, c.compress, c.block_top_k, c.max_blocks};
            t.ctx.dispatch(cb, pool, PIPE_QWEN4_IDX_TOPK, {&bscores, &btop}, &p_tk, sizeof(p_tk), len);
            t.ctx.compute_barrier(cb);
        }
        const struct { uint32_t M, start_pos, Hq, Hkv, Hd, compress_ratio, block_top_k, sparse; float scale; } p_sd{
            len, start, c.Hq, c.Hkv, c.Hd, c.compress, c.block_top_k, sparse_step ? 1u : 0u,
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(c.Hd)))};
        const Buf& tb = sparse_step ? btop : bdummy;
        t.ctx.dispatch(cb, pool, PIPE_QWEN4_QSA_SDPA, {&bqrot, &kcache, &vcache, &bgate, &tb, &bout}, &p_sd, sizeof(p_sd), c.Hq, len);
    });
    return t.read(bout, size_t(len) * c.Hq * c.Hd);
}

static void qsa_block_ref(const QsaCase& c, std::vector<double>& out) {
    const uint32_t M = c.M, Hq = c.Hq, Hkv = c.Hkv, Hd = c.Hd, rd = c.rotary_dim;
    const uint32_t ihq = c.idx_hq, ihd = c.idx_hd, cr = c.compress, btk = c.block_top_k;
    const auto qg = to_d(c.q_gate), qn = to_d(c.q_norm_w), kn = to_d(c.k_norm_w);
    const auto iqn = to_d(c.idx_q_norm_w), ikn = to_d(c.idx_k_norm_w);
    const auto kp = to_d(c.k_proj), vp = to_d(c.v_proj), iqk = to_d(c.idx_qk);
    std::vector<double> qrot(size_t(M) * Hq * Hd), gate(size_t(M) * Hq * Hd);
    std::vector<double> krot(size_t(M) * Hkv * Hd), vv(size_t(M) * Hkv * Hd);
    std::vector<double> iqrot(size_t(M) * ihq * ihd), rawk(size_t(M) * ihd);
    std::vector<double> x(std::max(Hd, ihd)), y;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < Hq; ++h) {
            const size_t gb = (size_t(m) * Hq + h) * 2u * Hd;
            const size_t ob = (size_t(m) * Hq + h) * Hd;
            for (uint32_t d = 0; d < Hd; ++d) { x[d] = qg[gb + d]; gate[ob + d] = qg[gb + Hd + d]; }
            norm_rope_head(x, qn, c.inv, double(m), Hd, rd, y);
            for (uint32_t d = 0; d < Hd; ++d) qrot[ob + d] = y[d];
        }
        for (uint32_t h = 0; h < Hkv; ++h) {
            const size_t b = (size_t(m) * Hkv + h) * Hd;
            for (uint32_t d = 0; d < Hd; ++d) { x[d] = kp[b + d]; vv[b + d] = vp[b + d]; }
            norm_rope_head(x, kn, c.inv, double(m), Hd, rd, y);
            for (uint32_t d = 0; d < Hd; ++d) krot[b + d] = y[d];
        }
        for (uint32_t h = 0; h < ihq; ++h) {
            const size_t qb = (size_t(m) * (ihq + 1u) + h) * ihd;
            for (uint32_t d = 0; d < ihd; ++d) x[d] = iqk[qb + d];
            norm_rope_head(x, iqn, c.inv, double(m), ihd, rd, y);
            const size_t ob = (size_t(m) * ihq + h) * ihd;
            for (uint32_t d = 0; d < ihd; ++d) iqrot[ob + d] = y[d];
        }
        const size_t kb = (size_t(m) * (ihq + 1u) + ihq) * ihd;
        for (uint32_t d = 0; d < ihd; ++d) rawk[size_t(m) * ihd + d] = iqk[kb + d];
    }
    const uint32_t nblocks = M / cr;
    std::vector<double> kpool(size_t(nblocks) * ihd, 0.0);
    for (uint32_t b = 0; b < nblocks; ++b) {
        std::vector<double> mean(ihd, 0.0);
        for (uint32_t j = 0; j < cr; ++j) {
            for (uint32_t d = 0; d < ihd; ++d) mean[d] += rawk[size_t(b * cr + j) * ihd + d];
        }
        for (double& v : mean) v /= static_cast<double>(cr);
        norm_rope_head(mean, ikn, c.inv, double(b) * cr, ihd, rd, y);
        for (uint32_t d = 0; d < ihd; ++d) kpool[size_t(b) * ihd + d] = y[d];
    }
    out.assign(size_t(M) * Hq * Hd, 0.0);
    const double attn_scale = 1.0 / std::sqrt(static_cast<double>(Hd));
    const double idx_scale = 1.0 / std::sqrt(static_cast<double>(ihd));
    std::vector<double> sc, acc(Hd), weights;
    std::vector<uint32_t> toks;
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t ncb = (m + 1u) / cr;
        sc.assign(ncb, 0.0);
        for (uint32_t b = 0; b < ncb; ++b) {
            double sum = 0.0;
            for (uint32_t h = 0; h < ihq; ++h) {
                const size_t qb = (size_t(m) * ihq + h) * ihd;
                double dot = 0.0;
                for (uint32_t d = 0; d < ihd; ++d) dot += iqrot[qb + d] * kpool[size_t(b) * ihd + d];
                sum += std::max(0.0, dot);
            }
            sc[b] = sum * idx_scale;
        }
        toks.clear();
        if (ncb <= btk) {
            for (uint32_t t = 0; t <= m; ++t) toks.push_back(t);
        } else {
            std::vector<double> mut = sc;
            std::vector<uint32_t> chosen;
            for (uint32_t k = 0; k < btk; ++k) {
                double bv = -1.0;
                int32_t bb = -1;
                for (uint32_t b = 0; b < ncb; ++b) {
                    const double v = mut[b];
                    if (v < 0.0) continue;
                    if (bb < 0 || v > bv || (v == bv && static_cast<int32_t>(b) < bb)) {
                        bv = v;
                        bb = static_cast<int32_t>(b);
                    }
                }
                if (bb >= 0) {
                    chosen.push_back(static_cast<uint32_t>(bb));
                    mut[static_cast<size_t>(bb)] = -1.0;
                }
            }
            for (const uint32_t blk : chosen) {
                for (uint32_t off = 0; off < cr; ++off) {
                    const uint32_t t = blk * cr + off;
                    if (t <= m) toks.push_back(t);
                }
            }
            for (uint32_t t = ncb * cr; t <= m; ++t) toks.push_back(t);
        }
        weights.resize(toks.size());
        for (uint32_t hq = 0; hq < Hq; ++hq) {
            const uint32_t hkv = hq / (Hq / Hkv);
            const size_t qb = (size_t(m) * Hq + hq) * Hd;
            double mx = -1e300;
            for (size_t i = 0; i < toks.size(); ++i) {
                const uint32_t t = toks[i];
                const size_t kb = (size_t(t) * Hkv + hkv) * Hd;
                double dot = 0.0;
                for (uint32_t d = 0; d < Hd; ++d) dot += qrot[qb + d] * krot[kb + d];
                const double v = dot * attn_scale;
                weights[i] = v;
                if (v > mx) mx = v;
            }
            double sum = 0.0;
            for (double& w : weights) { w = std::exp(w - mx); sum += w; }
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t i = 0; i < toks.size(); ++i) {
                const uint32_t t = toks[i];
                const size_t vb = (size_t(t) * Hkv + hkv) * Hd;
                for (uint32_t d = 0; d < Hd; ++d) acc[d] += weights[i] * vv[vb + d];
            }
            for (uint32_t d = 0; d < Hd; ++d) out[qb + d] = (acc[d] / sum) * sigmoid_f64(gate[qb + d]);
        }
    }
}

static void composed_qsa(Bench& t) {
    QsaCase c;
    c.M = 26; c.Hq = 6; c.Hkv = 2; c.Hd = 32; c.rotary_dim = 16;
    c.idx_hq = 8; c.idx_hd = 32; c.compress = 4; c.block_top_k = 4;
    c.max_seq = 32; c.max_blocks = 8;
    c.inv = make_inv_freq(c.rotary_dim, 10007.0);
    c.q_gate = noise(size_t(c.M) * c.Hq * 2 * c.Hd, 2.0);
    c.k_proj = noise(size_t(c.M) * c.Hkv * c.Hd, 2.0);
    c.v_proj = noise(size_t(c.M) * c.Hkv * c.Hd, 2.0);
    c.idx_qk = noise(size_t(c.M) * (c.idx_hq + 1u) * c.idx_hd, 2.0);
    c.q_norm_w = noise(c.Hd, 0.5);
    c.k_norm_w = noise(c.Hd, 0.5);
    c.idx_q_norm_w = noise(c.idx_hd, 0.5);
    c.idx_k_norm_w = noise(c.idx_hd, 0.5);

    const size_t kv_bytes = size_t(c.max_seq) * c.Hkv * c.Hd * 4;
    const size_t raw_bytes = size_t(c.max_seq) * c.idx_hd * 4;
    const size_t pool_bytes = size_t(c.max_blocks) * c.idx_hd * 4;

    Buf skc = t.out(kv_bytes), svc = t.out(kv_bytes), sraw = t.out(raw_bytes), spool = t.out(pool_bytes);
    const auto single = run_qsa_chunk(t, c, 0, c.M, skc, svc, sraw, spool);

    Buf kc = t.out(kv_bytes), vc = t.out(kv_bytes), raw = t.out(raw_bytes), pool = t.out(pool_bytes);
    auto split = run_qsa_chunk(t, c, 0, 19, kc, vc, raw, pool);
    const auto second = run_qsa_chunk(t, c, 19, 7, kc, vc, raw, pool);
    split.insert(split.end(), second.begin(), second.end());

    std::vector<double> want;
    qsa_block_ref(c, want);
    const double tol = 1e-4 + 5e-7 * double(c.Hd);
    check("composed QSA 19+7 split vs fp64", split, want, tol);
    check("composed QSA single vs fp64", single, want, tol);
    check("composed QSA split vs single", single, to_d(split), 1e-6);
    t.clear();
}

/* ---------------- Qwen4 PLE shaders ---------------- */

static void dispatch_ple_gate(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool,
                              const Buf& bk, const Buf& bq, const Buf& bv, const Buf& bg,
                              uint32_t M, uint32_t hc, uint32_t D) {
    const struct { uint32_t M, hc_count, D; } pc{M, hc, D};
    static_assert(sizeof(pc) == 12, "ple_gate push constants must be 12 bytes");
    ctx.dispatch(cb, pool, PIPE_QWEN4_PLE_GATE, {&bk, &bq, &bv, &bg}, &pc, sizeof(pc), hc, M);
}

static void dispatch_ple_conv_add(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool,
                                  const Buf& bh, const Buf& bg, const Buf& bu, const Buf& bw, const Buf& bst,
                                  uint32_t M, uint32_t C, uint32_t K, uint32_t dilation) {
    const struct { uint32_t M, C, K, dilation; } pc{M, C, K, dilation};
    static_assert(sizeof(pc) == 16, "ple_conv_add push constants must be 16 bytes");
    ctx.dispatch(cb, pool, PIPE_QWEN4_PLE_CONV_ADD, {&bh, &bg, &bu, &bw, &bst}, &pc, sizeof(pc),
                 (C + 63u) / 64u, M);
}

static void dispatch_ple_conv_update(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool,
                                     const Buf& bu, const Buf& bst, uint32_t M, uint32_t C, uint32_t hist_len) {
    const struct { uint32_t M, C, hist_len; } pc{M, C, hist_len};
    static_assert(sizeof(pc) == 12, "ple_conv_update push constants must be 12 bytes");
    ctx.dispatch(cb, pool, PIPE_QWEN4_PLE_CONV_UPDATE, {&bu, &bst}, &pc, sizeof(pc), (C + 63u) / 64u);
}

static void dispatch_hc_norm_op(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool,
                                const Buf& bx, const Buf& bw, const Buf& by, uint32_t M, uint32_t hc, uint32_t D) {
    const struct { uint32_t M, hc_count, D; float eps; } pc{M, hc, D, 1e-6f};
    static_assert(sizeof(pc) == 16, "hc_norm push constants must be 16 bytes");
    ctx.dispatch(cb, pool, PIPE_QWEN4_HC_NORM, {&bx, &bw, &by}, &pc, sizeof(pc), hc, M);
}

static std::vector<double> ple_gate_ref(const std::vector<double>& k_normed, const std::vector<double>& q_normed,
                                        const std::vector<double>& v, uint32_t M, uint32_t hc, uint32_t D) {
    std::vector<double> out(size_t(M) * hc * D, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s = 0; s < hc; ++s) {
            const size_t base = (size_t(m) * hc + s) * D;
            double dot = 0.0;
            for (uint32_t d = 0; d < D; ++d) dot += k_normed[base + d] * q_normed[base + d];
            const double gate = dot / std::sqrt(double(D));
            double sg = 0.0;
            if (gate != 0.0) sg = std::sqrt(std::max(std::fabs(gate), 1e-6)) * (gate > 0.0 ? 1.0 : -1.0);
            const double sig = sigmoid_f64(sg);
            for (uint32_t d = 0; d < D; ++d) out[base + d] = sig * v[size_t(m) * D + d];
        }
    }
    return out;
}

static void ple_gate(Bench& t, uint32_t M, uint32_t hc, uint32_t D) {
    const size_t n = size_t(M) * hc * D;
    auto k = noise(n, 1.5), q = noise(n, 1.5);
    const auto v = noise(size_t(M) * D, 2.0);
    /* Exact zero dot in the first stream, saturated +/-100 gates in the next two. */
    const uint32_t special = M * hc;
    for (uint32_t idx = 0; idx < special && idx < 3u; ++idx) {
        const uint32_t m = idx / hc, s = idx % hc;
        const size_t base = (size_t(m) * hc + s) * D;
        if (idx == 0) {
            for (uint32_t d = 0; d < D; ++d) q[base + d] = 0.0f;
        } else {
            const float qv = static_cast<float>(100.0 / std::sqrt(double(D)));
            for (uint32_t d = 0; d < D; ++d) {
                k[base + d] = 1.0f;
                q[base + d] = (idx == 2) ? -qv : qv;
            }
        }
    }
    const Buf bk = t.in(k), bq = t.in(q), bv = t.in(v), bg = t.out(n * 4);
    t.run([&](auto cb, auto pool) { dispatch_ple_gate(t.ctx, cb, pool, bk, bq, bv, bg, M, hc, D); });
    const auto want = ple_gate_ref(to_d(k), to_d(q), to_d(v), M, hc, D);
    const std::string name = "ple_gate M=" + std::to_string(M) + " hc=" + std::to_string(hc) +
                             " D=" + std::to_string(D);
    check(name, t.read(bg, want.size()), want, 2e-4);
    t.clear();
}

static std::vector<double> hc_norm_ref_d(const std::vector<double>& x, const std::vector<double>& w,
                                         uint32_t M, uint32_t hc, uint32_t D, float eps) {
    std::vector<double> y(size_t(M) * hc * D, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s = 0; s < hc; ++s) {
            const size_t base = (size_t(m) * hc + s) * D;
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) ss += x[base + d] * x[base + d];
            const double inv = 1.0 / std::sqrt(ss / double(D) + double(eps));
            for (uint32_t d = 0; d < D; ++d) {
                y[base + d] = x[base + d] * inv * (1.0 + w[size_t(s) * D + d]);
            }
        }
    }
    return y;
}

static std::vector<double> ple_conv_add_ref(const std::vector<double>& h_in, const std::vector<double>& g,
                                            const std::vector<double>& u, const std::vector<double>& w,
                                            const std::vector<double>& state, uint32_t M, uint32_t C,
                                            uint32_t K, uint32_t dilation) {
    std::vector<double> out = h_in;
    const uint32_t hist_len = (K - 1u) * dilation;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t ch = 0; ch < C; ++ch) {
            double cacc = u[size_t(m) * C + ch] * w[size_t(ch) * K + (K - 1u)];
            for (uint32_t k = 0; k + 1u < K; ++k) {
                const uint32_t age = (K - 1u - k) * dilation;
                const double v = (m >= age) ? u[size_t(m - age) * C + ch]
                                            : state[size_t(hist_len - age + m) * C + ch];
                cacc += v * w[size_t(ch) * K + k];
            }
            out[size_t(m) * C + ch] += g[size_t(m) * C + ch] + silu_f64(cacc);
        }
    }
    return out;
}

static std::vector<double> ple_conv_update_ref(const std::vector<double>& u, const std::vector<double>& state,
                                               uint32_t M, uint32_t C, uint32_t hist_len) {
    std::vector<double> out = state;
    if (hist_len == 0 || M == 0) return out;
    if (M >= hist_len) {
        const uint32_t src0 = M - hist_len;
        for (uint32_t hi = 0; hi < hist_len; ++hi) {
            for (uint32_t ch = 0; ch < C; ++ch) out[size_t(hi) * C + ch] = u[size_t(src0 + hi) * C + ch];
        }
    } else {
        const uint32_t keep = hist_len - M;
        for (uint32_t hi = 0; hi < keep; ++hi) {
            for (uint32_t ch = 0; ch < C; ++ch) out[size_t(hi) * C + ch] = state[size_t(hi + M) * C + ch];
        }
        for (uint32_t j = 0; j < M; ++j) {
            for (uint32_t ch = 0; ch < C; ++ch) out[size_t(keep + j) * C + ch] = u[size_t(j) * C + ch];
        }
    }
    return out;
}

static void ple_conv(Bench& t, uint32_t M, uint32_t C, uint32_t K, uint32_t dilation, bool zero_state) {
    const uint32_t hist_len = (K - 1u) * dilation;
    const auto h0 = noise(size_t(M) * C, 1.0);
    const auto g = noise(size_t(M) * C, 1.0);
    const auto u = noise(size_t(M) * C, 2.0);
    const auto w = noise(size_t(C) * K, 1.0);
    std::vector<float> st0(size_t(hist_len) * C, 0.0f);
    if (!zero_state && hist_len > 0) st0 = noise(size_t(hist_len) * C, 1.5);
    const std::vector<float> dummy_v(1, 0.0f);
    const Buf bh = t.in(h0), bg = t.in(g), bu = t.in(u), bw = t.in(w);
    const Buf bst = hist_len > 0 ? t.in(st0) : t.in(dummy_v);
    t.run([&](auto cb, auto pool) {
        dispatch_ple_conv_add(t.ctx, cb, pool, bh, bg, bu, bw, bst, M, C, K, dilation);
        if (hist_len > 0) {
            t.ctx.compute_barrier(cb);
            dispatch_ple_conv_update(t.ctx, cb, pool, bu, bst, M, C, hist_len);
        }
    });
    const std::string name = "ple_conv M=" + std::to_string(M) + " C=" + std::to_string(C) +
                             " K=" + std::to_string(K) + " d=" + std::to_string(dilation) +
                             (zero_state ? " zero" : " carry");
    const auto want_h = ple_conv_add_ref(to_d(h0), to_d(g), to_d(u), to_d(w), to_d(st0), M, C, K, dilation);
    check(name + " h", t.read(bh, want_h.size()), want_h, 5e-5);
    if (hist_len > 0) {
        const auto want_st = ple_conv_update_ref(to_d(u), to_d(st0), M, C, hist_len);
        check(name + " state", t.read(bst, want_st.size()), want_st, 0.0);
    }
    t.clear();
}

static std::string chunk_label(const std::vector<uint32_t>& chunks) {
    std::string s;
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (i) s += '+';
        s += std::to_string(chunks[i]);
    }
    return s;
}

static void ple_conv_continuity(Bench& t, const std::vector<uint32_t>& chunks, uint32_t C, uint32_t K,
                                uint32_t dilation) {
    uint32_t M = 0;
    for (const uint32_t n : chunks) M += n;
    const uint32_t hist_len = (K - 1u) * dilation;
    const auto h0 = noise(size_t(M) * C, 1.0);
    const auto g = noise(size_t(M) * C, 1.0);
    const auto u = noise(size_t(M) * C, 2.0);
    const auto w = noise(size_t(C) * K, 1.0);
    const auto st0 = noise(size_t(hist_len) * C, 1.5);

    const Buf sh = t.in(h0), sg = t.in(g), su = t.in(u), sw = t.in(w), sst = t.in(st0);
    t.run([&](auto cb, auto pool) {
        dispatch_ple_conv_add(t.ctx, cb, pool, sh, sg, su, sw, sst, M, C, K, dilation);
        t.ctx.compute_barrier(cb);
        dispatch_ple_conv_update(t.ctx, cb, pool, su, sst, M, C, hist_len);
    });
    const auto single_h = t.read(sh, h0.size());
    const auto single_st = t.read(sst, st0.size());

    const Buf cst = t.in(st0);
    std::vector<float> split_h;
    uint32_t r0 = 0;
    for (const uint32_t n : chunks) {
        const Buf ch = t.in(rows_of(h0, r0, n, C));
        const Buf cg = t.in(rows_of(g, r0, n, C));
        const Buf cu = t.in(rows_of(u, r0, n, C));
        t.run([&](auto cb, auto pool) {
            dispatch_ple_conv_add(t.ctx, cb, pool, ch, cg, cu, sw, cst, n, C, K, dilation);
            t.ctx.compute_barrier(cb);
            dispatch_ple_conv_update(t.ctx, cb, pool, cu, cst, n, C, hist_len);
        });
        const auto part = t.read(ch, size_t(n) * C);
        split_h.insert(split_h.end(), part.begin(), part.end());
        r0 += n;
    }
    const auto split_st = t.read(cst, st0.size());
    const auto want_h = ple_conv_add_ref(to_d(h0), to_d(g), to_d(u), to_d(w), to_d(st0), M, C, K, dilation);
    const auto want_st = ple_conv_update_ref(to_d(u), to_d(st0), M, C, hist_len);
    const std::string name = "ple_conv split " + chunk_label(chunks) + " C=" + std::to_string(C) +
                             " K=" + std::to_string(K) + " d=" + std::to_string(dilation);
    check(name + " h vs fp64", split_h, want_h, 5e-5);
    check(name + " h vs single", single_h, to_d(split_h), 1e-5);
    check(name + " state vs fp64", split_st, want_st, 0.0);
    check(name + " state vs single", single_st, to_d(split_st), 0.0);
    t.clear();
}

static void dispatch_ple_composed(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool,
                                  const Buf& bh, const Buf& bk_in, const Buf& bv_in,
                                  const Buf& bqw, const Buf& bkw, const Buf& bcw, const Buf& bconvw,
                                  const Buf& bq_norm, const Buf& bk_norm, const Buf& bg, const Buf& bu,
                                  const Buf& bst, uint32_t M, uint32_t hc, uint32_t D,
                                  uint32_t K, uint32_t dilation, uint32_t hist_len) {
    const uint32_t C = hc * D;
    dispatch_hc_norm_op(ctx, cb, pool, bh, bqw, bq_norm, M, hc, D);
    dispatch_hc_norm_op(ctx, cb, pool, bk_in, bkw, bk_norm, M, hc, D);
    ctx.compute_barrier(cb);
    dispatch_ple_gate(ctx, cb, pool, bk_norm, bq_norm, bv_in, bg, M, hc, D);
    ctx.compute_barrier(cb);
    dispatch_hc_norm_op(ctx, cb, pool, bg, bcw, bu, M, hc, D);
    ctx.compute_barrier(cb);
    dispatch_ple_conv_add(ctx, cb, pool, bh, bg, bu, bconvw, bst, M, C, K, dilation);
    ctx.compute_barrier(cb);
    if (hist_len > 0) dispatch_ple_conv_update(ctx, cb, pool, bu, bst, M, C, hist_len);
}

static void ple_composed(Bench& t, const std::vector<uint32_t>& chunks, uint32_t hc, uint32_t D,
                         uint32_t K, uint32_t dilation) {
    const uint32_t C = hc * D;
    const uint32_t hist_len = (K - 1u) * dilation;
    uint32_t M = 0;
    for (const uint32_t n : chunks) M += n;
    const auto h0 = noise(size_t(M) * C, 1.0);
    const auto k_in = noise(size_t(M) * C, 1.5);
    const auto v_in = noise(size_t(M) * D, 2.0);
    const auto qw = noise(C, 0.5), kw = noise(C, 0.5), cw = noise(C, 0.5);
    const auto convw = noise(size_t(C) * K, 1.0);
    const auto st0 = noise(size_t(hist_len) * C, 1.0);

    const Buf bqw = t.in(qw), bkw = t.in(kw), bcw = t.in(cw), bconvw = t.in(convw);
    const Buf sh = t.in(h0), sk = t.in(k_in), sv = t.in(v_in), sst = t.in(st0);
    const Buf sqn = t.out(size_t(M) * C * 4), skn = t.out(size_t(M) * C * 4);
    const Buf sg = t.out(size_t(M) * C * 4), su = t.out(size_t(M) * C * 4);
    t.run([&](auto cb, auto pool) {
        dispatch_ple_composed(t.ctx, cb, pool, sh, sk, sv, bqw, bkw, bcw, bconvw,
                              sqn, skn, sg, su, sst, M, hc, D, K, dilation, hist_len);
    });
    const auto single_h = t.read(sh, h0.size());
    const auto single_st = t.read(sst, st0.size());

    const Buf cst = t.in(st0);
    std::vector<float> split_h;
    uint32_t r0 = 0;
    for (const uint32_t n : chunks) {
        const Buf ch = t.in(rows_of(h0, r0, n, C));
        const Buf ck = t.in(rows_of(k_in, r0, n, C));
        const Buf cv = t.in(rows_of(v_in, r0, n, D));
        const Buf cqn = t.out(size_t(n) * C * 4), ckn = t.out(size_t(n) * C * 4);
        const Buf cg = t.out(size_t(n) * C * 4), cu = t.out(size_t(n) * C * 4);
        t.run([&](auto cb, auto pool) {
            dispatch_ple_composed(t.ctx, cb, pool, ch, ck, cv, bqw, bkw, bcw, bconvw,
                                  cqn, ckn, cg, cu, cst, n, hc, D, K, dilation, hist_len);
        });
        const auto part = t.read(ch, size_t(n) * C);
        split_h.insert(split_h.end(), part.begin(), part.end());
        r0 += n;
    }
    const auto split_st = t.read(cst, st0.size());

    const auto qn_ref = hc_norm_ref_d(to_d(h0), to_d(qw), M, hc, D, 1e-6f);
    const auto kn_ref = hc_norm_ref_d(to_d(k_in), to_d(kw), M, hc, D, 1e-6f);
    const auto g_ref = ple_gate_ref(kn_ref, qn_ref, to_d(v_in), M, hc, D);
    const auto u_ref = hc_norm_ref_d(g_ref, to_d(cw), M, hc, D, 1e-6f);
    const auto want_h = ple_conv_add_ref(to_d(h0), g_ref, u_ref, to_d(convw), to_d(st0), M, C, K, dilation);
    const auto want_st = ple_conv_update_ref(u_ref, to_d(st0), M, C, hist_len);
    const std::string name = "ple_composed " + chunk_label(chunks) + " hc=" + std::to_string(hc) +
                             " D=" + std::to_string(D) + " K=" + std::to_string(K) +
                             " d=" + std::to_string(dilation);
    check(name + " split h vs fp64", split_h, want_h, 2e-4);
    check(name + " single h vs fp64", single_h, want_h, 2e-4);
    check(name + " split h vs single", single_h, to_d(split_h), 1e-6);
    check(name + " split state vs fp64", split_st, want_st, 3e-5);
    check(name + " single state vs fp64", single_st, want_st, 3e-5);
    check(name + " split state vs single", single_st, to_d(split_st), 0.0);
    t.clear();
}

int main() {
    try {
        Bench t;
        std::printf("device: %.*s, buffers up to %llu MiB\n", int(t.ctx.info.name_len),
                    reinterpret_cast<const char*>(t.ctx.info.name),
                    static_cast<unsigned long long>(t.ctx.max_buffer >> 20));

        conv1d(t, 1, 64, 4, 1, true);
        conv1d(t, 1, 64, 4, 1, false);
        conv1d(t, 1, 131, 3, 0, false);
        conv1d(t, 4, 64, 4, 1, false);
        conv1d(t, 13, 131, 4, 1, false);
        conv1d(t, 137, 131, 3, 0, false);
        conv1d(t, 137, 64, 4, 1, false);
        conv1d(t, 137, 8192, 4, 1, false);
        conv1d(t, 4, 8192, 3, 0, false);
        conv1d_continuity(t, 131, 4, 1);
        conv1d_continuity(t, 64, 3, 0);

        gdn(t, 5, {2, 4, 16, 16, 0}, false);
        gdn(t, 1, {2, 4, 16, 16, 0}, false);
        gdn(t, 137, {3, 6, 37, 41, 0}, false);
        gdn(t, 19, {3, 6, 37, 41, 1}, false);
        gdn(t, 1, {16, 32, 128, 128, 0}, false);
        gdn(t, 7, {16, 32, 128, 128, 0}, false);
        gdn(t, 7, {16, 32, 128, 128, 1}, false);
        gdn(t, 5, {3, 6, 37, 41, 0}, true);
        gdn(t, 5, {3, 6, 37, 41, 1}, true);
        gdn_continuity(t, {2, 4, 32, 48, 0});

        for (const uint32_t dv : {16u, 41u, 128u, 195u})
            for (const uint32_t m : {1u, 13u})
                for (const uint32_t zs : {1u, 0u})
                    gated_rmsnorm(t, m, 3, dv, zs);

        hc_norm(t, 1, 2, 16);
        hc_norm(t, 3, 4, 37);
        hc_norm(t, 13, 3, 131);
        hc_norm(t, 2, 4, 1025);

        hc_mix(t, 1, 2, 16);
        hc_mix(t, 3, 4, 37);
        hc_mix(t, 13, 3, 131);
        hc_mix(t, 2, 4, 1025);

        hc_inject(t, 1, 2, 16, 0.5f);
        hc_inject(t, 3, 4, 37, 0.25f);
        hc_inject(t, 13, 3, 131, 1.0f / 3.0f);
        hc_inject(t, 2, 4, 1025, 0.25f);

        act_repeat(t, 1, 2, 16);
        act_repeat(t, 5, 4, 37);
        act_repeat(t, 13, 3, 131);
        act_silu(t, 1);
        act_silu(t, 131);
        act_silu(t, 1025);
        act_gated_add(t, 1, 16);
        act_gated_add(t, 13, 131);
        act_gated_add(t, 5, 1025);

        composed(t, 31, {4, 8, 32, 32, 0}, 4);
        composed(t, 5, {16, 32, 128, 128, 0}, 4);
        composed_split(t, 17, 5, {3, 6, 37, 41, 0}, 4);
        composed_split(t, 4, 1, {16, 32, 128, 128, 0}, 4);

        qsa_prep_q(t, 5, 3, 16, 16, 0);
        qsa_prep_q(t, 4, 2, 40, 16, 13);
        qsa_prep_q(t, 3, 5, 256, 64, 100);
        qsa_prep_q(t, 2, 1, 512, 256, 7);
        qsa_prep_q(t, 1, 1, 2, 2, 0);

        qsa_prep_kv(t, 5, 0, 3, 16, 16, 12);
        qsa_prep_kv(t, 6, 17, 2, 40, 16, 28);
        qsa_prep_kv(t, 3, 5, 1, 256, 64, 16);
        qsa_prep_kv(t, 2, 1, 1, 48, 48, 8);

        idx_prep(t, 5, 0, 3, 40, 16, 20);
        idx_prep(t, 4, 7, 1, 256, 64, 16);
        idx_prep(t, 3, 2, 5, 16, 16, 8);

        idx_pool(t, 0, 3, 1, 40, 16, 16, 8);
        idx_pool(t, 2, 4, 4, 40, 16, 32, 12);
        idx_pool(t, 3, 3, 7, 48, 16, 64, 16);
        idx_pool(t, 1, 2, 17, 256, 64, 64, 8);
        idx_pool(t, 0, 2, 4, 32, 32, 16, 8);
        idx_prep_pool_chunks(t);

        idx_score(t, 19, 0, 3, 40, 4, 16);
        idx_score(t, 5, 37, 1, 256, 4, 32);
        idx_score(t, 3, 120, 2, 16, 1, 130);

        idx_topk_cases(t);
        qsa_sdpa_cases(t);
        composed_qsa(t);

        ple_gate(t, 1, 2, 16);
        ple_gate(t, 1, 3, 41);
        ple_gate(t, 13, 2, 16);
        ple_gate(t, 13, 3, 41);
        ple_gate(t, 1, 4, 128);
        ple_gate(t, 13, 4, 128);

        ple_conv(t, 5, 48, 1, 2, true);
        ple_conv(t, 4, 131, 1, 3, true);
        ple_conv(t, 2, 48, 3, 2, true);
        ple_conv(t, 7, 131, 3, 2, false);
        ple_conv(t, 5, 131, 4, 3, true);
        ple_conv(t, 13, 48, 4, 3, false);
        ple_conv(t, 9, 48, 4, 3, false);

        ple_conv_continuity(t, {11, 5}, 48, 4, 3);
        ple_conv_continuity(t, {2, 1, 7}, 131, 3, 2);
        ple_conv_continuity(t, {2, 1, 7}, 131, 4, 3);
        ple_conv_continuity(t, {3, 12}, 48, 3, 2);

        ple_composed(t, {11, 5}, 2, 16, 4, 3);
        ple_composed(t, {2, 1, 7}, 3, 17, 3, 2);
        ple_composed(t, {13}, 2, 16, 4, 3);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf(g_failed ? "%d shader checks FAILED\n" : "all shader checks passed\n", g_failed);
    return g_failed ? 1 : 0;
}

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
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf(g_failed ? "%d shader checks FAILED\n" : "all shader checks passed\n", g_failed);
    return g_failed ? 1 : 0;
}

// BloodEngine HIP backend: end-to-end parity of the be_engine_v2_* C ABI against a CPU FP64 model.
// Licensed under the MIT License.
//
// Writes synthetic 2-layer dense Q8_0 GGUF files (Qwen3 untied, Qwen3 tied, Llama with partial
// interleaved RoPE), loads each through libbloodengine_hip, and checks prefill, greedy decode,
// eval_logits (including the just-prefilled re-run), in-session prefix reuse, slot isolation, LRU
// eviction, seeded sampling and context limits against an independent FP64 reference.
//
// Needs a HIP GPU. Usage: be_hip_e2e_parity_test [--keep]   (BE_HIP_DEVICE selects the device)
#include "bloodengine_engine_abi.h"
#include "kernels/q8_0_gemv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace {

int g_failures = 0;
int g_checks = 0;

void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("  FAIL %s\n", what.c_str());
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1u) {}
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<uint32_t>(s >> 32);
    }
    double unit() { return (next() >> 8) * (1.0 / 16777216.0); }  // [0, 1)
};

// ------------------------------------------------------------------------------------------------
// Synthetic model: weights are generated once and kept both as GGUF bytes and as exact FP64.

struct Spec {
    const char* name;
    const char* arch;
    bool tied, qk_norm, interleaved_rope;
    uint32_t hidden, inter, heads, kv_heads, head_dim, rope_dims, vocab, ctx_train;
    float rope_base, eps;
};

struct Matrix {  // [rows = N outputs][cols = K inputs]
    uint32_t rows = 0, cols = 0;
    std::vector<be_q8_0_block_t> blocks;
    std::vector<double> w;
};

struct LayerW {
    std::vector<double> attn_norm, ffn_norm, q_norm, k_norm;
    Matrix q, k, v, o, gate, up, down;
};

struct Model {
    Spec spec;
    Matrix embd, output;
    std::vector<double> output_norm;
    std::vector<LayerW> layers;
    const Matrix& head() const { return spec.tied ? embd : output; }
};

Matrix make_matrix(Rng& rng, uint32_t rows, uint32_t cols, double gain) {
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    const uint32_t nb = cols / 32;
    m.blocks.resize(static_cast<size_t>(rows) * nb);
    m.w.resize(static_cast<size_t>(rows) * cols);
    const double base = gain / (73.0 * std::sqrt(static_cast<double>(cols)));
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            be_q8_0_block_t& blk = m.blocks[static_cast<size_t>(r) * nb + b];
            blk.d_f16 = be_f32_to_f16(static_cast<float>(base * (0.5 + rng.unit())));
            const double d = be_f16_to_f64(blk.d_f16);
            for (uint32_t i = 0; i < 32; ++i) {
                blk.qs[i] = static_cast<int8_t>(static_cast<int>(rng.next() % 255u) - 127);
                m.w[static_cast<size_t>(r) * cols + b * 32 + i] = d * blk.qs[i];
            }
        }
    }
    return m;
}

std::vector<double> make_norm(Rng& rng, uint32_t n) {
    std::vector<double> v(n);
    for (auto& x : v) x = static_cast<double>(static_cast<float>(0.8 + 0.4 * rng.unit()));
    return v;
}

Model make_model(const Spec& s, uint64_t seed) {
    Rng rng(seed);
    Model m;
    m.spec = s;
    const uint32_t q_dim = s.heads * s.head_dim, kv_dim = s.kv_heads * s.head_dim;
    m.embd = make_matrix(rng, s.vocab, s.hidden, std::sqrt(static_cast<double>(s.hidden)));
    if (!s.tied) m.output = make_matrix(rng, s.vocab, s.hidden, 3.0);
    m.output_norm = make_norm(rng, s.hidden);
    m.layers.resize(2);
    for (auto& L : m.layers) {
        L.attn_norm = make_norm(rng, s.hidden);
        L.ffn_norm = make_norm(rng, s.hidden);
        if (s.qk_norm) {
            L.q_norm = make_norm(rng, s.head_dim);
            L.k_norm = make_norm(rng, s.head_dim);
        }
        L.q = make_matrix(rng, q_dim, s.hidden, 1.0);
        L.k = make_matrix(rng, kv_dim, s.hidden, 1.0);
        L.v = make_matrix(rng, kv_dim, s.hidden, 1.0);
        L.o = make_matrix(rng, s.hidden, q_dim, 1.0);
        L.gate = make_matrix(rng, s.inter, s.hidden, 1.0);
        L.up = make_matrix(rng, s.inter, s.hidden, 1.0);
        L.down = make_matrix(rng, s.hidden, s.inter, 1.0);
    }
    return m;
}

// ------------------------------------------------------------------------------------------------
// GGUF v3 writer (little endian).

using Bytes = std::vector<uint8_t>;

void put(Bytes& out, uint64_t v, unsigned width) {
    for (unsigned i = 0; i < width; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put_text(Bytes& out, const std::string& s) {
    put(out, s.size(), 8);
    out.insert(out.end(), s.begin(), s.end());
}
uint32_t f32_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

struct GgufWriter {
    Bytes meta;
    uint64_t n_meta = 0;
    struct T { std::string name; std::vector<uint64_t> dims; uint32_t type; Bytes data; };
    std::vector<T> tensors;

    void u32(const std::string& k, uint32_t v) { put_text(meta, k); put(meta, 4, 4); put(meta, v, 4); ++n_meta; }
    void f32(const std::string& k, float v) { put_text(meta, k); put(meta, 6, 4); put(meta, f32_bits(v), 4); ++n_meta; }
    void str(const std::string& k, const std::string& v) { put_text(meta, k); put(meta, 8, 4); put_text(meta, v); ++n_meta; }

    void norm(const std::string& name, const std::vector<double>& v) {
        T t{name, {v.size()}, 0, {}};
        for (double x : v) put(t.data, f32_bits(static_cast<float>(x)), 4);
        tensors.push_back(std::move(t));
    }
    void matrix(const std::string& name, const Matrix& m) {
        T t{name, {m.cols, m.rows}, 8, {}};
        for (const auto& b : m.blocks) {
            put(t.data, b.d_f16, 2);
            for (int8_t q : b.qs) t.data.push_back(static_cast<uint8_t>(q));
        }
        tensors.push_back(std::move(t));
    }

    Bytes encode() const {
        constexpr size_t align = 32;
        Bytes out = {'G', 'G', 'U', 'F'};
        put(out, 3, 4);
        put(out, tensors.size(), 8);
        put(out, n_meta, 8);
        out.insert(out.end(), meta.begin(), meta.end());
        Bytes payload;
        for (const auto& t : tensors) {
            payload.resize((payload.size() + align - 1) / align * align);
            put_text(out, t.name);
            put(out, t.dims.size(), 4);
            for (uint64_t d : t.dims) put(out, d, 8);
            put(out, t.type, 4);
            put(out, payload.size(), 8);
            payload.insert(payload.end(), t.data.begin(), t.data.end());
        }
        out.resize((out.size() + align - 1) / align * align);
        out.insert(out.end(), payload.begin(), payload.end());
        return out;
    }
};

void write_gguf(const Model& m, const std::string& path) {
    const Spec& s = m.spec;
    const std::string a = s.arch;
    GgufWriter g;
    g.str("general.architecture", a);
    g.u32(a + ".block_count", 2);
    g.u32(a + ".context_length", s.ctx_train);
    g.u32(a + ".embedding_length", s.hidden);
    g.u32(a + ".feed_forward_length", s.inter);
    g.u32(a + ".attention.head_count", s.heads);
    g.u32(a + ".attention.head_count_kv", s.kv_heads);
    g.u32(a + ".attention.key_length", s.head_dim);
    g.u32(a + ".attention.value_length", s.head_dim);
    g.u32(a + ".rope.dimension_count", s.rope_dims);
    g.f32(a + ".rope.freq_base", s.rope_base);
    g.f32(a + ".attention.layer_norm_rms_epsilon", s.eps);
    g.matrix("token_embd.weight", m.embd);
    g.norm("output_norm.weight", m.output_norm);
    if (!s.tied) g.matrix("output.weight", m.output);
    for (size_t i = 0; i < m.layers.size(); ++i) {
        const LayerW& L = m.layers[i];
        const std::string p = "blk." + std::to_string(i) + ".";
        g.norm(p + "attn_norm.weight", L.attn_norm);
        g.matrix(p + "attn_q.weight", L.q);
        g.matrix(p + "attn_k.weight", L.k);
        g.matrix(p + "attn_v.weight", L.v);
        g.matrix(p + "attn_output.weight", L.o);
        if (s.qk_norm) {
            g.norm(p + "attn_q_norm.weight", L.q_norm);
            g.norm(p + "attn_k_norm.weight", L.k_norm);
        }
        g.norm(p + "ffn_norm.weight", L.ffn_norm);
        g.matrix(p + "ffn_gate.weight", L.gate);
        g.matrix(p + "ffn_up.weight", L.up);
        g.matrix(p + "ffn_down.weight", L.down);
    }
    const Bytes bytes = g.encode();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(2);
    }
}

// ------------------------------------------------------------------------------------------------
// FP64 reference: written from the model definition, not from the GPU code path. Llama uses the
// interleaved-pair RoPE of the original checkpoint layout; Qwen uses split-half (NEOX) RoPE.

std::vector<double> matvec(const Matrix& m, const std::vector<double>& x) {
    std::vector<double> y(m.rows, 0.0);
    for (uint32_t r = 0; r < m.rows; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < m.cols; ++c) acc += m.w[static_cast<size_t>(r) * m.cols + c] * x[c];
        y[r] = acc;
    }
    return y;
}

void rmsnorm(const double* x, const std::vector<double>& w, double* out, size_t n, double eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
    for (size_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

void rope(double* h, const Spec& s, uint32_t pos) {
    const uint32_t half = s.rope_dims / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const double ang = pos * std::pow(static_cast<double>(s.rope_base), -2.0 * i / s.rope_dims);
        const double c = std::cos(ang), sn = std::sin(ang);
        const uint32_t ia = s.interleaved_rope ? 2 * i : i;
        const uint32_t ib = s.interleaved_rope ? 2 * i + 1 : i + half;
        const double a = h[ia], b = h[ib];
        h[ia] = a * c - b * sn;
        h[ib] = a * sn + b * c;
    }
}

// Full-logit rows for every position of `tokens`, recomputed from scratch.
std::vector<std::vector<double>> reference(const Model& m, const std::vector<int32_t>& tokens) {
    const Spec& s = m.spec;
    const uint32_t H = s.hidden, hd = s.head_dim, q_dim = s.heads * hd;
    std::vector<std::vector<std::vector<double>>> kc(m.layers.size()), vc(m.layers.size());
    std::vector<std::vector<double>> rows;
    for (uint32_t pos = 0; pos < tokens.size(); ++pos) {
        std::vector<double> x(m.embd.w.begin() + static_cast<size_t>(tokens[pos]) * H,
                              m.embd.w.begin() + static_cast<size_t>(tokens[pos] + 1) * H);
        std::vector<double> xn(H);
        for (size_t l = 0; l < m.layers.size(); ++l) {
            const LayerW& L = m.layers[l];
            rmsnorm(x.data(), L.attn_norm, xn.data(), H, s.eps);
            std::vector<double> q = matvec(L.q, xn), k = matvec(L.k, xn), v = matvec(L.v, xn);
            for (uint32_t h = 0; h < s.heads; ++h) {
                if (s.qk_norm) rmsnorm(&q[h * hd], L.q_norm, &q[h * hd], hd, s.eps);
                rope(&q[h * hd], s, pos);
            }
            for (uint32_t h = 0; h < s.kv_heads; ++h) {
                if (s.qk_norm) rmsnorm(&k[h * hd], L.k_norm, &k[h * hd], hd, s.eps);
                rope(&k[h * hd], s, pos);
            }
            kc[l].push_back(k);
            vc[l].push_back(v);
            std::vector<double> att(q_dim, 0.0);
            const uint32_t group = s.heads / s.kv_heads;
            for (uint32_t h = 0; h < s.heads; ++h) {
                const uint32_t kvh = h / group;
                std::vector<double> sc(pos + 1);
                double mx = -INFINITY;
                for (uint32_t t = 0; t <= pos; ++t) {
                    double d = 0.0;
                    for (uint32_t i = 0; i < hd; ++i) d += q[h * hd + i] * kc[l][t][kvh * hd + i];
                    sc[t] = d / std::sqrt(static_cast<double>(hd));
                    mx = std::max(mx, sc[t]);
                }
                double sum = 0.0;
                for (auto& v2 : sc) sum += v2 = std::exp(v2 - mx);
                for (uint32_t t = 0; t <= pos; ++t) {
                    for (uint32_t i = 0; i < hd; ++i) att[h * hd + i] += sc[t] / sum * vc[l][t][kvh * hd + i];
                }
            }
            const std::vector<double> o = matvec(L.o, att);
            for (uint32_t i = 0; i < H; ++i) x[i] += o[i];
            rmsnorm(x.data(), L.ffn_norm, xn.data(), H, s.eps);
            std::vector<double> g = matvec(L.gate, xn);
            const std::vector<double> u = matvec(L.up, xn);
            for (uint32_t i = 0; i < s.inter; ++i) g[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
            const std::vector<double> d = matvec(L.down, g);
            for (uint32_t i = 0; i < H; ++i) x[i] += d[i];
        }
        rmsnorm(x.data(), m.output_norm, xn.data(), H, s.eps);
        rows.push_back(matvec(m.head(), xn));
    }
    return rows;
}

int32_t ref_argmax(const std::vector<double>& l, double* margin) {
    int32_t best = 0;
    for (size_t i = 1; i < l.size(); ++i) if (l[i] > l[best]) best = static_cast<int32_t>(i);
    double second = -INFINITY;
    for (size_t i = 0; i < l.size(); ++i) if (static_cast<int32_t>(i) != best) second = std::max(second, l[i]);
    if (margin) *margin = l[best] - second;
    return best;
}

// ------------------------------------------------------------------------------------------------

struct Case {
    const Model& m;
    be_engine_v2_t* e;
    double worst = 0.0;

    double tol(double ref) const { return 2e-3 + 2e-3 * std::fabs(ref); }

    void compare_logits(const std::vector<float>& got, const std::vector<double>& ref, const std::string& what) {
        bool ok = got.size() == ref.size();
        double err_max = 0.0;
        size_t at = 0;
        for (size_t i = 0; ok && i < ref.size(); ++i) {
            const double err = std::fabs(got[i] - ref[i]);
            if (!(err <= tol(ref[i]))) ok = false;
            if (!(err <= err_max)) { err_max = err; at = i; }
        }
        worst = std::max(worst, err_max);
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s logits (max err %.3g at %zu)", what.c_str(), err_max, at);
        expect(ok, buf);
    }

    // The engine's greedy token must match FP64 unless the top two are within float noise.
    void compare_token(int32_t got, const std::vector<double>& ref, const std::string& what) {
        double margin = 0.0;
        const int32_t want = ref_argmax(ref, &margin);
        if (margin < 1e-2) return;
        expect(got == want, what + ": token " + std::to_string(got) + " vs reference " + std::to_string(want));
    }

    std::vector<float> eval(uint64_t sid, int32_t tok, uint64_t expect_ctx, const std::string& what) {
        std::vector<float> l(m.spec.vocab, NAN);
        uint32_t n = 0;
        be_session_step_out_v2_t st{};
        const int32_t rc = be_engine_v2_eval_logits(e, sid, tok, l.data(), m.spec.vocab, &n, &st);
        expect(rc == BE_OK && n == m.spec.vocab && st.total_tokens_in_ctx == expect_ctx, what + " eval_logits status");
        return l;
    }
};

void run_case(const Spec& spec, uint64_t seed, const std::string& dir, bool keep) {
    std::printf("[%s]\n", spec.name);
    const Model m = make_model(spec, seed);
    const std::string path = dir + "/be_hip_e2e_" + spec.name + ".gguf";
    write_gguf(m, path);
    Rng rng(seed ^ 0xABCDEFull);
    const auto random_tokens = [&](size_t n) {
        std::vector<int32_t> t(n);
        for (auto& x : t) x = static_cast<int32_t>(rng.next() % spec.vocab);
        return t;
    };

    constexpr uint32_t kCtx = 64;
    be_engine_v2_t* e = nullptr;
    const int32_t rc = be_engine_v2_create(BE_BACKEND_HIP, path.c_str(), kCtx, 2, &e);
    expect(rc == BE_OK && e, "create (status " + std::to_string(rc) + ")");
    if (!e) return;
    expect(be_engine_v2_batch_slots(e) == 2, "batch_slots == 2");
    expect(be_engine_v2_context_tokens(e) == kCtx, "context_tokens == 64");
    Case c{m, e};
    be_session_step_out_v2_t st{};

    // 1. Prefill, then eval_logits on the prompt's own last token re-runs that row.
    std::vector<int32_t> hist = random_tokens(7);
    int32_t first = -1;
    expect(be_engine_v2_prefill_ids(e, 1, hist.data(), 7, &first, &st) == BE_OK, "prefill");
    expect(st.prefix_hit_tokens == 0 && st.total_tokens_in_ctx == 7 && st.kv_bytes_resident > 0, "prefill stats");
    auto ref = reference(m, hist);
    c.compare_token(first, ref.back(), "prefill");
    c.compare_logits(c.eval(1, hist.back(), 7, "just-prefilled"), ref.back(), "just-prefilled");

    // 2. Alternate greedy decode_next and eval_logits; feed the engine's own choices.
    int32_t next = first;
    for (int i = 0; i < 8; ++i) {
        hist.push_back(next);
        ref = reference(m, hist);
        if (i % 2 == 0) {
            int32_t tok = -1;
            expect(be_engine_v2_decode_next(e, 1, next, 0.0f, 1.0f, 0, 0, &tok, 1, &st) == BE_OK &&
                       st.total_tokens_in_ctx == hist.size(), "decode_next " + std::to_string(i));
            c.compare_token(tok, ref.back(), "decode " + std::to_string(i));
            next = tok >= 0 ? tok : 0;
        } else {
            const std::vector<float> l = c.eval(1, next, hist.size(), "step " + std::to_string(i));
            c.compare_logits(l, ref.back(), "eval step " + std::to_string(i));
            next = ref_argmax(ref.back(), nullptr);
        }
    }

    // 3. Prefix reuse: the full history plus two new tokens reuses every cached row.
    std::vector<int32_t> longer = hist;
    longer.push_back(next);
    for (int32_t t : random_tokens(2)) longer.push_back(t);
    int32_t tok = -1;
    expect(be_engine_v2_prefill_ids(e, 1, longer.data(), static_cast<uint32_t>(longer.size()), &tok, &st) == BE_OK &&
               st.prefix_hit_tokens == hist.size(), "prefix reuse hit = " + std::to_string(st.prefix_hit_tokens));
    ref = reference(m, longer);
    c.compare_token(tok, ref.back(), "prefix reuse");
    c.compare_logits(c.eval(1, longer.back(), longer.size(), "reuse"), ref.back(), "prefix reuse");

    // 4. Divergent prompt: only the common prefix is reused, stale rows are overwritten.
    std::vector<int32_t> fork(longer.begin(), longer.begin() + 4);
    for (int32_t t : random_tokens(5)) fork.push_back(t);
    if (fork[4] == longer[4]) fork[4] = (fork[4] + 1) % static_cast<int32_t>(spec.vocab);
    expect(be_engine_v2_prefill_ids(e, 1, fork.data(), static_cast<uint32_t>(fork.size()), &tok, &st) == BE_OK &&
               st.prefix_hit_tokens == 4, "divergent prefix hit = " + std::to_string(st.prefix_hit_tokens));
    ref = reference(m, fork);
    c.compare_logits(c.eval(1, fork.back(), fork.size(), "fork"), ref.back(), "divergent prompt");

    // 5. A second chat on the other slot does not disturb the first.
    std::vector<int32_t> other = random_tokens(11);
    expect(be_engine_v2_prefill_ids(e, 2, other.data(), 11, &tok, &st) == BE_OK && st.prefix_hit_tokens == 0, "session 2 prefill");
    c.compare_token(tok, reference(m, other).back(), "session 2");
    fork.push_back(3);
    ref = reference(m, fork);
    c.compare_logits(c.eval(1, 3, fork.size(), "isolation"), ref.back(), "slot isolation");

    // 6. Seeded sampling: identical history and seed give the same token on both slots.
    const std::vector<int32_t> p = random_tokens(5);
    int32_t a = -1, b = -1, t1 = -1, t2 = -1;
    expect(be_engine_v2_prefill_ids(e, 1, p.data(), 5, &t1, &st) == BE_OK, "sampling prefill 1");
    expect(be_engine_v2_prefill_ids(e, 2, p.data(), 5, &t2, &st) == BE_OK, "sampling prefill 2");
    expect(be_engine_v2_decode_next(e, 1, t1, 0.9f, 0.95f, 40, 1234, &a, 1, &st) == BE_OK, "sample 1");
    expect(be_engine_v2_decode_next(e, 2, t2, 0.9f, 0.95f, 40, 1234, &b, 1, &st) == BE_OK, "sample 2");
    expect(t1 == t2 && a == b && a >= 0 && a < static_cast<int32_t>(spec.vocab), "seeded sampling is reproducible");

    // 7. LRU: a third chat evicts the least recently used one (session 1).
    const std::vector<int32_t> third = random_tokens(3);
    expect(be_engine_v2_prefill_ids(e, 3, third.data(), 3, &tok, &st) == BE_OK, "session 3 prefill");
    c.compare_token(tok, reference(m, third).back(), "session 3");
    expect(be_engine_v2_decode_next(e, 1, 0, 0.0f, 1.0f, 0, 0, &tok, 1, &st) == BE_ERR_INVALID_ARG, "evicted session 1");
    std::vector<int32_t> p2 = p;
    p2.push_back(t2);
    p2.push_back(b);
    ref = reference(m, p2);
    c.compare_logits(c.eval(2, b, p2.size(), "survivor"), ref.back(), "session 2 survives eviction");

    // 8. Context limits: a 63-token prompt, one decode to 64, then full.
    const std::vector<int32_t> big = random_tokens(kCtx - 1);
    expect(be_engine_v2_prefill_ids(e, 4, big.data(), kCtx - 1, &tok, &st) == BE_OK, "63-token prefill");
    std::vector<int32_t> big2 = big;
    ref = reference(m, big2);
    c.compare_token(tok, ref.back(), "63-token prefill");
    c.compare_logits(c.eval(4, big.back(), kCtx - 1, "long"), ref.back(), "63-token prompt");
    big2.push_back(tok);
    int32_t last = -1;
    expect(be_engine_v2_decode_next(e, 4, tok, 0.0f, 1.0f, 0, 0, &last, 1, &st) == BE_OK && st.total_tokens_in_ctx == kCtx, "decode to full context");
    c.compare_token(last, reference(m, big2).back(), "row 63");
    expect(be_engine_v2_decode_next(e, 4, last, 0.0f, 1.0f, 0, 0, &tok, 1, &st) == BE_ERR_INVALID_ARG, "decode past context");
    std::vector<int32_t> too_long = random_tokens(kCtx + 1);
    expect(be_engine_v2_prefill_ids(e, 5, too_long.data(), kCtx + 1, &tok, &st) == BE_ERR_INVALID_ARG, "prompt past context");
    const int32_t bad = static_cast<int32_t>(spec.vocab);
    expect(be_engine_v2_prefill_ids(e, 5, &bad, 1, &tok, &st) == BE_ERR_INVALID_ARG, "token past vocab");

    // 9. Reset.
    expect(be_engine_v2_reset_session(e, 2) == BE_OK, "reset");
    expect(be_engine_v2_decode_next(e, 2, 0, 0.0f, 1.0f, 0, 0, &tok, 1, &st) == BE_ERR_INVALID_ARG, "reset session is gone");

    be_engine_v2_destroy(e);
    std::printf("  worst |logit err| = %.3g\n", c.worst);
    if (!keep) std::filesystem::remove(path);
}

}  // namespace

int main(int argc, char** argv) {
    bool keep = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--keep") == 0) keep = true;
        else {
            std::fprintf(stderr, "usage: %s [--keep]\n", argv[0]);
            return 2;
        }
    }
    std::string dir = std::filesystem::temp_directory_path().string() + "/be_hip_e2e_";
#if defined(__linux__)
    dir += std::to_string(getpid());
#endif
    std::filesystem::create_directories(dir);

    const Spec specs[] = {
        // name          arch     tied   qknorm interleave hidden inter heads kv hd  rope vocab ctx  base      eps
        {"qwen3_untied", "qwen3", false, true,  false,     128,   320,  4,    2, 64, 64,  1000, 256, 1.0e6f,  1e-6f},
        {"qwen3_tied",   "qwen3", true,  true,  false,     128,   320,  4,    2, 64, 64,  512,  256, 1.0e6f,  1e-6f},
        {"llama_untied", "llama", false, false, true,      128,   256,  4,    4, 32, 24,  700,  128, 10000.f, 1e-5f},
    };
    uint64_t seed = 11;
    for (const Spec& s : specs) run_case(s, seed++, dir, keep);

    // A missing model file is reported as unsupported, not as a crash.
    be_engine_v2_t* e = nullptr;
    expect(be_engine_v2_create(BE_BACKEND_HIP, (dir + "/missing.gguf").c_str(), 0, 0, &e) == BE_ERR_UNSUPPORTED && !e,
           "missing model is unsupported");
    if (!keep) std::filesystem::remove_all(dir);

    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures ? 1 : 0;
}

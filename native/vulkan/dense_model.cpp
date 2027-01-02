/*
 * dense_model.cpp — loader and forward pass for dense decoder models on Vulkan.
 *
 * The loader refuses what it can't compute (an unknown model type, rope kind, activation, weight format or
 * left-over tensor), because running such a model anyway gives fluent nonsense.
 *
 * Licensed under the MIT License.
 */
#include "dense_model.h"
#include "gguf_q8_model.h"

#include <cmath>

namespace bloodengine::vulkan {

namespace {

[[noreturn]] void refuse(const std::string& m) { throw std::invalid_argument(m); }

uint32_t cfg_u32(const Json& c, const char* key, uint64_t def, uint64_t max) {
    const Json* j = c.get(key);
    const uint64_t v = j ? j->as_u64(key) : def;
    if (v == 0 || v > max) refuse(std::string("config.json: ") + key + " is missing or out of range");
    return static_cast<uint32_t>(v);
}
double cfg_num(const Json* c, const char* key, double def) {
    const Json* j = c ? c->get(key) : nullptr;
    if (!j) return def;
    if (j->kind != Json::Number || !std::isfinite(j->num)) refuse(std::string("config.json: ") + key + " must be a number");
    return j->num;
}
bool cfg_bool(const Json& c, const char* key, bool def) {
    const Json* j = c.get(key);
    return j ? (j->kind == Json::Bool && j->b) : def;
}
std::string cfg_str(const Json* c, const char* key, const char* def) {
    const Json* j = c ? c->get(key) : nullptr;
    return (j && j->kind == Json::String) ? j->str : def;
}

/* rs holds the scaling, or is null for none. */
std::vector<double> rope_frequencies(const Json& cfg, const Json* rs, double theta, uint32_t Hd, double& attention_scale) {
    attention_scale = 1.0;
    if (!(theta > 0.0)) refuse("config.json: rope_theta must be above 0");
    if (cfg_num(rs, "partial_rotary_factor", cfg_num(&cfg, "partial_rotary_factor", 1.0)) != 1.0) refuse("partial rotary embeddings aren't supported yet");
    const std::string type = cfg_str(rs, "rope_type", cfg_str(rs, "type", "default").c_str());

    std::vector<double> f(Hd / 2);
    for (uint32_t d = 0; d < Hd / 2; ++d) f[d] = std::pow(theta, -2.0 * d / Hd);
    if (type == "default") return f;
    const double factor = cfg_num(rs, "factor", 0.0);
    if (!(factor > 0.0)) refuse("config.json: rope factor is missing");
    if (type == "linear") {
        for (double& v : f) v /= factor;
        return f;
    }
    if (type == "llama3") {
        const double low = cfg_num(rs, "low_freq_factor", 0.0), high = cfg_num(rs, "high_freq_factor", 0.0);
        const double orig = cfg_num(rs, "original_max_position_embeddings", 0.0);
        if (!(low > 0.0) || !(high > low) || !(orig > 0.0)) refuse("config.json: llama3 rope settings are incomplete");
        const double two_pi = 2.0 * std::acos(-1.0);
        for (double& v : f) {
            const double wave = two_pi / v;
            if (wave > orig / low) v /= factor;
            else if (wave >= orig / high) {
                const double s = (orig / wave - low) / (high - low);
                v = (1.0 - s) * v / factor + s * v;
            }
        }
        return f;
    }
    if (type == "yarn") {
        /* transformers' _compute_yarn_parameters: ramp the inverse frequencies between beta_fast and beta_slow rotations per original context. */
        double orig = cfg_num(rs, "original_max_position_embeddings", cfg_num(&cfg, "original_max_position_embeddings", 0.0));
        if (!(orig > 0.0)) orig = cfg_num(&cfg, "max_position_embeddings", 0.0);
        if (!(orig > 0.0)) refuse("config.json: yarn rope needs original_max_position_embeddings or max_position_embeddings");
        double bfast = cfg_num(rs, "beta_fast", 0.0), bslow = cfg_num(rs, "beta_slow", 0.0);
        if (!(bfast > 0.0)) bfast = 32.0; /* transformers: get("beta_fast") or 32 */
        if (!(bslow > 0.0)) bslow = 1.0;
        const double two_pi = 2.0 * std::acos(-1.0);
        auto corr_dim = [&](double rotations) {
            return Hd * std::log(orig / (rotations * two_pi)) / (2.0 * std::log(theta));
        };
        const bool whole = cfg_bool(*rs, "truncate", true);
        const double low = std::max(whole ? std::floor(corr_dim(bfast)) : corr_dim(bfast), 0.0);
        double high = std::min(whole ? std::ceil(corr_dim(bslow)) : corr_dim(bslow), static_cast<double>(Hd - 1));
        if (high == low) high += 0.001;
        for (uint32_t d = 0; d < Hd / 2; ++d) {
            const double ramp = std::min(1.0, std::max(0.0, (static_cast<double>(d) - low) / (high - low)));
            f[d] = f[d] * (1.0 - ramp) + f[d] / factor * ramp;
        }
        /* cos and sin carry the attention factor too: 0.1 * mscale * log(factor) + 1 by default. */
        const Json* af = rs->get("attention_factor");
        if (af && af->kind == Json::Number) attention_scale = af->num;
        else {
            const double mscale = cfg_num(rs, "mscale", 0.0), mall = cfg_num(rs, "mscale_all_dim", 0.0);
            auto mget = [&](double m) { return factor <= 1.0 ? 1.0 : 1.0 + 0.1 * m * std::log(factor); };
            attention_scale = (mscale != 0.0 && mall != 0.0) ? mget(mscale) / mget(mall) : mget(1.0);
        }
        if (!std::isfinite(attention_scale)) refuse("config.json: yarn attention factor must be a finite number");
        return f;
    }
    refuse("rope type '" + type + "' isn't supported yet");
}

/* Per-layer attention window, 0 = the whole context. */
std::vector<uint32_t> layer_windows(const Json& cfg, const std::string& type, uint32_t L) {
    std::vector<uint32_t> w(L, 0);
    const Json* sw = cfg.get("sliding_window");
    const bool gemma3 = type == "gemma3_text";
    const uint64_t n = (sw && sw->kind == Json::Number) ? sw->as_u64("sliding_window") : (gemma3 && !sw) ? 4096 : 0;
    const uint32_t win = n > UINT32_MAX ? 0u : static_cast<uint32_t>(n);
    const bool qwen = type == "qwen2" || type == "qwen3";
    const bool qwen3_moe = type == "qwen3_moe"; /* its window covers every layer */
    if (qwen3_moe && !cfg_bool(cfg, "use_sliding_window", false)) return w;
    if (qwen && !cfg_bool(cfg, "use_sliding_window", false)) return w;
    if (const Json* lt = cfg.get("layer_types")) {
        if (lt->kind != Json::Array || lt->arr.size() != L) refuse("config.json: layer_types doesn't match the number of layers");
        for (uint32_t i = 0; i < L; ++i) {
            if (lt->arr[i].str == "sliding_attention") {
                if (win == 0) refuse("config.json: sliding_attention without a sliding_window");
                w[i] = win;
            } else if (lt->arr[i].str != "full_attention") refuse("layer type '" + lt->arr[i].str + "' isn't supported yet");
        }
        return w;
    }
    if (gemma3) { /* Without layer_types, every sixth layer sees the whole context. */
        const Json* sp = cfg.get("sliding_window_pattern");
        const uint64_t period = (sp && sp->kind == Json::Number) ? sp->as_u64("sliding_window_pattern") : 6;
        if (period == 0 || win == 0) refuse("config.json: sliding_window and sliding_window_pattern must be above 0");
        for (uint32_t i = 0; i < L; ++i) w[i] = (i + 1) % period ? win : 0;
    }
    if (type == "mistral" || qwen3_moe) w.assign(L, win);
    if (qwen) {
        const Json* mw = cfg.get("max_window_layers");
        const uint64_t first = mw ? mw->as_u64("max_window_layers") : 28;
        for (uint64_t i = first; i < L; ++i) w[i] = win;
    }
    return w;
}

} // namespace

void fill_rope_row(const std::vector<double>& inv_freq, uint32_t pos, float* out, double attention_scale) {
    for (size_t d = 0; d < inv_freq.size(); ++d) {
        const double a = pos * inv_freq[d];
        out[2 * d] = static_cast<float>(std::cos(a) * attention_scale);
        out[2 * d + 1] = static_cast<float>(std::sin(a) * attention_scale);
    }
}

void record_linear(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool, const Matrix& m,
                   const Buf& x, const Buf& y, uint32_t M, uint32_t x_row0, float y_scale) {
    for (const auto& p : m.parts) {
        const struct { uint32_t M, N, K, fmt, bits, gs, wpr, gpr, sb_fmt, y_stride, row0, x_row0; float y_scale; } pc{
            M, p.rows, m.K, m.fmt, m.bits, m.gs, m.wpr, m.gpr, m.sb_fmt, m.N, p.row0, x_row0, y_scale};
        /* Float weights have no scales: bind the weights again, the shader doesn't read them there. */
        const Buf& s = (m.fmt == FMT_AFFINE || m.fmt == FMT_FP8) ? p.s : p.w;
        const Buf& b = m.fmt == FMT_AFFINE ? p.b : p.w;
        ctx.dispatch(cb, pool, PIPE_LINEAR, {&x, &p.w, &s, &b, &y}, &pc, sizeof(pc), (p.rows + 63) / 64, M);
    }
    if (m.bias.buf) {
        ctx.compute_barrier(cb);
        const uint32_t pc[2] = {M, m.N};
        ctx.dispatch(cb, pool, PIPE_ADD_BIAS, {&y, &m.bias}, pc, sizeof(pc), (m.N + 63) / 64, M);
    }
}

DenseModel::DenseModel(const std::string& dir, uint32_t max_context, uint32_t max_slots) {
    try { load(dir, max_context, max_slots); } catch (...) { release(); throw; }
}
DenseModel::~DenseModel() {
    if (env_u64("BE_VULKAN_VERBOSE", 0)) {
        std::fprintf(stderr, "BloodEngine Vulkan: %llu steps recorded, %llu replayed\n",
                     static_cast<unsigned long long>(steps_recorded_), static_cast<unsigned long long>(steps_replayed_));
    }
    release();
}

void DenseModel::release() {
    for (auto& r : recorded_) { ctx_.free_cmd(r.second.cb); ctx_.free_pool(r.second.pool); }
    recorded_.clear();
    ctx_.free_cmd(cb_);
    ctx_.free_pool(pool_);
    auto free_matrix = [&](Matrix& m) {
        for (auto& p : m.parts) { ctx_.free(p.w); ctx_.free(p.s); ctx_.free(p.b); }
        m.parts.clear();
        ctx_.free(m.bias);
    };
    free_matrix(embed_);
    free_matrix(head_);
    for (Layer& l : layers_) {
        for (Buf* b : {&l.norm_attn, &l.norm_mlp, &l.norm_attn_out, &l.norm_mlp_out, &l.q_norm, &l.k_norm}) ctx_.free(*b);
        for (Matrix* m : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down, &l.router}) free_matrix(*m);
    }
    for (Slot& s : slots_) {
        for (Buf& b : s.k) ctx_.free(b);
        for (Buf& b : s.v) ctx_.free(b);
    }
    for (Buf* b : {&final_norm_, &rows_, &rope_, &rope_local_, &out_tok_, &logits_back_, &x_, &norm_, &q_, &k_, &v_, &qn_, &kn_,
                   &attn_, &o_, &gate_, &up_, &act_, &logits_, &router_, &expert_ids_, &expert_w_}) ctx_.free(*b);
}

Buf DenseModel::load_vector(TensorModel& st, const std::string& name, uint64_t n) {
    Tensor* t = st.find(name);
    if (!t) refuse("the model has no " + name);
    if (t->shape != std::vector<uint64_t>{n}) refuse(name + " has an unexpected shape");
    t->used = true;
    std::vector<float> v(n);
    if (t->dtype == "F32") std::memcpy(v.data(), t->data, n * 4);
    else if (t->dtype == "BF16" || t->dtype == "F16") {
        for (uint64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, t->data + 2 * i, 2);
            if (t->dtype == "BF16") {
                const uint32_t u = static_cast<uint32_t>(h) << 16;
                std::memcpy(&v[i], &u, 4);
            } else {
                const int e = (h >> 10) & 31, f = h & 1023;
                const float mag = e == 0 ? std::ldexp(static_cast<float>(f), -24)
                                : e == 31 ? (f ? NAN : INFINITY) : std::ldexp(static_cast<float>(f + 1024), e - 25);
                v[i] = (h & 0x8000) ? -mag : mag;
            }
        }
    } else refuse(name + ": type " + t->dtype + " isn't supported here");
    Buf b = ctx_.alloc(n * 4, Mem::Device, true);
    ctx_.upload(b, 0, v.data(), n * 4);
    return b;
}

namespace {

/* Where the rows of one stored matrix are, before any of them goes to the device. */
struct Source {
    Matrix m; /* the layout only, no parts */
    const uint8_t *w = nullptr, *s = nullptr, *b = nullptr;
    uint64_t w_row = 0, sb_row = 0;
    bool q8_0 = false; /* signed GGUF blocks are repacked into the established affine layout at upload */
    std::vector<uint8_t> one_scale; /* a per-tensor scale, copied for every row */
};

/* A stack of matrices, [experts][rows][columns], reads as one matrix with experts * rows rows. */
std::vector<uint64_t> flat_shape(const Tensor* t) {
    if (t->shape.size() != 3) return t->shape;
    if (t->shape[1] != 0 && t->shape[0] > UINT32_MAX / t->shape[1]) return {};
    return {t->shape[0] * t->shape[1], t->shape[2]};
}

Source describe(TensorModel& st, const std::string& base, uint64_t N, uint64_t K) {
    Tensor* w = st.find(base + ".weight");
    if (!w) refuse("the model has no " + base + ".weight");
    const std::vector<uint64_t> ws = flat_shape(w);
    if (ws.size() != 2 || ws[0] != N) refuse(base + ".weight has an unexpected shape");
    w->used = true;
    Source src;
    Matrix& m = src.m;
    m.N = static_cast<uint32_t>(N);
    m.K = static_cast<uint32_t>(K);
    Tensor* s = st.find(base + ".scales");
    Tensor* b = st.find(base + ".biases");
    if (s || b) {
        if (!s || !b || w->dtype != "U32") refuse(base + ": only affine weights with scales and biases are supported");
        const uint64_t W = ws[1];
        const std::vector<uint64_t> ss = flat_shape(s);
        if (ss.size() != 2 || ss[0] != N || s->shape != b->shape || s->dtype != b->dtype) refuse(base + ": scales and biases don't match");
        const uint64_t G = ss[1];
        if (G == 0 || K % G != 0 || W == 0 || (W * 32) % K != 0) refuse(base + ": weight and scales don't fit this layer's width");
        m.fmt = FMT_AFFINE;
        m.bits = static_cast<uint32_t>(std::min<uint64_t>(W * 32 / K, 99));
        if (m.bits < 2 || m.bits > 8 || m.bits == 7) refuse(base + ": " + std::to_string(m.bits) + "-bit affine weights aren't supported");
        m.gs = static_cast<uint32_t>(K / G);
        m.wpr = static_cast<uint32_t>(W);
        m.gpr = static_cast<uint32_t>(G);
        if (s->dtype == "BF16") m.sb_fmt = FMT_BF16;
        else if (s->dtype == "F16") m.sb_fmt = FMT_F16;
        else if (s->dtype == "F32") m.sb_fmt = FMT_F32;
        else refuse(base + ".scales: type " + s->dtype + " isn't supported");
        s->used = b->used = true;
        src.w_row = W * 4;
        src.sb_row = G * dtype_bytes(s->dtype);
        src.s = s->data;
        src.b = b->data;
    } else if (w->dtype == "F8_E4M3" || w->dtype == "F8_E5M2") {
        if (w->dtype != "F8_E4M3") refuse(base + ".weight: type " + w->dtype + " isn't supported yet");
        if (ws[1] != K) refuse(base + ".weight has an unexpected shape");
        Tensor* fs = st.find(base + ".weight_scale");
        if (!fs) fs = st.find(base + ".weight_scale_inv");
        if (!fs) refuse(base + ": F8_E4M3 weights need a " + base + ".weight_scale");
        if (fs->dtype == "F32") m.sb_fmt = FMT_F32;
        else if (fs->dtype == "BF16") m.sb_fmt = FMT_BF16;
        else if (fs->dtype == "F16") m.sb_fmt = FMT_F16;
        else refuse(base + ".weight_scale: type " + fs->dtype + " isn't supported yet");
        uint64_t count = 1;
        for (const uint64_t d : fs->shape) count *= d;
        /* One value is per tensor; [N], [N,1] or [1,N] is one scale per row. Anything else (e.g. [N/128, K/128]) is a block layout. */
        const uint64_t s0 = fs->shape.size() > 0 ? fs->shape[0] : 1, s1 = fs->shape.size() > 1 ? fs->shape[1] : 1;
        const bool per_tensor = count == 1;
        const bool per_row = fs->shape.size() <= 2 && ((s0 == N && s1 == 1) || (s0 == 1 && s1 == N));
        if (!per_tensor && !per_row) refuse(base + ".weight_scale: block FP8 scales aren't supported yet (one scale per tensor or per row is)");
        fs->used = true;
        m.fmt = FMT_FP8;
        m.gs = static_cast<uint32_t>(K);
        m.gpr = 1;
        src.w_row = K;
        src.sb_row = dtype_bytes(fs->dtype);
        if (per_row) src.s = fs->data;
        else {
            src.one_scale.resize(N * src.sb_row);
            for (uint64_t r = 0; r < N; ++r) std::memcpy(src.one_scale.data() + r * src.sb_row, fs->data, src.sb_row);
            src.s = src.one_scale.data();
        }
    } else if (w->dtype == "Q8_0") {
        if (ws[1] != K || K % 32u != 0u) refuse(base + ": Q8_0 needs complete 32-value blocks");
        src.q8_0 = true;
        m.fmt = FMT_AFFINE;
        m.bits = 8;
        m.gs = 32;
        m.wpr = static_cast<uint32_t>(K / 4);
        m.gpr = static_cast<uint32_t>(K / 32);
        m.sb_fmt = FMT_F32;
        src.w_row = K;
        src.sb_row = (K / 32) * sizeof(float);
    } else {
        if (ws[1] != K) refuse(base + ".weight has an unexpected shape");
        if (w->dtype == "BF16") m.fmt = FMT_BF16;
        else if (w->dtype == "F16") m.fmt = FMT_F16;
        else if (w->dtype == "F32") m.fmt = FMT_F32;
        else refuse(base + ".weight: type " + w->dtype + " isn't supported yet");
        src.w_row = K * dtype_bytes(w->dtype);
    }
    src.w = w->data;
    return src;
}

} // namespace

Matrix DenseModel::load_matrix(TensorModel& st, const std::string& base, uint64_t N, uint64_t K, bool need_bias) {
    return load_stack(st, {base}, N, K, need_bias);
}

/* One matrix made of equal ones below each other, as the experts of a layer are. */
Matrix DenseModel::load_stack(TensorModel& st, const std::vector<std::string>& bases, uint64_t N, uint64_t K, bool need_bias) {
    std::vector<Source> from;
    from.reserve(bases.size());
    for (const std::string& base : bases) {
        from.push_back(describe(st, base, N, K));
        const Matrix &a = from[0].m, &b = from.back().m;
        if (a.fmt != b.fmt || a.bits != b.bits || a.gs != b.gs || a.sb_fmt != b.sb_fmt) refuse(base + " has another format than " + bases[0]);
    }
    const uint64_t w_row = from[0].w_row, sb_row = from[0].sb_row, all = N * bases.size();
    if (all > UINT32_MAX) refuse(bases[0] + ": too many rows");
    Matrix m = from[0].m;
    m.N = static_cast<uint32_t>(all);
    const uint64_t per_part = std::min<uint64_t>(ctx_.max_buffer / std::max(w_row, sb_row), all);
    if (per_part == 0) refuse(bases[0] + ": one row is larger than this device's buffers");
    try {
        for (uint64_t r = 0; r < all; r += per_part) {
            const uint64_t n = std::min(per_part, all - r);
            m.parts.emplace_back();
            Matrix::Part& p = m.parts.back();
            p.row0 = static_cast<uint32_t>(r);
            p.rows = static_cast<uint32_t>(n);
            const bool scales = m.fmt == FMT_AFFINE || m.fmt == FMT_FP8;
            p.w = ctx_.alloc(n * w_row, Mem::Device, true);
            if (scales) p.s = ctx_.alloc(n * sb_row, Mem::Device, true);
            if (m.fmt == FMT_AFFINE) p.b = ctx_.alloc(n * sb_row, Mem::Device, true);
            for (uint64_t at = r; at < r + n;) {
                const Source& f = from[at / N];
                const uint64_t row = at % N, rows = std::min(N - row, r + n - at), to = at - r;
                if (f.q8_0) {
                    // Keep signed codes and their original half scale, not requantized weights.
                    // Repack bounded row batches; the original mapped file is never rewritten.
                    const uint64_t batch = std::min<uint64_t>(rows, std::max<uint64_t>(1, (8u << 20) / (w_row + 2 * sb_row)));
                    std::vector<uint8_t> codes(batch * w_row);
                    std::vector<float> scales_fp(batch * m.gpr), biases_fp(batch * m.gpr);
                    for (uint64_t j = 0; j < rows; j += batch) {
                        const uint64_t count = std::min(batch, rows - j);
                        for (uint64_t k = 0; k < count; ++k) {
                            repack_q8_row(f.w + (row + j + k) * m.gpr * 34u, m.K,
                                          codes.data() + k * w_row, scales_fp.data() + k * m.gpr, biases_fp.data() + k * m.gpr);
                        }
                        ctx_.upload(p.w, (to + j) * w_row, codes.data(), count * w_row);
                        ctx_.upload(p.s, (to + j) * sb_row, scales_fp.data(), count * sb_row);
                        ctx_.upload(p.b, (to + j) * sb_row, biases_fp.data(), count * sb_row);
                    }
                } else {
                    ctx_.upload(p.w, to * w_row, f.w + row * w_row, rows * w_row);
                    if (scales) ctx_.upload(p.s, to * sb_row, f.s + row * sb_row, rows * sb_row);
                    if (m.fmt == FMT_AFFINE) ctx_.upload(p.b, to * sb_row, f.b + row * sb_row, rows * sb_row);
                }
                at += rows;
            }
        }
        if (bases.size() == 1 && (need_bias || st.find(bases[0] + ".bias"))) m.bias = load_vector(st, bases[0] + ".bias", N);
    } catch (...) {
        for (auto& p : m.parts) { ctx_.free(p.w); ctx_.free(p.s); ctx_.free(p.b); }
        throw;
    }
    return m;
}

void DenseModel::load(const std::string& dir, uint32_t max_context, uint32_t max_slots) {
    std::unique_ptr<TensorModel> weights;
    Json root;
    std::string suffix = dir.size() >= 5 ? dir.substr(dir.size() - 5) : "";
    for (char& c : suffix) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    const bool gguf = suffix == ".gguf";
    if (gguf) {
        auto mapped = std::make_unique<GgufQ8Model>(dir);
        root = mapped->config();
        weights = std::move(mapped);
    } else {
        std::string text;
        if (!read_text_file(dir + "/config.json", text)) refuse("no config.json in " + dir);
        root = JsonParser::parse(text.data(), text.size());
    }
    std::string type = cfg_str(&root, "model_type", "");
    /* Gemma 3 with pictures keeps the text model's settings in text_config. Only the text model runs here. */
    const Json* inner = type == "gemma3" ? root.get("text_config") : nullptr;
    if (type == "gemma3" && (!inner || inner->kind != Json::Object)) refuse("config.json: gemma3 without a text_config");
    if (inner) type = "gemma3_text";
    const Json& cfg = inner ? *inner : root;
    const bool gemma3 = type == "gemma3_text", olmo2 = type == "olmo2", qwen3_moe = type == "qwen3_moe";
    if (type != "llama" && type != "mistral" && type != "qwen2" && type != "qwen3" && type != "granite" && !olmo2 && !gemma3 && !qwen3_moe) {
        refuse("model type '" + type + "' isn't supported on Vulkan yet (llama, mistral, qwen2, qwen3, qwen3_moe, olmo2, granite and gemma3 are)");
    }
    /* Most models normalize what goes into attention and the MLP, OLMo 2 what comes out, Gemma 3 both. */
    norm_in_ = !olmo2;
    norm_out_ = olmo2 || gemma3;
    qk_norm_whole_ = olmo2;
    norm_offset_ = gemma3 ? 1u : 0u;
    const std::string act = gemma3 ? cfg_str(&cfg, "hidden_activation", "gelu_pytorch_tanh") : cfg_str(&cfg, "hidden_act", "silu");
    gelu_ = gemma3 && act == "gelu_pytorch_tanh";
    if (!gelu_ && act != "silu" && act != "swish") refuse("activation '" + act + "' isn't supported yet");
    if (gemma3) {
        for (const char* key : {"attn_logit_softcapping", "final_logit_softcapping"}) {
            if (cfg_num(&cfg, key, 0.0) != 0.0) refuse(std::string(key) + " isn't supported yet");
        }
        if (cfg_bool(cfg, "use_bidirectional_attention", false)) refuse("bidirectional attention isn't supported");
    }
    for (const char* key : {"quantization", "quantization_config"}) {
        const Json* q = root.get(key) ? root.get(key) : cfg.get(key);
        if (const std::string mode = cfg_str(q, "mode", "affine"); mode != "affine") refuse("quantization mode '" + mode + "' isn't supported yet");
        if (const std::string method = cfg_str(q, "quant_method", ""); !method.empty() && method != "fp8") refuse("quantization method '" + method + "' isn't supported yet");
    }

    /* Published Gemma 3 configs leave out what equals transformers' defaults; 0 means the key has to be there. */
    H_ = cfg_u32(cfg, "hidden_size", gemma3 ? 2304 : 0, 1u << 20);
    L_ = cfg_u32(cfg, "num_hidden_layers", gemma3 ? 26 : 0, 4096);
    Hq_ = cfg_u32(cfg, "num_attention_heads", gemma3 ? 8 : 0, 4096);
    Hkv_ = cfg_u32(cfg, "num_key_value_heads", gemma3 ? 4 : Hq_, Hq_);
    Hd_ = cfg_u32(cfg, "head_dim", gemma3 ? 256 : H_ / Hq_, 512);
    inter_ = cfg_u32(cfg, "intermediate_size", gemma3 ? 9216 : 0, 1u << 22);
    V_ = cfg_u32(cfg, "vocab_size", gemma3 ? 262208 : 0, 1u << 24);
    std::vector<bool> expert_layer(L_, false);
    const char* count_key = cfg.get("num_experts") ? "num_experts" : "num_local_experts"; /* newer transformers write the second */
    const Json* ne = cfg.get(count_key);
    if (qwen3_moe && (!ne || ne->as_u64(count_key) > 0)) {
        experts_ = cfg_u32(cfg, count_key, 128, 4096);
        chosen_ = cfg_u32(cfg, "num_experts_per_tok", 8, experts_);
        expert_inter_ = cfg_u32(cfg, "moe_intermediate_size", 768, 1u << 22);
        expert_norm_ = cfg_bool(cfg, "norm_topk_prob", false);
        const uint32_t every = cfg_u32(cfg, "decoder_sparse_step", 1, UINT32_MAX);
        for (uint32_t i = 0; i < L_; ++i) expert_layer[i] = (i + 1) % every == 0;
        if (const Json* plain = cfg.get("mlp_only_layers"); plain && plain->kind == Json::Array) {
            for (const Json& v : plain->arr) if (const uint64_t i = v.as_u64("mlp_only_layers"); i < L_) expert_layer[i] = false;
        }
    }
    if (Hq_ % Hkv_ != 0) refuse("config.json: attention heads don't divide into key/value heads");
    if (Hd_ % 2 != 0) refuse("config.json: head_dim must be even");
    eps_ = static_cast<float>(cfg_num(&cfg, "rms_norm_eps", olmo2 ? 1e-5 : 1e-6));
    attn_scale_ = static_cast<float>(1.0 / std::sqrt(static_cast<double>(Hd_)));
    if (type == "granite") {
        /* Four plain factors. attention_multiplier replaces 1/sqrt(head_dim); missing keys are 1, as in transformers. */
        const double logits_div = cfg_num(&cfg, "logits_scaling", 1.0);
        if (!(logits_div > 0.0)) refuse("config.json: logits_scaling must be above 0");
        emb_scale_ = static_cast<float>(cfg_num(&cfg, "embedding_multiplier", 1.0));
        resid_scale_ = static_cast<float>(cfg_num(&cfg, "residual_multiplier", 1.0));
        attn_scale_ = static_cast<float>(cfg_num(&cfg, "attention_multiplier", 1.0));
        logit_scale_ = static_cast<float>(1.0 / logits_div);
    }
    if (gemma3) {
        const double scalar = cfg_num(&cfg, "query_pre_attn_scalar", 256.0);
        if (!(scalar > 0.0)) refuse("config.json: query_pre_attn_scalar must be above 0");
        attn_scale_ = static_cast<float>(1.0 / std::sqrt(scalar));
        emb_scale_ = static_cast<float>(std::sqrt(static_cast<double>(H_)));
    }
    /* Newer configs hold everything in rope_parameters; older ones use rope_theta and rope_scaling. */
    const Json* rp = cfg.get("rope_parameters");
    const Json* rs = rp ? rp : cfg.get("rope_scaling");
    double theta = cfg_num(rp, "rope_theta", cfg_num(&cfg, "rope_theta", gemma3 ? 1000000.0 : 10000.0));
    if (gemma3) {
        /* Sliding layers turn with their own frequencies, and the scaling is for the others only. */
        const Json* local = rp ? rp->get("sliding_attention") : nullptr;
        if (rp && rp->get("full_attention")) rs = rp->get("full_attention");
        theta = cfg_num(rs, "rope_theta", theta);
        const double local_theta = cfg_num(local, "rope_theta", cfg_num(&cfg, "rope_local_base_freq", 10000.0));
        inv_freq_local_ = rope_frequencies(cfg, local, local_theta, Hd_, rope_local_scale_);
    }
    inv_freq_ = rope_frequencies(cfg, rs, theta, Hd_, rope_scale_);
    const std::vector<uint32_t> windows = layer_windows(cfg, type, L_);
    if (!weights) weights = std::make_unique<SafetensorsModel>(dir);
    TensorModel& st = *weights;

    kv_fp16_ = env_u64("BE_VULKAN_KV_FP16", 0) != 0;

    /* Context: what was asked for, or up to 8,192 tokens, and never more than one cache buffer can hold. */
    const uint64_t kv_row = static_cast<uint64_t>(Hkv_) * Hd_ * (kv_fp16_ ? 2 : 4);
    const uint32_t trained = cfg_u32(cfg, "max_position_embeddings", 8192, UINT32_MAX);
    const uint64_t asked = max_context ? max_context : std::min<uint32_t>(trained, 8192);
    const uint64_t fits = ctx_.max_buffer / kv_row;
    max_seq_ = static_cast<uint32_t>(std::min<uint64_t>({asked, fits, 1u << 24}));
    if (max_seq_ == 0) refuse("this device's buffers are too small for the chat memory");
    if (max_context && max_seq_ < max_context) {
        std::fprintf(stderr, "BloodEngine Vulkan: context is %u tokens, not %u: a chat-memory buffer can't be larger on this device\n", max_seq_, max_context);
    }

    cap_ = static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(env_u64("BE_PREFILL_CHUNK", 256), 1), 4096));
    /* Vulkan promises 65,535 workgroups and the scratch of one step has to fit in a buffer. */
    const uint64_t out_width = static_cast<uint64_t>(H_) * std::max(chosen_, 1u); /* one row per chosen expert */
    const uint64_t mlp_width = std::max<uint64_t>(inter_, static_cast<uint64_t>(expert_inter_) * chosen_);
    const uint64_t widest = std::max<uint64_t>({out_width, mlp_width, static_cast<uint64_t>(Hq_) * Hd_, experts_});
    const uint64_t most = std::min<uint64_t>({65535u / std::max(Hq_, chosen_), 65535u * 256u / widest, ctx_.max_buffer / (widest * 4)});
    /* One step takes a row and a full set of logits per chat, so the same limits hold for the chats. */
    const uint64_t chats = std::min<uint64_t>({std::max(max_slots, 1u), 64u, most, ctx_.max_buffer / (static_cast<uint64_t>(V_) * 4)});
    slots_.resize(std::max<uint64_t>(chats, 1));
    if (slots_.size() < max_slots) {
        std::fprintf(stderr, "BloodEngine Vulkan: room for %zu chats at once, not %u\n", slots_.size(), max_slots);
    }
    cap_ = static_cast<uint32_t>(std::max<uint64_t>(std::min<uint64_t>(cap_, most), slots_.size()));
    replay_ = env_u64("BE_VULKAN_REPLAY", 1) != 0;

    /* Scratch first, so that it gets the card's own memory when the weights don't all fit. */
    const uint64_t R = cap_, outs = slots_.size();
    rows_ = ctx_.alloc(R * 16, Mem::Upload);
    rope_ = ctx_.alloc(R * (Hd_ / 2) * 8, Mem::Upload);
    if (gemma3) rope_local_ = ctx_.alloc(R * (Hd_ / 2) * 8, Mem::Upload);
    out_tok_ = ctx_.alloc(outs * 4, Mem::Readback);
    logits_back_ = ctx_.alloc(outs * V_ * 4, Mem::Readback);
    logits_ = ctx_.alloc(outs * V_ * 4, Mem::Device);
    for (Buf* b : {&x_, &norm_}) *b = ctx_.alloc(R * H_ * 4, Mem::Device);
    o_ = ctx_.alloc(R * out_width * 4, Mem::Device);
    for (Buf* b : {&q_, &attn_}) *b = ctx_.alloc(R * Hq_ * Hd_ * 4, Mem::Device);
    for (Buf* b : {&k_, &v_}) *b = ctx_.alloc(R * Hkv_ * Hd_ * 4, Mem::Device);
    for (Buf* b : {&gate_, &up_, &act_}) *b = ctx_.alloc(R * mlp_width * 4, Mem::Device);
    if (experts_) {
        router_ = ctx_.alloc(R * experts_ * 4, Mem::Device);
        for (Buf* b : {&expert_ids_, &expert_w_}) *b = ctx_.alloc(R * chosen_ * 4, Mem::Device);
    }
    const bool qk_norm = type == "qwen3" || qwen3_moe || olmo2 || gemma3;
    if (qk_norm) {
        qn_ = ctx_.alloc(R * Hq_ * Hd_ * 4, Mem::Device);
        kn_ = ctx_.alloc(R * Hkv_ * Hd_ * 4, Mem::Device);
    }

    /* A Gemma 3 file with pictures puts a name in front of the text model's tensors; older and newer files differ. */
    std::string front = "model.", head = "lm_head";
    if (inner && st.find("language_model.model.embed_tokens.weight")) { front = "language_model.model."; head = "language_model.lm_head"; }
    else if (inner && st.find("model.language_model.embed_tokens.weight")) front = "model.language_model.";
    embed_ = load_matrix(st, front + "embed_tokens", V_, H_, false);
    final_norm_ = load_vector(st, front + "norm.weight", H_);
    tied_ = cfg_bool(cfg, "tie_word_embeddings", gemma3) || !st.find(head + ".weight");
    if (!tied_) head_ = load_matrix(st, head, V_, H_, false);

    const bool attn_bias = cfg_bool(cfg, "attention_bias", false);
    const bool qkv_bias = type == "qwen2" || attn_bias;
    const bool mlp_bias = cfg_bool(cfg, "mlp_bias", false);
    layers_.resize(L_);
    sets_fixed_ = static_cast<uint32_t>(embed_.parts.size() + (tied_ ? embed_ : head_).parts.size()) + 8;
    for (uint32_t i = 0; i < L_; ++i) {
        const std::string p = front + "layers." + std::to_string(i) + ".";
        Layer& l = layers_[i];
        l.window = windows[i];
        const uint64_t Q = static_cast<uint64_t>(Hq_) * Hd_, KV = static_cast<uint64_t>(Hkv_) * Hd_;
        if (norm_in_) {
            l.norm_attn = load_vector(st, p + "input_layernorm.weight", H_);
            l.norm_mlp = load_vector(st, p + (gemma3 ? "pre_feedforward_layernorm.weight" : "post_attention_layernorm.weight"), H_);
        }
        if (norm_out_) {
            l.norm_attn_out = load_vector(st, p + "post_attention_layernorm.weight", H_);
            l.norm_mlp_out = load_vector(st, p + "post_feedforward_layernorm.weight", H_);
        }
        if (qk_norm) {
            l.q_norm = load_vector(st, p + "self_attn.q_norm.weight", qk_norm_whole_ ? Q : Hd_);
            l.k_norm = load_vector(st, p + "self_attn.k_norm.weight", qk_norm_whole_ ? KV : Hd_);
        }
        l.q = load_matrix(st, p + "self_attn.q_proj", Q, H_, qkv_bias);
        l.k = load_matrix(st, p + "self_attn.k_proj", KV, H_, qkv_bias);
        l.v = load_matrix(st, p + "self_attn.v_proj", KV, H_, qkv_bias);
        l.o = load_matrix(st, p + "self_attn.o_proj", H_, Q, attn_bias);
        if (expert_layer[i]) {
            l.router = load_matrix(st, p + "mlp.gate", experts_, H_, false);
            /* One tensor per expert as Qwen has it, or all of them stacked as MLX writes it. */
            const bool stacked = st.find(p + "mlp.switch_mlp.gate_proj.weight") != nullptr;
            auto load_experts = [&](const char* name, uint64_t rows, uint64_t columns) {
                if (stacked) return load_matrix(st, p + "mlp.switch_mlp." + name, rows * experts_, columns, false);
                std::vector<std::string> each;
                for (uint32_t e = 0; e < experts_; ++e) each.push_back(p + "mlp.experts." + std::to_string(e) + "." + name);
                return load_stack(st, each, rows, columns, false);
            };
            l.gate = load_experts("gate_proj", expert_inter_, H_);
            l.up = load_experts("up_proj", expert_inter_, H_);
            l.down = load_experts("down_proj", H_, expert_inter_);
            sets_fixed_ += static_cast<uint32_t>(l.router.parts.size()) + 1;
        } else {
            l.gate = load_matrix(st, p + "mlp.gate_proj", inter_, H_, mlp_bias);
            l.up = load_matrix(st, p + "mlp.up_proj", inter_, H_, mlp_bias);
            l.down = load_matrix(st, p + "mlp.down_proj", H_, inter_, mlp_bias);
        }
        sets_fixed_ += 9; /* up to 6 norms, the activation and 2 additions */
        for (const Matrix* m : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down}) sets_fixed_ += static_cast<uint32_t>(m->parts.size()) + 1;
    }
    for (const auto& kv : st.all()) {
        const std::string& n = kv.first;
        /* An activation scale is for 8-bit inputs; inputs stay FP32 here, so it is not applied to the weights. */
        const bool harmless = (n.size() > 19 && n.compare(n.size() - 19, 19, "rotary_emb.inv_freq") == 0) ||
                              (n.size() > 12 && n.compare(n.size() - 12, 12, ".input_scale") == 0);
        const bool picture = inner && (n.find("vision_tower.") != std::string::npos || n.find("multi_modal_projector.") != std::string::npos);
        if (!kv.second.used && !harmless && !picture && !(tied_ && n.compare(0, head.size() + 1, head + ".") == 0)) {
            refuse("the model holds " + n + ", which this engine doesn't know how to use");
        }
    }

    cb_ = ctx_.new_cmd();
    std::fprintf(stderr, "BloodEngine Vulkan: %s, %s on %.*s, context %u, %s chat memory, %.2f GiB in device memory%s\n",
                 type.c_str(), gguf ? "GGUF Q8_0 (affine repack)" : layers_[0].q.fmt == FMT_AFFINE ? (std::to_string(layers_[0].q.bits) + "-bit affine").c_str()
                     : layers_[0].q.fmt == FMT_BF16 ? "BF16" : layers_[0].q.fmt == FMT_F16 ? "FP16" : layers_[0].q.fmt == FMT_FP8 ? "FP8" : "FP32",
                 static_cast<int>(ctx_.info.name_len), reinterpret_cast<const char*>(ctx_.info.name), max_seq_,
                 kv_fp16_ ? "FP16" : "FP32",
                 static_cast<double>(ctx_.device_bytes) / (1u << 30),
                 ctx_.host_bytes > (64u << 20) + 2 * logits_.size + rope_.size ? ", the rest in system memory (slower)" : "");
}

void DenseModel::open_slot(uint32_t slot) {
    Slot& s = slots_.at(slot);
    if (!s.k.empty()) return;
    const uint64_t bytes = static_cast<uint64_t>(max_seq_) * Hkv_ * Hd_ * (kv_fp16_ ? 2 : 4);
    Slot n;
    try {
        for (uint32_t i = 0; i < L_; ++i) {
            n.k.push_back(ctx_.alloc(bytes, Mem::Device));
            n.v.push_back(ctx_.alloc(bytes, Mem::Device));
        }
    } catch (...) {
        for (Buf& b : n.k) ctx_.free(b);
        for (Buf& b : n.v) ctx_.free(b);
        throw;
    }
    s = std::move(n);
    kv_bytes_ += 2 * bytes * L_;
}

void DenseModel::norm(VkCommandBuffer cb, VkDescriptorPool pool, const Buf& x, const Buf& w, const Buf& y, uint32_t M, uint32_t D, uint32_t x_row0) {
    const struct { uint32_t M, D, unit_offset; float eps; uint32_t x_row0; } pc{M, D, norm_offset_, eps_, x_row0};
    ctx_.dispatch(cb, pool, PIPE_RMSNORM, {&x, &w, &y}, &pc, sizeof(pc), M);
}

void DenseModel::record_front(VkCommandBuffer cb, VkDescriptorPool pool, uint32_t M) {
    for (const auto& p : embed_.parts) {
        const Matrix& m = embed_;
        const struct { uint32_t M, N, K, fmt, bits, gs, wpr, gpr, sb_fmt, row0; float emb_scale; } pc{
            M, p.rows, m.K, m.fmt, m.bits, m.gs, m.wpr, m.gpr, m.sb_fmt, p.row0, emb_scale_};
        const Buf& s = (m.fmt == FMT_AFFINE || m.fmt == FMT_FP8) ? p.s : p.w;
        const Buf& b = m.fmt == FMT_AFFINE ? p.b : p.w;
        ctx_.dispatch(cb, pool, PIPE_EMBED, {&rows_, &p.w, &s, &b, &x_}, &pc, sizeof(pc), (H_ + 63) / 64, M);
    }
    ctx_.compute_barrier(cb);
}

void DenseModel::record_layer(VkCommandBuffer cb, VkDescriptorPool pool, uint32_t li, uint32_t M, const Group* g, uint32_t ng) {
    const Layer& l = layers_[li];
    const uint32_t count = M * H_, mlp_count = M * inter_;
    const struct { uint32_t count; float mult; } res{count, resid_scale_};
    if (norm_in_) {
        norm(cb, pool, x_, l.norm_attn, norm_, M, H_);
        ctx_.compute_barrier(cb);
    }
    const Buf& in = norm_in_ ? norm_ : x_;
    const Buf& out = norm_out_ ? norm_ : o_;
    record_linear(ctx_, cb, pool, l.q, in, q_, M, 0);
    record_linear(ctx_, cb, pool, l.k, in, k_, M, 0);
    record_linear(ctx_, cb, pool, l.v, in, v_, M, 0);
    ctx_.compute_barrier(cb);
    const Buf* q = &q_;
    const Buf* k = &k_;
    if (l.q_norm.buf) {
        /* OLMo 2 normalizes the whole Q and K projection, Qwen3 and Gemma 3 every head on its own. */
        if (qk_norm_whole_) {
            norm(cb, pool, q_, l.q_norm, qn_, M, Hq_ * Hd_);
            norm(cb, pool, k_, l.k_norm, kn_, M, Hkv_ * Hd_);
        } else {
            norm(cb, pool, q_, l.q_norm, qn_, M * Hq_, Hd_);
            norm(cb, pool, k_, l.k_norm, kn_, M * Hkv_, Hd_);
        }
        ctx_.compute_barrier(cb);
        q = &qn_;
        k = &kn_;
    }
    for (uint32_t i = 0; i < ng; ++i) {
        const Slot& s = slots_[g[i].slot];
        const uint32_t pc[5] = {g[i].rows, g[i].row0, Hq_, Hkv_, Hd_};
        ctx_.dispatch(cb, pool, kv_fp16_ ? PIPE_ROPE_KV_F16 : PIPE_ROPE_KV, {q, k, &v_, &s.k[li], &s.v[li], &rows_, l.window && rope_local_.buf ? &rope_local_ : &rope_}, pc, sizeof(pc), Hq_ + Hkv_, g[i].rows);
    }
    ctx_.compute_barrier(cb);
    for (uint32_t i = 0; i < ng; ++i) {
        const Slot& s = slots_[g[i].slot];
        const struct { uint32_t M, row0, Hq, Hkv, Hd, window; float scale; } pc{
            g[i].rows, g[i].row0, Hq_, Hkv_, Hd_, l.window, attn_scale_};
        ctx_.dispatch(cb, pool, kv_fp16_ ? PIPE_SDPA_F16 : PIPE_SDPA, {q, &s.k[li], &s.v[li], &attn_, &rows_}, &pc, sizeof(pc), Hq_, g[i].rows);
    }
    ctx_.compute_barrier(cb);
    record_linear(ctx_, cb, pool, l.o, attn_, o_, M, 0);
    ctx_.compute_barrier(cb);
    if (norm_out_) {
        norm(cb, pool, o_, l.norm_attn_out, norm_, M, H_);
        ctx_.compute_barrier(cb);
    }
    ctx_.dispatch(cb, pool, PIPE_RESIDUAL_ADD, {&x_, &out}, &res, sizeof(res), (count + 255) / 256);
    ctx_.compute_barrier(cb);

    if (norm_in_) {
        norm(cb, pool, x_, l.norm_mlp, norm_, M, H_);
        ctx_.compute_barrier(cb);
    }
    if (!l.router.parts.empty()) {
        record_experts(cb, pool, l, M);
        return;
    }
    record_linear(ctx_, cb, pool, l.gate, in, gate_, M, 0);
    record_linear(ctx_, cb, pool, l.up, in, up_, M, 0);
    ctx_.compute_barrier(cb);
    ctx_.dispatch(cb, pool, gelu_ ? PIPE_GEGLU : PIPE_SWIGLU, {&gate_, &up_, &act_}, &mlp_count, 4, (mlp_count + 255) / 256);
    ctx_.compute_barrier(cb);
    record_linear(ctx_, cb, pool, l.down, act_, o_, M, 0);
    ctx_.compute_barrier(cb);
    if (norm_out_) {
        norm(cb, pool, o_, l.norm_mlp_out, norm_, M, H_);
        ctx_.compute_barrier(cb);
    }
    ctx_.dispatch(cb, pool, PIPE_RESIDUAL_ADD, {&x_, &out}, &res, sizeof(res), (count + 255) / 256);
    ctx_.compute_barrier(cb);
}

/* Each row goes through its chosen experts only. Which ones they are stays on the device, so a recorded step
 * serves every token. Row m's choice s is row m * chosen_ + s of gate_, up_, act_ and o_. */
void DenseModel::record_experts(VkCommandBuffer cb, VkDescriptorPool pool, const Layer& l, uint32_t M) {
    auto through = [&](const Matrix& m, const Buf& x, const Buf& y, uint32_t rows, bool x_per_choice) {
        for (const auto& p : m.parts) {
            const uint32_t pc[13] = {M * chosen_, p.rows, m.K, m.fmt, m.bits, m.gs, m.wpr, m.gpr, m.sb_fmt, rows, p.row0, chosen_, x_per_choice ? 1u : 0u};
            const Buf& s = (m.fmt == FMT_AFFINE || m.fmt == FMT_FP8) ? p.s : p.w;
            const Buf& b = m.fmt == FMT_AFFINE ? p.b : p.w;
            ctx_.dispatch(cb, pool, PIPE_EXPERT_LINEAR, {&x, &p.w, &s, &b, &y, &expert_ids_}, pc, sizeof(pc), (rows + 63) / 64, M * chosen_);
        }
    };
    record_linear(ctx_, cb, pool, l.router, norm_, router_, M, 0);
    ctx_.compute_barrier(cb);
    const uint32_t choose[4] = {M, experts_, chosen_, expert_norm_ ? 1u : 0u};
    ctx_.dispatch(cb, pool, PIPE_EXPERT_CHOOSE, {&router_, &expert_ids_, &expert_w_}, choose, sizeof(choose), M);
    ctx_.compute_barrier(cb);
    through(l.gate, norm_, gate_, expert_inter_, false);
    through(l.up, norm_, up_, expert_inter_, false);
    ctx_.compute_barrier(cb);
    const uint32_t mlp_count = M * chosen_ * expert_inter_;
    ctx_.dispatch(cb, pool, PIPE_SWIGLU, {&gate_, &up_, &act_}, &mlp_count, 4, (mlp_count + 255) / 256);
    ctx_.compute_barrier(cb);
    through(l.down, act_, o_, H_, true);
    ctx_.compute_barrier(cb);
    const uint32_t add[3] = {M * H_, H_, chosen_};
    ctx_.dispatch(cb, pool, PIPE_EXPERT_ADD, {&x_, &o_, &expert_w_}, add, sizeof(add), (M * H_ + 255) / 256);
    ctx_.compute_barrier(cb);
}

void DenseModel::record_back(VkCommandBuffer cb, VkDescriptorPool pool, uint32_t M, uint32_t outputs, bool want_logits) {
    norm(cb, pool, x_, final_norm_, norm_, outputs, H_, M - outputs);
    ctx_.compute_barrier(cb);
    record_linear(ctx_, cb, pool, tied_ ? embed_ : head_, norm_, logits_, outputs, 0, logit_scale_);
    ctx_.barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    const uint32_t pc[2] = {V_, outputs};
    ctx_.dispatch(cb, pool, PIPE_ARGMAX, {&logits_, &out_tok_}, pc, sizeof(pc), outputs);
    if (want_logits) ctx_.copy(cb, logits_, logits_back_, static_cast<uint64_t>(outputs) * V_ * 4);
    /* Waiting for a fence alone doesn't make shader writes visible to the CPU. */
    ctx_.barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

void DenseModel::step(const int32_t* tokens, const uint32_t* positions, uint32_t M,
                      const Group* groups, uint32_t ng, uint32_t outputs, bool want_logits) {
    if (M == 0 || M > cap_ || outputs > M || outputs > slots_.size() || ng == 0) throw std::logic_error("bad step size");
    for (uint32_t i = 0; i < ng; ++i) open_slot(groups[i].slot);
    const uint32_t half = Hd_ / 2;
    for (uint32_t m = 0; m < M; ++m) {
        if (tokens[m] < 0 || static_cast<uint32_t>(tokens[m]) >= V_ || positions[m] >= max_seq_) throw std::logic_error("token or position out of range");
        const uint32_t r[4] = {static_cast<uint32_t>(tokens[m]), positions[m], 0, 0};
        std::memcpy(rows_.mapped + 16u * m, r, 16);
        fill_rope_row(inv_freq_, positions[m], reinterpret_cast<float*>(rope_.mapped) + static_cast<size_t>(m) * half * 2, rope_scale_);
        if (rope_local_.buf) fill_rope_row(inv_freq_local_, positions[m], reinterpret_cast<float*>(rope_local_.mapped) + static_cast<size_t>(m) * half * 2, rope_local_scale_);
    }

    const uint32_t sets = sets_fixed_ + 2 * ng * L_;
    if (M == 1 && outputs == 1 && replay_) {
        /* Token, position and rotation come from buffers, so one recording serves every later step. */
        Recorded& r = recorded_[groups[0].slot * 2 + (want_logits ? 1 : 0)];
        if (!r.cb) {
            Recorded n;
            try {
                n.pool = ctx_.new_pool(sets);
                n.cb = ctx_.new_cmd();
                ctx_.begin(n.cb, false);
                record_front(n.cb, n.pool, 1);
                for (uint32_t i = 0; i < L_; ++i) record_layer(n.cb, n.pool, i, 1, groups, 1);
                record_back(n.cb, n.pool, 1, 1, want_logits);
                ctx_.end(n.cb);
            } catch (...) { ctx_.free_cmd(n.cb); ctx_.free_pool(n.pool); throw; }
            r = n;
            ++steps_recorded_;
        } else ++steps_replayed_;
        ctx_.submit_wait(r.cb);
        return;
    }

    if (sets > pool_sets_) {
        ctx_.free_pool(pool_);
        pool_sets_ = 0;
        pool_ = ctx_.new_pool(sets);
        pool_sets_ = sets;
    } else ctx_.reset_pool(pool_);
    ++steps_recorded_;
    /* One submission per layer when many rows run: a long one can trip a driver's or desktop's time limit. */
    const bool split = M > 1;
    ctx_.begin(cb_, true);
    record_front(cb_, pool_, M);
    for (uint32_t i = 0; i < L_; ++i) {
        record_layer(cb_, pool_, i, M, groups, ng);
        if (split) { ctx_.end_submit_wait(cb_); ctx_.begin(cb_, true); }
    }
    if (outputs) record_back(cb_, pool_, M, outputs, want_logits);
    ctx_.end_submit_wait(cb_);
}

} // namespace bloodengine::vulkan

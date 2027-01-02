/*
 * weights.cpp — reads weight matrices from a mapped model file into device memory and multiplies by them.
 *
 * Licensed under the MIT License.
 */
#include "weights.h"
#include "gguf_dense_model.h"
#include "gguf_moe_model.h"

#include <cmath>

namespace bloodengine::vulkan {

void refuse(const std::string& m) { throw std::invalid_argument(m); }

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

namespace {

/* linear_wide.comp reads weights and inputs 16 bytes at a time, so its rows and groups have to fill them. */
bool wide_reads(const Matrix& m) {
    static const bool on = env_u64("BE_VULKAN_PLAIN", 0) == 0;
    return on && ((m.fmt == FMT_BF16 && m.K % 8 == 0) || (m.fmt == FMT_AFFINE && m.bits == 4 && m.gs % 32 == 0));
}

static bool expert_splitk_ok(const Context& ctx, const Matrix& m, uint32_t rows) {
    static const bool on = env_u64("BE_VULKAN_PLAIN", 0) == 0 && env_u64("BE_VULKAN_EXPERT_SPLITK", 1) != 0;
    if (!on) return false;
    const uint32_t gx = (rows + 3u) / 4u;
    if (gx > ctx.max_groups_x()) return false;
    if ((m.fmt == FMT_BF16 || m.fmt == FMT_F16) && m.K % 8 == 0) return true;
    if (m.fmt == FMT_AFFINE && m.K % m.gs == 0) {
        if (m.bits == 4 && m.gs >= 32 && m.gs % 32 == 0) return true;
        if (m.bits == 8 && m.gs >= 16 && m.gs % 16 == 0) return true;
    }
    return false;
}

bool splitk_reads(const Matrix& m) {
    static const bool on = env_u64("BE_VULKAN_PLAIN", 0) == 0 && env_u64("BE_VULKAN_SPLITK", 1) != 0;
    if (!on) return false;
    if ((m.fmt == FMT_BF16 || m.fmt == FMT_F16) && m.K % 8 == 0) return true;
    if (m.fmt == FMT_AFFINE && m.gs > 0 && m.K % m.gs == 0) {
        if (m.bits == 4 && m.gs >= 32 && m.gs % 32 == 0) return true;
        if (m.bits == 6 && m.gs >= 16 && m.gs % 16 == 0 && m.K % 64 == 0) return true;
        if (m.bits == 8 && m.gs >= 16 && m.gs % 16 == 0) return true;
    }
    return false;
}

bool coopmat_reads(const Context& ctx, const Matrix& m, uint32_t M) {
    static const bool on = env_u64("BE_VULKAN_PLAIN", 0) == 0 && env_u64("BE_VULKAN_COOPMAT", 0) != 0;
    static const uint32_t min_m = static_cast<uint32_t>(env_u64("BE_VULKAN_COOPMAT_MIN_M", 16));
    if (!on || !ctx.coopmat_ready || M < min_m || (m.K % 32u) != 0u) return false;
    if (m.fmt == FMT_BF16 || m.fmt == FMT_F16) return true;
    if (m.fmt == FMT_AFFINE && m.gs > 0 && (m.K % m.gs) == 0u) {
        if (m.bits == 4 && m.gs >= 32 && (m.gs % 32u) == 0u) return true;
        if (m.bits == 6 && m.gs >= 16 && (m.gs % 16u) == 0u && (m.K % 64u) == 0u) return true;
        if (m.bits == 8 && m.gs >= 16 && (m.gs % 16u) == 0u) return true;
    }
    return false;
}

} // namespace

void record_linear(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool, const Matrix& m,
                   const Buf& x, const Buf& y, uint32_t M, uint32_t x_row0, float y_scale) {
    const bool use_cm = coopmat_reads(ctx, m, M);
    const bool wide = wide_reads(m);
    const bool splitk = splitk_reads(m);
    for (const auto& p : m.parts) {
        const struct { uint32_t M, N, K, fmt, bits, gs, wpr, gpr, sb_fmt, y_stride, row0, x_row0; float y_scale; } pc{
            M, p.rows, m.K, m.fmt, m.bits, m.gs, m.wpr, m.gpr, m.sb_fmt, m.N, p.row0, x_row0, y_scale};
        /* Float weights have no scales: bind the weights again, the shader doesn't read them there. */
        const Buf& s = (m.fmt == FMT_AFFINE || m.fmt == FMT_FP8) ? p.s : p.w;
        const Buf& b = m.fmt == FMT_AFFINE ? p.b : p.w;
        const uint32_t gx_cm = (p.rows + 63u) / 64u;
        const uint32_t gx_sk = (p.rows + 3u) / 4u;
        if (use_cm && gx_cm <= ctx.max_groups_x()) {
            ctx.dispatch(cb, pool, PIPE_LINEAR_COOPMAT, {&x, &p.w, &s, &b, &y}, &pc, sizeof(pc), gx_cm, (M + 63u) / 64u);
        } else if (splitk && gx_sk <= ctx.max_groups_x()) {
            ctx.dispatch(cb, pool, PIPE_LINEAR_SPLITK, {&x, &p.w, &s, &b, &y}, &pc, sizeof(pc), gx_sk, (M + 3u) / 4u);
        } else {
            ctx.dispatch(cb, pool, wide ? PIPE_LINEAR_WIDE : PIPE_LINEAR, {&x, &p.w, &s, &b, &y}, &pc, sizeof(pc), (p.rows + 63) / 64, M);
        }
    }
    if (m.bias.buf) {
        ctx.compute_barrier(cb);
        const uint32_t pc[2] = {M, m.N};
        ctx.dispatch(cb, pool, PIPE_ADD_BIAS, {&y, &m.bias}, pc, sizeof(pc), (m.N + 63) / 64, M);
    }
}

void record_expert_linear(Context& ctx, VkCommandBuffer cb, VkDescriptorPool pool, const Matrix& m,
                          const Buf& x, const Buf& y, const Buf& expert_ids,
                          uint32_t M, uint32_t chosen, uint32_t rows, bool x_per_choice) {
    const bool use_sk = expert_splitk_ok(ctx, m, rows);
    const PipeId pipe = use_sk ? PIPE_EXPERT_LINEAR_SPLITK : PIPE_EXPERT_LINEAR;
    const uint32_t gx = use_sk ? (rows + 3u) / 4u : (rows + 63u) / 64u;
    for (const auto& p : m.parts) {
        const uint32_t pc[13] = {M * chosen, p.rows, m.K, m.fmt, m.bits, m.gs, m.wpr, m.gpr, m.sb_fmt, rows, p.row0, chosen, x_per_choice ? 1u : 0u};
        const Buf& s = (m.fmt == FMT_AFFINE || m.fmt == FMT_FP8) ? p.s : p.w;
        const Buf& b = m.fmt == FMT_AFFINE ? p.b : p.w;
        ctx.dispatch(cb, pool, pipe, {&x, &p.w, &s, &b, &y, &expert_ids}, pc, sizeof(pc), gx, M * chosen);
    }
}

void free_matrix(Context& ctx, Matrix& m) {
    for (auto& p : m.parts) { ctx.free(p.w); ctx.free(p.s); ctx.free(p.b); }
    m.parts.clear();
    ctx.free(m.bias);
}

Buf load_vector(Context& ctx, TensorModel& st, const std::string& name, uint64_t n) {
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
    Buf b = ctx.alloc(n * 4, Mem::Device, true);
    ctx.upload(b, 0, v.data(), n * 4);
    return b;
}

namespace {

/* Where the rows of one stored matrix are, before any of them goes to the device. */
struct Source {
    Matrix m; /* the layout only, no parts */
    const uint8_t *w = nullptr, *s = nullptr, *b = nullptr;
    uint64_t w_row = 0, sb_row = 0;
    uint32_t gguf_type = 0; /* GGUF blocks repacked into the established affine layout at upload */
    uint64_t gguf_row = 0;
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
    } else if (w->dtype == "Q8_0" || w->dtype == "Q5_0" || w->dtype == "Q4_K" || w->dtype == "Q5_K" || w->dtype == "Q6_K") {
        const bool q8 = w->dtype == "Q8_0", q4 = w->dtype == "Q4_K", q50 = w->dtype == "Q5_0", q5 = w->dtype == "Q5_K";
        const uint64_t block = q8 || q50 ? 32 : 256;
        if (ws[1] != K || K % block != 0u) refuse(base + ": GGUF quantization needs complete blocks");
        m.fmt = FMT_AFFINE;
        m.bits = q8 ? 8 : (q50 || q5) ? 5 : q4 ? 4 : 6;
        src.gguf_type = q8 ? 8 : q50 ? 6 : q4 ? 12 : q5 ? 13 : 14;
        m.gs = q8 || q50 || q4 || q5 ? 32 : 16;
        m.wpr = static_cast<uint32_t>(K * m.bits / 32);
        m.gpr = static_cast<uint32_t>(K / m.gs);
        m.sb_fmt = FMT_F32;
        src.w_row = K * m.bits / 8;
        src.sb_row = (K / m.gs) * sizeof(float);
        src.gguf_row = K / block * (q8 ? 34 : q50 ? 22 : q4 ? 144 : q5 ? 176 : 210);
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

Matrix load_matrix(Context& ctx, TensorModel& st, const std::string& base, uint64_t N, uint64_t K, bool need_bias) {
    return load_stack(ctx, st, {base}, N, K, need_bias);
}

/* One matrix made of equal ones below each other, as the experts of a layer are. */
Matrix load_stack(Context& ctx, TensorModel& st, const std::vector<std::string>& bases, uint64_t N, uint64_t K, bool need_bias, uint64_t expert_rows) {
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
    const uint64_t per_part = expert_rows ? gguf_expert_rows_per_part(ctx.max_buffer, std::max(w_row, sb_row), expert_rows, all)
                                          : std::min<uint64_t>(ctx.max_buffer / std::max(w_row, sb_row), all);
    const Tensor* experts = expert_rows && bases.size() == 1 ? st.find(bases[0] + ".weight") : nullptr;
    if (per_part == 0) refuse(bases[0] + ": one row is larger than this device's buffers");
    try {
        for (uint64_t r = 0; r < all; r += per_part) {
            const uint64_t n = std::min(per_part, all - r);
            m.parts.emplace_back();
            Matrix::Part& p = m.parts.back();
            p.row0 = static_cast<uint32_t>(r);
            p.rows = static_cast<uint32_t>(n);
            const bool scales = m.fmt == FMT_AFFINE || m.fmt == FMT_FP8;
            p.w = ctx.alloc(n * w_row, Mem::Device, true);
            if (scales) p.s = ctx.alloc(n * sb_row, Mem::Device, true);
            if (m.fmt == FMT_AFFINE) p.b = ctx.alloc(n * sb_row, Mem::Device, true);
            for (uint64_t at = r; at < r + n;) {
                const Source& f = from[at / N];
                const uint64_t row = at % N, rows = std::min(N - row, r + n - at), to = at - r;
                if (f.gguf_type) {
                    // Keep signed codes and their original half scale, not requantized weights.
                    // Repack bounded row batches; the original mapped file is never rewritten.
                    const uint64_t batch = std::min<uint64_t>(rows, std::max<uint64_t>(1, (8u << 20) / (w_row + 2 * sb_row)));
                    std::vector<uint8_t> codes(batch * w_row);
                    std::vector<float> scales_fp(batch * m.gpr), biases_fp(batch * m.gpr);
                    for (uint64_t j = 0; j < rows; j += batch) {
                        const uint64_t count = std::min(batch, rows - j);
                        if (experts) repack_gguf_expert_rows(*experts, row + j, count, codes.data(), scales_fp.data(), biases_fp.data());
                        else for (uint64_t k = 0; k < count; ++k) {
                            const uint8_t* in = f.w + (row + j + k) * f.gguf_row;
                            uint8_t* out = codes.data() + k * w_row;
                            float* scale = scales_fp.data() + k * m.gpr;
                            float* bias = biases_fp.data() + k * m.gpr;
                            if (f.gguf_type == 8) repack_q8_row(in, m.K, out, scale, bias);
                            else if (f.gguf_type == 12) repack_q4k_row(in, m.K, out, scale, bias);
                            else if (f.gguf_type == 6) repack_q50_row(in, m.K, out, scale, bias);
                            else if (f.gguf_type == 13) repack_q5k_row(in, m.K, out, scale, bias);
                            else repack_q6k_row(in, m.K, out, scale, bias);
                        }
                        ctx.upload(p.w, (to + j) * w_row, codes.data(), count * w_row);
                        ctx.upload(p.s, (to + j) * sb_row, scales_fp.data(), count * sb_row);
                        ctx.upload(p.b, (to + j) * sb_row, biases_fp.data(), count * sb_row);
                    }
                } else {
                    ctx.upload(p.w, to * w_row, f.w + row * w_row, rows * w_row);
                    if (scales) ctx.upload(p.s, to * sb_row, f.s + row * sb_row, rows * sb_row);
                    if (m.fmt == FMT_AFFINE) ctx.upload(p.b, to * sb_row, f.b + row * sb_row, rows * sb_row);
                }
                at += rows;
            }
        }
        if (bases.size() == 1 && (need_bias || st.find(bases[0] + ".bias"))) m.bias = load_vector(ctx, st, bases[0] + ".bias", N);
    } catch (...) {
        free_matrix(ctx, m);
        throw;
    }
    return m;
}

} // namespace bloodengine::vulkan

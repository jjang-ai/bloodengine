/*
 * qwen4_model.cpp — loader and forward pass for Qwen4 models (linear attention and QSA indexed attention) on Vulkan.
 *
 * The loader refuses what it cannot compute (PLE, unknown layer types, unsupported activations,
 * malformed or leftover tensors), because running such a model anyway gives fluent nonsense.
 *
 * Licensed under the MIT License.
 */
#include "qwen4_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bloodengine::vulkan {
namespace {

std::string strip_weight_suffix(const std::string& name) {
    static const char kSuffix[] = ".weight";
    const size_t n = sizeof(kSuffix) - 1;
    return (name.size() > n && name.compare(name.size() - n, n, kSuffix) == 0) ? name.substr(0, name.size() - n) : name;
}

float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, f = h & 1023;
    const float mag = e == 0 ? std::ldexp(static_cast<float>(f), -24)
                    : e == 31 ? (f ? NAN : INFINITY) : std::ldexp(static_cast<float>(f + 1024), e - 25);
    return (h & 0x8000) ? -mag : mag;
}

struct TensorViews final : public TensorModel {
    void put(const std::string& name, Tensor t) { tensors_.emplace(name, std::move(t)); }
};

Tensor view_tensor(const Tensor& src, std::vector<uint64_t> shape, uint64_t byte_offset, uint64_t bytes) {
    Tensor t;
    t.dtype = src.dtype;
    t.shape = std::move(shape);
    t.data = src.data + byte_offset;
    t.bytes = bytes;
    return t;
}

/* A Qwen4 MoE layer stores its experts as one 3D tensor without a .weight suffix. This splits the
 * tensor into 2D views so the shared weight loader can read every format it supports. */
struct Stack3D {
    Tensor* w = nullptr;
    Tensor* s = nullptr;
    Tensor* b = nullptr;
    Tensor* fs = nullptr;
    uint64_t rows = 0;
    uint64_t w_row = 0;
    uint64_t s_g = 0;
    uint64_t s_row = 0;
    uint64_t fs_count = 0;
    uint64_t fs_elem = 0;
    bool quant = false;
    bool fp8 = false;
};

Stack3D open_stack3d(SafetensorsModel& st, const std::string& base, uint32_t E, uint64_t R, uint64_t K) {
    const std::string wname = st.find(base + ".weight") ? base + ".weight" : base;
    Tensor* w = st.find(wname);
    if (!w) refuse("the model has no " + wname);
    if (w->shape.size() != 3 || w->shape[0] != E || w->shape[1] != R) refuse(wname + " has an unexpected shape");
    if (w->shape[2] == 0) refuse(wname + " has an unexpected shape");
    Stack3D t;
    t.w = w;
    t.rows = uint64_t(E) * R;
    const std::string sb_base = strip_weight_suffix(wname);
    t.s = st.find(sb_base + ".scales");
    t.b = st.find(sb_base + ".biases");
    if (t.s || t.b) {
        if (!t.s || !t.b || w->dtype != "U32") refuse(sb_base + ": only affine weights with scales and biases are supported");
        const bool shaped = t.s->shape.size() == 3 && t.s->shape[0] == E && t.s->shape[1] == R;
        const bool flat = t.s->shape.size() == 2 && t.s->shape[0] == t.rows;
        t.s_g = t.s->shape.empty() ? 0 : t.s->shape.back();
        if ((!shaped && !flat) || t.s_g == 0 || t.s->shape != t.b->shape || t.s->dtype != t.b->dtype) {
            refuse(sb_base + ": scales and biases don't match");
        }
        const uint64_t item = dtype_bytes(t.s->dtype);
        if (item == 0) refuse(sb_base + ".scales: type " + t.s->dtype + " isn't supported here");
        t.s_row = t.s_g * item;
        t.w_row = w->shape[2] * sizeof(uint32_t);
        if (t.rows > UINT64_MAX / t.s_row || t.rows * t.s_row > t.s->bytes ||
            t.rows > UINT64_MAX / t.w_row || t.rows * t.w_row > w->bytes) {
            refuse(wname + " has an unexpected shape");
        }
        t.quant = true;
        t.s->used = t.b->used = true;
    } else if (w->dtype == "F8_E4M3" || w->dtype == "F8_E5M2") {
        if (w->dtype != "F8_E4M3") refuse(wname + ": type " + w->dtype + " isn't supported yet");
        if (w->shape[2] != K) refuse(wname + " has an unexpected shape");
        Tensor* fs = st.find(sb_base + ".weight_scale");
        if (!fs) fs = st.find(sb_base + ".weight_scale_inv");
        if (!fs) refuse(sb_base + ": F8_E4M3 weights need a " + sb_base + ".weight_scale");
        const uint64_t item = dtype_bytes(fs->dtype);
        if (item == 0) refuse(sb_base + ".weight_scale: type " + fs->dtype + " isn't supported here");
        uint64_t count = 1;
        for (const uint64_t dim : fs->shape) count *= dim;
        if (count != 1 && count != t.rows) refuse(sb_base + ".weight_scale: block FP8 scales aren't supported yet");
        fs->used = true;
        t.fs = fs;
        t.fs_count = count;
        t.fs_elem = item;
        t.fp8 = true;
        t.w_row = K;
        if (t.rows > UINT64_MAX / t.w_row || t.rows * t.w_row > w->bytes) refuse(wname + " has an unexpected shape");
    } else {
        if (w->dtype != "BF16" && w->dtype != "F16" && w->dtype != "F32") {
            refuse(wname + ": type " + w->dtype + " isn't supported yet");
        }
        if (w->shape[2] != K) refuse(wname + " has an unexpected shape");
        t.w_row = K * dtype_bytes(w->dtype);
        if (t.rows > UINT64_MAX / t.w_row || t.rows * t.w_row > w->bytes) refuse(wname + " has an unexpected shape");
    }
    w->used = true;
    return t;
}

void put_slice(TensorViews& v, const std::string& base, const Stack3D& t, uint64_t first_row, uint64_t rows) {
    const uint64_t raw_last = t.w->shape[2];
    v.put(base + ".weight", view_tensor(*t.w, {rows, raw_last}, first_row * t.w_row, rows * t.w_row));
    if (t.quant) {
        v.put(base + ".scales", view_tensor(*t.s, {rows, t.s_g}, first_row * t.s_row, rows * t.s_row));
        v.put(base + ".biases", view_tensor(*t.b, {rows, t.s_g}, first_row * t.s_row, rows * t.s_row));
    } else if (t.fp8) {
        if (t.fs_count == 1) v.put(base + ".weight_scale", view_tensor(*t.fs, {1}, 0, t.fs_elem));
        else v.put(base + ".weight_scale", view_tensor(*t.fs, {rows}, first_row * t.fs_elem, rows * t.fs_elem));
    }
}

void load_moe_gate_up(Context& ctx, SafetensorsModel& st, const std::string& base, uint32_t E, uint64_t I, uint64_t K,
                      Matrix& gate, Matrix& up) {
    const uint64_t R = uint64_t(2) * I;
    Stack3D t = open_stack3d(st, base, E, R, K);
    TensorViews views;
    std::vector<std::string> gate_bases, up_bases;
    gate_bases.reserve(E);
    up_bases.reserve(E);
    for (uint32_t e = 0; e < E; ++e) {
        const std::string g = "q4.gate." + std::to_string(e);
        const std::string u = "q4.up." + std::to_string(e);
        put_slice(views, g, t, uint64_t(e) * R, I);
        put_slice(views, u, t, uint64_t(e) * R + I, I);
        gate_bases.push_back(g);
        up_bases.push_back(u);
    }
    gate = load_stack(ctx, views, gate_bases, I, K, false);
    up = load_stack(ctx, views, up_bases, I, K, false);
}

Matrix load_moe_down(Context& ctx, SafetensorsModel& st, const std::string& base, uint32_t E, uint64_t D, uint64_t K) {
    Stack3D t = open_stack3d(st, base, E, D, K);
    const uint64_t rows = uint64_t(E) * D;
    TensorViews views;
    put_slice(views, "q4.down", t, 0, rows);
    return load_matrix(ctx, views, "q4.down", rows, K, false);
}

Buf load_conv_f32(Context& ctx, SafetensorsModel& st, const std::string& name, uint64_t C, uint64_t K) {
    Tensor* t = st.find(name);
    if (!t) refuse("the model has no " + name);
    const std::vector<uint64_t> a = {C, 1, K}, b = {C, K};
    if (t->shape != a && t->shape != b) refuse(name + " has an unexpected shape");
    t->used = true;
    const uint64_t n = C * K;
    std::vector<float> v(static_cast<size_t>(n));
    if (t->dtype == "F32") {
        std::memcpy(v.data(), t->data, static_cast<size_t>(n) * 4);
    } else if (t->dtype == "BF16" || t->dtype == "F16") {
        for (uint64_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, t->data + 2 * i, 2);
            if (t->dtype == "BF16") {
                const uint32_t u = static_cast<uint32_t>(h) << 16;
                float f = 0.0f;
                std::memcpy(&f, &u, 4);
                v[static_cast<size_t>(i)] = f;
            } else {
                v[static_cast<size_t>(i)] = half_to_float(h);
            }
        }
    } else {
        refuse(name + ": type " + t->dtype + " isn't supported here");
    }
    Buf buf = ctx.alloc(n * 4, Mem::Device, true);
    try {
        ctx.upload(buf, 0, v.data(), n * 4);
    } catch (...) {
        ctx.free(buf);
        throw;
    }
    return buf;
}

uint64_t parts_of(const Matrix& m) { return m.parts.size(); }
uint64_t recorded_parts_of(const Matrix& m) { return m.parts.size() + (m.bias.buf ? 1u : 0u); }

bool json_i64(const Json& j, int64_t& out) {
    if (j.kind != Json::Number) return false;
    const std::string& s = j.str;
    if (s.empty()) return false;
    size_t i = 0;
    bool neg = false;
    if (s[0] == '-') { neg = true; i = 1; }
    if (i >= s.size()) return false;
    uint64_t v = 0;
    for (; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        const uint64_t d = static_cast<uint64_t>(s[i] - '0');
        if (v > (UINT64_MAX - d) / 10u) return false;
        v = v * 10u + d;
    }
    if (neg) {
        if (v > uint64_t(INT64_MAX) + 1u) return false;
        out = (v == uint64_t(INT64_MAX) + 1u) ? (-INT64_MAX - 1) : -static_cast<int64_t>(v);
    } else {
        if (v > uint64_t(INT64_MAX)) return false;
        out = static_cast<int64_t>(v);
    }
    return true;
}

uint64_t cfg_u64_range(const Json& c, const char* key, uint64_t def, uint64_t lo, uint64_t hi) {
    const Json* j = c.get(key);
    if (!j) return def;
    int64_t v = 0;
    if (!json_i64(*j, v) || v < 0) refuse(std::string("config.json: ") + key + " must be a whole number");
    const uint64_t u = static_cast<uint64_t>(v);
    if (u < lo || u > hi) refuse(std::string("config.json: ") + key + " is out of range");
    return u;
}

uint64_t ple_splitmix64(uint64_t v) {
    constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ull;
    constexpr uint64_t kM1 = 0xBF58476D1CE4E5B9ull;
    constexpr uint64_t kM2 = 0x94D049BB133111EBull;
    v += kGamma;
    v = (v ^ (v >> 30)) * kM1;
    v = (v ^ (v >> 27)) * kM2;
    return v ^ (v >> 31);
}

bool is_prime_u64(uint64_t v) {
    if (v < 2) return false;
    if ((v & 1u) == 0u) return v == 2;
    for (uint64_t d = 3; d <= v / d; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

uint64_t next_prime_from(uint64_t v) {
    if (v <= 2) return 2;
    if ((v & 1u) == 0u) ++v;
    while (!is_prime_u64(v)) v += 2;
    return v;
}

float e4m3_to_float(uint8_t b) {
    const uint32_t e = (b >> 3u) & 15u, m = b & 7u;
    if (e == 15u && m == 7u) {
        const uint32_t u = 0x7FC00000u;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    const float v = e == 0u ? std::ldexp(static_cast<float>(m), -9)
                            : std::ldexp(static_cast<float>(8u + m), static_cast<int>(e) - 10);
    return (b & 128u) ? -v : v;
}

uint32_t scale_dtype_fmt(const std::string& d) {
    if (d == "BF16") return FMT_BF16;
    if (d == "F16") return FMT_F16;
    if (d == "F32") return FMT_F32;
    return 0xFFFFFFFFu;
}

float scalar_at(const Tensor& t, uint64_t idx, uint32_t fmt) {
    if (fmt == FMT_F32) {
        float f = 0.0f;
        std::memcpy(&f, t.data + 4u * idx, 4);
        return f;
    }
    uint16_t h = 0;
    std::memcpy(&h, t.data + 2u * idx, 2);
    if (fmt == FMT_BF16) {
        const uint32_t u = static_cast<uint32_t>(h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    return half_to_float(h);
}

void verify_i64_buffer(SafetensorsModel& st, const std::string& name, const std::vector<int64_t>& want) {
    Tensor* t = st.find(name);
    if (!t) return;
    t->used = true;
    if (t->dtype != "I64" || t->shape.size() != 1 || t->shape[0] != want.size()) {
        refuse(name + " doesn't match the PLE configuration");
    }
    for (size_t i = 0; i < want.size(); ++i) {
        int64_t v = 0;
        std::memcpy(&v, t->data + 8u * i, 8);
        if (v != want[i]) refuse(name + " doesn't match the PLE configuration");
    }
}

/* Inverse frequencies and post-scaling for a Qwen4 rotary embedding of `dim` rotated channels. */
std::vector<double> qwen4_rope_frequencies(const Json& cfg, const Json* rs, double theta, uint32_t dim, double& attention_scale) {
    attention_scale = 1.0;
    if (!(theta > 0.0)) refuse("config.json: rope_theta must be above 0");
    const std::string fallback = cfg_str(rs, "type", "default");
    const std::string type = cfg_str(rs, "rope_type", fallback.c_str());

    std::vector<double> f(dim / 2);
    for (uint32_t d = 0; d < dim / 2; ++d) {
        f[d] = std::pow(theta, -2.0 * static_cast<double>(d) / static_cast<double>(dim));
    }
    if (type == "default") return f;
    if (type != "linear" && type != "llama3" && type != "yarn") refuse("rope type '" + type + "' isn't supported yet");
    const double factor = cfg_num(rs, "factor", 0.0);
    if (!(factor > 0.0)) refuse("config.json: rope factor is missing");
    if (type == "linear") {
        for (double& v : f) v /= factor;
        return f;
    }
    if (type == "llama3") {
        const double low = cfg_num(rs, "low_freq_factor", 0.0), high = cfg_num(rs, "high_freq_factor", 0.0);
        const double orig = cfg_num(rs, "original_max_position_embeddings",
                                    cfg_num(&cfg, "original_max_position_embeddings",
                                            cfg_num(&cfg, "max_position_embeddings", 0.0)));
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
    {
        /* transformers' _compute_yarn_parameters over the rotated channels only. */
        if (!(std::log(theta) > 0.0)) refuse("config.json: yarn rope_theta must be above 1");
        const double orig = cfg_num(rs, "original_max_position_embeddings",
                                    cfg_num(&cfg, "original_max_position_embeddings",
                                            cfg_num(&cfg, "max_position_embeddings", 0.0)));
        if (!(orig > 0.0)) refuse("config.json: yarn rope needs original_max_position_embeddings or max_position_embeddings");
        double bfast = cfg_num(rs, "beta_fast", 0.0), bslow = cfg_num(rs, "beta_slow", 0.0);
        if (!(bfast > 0.0)) bfast = 32.0;
        if (!(bslow > 0.0)) bslow = 1.0;
        const double two_pi = 2.0 * std::acos(-1.0);
        auto corr_dim = [&](double rotations) {
            return static_cast<double>(dim) * std::log(orig / (rotations * two_pi)) / (2.0 * std::log(theta));
        };
        const bool whole = rs ? cfg_bool(*rs, "truncate", true) : true;
        const double low = std::max(whole ? std::floor(corr_dim(bfast)) : corr_dim(bfast), 0.0);
        double high = std::min(whole ? std::ceil(corr_dim(bslow)) : corr_dim(bslow), static_cast<double>(dim - 1));
        if (high == low) high += 0.001;
        for (uint32_t d = 0; d < dim / 2; ++d) {
            const double ramp = std::min(1.0, std::max(0.0, (static_cast<double>(d) - low) / (high - low)));
            f[d] = f[d] * (1.0 - ramp) + f[d] / factor * ramp;
        }
        const Json* af = rs ? rs->get("attention_factor") : nullptr;
        if (af && af->kind == Json::Number) attention_scale = af->num;
        else {
            const double mscale = cfg_num(rs, "mscale", 0.0), mall = cfg_num(rs, "mscale_all_dim", 0.0);
            auto mget = [&](double m) { return factor <= 1.0 ? 1.0 : 1.0 + 0.1 * m * std::log(factor); };
            attention_scale = (mscale != 0.0 && mall != 0.0) ? mget(mscale) / mget(mall) : mget(1.0);
        }
        if (!std::isfinite(attention_scale)) refuse("config.json: yarn attention factor must be a finite number");
        return f;
    }
}

void fill_qwen4_rope_row(const std::vector<double>& inv_freq, double pos, float* out, double attention_scale) {
    for (size_t d = 0; d < inv_freq.size(); ++d) {
        const double a = pos * inv_freq[d];
        out[2 * d] = static_cast<float>(std::cos(a) * attention_scale);
        out[2 * d + 1] = static_cast<float>(std::sin(a) * attention_scale);
    }
}

} // namespace

Qwen4Model::PleTable Qwen4Model::load_ple_table(SafetensorsModel& st, const std::string& base, uint64_t total_vocab) const {
    const uint32_t K = ple_head_dim_;
    std::vector<std::string> names;
    if (st.find(base + ".weight")) names.push_back(base + ".weight");
    else if (st.find(base)) names.push_back(base);
    else {
        auto shard_name = [&](uint32_t k) -> std::string {
            const std::string a = base + "_" + std::to_string(k) + ".weight";
            if (st.find(a)) return a;
            const std::string b = base + "." + std::to_string(k) + ".weight";
            if (st.find(b)) return b;
            return std::string();
        };
        uint32_t start = 0;
        std::string first = shard_name(0);
        if (first.empty()) {
            first = shard_name(1);
            if (!first.empty()) start = 1;
        }
        if (first.empty()) refuse("the model has no " + base + ".weight");
        names.push_back(first);
        for (uint32_t k = start + 1;; ++k) {
            std::string n = shard_name(k);
            if (n.empty()) break;
            names.push_back(n);
            if (names.size() > 65536u) refuse("the model has too many ngram_embedding shards");
        }
    }
    PleTable t;
    bool first_shard = true;
    for (const std::string& name : names) {
        Tensor* w = st.find(name);
        if (!w) refuse("the model has no " + name);
        if (w->shape.size() != 2 || w->shape[0] == 0) refuse(name + " has an unexpected shape");
        const uint64_t rows = w->shape[0];
        const std::string sb = strip_weight_suffix(name);
        Tensor* s = st.find(sb + ".scales");
        Tensor* b = st.find(sb + ".biases");
        uint32_t fmt = FMT_BF16, bits = 0, gs = 1, wpr = 0, gpr = 0, sb_fmt = FMT_F32;
        bool fp8_per_row = false;
        if (s || b) {
            if (!s || !b || w->dtype != "U32") {
                refuse(name + ": only affine ngram_embedding weights with scales and biases are supported");
            }
            if (s->shape.size() != 2 || s->shape[0] != rows || s->shape[1] == 0 || s->shape != b->shape || s->dtype != b->dtype) {
                refuse(name + ": scales and biases don't match");
            }
            const uint32_t sf = scale_dtype_fmt(s->dtype);
            if (sf == 0xFFFFFFFFu) refuse(sb + ".scales: type " + s->dtype + " isn't supported here");
            const uint64_t W = w->shape[1];
            if (W == 0 || (W * 32u) % K != 0) refuse(name + " has an unexpected shape");
            const uint64_t B = W * 32u / K;
            if (B < 2 || B > 8 || B == 7) refuse(name + ": " + std::to_string(B) + "-bit affine weights aren't supported");
            const uint64_t G = s->shape[1];
            if (K % G != 0) refuse(sb + ".scales: groups don't divide the embedding width");
            fmt = FMT_AFFINE;
            bits = static_cast<uint32_t>(B);
            gs = static_cast<uint32_t>(K / G);
            wpr = static_cast<uint32_t>(W);
            gpr = static_cast<uint32_t>(G);
            sb_fmt = sf;
        } else if (w->dtype == "F8_E4M3") {
            if (w->shape[1] != K) refuse(name + " has an unexpected shape");
            Tensor* fs = st.find(sb + ".weight_scale");
            if (!fs) fs = st.find(sb + ".weight_scale_inv");
            if (!fs) refuse(sb + ": F8_E4M3 ngram_embedding weights need a weight scale");
            const uint32_t sf = scale_dtype_fmt(fs->dtype);
            if (sf == 0xFFFFFFFFu) refuse(sb + ".weight_scale: type " + fs->dtype + " isn't supported here");
            uint64_t count = 1;
            for (const uint64_t dim : fs->shape) count *= dim;
            if (count != 1 && count != rows) refuse(sb + ".weight_scale: only per-tensor or per-row scales are supported");
            fmt = FMT_FP8;
            sb_fmt = sf;
            gs = K;
            gpr = 1;
            fp8_per_row = (count == rows && rows > 1);
            s = fs;
            b = nullptr;
        } else {
            if (w->shape[1] != K) refuse(name + " has an unexpected shape");
            if (w->dtype == "BF16") fmt = FMT_BF16;
            else if (w->dtype == "F16") fmt = FMT_F16;
            else if (w->dtype == "F32") fmt = FMT_F32;
            else refuse(name + ": type " + w->dtype + " isn't supported here");
        }
        if (first_shard) {
            t.fmt = fmt; t.bits = bits; t.gs = gs; t.wpr = wpr; t.gpr = gpr; t.sb_fmt = sb_fmt;
            t.fp8_per_row = fp8_per_row;
            first_shard = false;
        } else if (fmt != t.fmt || bits != t.bits || gs != t.gs || sb_fmt != t.sb_fmt || fp8_per_row != t.fp8_per_row) {
            refuse(name + ": ngram_embedding shards have different formats");
        }
        if (t.rows > UINT64_MAX - rows) refuse(name + " has too many rows");
        PleTable::Shard sh;
        sh.w = w;
        sh.s = s;
        sh.b = b;
        sh.row0 = t.rows;
        sh.rows = rows;
        t.shards.push_back(sh);
        t.rows += rows;
        t.row_ends.push_back(t.rows);
        w->used = true;
        if (s) s->used = true;
        if (b) b->used = true;
    }
    if (t.rows < total_vocab) {
        refuse(base + ": table has " + std::to_string(t.rows) + " rows, need at least " + std::to_string(total_vocab));
    }
    return t;
}

void Qwen4Model::gather_ple_row(const PleTable& t, uint64_t row, float* dst) const {
    const uint32_t K = ple_head_dim_;
    const std::vector<uint64_t>::const_iterator it =
        std::upper_bound(t.row_ends.begin(), t.row_ends.end(), row);
    const size_t si = static_cast<size_t>(it - t.row_ends.begin());
    if (si >= t.shards.size()) return;
    const PleTable::Shard& sh = t.shards[si];
    const uint64_t lr = row - sh.row0;
    const Tensor& w = *sh.w;
    if (t.fmt == FMT_BF16 || t.fmt == FMT_F16 || t.fmt == FMT_F32) {
        const uint64_t item = t.fmt == FMT_F32 ? 4u : 2u;
        const uint8_t* p = w.data + lr * K * item;
        for (uint32_t d = 0; d < K; ++d) {
            if (t.fmt == FMT_F32) {
                float f = 0.0f;
                std::memcpy(&f, p + 4u * d, 4);
                dst[d] = f;
            } else {
                uint16_t h = 0;
                std::memcpy(&h, p + 2u * d, 2);
                if (t.fmt == FMT_BF16) {
                    const uint32_t u = static_cast<uint32_t>(h) << 16;
                    float f = 0.0f;
                    std::memcpy(&f, &u, 4);
                    dst[d] = f;
                } else {
                    dst[d] = half_to_float(h);
                }
            }
        }
    } else if (t.fmt == FMT_FP8) {
        const uint64_t s_idx = t.fp8_per_row ? lr : 0;
        const float scale = scalar_at(*sh.s, s_idx, t.sb_fmt);
        const uint8_t* p = w.data + lr * K;
        for (uint32_t d = 0; d < K; ++d) dst[d] = e4m3_to_float(p[d]) * scale;
    } else {
        const uint32_t bits = t.bits, gs = t.gs, G = t.gpr;
        const uint8_t* wp = w.data + lr * static_cast<uint64_t>(t.wpr) * 4u;
        const uint64_t sb_base = lr * G;
        for (uint32_t d = 0; d < K; ++d) {
            const uint64_t o = static_cast<uint64_t>(d) * bits;
            const uint64_t wi = o >> 5;
            const uint32_t shb = static_cast<uint32_t>(o & 31u);
            uint32_t lo = 0;
            std::memcpy(&lo, wp + wi * 4u, 4);
            uint64_t code = static_cast<uint64_t>(lo) >> shb;
            if (shb + bits > 32u) {
                uint32_t hi = 0;
                std::memcpy(&hi, wp + (wi + 1u) * 4u, 4);
                code |= static_cast<uint64_t>(hi) << (32u - shb);
            }
            code &= (uint64_t(1) << bits) - 1u;
            const uint32_t g = d / gs;
            const float sc = scalar_at(*sh.s, sb_base + g, t.sb_fmt);
            const float bi = scalar_at(*sh.b, sb_base + g, t.sb_fmt);
            dst[d] = static_cast<float>(code) * sc + bi;
        }
    }
}

Qwen4Model::Qwen4Model(const std::string& dir, uint32_t max_context) {
    try { load(dir, max_context); } catch (...) { release(); throw; }
}

Qwen4Model::~Qwen4Model() { release(); }

void Qwen4Model::release() {
    st_ple_.reset();
    ctx_.free_cmd(cb_);
    ctx_.free_pool(pool_);
    free_matrix(ctx_, embed_);
    free_matrix(ctx_, head_);
    for (Layer& l : layers_) {
        for (Buf* b : {&l.ple_norm_key, &l.ple_norm_query, &l.ple_norm_conv, &l.ple_conv_w, &l.ple_conv_state, &l.ple_emb,
                       &l.attn_hc_norm, &l.gdn_norm, &l.A_log, &l.dt_bias, &l.conv_w, &l.conv_state, &l.gdn_state,
                       &l.q_norm, &l.k_norm, &l.idx_q_norm, &l.idx_k_norm,
                       &l.k_cache, &l.v_cache, &l.idx_k_raw, &l.idx_k_pool, &l.mlp_hc_norm}) {
            ctx_.free(*b);
        }
        for (Matrix* m : {&l.ple_key_proj, &l.ple_value_proj,
                          &l.attn_mix_down, &l.attn_mix_up, &l.attn_inject, &l.in_qkv, &l.in_z, &l.in_b, &l.in_a, &l.out_proj,
                          &l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj, &l.idx_qk_proj,
                          &l.mlp_mix_down, &l.mlp_mix_up, &l.mlp_inject, &l.gate, &l.up, &l.down, &l.router,
                          &l.exp_gate, &l.exp_up, &l.exp_down, &l.sh_gate, &l.sh_up, &l.sh_down, &l.sh_gate_scalar}) {
            free_matrix(ctx_, *m);
        }
    }
    layers_.clear();
    ctx_.free(final_hc_norm);
    free_matrix(ctx_, final_mix_down);
    free_matrix(ctx_, final_mix_up);
    for (Buf* b : {&rows_, &rope_, &idx_block_rope_, &x_emb_, &h_, &hc_normed_, &hc_low_, &hc_mix_raw_, &x_sub_, &hc_inj_raw_,
                   &ple_k_, &ple_k_normed_, &ple_v_, &ple_g_, &ple_u_,
                   &qkv_proj_, &qkv_, &z_, &bproj_, &aproj_, &gdn_y_, &gdn_out_, &sub_out_,
                   &q_gate_, &k_proj_, &v_proj_, &q_rot_, &attn_gate_, &attn_out_, &idx_qk_proj_, &idx_q_rot_, &idx_scores_, &top_blocks_,
                   &gate_, &up_, &act_, &router_, &expert_ids_, &expert_w_, &exp_gate_, &exp_up_, &exp_act_, &exp_out_,
                   &sh_gate_, &sh_up_, &sh_act_, &sh_out_, &sh_logit_, &logits_, &logits_back_, &out_tok_, &zero_, &dummy_}) {
        ctx_.free(*b);
    }
}

void Qwen4Model::reset_state() {
    pos_ = 0;
    for (Layer& l : layers_) {
        if (l.has_ple) std::fill(l.ple_hist.begin(), l.ple_hist.end(), ple_eos_id_);
    }
    if (!zero_.buf || !cb_) return;
    const uint64_t conv_len = K_conv_ > 0 ? K_conv_ - 1 : 0;
    const uint64_t conv_bytes = conv_len * conv_dim_ * 4;
    const uint64_t gdn_bytes = uint64_t(H_v_) * D_k_ * D_v_ * 4;
    const uint64_t ple_bytes = has_ple_ && ple_hist_len_ > 0
        ? uint64_t(ple_hist_len_) * uint64_t(hc_) * D_ * 4 : 0;
    const bool any_gdn = has_gdn_ && (conv_bytes || gdn_bytes);
    if (!any_gdn && !ple_bytes) return;
    ctx_.begin(cb_, true);
    for (Layer& l : layers_) {
        if (l.has_ple && ple_bytes) ctx_.copy(cb_, zero_, l.ple_conv_state, ple_bytes);
        if (l.is_qsa) continue;
        if (conv_bytes) ctx_.copy(cb_, zero_, l.conv_state, conv_bytes);
        if (gdn_bytes) ctx_.copy(cb_, zero_, l.gdn_state, gdn_bytes);
    }
    ctx_.barrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    ctx_.end_submit_wait(cb_);
}

void Qwen4Model::load(const std::string& dir, uint32_t max_context) {
    std::string text;
    if (!read_text_file(dir + "/config.json", text)) refuse("no config.json in " + dir + " (GGUF files aren't supported on Vulkan yet)");
    const Json root = JsonParser::parse(text.data(), text.size());
    const std::string root_type = cfg_str(&root, "model_type", "");
    const bool root_ok = root_type == "qwen4" || root_type == "qwen4_text" || root_type == "qwen4_moe" ||
                         root_type == "qwen4_moe_text" || root_type == "qwen4_exp" || root_type == "qwen4_exp_text";
    if (!root_ok) refuse("model type '" + root_type + "' isn't supported on Vulkan yet");
    const Json* inner = root.get("text_config");
    if (inner && inner->kind != Json::Object) refuse("config.json: text_config must be an object");
    const Json& cfg = inner ? *inner : root;
    const std::string base_type = cfg_str(&cfg, "model_type", root_type.c_str());
    moe_ = base_type == "qwen4_moe_text" || base_type == "qwen4_moe" || base_type == "qwen4_exp_text" || base_type == "qwen4_exp";

    D_ = cfg_u32(cfg, "hidden_size", 0, 1u << 20);
    L_ = cfg_u32(cfg, "num_hidden_layers", 0, 4096);
    V_ = cfg_u32(cfg, "vocab_size", 0, 1u << 24);
    eps_ = static_cast<float>(cfg_num(&cfg, "rms_norm_eps", 1e-6));
    if (!(eps_ > 0.0f) || !std::isfinite(eps_)) refuse("config.json: rms_norm_eps must be above 0");
    hc_ = cfg_u32(cfg, "hc_count", 4, 4096);
    if (hc_ < 2) refuse("config.json: hc_count must be above 1");
    hc_lowrank_ = cfg_u32(cfg, "hc_lowrank", 320, 1u << 20);
    K_conv_ = cfg_u32(cfg, "linear_conv_kernel_dim", 4, 8);
    D_k_ = cfg_u32(cfg, "linear_key_head_dim", 128, 256);
    D_v_ = cfg_u32(cfg, "linear_value_head_dim", 128, 1u << 20);
    H_k_ = cfg_u32(cfg, "linear_num_key_heads", 16, 65535);
    H_v_ = cfg_u32(cfg, "linear_num_value_heads", 32, 65535);
    if (H_v_ < H_k_ || H_v_ % H_k_ != 0) refuse("config.json: linear value heads must be a multiple of key heads");

    const std::string hidden_act = cfg_str(&cfg, "hidden_act", "silu");
    if (hidden_act != "silu" && hidden_act != "swish") refuse("activation '" + hidden_act + "' isn't supported yet");
    std::string gate_type = cfg_str(&cfg, "output_gate_type", "");
    if (gate_type.empty()) gate_type = hidden_act;
    if (gate_type == "sigmoid") z_sigmoid_ = true;
    else if (gate_type == "silu" || gate_type == "swish") z_sigmoid_ = false;
    else refuse("output gate activation '" + gate_type + "' isn't supported yet");

    std::vector<bool> is_qsa(L_, false);
    if (const Json* lt = cfg.get("layer_types")) {
        if (lt->kind != Json::Array || lt->arr.size() != L_) refuse("config.json: layer_types doesn't match the number of layers");
        for (uint32_t i = 0; i < L_; ++i) {
            const Json& v = lt->arr[i];
            if (v.kind != Json::String) refuse("layer type '?' isn't supported yet");
            if (v.str == "linear_attention") is_qsa[i] = false;
            else if (v.str == "indexed_attention" || v.str == "full_attention") is_qsa[i] = true;
            else refuse("layer type '" + v.str + "' isn't supported yet");
        }
    } else {
        uint64_t interval = 4;
        if (const Json* fi = cfg.get("full_attention_interval")) {
            interval = fi->as_u64("full_attention_interval");
            if (interval == 0) refuse("config.json: full_attention_interval must be above 0");
        }
        for (uint32_t i = 0; i < L_; ++i) is_qsa[i] = ((static_cast<uint64_t>(i) + 1u) % interval == 0);
    }
    for (const bool q : is_qsa) {
        if (q) has_qsa_ = true;
        else has_gdn_ = true;
    }

    if (has_qsa_) {
        Hq_ = cfg_u32(cfg, "num_attention_heads", 16, 65535);
        Hkv_ = cfg_u32(cfg, "num_key_value_heads", 2, Hq_);
        if (Hq_ % Hkv_ != 0) refuse("config.json: attention heads don't divide into key/value heads");
        Hd_ = cfg_u32(cfg, "head_dim", uint64_t(D_) / Hq_, 512);
        if (Hd_ % 2 != 0) refuse("config.json: head_dim must be even");
        attn_bias_ = cfg_bool(cfg, "attention_bias", false);

        idx_hq_ = cfg_u32(cfg, "indexer_n_heads", moe_ ? 4 : 16, 65534);
        const uint32_t idx_hkv = cfg_u32(cfg, "indexer_kv_heads", 1, 65535);
        if (idx_hkv != 1) refuse("config.json: indexer_kv_heads must equal 1");
        idx_hd_ = cfg_u32(cfg, "indexer_head_dim", 256, 512);
        if (idx_hd_ % 2 != 0) refuse("config.json: indexer_head_dim must be even");
        idx_compress_ = cfg_u32(cfg, "indexer_compress_ratio", 4, 4096);
        idx_budget_ = cfg_u32(cfg, "indexer_budget", 2048, 1u << 24);
        if (idx_budget_ < idx_compress_ || idx_budget_ % idx_compress_ != 0) {
            refuse("config.json: indexer_budget must be a positive multiple of indexer_compress_ratio");
        }
        block_top_k_ = idx_budget_ / idx_compress_;

        const Json* rp = cfg.get("rope_parameters");
        const Json* rs = rp ? rp : cfg.get("rope_scaling");
        const double theta = cfg_num(rs, "rope_theta", cfg_num(&cfg, "rope_theta", 10000.0));
        const double prf = cfg_num(rs, "partial_rotary_factor", cfg_num(&cfg, "partial_rotary_factor", 1.0));
        if (!(theta > 0.0)) refuse("config.json: rope_theta must be above 0");
        if (!(prf > 0.0) || prf > 1.0) refuse("config.json: partial_rotary_factor must be in (0, 1]");
        const double rd = std::floor(static_cast<double>(Hd_) * prf);
        if (!(rd >= 2.0) || rd > static_cast<double>(Hd_) || rd > static_cast<double>(idx_hd_) ||
            static_cast<uint64_t>(rd) % 2u != 0u) {
            refuse("config.json: rotary_dim must be even and fit both head_dim and indexer_head_dim");
        }
        rotary_dim_ = static_cast<uint32_t>(rd);
        inv_freq_ = qwen4_rope_frequencies(cfg, rs, theta, rotary_dim_, rope_scale_);
    }
    /* Per-layer embedding (PLE): optional one-indexed linear_attention layer ids. */
    if (const Json* ple = cfg.get("ple_layer_ids")) {
        if (ple->kind != Json::Array) refuse("config.json: ple_layer_ids must be an array");
        std::vector<uint32_t> ids;
        ids.reserve(ple->arr.size());
        for (const Json& e : ple->arr) {
            int64_t v = 0;
            if (!json_i64(e, v)) refuse("config.json: ple_layer_ids must hold whole numbers");
            if (v < 1 || v > static_cast<int64_t>(L_)) {
                refuse("config.json: ple_layer_ids must be one-indexed ids in [1, num_hidden_layers]");
            }
            const uint32_t id = static_cast<uint32_t>(v);
            if (is_qsa[id - 1]) refuse("config.json: PLE layers must be linear_attention layers");
            ids.push_back(id);
        }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        ple_layer_ids_ = std::move(ids);
        has_ple_ = !ple_layer_ids_.empty();
    }
    if (has_ple_) {
        ple_embed_dim_ = static_cast<uint32_t>(cfg_u64_range(cfg, "ple_embed_dim", D_, 1, 1u << 20));
        ple_ngram_size_ = static_cast<uint32_t>(cfg_u64_range(cfg, "ngram_size", 3, 2, 16));
        ple_heads_per_ngram_ = static_cast<uint32_t>(cfg_u64_range(cfg, "heads_per_ngram", 8, 1, 1024));
        ple_conv_k_ = static_cast<uint32_t>(cfg_u64_range(cfg, "ple_conv_kernel_size", 4, 1, 16));
        ple_vocab_base_ = cfg_u64_range(cfg, "ngram_vocab_size_base", 20000000, 2, 1u << 30);
        ple_divisible_by_ = cfg_u64_range(cfg, "make_ngram_vocab_size_divisible_by", 128, 1, 1u << 20);
        ple_seed_ = cfg_u64_range(cfg, "seed", 1234, 0, static_cast<uint64_t>(INT64_MAX));
        ple_dilation_ = ple_ngram_size_;
        ple_ngram_heads_ = (ple_ngram_size_ - 1u) * ple_heads_per_ngram_;
        if (ple_ngram_heads_ == 0u || ple_embed_dim_ % ple_ngram_heads_ != 0u) {
            refuse("config.json: ple_embed_dim must be divisible by the total number of n-gram heads");
        }
        ple_head_dim_ = ple_embed_dim_ / ple_ngram_heads_;
        ple_hist_len_ = (ple_conv_k_ - 1u) * ple_dilation_;
        const Json* eos = cfg.get("eos_token_id");
        int64_t eos_val = 0;
        bool eos_ok = false;
        if (eos) {
            if (eos->kind == Json::Number) eos_ok = json_i64(*eos, eos_val);
            else if (eos->kind == Json::Array && !eos->arr.empty()) eos_ok = json_i64(eos->arr[0], eos_val);
        }
        if (!eos_ok || eos_val < 0 || eos_val > INT32_MAX) {
            refuse("config.json: eos_token_id must be set to a non-negative integer when PLE layers are enabled");
        }
        ple_eos_id_ = static_cast<int32_t>(eos_val);
        if (uint64_t(hc_) * D_ > UINT32_MAX) refuse("config.json: hidden_size * hc_count is too large");
    }

    if (!moe_) {
        inter_ = cfg_u32(cfg, "intermediate_size", 0, 1u << 22);
    } else {
        experts_ = cfg_u32(cfg, "num_experts", 512, 4096);
        chosen_ = cfg_u32(cfg, "num_experts_per_tok", 10, experts_);
        moe_inter_ = cfg_u32(cfg, "moe_intermediate_size", 512, 1u << 22);
        shared_inter_ = cfg_u32(cfg, "shared_expert_intermediate_size", 512, 1u << 22);
        norm_topk_ = cfg_bool(cfg, "norm_topk_prob", false);
    }

    const uint64_t conv_dim64 = 2u * uint64_t(H_k_) * D_k_ + uint64_t(H_v_) * D_v_;
    const uint64_t v_dim64 = uint64_t(H_v_) * D_v_;
    if (conv_dim64 > UINT32_MAX || v_dim64 > UINT32_MAX) refuse("config.json: linear attention dimensions are too large");
    conv_dim_ = static_cast<uint32_t>(conv_dim64);
    v_dim_ = static_cast<uint32_t>(v_dim64);

    const uint32_t trained = cfg_u32(cfg, "max_position_embeddings", 32768, UINT32_MAX);
    max_seq_ = max_context ? max_context : trained;
    if (max_seq_ > (1u << 24)) max_seq_ = 1u << 24;
    if (has_qsa_) {
        /* A QSA cache buffer holds max(Hkv * Hd, idx_hd) floats per token; clamp the context to fit like DenseModel. */
        const uint64_t kv_row = std::max<uint64_t>(uint64_t(Hkv_) * Hd_, idx_hd_) * 4;
        const uint64_t fits = ctx_.max_buffer / kv_row;
        if (fits == 0) refuse("this device's buffers are too small for the QSA KV cache");
        if (static_cast<uint64_t>(max_seq_) > fits) {
            max_seq_ = static_cast<uint32_t>(fits);
            if (max_context) {
                std::fprintf(stderr, "BloodEngine Vulkan: context is %u tokens, not %u: the QSA cache doesn't fit in one buffer on this device\n",
                             max_seq_, max_context);
            }
        }
        max_blocks_ = max_seq_ / idx_compress_;
        if ((static_cast<uint64_t>(max_blocks_) + 63u) / 64u > 65535u) {
            refuse("config.json: context is too long for QSA on this Vulkan device");
        }
    }

    auto st_holder = std::make_unique<SafetensorsModel>(dir);
    SafetensorsModel& st = *st_holder;

    std::vector<int32_t> ple_layer_index_of(L_, -1);
    std::vector<uint64_t> ple_primes;
    if (has_ple_) {
        for (size_t j = 0; j < ple_layer_ids_.size(); ++j) {
            ple_layer_index_of[ple_layer_ids_[j] - 1u] = static_cast<int32_t>(j);
        }
        ple_primes.reserve(ple_layer_ids_.size() * ple_ngram_heads_);
        uint64_t prime = next_prime_from(ple_vocab_base_);
        for (size_t h = 0; h < ple_layer_ids_.size() * ple_ngram_heads_; ++h) {
            if (h > 0) prime = next_prime_from(prime + 1u);
            ple_primes.push_back(prime);
        }
    }

    std::string front = "model.";
    if (st.find("model.language_model.embed_tokens.weight")) front = "model.language_model.";
    else if (st.find("language_model.model.embed_tokens.weight")) front = "language_model.model.";

    const bool cfg_tied = cfg_bool(cfg, "tie_word_embeddings", false);
    std::string head_base;
    if (st.find("lm_head.weight")) head_base = "lm_head";
    else if (st.find(front + "lm_head.weight")) head_base = front + "lm_head";
    else if (st.find("language_model.lm_head.weight")) head_base = "language_model.lm_head";
    tied_ = cfg_tied || head_base.empty();
    if (!tied_) head_ = load_matrix(ctx_, st, head_base, V_, D_, false);
    embed_ = load_matrix(ctx_, st, front + "embed_tokens", V_, D_, false);

    layers_.resize(L_);
    for (uint32_t i = 0; i < L_; ++i) {
        const std::string p = front + "layers." + std::to_string(i) + ".";
        Layer& l = layers_[i];
        const uint64_t hcs = uint64_t(hc_) * D_;
        l.is_qsa = is_qsa[i];
        if (ple_layer_index_of[i] >= 0) {
            const uint32_t pidx = static_cast<uint32_t>(ple_layer_index_of[i]);
            l.has_ple = true;
            l.ple_layer_index = pidx;
            l.ple_mults.resize(ple_ngram_size_);
            const uint64_t max_long = (uint64_t(1) << 63) - 1u;
            const uint64_t mult_max = max_long / std::max<uint64_t>(V_, 1u);
            const uint64_t half_bound = std::max<uint64_t>(1u, mult_max / 2u);
            const uint64_t base_seed = ple_seed_ + 10007ull * static_cast<uint64_t>(pidx);
            for (uint32_t k = 0; k < ple_ngram_size_; ++k) {
                const uint64_t val = base_seed + 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(k + 1u);
                l.ple_mults[k] = static_cast<int64_t>(2ull * (ple_splitmix64(val) % half_bound) + 1ull);
            }
            l.ple_vocab_sizes.resize(ple_ngram_heads_);
            l.ple_head_offsets.resize(ple_ngram_heads_);
            uint64_t total_vocab = 0;
            for (uint32_t h = 0; h < ple_ngram_heads_; ++h) {
                const uint64_t sz = ple_primes[size_t(pidx) * ple_ngram_heads_ + h];
                if (total_vocab > UINT64_MAX - sz) refuse("config.json: n-gram vocabulary size is too large");
                l.ple_vocab_sizes[h] = static_cast<int64_t>(sz);
                l.ple_head_offsets[h] = total_vocab;
                total_vocab += sz;
            }
            const std::string pp = p + "ple.";
            const std::string pe = pp + "ple_embedding.";
            const std::vector<int64_t> offsets_i64(l.ple_head_offsets.begin(), l.ple_head_offsets.end());
            verify_i64_buffer(st, pe + "layer_multipliers", l.ple_mults);
            verify_i64_buffer(st, pe + "ngram_heads_vocab_sizes", l.ple_vocab_sizes);
            verify_i64_buffer(st, pe + "ngram_heads_offsets", offsets_i64);
            l.ple_key_proj = load_matrix(ctx_, st, pp + "key_proj", hcs, ple_embed_dim_, false);
            l.ple_value_proj = load_matrix(ctx_, st, pp + "value_proj", D_, ple_embed_dim_, false);
            l.ple_norm_key = load_vector(ctx_, st, pp + "norm_key.weight", hcs);
            l.ple_norm_query = load_vector(ctx_, st, pp + "norm_query.weight", hcs);
            l.ple_norm_conv = load_vector(ctx_, st, pp + "norm_conv.weight", hcs);
            l.ple_conv_w = load_conv_f32(ctx_, st, pp + "conv1d.weight", hcs, ple_conv_k_);
            l.ple_table = load_ple_table(st, pe + "ngram_embedding", total_vocab);
            if (ple_hist_len_ > 0) {
                if (uint64_t(ple_hist_len_) * hcs * 4u > ctx_.max_buffer) {
                    refuse("this device's buffers are too small for the Qwen4 PLE conv state");
                }
                l.ple_conv_state = ctx_.alloc(uint64_t(ple_hist_len_) * hcs * 4u, Mem::Device);
            }
            l.ple_hist.assign(ple_ngram_size_ - 1u, ple_eos_id_);
        }
        l.attn_hc_norm = load_vector(ctx_, st, p + "attn_hyper_connection.hc_norm.weight", hcs);
        l.attn_mix_down = load_matrix(ctx_, st, p + "attn_hyper_connection.input_mix_weight_down", hc_lowrank_, hcs, false);
        l.attn_mix_up = load_matrix(ctx_, st, p + "attn_hyper_connection.input_mix_weight_up", hcs, hc_lowrank_, false);
        l.attn_inject = load_matrix(ctx_, st, p + "attn_hyper_connection.block_inject_weight", hc_, hcs, false);
        if (l.is_qsa) {
            const uint64_t Q = uint64_t(Hq_) * Hd_, KV = uint64_t(Hkv_) * Hd_;
            l.q_proj = load_matrix(ctx_, st, p + "self_attn.q_proj", 2u * Q, D_, attn_bias_);
            l.k_proj = load_matrix(ctx_, st, p + "self_attn.k_proj", KV, D_, attn_bias_);
            l.v_proj = load_matrix(ctx_, st, p + "self_attn.v_proj", KV, D_, attn_bias_);
            l.o_proj = load_matrix(ctx_, st, p + "self_attn.o_proj", D_, Q, attn_bias_);
            l.q_norm = load_vector(ctx_, st, p + "self_attn.q_norm.weight", Hd_);
            l.k_norm = load_vector(ctx_, st, p + "self_attn.k_norm.weight", Hd_);
            l.idx_qk_proj = load_matrix(ctx_, st, p + "self_attn.indexer.index_qk_proj",
                                        uint64_t(idx_hq_ + 1u) * idx_hd_, D_, false);
            l.idx_q_norm = load_vector(ctx_, st, p + "self_attn.indexer.q_layernorm.weight", idx_hd_);
            l.idx_k_norm = load_vector(ctx_, st, p + "self_attn.indexer.k_layernorm.weight", idx_hd_);
            l.k_cache = ctx_.alloc(uint64_t(max_seq_) * KV * 4, Mem::Device);
            l.v_cache = ctx_.alloc(uint64_t(max_seq_) * KV * 4, Mem::Device);
            l.idx_k_raw = ctx_.alloc(uint64_t(max_seq_) * idx_hd_ * 4, Mem::Device);
            l.idx_k_pool = ctx_.alloc(std::max<uint64_t>(max_blocks_, 1u) * idx_hd_ * 4, Mem::Device);
        } else {
            l.in_qkv = load_matrix(ctx_, st, p + "linear_attn.in_proj_qkv", conv_dim_, D_, false);
            l.in_z = load_matrix(ctx_, st, p + "linear_attn.in_proj_z", v_dim_, D_, false);
            l.in_b = load_matrix(ctx_, st, p + "linear_attn.in_proj_b", H_v_, D_, false);
            l.in_a = load_matrix(ctx_, st, p + "linear_attn.in_proj_a", H_v_, D_, false);
            l.out_proj = load_matrix(ctx_, st, p + "linear_attn.out_proj", D_, v_dim_, false);
            l.conv_w = load_conv_f32(ctx_, st, p + "linear_attn.conv1d.weight", conv_dim_, K_conv_);
            l.A_log = load_vector(ctx_, st, p + "linear_attn.A_log", H_v_);
            l.dt_bias = load_vector(ctx_, st, p + "linear_attn.dt_bias", H_v_);
            l.gdn_norm = load_vector(ctx_, st, p + "linear_attn.norm.weight", D_v_);
            l.conv_state = ctx_.alloc(uint64_t(K_conv_ - 1) * conv_dim_ * 4, Mem::Device);
            l.gdn_state = ctx_.alloc(uint64_t(H_v_) * D_k_ * D_v_ * 4, Mem::Device);
        }

        l.mlp_hc_norm = load_vector(ctx_, st, p + "mlp_hyper_connection.hc_norm.weight", hcs);
        l.mlp_mix_down = load_matrix(ctx_, st, p + "mlp_hyper_connection.input_mix_weight_down", hc_lowrank_, hcs, false);
        l.mlp_mix_up = load_matrix(ctx_, st, p + "mlp_hyper_connection.input_mix_weight_up", hcs, hc_lowrank_, false);
        l.mlp_inject = load_matrix(ctx_, st, p + "mlp_hyper_connection.block_inject_weight", hc_, hcs, false);

        if (!moe_) {
            l.gate = load_matrix(ctx_, st, p + "mlp.gate_proj", inter_, D_, false);
            l.up = load_matrix(ctx_, st, p + "mlp.up_proj", inter_, D_, false);
            l.down = load_matrix(ctx_, st, p + "mlp.down_proj", D_, inter_, false);
        } else {
            l.router = load_matrix(ctx_, st, p + "mlp.gate", experts_, D_, false);
            const bool stacked = st.find(p + "mlp.experts.gate_up_proj") != nullptr ||
                                 st.find(p + "mlp.experts.gate_up_proj.weight") != nullptr;
            if (stacked) {
                load_moe_gate_up(ctx_, st, p + "mlp.experts.gate_up_proj", experts_, moe_inter_, D_, l.exp_gate, l.exp_up);
                l.exp_down = load_moe_down(ctx_, st, p + "mlp.experts.down_proj", experts_, D_, moe_inter_);
            } else {
                std::vector<std::string> gate_bases, up_bases, down_bases;
                gate_bases.reserve(experts_);
                up_bases.reserve(experts_);
                down_bases.reserve(experts_);
                for (uint32_t e = 0; e < experts_; ++e) {
                    const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                    gate_bases.push_back(ep + "gate_proj");
                    up_bases.push_back(ep + "up_proj");
                    down_bases.push_back(ep + "down_proj");
                }
                l.exp_gate = load_stack(ctx_, st, gate_bases, moe_inter_, D_, false);
                l.exp_up = load_stack(ctx_, st, up_bases, moe_inter_, D_, false);
                l.exp_down = load_stack(ctx_, st, down_bases, D_, moe_inter_, false);
            }
            l.sh_gate = load_matrix(ctx_, st, p + "mlp.shared_expert.gate_proj", shared_inter_, D_, false);
            l.sh_up = load_matrix(ctx_, st, p + "mlp.shared_expert.up_proj", shared_inter_, D_, false);
            l.sh_down = load_matrix(ctx_, st, p + "mlp.shared_expert.down_proj", D_, shared_inter_, false);
            l.sh_gate_scalar = load_matrix(ctx_, st, p + "mlp.shared_expert_gate", 1, D_, false);
        }
    }
    final_hc_norm = load_vector(ctx_, st, front + "hyper_connection_mixer.hc_norm.weight", uint64_t(hc_) * D_);
    final_mix_down = load_matrix(ctx_, st, front + "hyper_connection_mixer.input_mix_weight_down", hc_lowrank_, uint64_t(hc_) * D_, false);
    final_mix_up = load_matrix(ctx_, st, front + "hyper_connection_mixer.input_mix_weight_up", uint64_t(hc_) * D_, hc_lowrank_, false);

    for (const auto& kv : st.all()) {
        const std::string& n = kv.first;
        if (kv.second.used) continue;
        if (n.size() > 19 && n.compare(n.size() - 19, 19, "rotary_emb.inv_freq") == 0) continue;
        if (n.size() > 12 && n.compare(n.size() - 12, 12, ".input_scale") == 0) continue;
        if (inner && (n.rfind("model.visual.", 0) == 0 || n.rfind("visual.", 0) == 0 ||
                      n.rfind("vision_tower.", 0) == 0 || n.rfind("multi_modal_projector.", 0) == 0)) continue;
        if (tied_ && !head_base.empty() && n.rfind(head_base + ".", 0) == 0) continue;
        refuse("the model holds " + n + ", which this engine doesn't know how to use");
    }

    /* Limits: chunk size, scratch memory, and workgroup counts (Vulkan guarantees at least 65535). */
    const uint64_t requested = std::min<uint64_t>(std::max<uint64_t>(env_u64("BE_PREFILL_CHUNK", 256), 1), 4096);
    uint64_t wsum = 0;
    auto addw = [&](uint64_t w) { wsum += w; };
    addw(D_);
    addw(uint64_t(hc_) * D_);
    addw(uint64_t(hc_) * D_);
    addw(hc_lowrank_);
    addw(uint64_t(hc_) * D_);
    addw(D_);
    addw(hc_);
    if (has_gdn_) {
        addw(conv_dim_);
        addw(conv_dim_);
        addw(v_dim_);
        addw(H_v_);
        addw(H_v_);
        addw(v_dim_);
        addw(v_dim_);
    }
    addw(D_);
    if (has_qsa_) {
        addw(5u * uint64_t(Hq_) * Hd_);
        addw(2u * uint64_t(Hkv_) * Hd_);
        addw((2u * uint64_t(idx_hq_) + 1u) * idx_hd_);
        addw(max_blocks_);
        addw(block_top_k_);
        addw(rotary_dim_);
    }
    if (has_ple_) {
        addw(uint64_t(hc_) * D_); /* ple_k_ */
        addw(uint64_t(hc_) * D_); /* ple_k_normed_ */
        addw(D_);                 /* ple_v_ */
        addw(uint64_t(hc_) * D_); /* ple_g_ */
        addw(uint64_t(hc_) * D_); /* ple_u_ */
        addw(uint64_t(ple_embed_dim_) * ple_layer_ids_.size()); /* ple_emb upload rows */
    }
    if (!moe_) {
        addw(inter_); addw(inter_); addw(inter_);
    } else {
        addw(experts_);
        addw(chosen_);
        addw(chosen_);
        addw(uint64_t(chosen_) * moe_inter_);
        addw(uint64_t(chosen_) * moe_inter_);
        addw(uint64_t(chosen_) * moe_inter_);
        addw(uint64_t(chosen_) * D_);
        addw(shared_inter_);
        addw(shared_inter_);
        addw(shared_inter_);
        addw(D_);
        addw(1);
    }
    const uint64_t per_row_bytes = wsum * 4 + 16;
    uint64_t cap = requested;
    if (per_row_bytes) cap = std::min(cap, ctx_.max_buffer / per_row_bytes);
    cap = std::min<uint64_t>(cap, 65535);
    if (hc_ && D_) cap = std::min(cap, (uint64_t(65535) * 64) / (uint64_t(hc_) * D_));
    cap = std::min(cap, (uint64_t(65535) * 64) / hc_lowrank_);
    cap = std::min(cap, (uint64_t(65535) * 64) / D_);
    cap = std::min(cap, (uint64_t(65535) * 256) / D_);
    const uint64_t sw_width = moe_ ? uint64_t(chosen_) * moe_inter_ : inter_;
    if (sw_width) cap = std::min(cap, (uint64_t(65535) * 256) / sw_width);
    if (moe_) cap = std::min<uint64_t>(cap, 65535u / std::max(chosen_, 1u));
    if (cap == 0) refuse("this device's limits are too small for a Qwen4 step");
    cap_ = static_cast<uint32_t>(cap);
    fixed_rows_ = env_u64("BE_PREFILL_CHUNK", 0) != 0;
    prompt_rows_ = fixed_rows_ ? cap_ : std::min(cap_, 32u);
    if (has_ple_) {
        const uint64_t ple_width = uint64_t(hc_) * D_;
        if (hc_ > 65535u || (ple_width + 63u) / 64u > 65535u || ple_width > UINT32_MAX) {
            refuse("this device's limits are too small for Qwen4 PLE workgroups");
        }
        if (uint64_t(cap_) * ple_embed_dim_ * 4 > ctx_.max_buffer ||
            uint64_t(ple_hist_len_) * ple_width * 4 > ctx_.max_buffer) {
            refuse("this device's buffers are too small for Qwen4 PLE");
        }
    }
    if (uint64_t(V_) * 4 > ctx_.max_buffer) refuse("vocab_size is larger than this device's buffers");

    auto scratch = [&](uint64_t width) { return ctx_.alloc(uint64_t(cap_) * width * 4, Mem::Device); };
    rows_ = ctx_.alloc(uint64_t(cap_) * 16, Mem::Upload);
    x_emb_ = scratch(D_);
    h_ = scratch(uint64_t(hc_) * D_);
    hc_normed_ = scratch(uint64_t(hc_) * D_);
    hc_low_ = scratch(hc_lowrank_);
    hc_mix_raw_ = scratch(uint64_t(hc_) * D_);
    x_sub_ = scratch(D_);
    hc_inj_raw_ = scratch(hc_);
    sub_out_ = scratch(D_);
    if (has_ple_) {
        ple_k_ = scratch(uint64_t(hc_) * D_);
        ple_k_normed_ = scratch(uint64_t(hc_) * D_);
        ple_v_ = scratch(D_);
        ple_g_ = scratch(uint64_t(hc_) * D_);
        ple_u_ = scratch(uint64_t(hc_) * D_);
        for (Layer& l : layers_) {
            if (!l.has_ple) continue;
            l.ple_emb = ctx_.alloc(uint64_t(cap_) * ple_embed_dim_ * 4, Mem::Upload);
        }
    }
    if (has_gdn_) {
        qkv_proj_ = scratch(conv_dim_);
        qkv_ = scratch(conv_dim_);
        z_ = scratch(v_dim_);
        bproj_ = scratch(H_v_);
        aproj_ = scratch(H_v_);
        gdn_y_ = scratch(v_dim_);
        gdn_out_ = scratch(v_dim_);
    }
    if (has_qsa_) {
        q_gate_ = scratch(2u * uint64_t(Hq_) * Hd_);
        k_proj_ = scratch(uint64_t(Hkv_) * Hd_);
        v_proj_ = scratch(uint64_t(Hkv_) * Hd_);
        q_rot_ = scratch(uint64_t(Hq_) * Hd_);
        attn_gate_ = scratch(uint64_t(Hq_) * Hd_);
        attn_out_ = scratch(uint64_t(Hq_) * Hd_);
        idx_qk_proj_ = scratch(uint64_t(idx_hq_ + 1u) * idx_hd_);
        idx_q_rot_ = scratch(uint64_t(idx_hq_) * idx_hd_);
        idx_scores_ = scratch(max_blocks_);
        top_blocks_ = scratch(block_top_k_);
        const uint64_t rope_bytes = uint64_t(cap_) * rotary_dim_ * 4;
        const uint64_t blk_rope_bytes = (uint64_t(cap_ / idx_compress_) + 1u) * rotary_dim_ * 4;
        if (rope_bytes > ctx_.max_buffer || blk_rope_bytes > ctx_.max_buffer) {
            refuse("this device's buffers are too small for the QSA RoPE tables");
        }
        rope_ = ctx_.alloc(rope_bytes, Mem::Upload);
        idx_block_rope_ = ctx_.alloc(blk_rope_bytes, Mem::Upload);
    }
    if (!moe_) {
        gate_ = scratch(inter_);
        up_ = scratch(inter_);
        act_ = scratch(inter_);
    } else {
        router_ = scratch(experts_);
        expert_ids_ = scratch(chosen_);
        expert_w_ = scratch(chosen_);
        exp_gate_ = scratch(uint64_t(chosen_) * moe_inter_);
        exp_up_ = scratch(uint64_t(chosen_) * moe_inter_);
        exp_act_ = scratch(uint64_t(chosen_) * moe_inter_);
        exp_out_ = scratch(uint64_t(chosen_) * D_);
        sh_gate_ = scratch(shared_inter_);
        sh_up_ = scratch(shared_inter_);
        sh_act_ = scratch(shared_inter_);
        sh_out_ = scratch(D_);
        sh_logit_ = scratch(1);
    }
    logits_ = ctx_.alloc(uint64_t(V_) * 4, Mem::Device);
    logits_back_ = ctx_.alloc(uint64_t(V_) * 4, Mem::Readback);
    out_tok_ = ctx_.alloc(4, Mem::Readback);

    const uint64_t conv_bytes = has_gdn_ ? uint64_t(K_conv_ - 1) * conv_dim_ * 4 : 0;
    const uint64_t gdn_bytes = has_gdn_ ? uint64_t(H_v_) * D_k_ * D_v_ * 4 : 0;
    const uint64_t ple_state_bytes = has_ple_ && ple_hist_len_ > 0
        ? uint64_t(ple_hist_len_) * uint64_t(hc_) * D_ * 4 : 0;
    const uint64_t qsa_state_bytes = has_qsa_
        ? 2u * uint64_t(max_seq_) * Hkv_ * Hd_ * 4 + uint64_t(max_seq_) * idx_hd_ * 4 + uint64_t(max_blocks_) * idx_hd_ * 4
        : 0;
    state_bytes_ = 0;
    for (uint32_t i = 0; i < L_; ++i) {
        state_bytes_ += is_qsa[i] ? qsa_state_bytes : (conv_bytes + gdn_bytes);
        if (layers_[i].has_ple) state_bytes_ += ple_state_bytes;
    }
    const uint64_t zbytes = std::max<uint64_t>(uint64_t(cap_) * D_ * 4,
        std::max(std::max(conv_bytes, gdn_bytes), ple_state_bytes));
    zero_ = ctx_.alloc(zbytes, Mem::Device);
    std::vector<float> zeros(static_cast<size_t>(zbytes / 4), 0.0f);
    ctx_.upload(zero_, 0, zeros.data(), zbytes);
    dummy_ = ctx_.alloc(4, Mem::Device);
    const float zero_f = 0.0f;
    ctx_.upload(dummy_, 0, &zero_f, 4);

    uint64_t sets = parts_of(embed_) + 1; /* embed + repeat */
    for (const Layer& l : layers_) {
        if (l.has_ple) {
            sets += recorded_parts_of(l.ple_key_proj) + recorded_parts_of(l.ple_value_proj) +
                    5u + (ple_hist_len_ > 0 ? 1u : 0u);
        }
        sets += 1 + recorded_parts_of(l.attn_mix_down) + recorded_parts_of(l.attn_mix_up) + recorded_parts_of(l.attn_inject) + 2;
        if (l.is_qsa) {
            sets += recorded_parts_of(l.q_proj) + recorded_parts_of(l.k_proj) + recorded_parts_of(l.v_proj) +
                    recorded_parts_of(l.o_proj) + recorded_parts_of(l.idx_qk_proj) + 8; /* 7 QSA shaders + hc_inject */
        } else {
            sets += recorded_parts_of(l.in_qkv) + recorded_parts_of(l.in_z) + recorded_parts_of(l.in_b) +
                    recorded_parts_of(l.in_a) + recorded_parts_of(l.out_proj) + 4;
        }
        sets += 1 + recorded_parts_of(l.mlp_mix_down) + recorded_parts_of(l.mlp_mix_up) + recorded_parts_of(l.mlp_inject) + 2;
        if (!moe_) {
            sets += recorded_parts_of(l.gate) + recorded_parts_of(l.up) + recorded_parts_of(l.down) + 1;
        } else {
            sets += recorded_parts_of(l.router) + 1 + parts_of(l.exp_gate) + parts_of(l.exp_up) + parts_of(l.exp_down) + 1 +
                    recorded_parts_of(l.sh_gate) + recorded_parts_of(l.sh_up) + recorded_parts_of(l.sh_down) +
                    recorded_parts_of(l.sh_gate_scalar) + 1 + 2;
        }
        sets += 1; /* mlp inject */
    }
    sets += 3 + recorded_parts_of(final_mix_down) + recorded_parts_of(final_mix_up);
    sets += recorded_parts_of(tied_ ? embed_ : head_) + 1;
    if (sets > UINT32_MAX) refuse("this model needs too many descriptor sets for one step");

    cb_ = ctx_.new_cmd();
    pool_ = ctx_.new_pool(static_cast<uint32_t>(sets));
    if (has_ple_) st_ple_ = std::move(st_holder);
    reset_state();

    std::fprintf(stderr, "BloodEngine Vulkan: Qwen4 %s on %.*s, context %u, recurrent state %.2f MiB\n",
                 base_type.c_str(), static_cast<int>(ctx_.info.name_len), reinterpret_cast<const char*>(ctx_.info.name),
                 max_seq_, static_cast<double>(state_bytes_) / (1024.0 * 1024.0));
}

void Qwen4Model::pace(uint32_t rows, double slowest_ms) {
    constexpr double aim_ms = 250.0;
    if (fixed_rows_ || (rows < prompt_rows_ && slowest_ms <= aim_ms)) return; /* a short piece says little about a full one */
    const double want = std::min({rows * aim_ms / std::max(slowest_ms, 0.01), rows * 4.0, static_cast<double>(cap_)});
    const uint32_t whole = static_cast<uint32_t>(want) / 4 * 4; /* the matrix shaders take four rows at a time */
    const uint32_t next = std::min(std::max(whole, 4u), cap_);
    if (next != prompt_rows_ && env_u64("BE_VULKAN_VERBOSE", 0)) {
        std::fprintf(stderr, "BloodEngine Vulkan: %u prompt tokens took %.0f ms in the slowest submission, next piece %u\n",
                     rows, slowest_ms, next);
    }
    prompt_rows_ = next;
}

void Qwen4Model::step(const int32_t* tokens, uint32_t rows, uint32_t outputs, bool want_logits) {
    if (rows == 0 || rows > cap_ || outputs > 1 || outputs > rows) throw std::logic_error("bad step size");
    if (!pool_) throw std::runtime_error("model is not loaded");
    if (uint64_t(pos_) + rows > max_seq_) throw std::logic_error("context is full");
    const uint32_t M = rows;
    for (uint32_t m = 0; m < M; ++m) {
        if (tokens[m] < 0 || static_cast<uint32_t>(tokens[m]) >= V_) throw std::logic_error("token out of range");
        const uint32_t r[4] = {static_cast<uint32_t>(tokens[m]), 0u, 0u, 0u};
        std::memcpy(rows_.mapped + 16u * m, r, 16);
    }

    uint32_t step_b_begin = 0, step_b_count = 0;
    if (has_qsa_) {
        float* rope = reinterpret_cast<float*>(rope_.mapped);
        for (uint32_t m = 0; m < M; ++m) {
            fill_qwen4_rope_row(inv_freq_, static_cast<double>(pos_ + m),
                                rope + static_cast<size_t>(m) * rotary_dim_, rope_scale_);
        }
        step_b_begin = pos_ / idx_compress_;
        const uint32_t b_end = (pos_ + M) / idx_compress_;
        if (b_end > step_b_begin) {
            step_b_count = b_end - step_b_begin;
            float* block_rope = reinterpret_cast<float*>(idx_block_rope_.mapped);
            for (uint32_t bi = 0; bi < step_b_count; ++bi) {
                const double bpos = static_cast<double>(step_b_begin + bi) * static_cast<double>(idx_compress_);
                fill_qwen4_rope_row(inv_freq_, bpos, block_rope + static_cast<size_t>(bi) * rotary_dim_, rope_scale_);
            }
        }
    }
    bool qsa_sparse_step = false;
    if (has_qsa_ && max_blocks_ > 0) qsa_sparse_step = (pos_ + M) / idx_compress_ > block_top_k_;

    struct PleUpdate { uint32_t li; std::vector<int32_t> hist; };
    std::vector<PleUpdate> ple_updates;
    if (has_ple_) {
        ple_updates.reserve(ple_layer_ids_.size());
        std::vector<float> staging;
        const uint32_t context_len = ple_ngram_size_ - 1u;
        for (uint32_t li = 0; li < L_; ++li) {
            Layer& l = layers_[li];
            if (!l.has_ple) continue;
            std::vector<int32_t> hist = l.ple_hist;
            float* dst = nullptr;
            if (l.ple_emb.mapped) {
                dst = reinterpret_cast<float*>(l.ple_emb.mapped);
            } else {
                staging.resize(static_cast<size_t>(M) * ple_embed_dim_);
                dst = staging.data();
            }
            for (uint32_t m = 0; m < M; ++m) {
                int32_t stok[16];
                stok[0] = tokens[m];
                bool hit_eos = false;
                for (uint32_t shift = 1; shift < ple_ngram_size_; ++shift) {
                    const int32_t prev = hist[context_len - shift];
                    if (prev == ple_eos_id_) hit_eos = true;
                    stok[shift] = hit_eos ? ple_eos_id_ : prev;
                }
                uint64_t u[16];
                for (uint32_t k = 0; k < ple_ngram_size_; ++k) {
                    u[k] = static_cast<uint64_t>(static_cast<int64_t>(stok[k])) *
                           static_cast<uint64_t>(l.ple_mults[k]);
                }
                uint64_t mixed = u[0];
                uint32_t h = 0;
                for (uint32_t ngram = 2; ngram <= ple_ngram_size_; ++ngram) {
                    mixed ^= u[ngram - 1u];
                    int64_t sm = 0;
                    std::memcpy(&sm, &mixed, sizeof(sm));
                    for (uint32_t j = 0; j < ple_heads_per_ngram_; ++j, ++h) {
                        const int64_t prime = l.ple_vocab_sizes[h];
                        int64_t rem = sm % prime;
                        if (rem < 0) rem += prime;
                        const uint64_t row = static_cast<uint64_t>(rem) + l.ple_head_offsets[h];
                        gather_ple_row(l.ple_table, row,
                                       dst + static_cast<size_t>(m) * ple_embed_dim_ +
                                           static_cast<size_t>(h) * ple_head_dim_);
                    }
                }
                if (context_len > 0) {
                    for (uint32_t j = 0; j + 1 < context_len; ++j) hist[j] = hist[j + 1];
                    hist[context_len - 1] = tokens[m];
                }
            }
            if (!l.ple_emb.mapped) {
                ctx_.upload(l.ple_emb, 0, staging.data(), static_cast<VkDeviceSize>(M) * ple_embed_dim_ * 4u);
            }
            ple_updates.push_back(PleUpdate{li, std::move(hist)});
        }
    }

    ctx_.reset_pool(pool_);
    ctx_.begin(cb_, true);
    VkCommandBuffer cb = cb_;
    VkDescriptorPool pool = pool_;
    const auto barrier = [&]() { ctx_.compute_barrier(cb); };
    const bool split = M > 1;
    double slowest_ms = 0.0;
    const auto submit = [&] {
        const auto t0 = std::chrono::steady_clock::now();
        ctx_.end_submit_wait(cb_);
        slowest_ms = std::max(slowest_ms,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    };

    auto act_add = [&](uint32_t mode, uint32_t n0, uint32_t n1, uint32_t n2, const Buf& a, const Buf& b, const Buf& c) {
        const struct { uint32_t mode, n0, n1, n2; } pc{mode, n0, n1, n2};
        const uint64_t count = mode == 0u ? uint64_t(n0) * n1 * n2 : (mode == 1u ? n0 : uint64_t(n0) * n1);
        const uint32_t gx = static_cast<uint32_t>((count + 63u) / 64u);
        if (gx == 0) return;
        ctx_.dispatch(cb, pool, PIPE_QWEN4_ACT_ADD, {&a, &b, &c}, &pc, sizeof(pc), gx);
    };
    auto hc_norm = [&](const Buf& x, const Buf& w, const Buf& y, uint32_t m_rows) {
        const struct { uint32_t M, hc_count, D; float eps; } pc{m_rows, hc_, D_, eps_};
        ctx_.dispatch(cb, pool, PIPE_QWEN4_HC_NORM, {&x, &w, &y}, &pc, sizeof(pc), hc_, m_rows);
    };
    auto hc_mix = [&](const Buf& normed, const Buf& mix_raw, const Buf& mixed, uint32_t m_rows) {
        const struct { uint32_t M, hc_count, D; } pc{m_rows, hc_, D_};
        ctx_.dispatch(cb, pool, PIPE_QWEN4_HC_MIX, {&normed, &mix_raw, &mixed}, &pc, sizeof(pc), (D_ + 63u) / 64u, m_rows);
    };
    auto hc_inject = [&](const Buf& hbuf, const Buf& sub, const Buf& inj, uint32_t m_rows) {
        const struct { uint32_t M, hc_count, D; float scale; } pc{m_rows, hc_, D_, 1.0f / static_cast<float>(hc_)};
        ctx_.dispatch(cb, pool, PIPE_QWEN4_HC_INJECT, {&hbuf, &sub, &inj}, &pc, sizeof(pc), (D_ + 63u) / 64u, m_rows);
    };

    for (const auto& p : embed_.parts) {
        const struct { uint32_t M, N, K, fmt, bits, gs, wpr, gpr, sb_fmt, row0; float emb_scale; } pc{
            M, p.rows, embed_.K, embed_.fmt, embed_.bits, embed_.gs, embed_.wpr, embed_.gpr, embed_.sb_fmt, p.row0, 1.0f};
        const Buf& s = (embed_.fmt == FMT_AFFINE || embed_.fmt == FMT_FP8) ? p.s : p.w;
        const Buf& b = embed_.fmt == FMT_AFFINE ? p.b : p.w;
        ctx_.dispatch(cb, pool, PIPE_EMBED, {&rows_, &p.w, &s, &b, &x_emb_}, &pc, sizeof(pc), (D_ + 63u) / 64u, M);
    }
    barrier();
    act_add(0, M, hc_, D_, h_, x_emb_, dummy_);
    barrier();

    for (uint32_t li = 0; li < L_; ++li) {
        const Layer& l = layers_[li];
        const uint32_t hc_rows = M * hc_lowrank_;

        if (l.has_ple) {
            const uint32_t C = hc_ * D_;
            record_linear(ctx_, cb, pool, l.ple_key_proj, l.ple_emb, ple_k_, M, 0);
            record_linear(ctx_, cb, pool, l.ple_value_proj, l.ple_emb, ple_v_, M, 0);
            hc_norm(h_, l.ple_norm_query, hc_normed_, M);
            barrier();
            hc_norm(ple_k_, l.ple_norm_key, ple_k_normed_, M);
            barrier();
            {
                const struct { uint32_t M, hc_count, D; } pc{M, hc_, D_};
                static_assert(sizeof(pc) == 12, "ple_gate push constants must be 12 bytes");
                ctx_.dispatch(cb, pool, PIPE_QWEN4_PLE_GATE,
                              {&ple_k_normed_, &hc_normed_, &ple_v_, &ple_g_}, &pc, sizeof(pc), hc_, M);
            }
            barrier();
            hc_norm(ple_g_, l.ple_norm_conv, ple_u_, M);
            barrier();
            {
                const struct { uint32_t M, C, K, dilation; } pc{M, C, ple_conv_k_, ple_dilation_};
                static_assert(sizeof(pc) == 16, "ple_conv_add push constants must be 16 bytes");
                const Buf& st_buf = ple_hist_len_ > 0 ? l.ple_conv_state : dummy_;
                ctx_.dispatch(cb, pool, PIPE_QWEN4_PLE_CONV_ADD,
                              {&h_, &ple_g_, &ple_u_, &l.ple_conv_w, &st_buf}, &pc, sizeof(pc),
                              (C + 63u) / 64u, M);
            }
            barrier();
            if (ple_hist_len_ > 0) {
                const struct { uint32_t M, C, hist_len; } pc{M, C, ple_hist_len_};
                static_assert(sizeof(pc) == 12, "ple_conv_update push constants must be 12 bytes");
                ctx_.dispatch(cb, pool, PIPE_QWEN4_PLE_CONV_UPDATE, {&ple_u_, &l.ple_conv_state},
                              &pc, sizeof(pc), (C + 63u) / 64u);
                barrier();
            }
        }

        /* Attention hyper-connection. */
        hc_norm(h_, l.attn_hc_norm, hc_normed_, M);
        barrier();
        record_linear(ctx_, cb, pool, l.attn_mix_down, hc_normed_, hc_low_, M, 0, 1.0f / static_cast<float>(hc_));
        record_linear(ctx_, cb, pool, l.attn_inject, hc_normed_, hc_inj_raw_, M, 0);
        barrier();
        act_add(1, hc_rows, 0, 0, hc_low_, dummy_, dummy_);
        barrier();
        record_linear(ctx_, cb, pool, l.attn_mix_up, hc_low_, hc_mix_raw_, M, 0);
        barrier();
        hc_mix(hc_normed_, hc_mix_raw_, x_sub_, M);
        barrier();

        if (l.is_qsa) {
            /* Qwen4 QSA indexed attention. */
            record_linear(ctx_, cb, pool, l.q_proj, x_sub_, q_gate_, M, 0);
            record_linear(ctx_, cb, pool, l.k_proj, x_sub_, k_proj_, M, 0);
            record_linear(ctx_, cb, pool, l.v_proj, x_sub_, v_proj_, M, 0);
            record_linear(ctx_, cb, pool, l.idx_qk_proj, x_sub_, idx_qk_proj_, M, 0);
            barrier();
            {
                const struct { uint32_t M, Hq, Hd, rotary_dim; float eps; } pc{M, Hq_, Hd_, rotary_dim_, eps_};
                ctx_.dispatch(cb, pool, PIPE_QWEN4_QSA_PREP_Q,
                              {&q_gate_, &l.q_norm, &rope_, &q_rot_, &attn_gate_}, &pc, sizeof(pc), Hq_, M);
            }
            {
                const struct { uint32_t M, start_pos, Hkv, Hd, rotary_dim; float eps; } pc{
                    M, pos_, Hkv_, Hd_, rotary_dim_, eps_};
                ctx_.dispatch(cb, pool, PIPE_QWEN4_QSA_PREP_KV,
                              {&k_proj_, &v_proj_, &l.k_norm, &rope_, &l.k_cache, &l.v_cache}, &pc, sizeof(pc), Hkv_, M);
            }
            {
                const struct { uint32_t M, start_pos, idx_hq, idx_hd, rotary_dim; float eps; } pc{
                    M, pos_, idx_hq_, idx_hd_, rotary_dim_, eps_};
                ctx_.dispatch(cb, pool, PIPE_QWEN4_IDX_PREP_QK,
                              {&idx_qk_proj_, &l.idx_q_norm, &rope_, &idx_q_rot_, &l.idx_k_raw},
                              &pc, sizeof(pc), idx_hq_ + 1u, M);
            }
            barrier();
            if (step_b_count > 0) {
                const struct { uint32_t b_begin, b_count, compress_ratio, idx_hd, rotary_dim; float eps; } pc{
                    step_b_begin, step_b_count, idx_compress_, idx_hd_, rotary_dim_, eps_};
                ctx_.dispatch(cb, pool, PIPE_QWEN4_IDX_POOL,
                              {&l.idx_k_raw, &l.idx_k_norm, &idx_block_rope_, &l.idx_k_pool}, &pc, sizeof(pc), step_b_count);
                barrier();
            }
            if (qsa_sparse_step) {
                const struct { uint32_t M, start_pos, idx_hq, idx_hd, compress_ratio, max_blocks; float inv_sqrt_hd; } pc{
                    M, pos_, idx_hq_, idx_hd_, idx_compress_, max_blocks_,
                    static_cast<float>(1.0 / std::sqrt(static_cast<double>(idx_hd_)))};
                ctx_.dispatch(cb, pool, PIPE_QWEN4_IDX_SCORE,
                              {&idx_q_rot_, &l.idx_k_pool, &idx_scores_}, &pc, sizeof(pc),
                              (max_blocks_ + 63u) / 64u, M);
                barrier();
                const struct { uint32_t M, start_pos, compress_ratio, block_top_k, max_blocks; } tpc{
                    M, pos_, idx_compress_, block_top_k_, max_blocks_};
                ctx_.dispatch(cb, pool, PIPE_QWEN4_IDX_TOPK, {&idx_scores_, &top_blocks_}, &tpc, sizeof(tpc), M);
                barrier();
            }
            {
                const struct { uint32_t M, start_pos, Hq, Hkv, Hd, compress_ratio, block_top_k, sparse; float scale; } pc{
                    M, pos_, Hq_, Hkv_, Hd_, idx_compress_, block_top_k_, qsa_sparse_step ? 1u : 0u,
                    static_cast<float>(1.0 / std::sqrt(static_cast<double>(Hd_)))};
                const Buf& tb = qsa_sparse_step ? top_blocks_ : dummy_;
                ctx_.dispatch(cb, pool, PIPE_QWEN4_QSA_SDPA,
                              {&q_rot_, &l.k_cache, &l.v_cache, &attn_gate_, &tb, &attn_out_}, &pc, sizeof(pc), Hq_, M);
            }
            barrier();
            record_linear(ctx_, cb, pool, l.o_proj, attn_out_, sub_out_, M, 0);
            barrier();
        } else {
            /* Gated DeltaNet linear attention. */
            record_linear(ctx_, cb, pool, l.in_qkv, x_sub_, qkv_proj_, M, 0);
            record_linear(ctx_, cb, pool, l.in_z, x_sub_, z_, M, 0);
            record_linear(ctx_, cb, pool, l.in_b, x_sub_, bproj_, M, 0);
            record_linear(ctx_, cb, pool, l.in_a, x_sub_, aproj_, M, 0);
            barrier();
            const struct { uint32_t M, C, K_conv, apply_silu; } conv_pc{M, conv_dim_, K_conv_, 1u};
            ctx_.dispatch(cb, pool, PIPE_QWEN4_CONV1D_SILU, {&qkv_proj_, &l.conv_w, &l.conv_state, &qkv_},
                          &conv_pc, sizeof(conv_pc), (conv_dim_ + 63u) / 64u);
            barrier();
            const struct { uint32_t M, H_k, H_v, D_k, D_v, tiled_v; float l2_eps; } gdn_pc{
                M, H_k_, H_v_, D_k_, D_v_, 0u, 1e-6f};
            ctx_.dispatch(cb, pool, PIPE_QWEN4_GDN_RECURRENCE,
                          {&qkv_, &aproj_, &bproj_, &l.A_log, &l.dt_bias, &l.gdn_state, &gdn_y_},
                          &gdn_pc, sizeof(gdn_pc), H_v_);
            barrier();
            const struct { uint32_t M, H_v, D_v; float eps; uint32_t z_sigmoid; } norm_pc{
                M, H_v_, D_v_, eps_, z_sigmoid_ ? 1u : 0u};
            ctx_.dispatch(cb, pool, PIPE_QWEN4_GATED_RMSNORM, {&gdn_y_, &z_, &l.gdn_norm, &gdn_out_},
                          &norm_pc, sizeof(norm_pc), H_v_, M);
            barrier();
            record_linear(ctx_, cb, pool, l.out_proj, gdn_out_, sub_out_, M, 0);
            barrier();
        }
        hc_inject(h_, sub_out_, hc_inj_raw_, M);
        barrier();

        /* MLP hyper-connection. */
        hc_norm(h_, l.mlp_hc_norm, hc_normed_, M);
        barrier();
        record_linear(ctx_, cb, pool, l.mlp_mix_down, hc_normed_, hc_low_, M, 0, 1.0f / static_cast<float>(hc_));
        record_linear(ctx_, cb, pool, l.mlp_inject, hc_normed_, hc_inj_raw_, M, 0);
        barrier();
        act_add(1, hc_rows, 0, 0, hc_low_, dummy_, dummy_);
        barrier();
        record_linear(ctx_, cb, pool, l.mlp_mix_up, hc_low_, hc_mix_raw_, M, 0);
        barrier();
        hc_mix(hc_normed_, hc_mix_raw_, x_sub_, M);
        barrier();

        if (!moe_) {
            record_linear(ctx_, cb, pool, l.gate, x_sub_, gate_, M, 0);
            record_linear(ctx_, cb, pool, l.up, x_sub_, up_, M, 0);
            barrier();
            const uint32_t cnt = M * inter_;
            ctx_.dispatch(cb, pool, PIPE_SWIGLU, {&gate_, &up_, &act_}, &cnt, 4, (cnt + 255u) / 256u);
            barrier();
            record_linear(ctx_, cb, pool, l.down, act_, sub_out_, M, 0);
            barrier();
        } else {
            record_linear(ctx_, cb, pool, l.router, x_sub_, router_, M, 0);
            barrier();
            const uint32_t choose_pc[4] = {M, experts_, chosen_, norm_topk_ ? 1u : 0u};
            ctx_.dispatch(cb, pool, PIPE_EXPERT_CHOOSE, {&router_, &expert_ids_, &expert_w_}, choose_pc, sizeof(choose_pc), M);
            barrier();
            const auto through = [&](const Matrix& mat, const Buf& x, const Buf& y, uint32_t out_rows, bool x_per_choice) {
                for (const auto& p : mat.parts) {
                    const uint32_t pc[13] = {M * chosen_, p.rows, mat.K, mat.fmt, mat.bits, mat.gs, mat.wpr, mat.gpr,
                                             mat.sb_fmt, out_rows, p.row0, chosen_, x_per_choice ? 1u : 0u};
                    const Buf& s = (mat.fmt == FMT_AFFINE || mat.fmt == FMT_FP8) ? p.s : p.w;
                    const Buf& b = mat.fmt == FMT_AFFINE ? p.b : p.w;
                    ctx_.dispatch(cb, pool, PIPE_EXPERT_LINEAR, {&x, &p.w, &s, &b, &y, &expert_ids_}, pc, sizeof(pc),
                                  (out_rows + 63u) / 64u, M * chosen_);
                }
            };
            through(l.exp_gate, x_sub_, exp_gate_, moe_inter_, false);
            through(l.exp_up, x_sub_, exp_up_, moe_inter_, false);
            barrier();
            const uint32_t exp_cnt = M * chosen_ * moe_inter_;
            ctx_.dispatch(cb, pool, PIPE_SWIGLU, {&exp_gate_, &exp_up_, &exp_act_}, &exp_cnt, 4, (exp_cnt + 255u) / 256u);
            barrier();
            through(l.exp_down, exp_act_, exp_out_, D_, true);
            barrier();

            record_linear(ctx_, cb, pool, l.sh_gate, x_sub_, sh_gate_, M, 0);
            record_linear(ctx_, cb, pool, l.sh_up, x_sub_, sh_up_, M, 0);
            record_linear(ctx_, cb, pool, l.sh_gate_scalar, x_sub_, sh_logit_, M, 0);
            barrier();
            const uint32_t sh_cnt = M * shared_inter_;
            ctx_.dispatch(cb, pool, PIPE_SWIGLU, {&sh_gate_, &sh_up_, &sh_act_}, &sh_cnt, 4, (sh_cnt + 255u) / 256u);
            barrier();
            record_linear(ctx_, cb, pool, l.sh_down, sh_act_, sh_out_, M, 0);
            barrier();

            ctx_.barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            ctx_.copy(cb, zero_, sub_out_, uint64_t(M) * D_ * 4);
            ctx_.barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            const uint32_t add_pc[3] = {M * D_, D_, chosen_};
            ctx_.dispatch(cb, pool, PIPE_EXPERT_ADD, {&sub_out_, &exp_out_, &expert_w_}, add_pc, sizeof(add_pc),
                          (M * D_ + 255u) / 256u);
            barrier();
            act_add(2, M, D_, 0, sub_out_, sh_out_, sh_logit_);
            barrier();
        }

        hc_inject(h_, sub_out_, hc_inj_raw_, M);
        barrier();
        if (split) {
            submit();
            ctx_.begin(cb_, true);
        }
    }

    /* Final hyper-connection mix (no injection, use_combine = false). */
    hc_norm(h_, final_hc_norm, hc_normed_, M);
    barrier();
    record_linear(ctx_, cb, pool, final_mix_down, hc_normed_, hc_low_, M, 0, 1.0f / static_cast<float>(hc_));
    barrier();
    act_add(1, M * hc_lowrank_, 0, 0, hc_low_, dummy_, dummy_);
    barrier();
    record_linear(ctx_, cb, pool, final_mix_up, hc_low_, hc_mix_raw_, M, 0);
    barrier();
    hc_mix(hc_normed_, hc_mix_raw_, x_sub_, M);

    if (outputs > 0) {
        barrier();
        const Matrix& hd = tied_ ? embed_ : head_;
        record_linear(ctx_, cb, pool, hd, x_sub_, logits_, 1, M - 1);
        ctx_.barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        const uint32_t arg_pc[2] = {V_, 1u};
        ctx_.dispatch(cb, pool, PIPE_ARGMAX, {&logits_, &out_tok_}, arg_pc, sizeof(arg_pc), 1);
        if (want_logits) ctx_.copy(cb, logits_, logits_back_, uint64_t(V_) * 4);
        ctx_.barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    } else {
        barrier();
    }
    submit();
    pos_ += rows;
    for (PleUpdate& u : ple_updates) layers_[u.li].ple_hist = std::move(u.hist);
    if (split) pace(M, slowest_ms);
    if (outputs > 0) {
        ctx_.invalidate(out_tok_);
        if (want_logits) ctx_.invalidate(logits_back_);
    }
}

} // namespace bloodengine::vulkan

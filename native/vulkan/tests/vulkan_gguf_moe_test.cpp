/* CPU-only checks of the qwen3moe GGUF loader: metadata, expert order, repacking, splitting and the memory warning. MIT License. */
#include "gguf_moe_model.h"
#include <functional>
#include <iostream>

using namespace bloodengine::vulkan;
using Bytes = std::vector<uint8_t>;

static unsigned passed = 0;
static void require(bool ok, const std::string& name) {
    if (!ok) throw std::runtime_error(name);
    ++passed;
}

static void put(Bytes& out, uint64_t val, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) out.push_back(static_cast<uint8_t>(val >> (8 * i)));
}
static void str(Bytes& out, const std::string& v) {
    put(out, v.size(), 8);
    out.insert(out.end(), v.begin(), v.end());
}

/* Exact FP16 powers of two, 2^e for e in -14..15. */
static uint16_t half_pow2(int e) { return static_cast<uint16_t>((e + 15) << 10); }
static void set_half(uint8_t* p, uint16_t h) { p[0] = h & 0xff; p[1] = h >> 8; }

/* A value pattern that differs per expert, per row and per column, so swaps and transposes show. */
static uint32_t mix(uint32_t e, uint32_t n, uint32_t k) {
    uint32_t x = e * 0x9E3779B1u ^ (n + 1) * 0x85EBCA77u ^ (k + 7) * 0xC2B2AE3Du;
    x ^= x >> 15; x *= 0x2C1B3C6Du; x ^= x >> 12;
    return x;
}

/* Encode one row from known logical codes and scales, and return the values it stands for. */
static Bytes encode_row(uint32_t ty, uint32_t e, uint32_t n, uint32_t K, std::vector<float>& want) {
    want.assign(K, 0.0f);
    const int ex = -6 + static_cast<int>((e + n) % 5);
    const float d = std::ldexp(1.0f, ex);
    Bytes out;
    if (ty == 8) {
        out.assign(K / 32 * 34, 0);
        for (uint32_t g = 0; g < K / 32; ++g) {
            uint8_t* b = out.data() + g * 34;
            set_half(b, half_pow2(ex));
            for (uint32_t j = 0; j < 32; ++j) {
                const int q = static_cast<int>(mix(e, n, g * 32 + j) & 255u) - 128;
                b[2 + j] = static_cast<uint8_t>(q);
                want[g * 32 + j] = d * q;
            }
        }
    } else if (ty == 12) {
        out.assign(K / 256 * 144, 0);
        for (uint32_t i = 0; i < K / 256; ++i) {
            uint8_t* b = out.data() + i * 144;
            set_half(b, half_pow2(ex)); set_half(b + 2, half_pow2(ex - 1));
            for (uint32_t g = 0; g < 8; ++g) {
                const uint32_t sc = 1 + mix(e, n, 1000 + i * 8 + g) % 63, mn = mix(e, n, 2000 + i * 8 + g) & 63u;
                if (g < 4) { b[4 + g] |= sc; b[8 + g] |= mn; }
                else { b[g] |= (sc >> 4) << 6; b[4 + g] |= (mn >> 4) << 6; b[8 + g] = (sc & 15u) | ((mn & 15u) << 4); }
                for (uint32_t j = 0; j < 32; ++j) {
                    const uint32_t k = i * 256 + g * 32 + j, q = mix(e, n, k) & 15u;
                    b[16 + (g / 2) * 32 + j] |= q << ((g & 1u) * 4);
                    want[k] = d * sc * q - d / 2 * mn;
                }
            }
        }
    } else if (ty == 14) {
        out.assign(K / 256 * 210, 0);
        for (uint32_t i = 0; i < K / 256; ++i) {
            uint8_t* b = out.data() + i * 210;
            set_half(b + 208, half_pow2(ex));
            int sc[16];
            for (uint32_t g = 0; g < 16; ++g) {
                sc[g] = static_cast<int>(mix(e, n, 3000 + i * 16 + g) & 255u) - 128;
                b[192 + g] = static_cast<uint8_t>(sc[g]);
            }
            for (uint32_t j = 0; j < 256; ++j) {
                const uint32_t q = mix(e, n, i * 256 + j) & 63u, half = j / 128, quad = (j % 128) / 32, lane = j % 32;
                b[half * 64 + (quad & 1u) * 32 + lane] |= (q & 15u) << ((quad / 2) * 4);
                b[128 + half * 32 + lane] |= (q >> 4) << (2 * quad);
                want[i * 256 + j] = d * sc[j / 16] * (static_cast<int>(q) - 32);
            }
        }
    } else {
        for (uint32_t k = 0; k < K; ++k) put(out, 0x3f800000u, 4);
    }
    return out;
}

struct Spec {
    std::string arch = "qwen3moe";
    uint32_t file_type = 7, ty = 8, down_ty = 8;
    uint32_t H = 96, F = 64, E = 5, used = 2, L = 2, V = 7;
    bool arch_last = false;
    std::map<std::string, Bytes> meta; /* full key -> type and value; empty removes it */
    std::function<void(std::string&, std::vector<uint64_t>&, uint32_t&)> edit;
};

static Bytes m_int(uint32_t v) { Bytes b; put(b, 4, 4); put(b, v, 4); return b; }
static Bytes m_bool(bool v) { Bytes b; put(b, 7, 4); put(b, v, 1); return b; }
static Bytes m_str(const std::string& v) { Bytes b; put(b, 8, 4); str(b, v); return b; }
static Bytes m_real(float v) { Bytes b; put(b, 6, 4); uint32_t raw; std::memcpy(&raw, &v, 4); put(b, raw, 4); return b; }

static Spec q4_spec() {
    Spec s; s.file_type = 15; s.ty = 12; s.down_ty = 14; s.H = 512; s.F = 256; s.E = 3; s.L = 1; s.V = 3;
    return s;
}

static Bytes fixture(const Spec& s) {
    const std::string a = s.arch + ".";
    std::map<std::string, Bytes> meta = {
        {"general.file_type", m_int(s.file_type)}, {a + "embedding_length", m_int(s.H)}, {a + "block_count", m_int(s.L)},
        {a + "attention.head_count", m_int(4)}, {a + "attention.head_count_kv", m_int(2)},
        {a + "attention.key_length", m_int(s.H / 4)}, {a + "attention.value_length", m_int(s.H / 4)},
        {a + "feed_forward_length", m_int(s.F * s.used)}, {a + "context_length", m_int(128)},
        {a + "attention.layer_norm_rms_epsilon", m_real(1e-6f)}, {a + "rope.freq_base", m_real(1000000.0f)},
        {a + "expert_count", m_int(s.E)}, {a + "expert_used_count", m_int(s.used)}, {a + "expert_feed_forward_length", m_int(s.F)},
    };
    Bytes tokens; put(tokens, 9, 4); put(tokens, 8, 4); put(tokens, 2, 8); str(tokens, "a"); str(tokens, "b");
    meta["tokenizer.ggml.tokens"] = tokens;
    for (const auto& kv : s.meta) { if (kv.second.empty()) meta.erase(kv.first); else meta[kv.first] = kv.second; }

    struct T { std::string name; std::vector<uint64_t> ne; uint32_t ty; };
    std::vector<T> ts = {{"token_embd.weight", {s.H, s.V}, s.ty}, {"output_norm.weight", {s.H}, 0}, {"output.weight", {s.H, s.V}, s.down_ty}};
    for (uint32_t l = 0; l < s.L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t D = s.H / 4;
        for (const T& t : std::vector<T>{{"attn_norm", {s.H}, 0}, {"ffn_norm", {s.H}, 0}, {"attn_q_norm", {D}, 0}, {"attn_k_norm", {D}, 0},
                 {"attn_q", {s.H, 4 * D}, s.ty}, {"attn_k", {s.H, 2 * D}, s.ty}, {"attn_v", {s.H, 2 * D}, s.down_ty}, {"attn_output", {4 * D, s.H}, s.ty},
                 {"ffn_gate_inp", {s.H, s.E}, 0}, {"ffn_gate_exps", {s.H, s.F, s.E}, s.ty}, {"ffn_up_exps", {s.H, s.F, s.E}, s.ty},
                 {"ffn_down_exps", {s.F, s.H, s.E}, s.down_ty}})
            ts.push_back({p + t.name + ".weight", t.ne, t.ty});
    }
    Bytes index, data;
    std::vector<float> want;
    uint32_t seed = 0;
    for (T& t : ts) {
        const std::vector<uint64_t> ne = t.ne;
        const uint32_t ty = t.ty;
        if (s.edit) s.edit(t.name, t.ne, t.ty);
        while (data.size() % 32) data.push_back(0);
        str(index, t.name); put(index, t.ne.size(), 4);
        for (uint64_t n : t.ne) put(index, n, 8);
        put(index, t.ty, 4); put(index, data.size(), 8);
        const uint64_t N = ne.size() > 1 ? ne[1] : 1, E = ne.size() > 2 ? ne[2] : 1;
        for (uint64_t e = 0; e < E; ++e)
            for (uint64_t n = 0; n < N; ++n) {
                const Bytes row = encode_row(ty, seed * 100 + static_cast<uint32_t>(e), static_cast<uint32_t>(n), static_cast<uint32_t>(ne[0]), want);
                data.insert(data.end(), row.begin(), row.end());
            }
        ++seed;
    }
    Bytes out;
    put(out, 0x46554747u, 4); put(out, 3, 4); put(out, ts.size(), 8); put(out, meta.size() + 1, 8);
    auto arch = [&] { str(out, "general.architecture"); const Bytes v = m_str(s.arch); out.insert(out.end(), v.begin(), v.end()); };
    if (!s.arch_last) arch();
    for (const auto& kv : meta) { str(out, kv.first); out.insert(out.end(), kv.second.begin(), kv.second.end()); }
    if (s.arch_last) arch();
    out.insert(out.end(), index.begin(), index.end());
    while (out.size() % 32) out.push_back(0);
    out.insert(out.end(), data.begin(), data.end());
    return out;
}

/* The seed fixture() gave a tensor of layer 0. */
static uint32_t seed_of(const std::string& which) { return 100 * (which == "gate" ? 12 : which == "up" ? 13 : 14); }

/* One buffer's worth of repacked rows, decoded the way weight_load.glsl reads them. */
struct Part {
    uint64_t row0 = 0, rows = 0;
    Bytes codes; std::vector<float> scales, biases;
    float at(const GgufMoeRow& r, uint64_t row, uint64_t k) const {
        const uint8_t* c = codes.data() + row * r.code_bytes;
        uint32_t q = 0;
        for (uint32_t i = 0; i < r.bits; ++i) { const uint64_t bit = k * r.bits + i; q |= uint32_t((c[bit / 8] >> (bit % 8)) & 1u) << i; }
        const uint64_t g = row * (r.scale_bytes / 4) + k / r.gs;
        return scales[g] * q + biases[g];
    }
};

static std::vector<Part> repack(const Tensor& t, uint64_t max_buffer) {
    const GgufMoeRow r = gguf_moe_row(t.dtype, t.shape[2]);
    std::vector<Part> out;
    for (const GgufExpertPart& p : gguf_expert_parts(t.shape[0], t.shape[1], std::max(r.code_bytes, r.scale_bytes), max_buffer)) {
        Part part; part.row0 = p.row0; part.rows = p.rows;
        part.codes.resize(p.rows * r.code_bytes);
        part.scales.resize(p.rows * r.scale_bytes / 4); part.biases.resize(part.scales.size());
        repack_gguf_expert_rows(t, p.row0, p.rows, part.codes.data(), part.scales.data(), part.biases.data());
        out.push_back(std::move(part));
    }
    return out;
}

/* Look a row up as expert_linear.comp does: w = id * rows + n, in the part that holds w. */
static std::vector<float> expert_row(const Tensor& t, const std::vector<Part>& parts, uint64_t e, uint64_t n) {
    const GgufMoeRow r = gguf_moe_row(t.dtype, t.shape[2]);
    const uint64_t w = e * t.shape[1] + n;
    std::vector<float> v;
    for (const Part& p : parts) {
        if (w < p.row0 || w - p.row0 >= p.rows) continue;
        for (uint64_t k = 0; k < t.shape[2]; ++k) v.push_back(p.at(r, w - p.row0, k));
    }
    return v;
}

static void check_order(GgufMoeModel& m, const std::string& which, uint32_t ty, uint32_t E, uint32_t N, uint32_t K, uint64_t max_buffer = uint64_t{1} << 30) {
    const Tensor* t = m.find("model.layers.0.mlp.switch_mlp." + which + "_proj.weight");
    require(t && t->shape == std::vector<uint64_t>{E, N, K}, which + " shape is [E, N, K]");
    const std::vector<Part> parts = repack(*t, max_buffer);
    const uint64_t row_bytes = gguf_moe_row(t->dtype, K).file_bytes;
    for (const uint32_t e : {0u, 1u, E - 1}) {
        bool exact = true, raw = true, distinct = true;
        for (uint32_t n = 0; n < N; ++n) {
            std::vector<float> want, other;
            const Bytes bytes = encode_row(ty, seed_of(which) + e, n, K, want);
            encode_row(ty, seed_of(which) + (e + 1) % E, n, K, other);
            raw &= std::memcmp(gguf_expert_slice(*t, e) + n * row_bytes, bytes.data(), bytes.size()) == 0;
            const std::vector<float> got = expert_row(*t, parts, e, n);
            exact &= got == want;
            distinct &= got != other;
        }
        const std::string what = t->dtype + " " + which + " expert " + std::to_string(e);
        require(raw, what + " slice bytes");
        require(exact, what + " repacked rows");
        require(distinct, what + " differs from the next expert");
    }
}

/* What the memory warning writes to `log`. Fails when the result and the output disagree. */
static std::string memory_warning(const std::string& log, const GgufMoeMemory& need, uint64_t available) {
    std::FILE* f = std::fopen(log.c_str(), "w+b");
    if (!f) throw std::runtime_error("cannot write temporary test log");
    const bool warned = warn_gguf_moe_memory(need, available, f);
    std::rewind(f);
    char text[1024];
    const std::string msg(text, std::fread(text, 1, sizeof(text), f));
    std::fclose(f);
    std::remove(log.c_str());
    if (warned == msg.empty()) throw std::runtime_error("memory warning result disagrees with its output: " + msg);
    return msg;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string path = argv[1];
    auto write = [&](const Bytes& data) {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        if (!f) throw std::runtime_error("cannot write temporary test fixture");
    };
    auto rejects = [&](const Bytes& data) {
        write(data);
        try { GgufMoeModel file(path); return false; }
        catch (const std::invalid_argument&) { return true; }
    };
    auto with = [](const std::string& key, const Bytes& v) { Spec s; s.meta[key] = v; return fixture(s); };
    auto edited = [](std::function<void(std::string&, std::vector<uint64_t>&, uint32_t&)> f) { Spec s; s.edit = f; return fixture(s); };
    const std::string a = "qwen3moe.";
    try {
        const Spec s;
        const Bytes good = fixture(s);
        write(good);
        require(GgufMoeModel::handles(path), "qwen3moe detected");
        {
            GgufMoeModel m(path);
            const Json& c = m.config();
            auto u = [&](const char* k) { return c.get(k)->as_u64(k); };
            require(c.get("model_type")->str == "qwen3_moe", "model type");
            require(u("num_experts") == 5 && u("num_experts_per_tok") == 2 && u("moe_intermediate_size") == 64, "expert metadata");
            require(u("hidden_size") == 96 && u("num_hidden_layers") == 2 && u("num_attention_heads") == 4 && u("num_key_value_heads") == 2, "attention metadata");
            require(u("head_dim") == 24 && u("vocab_size") == 7 && u("intermediate_size") == 128 && u("max_position_embeddings") == 128, "model metadata");
            require(c.get("rope_theta")->num == 1000000.0 && std::fabs(c.get("rms_norm_eps")->num - 1e-6) < 1e-12, "real metadata");
            require(c.get("norm_topk_prob")->kind == Json::Bool && c.get("norm_topk_prob")->b, "norm_topk_prob defaults to true");
            require(std::string(m.label()) == "GGUF Q8_0 (affine repack)", "Q8_0 label");
            const Tensor* router = m.find("model.layers.1.mlp.gate.weight");
            require(router && router->dtype == "F32" && router->shape == std::vector<uint64_t>{5, 96}, "router mapping");
            check_order(m, "gate", 8, 5, 64, 96);
            check_order(m, "up", 8, 5, 64, 96);
            check_order(m, "down", 8, 5, 96, 64);
            bool outside = false;
            try { gguf_expert_slice(*m.find("model.layers.0.mlp.switch_mlp.up_proj.weight"), 5); } catch (const std::invalid_argument&) { outside = true; }
            require(outside, "expert past the end accepted");
            bool dense_refuses = false;
            try { GgufDenseModel d(path); } catch (const std::invalid_argument&) { dense_refuses = true; }
            require(dense_refuses, "dense loader still refuses qwen3moe");
        }
        { Spec late; late.arch_last = true; write(fixture(late)); require(GgufMoeModel::handles(path), "architecture after other keys"); GgufMoeModel m(path); }
        for (const char* other : {"qwen3", "qwen2", "qwen35moe", "qwen2moe"}) {
            Spec o; o.arch = other; write(fixture(o));
            require(!GgufMoeModel::handles(path), std::string(other) + " left to the dense loader");
        }
        require(!GgufMoeModel::handles(path + ".missing"), "missing file left to the dense loader");
        write(Bytes(good.begin(), good.begin() + 30));
        require(!GgufMoeModel::handles(path), "damaged file left to the dense loader");

        for (const Bytes& v : {m_bool(false), m_int(0)}) {
            write(with(a + "expert_weights_norm", v));
            GgufMoeModel m(path);
            require(!m.config().get("norm_topk_prob")->b, "explicit norm_topk_prob=false");
        }
        write(with(a + "expert_feed_forward_length", {}));
        { GgufMoeModel m(path); require(m.config().get("moe_intermediate_size")->as_u64("f") == 64, "expert width fallback"); }
        write(with(a + "feed_forward_length", {}));
        { GgufMoeModel m(path); require(m.config().get("intermediate_size")->as_u64("f") == 64, "optional feed_forward_length"); }

        require(rejects(with(a + "expert_count", {})), "missing expert_count");
        require(rejects(with(a + "expert_count", m_int(0))), "zero experts");
        require(rejects(with(a + "expert_count", m_int(6))), "expert_count disagrees with tensors");
        require(rejects(with(a + "expert_used_count", m_int(6))), "more used than experts");
        require(rejects(with(a + "expert_used_count", {})), "missing expert_used_count");
        require(rejects(with(a + "expert_feed_forward_length", m_int(96))), "expert width disagrees with tensors");
        require(rejects(with(a + "expert_weights_norm", m_int(2))), "bad expert_weights_norm");
        require(rejects(with(a + "expert_weights_scale", m_real(2.5f))), "scaled expert weights");
        require(rejects(with(a + "expert_gating_func", m_int(2))), "sigmoid gating");
        require(rejects(with(a + "expert_shared_count", m_int(1))), "shared experts");
        require(rejects(with(a + "rope.scaling.type", m_str("yarn"))), "rope scaling");
        require(rejects(with(a + "block_count", m_int(1))), "extra layers");
        require(rejects(with(a + "block_count", m_int(3))), "missing layers");
        { Bytes arr; put(arr, 9, 4); put(arr, 4, 4); put(arr, 2, 8); put(arr, 64, 4); put(arr, 64, 4);
          require(rejects(with(a + "expert_feed_forward_length", arr)), "per-layer expert width"); }
        require(rejects(with("split.count", m_int(2))), "split GGUF");
        require(rejects(with("general.file_type", m_int(38))), "MXFP4 file type");
        require(rejects(with("general.file_type", m_int(17))), "Q5_K_M file type");
        require(rejects(edited([](std::string& n, std::vector<uint64_t>&, uint32_t& ty) { if (n == "blk.0.ffn_up_exps.weight") ty = 39; })), "MXFP4 tensor");
        require(rejects(edited([](std::string& n, std::vector<uint64_t>&, uint32_t&) { if (n == "blk.0.ffn_up_exps.weight") n = "blk.0.ffn_up_shexp.weight"; })), "unknown tensor");
        require(rejects(edited([](std::string& n, std::vector<uint64_t>& ne, uint32_t&) { if (n == "blk.0.ffn_gate_exps.weight") ne = {96, 320}; })), "flattened expert tensor");
        require(rejects(edited([](std::string& n, std::vector<uint64_t>& ne, uint32_t&) { if (n == "blk.0.ffn_gate_exps.weight") ne = {64, 96, 5}; })), "transposed expert tensor");
        { Bytes cut = good; cut.pop_back(); require(rejects(cut), "truncated payload"); }

        const Spec k = q4_spec();
        write(fixture(k));
        {
            GgufMoeModel m(path);
            require(std::string(m.label()) == "GGUF Q4_K_M (affine repack)", "Q4_K_M label");
            require(m.find("lm_head.weight")->dtype == "Q6_K", "mixed Q6_K head");
            check_order(m, "gate", 12, 3, 256, 512);
            check_order(m, "down", 14, 3, 512, 256);
            // Two experts per buffer at most, then less than one.
            const Tensor& g = *m.find("model.layers.0.mlp.switch_mlp.gate_proj.weight");
            require(repack(g, 2 * 256 * 256 + 1000).size() == 2, "Q4_K split");
            check_order(m, "gate", 12, 3, 256, 512, 2 * 256 * 256 + 1000);
            check_order(m, "down", 14, 3, 512, 256, 512 * 192);
            check_order(m, "down", 14, 3, 512, 256, 100 * 192);
        }
        { Spec bad = k; bad.file_type = 7; require(rejects(fixture(bad)), "K-quants in a Q8_0 file"); }

        /* Splitting. */
        require(gguf_moe_row("Q4_K", 256).device_bytes() == 192 && gguf_moe_row("Q6_K", 256).device_bytes() == 320 &&
                gguf_moe_row("Q8_0", 32).device_bytes() == 40, "repacked sizes");
        require(gguf_expert_parts(128, 768, 2048).size() == 1, "Qwen3-30B-A3B Q8_0 experts fit one buffer");
        {   // Qwen3-235B-A22B in Q8_0: 128 * 1536 * 4096 bytes = 768 MiB; in BF16 twice that.
            const auto parts = gguf_expert_parts(128, 1536, 8192);
            require(parts.size() == 2 && parts[0].rows == 85 * 1536 && parts[1].row0 == 85 * 1536 && parts[1].rows == 43 * 1536, "default 1 GiB split between experts");
        }
        write(good);
        {
            GgufMoeModel m(path);
            const Tensor& g = *m.find("model.layers.0.mlp.switch_mlp.gate_proj.weight");
            const uint64_t expert = 64 * 96;
            const auto parts = gguf_expert_parts(5, 64, 96, 2 * expert + 95);
            require(parts.size() == 3 && parts[0].rows == 128 && parts[1].row0 == 128 && parts[2].row0 == 256 && parts[2].rows == 64, "lowered cap splits between experts");
            for (const Part& p : repack(g, 2 * expert + 95)) require(p.codes.size() <= 2 * expert + 95 && p.row0 % 64 == 0, "part within cap");
            check_order(m, "gate", 8, 5, 64, 96, 2 * expert + 95);
            check_order(m, "down", 8, 5, 96, 64, 40 * 64);
            bool none = false;
            try { gguf_expert_parts(5, 64, 96, 95); } catch (const std::invalid_argument&) { none = true; }
            require(none, "cap below one row");

            /* Memory. */
            GgufMoeRuntime run; run.context = 128; run.rows = 16; run.chats = 1; run.sdpa_parts = 32;
            const GgufMoeMemory need = m.memory(run);
            const uint64_t q8 = 2 * 7 * 96 + 2 * (96 * 96 * 2 + 2 * 48 * 96 + 3 * 5 * 64 * 96);
            const uint64_t f32 = 96 + 2 * (2 * 96 + 2 * 24 + 5 * 96);
            require(need.weights == q8 / 32 * 40 + f32 * 4, "repacked weight estimate");
            require(need.kv == 2 * 2 * 128 * 48 * 4, "KV estimate");
            require(need.scratch == (16 * (2 * 96 + 192 + 3 * 96 + 3 * 48 + 3 * 128 + 5 + 4) + 7 + 4 * 32 * 26) * 4, "scratch estimate");
            /* The warning is advisory: going over the available memory returns normally. */
            const std::string log = path + ".log";
            require(memory_warning(log, need, need.total()).empty(), "no warning when the estimate fits");
            require(memory_warning(log, need, need.total() + 1).empty(), "no warning with memory to spare");
            require(!memory_warning(log, need, need.total() - 1).empty(), "warning one byte over");
            const std::string msg = memory_warning(log, need, 65536);
            require(msg.find(gguf_moe_size(need.total())) != std::string::npos && msg.find(gguf_moe_size(65536)) != std::string::npos, "warning names both sizes: " + msg);
        }
        const uint64_t GiB = uint64_t{1} << 30;
        const std::string msg = memory_warning(path + ".log", {24 * GiB, GiB + GiB / 2, GiB / 2}, 16 * GiB);
        require(msg.rfind("BloodEngine Vulkan: warning: ", 0) == 0 && msg.find("needs 26.00 GiB (26624.0 MiB)") != std::string::npos &&
                msg.find("only 16.00 GiB (16384.0 MiB) available") != std::string::npos, "oversized warning: " + msg);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << passed << " qwen3moe GGUF checks passed\n";
}

/*
 * gguf_moe_model.h — bounded mapped GGUF tensor view for single-file Qwen3 expert models (qwen3moe).
 * MIT License. Reuses the reader and the Q8_0 / Q4_K / Q6_K repackers of gguf_dense_model.h and exposes the
 * names and settings of the safetensors qwen3_moe path. Nothing here needs a Vulkan device.
 */
#ifndef BLOODENGINE_VULKAN_GGUF_MOE_MODEL_H
#define BLOODENGINE_VULKAN_GGUF_MOE_MODEL_H

#include "gguf_dense_model.h"
#include <cstdio>

namespace bloodengine::vulkan {

/* One row of a weight matrix in the file and on the device. `bits` is 0 for float weights. */
struct GgufMoeRow {
    uint32_t type = 0, bits = 0, gs = 0;
    uint64_t file_bytes = 0, code_bytes = 0, scale_bytes = 0; /* scale_bytes: each of scales and biases */
    uint64_t device_bytes() const { return code_bytes + 2 * scale_bytes; }
};

inline GgufMoeRow gguf_moe_row(const std::string& dtype, uint64_t K) {
    GgufMoeRow r;
    uint64_t block = 1, bytes = dtype_bytes(dtype);
    if (dtype == "Q8_0") { r.type = 8; r.bits = 8; r.gs = 32; block = 32; bytes = 34; }
    else if (dtype == "Q4_K") { r.type = 12; r.bits = 4; r.gs = 32; block = 256; bytes = 144; }
    else if (dtype == "Q6_K") { r.type = 14; r.bits = 6; r.gs = 16; block = 256; bytes = 210; }
    else if (dtype != "F32" && dtype != "F16" && dtype != "BF16") throw std::invalid_argument("GGUF: unsupported weight type " + dtype);
    if (!K || K % block) throw std::invalid_argument("GGUF: " + dtype + " rows need complete blocks");
    r.file_bytes = K / block * bytes;
    r.code_bytes = r.bits ? K * r.bits / 8 : r.file_bytes;
    r.scale_bytes = r.bits ? K / r.gs * sizeof(float) : 0;
    return r;
}

/* GGUF stores an expert tensor as ne = [K, N, E] with ne[0] fastest, so expert e is the contiguous
 * slice of N rows that starts at row e * N. Tensor::shape holds the same as [E, N, K]. */
inline const uint8_t* gguf_expert_slice(const Tensor& t, uint64_t e) {
    if (t.shape.size() != 3 || e >= t.shape[0]) throw std::invalid_argument("GGUF: no such expert");
    const uint64_t slice = t.shape[1] * gguf_moe_row(t.dtype, t.shape[2]).file_bytes;
    if (slice * t.shape[0] != t.bytes) throw std::invalid_argument("GGUF: expert tensor size doesn't match its shape");
    return t.data + e * slice;
}

/* Repack `count` rows of an expert stack, starting at row `first` counted across all experts. */
inline void repack_gguf_expert_rows(const Tensor& t, uint64_t first, uint64_t count, uint8_t* codes, float* scales, float* biases) {
    if (t.shape.size() != 3 || first > t.shape[0] * t.shape[1] || count > t.shape[0] * t.shape[1] - first) throw std::invalid_argument("GGUF: expert rows out of range");
    const GgufMoeRow row = gguf_moe_row(t.dtype, t.shape[2]);
    if (!row.bits) throw std::invalid_argument("GGUF: no repacker for this expert weight type");
    const auto repack = row.type == 8 ? repack_q8_row : row.type == 12 ? repack_q4k_row : repack_q6k_row;
    const uint32_t K = static_cast<uint32_t>(t.shape[2]);
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t r = first + i, N = t.shape[1];
        const uint8_t* src = gguf_expert_slice(t, r / N) + (r % N) * row.file_bytes;
        repack(src, K, codes + i * row.code_bytes, scales + i * (K / row.gs), biases + i * (K / row.gs));
    }
}

/* Rows of an expert stack per buffer. Cuts fall between experts; only when one expert alone is over the
 * limit is it cut between rows, which the expert shaders accept too. 0: not even one row fits. */
inline uint64_t gguf_expert_rows_per_part(uint64_t max_buffer, uint64_t row_bytes, uint64_t rows, uint64_t all) {
    const uint64_t fit = max_buffer / std::max<uint64_t>(row_bytes, 1);
    if (fit >= all) return all;
    return fit >= rows ? fit / rows * rows : fit;
}

struct GgufExpertPart { uint64_t row0, rows; };
inline std::vector<GgufExpertPart> gguf_expert_parts(uint64_t experts, uint64_t rows, uint64_t row_bytes, uint64_t max_buffer = uint64_t{1} << 30) {
    const uint64_t all = experts * rows, per = gguf_expert_rows_per_part(max_buffer, row_bytes, rows, all);
    if (!per) throw std::invalid_argument("GGUF: one expert row is larger than this device's buffers");
    std::vector<GgufExpertPart> parts;
    for (uint64_t r = 0; r < all; r += per) parts.push_back({r, std::min(per, all - r)});
    return parts;
}

/* What the engine will allocate besides the weights. */
struct GgufMoeRuntime {
    uint64_t context = 0, kv_bytes_per_value = 4, rows = 0, chats = 1, sdpa_parts = 0, max_buffer = uint64_t{1} << 30;
};

struct GgufMoeMemory {
    uint64_t weights = 0, kv = 0, scratch = 0;
    uint64_t total() const { return weights + kv + scratch; }
};

inline std::string gguf_moe_size(uint64_t bytes) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.2f GiB (%.1f MiB)", static_cast<double>(bytes) / 1073741824.0, static_cast<double>(bytes) / 1048576.0);
    return text;
}

/* Advisory only: a model estimated larger than the device memory gets a warning and loads anyway. Weights that
 * don't fit go to system memory, as for dense models. Returns whether a warning was written. */
inline bool warn_gguf_moe_memory(const GgufMoeMemory& need, uint64_t available, std::FILE* out = stderr) {
    if (need.total() <= available) return false;
    const std::string msg = "this qwen3moe GGUF model needs " + gguf_moe_size(need.total()) + " of device memory (weights after repacking " +
                            gguf_moe_size(need.weights) + ", chat memory " + gguf_moe_size(need.kv) + ", scratch " + gguf_moe_size(need.scratch) +
                            "), but this device has only " + gguf_moe_size(available) + " available";
    std::fprintf(out, "BloodEngine Vulkan: warning: %s\n", msg.c_str());
    return true;
}

class GgufMoeModel final : public TensorModel {
public:
    /* Whether the file says it is a qwen3moe model. Anything unreadable is left to the dense loader's messages. */
    static bool handles(const std::string& path) {
        try {
            const FileView f(path);
            Reader r(f);
            if (r.u32() != 0x46554747u || r.u32() != 3) return false;
            r.u64();
            const uint64_t nk = r.u64();
            if (nk > (1u << 22) || nk > (f.size() - r.position()) / 13) return false;
            for (uint64_t i = 0; i < nk; ++i) {
                const bool arch = r.string() == "general.architecture";
                const uint32_t type = r.u32();
                const Json v = r.value(type, arch);
                if (arch) return v.kind == Json::String && v.str == "qwen3moe";
            }
        } catch (const std::exception&) {}
        return false;
    }

    explicit GgufMoeModel(const std::string& path) {
        files_.push_back(std::make_unique<FileView>(path));
        const FileView& f = *files_.back();
        Reader r(f);
        if (r.u32() != 0x46554747u || r.u32() != 3) bad("expected little-endian GGUF v3");
        const uint64_t nt = r.u64(), nk = r.u64();
        // 12 tensors per layer plus embedding/norm/head.
        if (!nt || nt > 65536 || nk > (1u << 22) || nk > (f.size() - r.position()) / 13) bad("invalid tensor/metadata count");
        static const std::set<std::string> global_keys = {
            "general.architecture", "general.file_type", "general.alignment", "split.count", "split.no", "split.tensors.count",
        };
        static const std::set<std::string> model_keys = {
            "embedding_length", "block_count", "attention.head_count",
            "attention.head_count_kv", "feed_forward_length", "context_length",
            "attention.key_length", "attention.value_length", "rope.dimension_count",
            "attention.sliding_window", "rope.scaling.type", "attention.layer_norm_rms_epsilon", "rope.freq_base",
            "expert_count", "expert_used_count", "expert_feed_forward_length", "expert_weights_norm",
            "expert_weights_scale", "expert_gating_func", "expert_shared_count", "expert_group_count",
        };
        for (uint64_t i = 0; i < nk; ++i) {
            const std::string key = r.string();
            const uint32_t type = r.u32();
            const bool capture = global_keys.count(key) != 0 || (key.compare(0, 9, "qwen3moe.") == 0 && model_keys.count(key.substr(9)) != 0);
            Json val = r.value(type, capture);
            if (capture && val.kind == Json::Null) bad("per-layer or array metadata isn't supported: " + key);
            if (capture && !metadata_.emplace(key, std::move(val)).second) bad("duplicate metadata key");
        }
        if (str("general.architecture") != "qwen3moe") bad("expected a qwen3moe GGUF file");
        file_type_ = integer("general.file_type");
        if (file_type_ != 7 && file_type_ != 15) bad("only Q8_0 and Q4_K_M GGUF weights are supported for qwen3moe");
        // The same single-file rules as the dense loader: merged files may keep split.count=0.
        const uint64_t split_count = integer("split.count", 1);
        if (split_count > 1 || integer("split.no", 0) != 0) bad("split GGUF isn't supported yet");
        if (split_count == 0 && (!metadata_.count("split.no") || !metadata_.count("split.tensors.count")))
            bad("merged GGUF needs complete split metadata");
        if (metadata_.count("split.tensors.count") && integer("split.tensors.count") != nt) bad("split GGUF tensor count mismatch");
        const uint64_t align = integer("general.alignment", 32);
        if (!align || (align & (align - 1)) || align > (1u << 20)) bad("invalid alignment");

        struct Entry { std::string name; Tensor t; uint64_t offset; };
        std::vector<Entry> entries;
        if (nt > (f.size() - r.position()) / 32) bad("truncated tensor index");
        entries.reserve(static_cast<size_t>(nt));
        for (uint64_t i = 0; i < nt; ++i) {
            Entry e;
            e.name = r.string();
            const uint32_t dims = r.u32();
            if (dims < 1 || dims > 3) bad("unsupported tensor dimensions");
            uint64_t elements = 1;
            for (uint32_t j = 0; j < dims; ++j) {
                const uint64_t n = r.u64();
                if (!n || n > (1u << 24) || elements > (uint64_t{1} << 48) / n) bad("invalid tensor dimensions");
                elements *= n;
                e.t.shape.push_back(n);
            }
            const uint64_t width = e.t.shape[0];
            std::reverse(e.t.shape.begin(), e.t.shape.end());  // GGUF [K, N, E] becomes [E, N, K].
            const uint32_t ty = r.u32();
            e.offset = r.u64();
            if (e.offset % align) bad("unaligned tensor offset");
            if (ty == 8) e.t.dtype = "Q8_0";
            else if (ty == 12 && file_type_ == 15) e.t.dtype = "Q4_K";
            else if (ty == 14 && file_type_ == 15) e.t.dtype = "Q6_K";
            else if (ty == 0) e.t.dtype = "F32";
            else if (ty == 1) e.t.dtype = "F16";
            else if (ty == 30) e.t.dtype = "BF16";
            else bad("unsupported tensor type " + std::to_string(ty) + " in " + e.name);
            const GgufMoeRow row = gguf_moe_row(e.t.dtype, width);
            if (row.bits && dims < 2) bad("quantized vector tensor " + e.name);
            e.t.bytes = elements / width * row.file_bytes;
            entries.push_back(std::move(e));
        }
        const uint64_t base = (r.position() + align - 1) & ~(align - 1);
        if (base > f.size()) bad("truncated index");
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.offset < b.offset; });
        uint64_t end = 0;
        for (auto& e : entries) {
            if (e.offset < end || e.offset > f.size() - base || e.t.bytes > f.size() - base - e.offset) bad("overlapping or truncated tensor");
            e.t.data = f.data() + base + e.offset;
            end = e.offset + e.t.bytes;
            if (!tensors_.emplace(logical_name(e.name), std::move(e.t)).second) bad("duplicate tensor name");
        }
        configure();
    }

    const Json& config() const { return config_; }
    const char* label() const { return file_type_ == 7 ? "GGUF Q8_0 (affine repack)" : "GGUF Q4_K_M (affine repack)"; }

    /* Device memory after repacking, one chat's memory (chats get theirs when they start) and the scratch of a step. */
    GgufMoeMemory memory(const GgufMoeRuntime& run) const {
        GgufMoeMemory m;
        for (const auto& kv : tensors_) {
            const Tensor& t = kv.second;
            if (t.shape.size() == 1) { m.weights += t.shape[0] * 4; continue; }
            const uint64_t K = t.shape.back(), rows = t.shape.size() == 3 ? t.shape[0] * t.shape[1] : t.shape[0];
            m.weights += rows * gguf_moe_row(t.dtype, K).device_bytes();
        }
        const uint64_t Q = heads_ * head_dim_, KV = kv_heads_ * head_dim_, R = run.rows;
        m.kv = 2 * layers_ * run.context * KV * run.kv_bytes_per_value;
        const uint64_t mlp = std::max(inter_, expert_inter_ * chosen_);
        // x, norm, o, q, attn, qn, k, v, kn, gate, up, act, router, expert ids and weights.
        const uint64_t per_row = 2 * hidden_ + hidden_ * chosen_ + 3 * Q + 3 * KV + 3 * mlp + experts_ + 2 * chosen_;
        m.scratch = (R * per_row + run.chats * vocab_) * 4;
        if (const uint64_t n = run.chats * heads_ * run.sdpa_parts * (head_dim_ + 2) * 4; n <= run.max_buffer) m.scratch += n;
        return m;
    }

private:
    using Reader = GgufDenseModel::Reader;
    [[noreturn]] static void bad(const std::string& what) { throw std::invalid_argument("GGUF: " + what); }
    static Json number(uint64_t v) { return GgufDenseModel::number(v); }

    std::map<std::string, Json> metadata_;
    Json config_;
    uint64_t file_type_ = 0, hidden_ = 0, layers_ = 0, heads_ = 0, kv_heads_ = 0, head_dim_ = 0, vocab_ = 0;
    uint64_t inter_ = 0, experts_ = 0, chosen_ = 0, expert_inter_ = 0;

    const Json* meta(const std::string& key) const {
        auto it = metadata_.find(key);
        return it == metadata_.end() ? nullptr : &it->second;
    }
    uint64_t integer(const std::string& key, uint64_t def = UINT64_MAX) const {
        if (const Json* j = meta(key)) {
            if (j->kind != Json::Number || j->str.empty() || j->str.size() > 19) bad(key + " must be a whole number");
            return j->as_u64(key.c_str());
        }
        if (def == UINT64_MAX) bad("missing " + key);
        return def;
    }
    uint64_t bounded(const char* suffix, uint64_t max, uint64_t def = UINT64_MAX) const {
        const std::string key = std::string("qwen3moe.") + suffix;
        const uint64_t v = integer(key, def);
        if (!v || v > max) bad(key + " is out of range");
        return v;
    }
    std::string str(const std::string& key) const {
        const Json* j = meta(key);
        if (!j || j->kind != Json::String) bad("missing string metadata " + key);
        return j->str;
    }
    Json real(const std::string& key) const {
        const Json* j = meta(key);
        if (!j || j->kind != Json::Number || !std::isfinite(j->num) || j->num <= 0) bad("missing or invalid " + key);
        return *j;
    }
    void expect(const std::string& name, const std::vector<uint64_t>& shape) {
        const Tensor* t = find(name);
        if (!t) bad("the model has no " + name);
        if (t->shape != shape) bad(name + " has an unexpected shape");
    }

    void configure() {
        const std::string a = "qwen3moe.";
        hidden_ = bounded("embedding_length", 1u << 20);
        layers_ = bounded("block_count", 4096);
        heads_ = bounded("attention.head_count", 4096);
        kv_heads_ = bounded("attention.head_count_kv", heads_, heads_);
        if (heads_ % kv_heads_) bad("attention heads don't divide into key/value heads");
        head_dim_ = bounded("attention.key_length", 512, hidden_ / heads_);
        if (head_dim_ % 2 || head_dim_ != integer(a + "attention.value_length", head_dim_) ||
            head_dim_ != integer(a + "rope.dimension_count", head_dim_)) bad("unequal or partial head/rope dimensions aren't supported");
        if (integer(a + "attention.sliding_window", 0)) bad("sliding-window qwen3moe isn't supported");
        if (meta(a + "rope.scaling.type") && str(a + "rope.scaling.type") != "none") bad("GGUF rope scaling isn't supported yet");
        experts_ = bounded("expert_count", 4096);
        chosen_ = bounded("expert_used_count", experts_);
        // llama.cpp falls back to feed_forward_length / expert_used_count when the expert width is absent.
        const uint64_t ff = integer(a + "feed_forward_length", 0);
        expert_inter_ = bounded("expert_feed_forward_length", 1u << 22, ff ? ff / chosen_ : UINT64_MAX);
        if (ff > (1u << 22)) bad(a + "feed_forward_length is out of range");
        inter_ = ff ? ff : expert_inter_;
        if (integer(a + "expert_shared_count", 0) || integer(a + "expert_group_count", 0) > 1) bad("shared or grouped experts aren't supported");
        if (integer(a + "expert_gating_func", 1) > 1) bad("only softmax expert gating is supported");
        if (const Json* s = meta(a + "expert_weights_scale"); s && (s->kind != Json::Number || (s->num != 0.0 && s->num != 1.0)))
            bad("scaled expert weights aren't supported");
        // qwen3moe files normally omit this key: llama.cpp always normalizes the chosen experts' weights.
        Json norm; norm.kind = Json::Bool; norm.b = true;
        if (const Json* n = meta(a + "expert_weights_norm")) {
            if (n->kind == Json::Bool) norm.b = n->b;
            else if (const uint64_t v = integer(a + "expert_weights_norm"); v <= 1) norm.b = v == 1;
            else bad(a + "expert_weights_norm must be a boolean");
        }

        const Tensor* emb = find("model.embed_tokens.weight");
        if (!emb || emb->shape.size() != 2) bad("missing token embedding");
        vocab_ = emb->shape[0];
        expect("model.embed_tokens.weight", {vocab_, hidden_});
        expect("model.norm.weight", {hidden_});
        uint64_t known = 2;
        if (find("lm_head.weight")) { expect("lm_head.weight", {vocab_, hidden_}); ++known; }
        const uint64_t Q = heads_ * head_dim_, KV = kv_heads_ * head_dim_;
        for (uint64_t i = 0; i < layers_; ++i) {
            const std::string p = "model.layers." + std::to_string(i) + ".";
            expect(p + "input_layernorm.weight", {hidden_});
            expect(p + "post_attention_layernorm.weight", {hidden_});
            expect(p + "self_attn.q_norm.weight", {head_dim_});
            expect(p + "self_attn.k_norm.weight", {head_dim_});
            expect(p + "self_attn.q_proj.weight", {Q, hidden_});
            expect(p + "self_attn.k_proj.weight", {KV, hidden_});
            expect(p + "self_attn.v_proj.weight", {KV, hidden_});
            expect(p + "self_attn.o_proj.weight", {hidden_, Q});
            expect(p + "mlp.gate.weight", {experts_, hidden_});
            expect(p + "mlp.switch_mlp.gate_proj.weight", {experts_, expert_inter_, hidden_});
            expect(p + "mlp.switch_mlp.up_proj.weight", {experts_, expert_inter_, hidden_});
            expect(p + "mlp.switch_mlp.down_proj.weight", {experts_, hidden_, expert_inter_});
            known += 12;
        }
        if (tensors_.size() != known) bad("tensors for layers beyond block_count");

        config_.kind = Json::Object;
        Json model; model.kind = Json::String; model.str = "qwen3_moe";
        auto& c = config_.obj;
        c["model_type"] = model;
        c["hidden_size"] = number(hidden_);
        c["num_hidden_layers"] = number(layers_);
        c["num_attention_heads"] = number(heads_);
        c["num_key_value_heads"] = number(kv_heads_);
        c["head_dim"] = number(head_dim_);
        c["intermediate_size"] = number(inter_);
        c["max_position_embeddings"] = number(bounded("context_length", UINT32_MAX));
        c["vocab_size"] = number(vocab_);
        c["rms_norm_eps"] = real(a + "attention.layer_norm_rms_epsilon");
        c["rope_theta"] = real(a + "rope.freq_base");
        c["num_experts"] = number(experts_);
        c["num_experts_per_tok"] = number(chosen_);
        c["moe_intermediate_size"] = number(expert_inter_);
        c["norm_topk_prob"] = norm;
        c["decoder_sparse_step"] = number(1);
    }

    static std::string logical_name(const std::string& n) {
        if (n == "token_embd.weight") return "model.embed_tokens.weight";
        if (n == "output_norm.weight") return "model.norm.weight";
        if (n == "output.weight") return "lm_head.weight";
        if (n.compare(0, 4, "blk.") != 0) bad("unknown qwen3moe tensor " + n);
        const size_t dot = n.find('.', 4);
        if (dot == std::string::npos || dot == 4 || n.substr(4, dot - 4).find_first_not_of("0123456789") != std::string::npos) bad("bad layer number in tensor");
        static const std::map<std::string, std::string> names = {
            {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"},
            {"attn_q_norm.weight", "self_attn.q_norm.weight"}, {"attn_k_norm.weight", "self_attn.k_norm.weight"},
            {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_k.weight", "self_attn.k_proj.weight"},
            {"attn_v.weight", "self_attn.v_proj.weight"}, {"attn_output.weight", "self_attn.o_proj.weight"},
            {"ffn_gate_inp.weight", "mlp.gate.weight"},
            /* The stacked layout the safetensors path already reads. */
            {"ffn_gate_exps.weight", "mlp.switch_mlp.gate_proj.weight"}, {"ffn_up_exps.weight", "mlp.switch_mlp.up_proj.weight"},
            {"ffn_down_exps.weight", "mlp.switch_mlp.down_proj.weight"},
        };
        auto it = names.find(n.substr(dot + 1));
        if (it == names.end()) bad("unknown qwen3moe layer tensor " + n);
        return "model.layers." + n.substr(4, dot - 4) + "." + it->second;
    }
};

} // namespace bloodengine::vulkan
#endif

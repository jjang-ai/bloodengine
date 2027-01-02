/*
 * gguf_dense_model.h — bounded mapped GGUF tensor view for dense Qwen2/Qwen3.
 * MIT License. The Blood CLI continues to own GGUF tokenizer/model metadata
 * and the native ABI reads only the data needed to execute these weights.
 */
#ifndef BLOODENGINE_VULKAN_GGUF_DENSE_MODEL_H
#define BLOODENGINE_VULKAN_GGUF_DENSE_MODEL_H

#include "safetensors_map.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace bloodengine::vulkan {

inline float gguf_half(uint16_t h) {
    const int e = (h >> 10) & 31, f = h & 1023;
    const float mag = e == 0 ? std::ldexp(static_cast<float>(f), -24)
                         : e == 31 ? (f ? NAN : INFINITY)
                         : std::ldexp(static_cast<float>(f + 1024), e - 25);
    return (h & 0x8000) ? -mag : mag;
}

/* Q8_0 is one FP16 scale and 32 signed bytes. Existing shaders accept
 * unsigned affine codes: code = q + 128, scale = d, bias = -128*d.
 * No new shader or lossy second quantization is needed. */
inline void repack_q8_row(const uint8_t* src, uint32_t width, uint8_t* codes, float* scales, float* biases) {
    if (!width || width % 32u) throw std::invalid_argument("GGUF Q8_0 requires complete blocks");
    for (uint32_t g = 0; g < width / 32; ++g, src += 34) {
        const uint16_t h = static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
        const float d = gguf_half(h);
        if (!std::isfinite(d)) throw std::invalid_argument("GGUF Q8_0 has a nonfinite block scale");
        scales[g] = d;
        biases[g] = -128.0f * d;
        for (uint32_t j = 0; j < 32; ++j) codes[g * 32 + j] = src[2 + j] ^ 0x80u;
    }
}

/* The grouped K formats use 256-element superblocks. Decode only the integer
 * fields and FP16 block coefficients. Convert exactly into the existing packed
 * affine4/affine6 layout; no float weight materialization or requantization. */
inline float gguf_scale(const uint8_t* p) {
    const float d = gguf_half(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
    if (!std::isfinite(d)) throw std::invalid_argument("GGUF K block has a nonfinite scale");
    return d;
}

/* Legacy Q5_0 uses a signed FP16 scale, four high-bit bytes and sixteen
 * low-nibble bytes per 32 values. The unsigned code is q+16 and the
 * original weight is d*code - 16*d, exactly the existing affine5 layout. */
inline void repack_q50_row(const uint8_t* src, uint32_t width, uint8_t* codes, float* scales, float* biases) {
    if (!width || width % 32u) throw std::invalid_argument("GGUF Q5_0 requires complete blocks");
    for (uint32_t g = 0; g < width / 32; ++g, src += 22, codes += 20, ++scales, ++biases) {
        const float d = gguf_scale(src);
        *scales = d;
        *biases = -16.0f * d;
        std::fill(codes, codes + 20, 0);
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t hi = (src[2 + j/8] >> (j&7u)) & 1u;
            const uint32_t lo = (src[6 + j%16] >> ((j/16)*4)) & 15u;
            const uint32_t q = lo | (hi << 4);
            const uint32_t bit = j*5, sh = bit & 7u;
            codes[bit/8] |= static_cast<uint8_t>(q << sh);
            if (sh > 3) codes[bit/8+1] |= static_cast<uint8_t>(q >> (8-sh));
        }
    }
}

inline void repack_q4k_row(const uint8_t* src, uint32_t width, uint8_t* codes, float* scales, float* biases) {
    if (!width || width % 256u) throw std::invalid_argument("GGUF Q4_K requires complete superblocks");
    for (uint32_t i = 0; i < width / 256; ++i, src += 144, codes += 128, scales += 8, biases += 8) {
        const float d = gguf_scale(src), dm = gguf_scale(src + 2);
        const uint8_t* sm = src + 4;
        for (uint32_t g = 0; g < 8; ++g) {
            const uint32_t sc = g < 4 ? sm[g] & 63u : (sm[g+4] & 15u) | ((sm[g-4] >> 6u) << 4u);
            const uint32_t mn = g < 4 ? sm[g+4] & 63u : (sm[g+4] >> 4u) | ((sm[g] >> 6u) << 4u);
            scales[g] = d * sc;
            biases[g] = -dm * mn;
            const uint8_t* q = src + 16 + (g / 2) * 32;
            const uint32_t sh = (g & 1u) * 4;
            for (uint32_t j = 0; j < 16; ++j) {
                const uint32_t a = (q[j*2] >> sh) & 15u, b = (q[j*2+1] >> sh) & 15u;
                codes[g*16+j] = static_cast<uint8_t>(a | (b << 4));
            }
        }
    }
}

inline void repack_q5k_row(const uint8_t* src, uint32_t width, uint8_t* codes, float* scales, float* biases) {
    if (!width || width % 256u) throw std::invalid_argument("GGUF Q5_K requires complete superblocks");
    for (uint32_t i = 0; i < width / 256; ++i, src += 176, codes += 160, scales += 8, biases += 8) {
        const float d = gguf_scale(src), dm = gguf_scale(src + 2);
        const uint8_t* sm = src + 4;
        const uint8_t* high = src + 16;
        std::fill(codes, codes + 160, 0);
        for (uint32_t g = 0; g < 8; ++g) {
            const uint32_t sc = g < 4 ? sm[g] & 63u : (sm[g+4] & 15u) | ((sm[g-4] >> 6u) << 4u);
            const uint32_t mn = g < 4 ? sm[g+4] & 63u : (sm[g+4] >> 4u) | ((sm[g] >> 6u) << 4u);
            scales[g] = d * sc;
            biases[g] = -dm * mn;
            const uint8_t* low = src + 48 + (g / 2) * 32;
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t q = ((low[j] >> ((g & 1u)*4)) & 15u) | (((high[j] >> g) & 1u) << 4u);
                const uint32_t bit = (g*32+j)*5, sh = bit & 7u;
                codes[bit/8] |= static_cast<uint8_t>(q << sh);
                if (sh > 3) codes[bit/8+1] |= static_cast<uint8_t>(q >> (8-sh));
            }
        }
    }
}

inline void repack_q6k_row(const uint8_t* src, uint32_t width, uint8_t* codes, float* scales, float* biases) {
    if (!width || width % 256u) throw std::invalid_argument("GGUF Q6_K requires complete superblocks");
    for (uint32_t i = 0; i < width / 256; ++i, src += 210, codes += 192, scales += 16, biases += 16) {
        const float d = gguf_scale(src + 208);
        for (uint32_t g = 0; g < 16; ++g) {
            const int sc = src[192+g] < 128u ? src[192+g] : static_cast<int>(src[192+g])-256;
            scales[g] = d * sc;
            biases[g] = -32.0f * scales[g];
        }
        std::fill(codes, codes + 192, 0);
        for (uint32_t j = 0; j < 256; ++j) {
            const uint32_t half = j / 128, quadrant = (j % 128) / 32, lane = j % 32;
            const uint32_t lo = (src[half*64 + (quadrant & 1u)*32 + lane] >> ((quadrant/2)*4)) & 15u;
            const uint32_t hi = (src[128 + half*32 + lane] >> (2*quadrant)) & 3u;
            const uint32_t q = lo | (hi << 4);
            const uint32_t bit = j*6, sh = bit & 7u;
            codes[bit/8] |= static_cast<uint8_t>(q << sh);
            if (sh > 2) codes[bit/8+1] |= static_cast<uint8_t>(q >> (8-sh));
        }
    }
}

class GgufDenseModel final : public TensorModel {
public:
    explicit GgufDenseModel(const std::string& path) {
        files_.push_back(std::make_unique<FileView>(path));
        const FileView& f = *files_.back();
        Reader r(f);
        if (r.u32() != 0x46554747u || r.u32() != 3) bad("expected little-endian GGUF v3");
        const uint64_t nt = r.u64(), nk = r.u64();
        // At most 11 tensors per dense layer plus embedding/norm/head.
        if (!nt || nt > 65536 || nk > (1u << 22) || nk > (f.size() - r.position()) / 13) bad("invalid tensor/metadata count");
        static const std::set<std::string> global_keys = {
            "general.architecture", "general.file_type", "general.alignment", "split.count", "split.no", "split.tensors.count",
        };
        static const std::set<std::string> model_keys = {
            "embedding_length", "block_count", "attention.head_count",
            "attention.head_count_kv", "feed_forward_length", "context_length",
            "attention.key_length", "attention.value_length", "rope.dimension_count",
            "attention.sliding_window", "expert_count", "rope.scaling.type",
            "attention.layer_norm_rms_epsilon", "rope.freq_base",
        };
        for (uint64_t i = 0; i < nk; ++i) {
            const std::string key = r.string();
            const uint32_t type = r.u32();
            // Architecture metadata may occur before general.architecture.
            const bool model_key = key.compare(0,6,"qwen2.")==0 || key.compare(0,6,"qwen3.")==0;
            const bool capture = global_keys.count(key) != 0 || (model_key && model_keys.count(key.substr(6)) != 0);
            Json val = r.value(type, capture);
            if (capture && !metadata_.emplace(key, std::move(val)).second) bad("duplicate metadata key");
        }
        const std::string arch = str("general.architecture");
        if (arch != "qwen2" && arch != "qwen3") bad("Vulkan GGUF currently supports dense Qwen2 and Qwen3");
        const bool qwen2 = arch == "qwen2";
        file_type_ = integer("general.file_type");
        if (qwen2 && file_type_ != 7 && file_type_ != 15) bad("only Q8_0 and Q4_K_M GGUF weights are supported for Qwen2 in this path");
        if (file_type_ != 7 && file_type_ != 8 && file_type_ != 15 && file_type_ != 17 && file_type_ != 18) bad("only Q8_0, Q5_0, Q4_K_M, Q5_K_M and Q6_K GGUF weights are supported in this path");
        // llama.cpp's merged GGUF can retain split.count=0 as the single-file marker.
        // Accept it only with shard index zero and the matching complete tensor count.
        const uint64_t split_count = integer("split.count", 1);
        if (split_count > 1 || integer("split.no", 0) != 0) bad("split GGUF isn't supported yet");
        if (split_count == 0 &&
            (!metadata_.count("split.no") || !metadata_.count("split.tensors.count")))
            bad("merged GGUF needs complete split metadata");
        if (metadata_.count("split.tensors.count") && integer("split.tensors.count") != nt)
            bad("split GGUF tensor count mismatch");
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
            if (dims < 1 || dims > 2) bad("unsupported dense tensor dimensions");
            uint64_t elements = 1;
            for (uint32_t j = 0; j < dims; ++j) {
                const uint64_t n = r.u64();
                if (!n || n > UINT32_MAX || elements > UINT64_MAX / n) bad("invalid tensor dimensions");
                elements *= n;
                e.t.shape.push_back(n);
            }
            const uint64_t width = e.t.shape[0];
            std::reverse(e.t.shape.begin(), e.t.shape.end());  // GGUF dimensions are columns-first.
            const uint32_t ty = r.u32();
            e.offset = r.u64();
            if (e.offset % align) bad("unaligned tensor offset");
            // Quantizers use legacy 32-value blocks when the row cannot hold a K superblock.
            // The official Qwen2.5-0.5B Q4_K_M uses 896-wide Q5_0 and Q8_0 fallback matrices.
            const bool qwen2_k_fallback = qwen2 && file_type_ == 15 && width % 256 != 0;
            if (ty == 8 && (file_type_ == 7 || qwen2_k_fallback)) {
                if (dims != 2 || width % 32 || elements / 32 > UINT64_MAX / 34) bad("invalid Q8_0 block shape");
                e.t.dtype = "Q8_0";
                e.t.bytes = elements / 32 * 34;
            } else if (ty == 6 && (file_type_ == 8 || qwen2_k_fallback)) {
                if (dims != 2 || width % 32 || elements / 32 > UINT64_MAX / 22) bad("invalid Q5_0 block shape");
                e.t.dtype = "Q5_0";
                e.t.bytes = elements / 32 * 22;
            } else if ((file_type_ == 15 && (ty == 12 || ty == 14)) || (file_type_ == 17 && (ty == 13 || ty == 14)) || ((file_type_ == 8 || file_type_ == 18) && ty == 14)) {
                const uint64_t block = ty == 12 ? 144 : ty == 13 ? 176 : 210;
                if (dims != 2 || width % 256 || elements / 256 > UINT64_MAX / block) bad("invalid K-quant superblock shape");
                e.t.dtype = ty == 12 ? "Q4_K" : ty == 13 ? "Q5_K" : "Q6_K";
                e.t.bytes = elements / 256 * block;
            } else {
                const uint64_t item = ty == 0 ? 4 : (ty == 1 || ty == 30) ? 2 : 0;
                if (!item || elements > UINT64_MAX / item) bad("unsupported or oversized GGUF tensor type");
                e.t.dtype = ty == 0 ? "F32" : ty == 1 ? "F16" : "BF16";
                e.t.bytes = elements * item;
            }
            entries.push_back(std::move(e));
        }
        const uint64_t index_end = r.position();
        if (index_end > UINT64_MAX - (align - 1)) bad("tensor-data alignment overflow");
        const uint64_t base = (index_end + align - 1) & ~(align - 1);
        if (base > f.size()) bad("truncated index");
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.offset < b.offset; });
        uint64_t end = 0;
        for (auto& e : entries) {
            if (e.offset < end || e.offset > f.size() - base || e.t.bytes > f.size() - base - e.offset) bad("overlapping or truncated tensor");
            e.t.data = f.data() + base + e.offset;
            end = e.offset + e.t.bytes;
            if (!tensors_.emplace(logical_name(e.name, qwen2), std::move(e.t)).second) bad("duplicate tensor name");
        }
        const Tensor* emb = find("model.embed_tokens.weight");
        if (!emb || emb->shape.size() != 2) bad("missing token embedding");
        Json cfg; cfg.kind = Json::Object;
        Json model; model.kind = Json::String; model.str = arch; cfg.obj["model_type"] = model;
        auto key = [&](const char* suffix) { return arch + "." + suffix; };
        auto attribute = [&](const char* suffix, const char* name) { cfg.obj[name] = number(integer(key(suffix).c_str())); };
        attribute("embedding_length", "hidden_size");
        attribute("block_count", "num_hidden_layers");
        attribute("attention.head_count", "num_attention_heads");
        attribute("attention.head_count_kv", "num_key_value_heads");
        attribute("feed_forward_length", "intermediate_size");
        attribute("context_length", "max_position_embeddings");
        const uint64_t heads = integer(key("attention.head_count").c_str());
        if (!heads) bad("invalid attention head count");
        const uint64_t hd = integer(key("attention.key_length").c_str(), integer(key("embedding_length").c_str()) / heads);
        if (!hd || hd != integer(key("attention.value_length").c_str(), hd) ||
            hd != integer(key("rope.dimension_count").c_str(), hd)) bad("unequal or partial head/rope dimensions aren't supported");
        if (integer(key("attention.sliding_window").c_str(), 0) || integer(key("expert_count").c_str(), 0)) bad("sliding-window or expert Qwen isn't supported in this path");
        if (metadata_.count(key("rope.scaling.type")) && str(key("rope.scaling.type").c_str()) != "none") bad("GGUF rope scaling isn't supported yet");
        cfg.obj["head_dim"] = number(hd);
        cfg.obj["vocab_size"] = number(emb->shape[0]);
        cfg.obj["rms_norm_eps"] = real(key("attention.layer_norm_rms_epsilon").c_str());
        cfg.obj["rope_theta"] = real(key("rope.freq_base").c_str());
        config_ = std::move(cfg);
    }

    const Json& config() const { return config_; }
    const char* label() const { return file_type_ == 7 ? "GGUF Q8_0 (affine repack)" :
           file_type_ == 8 ? "GGUF Q5_0 (affine repack)" : file_type_ == 15 ? "GGUF Q4_K_M (affine repack)" : file_type_ == 17 ? "GGUF Q5_K_M (affine repack)" : "GGUF Q6_K (affine repack)"; }

private:
    static void bad(const char* what) { throw std::invalid_argument(std::string("GGUF: ") + what); }
    static Json number(uint64_t v) { Json j; j.kind = Json::Number; j.str = std::to_string(v); j.num = static_cast<double>(v); return j; }
    class Reader {
    public:
        explicit Reader(const FileView& file) : f_(file) {}
        uint64_t position() const { return at_; }
        const uint8_t* take(uint64_t n) {
            if (n > f_.size() - at_) bad("truncated header");
            const uint8_t* p = f_.data() + at_; at_ += n; return p;
        }
        uint64_t read(uint32_t n) { const uint8_t* p = take(n); uint64_t v = 0; for (uint32_t i = 0; i < n; ++i) v |= uint64_t(p[i]) << (8*i); return v; }
        uint32_t u32() { return static_cast<uint32_t>(read(4)); }
        uint64_t u64() { return read(8); }
        std::string string(bool copy = true) {
            const uint64_t n = u64(); const uint8_t* p = take(n);
            if (!copy) return {};
            if (n > (1u << 20)) bad("oversized metadata or tensor name");
            return std::string(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
        }
        Json value(uint32_t type, bool capture) {
            Json j;
            if (type == 8) { j.str = string(capture); if (capture) j.kind = Json::String; return j; }
            if (type == 9) {
                const uint32_t et = u32(); const uint64_t n = u64();
                if (et == 9 || et > 12) bad("invalid metadata array type");
                if (et == 8) {
                    if (n > (f_.size() - at_) / 8) bad("invalid metadata array length");
                    for (uint64_t i = 0; i < n; ++i) string(false);
                } else {
                    const uint32_t size = width(et);
                    if (!size || n > (f_.size() - at_) / size) bad("invalid metadata array length");
                    take(n * size);
                }
                return j;
            }
            const uint32_t size = width(type);
            if (!size) bad("unknown metadata type");
            const uint64_t v = read(size);
            if (!capture) return j;
            if (type == 6) { const uint32_t raw = static_cast<uint32_t>(v); float x; std::memcpy(&x, &raw, 4); j.kind = Json::Number; j.num = x; return j; }
            if (type == 12) { double x; std::memcpy(&x, &v, 8); j.kind = Json::Number; j.num = x; return j; }
            if (type == 7) { if (v > 1) bad("invalid boolean"); j.kind = Json::Bool; j.b = v != 0; return j; }
            if (type == 1 || type == 3 || type == 5 || type == 11) {
                if (v & (uint64_t{1} << (size*8-1))) bad("negative numeric metadata is unsupported");
            }
            return number(v);
        }
    private:
        static uint32_t width(uint32_t t) {
            if (t == 0 || t == 1 || t == 7) return 1;
            if (t == 2 || t == 3) return 2;
            if (t == 4 || t == 5 || t == 6) return 4;
            if (t == 10 || t == 11 || t == 12) return 8;
            return 0;
        }
        const FileView& f_;
        uint64_t at_ = 0;
    };
    std::map<std::string, Json> metadata_;
    Json config_;
    uint64_t file_type_ = 0;
    uint64_t integer(const char* key, uint64_t def = UINT64_MAX) const {
        auto it = metadata_.find(key);
        if (it != metadata_.end()) return it->second.as_u64(key);
        if (def == UINT64_MAX) bad("missing integer model metadata");
        return def;
    }
    std::string str(const char* key) const {
        auto it = metadata_.find(key);
        if (it == metadata_.end() || it->second.kind != Json::String) bad("missing string model metadata");
        return it->second.str;
    }
    Json real(const char* key) const {
        auto it = metadata_.find(key);
        if (it == metadata_.end() || it->second.kind != Json::Number || !std::isfinite(it->second.num) || it->second.num <= 0) bad("missing or invalid real model metadata");
        return it->second;
    }
    static std::string logical_name(const std::string& n, bool qwen2) {
        if (n == "token_embd.weight") return "model.embed_tokens.weight";
        if (n == "output_norm.weight") return "model.norm.weight";
        if (n == "output.weight") return "lm_head.weight";
        if (n.compare(0, 4, "blk.") != 0) bad("unknown Qwen tensor");
        const size_t dot = n.find('.', 4);
        if (dot == std::string::npos || dot == 4 || n.substr(4, dot - 4).find_first_not_of("0123456789") != std::string::npos) bad("bad layer number in tensor");
        const std::string layer = "model.layers." + n.substr(4, dot - 4) + ".";
        const std::string suffix = n.substr(dot + 1);
        if (qwen2) {
            if (suffix == "attn_q.bias") return layer + "self_attn.q_proj.bias";
            if (suffix == "attn_k.bias") return layer + "self_attn.k_proj.bias";
            if (suffix == "attn_v.bias") return layer + "self_attn.v_proj.bias";
            if (suffix == "attn_q_norm.weight" || suffix == "attn_k_norm.weight") bad("Qwen2 Q/K normalization isn't supported");
        }
        static const std::map<std::string, std::string> names = {
            {"attn_norm.weight", "input_layernorm.weight"}, {"ffn_norm.weight", "post_attention_layernorm.weight"},
            {"attn_q_norm.weight", "self_attn.q_norm.weight"}, {"attn_k_norm.weight", "self_attn.k_norm.weight"},
            {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_k.weight", "self_attn.k_proj.weight"},
            {"attn_v.weight", "self_attn.v_proj.weight"}, {"attn_output.weight", "self_attn.o_proj.weight"},
            {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"}, {"ffn_down.weight", "mlp.down_proj.weight"},
        };
        auto it = names.find(suffix);
        if (it == names.end()) bad("unknown Qwen layer tensor");
        return layer + it->second;
    }
};

} // namespace bloodengine::vulkan
#endif

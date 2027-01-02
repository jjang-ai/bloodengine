// BloodEngine HIP backend: sharded GGUF tensor reader.
// Licensed under the MIT License.
#ifndef BE_HIP_GGUF_SPLIT_READER_H
#define BE_HIP_GGUF_SPLIT_READER_H

#include "kernels/q8_0_gemv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bloodengine::hip {

struct SplitTensorInfo {
    std::string name;
    uint32_t shard_idx;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t file_offset;
    uint64_t byte_size;
};

struct Qwen4ModelConfig {
    std::string arch;
    uint32_t n_layers{}, n_ctx_train{}, hidden_size{}, n_heads{}, n_kv_heads{};
    uint32_t head_dim{}, rope_dims{}, vocab_size{};
    float rope_freq_base{}, rms_eps{};
    uint32_t expert_count{}, expert_used_count{}, expert_ffn_length{}, shared_expert_ffn_length{};
    uint32_t ssm_conv_kernel{}, ssm_state_size{}, ssm_group_count{}, ssm_time_step_rank{}, ssm_inner_size{};
    std::vector<uint8_t> recurrent_layers;
    uint32_t hc_count{}, hc_low_rank{};
    uint32_t indexer_head_count{}, indexer_key_length{}, indexer_top_k{};
    std::vector<uint32_t> ple_layers;
    uint32_t ple_ngram_size{}, ple_heads_per_ngram{}, ple_conv_kernel{}, ple_embd_dim{}, ple_eos_token_id{};
    std::vector<uint64_t> ple_multipliers, ple_head_offsets, ple_head_vocab_sizes;
};

class GgufSplitFile {
public:
    static GgufSplitFile open(const std::string& path) {
        namespace fs = std::filesystem;
        GgufSplitFile result;
        fs::path first = fs::absolute(path);
        if (fs::is_directory(first)) {
            first = directory_entry(first);
        }
        const SplitName name = split_name(first);
        const uint32_t count = name.count ? name.count : 1;
        uint64_t expected_tensors = 0;
        for (uint32_t index = 0; index < count; ++index) {
            fs::path shard = first;
            if (name.count) {
                char suffix[32];
                std::snprintf(suffix, sizeof suffix, "-%05u-of-%05u.gguf", index + 1, count);
                shard.replace_filename(name.prefix + suffix);
            }
            result.read_shard(shard, index, count, name.count != 0, expected_tensors);
        }
        if (result.tensor_count() != expected_tensors) {
            throw std::runtime_error("GGUF split tensor total does not match the tensor directory");
        }
        return result;
    }

    std::size_t shard_count() const { return shards_.size(); }
    std::size_t tensor_count() const { return tensors_.size(); }

    const SplitTensorInfo* find_tensor(const std::string& name) const {
        const auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    const SplitTensorInfo& tensor(const std::string& name) const {
        const auto* t = find_tensor(name);
        if (!t) {
            throw std::runtime_error("missing GGUF tensor: " + name);
        }
        return *t;
    }

    // Missing or invalid configuration leaves out untouched.
    bool parse_qwen4_config(Qwen4ModelConfig& out) const {
        Qwen4ModelConfig c;
        const auto arch = metadata_.find("general.architecture");
        if (arch == metadata_.end()) {
            return false;
        }
        c.arch = arch->second.text;
        if (c.arch != "qwen4exp" && c.arch != "qwen4" && c.arch != "qwen35" &&
            c.arch != "qwen3_5" && c.arch != "qwen3moe") {
            return false;
        }
        const std::string prefix = c.arch + ".";
        try {
            const auto u32 = [&](const char* key, uint32_t fallback = 0) {
                return narrow(get_uint(metadata_, prefix + key, fallback));
            };
            c.n_layers = u32("block_count");
            c.n_ctx_train = u32("context_length");
            c.hidden_size = u32("embedding_length");
            c.n_heads = u32("attention.head_count");
            if (!c.n_layers || c.n_layers > max_config_array || !c.hidden_size || !c.n_heads) {
                return false;
            }
            c.n_kv_heads = u32("attention.head_count_kv", c.n_heads);
            c.head_dim = u32("attention.key_length", c.hidden_size / c.n_heads);
            c.rope_dims = u32("rope.dimension_count");
            if (!c.rope_dims) {
                const auto sections = uint_array(prefix + "rope.dimension_sections");
                uint64_t pairs = 0;
                for (uint64_t section : sections) {
                    pairs += narrow(section);
                }
                c.rope_dims = sections.empty() ? c.head_dim : narrow(2 * pairs);
            }
            c.rope_freq_base = get_float(prefix + "rope.freq_base", 10000.0f);
            c.rms_eps = get_float(prefix + "attention.layer_norm_rms_epsilon", 1e-6f);
            const auto* embedding = find_tensor("token_embd.weight");
            const auto tokens = metadata_.find("tokenizer.ggml.tokens");
            const uint64_t vocab = embedding && embedding->n_dims == 2 ? embedding->dims[1] :
                (tokens == metadata_.end() ? 0 : tokens->second.count);
            c.vocab_size = narrow(get_uint(metadata_, prefix + "vocab_size", vocab));

            c.expert_count = u32("expert_count");
            c.expert_used_count = u32("expert_used_count");
            c.expert_ffn_length = u32("expert_feed_forward_length");
            c.shared_expert_ffn_length = u32("expert_shared_feed_forward_length");
            c.ssm_conv_kernel = u32("ssm.conv_kernel");
            c.ssm_state_size = u32("ssm.state_size");
            c.ssm_group_count = u32("ssm.group_count");
            c.ssm_time_step_rank = u32("ssm.time_step_rank");
            c.ssm_inner_size = u32("ssm.inner_size");
            c.hc_count = u32("hyper_connection.count");
            c.hc_low_rank = u32("hyper_connection.low_rank");
            c.indexer_head_count = u32("attention.indexer.head_count");
            c.indexer_key_length = u32("attention.indexer.key_length");
            c.indexer_top_k = u32("attention.indexer.top_k");
            c.ple_ngram_size = u32("ple.ngram_size");
            c.ple_heads_per_ngram = u32("ple.heads_per_ngram");
            c.ple_conv_kernel = u32("ple.conv_kernel");
            c.ple_embd_dim = u32("embedding_length_per_layer_input");
            const auto ple_eos = metadata_.find(prefix + "ple.eos_token_id");
            c.ple_eos_token_id = ple_eos == metadata_.end() ?
                narrow(get_uint(metadata_, "tokenizer.ggml.eos_token_id", 0)) : u32("ple.eos_token_id");
            c.ple_multipliers = uint_array(prefix + "ple.layer_multipliers");
            c.ple_head_offsets = uint_array(prefix + "ple.head_offsets");
            c.ple_head_vocab_sizes = uint_array(prefix + "ple.head_vocab_sizes");
            for (uint64_t layer : uint_array(prefix + "ple.layers")) {
                if (layer >= c.n_layers) {
                    return false;
                }
                c.ple_layers.push_back(static_cast<uint32_t>(layer));
            }

            c.recurrent_layers.resize(c.n_layers);
            const auto recurrent_key = prefix + "attention.recurrent_layers";
            if (metadata_.count(recurrent_key)) {
                const auto recurrent = uint_array(recurrent_key);
                if (recurrent.size() != c.n_layers) {
                    return false;
                }
                for (std::size_t i = 0; i < recurrent.size(); ++i) {
                    if (recurrent[i] > 1) {
                        return false;
                    }
                    c.recurrent_layers[i] = static_cast<uint8_t>(recurrent[i]);
                }
            } else {
                const uint32_t interval = u32("full_attention_interval");
                for (uint32_t i = 0; interval && i < c.n_layers; ++i) {
                    c.recurrent_layers[i] = (i + 1) % interval != 0;
                }
            }
        } catch (const std::runtime_error&) {
            return false;
        }
        if (!c.n_kv_heads || !c.head_dim || c.expert_used_count > c.expert_count ||
            (c.arch == "qwen4exp" && !has_qwen4exp_tensors(c))) {
            return false;
        }
        out = std::move(c);
        return true;
    }

    std::vector<float> read_tensor_f32(const SplitTensorInfo& t) const {
        check_descriptor(t);
        if (t.type != f32 && t.type != f16 && t.type != bf16) {
            throw std::runtime_error("expected a floating-point GGUF tensor: " + t.name);
        }
        std::vector<float> values;
        read_items(t, t.type == f32 ? 4 : 2, values,
                   [type = t.type](uint64_t bits) {
            if (type == f16) {
                return be_f16_to_f32(static_cast<uint16_t>(bits));
            }
            return fp32(static_cast<uint32_t>(type == bf16 ? bits << 16 : bits));
        });
        return values;
    }

    std::vector<uint16_t> read_tensor_bf16(const SplitTensorInfo& t) const {
        check_descriptor(t);
        if (t.type != bf16) {
            throw std::runtime_error("expected a BF16 GGUF tensor: " + t.name);
        }
        std::vector<uint16_t> values;
        read_items(t, 2, values,
                   [](uint64_t bits) { return static_cast<uint16_t>(bits); });
        return values;
    }

    void read_q8_0_as_soa(const SplitTensorInfo& t, std::vector<int8_t>& qs,
                         std::vector<uint16_t>& scales) const {
        check_descriptor(t);
        if (t.type != q8_0) {
            throw std::runtime_error("expected a Q8_0 GGUF tensor: " + t.name);
        }
        read_q8_slice(t, 0, t.byte_size, qs, scales);
    }

    void read_q8_0_expert_as_soa(const SplitTensorInfo& t, uint32_t expert_idx,
                                std::vector<int8_t>& qs, std::vector<uint16_t>& scales) const {
        check_descriptor(t);
        if (t.type != q8_0 || t.n_dims != 3 || expert_idx >= t.dims[2]) {
            throw std::runtime_error("invalid Q8_0 expert slice: " + t.name);
        }
        const uint64_t bytes_per_expert = t.byte_size / t.dims[2];
        read_q8_slice(t, expert_idx * bytes_per_expert, bytes_per_expert, qs, scales);
    }

    // The row index spans the outer dimensions in GGUF storage order.
    void read_iq4_nl_row_f32(const SplitTensorInfo& t, uint64_t row_idx, float* out_f32) const {
        check_descriptor(t);
        if (t.type != iq4_nl || !out_f32 ||
            t.dims[0] > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::runtime_error("invalid IQ4_NL row destination or tensor: " + t.name);
        }
        const uint64_t row_bytes = (t.dims[0] / 32) * iq4_bytes;
        if (row_idx >= t.byte_size / row_bytes) {
            throw std::runtime_error("IQ4_NL row index out of bounds: " + t.name);
        }

        static constexpr int levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                            1, 13, 25, 38, 53, 69, 89, 113};
        auto in = tensor_input(t, row_idx * row_bytes);
        unsigned char packed[256 * iq4_bytes];
        for (uint64_t blocks = row_bytes / iq4_bytes; blocks;) {
            const auto chunk = static_cast<std::size_t>(std::min<uint64_t>(blocks, 256));
            in.read(packed, chunk * iq4_bytes);
            const unsigned char* block = packed;
            for (std::size_t i = 0; i < chunk; ++i, block += iq4_bytes, out_f32 += 32) {
                const float scale = be_f16_to_f32(static_cast<uint16_t>(in.decode(block, 2)));
                for (std::size_t j = 0; j < 16; ++j) {
                    const unsigned char code = block[2 + j];
                    out_f32[j] = scale * levels[code & 15];
                    out_f32[16 + j] = scale * levels[code >> 4];
                }
            }
            blocks -= chunk;
        }
    }

private:
    static constexpr uint32_t f32 = 0, f16 = 1, q8_0 = 8, iq4_nl = 20, bf16 = 30;
    static constexpr uint64_t iq4_bytes = 18, max_config_array = 65536;
    enum ValueType : uint32_t {
        u8_value, i8_value, u16_value, i16_value, u32_value, i32_value, f32_value,
        bool_value, string_value, array_value, u64_value, i64_value, f64_value
    };

    static float fp32(uint32_t bits) {
        static_assert(sizeof(float) == sizeof(bits) && std::numeric_limits<float>::is_iec559);
        float value;
        std::memcpy(&value, &bits, sizeof value);
        return value;
    }

    struct Input {
        explicit Input(const std::filesystem::path& path)
            : file(path, std::ios::binary | std::ios::ate) {
            const auto end = file.tellg();
            if (end < 0) {
                throw std::runtime_error("cannot open GGUF shard: " + path.string());
            }
            size = static_cast<uint64_t>(end);
            seek(0);
        }

        uint64_t remaining() const { return size - pos; }

        void seek(uint64_t offset) {
            if (offset > size || !file.seekg(static_cast<std::streamoff>(offset))) {
                throw std::runtime_error("invalid GGUF file offset");
            }
            pos = offset;
        }

        void skip(uint64_t bytes) {
            if (bytes > remaining()) {
                throw std::runtime_error("truncated GGUF metadata or tensor directory");
            }
            // Short string skips stay inside the stream buffer where possible.
            if (bytes < 4096) {
                if (!file.ignore(static_cast<std::streamsize>(bytes)) ||
                    static_cast<uint64_t>(file.gcount()) != bytes) {
                    throw std::runtime_error("truncated GGUF metadata");
                }
                pos += bytes;
            } else {
                seek(pos + bytes);
            }
        }

        void read(void* dst, std::size_t bytes) {
            if (bytes > remaining() || bytes > std::numeric_limits<std::streamsize>::max() ||
                !file.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes))) {
                throw std::runtime_error("truncated GGUF read");
            }
            pos += bytes;
        }

        uint64_t decode(const unsigned char* bytes, std::size_t width) const {
            uint64_t value = 0;
            for (std::size_t i = 0; i < width; ++i) {
                const auto index = big_endian ? i : width - 1 - i;
                value = (value << 8) | bytes[index];
            }
            return value;
        }

        uint64_t number(std::size_t width) {
            unsigned char bytes[8];
            read(bytes, width);
            return decode(bytes, width);
        }

        uint32_t u32() { return static_cast<uint32_t>(number(4)); }

        std::string text(uint64_t limit) {
            const auto length = number(8);
            if (length > limit || length > remaining()) {
                throw std::runtime_error("invalid GGUF string length");
            }
            std::string value(static_cast<std::size_t>(length), '\0');
            read(value.data(), value.size());
            return value;
        }

        std::ifstream file;
        uint64_t size{}, pos{};
        bool big_endian{};
    };

    struct SplitName {
        std::string prefix;
        uint32_t number{}, count{};
    };

    static SplitName split_name(const std::filesystem::path& path) {
        const auto base = path.filename().string();
        if (base.size() <= 20 || base.compare(base.size() - 5, 5, ".gguf") != 0) {
            return {};
        }
        const auto start = base.size() - 20;
        if (base[start] != '-' || base.compare(start + 6, 4, "-of-") != 0) {
            return {};
        }
        const auto digits = [&](std::size_t offset) {
            uint32_t value = 0;
            for (std::size_t i = offset; i < offset + 5; ++i) {
                if (base[i] < '0' || base[i] > '9') {
                    return uint32_t{0};
                }
                value = value * 10 + static_cast<uint32_t>(base[i] - '0');
            }
            return value;
        };
        const uint32_t number = digits(start + 1), count = digits(start + 10);
        if (!number || !count || number > count) {
            throw std::runtime_error("invalid GGUF shard filename: " + base);
        }
        return {base.substr(0, start), number, count};
    }

    static std::filesystem::path directory_entry(const std::filesystem::path& dir) {
        namespace fs = std::filesystem;
        fs::path model;
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".gguf") {
                continue;
            }
            const auto name = split_name(entry.path());
            if (name.count && name.number != 1) {
                continue;
            }
            if (!model.empty()) {
                throw std::runtime_error("multiple GGUF models in directory: " + dir.string());
            }
            model = entry.path();
        }
        if (model.empty()) {
            throw std::runtime_error("no GGUF model or first shard in directory: " + dir.string());
        }
        return model;
    }

    static uint64_t product(uint64_t a, uint64_t b) {
        if (b && a > std::numeric_limits<uint64_t>::max() / b) {
            throw std::runtime_error("GGUF size overflow");
        }
        return a * b;
    }

    static uint32_t narrow(uint64_t value) {
        if (value > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("GGUF config value exceeds uint32_t");
        }
        return static_cast<uint32_t>(value);
    }

    static std::size_t value_width(uint32_t type) {
        static constexpr std::size_t widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (type > f64_value) {
            throw std::runtime_error("unknown GGUF metadata type");
        }
        return widths[type];
    }

    struct MetadataValue {
        uint32_t type{}, element_type{};
        uint64_t number{}, count{};
        std::string text;
        std::vector<uint64_t> items;
    };
    using Metadata = std::unordered_map<std::string, MetadataValue>;

    static uint64_t unsigned_value(uint32_t type, uint64_t bits, const std::string& key) {
        switch (type) {
            case u8_value: case u16_value: case u32_value: case u64_value:
                return bits;
            case i8_value: case i16_value: case i32_value: case i64_value:
                if (!(bits >> (value_width(type) * 8 - 1))) {
                    return bits;
                }
                break;
            case bool_value:
                if (bits <= 1) {
                    return bits;
                }
                break;
        }
        throw std::runtime_error("invalid nonnegative GGUF integer: " + key);
    }

    static uint64_t get_uint(const Metadata& metadata, const std::string& key, uint64_t fallback) {
        const auto it = metadata.find(key);
        return it == metadata.end() ? fallback : unsigned_value(it->second.type, it->second.number, key);
    }

    float get_float(const std::string& key, float fallback) const {
        const auto it = metadata_.find(key);
        if (it == metadata_.end()) {
            return fallback;
        }
        const auto& value = it->second;
        double number;
        if (value.type == f32_value) {
            number = fp32(static_cast<uint32_t>(value.number));
        } else if (value.type == f64_value) {
            static_assert(sizeof(double) == sizeof(uint64_t) && std::numeric_limits<double>::is_iec559);
            std::memcpy(&number, &value.number, sizeof number);
        } else {
            throw std::runtime_error("invalid GGUF floating-point metadata: " + key);
        }
        if (!std::isfinite(number) || std::abs(number) > std::numeric_limits<float>::max()) {
            throw std::runtime_error("invalid GGUF floating-point value: " + key);
        }
        return static_cast<float>(number);
    }

    std::vector<uint64_t> uint_array(const std::string& key) const {
        const auto it = metadata_.find(key);
        if (it == metadata_.end()) {
            return {};
        }
        const auto& value = it->second;
        if (value.type != array_value || value.count != value.items.size() ||
            !value_width(value.element_type) || value.element_type == f32_value ||
            value.element_type == f64_value) {
            throw std::runtime_error("invalid GGUF integer array: " + key);
        }
        auto items = value.items;
        for (auto& item : items) {
            item = unsigned_value(value.element_type, item, key);
        }
        return items;
    }

    static void read_value(Input& in, uint32_t type, MetadataValue* value,
                           bool keep_contents, unsigned depth = 0) {
        const auto width = value_width(type);
        if (width) {
            if (value) {
                value->number = in.number(width);
            } else {
                in.skip(width);
            }
        } else if (type == string_value) {
            if (value && keep_contents) {
                value->text = in.text(65535);
            } else {
                in.skip(in.number(8));
            }
        } else {
            if (depth == 32) {
                throw std::runtime_error("GGUF metadata arrays nested too deeply");
            }
            const uint32_t element = in.u32();
            const uint64_t count = in.number(8);
            const std::size_t element_width = value_width(element);
            if (value) {
                value->element_type = element;
                value->count = count;
            }
            if (element_width) {
                if (count > in.remaining() / element_width) {
                    throw std::runtime_error("truncated GGUF numeric array");
                }
                if (value && keep_contents && count <= max_config_array) {
                    value->items.resize(static_cast<std::size_t>(count));
                    for (auto& item : value->items) {
                        item = in.number(element_width);
                    }
                } else {
                    in.skip(count * element_width);
                }
            } else {
                const uint64_t min_width = element == string_value ? 8 : 12;
                if (count > in.remaining() / min_width) {
                    throw std::runtime_error("truncated GGUF variable-length array");
                }
                for (uint64_t i = 0; i < count; ++i) {
                    read_value(in, element, nullptr, false, depth + 1);
                }
            }
        }
    }

    static uint64_t tensor_bytes(const SplitTensorInfo& t) {
        uint64_t row = t.dims[0];
        switch (t.type) {
            case f32: row = product(row, 4); break;
            case f16: case bf16: row = product(row, 2); break;
            case q8_0: case iq4_nl:
                if (row % 32 != 0) {
                    throw std::runtime_error("unaligned GGUF quantized row: " + t.name);
                }
                row = product(row / 32, t.type == q8_0 ? BE_Q8_0_BLOCK_BYTES : iq4_bytes);
                break;
            default: throw std::runtime_error("unsupported GGUF tensor type: " + t.name);
        }
        for (uint32_t axis = 1; axis < t.n_dims; ++axis) {
            row = product(row, t.dims[axis]);
        }
        return row;
    }

    void read_shard(const std::filesystem::path& path, uint32_t index, uint32_t count,
                    bool split_filename, uint64_t& expected_tensors) {
        Input in(path);
        char magic[4];
        in.read(magic, sizeof magic);
        if (std::memcmp(magic, "GGUF", sizeof magic) != 0) {
            throw std::runtime_error("invalid GGUF magic");
        }
        const auto version = in.u32();
        in.big_endian = version == 0x03000000;
        if (version != 2 && version != 3 && !in.big_endian) {
            throw std::runtime_error("unsupported GGUF version");
        }
        const auto tensor_count = in.number(8);
        const auto metadata_count = in.number(8);
        if (metadata_count > in.remaining() / 13) {
            throw std::runtime_error("truncated GGUF metadata directory");
        }

        Metadata metadata;
        for (uint64_t i = 0; i < metadata_count; ++i) {
            const auto key = in.text(65535);
            const uint32_t type = in.u32();
            const bool shard_key = key == "general.alignment" || key == "split.no" ||
                                   key == "split.count" || key == "split.tensors.count";
            if (!index || shard_key) {
                MetadataValue entry;
                entry.type = type;
                const bool keep_contents = key == "general.architecture" ||
                                           (type == array_value && key.compare(0, 10, "tokenizer.") != 0);
                read_value(in, type, &entry, keep_contents);
                if (!metadata.emplace(key, std::move(entry)).second) {
                    throw std::runtime_error("duplicate GGUF metadata key: " + key);
                }
            } else {
                read_value(in, type, nullptr, false);
            }
        }
        const uint64_t alignment = get_uint(metadata, "general.alignment", 32);
        if (!alignment || alignment % 8 != 0 || alignment > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("invalid GGUF alignment");
        }
        uint64_t total = tensor_count;
        if (split_filename || metadata.count("split.no") || metadata.count("split.count") ||
            metadata.count("split.tensors.count")) {
            if (get_uint(metadata, "split.no", count) != index ||
                get_uint(metadata, "split.count", 0) != count ||
                !metadata.count("split.tensors.count")) {
                throw std::runtime_error("inconsistent GGUF shard metadata: " + path.string());
            }
            total = get_uint(metadata, "split.tensors.count", 0);
        }
        if (!index) {
            expected_tensors = total;
            metadata_ = std::move(metadata);
        }
        if (total != expected_tensors || tensors_.size() > total || tensor_count > total - tensors_.size()) {
            throw std::runtime_error("inconsistent GGUF split tensor count: " + path.string());
        }
        if (tensor_count > in.remaining() / 32) {
            throw std::runtime_error("truncated GGUF tensor directory");
        }
        std::vector<SplitTensorInfo> entries;
        for (uint64_t i = 0; i < tensor_count; ++i) {
            SplitTensorInfo t{};
            t.name = in.text(65535);
            t.shard_idx = index;
            t.n_dims = in.u32();
            if (!t.n_dims || t.n_dims > 4) {
                throw std::runtime_error("invalid GGUF tensor rank: " + t.name);
            }
            for (uint32_t axis = 0; axis < t.n_dims; ++axis) {
                t.dims[axis] = in.number(8);
                if (!t.dims[axis]) {
                    throw std::runtime_error("invalid GGUF tensor dimension: " + t.name);
                }
            }
            t.type = in.u32();
            t.file_offset = in.number(8);
            t.byte_size = tensor_bytes(t);
            if (t.file_offset % alignment) {
                throw std::runtime_error("unaligned GGUF tensor offset: " + t.name);
            }
            entries.push_back(std::move(t));
        }
        if (!entries.empty()) {
            in.skip((alignment - in.pos % alignment) % alignment);
        }
        std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            return a.file_offset < b.file_offset;
        });
        uint64_t previous_end = 0;
        for (auto& t : entries) {
            if (t.file_offset < previous_end || t.file_offset > in.remaining() ||
                t.byte_size > in.remaining() - t.file_offset) {
                throw std::runtime_error("overlapping or truncated GGUF tensor: " + t.name);
            }
            previous_end = t.file_offset + t.byte_size;
            t.file_offset += in.pos;
            const auto key = t.name;
            if (!tensors_.emplace(key, std::move(t)).second) {
                throw std::runtime_error("duplicate GGUF tensor: " + key);
            }
        }
        shards_.push_back({path, in.big_endian});
    }

    void check_descriptor(const SplitTensorInfo& t) const {
        const auto& known = tensor(t.name);
        if (t.shard_idx != known.shard_idx || t.n_dims != known.n_dims || t.type != known.type ||
            t.file_offset != known.file_offset || t.byte_size != known.byte_size ||
            !std::equal(t.dims, t.dims + 4, known.dims)) {
            throw std::runtime_error("GGUF tensor descriptor does not match file: " + t.name);
        }
    }

    Input tensor_input(const SplitTensorInfo& t, uint64_t offset) const {
        const auto& shard = shards_[t.shard_idx];
        Input in(shard.path);
        in.big_endian = shard.big_endian;
        in.seek(t.file_offset + offset);
        return in;
    }

    template<typename T, typename Decode>
    void read_items(const SplitTensorInfo& t, std::size_t width, std::vector<T>& values,
                    Decode decode) const {
        const uint64_t count = t.byte_size / width;
        if (count > values.max_size()) {
            throw std::runtime_error("GGUF tensor exceeds host vector limits: " + t.name);
        }
        auto in = tensor_input(t, 0);
        values.resize(static_cast<std::size_t>(count));
        unsigned char buffer[8192];
        for (std::size_t first = 0; first < values.size();) {
            const auto chunk = std::min(sizeof buffer / width, values.size() - first);
            in.read(buffer, chunk * width);
            for (std::size_t i = 0; i < chunk; ++i) {
                values[first + i] = decode(in.decode(buffer + i * width, width));
            }
            first += chunk;
        }
    }

    void read_q8_slice(const SplitTensorInfo& t, uint64_t offset, uint64_t bytes,
                       std::vector<int8_t>& qs, std::vector<uint16_t>& scales) const {
        constexpr std::size_t elems = BE_Q8_0_BLOCK_ELEMS, stride = BE_Q8_0_BLOCK_BYTES;
        const auto blocks = bytes / stride;
        if (blocks > qs.max_size() / elems || blocks > scales.max_size()) {
            throw std::runtime_error("Q8_0 tensor exceeds host vector limits: " + t.name);
        }
        auto in = tensor_input(t, offset);
        qs.resize(static_cast<std::size_t>(blocks) * elems);
        scales.resize(static_cast<std::size_t>(blocks));
        unsigned char packed[256 * stride];
        for (std::size_t first = 0; first < scales.size();) {
            const auto chunk = std::min<std::size_t>(256, scales.size() - first);
            in.read(packed, chunk * stride);
            for (std::size_t i = 0; i < chunk; ++i) {
                const auto* block = packed + i * stride;
                scales[first + i] = static_cast<uint16_t>(in.decode(block, 2));
                std::memcpy(qs.data() + (first + i) * elems, block + 2, elems);
            }
            first += chunk;
        }
    }

    bool has_qwen4exp_tensors(const Qwen4ModelConfig& c) const {
        const auto has = [&](const std::string& prefix, std::initializer_list<const char*> names) {
            return std::all_of(names.begin(), names.end(), [&](const char* name) {
                return find_tensor(prefix + name) != nullptr;
            });
        };
        if (!has("", {"token_embd.weight", "output.weight"}) ||
            (c.hc_count && !has("", {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"}))) {
            return false;
        }
        if (!c.ple_layers.empty() || c.ple_embd_dim) {
            const auto* ple = find_tensor("per_layer_token_embd.weight");
            if (!ple || ple->n_dims != 2 || (c.ple_embd_dim && c.ple_embd_dim != ple->dims[0])) {
                return false;
            }
        }
        for (uint32_t layer = 0; layer < c.n_layers; ++layer) {
            const auto prefix = "blk." + std::to_string(layer) + ".";
            if (!has(prefix, {"ffn_gate_inp.weight"})) {
                return false;
            }
            for (const char* suffix : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                const auto* experts = find_tensor(prefix + suffix);
                if (!experts || experts->n_dims != 3 || experts->dims[2] != c.expert_count) {
                    return false;
                }
            }
            if (c.shared_expert_ffn_length &&
                !has(prefix, {"ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight",
                              "ffn_up_shexp.weight", "ffn_down_shexp.weight"})) {
                return false;
            }
            if (c.hc_count && !has(prefix, {"hc_attn_norm.weight", "hc_attn_down_inject.weight",
                                           "hc_attn_up.weight", "hc_ffn_norm.weight",
                                           "hc_ffn_down_inject.weight", "hc_ffn_up.weight"})) {
                return false;
            }
            if (c.recurrent_layers[layer]) {
                if (!has(prefix, {"attn_qkv_gate.weight", "ssm_a", "ssm_beta_alpha.weight",
                                  "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight"})) {
                    return false;
                }
            } else if (!has(prefix, {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                                     "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight"}) ||
                       (c.indexer_head_count && !has(prefix, {"indexer.q_proj.weight", "indexer.k_proj.weight",
                                                              "indexer.q_norm.weight", "indexer.k_norm.weight"}))) {
                return false;
            }
        }
        for (const auto layer : c.ple_layers) {
            if (!has("blk." + std::to_string(layer) + ".",
                     {"ple_key.weight", "ple_value.weight", "ple_conv1d.weight", "ple_norm_conv.weight",
                      "ple_norm_key.weight", "ple_norm_query.weight"})) {
                return false;
            }
        }
        return true;
    }

    struct Shard {
        std::filesystem::path path;
        bool big_endian;
    };
    std::vector<Shard> shards_;
    Metadata metadata_;
    std::unordered_map<std::string, SplitTensorInfo> tensors_;
};

} // namespace bloodengine::hip
#endif // BE_HIP_GGUF_SPLIT_READER_H

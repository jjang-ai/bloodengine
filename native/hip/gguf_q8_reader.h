// BloodEngine HIP backend: dense Q8_0 GGUF reader.
// Licensed under the MIT License.
#ifndef BE_HIP_GGUF_Q8_READER_H
#define BE_HIP_GGUF_Q8_READER_H

#include "kernels/q8_0_gemv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bloodengine::hip {

struct GgufTensorInfo {
    std::string name;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t byte_offset;
    uint64_t byte_size;
};

struct DenseModelConfig {
    std::string arch;
    uint32_t n_layers, n_ctx_train, hidden_size, intermediate_size;
    uint32_t n_heads, n_kv_heads, head_dim, rope_dims, vocab_size;
    float rope_freq_base, rms_eps;
    bool has_qk_norm, tied_embeddings;
};

class GgufQ8File {
public:
    static GgufQ8File open(const std::string& path) {
        GgufQ8File file(path);
        Input& in = *file.input_;
        std::array<char, 4> magic{};
        in.read(magic.data(), magic.size());
        if (magic != std::array<char, 4>{'G', 'G', 'U', 'F'}) {
            throw std::invalid_argument("invalid GGUF magic");
        }
        const uint32_t version = in.u32();
        if (version != 2 && version != 3) {
            throw std::invalid_argument("unsupported GGUF version");
        }
        const uint64_t tensor_count = in.u64();
        const uint64_t metadata_count = in.u64();
        // Each entry needs at least a key length, a type, and one value byte.
        if (metadata_count > in.remaining() / 13) {
            throw std::invalid_argument("truncated GGUF metadata table");
        }
        Metadata metadata;
        for (uint64_t i = 0; i < metadata_count; ++i) {
            read_metadata(in, metadata);
        }
        const uint64_t alignment = metadata_uint(metadata, "general.alignment", 32);
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
            throw std::invalid_argument("invalid GGUF alignment");
        }
        if (metadata_uint(metadata, "split.count", 1) > 1) {
            throw std::invalid_argument("split GGUF is unsupported");
        }

        // A tensor entry contains a name length, rank, one dimension, type and offset.
        if (tensor_count > in.remaining() / 32) {
            throw std::invalid_argument("truncated GGUF tensor table");
        }
        for (uint64_t i = 0; i < tensor_count; ++i) {
            GgufTensorInfo tensor = read_tensor_info(in, alignment);
            const std::string name = tensor.name;
            if (!file.tensors_.emplace(name, std::move(tensor)).second) {
                throw std::invalid_argument("duplicate GGUF tensor: " + name);
            }
        }
        in.skip((alignment - (in.position % alignment)) % alignment);
        file.data_offset_ = in.position;
        file.validate_ranges(in.remaining());
        file.load_config(metadata);
        file.validate_tensors();
        return file;
    }

    const DenseModelConfig& config() const { return config_; }

    const GgufTensorInfo* find_tensor(const std::string& name) const {
        const auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    const GgufTensorInfo& tensor(const std::string& name) const {
        const auto* found = find_tensor(name);
        if (!found) {
            throw std::invalid_argument("missing GGUF tensor: " + name);
        }
        return *found;
    }

    const GgufTensorInfo& output_weight() const {
        return tensor(config_.tied_embeddings ? "token_embd.weight" : "output.weight");
    }

    void read_tensor_bytes(const GgufTensorInfo& t, void* dst) const {
        validate_descriptor(t);
        if (!dst || t.byte_size > std::numeric_limits<std::size_t>::max()) {
            throw std::invalid_argument("invalid destination for GGUF tensor: " + t.name);
        }
        Input& in = *input_;
        const std::lock_guard<std::mutex> lock(in.mutex);
        in.seek(data_offset_ + t.byte_offset);
        in.read(dst, t.byte_size);
    }

    std::vector<float> read_tensor_f32(const GgufTensorInfo& t) const {
        validate_descriptor(t);
        if (!is_float(t.type)) {
            throw std::invalid_argument("expected floating-point GGUF tensor: " + t.name);
        }
        const std::size_t width = t.type == f32 ? 4 : 2;
        if (t.byte_size > std::vector<unsigned char>().max_size() ||
            t.byte_size / width > std::vector<float>().max_size()) {
            throw std::invalid_argument("GGUF tensor exceeds host vector limits: " + t.name);
        }
        std::vector<unsigned char> bytes(static_cast<std::size_t>(t.byte_size));
        read_tensor_bytes(t, bytes.data());
        std::vector<float> values(bytes.size() / width);
        for (std::size_t i = 0; i < values.size(); ++i) {
            const uint32_t bits = static_cast<uint32_t>(little_endian(bytes.data() + i * width, width));
            if (t.type == f16) {
                values[i] = be_f16_to_f32(static_cast<uint16_t>(bits));
            } else {
                values[i] = float_from_bits(t.type == bf16 ? bits << 16 : bits);
            }
        }
        return values;
    }

    void read_q8_0_as_soa(const GgufTensorInfo& t, std::vector<int8_t>& qs,
                          std::vector<uint16_t>& scales) const {
        validate_descriptor(t);
        if (t.type != q8_0) {
            throw std::invalid_argument("expected Q8_0 GGUF tensor: " + t.name);
        }
        const uint64_t blocks = t.byte_size / BE_Q8_0_BLOCK_BYTES;
        if (blocks > qs.max_size() / BE_Q8_0_BLOCK_ELEMS || blocks > scales.max_size()) {
            throw std::invalid_argument("GGUF tensor exceeds host vector limits: " + t.name);
        }
        qs.resize(static_cast<std::size_t>(blocks) * BE_Q8_0_BLOCK_ELEMS);
        scales.resize(static_cast<std::size_t>(blocks));

        Input& in = *input_;
        const std::lock_guard<std::mutex> lock(in.mutex);
        in.seek(data_offset_ + t.byte_offset);
        std::array<be_q8_0_block_t, 1024> packed;
        // The helper preserves linear block order, so a chunk may cross row boundaries.
        for (std::size_t first = 0; first < scales.size();) {
            const std::size_t count = std::min(packed.size(), scales.size() - first);
            in.read(packed.data(), count * BE_Q8_0_BLOCK_BYTES);
            for (std::size_t i = 0; i < count; ++i) {
                const auto* bytes = reinterpret_cast<const unsigned char*>(&packed[i]);
                packed[i].d_f16 = static_cast<uint16_t>(little_endian(bytes, 2));
            }
            be_q8_0_repack_to_soa(packed.data(), qs.data() + first * BE_Q8_0_BLOCK_ELEMS,
                                 scales.data() + first, 1, count);
            first += count;
        }
    }

private:
    static constexpr uint32_t f32 = 0, f16 = 1, q8_0 = 8, bf16 = 30;

    enum ValueType : uint32_t {
        uint8_value, int8_value, uint16_value, int16_value, uint32_value, int32_value,
        float32_value, bool_value, string_value, array_value, uint64_value, int64_value,
        float64_value
    };

    static uint64_t little_endian(const unsigned char* bytes, std::size_t width) {
        uint64_t value = 0;
        for (std::size_t i = 0; i < width; ++i) {
            value |= static_cast<uint64_t>(bytes[i]) << (8 * i);
        }
        return value;
    }

    static float float_from_bits(uint32_t bits) {
        static_assert(sizeof(float) == sizeof(bits) && std::numeric_limits<float>::is_iec559,
                      "GGUF requires IEEE-754 binary32 floats");
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    struct Input {
        explicit Input(const std::string& path) : stream(path, std::ios::binary | std::ios::ate) {
            const std::streamoff end = stream.tellg();
            if (end < 0) {
                throw std::invalid_argument("cannot open GGUF file: " + path);
            }
            size = static_cast<uint64_t>(end);
            seek(0);
        }

        uint64_t remaining() const { return size - position; }

        void seek(uint64_t offset) {
            if (offset > size || !stream.seekg(static_cast<std::streamoff>(offset))) {
                throw std::invalid_argument("invalid GGUF file offset");
            }
            position = offset;
        }

        void skip(uint64_t count) {
            if (count > remaining()) {
                throw std::invalid_argument("truncated GGUF value");
            }
            if (count != 0) {
                seek(position + count);
            }
        }

        void read(void* dst, uint64_t count) {
            if (count > remaining()) {
                throw std::invalid_argument("truncated GGUF file");
            }
            auto* bytes = static_cast<unsigned char*>(dst);
            while (count != 0) {
                const auto chunk = static_cast<std::streamsize>(
                    std::min<uint64_t>(count, std::numeric_limits<std::streamsize>::max()));
                if (!stream.read(reinterpret_cast<char*>(bytes), chunk)) {
                    throw std::invalid_argument("cannot read GGUF file");
                }
                bytes += chunk;
                position += static_cast<uint64_t>(chunk);
                count -= static_cast<uint64_t>(chunk);
            }
        }

        uint64_t number(std::size_t width) {
            unsigned char bytes[8];
            read(bytes, width);
            return little_endian(bytes, width);
        }

        uint32_t u32() { return static_cast<uint32_t>(number(4)); }
        uint64_t u64() { return number(8); }

        std::string string() {
            const uint64_t length = u64();
            if (length > remaining() || length > std::string().max_size()) {
                throw std::invalid_argument("invalid GGUF string length");
            }
            std::string value(static_cast<std::size_t>(length), '\0');
            read(value.data(), length);
            return value;
        }

        std::ifstream stream;
        std::mutex mutex;
        uint64_t size = 0;
        uint64_t position = 0;
    };

    struct MetadataValue {
        uint32_t type;
        uint64_t bits = 0;
        std::string text;
    };

    using Metadata = std::unordered_map<std::string, MetadataValue>;

    explicit GgufQ8File(const std::string& path) : input_(std::make_unique<Input>(path)) {}

    static std::size_t value_width(uint32_t type) {
        constexpr std::array<std::size_t, 13> widths{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (type >= widths.size()) {
            throw std::invalid_argument("unknown GGUF metadata value type");
        }
        return widths[type];
    }

    static bool is_unsigned_value(uint32_t type) {
        return type == uint8_value || type == uint16_value ||
               type == uint32_value || type == uint64_value;
    }

    static void skip_array(Input& in) {
        // Track enclosing arrays explicitly so nested metadata cannot exhaust the call stack.
        std::vector<uint64_t> enclosing;
        for (;;) {
            const uint32_t type = in.u32();
            const uint64_t count = in.u64();
            const std::size_t width = value_width(type);
            const std::size_t minimum = type == string_value ? 8 : type == array_value ? 12 : width;
            if (count > in.remaining() / minimum) {
                throw std::invalid_argument("truncated GGUF metadata array");
            }
            if (type == array_value && count != 0) {
                enclosing.push_back(count);
                continue;
            }
            if (type == string_value) {
                for (uint64_t i = 0; i < count; ++i) {
                    in.skip(in.u64());
                }
            } else {
                in.skip(count * width);
            }
            while (!enclosing.empty() && --enclosing.back() == 0) {
                enclosing.pop_back();
            }
            if (enclosing.empty()) {
                return;
            }
        }
    }

    static void read_metadata(Input& in, Metadata& metadata) {
        std::string key = in.string();
        MetadataValue value{in.u32(), 0, {}};
        if (value.type == array_value) {
            skip_array(in);
        } else if (value.type == string_value) {
            if (key == "general.architecture") {
                value.text = in.string();
            } else {
                in.skip(in.u64());
            }
        } else {
            value.bits = in.number(value_width(value.type));
        }
        if (!metadata.emplace(key, std::move(value)).second) {
            throw std::invalid_argument("duplicate GGUF metadata key: " + key);
        }
    }

    static uint32_t metadata_uint(const Metadata& metadata, const std::string& key,
                                  uint32_t fallback = 0) {
        const auto it = metadata.find(key);
        if (it == metadata.end()) {
            return fallback;
        }
        if (!is_unsigned_value(it->second.type) ||
            it->second.bits > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("invalid GGUF integer metadata: " + key);
        }
        return static_cast<uint32_t>(it->second.bits);
    }

    static float metadata_float(const Metadata& metadata, const std::string& key, float fallback) {
        const auto it = metadata.find(key);
        if (it == metadata.end()) {
            return fallback;
        }
        if (it->second.type != float32_value) {
            throw std::invalid_argument("invalid GGUF float metadata: " + key);
        }
        return float_from_bits(static_cast<uint32_t>(it->second.bits));
    }

    static bool is_float(uint32_t type) { return type == f32 || type == f16 || type == bf16; }

    static uint64_t checked_multiply(uint64_t a, uint64_t b) {
        if (b != 0 && a > std::numeric_limits<uint64_t>::max() / b) {
            throw std::invalid_argument("GGUF tensor size overflow");
        }
        return a * b;
    }

    static GgufTensorInfo read_tensor_info(Input& in, uint64_t alignment) {
        GgufTensorInfo t{};
        t.name = in.string();
        t.n_dims = in.u32();
        if (t.n_dims == 0 || t.n_dims > 4) {
            throw std::invalid_argument("invalid GGUF tensor rank: " + t.name);
        }
        for (uint32_t i = 0; i < t.n_dims; ++i) {
            t.dims[i] = in.u64();
            if (t.dims[i] == 0) {
                throw std::invalid_argument("zero GGUF tensor dimension: " + t.name);
            }
        }
        t.type = in.u32();
        t.byte_offset = in.u64();
        if (t.byte_offset % alignment != 0) {
            throw std::invalid_argument("misaligned GGUF tensor offset: " + t.name);
        }
        if (t.type == q8_0) {
            if (t.dims[0] % BE_Q8_0_BLOCK_ELEMS != 0) {
                throw std::invalid_argument("unaligned Q8_0 inner dimension: " + t.name);
            }
            t.byte_size = checked_multiply(t.dims[0] / BE_Q8_0_BLOCK_ELEMS, BE_Q8_0_BLOCK_BYTES);
        } else if (is_float(t.type)) {
            t.byte_size = checked_multiply(t.dims[0], t.type == f32 ? 4 : 2);
        } else {
            throw std::invalid_argument("unsupported GGUF tensor type: " + t.name);
        }
        for (uint32_t i = 1; i < t.n_dims; ++i) {
            t.byte_size = checked_multiply(t.byte_size, t.dims[i]);
        }
        return t;
    }

    void validate_ranges(uint64_t data_size) const {
        std::vector<const GgufTensorInfo*> sorted;
        sorted.reserve(tensors_.size());
        for (const auto& entry : tensors_) {
            const auto& t = entry.second;
            if (t.byte_offset > data_size || t.byte_size > data_size - t.byte_offset) {
                throw std::invalid_argument("GGUF tensor exceeds file bounds: " + t.name);
            }
            sorted.push_back(&t);
        }
        std::sort(sorted.begin(), sorted.end(), [](const auto* a, const auto* b) {
            return a->byte_offset < b->byte_offset;
        });
        uint64_t end = 0;
        for (const auto* t : sorted) {
            if (t->byte_offset < end) {
                throw std::invalid_argument("overlapping GGUF tensor: " + t->name);
            }
            end = t->byte_offset + t->byte_size;
        }
    }

    void load_config(const Metadata& metadata) {
        auto& c = config_;
        const auto arch = metadata.find("general.architecture");
        if (arch == metadata.end() || arch->second.type != string_value) {
            throw std::invalid_argument("missing or invalid GGUF architecture");
        }
        c.arch = arch->second.text;
        if (c.arch != "qwen3" && c.arch != "qwen2" && c.arch != "llama") {
            throw std::invalid_argument("unsupported GGUF architecture: " + c.arch);
        }
        const auto get_uint = [&](const char* suffix, uint32_t fallback = 0) {
            return metadata_uint(metadata, c.arch + suffix, fallback);
        };
        c.n_layers = get_uint(".block_count");
        c.n_ctx_train = get_uint(".context_length");
        c.hidden_size = get_uint(".embedding_length");
        c.intermediate_size = get_uint(".feed_forward_length");
        c.n_heads = get_uint(".attention.head_count");
        c.n_kv_heads = get_uint(".attention.head_count_kv", c.n_heads);
        const uint32_t inferred_head_dim =
            c.n_heads != 0 && c.hidden_size % c.n_heads == 0 ? c.hidden_size / c.n_heads : 0;
        c.head_dim = get_uint(".attention.key_length", inferred_head_dim);
        const uint32_t value_dim = get_uint(".attention.value_length", c.head_dim);
        c.rope_dims = get_uint(".rope.dimension_count", c.head_dim);
        c.rope_freq_base = metadata_float(metadata, c.arch + ".rope.freq_base", 10000.0f);
        c.rms_eps = metadata_float(metadata, c.arch + ".attention.layer_norm_rms_epsilon", 0.0f);
        const auto& emb = tensor("token_embd.weight");
        if (emb.n_dims != 2 || emb.dims[1] > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("invalid GGUF token embedding shape");
        }
        c.vocab_size = get_uint(".vocab_size", static_cast<uint32_t>(emb.dims[1]));
        c.has_qk_norm = find_tensor("blk.0.attn_q_norm.weight") != nullptr;
        c.tied_embeddings = find_tensor("output.weight") == nullptr;
        if (c.n_layers == 0 || c.n_layers > tensors_.size() / 9 || c.n_ctx_train == 0 ||
            c.hidden_size == 0 || c.intermediate_size == 0 || c.n_heads == 0 ||
            c.n_kv_heads == 0 || c.n_heads % c.n_kv_heads != 0 ||
            c.head_dim == 0 || value_dim != c.head_dim || c.rope_dims == 0 ||
            c.rope_dims > c.head_dim || c.rope_dims % 2 != 0 || c.vocab_size == 0 ||
            !std::isfinite(c.rope_freq_base) || c.rope_freq_base <= 0 ||
            !std::isfinite(c.rms_eps) || c.rms_eps <= 0 ||
            (c.arch == "qwen3" && !c.has_qk_norm)) {
            throw std::invalid_argument("invalid dense GGUF model configuration");
        }
    }

    void validate_tensors() const {
        std::size_t expected_count = 0;
        const auto expect = [&](const std::string& name, uint64_t inner, uint64_t outer = 0) {
            const auto& t = tensor(name);
            if (t.dims[0] != inner ||
                (outer == 0 ? t.n_dims != 1 || !is_float(t.type)
                            : t.n_dims != 2 || t.dims[1] != outer || t.type != q8_0)) {
                throw std::invalid_argument("invalid dense GGUF tensor shape or type: " + name);
            }
            ++expected_count;
        };
        const auto& c = config_;
        const uint64_t q_dim = static_cast<uint64_t>(c.n_heads) * c.head_dim;
        const uint64_t kv_dim = static_cast<uint64_t>(c.n_kv_heads) * c.head_dim;
        expect("token_embd.weight", c.hidden_size, c.vocab_size);
        expect("output_norm.weight", c.hidden_size);
        if (!c.tied_embeddings) {
            expect("output.weight", c.hidden_size, c.vocab_size);
        }
        for (uint32_t i = 0; i < c.n_layers; ++i) {
            const auto prefix = "blk." + std::to_string(i) + ".";
            expect(prefix + "attn_norm.weight", c.hidden_size);
            expect(prefix + "attn_q.weight", c.hidden_size, q_dim);
            expect(prefix + "attn_k.weight", c.hidden_size, kv_dim);
            expect(prefix + "attn_v.weight", c.hidden_size, kv_dim);
            expect(prefix + "attn_output.weight", q_dim, c.hidden_size);
            if (c.has_qk_norm) {
                expect(prefix + "attn_q_norm.weight", c.head_dim);
                expect(prefix + "attn_k_norm.weight", c.head_dim);
            }
            expect(prefix + "ffn_norm.weight", c.hidden_size);
            expect(prefix + "ffn_gate.weight", c.hidden_size, c.intermediate_size);
            expect(prefix + "ffn_up.weight", c.hidden_size, c.intermediate_size);
            expect(prefix + "ffn_down.weight", c.intermediate_size, c.hidden_size);
        }
        if (expected_count != tensors_.size()) {
            throw std::invalid_argument("unsupported extra tensor in dense GGUF model");
        }
    }

    void validate_descriptor(const GgufTensorInfo& t) const {
        const auto& stored = tensor(t.name);
        if (t.n_dims != stored.n_dims || t.type != stored.type ||
            t.byte_offset != stored.byte_offset || t.byte_size != stored.byte_size ||
            !std::equal(t.dims, t.dims + 4, stored.dims)) {
            throw std::invalid_argument("invalid GGUF tensor descriptor: " + t.name);
        }
    }

    std::unique_ptr<Input> input_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;
    DenseModelConfig config_{};
    uint64_t data_offset_ = 0;
};

}  // namespace bloodengine::hip

#endif  // BE_HIP_GGUF_Q8_READER_H

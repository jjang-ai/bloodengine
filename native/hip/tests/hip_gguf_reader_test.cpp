// BloodEngine HIP backend: CPU-only dense Q8_0 GGUF reader tests.
// Licensed under the MIT License.
#include "gguf_q8_reader.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <iterator>

namespace {

using bloodengine::hip::GgufQ8File;
using Bytes = std::vector<uint8_t>;

void check(bool good, const char* expression, int line) {
    if (!good) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

void put(Bytes& out, uint64_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i) {
        out.push_back(static_cast<uint8_t>(value >> (8 * i)));
    }
}

void put_text(Bytes& out, const std::string& value) {
    put(out, value.size(), 8);
    out.insert(out.end(), value.begin(), value.end());
}

uint32_t float_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

struct Kv {
    std::string name;
    uint32_t type;
    Bytes data;
};

Kv numeric(std::string name, uint32_t type, uint64_t bits, unsigned width) {
    Kv kv{std::move(name), type, {}};
    put(kv.data, bits, width);
    return kv;
}

Kv integer(std::string name, uint32_t value) {
    return numeric(std::move(name), 4, value, 4);
}

Kv real(std::string name, float value) {
    return numeric(std::move(name), 6, float_bits(value), 4);
}

Kv string(std::string name, const std::string& value) {
    Kv kv{std::move(name), 8, {}};
    put_text(kv.data, value);
    return kv;
}

void array_header(Bytes& out, uint32_t element_type, uint64_t count) {
    put(out, element_type, 4);
    put(out, count, 8);
}

struct Tensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
    Bytes data;
    uint64_t offset_override = UINT64_MAX;
};

uint16_t scale_bits(std::size_t block) {
    return static_cast<uint16_t>(0x8001u + 257u * block);
}

uint8_t weight_byte(std::size_t block, std::size_t lane, std::size_t seed) {
    return static_cast<uint8_t>(13u * block + 29u * lane + seed);
}

Tensor matrix(std::string name, uint64_t inner, uint64_t outer, std::size_t seed) {
    Tensor t{std::move(name), {inner, outer}, 8, {}};
    for (std::size_t block = 0; block < inner / 32 * outer; ++block) {
        put(t.data, scale_bits(block), 2);
        for (std::size_t lane = 0; lane < 32; ++lane) {
            t.data.push_back(weight_byte(block, lane, seed));
        }
    }
    return t;
}

constexpr uint32_t f32_bits[] = {0x3f800001, 0x80000000, 0x00000001, 0x7f800000,
                                 0xff800000, 0x7fc01234, 0xc0200000};
constexpr uint16_t f16_bits[] = {0x0001, 0x8000, 0x03ff, 0x7c00, 0xfc00, 0x7e35, 0xc100};
constexpr uint32_t f16_expected[] = {0x33800000, 0x80000000, 0x387fc000, 0x7f800000,
                                     0xff800000, 0x7fc6a000, 0xc0200000};
constexpr uint16_t bf16_bits[] = {0x3f81, 0x8000, 0x0001, 0x7f80, 0xff80, 0x7fc1, 0xc020};

Tensor norm(std::string name, uint64_t size, uint32_t type) {
    Tensor t{std::move(name), {size}, type, {}};
    for (std::size_t i = 0; i < size; ++i) {
        const auto j = i % std::size(f32_bits);
        if (type == 0) {
            put(t.data, f32_bits[j], 4);
        } else {
            put(t.data, type == 1 ? f16_bits[j] : bf16_bits[j], 2);
        }
    }
    return t;
}

struct Fixture {
    std::string magic = "GGUF";
    uint32_t version = 3;
    unsigned alignment = 32;
    std::vector<Kv> metadata;
    std::vector<Tensor> tensors;

    std::size_t aligned(std::size_t size) const {
        return ((size + alignment - 1) / alignment) * alignment;
    }

    Bytes encode() const {
        Bytes out(magic.begin(), magic.end());
        put(out, version, 4);
        put(out, tensors.size(), 8);
        put(out, metadata.size(), 8);
        for (const auto& kv : metadata) {
            put_text(out, kv.name);
            put(out, kv.type, 4);
            out.insert(out.end(), kv.data.begin(), kv.data.end());
        }
        Bytes payload;
        for (const auto& t : tensors) {
            payload.resize(aligned(payload.size()));
            put_text(out, t.name);
            put(out, t.dims.size(), 4);
            for (const auto dim : t.dims) {
                put(out, dim, 8);
            }
            put(out, t.type, 4);
            put(out, t.offset_override == UINT64_MAX ? payload.size() : t.offset_override, 8);
            payload.insert(payload.end(), t.data.begin(), t.data.end());
        }
        out.resize(aligned(out.size()));
        out.insert(out.end(), payload.begin(), payload.end());
        return out;
    }

    auto find_tensor(const std::string& name) {
        const auto it = std::find_if(tensors.begin(), tensors.end(),
                                     [&](const Tensor& t) { return t.name == name; });
        CHECK(it != tensors.end());
        return it;
    }

    Tensor& get_tensor(const std::string& name) { return *find_tensor(name); }
    void remove_tensor(const std::string& name) { tensors.erase(find_tensor(name)); }

    void set(Kv kv) {
        for (auto& entry : metadata) {
            if (entry.name == kv.name) {
                entry = std::move(kv);
                return;
            }
        }
        metadata.push_back(std::move(kv));
    }
};

void add_skipped_metadata(Fixture& model, uint32_t vocab) {
    Kv tokens{"tokenizer.ggml.tokens", 9, {}};
    array_header(tokens.data, 8, vocab);
    for (uint32_t i = 0; i < vocab; ++i) {
        put_text(tokens.data, i == 0 ? "" : "token" + std::to_string(i));
    }
    model.metadata.push_back(std::move(tokens));

    // Cover every scalar type both as a standalone value and as a nested array element.
    Kv nested{"test.nested", 9, {}};
    constexpr unsigned widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    array_header(nested.data, 9, 14);
    for (uint32_t type = 0; type < std::size(widths); ++type) {
        const auto width = widths[type];
        if (width != 0) {
            const uint64_t bits = type == 7 ? 1 : 0xdeadbeef;
            model.metadata.push_back(numeric("test.scalar." + std::to_string(type), type, bits, width));
            array_header(nested.data, type, 2);
            put(nested.data, bits, width);
            put(nested.data, 0, width);
        }
    }
    array_header(nested.data, 8, 2);
    put_text(nested.data, "a");
    put_text(nested.data, "bc");
    array_header(nested.data, 9, 2);
    array_header(nested.data, 4, 0);
    array_header(nested.data, 9, 0);
    array_header(nested.data, 9, 1);
    array_header(nested.data, 9, 1);
    array_header(nested.data, 8, 1);
    put_text(nested.data, "deep");
    model.metadata.push_back(std::move(nested));
    model.metadata.push_back(numeric("split.count", 2, 1, 2));
}

Fixture make_fixture(const std::string& arch, uint32_t version, bool tied, bool qk_norm,
                     bool explicit_attention) {
    const uint32_t vocab = tied ? 317 : 1025;
    const uint32_t heads = explicit_attention ? 4 : 3;
    const uint32_t kv_heads = explicit_attention ? 2 : 3;
    Fixture model;
    model.version = version;
    model.metadata = {
        string("general.architecture", arch),
        string("general.description", std::string("test\0fixture", 12)),
        integer(arch + ".block_count", 2),
        integer(arch + ".context_length", 4097),
        integer(arch + ".embedding_length", 96),
        integer(arch + ".feed_forward_length", 160),
        integer(arch + ".attention.head_count", heads),
        real(arch + ".attention.layer_norm_rms_epsilon", 0.00001f)
    };
    if (explicit_attention) {
        model.alignment = 64;
        model.metadata.push_back(integer("general.alignment", model.alignment));
        model.metadata.push_back(integer(arch + ".vocab_size", vocab));
        model.metadata.push_back(integer(arch + ".attention.head_count_kv", kv_heads));
        model.metadata.push_back(integer(arch + ".attention.key_length", 32));
        model.metadata.push_back(integer(arch + ".attention.value_length", 32));
        model.metadata.push_back(integer(arch + ".rope.dimension_count", 24));
        model.metadata.push_back(real(arch + ".rope.freq_base", 1000000.0f));
    }
    add_skipped_metadata(model, vocab);

    const auto add_matrix = [&](std::string name, uint64_t inner, uint64_t outer) {
        model.tensors.push_back(matrix(std::move(name), inner, outer, model.tensors.size()));
    };
    add_matrix("token_embd.weight", 96, vocab);
    model.tensors.push_back(norm("output_norm.weight", 96, 0));
    if (!tied) {
        add_matrix("output.weight", 96, vocab);
    }
    for (unsigned i = 0; i < 2; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        model.tensors.push_back(norm(prefix + "attn_norm.weight", 96, 1));
        add_matrix(prefix + "attn_q.weight", 96, heads * 32);
        add_matrix(prefix + "attn_k.weight", 96, kv_heads * 32);
        add_matrix(prefix + "attn_v.weight", 96, kv_heads * 32);
        add_matrix(prefix + "attn_output.weight", heads * 32, 96);
        if (qk_norm) {
            model.tensors.push_back(norm(prefix + "attn_q_norm.weight", 32, 30));
            model.tensors.push_back(norm(prefix + "attn_k_norm.weight", 32, 1));
        }
        model.tensors.push_back(norm(prefix + "ffn_norm.weight", 96, 30));
        add_matrix(prefix + "ffn_gate.weight", 96, 160);
        add_matrix(prefix + "ffn_up.weight", 96, 160);
        add_matrix(prefix + "ffn_down.weight", 160, 96);
    }
    return model;
}

struct TempDirectory {
    TempDirectory() {
        auto pattern = (std::filesystem::temp_directory_path() / "bloodengine-gguf-XXXXXX").string();
        if (!::mkdtemp(pattern.data())) {
            throw std::runtime_error("cannot create temporary test directory");
        }
        path = std::move(pattern);
    }

    ~TempDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }

    std::filesystem::path path;
};

void write_file(const std::filesystem::path& path, const Bytes& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();
    CHECK(out.good());
}

template <class Function>
void rejects(const char* label, Function fn, const char* diagnostic = "") {
    try {
        fn();
    } catch (const std::invalid_argument& error) {
        if (std::string(error.what()).find(diagnostic) != std::string::npos) {
            return;
        }
        throw std::runtime_error(std::string(label) + " rejected for the wrong reason: " + error.what());
    }
    throw std::runtime_error(std::string("accepted ") + label);
}

void verify_values(const GgufQ8File& file, const Tensor& wanted, std::size_t seed) {
    const auto& t = file.tensor(wanted.name);
    Bytes actual(wanted.data.size());
    file.read_tensor_bytes(t, actual.data());
    CHECK(actual == wanted.data);
    if (t.type == 8) {
        std::vector<int8_t> qs;
        std::vector<uint16_t> scales;
        file.read_q8_0_as_soa(t, qs, scales);
        CHECK(scales.size() == wanted.dims[0] / 32 * wanted.dims[1]);
        CHECK(qs.size() == wanted.dims[0] * wanted.dims[1]);
        for (std::size_t block = 0; block < scales.size(); ++block) {
            CHECK(scales[block] == scale_bits(block));
            for (std::size_t lane = 0; lane < 32; ++lane) {
                const auto byte = weight_byte(block, lane, seed);
                const int expected = byte < 128 ? byte : static_cast<int>(byte) - 256;
                CHECK(qs[block * 32 + lane] == expected);
            }
        }
        return;
    }
    const auto values = file.read_tensor_f32(t);
    CHECK(values.size() == wanted.dims[0]);
    for (std::size_t j = 0; j < values.size(); ++j) {
        const auto k = j % std::size(f32_bits);
        const uint32_t expected = t.type == 0 ? f32_bits[k] : t.type == 1 ? f16_expected[k]
                                     : static_cast<uint32_t>(bf16_bits[k]) << 16;
        CHECK(float_bits(values[j]) == expected);
    }
}

void verify_valid(const std::filesystem::path& path, const std::string& arch, uint32_t version,
                  bool tied, bool qk_norm, bool explicit_attention) {
    const Fixture fixture = make_fixture(arch, version, tied, qk_norm, explicit_attention);
    write_file(path, fixture.encode());
    const auto file = GgufQ8File::open(path.string());
    const auto& c = file.config();
    CHECK(c.arch == arch);
    CHECK(c.n_layers == 2 && c.n_ctx_train == 4097);
    CHECK(c.hidden_size == 96 && c.intermediate_size == 160);
    CHECK(c.n_heads == (explicit_attention ? 4u : 3u));
    CHECK(c.n_kv_heads == (explicit_attention ? 2u : 3u));
    CHECK(c.head_dim == 32 && c.rope_dims == (explicit_attention ? 24u : 32u));
    CHECK(c.vocab_size == (tied ? 317u : 1025u));
    CHECK(c.rope_freq_base == (explicit_attention ? 1000000.0f : 10000.0f));
    CHECK(c.rms_eps == 0.00001f);
    CHECK(c.has_qk_norm == qk_norm && c.tied_embeddings == tied);
    CHECK((file.find_tensor("output.weight") == nullptr) == tied);
    CHECK(&file.output_weight() == &file.tensor(tied ? "token_embd.weight" : "output.weight"));
    CHECK(file.find_tensor("absent") == nullptr);
    rejects("absent tensor lookup", [&] { file.tensor("absent"); });

    std::size_t offset = 0;
    for (std::size_t i = 0; i < fixture.tensors.size(); ++i) {
        const auto& wanted = fixture.tensors[i];
        const auto& t = file.tensor(wanted.name);
        offset = fixture.aligned(offset);
        CHECK(t.name == wanted.name && t.n_dims == wanted.dims.size() && t.type == wanted.type);
        CHECK(t.byte_offset == offset && t.byte_size == wanted.data.size());
        for (std::size_t d = 0; d < 4; ++d) {
            CHECK(t.dims[d] == (d < wanted.dims.size() ? wanted.dims[d] : 0));
        }
        verify_values(file, wanted, i);
        offset += wanted.data.size();
    }

    const auto& q8 = file.output_weight();
    const auto& f32 = file.tensor("output_norm.weight");
    std::vector<int8_t> qs;
    std::vector<uint16_t> scales;
    rejects("floating-point SoA", [&] { file.read_q8_0_as_soa(f32, qs, scales); });
    rejects("Q8_0 float conversion", [&] { file.read_tensor_f32(q8); });
    rejects("null tensor destination", [&] { file.read_tensor_bytes(q8, nullptr); });
    auto forged = f32;
    ++forged.byte_offset;
    rejects("altered tensor descriptor", [&] { file.read_tensor_f32(forged); });
    CHECK(file.read_tensor_f32(f32).size() == c.hidden_size);
}

void verify_invalid(const std::filesystem::path& path) {
    const auto baseline = make_fixture("qwen3", 3, true, true, true);
    const auto reject_bytes = [&](const char* label, const Bytes& bytes, const char* diagnostic = "") {
        write_file(path, bytes);
        rejects(label, [&] { GgufQ8File::open(path.string()); }, diagnostic);
    };
    const auto mutate = [&](const char* label, const char* diagnostic, auto edit) {
        auto changed = baseline;
        edit(changed);
        reject_bytes(label, changed.encode(), diagnostic);
    };

    rejects("missing file", [&] { GgufQ8File::open(path.string()); }, "cannot open");
    mutate("bad magic", "magic", [](Fixture& f) { f.magic = "FUGG"; });
    mutate("bad version", "version", [](Fixture& f) { f.version = 4; });
    const Bytes valid = baseline.encode();
    for (const std::size_t length : {0u, 3u, 4u, 8u, 23u, 24u, 120u}) {
        reject_bytes("truncated header or metadata", Bytes(valid.begin(), valid.begin() + length));
    }
    reject_bytes("last tensor truncated", Bytes(valid.begin(), valid.end() - 1), "file bounds");

    mutate("split GGUF", "split", [](Fixture& f) { f.set(numeric("split.count", 2, 2, 2)); });
    mutate("zero alignment", "alignment", [](Fixture& f) { f.set(integer("general.alignment", 0)); });
    mutate("non-power-of-two alignment", "alignment",
           [](Fixture& f) { f.set(integer("general.alignment", 48)); });
    mutate("wrong alignment metadata type", "integer metadata",
           [](Fixture& f) { f.set(string("general.alignment", "64")); });
    mutate("metadata integer overflow", "integer metadata",
           [](Fixture& f) { f.set(numeric("general.alignment", 10, UINT64_MAX, 8)); });
    mutate("unknown architecture", "architecture",
           [](Fixture& f) { f.set(string("general.architecture", "qwen3moe")); });
    mutate("duplicate metadata", "duplicate GGUF metadata",
           [](Fixture& f) { f.metadata.push_back(f.metadata.front()); });
    mutate("unknown metadata type", "metadata value type",
           [](Fixture& f) { f.set(Kv{"test.invalid", 13, {}}); });
    mutate("unknown array type", "metadata value type", [](Fixture& f) {
        Kv kv{"test.invalid", 9, {}};
        array_header(kv.data, 13, 0);
        f.set(std::move(kv));
    });
    mutate("overflowing array count", "truncated GGUF metadata array", [](Fixture& f) {
        Kv kv{"test.invalid", 9, {}};
        array_header(kv.data, 12, UINT64_MAX);
        f.set(std::move(kv));
    });
    mutate("overflowing skipped string", "truncated GGUF value",
           [](Fixture& f) { f.set(numeric("test.invalid", 8, UINT64_MAX, 8)); });

    mutate("unsupported quant type", "unsupported GGUF tensor type",
           [](Fixture& f) { f.get_tensor("token_embd.weight").type = 2; });
    mutate("extra unsupported tensor", "unsupported extra tensor",
           [](Fixture& f) { f.tensors.push_back(norm("blk.0.attn_q.bias", 128, 0)); });
    mutate("duplicate tensor", "duplicate GGUF tensor",
           [](Fixture& f) { f.tensors.push_back(f.tensors.front()); });
    mutate("missing required tensor", "missing GGUF tensor",
           [](Fixture& f) { f.remove_tensor("blk.1.ffn_up.weight"); });
    mutate("missing Qwen3 QK norms", "model configuration",
           [](Fixture& f) { f.remove_tensor("blk.0.attn_q_norm.weight"); });
    mutate("missing second layer K norm", "missing GGUF tensor",
           [](Fixture& f) { f.remove_tensor("blk.1.attn_k_norm.weight"); });
    mutate("shape mismatch", "shape or type",
           [](Fixture& f) { --f.get_tensor("blk.0.attn_q.weight").dims[1]; });
    mutate("transposed attention output", "shape or type", [](Fixture& f) {
        auto& dims = f.get_tensor("blk.0.attn_output.weight").dims;
        std::swap(dims[0], dims[1]);
    });
    mutate("floating-point embedding", "shape or type", [](Fixture& f) {
        auto& t = f.get_tensor("token_embd.weight");
        t.type = 1;
        t.data.resize(static_cast<std::size_t>(t.dims[0] * t.dims[1] * 2));
    });
    mutate("wrong norm type and rank", "shape or type", [](Fixture& f) {
        f.get_tensor("output_norm.weight") = matrix("output_norm.weight", 96, 1, 0);
    });
    mutate("non-block-aligned Q8 inner dimension", "inner dimension",
           [](Fixture& f) { --f.get_tensor("token_embd.weight").dims[0]; });
    mutate("zero dimension", "zero GGUF tensor dimension",
           [](Fixture& f) { f.get_tensor("token_embd.weight").dims[1] = 0; });
    mutate("zero rank", "rank", [](Fixture& f) { f.get_tensor("token_embd.weight").dims.clear(); });
    mutate("excessive rank", "rank",
           [](Fixture& f) { f.get_tensor("token_embd.weight").dims = {32, 1, 1, 1, 1}; });
    mutate("Q8 byte size overflow", "size overflow",
           [](Fixture& f) { f.get_tensor("token_embd.weight").dims[0] = UINT64_MAX - 31; });
    mutate("outer dimension product overflow", "size overflow",
           [](Fixture& f) { f.get_tensor("token_embd.weight").dims[1] = UINT64_MAX; });
    mutate("float byte size overflow", "size overflow",
           [](Fixture& f) { f.get_tensor("output_norm.weight").dims[0] = UINT64_MAX; });
    mutate("out-of-range offset", "file bounds",
           [](Fixture& f) { f.get_tensor("output_norm.weight").offset_override = UINT64_MAX - 63; });
    mutate("misaligned offset", "misaligned",
           [](Fixture& f) { f.get_tensor("output_norm.weight").offset_override = 1; });
    mutate("overlap", "overlapping",
           [](Fixture& f) { f.get_tensor("output_norm.weight").offset_override = 64; });

    mutate("invalid layer count", "model configuration",
           [](Fixture& f) { f.set(integer("qwen3.block_count", UINT32_MAX)); });
    mutate("zero context", "model configuration",
           [](Fixture& f) { f.set(integer("qwen3.context_length", 0)); });
    mutate("invalid KV grouping", "model configuration",
           [](Fixture& f) { f.set(integer("qwen3.attention.head_count_kv", 3)); });
    mutate("distinct value dimensions", "model configuration",
           [](Fixture& f) { f.set(integer("qwen3.attention.value_length", 16)); });
    mutate("odd rope dimensions", "model configuration",
           [](Fixture& f) { f.set(integer("qwen3.rope.dimension_count", 23)); });
    mutate("infinite rope base", "model configuration", [](Fixture& f) {
        f.set(real("qwen3.rope.freq_base", std::numeric_limits<float>::infinity()));
    });
    mutate("negative RMS epsilon", "model configuration",
           [](Fixture& f) { f.set(real("qwen3.attention.layer_norm_rms_epsilon", -1.0f)); });
    mutate("vocabulary metadata mismatch", "shape or type",
           [](Fixture& f) { f.set(integer("qwen3.vocab_size", 316)); });
}

}  // namespace

int main() {
    try {
        const TempDirectory temp;
        verify_invalid(temp.path / "invalid.gguf");
        verify_valid(temp.path / "qwen3-untied.gguf", "qwen3", 3, false, true, true);
        verify_valid(temp.path / "qwen3-tied.gguf", "qwen3", 3, true, true, true);
        verify_valid(temp.path / "qwen2.gguf", "qwen2", 2, true, false, false);
        verify_valid(temp.path / "llama.gguf", "llama", 2, false, false, false);
        verify_valid(temp.path / "llama-qk-norm.gguf", "llama", 3, true, true, true);
        std::cout << "CPU GGUF reader tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CPU GGUF reader test failed: " << error.what() << '\n';
        return 1;
    }
}

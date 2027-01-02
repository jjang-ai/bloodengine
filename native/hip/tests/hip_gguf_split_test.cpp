// BloodEngine HIP backend: CPU-only sharded GGUF tests.
// Licensed under the MIT License.
#include "../gguf_split_reader.h"

#include <cstdlib>
#include <iostream>

namespace {
namespace fs = std::filesystem;
using bloodengine::hip::GgufSplitFile;
using bloodengine::hip::Qwen4ModelConfig;

void check(bool condition, const char* expression, int line) {
    if (!condition) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
    }
}
#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__, __LINE__)

template<typename Action>
void rejects(Action action, const std::string& diagnostic) {
    try {
        action();
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find(diagnostic) != std::string::npos) {
            return;
        }
        throw std::runtime_error("expected '" + diagnostic + "', got '" + error.what() + "'");
    }
    throw std::runtime_error("expected rejection: " + diagnostic);
}

struct TempDir {
    TempDir() {
        auto pattern = (fs::temp_directory_path() / "be-gguf-split-XXXXXX").string();
        if (!::mkdtemp(pattern.data())) {
            throw std::runtime_error("cannot create temporary fixture directory");
        }
        path = pattern;
    }
    ~TempDir() {
        std::error_code error;
        fs::remove_all(path, error);
    }
    fs::path path;
};

struct Bytes {
    explicit Bytes(bool big = false) : big(big) {}

    void word(uint64_t value, unsigned width) {
        for (unsigned i = 0; i < width; ++i) {
            const unsigned shift = 8 * (big ? width - 1 - i : i);
            data.push_back(static_cast<unsigned char>(value >> shift));
        }
    }

    void string(const std::string& value) {
        word(value.size(), 8);
        data.insert(data.end(), value.begin(), value.end());
    }

    void append(const Bytes& other) { data.insert(data.end(), other.data.begin(), other.data.end()); }

    void write(std::ostream& out) const {
        if (!data.empty()) {
            out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        }
    }

    bool big;
    std::vector<unsigned char> data;
};

struct Metadata {
    explicit Metadata(bool big = false) : bytes(big) {}

    void key(const std::string& name, uint32_t type) {
        ++count;
        bytes.string(name);
        bytes.word(type, 4);
    }

    void number(const std::string& name, uint64_t value, unsigned type = 4, unsigned width = 4) {
        key(name, type);
        bytes.word(value, width);
    }

    void text(const std::string& name, const std::string& value) {
        key(name, 8);
        bytes.string(value);
    }

    void array(const std::string& name, unsigned type, unsigned width,
               std::initializer_list<uint64_t> values) {
        key(name, 9);
        bytes.word(type, 4);
        bytes.word(values.size(), 8);
        for (auto v : values) {
            bytes.word(v, width);
        }
    }

    void split(unsigned shard, unsigned count_shards, unsigned tensors) {
        number("split.no", shard, 2, 2);
        number("split.count", count_shards, 2, 2);
        number("split.tensors.count", tensors, 5);
    }

    uint64_t count{};
    Bytes bytes;
};

struct Tensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
    Bytes payload;
};

uint64_t align(uint64_t offset, uint64_t alignment) {
    return (offset + alignment - 1) / alignment * alignment;
}

uint64_t write_shard(const fs::path& path, const Metadata& meta, const std::vector<Tensor>& tensors,
                     uint32_t version = 3, uint32_t alignment = 32,
                     const std::vector<uint64_t>& offsets = {}) {
    Bytes header(meta.bytes.big);
    header.data = {'G', 'G', 'U', 'F'};
    header.word(version, 4);
    header.word(tensors.size(), 8);
    header.word(meta.count, 8);
    header.append(meta.bytes);
    uint64_t next = 0;
    std::vector<uint64_t> locations;
    for (const auto& t : tensors) {
        const auto offset = offsets.empty() ? next : offsets.at(locations.size());
        locations.push_back(offset);
        header.string(t.name);
        header.word(t.dims.size(), 4);
        for (uint64_t dim : t.dims) {
            header.word(dim, 8);
        }
        header.word(t.type, 4);
        header.word(offset, 8);
        next = align(offset + t.payload.data.size(), alignment);
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    header.write(out);
    const auto base = align(header.data.size(), alignment);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        out.seekp(static_cast<std::streamoff>(base + locations[i]));
        tensors[i].payload.write(out);
    }
    out.close();
    CHECK(out.good());
    return base;
}

Tensor words(std::string name, std::vector<uint64_t> dims, uint32_t type,
             std::initializer_list<uint64_t> values, bool big = false) {
    Tensor t{std::move(name), std::move(dims), type, Bytes(big)};
    for (const auto v : values) {
        t.payload.word(v, type == 0 ? 4 : 2);
    }
    return t;
}

int8_t q8_value(uint64_t block, unsigned item) {
    return static_cast<int8_t>(static_cast<int>((block * 13 + item * 7) % 256) - 128);
}

uint16_t q8_scale(uint64_t block) {
    return static_cast<uint16_t>(0x3000 + (block * 17) % 4096);
}

Tensor q8(std::string name, std::vector<uint64_t> dims, bool big) {
    uint64_t blocks = dims[0] / 32;
    for (std::size_t i = 1; i < dims.size(); ++i) {
        blocks *= dims[i];
    }
    Tensor t{std::move(name), std::move(dims), 8, Bytes(big)};
    for (uint64_t b = 0; b < blocks; ++b) {
        t.payload.word(q8_scale(b), 2);
        for (unsigned i = 0; i < 32; ++i) {
            t.payload.word(static_cast<uint8_t>(q8_value(b, i)), 1);
        }
    }
    return t;
}

uint16_t iq4_scale(uint64_t block) {
    constexpr uint16_t half[] = {0x3e00, 0xb800, 0x0001, 0x8000};
    return half[block % 4];
}

Tensor iq4(uint64_t width, uint64_t rows, bool big, uint64_t first_row = 0) {
    Tensor t{"per_layer_token_embd.weight", {width, rows}, 20, Bytes(big)};
    for (uint64_t b = first_row * (width / 32); b < (first_row + rows) * (width / 32); ++b) {
        t.payload.word(iq4_scale(b), 2);
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned lo = (3 * b + i) % 16;
            const unsigned hi = (5 * b + 15 - i) % 16;
            t.payload.word(lo | (hi << 4), 1);
        }
    }
    return t;
}

void check_iq4(const float* row, uint64_t width, uint64_t row_idx) {
    constexpr int levels[] = {-127, -104, -83, -65, -49, -35, -22, -10,
                               1, 13, 25, 38, 53, 69, 89, 113};
    const double scale[] = {1.5, -0.5, std::ldexp(1.0, -24), -0.0};
    for (uint64_t i = 0; i < width; ++i) {
        const uint64_t block = row_idx * (width / 32) + i / 32;
        const unsigned j = i % 32;
        const auto code = (j < 16 ? 3 * block + j : 5 * block + 31 - j) % 16;
        const double expected = scale[block % 4] * levels[code];
        CHECK(row[i] == expected);
        CHECK(std::signbit(row[i]) == std::signbit(expected));
    }
}

Metadata qwen_metadata(bool big) {
    Metadata m(big);
    m.text("general.architecture", "qwen4exp");
    m.number("general.quantization_version", 2);
    m.key("tokenizer.ggml.tokens", 9);
    m.bytes.word(8, 4);
    m.bytes.word(10001, 8);
    for (unsigned i = 0; i < 10000; ++i) {
        m.bytes.string(i % 2 ? "fixture" : "");
    }
    m.bytes.string(std::string(8192, 'x'));
    m.key("tokenizer.ggml.scores", 9);
    m.bytes.word(6, 4);
    m.bytes.word(70001, 8);
    m.bytes.data.resize(m.bytes.data.size() + 70001 * 4);
    m.key("test.nested", 9);
    m.bytes.word(9, 4);
    m.bytes.word(1, 8);
    m.bytes.word(8, 4);
    m.bytes.word(1, 8);
    m.bytes.string("skipped nested string");
    m.array("test.floats", 6, 4, {0x3f800000, 0xbf800000});
    m.number("tokenizer.ggml.eos_token_id", 9);

    const auto u = [&](const char* key, uint32_t value) { m.number(std::string("qwen4exp.") + key, value); };
    u("block_count", 2);
    u("context_length", 4097);
    u("embedding_length", 64);
    u("attention.head_count", 4);
    u("attention.head_count_kv", 2);
    u("attention.key_length", 16);
    m.array("qwen4exp.rope.dimension_sections", 5, 4, {3, 2, 1, 0});
    m.number("qwen4exp.rope.freq_base", 0x41200000, 6);
    m.number("qwen4exp.attention.layer_norm_rms_epsilon", 0x3f50000000000000ULL, 12, 8);
    u("expert_count", 3);
    u("expert_used_count", 2);
    u("expert_feed_forward_length", 137);
    u("expert_shared_feed_forward_length", 65);
    u("ssm.conv_kernel", 4);
    u("ssm.state_size", 16);
    u("ssm.group_count", 2);
    u("ssm.time_step_rank", 8);
    u("ssm.inner_size", 128);
    m.array("qwen4exp.attention.recurrent_layers", 7, 1, {1, 0});
    u("hyper_connection.count", 4);
    u("hyper_connection.low_rank", 16);
    u("attention.indexer.head_count", 2);
    u("attention.indexer.key_length", 16);
    u("attention.indexer.top_k", 97);
    m.array("qwen4exp.ple.layers", 2, 2, {1});
    u("ple.ngram_size", 3);
    u("ple.heads_per_ngram", 1);
    u("ple.conv_kernel", 5);
    u("embedding_length_per_layer_input", 128);
    u("ple.eos_token_id", 7);
    m.array("qwen4exp.ple.layer_multipliers", 10, 8, {0xf000000001ULL, 0x8000000000000001ULL, 17});
    m.array("qwen4exp.ple.head_offsets", 11, 8, {0, 157});
    m.array("qwen4exp.ple.head_vocab_sizes", 4, 4, {157, 160});
    return m;
}

std::vector<Tensor> core_tensors(bool big) {
    std::vector<Tensor> tensors;
    const auto add = [&](const std::string& prefix, std::initializer_list<const char*> names) {
        for (const auto name : names) {
            tensors.push_back(words(prefix + name, {1}, 0, {0x3f800000}, big));
        }
    };
    add("", {"output_hc_norm.weight", "output_hc_up.weight", "output_hc_down.weight"});
    for (unsigned i = 0; i < 2; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        add(prefix, {"ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight",
                     "ffn_up_shexp.weight", "ffn_down_shexp.weight", "hc_attn_norm.weight",
                     "hc_attn_up.weight", "hc_attn_down_inject.weight", "hc_ffn_norm.weight",
                     "hc_ffn_up.weight", "hc_ffn_down_inject.weight"});
    }
    add("blk.0.", {"attn_qkv_gate.weight", "ssm_a", "ssm_beta_alpha.weight", "ssm_conv1d.weight",
                   "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight"});
    add("blk.1.", {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight",
                   "attn_k_norm.weight", "attn_output.weight", "indexer.q_proj.weight",
                   "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight",
                   "ple_key.weight", "ple_value.weight", "ple_conv1d.weight", "ple_norm_conv.weight",
                   "ple_norm_key.weight", "ple_norm_query.weight"});
    tensors.push_back(q8("token_embd.weight", {64, 137}, big));
    tensors.push_back(q8("output.weight", {64, 137}, big));
    tensors.push_back(words("bf16", {7}, 30, {0x3f81, 0xc020, 0x8000, 1, 0x7f80, 0xff80, 0x7fc1}, big));
    tensors.push_back(words("f32", {3, 1, 1}, 0, {0x3f800001, 0x80000000, 0xc0200000}, big));
    tensors.push_back(words("f16", {2, 2}, 1, {0x3c00, 0xc100, 1, 0x7e00}, big));
    return tensors;
}

struct Fixture {
    explicit Fixture(const fs::path& dir, bool big = false)
        : first(dir / "model-00001-of-00003.gguf"), second(dir / "model-00002-of-00003.gguf"),
          third(dir / "model-00003-of-00003.gguf"), big(big), meta(qwen_metadata(big)), core(core_tensors(big)) {
        experts.push_back(iq4(128, 317, big));
        for (unsigned i = 0; i < 2; ++i) {
            const auto prefix = "blk." + std::to_string(i) + ".ffn_";
            experts.push_back(q8(prefix + "gate_exps.weight", {64, 137, 3}, big));
            experts.push_back(q8(prefix + "up_exps.weight", {64, 137, 3}, big));
            experts.push_back(q8(prefix + "down_exps.weight", {160, 64, 3}, big));
        }
        total = static_cast<unsigned>(core.size() + experts.size());
        meta.split(0, 3, total);
        write_shard(first, meta, {});
        write_second(1, 3, total);
        write_third(core, total);
    }

    void write_second(unsigned index, unsigned count, unsigned split_total) const {
        Metadata m(big);
        m.split(index, count, split_total);
        m.number("general.alignment", 24);
        m.text("general.architecture", "ignored-sibling-architecture");
        write_shard(second, m, experts, 3, 24);
    }

    void write_third(const std::vector<Tensor>& tensors, unsigned split_total) const {
        Metadata m(big);
        m.split(2, 3, split_total);
        write_shard(third, m, tensors);
    }

    fs::path first, second, third;
    bool big;
    Metadata meta;
    std::vector<Tensor> experts, core;
    unsigned total{};
};

void check_config(const GgufSplitFile& file) {
    Qwen4ModelConfig c;
    CHECK(file.parse_qwen4_config(c));
    CHECK(c.arch == "qwen4exp");
    CHECK(c.n_layers == 2 && c.n_ctx_train == 4097 && c.hidden_size == 64 && c.vocab_size == 137);
    CHECK(c.n_heads == 4 && c.n_kv_heads == 2 && c.head_dim == 16 && c.rope_dims == 12);
    CHECK(c.rope_freq_base == 10 && c.rms_eps == std::ldexp(1.0, -10));
    CHECK(c.expert_count == 3 && c.expert_used_count == 2 && c.expert_ffn_length == 137);
    CHECK(c.shared_expert_ffn_length == 65);
    CHECK(c.ssm_conv_kernel == 4 && c.ssm_state_size == 16 && c.ssm_group_count == 2);
    CHECK(c.ssm_time_step_rank == 8 && c.ssm_inner_size == 128);
    CHECK(c.recurrent_layers == std::vector<uint8_t>{1, 0});
    CHECK(c.hc_count == 4 && c.hc_low_rank == 16);
    CHECK(c.indexer_head_count == 2 && c.indexer_key_length == 16 && c.indexer_top_k == 97);
    CHECK(c.ple_layers == std::vector<uint32_t>{1} && c.ple_ngram_size == 3 && c.ple_heads_per_ngram == 1);
    CHECK(c.ple_conv_kernel == 5 && c.ple_embd_dim == 128 && c.ple_eos_token_id == 7);
    CHECK(c.ple_multipliers == std::vector<uint64_t>{0xf000000001ULL, 0x8000000000000001ULL, 17});
    CHECK(c.ple_head_offsets == std::vector<uint64_t>{0, 157});
    CHECK(c.ple_head_vocab_sizes == std::vector<uint64_t>{157, 160});
}

void check_q8(const std::vector<int8_t>& qs, const std::vector<uint16_t>& scales,
              uint64_t first, uint64_t blocks) {
    CHECK(qs.size() == blocks * 32 && scales.size() == blocks);
    for (uint64_t b = 0; b < blocks; ++b) {
        CHECK(scales[b] == q8_scale(first + b));
        for (unsigned i = 0; i < 32; ++i) {
            CHECK(qs[b * 32 + i] == q8_value(first + b, i));
        }
    }
}

void test_model(bool big) {
    TempDir dir;
    Fixture fixture(dir.path, big);
    for (const auto& path : {dir.path, fixture.first, fixture.second, fixture.third}) {
        const auto file = GgufSplitFile::open(path.string());
        CHECK(file.shard_count() == 3 && file.tensor_count() == fixture.total);
        check_config(file);
    }
    const auto file = GgufSplitFile::open(dir.path.string());
    CHECK(file.find_tensor("nonexistent") == nullptr);
    rejects([&] { file.tensor("nonexistent"); }, "missing GGUF tensor");
    const auto& experts = file.tensor("blk.0.ffn_gate_exps.weight");
    CHECK(experts.shard_idx == 1 && experts.n_dims == 3 && experts.type == 8);
    CHECK(experts.dims[0] == 64 && experts.dims[1] == 137 && experts.dims[2] == 3);
    CHECK(experts.file_offset % 24 == 0 && experts.byte_size == 2 * 137 * 3 * 34);
    const auto& matrix = file.tensor("output.weight");
    CHECK(matrix.shard_idx == 2 && matrix.n_dims == 2 && matrix.byte_size == 2 * 137 * 34);
    std::vector<int8_t> qs;
    std::vector<uint16_t> scales;
    file.read_q8_0_as_soa(matrix, qs, scales);
    check_q8(qs, scales, 0, 274);
    file.read_q8_0_as_soa(experts, qs, scales);
    check_q8(qs, scales, 0, 822);
    for (uint32_t index : {2, 0, 1}) {
        file.read_q8_0_expert_as_soa(experts, index, qs, scales);
        check_q8(qs, scales, index * 274, 274);
    }
    rejects([&] { file.read_q8_0_expert_as_soa(experts, 3, qs, scales); }, "invalid Q8_0 expert");
    rejects([&] { file.read_q8_0_expert_as_soa(matrix, 0, qs, scales); }, "invalid Q8_0 expert");
    auto forged = experts;
    forged.file_offset += 24;
    rejects([&] { file.read_q8_0_as_soa(forged, qs, scales); }, "descriptor does not match");

    const auto& ple = file.tensor("per_layer_token_embd.weight");
    CHECK(ple.type == 20 && ple.byte_size == 317 * 4 * 18);
    float row[128];
    for (uint64_t i = 0; i < 317; ++i) {
        file.read_iq4_nl_row_f32(ple, i, row);
        check_iq4(row, 128, i);
    }
    rejects([&] { file.read_iq4_nl_row_f32(ple, 317, row); }, "out of bounds");
    rejects([&] { file.read_iq4_nl_row_f32(ple, 0, nullptr); }, "invalid IQ4_NL");
    rejects([&] { file.read_iq4_nl_row_f32(matrix, 0, row); }, "invalid IQ4_NL");
    rejects([&] { file.read_q8_0_as_soa(ple, qs, scales); }, "expected a Q8_0");
    rejects([&] { file.read_tensor_f32(ple); }, "expected a floating-point");
    rejects([&] { file.read_tensor_bf16(matrix); }, "expected a BF16");

    const auto& bf = file.tensor("bf16");
    CHECK(bf.n_dims == 1 && bf.shard_idx == 2 && bf.byte_size == 14);
    CHECK(file.read_tensor_bf16(bf) ==
          std::vector<uint16_t>{0x3f81, 0xc020, 0x8000, 1, 0x7f80, 0xff80, 0x7fc1});
    const auto b = file.read_tensor_f32(bf);
    CHECK(b.size() == 7 && b[0] == 1.0078125 && b[1] == -2.5);
    CHECK(b[2] == 0 && std::signbit(b[2]) && b[3] == std::ldexp(1.0, -133));
    CHECK(std::isinf(b[4]) && b[4] > 0 && std::isinf(b[5]) && b[5] < 0 && std::isnan(b[6]));
    const auto f = file.read_tensor_f32(file.tensor("f32"));
    CHECK(f.size() == 3 && f[0] == 1.0 + std::ldexp(1.0, -23) && f[2] == -2.5);
    CHECK(f[1] == 0 && std::signbit(f[1]));
    const auto h = file.read_tensor_f32(file.tensor("f16"));
    CHECK(h.size() == 4 && h[0] == 1 && h[1] == -2.5 && h[2] == std::ldexp(1.0, -24) && std::isnan(h[3]));
}

void test_single_and_sparse_rows() {
    TempDir dir;
    const auto path = dir.path / "standalone.gguf";
    constexpr uint64_t width = 32 * 257, row_bytes = 257 * 18, last = (1ULL << 32) / row_bytes + 1;
    auto ple = iq4(width, 1, false, last);
    ple.dims[1] = last + 1;
    Metadata m;
    const auto base = write_shard(path, m, {ple}, 2, 32, {0});
    {
        std::ofstream out(path, std::ios::binary | std::ios::in);
        out.seekp(static_cast<std::streamoff>(base + last * row_bytes));
        ple.payload.write(out);
        out.close();
        CHECK(out.good() && fs::file_size(path) == base + (last + 1) * row_bytes);
    }
    for (const auto& source : {path, dir.path}) {
        const auto file = GgufSplitFile::open(source.string());
        CHECK(file.shard_count() == 1 && file.tensor_count() == 1);
        Qwen4ModelConfig config;
        CHECK(!file.parse_qwen4_config(config));
        const auto& t = file.tensor("per_layer_token_embd.weight");
        CHECK(t.file_offset == base && t.byte_size == (last + 1) * row_bytes);
        std::vector<float> row(width);
        file.read_iq4_nl_row_f32(t, last, row.data());
        check_iq4(row.data(), width, last);
        rejects([&] { file.read_iq4_nl_row_f32(t, UINT64_MAX, row.data()); }, "out of bounds");
    }
}

void test_architectures() {
    TempDir dir;
    const auto path = dir.path / "aliases.gguf";
    for (const std::string arch : {"qwen4", "qwen35", "qwen3_5", "qwen3moe", "llama"}) {
        Metadata m;
        m.text("general.architecture", arch);
        m.number(arch + ".block_count", 3);
        m.number(arch + ".embedding_length", 37);
        m.number(arch + ".attention.head_count", 1);
        m.number(arch + ".full_attention_interval", 2);
        m.number(arch + ".rope.dimension_count", 14);
        m.number("tokenizer.ggml.eos_token_id", 8);
        write_shard(path, m, {words("token_embd.weight", {1, 3}, 0, {0, 0, 0})}, 2);
        Qwen4ModelConfig config;
        CHECK(GgufSplitFile::open(path.string()).parse_qwen4_config(config) == (arch != "llama"));
        if (arch != "llama") {
            CHECK(config.arch == arch && config.head_dim == 37 && config.n_kv_heads == 1);
            CHECK(config.rope_dims == 14 && config.vocab_size == 3 && config.ple_eos_token_id == 8);
            CHECK(config.recurrent_layers == std::vector<uint8_t>{1, 0, 1});
        }
    }
}

void test_invalid_config() {
    TempDir dir;
    const auto path = dir.path / "config.gguf";
    for (unsigned scenario = 0; scenario < 4; ++scenario) {
        Metadata m;
        m.text("general.architecture", "qwen4");
        m.number("qwen4.block_count", 2);
        m.number("qwen4.embedding_length", 32);
        m.number("qwen4.attention.head_count", 2);
        if (scenario == 0) {
            m.array("qwen4.attention.recurrent_layers", 7, 1, {1});
        } else if (scenario == 1) {
            m.array("qwen4.attention.recurrent_layers", 7, 1, {0, 2});
        } else if (scenario == 2) {
            m.array("qwen4.ple.layers", 5, 4, {UINT32_MAX});
        } else {
            m.number("qwen4.context_length", uint64_t{1} << 32, 10, 8);
        }
        write_shard(path, m, {});
        Qwen4ModelConfig c;
        CHECK(!GgufSplitFile::open(path.string()).parse_qwen4_config(c));
    }
}

void test_split_failures() {
    TempDir dir;
    Fixture f(dir.path);
    const auto open = [&] { return GgufSplitFile::open(f.first.string()); };
    const auto renamed = dir.path / "offline";
    fs::rename(f.second, renamed);
    rejects(open, "cannot open GGUF shard");
    fs::rename(renamed, f.second);

    f.write_second(0, 3, f.total);
    rejects(open, "inconsistent GGUF shard metadata");
    f.write_second(1, 2, f.total);
    rejects(open, "inconsistent GGUF shard metadata");
    f.write_second(1, 3, f.total + 1);
    rejects(open, "inconsistent GGUF split tensor count");

    f.write_second(1, 3, f.total + 1);
    f.write_third(f.core, f.total + 1);
    Metadata wrong_total = qwen_metadata(false);
    wrong_total.split(0, 3, f.total + 1);
    write_shard(f.first, wrong_total, {});
    rejects(open, "split tensor total does not match");
    write_shard(f.first, f.meta, {});
    f.write_second(1, 3, f.total);

    auto core = f.core;
    core[0] = f.experts[0];
    f.write_third(core, f.total);
    rejects(open, "duplicate GGUF tensor");
    Qwen4ModelConfig config;
    config.arch = "unchanged";
    for (const std::string missing : {"output_hc_norm.weight", "blk.0.ssm_a", "blk.1.attn_q.weight",
                                      "blk.1.ple_key.weight", "blk.1.indexer.k_proj.weight"}) {
        core = f.core;
        const auto tensor = std::find_if(core.begin(), core.end(), [&](const Tensor& t) {
            return t.name == missing;
        });
        CHECK(tensor != core.end());
        tensor->name = "other";
        f.write_third(core, f.total);
        CHECK(!open().parse_qwen4_config(config) && config.arch == "unchanged");
    }

    f.write_third(f.core, f.total);
    auto file = open();
    fs::resize_file(f.third, fs::file_size(f.third) - 1);
    rejects(open, "truncated GGUF tensor");
    rejects([&] { file.read_tensor_f32(file.tensor("f16")); }, "truncated GGUF read");
    fs::resize_file(f.third, 20);
    rejects(open, "truncated GGUF read");
    const auto extra = dir.path / "other.gguf";
    write_shard(extra, Metadata{}, {});
    rejects([&] { GgufSplitFile::open(dir.path.string()); }, "multiple GGUF models");
}

void test_invalid_format() {
    TempDir dir;
    const auto path = dir.path / "bad.gguf";
    const auto open = [&] { return GgufSplitFile::open(path.string()); };
    const Metadata m;
    const auto scalar = words("a", {1}, 0, {0});
    write_shard(path, m, {scalar}, 1);
    rejects(open, "unsupported GGUF version");
    std::ofstream(path, std::ios::binary | std::ios::trunc).write("GUF!", 4);
    rejects(open, "invalid GGUF magic");
    write_shard(path, m, {words("rank", {}, 0, {0})});
    rejects(open, "invalid GGUF tensor rank");
    write_shard(path, m, {words("rank", {1, 1, 1, 1, 1}, 0, {0})});
    rejects(open, "invalid GGUF tensor rank");
    write_shard(path, m, {words("zero", {1, 0}, 0, {0})});
    rejects(open, "invalid GGUF tensor dimension");
    write_shard(path, m, {words("overflow", {UINT64_MAX / 4 + 1}, 0, {0})});
    rejects(open, "size overflow");
    write_shard(path, m, {words("overflow", {64, 1ULL << 35, 1ULL << 35}, 8, {0})});
    rejects(open, "size overflow");
    for (uint32_t type : {8, 20}) {
        write_shard(path, m, {words("bad quant row", {16, 2}, type, {0})});
        rejects(open, "unaligned GGUF quantized row");
    }
    write_shard(path, m, {words("unknown", {1}, 99, {0})});
    rejects(open, "unsupported GGUF tensor type");
    write_shard(path, m, {scalar}, 3, 32, {1});
    rejects(open, "unaligned GGUF tensor offset");
    write_shard(path, m, {scalar, words("b", {1}, 0, {0})}, 3, 32, {0, 0});
    rejects(open, "overlapping or truncated GGUF tensor");

    Metadata bad;
    bad.number("general.alignment", 3);
    write_shard(path, bad, {scalar});
    rejects(open, "invalid GGUF alignment");

    Metadata truncated;
    truncated.key("tokenizer.ggml.tokens", 9);
    truncated.bytes.word(8, 4);
    truncated.bytes.word(1, 8);
    truncated.bytes.word(UINT64_MAX, 8);
    write_shard(path, truncated, {});
    rejects(open, "truncated GGUF metadata");
    Metadata unknown;
    unknown.number("unknown", 0, 99);
    write_shard(path, unknown, {});
    rejects(open, "unknown GGUF metadata type");
}
} // namespace

int main() {
    try {
        test_model(false);
        test_model(true);
        test_single_and_sparse_rows();
        test_architectures();
        test_invalid_config();
        test_split_failures();
        test_invalid_format();
        std::cout << "HIP GGUF split reader tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

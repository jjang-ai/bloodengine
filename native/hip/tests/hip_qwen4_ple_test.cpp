// BloodEngine HIP backend: CPU-only tests for Qwen4 PLE.
// Licensed under the MIT License.
#include "hip_qwen4_ple.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>

namespace {

using bloodengine::hip::GgufSplitFile;
using bloodengine::hip::Qwen4ModelConfig;
using bloodengine::hip::Qwen4PleState;
using bloodengine::hip::qwen4_ple_gather_embedding;
using bloodengine::hip::qwen4_ple_next_rows;
namespace fs = std::filesystem;

void check(bool condition, const char* expression, int line) {
    if (!condition) {
        throw std::runtime_error(std::string(expression) + " failed on line " + std::to_string(line));
    }
}
#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__, __LINE__)

template <typename Error, typename Action>
void expect_error(Action action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected an exception");
}

Qwen4ModelConfig small_config() {
    Qwen4ModelConfig cfg;
    cfg.ple_eos_token_id = 9;
    cfg.ple_heads_per_ngram = 2;
    cfg.ple_multipliers = {3, 5, 7};
    cfg.ple_head_vocab_sizes = {11, 13, 17, 19};
    cfg.ple_head_offsets = {0, 11, 24, 41};
    return cfg;
}

void test_sequence() {
    auto cfg = small_config();
    Qwen4PleState state;
    state.reset(9);
    CHECK(state.prev2 == 9 && state.prev1 == 9);
    std::vector<uint64_t> rows;
    const auto step = [&](int32_t token, std::vector<uint64_t> expected) {
        const int32_t previous = state.prev1;
        qwen4_ple_next_rows(token, state, cfg, rows);
        CHECK(rows == expected);
        CHECK(state.prev2 == previous && state.prev1 == token);
    };

    step(2, {10, 15, 27, 42});
    step(4, {6, 17, 30, 41});
    step(6, {6, 17, 32, 49});
    step(9, {5, 16, 32, 47});
    step(3, {3, 21, 34, 49});
    step(7, {4, 11, 27, 59});
    step(5, {0, 16, 30, 41});

    state.reset(9);
    cfg.ple_head_offsets.clear();
    step(2, {10, 4, 3, 1});
}

void test_unsigned_wraparound() {
    Qwen4ModelConfig cfg;
    cfg.ple_eos_token_id = 248044;
    cfg.ple_heads_per_ngram = 2;
    cfg.ple_multipliers = {0x158eeb0ed789, 0x124a0230ff35, 0x752f6eb3ba7};
    // Two representative heads from each n-gram group in the Qwen4 table.
    cfg.ple_head_vocab_sizes = {0x989693, 0x9896cf, 0x98975f, 0x989765};
    cfg.ple_head_offsets = {0, 0x989693, 0x4c4b7c0, 0x55d4f1f};

    Qwen4PleState state;
    state.reset(static_cast<int32_t>(cfg.ple_eos_token_id));
    std::vector<uint64_t> rows;
    // Golden rows use arbitrary-width products reduced modulo 2^64 before XOR.
    qwen4_ple_next_rows(1000000, state, cfg, rows);
    CHECK(rows == std::vector<uint64_t>{1462107, 17010529, 88964536, 94898430});
    qwen4_ple_next_rows(std::numeric_limits<int32_t>::max(), state, cfg, rows);
    CHECK(rows == std::vector<uint64_t>{2427263, 15697068, 88608621, 92409370});
    qwen4_ple_next_rows(std::numeric_limits<int32_t>::min(), state, cfg, rows);
    CHECK(rows == std::vector<uint64_t>{4799660, 16873457, 85611388, 94701772});
    qwen4_ple_next_rows(248045, state, cfg, rows);
    CHECK(rows == std::vector<uint64_t>{118061, 18329471, 82785010, 94184114});
}

void test_invalid_config() {
    Qwen4PleState state;
    state.reset(9);
    std::vector<uint64_t> rows{42};
    const auto reject = [&](const Qwen4ModelConfig& cfg) {
        expect_error<std::invalid_argument>([&] { qwen4_ple_next_rows(2, state, cfg, rows); });
        CHECK(state.prev2 == 9 && state.prev1 == 9);
        CHECK(rows == std::vector<uint64_t>{42});
    };

    auto cfg = small_config();
    cfg.ple_multipliers.pop_back();
    reject(cfg);
    cfg = small_config();
    cfg.ple_head_vocab_sizes.clear();
    cfg.ple_head_offsets.clear();
    reject(cfg);
    cfg = small_config();
    cfg.ple_heads_per_ngram = 0;
    reject(cfg);
    cfg = small_config();
    cfg.ple_head_offsets.pop_back();
    reject(cfg);
    cfg = small_config();
    cfg.ple_head_vocab_sizes.back() = 0;
    reject(cfg);
}

struct TempDir {
    TempDir() {
        char pattern[] = "/tmp/be-qwen4-ple-XXXXXX";
        const char* created = ::mkdtemp(pattern);
        if (!created) throw std::runtime_error("cannot create PLE fixture directory");
        path = created;
    }

    ~TempDir() {
        std::error_code error;
        fs::remove_all(path, error);
    }

    fs::path path;
};

void write_le(std::ostream& out, uint64_t value, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) {
        out.put(static_cast<char>(value & 0xff));
        value >>= 8;
    }
}

constexpr char kTensorName[] = "per_layer_token_embd.weight";

void write_embedding(const fs::path& path) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write("GGUF", 4);
    write_le(out, 3, 4);  // Version
    write_le(out, 1, 8);  // Tensor count
    write_le(out, 0, 8);  // Metadata count
    write_le(out, sizeof(kTensorName) - 1, 8);
    out.write(kTensorName, sizeof(kTensorName) - 1);
    write_le(out, 2, 4);
    write_le(out, 64, 8);
    write_le(out, 3, 8);
    write_le(out, 20, 4);  // IQ4_NL
    write_le(out, 0, 8);   // Tensor offset from data start
    const auto end = static_cast<std::streamoff>(out.tellp());
    for (auto i = end; i % 32 != 0; ++i) out.put(0);

    const uint16_t scales[] = {0x3c00, 0x4000, 0x3800};
    for (const uint16_t scale : scales) {
        write_le(out, scale, 2);
        for (int i = 0; i < 16; ++i) out.put(0x71);  // Low: -104, high: -10.
        write_le(out, scale, 2);
        for (int i = 0; i < 16; ++i) out.put(0x68);  // Low: 1, high: -22.
    }
    out.close();
}

void test_embedding_gather() {
    const TempDir temp;
    const auto path = temp.path / "embedding.gguf";
    write_embedding(path);
    const auto gguf = GgufSplitFile::open(path.string());
    const auto& tensor = gguf.tensor(kTensorName);
    const std::vector<uint64_t> rows{2, 0, 2, 1};
    std::vector<float> embedding{123.0f};
    qwen4_ple_gather_embedding(gguf, tensor, rows, embedding);
    CHECK(embedding.size() == rows.size() * 64);
    const float scales[] = {1.0f, 2.0f, 0.5f};
    const float levels[] = {-104.0f, -10.0f, 1.0f, -22.0f};
    for (std::size_t h = 0; h < rows.size(); ++h) {
        for (std::size_t d = 0; d < 64; ++d) {
            CHECK(embedding[h * 64 + d] == scales[rows[h]] * levels[d / 16]);
        }
    }

    qwen4_ple_gather_embedding(gguf, tensor, {}, embedding);
    CHECK(embedding.empty());
    expect_error<std::runtime_error>([&] { qwen4_ple_gather_embedding(gguf, tensor, {3}, embedding); });
    auto bad = tensor;
    bad.n_dims = 1;
    expect_error<std::runtime_error>([&] { qwen4_ple_gather_embedding(gguf, bad, {0}, embedding); });
    bad = tensor;
    bad.dims[0] = 0;
    expect_error<std::runtime_error>([&] { qwen4_ple_gather_embedding(gguf, bad, {0}, embedding); });
    bad = tensor;
    bad.type = 0;
    expect_error<std::runtime_error>([&] { qwen4_ple_gather_embedding(gguf, bad, {0}, embedding); });
}

}  // namespace

int main() {
    try {
        test_sequence();
        test_unsigned_wraparound();
        test_invalid_config();
        test_embedding_gather();
        std::cout << "Qwen4 PLE CPU tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

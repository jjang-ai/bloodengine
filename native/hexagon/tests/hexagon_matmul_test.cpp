// Multiplies on the NPU and compares every 16-bit result with the same arithmetic in plain integers on the processor.
// Every result has to be equal, and a second run has to give the same bytes.
#include "../npu_session.h"
#include "../weights.h"
#include <chrono>
#include <cstdio>
#include <random>

enum Kind { RANDOM, LARGEST, ZERO_WEIGHTS };
struct Case {
    uint32_t rows, columns, outputs, bits;
    Kind kind;
};

static uint32_t pad(uint32_t n) { return (n + BE_NPU_TILE - 1) / BE_NPU_TILE * BE_NPU_TILE; }

static bool run(NpuSession &npu, const Case &c, std::mt19937 &random) {
    const uint32_t columns = pad(c.columns), outputs = pad(c.outputs), tiles = columns / BE_NPU_TILE, blocks = be_npu_blocks(columns);
    const uint32_t strip_bytes = be_npu_strip_bytes(columns, c.bits), block = BE_NPU_TILE * BE_NPU_BLOCK_TILES;
    const int lowest = c.bits == 4 ? -8 : -127, highest = c.bits == 4 ? 7 : 127;
    std::uniform_int_distribution<int> code(lowest, highest), multiplier(-127, 127), input(1, 255), coin(0, 1);

    std::vector<int8_t> codes((size_t)outputs * columns), multipliers((size_t)outputs * tiles);
    for (uint32_t o = 0; o < c.outputs; o++) {
        for (uint32_t t = 0; t < tiles; t++) multipliers[(size_t)o * tiles + t] = (int8_t)(c.kind == LARGEST ? (coin(random) ? 127 : -127) : multiplier(random));
        for (uint32_t i = 0; i < c.columns; i++)
            codes[(size_t)o * columns + i] = (int8_t)(c.kind == ZERO_WEIGHTS ? 0 : c.kind == LARGEST ? (o % 3 == 0 ? lowest : o % 3 == 1 ? highest : coin(random) ? lowest : highest) : code(random));
    }
    const size_t weight_bytes = (size_t)outputs / BE_NPU_TILE * strip_bytes, input_bytes = (size_t)c.rows * columns;
    const size_t values = (size_t)blocks * c.rows * outputs;
    auto *weights = (uint8_t *)npu.allocate(weight_bytes);
    auto *x = (uint8_t *)npu.allocate(input_bytes);
    auto *y = (int16_t *)npu.allocate(values * sizeof(int16_t));
    if (!weights || !x || !y) return printf("FAILED no memory for the NPU\n"), false;
    for (uint32_t s = 0; s < outputs / BE_NPU_TILE; s++)
        be_npu_pack_strip(&codes[(size_t)s * BE_NPU_TILE * columns], &multipliers[(size_t)s * BE_NPU_TILE * tiles], columns, c.bits, weights + (size_t)s * strip_bytes);
    memset(x, 128, input_bytes);
    for (uint32_t r = 0; r < c.rows; r++)
        for (uint32_t i = 0; i < c.columns; i++)
            x[(size_t)r * columns + i] = (uint8_t)(c.kind == LARGEST ? (r % 3 == 0 ? 1 : r % 3 == 1 ? 255 : coin(random) ? 1 : 255) : input(random));

    BeNpuMatmul m = {c.rows, columns, outputs, c.bits};
    std::vector<int16_t> first;
    double ms = 0;
    for (int pass = 0; pass < 2; pass++) {
        memset(y, 0x55, values * sizeof(int16_t));
        const auto begin = std::chrono::steady_clock::now();
        const int error = npu.call(BE_NPU_CALL_MATMUL, {{&m, sizeof m}, {weights, weight_bytes}, {x, input_bytes}}, {{y, values * sizeof(int16_t)}});
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        if (error) return printf("FAILED the NPU returned 0x%x\n", (unsigned)error), false;
        if (pass == 0) first.assign(y, y + values);
        else if (memcmp(first.data(), y, values * sizeof(int16_t))) return printf("FAILED the second run gave other results\n"), false;
    }

    size_t wrong = 0;
    std::vector<int16_t> centred(input_bytes), w(block);
    for (size_t i = 0; i < input_bytes; i++) centred[i] = (int16_t)(x[i] - 128);
    for (uint32_t o = 0; o < outputs; o++)
        for (uint32_t b = 0; b < blocks; b++) {
            const uint32_t from = b * block, n = columns - from < block ? columns - from : block;
            uint32_t total = 0;
            for (uint32_t i = 0; i < n; i++) {
                w[i] = (int16_t)be_npu_weight(codes[(size_t)o * columns + from + i], multipliers[(size_t)o * tiles + (from + i) / BE_NPU_TILE], c.bits);
                total += (uint32_t)abs(w[i]);
            }
            const uint32_t shift = be_npu_shift(total);
            for (uint32_t r = 0; r < c.rows; r++) {
                const int16_t *in = &centred[(size_t)r * columns + from];
                int32_t sum = 0;
                for (uint32_t i = 0; i < n; i++) sum += (int32_t)in[i] * w[i];
                const int32_t want = (sum + (1 << shift >> 1)) >> shift, got = first[((size_t)b * c.rows + r) * outputs + o];
                if (want != got && !wrong++) printf("first difference: block %u, row %u, output %u: %d instead of %d\n", b, r, o, got, want);
            }
        }
    static const char *const names[] = {"random", "largest values", "zero weights"};
    printf("%s %u rows, %u columns, %u outputs, %u-bit, %s: %zu of %zu equal, %.2f ms\n", wrong ? "FAILED" : "ok", c.rows, c.columns, c.outputs, c.bits, names[c.kind],
        values - wrong, values, ms);
    return !wrong;
}

int main(int, char **argv) {
    const std::string self = argv[0];
    const size_t slash = self.rfind('/');
    NpuSession npu;
    const std::string problem = npu.open(slash == std::string::npos ? "." : self.substr(0, slash));
    if (!problem.empty()) return fprintf(stderr, "%s\n", problem.c_str()), 1;
    if (const int error = npu.call(BE_NPU_CALL_START, {}, {})) {
        fprintf(stderr, error == BE_NPU_BUSY ? "another program is using the NPU\n" : "the NPU didn't start (error 0x%x)\n", (unsigned)error);
        return 1;
    }
    const Case cases[] = {
        {1, 32, 32, 4, RANDOM}, {1, 896, 896, 4, RANDOM}, {1, 896, 896, 8, RANDOM}, {3, 128, 896, 4, RANDOM}, {64, 256, 64, 4, RANDOM}, {65, 288, 96, 8, RANDOM},
        {137, 317, 137, 4, RANDOM}, {137, 317, 137, 8, RANDOM}, {317, 1025, 33, 4, RANDOM}, {317, 1025, 33, 8, RANDOM}, {1025, 137, 317, 4, RANDOM},
        {1025, 1025, 317, 8, RANDOM}, {4097, 65, 31, 4, RANDOM}, {128, 896, 4864, 4, RANDOM}, {137, 4864, 896, 4, RANDOM}, {1025, 4851, 65, 4, RANDOM},
        {70, 8191, 95, 8, RANDOM}, {137, 1025, 97, 4, LARGEST}, {137, 1025, 97, 8, LARGEST}, {5, 513, 33, 4, ZERO_WEIGHTS},
    };
    std::mt19937 random(7);
    int failed = 0, count = 0;
    for (const Case &c : cases) failed += !run(npu, c, random), count++;
    printf("%d of %d cases exact\n", count - failed, count);
    return failed != 0;
}

// BloodEngine HIP backend: CPU-only Q8_0 layout / fp16 helper tests.
// Licensed under the MIT License.
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

#include "q8_0_gemv.h"

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

static uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static void test_layout() {
    CHECK(sizeof(be_q8_0_block_t) == 34);
    CHECK(offsetof(be_q8_0_block_t, qs) == 2);
    be_q8_0_block_t arr[3];
    CHECK(sizeof(arr) == 102);
    CHECK(be_q8_0_nblocks(1) == 1 && be_q8_0_nblocks(32) == 1 && be_q8_0_nblocks(33) == 2);
}

static void test_f16() {
    // Known values.
    CHECK(be_f16_to_f64(0x0000) == 0.0 && !std::signbit(be_f16_to_f64(0x0000)));
    CHECK(be_f16_to_f64(0x8000) == 0.0 && std::signbit(be_f16_to_f64(0x8000)));
    CHECK(be_f16_to_f64(0x3C00) == 1.0);
    CHECK(be_f16_to_f64(0xC000) == -2.0);
    CHECK(be_f16_to_f64(0x7BFF) == 65504.0);
    CHECK(be_f16_to_f64(0x0001) == std::ldexp(1.0, -24));
    CHECK(be_f16_to_f64(0x03FF) == std::ldexp(1023.0, -24));
    CHECK(be_f16_to_f64(0x0400) == std::ldexp(1.0, -14));
    CHECK(std::isinf(be_f16_to_f64(0x7C00)) && be_f16_to_f64(0x7C00) > 0);
    CHECK(std::isinf(be_f16_to_f64(0xFC00)) && be_f16_to_f64(0xFC00) < 0);
    CHECK(std::isnan(be_f16_to_f64(0x7E00)) && std::isnan(be_f16_to_f32(0x7E01)));
    // Exhaustive: f32 and f64 agree bit-exactly, and f16->f32->f16 round-trips.
    for (uint32_t h = 0; h <= 0xFFFFu; ++h) {
        const uint16_t hh = static_cast<uint16_t>(h);
        const float f = be_f16_to_f32(hh);
        const double d = be_f16_to_f64(hh);
        if (std::isnan(d)) {
            CHECK(std::isnan(f));
            CHECK((be_f32_to_f16(f) & 0x7C00u) == 0x7C00u && (be_f32_to_f16(f) & 0x3FFu) != 0u);
            continue;
        }
        if (static_cast<double>(f) != d || std::signbit(f) != std::signbit(d)) {
            std::fprintf(stderr, "f32/f64 mismatch h=0x%04x\n", h);
            ++g_fail;
            break;
        }
        if (be_f32_to_f16(f) != hh) {
            std::fprintf(stderr, "round-trip mismatch h=0x%04x -> 0x%04x\n", h, be_f32_to_f16(f));
            ++g_fail;
            break;
        }
    }
    // Rounding: ties-to-even, overflow, underflow.
    CHECK(be_f32_to_f16(1.0f + std::ldexp(1.0f, -11)) == 0x3C00);  // tie -> even
    CHECK(be_f32_to_f16(1.0f + 3 * std::ldexp(1.0f, -11)) == 0x3C02);  // tie -> even (up)
    CHECK(be_f32_to_f16(65520.0f) == 0x7C00);
    CHECK(be_f32_to_f16(-1e10f) == 0xFC00);
    CHECK(be_f32_to_f16(std::ldexp(1.0f, -25)) == 0x0000);  // tie to even zero
    CHECK(be_f32_to_f16(std::ldexp(1.5f, -25)) == 0x0001);
    CHECK(be_f32_to_f16(-0.0f) == 0x8000);
    CHECK(f32_bits(be_f16_to_f32(0x8000)) == 0x80000000u);
}

static void test_repack(size_t nrows, size_t K) {
    const size_t nb = be_q8_0_nblocks(static_cast<uint32_t>(K));
    std::vector<be_q8_0_block_t> packed(nrows * nb);
    uint32_t s = 0x12345678u ^ static_cast<uint32_t>(nrows * 131u + K);
    for (auto& b : packed) {
        s = s * 1664525u + 1013904223u;
        b.d_f16 = static_cast<uint16_t>(s >> 16);
        for (int i = 0; i < 32; ++i) {
            s = s * 1664525u + 1013904223u;
            b.qs[i] = static_cast<int8_t>(s >> 24);
        }
    }
    std::vector<int8_t> qs(nrows * nb * 32);
    std::vector<uint16_t> sc(nrows * nb);
    be_q8_0_repack_to_soa(packed.data(), qs.data(), sc.data(), nrows, nb);
    CHECK(qs.size() + sc.size() * 2 == packed.size() * 34);  // 0% bloat
    bool ok = true;
    for (size_t r = 0; r < nrows && ok; ++r)
        for (size_t b = 0; b < nb && ok; ++b) {
            const be_q8_0_block_t& p = packed[r * nb + b];
            ok = sc[r * nb + b] == p.d_f16 &&
                 std::memcmp(&qs[(r * nb + b) * 32], p.qs, 32) == 0;
        }
    if (!ok) { std::fprintf(stderr, "repack mismatch %zux%zu\n", nrows, K); ++g_fail; }
    CHECK((nb * 32) % 16 == 0);  // row stride keeps 16B alignment
}

int main() {
    test_layout();
    test_f16();
    test_repack(137, 137);
    test_repack(317, 2048);
    test_repack(4097, 96);
    test_repack(1, 1);
    if (g_fail) { std::fprintf(stderr, "%d failure(s)\n", g_fail); return 1; }
    std::printf("be_hip_q8_0_host_test: OK\n");
    return 0;
}

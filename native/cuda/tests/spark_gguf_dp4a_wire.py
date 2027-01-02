"""CPU host test proving all 19 GGUF DP4A codecs are dispatched by run/serve."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def slice_dp4a_dispatch():
    eng = (Path(__file__).resolve().parents[1] / "spark/spark_engine.cu").read_text()
    i0 = eng.index("static inline bool gguf_dp4a_ok(const BeMatrix& m) {")
    i1 = eng.index("static uint8_t moe_mat_kind_to_gpu_fmt(", i0)
    ok_fn = eng[i0:i1]

    j0 = eng.index("static inline bool launch_gguf_dp4a_linear(")
    j1 = eng.index("/* Frontier 6-Family Modular Runtime Headers", j0)
    launch_fn = eng[j0:j1]
    # Replace kernel bias launch line so host g++ compiles cleanly
    launch_fn = launch_fn.replace(
        "k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(d_y, w.d_bias, M, w.N);",
        "g_bias_calls++; (void)tot;",
    )
    # The top of run_linear, up to its first kernel. What follows is replaced by a record of the piece it was given.
    k0 = eng.index("static void run_linear(")
    k1 = eng.index("    if (w.d_signs != nullptr && w.kind != MAT_JANGT", k0)
    linear_fn = eng[k0:k1] + "    (void)add_bias; (void)next_prefetch_w; (void)x_is_pre_fwht32;\n    g_pieces.push_back({d_x, d_y, M});\n}\n"
    return ok_fn, launch_fn, linear_fn


HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#define __CUDACC__ 1

using cudaStream_t = void*;
static std::string g_last_dispatched;
static int g_bias_calls = 0;

enum MatKind {
    MAT_NONE = 0, MAT_F32, MAT_BF16, MAT_F16, MAT_BF12, MAT_JANG_AFFINE, MAT_JANGH2,
    MAT_GGUF_Q4_0, MAT_GGUF_Q4_1, MAT_GGUF_Q5_0, MAT_GGUF_Q5_1, MAT_GGUF_Q8_0, MAT_GGUF_IQ4_NL,
    MAT_GGUF_Q2_K, MAT_GGUF_Q3_K, MAT_GGUF_Q4_K, MAT_GGUF_Q5_K, MAT_GGUF_Q6_K,
    MAT_BLOCK_FP8, MAT_FP4_MICRO, MAT_NF4, MAT_GGUF_EXT, MAT_JANGT, MAT_MXFP8, MAT_EXL3
};

struct BeMatrix {
    MatKind kind = MAT_NONE;
    uint32_t N = 64, K = 256, bits = 0, gs = 0, wpr = 0;
    float* d_signs = nullptr;
    void* d_w = reinterpret_cast<void*>(0x1000);
    float* d_bias = nullptr;
};

struct be_engine {
    cudaStream_t stream = nullptr;
    uint64_t cur_launches = 0;
    bool exact_prefill_parity = false;
    int8_t* d_xq8 = nullptr;
    uint32_t xq8_max_k = 0;
};

struct Piece { const float* x; float* y; uint32_t rows; };
static std::vector<Piece> g_pieces;

namespace bloodengine { namespace spark { namespace gguf_dp4a {
#define DECL_5(name) static void launch_gguf_dp4a_##name(const void*, const int8_t*, const float*, const float*, float*, uint32_t, uint32_t, uint32_t, cudaStream_t, bool) { g_last_dispatched = #name; }
#define DECL_4(name) static void launch_gguf_dp4a_##name(const void*, const int8_t*, const float*, float*, uint32_t, uint32_t, uint32_t, cudaStream_t, bool) { g_last_dispatched = #name; }
DECL_5(q4_k)
DECL_5(q5_k)
DECL_4(q6_k)
DECL_5(q4_0)
DECL_5(q4_1)
DECL_4(q5_0)
DECL_5(q5_1)
DECL_4(q8_0)
DECL_4(q8_1)
DECL_4(iq4_nl)
DECL_5(q2_k)
DECL_4(q3_k)
DECL_4(iq3_s)
DECL_4(iq4_xs)
DECL_4(iq1_mx)
DECL_4(tq1_0)
DECL_4(tq2_0)
DECL_4(mxfp4)
DECL_4(q1_0)
}}}

__OK_FN__
__LAUNCH_FN__

__LINEAR_FN__

// In exact mode a GGUF layer must see at most 16 rows at a time, each row once and at its own place.
static void check_pieces(const BeMatrix& m) {
    std::vector<float> x(4097u * m.K), y(4097u * m.N);
    int8_t q = 0;
    be_engine e{};
    for (uint32_t M : {1u, 16u, 17u, 32u, 33u, 128u, 4097u}) {
        e.exact_prefill_parity = true; e.d_xq8 = &q; e.xq8_max_k = m.K;
        g_pieces.clear();
        run_linear(&e, m, x.data(), y.data(), M);
        uint32_t row = 0;
        for (const Piece& p : g_pieces) {
            assert(p.rows >= 1u && p.rows <= 16u);
            assert(p.x == x.data() + size_t(row) * m.K && p.y == y.data() + size_t(row) * m.N);
            row += p.rows;
        }
        assert(row == M && g_pieces.size() == (M + 15u) / 16u);
        // Everything else keeps its rows together: the normal mode, and layers the 8-bit kernels can't read.
        for (int other = 0; other < 3; ++other) {
            e.exact_prefill_parity = other != 0;
            e.d_xq8 = other == 1 ? nullptr : &q;
            e.xq8_max_k = other == 2 ? m.K - 1u : m.K;
            g_pieces.clear();
            run_linear(&e, m, x.data(), y.data(), M);
            assert(g_pieces.size() == 1u && g_pieces[0].rows == M);
        }
    }
}

int main() {
    be_engine e{};
    struct Case { MatKind k; uint32_t bits; uint32_t K; const char* expect; };
    const Case cases[] = {
        {MAT_GGUF_Q4_0,   0u,  32u,  "q4_0"},
        {MAT_GGUF_Q4_1,   0u,  32u,  "q4_1"},
        {MAT_GGUF_Q5_0,   0u,  32u,  "q5_0"},
        {MAT_GGUF_Q5_1,   0u,  32u,  "q5_1"},
        {MAT_GGUF_Q8_0,   0u,  32u,  "q8_0"},
        {MAT_GGUF_IQ4_NL, 0u,  32u,  "iq4_nl"},
        {MAT_GGUF_Q2_K,   0u,  256u, "q2_k"},
        {MAT_GGUF_Q3_K,   0u,  256u, "q3_k"},
        {MAT_GGUF_Q4_K,   0u,  256u, "q4_k"},
        {MAT_GGUF_Q5_K,   0u,  256u, "q5_k"},
        {MAT_GGUF_Q6_K,   0u,  256u, "q6_k"},
        {MAT_GGUF_EXT,    9u,  32u,  "q8_1"},
        {MAT_GGUF_EXT,    21u, 256u, "iq3_s"},
        {MAT_GGUF_EXT,    23u, 256u, "iq4_xs"},
        {MAT_GGUF_EXT,    29u, 256u, "iq1_mx"},
        {MAT_GGUF_EXT,    34u, 256u, "tq1_0"},
        {MAT_GGUF_EXT,    35u, 256u, "tq2_0"},
        {MAT_GGUF_EXT,    39u, 32u,  "mxfp4"},
        {MAT_GGUF_EXT,    41u, 128u, "q1_0"},
    };
    int misses = 0;
    for (const auto& c : cases) {
        BeMatrix m{};
        m.kind = c.k; m.bits = c.bits; m.K = c.K; m.N = 64u;
        g_last_dispatched.clear();
        const bool ok = gguf_dp4a_ok(m);
        const bool ran = ok && launch_gguf_dp4a_linear(&e, m, nullptr, nullptr, nullptr, nullptr, 1u, false);
        if (!ok || !ran || g_last_dispatched != c.expect) {
            std::printf("MISS codec=%s ok=%d ran=%d dispatched=%s\n", c.expect, (int)ok, (int)ran, g_last_dispatched.c_str());
            ++misses;
        }
        check_pieces(m);
    }
    // Negative controls: unaligned K and d_signs != nullptr MUST return false!
    {
        BeMatrix bad1{}; bad1.kind = MAT_GGUF_Q2_K; bad1.K = 128u;
        assert(!gguf_dp4a_ok(bad1));
        BeMatrix bad2{}; bad2.kind = MAT_GGUF_EXT; bad2.bits = 39u; bad2.K = 48u;
        assert(!gguf_dp4a_ok(bad2));
        float s = 1.0f;
        BeMatrix bad3{}; bad3.kind = MAT_GGUF_Q4_1; bad3.K = 32u; bad3.d_signs = &s;
        assert(!gguf_dp4a_ok(bad3));
        BeMatrix bad4{}; bad4.kind = MAT_GGUF_EXT; bad4.bits = 16u; bad4.K = 256u; // IQ2_XXS has no DP4A kernel
        assert(!gguf_dp4a_ok(bad4));
    }
    if (misses > 0) {
        std::printf("FAIL: %d of 19 GGUF DP4A codecs were NOT dispatched!\n", misses);
        return 1;
    }
    std::printf("PASS: all 19/19 GGUF DP4A codecs dispatched cleanly (+ 4 negative controls)\n");
    return 0;
}
"""


def main():
    ok_fn, launch_fn, linear_fn = slice_dp4a_dispatch()
    src = HARNESS.replace("__OK_FN__", ok_fn).replace("__LAUNCH_FN__", launch_fn).replace("__LINEAR_FN__", linear_fn)
    with TemporaryDirectory() as td:
        cpp = Path(td) / "test_gguf_dp4a_wire.cpp"
        exe = Path(td) / "test_gguf_dp4a_wire"
        cpp.write_text(src)
        subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()

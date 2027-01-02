"""The pieces of a long reading pass: the engine's own loop header, run on a CPU.

Every row must be covered once and in order, no piece may be 16 rows or fewer unless the pass is, and every row of the
128-row window must come from the piece itself or from the 128-place ring the pieces before it filled. The engine's own
shifted buffers then carry a small window attention, which must equal the whole pass computed at once in FP64."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[1] / "spark"
src = (root / "spark_frontier_ds41.cuh").read_text()
start = src.index("for (uint32_t r0 = 0u, pass_rows = M")
head = src[start:src.index("const uint32_t m_pad128", start)]
shifts = src[src.index("const size_t   MD ", start):src.index("/* A4. CSA2", start)]
tail = src[src.index("/* pieces of the pass */") - 40:src.index("/* pieces of the pass */")]
assert "r0 += M;" in tail
assert "attn_rows = (M > ds41_attn_piece_rows() && d_meta_eff == nullptr" in src
code = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <vector>
using __nv_bfloat16 = double;
constexpr uint32_t kIndexHeads = 3u, kIndexHeadDim = 2u, kHeadDim = 4u, kIndexTopK = 5u, kCandidateTopKBlocks = 7u;
constexpr uint32_t h_loc = 2u, D = 8u;
static double value(int64_t pos, uint32_t i, int what) { return std::sin(double(pos) * 1.37 + i * 0.71 + what); }

// One branch row: every head weighs the last 128 keys up to its own position.
template <class Key> static void attend(const double* q, int64_t pos, Key key, double* out) {
    for (uint32_t h = 0; h < h_loc; ++h) {
        double sum = 0, acc[kHeadDim] = {};
        for (int64_t k = std::max<int64_t>(0, pos - 127); k <= pos; ++k) {
            const double* v = key(k);
            double dot = 0;
            for (uint32_t i = 0; i < kHeadDim; ++i) dot += q[h * kHeadDim + i] * v[i];
            const double w = std::exp(dot);
            sum += w;
            for (uint32_t i = 0; i < kHeadDim; ++i) acc[i] += w * v[i];
        }
        for (uint32_t i = 0; i < kHeadDim; ++i) out[h * kHeadDim + i] = acc[i] / sum;
    }
}

struct Pass {
    std::vector<double> iq, iw, q, kv, branch;
    std::vector<int32_t> topk, blocks, counts;
    double *d_iq_bf16, *d_iw_bf16, *d_q_bf16, *d_kv_bf16, *d_branch_bf16;
    int32_t *d_topk_idx, *d_l20_cand_blocks, *d_l20_cand_counts;
    void run(uint32_t M, uint32_t eff_start_pos, uint32_t attn_rows) {
        iq.assign(M * kIndexHeads * kIndexHeadDim, 0); iw.assign(M * kIndexHeads, 0); q.assign(M * h_loc * kHeadDim, 0);
        kv.assign(M * kHeadDim, 0); branch.assign(M * D, NAN);
        topk.assign(M * kIndexTopK, -1); blocks.assign(M * kCandidateTopKBlocks, -1); counts.assign(M, -1);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < kIndexHeads * kIndexHeadDim; ++i) iq[m * kIndexHeads * kIndexHeadDim + i] = value(eff_start_pos + m, i, 1);
            for (uint32_t i = 0; i < kIndexHeads; ++i) iw[m * kIndexHeads + i] = value(eff_start_pos + m, i, 2);
            for (uint32_t i = 0; i < h_loc * kHeadDim; ++i) q[m * h_loc * kHeadDim + i] = value(eff_start_pos + m, i, 3);
            for (uint32_t i = 0; i < kHeadDim; ++i) kv[m * kHeadDim + i] = value(eff_start_pos + m, i, 4);
        }
        d_iq_bf16 = iq.data(); d_iw_bf16 = iw.data(); d_q_bf16 = q.data(); d_kv_bf16 = kv.data(); d_branch_bf16 = branch.data();
        d_topk_idx = topk.data(); d_l20_cand_blocks = blocks.data(); d_l20_cand_counts = counts.data();
        std::vector<double> ring(128 * kHeadDim);   // a restored prefix: its last 128 keys
        for (uint32_t p = eff_start_pos > 128u ? eff_start_pos - 128u : 0u; p < eff_start_pos; ++p)
            for (uint32_t i = 0; i < kHeadDim; ++i) ring[(p & 127u) * kHeadDim + i] = value(p, i, 4);
        """ + head + "const uint32_t m_pad128 = (M + 127u) & ~127u; (void)m_pad128;\n" + shifts + r"""
            (void)grid_md;
            assert(MD == size_t(M) * D);
            for (uint32_t m = 0; m < M; ++m) {
                const int64_t pos = eff_start_pos + m;
                for (uint32_t i = 0; i < kIndexHeads * kIndexHeadDim; ++i) assert(d_iq_bf16[m * kIndexHeads * kIndexHeadDim + i] == value(pos, i, 1));
                for (uint32_t i = 0; i < kIndexHeads; ++i) assert(d_iw_bf16[m * kIndexHeads + i] == value(pos, i, 2));
                for (uint32_t i = 0; i < kIndexTopK; ++i) d_topk_idx[m * kIndexTopK + i] = int32_t(pos * 8 + i);
                for (uint32_t i = 0; i < kCandidateTopKBlocks; ++i) d_l20_cand_blocks[m * kCandidateTopKBlocks + i] = int32_t(pos * 8 + i);
                d_l20_cand_counts[m] = int32_t(pos);
                attend(d_q_bf16 + m * h_loc * kHeadDim, pos, [&](int64_t k) {
                    return k < eff_start_pos ? &ring[(k & 127) * kHeadDim] : d_kv_bf16 + (k - eff_start_pos) * kHeadDim;
                }, d_branch_bf16 + m * D);
            }
            for (uint32_t m = M > 128u ? M - 128u : 0u; m < M; ++m)
                for (uint32_t i = 0; i < kHeadDim; ++i) ring[((eff_start_pos + m) & 127u) * kHeadDim + i] = d_kv_bf16[m * kHeadDim + i];
            r0 += M;
        }
    }
};

static void numbers() {
    for (uint32_t M : {16u, 137u, 317u, 1025u, 2049u, 2065u, 4097u, 4113u})
    for (uint32_t pos : {0u, 1u, 137u, 2051u}) {
        std::vector<double> keys((pos + M) * kHeadDim), want(D), q(h_loc * kHeadDim);
        for (uint32_t p = 0; p < pos + M; ++p) for (uint32_t i = 0; i < kHeadDim; ++i) keys[p * kHeadDim + i] = value(p, i, 4);
        Pass pass;
        pass.run(M, pos, M > 2048u ? 2048u : M);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t i = 0; i < h_loc * kHeadDim; ++i) q[i] = value(pos + m, i, 3);
            attend(q.data(), pos + m, [&](int64_t k) { return &keys[k * kHeadDim]; }, want.data());
            for (uint32_t i = 0; i < D; ++i) assert(pass.branch[m * D + i] == want[i]);
            for (uint32_t i = 0; i < kIndexTopK; ++i) assert(pass.topk[m * kIndexTopK + i] == int32_t((pos + m) * 8 + i));
            for (uint32_t i = 0; i < kCandidateTopKBlocks; ++i) assert(pass.blocks[m * kCandidateTopKBlocks + i] == int32_t((pos + m) * 8 + i));
            assert(pass.counts[m] == int32_t(pos + m));
        }
    }
}

int main() {
    numbers();
    for (uint32_t M : {1u, 16u, 17u, 2047u, 2048u, 2049u, 2064u, 2065u, 4096u, 4112u, 4113u, 8192u})
    for (uint32_t eff_start_pos : {0u, 5u, 8192u}) {
        const uint32_t limit = 2048u, attn_rows = M > limit ? limit : M;
        std::vector<int64_t> ring(128, -1);
        for (uint32_t p = eff_start_pos > 128u ? eff_start_pos - 128u : 0u; p < eff_start_pos; ++p) ring[p & 127u] = p;
        uint32_t next = eff_start_pos; const uint32_t all = M, first = eff_start_pos;
        """ + head + r"""
            assert(eff_start_pos == next);
            assert(M > 16u || all <= 16u);
            assert(M <= limit + 16u);
            for (uint32_t m = 0u; m < M; ++m) {
                const int64_t q = eff_start_pos + m;
                for (int64_t k = std::max<int64_t>(0, q - 127); k <= q; ++k)
                    if (k < eff_start_pos) assert(ring[k & 127] == k);
            }
            for (uint32_t m = M > 128u ? M - 128u : 0u; m < M; ++m) ring[(eff_start_pos + m) & 127u] = eff_start_pos + m;
            next += M;
            r0 += M;
        }
        assert(next == first + all);
    }
    puts("DeepSeek attention pieces: all right");
}
"""
with TemporaryDirectory() as tmp:
    exe = Path(tmp) / "pieces"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-x", "c++", "-", "-o", exe],
                   input=code, text=True, check=True)
    subprocess.run([exe], check=True)

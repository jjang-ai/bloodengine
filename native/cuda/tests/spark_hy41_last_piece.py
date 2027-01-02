"""Hy4.1's sliding-window layers cut a long pass into pieces. The loop is compiled from the engine with fake kernels.

Every row must go through o_proj exactly once, with an input that was written. o_proj reads 1 to 16 rows as BF16
and more rows as the FP8 copy, so a pass of 2,049 to 2,064 tokens once handed its last piece over without an input.
"""
from pathlib import Path
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1] / "spark"
src = (root / "spark_frontier_hy41.cuh").read_text()
src = src[src.index("const bool swa_fused_mx = (L.o_proj_dw.kind"):]
loop = src[:src.index("if (!ran_swa_unabs) {")]
loop = re.sub(r"<<<.*?>>>", "", loop)
loop = loop[:loop.rindex("}")]  # the closing brace of `if (want_swa_unabs)`

test = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>
using __nv_bfloat16 = uint16_t;
namespace be_engine { enum { PB_QKV, PB_ATTN_KV }; }
struct dim3 { template<class... T> dim3(T...) {} };
constexpr uint32_t D = 4, H = 2, V = 32;
std::vector<int> projected, written;
uint32_t fp8_rows;
__nv_bfloat16 *attn, *local;
namespace hy {
enum { HY41_DENSE_MXFP8 = 1 };
constexpr uint32_t kSlidingWindow = 512, kQLoraRank = 4, kKvLoraRank = 4, kVHeadDim = V;
constexpr float kRopeThetaSwa = 1, kMlaScale = 1;
template<class... T> void k_hy41_split_qkvl_norm_rope_cache_bf16(T...) {}
template<class... T> void k_hy41_rope_qb_bf16_inplace(T...) {}
template<class... T> void k_hy41_gather_swa_kv_unabs_bf16(T...) {}
template<class... T> void k_hy41_mxfp8_pad_tail_rows(T...) {}
template<class... T> void launch_hy41_mxfp8_quantize_act_bf16(T...) {}
template<class T> void hy41_set_max_smem_carveout(T) {}
struct Attn {
    bool fp8;
    template<class... T> void operator()(const void*, const void*, const void*, const void*, const void*, const void*,
                                         __nv_bfloat16* out, uint32_t rows, T...) const {
        if (fp8) { fp8_rows = rows; return; }
        for (uint32_t r = 0; r < rows; ++r) ++written[(out - attn) / (H * V) + r];
    }
};
template<bool FP8> constexpr Attn k_hy41_swa_unabsorbed_fa_bf16_tc_bn32_bf16{FP8};
}
struct Dense { int kind = 1; const void* sc_swz = ""; int id = 0; };
struct Layer {
    Dense o_proj_dw{1, "", 7}, q_b_dw, w_uk_t_dw, w_uv_unabs_dw;
    uint32_t h_loc = H, kv_ring_cap;
    void *d_q_a_norm = 0, *d_kv_a_norm = 0, *d_ckv_cache = 0, *d_ckv_scale = 0, *d_kpe_cache = 0, *d_kpe_scale = 0, *d_sinks = 0;
};
struct Engine { int* stream = 0; uint32_t cur_launches = 0; };
struct Work { uint8_t *d_act_fp8 = 0, *d_act_sc_swz = 0; void ensure(size_t, size_t) {} };

void pass(uint32_t M, uint32_t step, bool has_fp8) {
    Layer L; L.kv_ring_cap = step + 512; if (!has_fp8) L.o_proj_dw.sc_swz = 0;
    Engine engine, *e = &engine; Work mx_ws;
    std::vector<__nv_bfloat16> a(size_t(M) * H * V), b(size_t(M) * D), other(size_t(M) * 64);
    attn = a.data(); local = b.data(); projected.assign(M, 0); written.assign(M, 0);
    __nv_bfloat16 *d_attn_out_b = attn, *d_branch_local_bf16 = local, *d_qkvl_b = other.data(), *d_q_a_b = other.data();
    __nv_bfloat16 *gate_ptr_b = other.data(), *d_swa_ckv_bf16 = other.data(), *d_swa_kpe_bf16 = other.data();
    __nv_bfloat16 *d_swa_q_bf16 = other.data(), *d_swa_knope_bf16 = other.data(), *d_swa_v_bf16 = other.data();
    float *d_inv_freq_swa = 0; const uint32_t eff_pos = 0, qkvl_n = 4, max_seq = 12288, kv_mode = 0; const float rms_eps = 0;
    const uint32_t max_mc = std::min(step, M), max_kv = max_mc + 512;
    bool ran_swa_unabs = false, swa_o_act_q = false, swa_o_done = false;
    auto mark = [](int) {};
    auto ensure_swa_unabs_scratch = [](uint32_t, uint32_t) { return true; };
    auto run_mx_bf16 = [&](const Dense& w, const __nv_bfloat16* x, __nv_bfloat16* y, uint32_t rows, bool act_q = false) {
        if (w.id != 7) return true;
        const size_t r0 = (y - local) / D;
        if (rows > 16 && act_q) assert(fp8_rows == rows);      // reads the FP8 copy, x isn't used
        else {
            assert(x == attn + r0 * H * V);                    // reads x
            for (uint32_t r = 0; r < rows; ++r) assert(written[r0 + r] == 1);
        }
        for (uint32_t r = 0; r < rows; ++r) ++projected[r0 + r];
        return true;
    };
    LOOP
    assert(ran_swa_unabs);
    if (!swa_o_done) run_mx_bf16(L.o_proj_dw, d_attn_out_b, d_branch_local_bf16, M, swa_o_act_q);
    for (uint32_t r = 0; r < M; ++r) assert(projected[r] == 1);
}
int main() {
    for (bool fp8 : {true, false})
        for (uint32_t step : {1024u, 2048u})
            for (uint32_t M : {64u, 1024u, 1025u, 2047u, 2048u, 2049u, 2060u, 2064u, 2065u, 2600u, 4096u}) pass(M, step, fp8);
    puts("every row goes through o_proj once, also a last piece of 1 to 16 rows");
}
"""

with tempfile.TemporaryDirectory() as d:
    cpp, exe = Path(d, "t.cpp"), Path(d, "t")
    cpp.write_text(test.replace("LOOP", loop))
    subprocess.run(["g++", "-std=c++17", "-O1", "-g", "-o", exe, cpp], check=True)
    subprocess.run([exe], check=True)

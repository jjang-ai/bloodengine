#!/usr/bin/env python3
"""Host C++20 + CPU reference verification for DS4.1 1x roofline kernels & wiring:
  1. Bit-exact 0-ULP parity of k_ds41_moe_router_topk_m1_grp (M==1) and
     k_ds41_moe_router_topk_group_m16_fast (M=2..16) against k_ds41_moe_router_topk_group_m16
     across E=384/128/137/317/531, ties, NaN/Inf, VL bias masks, and EP slices.
  2. Static wiring invariants for TP=1 NVFP4 prefill shadows, mq64_nvf4 SDPA,
     INT8 control shadows, M==1 router bypass, DSpark W4 default-off, and
     batched JANGHT MoE + Proxy2 LM head dispatch.
"""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

SPARK_DIR = Path(__file__).resolve().parents[1] / "spark"
DS41_SRC = (SPARK_DIR / "spark_ds41.cuh").read_text()
JANGHT_SRC = (SPARK_DIR / "spark_janght.cuh").read_text()
FRONTIER_SRC = (SPARK_DIR / "spark_frontier_ds41.cuh").read_text()
ENGINE_SRC = (SPARK_DIR / "spark_engine.cu").read_text()


def slice_between(src: str, start: str, end: str) -> str:
    i = src.index(start)
    j = src.index(end, i)
    return src[i:j]


ROUTER_FAST_CODE = slice_between(
    DS41_SRC,
    "__device__ __forceinline__ float ds41_sqrt_softplus_f32(",
    "/* Pre-SiLU Clamped-10.0 SwiGLU:",
)
ROUTER_REF_CODE = slice_between(
    JANGHT_SRC,
    "__global__ __launch_bounds__(256, 4) void k_ds41_moe_router_topk_group_m16(",
    "/* ============================================================================\n * 3. Direct-Grid",
)

HARNESS = r"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <thread>
#include <vector>

using std::isfinite;
using std::max;
using std::min;

#define __global__ static
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __ldg(p) (*(p))
#define DS41_PDL_ENTRY()
#define DS41_PDL_TAIL()

constexpr int kNumRoutedExperts = 384;
constexpr int kMoeTopK = 6;
constexpr float kRoutedScale = 1.5f;

static float __int_as_float(int32_t v) {
    float f = 0.0f;
    std::memcpy(&f, &v, sizeof(f));
    return f;
}

struct Dim3 { unsigned x, y, z; };
static Dim3 blockIdx{0, 0, 0};
static thread_local Dim3 threadIdx{0, 0, 0};

static std::unique_ptr<std::barrier<>> g_warp_bar[16];
static std::unique_ptr<std::barrier<>> g_block_bar;
static uint32_t g_shfl_box[512];

static void __syncthreads() { g_block_bar->arrive_and_wait(); }
static void __syncwarp(unsigned = 0xffffffffu) { g_warp_bar[threadIdx.x >> 5]->arrive_and_wait(); }

template <class T>
static T __shfl_xor_sync(unsigned, T v, int delta) {
    const unsigned t = threadIdx.x;
    std::memcpy(&g_shfl_box[t], &v, sizeof(T));
    g_warp_bar[t >> 5]->arrive_and_wait();
    std::memcpy(&v, &g_shfl_box[t ^ static_cast<unsigned>(delta)], sizeof(T));
    g_warp_bar[t >> 5]->arrive_and_wait();
    return v;
}

template <class T>
static T __shfl_sync(unsigned, T v, int src_lane) {
    const unsigned t = threadIdx.x;
    const unsigned base = t & ~31u;
    std::memcpy(&g_shfl_box[t], &v, sizeof(T));
    g_warp_bar[t >> 5]->arrive_and_wait();
    std::memcpy(&v, &g_shfl_box[base + static_cast<unsigned>(src_lane)], sizeof(T));
    g_warp_bar[t >> 5]->arrive_and_wait();
    return v;
}

static int32_t atomicAdd(int32_t* addr, int32_t val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_SEQ_CST);
}

template <class Fn>
static void launch_1cta(int nthreads, Fn fn) {
    for (int w = 0; w < nthreads / 32; ++w) {
        g_warp_bar[w] = std::make_unique<std::barrier<>>(32);
    }
    g_block_bar = std::make_unique<std::barrier<>>(nthreads);
    blockIdx = {0, 0, 0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&, t] {
            threadIdx = {static_cast<unsigned>(t), 0, 0};
            fn();
        });
    }
    for (auto& th : pool) th.join();
}
"""

MAIN = r"""
struct GroupSet {
    std::map<int, std::vector<int>> by_exp;
};

static GroupSet decode_groups(const int32_t* ge, const int32_t* gc, const int32_t* gs, int ng) {
    GroupSet out;
    for (int g = 0; g < ng; ++g) {
        int e = ge[g];
        int c = gc[g];
        if (c <= 0 || c > 16) {
            std::fprintf(stderr, "invalid group cnt=%d at g=%d\n", c, g);
            std::exit(2);
        }
        auto& vec = out.by_exp[e];
        for (int i = 0; i < c; ++i) vec.push_back(gs[g * 16 + i]);
    }
    for (auto& kv : out.by_exp) std::sort(kv.second.begin(), kv.second.end());
    return out;
}

static bool same_groups(const GroupSet& a, const GroupSet& b) {
    return a.by_exp == b.by_exp;
}

static void check_m1_case(const char* name, int E, int top_k, int ep_start, int ep_end,
                          const std::vector<float>& logits, const std::vector<float>& bias,
                          const std::vector<float>& bias_vl, uint8_t is_img) {
    std::vector<int32_t> id_ref(top_k, -9), id_got(top_k, -9);
    std::vector<float>   wt_ref(top_k, -9.f), wt_got(top_k, -9.f);
    std::vector<int32_t> ge_ref(top_k, -1), gc_ref(top_k, -1), gs_ref(top_k * 16, -1);
    std::vector<int32_t> ge_got(top_k, -1), gc_got(top_k, -1), gs_got(top_k * 16, -1);
    int32_t ng_ref = -1, ng_got = -1;
    int32_t ctr_ref[4] = {7, 7, 7, 7}, ctr_got[4] = {7, 7, 7, 7};

    const float* bp = bias.empty() ? nullptr : bias.data();
    const float* vp = bias_vl.empty() ? nullptr : bias_vl.data();

    if (ep_end - ep_start <= kNumRoutedExperts) {
        launch_1cta(256, [&] {
            k_ds41_moe_router_topk_group_m16(
                logits.data(), bp, vp, &is_img,
                id_ref.data(), wt_ref.data(), ge_ref.data(), gc_ref.data(), gs_ref.data(),
                &ng_ref, ctr_ref, 1, E, top_k, kRoutedScale, ep_start, ep_end);
        });
    } else {
        launch_1cta(128, [&] {
            k_ds41_moe_router_topk(
                logits.data(), bp, vp, &is_img,
                id_ref.data(), wt_ref.data(), 1, E, top_k, kRoutedScale);
        });
        ng_ref = 0;
        for (int k = 0; k < top_k; ++k) {
            if (id_ref[k] >= ep_start && id_ref[k] < ep_end) {
                ge_ref[ng_ref] = id_ref[k] - ep_start;
                gc_ref[ng_ref] = 1;
                gs_ref[ng_ref * 16] = k;
                ++ng_ref;
            }
        }
        ctr_ref[0] = ctr_ref[1] = 0;
    }

    launch_1cta(256, [&] {
        k_ds41_moe_router_topk_m1_grp(
            logits.data(), bp, vp, &is_img,
            id_got.data(), wt_got.data(), ge_got.data(), gc_got.data(), gs_got.data(),
            &ng_got, ctr_got, E, top_k, kRoutedScale, ep_start, ep_end);
    });

    if (std::memcmp(id_ref.data(), id_got.data(), static_cast<size_t>(top_k) * sizeof(int32_t)) != 0 ||
        std::memcmp(wt_ref.data(), wt_got.data(), static_cast<size_t>(top_k) * sizeof(float)) != 0 ||
        ng_ref != ng_got || ctr_got[0] != 0 || ctr_got[1] != 0 ||
        !same_groups(decode_groups(ge_ref.data(), gc_ref.data(), gs_ref.data(), ng_ref),
                     decode_groups(ge_got.data(), gc_got.data(), gs_got.data(), ng_got))) {
        std::fprintf(stderr, "FAIL M1 case %s (E=%d top_k=%d ng=%d/%d)\n", name, E, top_k, ng_got, ng_ref);
        for (int k = 0; k < top_k; ++k) {
            std::fprintf(stderr, "  k=%d ref=(%d, %.9g) got=(%d, %.9g)\n", k, id_ref[k], wt_ref[k], id_got[k], wt_got[k]);
        }
        std::exit(1);
    }
}

static void check_m16_case(const char* name, int M, int E, int top_k, int ep_start, int ep_end,
                           const std::vector<float>& logits, const std::vector<float>& bias,
                           const std::vector<float>& bias_vl, const std::vector<uint8_t>& is_img) {
    const int routes = M * top_k;
    std::vector<int32_t> id_ref(routes, -9), id_got(routes, -9);
    std::vector<float>   wt_ref(routes, -9.f), wt_got(routes, -9.f);
    std::vector<int32_t> ge_ref(routes, -1), gc_ref(routes, -1), gs_ref(routes * 16, -1);
    std::vector<int32_t> ge_got(routes, -1), gc_got(routes, -1), gs_got(routes * 16, -1);
    int32_t ng_ref = -1, ng_got = -1;
    int32_t ctr_ref[4] = {9, 9, 9, 9}, ctr_got[4] = {9, 9, 9, 9};

    const float* bp = bias.empty() ? nullptr : bias.data();
    const float* vp = bias_vl.empty() ? nullptr : bias_vl.data();
    const uint8_t* ip = is_img.empty() ? nullptr : is_img.data();

    launch_1cta(256, [&] {
        k_ds41_moe_router_topk_group_m16(
            logits.data(), bp, vp, ip,
            id_ref.data(), wt_ref.data(), ge_ref.data(), gc_ref.data(), gs_ref.data(),
            &ng_ref, ctr_ref, M, E, top_k, kRoutedScale, ep_start, ep_end);
    });
    launch_1cta(256, [&] {
        k_ds41_moe_router_topk_group_m16_fast(
            logits.data(), bp, vp, ip,
            id_got.data(), wt_got.data(), ge_got.data(), gc_got.data(), gs_got.data(),
            &ng_got, ctr_got, M, E, top_k, kRoutedScale, ep_start, ep_end);
    });

    if (std::memcmp(id_ref.data(), id_got.data(), static_cast<size_t>(routes) * sizeof(int32_t)) != 0 ||
        std::memcmp(wt_ref.data(), wt_got.data(), static_cast<size_t>(routes) * sizeof(float)) != 0 ||
        ng_ref != ng_got || ctr_got[0] != 0 || ctr_got[1] != 0 ||
        !same_groups(decode_groups(ge_ref.data(), gc_ref.data(), gs_ref.data(), ng_ref),
                     decode_groups(ge_got.data(), gc_got.data(), gs_got.data(), ng_got))) {
        std::fprintf(stderr, "FAIL M16 case %s (M=%d E=%d top_k=%d ng=%d/%d)\n", name, M, E, top_k, ng_got, ng_ref);
        std::exit(1);
    }
}

int main() {
    std::srand(42);
    auto make_vec = [](int n, float scale) {
        std::vector<float> v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) v[i] = (std::rand() / float(RAND_MAX) * 2.0f - 1.0f) * scale;
        return v;
    };

    /* 1. Standard DS4.1 E=384, DSpark E=128, odd E=137, 317, and >512 fallback E=531 */
    check_m1_case("ds41_384",     384, 6, 0,   384, make_vec(384, 4.f), make_vec(384, 0.2f), {}, 0);
    check_m1_case("ds41_384_ep",  384, 6, 96,  192, make_vec(384, 4.f), make_vec(384, 0.2f), make_vec(384, 0.3f), 1);
    check_m1_case("dspark_128",   128, 3, 0,   128, make_vec(128, 5.f), make_vec(128, 0.1f), {}, 0);
    check_m1_case("odd_137",      137, 5, 17,  109, make_vec(137, 3.f), make_vec(137, 0.2f), {}, 0);
    check_m1_case("odd_317",      317, 6, 0,   317, make_vec(317, 3.f), {}, {}, 0);
    check_m1_case("gt512_531",    531, 6, 100, 400, make_vec(531, 3.f), make_vec(531, 0.1f), {}, 0);

    /* 2. Exact ties & NaN / Inf edge cases for M==1 and M=2..16 */
    {
        std::vector<float> ties(384, 1.25f);
        ties[7] = std::numeric_limits<float>::quiet_NaN();
        ties[19] = std::numeric_limits<float>::infinity();
        ties[300] = -std::numeric_limits<float>::infinity();
        ties[255] = 2.5f;
        ties[311] = 2.5f;
        check_m1_case("ties_nan_inf_m1", 384, 6, 0, 384, ties, {}, {}, 0);

        std::vector<float> m_logits(13 * 384);
        for (int r = 0; r < 13; ++r) {
            auto row = (r == 5) ? ties : make_vec(384, 4.f);
            std::memcpy(m_logits.data() + static_cast<size_t>(r) * 384, row.data(), 384 * sizeof(float));
        }
        std::vector<uint8_t> img_mask(13, 0);
        img_mask[2] = 1; img_mask[9] = 1; img_mask[12] = 1;
        check_m16_case("ds41_m13_vl_nan", 13, 384, 6, 0, 384, m_logits, make_vec(384, 0.2f), make_vec(384, 0.25f), img_mask);
        check_m16_case("ds41_m16_ep",     16, 384, 6, 192, 384, make_vec(16 * 384, 4.f), make_vec(384, 0.15f), {}, {});
        check_m16_case("dspark_m5",        5, 128, 3, 0, 128, make_vec(5 * 128, 4.f), make_vec(128, 0.1f), {}, {});
        check_m16_case("odd_m7_e317",      7, 317, 6, 31, 289, make_vec(7 * 317, 4.f), {}, {}, {});
    }

    std::printf("spark_ds41_roofline_test: ALL 0-ULP ROUTER CASES PASS\n");
    return 0;
}
"""

with TemporaryDirectory() as tmp:
    cpp = Path(tmp) / "test_router.cpp"
    cpp.write_text(HARNESS + ROUTER_FAST_CODE + "\n" + ROUTER_REF_CODE + "\n" + MAIN)
    exe = Path(tmp) / "test_router"
    subprocess.run(
        ["c++", "-std=c++20", "-O2", "-pthread", "-Wno-unknown-pragmas", str(cpp), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe)], check=True)

# Static wiring invariants for Wave 30B-1x
load_fn = slice_between(FRONTIER_SRC, "bool load(be_engine* e,", "bool load_ds41j(")
assert "build_pf_nvfp4_shadows(e, tot_bytes);" in load_fn, "load() must wire build_pf_nvfp4_shadows()"
assert "build_ctrl_i8_shadows(e, tot_bytes);" in load_fn, "load() must wire build_ctrl_i8_shadows()"
assert "ds41_autotune_cublaslt_nvfp4" in load_fn, "load() must autotune NVFP4 shapes"
assert "ensure_scratch(pre_m)" in load_fn and "cudaMemsetAsync(d_h4," in load_fn, \
    "load() must pre-allocate and pre-touch prefill scratch slabs"

engram_fn = slice_between(FRONTIER_SRC, "bool emit_engram_gpu(", "void emit_ctrl_proj(")
assert "el.nv4_wkv.w != nullptr" in engram_fn and "ds41_cublaslt_nvfp4(" in engram_fn, \
    "emit_engram_gpu() must wire NVFP4 shadow for wkv prefill"

emit_layer_fn = slice_between(FRONTIER_SRC, "bool emit_layer(", "bool emit_dp_engram_gpu(")
assert "k_ds41_kv_joint_swa_comp_sdpa_mq64_nvf4" in emit_layer_fn, "TP=1 emit_layer() must wire mq64_nvf4 SDPA"
assert "k_ds41_moe_router_topk_m1_grp" in emit_layer_fn, "emit_layer() must bypass 1-CTA m16 router when M==1"
assert "k_ds41_moe_router_topk_group_m16_fast" in emit_layer_fn, "emit_layer() must use SMEM-cached m16 router for M=2..16"

build_w4_fn = slice_between(FRONTIER_SRC, "void build_dense_w4(", "void build_dense_bf12_shadows(")
assert 'ds41_parse_bool_env("BE_DS41_DSPARK_W4", false)' in build_w4_fn, \
    "BE_DS41_DSPARK_W4 must default to false to preserve DSpark acceptance under BE_DS41_DENSE_W4=1"

batch_fn = slice_between(FRONTIER_SRC, "bool forward_batched_decode_slots(", "void dsp_reset_adaptive()")
assert "ensure_jmoe_scratch(alloc_m)" in batch_fn, "forward_batched_decode_slots() must ensure_jmoe_scratch"
assert "L.fast_janght_moe && B <= 16u" in batch_fn, "forward_batched_decode_slots() must wire fast JANGHT MoE"

assert "e->ds41_rt->run_lm_head_argmax(" in ENGINE_SRC, \
    "spark_engine.cu multi-slot greedy decode must dispatch DS4.1 Proxy2 LM head"

print("spark_ds41_roofline_test: ALL WIRING INVARIANTS PASS")

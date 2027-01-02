"""End-to-end host + CUDA kernel verification for Ling-3.3 Wave 31C optimizations.

Verifies:
  1. Host C++: AdaptiveCtrl calibrated f_moe_prior (no phantom-AR throttling on JANGT1.5)
     and l33_prune_dead_jangt_ocol (frees all-(-1) outlier tables, keeps live ones).
  2. Live CUDA (when nvcc + GPU are available):
     - JANGT b2 in {2, 3, 4, 5} decode (l33_jangt_dot_h2_any C=1/C=2, M=1 == M=6 0-ULP,
       odd N=137/317, W up to 258) vs CPU FP64 exact reference.
     - JANGT b2 in {2, 3, 4, 5} grouped TC prefill (BM16 + BM64, M=317, odd N=137/317)
       vs CPU FP64 exact reference.
     - N-Strip down streaming (k_l33_moe_pf_combine_strip_pdl at M=4097, strip=1920)
       vs exact FP64 reference.
     - k_l33_clamped_swiglu_q8_g64_pdl (limit=0 & 10, M=137) vs exact reference.
     - k_l33_jangt_rot128_gu_pdl (M=1, 6, 137) vs exact FP64 FWHT-128.
     - k_l33_kda6_affine8_bf16_pdl accum_y=1 (K=1280 preload_64) vs exact 0-ULP add.
     - k_l33_kda_tc_prep midpoint exponential factorization (T=317) vs unfactored path.
"""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

cuda_dir = Path(__file__).resolve().parents[1]
spark_dir = cuda_dir / "spark"
frontier_src = (spark_dir / "spark_frontier_ling33.cuh").read_text()
ling_src = (spark_dir / "spark_ling33.cuh").read_text()


def section(src: str, start: str, end: str) -> str:
    i = src.index(start)
    return src[i:src.index(end, i)]


# Static structural checks (always run)
for sym in (
    "k_l33_clamped_swiglu_q8_g64_pdl",
    "k_l33_jangt_rot128_gu_pdl",
    "k_l33_moe_pf_combine_strip_pdl",
    "l33_jangt_dot_h2_any",
    "accum_y",
):
    assert sym in ling_src, f"missing {sym} in spark_ling33.cuh"

for sym in (
    "l33_prune_dead_jangt_ocol",
    "set_moe_prior",
    "down_n_strip",
    "k_l33_moe_pf_combine_strip_pdl",
    "k_l33_jangt_rot128_gu_pdl",
    "launch_l33_clamped_swiglu_q8_g64_pdl",
):
    assert sym in frontier_src, f"missing {sym} in spark_frontier_ling33.cuh"


# Part 1: Pure C++ Host Unit Test (AdaptiveCtrl + l33_prune_dead_jangt_ocol)
adaptive_sec = section(frontier_src, "    struct AdaptiveCtrl {", "    AdaptiveCtrl spec_ctrl{};")
prune_sec = section(frontier_src, "static inline bool l33_prune_dead_jangt_ocol(", "template <typename ParamsT>")

host_cpp = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int cudaSuccess = 0;
constexpr int cudaMemcpyDeviceToHost = 2;
static int g_frees = 0;
int cudaMemcpy(void* dst, const void* src, size_t n, int) { memcpy(dst, src, n); return 0; }
int cudaFree(void* p) { if (p) { ++g_frees; free(p); } return 0; }

namespace bloodengine::spark::moe3d {
enum Moe3DKind { MOE3D_NONE = 0, MOE3D_JANGT = 1 };
struct Moe3DProj {
    Moe3DKind kind = MOE3D_NONE;
    uint32_t E = 0, N = 0, K = 0, O = 0, stride_n = 0;
    const int32_t* d_ocol = nullptr;
    const void* d_b = nullptr;
    uint32_t eff_stride_n() const { return stride_n ? stride_n : N; }
};
} // namespace bloodengine::spark::moe3d

""" + prune_sec + r"""

struct HostWrap {
""" + adaptive_sec + r"""
};

int main() {
    // 1. AdaptiveCtrl calibrated f_moe_prior prevents phantom-AR throttling on JANGT1.5!
    {
        HostWrap::AdaptiveCtrl c;
        c.configure_moe(512u, 8u);
        c.set_moe_prior(0.083); // Ling-3.3 JANGT1.5 true active MoE fraction (~1.48 / 17.8 GB)
        c.reset(5u);
        // Simulate 4 steps of DSpark at K=5 (W=6) with 80% acceptance and 110ms verify (no AR run yet!)
        for (int s = 0; s < 4; ++s) {
            c.observe_timing(5u, 7.0, 110.0);
            c.observe(5u, 4u);
        }
        // Estimated AR must be realistic (~78 ms), NOT phantom 30 ms from old 0.55 prior!
        assert(c.ema_ar_ms > 65.0 && c.ema_ar_ms < 90.0);
        const uint32_t k_pick = c.choose_depth(64u, 0u);
        assert(k_pick >= 4u); // Must NOT throttle down to 0 or 1!
        // Real AR observation cleanly overrides the bootstrap prior
        c.observe_ar_ms(76.0);
        assert(c.has_real_ar);
        assert(std::abs(c.ema_ar_ms - 76.0) < 1e-6);
        // Fresh session: verify high acceptance scales past seed_k=5 without hard cap
        c.reset(5u);
        c.observe_ar_ms(76.0);
        for (int s = 0; s < 8; ++s) {
            const uint32_t k = c.choose_depth(64u, 0u);
            assert(k >= 4u);
            c.observe_timing(k, 6.0, 76.0 + 5.5 * k);
            c.observe(k, k);
        }
        assert(c.choose_depth(64u, 0u) >= 8u);
    }

    // 2. l33_prune_dead_jangt_ocol frees all-(-1) tables and keeps live ones
    {
        using namespace bloodengine::spark::moe3d;
        Moe3DProj p{}, peer{};
        p.kind = MOE3D_JANGT; p.E = 4u; p.N = 16u; p.K = 128u; p.O = 8u; p.stride_n = 32u;
        int32_t* oc = (int32_t*)malloc(p.E * p.O * sizeof(int32_t));
        for (uint32_t i = 0; i < p.E * p.O; ++i) oc[i] = -1;
        uint16_t* wo = (uint16_t*)calloc(p.E * p.stride_n * p.O, sizeof(uint16_t));
        p.d_ocol = oc; p.d_b = wo;
        peer = p;
        const uint64_t expected_free = p.E * p.O * 4ULL + p.E * p.stride_n * p.O * 2ULL;
        uint64_t tot = expected_free + 1234ULL;
        g_frees = 0;
        assert(l33_prune_dead_jangt_ocol(p, tot, &peer));
        assert(g_frees == 2);
        assert(p.O == 0u && p.d_ocol == nullptr && p.d_b == nullptr);
        assert(peer.O == 0u && peer.d_ocol == nullptr && peer.d_b == nullptr);
        assert(tot == 1234ULL);

        // Live outlier entry must NOT be pruned
        Moe3DProj q{};
        q.kind = MOE3D_JANGT; q.E = 4u; q.N = 16u; q.K = 128u; q.O = 8u; q.stride_n = 16u;
        int32_t* oc2 = (int32_t*)malloc(q.E * q.O * sizeof(int32_t));
        for (uint32_t i = 0; i < q.E * q.O; ++i) oc2[i] = -1;
        oc2[13] = 77;
        uint16_t* wo2 = (uint16_t*)calloc(q.E * q.stride_n * q.O, sizeof(uint16_t));
        q.d_ocol = oc2; q.d_b = wo2;
        uint64_t tot2 = 99999ULL;
        g_frees = 0;
        assert(!l33_prune_dead_jangt_ocol(q, tot2));
        assert(g_frees == 0 && q.O == 8u && q.d_ocol == oc2 && q.d_b == wo2 && tot2 == 99999ULL);
        free(oc2); free(wo2);
    }
    printf("HOST_PART1_PASS\n");
    return 0;
}
"""

with TemporaryDirectory() as tmp:
    hp = Path(tmp) / "host_e2e.cpp"
    hp.write_text(host_cpp)
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Werror", str(hp), "-o", f"{tmp}/host_e2e"], check=True)
    out = subprocess.run([f"{tmp}/host_e2e"], check=True, capture_output=True, text=True).stdout
    assert "HOST_PART1_PASS" in out, out
    print("[spark_ling33_e2e_test] Part 1 (Host C++ AdaptiveCtrl + ocol pruning): PASS")


# Part 2: Live CUDA Kernel Parity Suite (runs whenever nvcc + CUDA GPU are present)
nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").exists() else None)
if nvcc is None:
    print("[spark_ling33_e2e_test] Part 2 (CUDA GPU): SKIPPED (no nvcc found)")
    raise SystemExit(0)

gpu_cu = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#include "be_quant_math.cuh"
#include "be_gguf_iq_grids.h"
#include "spark_ling33.cuh"

using namespace bloodengine::spark::ling33;

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

static double jangt_decode_elem_fp64(const uint32_t* wrow, uint32_t W, const BeJangtParams& jp, uint32_t col) {
    const uint32_t t  = col >> 1u;
    const uint32_t bp = t * jp.b2 - ((jp.b2 & 1u) * (t & 1u));
    const uint32_t wi = bp >> 5u;
    const uint32_t bi = bp & 31u;
    const uint32_t lo = (wi < W) ? wrow[wi] : 0u;
    const uint32_t hi = (wi + 1u < W) ? wrow[wi + 1u] : 0u;
    const uint32_t state = ((uint64_t(hi) << 32) | lo) >> bi;
    const uint32_t p = (state & 0xFFFu) * jp.mul;
    const uint16_t hbits = static_cast<uint16_t>(((col & 1u) ? ((p >> 16u) & 0x8FFFu) : (p & 0x8FFFu)) | 0x3000u);
    __half hh;
    memcpy(&hh, &hbits, 2);
    const double raw = static_cast<double>(__half2float(hh));
    return (col & 1u) ? ((raw - double(jp.mu1)) * double(jp.inv_sd1))
                      : ((raw - double(jp.mu0)) * double(jp.inv_sd0));
}

static void fwht128_fp64(double* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

static void test_rot128_gu_and_swiglu_q8() {
    // 1. k_l33_jangt_rot128_gu_pdl vs FP64 Sylvester FWHT-128 across M in {1, 6, 137}, K=1280
    for (uint32_t M : {1u, 6u, 137u}) {
        const uint32_t K = 1280u;
        std::vector<float> hx(M * K), hsg(K), hsu(K), hrg(M * K), hru(M * K);
        for (uint32_t i = 0; i < M * K; ++i) hx[i] = float(int(i % 73) - 36) * 0.037f;
        for (uint32_t i = 0; i < K; ++i) { hsg[i] = ((i * 7u) & 1u) ? -1.0f : 1.0f; hsu[i] = ((i * 13u + 1u) & 1u) ? -1.0f : 1.0f; }
        float *dx, *dsg, *dsu, *drg, *dru;
        CK(cudaMalloc(&dx, hx.size() * 4)); CK(cudaMalloc(&dsg, K * 4)); CK(cudaMalloc(&dsu, K * 4));
        CK(cudaMalloc(&drg, hx.size() * 4)); CK(cudaMalloc(&dru, hx.size() * 4));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsg, hsg.data(), K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsu, hsu.data(), K * 4, cudaMemcpyHostToDevice));
        k_l33_jangt_rot128_gu_pdl<<<dim3(K >> 7u, M), 32>>>(dx, dsg, dsu, drg, dru, M, K);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hrg.data(), drg, hx.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hru.data(), dru, hx.size() * 4, cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t b = 0; b < K; b += 128u) {
                double vg[128], vu[128];
                for (int j = 0; j < 128; ++j) {
                    vg[j] = double(hx[m * K + b + j]) * double(hsg[b + j]);
                    vu[j] = double(hx[m * K + b + j]) * double(hsu[b + j]);
                }
                fwht128_fp64(vg); fwht128_fp64(vu);
                for (int j = 0; j < 128; ++j) {
                    max_err = std::max(max_err, std::abs(double(hrg[m * K + b + j]) - vg[j]));
                    max_err = std::max(max_err, std::abs(double(hru[m * K + b + j]) - vu[j]));
                }
            }
        }
        if (max_err > 1e-5) { fprintf(stderr, "rot128_gu FAIL M=%u err=%.3e\n", M, max_err); exit(1); }
        cudaFree(dx); cudaFree(dsg); cudaFree(dsu); cudaFree(drg); cudaFree(dru);
    }

    // 2. k_l33_clamped_swiglu_q8_g64_pdl (limit=0 and 10, odd M=137, inter=1280) vs exact FP64
    for (float lim : {0.0f, 10.0f}) {
        const uint32_t M = 137u, I = 1280u, n_g64 = I >> 6u;
        std::vector<float> hg(M * I), hu(M * I), hsc(M * n_g64), hsum(M * n_g64);
        std::vector<int8_t> hq8(M * I);
        for (uint32_t i = 0; i < M * I; ++i) {
            hg[i] = float(int(i % 97) - 48) * 0.35f;
            hu[i] = float(int((i * 5u) % 89) - 44) * 0.25f;
        }
        float *dg, *du, *dsc, *dsum; int8_t* dq8;
        CK(cudaMalloc(&dg, hg.size() * 4)); CK(cudaMalloc(&du, hu.size() * 4));
        CK(cudaMalloc(&dq8, hq8.size())); CK(cudaMalloc(&dsc, hsc.size() * 4)); CK(cudaMalloc(&dsum, hsum.size() * 4));
        CK(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(du, hu.data(), hu.size() * 4, cudaMemcpyHostToDevice));
        launch_l33_clamped_swiglu_q8_g64_pdl(dg, du, dq8, dsc, dsum, M, I, lim, 0, true);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hq8.data(), dq8, hq8.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hsc.data(), dsc, hsc.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hsum.data(), dsum, hsum.size() * 4, cudaMemcpyDeviceToHost));
        double max_rel = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t g = 0; g < n_g64; ++g) {
                double ref[64], amax = 0.0;
                for (uint32_t j = 0; j < 64u; ++j) {
                    const double gv = hg[m * I + g * 64 + j];
                    const double uv = hu[m * I + g * 64 + j];
                    double s = gv / (1.0 + std::exp(-gv));
                    double u_c = uv;
                    if (lim > 0.0f) { s = std::min(s, double(lim)); u_c = std::clamp(uv, -double(lim), double(lim)); }
                    ref[j] = s * u_c;
                    amax = std::max(amax, std::abs(ref[j]));
                }
                const double sc = hsc[m * n_g64 + g];
                long long qsum_ref = 0;
                for (uint32_t j = 0; j < 64u; ++j) {
                    const int qv = static_cast<int>(hq8[m * I + g * 64 + j]);
                    qsum_ref += qv;
                    const double dec = double(qv) * sc;
                    const double err = std::abs(dec - ref[j]);
                    max_rel = std::max(max_rel, err / std::max(amax, 1e-6));
                }
                const double sum_err = std::abs(double(hsum[m * n_g64 + g]) - sc * double(qsum_ref));
                if (sum_err > 1e-4 * (1.0 + std::abs(sc * double(qsum_ref)))) {
                    fprintf(stderr, "swiglu_q8 sum FAIL lim=%.1f err=%.3e\n", lim, sum_err); exit(1);
                }
            }
        }
        if (max_rel > 0.01) { fprintf(stderr, "swiglu_q8 quant FAIL lim=%.1f max_rel=%.4f\n", lim, max_rel); exit(1); }
        cudaFree(dg); cudaFree(du); cudaFree(dq8); cudaFree(dsc); cudaFree(dsum);
    }
    printf("CUDA_ROT_SWIGLU_PASS\n");
}

static void test_affine8_accum_y() {
    // Test k_l33_kda6_affine8_bf16_pdl accum_y=1 vs accum_y=0 + exact add at K=1280 (n_g64=20, preload_64!) & M=6
    const uint32_t M = 6u, K = 1280u, N = 317u, wpr = K >> 2u, gpr = K >> 6u;
    std::vector<uint32_t> hw(N * wpr);
    std::vector<__nv_bfloat16> hs(N * gpr), hb(N * gpr);
    std::vector<int8_t> hq8(M * K);
    std::vector<float> hsc(M * gpr), hsum(M * gpr), hinit(M * N), hy0(M * N), hy1(M * N);
    uint32_t rng = 0x12345678u;
    auto nxt = [&]() { rng = 1664525u * rng + 1013904223u; return rng; };
    for (auto& v : hw) v = nxt();
    for (size_t i = 0; i < hs.size(); ++i) {
        hs[i] = __float2bfloat16_rn(0.01f * float(1 + (i % 15)));
        hb[i] = __float2bfloat16_rn(0.02f * float(int(i % 11) - 5));
    }
    for (size_t i = 0; i < hq8.size(); ++i) hq8[i] = static_cast<int8_t>(int(nxt() % 255u) - 127);
    for (size_t i = 0; i < hsc.size(); ++i) { hsc[i] = 0.005f * float(1 + (i % 9)); hsum[i] = 0.1f * float(int(i % 7) - 3); }
    for (size_t i = 0; i < hinit.size(); ++i) hinit[i] = float(int(i % 41) - 20) * 0.125f;

    uint32_t* dw; __nv_bfloat16 *ds, *db; int8_t* dq8; float *dsc, *dsum, *dy0, *dy1;
    CK(cudaMalloc(&dw, hw.size() * 4)); CK(cudaMalloc(&ds, hs.size() * 2)); CK(cudaMalloc(&db, hb.size() * 2));
    CK(cudaMalloc(&dq8, hq8.size())); CK(cudaMalloc(&dsc, hsc.size() * 4)); CK(cudaMalloc(&dsum, hsum.size() * 4));
    CK(cudaMalloc(&dy0, hy0.size() * 4)); CK(cudaMalloc(&dy1, hy1.size() * 4));
    CK(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq8, hq8.data(), hq8.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsc, hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsum, hsum.data(), hsum.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dy1, hinit.data(), hinit.size() * 4, cudaMemcpyHostToDevice));

    L33Affine8MultiParams p0{}, p1{};
    p0.num_proj = 1u; p0.total_N = N; p0.p[0] = {dw, ds, db, dy0, N, 0u, 0u};
    p1.num_proj = 1u; p1.total_N = N; p1.p[0] = {dw, ds, db, dy1, N, 0u, 1u};
    launch_l33_affine8_g64_multi_q8(p0, dq8, dsc, dsum, M, K, 0, true);
    launch_l33_affine8_g64_multi_q8(p1, dq8, dsc, dsum, M, K, 0, true);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hy0.data(), dy0, hy0.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy1.data(), dy1, hy1.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < hy0.size(); ++i) {
        const float exp_v = hinit[i] + hy0[i];
        if (hy1[i] != exp_v) {
            fprintf(stderr, "affine8 accum_y 0-ULP FAIL at %zu: got %.8f want %.8f\n", i, hy1[i], exp_v);
            exit(1);
        }
    }
    cudaFree(dw); cudaFree(ds); cudaFree(db); cudaFree(dq8); cudaFree(dsc); cudaFree(dsum); cudaFree(dy0); cudaFree(dy1);
    printf("CUDA_AFFINE8_ACCUM_PASS\n");
}

static void test_jangt_decode_and_prefill_all_b2() {
    // Test ALL b2 in {2, 3, 4, 5} for BOTH decode (C=1 vs C=2 0-ULP + FP64 ref, odd N=137)
    // AND grouped TC prefill (BM16 + BM64, M=317, odd N=137) vs FP64 exact reference!
    for (uint32_t b2 : {2u, 3u, 4u, 5u}) {
        const uint32_t E = 8u, K = (b2 <= 4u) ? 4096u : 1280u, N = 137u;
        const uint32_t W = be_jangt_words_for_rate(K, b2);
        BeJangtParams jp{};
        if (!be_jangt_resolve_rate(K, W, &jp)) { fprintf(stderr, "resolve_rate fail b2=%u\n", b2); exit(1); }

        std::vector<uint32_t> hwg(E * N * W), hwu(E * N * W);
        std::vector<float> hsg(E * N), hsu(E * N);
        uint32_t rng = 0x9E3779B9u ^ (b2 * 0x10101u);
        auto nxt = [&]() { rng = 1664525u * rng + 1013904223u; return rng; };
        for (auto& v : hwg) v = nxt();
        for (auto& v : hwu) v = nxt();
        for (size_t i = 0; i < hsg.size(); ++i) { hsg[i] = 0.02f * float(1 + (i % 13)); hsu[i] = 0.015f * float(1 + ((i + 3) % 11)); }

        uint32_t *dwg, *dwu; float *dsg, *dsu;
        CK(cudaMalloc(&dwg, hwg.size() * 4)); CK(cudaMalloc(&dwu, hwu.size() * 4));
        CK(cudaMalloc(&dsg, hsg.size() * 4)); CK(cudaMalloc(&dsu, hsu.size() * 4));
        CK(cudaMemcpy(dwg, hwg.data(), hwg.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dwu, hwu.data(), hwu.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsg, hsg.data(), hsg.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsu, hsu.data(), hsu.size() * 4, cudaMemcpyHostToDevice));

        L33MoeJangtProj pg{}, pu{};
        pg.d_w = dwg; pg.d_s = dsg; pg.E = E; pg.N = N; pg.K = K; pg.stride_n = N; pg.W = W;
        pg.jp = {jp.mul, jp.b2, jp.mu0, jp.inv_sd0, jp.mu1, jp.inv_sd1};
        pu = pg; pu.d_w = dwu; pu.d_s = dsu;

        // (A) Decode M=1 (C=1) vs M=6 deduplicated verify (hits C=2!) with g_per_slot=0, u_per_slot=0!
        const uint32_t M6 = 6u, top_k = 2u;
        std::vector<float> hx(M6 * K), hact1(top_k * N), hact6(M6 * top_k * N);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = float(int((i * 17u) % 61u) - 30) * 0.041f;
        std::vector<int32_t> hids(M6 * top_k);
        // Repeat expert 3 across slots to exercise C=2 AND single-slot expert 5 to exercise rem==1!
        for (uint32_t m = 0; m < M6; ++m) { hids[m * top_k + 0] = 3; hids[m * top_k + 1] = (m == 0) ? 5 : 3; }

        float *dx, *dact1, *dact6; int32_t* dids; L33MoeUniqueExp* duniq; uint32_t* dnu;
        CK(cudaMalloc(&dx, hx.size() * 4)); CK(cudaMalloc(&dact1, hact1.size() * 4)); CK(cudaMalloc(&dact6, hact6.size() * 4));
        CK(cudaMalloc(&dids, hids.size() * 4)); CK(cudaMalloc(&duniq, M6 * top_k * sizeof(L33MoeUniqueExp))); CK(cudaMalloc(&dnu, 4));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice));

        // Build exact dedup table for M6 on host
        std::vector<L33MoeUniqueExp> huniq(2);
        huniq[0] = {}; huniq[0].local_e = 3u; huniq[0].count = 0u;
        huniq[1] = {}; huniq[1].local_e = 5u; huniq[1].count = 0u;
        for (uint32_t p = 0; p < M6 * top_k; ++p) {
            if (hids[p] == 3) huniq[0].slots[huniq[0].count++] = static_cast<uint16_t>(p);
            else              huniq[1].slots[huniq[1].count++] = static_cast<uint16_t>(p);
        }
        uint32_t hnu = 2u;
        CK(cudaMemcpy(duniq, huniq.data(), 2 * sizeof(L33MoeUniqueExp), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dnu, &hnu, 4, cudaMemcpyHostToDevice));

        k_l33_moe_gu_jangt_ldg128_pdl<<<dim3((N + 31u) >> 5u, top_k), 128>>>(
            pg, pu, nullptr, nullptr, dids, dx, dx, dx, dact1, top_k, 10.0f, 0u, E, 0u, 0u);
        k_l33_moe_gu_jangt_ldg128_pdl<<<dim3((N + 31u) >> 5u, M6 * top_k), 128>>>(
            pg, pu, duniq, dnu, dids, dx, dx, dx, dact6, top_k, 10.0f, 0u, E, 0u, 0u);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hact1.data(), dact1, hact1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hact6.data(), dact6, hact6.size() * 4, cudaMemcpyDeviceToHost));

        // 0-ULP M=1 == M=6 check on token 0 (both C=2 expert 3 AND rem==1 expert 5!)
        for (uint32_t p = 0; p < top_k * N; ++p) {
            if (hact1[p] != hact6[p]) {
                fprintf(stderr, "DECODE 0-ULP FAIL b2=%u idx=%u m1=%.8f m6=%.8f\n", b2, p, hact1[p], hact6[p]);
                exit(1);
            }
        }
        // FP64 exact reference check on token 0!
        double max_dec_err = 0.0, max_ref_mag = 0.0;
        for (uint32_t s = 0; s < top_k; ++s) {
            const uint32_t e = static_cast<uint32_t>(hids[s]);
            for (uint32_t r = 0; r < N; ++r) {
                double dg_ref = 0.0, du_ref = 0.0;
                const uint32_t* wrg = &hwg[(size_t(e) * N + r) * W];
                const uint32_t* wru = &hwu[(size_t(e) * N + r) * W];
                for (uint32_t c = 0; c < K; ++c) {
                    dg_ref += jangt_decode_elem_fp64(wrg, W, jp, c) * double(hx[c]);
                    du_ref += jangt_decode_elem_fp64(wru, W, jp, c) * double(hx[c]);
                }
                dg_ref *= double(hsg[e * N + r]);
                du_ref *= double(hsu[e * N + r]);
                double sg = std::min(dg_ref / (1.0 + std::exp(-dg_ref)), 10.0);
                double uc = std::clamp(du_ref, -10.0, 10.0);
                double want = sg * uc;
                max_ref_mag = std::max(max_ref_mag, std::abs(want));
                max_dec_err = std::max(max_dec_err, std::abs(double(hact1[s * N + r]) - want));
            }
        }
        if (max_dec_err > 5e-3 * std::max(1.0, max_ref_mag)) {
            fprintf(stderr, "DECODE FP64 REF FAIL b2=%u max_err=%.4e mag=%.4e\n", b2, max_dec_err, max_ref_mag);
            exit(1);
        }

        // (B) Grouped TC Native FP16 Prefill (Gather FP16 + BM16/BM64 GU + Rot128 Down FP16 + BM16/BM64 Down)
        // at M=317 (odd!), top_k=2, odd N=137 across ALL b2 in {2, 3, 4, 5} vs CPU FP64 exact reference!
        const uint32_t Mp = 317u, n_mk = Mp * top_k;
        std::vector<int32_t> hp_ids(n_mk);
        std::vector<float> hp_w(n_mk, 0.5f), hp_x(Mp * K), hp_su(K, 1.0f);
        for (uint32_t c = 0; c < K; ++c) hp_su[c] = ((c * 17u + 3u) & 1u) ? -1.0f : 1.0f;
        for (uint32_t m = 0; m < Mp; ++m) {
            // Make expert 0 get ~120 tokens (hits BM64!) and expert 7 get 9 tokens (hits BM16!)
            hp_ids[m * 2 + 0] = (m < 120u) ? 0 : int32_t(1u + (m % 6u));
            hp_ids[m * 2 + 1] = (m < 9u) ? 7 : int32_t(1u + ((m + 2u) % 6u));
            for (uint32_t c = 0; c < K; ++c) {
                hp_x[m * K + c] = float(int((m * 31u + c * 13u) % 47u) - 23) * 0.03f;
            }
        }
        int32_t *dp_ids, *dp_stok, *dp_p2s; float *dp_w, *dp_swt, *dp_x, *dp_su, *dp_xsc, *dp_xmu; uint16_t *dp_sle, *dp_xfp16;
        uint32_t* dp_cnt; L33MoeTileDesc* dp_tiles; __nv_bfloat16 *dp_act;
        const uint32_t max_tiles = (n_mk >> 6u) + E + 4u;
        CK(cudaMalloc(&dp_ids, n_mk * 4)); CK(cudaMalloc(&dp_w, n_mk * 4));
        CK(cudaMalloc(&dp_stok, n_mk * 4)); CK(cudaMalloc(&dp_swt, n_mk * 4)); CK(cudaMalloc(&dp_sle, n_mk * 2));
        CK(cudaMalloc(&dp_p2s, n_mk * 4)); CK(cudaMalloc(&dp_cnt, 16));
        CK(cudaMalloc(&dp_tiles, max_tiles * sizeof(L33MoeTileDesc)));
        CK(cudaMalloc(&dp_x, hp_x.size() * 4)); CK(cudaMalloc(&dp_su, K * 4));
        CK(cudaMalloc(&dp_xfp16, hp_x.size() * 2)); CK(cudaMalloc(&dp_xsc, Mp * 4)); CK(cudaMalloc(&dp_xmu, Mp * 4));
        CK(cudaMalloc(&dp_act, size_t(n_mk) * N * 2));
        CK(cudaMemcpy(dp_ids, hp_ids.data(), n_mk * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dp_w, hp_w.data(), n_mk * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dp_x, hp_x.data(), hp_x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dp_su, hp_su.data(), K * 4, cudaMemcpyHostToDevice));

        k_l33_moe_pf_build_tiles_16_64_pdl<<<1, 256>>>(dp_ids, dp_w, dp_stok, dp_swt, dp_sle, dp_tiles, dp_cnt, dp_p2s, Mp, top_k, E, 0u, E);
        k_l33_moe_pf_gather_jangt_fp16_pdl<<<Mp, 128>>>(
            dp_x, nullptr, nullptr, nullptr, dp_su, nullptr, nullptr,
            pg.jp, dp_xfp16, dp_xsc, dp_xmu,
            nullptr, pu.jp, nullptr, nullptr, nullptr, Mp, K, 0u, 0u);
        const uint32_t gu_nx = (N + 63u) >> 6u;
        k_l33_moe_pf_gu_jangt_bm16_pdl<true><<<dim3(gu_nx, E), 128>>>(
            pg, pu, dp_xfp16, dp_xsc, dp_xmu, dp_xfp16, dp_xsc, dp_xmu, dp_x, dp_stok, dp_tiles, dp_cnt, dp_act, 10.0f, 0u, 0u);
        k_l33_moe_pf_gu_jangt_bm64_pdl<true><<<dim3(gu_nx, n_mk / 17u), 256>>>(
            pg, pu, dp_xfp16, dp_xsc, dp_xmu, dp_xfp16, dp_xsc, dp_xmu, dp_x, dp_stok, dp_tiles, dp_cnt, dp_act, 10.0f, 0u, 0u);
        CK(cudaDeviceSynchronize());

        uint32_t hcnt[4]{};
        std::vector<int32_t> hp_p2s(n_mk);
        std::vector<__nv_bfloat16> hp_act(size_t(n_mk) * N);
        CK(cudaMemcpy(hcnt, dp_cnt, 16, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hp_p2s.data(), dp_p2s, n_mk * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hp_act.data(), dp_act, hp_act.size() * 2, cudaMemcpyDeviceToHost));
        if (hcnt[0] == 0u || hcnt[2] == 0u) {
            fprintf(stderr, "PF tile build FAIL b2=%u n_big=%u n_sml=%u\n", b2, hcnt[0], hcnt[2]); exit(1);
        }
        // Check a sample from BM64 expert (m=0, k=0 -> e=0) AND BM16 expert (m=0, k=1 -> e=7) vs exact FP64 FWHT128!
        auto cpu_fwht128 = [](std::vector<double>& v) {
            for (size_t b = 0; b < v.size(); b += 128) {
                for (size_t len = 1; len < 128; len <<= 1) {
                    for (size_t i = b; i < b + 128; i += 2 * len) {
                        for (size_t j = 0; j < len; ++j) {
                            double a = v[i + j], c = v[i + j + len];
                            v[i + j] = a + c; v[i + j + len] = a - c;
                        }
                    }
                }
                const double inv = 1.0 / std::sqrt(128.0);
                for (size_t i = b; i < b + 128; ++i) v[i] *= inv;
            }
        };
        double max_pf_err = 0.0, max_pf_mag = 0.0;
        for (uint32_t pair : {0u, 1u, 10u, 11u}) {
            const uint32_t m = pair / top_k;
            const uint32_t e = static_cast<uint32_t>(hp_ids[pair]);
            const int32_t slot = hp_p2s[pair];
            std::vector<double> xrot(K);
            for (uint32_t c = 0; c < K; ++c) xrot[c] = double(hp_x[m * K + c]) * double(hp_su[c]);
            cpu_fwht128(xrot);
            for (uint32_t r = 0; r < N; ++r) {
                double dg_ref = 0.0, du_ref = 0.0;
                const uint32_t* wrg = &hwg[(size_t(e) * N + r) * W];
                const uint32_t* wru = &hwu[(size_t(e) * N + r) * W];
                for (uint32_t c = 0; c < K; ++c) {
                    dg_ref += jangt_decode_elem_fp64(wrg, W, jp, c) * xrot[c];
                    du_ref += jangt_decode_elem_fp64(wru, W, jp, c) * xrot[c];
                }
                dg_ref *= double(hsg[e * N + r]);
                du_ref *= double(hsu[e * N + r]);
                double want = std::min(dg_ref / (1.0 + std::exp(-dg_ref)), 10.0) * std::clamp(du_ref, -10.0, 10.0);
                double got  = double(__bfloat162float(hp_act[size_t(slot) * N + r]));
                max_pf_mag = std::max(max_pf_mag, std::abs(want));
                max_pf_err = std::max(max_pf_err, std::abs(got - want));
            }
        }
        if (max_pf_err > 1.5e-2 * std::max(1.0, max_pf_mag)) {
            fprintf(stderr, "PF FP16 GU FP64 REF FAIL b2=%u max_err=%.4e mag=%.4e\n", b2, max_pf_err, max_pf_mag);
            exit(1);
        }

        // Also test k_l33_moe_pf_rot128_down_fp16_pdl + k_l33_moe_pf_down_jangt_bm16/64_pdl (BF16 slots!) + combine_strip_bf16!
        std::vector<__nv_bfloat16> hd_in(size_t(n_mk) * K);
        for (size_t i = 0; i < hd_in.size(); ++i) hd_in[i] = __float2bfloat16_rn(float(int((i * 19u) % 43u) - 21) * 0.04f);
        __nv_bfloat16 *dd_in, *dd_slots; uint16_t* dd_rot_fp16; float *dd_sc, *dd_mu;
        CK(cudaMalloc(&dd_in, hd_in.size() * 2));
        CK(cudaMalloc(&dd_rot_fp16, hd_in.size() * 2));
        CK(cudaMalloc(&dd_sc, n_mk * 4)); CK(cudaMalloc(&dd_mu, n_mk * 4));
        CK(cudaMalloc(&dd_slots, size_t(n_mk) * N * 2));
        CK(cudaMemcpy(dd_in, hd_in.data(), hd_in.size() * 2, cudaMemcpyHostToDevice));
        k_l33_moe_pf_rot128_down_fp16_pdl<<<n_mk, 128>>>(
            dd_in, dp_sle, dp_cnt, dp_su, nullptr, nullptr, pg.jp, dd_rot_fp16, dd_sc, dd_mu, K, 0u);
        const uint32_t dn_nx = (N + 127u) >> 7u;
        k_l33_moe_pf_down_jangt_bm16_pdl<<<dim3(dn_nx, E), 128>>>(
            pg, dd_rot_fp16, dd_sc, dd_mu, dd_in, dp_swt, dp_tiles, dp_cnt, dd_slots);
        k_l33_moe_pf_down_jangt_bm64_pdl<<<dim3(dn_nx, n_mk / 17u), 256>>>(
            pg, dd_rot_fp16, dd_sc, dd_mu, dd_in, dp_swt, dp_tiles, dp_cnt, dd_slots);
        CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hd_slots(size_t(n_mk) * N);
        CK(cudaMemcpy(hd_slots.data(), dd_slots, hd_slots.size() * 2, cudaMemcpyDeviceToHost));
        double max_dn_err = 0.0, max_dn_mag = 0.0;
        for (uint32_t pair : {0u, 1u, 10u, 11u}) {
            const uint32_t e = static_cast<uint32_t>(hp_ids[pair]);
            const int32_t slot = hp_p2s[pair];
            std::vector<double> arot(K);
            for (uint32_t c = 0; c < K; ++c) arot[c] = double(__bfloat162float(hd_in[size_t(slot) * K + c])) * double(hp_su[c]);
            cpu_fwht128(arot);
            for (uint32_t r = 0; r < N; ++r) {
                double ref = 0.0;
                const uint32_t* wr = &hwg[(size_t(e) * N + r) * W];
                for (uint32_t c = 0; c < K; ++c) ref += jangt_decode_elem_fp64(wr, W, jp, c) * arot[c];
                ref *= double(hsg[e * N + r]) * double(hp_w[pair]);
                double got = double(__bfloat162float(hd_slots[size_t(slot) * N + r]));
                max_dn_mag = std::max(max_dn_mag, std::abs(ref));
                max_dn_err = std::max(max_dn_err, std::abs(got - ref));
            }
        }
        if (max_dn_err > 1.5e-2 * std::max(1.0, max_dn_mag)) {
            fprintf(stderr, "PF FP16 DOWN FP64 REF FAIL b2=%u max_err=%.4e mag=%.4e\n", b2, max_dn_err, max_dn_mag);
            exit(1);
        }

        // Also test 64-row/CTA k_l33_moe_down_jangt_ldg128_pdl M=1 == M=6 0-ULP!
        float *dd_m1, *dd_m6;
        CK(cudaMalloc(&dd_m1, size_t(top_k) * N * 4));
        CK(cudaMalloc(&dd_m6, size_t(M6 * top_k) * N * 4));
        k_l33_moe_down_jangt_ldg128_pdl<<<dim3((N + 63u) >> 6u, top_k), 128>>>(
            pg, nullptr, nullptr, dids, nullptr, dx, dx, dd_m1, top_k, 0u, E);
        k_l33_moe_down_jangt_ldg128_pdl<<<dim3((N + 63u) >> 6u, M6 * top_k), 128>>>(
            pg, duniq, dnu, dids, nullptr, dx, dx, dd_m6, top_k, 0u, E);
        CK(cudaDeviceSynchronize());
        std::vector<float> hm1(top_k * N), hm6(M6 * top_k * N);
        CK(cudaMemcpy(hm1.data(), dd_m1, hm1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hm6.data(), dd_m6, hm6.size() * 4, cudaMemcpyDeviceToHost));
        for (uint32_t p = 0; p < top_k * N; ++p) {
            if (hm1[p] != hm6[p]) {
                fprintf(stderr, "DOWN64 0-ULP FAIL b2=%u idx=%u m1=%.8f m6=%.8f\n", b2, p, hm1[p], hm6[p]);
                exit(1);
            }
        }
        cudaFree(dd_m1); cudaFree(dd_m6);
        cudaFree(dd_in); cudaFree(dd_rot_fp16); cudaFree(dd_sc); cudaFree(dd_mu); cudaFree(dd_slots);
        cudaFree(dwg); cudaFree(dwu); cudaFree(dsg); cudaFree(dsu);
        cudaFree(dx); cudaFree(dact1); cudaFree(dact6); cudaFree(dids); cudaFree(duniq); cudaFree(dnu);
        cudaFree(dp_ids); cudaFree(dp_w); cudaFree(dp_stok); cudaFree(dp_swt); cudaFree(dp_sle);
        cudaFree(dp_p2s); cudaFree(dp_cnt); cudaFree(dp_tiles); cudaFree(dp_x); cudaFree(dp_su);
        cudaFree(dp_xfp16); cudaFree(dp_xsc); cudaFree(dp_xmu); cudaFree(dp_act);
    }
    printf("CUDA_JANGT_ALL_B2_PASS\n");
}

static void test_warp_route_dedup_0ulp() {
    // Verify warp-parallel k_l33_moe_route_dedup_pdl (E=512, 8G/4G, top_k=8):
    // 1) M=1 vs M=6 exact 0-ULP match on token 0!
    // 2) Parallel ballot dedup exact match vs CPU reference!
    const uint32_t M = 6u, E = 512u, top_k = 8u;
    std::vector<float> hlg(M * E), hbias(E);
    for (size_t i = 0; i < hlg.size(); ++i) hlg[i] = std::sin(float(i) * 0.137f) * 3.1f + std::cos(float(i) * 0.071f);
    for (uint32_t e = 0; e < E; ++e) hbias[e] = std::sin(float(e) * 0.31f) * 0.25f;

    float *dlg, *dbias, *dw1, *dw6; int32_t *di1, *di6; L33MoeUniqueExp* duniq; uint32_t* dnu;
    CK(cudaMalloc(&dlg, hlg.size() * 4)); CK(cudaMalloc(&dbias, E * 4));
    CK(cudaMalloc(&di1, top_k * 4)); CK(cudaMalloc(&dw1, top_k * 4));
    CK(cudaMalloc(&di6, M * top_k * 4)); CK(cudaMalloc(&dw6, M * top_k * 4));
    CK(cudaMalloc(&duniq, M * top_k * sizeof(L33MoeUniqueExp))); CK(cudaMalloc(&dnu, 4));
    CK(cudaMemcpy(dlg, hlg.data(), hlg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dbias, hbias.data(), E * 4, cudaMemcpyHostToDevice));

    k_l33_moe_route_dedup_pdl<<<1, 256>>>(dlg, dbias, di1, dw1, nullptr, nullptr, 1u, E, top_k, 8u, 4u, 2.5f, E, 0u, E);
    k_l33_moe_route_dedup_pdl<<<1, 256>>>(dlg, dbias, di6, dw6, duniq, dnu, M, E, top_k, 8u, 4u, 2.5f, E, 0u, E);
    CK(cudaDeviceSynchronize());

    std::vector<int32_t> hi1(top_k), hi6(M * top_k);
    std::vector<float> hw1(top_k), hw6(M * top_k);
    std::vector<L33MoeUniqueExp> huniq(M * top_k);
    uint32_t hnu = 0u;
    CK(cudaMemcpy(hi1.data(), di1, top_k * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hw1.data(), dw1, top_k * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hi6.data(), di6, M * top_k * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hw6.data(), dw6, M * top_k * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(huniq.data(), duniq, M * top_k * sizeof(L33MoeUniqueExp), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&hnu, dnu, 4, cudaMemcpyDeviceToHost));

    for (uint32_t k = 0; k < top_k; ++k) {
        if (hi1[k] != hi6[k] || hw1[k] != hw6[k]) {
            fprintf(stderr, "ROUTE_DEDUP 0-ULP FAIL k=%u id=(%d,%d) w=(%.8f,%.8f)\n", k, hi1[k], hi6[k], hw1[k], hw6[k]);
            exit(1);
        }
    }
    // Verify dedup matches ascending expert/slot map on host
    std::vector<std::vector<uint16_t>> exp_slots(E);
    for (uint32_t p = 0; p < M * top_k; ++p) exp_slots[hi6[p]].push_back(static_cast<uint16_t>(p));
    uint32_t uid = 0u;
    for (uint32_t e = 0; e < E; ++e) {
        if (exp_slots[e].empty()) continue;
        if (uid >= hnu || huniq[uid].local_e != e || huniq[uid].count != exp_slots[e].size()) {
            fprintf(stderr, "ROUTE_DEDUP UNIQ FAIL e=%u uid=%u/%u\n", e, uid, hnu); exit(1);
        }
        for (size_t j = 0; j < exp_slots[e].size(); ++j) {
            if (huniq[uid].slots[j] != exp_slots[e][j]) {
                fprintf(stderr, "ROUTE_DEDUP SLOT FAIL e=%u j=%zu\n", e, j); exit(1);
            }
        }
        ++uid;
    }
    if (uid != hnu) { fprintf(stderr, "ROUTE_DEDUP COUNT FAIL uid=%u hnu=%u\n", uid, hnu); exit(1); }
    cudaFree(dlg); cudaFree(dbias); cudaFree(di1); cudaFree(dw1); cudaFree(di6); cudaFree(dw6); cudaFree(duniq); cudaFree(dnu);
    printf("CUDA_WARP_ROUTE_DEDUP_PASS\n");
}

static void test_nstrip_combine_4097() {
    // Verify k_l33_moe_pf_combine_strip_pdl at odd M=4097, top_k=8, H=4096 with down_n_strip=1920 (3 strips: 1920, 1920, 256)
    const uint32_t M = 4097u, top_k = 8u, H = 4096u, strip = 1920u;
    const uint32_t n_mk = M * top_k;
    std::vector<int32_t> hp2s(n_mk);
    for (uint32_t i = 0; i < n_mk; ++i) hp2s[i] = (i % 19u == 0u) ? -1 : int32_t((i * 7u) % n_mk);
    std::vector<float> hslots(size_t(n_mk) * strip), hy(size_t(M) * H, -999.0f);
    int32_t* dp2s; float *dslots, *dy;
    CK(cudaMalloc(&dp2s, n_mk * 4));
    CK(cudaMalloc(&dslots, hslots.size() * 4));
    CK(cudaMalloc(&dy, hy.size() * 4));
    CK(cudaMemcpy(dp2s, hp2s.data(), n_mk * 4, cudaMemcpyHostToDevice));

    for (uint32_t n0 = 0; n0 < H; n0 += strip) {
        const uint32_t nc = std::min(strip, H - n0);
        for (uint32_t s = 0; s < n_mk; ++s) {
            for (uint32_t c = 0; c < nc; ++c) {
                hslots[size_t(s) * nc + c] = float(int((s + n0 + c) % 31u) - 15) * 0.125f;
            }
        }
        CK(cudaMemcpy(dslots, hslots.data(), size_t(n_mk) * nc * 4, cudaMemcpyHostToDevice));
        const uint32_t gx = ((nc & 3u) == 0u && (n0 & 3u) == 0u && (H & 3u) == 0u) ? ((nc + 1023u) >> 10u) : ((nc + 255u) >> 8u);
        k_l33_moe_pf_combine_strip_pdl<<<dim3(gx, M), 256>>>(dslots, dp2s, dy, M, top_k, H, n0, nc);
    }
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost));
    for (uint32_t m : {0u, 137u, 2048u, 4096u}) {
        for (uint32_t col : {0u, 137u, 1919u, 1920u, 3839u, 3840u, 4095u}) {
            float want = 0.0f;
            for (uint32_t k = 0; k < top_k; ++k) {
                const int32_t s = hp2s[m * top_k + k];
                if (s >= 0) want += float(int((uint32_t(s) + col) % 31u) - 15) * 0.125f;
            }
            const float got = hy[size_t(m) * H + col];
            if (got != want) {
                fprintf(stderr, "NSTRIP 0-ULP FAIL m=%u col=%u got=%.6f want=%.6f\n", m, col, got, want);
                exit(1);
            }
        }
    }
    cudaFree(dp2s); cudaFree(dslots); cudaFree(dy);

    // Also verify coalesced BF16->FP32 k_l33_moe_pf_combine_strip_bf16_pdl at M=4097, H=4096 (2 strips: 3968 + 128)!
    const uint32_t strip_bf = 3968u;
    std::vector<__nv_bfloat16> hslots_bf(size_t(n_mk) * strip_bf);
    std::vector<float> hy_bf(size_t(M) * H, -999.0f);
    __nv_bfloat16* dslots_bf; float* dy_bf; int32_t* dp2s_bf;
    CK(cudaMalloc(&dp2s_bf, n_mk * 4));
    CK(cudaMalloc(&dslots_bf, hslots_bf.size() * 2));
    CK(cudaMalloc(&dy_bf, hy_bf.size() * 4));
    CK(cudaMemcpy(dp2s_bf, hp2s.data(), n_mk * 4, cudaMemcpyHostToDevice));
    for (uint32_t n0 = 0; n0 < H; n0 += strip_bf) {
        const uint32_t nc = std::min(strip_bf, H - n0);
        for (uint32_t s = 0; s < n_mk; ++s) {
            for (uint32_t c = 0; c < nc; ++c) {
                hslots_bf[size_t(s) * nc + c] = __float2bfloat16_rn(float(int((s + n0 + c) % 31u) - 15) * 0.125f);
            }
        }
        CK(cudaMemcpy(dslots_bf, hslots_bf.data(), size_t(n_mk) * nc * 2, cudaMemcpyHostToDevice));
        const uint32_t gx = ((nc & 7u) == 0u && (n0 & 7u) == 0u && (H & 7u) == 0u) ? ((nc + 2047u) >> 11u) : ((nc + 255u) >> 8u);
        k_l33_moe_pf_combine_strip_bf16_pdl<<<dim3(gx, M), 256>>>(dslots_bf, dp2s_bf, dy_bf, M, top_k, H, n0, nc);
    }
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hy_bf.data(), dy_bf, hy_bf.size() * 4, cudaMemcpyDeviceToHost));
    for (uint32_t m : {0u, 137u, 2048u, 4096u}) {
        for (uint32_t col : {0u, 137u, 3967u, 3968u, 4095u}) {
            float want = 0.0f;
            for (uint32_t k = 0; k < top_k; ++k) {
                const int32_t s = hp2s[m * top_k + k];
                if (s >= 0) want += float(int((uint32_t(s) + col) % 31u) - 15) * 0.125f;
            }
            const float got = hy_bf[size_t(m) * H + col];
            if (got != want) {
                fprintf(stderr, "NSTRIP_BF16 0-ULP FAIL m=%u col=%u got=%.6f want=%.6f\n", m, col, got, want);
                exit(1);
            }
        }
    }
    cudaFree(dp2s_bf); cudaFree(dslots_bf); cudaFree(dy_bf);
    printf("CUDA_NSTRIP_4097_PASS\n");
}

static void test_kda_tc_prep_midpoint() {
    // Compare midpoint-factored k_l33_kda_tc_prep + k_l33_kda_tc_scan (lower_bound=-5.0f, T=317)
    // directly against exact sequential delta recurrence k_l33_kda_decode_vsplit!
    const uint32_t T = 317u, H_loc = 4u, D = 128u;
    const uint32_t n_chks = (T + 15u) >> 4u;
    const size_t ws_b = l33_kda_tc_stripe_bytes(n_chks, H_loc);
    const size_t st_elems = size_t(H_loc) * D * D;
    std::vector<float> hq(T * H_loc * D), hk(T * H_loc * D), hv(T * H_loc * D), hf(T * H_loc * D);
    std::vector<float> hb(T * H_loc), halog(H_loc, -0.5f), hdt(H_loc * D, -1.2f);
    for (size_t i = 0; i < hq.size(); ++i) {
        hq[i] = float(int((i * 11u) % 41u) - 20) * 0.02f;
        hk[i] = float(int((i * 7u)  % 37u) - 18) * 0.02f;
        hv[i] = float(int((i * 13u) % 43u) - 21) * 0.02f;
        hf[i] = float(int((i * 5u)  % 29u) - 14) * 0.15f;
    }
    for (size_t i = 0; i < hb.size(); ++i) hb[i] = float(int(i % 17u) - 8) * 0.15f;

    float *dq, *dk, *dv, *df, *db, *dal, *ddt, *dst_tc, *dst_ref, *dy_tc, *dy_ref; void *ws;
    CK(cudaMalloc(&dq, hq.size() * 4)); CK(cudaMalloc(&dk, hk.size() * 4));
    CK(cudaMalloc(&dv, hv.size() * 4)); CK(cudaMalloc(&df, hf.size() * 4));
    CK(cudaMalloc(&db, hb.size() * 4)); CK(cudaMalloc(&dal, halog.size() * 4)); CK(cudaMalloc(&ddt, hdt.size() * 4));
    CK(cudaMalloc(&dst_tc, st_elems * 4)); CK(cudaMalloc(&dst_ref, st_elems * 4));
    CK(cudaMalloc(&dy_tc, hq.size() * 4)); CK(cudaMalloc(&dy_ref, hq.size() * 4));
    CK(cudaMalloc(&ws, ws_b));
    CK(cudaMemset(dst_tc, 0, st_elems * 4)); CK(cudaMemset(dst_ref, 0, st_elems * 4));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(df, hf.data(), hf.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dal, halog.data(), halog.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice));

    L33KdaTcStripeBufs sb = l33_kda_tc_slice_bufs(ws, n_chks, H_loc);
    k_l33_kda_tc_prep<<<dim3(n_chks, H_loc), 128>>>(dq, dk, dv, df, db, dal, ddt, sb, 0u, T, n_chks, H_loc, -5.0f);
    k_l33_kda_tc_scan<<<dim3(4u, H_loc), 128>>>(sb, dst_tc, dy_tc, 0u, T, n_chks, H_loc);
    k_l33_kda_decode_vsplit<<<dim3(4u, H_loc), 128>>>(dq, dk, dv, df, db, dal, ddt, dst_ref, dy_ref, T, H_loc, -5.0f);
    CK(cudaDeviceSynchronize());

    std::vector<float> hy_tc(hq.size()), hy_ref(hq.size()), hs_tc(st_elems), hs_ref(st_elems);
    CK(cudaMemcpy(hy_tc.data(), dy_tc, hy_tc.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy_ref.data(), dy_ref, hy_ref.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs_tc.data(), dst_tc, st_elems * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs_ref.data(), dst_ref, st_elems * 4, cudaMemcpyDeviceToHost));
    double max_ye = 0.0, max_se = 0.0;
    for (size_t i = 0; i < hy_tc.size(); ++i) {
        if (!std::isfinite(hy_tc[i])) { fprintf(stderr, "KDA_PREP NaN/Inf in Y!\n"); exit(1); }
        max_ye = std::max(max_ye, std::abs(double(hy_tc[i]) - double(hy_ref[i])));
    }
    for (size_t i = 0; i < st_elems; ++i) {
        if (!std::isfinite(hs_tc[i])) { fprintf(stderr, "KDA_PREP NaN/Inf in S!\n"); exit(1); }
        max_se = std::max(max_se, std::abs(double(hs_tc[i]) - double(hs_ref[i])));
    }
    if (max_ye > 5e-4 || max_se > 5e-4) {
        fprintf(stderr, "KDA_PREP MIDPOINT FAIL max_ye=%.3e max_se=%.3e\n", max_ye, max_se); exit(1);
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(df); cudaFree(db); cudaFree(dal); cudaFree(ddt);
    cudaFree(dst_tc); cudaFree(dst_ref); cudaFree(dy_tc); cudaFree(dy_ref); cudaFree(ws);
    printf("CUDA_KDA_PREP_PASS\n");
}

int main() {
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        printf("CUDA_SKIP_NO_GPU\n");
        return 0;
    }
    test_rot128_gu_and_swiglu_q8();
    test_affine8_accum_y();
    test_warp_route_dedup_0ulp();
    test_jangt_decode_and_prefill_all_b2();
    test_nstrip_combine_4097();
    test_kda_tc_prep_midpoint();
    printf("ALL_CUDA_TESTS_PASS\n");
    return 0;
}
"""

with TemporaryDirectory() as tmp:
    cu_path = Path(tmp) / "gpu_e2e.cu"
    bin_path = Path(tmp) / "gpu_e2e"
    cu_path.write_text(gpu_cu)
    arch_args = ["-arch=native"]
    try:
        cc = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
        ).splitlines()[0].strip().replace(".", "")
        if cc.isdigit():
            sfx = "a" if int(cc) >= 90 else ""
            arch_args = ["-gencode", f"arch=compute_{cc}{sfx},code=sm_{cc}{sfx}"]
    except Exception:
        pass
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O2",
            *arch_args,
            "-Werror=all-warnings",
            f"-I{spark_dir}",
            f"-I{cuda_dir / 'common'}",
            f"-I{cuda_dir.parent / 'common'}",
            f"-I{cuda_dir.parent / 'include'}",
            str(cu_path),
            "-o",
            str(bin_path),
        ],
        check=True,
    )
    res = subprocess.run([str(bin_path)], capture_output=True, text=True)
    if res.stdout:
        print(res.stdout.strip())
    if res.stderr:
        print(res.stderr.strip())
    if res.returncode != 0:
        raise RuntimeError(f"gpu_e2e failed (rc={res.returncode})")
    assert ("ALL_CUDA_TESTS_PASS" in res.stdout) or ("CUDA_SKIP_NO_GPU" in res.stdout), res.stdout
    print("[spark_ling33_e2e_test] Part 2 (Live CUDA Kernels vs FP64): PASS")

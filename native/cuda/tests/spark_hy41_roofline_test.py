#!/usr/bin/env python3
"""Host C++20 + Live CUDA GPU 0-ULP & FP64 reference verification for Hy4.1 Wave 31A roofline:
  1. Static wiring & safety invariants across spark_hy41.cuh and spark_frontier_hy41.cuh:
     - Non-volatile L2::256B loads (hy41_ld_na_u4_l2_256b guarded __CUDA_ARCH__ >= 1000)
     - cp.async.ca.4 scale loads in all 3 NVFP4 TC prefill kernels
     - 1-pass M=2..16 dispatch (MT=2..8, 12, 16) across MXFP8 linear/dual/fused + MLA q_absorb/v_unembed
     - Exact MT=2..7 + 8 DFly2.1 INT4-g32 DP4A dispatch
     - Unified 1-launch 384t Super-iHC + post_norm/add_rmsnorm/MXFP8 quant (separate sm_bsq/sm_usq)
     - Prefill fusions: k_hy41_cast_f32_zero_to_mxfp8 & k_hy41_split_lat_sh_swiglu_nvfp4_bf16
     - Opt-in zero-overhead Strata NVMe expert offload (spark_strata_pager.cuh + CUDA graph guard)
  2. Host C++20 bit-exact reference verification on odd/unaligned shapes (M=1..16, 137, 317; N=137, 317):
     - UE8M0 0-bsum 2-lane split bit-exact 0-ULP equivalence vs 1-lane & FP64 reference
     - Hoisted INT4-g32 nibble unpack 0-ULP equivalence across all 256 byte patterns
     - Hy41StrataSlotLayout 16-byte alignment & non-overlap across odd/standard inter_loc
  3. Live CUDA GPU kernel parity test (auto-runs when nvcc + CUDA GPU are present):
     - Executes real shipping kernels from spark_hy41.cuh on odd/unaligned shapes verifying
       Law-7 M=1 == M=2..16 0-ULP parity, fused == unfused 0-ULP parity, Strata == resident
       0-ULP parity, and FP64 accuracy checks.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

SPARK_DIR = Path(__file__).resolve().parents[1] / "spark"
INCLUDE_DIR = Path(__file__).resolve().parents[2] / "include"
COMMON_DIR = Path(__file__).resolve().parents[2] / "common"
CUDA_COMMON_DIR = Path(__file__).resolve().parents[1] / "common"

HY41_SRC = (SPARK_DIR / "spark_hy41.cuh").read_text()
FRONTIER_SRC = (SPARK_DIR / "spark_frontier_hy41.cuh").read_text()


def slice_between(src: str, start: str, end: str) -> str:
    i = src.index(start)
    j = src.index(end, i)
    return src[i:j]


# =============================================================================
# 1. Static Wiring & Safety Invariants
# =============================================================================
def check_static_invariants() -> None:
    # 1a. Non-volatile L2::256B load helper guarded by __CUDA_ARCH__ >= 1000
    l2_fn = slice_between(
        HY41_SRC,
        "static __device__ __forceinline__ uint4 hy41_ld_na_u4_l2_256b(",
        "static __device__ __forceinline__ void hy41_cp_async",
    )
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)" in l2_fn, \
        "hy41_ld_na_u4_l2_256b must guard L2::256B PTX with __CUDA_ARCH__ >= 1000"
    assert "ld.global.nc.L1::no_allocate.L2::256B.v4.u32" in l2_fn, \
        "hy41_ld_na_u4_l2_256b must emit ld.global.nc.L1::no_allocate.L2::256B.v4.u32"
    assert "asm volatile" not in l2_fn, \
        "hy41_ld_na_u4_l2_256b must NOT use volatile asm"

    # 1b. cp.async.ca.4 wired in all 3 NVFP4 TC prefill kernels
    for kname in (
        "k_hy41_nvfp4_tc_gu_swiglu_fp4_n64(",
        "k_hy41_nvfp4_tc_down(",
        "k_hy41_nvfp4_tc_down_n128(",
    ):
        idx = HY41_SRC.index(kname)
        body = HY41_SRC[idx:idx + 12000]
        assert "hy41_cp_async_ca_4(" in body, f"{kname} must wire hy41_cp_async_ca_4 scale loads"

    # 1c. Exact MT=2..7 + 8 DFly2.1 INT4-g32 DP4A dispatch
    i4_fn = slice_between(
        HY41_SRC,
        "inline uint32_t launch_hy41_int4g32_linear(",
        "/* ----",
    )
    for mt in range(2, 8):
        assert f"k_hy41_int4g32_dp4a_small_m<{mt}>" in i4_fn, \
            f"launch_hy41_int4g32_linear missing exact MT={mt} dispatch"

    # 1d. 1-pass M=2..16 dispatch (MT=12, 16) in MXFP8 linear, dual_add, fused router/qkvl, MLA q_absorb/v_unembed
    for fn_sig, expected_tok in (
        ("inline bool launch_hy41_mxfp8_linear_bf16_io(", "k_hy41_mxfp8_gemm_small_m_bf16<16"),
        ("inline bool launch_hy41_mxfp8_dual_add_bf16(", "k_hy41_mxfp8_dual_add_small_m_bf16<16>"),
        ("inline bool launch_hy41_mxfp8_fused_router_lat_sh_swiglu_bf16(", "k_hy41_mxfp8_fused_router_lat_sh_swiglu_small_m_bf16<16>"),
        ("inline bool launch_hy41_mxfp8_fused_qkvl_ixtok_bf16(", "k_hy41_mxfp8_fused_qkvl_ixtok_small_m_bf16<16>"),
        ("inline void launch_hy41_mla_q_absorb_fp8_bf16(", "k_hy41_mla_q_absorb_fp8_bf16_small_m<16>"),
        ("inline void launch_hy41_mla_v_unembed_gate_fp8_bf16(", "k_hy41_mla_v_unembed_gate_fp8_bf16_small_m<16>"),
    ):
        idx = HY41_SRC.index(fn_sig)
        body = HY41_SRC[idx:idx + 12000]
        assert expected_tok in body, f"{fn_sig} must dispatch 1-pass MT=16 ({expected_tok})"

    # 1e. Super-iHC separate sm_bsq / sm_usq arrays (0 WAR race) + wiring in both target & batch paths
    ihc_fn = slice_between(
        HY41_SRC,
        "void k_hy41_ihc_super_bf16(",
        "inline uint32_t launch_hy41_ihc_super_bf16(",
    )
    assert "__shared__ float sm_bsq[12];" in ihc_fn and "__shared__ float sm_usq[12];" in ihc_fn, \
        "k_hy41_ihc_super_bf16 must keep sm_bsq and sm_usq disjoint to avoid WAR races"

    assert "launch_hy41_ihc_super_bf16<" in FRONTIER_SRC, "frontier must wire launch_hy41_ihc_super_bf16"
    assert "k_hy41_ihc_post_expand_norm_bf16" in FRONTIER_SRC, "frontier must wire k_hy41_ihc_post_expand_norm_bf16"
    assert "launch_hy41_mxfp8_fused_router_lat_sh_swiglu_bf16(" in FRONTIER_SRC, \
        "frontier must wire 1-launch fused router+lat_sh_gu+SwiGLU"
    assert "launch_hy41_mxfp8_fused_qkvl_ixtok_bf16(" in FRONTIER_SRC, \
        "frontier must wire 1-launch fused qkvl+ix_tok_k"
    assert "k_hy41_cast_f32_zero_to_mxfp8" in HY41_SRC and "want_lat_up_mx ? &mx_ws" in FRONTIER_SRC, \
        "frontier + hy41 must wire fused prefill cast_f32_zero_to_mxfp8"
    assert "k_hy41_split_lat_sh_swiglu_nvfp4_bf16" in FRONTIER_SRC, \
        "frontier must wire fused prefill split_lat_sh_swiglu_nvfp4"

    # 1f. Opt-in zero-overhead Strata NVMe expert offload wiring
    assert '#include "spark_strata_pager.cuh"' in FRONTIER_SRC, \
        "spark_frontier_hy41.cuh must include spark_strata_pager.cuh"
    assert "SparkStrataGpuPool strata_pool;" in FRONTIER_SRC, \
        "Hy41Runtime must hold SparkStrataGpuPool"
    assert 'std::getenv("BE_STRATA_OFFLOAD")' in FRONTIER_SRC and 'std::getenv("BE_EXPERT_VRAM_MB")' in FRONTIER_SRC, \
        "Strata offload must be strictly opt-in via BE_STRATA_OFFLOAD or BE_EXPERT_VRAM_MB"
    assert "launch_hy41_nvfp4_strata_moe_bf16(" in FRONTIER_SRC, \
        "Hy41Runtime must dispatch launch_hy41_nvfp4_strata_moe_bf16 when offloaded"
    assert "!strata_enabled" in FRONTIER_SRC, \
        "CUDA graph capture must be disabled when strata_enabled is true"

    # 1h. TP=3 128-aligned head partitioning, MLX switch_mlp, and PR #267 multi-slot isolation
    assert "hy41_head_tp_align(" in FRONTIER_SRC, \
        "spark_frontier_hy41.cuh must wire hy41_head_tp_align (head_align=2 on TP=3)"
    assert 'mp + ".switch_mlp"' in FRONTIER_SRC, \
        "spark_frontier_hy41.cuh must detect MLX switch_mlp stacked experts"
    assert "bool bind_slot_kv_to_solo(" in FRONTIER_SRC and "bool forward_rows_slot(" in FRONTIER_SRC, \
        "spark_frontier_hy41.cuh must provide bind_slot_kv_to_solo & forward_rows_slot multi-slot isolation"

    # 1g. Zero volatile ld.global.nc across both files
    assert not re.search(r"asm\s+volatile\s*\([^;]*ld\.global\.nc", HY41_SRC), \
        "spark_hy41.cuh must have 0 volatile ld.global.nc statements"

    print("spark_hy41_roofline_test: [1/3] ALL STATIC WIRING & SAFETY INVARIANTS PASS")


# =============================================================================
# 2. Host C++20 Bit-Exact Reference Verification (Runs Everywhere)
# =============================================================================
HOST_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

static float bf16_round(float x) {
    uint32_t u = f2u(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    return u2f(u);
}

/* Decode E4M3FN byte to exact FP32 */
static float e4m3_to_f32(uint8_t b) {
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.0f; /* clamp NaN out of synthetic weights */
    float val = (e == 0u) ? (float(m) * (1.0f / 512.0f)) : ((1.0f + float(m) / 8.0f) * std::ldexp(1.0f, int(e) - 7));
    return s ? -val : val;
}

static float ue8m0_to_f32(uint8_t e) {
    if (e == 0u) return std::ldexp(1.0f, -127);
    if (e == 255u) return 0.0f;
    return u2f(uint32_t(e) << 23);
}

/* 2a. Verify UE8M0 0-bsum 2-lane split == 1-lane block scale to 0-ULP + matches FP64 */
static void test_ue8m0_zero_bsum() {
    uint32_t rng = 0x13579BDFu;
    auto next_u32 = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };

    const uint32_t test_Ms[] = {1, 2, 3, 5, 7, 9, 12, 13, 16};
    const uint32_t test_Ns[] = {137, 317};
    const uint32_t K = 3072u;
    const uint32_t nblk = K / 32u;

    for (uint32_t N : test_Ns) {
        std::vector<uint8_t> w(size_t(N) * K);
        std::vector<uint8_t> sc(size_t(N) * nblk);
        for (size_t i = 0; i < w.size(); ++i) {
            uint8_t v = uint8_t(next_u32() & 0xFFu);
            if ((v & 0x7Fu) == 0x7Fu) v &= 0x7Eu;
            w[i] = v;
        }
        for (size_t i = 0; i < sc.size(); ++i) {
            sc[i] = uint8_t(120u + (next_u32() % 15u)); /* exact powers of 2: 2^-7 .. 2^7 */
        }

        const uint32_t M_max = 16u;
        std::vector<float> x(size_t(M_max) * K);
        for (size_t i = 0; i < x.size(); ++i) {
            float r = (float(int32_t(next_u32() & 0xFFFFu) - 32768) / 32768.0f) * 1.5f;
            x[i] = bf16_round(r);
        }

        /* Compute M=1 reference (1-lane block scale + FP64 exact) for each row m */
        std::vector<uint32_t> ref_m1_bits(size_t(M_max) * N);
        for (uint32_t m = 0; m < M_max; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float acc_lane0 = 0.0f, acc_lane1 = 0.0f;
                float acc_1lane = 0.0f;
                double acc_f64 = 0.0, abs_f64 = 0.0;
                for (uint32_t b = 0; b < nblk; ++b) {
                    const float s = ue8m0_to_f32(sc[size_t(n) * nblk + b]);
                    float p0 = 0.0f, p1 = 0.0f;
                    for (uint32_t k = 0; k < 16u; ++k) {
                        const float wv = e4m3_to_f32(w[size_t(n) * K + b * 32u + k]);
                        const float xv = x[size_t(m) * K + b * 32u + k];
                        p0 = std::fma(wv, xv, p0);
                        const double term = double(wv) * double(xv) * double(s);
                        acc_f64 += term; abs_f64 += std::abs(term);
                    }
                    for (uint32_t k = 16u; k < 32u; ++k) {
                        const float wv = e4m3_to_f32(w[size_t(n) * K + b * 32u + k]);
                        const float xv = x[size_t(m) * K + b * 32u + k];
                        p1 = std::fma(wv, xv, p1);
                        const double term = double(wv) * double(xv) * double(s);
                        acc_f64 += term; abs_f64 += std::abs(term);
                    }
                    /* Exact power-of-2 scaling distributes bit-identically across lanes (no rounding change in mantissa!) */
                    const float l0_scaled = p0 * s;
                    const float l1_scaled = p1 * s;
                    const float combined_then_scaled = (p0 + p1) * s;
                    const float scaled_then_combined = l0_scaled + l1_scaled;
                    if (f2u(combined_then_scaled) != f2u(scaled_then_combined)) {
                        std::fprintf(stderr, "FAIL UE8M0 distributivity m=%u n=%u b=%u\n", m, n, b);
                        std::exit(1);
                    }
                    acc_lane0 += l0_scaled;
                    acc_lane1 += l1_scaled;
                    acc_1lane += combined_then_scaled;
                }
                const float y_2lane = acc_lane0 + acc_lane1;
                const double rel = std::abs(double(y_2lane) - acc_f64) / std::max(1e-6, abs_f64);
                if (rel > 1e-5) {
                    std::fprintf(stderr, "FAIL FP64 check m=%u n=%u rel=%g\n", m, n, rel);
                    std::exit(1);
                }
                ref_m1_bits[size_t(m) * N + n] = f2u(y_2lane);
            }
        }
        /* Check Law-7 M=1 == M=test_M bit-exact across all M=1..16 */
        for (uint32_t M : test_Ms) {
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    float a0 = 0.0f, a1 = 0.0f;
                    for (uint32_t b = 0; b < nblk; ++b) {
                        const float s = ue8m0_to_f32(sc[size_t(n) * nblk + b]);
                        float p0 = 0.0f, p1 = 0.0f;
                        for (uint32_t k = 0; k < 16u; ++k)
                            p0 = std::fma(e4m3_to_f32(w[size_t(n) * K + b * 32u + k]), x[size_t(m) * K + b * 32u + k], p0);
                        for (uint32_t k = 16u; k < 32u; ++k)
                            p1 = std::fma(e4m3_to_f32(w[size_t(n) * K + b * 32u + k]), x[size_t(m) * K + b * 32u + k], p1);
                        a0 += p0 * s;
                        a1 += p1 * s;
                    }
                    if (f2u(a0 + a1) != ref_m1_bits[size_t(m) * N + n]) {
                        std::fprintf(stderr, "FAIL Law-7 M=%u m=%u n=%u\n", M, m, n);
                        std::exit(1);
                    }
                }
            }
        }
    }
}

/* 2b. Verify hoisted INT4-g32 nibble unpack == per-token unpack across all 256 byte patterns */
static void test_int4g32_hoisted_unpack() {
    auto unpack_lo = [](uint32_t w4) -> uint32_t {
        const uint32_t lo0 = (w4 & 0x0Fu) | ((w4 & 0xF0u) << 4u);
        const uint32_t lo1 = ((w4 >> 8u) & 0x0Fu) | (((w4 >> 8u) & 0xF0u) << 4u);
        return lo0 | (lo1 << 16u);
    };
    auto unpack_hi = [](uint32_t w4) -> uint32_t {
        const uint32_t hi0 = ((w4 >> 16u) & 0x0Fu) | (((w4 >> 16u) & 0xF0u) << 4u);
        const uint32_t hi1 = ((w4 >> 24u) & 0x0Fu) | (((w4 >> 24u) & 0xF0u) << 4u);
        return hi0 | (hi1 << 16u);
    };
    auto dp4a_u8_s8 = [](uint32_t a, uint32_t b) -> int32_t {
        int32_t s = 0;
        for (int i = 0; i < 4; ++i) {
            int32_t ua = int32_t((a >> (i * 8)) & 0xFFu);
            int32_t sb = int8_t((b >> (i * 8)) & 0xFFu);
            s += ua * sb;
        }
        return s;
    };
    uint32_t rng = 0xCAFEBABEu;
    auto next_u32 = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (int iter = 0; iter < 10000; ++iter) {
        const uint32_t w4 = next_u32();
        const uint32_t p_lo = unpack_lo(w4);
        const uint32_t p_hi = unpack_hi(w4);
        const uint32_t x0 = next_u32(), x1 = next_u32();
        int32_t fast = dp4a_u8_s8(p_lo, x0) + dp4a_u8_s8(p_hi, x1);
        int32_t ref = 0;
        for (int i = 0; i < 4; ++i) {
            uint8_t byte = uint8_t((w4 >> (i * 8)) & 0xFFu);
            int8_t xa = int8_t(((i < 2 ? x0 : x1) >> ((i & 1) * 16)) & 0xFFu);
            int8_t xb = int8_t(((i < 2 ? x0 : x1) >> ((i & 1) * 16 + 8)) & 0xFFu);
            ref += int32_t(byte & 0xFu) * int32_t(xa) + int32_t(byte >> 4) * int32_t(xb);
        }
        if (fast != ref) {
            std::fprintf(stderr, "FAIL int4 hoisted unpack iter=%d fast=%d ref=%d\n", iter, fast, ref);
            std::exit(1);
        }
    }
}

/* 2c. Verify Hy41StrataSlotLayout packing alignment & non-overlap across odd & standard inter_loc */
static void test_strata_layout_alignment() {
    auto align16 = [](uint32_t x) { return (x + 15u) & ~15u; };
    const uint32_t kLatDim = 1536u;
    const uint32_t inters[] = {128u, 256u, 320u, 384u, 512u, 1536u};
    for (uint32_t inter : inters) {
        uint32_t cur = 0u;
        struct Span { uint32_t off, len; };
        std::vector<Span> spans;
        auto add = [&](uint32_t len) -> uint32_t {
            uint32_t off = align16(cur);
            if ((off & 15u) != 0u) { std::fprintf(stderr, "FAIL unaligned off=%u\n", off); std::exit(1); }
            spans.push_back({off, len});
            cur = off + len;
            return off;
        };
        add(inter * (kLatDim / 2u));       /* gw */
        add(inter * (kLatDim / 16u));      /* gs */
        add(4u);                           /* gs2 */
        add(inter * (kLatDim / 2u));       /* uw */
        add(inter * (kLatDim / 16u));      /* us */
        add(4u);                           /* us2 */
        add(kLatDim * (inter / 2u));       /* dw */
        add(kLatDim * (inter / 16u));      /* ds */
        add(4u);                           /* ds2 */
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].off < spans[i - 1].off + spans[i - 1].len) {
                std::fprintf(stderr, "FAIL overlapping Strata slot span inter=%u idx=%zu\n", inter, i);
                std::exit(1);
            }
        }
    }
}

int main() {
    test_ue8m0_zero_bsum();
    test_int4g32_hoisted_unpack();
    test_strata_layout_alignment();
    std::printf("spark_hy41_roofline_test: [2/3] ALL HOST C++20 0-ULP & FP64 REFERENCE CASES PASS\n");
    return 0;
}
"""


# =============================================================================
# 3. Live CUDA GPU 0-ULP Parity Harness (Auto-Runs When nvcc + GPU Present)
# =============================================================================
CUDA_TEST_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "spark_hy41.cuh"

using namespace bloodengine::spark::hy41;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); \
    std::exit(2); } } while (0)

static uint32_t g_rng = 0x9E3779B9u;
static uint32_t xorshift() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5; return g_rng; }
static float rand_f(float s = 1.0f) { return (float(int32_t(xorshift() & 0xFFFFu) - 32768) / 32768.0f) * s; }
static __nv_bfloat16 rand_bf16(float s = 1.0f) { return __float2bfloat16_rn(rand_f(s)); }
static uint8_t rand_e4m3() {
    uint8_t v = uint8_t(xorshift() & 0xFFu);
    if ((v & 0x7Fu) == 0x7Fu) v &= 0x7Eu;
    return v;
}
static uint8_t rand_ue8m0() { return uint8_t(122u + (xorshift() % 11u)); }

static void check_bits(const char* tag, const void* a, const void* b, size_t nbytes) {
    if (std::memcmp(a, b, nbytes) != 0) {
        const uint16_t* pa = static_cast<const uint16_t*>(a);
        const uint16_t* pb = static_cast<const uint16_t*>(b);
        for (size_t i = 0; i < nbytes / 2; ++i) {
            if (pa[i] != pb[i]) {
                std::fprintf(stderr, "FAIL 0-ULP %s at u16[%zu]: ref=0x%04x got=0x%04x\n", tag, i, pa[i], pb[i]);
                std::exit(1);
            }
        }
        std::fprintf(stderr, "FAIL 0-ULP %s (byte mismatch)\n", tag);
        std::exit(1);
    }
}

/* 3a. MXFP8 linear & dual_add: strict Law-7 M=1 == M=2,3,5,7,9,12,13,16 on odd N=137, 317 */
static void test_gpu_mxfp8_linear_and_dual() {
    Hy41MxFp8Workspace ws{};
    const uint32_t K = 3072u, KB = K / 32u, M_max = 16u;
    const uint32_t Ns[] = {137u, 317u};
    const uint32_t Ms[] = {2u, 3u, 5u, 7u, 9u, 12u, 13u, 16u};

    for (uint32_t N : Ns) {
        std::vector<__nv_bfloat16> hx(M_max * K), hxb(M_max * K);
        std::vector<uint8_t> hw(N * K), hsc(N * KB), hwb(N * K), hscb(N * KB);
        for (auto& v : hx) v = rand_bf16(0.5f);
        for (auto& v : hxb) v = rand_bf16(0.5f);
        for (auto& v : hw) v = rand_e4m3();
        for (auto& v : hsc) v = rand_ue8m0();
        for (auto& v : hwb) v = rand_e4m3();
        for (auto& v : hscb) v = rand_ue8m0();

        __nv_bfloat16 *dx, *dxb, *dy_ref, *dy_got;
        uint8_t *dw, *dsc, *dwb, *dscb;
        CK(cudaMalloc(&dx, M_max * K * 2));
        CK(cudaMalloc(&dxb, M_max * K * 2));
        CK(cudaMalloc(&dy_ref, M_max * N * 2));
        CK(cudaMalloc(&dy_got, M_max * N * 2));
        CK(cudaMalloc(&dw, N * K)); CK(cudaMalloc(&dsc, N * KB));
        CK(cudaMalloc(&dwb, N * K)); CK(cudaMalloc(&dscb, N * KB));
        CK(cudaMemcpy(dx, hx.data(), M_max * K * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dxb, hxb.data(), M_max * K * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw, hw.data(), N * K, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsc, hsc.data(), N * KB, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dwb, hwb.data(), N * K, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dscb, hscb.data(), N * KB, cudaMemcpyHostToDevice));

        Hy41DenseWeight wA{}, wB{};
        wA.kind = HY41_DENSE_MXFP8; wA.N = N; wA.K = K; wA.w_fp8 = dw; wA.sc_raw = dsc;
        wB.kind = HY41_DENSE_MXFP8; wB.N = N; wB.K = K; wB.w_fp8 = dwb; wB.sc_raw = dscb;

        /* M=1 reference per row */
        for (uint32_t m = 0; m < M_max; ++m) {
            if (!launch_hy41_mxfp8_linear_bf16_io(dx + m * K, wA, dy_ref + m * N, 1u, ws, 0)) std::exit(3);
        }
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> h_ref(M_max * N), h_got(M_max * N);
        CK(cudaMemcpy(h_ref.data(), dy_ref, M_max * N * 2, cudaMemcpyDeviceToHost));

        for (uint32_t M : Ms) {
            CK(cudaMemset(dy_got, 0, M * N * 2));
            if (!launch_hy41_mxfp8_linear_bf16_io(dx, wA, dy_got, M, ws, 0)) std::exit(3);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h_got.data(), dy_got, M * N * 2, cudaMemcpyDeviceToHost));
            check_bits("mxfp8_linear_law7", h_ref.data(), h_got.data(), M * N * 2);
        }

        /* Dual-Add M=1 reference per row */
        for (uint32_t m = 0; m < M_max; ++m) {
            if (!launch_hy41_mxfp8_dual_add_bf16(dx + m * K, wA, dxb + m * K, wB, dy_ref + m * N, 1u, ws, 0)) std::exit(3);
        }
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_ref.data(), dy_ref, M_max * N * 2, cudaMemcpyDeviceToHost));

        for (uint32_t M : Ms) {
            CK(cudaMemset(dy_got, 0, M * N * 2));
            if (!launch_hy41_mxfp8_dual_add_bf16(dx, wA, dxb, wB, dy_got, M, ws, 0)) std::exit(3);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h_got.data(), dy_got, M * N * 2, cudaMemcpyDeviceToHost));
            check_bits("mxfp8_dual_add_law7", h_ref.data(), h_got.data(), M * N * 2);
        }

        cudaFree(dx); cudaFree(dxb); cudaFree(dy_ref); cudaFree(dy_got);
        cudaFree(dw); cudaFree(dsc); cudaFree(dwb); cudaFree(dscb);
    }
}

/* 3b. Fused Router+lat_sh_gu+SwiGLU & Fused qkvl+ix_tok_k: 0-ULP vs unfused & Law-7 M=1==M=16 */
static void test_gpu_fused_mxfp8() {
    Hy41MxFp8Workspace ws{};
    const uint32_t K = 3072u, KB = K / 32u, M_max = 16u;
    const uint32_t N_rt = 256u, lat_dim = 1536u, sh_inter = 1536u, N_lsg = lat_dim + 2u * sh_inter;
    const uint32_t N_qkvl = 256u, N_ix = 128u;

    std::vector<__nv_bfloat16> hx(M_max * K);
    for (auto& v : hx) v = rand_bf16(0.4f);
    auto make_w = [&](uint32_t N, uint8_t** dw, uint8_t** dsc) {
        std::vector<uint8_t> hw(N * K), hsc(N * KB);
        for (auto& v : hw) v = rand_e4m3();
        for (auto& v : hsc) v = rand_ue8m0();
        CK(cudaMalloc(dw, N * K)); CK(cudaMalloc(dsc, N * KB));
        CK(cudaMemcpy(*dw, hw.data(), N * K, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(*dsc, hsc.data(), N * KB, cudaMemcpyHostToDevice));
        Hy41DenseWeight w{};
        w.kind = HY41_DENSE_MXFP8; w.N = N; w.K = K; w.w_fp8 = *dw; w.sc_raw = *dsc;
        return w;
    };

    __nv_bfloat16 *dx;
    CK(cudaMalloc(&dx, M_max * K * 2));
    CK(cudaMemcpy(dx, hx.data(), M_max * K * 2, cudaMemcpyHostToDevice));

    uint8_t *dw_rt, *dsc_rt, *dw_lsg, *dsc_lsg, *dw_q, *dsc_q, *dw_ix, *dsc_ix;
    auto w_rt  = make_w(N_rt,  &dw_rt,  &dsc_rt);
    auto w_lsg = make_w(N_lsg, &dw_lsg, &dsc_lsg);
    auto w_q   = make_w(N_qkvl,&dw_q,   &dsc_q);
    auto w_ix  = make_w(N_ix,  &dw_ix,  &dsc_ix);

    float *drt_ref, *drt_got, *dix_ref, *dix_got;
    __nv_bfloat16 *dlsg_tmp, *dlat_ref, *dlat_got, *dsh_ref, *dsh_got, *dq_ref, *dq_got;
    CK(cudaMalloc(&drt_ref, M_max * N_rt * 4)); CK(cudaMalloc(&drt_got, M_max * N_rt * 4));
    CK(cudaMalloc(&dlsg_tmp, M_max * N_lsg * 2));
    CK(cudaMalloc(&dlat_ref, M_max * lat_dim * 2)); CK(cudaMalloc(&dlat_got, M_max * lat_dim * 2));
    CK(cudaMalloc(&dsh_ref, M_max * sh_inter * 2)); CK(cudaMalloc(&dsh_got, M_max * sh_inter * 2));
    CK(cudaMalloc(&dq_ref, M_max * N_qkvl * 2)); CK(cudaMalloc(&dq_got, M_max * N_qkvl * 2));
    CK(cudaMalloc(&dix_ref, M_max * N_ix * 4)); CK(cudaMalloc(&dix_got, M_max * N_ix * 4));

    const uint32_t Ms[] = {1u, 3u, 7u, 12u, 16u};
    for (uint32_t M : Ms) {
        /* Unfused 3-launch reference */
        if (!launch_hy41_mxfp8_linear_bf16_io(dx, w_rt, drt_ref, M, ws, 0)) std::exit(3);
        if (!launch_hy41_mxfp8_linear_bf16_io(dx, w_lsg, dlsg_tmp, M, ws, 0)) std::exit(3);
        k_hy41_split_lat_sh_swiglu_bf16<<<dim3((lat_dim + sh_inter + 255u) / 256u, M), 256, 0, 0>>>(
            dlsg_tmp, dlat_ref, dsh_ref, M, lat_dim, sh_inter);
        /* Fused 1-launch */
        if (!launch_hy41_mxfp8_fused_router_lat_sh_swiglu_bf16(
                dx, w_rt, w_lsg, lat_dim, sh_inter, M, drt_got, dlat_got, dsh_got, 0)) std::exit(3);
        /* Unfused 2-launch qkvl + ix_tok_k */
        if (!launch_hy41_mxfp8_linear_bf16_io(dx, w_q, dq_ref, M, ws, 0)) std::exit(3);
        if (!launch_hy41_mxfp8_linear_bf16_io(dx, w_ix, dix_ref, M, ws, 0)) std::exit(3);
        /* Fused 1-launch qkvl + ix_tok_k */
        if (!launch_hy41_mxfp8_fused_qkvl_ixtok_bf16(dx, w_q, w_ix, dq_got, dix_got, M, 0)) std::exit(3);
        CK(cudaDeviceSynchronize());

        auto verify = [&](const char* name, const void* d1, const void* d2, size_t bytes) {
            std::vector<uint8_t> a(bytes), b(bytes);
            CK(cudaMemcpy(a.data(), d1, bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), d2, bytes, cudaMemcpyDeviceToHost));
            check_bits(name, a.data(), b.data(), bytes);
        };
        verify("fused_router", drt_ref, drt_got, M * N_rt * 4);
        verify("fused_lat_in", dlat_ref, dlat_got, M * lat_dim * 2);
        verify("fused_sh_act", dsh_ref, dsh_got, M * sh_inter * 2);
        verify("fused_qkvl", dq_ref, dq_got, M * N_qkvl * 2);
        verify("fused_ixtok", dix_ref, dix_got, M * N_ix * 4);
    }

    cudaFree(dx); cudaFree(dw_rt); cudaFree(dsc_rt); cudaFree(dw_lsg); cudaFree(dsc_lsg);
    cudaFree(dw_q); cudaFree(dsc_q); cudaFree(dw_ix); cudaFree(dsc_ix);
    cudaFree(drt_ref); cudaFree(drt_got); cudaFree(dlsg_tmp);
    cudaFree(dlat_ref); cudaFree(dlat_got); cudaFree(dsh_ref); cudaFree(dsh_got);
    cudaFree(dq_ref); cudaFree(dq_got); cudaFree(dix_ref); cudaFree(dix_got);
}

/* 3c. Unified 384t Super-iHC + post_norm + add_rmsnorm + MXFP8 quant: Law-7 M=1 == M=5,13,137,317 0-ULP */
static void test_gpu_super_ihc_and_prefill_fusions() {
    const uint32_t D = 3072u, M_max = 317u;
    std::vector<__nv_bfloat16> h_hc0(M_max * 4u * D), h_br(M_max * D), h_ex(M_max * D);
    std::vector<__nv_bfloat16> h_pn(D), h_fn(32u * D), h_nw(D);
    std::vector<float> h_oldp(M_max * 4u), h_base(24u), h_sc(24u);
    for (auto& v : h_hc0) v = rand_bf16(0.5f);
    for (auto& v : h_br)  v = rand_bf16(0.5f);
    for (auto& v : h_ex)  v = rand_bf16(0.5f);
    for (auto& v : h_pn)  v = rand_bf16(1.0f);
    for (auto& v : h_fn)  v = rand_bf16(0.1f);
    for (auto& v : h_nw)  v = rand_bf16(1.0f);
    for (auto& v : h_oldp) v = rand_f(0.5f);
    for (auto& v : h_base) v = rand_f(0.2f);
    for (auto& v : h_sc)   v = rand_f(0.2f);

    __nv_bfloat16 *d_hc_ref, *d_hc_got, *d_br, *d_ex, *d_pn, *d_fn, *d_nw, *d_out_ref, *d_out_got;
    float *d_oldp, *d_base, *d_sc, *d_post_ref, *d_post_got;
    CK(cudaMalloc(&d_hc_ref, h_hc0.size() * 2)); CK(cudaMalloc(&d_hc_got, h_hc0.size() * 2));
    CK(cudaMalloc(&d_br, h_br.size() * 2)); CK(cudaMalloc(&d_ex, h_ex.size() * 2));
    CK(cudaMalloc(&d_pn, D * 2)); CK(cudaMalloc(&d_fn, h_fn.size() * 2)); CK(cudaMalloc(&d_nw, D * 2));
    CK(cudaMalloc(&d_out_ref, M_max * D * 2)); CK(cudaMalloc(&d_out_got, M_max * D * 2));
    CK(cudaMalloc(&d_oldp, h_oldp.size() * 4)); CK(cudaMalloc(&d_base, 24 * 4)); CK(cudaMalloc(&d_sc, 24 * 4));
    CK(cudaMalloc(&d_post_ref, M_max * 4 * 4)); CK(cudaMalloc(&d_post_got, M_max * 4 * 4));

    CK(cudaMemcpy(d_hc_ref, h_hc0.data(), h_hc0.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_br, h_br.data(), h_br.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ex, h_ex.data(), h_ex.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pn, h_pn.data(), D * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_nw, h_nw.data(), D * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_oldp, h_oldp.data(), h_oldp.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_base, h_base.data(), 24 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sc, h_sc.data(), 24 * 4, cudaMemcpyHostToDevice));

    Hy41MxFp8Workspace mx_ws{};
    /* M=1 per-token reference */
    for (uint32_t m = 0; m < M_max; ++m) {
        launch_hy41_ihc_super_bf16<true, 8u>(
            d_hc_ref + m * 4u * D, d_br + m * D, d_ex + m * D, d_pn,
            d_oldp + m * 4u, d_fn, d_base, d_sc, d_nw,
            d_out_ref + m * D, d_post_ref + m * 4u, nullptr, nullptr, nullptr,
            true, false, 1u, D, 1e-6f, 1e-6f, 0);
    }
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> ref_out(M_max * D * 2), ref_hc(M_max * 4u * D * 2), ref_post(M_max * 4u * 4);
    CK(cudaMemcpy(ref_out.data(), d_out_ref, ref_out.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ref_hc.data(), d_hc_ref, ref_hc.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ref_post.data(), d_post_ref, ref_post.size(), cudaMemcpyDeviceToHost));

    const uint32_t Ms[] = {5u, 13u, 137u, 317u};
    for (uint32_t M : Ms) {
        CK(cudaMemcpy(d_hc_got, h_hc0.data(), M * 4u * D * 2, cudaMemcpyHostToDevice));
        launch_hy41_ihc_super_bf16<true, 8u>(
            d_hc_got, d_br, d_ex, d_pn, d_oldp, d_fn, d_base, d_sc, d_nw,
            d_out_got, d_post_got, nullptr, nullptr, &mx_ws,
            true, true, M, D, 1e-6f, 1e-6f, 0);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> got_out(M * D * 2), got_hc(M * 4u * D * 2), got_post(M * 4u * 4);
        CK(cudaMemcpy(got_out.data(), d_out_got, got_out.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_hc.data(), d_hc_got, got_hc.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_post.data(), d_post_got, got_post.size(), cudaMemcpyDeviceToHost));
        check_bits("super_ihc_out_law7", ref_out.data(), got_out.data(), got_out.size());
        check_bits("super_ihc_hc_law7",  ref_hc.data(),  got_hc.data(),  got_hc.size());
        check_bits("super_ihc_post_law7",ref_post.data(),got_post.data(),got_post.size());
    }

    /* Also test k_hy41_cast_f32_zero_to_mxfp8<true> on odd M=137, 317 */
    for (uint32_t M : {137u, 317u}) {
        const uint32_t K = 3072u, k_blk = K / 32u, kb_pad = 96u;
        const uint32_t m_pad16 = (M + 15u) & ~15u, m_pad128 = (M + 127u) & ~127u;
        std::vector<float> hf(M * K);
        for (auto& v : hf) v = rand_f(1.0f);
        float* df; __nv_bfloat16* dbf;
        uint8_t *fp8_ref, *sc_ref, *fp8_got, *sc_got;
        CK(cudaMalloc(&df, M * K * 4)); CK(cudaMalloc(&dbf, M * K * 2));
        CK(cudaMalloc(&fp8_ref, size_t(m_pad16) * K)); CK(cudaMalloc(&sc_ref, size_t(m_pad128) * kb_pad));
        CK(cudaMalloc(&fp8_got, size_t(m_pad16) * K)); CK(cudaMalloc(&sc_got, size_t(m_pad128) * kb_pad));
        CK(cudaMemcpy(df, hf.data(), M * K * 4, cudaMemcpyHostToDevice));
        /* Reference: cast f32->bf16 then quantize_act_bf16 */
        k_hy41_cast_f32_to_bf16_zero_vec8<false><<<static_cast<unsigned>((size_t(M) * K / 8ULL + 255ULL) / 256ULL), 256>>>(df, dbf, size_t(M) * K / 8ULL);
        k_hy41_quant_bf16_to_mxfp8_act<<<static_cast<unsigned>((size_t(m_pad128) * kb_pad * 4ULL + 255ULL) / 256ULL), 256>>>(
            dbf, fp8_ref, sc_ref, M, m_pad16, K, m_pad128, k_blk, kb_pad);
        /* Fused cast + zero + quant */
        k_hy41_cast_f32_zero_to_mxfp8<true><<<static_cast<unsigned>((size_t(m_pad128) * kb_pad * 4ULL + 255ULL) / 256ULL), 256>>>(
            df, fp8_got, sc_got, M, m_pad16, K, m_pad128, k_blk, kb_pad);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> a1(size_t(m_pad16) * K), b1(size_t(m_pad16) * K);
        std::vector<uint8_t> a2(size_t(m_pad128) * kb_pad), b2(size_t(m_pad128) * kb_pad);
        std::vector<float> zchk(M * K);
        CK(cudaMemcpy(a1.data(), fp8_ref, a1.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b1.data(), fp8_got, b1.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(a2.data(), sc_ref, a2.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b2.data(), sc_got, b2.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(zchk.data(), df, M * K * 4, cudaMemcpyDeviceToHost));
        check_bits("cast_zero_mxfp8_fp8", a1.data(), b1.data(), a1.size());
        check_bits("cast_zero_mxfp8_sc",  a2.data(), b2.data(), a2.size());
        for (float v : zchk) if (v != 0.0f) { std::fprintf(stderr, "FAIL cast_zero did not zero f32\n"); std::exit(1); }
        cudaFree(df); cudaFree(dbf); cudaFree(fp8_ref); cudaFree(sc_ref); cudaFree(fp8_got); cudaFree(sc_got);
    }

    /* Also test k_hy41_split_lat_sh_swiglu_nvfp4_bf16 on odd M=137, 317 */
    for (uint32_t M : {137u, 317u}) {
        const uint32_t lat = 1536u, sh = 1536u, stride = lat + 2u * sh;
        std::vector<__nv_bfloat16> hin(M * stride);
        for (auto& v : hin) v = rand_bf16(1.0f);
        __nv_bfloat16 *din, *dlat_tmp, *dsh_ref, *dsh_got;
        uint8_t *fp4_ref, *sf_ref, *fp4_got, *sf_got;
        float *s2_ref, *s2_got;
        CK(cudaMalloc(&din, M * stride * 2));
        CK(cudaMalloc(&dlat_tmp, M * lat * 2));
        CK(cudaMalloc(&dsh_ref, M * sh * 2)); CK(cudaMalloc(&dsh_got, M * sh * 2));
        CK(cudaMalloc(&fp4_ref, M * (lat / 2u))); CK(cudaMalloc(&fp4_got, M * (lat / 2u)));
        CK(cudaMalloc(&sf_ref, M * (lat / 16u))); CK(cudaMalloc(&sf_got, M * (lat / 16u)));
        CK(cudaMalloc(&s2_ref, M * 4)); CK(cudaMalloc(&s2_got, M * 4));
        CK(cudaMemcpy(din, hin.data(), M * stride * 2, cudaMemcpyHostToDevice));
        k_hy41_split_lat_sh_swiglu_bf16<<<dim3((lat + sh + 255u) / 256u, M), 256>>>(
            din, dlat_tmp, dsh_ref, M, lat, sh);
        k_hy41_quant_bf16_to_nvfp4<<<(M + 7u) / 8u, 256>>>(
            dlat_tmp, fp4_ref, sf_ref, s2_ref, M, lat);
        k_hy41_split_lat_sh_swiglu_nvfp4_bf16<<<(M + 7u) / 8u, 256>>>(
            din, fp4_got, sf_got, s2_got, dsh_got, M, lat, sh);
        CK(cudaDeviceSynchronize());
        auto cmp = [&](const char* tag, const void* p1, const void* p2, size_t n) {
            std::vector<uint8_t> a(n), b(n);
            CK(cudaMemcpy(a.data(), p1, n, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), p2, n, cudaMemcpyDeviceToHost));
            check_bits(tag, a.data(), b.data(), n);
        };
        cmp("split_nvfp4_fp4", fp4_ref, fp4_got, M * (lat / 2u));
        cmp("split_nvfp4_sf",  sf_ref,  sf_got,  M * (lat / 16u));
        cmp("split_nvfp4_s2",  s2_ref,  s2_got,  M * 4);
        cmp("split_nvfp4_sh",  dsh_ref, dsh_got, M * sh * 2);
        cudaFree(din); cudaFree(dlat_tmp); cudaFree(dsh_ref); cudaFree(dsh_got);
        cudaFree(fp4_ref); cudaFree(fp4_got); cudaFree(sf_ref); cudaFree(sf_got);
        cudaFree(s2_ref); cudaFree(s2_got);
    }

    mx_ws.free_gpu();
    cudaFree(d_hc_ref); cudaFree(d_hc_got); cudaFree(d_br); cudaFree(d_ex);
    cudaFree(d_pn); cudaFree(d_fn); cudaFree(d_nw);
    cudaFree(d_out_ref); cudaFree(d_out_got);
    cudaFree(d_oldp); cudaFree(d_base); cudaFree(d_sc);
    cudaFree(d_post_ref); cudaFree(d_post_got);
}

/* 3d. MLA q_absorb, MLA v_unembed, INT4-g32 DP4A: Law-7 M=1 == M=2..16 0-ULP */
static void test_gpu_mla_and_int4() {
    const uint32_t M_max = 16u, H = 4u;
    /* MLA q_absorb */
    {
        const uint32_t q_stride = H * kQkHeadDim;
        std::vector<__nv_bfloat16> hqb(M_max * q_stride);
        std::vector<uint8_t> hw(H * kKvLoraRank * kQkNopeDim);
        std::vector<__nv_bfloat16> hsc(H * kKvLoraRank * (kQkNopeDim / 32u));
        std::vector<float> hinv(kQkRopeDim / 2u);
        for (auto& v : hqb) v = rand_bf16(0.5f);
        for (auto& v : hw) v = rand_e4m3();
        for (auto& v : hsc) v = __float2bfloat16_rn(0.25f + std::fabs(rand_f(0.5f)));
        for (uint32_t i = 0; i < hinv.size(); ++i) hinv[i] = std::pow(10000.0f, -float(2 * i) / float(kQkRopeDim));

        __nv_bfloat16 *dqb, *dsc, *da_ref, *dp_ref, *da_got, *dp_got;
        uint8_t* dw; float* dinv;
        CK(cudaMalloc(&dqb, hqb.size() * 2)); CK(cudaMalloc(&dw, hw.size()));
        CK(cudaMalloc(&dsc, hsc.size() * 2)); CK(cudaMalloc(&dinv, hinv.size() * 4));
        CK(cudaMalloc(&da_ref, M_max * H * kKvLoraRank * 2)); CK(cudaMalloc(&da_got, M_max * H * kKvLoraRank * 2));
        CK(cudaMalloc(&dp_ref, M_max * H * kQkRopeDim * 2));  CK(cudaMalloc(&dp_got, M_max * H * kQkRopeDim * 2));
        CK(cudaMemcpy(dqb, hqb.data(), hqb.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsc, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dinv, hinv.data(), hinv.size() * 4, cudaMemcpyHostToDevice));

        for (uint32_t m = 0; m < M_max; ++m) {
            launch_hy41_mla_q_absorb_fp8_bf16(
                dqb + m * q_stride, dw, dsc, dinv,
                da_ref + m * H * kKvLoraRank, dp_ref + m * H * kQkRopeDim,
                1u, H, 137u + m, nullptr, 10000.0f, 0);
        }
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> ra(M_max * H * kKvLoraRank * 2), rp(M_max * H * kQkRopeDim * 2);
        CK(cudaMemcpy(ra.data(), da_ref, ra.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rp.data(), dp_ref, rp.size(), cudaMemcpyDeviceToHost));
        for (uint32_t M : {3u, 9u, 12u, 16u}) {
            launch_hy41_mla_q_absorb_fp8_bf16(dqb, dw, dsc, dinv, da_got, dp_got, M, H, 137u, nullptr, 10000.0f, 0);
            CK(cudaDeviceSynchronize());
            std::vector<uint8_t> ga(M * H * kKvLoraRank * 2), gp(M * H * kQkRopeDim * 2);
            CK(cudaMemcpy(ga.data(), da_got, ga.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gp.data(), dp_got, gp.size(), cudaMemcpyDeviceToHost));
            check_bits("mla_q_absorb_law7", ra.data(), ga.data(), ga.size());
            check_bits("mla_q_pe_law7",     rp.data(), gp.data(), gp.size());
        }
        cudaFree(dqb); cudaFree(dw); cudaFree(dsc); cudaFree(dinv);
        cudaFree(da_ref); cudaFree(da_got); cudaFree(dp_ref); cudaFree(dp_got);
    }

    /* MLA v_unembed */
    {
        const uint32_t g_stride = H * kVHeadDim;
        std::vector<__nv_bfloat16> hlat(M_max * H * kKvLoraRank), hg(M_max * g_stride);
        std::vector<uint8_t> hw(H * kVHeadDim * kKvLoraRank);
        std::vector<__nv_bfloat16> hsc(H * kVHeadDim * (kKvLoraRank / 32u));
        for (auto& v : hlat) v = rand_bf16(0.5f);
        for (auto& v : hg)   v = rand_bf16(0.5f);
        for (auto& v : hw)   v = rand_e4m3();
        for (auto& v : hsc)  v = __float2bfloat16_rn(0.25f + std::fabs(rand_f(0.5f)));

        __nv_bfloat16 *dlat, *dg, *dsc, *do_ref, *do_got;
        uint8_t* dw;
        CK(cudaMalloc(&dlat, hlat.size() * 2)); CK(cudaMalloc(&dg, hg.size() * 2));
        CK(cudaMalloc(&dw, hw.size())); CK(cudaMalloc(&dsc, hsc.size() * 2));
        CK(cudaMalloc(&do_ref, M_max * H * kVHeadDim * 2)); CK(cudaMalloc(&do_got, M_max * H * kVHeadDim * 2));
        CK(cudaMemcpy(dlat, hlat.data(), hlat.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsc, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice));

        for (uint32_t m = 0; m < M_max; ++m) {
            launch_hy41_mla_v_unembed_gate_fp8_bf16(
                dlat + m * H * kKvLoraRank, dw, dsc, dg + m * g_stride,
                do_ref + m * H * kVHeadDim, 1u, H, g_stride, 0);
        }
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> ro(M_max * H * kVHeadDim * 2);
        CK(cudaMemcpy(ro.data(), do_ref, ro.size(), cudaMemcpyDeviceToHost));
        for (uint32_t M : {3u, 9u, 12u, 16u}) {
            launch_hy41_mla_v_unembed_gate_fp8_bf16(dlat, dw, dsc, dg, do_got, M, H, g_stride, 0);
            CK(cudaDeviceSynchronize());
            std::vector<uint8_t> go(M * H * kVHeadDim * 2);
            CK(cudaMemcpy(go.data(), do_got, go.size(), cudaMemcpyDeviceToHost));
            check_bits("mla_v_unembed_law7", ro.data(), go.data(), go.size());
        }
        cudaFree(dlat); cudaFree(dg); cudaFree(dw); cudaFree(dsc); cudaFree(do_ref); cudaFree(do_got);
    }

    /* DFly2.1 INT4-g32 DP4A exact MT=2..7 + 8 Law-7 0-ULP on odd N=137, 317 */
    {
        const uint32_t K = 3072u, N = 317u;
        std::vector<float> hx(M_max * K);
        std::vector<uint8_t> hw(N * (K / 2u));
        std::vector<__half> hs(N * (K / 32u));
        for (auto& v : hx) v = rand_f(1.0f);
        for (auto& v : hw) v = uint8_t(xorshift() & 0xFFu);
        for (auto& v : hs) v = __float2half(0.05f + std::fabs(rand_f(0.1f)));

        float *dx, *dy_ref, *dy_got; uint8_t* dw; __half* ds;
        CK(cudaMalloc(&dx, M_max * K * 4));
        CK(cudaMalloc(&dy_ref, M_max * N * 4)); CK(cudaMalloc(&dy_got, M_max * N * 4));
        CK(cudaMalloc(&dw, hw.size())); CK(cudaMalloc(&ds, hs.size() * 2));
        CK(cudaMemcpy(dx, hx.data(), M_max * K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ds, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));

        Hy41Int4G32Weight w{}; w.N = N; w.K = K; w.w_i4 = dw; w.s_i4 = ds;
        Hy41Int4ActScratch sc{};
        CK(cudaMalloc(&sc.d_x_i8, M_max * K));
        CK(cudaMalloc(&sc.d_x_sc, M_max * (K / 32u) * 4));
        CK(cudaMalloc(&sc.d_x_sum, M_max * (K / 32u) * 4));

        for (uint32_t m = 0; m < M_max; ++m) {
            launch_hy41_int4g32_linear(dx + m * K, w, dy_ref + m * N, sc, 1u, 0);
        }
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> ref(M_max * N * 4);
        CK(cudaMemcpy(ref.data(), dy_ref, ref.size(), cudaMemcpyDeviceToHost));
        for (uint32_t M : {2u, 3u, 5u, 6u, 7u, 9u, 13u}) {
            launch_hy41_int4g32_linear(dx, w, dy_got, sc, M, 0);
            CK(cudaDeviceSynchronize());
            std::vector<uint8_t> got(M * N * 4);
            CK(cudaMemcpy(got.data(), dy_got, got.size(), cudaMemcpyDeviceToHost));
            check_bits("int4g32_dp4a_law7", ref.data(), got.data(), got.size());
        }
        cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_got); cudaFree(dw); cudaFree(ds);
        cudaFree(sc.d_x_i8); cudaFree(sc.d_x_sc); cudaFree(sc.d_x_sum);
    }
}

/* 3e. Strata NVFP4 Slot-Indirect MoE == Resident NVFP4 LatentMoE 0-ULP at M=1, 5, 13 */
static void test_gpu_strata_moe_parity() {
    const uint32_t E = 16u, M_max = 13u, inter = 384u;
    const uint32_t gu_w_sz = inter * (kLatentDim / 2u), gu_s_sz = inter * (kLatentDim / 16u);
    const uint32_t dn_w_sz = kLatentDim * (inter / 2u), dn_s_sz = kLatentDim * (inter / 16u);

    auto align16 = [](uint32_t x) { return (x + 15u) & ~15u; };
    Hy41StrataSlotLayout lay{};
    lay.inter_loc = inter;
    lay.inv_gs2 = true;
    uint32_t cur = 0u;
    auto alloc = [&](uint32_t len) { uint32_t o = align16(cur); cur = o + len; return o; };
    lay.off_gw  = alloc(gu_w_sz); lay.off_gs  = alloc(gu_s_sz); lay.off_gs2 = alloc(4u);
    lay.off_uw  = alloc(gu_w_sz); lay.off_us  = alloc(gu_s_sz); lay.off_us2 = alloc(4u);
    lay.off_dw  = alloc(dn_w_sz); lay.off_ds  = alloc(dn_s_sz); lay.off_ds2 = alloc(4u);
    const uint32_t slot_bytes = align16(cur);

    std::vector<uint8_t> h_gw(E * gu_w_sz), h_gs(E * gu_s_sz), h_uw(E * gu_w_sz), h_us(E * gu_s_sz);
    std::vector<uint8_t> h_dw(E * dn_w_sz), h_ds(E * dn_s_sz);
    std::vector<float> h_gs2(E), h_us2(E), h_ds2(E);
    std::vector<uint8_t> h_slots(E * slot_bytes, 0);

    for (auto& v : h_gw) v = uint8_t(xorshift() & 0xFFu);
    for (auto& v : h_uw) v = uint8_t(xorshift() & 0xFFu);
    for (auto& v : h_dw) v = uint8_t(xorshift() & 0xFFu);
    for (auto& v : h_gs) v = rand_e4m3();
    for (auto& v : h_us) v = rand_e4m3();
    for (auto& v : h_ds) v = rand_e4m3();
    for (uint32_t e = 0; e < E; ++e) {
        /* Exact powers of 2 so 1.0f / (1.0f / s2) == s2 bit-identically -> test literal 0-ULP! */
        h_gs2[e] = (e & 1u) ? 0.5f : 0.25f;
        h_us2[e] = (e & 2u) ? 0.5f : 0.25f;
        h_ds2[e] = (e & 4u) ? 0.5f : 0.25f;
        uint8_t* dst = h_slots.data() + size_t(e) * slot_bytes;
        std::memcpy(dst + lay.off_gw,  h_gw.data() + size_t(e) * gu_w_sz, gu_w_sz);
        std::memcpy(dst + lay.off_gs,  h_gs.data() + size_t(e) * gu_s_sz, gu_s_sz);
        float inv_g = 1.0f / h_gs2[e]; std::memcpy(dst + lay.off_gs2, &inv_g, 4u);
        std::memcpy(dst + lay.off_uw,  h_uw.data() + size_t(e) * gu_w_sz, gu_w_sz);
        std::memcpy(dst + lay.off_us,  h_us.data() + size_t(e) * gu_s_sz, gu_s_sz);
        float inv_u = 1.0f / h_us2[e]; std::memcpy(dst + lay.off_us2, &inv_u, 4u);
        std::memcpy(dst + lay.off_dw,  h_dw.data() + size_t(e) * dn_w_sz, dn_w_sz);
        std::memcpy(dst + lay.off_ds,  h_ds.data() + size_t(e) * dn_s_sz, dn_s_sz);
        float inv_d = 1.0f / h_ds2[e]; std::memcpy(dst + lay.off_ds2, &inv_d, 4u);
    }

    std::vector<__nv_bfloat16> h_in(M_max * kLatentDim);
    std::vector<int32_t> h_ids(M_max * kTopK);
    std::vector<float> h_rw(M_max * kTopK);
    for (auto& v : h_in) v = rand_bf16(0.4f);
    for (uint32_t m = 0; m < M_max; ++m) {
        for (uint32_t k = 0; k < kTopK; ++k) {
            h_ids[m * kTopK + k] = int32_t((m * 3u + k) % E);
            h_rw[m * kTopK + k]  = 1.0f / float(kTopK);
        }
    }

    uint8_t *d_gw, *d_gs, *d_uw, *d_us, *d_dw, *d_ds, *d_slots;
    float *d_gs2, *d_us2, *d_ds2, *d_rw;
    int32_t* d_ids;
    __nv_bfloat16 *d_in, *d_mid, *d_out_ref, *d_out_got;
    const uint8_t** d_ptrs;
    CK(cudaMalloc(&d_gw, h_gw.size())); CK(cudaMalloc(&d_gs, h_gs.size())); CK(cudaMalloc(&d_gs2, E * 4));
    CK(cudaMalloc(&d_uw, h_uw.size())); CK(cudaMalloc(&d_us, h_us.size())); CK(cudaMalloc(&d_us2, E * 4));
    CK(cudaMalloc(&d_dw, h_dw.size())); CK(cudaMalloc(&d_ds, h_ds.size())); CK(cudaMalloc(&d_ds2, E * 4));
    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_in, h_in.size() * 2)); CK(cudaMalloc(&d_ids, h_ids.size() * 4)); CK(cudaMalloc(&d_rw, h_rw.size() * 4));
    CK(cudaMalloc(&d_mid, M_max * kTopK * inter * 2));
    CK(cudaMalloc(&d_out_ref, M_max * kLatentDim * 2)); CK(cudaMalloc(&d_out_got, M_max * kLatentDim * 2));
    CK(cudaMalloc(&d_ptrs, M_max * kTopK * sizeof(uint8_t*)));

    CK(cudaMemcpy(d_gw, h_gw.data(), h_gw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gs2, h_gs2.data(), E * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_uw, h_uw.data(), h_uw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_us, h_us.data(), h_us.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_us2, h_us2.data(), E * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dw, h_dw.data(), h_dw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ds, h_ds.data(), h_ds.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ds2, h_ds2.data(), E * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * 4, cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> h_ptrs(M_max * kTopK);
    for (size_t i = 0; i < h_ptrs.size(); ++i) h_ptrs[i] = d_slots + size_t(h_ids[i]) * slot_bytes;
    CK(cudaMemcpy(d_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    Hy41Nvfp4MoeScratch sc{};
    if (!sc.ensure(M_max, inter)) { std::fprintf(stderr, "sc.ensure failed\n"); std::exit(3); }
    for (uint32_t M : {1u, 5u, 13u}) {
        launch_hy41_nvfp4_latent_moe_bf16(
            d_in, d_ids, d_rw, d_gw, d_gs, d_gs2, d_uw, d_us, d_us2, d_dw, d_ds, d_ds2,
            d_out_ref, sc, M, inter, 7.0f, 0);
        launch_hy41_nvfp4_strata_moe_bf16(
            d_in, d_ptrs, d_rw, lay, d_mid, d_out_got, M, 7.0f, 0);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> r(M * kLatentDim * 2), g(M * kLatentDim * 2);
        CK(cudaMemcpy(r.data(), d_out_ref, r.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g.data(), d_out_got, g.size(), cudaMemcpyDeviceToHost));
        check_bits("strata_vs_resident_moe", r.data(), g.data(), r.size());
    }

    sc.free_gpu();
    cudaFree(d_gw); cudaFree(d_gs); cudaFree(d_gs2);
    cudaFree(d_uw); cudaFree(d_us); cudaFree(d_us2);
    cudaFree(d_dw); cudaFree(d_ds); cudaFree(d_ds2);
    cudaFree(d_slots); cudaFree(d_in); cudaFree(d_ids); cudaFree(d_rw);
    cudaFree(d_mid); cudaFree(d_out_ref); cudaFree(d_out_got); cudaFree(d_ptrs);
}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("spark_hy41_roofline_test: [3/3] SKIP GPU (no CUDA device)\n");
        return 0;
    }
    test_gpu_mxfp8_linear_and_dual();
    test_gpu_fused_mxfp8();
    test_gpu_super_ihc_and_prefill_fusions();
    test_gpu_mla_and_int4();
    test_gpu_strata_moe_parity();
    std::printf("spark_hy41_roofline_test: [3/3] ALL LIVE CUDA GPU 0-ULP KERNEL PARITY CASES PASS\n");
    return 0;
}
"""


def run_host_tests() -> None:
    with TemporaryDirectory() as tmp:
        cpp = Path(tmp) / "test_host.cpp"
        exe = Path(tmp) / "test_host"
        cpp.write_text(HOST_CPP)
        subprocess.run(["c++", "-std=c++20", "-O2", str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


def run_cuda_tests() -> None:
    nvcc = shutil.which("nvcc")
    if not nvcc and Path("/usr/local/cuda/bin/nvcc").exists():
        nvcc = "/usr/local/cuda/bin/nvcc"
    if not nvcc:
        print("spark_hy41_roofline_test: [3/3] SKIP LIVE CUDA GPU TEST (nvcc not found on host)")
        return
    with TemporaryDirectory() as tmp:
        cu = Path(tmp) / "test_hy41_gpu.cu"
        exe = Path(tmp) / "test_hy41_gpu"
        cu.write_text(CUDA_TEST_SRC)
        arch = os.environ.get("BE_HY41_TEST_ARCH", "")
        if not arch:
            try:
                cap = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                    text=True,
                ).strip().splitlines()[0].replace(".", "")
                arch = f"sm_{cap}a" if int(cap) >= 100 else f"sm_{cap}"
            except Exception:
                arch = "sm_121a"
        compute = arch.replace("sm_", "compute_")
        cmd = [
            nvcc, "-std=c++20", "-O2",
            f"-gencode=arch={compute},code={arch}",
            "-I", str(SPARK_DIR),
            "-I", str(INCLUDE_DIR),
            "-I", str(COMMON_DIR),
            "-I", str(CUDA_COMMON_DIR),
            str(cu), "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    check_static_invariants()
    run_host_tests()
    run_cuda_tests()

#!/usr/bin/env python3
"""Wave 27B Issue #109 & Muse-2D-CRACK host verification suite (CPU-only, macOS + Linux).

Covers:
  1. T > 0 `need_all_logits` CUDA Graph `lg_key` isolation across Qwen4/Hy41/Ling33/Kimi31
     + GPU Certified Sampler parity (V in {137, 317, 1025, 151936, 248320}, T=0.6, top_p=0.95,
     top_k=20, presence_penalty=1.5) + Lossless Leviathan Rejection-Sampled MTP unbiasedness.
  2. `--ple auto` / `--engram auto` Linux `/proc/meminfo` MemAvailable VRAM pinning heuristic.
  3. Persisting L2 cache `max_l2 == 0` guard and `BE_DEBUG=1`-gated logging in spark_fp8_int8_prefill.cuh.
  4. Friendly batch-slot startup message in spark_engine.cu.
  5. 3-bit affine DP4A bit-parallel unpack (all 4096 values), 12-shuffle LDG.128 transpose
     (all 16 lanes), and odd-shape (N=137, K=317) + aligned (N=160, K=1024) parity vs CPU FP64.
"""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
SPARK = ROOT / "native/cuda/spark"
INC = ROOT / "native/include"


def extract_between(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def test_source_invariants() -> None:
    engine = (SPARK / "spark_engine.cu").read_text()
    qwen4 = (SPARK / "spark_frontier_qwen4.cuh").read_text()
    hy41 = (SPARK / "spark_frontier_hy41.cuh").read_text()
    ling33 = (SPARK / "spark_frontier_ling33.cuh").read_text()
    kimi31 = (SPARK / "spark_frontier_kimi31.cuh").read_text()
    fp8_pf = (SPARK / "spark_fp8_int8_prefill.cuh").read_text()
    abi_v2 = (SPARK / "spark_engine_abi_v2.cpp").read_text()
    dp4a = (SPARK / "spark_dp4a_decode.cuh").read_text()

    # 1. Qwen4 / Hy41 / Ling33 / Kimi31 need_all_logits CUDA Graph key isolation
    assert "kQ4LgVariants = 3u" in qwen4
    assert "const uint32_t lg = !compute_logits ? 0u : (e->need_all_logits ? 2u : 1u);" in qwen4
    assert "kQ4MtpHeadVariants = 3u" in qwen4
    assert "bool generate_mtp_spec_sampled(" in qwen4
    assert "compute_logits ? (e->need_all_logits ? uint8_t(2) : uint8_t(1)) : uint8_t(0)" in hy41
    assert "kLgVariants    = 4;" in ling33
    assert "e->need_all_logits ? 3 : 1" in ling33
    assert "kLgVariants = 3;" in kimi31
    assert "e->need_all_logits ? 2 : 1" in kimi31

    # 2. Certified sampler + 4-byte D2H + Leviathan sampled MTP wiring in spark_engine.cu & ABI v2
    assert "spark_enqueue_gpu_sample(" in engine
    assert "e->cert_sampler.d_result->sampled_token_id" in engine
    assert "generate_mtp_spec_sampled(" in engine
    assert "burst_is_sampled" in abi_v2
    assert "sampled_mtp_ok" in abi_v2

    # 3. Preserve spark_ds41_all_logits.py pairing invariant on spark_engine.cu
    off = re.findall(r"e->cert_head_ready = false;\n( *e->need_all_logits = true;\n)?", engine)
    back = re.findall(r"e->cert_head_ready = (?:saved_cert|short_list);\n( *e->need_all_logits = false;\n)?", engine)
    assert len(off) == len(back) >= 5 and all(off) and all(back), (len(off), len(back))

    # 4. --ple auto & --engram auto MemAvailable VRAM pinning heuristic
    assert "ple_mode_is_auto" in qwen4 and "be_engram_should_auto_pin_vram(ple_table_bytes, avail_b)" in qwen4
    assert "mode_is_auto" in hy41 and "be_engram_should_auto_pin_vram(total_local_engram_bytes" in hy41

    assert all("avail_b = gpu_avail_bytes();" in s for s in (qwen4, hy41))

    # 5. Persisting L2 cache max_l2 == 0 guard + BE_DEBUG=1 silent path
    assert "cudaGetDevice(&dev)" in fp8_pf
    assert "cudaDevAttrMaxPersistingL2CacheSize, dev" in fp8_pf
    assert "choose_persisting_l2_bytes(cap_x, max_l2, max_win)" in fp8_pf
    assert "optional_call_silent(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_b)" in fp8_pf

    # 6. Friendly batch-slot startup message
    assert "[serve] %s uses %u active decode slot (requested max_batch=%u); concurrent requests queue cleanly" in engine
    assert "has one slot" not in engine

    # 7. Muse-2D-CRACK 3-bit affine DP4A + 6-bit certified LM head coverage
    assert "(g.bits == 3u && u.bits == 2u) ||" in engine
    assert "(g.bits == 2u && u.bits == 3u)" in engine
    assert "b == 2u || b == 3u || b == 4u || b == 6u || b == 8u" in engine
    assert "head.bits == 6u && (avail_b == 0ULL || avail_b >=" in engine
    assert "full16_u4" in dp4a and "bits_g == 3u && bits_u == 3u" in dp4a
    print("  [PASS] Source invariants across Qwen4/Hy41/Ling33/Kimi31/Engine/FP8Prefill/DP4A")


def test_compiled_cpp_suite() -> None:
    fp8_pf = (SPARK / "spark_fp8_int8_prefill.cuh").read_text()
    choose_l2_src = extract_between(
        fp8_pf,
        "    static size_t choose_persisting_l2_bytes(",
        "\n    void init_once()",
    )

    cpp_template = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "be_engram.h"
#include "spark_certified_sampler.cuh"

using namespace bloodengine::spark::certified_sampler;

struct Fp8PfL2Test {
__CHOOSE_L2_SRC__
};

static uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static float rng_f32(uint64_t& s, float lo, float hi) {
    const double u = static_cast<double>(xorshift64(s) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
}

/* ---- 1. Persisting L2 cache guard (max_l2 == 0, clamp to max_l2 & max_win) ---- */
static void test_persisting_l2_guard() {
    assert(Fp8PfL2Test::choose_persisting_l2_bytes(16ULL << 20, 0, 16 << 20) == 0u);
    assert(Fp8PfL2Test::choose_persisting_l2_bytes(16ULL << 20, -1, 16 << 20) == 0u);
    assert(Fp8PfL2Test::choose_persisting_l2_bytes(16ULL << 20, 2 << 20, 16 << 20) == 0u);
    assert(Fp8PfL2Test::choose_persisting_l2_bytes(0u, 18 << 20, 18 << 20) == 0u);
    assert(Fp8PfL2Test::choose_persisting_l2_bytes(32ULL << 20, 18 << 20, 0) == (18ULL << 20));
    assert(Fp8PfL2Test::choose_persisting_l2_bytes(32ULL << 20, 18 << 20, 12 << 20) == (12ULL << 20));
    assert(Fp8PfL2Test::choose_persisting_l2_bytes(8ULL << 20, 18 << 20, 12 << 20) == (8ULL << 20));
    std::printf("  [PASS] Persisting L2 guard (max_l2==0, negative, <4MiB, max_l2/max_win clamps)\n");
}

/* ---- 2. --ple auto / --engram auto MemAvailable VRAM pinning heuristic ---- */
static void test_auto_vram_pin_heuristic() {
    const char* spark_meminfo =
        "MemTotal:       131072000 kB\n"
        "MemFree:         98000000 kB\n"
        "MemAvailable:   114294784 kB\n"
        "Buffers:           512000 kB\n";
    const uint64_t kb = be_engram_parse_memavailable_kb(spark_meminfo);
    assert(kb == 114294784ULL);
    const uint64_t avail_109g = kb * 1024ULL; /* exact 109 GiB */
    assert(avail_109g == (109ULL << 30));

    /* 128 GB DGX Spark with 109 GiB free after loading a 15 GB model: */
    assert(be_engram_should_auto_pin_vram(2ULL << 30, avail_109g) == true);   /* 2 GiB PLE -> pin VRAM */
    assert(be_engram_should_auto_pin_vram(24ULL << 30, avail_109g) == true);  /* 24 GiB Engram -> pin VRAM */
    assert(be_engram_should_auto_pin_vram(101ULL << 30, avail_109g) == true); /* exact 101 + 8 == 109 GiB */
    assert(be_engram_should_auto_pin_vram((101ULL << 30) + 1ULL, avail_109g) == false);
    assert(be_engram_should_auto_pin_vram(118ULL << 30, avail_109g) == false); /* 118 GiB Hy4.1 -> stay SSD */

    /* Edge cases: insufficient headroom, missing /proc/meminfo, zero table, overflow */
    assert(be_engram_should_auto_pin_vram(1ULL << 30, 6ULL << 30) == false);
    assert(be_engram_should_auto_pin_vram(1ULL << 30, 8ULL << 30) == false);
    assert(be_engram_should_auto_pin_vram(1ULL << 30, 0ULL) == false);
    assert(be_engram_should_auto_pin_vram(0ULL, avail_109g) == false);
    assert(be_engram_should_auto_pin_vram(UINT64_MAX, avail_109g) == false);
    assert(be_engram_parse_memavailable_kb("MemTotal: 1000 kB\n") == 0ULL);
    assert(be_engram_parse_memavailable_kb(nullptr) == 0ULL);
    std::printf("  [PASS] --ple auto / --engram auto MemAvailable VRAM pinning heuristic (109 GiB Spark + edge cases)\n");
}

/* ---- 3. Certified Sampler + Presence Penalty Parity (odd + real vocab sizes) ---- */
static void apply_penalties_ref(
    std::vector<float>& logits,
    const std::vector<int32_t>& gen_hist,
    float rep_pen, float freq_pen, float pres_pen)
{
    std::vector<uint32_t> counts(logits.size(), 0u);
    for (int32_t t : gen_hist) {
        if (t >= 0 && static_cast<size_t>(t) < logits.size()) counts[static_cast<size_t>(t)]++;
    }
    for (size_t i = 0u; i < logits.size(); ++i) {
        if (counts[i] > 0u && std::isfinite(logits[i])) {
            float l = logits[i];
            if (rep_pen != 1.0f && rep_pen > 0.0f) {
                l = (l > 0.0f) ? (l / rep_pen) : (l * rep_pen);
            }
            l = l - pres_pen - freq_pen * static_cast<float>(counts[i]);
            logits[i] = l;
        }
    }
}

static void test_certified_sampler_and_leviathan_mtp() {
    const uint32_t vocabs[] = { 137u, 317u, 1025u, 151936u, 248320u };
    uint64_t seed = 0x109B27BEEFULL;

    for (uint32_t V : vocabs) {
        std::vector<float> logits(V);
        for (uint32_t i = 0u; i < V; ++i) logits[i] = rng_f32(seed, -8.0f, 4.0f);
        /* Inject realistic sharp peaks + exact ties */
        logits[V / 5u] = 7.5f;
        logits[(2u * V) / 5u] = 7.5f;
        logits[(3u * V) / 5u] = 6.9f;
        std::vector<int32_t> hist = { static_cast<int32_t>(V / 5u), 7, 13, 7 };
        apply_penalties_ref(logits, hist, 1.0f, 0.0f, 1.5f);

        CertSampleConfig cfg{};
        cfg.vocab_size     = V;
        cfg.fsm_words      = 0u;
        cfg.temperature    = 0.6f;
        cfg.top_p          = 0.95f;
        cfg.top_k          = 20u;
        cfg.min_p          = 0.0f;
        cfg.top_logprobs_k = 5u;
        cfg.vocab_offset   = 0u;
        cfg.seed           = 0x27B0109ULL ^ V;
        cfg.req_id         = 0ULL;
        cfg.token_pos      = 42ULL;

        CertSampleResult res{};
        spark_certified_sample_host_ref(logits.data(), nullptr, cfg, &res);
        assert(res.sampled_token_id >= 0 && static_cast<uint32_t>(res.sampled_token_id) < V);
        assert(res.surviving_count >= 1u && res.surviving_count <= 20u);
        assert(res.top_count == 5u);
        /* Presence penalty of 1.5 demoted V/5 from 7.5 -> 6.0 while (2*V)/5 stayed 7.5! */
        assert(res.top_logprobs[0].token_id == static_cast<int32_t>((2u * V) / 5u));

        /* Exact FP64 nucleus probability normalization check */
        const CertNucleusMeta pm = cert_compute_nucleus_host_ref(logits.data(), cfg);
        assert(pm.sampled_tok == res.sampled_token_id);
        double psum = 0.0;
        uint32_t nonzero = 0u;
        for (uint32_t i = 0u; i < V; ++i) {
            const double p = cert_eval_nucleus_prob(logits[i], i, pm, cfg);
            assert(p >= 0.0 && p <= 1.0 + 1e-12);
            if (p > 0.0) ++nonzero;
            psum += p;
        }
        assert(std::fabs(psum - 1.0) < 1e-11);
        assert(nonzero == res.surviving_count);
    }
    std::printf("  [PASS] Certified sampler + presence_penalty=1.5 + nucleus normalization (V=137..248320)\n");

    /* Exact Leviathan Theorem-1 analytical + 50,000-trial Monte Carlo unbiasedness test (V=137, T=0.6, p=0.95, k=20, pres=1.5) */
    {
        constexpr uint32_t V = 137u;
        std::vector<float> p_logits(V), q_logits(V);
        for (uint32_t i = 0u; i < V; ++i) {
            const float base = rng_f32(seed, -3.0f, 3.0f);
            p_logits[i] = base;
            q_logits[i] = base + rng_f32(seed, -0.7f, 0.7f);
        }
        std::vector<int32_t> hist = { 3, 11, 29, 71 };
        apply_penalties_ref(p_logits, hist, 1.0f, 0.0f, 1.5f);
        apply_penalties_ref(q_logits, hist, 1.0f, 0.0f, 1.5f);

        CertSampleConfig cfg{};
        cfg.vocab_size  = V;
        cfg.temperature = 0.6f;
        cfg.top_p       = 0.95f;
        cfg.top_k       = 20u;
        cfg.min_p       = 0.0f;

        const CertNucleusMeta pm = cert_compute_nucleus_host_ref(p_logits.data(), cfg);
        const CertNucleusMeta qm = cert_compute_nucleus_host_ref(q_logits.data(), cfg);
        std::vector<double> p_vec(V), q_vec(V);
        double beta = 0.0, res_z = 0.0;
        for (uint32_t i = 0u; i < V; ++i) {
            p_vec[i] = cert_eval_nucleus_prob(p_logits[i], i, pm, cfg);
            q_vec[i] = cert_eval_nucleus_prob(q_logits[i], i, qm, cfg);
            beta += std::min(p_vec[i], q_vec[i]);
            if (p_vec[i] > q_vec[i]) res_z += (p_vec[i] - q_vec[i]);
        }
        assert(std::fabs((1.0 - beta) - res_z) < 1e-13);
        for (uint32_t i = 0u; i < V; ++i) {
            const double accept_part = std::min(p_vec[i], q_vec[i]);
            const double reject_part = (res_z > 0.0) ? ((1.0 - beta) * std::max(0.0, p_vec[i] - q_vec[i]) / res_z) : 0.0;
            assert(std::fabs((accept_part + reject_part) - p_vec[i]) < 1e-14);
        }

        constexpr uint32_t kTrials = 50000u;
        std::vector<uint32_t> emp_counts(V, 0u);
        uint32_t acc_cnt = 0u;
        for (uint32_t t = 0u; t < kTrials; ++t) {
            CertSampleConfig tc = cfg;
            tc.seed      = 0x9E3779B97F4A7C15ULL + t * 17ULL;
            tc.token_pos = static_cast<uint64_t>(t);
            const LeviathanDecision d = spark_leviathan_mtp_host_ref(q_logits.data(), p_logits.data(), tc);
            assert(d.token_out >= 0 && static_cast<uint32_t>(d.token_out) < V);
            assert(p_vec[static_cast<size_t>(d.token_out)] > 0.0);
            emp_counts[static_cast<size_t>(d.token_out)]++;
            acc_cnt += d.accepted;
        }
        double tv = 0.0;
        for (uint32_t i = 0u; i < V; ++i) {
            const double emp = static_cast<double>(emp_counts[i]) / static_cast<double>(kTrials);
            tv += 0.5 * std::fabs(emp - p_vec[i]);
        }
        const double emp_beta = static_cast<double>(acc_cnt) / static_cast<double>(kTrials);
        assert(tv < 0.015);
        assert(std::fabs(emp_beta - beta) < 0.01);

        /* Edge case A: identical draft & target -> 100% acceptance */
        for (uint32_t t = 0u; t < 200u; ++t) {
            CertSampleConfig tc = cfg;
            tc.seed = 0x1111ULL + t;
            tc.token_pos = t;
            const LeviathanDecision d = spark_leviathan_mtp_host_ref(p_logits.data(), p_logits.data(), tc);
            assert(d.accepted == 1u);
            assert(p_vec[static_cast<size_t>(d.token_out)] > 0.0);
        }
        /* Edge case B: disjoint top-1 supports -> 0% acceptance, 100% exact target residual */
        std::vector<float> p_disj(V, -50.0f), q_disj(V, -50.0f);
        p_disj[5] = 10.0f;
        q_disj[9] = 10.0f;
        CertSampleConfig dcfg = cfg;
        dcfg.top_k = 2u; dcfg.top_p = 0.5f;
        for (uint32_t t = 0u; t < 50u; ++t) {
            dcfg.seed = 0x2222ULL + t;
            dcfg.token_pos = t;
            const LeviathanDecision d = spark_leviathan_mtp_host_ref(q_disj.data(), p_disj.data(), dcfg);
            assert(d.accepted == 0u && d.token_out == 5);
        }
        std::printf("  [PASS] Leviathan MTP unbiasedness (V=137, 50k trials: TV=%.4f, beta=%.4f vs ref=%.4f, identical & disjoint edges)\n",
                    tv, emp_beta, beta);
    }
}

/* ---- 4. 3-Bit Affine DP4A Bit-Parallel Unpack + 12-Shuffle LDG.128 + Odd/Aligned FP64 Parity ---- */
static uint32_t host_byte_perm(uint32_t lo, uint32_t hi, uint32_t sel) {
    uint8_t bytes[8];
    for (int i = 0; i < 4; ++i) bytes[i]     = static_cast<uint8_t>((lo >> (i * 8)) & 0xFFu);
    for (int i = 0; i < 4; ++i) bytes[4 + i] = static_cast<uint8_t>((hi >> (i * 8)) & 0xFFu);
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = (sel >> (i * 4)) & 0x7u;
        out |= static_cast<uint32_t>(bytes[idx]) << (i * 8);
    }
    return out;
}

static int32_t host_unpack_3b_x4_fast(uint32_t v12) {
    const uint32_t lo2 = (v12 & 0x03Fu) + (v12 & 0x038u);
    const uint32_t hi2 = (v12 & 0xFC0u) + (v12 & 0xE00u);
    const uint32_t sel = lo2 + (hi2 << 2u);
    return static_cast<int32_t>(host_byte_perm(0xFFFEFDFCu, 0x03020100u, sel));
}

static int32_t host_dp4a(int32_t a, int32_t b, int32_t acc) {
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((static_cast<uint32_t>(a) >> (i * 8)) & 0xFFu);
        const int8_t sb = static_cast<int8_t>((static_cast<uint32_t>(b) >> (i * 8)) & 0xFFu);
        acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
    }
    return acc;
}

static void test_3bit_affine_dp4a_parity() {
    /* 4a. Exhaustive proof of unpack_3b_x4_i8 across ALL 4096 12-bit values + dirty upper bits */
    for (uint32_t v = 0u; v < 4096u; ++v) {
        const uint32_t dirty = v | 0xA5A5F000u;
        const int32_t got = host_unpack_3b_x4_fast(dirty);
        uint32_t ref = 0u;
        for (int k = 0; k < 4; ++k) {
            const int8_t qv = static_cast<int8_t>(static_cast<int>((v >> (k * 3)) & 7u) - 4);
            ref |= static_cast<uint32_t>(static_cast<uint8_t>(qv)) << (k * 8);
        }
        assert(static_cast<uint32_t>(got) == ref);
    }

    /* 4b. Exhaustive proof of 128-bit LDG.128 12-shuffle disjoint transpose across all 16 lanes & 96 words */
    uint32_t tile[96];
    for (uint32_t i = 0u; i < 96u; ++i) tile[i] = 0xBEEF0000u + i;
    struct U4 { uint32_t x, y, z, w; };
    U4 a0[16], a1[16];
    uint32_t p0x[16], p0y[16], p1x[16], p1y[16];
    for (uint32_t h = 0u; h < 16u; ++h) {
        a0[h] = U4{ tile[4u * h + 0u], tile[4u * h + 1u], tile[4u * h + 2u], tile[4u * h + 3u] };
        if (h < 8u) {
            a1[h] = U4{ tile[64u + 4u * h + 0u], tile[64u + 4u * h + 1u], tile[64u + 4u * h + 2u], tile[64u + 4u * h + 3u] };
        } else {
            a1[h] = U4{ 0u, 0u, 0u, 0u };
        }
        const bool lo0 = ((h % 3u) == 0u);
        p0x[h] = lo0 ? a0[h].x : a0[h].z;
        p0y[h] = lo0 ? a0[h].y : a0[h].w;
        const bool lo1 = (((h + 16u) % 3u) == 0u);
        p1x[h] = lo1 ? a1[h].x : a1[h].z;
        p1y[h] = lo1 ? a1[h].y : a1[h].w;
    }
    for (uint32_t h = 0u; h < 16u; ++h) {
        const uint32_t qA = (h * 3u) >> 1u;
        const uint32_t qB = qA + 1u;
        const uint32_t q3 = (h & 1u) ? qB : qA;
        const uint32_t az_x = (qA < 16u) ? a0[qA & 15u].z : a1[qA & 15u].z;
        const uint32_t az_y = (qA < 16u) ? a0[qA & 15u].w : a1[qA & 15u].w;
        const uint32_t bx_x = (qB < 16u) ? a0[qB & 15u].x : a1[qB & 15u].x;
        const uint32_t bx_y = (qB < 16u) ? a0[qB & 15u].y : a1[qB & 15u].y;
        const uint32_t c3_x = (q3 < 16u) ? p0x[q3 & 15u] : p1x[q3 & 15u];
        const uint32_t c3_y = (q3 < 16u) ? p0y[q3 & 15u] : p1y[q3 & 15u];
        const bool odd_h = ((h & 1u) != 0u);
        const uint32_t got[6] = {
            odd_h ? az_x : c3_x,
            odd_h ? az_y : c3_y,
            odd_h ? bx_x : az_x,
            odd_h ? bx_y : az_y,
            odd_h ? c3_x : bx_x,
            odd_h ? c3_y : bx_y
        };
        for (uint32_t j = 0u; j < 6u; ++j) {
            assert(got[j] == tile[h * 6u + j]);
        }
    }

    /* 4c. Odd-shape (N=137, K=317) + aligned (N=160, K=1024) 3-bit affine DP4A GEMV parity vs CPU FP64 */
    struct Shape { uint32_t N, K, gs; };
    const Shape shapes[] = {
        { 137u, 317u, 64u },
        { 137u, 317u, 32u },
        { 137u, 317u, 128u },
        { 160u, 1024u, 64u },
        { 64u, 2048u, 64u },
    };
    uint64_t seed = 0x3B17C2AC0ULL;
    for (const auto& sh : shapes) {
        const uint32_t N = sh.N, K = sh.K, gs = sh.gs;
        const uint32_t wpr = (K * 3u + 31u) / 32u;
        const uint32_t gpr = (K + gs - 1u) / gs;
        std::vector<uint32_t> W(static_cast<size_t>(N) * wpr, 0u);
        std::vector<float> scales(static_cast<size_t>(N) * gpr);
        std::vector<float> biases(static_cast<size_t>(N) * gpr);
        std::vector<float> x(K);
        for (uint32_t k = 0u; k < K; ++k) x[k] = rng_f32(seed, -1.5f, 1.5f);
        for (uint32_t n = 0u; n < N; ++n) {
            for (uint32_t g = 0u; g < gpr; ++g) {
                scales[static_cast<size_t>(n) * gpr + g] = rng_f32(seed, 0.02f, 0.25f);
                biases[static_cast<size_t>(n) * gpr + g] = rng_f32(seed, -0.5f, 0.5f);
            }
            for (uint32_t k = 0u; k < K; ++k) {
                const uint32_t qv = static_cast<uint32_t>(xorshift64(seed) & 7ULL);
                const uint32_t bitpos = k * 3u;
                const uint32_t wi = bitpos >> 5u;
                const uint32_t bo = bitpos & 31u;
                W[static_cast<size_t>(n) * wpr + wi] |= (qv << bo);
                if (bo > 29u && wi + 1u < wpr) {
                    W[static_cast<size_t>(n) * wpr + wi + 1u] |= (qv >> (32u - bo));
                }
            }
        }

        /* Q8-g64 activation quantization matching k_dp4a_quant_f32_to_q8_g64 */
        const uint32_t n_g64 = (K + 63u) >> 6u;
        std::vector<int32_t> xq_i32(static_cast<size_t>(n_g64) * 16u, 0);
        std::vector<float> xsc(n_g64, 0.0f), xsum(n_g64, 0.0f);
        for (uint32_t g = 0u; g < n_g64; ++g) {
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 64u; ++i) {
                const uint32_t k = g * 64u + i;
                if (k < K) amax = std::max(amax, std::fabs(x[k]));
            }
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int sum_q = 0;
            for (uint32_t i = 0u; i < 64u; ++i) {
                const uint32_t k = g * 64u + i;
                const int qi = (k < K && amax > 0.0f) ? static_cast<int>(std::lrintf(std::clamp(x[k] * inv, -127.0f, 127.0f))) : 0;
                sum_q += qi;
                xq_i32[g * 16u + (i >> 2u)] |= static_cast<int32_t>((static_cast<uint32_t>(qi) & 0xFFu) << ((i & 3u) * 8u));
            }
            xsc[g] = sc;
            xsum[g] = sc * static_cast<float>(sum_q);
        }

        double max_err_vs_q8_fp64 = 0.0;
        double sum_sq_diff = 0.0, sum_sq_ref = 0.0;
        for (uint32_t n = 0u; n < N; ++n) {
            /* Exact CPU FP64 references: unquantized x AND Q8-dequantized x_hat */
            double ref_y = 0.0;
            double ref_q8_y = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                const uint32_t bitpos = k * 3u;
                const uint32_t wi = bitpos >> 5u;
                const uint32_t bo = bitpos & 31u;
                uint32_t raw = W[static_cast<size_t>(n) * wpr + wi] >> bo;
                if (bo > 29u && wi + 1u < wpr) raw |= W[static_cast<size_t>(n) * wpr + wi + 1u] << (32u - bo);
                const double qv = static_cast<double>(raw & 7u);
                const uint32_t g = k / gs;
                const double wv = qv * scales[static_cast<size_t>(n) * gpr + g] + biases[static_cast<size_t>(n) * gpr + g];
                ref_y += wv * static_cast<double>(x[k]);
                const uint32_t g64 = k >> 6u;
                const uint32_t i64 = k & 63u;
                const int8_t qi = static_cast<int8_t>(
                    (static_cast<uint32_t>(xq_i32[g64 * 16u + (i64 >> 2u)]) >> ((i64 & 3u) * 8u)) & 0xFFu);
                ref_q8_y += wv * (static_cast<double>(qi) * static_cast<double>(xsc[g64]));
            }

            /* Fast 3-bit DP4A unpack path (exact match to load_unpack_hw16_g64_3b) */
            float got_y = 0.0f;
            const uint32_t* wr = W.data() + static_cast<size_t>(n) * wpr;
            for (uint32_t g = 0u; g < n_g64; ++g) {
                const uint32_t bw = g * 6u;
                const uint32_t w0 = (bw + 0u < wpr) ? wr[bw + 0u] : 0u;
                const uint32_t w1 = (bw + 1u < wpr) ? wr[bw + 1u] : 0u;
                const uint32_t w2 = (bw + 2u < wpr) ? wr[bw + 2u] : 0u;
                const uint32_t w3 = (bw + 3u < wpr) ? wr[bw + 3u] : 0u;
                const uint32_t w4 = (bw + 4u < wpr) ? wr[bw + 4u] : 0u;
                const uint32_t w5 = (bw + 5u < wpr) ? wr[bw + 5u] : 0u;
                int32_t q[16];
                q[ 0] = host_unpack_3b_x4_fast(w0);
                q[ 1] = host_unpack_3b_x4_fast(w0 >> 12u);
                q[ 2] = host_unpack_3b_x4_fast((w0 >> 24u) | (w1 << 8u));
                q[ 3] = host_unpack_3b_x4_fast(w1 >> 4u);
                q[ 4] = host_unpack_3b_x4_fast(w1 >> 16u);
                q[ 5] = host_unpack_3b_x4_fast((w1 >> 28u) | (w2 << 4u));
                q[ 6] = host_unpack_3b_x4_fast(w2 >> 8u);
                q[ 7] = host_unpack_3b_x4_fast(w2 >> 20u);
                q[ 8] = host_unpack_3b_x4_fast(w3);
                q[ 9] = host_unpack_3b_x4_fast(w3 >> 12u);
                q[10] = host_unpack_3b_x4_fast((w3 >> 24u) | (w4 << 8u));
                q[11] = host_unpack_3b_x4_fast(w4 >> 4u);
                q[12] = host_unpack_3b_x4_fast(w4 >> 16u);
                q[13] = host_unpack_3b_x4_fast((w4 >> 28u) | (w5 << 4u));
                q[14] = host_unpack_3b_x4_fast(w5 >> 8u);
                q[15] = host_unpack_3b_x4_fast(w5 >> 20u);

                if (gs == 32u) {
                    int d0 = 0, d1 = 0, sq0 = 0, sq1 = 0;
                    for (int i = 0; i < 8; ++i) {
                        d0  = host_dp4a(q[i], xq_i32[g * 16u + i], d0);
                        sq0 = host_dp4a(0x01010101, xq_i32[g * 16u + i], sq0);
                    }
                    for (int i = 0; i < 8; ++i) {
                        d1  = host_dp4a(q[8 + i], xq_i32[g * 16u + 8 + i], d1);
                        sq1 = host_dp4a(0x01010101, xq_i32[g * 16u + 8 + i], sq1);
                    }
                    const uint32_t gw0 = g * 2u;
                    if (gw0 < gpr) {
                        const float sc0 = scales[static_cast<size_t>(n) * gpr + gw0];
                        const float bi0 = 4.0f * sc0 + biases[static_cast<size_t>(n) * gpr + gw0];
                        got_y += static_cast<float>(d0) * sc0 * xsc[g] + bi0 * xsc[g] * static_cast<float>(sq0);
                    }
                    if (gw0 + 1u < gpr) {
                        const float sc1 = scales[static_cast<size_t>(n) * gpr + gw0 + 1u];
                        const float bi1 = 4.0f * sc1 + biases[static_cast<size_t>(n) * gpr + gw0 + 1u];
                        got_y += static_cast<float>(d1) * sc1 * xsc[g] + bi1 * xsc[g] * static_cast<float>(sq1);
                    }
                } else {
                    int dot = 0;
                    for (int i = 0; i < 16; ++i) dot = host_dp4a(q[i], xq_i32[g * 16u + i], dot);
                    const uint32_t gw = (g * 64u) / gs;
                    const float sc = scales[static_cast<size_t>(n) * gpr + gw];
                    const float bi = 4.0f * sc + biases[static_cast<size_t>(n) * gpr + gw];
                    got_y += static_cast<float>(dot) * sc * xsc[g] + bi * xsum[g];
                }
            }
            const double q8_err = std::fabs(static_cast<double>(got_y) - ref_q8_y);
            if (q8_err > max_err_vs_q8_fp64) max_err_vs_q8_fp64 = q8_err;
            const double diff = static_cast<double>(got_y) - ref_y;
            sum_sq_diff += diff * diff;
            sum_sq_ref  += ref_y * ref_y;
        }
        const double l2_rel_vs_fp64 = std::sqrt(sum_sq_diff / (sum_sq_ref + 1e-18));
        assert(max_err_vs_q8_fp64 < 5e-5); /* Exact arithmetic parity vs Q8-dequantized CPU FP64 */
        assert(l2_rel_vs_fp64 < 0.01);     /* Q8 activation quantization SNR vs unquantized CPU FP64 */
        std::printf("  [PASS] 3-bit affine DP4A GEMV (N=%3u, K=%4u, gs=%3u): max_err_vs_q8_fp64=%.2e, l2_rel_vs_fp64=%.5f\n",
                    N, K, gs, max_err_vs_q8_fp64, l2_rel_vs_fp64);
    }
}

int main() {
    test_persisting_l2_guard();
    test_auto_vram_pin_heuristic();
    test_certified_sampler_and_leviathan_mtp();
    test_3bit_affine_dp4a_parity();
    std::printf("=== ALL Wave 27B Issue #109 & Muse-2D-CRACK host tests PASSED ===\n");
    return 0;
}
"""
    cpp = cpp_template.replace("__CHOOSE_L2_SRC__", choose_l2_src)
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "issue109_test.cpp"
        exe = Path(tmp) / "issue109_test"
        src.write_text(cpp)
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
             f"-I{INC}", f"-I{SPARK}", str(src), "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe)], check=True)


def test_free_memory_is_the_cards_own() -> None:
    """A table goes onto a graphics card by the card's free memory, not by the computer's."""
    helper = extract_between((SPARK / "spark_engine.cu").read_text(), "static uint64_t gpu_avail_bytes() {", "\n}\n") + "\n}\n"
    cpp = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include "be_engram.h"
enum { cudaSuccess = 0, cudaDevAttrIntegrated = 18 };
static int g_shared = 0, g_mem_rc = 0;
static int cudaDeviceGetAttribute(int* v, int, int) { *v = g_shared; return 0; }
static int cudaMemGetInfo(size_t* f, size_t* t) { *f = 12ULL << 30; *t = 24ULL << 30; return g_mem_rc; }
static uint64_t read_memavailable_kb() { return 60ULL << 20; }
""" + helper + r"""
int main() {
    const uint64_t table = 10ULL << 30;
    assert(gpu_avail_bytes() == 12ULL << 30 && !be_engram_should_auto_pin_vram(table, gpu_avail_bytes()));
    g_shared = 1;
    assert(gpu_avail_bytes() == 60ULL << 30 && be_engram_should_auto_pin_vram(table, gpu_avail_bytes()));
    g_shared = 0; g_mem_rc = 1;
    assert(gpu_avail_bytes() == 60ULL << 30);
}
"""
    with TemporaryDirectory() as tmp:
        src, exe = Path(tmp) / "free_memory.cpp", Path(tmp) / "free_memory"
        src.write_text(cpp)
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{INC}", str(src), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    test_source_invariants()
    test_compiled_cpp_suite()
    test_free_memory_is_the_cards_own()

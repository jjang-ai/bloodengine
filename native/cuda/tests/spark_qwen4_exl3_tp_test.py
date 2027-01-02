"""Parity & audit test suite for Wave 32A Qwen4 EXL3 roofline kernels & universal TP=1/2/3/4 sharding.

Always runs pure-host TP/codec/alignment/wiring checks with a standard C++17 compiler.
When `nvcc` and a CUDA GPU are available, also compiles and executes live CUDA parity tests
against exact CPU FP64 / host references for:
  1. TP=1/2/3/4 QSA Case-B Replicated-KV (Hq=16, Hkv=2 -> {6,5,5}) on odd lengths 137 & 317
     (sparse_sdpa, splitkv, sparse_tc_prefill, bq16_verify, tq4, batched_ragged).
  2. GGUF `ffn_down_shexp` qk=256 TP=4 alignment guard (512/4=128 fallback, zero crash) +
     JANGT/EXL3/gs=128 alignment guard + uneven Block-16 cyclic `lm_head` TP=3.
  3. GPU in-graph `k_q4_exl3_embed_lookup_pdl` & EXL3 VRAM PLE (`is_affine==8`) vs host reference.
  4. EXL3/F16/BF16 `hc.up` K=16 (gs=16) & K=256 (gs=32) Affine-8 repack + 6-row/CTA mHC collapse
     (0-ULP M=1 == M=2 Law-7 parity).
  5. Fused EXL3 `bits2 in {8, 10, 12, 16}` GEMV (`M=1..16` 0-ULP Law-7) + `Q4_PLANAR_EXL3`
     exact argmax parity against full EXL3 matvec reference.
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

SPARK_DIR = Path(__file__).resolve().parents[1] / "spark"
QWEN4_CUH = SPARK_DIR / "spark_qwen4.cuh"
FRONTIER_CUH = SPARK_DIR / "spark_frontier_qwen4.cuh"

HOST_TEST_CPP = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace bloodengine::spark::qwen4 {
__TP_HELPERS__
} // namespace bloodengine::spark::qwen4

int main() {
    using namespace bloodengine::spark::qwen4;

    /* 1. Universal TP=1/2/3/4 QSA Head Split (Hq=16, Hkv=2) */
    {
        auto s1 = q4_tp_qsa_head_split(16u, 2u, 0u, 1u);
        assert(s1.ok && !s1.kv_replicated && s1.hq_loc == 16u && s1.hkv_loc == 2u && s1.q_head_start == 0u && s1.global_gqa == 8u);

        for (uint32_t r = 0u; r < 2u; ++r) {
            auto s2 = q4_tp_qsa_head_split(16u, 2u, r, 2u);
            assert(s2.ok && !s2.kv_replicated && s2.hq_loc == 8u && s2.hkv_loc == 1u &&
                   s2.kv_parts == 2u && s2.kv_rank == r && s2.q_head_start == r * 8u);
        }

        /* TP=3 Case-B replicated-KV: {6, 5, 5} Q heads -> {1536, 1280, 1280} (all 256-aligned!) */
        const uint32_t exp_hq[3] = { 6u, 5u, 5u };
        const uint32_t exp_q0[3] = { 0u, 6u, 11u };
        uint32_t sum_hq = 0u;
        for (uint32_t r = 0u; r < 3u; ++r) {
            auto s3 = q4_tp_qsa_head_split(16u, 2u, r, 3u);
            assert(s3.ok && s3.kv_replicated);
            assert(s3.hq_loc == exp_hq[r]);
            assert(s3.q_head_start == exp_q0[r]);
            assert(s3.hkv_loc == 2u && s3.kv_parts == 1u && s3.kv_rank == 0u && s3.global_gqa == 8u);
            assert(((s3.hq_loc * 256u) % 256u) == 0u);
            sum_hq += s3.hq_loc;
        }
        assert(sum_hq == 16u);

        /* TP=4 Case-A: {4,4,4,4} Q heads, kv_parts=2, kv_rank={0,0,1,1} */
        for (uint32_t r = 0u; r < 4u; ++r) {
            auto s4 = q4_tp_qsa_head_split(16u, 2u, r, 4u);
            assert(s4.ok && !s4.kv_replicated && s4.hq_loc == 4u && s4.hkv_loc == 1u &&
                   s4.kv_parts == 2u && s4.kv_rank == (r / 2u) && s4.q_head_start == r * 4u);
        }
    }

    /* 2. True Codec Column-Shard Alignment Guard for Shared Expert (`ffn_down_shexp` / `down_proj`) */
    {
        const uint32_t a_qk256 = q4_codec_col_shard_align(Q4_ALIGN_GGUF_QK256);
        const uint32_t a_qk32  = q4_codec_col_shard_align(Q4_ALIGN_GGUF_QK32);
        const uint32_t a_exl3  = q4_codec_col_shard_align(Q4_ALIGN_EXL3);
        const uint32_t a_jangt = q4_codec_col_shard_align(Q4_ALIGN_JANGT);
        const uint32_t a_g128  = q4_codec_col_shard_align(Q4_ALIGN_AFFINE, 128u);
        const uint32_t a_g64   = q4_codec_col_shard_align(Q4_ALIGN_AFFINE, 64u);
        const uint32_t a_g32   = q4_codec_col_shard_align(Q4_ALIGN_AFFINE, 32u);
        assert(a_qk256 == 256u && a_qk32 == 32u && a_exl3 == 128u && a_jangt == 128u);
        assert(a_g128 == 128u && a_g64 == 64u && a_g32 == 32u);

        /* Qwen4 GGUF Q4_K/Q6_K/IQ/TQ shared_inter=512 at TP=4 -> 512/4=128 < 256 -> MUST NOT shard! */
        assert(!q4_shared_expert_can_shard(512u, 4u, a_qk256));
        assert( q4_shared_expert_can_shard(512u, 2u, a_qk256));
        assert(!q4_shared_expert_can_shard(512u, 3u, a_qk256));
        assert( q4_shared_expert_can_shard(512u, 4u, a_qk32));

        /* JANGT / EXL3 / gs=128 when si_full=256, TP=4 -> 256/4=64 < 128 -> MUST NOT shard! */
        assert(!q4_shared_expert_can_shard(256u, 4u, a_g128));
        assert(!q4_shared_expert_can_shard(256u, 4u, a_jangt));
        assert(!q4_shared_expert_can_shard(256u, 4u, a_exl3));
        assert( q4_shared_expert_can_shard(512u, 4u, a_exl3));
        assert( q4_shared_expert_can_shard(256u, 4u, a_g64));
        assert(!q4_shared_expert_can_shard(256u, 4u, a_qk256));
    }

    /* 3. Uneven Block-16 Cyclic LM Head Row Partitioning (V=248320 on TP=1/2/3/4) */
    {
        const uint32_t V = 248320u;
        for (uint32_t ws : { 1u, 2u, 3u, 4u }) {
            std::vector<uint8_t> seen(V, 0u);
            uint32_t tot = 0u;
            for (uint32_t rk = 0u; rk < ws; ++rk) {
                const uint32_t n_loc = q4_b16_local_rows(V, rk, ws);
                assert((n_loc & 15u) == 0u);
                tot += n_loc;
                if (ws == 3u) {
                    const uint32_t exp3[3] = { 82784u, 82768u, 82768u };
                    assert(n_loc == exp3[rk]);
                }
                for (uint32_t r = 0u; r < n_loc; ++r) {
                    const uint32_t gr = ((((r >> 4u) * ws + rk) << 4u) + (r & 15u));
                    assert(gr < V && seen[gr] == 0u);
                    seen[gr] = 1u;
                }
            }
            assert(tot == V);
            for (uint32_t v = 0u; v < V; ++v) assert(seen[v] == 1u);
        }
    }

    std::puts("PASS host TP=1/2/3/4 QSA, GGUF shexp alignment, and Block-16 lm_head checks");
    return 0;
}
"""

CUDA_TEST_CU = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "spark_qwen4.cuh"

using namespace bloodengine::spark::qwen4;

static void check_cuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

static void host_fwht_128_f64(double* x) {
    for (uint32_t st = 1u; st < 128u; st <<= 1u) {
        for (uint32_t b = 0u; b < 128u; b += (st << 1u)) {
            for (uint32_t k = 0u; k < st; ++k) {
                const double a = x[b + k];
                const double c = x[b + k + st];
                x[b + k]      = a + c;
                x[b + k + st] = a - c;
            }
        }
    }
}

/* Exact CPU FP64 reference for causal GQA SDPA + optional sigmoid gate */
static void cpu_ref_qsa_sdpa_f64(
    const std::vector<float>& q,
    const std::vector<__nv_bfloat16>& k_bf,
    const std::vector<__nv_bfloat16>& v_bf,
    const std::vector<float>& gate,
    uint32_t M, uint32_t start_pos, uint32_t Hq, uint32_t Hkv, uint32_t Hd,
    float attn_scale,
    std::vector<double>& out_ref)
{
    out_ref.assign(static_cast<size_t>(M) * Hq * Hd, 0.0);
    const uint32_t gqa = Hq / Hkv;
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t q_pos = start_pos + m;
        for (uint32_t qh = 0u; qh < Hq; ++qh) {
            const uint32_t kvh = qh / gqa;
            const float* qp = &q[(static_cast<size_t>(m) * Hq + qh) * Hd];
            std::vector<double> scores(q_pos + 1u, 0.0);
            double smax = -1e300;
            for (uint32_t t = 0u; t <= q_pos; ++t) {
                const __nv_bfloat16* kp = &k_bf[(static_cast<size_t>(t) * Hkv + kvh) * Hd];
                double dot = 0.0;
                for (uint32_t d = 0u; d < Hd; ++d) {
                    dot += static_cast<double>(qp[d]) * static_cast<double>(__bfloat162float(kp[d]));
                }
                scores[t] = dot * static_cast<double>(attn_scale);
                if (scores[t] > smax) smax = scores[t];
            }
            double lsum = 0.0;
            for (uint32_t t = 0u; t <= q_pos; ++t) {
                scores[t] = std::exp(scores[t] - smax);
                lsum += scores[t];
            }
            double* op = &out_ref[(static_cast<size_t>(m) * Hq + qh) * Hd];
            const float* gp = &gate[(static_cast<size_t>(m) * Hq + qh) * Hd];
            for (uint32_t t = 0u; t <= q_pos; ++t) {
                const double w = scores[t] / lsum;
                const __nv_bfloat16* vp = &v_bf[(static_cast<size_t>(t) * Hkv + kvh) * Hd];
                for (uint32_t d = 0u; d < Hd; ++d) {
                    op[d] += w * static_cast<double>(__bfloat162float(vp[d]));
                }
            }
            for (uint32_t d = 0u; d < Hd; ++d) {
                const double gsig = 1.0 / (1.0 + std::exp(-static_cast<double>(gp[d])));
                op[d] *= gsig;
            }
        }
    }
}

/* Test 1: TP=1, 2, 3, 4 QSA Case-B Replicated-KV (Hq=16, Hkv=2) on odd lengths 137 & 317 */
static void test_qsa_tp1234() {
    std::mt19937 rng(3201);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    const uint32_t Hq = 16u, Hkv = 2u, Hd = 256u;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Hd));

    for (uint32_t odd_len : { 137u, 317u }) {
        const uint32_t max_seq = odd_len + 16u;
        const uint32_t M_pf = odd_len;
        std::vector<float> h_q(static_cast<size_t>(M_pf) * Hq * Hd);
        std::vector<float> h_g(static_cast<size_t>(M_pf) * Hq * Hd);
        std::vector<__nv_bfloat16> h_k(static_cast<size_t>(max_seq) * Hkv * Hd);
        std::vector<__nv_bfloat16> h_v(static_cast<size_t>(max_seq) * Hkv * Hd);
        for (float& x : h_q) x = dist(rng);
        for (float& x : h_g) x = dist(rng);
        for (auto& x : h_k) x = __float2bfloat16_rn(dist(rng));
        for (auto& x : h_v) x = __float2bfloat16_rn(dist(rng));

        std::vector<double> ref_pf;
        cpu_ref_qsa_sdpa_f64(h_q, h_k, h_v, h_g, M_pf, 0u, Hq, Hkv, Hd, attn_scale, ref_pf);

        /* Also test M_dec = 5 starting at odd start_pos = odd_len - 5 */
        const uint32_t M_dec = 5u;
        const uint32_t sp_dec = odd_len - M_dec;
        std::vector<float> h_qd(h_q.begin() + static_cast<size_t>(sp_dec) * Hq * Hd, h_q.end());
        std::vector<float> h_gd(h_g.begin() + static_cast<size_t>(sp_dec) * Hq * Hd, h_g.end());
        std::vector<double> ref_dec(ref_pf.begin() + static_cast<size_t>(sp_dec) * Hq * Hd, ref_pf.end());

        for (uint32_t ws : { 1u, 2u, 3u, 4u }) {
            std::vector<float> comb_pf(static_cast<size_t>(M_pf) * Hq * Hd, 0.0f);
            std::vector<float> comb_sdpa(static_cast<size_t>(M_dec) * Hq * Hd, 0.0f);
            std::vector<float> comb_split(static_cast<size_t>(M_dec) * Hq * Hd, 0.0f);
            std::vector<float> comb_bq16(static_cast<size_t>(M_dec) * Hq * Hd, 0.0f);

            for (uint32_t rk = 0u; rk < ws; ++rk) {
                const auto sp = q4_tp_qsa_head_split(Hq, Hkv, rk, ws);
                assert(sp.ok);
                const uint32_t q0  = sp.kv_replicated ? sp.q_head_start : 0u;
                const uint32_t gqa = sp.kv_replicated ? sp.global_gqa   : 0u;

                /* Slice Q, gate, and K/V for this rank */
                std::vector<float> q_loc(static_cast<size_t>(M_pf) * sp.hq_loc * Hd);
                std::vector<float> g_loc(static_cast<size_t>(M_pf) * sp.hq_loc * Hd);
                for (uint32_t m = 0u; m < M_pf; ++m) {
                    memcpy(&q_loc[static_cast<size_t>(m) * sp.hq_loc * Hd],
                           &h_q[(static_cast<size_t>(m) * Hq + sp.q_head_start) * Hd],
                           static_cast<size_t>(sp.hq_loc) * Hd * sizeof(float));
                    memcpy(&g_loc[static_cast<size_t>(m) * sp.hq_loc * Hd],
                           &h_g[(static_cast<size_t>(m) * Hq + sp.q_head_start) * Hd],
                           static_cast<size_t>(sp.hq_loc) * Hd * sizeof(float));
                }
                const uint32_t kv_start = sp.kv_replicated ? 0u : (sp.kv_rank * sp.hkv_loc);
                std::vector<__nv_bfloat16> k_loc(static_cast<size_t>(max_seq) * sp.hkv_loc * Hd);
                std::vector<__nv_bfloat16> v_loc(static_cast<size_t>(max_seq) * sp.hkv_loc * Hd);
                for (uint32_t t = 0u; t < max_seq; ++t) {
                    memcpy(&k_loc[static_cast<size_t>(t) * sp.hkv_loc * Hd],
                           &h_k[(static_cast<size_t>(t) * Hkv + kv_start) * Hd],
                           static_cast<size_t>(sp.hkv_loc) * Hd * sizeof(__nv_bfloat16));
                    memcpy(&v_loc[static_cast<size_t>(t) * sp.hkv_loc * Hd],
                           &h_v[(static_cast<size_t>(t) * Hkv + kv_start) * Hd],
                           static_cast<size_t>(sp.hkv_loc) * Hd * sizeof(__nv_bfloat16));
                }

                float *dq = nullptr, *dg = nullptr, *dout = nullptr;
                float *dpm = nullptr, *dpl = nullptr, *dpo = nullptr;
                __nv_bfloat16 *dk = nullptr, *dv = nullptr;
                check_cuda(cudaMalloc(&dq,   q_loc.size() * sizeof(float)), "q");
                check_cuda(cudaMalloc(&dg,   g_loc.size() * sizeof(float)), "g");
                check_cuda(cudaMalloc(&dout, q_loc.size() * sizeof(float)), "out");
                check_cuda(cudaMalloc(&dk,   k_loc.size() * sizeof(__nv_bfloat16)), "k");
                check_cuda(cudaMalloc(&dv,   v_loc.size() * sizeof(__nv_bfloat16)), "v");
                check_cuda(cudaMalloc(&dpm,  static_cast<size_t>(M_dec) * sp.hq_loc * 8u * sizeof(float)), "pm");
                check_cuda(cudaMalloc(&dpl,  static_cast<size_t>(M_dec) * sp.hq_loc * 8u * sizeof(float)), "pl");
                check_cuda(cudaMalloc(&dpo,  static_cast<size_t>(M_dec) * sp.hq_loc * 8u * Hd * sizeof(float)), "po");
                check_cuda(cudaMemcpy(dq, q_loc.data(), q_loc.size() * sizeof(float), cudaMemcpyHostToDevice), "cp q");
                check_cuda(cudaMemcpy(dg, g_loc.data(), g_loc.size() * sizeof(float), cudaMemcpyHostToDevice), "cp g");
                check_cuda(cudaMemcpy(dk, k_loc.data(), k_loc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "cp k");
                check_cuda(cudaMemcpy(dv, v_loc.data(), v_loc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "cp v");

                /* 1A. TC Prefill (M = 137 or 317) */
                check_cuda(launch_q4_qsa_sparse_tc_prefill_pdl(
                    dq, nullptr, nullptr, nullptr, nullptr, dk, dv, dg, nullptr, dout,
                    M_pf, 0u, max_seq, 0u, sp.hq_loc, sp.hkv_loc, 4u, 512u, attn_scale, nullptr, true, q0, gqa), "tc pf");
                check_cuda(cudaDeviceSynchronize(), "sync pf");
                std::vector<float> ho(q_loc.size());
                check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h pf");
                for (uint32_t m = 0u; m < M_pf; ++m) {
                    memcpy(&comb_pf[(static_cast<size_t>(m) * Hq + sp.q_head_start) * Hd],
                           &ho[static_cast<size_t>(m) * sp.hq_loc * Hd],
                           static_cast<size_t>(sp.hq_loc) * Hd * sizeof(float));
                }

                /* 1B. Cooperative SDPA on M_dec = 5 at odd start_pos */
                const float* dqd = dq + static_cast<size_t>(sp_dec) * sp.hq_loc * Hd;
                const float* dgd = dg + static_cast<size_t>(sp_dec) * sp.hq_loc * Hd;
                check_cuda(launch_q4_qsa_sparse_sdpa_gate_bf16(
                    dqd, dk, dv, dgd, nullptr, dout,
                    M_dec, sp_dec, nullptr, max_seq, 0u, sp.hq_loc, sp.hkv_loc, Hd, 4u, 512u, attn_scale, nullptr, q0, gqa), "sdpa");
                check_cuda(cudaDeviceSynchronize(), "sync sdpa");
                std::vector<float> hd(static_cast<size_t>(M_dec) * sp.hq_loc * Hd);
                check_cuda(cudaMemcpy(hd.data(), dout, hd.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h sdpa");
                for (uint32_t m = 0u; m < M_dec; ++m) {
                    memcpy(&comb_sdpa[(static_cast<size_t>(m) * Hq + sp.q_head_start) * Hd],
                           &hd[static_cast<size_t>(m) * sp.hq_loc * Hd],
                           static_cast<size_t>(sp.hq_loc) * Hd * sizeof(float));
                }

                /* 1C. Split-KV SDPA (n_splits = 8) */
                check_cuda(launch_q4_qsa_splitkv_sdpa_gate_bf16(
                    dqd, dk, dv, dgd, nullptr, dpm, dpl, dpo, dout,
                    M_dec, sp_dec, nullptr, max_seq, 8u, 0u, sp.hq_loc, sp.hkv_loc, Hd, 4u, 512u, attn_scale, nullptr, q0, gqa), "splitkv");
                check_cuda(cudaDeviceSynchronize(), "sync splitkv");
                check_cuda(cudaMemcpy(hd.data(), dout, hd.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h splitkv");
                for (uint32_t m = 0u; m < M_dec; ++m) {
                    memcpy(&comb_split[(static_cast<size_t>(m) * Hq + sp.q_head_start) * Hd],
                           &hd[static_cast<size_t>(m) * sp.hq_loc * Hd],
                           static_cast<size_t>(sp.hq_loc) * Hd * sizeof(float));
                }

                /* 1D. BQ=16 Split-KV TC Verify */
                check_cuda(launch_q4_qsa_bq16_sparse_tc_verify_pdl(
                    dqd, nullptr, nullptr, nullptr, nullptr, dk, dv, dgd, nullptr,
                    dpm, dpl, dpo, dout, M_dec, sp_dec, nullptr, max_seq, 0u, 8u,
                    sp.hq_loc, sp.hkv_loc, 4u, 512u, attn_scale, nullptr, true, q0, gqa), "bq16");
                check_cuda(cudaDeviceSynchronize(), "sync bq16");
                check_cuda(cudaMemcpy(hd.data(), dout, hd.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h bq16");
                for (uint32_t m = 0u; m < M_dec; ++m) {
                    memcpy(&comb_bq16[(static_cast<size_t>(m) * Hq + sp.q_head_start) * Hd],
                           &hd[static_cast<size_t>(m) * sp.hq_loc * Hd],
                           static_cast<size_t>(sp.hq_loc) * Hd * sizeof(float));
                }

                cudaFree(dq); cudaFree(dg); cudaFree(dout); cudaFree(dk); cudaFree(dv);
                cudaFree(dpm); cudaFree(dpl); cudaFree(dpo);
            }

            double max_pf = 0.0, max_sdpa = 0.0, max_split = 0.0, max_bq16 = 0.0;
            for (size_t i = 0u; i < ref_pf.size(); ++i) max_pf = std::max(max_pf, std::abs(comb_pf[i] - ref_pf[i]));
            for (size_t i = 0u; i < ref_dec.size(); ++i) {
                max_sdpa  = std::max(max_sdpa,  std::abs(comb_sdpa[i]  - ref_dec[i]));
                max_split = std::max(max_split, std::abs(comb_split[i] - ref_dec[i]));
                max_bq16  = std::max(max_bq16,  std::abs(comb_bq16[i]  - ref_dec[i]));
            }
            if (max_pf > 2e-3 || max_sdpa > 5e-5 || max_split > 5e-5 || max_bq16 > 2e-3) {
                std::fprintf(stderr, "FAIL QSA TP=%u len=%u: pf=%.3e sdpa=%.3e split=%.3e bq16=%.3e\n",
                             ws, odd_len, max_pf, max_sdpa, max_split, max_bq16);
                std::exit(1);
            }
            std::printf("  PASS QSA TP=%u len=%u: pf=%.2e sdpa=%.2e split=%.2e bq16=%.2e\n",
                        ws, odd_len, max_pf, max_sdpa, max_split, max_bq16);
        }
    }
}

/* Test 2: GPU In-Graph EXL3 1D Row-Trellis Embed & VRAM PLE (`is_affine==8`) vs Host Reference */
static void test_exl3_embed_and_ple() {
    std::mt19937 rng(3202);
    std::uniform_int_distribution<uint32_t> u16d(0u, 65535u);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    const uint32_t V = 64u, H = 512u, M = 7u;
    std::vector<int32_t> h_ids = { 0, 5, 19, 63, 7, 42, 3 };
    int32_t* d_ids = nullptr;
    float*   d_out = nullptr;
    check_cuda(cudaMalloc(&d_ids, M * sizeof(int32_t)), "ids");
    check_cuda(cudaMalloc(&d_out, static_cast<size_t>(M) * H * sizeof(float)), "out");
    check_cuda(cudaMemcpy(d_ids, h_ids.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice), "cp ids");

    for (uint32_t bit_order : { 0u, 1u, 2u }) {
        for (uint32_t gs : { 128u, 256u }) {
            const uint32_t ng = H / gs;
            const uint32_t bits2 = (bit_order == 2u) ? 8u : 10u;
            const uint32_t sw = ((gs * bits2) >> 1u) >> 4u;
            const uint32_t wpg = (bit_order == 2u) ? (1u + sw) : sw;
            const uint32_t wpr = ng * wpg;
            std::vector<uint16_t> h_trel(static_cast<size_t>(V) * wpr);
            for (auto& w : h_trel) w = static_cast<uint16_t>(u16d(rng));
            if (bit_order == 2u) {
                for (uint32_t r = 0u; r < V; ++r) {
                    for (uint32_t g = 0u; g < ng; ++g) {
                        h_trel[static_cast<size_t>(r) * wpr + g * wpg] = 0x3800u; /* 0.5f in FP16 */
                    }
                }
            }
            std::vector<float> h_gsc(static_cast<size_t>(V) * ng);
            for (float& s : h_gsc) s = 0.25f + std::abs(fdist(rng));
            std::vector<float> h_sgn(H);
            for (float& s : h_sgn) s = (fdist(rng) >= 0.0f) ? 1.0f : -1.0f;

            uint16_t* d_trel = nullptr;
            float *d_gsc = nullptr, *d_sgn = nullptr;
            check_cuda(cudaMalloc(&d_trel, h_trel.size() * sizeof(uint16_t)), "trel");
            check_cuda(cudaMalloc(&d_gsc,  h_gsc.size() * sizeof(float)), "gsc");
            check_cuda(cudaMalloc(&d_sgn,  h_sgn.size() * sizeof(float)), "sgn");
            check_cuda(cudaMemcpy(d_trel, h_trel.data(), h_trel.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp trel");
            check_cuda(cudaMemcpy(d_gsc,  h_gsc.data(),  h_gsc.size() * sizeof(float), cudaMemcpyHostToDevice), "cp gsc");
            check_cuda(cudaMemcpy(d_sgn,  h_sgn.data(),  h_sgn.size() * sizeof(float), cudaMemcpyHostToDevice), "cp sgn");

            const float emb_scale = 1.25f;
            check_cuda(launch_q4_exl3_embed_lookup_pdl(
                d_trel, d_gsc, d_sgn, nullptr, d_ids, d_out,
                M, V, H, ng, gs, wpr, bits2, 2u, bit_order, 1u, emb_scale, nullptr, true), "emb");
            check_cuda(cudaDeviceSynchronize(), "sync emb");
            std::vector<float> got(static_cast<size_t>(M) * H);
            check_cuda(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h emb");

            float max_err = 0.0f;
            std::vector<float> ref_row(H);
            for (uint32_t m = 0u; m < M; ++m) {
                const uint32_t tok = static_cast<uint32_t>(h_ids[m]);
                q4_exl3_dequant_row_trellis_1d(
                    &h_trel[static_cast<size_t>(tok) * wpr], ng, gs, bits2, 2u, 1u,
                    &h_gsc[static_cast<size_t>(tok) * ng], h_sgn.data(), nullptr, nullptr, ref_row.data(), bit_order);
                for (uint32_t c = 0u; c < H; ++c) {
                    max_err = std::max(max_err, std::abs(got[static_cast<size_t>(m) * H + c] - ref_row[c] * emb_scale));
                }
            }
            if (max_err > 1e-5f) {
                std::fprintf(stderr, "FAIL exl3_embed bit_order=%u gs=%u max_err=%.3e\n", bit_order, gs, max_err);
                std::exit(1);
            }
            cudaFree(d_trel); cudaFree(d_gsc); cudaFree(d_sgn);
        }
    }

    /* VRAM PLE EXL3 (`is_affine == 8u`, head_dim=128, bits2=8, bit_order=2, wpr=33 + head_biases) */
    {
        const uint32_t n_heads = 16u, hd = 128u, ple_dim = 2048u, rows = 32u, wpr = 33u;
        std::vector<uint16_t> h_trel(static_cast<size_t>(rows) * wpr);
        for (auto& w : h_trel) w = static_cast<uint16_t>(u16d(rng));
        for (uint32_t r = 0u; r < rows; ++r) h_trel[static_cast<size_t>(r) * wpr] = 0x3C00u; /* 1.0f */
        std::vector<float> h_hb(static_cast<size_t>(n_heads) * hd);
        for (float& x : h_hb) x = fdist(rng) * 0.1f;

        uint16_t* d_trel = nullptr;
        float* d_hb = nullptr;
        float* d_ple_out = nullptr;
        uint32_t *d_si = nullptr, *d_lr = nullptr;
        PleVramShardDesc* d_sd = nullptr;
        std::vector<uint32_t> h_si(M * n_heads, 0u), h_lr(M * n_heads);
        for (size_t i = 0u; i < h_lr.size(); ++i) h_lr[i] = static_cast<uint32_t>((i * 7u + 3u) % rows);

        check_cuda(cudaMalloc(&d_trel, h_trel.size() * 2u), "ple trel");
        check_cuda(cudaMalloc(&d_hb,   h_hb.size() * 4u), "ple hb");
        check_cuda(cudaMalloc(&d_ple_out, static_cast<size_t>(M) * ple_dim * 4u), "ple out");
        check_cuda(cudaMalloc(&d_si, h_si.size() * 4u), "si");
        check_cuda(cudaMalloc(&d_lr, h_lr.size() * 4u), "lr");
        check_cuda(cudaMalloc(&d_sd, sizeof(PleVramShardDesc)), "sd");
        check_cuda(cudaMemcpy(d_trel, h_trel.data(), h_trel.size() * 2u, cudaMemcpyHostToDevice), "cp pt");
        check_cuda(cudaMemcpy(d_hb,   h_hb.data(),   h_hb.size() * 4u, cudaMemcpyHostToDevice), "cp hb");
        check_cuda(cudaMemcpy(d_si,   h_si.data(),   h_si.size() * 4u, cudaMemcpyHostToDevice), "cp si");
        check_cuda(cudaMemcpy(d_lr,   h_lr.data(),   h_lr.size() * 4u, cudaMemcpyHostToDevice), "cp lr");
        PleVramShardDesc sd{};
        sd.w = reinterpret_cast<const uint8_t*>(d_trel);
        sd.s = nullptr;
        sd.b = reinterpret_cast<const uint8_t*>(d_hb);
        sd.is_affine = 8u; sd.bits = 8u; sd.gs = 2u; sd.wpr = wpr; sd.gpr = 2u;
        check_cuda(cudaMemcpy(d_sd, &sd, sizeof(sd), cudaMemcpyHostToDevice), "cp sd");

        check_cuda(launch_q4_ple_gather_affine_vram(d_si, d_lr, d_sd, d_ple_out, M, n_heads, hd, ple_dim, 1u, nullptr), "ple");
        check_cuda(cudaDeviceSynchronize(), "sync ple");
        std::vector<float> got(static_cast<size_t>(M) * ple_dim);
        check_cuda(cudaMemcpy(got.data(), d_ple_out, got.size() * 4u, cudaMemcpyDeviceToHost), "d2h ple");
        float max_err = 0.0f;
        std::vector<float> ref(hd);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t h = 0u; h < n_heads; ++h) {
                const uint32_t row = h_lr[m * n_heads + h];
                q4_exl3_dequant_row_trellis_1d(
                    &h_trel[static_cast<size_t>(row) * wpr], 1u, hd, 8u, 2u, 0u,
                    nullptr, nullptr, nullptr, &h_hb[static_cast<size_t>(h) * hd], ref.data(), 2u);
                for (uint32_t d = 0u; d < hd; ++d) {
                    max_err = std::max(max_err, std::abs(got[static_cast<size_t>(m) * ple_dim + h * hd + d] - ref[d]));
                }
            }
        }
        if (max_err > 1e-6f) {
            std::fprintf(stderr, "FAIL ple_vram_exl3 max_err=%.3e\n", max_err);
            std::exit(1);
        }
        cudaFree(d_trel); cudaFree(d_hb); cudaFree(d_ple_out); cudaFree(d_si); cudaFree(d_lr); cudaFree(d_sd);
    }

    /* P0 #1: GPU PLE Hash Step (`M=1` & `M=7`) with VL `image_token_id` & `video_token_id` vs host `q4_ple_compute_rows` */
    {
        const uint32_t n_heads = 16u, hpn = 8u, n_shards = 4u;
        const int32_t eos_id = 248044, img_id = 151655, vid_id = 151656;
        const int64_t h_mults[3] = { 1315423911LL, 2654435761LL, 975312468LL };
        std::vector<int64_t> h_primes(n_heads), h_offs(n_heads);
        uint64_t acc_off = 0u;
        for (uint32_t h = 0u; h < n_heads; ++h) {
            h_primes[h] = 1009LL + static_cast<int64_t>(h) * 17LL;
            h_offs[h]   = static_cast<int64_t>(acc_off);
            acc_off    += static_cast<uint64_t>(h_primes[h]);
        }
        std::vector<uint64_t> h_srows(n_shards, (acc_off + n_shards - 1u) / n_shards);
        const std::vector<int32_t> seq = { 42, img_id, 99, 100, vid_id, eos_id, 777 };
        std::vector<uint8_t> img_mask(seq.size(), 0u);
        for (size_t i = 0u; i < seq.size(); ++i) {
            if (seq[i] == img_id || seq[i] == vid_id) img_mask[i] = 1u;
        }

        PleHistoryState h_st{};
        h_st.reset(eos_id);
        std::vector<uint32_t> ref_si(seq.size() * n_heads), ref_lr(seq.size() * n_heads);
        q4_ple_compute_rows(seq.data(), static_cast<uint32_t>(seq.size()), &h_st,
                            h_mults, h_primes.data(), h_offs.data(),
                            n_heads, hpn, eos_id, 0u, nullptr,
                            h_srows.data(), n_shards, ref_si.data(), ref_lr.data(), img_mask.data());

        int32_t *d_seq = nullptr, *d_hist = nullptr;
        int64_t *d_m = nullptr, *d_p = nullptr, *d_o = nullptr;
        uint64_t* d_sr = nullptr;
        uint32_t *d_si_m = nullptr, *d_lr_m = nullptr;
        check_cuda(cudaMalloc(&d_seq,  seq.size() * sizeof(int32_t)), "vseq");
        check_cuda(cudaMalloc(&d_hist, 2u * sizeof(int32_t)), "vhist");
        check_cuda(cudaMalloc(&d_m,    3u * sizeof(int64_t)), "vm");
        check_cuda(cudaMalloc(&d_p,    n_heads * sizeof(int64_t)), "vp");
        check_cuda(cudaMalloc(&d_o,    n_heads * sizeof(int64_t)), "vo");
        check_cuda(cudaMalloc(&d_sr,   n_shards * sizeof(uint64_t)), "vsr");
        check_cuda(cudaMalloc(&d_si_m, seq.size() * n_heads * sizeof(uint32_t)), "vsi");
        check_cuda(cudaMalloc(&d_lr_m, seq.size() * n_heads * sizeof(uint32_t)), "vlr");
        const int32_t init_h[2] = { eos_id, eos_id };
        check_cuda(cudaMemcpy(d_seq,  seq.data(), seq.size() * 4u, cudaMemcpyHostToDevice), "cp vseq");
        check_cuda(cudaMemcpy(d_hist, init_h, 8u, cudaMemcpyHostToDevice), "cp vh");
        check_cuda(cudaMemcpy(d_m,    h_mults, 24u, cudaMemcpyHostToDevice), "cp vm");
        check_cuda(cudaMemcpy(d_p,    h_primes.data(), n_heads * 8u, cudaMemcpyHostToDevice), "cp vp");
        check_cuda(cudaMemcpy(d_o,    h_offs.data(), n_heads * 8u, cudaMemcpyHostToDevice), "cp vo");
        check_cuda(cudaMemcpy(d_sr,   h_srows.data(), n_shards * 8u, cudaMemcpyHostToDevice), "cp vsr");

        /* Multi-row M=7 GPU hash step with image/video masking */
        check_cuda(launch_q4_ple_hash_step_m(
            d_seq, d_hist, d_m, d_p, d_o, d_sr, d_si_m, d_lr_m,
            static_cast<uint32_t>(seq.size()), n_heads, hpn, n_shards, eos_id, 0u, nullptr, img_id, vid_id), "ple_m");
        check_cuda(cudaDeviceSynchronize(), "sync ple_m");
        std::vector<uint32_t> got_si(seq.size() * n_heads), got_lr(seq.size() * n_heads);
        int32_t got_h[2] = { 0, 0 };
        check_cuda(cudaMemcpy(got_si.data(), d_si_m, got_si.size() * 4u, cudaMemcpyDeviceToHost), "d2h vsi");
        check_cuda(cudaMemcpy(got_lr.data(), d_lr_m, got_lr.size() * 4u, cudaMemcpyDeviceToHost), "d2h vlr");
        check_cuda(cudaMemcpy(got_h, d_hist, 8u, cudaMemcpyDeviceToHost), "d2h vh");
        assert(got_si == ref_si && got_lr == ref_lr);
        assert(got_h[0] == h_st.prev2 && got_h[1] == h_st.prev1);

        /* Also verify M=1 stepped sequentially matches 0-ULP identically! */
        check_cuda(cudaMemcpy(d_hist, init_h, 8u, cudaMemcpyHostToDevice), "cp vh2");
        for (size_t i = 0u; i < seq.size(); ++i) {
            check_cuda(launch_q4_ple_hash_step_m1(
                d_seq + i, d_hist, d_m, d_p, d_o, d_sr,
                d_si_m + i * n_heads, d_lr_m + i * n_heads,
                n_heads, hpn, n_shards, eos_id, 0u, nullptr, img_id, vid_id), "ple_m1");
        }
        check_cuda(cudaDeviceSynchronize(), "sync ple_m1");
        check_cuda(cudaMemcpy(got_si.data(), d_si_m, got_si.size() * 4u, cudaMemcpyDeviceToHost), "d2h vsi1");
        check_cuda(cudaMemcpy(got_lr.data(), d_lr_m, got_lr.size() * 4u, cudaMemcpyDeviceToHost), "d2h vlr1");
        check_cuda(cudaMemcpy(got_h, d_hist, 8u, cudaMemcpyDeviceToHost), "d2h vh1");
        assert(got_si == ref_si && got_lr == ref_lr);
        assert(got_h[0] == h_st.prev2 && got_h[1] == h_st.prev1);

        cudaFree(d_seq); cudaFree(d_hist); cudaFree(d_m); cudaFree(d_p); cudaFree(d_o);
        cudaFree(d_sr); cudaFree(d_si_m); cudaFree(d_lr_m);
        std::puts("  PASS P0 #1 GPU PLE VL image/video mask (M=1 & M=7 0-ULP == host q4_ple_compute_rows)");
    }

    /* P0 #2: MTP Prefix-Restore `kv_start_min` Clamp (NaN-poisoned [0..127], valid [128..140]) */
    {
        const uint32_t Hq = 16u, Hkv = 2u, Hd = 256u, kv_min = 128u, M_tail = 13u, max_seq = kv_min + M_tail;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Hd));
        std::vector<float> h_q(static_cast<size_t>(M_tail) * Hq * Hd);
        std::vector<float> h_g(static_cast<size_t>(M_tail) * Hq * Hd);
        std::vector<__nv_bfloat16> h_k(static_cast<size_t>(max_seq) * Hkv * Hd);
        std::vector<__nv_bfloat16> h_v(static_cast<size_t>(max_seq) * Hkv * Hd);
        for (float& x : h_q) x = fdist(rng) * 0.5f;
        for (float& x : h_g) x = fdist(rng) * 0.5f;
        /* Poison [0 .. kv_min - 1] with NaN so ANY unauthorized read immediately produces NaN! */
        const __nv_bfloat16 nan_bf = __float2bfloat16_rn(std::nanf(""));
        for (uint32_t t = 0u; t < kv_min; ++t) {
            for (uint32_t i = 0u; i < Hkv * Hd; ++i) {
                h_k[static_cast<size_t>(t) * Hkv * Hd + i] = nan_bf;
                h_v[static_cast<size_t>(t) * Hkv * Hd + i] = nan_bf;
            }
        }
        std::vector<__nv_bfloat16> k_tail(static_cast<size_t>(M_tail) * Hkv * Hd);
        std::vector<__nv_bfloat16> v_tail(static_cast<size_t>(M_tail) * Hkv * Hd);
        for (size_t i = 0u; i < k_tail.size(); ++i) {
            k_tail[i] = __float2bfloat16_rn(fdist(rng) * 0.5f);
            v_tail[i] = __float2bfloat16_rn(fdist(rng) * 0.5f);
            h_k[static_cast<size_t>(kv_min) * Hkv * Hd + i] = k_tail[i];
            h_v[static_cast<size_t>(kv_min) * Hkv * Hd + i] = v_tail[i];
        }
        std::vector<double> ref_tail;
        cpu_ref_qsa_sdpa_f64(h_q, k_tail, v_tail, h_g, M_tail, 0u, Hq, Hkv, Hd, attn_scale, ref_tail);

        float *dq = nullptr, *dg = nullptr, *dout = nullptr, *dpm = nullptr, *dpl = nullptr, *dpo = nullptr;
        __nv_bfloat16 *dk = nullptr, *dv = nullptr;
        check_cuda(cudaMalloc(&dq,   h_q.size() * 4u), "pq");
        check_cuda(cudaMalloc(&dg,   h_g.size() * 4u), "pg");
        check_cuda(cudaMalloc(&dout, h_q.size() * 4u), "po");
        check_cuda(cudaMalloc(&dk,   h_k.size() * 2u), "pk");
        check_cuda(cudaMalloc(&dv,   h_v.size() * 2u), "pv");
        check_cuda(cudaMalloc(&dpm,  static_cast<size_t>(M_tail) * Hq * 8u * 4u), "ppm");
        check_cuda(cudaMalloc(&dpl,  static_cast<size_t>(M_tail) * Hq * 8u * 4u), "ppl");
        check_cuda(cudaMalloc(&dpo,  static_cast<size_t>(M_tail) * Hq * 8u * Hd * 4u), "ppo");
        check_cuda(cudaMemcpy(dq, h_q.data(), h_q.size() * 4u, cudaMemcpyHostToDevice), "cp pq");
        check_cuda(cudaMemcpy(dg, h_g.data(), h_g.size() * 4u, cudaMemcpyHostToDevice), "cp pg");
        check_cuda(cudaMemcpy(dk, h_k.data(), h_k.size() * 2u, cudaMemcpyHostToDevice), "cp pk");
        check_cuda(cudaMemcpy(dv, h_v.data(), h_v.size() * 2u, cudaMemcpyHostToDevice), "cp pv");

        std::vector<float> ho(h_q.size());
        auto verify_out = [&](const char* tag, double tol) {
            check_cuda(cudaDeviceSynchronize(), tag);
            check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 4u, cudaMemcpyDeviceToHost), tag);
            double mx = 0.0;
            for (size_t i = 0u; i < ho.size(); ++i) {
                if (!std::isfinite(ho[i])) {
                    std::fprintf(stderr, "FAIL P0 #2 %s leaked NaN at idx=%zu!\n", tag, i);
                    std::exit(1);
                }
                mx = std::max(mx, std::abs(static_cast<double>(ho[i]) - ref_tail[i]));
            }
            if (mx > tol) {
                std::fprintf(stderr, "FAIL P0 #2 %s max_err=%.3e > %.3e\n", tag, mx, tol);
                std::exit(1);
            }
        };

        check_cuda(launch_q4_qsa_sparse_sdpa_gate_bf16(dq, dk, dv, dg, nullptr, dout, M_tail, kv_min, nullptr, max_seq, 0u, Hq, Hkv, Hd, 4u, 512u, attn_scale, nullptr, 0u, 0u, kv_min), "sdpa_min");
        verify_out("sdpa_bf16", 5e-5);
        check_cuda(launch_q4_qsa_splitkv_sdpa_gate_bf16(dq, dk, dv, dg, nullptr, dpm, dpl, dpo, dout, M_tail, kv_min, nullptr, max_seq, 8u, 0u, Hq, Hkv, Hd, 4u, 512u, attn_scale, nullptr, 0u, 0u, kv_min), "split_min");
        verify_out("splitkv_bf16", 5e-5);
        check_cuda(launch_q4_qsa_sparse_tc_prefill_pdl(dq, nullptr, nullptr, nullptr, nullptr, dk, dv, dg, nullptr, dout, M_tail, kv_min, max_seq, 0u, Hq, Hkv, 4u, 512u, attn_scale, nullptr, true, 0u, 0u, kv_min), "tcpf_min");
        verify_out("tc_prefill", 2e-3);
        check_cuda(launch_q4_qsa_bq16_sparse_tc_verify_pdl(dq, nullptr, nullptr, nullptr, nullptr, dk, dv, dg, nullptr, dpm, dpl, dpo, dout, M_tail, kv_min, nullptr, max_seq, 0u, 8u, Hq, Hkv, 4u, 512u, attn_scale, nullptr, true, 0u, 0u, kv_min), "bq16_min");
        verify_out("bq16_verify", 2e-3);

        cudaFree(dq); cudaFree(dg); cudaFree(dout); cudaFree(dk); cudaFree(dv);
        cudaFree(dpm); cudaFree(dpl); cudaFree(dpo);
        std::puts("  PASS P0 #2 MTP prefix-restore kv_start_min=128 (0 NaN leaks across sdpa/splitkv/tc_prefill/bq16)");
    }
    cudaFree(d_ids); cudaFree(d_out);
    std::puts("  PASS GPU EXL3 1D row-trellis embed (bit_order=0,1,2; gs=128,256) + VRAM PLE (is_affine=8)");
}

/* Test 3: EXL3/F16/BF16 hc.up K=16 (gs=16) & K=256 (gs=32) Repack + 6-row/CTA mHC 0-ULP Law-7 Parity */
static void test_hc_repack_and_mega_collapse() {
    std::mt19937 rng(3203);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const uint32_t dim = 2048u, hc = 4u, k_flat = 8192u;

    for (uint32_t rank : { 16u, 256u }) {
        const uint32_t up_gs = (rank == 16u) ? 16u : 32u;
        const uint32_t dn_gs = 32u;

        std::vector<float> h_in(2u * k_flat), h_wn(k_flat);
        std::vector<__half> h_dn_f16(static_cast<size_t>(rank) * k_flat);
        std::vector<__half> h_up_f16(static_cast<size_t>(k_flat) * rank);
        std::vector<__half> h_inj_f16(static_cast<size_t>(hc) * k_flat);
        for (float& x : h_in) x = dist(rng);
        for (float& x : h_wn) x = 1.0f + 0.1f * dist(rng);
        for (auto& x : h_dn_f16)  x = __float2half_rn(dist(rng) * 0.05f);
        for (auto& x : h_up_f16)  x = __float2half_rn(dist(rng) * 0.2f);
        for (auto& x : h_inj_f16) x = __float2half_rn(dist(rng) * 0.05f);

        __half *d_dn_f16 = nullptr, *d_up_f16 = nullptr, *d_inj_f16 = nullptr;
        uint32_t *d_dn_w = nullptr, *d_up_w = nullptr;
        __nv_bfloat16 *d_dn_s = nullptr, *d_dn_b = nullptr, *d_up_s = nullptr, *d_up_b = nullptr;
        check_cuda(cudaMalloc(&d_dn_f16, h_dn_f16.size() * 2u), "dn16");
        check_cuda(cudaMalloc(&d_up_f16, h_up_f16.size() * 2u), "up16");
        check_cuda(cudaMalloc(&d_inj_f16, h_inj_f16.size() * 2u), "inj16");
        check_cuda(cudaMemcpy(d_dn_f16, h_dn_f16.data(), h_dn_f16.size() * 2u, cudaMemcpyHostToDevice), "cp dn");
        check_cuda(cudaMemcpy(d_up_f16, h_up_f16.data(), h_up_f16.size() * 2u, cudaMemcpyHostToDevice), "cp up");
        check_cuda(cudaMemcpy(d_inj_f16, h_inj_f16.data(), h_inj_f16.size() * 2u, cudaMemcpyHostToDevice), "cp inj");

        const uint32_t dn_wpr = k_flat >> 2u, dn_gpr = k_flat / dn_gs;
        const uint32_t up_wpr = rank >> 2u,   up_gpr = rank / up_gs;
        check_cuda(cudaMalloc(&d_dn_w, static_cast<size_t>(rank) * dn_wpr * 4u), "dnw");
        check_cuda(cudaMalloc(&d_dn_s, static_cast<size_t>(rank) * dn_gpr * 2u), "dns");
        check_cuda(cudaMalloc(&d_dn_b, static_cast<size_t>(rank) * dn_gpr * 2u), "dnb");
        check_cuda(cudaMalloc(&d_up_w, static_cast<size_t>(k_flat) * up_wpr * 4u), "upw");
        check_cuda(cudaMalloc(&d_up_s, static_cast<size_t>(k_flat) * up_gpr * 2u), "ups");
        check_cuda(cudaMalloc(&d_up_b, static_cast<size_t>(k_flat) * up_gpr * 2u), "upb");

        check_cuda(q4_launch_pdl(nullptr, dim3((dn_gpr + 7u) >> 3u, rank), dim3(256u), 0u, true,
                                 k_q4_f16_to_affine8_g32_pdl, d_dn_f16, d_dn_w, d_dn_s, d_dn_b, rank, k_flat), "conv dn");
        if (up_gs == 16u) {
            check_cuda(q4_launch_pdl(nullptr, dim3((up_gpr + 15u) >> 4u, k_flat), dim3(256u), 0u, true,
                                     k_q4_f16_to_affine8_g16_pdl, d_up_f16, d_up_w, d_up_s, d_up_b, k_flat, rank), "conv up16");
        } else {
            check_cuda(q4_launch_pdl(nullptr, dim3((up_gpr + 7u) >> 3u, k_flat), dim3(256u), 0u, true,
                                     k_q4_f16_to_affine8_g32_pdl, d_up_f16, d_up_w, d_up_s, d_up_b, k_flat, rank), "conv up32");
        }
        check_cuda(cudaDeviceSynchronize(), "sync conv");

        float *d_h = nullptr, *d_wn = nullptr, *d_hn = nullptr, *d_low = nullptr, *d_inj = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
        check_cuda(cudaMalloc(&d_h,    2u * k_flat * 4u), "dh");
        check_cuda(cudaMalloc(&d_wn,   k_flat * 4u), "dwn");
        check_cuda(cudaMalloc(&d_hn,   2u * k_flat * 4u), "dhn");
        check_cuda(cudaMalloc(&d_low,  2u * rank * 4u), "dlow");
        check_cuda(cudaMalloc(&d_inj,  2u * hc * 4u), "dinj");
        check_cuda(cudaMalloc(&d_out1, dim * 4u), "do1");
        check_cuda(cudaMalloc(&d_out2, 2u * dim * 4u), "do2");
        check_cuda(cudaMemcpy(d_h,  h_in.data(), h_in.size() * 4u, cudaMemcpyHostToDevice), "cp h");
        check_cuda(cudaMemcpy(d_wn, h_wn.data(), h_wn.size() * 4u, cudaMemcpyHostToDevice), "cp wn");

        /* Run M=1 (6 rows/CTA k_q4_hc_norm_down_bot_m1) AND M=2 (k_q4_hc_down_bot_2sg) on repacked Affine-8 */
        Qwen4HcDownBotDesc dd{};
        dd.h_in = d_h; dd.w_norm = d_wn; dd.hn_out = d_hn; dd.low_act = d_low; dd.next_inj = d_inj;
        dd.down_w = d_dn_w; dd.down_s = d_dn_s; dd.down_b = d_dn_b;
        dd.down_kind = QWEN4_HC_AFFINE; dd.down_bits = 8u; dd.down_gs = dn_gs; dd.down_wpr = dn_wpr;
        dd.inj_w = d_inj_f16; dd.inj_kind = QWEN4_HC_F16;
        dd.dim = dim; dd.hc = hc; dd.k = k_flat; dd.rank = rank; dd.n_inj = hc; dd.eps = 1e-6f;

        Qwen4HcUpMixDesc ud{};
        ud.low_act = d_low; ud.hn = d_hn; ud.up_w = d_up_w; ud.up_s = d_up_s; ud.up_b = d_up_b;
        ud.up_kind = QWEN4_HC_AFFINE; ud.up_bits = 8u; ud.up_gs = up_gs; ud.up_wpr = up_wpr;
        ud.dim = dim; ud.hc = hc; ud.rank = rank;

        dd.rows = 1u; ud.rows = 1u; ud.out = d_out1;
        check_cuda(launch_q4_hc_mega_collapse(dd, ud, nullptr, nullptr), "hc m1");
        std::vector<float> o1(dim), inj1(hc);
        check_cuda(cudaDeviceSynchronize(), "sync hc1");
        check_cuda(cudaMemcpy(o1.data(), d_out1, dim * 4u, cudaMemcpyDeviceToHost), "d2h o1");
        check_cuda(cudaMemcpy(inj1.data(), d_inj, hc * 4u, cudaMemcpyDeviceToHost), "d2h i1");

        dd.rows = 2u; ud.rows = 2u; ud.out = d_out2;
        check_cuda(launch_q4_hc_mega_collapse(dd, ud, nullptr, nullptr), "hc m2");
        std::vector<float> o2(dim), inj2(hc);
        check_cuda(cudaDeviceSynchronize(), "sync hc2");
        check_cuda(cudaMemcpy(o2.data(), d_out2, dim * 4u, cudaMemcpyDeviceToHost), "d2h o2");
        check_cuda(cudaMemcpy(inj2.data(), d_inj, hc * 4u, cudaMemcpyDeviceToHost), "d2h i2");

        float max_law7_o = 0.0f, max_law7_i = 0.0f;
        for (uint32_t c = 0u; c < dim; ++c) max_law7_o = std::max(max_law7_o, std::abs(o1[c] - o2[c]));
        for (uint32_t s = 0u; s < hc; ++s)  max_law7_i = std::max(max_law7_i, std::abs(inj1[s] - inj2[s]));

        /* Also run exact F16 reference via launch_q4_hc_mega_collapse and compare against Affine-8 repack */
        dd.down_w = d_dn_f16; dd.down_s = nullptr; dd.down_b = nullptr; dd.down_kind = QWEN4_HC_F16;
        ud.up_w = d_up_f16; ud.up_s = nullptr; ud.up_b = nullptr; ud.up_kind = QWEN4_HC_F16;
        dd.rows = 1u; ud.rows = 1u; ud.out = d_out2;
        check_cuda(launch_q4_hc_mega_collapse(dd, ud, nullptr, nullptr), "hc f16 ref");
        std::vector<float> o_f16(dim);
        check_cuda(cudaDeviceSynchronize(), "sync hcf16");
        check_cuda(cudaMemcpy(o_f16.data(), d_out2, dim * 4u, cudaMemcpyDeviceToHost), "d2h f16");
        float max_qerr = 0.0f;
        for (uint32_t c = 0u; c < dim; ++c) max_qerr = std::max(max_qerr, std::abs(o1[c] - o_f16[c]));

        if (max_law7_o != 0.0f || max_law7_i != 0.0f || max_qerr > 2e-3f) {
            std::fprintf(stderr, "FAIL hc rank=%u gs=%u: law7_o=%.3e law7_i=%.3e qerr=%.3e\n",
                         rank, up_gs, max_law7_o, max_law7_i, max_qerr);
            std::exit(1);
        }
        std::printf("  PASS hc repack rank=%u gs=%u: M1==M2 law7_o=%.1e law7_i=%.1e (0-ULP!), f16_qerr=%.2e\n",
                    rank, up_gs, max_law7_o, max_law7_i, max_qerr);

        cudaFree(d_dn_f16); cudaFree(d_up_f16); cudaFree(d_inj_f16);
        cudaFree(d_dn_w); cudaFree(d_dn_s); cudaFree(d_dn_b);
        cudaFree(d_up_w); cudaFree(d_up_s); cudaFree(d_up_b);
        cudaFree(d_h); cudaFree(d_wn); cudaFree(d_hn); cudaFree(d_low); cudaFree(d_inj); cudaFree(d_out1); cudaFree(d_out2);
    }
}

/* Test 4: Fused EXL3 bits2={8,10,12,16} GEMV (M=1..7 0-ULP Law-7) + Q4_PLANAR_EXL3 Exact Argmax */
static void test_exl3_gemv_and_planar() {
    std::mt19937 rng(3204);
    std::uniform_int_distribution<uint32_t> u16d(0u, 65535u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    /* 4A. Fused EXL3 GEMV (both SB >= 48 and TN < 48 paths) vs exact CPU FP64 & M=1==M=7 0-ULP */
    for (uint32_t bits2 : { 8u, 10u, 12u, 16u }) {
        const uint32_t K = 256u, N = 512u, M = 7u;
        const uint32_t tk = K >> 4u, tn = N >> 4u, words = bits2 << 3u;
        std::vector<uint16_t> h_trel(static_cast<size_t>(tk) * tn * words);
        for (auto& w : h_trel) w = static_cast<uint16_t>(u16d(rng));
        std::vector<float> h_su(K), h_sv(N), h_x(static_cast<size_t>(M) * K);
        for (float& s : h_su) s = (dist(rng) >= 0.0f) ? 1.0f : -1.0f;
        for (float& s : h_sv) s = (dist(rng) >= 0.0f) ? 0.5f : -0.5f;
        for (float& x : h_x)  x = dist(rng);

        /* Standalone CPU FP64 exact reference for row 0: y = (sv/128) * H_128 * T * H_128 * (su * x) */
        std::vector<double> xh_ref(K, 0.0);
        for (uint32_t c = 0u; c < K; ++c) xh_ref[c] = static_cast<double>(h_x[c]) * static_cast<double>(h_su[c]);
        for (uint32_t bk = 0u; bk < (K >> 7u); ++bk) host_fwht_128_f64(&xh_ref[bk << 7u]);
        std::vector<double> yh_ref(N, 0.0);
        const uint32_t ring_bits = bits2 << 7u;
        for (uint32_t tki = 0u; tki < tk; ++tki) {
            for (uint32_t tni = 0u; tni < tn; ++tni) {
                const uint16_t* pk = &h_trel[(static_cast<size_t>(tki) * tn + tni) * words];
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t tc0 = lane >> 2u;
                    const uint32_t k_off = (lane & 3u) << 1u;
                    const uint32_t i_base = lane << 3u;
                    double w[8];
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t end = ((i_base + j + 1u) * bits2) >> 1u;
                        const uint32_t start = (end >= 16u) ? (end - 16u) : (end + ring_bits - 16u);
                        uint16_t st = 0u;
                        for (uint32_t b = 0u; b < 16u; ++b) {
                            const uint32_t pos = (start + b) % ring_bits;
                            const uint32_t wi  = pos >> 5u;
                            const uint32_t wd  = static_cast<uint32_t>(pk[2u * wi]) | (static_cast<uint32_t>(pk[2u * wi + 1u]) << 16u);
                            st = static_cast<uint16_t>((st << 1u) | ((wd >> (31u - (pos & 31u))) & 1u));
                        }
                        w[j] = static_cast<double>(detail::host_exl3_codebook_f32(st, 2u));
                    }
                    const uint32_t n0 = (tni << 4u) + tc0;
                    const uint32_t k0 = (tki << 4u) + k_off;
                    yh_ref[n0]      += w[0]*xh_ref[k0] + w[1]*xh_ref[k0+1] + w[2]*xh_ref[k0+8] + w[3]*xh_ref[k0+9];
                    yh_ref[n0 + 8u] += w[4]*xh_ref[k0] + w[5]*xh_ref[k0+1] + w[6]*xh_ref[k0+8] + w[7]*xh_ref[k0+9];
                }
            }
        }
        for (uint32_t bn = 0u; bn < (N >> 7u); ++bn) host_fwht_128_f64(&yh_ref[bn << 7u]);
        for (uint32_t r = 0u; r < N; ++r) yh_ref[r] *= static_cast<double>(h_sv[r]) / 128.0;

        uint16_t* d_trel = nullptr;
        float *d_su = nullptr, *d_sv = nullptr, *d_x = nullptr, *d_xh = nullptr, *d_yh = nullptr;
        float *d_y1 = nullptr, *d_ym = nullptr, *d_ysb = nullptr;
        check_cuda(cudaMalloc(&d_trel, h_trel.size() * 2u), "trel");
        check_cuda(cudaMalloc(&d_su,   K * 4u), "su");
        check_cuda(cudaMalloc(&d_sv,   N * 4u), "sv");
        check_cuda(cudaMalloc(&d_x,    h_x.size() * 4u), "x");
        check_cuda(cudaMalloc(&d_xh,   static_cast<size_t>(M) * K * 4u), "xh");
        check_cuda(cudaMalloc(&d_yh,   static_cast<size_t>(M) * N * 4u), "yh");
        check_cuda(cudaMalloc(&d_y1,   N * 4u), "y1");
        check_cuda(cudaMalloc(&d_ym,   static_cast<size_t>(M) * N * 4u), "ym");
        check_cuda(cudaMalloc(&d_ysb,  N * 4u), "ysb");
        check_cuda(cudaMemcpy(d_trel, h_trel.data(), h_trel.size() * 2u, cudaMemcpyHostToDevice), "cp tr");
        check_cuda(cudaMemcpy(d_su,   h_su.data(),   K * 4u, cudaMemcpyHostToDevice), "cp su");
        check_cuda(cudaMemcpy(d_sv,   h_sv.data(),   N * 4u, cudaMemcpyHostToDevice), "cp sv");
        check_cuda(cudaMemcpy(d_x,    h_x.data(),    h_x.size() * 4u, cudaMemcpyHostToDevice), "cp x");

        /* TN path (d_yh != nullptr) at M=1 and M=7 */
        check_cuda(launch_q4_exl3_gemv_fwht_pdl(d_trel, d_su, d_sv, nullptr, d_x, d_xh, d_yh, d_y1, 1u, N, N, K, bits2, 2u), "tn m1");
        check_cuda(launch_q4_exl3_gemv_fwht_pdl(d_trel, d_su, d_sv, nullptr, d_x, d_xh, d_yh, d_ym, M,  N, N, K, bits2, 2u), "tn m7");
        /* SB fused path (d_yh == nullptr forces SB path) at M=1 */
        check_cuda(launch_q4_exl3_gemv_fwht_pdl(d_trel, d_su, d_sv, nullptr, d_x, d_xh, nullptr, d_ysb, 1u, N, N, K, bits2, 2u), "sb m1");
        check_cuda(cudaDeviceSynchronize(), "sync exl3");

        std::vector<float> y1(N), ym(static_cast<size_t>(M) * N), ysb(N);
        check_cuda(cudaMemcpy(y1.data(),  d_y1,  N * 4u, cudaMemcpyDeviceToHost), "d2h y1");
        check_cuda(cudaMemcpy(ym.data(),  d_ym,  ym.size() * 4u, cudaMemcpyDeviceToHost), "d2h ym");
        check_cuda(cudaMemcpy(ysb.data(), d_ysb, N * 4u, cudaMemcpyDeviceToHost), "d2h ysb");

        float max_law7 = 0.0f, max_sb = 0.0f;
        double max_fp64 = 0.0;
        for (uint32_t i = 0u; i < N; ++i) {
            max_law7 = std::max(max_law7, std::abs(y1[i] - ym[i]));
            max_sb   = std::max(max_sb,   std::abs(y1[i] - ysb[i]));
            max_fp64 = std::max(max_fp64, std::abs(static_cast<double>(y1[i]) - yh_ref[i]));
        }
        if (max_law7 != 0.0f || max_sb != 0.0f || max_fp64 > 2e-5) {
            std::fprintf(stderr, "FAIL EXL3 bits2=%u: law7=%.3e sb=%.3e fp64=%.3e\n", bits2, max_law7, max_sb, max_fp64);
            std::exit(1);
        }
        std::printf("  PASS EXL3 GEMV bits2=%u: fp64=%.2e, M1==M7 (0-ULP!) & TN==SB (0-ULP!)\n", bits2, max_fp64);

        cudaFree(d_trel); cudaFree(d_su); cudaFree(d_sv); cudaFree(d_x); cudaFree(d_xh);
        cudaFree(d_yh); cudaFree(d_y1); cudaFree(d_ym); cudaFree(d_ysb);
    }

    /* 4B. Q4_PLANAR_EXL3 3+4 DP4A Exact Argmax (even n_g=2 K=256 & odd n_g=3 K=384) vs Full EXL3 GEMV */
    for (uint32_t K : { 256u, 384u }) {
        const uint32_t V = (K == 256u) ? 32768u : 32896u;
        const uint32_t bits2 = 12u;
        const uint32_t tk = K >> 4u, tn = V >> 4u, words = bits2 << 3u;
        std::vector<uint16_t> h_trel(static_cast<size_t>(tk) * tn * words);
        for (auto& w : h_trel) w = static_cast<uint16_t>(u16d(rng));
        std::vector<float> h_su(K), h_sv(V);
        for (float& s : h_su) s = (dist(rng) >= 0.0f) ? 1.0f : -1.0f;
        for (float& s : h_sv) s = 0.05f * (1.0f + std::abs(dist(rng)));

        uint16_t* d_trel = nullptr;
        float *d_su = nullptr, *d_sv = nullptr, *d_x = nullptr, *d_xh = nullptr, *d_logits = nullptr;
        int32_t* d_arg = nullptr;
        check_cuda(cudaMalloc(&d_trel, h_trel.size() * 2u), "ptrel");
        check_cuda(cudaMalloc(&d_su,   K * 4u), "psu");
        check_cuda(cudaMalloc(&d_sv,   V * 4u), "psv");
        check_cuda(cudaMalloc(&d_x,    K * 4u), "px");
        check_cuda(cudaMalloc(&d_xh,   K * 4u), "pxh");
        check_cuda(cudaMalloc(&d_logits, V * 4u), "plog");
        check_cuda(cudaMalloc(&d_arg,  sizeof(int32_t)), "parg");
        check_cuda(cudaMemcpy(d_trel, h_trel.data(), h_trel.size() * 2u, cudaMemcpyHostToDevice), "cp ptr");
        check_cuda(cudaMemcpy(d_su,   h_su.data(),   K * 4u, cudaMemcpyHostToDevice), "cp psu");
        check_cuda(cudaMemcpy(d_sv,   h_sv.data(),   V * 4u, cudaMemcpyHostToDevice), "cp psv");

        Q4PlanarTargetDesc td{};
        td.kind = Q4_PLANAR_EXL3; td.d_w = d_trel; td.V = V; td.K = K;
        td.bits = bits2; td.output_mult = 1.0f; td.final_softcap = 0.0f;
        td.d_exl3_su = d_su; td.d_exl3_sv = d_sv; td.exl3_n_pad = V; td.exl3_variant = 2u;

        Qwen4PlanarLmHead head;
        check_cuda(head.build(td, nullptr, true), "planar build");
        assert(head.ready());

        std::vector<float> hx(K), hlog(V);
        for (int q = 0; q < 16; ++q) {
            if (q == 15) {
                std::fill(hx.begin(), hx.end(), 0.0f); /* Degenerate zero-vector tie-break check */
            } else {
                for (float& x : hx) x = dist(rng);
            }
            check_cuda(cudaMemcpy(d_x, hx.data(), K * 4u, cudaMemcpyHostToDevice), "cp px");
            check_cuda(head.launch_exact_argmax(d_x, d_arg, nullptr, nullptr, true), "planar argmax");
            check_cuda(launch_q4_exl3_gemv_fwht_pdl(d_trel, d_su, d_sv, nullptr, d_x, d_xh, nullptr, d_logits, 1u, V, V, K, bits2, 2u), "full exl3");
            check_cuda(cudaDeviceSynchronize(), "sync planar");
            int32_t got_id = -1;
            check_cuda(cudaMemcpy(&got_id, d_arg, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h arg");
            check_cuda(cudaMemcpy(hlog.data(), d_logits, V * 4u, cudaMemcpyDeviceToHost), "d2h log");
            int32_t ref_id = 0;
            float best = hlog[0];
            for (uint32_t r = 1u; r < V; ++r) {
                if (hlog[r] > best) { best = hlog[r]; ref_id = static_cast<int32_t>(r); }
            }
            if (got_id != ref_id) {
                std::fprintf(stderr, "FAIL Q4_PLANAR_EXL3 K=%u query %d: got=%d (%.6f) ref=%d (%.6f)\n",
                             K, q, got_id, hlog[got_id], ref_id, best);
                std::exit(1);
            }
            if (q == 0) {
                assert(head.exl3_proxy_ready());
                check_cuda(head.run_exl3_proxy_step(d_x, d_arg, 0.50f, nullptr, true), "proxy step");
                check_cuda(head.readback_exl3_proxy_async(head.h_proxy_out_pin, nullptr), "proxy d2h");
                check_cuda(cudaDeviceSynchronize(), "sync proxy");
                const Q4Exl3ProxyOut po = *head.h_proxy_out_pin;
                if (po.top_ids[0] != ref_id || !(po.top1_conf > 0.0f && po.top1_conf <= 1.0001f) ||
                    !(po.margin >= -1e-5f) || po.top_ids[1] < 0) {
                    std::fprintf(stderr, "FAIL Q4_PLANAR_EXL3 proxy K=%u: top0=%d ref=%d conf=%.4f marg=%.4f\n",
                                 K, po.top_ids[0], ref_id, po.top1_conf, po.margin);
                    std::exit(1);
                }
            }
        }
        head.destroy();
        cudaFree(d_trel); cudaFree(d_su); cudaFree(d_sv); cudaFree(d_x); cudaFree(d_xh); cudaFree(d_logits); cudaFree(d_arg);
        std::printf("  PASS Q4_PLANAR_EXL3 exact argmax + 7-bit proxy V=%u K=%u (16/16 0-ULP EXACT incl. zero-vec)\n", V, K);
    }
}

int main() {
    test_qsa_tp1234();
    test_exl3_embed_and_ple();
    test_hc_repack_and_mega_collapse();
    test_exl3_gemv_and_planar();
    std::puts("PASS ALL Wave 32A Qwen4 EXL3 + Universal TP=1/2/3/4 GPU parity tests");
    return 0;
}
"""


def run_wiring_checks():
    fr = FRONTIER_CUH.read_text()
    assert "case MAT_EXL3:" in fr and "Q4_PLANAR_EXL3" in fr, "MAT_EXL3 missing in q4_make_planar_desc"
    assert "m.gs == 16u || m.gs == 32u" in fr, "gs=16 missing in q4_hc_mat_ok"
    assert "q4_matrix_col_shard_align" in fr and "q4_shared_expert_can_shard" in fr, "shexp alignment guard missing"
    assert "q4_tp_qsa_head_split" in fr and "qsa_kv_replicated" in fr, "TP=3 Case-B QSA sharding missing"
    assert "q4_load_lm_head_b16" in fr, "Uneven Block-16 lm_head loader missing"
    assert "launch_q4_exl3_embed_lookup_pdl" in fr and "emb_graph_ok" in fr, "GPU EXL3 embed graph enable missing"
    assert "is_affine = 8u" in fr, "EXL3 VRAM PLE pin missing"
    assert "ple.image_token_id, ple.video_token_id" in fr and "mask_hist_tok" in fr, "P0 #1 PLE VL mask missing"
    assert "kv_valid_start" in fr and "kv_start_min" in fr, "P0 #2 MTP kv_valid_start prefix guard missing"
    print("PASS static wiring assertions on spark_frontier_qwen4.cuh")


def run_host_tests():
    q4_src = QWEN4_CUH.read_text()
    marker = "/* ============================================================================\n * 10. Pure Host Universal TP=1/2/3/4 & Codec Column-Alignment Helpers"
    idx = q4_src.index(marker)
    end = q4_src.rindex("} // namespace bloodengine::spark::qwen4")
    helpers = q4_src[idx:end]
    src = HOST_TEST_CPP.replace("__TP_HELPERS__", helpers)
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "host_tp_test"
        subprocess.run(["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
                       input=src, text=True, check=True)
        subprocess.run([str(exe)], check=True)


def run_cuda_tests():
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else None)
    if not nvcc:
        print("SKIP live CUDA tests (nvcc not found on this host)")
        return
    with tempfile.TemporaryDirectory() as td:
        cu = Path(td) / "qwen4_exl3_tp_test.cu"
        exe = Path(td) / "qwen4_exl3_tp_test"
        cu.write_text(CUDA_TEST_CU)
        subprocess.run([
            nvcc, "-std=c++17", "-O3", "-arch=native", "-Werror=all-warnings",
            f"-I{SPARK_DIR}", f"-I{SPARK_DIR.parent}",
            str(cu), "-o", str(exe),
        ], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    run_wiring_checks()
    run_host_tests()
    run_cuda_tests()

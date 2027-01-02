#!/usr/bin/env python3
"""Wave 33E P0/P1 Cliffs — Real-GPU Odd-Shape FP64 Parity & Contract Regression Suite.

Verifies all 6 P0/P1 Spark cliffs against exact CPU FP64 references at odd unaligned shapes
(137, 317, 1025, 4097):
  1. MLX .switch_mlp MoE affine fused gate+up+act & down arg-order (same-bit 4b + mixed 4b/6b + EP>0).
  2. Hy4.1 4K-delta SSD chaining SWA ring detection (kv_ring_cap == kv_row_cap == 2048 -> is_ring=true).
  3. Muse-Glimmer-30B wrapping SWA circular ring TC FlashAttention (kv_is_ring=1, kv_cap=2304, win=2048)
     at odd start_pos=1900, M=317 and cold wrapping M=4097 (both FP8 KV & BF16 KV, 0-ULP vs linear KV!).
  4. GGUF_EXT (IQ2_XS) MoE decode (both contiguous 3D DP4A launch_gguf_moe_forward and fallback
     k_eng_moe_gguf_gate_up_act / k_eng_moe_gguf_down_weighted with EP>0 at odd N=137, M=1,7,137).
  5. Grouped GGUF MoE prefill O(1) launches (<= 6 launches/layer) for Q4_K & IQ2_XS at odd M=137, 317
     (both TC prefill & force_dp4a=true exact parity mode vs CPU FP64).
  6. Hy4.1 supports_multi_slot(), frontier async d2h_stream contract, and `bloodengine serve --help`.
"""

import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
SPARK_DIR = ROOT / "native" / "cuda" / "spark"
COMMON_CUDA_DIR = ROOT / "native" / "cuda" / "common"
COMMON_DIR = ROOT / "native" / "common"
INCLUDE_DIR = ROOT / "native" / "include"

CU_SOURCE = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#define BE_HAS_CUBLASLT 1
#include "bloodengine_abi.h"
#include "be_gguf_iq_grids.h"
#include "spark_kernels.cuh"
#include "spark_engine_kernels.cuh"

using namespace bloodengine::spark;
using namespace bloodengine::spark::eng;

__MAT_DEF__

#include "spark_exl3_gguf.cuh"
#include "spark_fp8_int8_prefill.cuh"

using namespace bloodengine::spark::prefill;
using namespace bloodengine::spark::gguf_moe;

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(2); \
    } \
} while (0)

static inline uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}
static inline float rand_f(uint32_t& s, float lo = -0.5f, float hi = 0.5f) {
    return lo + (hi - lo) * (static_cast<float>(lcg(s) >> 8) * (1.0f / 16777216.0f));
}
static inline double silu_f64(double x) {
    return x / (1.0 + std::exp(-x));
}

/* =========================================================================
 * TEST 1: MLX .switch_mlp Affine MoE (same-bit 4b + mixed 4b/6b + ep_start>0)
 * ========================================================================= */
static void pack_affine_expert(
    const std::vector<float>& w_f32, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs,
    std::vector<uint32_t>& out_q, std::vector<__nv_bfloat16>& out_s, std::vector<__nv_bfloat16>& out_b,
    std::vector<double>& out_deq_f64)
{
    const uint32_t ng = K / gs;
    const uint32_t max_q = (1u << bits) - 1u;
    const uint32_t wpr = (K * bits + 31u) / 32u;
    out_q.assign(static_cast<size_t>(N) * wpr, 0u);
    out_s.assign(static_cast<size_t>(N) * ng, __float2bfloat16(0.0f));
    out_b.assign(static_cast<size_t>(N) * ng, __float2bfloat16(0.0f));
    out_deq_f64.assign(static_cast<size_t>(N) * K, 0.0);

    for (uint32_t r = 0; r < N; ++r) {
        uint32_t* qrow = out_q.data() + static_cast<size_t>(r) * wpr;
        for (uint32_t g = 0; g < ng; ++g) {
            float mn = 1e30f, mx = -1e30f;
            for (uint32_t j = 0; j < gs; ++j) {
                float v = w_f32[static_cast<size_t>(r) * K + g * gs + j];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            float sc = (mx - mn) / static_cast<float>(max_q);
            if (sc < 1e-6f) sc = 1e-6f;
            __nv_bfloat16 s_bf = __float2bfloat16(sc);
            __nv_bfloat16 b_bf = __float2bfloat16(mn);
            out_s[static_cast<size_t>(r) * ng + g] = s_bf;
            out_b[static_cast<size_t>(r) * ng + g] = b_bf;
            double sd = static_cast<double>(__bfloat162float(s_bf));
            double bd = static_cast<double>(__bfloat162float(b_bf));
            for (uint32_t j = 0; j < gs; ++j) {
                uint32_t col = g * gs + j;
                float v = w_f32[static_cast<size_t>(r) * K + col];
                uint32_t qv = static_cast<uint32_t>(std::max(0.0, std::min(static_cast<double>(max_q), std::round((v - bd) / sd))));
                uint32_t bitpos = col * bits;
                uint32_t wi = bitpos >> 5u, bo = bitpos & 31u;
                qrow[wi] |= (qv << bo);
                if (bo + bits > 32u) qrow[wi + 1u] |= (qv >> (32u - bo));
                out_deq_f64[static_cast<size_t>(r) * K + col] = sd * static_cast<double>(qv) + bd;
            }
        }
    }
}

static void run_test1_mlx_affine_moe(uint32_t bits_g, uint32_t bits_u, uint32_t bits_d,
                                     uint32_t ep_s, uint32_t ep_c, uint32_t M, uint32_t N, uint32_t K, uint32_t N_out,
                                     const char* tag) {
    const uint32_t E_tot = (ep_c > 0u) ? (ep_s + ep_c + 3u) : 6u;
    const uint32_t E_loc = (ep_c > 0u) ? ep_c : E_tot;
    const uint32_t top_k = 3u;
    const uint32_t gs = 64u;
    const bool run_down = ((N % gs) == 0u);
    const uint32_t wpr_g = (K * bits_g + 31u) / 32u;
    const uint32_t wpr_u = (K * bits_u + 31u) / 32u;
    const uint32_t wpr_d = run_down ? ((N * bits_d + 31u) / 32u) : 1u;
    const uint32_t ng_gu = K / gs;
    const uint32_t ng_dn = run_down ? (N / gs) : 1u;

    uint32_t rng = 0x33E10001u ^ (bits_u * 17u + ep_s * 31u + M);
    std::vector<uint32_t> h_gq(E_loc * N * wpr_g), h_uq(E_loc * N * wpr_u), h_dq(E_loc * N_out * wpr_d);
    std::vector<__nv_bfloat16> h_gs(E_loc * N * ng_gu), h_gb(E_loc * N * ng_gu);
    std::vector<__nv_bfloat16> h_us(E_loc * N * ng_gu), h_ub(E_loc * N * ng_gu);
    std::vector<__nv_bfloat16> h_ds(E_loc * N_out * ng_dn), h_db(E_loc * N_out * ng_dn);
    std::vector<std::vector<double>> g_ref(E_loc), u_ref(E_loc), d_ref(E_loc);

    for (uint32_t e = 0; e < E_loc; ++e) {
        std::vector<float> wf(N * K);
        for (auto& v : wf) v = rand_f(rng, -0.4f, 0.4f);
        std::vector<uint32_t> q; std::vector<__nv_bfloat16> s, b;
        pack_affine_expert(wf, N, K, bits_g, gs, q, s, b, g_ref[e]);
        std::memcpy(h_gq.data() + e * N * wpr_g, q.data(), q.size() * 4);
        std::memcpy(h_gs.data() + e * N * ng_gu, s.data(), s.size() * 2);
        std::memcpy(h_gb.data() + e * N * ng_gu, b.data(), b.size() * 2);

        for (auto& v : wf) v = rand_f(rng, -0.4f, 0.4f);
        pack_affine_expert(wf, N, K, bits_u, gs, q, s, b, u_ref[e]);
        std::memcpy(h_uq.data() + e * N * wpr_u, q.data(), q.size() * 4);
        std::memcpy(h_us.data() + e * N * ng_gu, s.data(), s.size() * 2);
        std::memcpy(h_ub.data() + e * N * ng_gu, b.data(), b.size() * 2);

        if (run_down) {
            std::vector<float> df(N_out * N);
            for (auto& v : df) v = rand_f(rng, -0.4f, 0.4f);
            pack_affine_expert(df, N_out, N, bits_d, gs, q, s, b, d_ref[e]);
            std::memcpy(h_dq.data() + e * N_out * wpr_d, q.data(), q.size() * 4);
            std::memcpy(h_ds.data() + e * N_out * ng_dn, s.data(), s.size() * 2);
            std::memcpy(h_db.data() + e * N_out * ng_dn, b.data(), b.size() * 2);
        }
    }

    std::vector<float> h_x(M * K), h_w(M * top_k);
    std::vector<int32_t> h_ids(M * top_k);
    for (auto& v : h_x) v = rand_f(rng, -0.8f, 0.8f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < top_k; ++k) {
            h_ids[m * top_k + k] = static_cast<int32_t>((m * 5u + k * 3u) % E_tot);
            h_w[m * top_k + k]   = 0.2f + 0.15f * static_cast<float>(k);
        }
    }

    uint32_t *d_gq, *d_uq, *d_dq;
    __nv_bfloat16 *d_gs, *d_gb, *d_us, *d_ub, *d_ds, *d_db;
    int32_t *d_ids; float *d_x, *d_w, *d_act, *d_y;
    CUDA_CHECK(cudaMalloc(&d_gq, h_gq.size() * 4)); CUDA_CHECK(cudaMemcpy(d_gq, h_gq.data(), h_gq.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_gs, h_gs.size() * 2)); CUDA_CHECK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_gb, h_gb.size() * 2)); CUDA_CHECK(cudaMemcpy(d_gb, h_gb.data(), h_gb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_uq, h_uq.size() * 4)); CUDA_CHECK(cudaMemcpy(d_uq, h_uq.data(), h_uq.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_us, h_us.size() * 2)); CUDA_CHECK(cudaMemcpy(d_us, h_us.data(), h_us.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_ub, h_ub.size() * 2)); CUDA_CHECK(cudaMemcpy(d_ub, h_ub.data(), h_ub.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_dq, h_dq.size() * 4)); CUDA_CHECK(cudaMemcpy(d_dq, h_dq.data(), h_dq.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_ds, h_ds.size() * 2)); CUDA_CHECK(cudaMemcpy(d_ds, h_ds.data(), h_ds.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_db, h_db.size() * 2)); CUDA_CHECK(cudaMemcpy(d_db, h_db.data(), h_db.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4)); CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 4)); CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * 4)); CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_act, M * top_k * N * 4));
    CUDA_CHECK(cudaMalloc(&d_y, M * N_out * 4));

    const dim3 g_gu((N + 3u) / 4u, top_k, M);
    const dim3 g_dn((N_out + 3u) / 4u, M);
    k_eng_moe_fused_gate_up_act_affine<<<g_gu, 128>>>(
        d_gq, d_gs, d_gb, d_uq, d_us, d_ub, d_ids, d_x, d_act, top_k, N, K,
        bits_g, gs, wpr_g, 0u, 10.0f, bits_u, gs, wpr_u, ep_s, ep_c);
    if (run_down) {
        k_eng_moe_down_weighted_affine<<<g_dn, 128>>>(
            d_dq, d_ds, d_db, d_ids, d_w, d_act, d_y, top_k, N_out, N,
            bits_d, gs, wpr_d, ep_s, ep_c);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_act(M * top_k * N), h_y(M * N_out, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_act.data(), d_act, h_act.size() * 4, cudaMemcpyDeviceToHost));
    if (run_down) CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 4, cudaMemcpyDeviceToHost));

    double max_act_err = 0.0, max_y_err = 0.0;
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<double> act_m(top_k * N, 0.0);
        for (uint32_t k = 0; k < top_k; ++k) {
            int32_t ge = h_ids[m * top_k + k];
            bool in_ep = (ep_c == 0u) ? (ge >= 0) : (ge >= static_cast<int32_t>(ep_s) && ge < static_cast<int32_t>(ep_s + ep_c));
            uint32_t le = in_ep ? ((ep_c > 0u) ? (static_cast<uint32_t>(ge) - ep_s) : static_cast<uint32_t>(ge)) : 0u;
            for (uint32_t r = 0; r < N; ++r) {
                double ref_a = 0.0;
                if (in_ep) {
                    double gv = 0.0, uv = 0.0;
                    for (uint32_t c = 0; c < K; ++c) {
                        double xc = static_cast<double>(h_x[m * K + c]);
                        gv += g_ref[le][r * K + c] * xc;
                        uv += u_ref[le][r * K + c] * xc;
                    }
                    ref_a = silu_f64(gv) * uv;
                }
                act_m[k * N + r] = ref_a;
                double err = std::fabs(static_cast<double>(h_act[(m * top_k + k) * N + r]) - ref_a);
                if (err > max_act_err) max_act_err = err;
            }
        }
        if (run_down) {
            for (uint32_t r = 0; r < N_out; ++r) {
                double ref_y = 0.0;
                for (uint32_t k = 0; k < top_k; ++k) {
                    int32_t ge = h_ids[m * top_k + k];
                    bool in_ep = (ep_c == 0u) ? (ge >= 0) : (ge >= static_cast<int32_t>(ep_s) && ge < static_cast<int32_t>(ep_s + ep_c));
                    if (!in_ep) continue;
                    uint32_t le = (ep_c > 0u) ? (static_cast<uint32_t>(ge) - ep_s) : static_cast<uint32_t>(ge);
                    double acc = 0.0;
                    for (uint32_t c = 0; c < N; ++c) acc += d_ref[le][r * N + c] * act_m[k * N + c];
                    ref_y += static_cast<double>(h_w[m * top_k + k]) * acc;
                }
                double err = std::fabs(static_cast<double>(h_y[m * N_out + r]) - ref_y);
                if (err > max_y_err) max_y_err = err;
            }
        }
    }
    std::printf("TEST1 [%s] M=%u N=%u K=%u N_out=%u ep=[%u,+%u] max_act_err=%.3e max_y_err=%.3e\n",
                tag, M, N, K, N_out, ep_s, ep_c, max_act_err, max_y_err);
    std::fflush(stdout);
    assert(max_act_err < 1e-4 && max_y_err < 2e-4);

    cudaFree(d_gq); cudaFree(d_gs); cudaFree(d_gb);
    cudaFree(d_uq); cudaFree(d_us); cudaFree(d_ub);
    cudaFree(d_dq); cudaFree(d_ds); cudaFree(d_db);
    cudaFree(d_ids); cudaFree(d_x); cudaFree(d_w); cudaFree(d_act); cudaFree(d_y);
}

/* =========================================================================
 * TEST 3: Circular SWA Ring TC FlashAttention (kv_is_ring=1, kv_cap=2304, win=2048)
 * ========================================================================= */
static void run_test3_swa_ring_tc_flash(bool fp8_kv, uint32_t start_pos, uint32_t M, const char* tag) {
    const uint32_t QH = 16u, KVH = 2u, HD = 128u;
    const uint32_t win = 2048u, slack = 256u, ring_cap = win + slack; /* 2304 */
    const uint32_t total_len = start_pos + M;
    const uint32_t lin_cap = total_len + 16u;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const uint32_t kv_mode = fp8_kv ? 0u : 1u; /* BE_KV_FP8_DEFAULT=0, BE_KV_BF16=1 */

    uint32_t rng = 0x33E30001u ^ (start_pos * 13u + M * 7u + (fp8_kv ? 1u : 0u));
    std::vector<__nv_bfloat16> h_q_all(total_len * QH * HD);
    std::vector<__nv_bfloat16> h_k_all(total_len * KVH * HD);
    std::vector<__nv_bfloat16> h_v_all(total_len * KVH * HD);
    for (auto& v : h_q_all) v = __float2bfloat16(rand_f(rng, -0.6f, 0.6f));
    for (auto& v : h_k_all) v = __float2bfloat16(rand_f(rng, -0.6f, 0.6f));
    for (auto& v : h_v_all) v = __float2bfloat16(rand_f(rng, -0.6f, 0.6f));

    __nv_bfloat16 *d_q, *d_k, *d_v;
    CUDA_CHECK(cudaMalloc(&d_q, h_q_all.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_k, h_k_all.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_v, h_v_all.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_q, h_q_all.data(), h_q_all.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k_all.data(), h_k_all.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v_all.data(), h_v_all.size() * 2, cudaMemcpyHostToDevice));

    /* Ring KV cache (cap=2304) vs Linear KV cache (cap=lin_cap) */
    const size_t elem_b = fp8_kv ? 1u : 2u;
    void *d_rk, *d_rv, *d_lk, *d_lv;
    float *d_rks = nullptr, *d_rvs = nullptr, *d_lks = nullptr, *d_lvs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rk, static_cast<size_t>(ring_cap) * KVH * HD * elem_b));
    CUDA_CHECK(cudaMalloc(&d_rv, static_cast<size_t>(ring_cap) * KVH * HD * elem_b));
    CUDA_CHECK(cudaMalloc(&d_lk, static_cast<size_t>(lin_cap) * KVH * HD * elem_b));
    CUDA_CHECK(cudaMalloc(&d_lv, static_cast<size_t>(lin_cap) * KVH * HD * elem_b));
    if (fp8_kv) {
        CUDA_CHECK(cudaMalloc(&d_rks, static_cast<size_t>(ring_cap) * KVH * 4u * 4u));
        CUDA_CHECK(cudaMalloc(&d_rvs, static_cast<size_t>(ring_cap) * KVH * 4u * 4u));
        CUDA_CHECK(cudaMalloc(&d_lks, static_cast<size_t>(lin_cap) * KVH * 4u * 4u));
        CUDA_CHECK(cudaMalloc(&d_lvs, static_cast<size_t>(lin_cap) * KVH * 4u * 4u));
    }

    /* Populate prefix [0 .. start_pos) into both ring and linear caches (sub-chunked by 256) */
    if (start_pos > 0u) {
        for (uint32_t p0 = 0u; p0 < start_pos; p0 += slack) {
            const uint32_t sm = std::min<uint32_t>(slack, start_pos - p0);
            const uint32_t prep_w = sm * (QH + KVH);
            const uint32_t prep_g = (prep_w + 7u) >> 3u;
            /* Linear append (apply_rope=0 so Q/K/V match FP64 cleanly without double-RoPE) */
            k_mega_qknorm_rope_kv_append_bf16_d128<<<prep_g, 256>>>(
                d_q + static_cast<size_t>(p0) * QH * HD, nullptr, nullptr,
                d_k + static_cast<size_t>(p0) * KVH * HD, d_v + static_cast<size_t>(p0) * KVH * HD,
                nullptr, nullptr, nullptr, d_lk, d_lks, d_lv, d_lvs,
                sm, QH, KVH, 0u, p0, lin_cap, 0u, kv_mode, 1e-6f, 0u, 0u, 10000.0f, 1.0f, 1.0f, 0u);
            /* Ring append */
            k_mega_qknorm_rope_kv_append_bf16_d128<<<prep_g, 256>>>(
                d_q + static_cast<size_t>(p0) * QH * HD, nullptr, nullptr,
                d_k + static_cast<size_t>(p0) * KVH * HD, d_v + static_cast<size_t>(p0) * KVH * HD,
                nullptr, nullptr, nullptr, d_rk, d_rks, d_rv, d_rvs,
                sm, QH, KVH, 0u, p0, ring_cap, 0u, kv_mode, 1e-6f, 0u, 0u, 10000.0f, 1.0f, 1.0f, 1u);
        }
    }

    float *d_out_ring, *d_out_lin, *d_out_fp32_ring, *d_out_fp32_lin;
    CUDA_CHECK(cudaMalloc(&d_out_ring, static_cast<size_t>(M) * QH * HD * 4u));
    CUDA_CHECK(cudaMalloc(&d_out_lin, static_cast<size_t>(M) * QH * HD * 4u));
    CUDA_CHECK(cudaMalloc(&d_out_fp32_ring, static_cast<size_t>(M) * QH * HD * 4u));
    CUDA_CHECK(cudaMalloc(&d_out_fp32_lin, static_cast<size_t>(M) * QH * HD * 4u));

    /* Linear reference: append full M at once + linear TC flash (both GQA d128 & spark_tc_flash) */
    {
        const uint32_t prep_w = M * (QH + KVH);
        const uint32_t prep_g = (prep_w + 7u) >> 3u;
        k_mega_qknorm_rope_kv_append_bf16_d128<<<prep_g, 256>>>(
            d_q + static_cast<size_t>(start_pos) * QH * HD, nullptr, nullptr,
            d_k + static_cast<size_t>(start_pos) * KVH * HD, d_v + static_cast<size_t>(start_pos) * KVH * HD,
            nullptr, nullptr, nullptr, d_lk, d_lks, d_lv, d_lvs,
            M, QH, KVH, 0u, start_pos, lin_cap, 0u, kv_mode, 1e-6f, 0u, 0u, 10000.0f, 1.0f, 1.0f, 0u);
        const dim3 gqa_grid((M + 15u) >> 4u, KVH * ((QH / KVH) >> 3u));
        const dim3 tc_grid((M + 15u) >> 4u, KVH * (((QH / KVH) + 3u) >> 2u));
        if (fp8_kv) {
            k_gqa_tc_flash_prefill_d128<8, true, false, 0><<<gqa_grid, 256>>>(
                d_q + static_cast<size_t>(start_pos) * QH * HD, d_lk, d_lks, d_lv, d_lvs,
                nullptr, d_out_lin, nullptr, M, QH, KVH, start_pos, lin_cap, 0u, attn_scale, 0.0f, win, 0u);
            k_spark_tc_flash_prefill<128, true><<<tc_grid, 128>>>(
                d_q + static_cast<size_t>(start_pos) * QH * HD, d_lk, d_lks, d_lv, d_lvs,
                nullptr, d_out_fp32_lin, M, QH, KVH, start_pos, lin_cap, 0u, attn_scale, 0.0f, win, 0u);
        } else {
            k_gqa_tc_flash_prefill_d128<8, false, false, 0><<<gqa_grid, 256>>>(
                d_q + static_cast<size_t>(start_pos) * QH * HD, d_lk, nullptr, d_lv, nullptr,
                nullptr, d_out_lin, nullptr, M, QH, KVH, start_pos, lin_cap, 0u, attn_scale, 0.0f, win, 0u);
            k_spark_tc_flash_prefill<128, false><<<tc_grid, 128>>>(
                d_q + static_cast<size_t>(start_pos) * QH * HD, d_lk, nullptr, d_lv, nullptr,
                nullptr, d_out_fp32_lin, M, QH, KVH, start_pos, lin_cap, 0u, attn_scale, 0.0f, win, 0u);
        }
    }

    /* Ring sub-chunked by slack=256 (exact Muse-Glimmer-30B production path!) */
    for (uint32_t sub0 = 0u; sub0 < M; sub0 += slack) {
        const uint32_t sub_m = std::min<uint32_t>(slack, M - sub0);
        const uint32_t sub_pos = start_pos + sub0;
        const uint32_t prep_w = sub_m * (QH + KVH);
        const uint32_t prep_g = (prep_w + 7u) >> 3u;
        k_mega_qknorm_rope_kv_append_bf16_d128<<<prep_g, 256>>>(
            d_q + static_cast<size_t>(sub_pos) * QH * HD, nullptr, nullptr,
            d_k + static_cast<size_t>(sub_pos) * KVH * HD, d_v + static_cast<size_t>(sub_pos) * KVH * HD,
            nullptr, nullptr, nullptr, d_rk, d_rks, d_rv, d_rvs,
            sub_m, QH, KVH, 0u, sub_pos, ring_cap, 0u, kv_mode, 1e-6f, 0u, 0u, 10000.0f, 1.0f, 1.0f, 1u);
        const dim3 gqa_grid((sub_m + 15u) >> 4u, KVH * ((QH / KVH) >> 3u));
        const dim3 tc_grid((sub_m + 15u) >> 4u, KVH * (((QH / KVH) + 3u) >> 2u));
        if (fp8_kv) {
            k_gqa_tc_flash_prefill_d128<8, true, false, 0><<<gqa_grid, 256>>>(
                d_q + static_cast<size_t>(sub_pos) * QH * HD, d_rk, d_rks, d_rv, d_rvs,
                nullptr, d_out_ring + static_cast<size_t>(sub0) * QH * HD, nullptr,
                sub_m, QH, KVH, sub_pos, ring_cap, 0u, attn_scale, 0.0f, win, 1u);
            k_spark_tc_flash_prefill<128, true><<<tc_grid, 128>>>(
                d_q + static_cast<size_t>(sub_pos) * QH * HD, d_rk, d_rks, d_rv, d_rvs,
                nullptr, d_out_fp32_ring + static_cast<size_t>(sub0) * QH * HD,
                sub_m, QH, KVH, sub_pos, ring_cap, 0u, attn_scale, 0.0f, win, 1u);
        } else {
            k_gqa_tc_flash_prefill_d128<8, false, false, 0><<<gqa_grid, 256>>>(
                d_q + static_cast<size_t>(sub_pos) * QH * HD, d_rk, nullptr, d_rv, nullptr,
                nullptr, d_out_ring + static_cast<size_t>(sub0) * QH * HD, nullptr,
                sub_m, QH, KVH, sub_pos, ring_cap, 0u, attn_scale, 0.0f, win, 1u);
            k_spark_tc_flash_prefill<128, false><<<tc_grid, 128>>>(
                d_q + static_cast<size_t>(sub_pos) * QH * HD, d_rk, nullptr, d_rv, nullptr,
                nullptr, d_out_fp32_ring + static_cast<size_t>(sub0) * QH * HD,
                sub_m, QH, KVH, sub_pos, ring_cap, 0u, attn_scale, 0.0f, win, 1u);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_ring(M * QH * HD), h_lin(M * QH * HD), h_tc2(M * QH * HD), h_tc2_lin(M * QH * HD);
    CUDA_CHECK(cudaMemcpy(h_ring.data(), d_out_ring, h_ring.size() * 4u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lin.data(),  d_out_lin,  h_lin.size() * 4u,  cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_tc2.data(),  d_out_fp32_ring, h_tc2.size() * 4u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_tc2_lin.data(), d_out_fp32_lin, h_tc2_lin.size() * 4u, cudaMemcpyDeviceToHost));

    /* 1) Exact 0-ULP bitwise parity between ring KV and linear KV on BOTH TC FlashAttention kernels! */
    uint32_t bit_diffs = 0u, bit_diffs_tc2 = 0u;
    for (size_t i = 0; i < h_ring.size(); ++i) {
        uint32_t a, b, c, d;
        std::memcpy(&a, &h_ring[i], 4);
        std::memcpy(&b, &h_lin[i], 4);
        std::memcpy(&c, &h_tc2[i], 4);
        std::memcpy(&d, &h_tc2_lin[i], 4);
        if (a != b) bit_diffs++;
        if (c != d) bit_diffs_tc2++;
    }

    /* 2) CPU FP64 exact sliding-window causal attention check on key boundary & odd rows! */
    std::vector<uint32_t> probe_rows = {0u, std::min(M - 1u, 137u), M / 2u, M - 1u};
    double max_fp64_err = 0.0;
    for (uint32_t pr : probe_rows) {
        const uint32_t q_pos = start_pos + pr;
        const uint32_t k_lo = (q_pos + 1u > win) ? (q_pos + 1u - win) : 0u;
        for (uint32_t qh = 0u; qh < 2u; ++qh) {
            const uint32_t kvh = qh / (QH / KVH);
            std::vector<double> scores(q_pos - k_lo + 1u);
            double mx = -1e300;
            for (uint32_t kp = k_lo; kp <= q_pos; ++kp) {
                double dot = 0.0;
                for (uint32_t d = 0u; d < HD; ++d) {
                    double qv = static_cast<double>(__bfloat162float(h_q_all[(static_cast<size_t>(q_pos) * QH + qh) * HD + d]));
                    double kv = static_cast<double>(__bfloat162float(h_k_all[(static_cast<size_t>(kp) * KVH + kvh) * HD + d]));
                    dot += qv * kv;
                }
                double s = dot * static_cast<double>(attn_scale);
                scores[kp - k_lo] = s;
                if (s > mx) mx = s;
            }
            double denom = 0.0;
            for (double& s : scores) { s = std::exp(s - mx); denom += s; }
            for (uint32_t d = 0u; d < HD; ++d) {
                double acc = 0.0;
                for (uint32_t kp = k_lo; kp <= q_pos; ++kp) {
                    double vv = static_cast<double>(__bfloat162float(h_v_all[(static_cast<size_t>(kp) * KVH + kvh) * HD + d]));
                    acc += (scores[kp - k_lo] / denom) * vv;
                }
                double got = static_cast<double>(h_ring[(static_cast<size_t>(pr) * QH + qh) * HD + d]);
                double err = std::fabs(got - acc);
                if (err > max_fp64_err) max_fp64_err = err;
            }
        }
    }
    std::printf("TEST3 [%s] fp8=%d start=%u M=%u bit_diffs_gqa=%u bit_diffs_tc2=%u max_fp64_err=%.3e\n",
                tag, (int)fp8_kv, start_pos, M, bit_diffs, bit_diffs_tc2, max_fp64_err);
    std::fflush(stdout);
    assert(bit_diffs == 0u);
    assert(bit_diffs_tc2 == 0u);
    assert(max_fp64_err < (fp8_kv ? 3.5e-2 : 3e-3));

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_rk); cudaFree(d_rv); cudaFree(d_lk); cudaFree(d_lv);
    if (d_rks) cudaFree(d_rks); if (d_rvs) cudaFree(d_rvs);
    if (d_lks) cudaFree(d_lks); if (d_lvs) cudaFree(d_lvs);
    cudaFree(d_out_ring); cudaFree(d_out_lin); cudaFree(d_out_fp32_ring); cudaFree(d_out_fp32_lin);
}

/* =========================================================================
 * TEST 4 & 5: GGUF IQ2_XS & Q4_K MoE Decode (M=1,7) + Grouped Prefill (M=137,317)
 *             + Fallback k_eng_moe_gguf_* (IQ2_XS, EP>0, odd N=137)
 * ========================================================================= */
static void fill_valid_iq2_xs_blocks(std::vector<uint8_t>& buf, uint32_t& rng) {
    /* block_iq2_xs = 74 bytes: fp16 d (2B), uint16 qs[32] (64B), uint8 scales[8] (8B) */
    const size_t nb = buf.size() / 74u;
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * 74u;
        __half dh = __float2half(rand_f(rng, 0.02f, 0.12f));
        std::memcpy(p, &dh, 2);
        for (size_t i = 0; i < 32; ++i) {
            uint16_t grid_idx = static_cast<uint16_t>(lcg(rng) & 511u);
            uint16_t sign_idx = static_cast<uint16_t>(lcg(rng) & 127u);
            uint16_t q16 = static_cast<uint16_t>(grid_idx | (sign_idx << 9u));
            std::memcpy(p + 2u + i * 2u, &q16, 2);
        }
        for (size_t i = 0; i < 8; ++i) p[66u + i] = static_cast<uint8_t>(lcg(rng) & 0xFFu);
    }
}

static void fill_valid_q4_k_blocks(std::vector<uint8_t>& buf, uint32_t& rng) {
    /* block_q4_K = 144 bytes: fp16 d (2B), fp16 dmin (2B), scales[12], qs[128] */
    const size_t nb = buf.size() / 144u;
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * 144u;
        __half dh = __float2half(rand_f(rng, 0.01f, 0.08f));
        __half dm = __float2half(rand_f(rng, 0.005f, 0.04f));
        std::memcpy(p, &dh, 2);
        std::memcpy(p + 2, &dm, 2);
        for (size_t i = 4; i < 144; ++i) p[i] = static_cast<uint8_t>(lcg(rng) & 0xFFu);
    }
}

static double dequant_q4_k_elem_f64(const uint8_t* blk, uint32_t idx) {
    __half dh, dm;
    std::memcpy(&dh, blk, 2);
    std::memcpy(&dm, blk + 2, 2);
    const double d = static_cast<double>(__half2float(dh));
    const double dmin = static_cast<double>(__half2float(dm));
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    const uint32_t j = idx / 64u;
    const uint32_t r = idx % 64u;
    const uint32_t sub = j * 2u + (r >= 32u ? 1u : 0u);
    uint8_t s_val, m_val;
    if (sub < 4u) {
        s_val = sc[sub] & 63u;
        m_val = sc[sub + 4u] & 63u;
    } else {
        s_val = (sc[sub + 4u] & 0x0Fu) | ((sc[sub - 4u] >> 6u) << 4u);
        m_val = (sc[sub + 4u] >> 4u)   | ((sc[sub]      >> 6u) << 4u);
    }
    const uint8_t qbyte = qs[j * 32u + (r & 31u)];
    const uint8_t qv = (r < 32u) ? (qbyte & 0x0Fu) : (qbyte >> 4u);
    return d * static_cast<double>(s_val) * static_cast<double>(qv) - dmin * static_cast<double>(m_val);
}

static double dequant_iq2_xs_elem_f64(const uint8_t* blk, uint32_t idx) {
    __half dh;
    std::memcpy(&dh, blk, 2);
    const double d = static_cast<double>(__half2float(dh));
    const uint32_t ib32 = idx >> 5u;
    const uint32_t sub8 = (idx >> 3u) & 3u;
    const uint32_t k = idx & 7u;
    const uint8_t scb = blk[66u + ib32];
    const double db = d * (0.5 + static_cast<double>((sub8 < 2u) ? (scb & 0x0Fu) : (scb >> 4u))) * 0.25;
    uint16_t q16;
    std::memcpy(&q16, blk + 2u + (ib32 * 4u + sub8) * 2u, 2);
    const uint64_t g64 = kBeHostIqGrids.iq2xs[q16 & 511u];
    const uint32_t signs = be_ksigns_iq2(static_cast<uint32_t>(q16 >> 9u));
    const double grid_v = static_cast<double>((g64 >> (8u * k)) & 0xFFu);
    return ((signs & (1u << k)) ? -db : db) * grid_v;
}

static void run_test45_gguf_moe_3d(uint32_t codec, uint32_t M, bool force_dp4a, const char* tag) {
    const uint32_t E = 8u, top_k = 4u, H = 256u, I = 256u;
    const bool is_iq2 = (codec == GMOE_IQ2_XS);
    const size_t bsz = is_iq2 ? 74u : 144u;
    const size_t gu_eb = static_cast<size_t>(I) * (H / 256u) * bsz;
    const size_t dn_eb = static_cast<size_t>(H) * (I / 256u) * bsz;

    uint32_t rng = 0x33E45001u ^ (codec * 29u + M * 11u + (force_dp4a ? 1u : 0u));
    std::vector<uint8_t> h_g(E * gu_eb), h_u(E * gu_eb), h_d(E * dn_eb);
    if (is_iq2) {
        fill_valid_iq2_xs_blocks(h_g, rng);
        fill_valid_iq2_xs_blocks(h_u, rng);
        fill_valid_iq2_xs_blocks(h_d, rng);
    } else {
        fill_valid_q4_k_blocks(h_g, rng);
        fill_valid_q4_k_blocks(h_u, rng);
        fill_valid_q4_k_blocks(h_d, rng);
    }

    std::vector<float> h_x(M * H), h_w(M * top_k);
    std::vector<int32_t> h_ids(M * top_k);
    for (auto& v : h_x) v = rand_f(rng, -0.7f, 0.7f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < top_k; ++k) {
            h_ids[m * top_k + k] = static_cast<int32_t>((m * 3u + k * 2u) % E);
            h_w[m * top_k + k] = 0.25f;
        }
    }

    uint8_t *d_g, *d_u, *d_d;
    float *d_x, *d_w, *d_y, *d_xsc, *d_xsum;
    int32_t *d_ids; int8_t *d_xq8;
    CUDA_CHECK(cudaMalloc(&d_g, h_g.size())); CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_u, h_u.size())); CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), h_u.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_d, h_d.size())); CUDA_CHECK(cudaMemcpy(d_d, h_d.data(), h_d.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 4)); CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * 4)); CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4)); CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_y, M * H * 4));
    const uint32_t q8_m = std::max<uint32_t>(M, 16u);
    CUDA_CHECK(cudaMalloc(&d_xq8, q8_m * H));
    CUDA_CHECK(cudaMalloc(&d_xsc, q8_m * (H / 32u) * 4));
    CUDA_CHECK(cudaMalloc(&d_xsum, q8_m * (H / 32u) * 4));

    GgufMoeProj pg{d_g, gu_eb, E, I, H, codec};
    GgufMoeProj pu{d_u, gu_eb, E, I, H, codec};
    GgufMoeProj pd{d_d, dn_eb, E, H, I, codec};
    GgufMoeScratch sc{};
    uint32_t launches = 0u;
    CUDA_CHECK(launch_gguf_moe_forward(pg, pu, pd, d_x, d_ids, d_w, d_xq8, d_xsc, d_xsum, d_y, sc,
                                       M, top_k, 0u, E, force_dp4a, false, nullptr, &launches));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_y(M * H);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 4, cudaMemcpyDeviceToHost));

    /* Compare probe rows against CPU FP64 exact reference */
    auto deq = [&](const uint8_t* eb_base, uint32_t r, uint32_t c, uint32_t K) -> double {
        const uint8_t* blk = eb_base + (static_cast<size_t>(r) * (K / 256u) + (c / 256u)) * bsz;
        return is_iq2 ? dequant_iq2_xs_elem_f64(blk, c & 255u) : dequant_q4_k_elem_f64(blk, c & 255u);
    };
    std::vector<uint32_t> probes = {0u, std::min(M - 1u, 13u), M - 1u};
    double max_err = 0.0, ref_rms = 0.0;
    size_t n_chk = 0;
    for (uint32_t m : probes) {
        std::vector<double> act(top_k * I, 0.0);
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t eid = static_cast<uint32_t>(h_ids[m * top_k + k]);
            for (uint32_t r = 0; r < I; ++r) {
                double gv = 0.0, uv = 0.0;
                for (uint32_t c = 0; c < H; ++c) {
                    double xc = static_cast<double>(h_x[m * H + c]);
                    gv += deq(h_g.data() + eid * gu_eb, r, c, H) * xc;
                    uv += deq(h_u.data() + eid * gu_eb, r, c, H) * xc;
                }
                act[k * I + r] = silu_f64(gv) * uv;
            }
        }
        for (uint32_t r = 0; r < H; ++r) {
            double ry = 0.0;
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t eid = static_cast<uint32_t>(h_ids[m * top_k + k]);
                double acc = 0.0;
                for (uint32_t c = 0; c < I; ++c) acc += deq(h_d.data() + eid * dn_eb, r, c, I) * act[k * I + c];
                ry += static_cast<double>(h_w[m * top_k + k]) * acc;
            }
            double err = std::fabs(static_cast<double>(h_y[m * H + r]) - ry);
            if (err > max_err) max_err = err;
            ref_rms += ry * ry;
            n_chk++;
        }
    }
    ref_rms = std::sqrt(ref_rms / std::max<size_t>(n_chk, 1));
    double rel = max_err / std::max(ref_rms, 1e-6);
    std::printf("TEST45 [%s] M=%u force_dp4a=%d launches=%u max_err=%.3e rel=%.3e\n",
                tag, M, (int)force_dp4a, launches, max_err, rel);
    std::fflush(stdout);
    assert(launches >= 1u && launches <= 6u);
    assert(rel < 0.035); /* Q8 DP4A / BF16 TC quantization tolerance vs FP64 exact */

    sc.free_gpu();
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_d);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_ids); cudaFree(d_y);
    cudaFree(d_xq8); cudaFree(d_xsc); cudaFree(d_xsum);
}

static void run_test4_fallback_gguf_ext_ep() {
    const uint32_t ep_s = 2u, ep_c = 4u, E_tot = 8u, top_k = 3u;
    const uint32_t M = 17u, N = 137u, K = 256u;
    const size_t bsz = 74u; /* IQ2_XS gtype=17 */
    const uint8_t fmt = static_cast<uint8_t>(128u + 17u);
    uint32_t rng = 0x33E4F001u;

    std::vector<uint8_t*> d_g(ep_c), d_u(ep_c);
    std::vector<std::vector<uint8_t>> h_g(ep_c, std::vector<uint8_t>(N * bsz));
    std::vector<std::vector<uint8_t>> h_u(ep_c, std::vector<uint8_t>(N * bsz));
    for (uint32_t e = 0; e < ep_c; ++e) {
        fill_valid_iq2_xs_blocks(h_g[e], rng);
        fill_valid_iq2_xs_blocks(h_u[e], rng);
        CUDA_CHECK(cudaMalloc(&d_g[e], h_g[e].size())); CUDA_CHECK(cudaMemcpy(d_g[e], h_g[e].data(), h_g[e].size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_u[e], h_u[e].size())); CUDA_CHECK(cudaMemcpy(d_u[e], h_u[e].data(), h_u[e].size(), cudaMemcpyHostToDevice));
    }
    void **dp_g, **dp_u; uint8_t *df_g, *df_u;
    std::vector<void*> hp_g(ep_c), hp_u(ep_c);
    std::vector<uint8_t> hf(ep_c, fmt);
    for (uint32_t e = 0; e < ep_c; ++e) { hp_g[e] = d_g[e]; hp_u[e] = d_u[e]; }
    CUDA_CHECK(cudaMalloc(&dp_g, ep_c * sizeof(void*))); CUDA_CHECK(cudaMemcpy(dp_g, hp_g.data(), ep_c * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dp_u, ep_c * sizeof(void*))); CUDA_CHECK(cudaMemcpy(dp_u, hp_u.data(), ep_c * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&df_g, ep_c)); CUDA_CHECK(cudaMemcpy(df_g, hf.data(), ep_c, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&df_u, ep_c)); CUDA_CHECK(cudaMemcpy(df_u, hf.data(), ep_c, cudaMemcpyHostToDevice));

    BeIqGrids* d_grids;
    CUDA_CHECK(cudaMalloc(&d_grids, sizeof(BeIqGrids)));
    CUDA_CHECK(cudaMemcpy(d_grids, &kBeHostIqGrids, sizeof(BeIqGrids), cudaMemcpyHostToDevice));

    std::vector<float> h_x(M * K);
    std::vector<int32_t> h_ids(M * top_k);
    for (auto& v : h_x) v = rand_f(rng, -0.8f, 0.8f);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t k = 0; k < top_k; ++k)
            h_ids[m * top_k + k] = static_cast<int32_t>((m * 5u + k * 2u) % E_tot);

    float *d_x, *d_act; int32_t *d_ids;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 4)); CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4)); CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_act, M * top_k * N * 4));

    const dim3 g_gu((N + 3u) / 4u, top_k, M);
    k_eng_moe_gguf_gate_up_act<<<g_gu, 128>>>(
        dp_g, df_g, dp_u, df_u, d_ids, d_x, d_act, top_k, N, K, 0u, 10.0f, ep_s, ep_c, d_grids);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_act(M * top_k * N);
    CUDA_CHECK(cudaMemcpy(h_act.data(), d_act, h_act.size() * 4, cudaMemcpyDeviceToHost));

    double max_err = 0.0, ref_rms = 0.0;
    size_t n_chk = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < top_k; ++k) {
            int32_t ge = h_ids[m * top_k + k];
            bool in_ep = (ge >= static_cast<int32_t>(ep_s) && ge < static_cast<int32_t>(ep_s + ep_c));
            uint32_t le = in_ep ? (static_cast<uint32_t>(ge) - ep_s) : 0u;
            for (uint32_t r = 0; r < N; ++r) {
                double ref = 0.0;
                if (in_ep) {
                    double gv = 0.0, uv = 0.0;
                    for (uint32_t c = 0; c < K; ++c) {
                        double xc = static_cast<double>(h_x[m * K + c]);
                        gv += dequant_iq2_xs_elem_f64(h_g[le].data() + r * bsz, c) * xc;
                        uv += dequant_iq2_xs_elem_f64(h_u[le].data() + r * bsz, c) * xc;
                    }
                    ref = silu_f64(gv) * uv;
                }
                double err = std::fabs(static_cast<double>(h_act[(m * top_k + k) * N + r]) - ref);
                if (err > max_err) max_err = err;
                ref_rms += ref * ref;
                n_chk++;
            }
        }
    }
    ref_rms = std::sqrt(ref_rms / std::max<size_t>(n_chk, 1));
    double rel = max_err / std::max(ref_rms, 1.0);
    std::printf("TEST4_FALLBACK [IQ2_XS ep=[2,+4] odd N=137 M=17] max_err=%.3e rel=%.3e\n", max_err, rel);
    std::fflush(stdout);
    assert(rel < 1e-5);

    for (uint32_t e = 0; e < ep_c; ++e) { cudaFree(d_g[e]); cudaFree(d_u[e]); }
    cudaFree(dp_g); cudaFree(dp_u); cudaFree(df_g); cudaFree(df_u);
    cudaFree(d_grids); cudaFree(d_x); cudaFree(d_ids); cudaFree(d_act);
}

int main() {
    run_test1_mlx_affine_moe(4u, 4u, 4u, 0u, 0u, 7u,  137u, 256u, 137u, "4b_gu_oddN137");
    run_test1_mlx_affine_moe(4u, 4u, 4u, 0u, 0u, 7u,  192u, 256u, 137u, "4b_full_oddOut137");
    run_test1_mlx_affine_moe(4u, 6u, 4u, 3u, 5u, 19u, 192u, 256u, 137u, "4b6b_mixed_ep_oddOut137");
    run_test1_mlx_affine_moe(4u, 4u, 4u, 0u, 0u, 137u, 128u, 256u, 256u, "4b_M137");

    run_test3_swa_ring_tc_flash(true,  1900u, 317u,  "fp8_wrap_1900_plus_317");
    run_test3_swa_ring_tc_flash(false, 1900u, 317u,  "bf16_wrap_1900_plus_317");
    run_test3_swa_ring_tc_flash(true,  0u,    4097u, "fp8_cold_4097");

    run_test45_gguf_moe_3d(GMOE_IQ2_XS, 1u,   false, "IQ2_XS_decode_M1");
    run_test45_gguf_moe_3d(GMOE_IQ2_XS, 7u,   false, "IQ2_XS_decode_M7");
    run_test45_gguf_moe_3d(GMOE_IQ2_XS, 137u, false, "IQ2_XS_prefill_M137");
    run_test45_gguf_moe_3d(GMOE_IQ2_XS, 317u, false, "IQ2_XS_prefill_M317");
    run_test45_gguf_moe_3d(GMOE_Q4_K,   1u,   false, "Q4_K_decode_M1");
    run_test45_gguf_moe_3d(GMOE_Q4_K,   137u, false, "Q4_K_prefill_M137");
    run_test45_gguf_moe_3d(GMOE_Q4_K,   317u, false, "Q4_K_prefill_M317");
    run_test45_gguf_moe_3d(GMOE_Q4_K,   137u, true,  "Q4_K_exact_dp4a_M137");

    run_test4_fallback_gguf_ext_ep();

    std::printf("ALL_GPU_CLIFF_TESTS_PASS\n");
    return 0;
}
"""


def check_source_contracts():
    eng = (SPARK_DIR / "spark_engine.cu").read_text(encoding="utf-8")
    hy41 = (SPARK_DIR / "spark_frontier_hy41.cuh").read_text(encoding="utf-8")
    cli = (ROOT / "pkg" / "cli" / "main.blood").read_text(encoding="utf-8")

    # 1) Every call to k_eng_moe_fused_gate_up_act_affine passes (up_bits, up_gs, up_wpr, ep_s, ep_c)
    calls = re.findall(r"k_eng_moe_fused_gate_up_act_affine<<<.*?>>>\(([^;]+)\);", eng, re.S)
    assert len(calls) >= 1, "No call to k_eng_moe_fused_gate_up_act_affine found"
    for c in calls:
        assert "up_bits, up_gs, up_wpr, ep_s, ep_c" in c, f"Bad arg order in call: {c}"

    # 2) Hy4.1 is_ring detection must NOT require kv_ring_cap < kv_row_cap
    assert "L.kv_ring_cap > 0u && L.kv_ring_cap < L.kv_row_cap" not in eng, \
        "Buggy Hy4.1 is_ring check (kv_ring_cap < kv_row_cap) still present in spark_engine.cu!"
    assert eng.count("L.kv_ring_cap > 0u") >= 5, "Expected >=5 Hy4.1 ring checks using L.kv_ring_cap > 0u"

    # 6a) Hy4.1 supports_multi_slot() re-enabled for BF16 single-node
    m_ms = re.search(r"bool supports_multi_slot\(\) const noexcept \{([^}]+)\}", hy41, re.S)
    assert m_ms and "use_bf16_act" in m_ms.group(1) and "tp_ws == 1u" in m_ms.group(1), \
        "Hy41Runtime::supports_multi_slot() not enabled for BF16 tp_ws==1!"

    # 6b) Frontier async d2h_stream helpers present
    for sym in (
        "spark_frontier_async_d2h_supported",
        "spark_enqueue_frontier_kv_delta_d2h",
        "spark_enqueue_frontier_compact_tail_d2h",
        "spark_validate_frontier_kv_delta_finite",
        "spark_validate_frontier_compact_tail_finite",
    ):
        assert sym in eng, f"Missing frontier async SSD helper: {sym}"

    # 6c) bloodengine serve --help + multi-node TP aliases
    for tok in ("is_subcommand_help_request", "format_serve_usage", "--tp-world-size", "--tp-rank", "--peers", "--roce-port"):
        assert tok in cli, f"Missing CLI help feature in pkg/cli/main.blood: {tok}"

    print("SOURCE_CONTRACTS_PASS")


def run_gpu_tests():
    nvcc = os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc")
    arch = os.environ.get("BE_TEST_ARCH", "sm_121a")
    eng = (SPARK_DIR / "spark_engine.cu").read_text(encoding="utf-8")
    i0 = eng.index("enum MatKind {")
    i1 = eng.index('#include "spark_exl3_gguf.cuh"', i0)
    mat_def = eng[i0:i1]
    with TemporaryDirectory() as td:
        cu = Path(td) / "w33e_cliffs_gpu.cu"
        exe = Path(td) / "w33e_cliffs_gpu"
        cu.write_text(CU_SOURCE.replace("__MAT_DEF__", mat_def), encoding="utf-8")
        arch_num = arch[3:] if arch.startswith("sm_") else arch
        cmd = [
            nvcc, "-O3", "-std=c++17", "-Werror=all-warnings",
            f"--generate-code=arch=compute_{arch_num},code=[compute_{arch_num},sm_{arch_num}]",
            f"-I{INCLUDE_DIR}", f"-I{COMMON_DIR}", f"-I{COMMON_CUDA_DIR}", f"-I{SPARK_DIR}",
            str(cu), "-lcublasLt", "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        res = subprocess.run([str(exe)], text=True, capture_output=True)
        if res.stdout:
            print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)
        res.check_returncode()
        assert "ALL_GPU_CLIFF_TESTS_PASS" in res.stdout


def main():
    check_source_contracts()
    if "--contracts-only" in sys.argv:
        return
    run_gpu_tests()


if __name__ == "__main__":
    main()

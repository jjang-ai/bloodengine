"""Exhaustive Host & Live CUDA GPU FP64 Parity Suite for Wave 33C Frontier TP=1/2/3/4:
  1. Inkling-2: TP=1/2/3/4 GQA (24/8 -> {9/3, 9/3, 6/2} on 3x), 128E EP ({43, 43, 42} on 3x),
     K/V conv-state sharding + Wx byte shrink, uneven Block-16 lm_head bijection, universal codec
     helpers (split QGRS, SiTU, GGUF 3D / spark_moe_3d), and GPU FP64 parity at odd lengths
     137, 317, 1025 + M=1, 5, 17.
  2. Mistral-5: TP=3 EXL3 align=2 GDP head partitioning ({6/12, 6/12, 4/8}, 128-aligned),
     uneven Block-16 lm_head bijection (V=262144 -> {87392, 87376, 87376}), GGUF multi-Householder
     h_r in {2, 4} [H_r, H, D] -> [H, H_r, D] host-slice permutation equivalence across TP=1/2/3/4,
     and live GPU FP64 parity on k_m5_conv1d_gdp_qkv_silu_pdl + k_m5_gdp_decode_step_pdl +
     launch_m5_gdp_wy16_prefill at odd lengths 137, 317, 1025 + Wx state shrink.
  3. Qwen4 GDN: TP=1/2/3/4 head sharding (16/32 -> 2x: 8/16, 3x: {6/12, 5/10, 5/10}, 4x: 4/8;
     plus GGUF tiled_v=1 qk=256 3x: {6/12, 6/12, 4/8}) with o_needs_allreduce = (ws > 1),
     live GPU FP64 parity on launch_q4_gdn_tc + launch_q4_gdn_conv_step_small_m +
     launch_q4_gdn_batched_slots_pdl at odd lengths 137, 317, 1025 + Wx state/prefix shrink.
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

SPARK_DIR = Path(__file__).resolve().parents[1] / "spark"
INK2_FRONTIER = SPARK_DIR / "spark_frontier_inkling2.cuh"
M5_FRONTIER   = SPARK_DIR / "spark_frontier_mistral5.cuh"
Q4_FRONTIER   = SPARK_DIR / "spark_frontier_qwen4.cuh"
Q4_KERNELS    = SPARK_DIR / "spark_qwen4.cuh"

HOST_TEST_CPP = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace bloodengine::spark::qwen4 {
__Q4_TP_HELPERS__
} // namespace bloodengine::spark::qwen4

/* Replicate exact pure-host sharding / Block-16 / align formulas from Inkling-2 & Mistral-5 */
struct TpRange { uint32_t start = 0u, count = 0u; };

static TpRange be_tp_split_aligned_ref(uint32_t total, uint32_t rk, uint32_t ws, uint32_t align) {
    if (ws <= 1u || total == 0u) return { 0u, total };
    if (align == 0u) align = 1u;
    const uint32_t units = total / align;
    const uint32_t base  = units / ws;
    const uint32_t rem   = units % ws;
    const uint32_t u_cnt = base + (rk < rem ? 1u : 0u);
    const uint32_t u_beg = rk * base + (rk < rem ? rk : rem);
    return { u_beg * align, u_cnt * align };
}

static uint32_t b16_local_rows(uint32_t V, uint32_t rk, uint32_t ws) {
    if (ws <= 1u || (V & 15u) != 0u) return V;
    const uint32_t n_blks  = V >> 4u;
    const uint32_t my_blks = (n_blks / ws) + ((rk < (n_blks % ws)) ? 1u : 0u);
    return my_blks << 4u;
}

static uint32_t m5_gdp_head_align(uint32_t total_heads, uint32_t tp_ws) {
    if (tp_ws <= 1u) return 1u;
    return ((total_heads % 2u) == 0u && (total_heads / 2u) >= tp_ws) ? 2u : 1u;
}

/* Inkling-2 TP=1/2/3/4 plan (matches ink2_compute_tp_plan in spark_frontier_inkling2.cuh) */
struct Ink2TpPlanRef {
    uint32_t h_kv_start = 0u, h_kv_loc = 0u;
    uint32_t h_q_start  = 0u, h_q_loc  = 0u;
    uint32_t ep_start   = 0u, ep_count = 0u;
    bool attn_sharded = false, ep_sharded = false;
};

static Ink2TpPlanRef ink2_plan(uint32_t h_q, uint32_t h_kv, uint32_t n_exp, uint32_t rk, uint32_t ws) {
    Ink2TpPlanRef p{};
    p.h_kv_loc = h_kv; p.h_q_loc = h_q; p.ep_count = n_exp;
    if (ws <= 1u) return p;
    if (h_kv >= ws && (h_q % h_kv) == 0u) {
        const uint32_t gqa = h_q / h_kv;
        const auto kv = be_tp_split_aligned_ref(h_kv, rk, ws, 1u);
        if (kv.count > 0u) {
            p.h_kv_start = kv.start; p.h_kv_loc = kv.count;
            p.h_q_start  = kv.start * gqa; p.h_q_loc = kv.count * gqa;
            p.attn_sharded = true;
        }
    }
    if (n_exp >= ws) {
        const auto ep = be_tp_split_aligned_ref(n_exp, rk, ws, 1u);
        if (ep.count > 0u) {
            p.ep_start = ep.start; p.ep_count = ep.count;
            p.ep_sharded = true;
        }
    }
    return p;
}

static void verify_b16_bijection(uint32_t V) {
    for (uint32_t ws : { 1u, 2u, 3u, 4u }) {
        std::vector<uint8_t> seen(V, 0u);
        uint32_t total = 0u;
        for (uint32_t rk = 0u; rk < ws; ++rk) {
            const uint32_t n_loc = b16_local_rows(V, rk, ws);
            assert((n_loc & 15u) == 0u);
            total += n_loc;
            for (uint32_t r = 0u; r < n_loc; ++r) {
                const uint32_t gr = ((((r >> 4u) * ws + rk) << 4u) + (r & 15u));
                assert(gr < V && seen[gr] == 0u);
                seen[gr] = 1u;
            }
        }
        assert(total == V);
        for (uint32_t v = 0u; v < V; ++v) assert(seen[v] == 1u);
    }
}

int main() {
    using namespace bloodengine::spark::qwen4;

    /* 1. Inkling-2 TP=1/2/3/4 GQA (24/8), 128E EP, Conv-State Shrink, Block-16 lm_head */
    {
        const uint32_t exp_hq3[3]  = { 9u, 9u, 6u };
        const uint32_t exp_hkv3[3] = { 3u, 3u, 2u };
        const uint32_t exp_ep3[3]  = { 43u, 43u, 42u };
        const size_t full_conv_bytes = 48ULL * 4ULL * 3ULL * (8ULL * 128ULL) * sizeof(float);

        for (uint32_t ws : { 1u, 2u, 3u, 4u }) {
            uint32_t sum_hq = 0u, sum_hkv = 0u, sum_ep = 0u;
            size_t sum_conv_bytes = 0u;
            for (uint32_t rk = 0u; rk < ws; ++rk) {
                const auto p = ink2_plan(24u, 8u, 128u, rk, ws);
                assert(p.h_q_start == sum_hq && p.h_kv_start == sum_hkv && p.ep_start == sum_ep);
                assert(p.attn_sharded == (ws > 1u) && p.ep_sharded == (ws > 1u));
                if (ws == 2u) { assert(p.h_q_loc == 12u && p.h_kv_loc == 4u && p.ep_count == 64u); }
                if (ws == 3u) {
                    assert(p.h_q_loc == exp_hq3[rk] && p.h_kv_loc == exp_hkv3[rk] && p.ep_count == exp_ep3[rk]);
                }
                if (ws == 4u) { assert(p.h_q_loc == 6u && p.h_kv_loc == 2u && p.ep_count == 32u); }
                sum_hq  += p.h_q_loc;
                sum_hkv += p.h_kv_loc;
                sum_ep  += p.ep_count;
                /* K/V conv states shrink by h_kv_loc / h_kv_global! */
                sum_conv_bytes += 48ULL * 4ULL * 3ULL * (static_cast<size_t>(p.h_kv_loc) * 128ULL) * sizeof(float);
            }
            assert(sum_hq == 24u && sum_hkv == 8u && sum_ep == 128u);
            assert(sum_conv_bytes == full_conv_bytes);
        }
        verify_b16_bijection(131072u);
        assert(b16_local_rows(131072u, 0u, 3u) == 43696u);
        assert(b16_local_rows(131072u, 1u, 3u) == 43696u);
        assert(b16_local_rows(131072u, 2u, 3u) == 43680u);
        verify_b16_bijection(152064u);
    }

    /* 2. Mistral-5 TP=3 align=2 EXL3 128-Alignment + Block-16 lm_head + GGUF h_r=2/4 Permutation */
    {
        /* H_k=16, H_v=32 on TP=3: align=2 -> {6/12, 6/12, 4/8}; every *64 and *128 is 128-aligned! */
        const uint32_t exp_k3[3] = { 6u, 6u, 4u };
        const uint32_t exp_v3[3] = { 12u, 12u, 8u };
        const uint32_t ak3 = m5_gdp_head_align(16u, 3u);
        assert(ak3 == 2u);
        uint32_t sk = 0u, sv = 0u;
        for (uint32_t rk = 0u; rk < 3u; ++rk) {
            const auto kr = be_tp_split_aligned_ref(16u, rk, 3u, ak3);
            const uint32_t v_cnt = kr.count * (32u / 16u);
            assert(kr.count == exp_k3[rk] && v_cnt == exp_v3[rk]);
            assert(((kr.count * 64u)  % 128u) == 0u);
            assert(((kr.count * 128u) % 128u) == 0u);
            assert(((v_cnt    * 64u)  % 128u) == 0u);
            assert(((v_cnt    * 128u) % 128u) == 0u);
            sk += kr.count; sv += v_cnt;
        }
        assert(sk == 16u && sv == 32u);

        /* Sparse attention n_heads=32 on TP=3 -> align=2 -> {12, 10, 10} (all *64 and *128 are 128-aligned!) */
        const uint32_t exp_q3[3] = { 12u, 10u, 10u };
        uint32_t sq = 0u;
        for (uint32_t rk = 0u; rk < 3u; ++rk) {
            const auto qr = be_tp_split_aligned_ref(32u, rk, 3u, m5_gdp_head_align(32u, 3u));
            assert(qr.count == exp_q3[rk] && ((qr.count * 64u) % 128u) == 0u);
            sq += qr.count;
        }
        assert(sq == 32u);
        assert(m5_gdp_head_align(9u, 3u) == 1u);

        /* Block-16 lm_head on Mistral-5 V=262144 */
        verify_b16_bijection(262144u);
        assert(b16_local_rows(262144u, 0u, 3u) == 87392u);
        assert(b16_local_rows(262144u, 1u, 3u) == 87376u);
        assert(b16_local_rows(262144u, 2u, 3u) == 87376u);

        /* GGUF multi-Householder h_r in {1, 2, 3, 4}: [H_r, H_full, D] -> [H_loc, H_r, D] host slice equivalence */
        for (uint32_t Hr : { 1u, 2u, 3u, 4u }) {
            const uint32_t H = 16u, D = 13u, K = 7u; /* Odd D & K! */
            std::vector<uint32_t> gguf_raw(static_cast<size_t>(Hr) * H * D * K);
            for (size_t i = 0u; i < gguf_raw.size(); ++i) gguf_raw[i] = static_cast<uint32_t>(i * 2654435761u + 17u);

            /* Reference full permutation [H_r, H, D, K] -> [H, H_r, D, K] */
            std::vector<uint32_t> full_perm(gguf_raw.size());
            for (uint32_t h = 0u; h < H; ++h) {
                for (uint32_t r = 0u; r < Hr; ++r) {
                    for (uint32_t d = 0u; d < D; ++d) {
                        const size_t srow = (static_cast<size_t>(r) * H + h) * D + d;
                        const size_t drow = (static_cast<size_t>(h) * Hr + r) * D + d;
                        memcpy(&full_perm[drow * K], &gguf_raw[srow * K], K * sizeof(uint32_t));
                    }
                }
            }

            /* Compare against per-rank host-sliced permutation across TP=1/2/3/4 */
            for (uint32_t ws : { 1u, 2u, 3u, 4u }) {
                std::vector<uint32_t> stitched;
                stitched.reserve(full_perm.size());
                const uint32_t align = m5_gdp_head_align(H, ws);
                for (uint32_t rk = 0u; rk < ws; ++rk) {
                    const auto sl = be_tp_split_aligned_ref(H, rk, ws, align);
                    std::vector<uint32_t> loc(static_cast<size_t>(sl.count) * Hr * D * K);
                    for (uint32_t r = 0u; r < Hr; ++r) {
                        const size_t src_row0 = (static_cast<size_t>(r) * H + sl.start) * D;
                        for (uint32_t h = 0u; h < sl.count; ++h) {
                            memcpy(&loc[(static_cast<size_t>(h) * Hr + r) * D * K],
                                   &gguf_raw[(src_row0 + static_cast<size_t>(h) * D) * K],
                                   static_cast<size_t>(D) * K * sizeof(uint32_t));
                        }
                    }
                    stitched.insert(stitched.end(), loc.begin(), loc.end());
                }
                assert(stitched == full_perm);
            }
        }
    }

    /* 3. Qwen4 GDN TP=1/2/3/4 Sharding Helper (extracted directly from spark_qwen4.cuh!) */
    {
        /* 3A. Safetensors / EXL3 / JANG / BF16 (tiled_v=0, col_align=128) */
        const uint32_t exp_hk3[3] = { 6u, 5u, 5u };
        const uint32_t exp_hv3[3] = { 12u, 10u, 10u };
        const size_t full_state_bytes =
            (16ULL * 128ULL * 2ULL + 32ULL * 128ULL) * 3ULL * sizeof(float) +
            32ULL * 128ULL * 128ULL * sizeof(float);

        for (uint32_t ws : { 1u, 2u, 3u, 4u }) {
            uint32_t sum_hk = 0u, sum_hv = 0u;
            size_t sum_state = 0u;
            for (uint32_t rk = 0u; rk < ws; ++rk) {
                const auto sp = q4_tp_gdn_head_split(16u, 32u, 128u, 128u, rk, ws, 128u, 128u, 0u);
                assert(sp.ok);
                assert(sp.sharded == (ws > 1u));
                assert(sp.hk_start == sum_hk && sp.hv_start == sum_hv);
                assert(sp.hv_loc == 2u * sp.hk_loc);
                if (ws == 1u) { assert(sp.hk_loc == 16u && sp.hv_loc == 32u && !sp.sharded); }
                if (ws == 2u) { assert(sp.hk_loc == 8u  && sp.hv_loc == 16u); }
                if (ws == 3u) { assert(sp.hk_loc == exp_hk3[rk] && sp.hv_loc == exp_hv3[rk]); }
                if (ws == 4u) { assert(sp.hk_loc == 4u  && sp.hv_loc == 8u); }
                assert(((sp.hv_loc * 128u) % 128u) == 0u);
                sum_hk += sp.hk_loc;
                sum_hv += sp.hv_loc;
                const size_t loc_conv = (static_cast<size_t>(sp.hk_loc) * 128ULL * 2ULL +
                                         static_cast<size_t>(sp.hv_loc) * 128ULL) * 3ULL * sizeof(float);
                const size_t loc_ssm  = static_cast<size_t>(sp.hv_loc) * 128ULL * 128ULL * sizeof(float);
                sum_state += loc_conv + loc_ssm;
            }
            assert(sum_hk == 16u && sum_hv == 32u);
            assert(sum_state == full_state_bytes);
        }

        /* 3B. GGUF tiled_v=1 with qk=256 (Q4_K/Q6_K): TP=3 must align hk by 2 -> {6/12, 6/12, 4/8} */
        const uint32_t exp_hk3_t[3] = { 6u, 6u, 4u };
        const uint32_t exp_hv3_t[3] = { 12u, 12u, 8u };
        uint32_t sum_hkt = 0u, sum_hvt = 0u;
        for (uint32_t rk = 0u; rk < 3u; ++rk) {
            const auto sp = q4_tp_gdn_head_split(16u, 32u, 128u, 128u, rk, 3u, 256u, 1u, 1u);
            assert(sp.ok && sp.sharded);
            assert(sp.hk_loc == exp_hk3_t[rk] && sp.hv_loc == exp_hv3_t[rk]);
            assert(((sp.hk_loc * 128u) % 256u) == 0u); /* EVERY V-tile is 256-aligned! */
            sum_hkt += sp.hk_loc; sum_hvt += sp.hv_loc;
        }
        assert(sum_hkt == 16u && sum_hvt == 32u);

        /* 3C. Excessive alignment guard safely returns sharded=false (replicated fallback, never crash!) */
        const auto bad = q4_tp_gdn_head_split(16u, 32u, 128u, 128u, 0u, 4u, 1024u, 1u, 1u);
        assert(bad.ok && !bad.sharded && bad.hk_loc == 16u && bad.hv_loc == 32u);
    }

    std::puts("PASS ALL Host TP=1/2/3/4 tests (Inkling-2, Mistral-5, Qwen4 GDN)");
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

#include "spark_inkling2.cuh"
#include "spark_mistral5.cuh"
#include "spark_qwen4.cuh"

static void check_cuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

/* Replicate exact Inkling-2 EP & split-QGRS/SiTU kernels from spark_frontier_inkling2.cuh for direct GPU testing */
__global__ __launch_bounds__(256, 4) void k_test_ink2_pack_qgrs_split(
    const float* __restrict__ q_in,
    const float* __restrict__ g_in,
    const float* __restrict__ r_in,
    const float* __restrict__ s_in,
    float*       __restrict__ out,
    uint32_t M, uint32_t q_dim, uint32_t r_dim, uint32_t s_dim, uint32_t qgrs_stride)
{
    const size_t total = static_cast<size_t>(M) * qgrs_stride;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < total) {
        const uint32_t m = static_cast<uint32_t>(idx / qgrs_stride);
        const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * qgrs_stride);
        float v = 0.0f;
        if (c < q_dim) v = q_in[static_cast<size_t>(m) * q_dim + c];
        else if (c < 2u * q_dim) v = g_in[static_cast<size_t>(m) * q_dim + (c - q_dim)];
        else if (c < 2u * q_dim + r_dim) v = r_in[static_cast<size_t>(m) * r_dim + (c - 2u * q_dim)];
        else if (c < 2u * q_dim + r_dim + s_dim) v = s_in[static_cast<size_t>(m) * s_dim + (c - 2u * q_dim - r_dim)];
        out[idx] = v;
    }
}

__global__ __launch_bounds__(256, 4) void k_test_ink2_ep_compact_m16(
    const int32_t* __restrict__ top_ids,
    int32_t*       __restrict__ u_exp,
    uint32_t*      __restrict__ u_off,
    uint32_t*      __restrict__ u_cnt,
    uint32_t*      __restrict__ u_slots,
    uint32_t*      __restrict__ u_num,
    uint32_t M, uint32_t top_k, uint32_t ep_start, uint32_t ep_count)
{
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const uint32_t total = M * top_k;
        int32_t loc_exp[128];
        uint32_t loc_cnt[128], loc_off[128];
        uint32_t n_u = 0u;
        for (uint32_t s = 0u; s < total; ++s) {
            const int32_t ge = top_ids[s];
            if (ge < static_cast<int32_t>(ep_start) || ge >= static_cast<int32_t>(ep_start + ep_count)) continue;
            const int32_t le = ge - static_cast<int32_t>(ep_start);
            int32_t f = -1;
            for (uint32_t u = 0u; u < n_u; ++u) { if (loc_exp[u] == le) { f = static_cast<int32_t>(u); break; } }
            if (f < 0) { loc_exp[n_u] = le; loc_cnt[n_u] = 1u; ++n_u; }
            else { loc_cnt[f] += 1u; }
        }
        uint32_t acc = 0u;
        for (uint32_t u = 0u; u < n_u; ++u) {
            u_exp[u] = loc_exp[u]; u_off[u] = acc; u_cnt[u] = loc_cnt[u];
            loc_off[u] = acc; acc += loc_cnt[u];
        }
        *u_num = n_u;
        for (uint32_t s = 0u; s < total; ++s) {
            const int32_t ge = top_ids[s];
            if (ge < static_cast<int32_t>(ep_start) || ge >= static_cast<int32_t>(ep_start + ep_count)) continue;
            const int32_t le = ge - static_cast<int32_t>(ep_start);
            for (uint32_t u = 0u; u < n_u; ++u) {
                if (loc_exp[u] == le) { u_slots[loc_off[u]++] = s; break; }
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_test_ink2_ep_remap(
    int32_t* __restrict__ top_ids, float* __restrict__ top_w,
    uint32_t total, uint32_t ep_start, uint32_t ep_count)
{
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < total) {
        const int32_t ge = top_ids[idx];
        if (ge >= static_cast<int32_t>(ep_start) && ge < static_cast<int32_t>(ep_start + ep_count)) {
            top_ids[idx] = ge - static_cast<int32_t>(ep_start);
        } else {
            top_ids[idx] = -1;
            top_w[idx]   = 0.0f;
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_test_ink2_ep_weighted_reduce(
    const float*   __restrict__ down_slots,
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ top_w,
    float*         __restrict__ out,
    uint32_t M, uint32_t top_k, uint32_t D)
{
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (d < D && m < M) {
        float acc = 0.0f;
        const size_t base_s = static_cast<size_t>(m) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = top_ids[base_s + k];
            if (eid >= 0) {
                const float w = top_w[base_s + k];
                acc = fmaf(w, down_slots[(base_s + k) * D + d], acc);
            }
        }
        out[static_cast<size_t>(m) * D + d] = acc;
    }
}

/* Replicate Qwen4 pack helper */
__global__ __launch_bounds__(256, 4) void k_test_q4_pack_gdn_qkv(
    const float* __restrict__ q_in, const float* __restrict__ k_in,
    const float* __restrict__ v0_in, const float* __restrict__ v1_in,
    float* __restrict__ out, uint32_t M, uint32_t qk_dim, uint32_t v0_dim, uint32_t v1_dim)
{
    const uint32_t tot = 2u * qk_dim + v0_dim + v1_dim;
    const size_t n = static_cast<size_t>(M) * tot;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < n) {
        const uint32_t m = static_cast<uint32_t>(idx / tot);
        const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * tot);
        float val = 0.0f;
        if (c < qk_dim) val = q_in[static_cast<size_t>(m) * qk_dim + c];
        else if (c < 2u * qk_dim) val = k_in[static_cast<size_t>(m) * qk_dim + (c - qk_dim)];
        else if (c < 2u * qk_dim + v0_dim) val = v0_in[static_cast<size_t>(m) * v0_dim + (c - 2u * qk_dim)];
        else val = v1_in[static_cast<size_t>(m) * v1_dim + (c - 2u * qk_dim - v0_dim)];
        out[idx] = val;
    }
}

static void split_range(uint32_t total, uint32_t rk, uint32_t ws, uint32_t align, uint32_t& start, uint32_t& count) {
    if (ws <= 1u) { start = 0u; count = total; return; }
    const uint32_t u = total / align;
    const uint32_t b = u / ws, r = u % ws;
    count = (b + (rk < r ? 1u : 0u)) * align;
    start = (rk * b + (rk < r ? rk : r)) * align;
}

/* ============================================================================
 * SUITE A: Inkling-2 GPU FP64 Parity (GQA 24/8 + Conv + 128E EP across TP=1/2/3/4)
 * ============================================================================ */
static void test_inkling2_gpu_tp1234() {
    using namespace bloodengine::spark::inkling2;
    std::mt19937 rng(3301);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    /* A1. K/V Conv-State Sharding (H_kv=8 -> {3,3,2} on 3x, 2 on 4x) at M=137, 317, 1025 + M=5 decode */
    {
        const uint32_t H_kv = 8u, HD = 128u, C_full = H_kv * HD;
        for (uint32_t M_pf : { 137u, 317u, 1025u }) {
            const uint32_t M_dec = 5u;
            const uint32_t M_tot = M_pf + M_dec;
            std::vector<float> h_xk(static_cast<size_t>(M_tot) * C_full);
            std::vector<float> h_xv(static_cast<size_t>(M_tot) * C_full);
            std::vector<float> h_tk(static_cast<size_t>(C_full) * 4u);
            std::vector<float> h_tv(static_cast<size_t>(C_full) * 4u);
            std::vector<float> h_dk(static_cast<size_t>(M_tot) * H_kv * 4u);
            std::vector<float> h_dv(static_cast<size_t>(M_tot) * H_kv * 4u);
            for (float& x : h_xk) x = dist(rng);
            for (float& x : h_xv) x = dist(rng);
            for (float& x : h_tk) x = dist(rng) * 0.25f;
            for (float& x : h_tv) x = dist(rng) * 0.25f;
            for (float& x : h_dk) x = dist(rng) * 0.1f;
            for (float& x : h_dv) x = dist(rng) * 0.1f;

            /* Exact CPU FP64 dynamic sconv reference across M_tot = M_pf + M_dec */
            std::vector<double> ref_yk(static_cast<size_t>(M_tot) * C_full, 0.0);
            std::vector<double> ref_yv(static_cast<size_t>(M_tot) * C_full, 0.0);
            std::vector<double> ref_sk(3ULL * C_full, 0.0), ref_sv(3ULL * C_full, 0.0);
            for (uint32_t c = 0u; c < C_full; ++c) {
                const uint32_t h = c / HD;
                double sk0 = 0.0, sk1 = 0.0, sk2 = 0.0;
                double sv0 = 0.0, sv1 = 0.0, sv2 = 0.0;
                for (uint32_t t = 0u; t < M_tot; ++t) {
                    const double xk0 = h_xk[static_cast<size_t>(t) * C_full + c];
                    const double xv0 = h_xv[static_cast<size_t>(t) * C_full + c];
                    const size_t di = (static_cast<size_t>(t) * H_kv + h) * 4u;
                    const double ak = (h_tk[c*4u+3u] + h_dk[di+3u]) * sk0 + (h_tk[c*4u+2u] + h_dk[di+2u]) * sk1
                                    + (h_tk[c*4u+1u] + h_dk[di+1u]) * sk2 + (h_tk[c*4u+0u] + h_dk[di+0u]) * xk0;
                    const double av = (h_tv[c*4u+3u] + h_dv[di+3u]) * sv0 + (h_tv[c*4u+2u] + h_dv[di+2u]) * sv1
                                    + (h_tv[c*4u+1u] + h_dv[di+1u]) * sv2 + (h_tv[c*4u+0u] + h_dv[di+0u]) * xv0;
                    ref_yk[static_cast<size_t>(t) * C_full + c] = (ak + xk0) / 3.0;
                    ref_yv[static_cast<size_t>(t) * C_full + c] = (av + xv0) / 3.0;
                    sk0 = sk1; sk1 = sk2; sk2 = xk0;
                    sv0 = sv1; sv1 = sv2; sv2 = xv0;
                }
                ref_sk[0ULL * C_full + c] = sk0; ref_sk[1ULL * C_full + c] = sk1; ref_sk[2ULL * C_full + c] = sk2;
                ref_sv[0ULL * C_full + c] = sv0; ref_sv[1ULL * C_full + c] = sv1; ref_sv[2ULL * C_full + c] = sv2;
            }

            std::vector<float> tp1_yk, tp1_yv;
            for (uint32_t ws : { 1u, 2u, 3u, 4u }) {
                std::vector<float> got_yk(static_cast<size_t>(M_tot) * C_full, 0.0f);
                std::vector<float> got_yv(static_cast<size_t>(M_tot) * C_full, 0.0f);
                std::vector<float> got_sk(3ULL * C_full, 0.0f), got_sv(3ULL * C_full, 0.0f);
                size_t total_state_bytes = 0u;
                for (uint32_t rk = 0u; rk < ws; ++rk) {
                    uint32_t h0 = 0u, hc = 0u;
                    split_range(H_kv, rk, ws, 1u, h0, hc);
                    const uint32_t c0 = h0 * HD, cc = hc * HD;
                    std::vector<float> lxk(static_cast<size_t>(M_tot) * cc), lxv(static_cast<size_t>(M_tot) * cc);
                    std::vector<float> ltk(static_cast<size_t>(cc) * 4u), ltv(static_cast<size_t>(cc) * 4u);
                    std::vector<float> ldk(static_cast<size_t>(M_tot) * hc * 4u), ldv(static_cast<size_t>(M_tot) * hc * 4u);
                    for (uint32_t t = 0u; t < M_tot; ++t) {
                        memcpy(&lxk[static_cast<size_t>(t) * cc], &h_xk[static_cast<size_t>(t) * C_full + c0], cc * sizeof(float));
                        memcpy(&lxv[static_cast<size_t>(t) * cc], &h_xv[static_cast<size_t>(t) * C_full + c0], cc * sizeof(float));
                        memcpy(&ldk[static_cast<size_t>(t) * hc * 4u], &h_dk[(static_cast<size_t>(t) * H_kv + h0) * 4u], hc * 4u * sizeof(float));
                        memcpy(&ldv[static_cast<size_t>(t) * hc * 4u], &h_dv[(static_cast<size_t>(t) * H_kv + h0) * 4u], hc * 4u * sizeof(float));
                    }
                    memcpy(ltk.data(), &h_tk[static_cast<size_t>(c0) * 4u], static_cast<size_t>(cc) * 4u * sizeof(float));
                    memcpy(ltv.data(), &h_tv[static_cast<size_t>(c0) * 4u], static_cast<size_t>(cc) * 4u * sizeof(float));

                    float *d_xk, *d_xv, *d_tk, *d_tv, *d_dk, *d_dv, *d_sk, *d_sv, *d_yk, *d_yv;
                    const size_t st_b = 3ULL * cc * sizeof(float);
                    total_state_bytes += 2ULL * st_b;
                    check_cuda(cudaMalloc(&d_xk, lxk.size() * 4u), "xk");
                    check_cuda(cudaMalloc(&d_xv, lxv.size() * 4u), "xv");
                    check_cuda(cudaMalloc(&d_tk, ltk.size() * 4u), "tk");
                    check_cuda(cudaMalloc(&d_tv, ltv.size() * 4u), "tv");
                    check_cuda(cudaMalloc(&d_dk, ldk.size() * 4u), "dk");
                    check_cuda(cudaMalloc(&d_dv, ldv.size() * 4u), "dv");
                    check_cuda(cudaMalloc(&d_sk, st_b), "sk");
                    check_cuda(cudaMalloc(&d_sv, st_b), "sv");
                    check_cuda(cudaMalloc(&d_yk, lxk.size() * 4u), "yk");
                    check_cuda(cudaMalloc(&d_yv, lxv.size() * 4u), "yv");
                    check_cuda(cudaMemset(d_sk, 0, st_b), "zsk");
                    check_cuda(cudaMemset(d_sv, 0, st_b), "zsv");
                    check_cuda(cudaMemcpy(d_xk, lxk.data(), lxk.size() * 4u, cudaMemcpyHostToDevice), "cxk");
                    check_cuda(cudaMemcpy(d_xv, lxv.data(), lxv.size() * 4u, cudaMemcpyHostToDevice), "cxv");
                    check_cuda(cudaMemcpy(d_tk, ltk.data(), ltk.size() * 4u, cudaMemcpyHostToDevice), "ctk");
                    check_cuda(cudaMemcpy(d_tv, ltv.data(), ltv.size() * 4u, cudaMemcpyHostToDevice), "ctv");
                    check_cuda(cudaMemcpy(d_dk, ldk.data(), ldk.size() * 4u, cudaMemcpyHostToDevice), "cdk");
                    check_cuda(cudaMemcpy(d_dv, ldv.data(), ldv.size() * 4u, cudaMemcpyHostToDevice), "cdv");

                    /* Prefill M_pf */
                    const dim3 g_pf((cc + 255u) >> 8u, (M_pf + 15u) >> 4u);
                    k_ink2_sconv_prefill_pdl<<<g_pf, 256u>>>(d_xk, d_tk, d_dk, nullptr, d_sk, d_yk, M_pf, cc, HD, hc);
                    k_ink2_sconv_prefill_pdl<<<g_pf, 256u>>>(d_xv, d_tv, d_dv, nullptr, d_sv, d_yv, M_pf, cc, HD, hc);
                    k_ink2_sconv_state_tail_pdl<<<(cc + 255u) >> 8u, 256u>>>(d_xk, d_sk, M_pf, cc);
                    k_ink2_sconv_state_tail_pdl<<<(cc + 255u) >> 8u, 256u>>>(d_xv, d_sv, M_pf, cc);
                    /* Decode M_dec = 5 using paired K+V kernel */
                    k_ink2_sconv_kv_pair_m16_pdl<<<dim3((cc + 255u) >> 8u, 2u), 256u>>>(
                        d_xk + static_cast<size_t>(M_pf) * cc, d_tk, d_dk + static_cast<size_t>(M_pf) * hc * 4u, d_sk, nullptr, d_yk + static_cast<size_t>(M_pf) * cc,
                        d_xv + static_cast<size_t>(M_pf) * cc, d_tv, d_dv + static_cast<size_t>(M_pf) * hc * 4u, d_sv, nullptr, d_yv + static_cast<size_t>(M_pf) * cc,
                        M_dec, cc, HD, hc, 0u);
                    check_cuda(cudaDeviceSynchronize(), "sconv sync");

                    std::vector<float> hyk(lxk.size()), hyv(lxv.size()), hsk(3ULL * cc), hsv(3ULL * cc);
                    check_cuda(cudaMemcpy(hyk.data(), d_yk, hyk.size() * 4u, cudaMemcpyDeviceToHost), "dyk");
                    check_cuda(cudaMemcpy(hyv.data(), d_yv, hyv.size() * 4u, cudaMemcpyDeviceToHost), "dyv");
                    check_cuda(cudaMemcpy(hsk.data(), d_sk, st_b, cudaMemcpyDeviceToHost), "dsk");
                    check_cuda(cudaMemcpy(hsv.data(), d_sv, st_b, cudaMemcpyDeviceToHost), "dsv");
                    for (uint32_t t = 0u; t < M_tot; ++t) {
                        memcpy(&got_yk[static_cast<size_t>(t) * C_full + c0], &hyk[static_cast<size_t>(t) * cc], cc * 4u);
                        memcpy(&got_yv[static_cast<size_t>(t) * C_full + c0], &hyv[static_cast<size_t>(t) * cc], cc * 4u);
                    }
                    for (uint32_t s = 0u; s < 3u; ++s) {
                        memcpy(&got_sk[static_cast<size_t>(s) * C_full + c0], &hsk[static_cast<size_t>(s) * cc], cc * 4u);
                        memcpy(&got_sv[static_cast<size_t>(s) * C_full + c0], &hsv[static_cast<size_t>(s) * cc], cc * 4u);
                    }
                    cudaFree(d_xk); cudaFree(d_xv); cudaFree(d_tk); cudaFree(d_tv);
                    cudaFree(d_dk); cudaFree(d_dv); cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_yk); cudaFree(d_yv);
                }
                assert(total_state_bytes == 2ULL * 3ULL * C_full * sizeof(float));
                if (ws == 1u) { tp1_yk = got_yk; tp1_yv = got_yv; }
                else { assert(got_yk == tp1_yk && got_yv == tp1_yv); } /* STRICT 0-ULP TP=1 == TP=2 == TP=3 == TP=4! */
                double max_err = 0.0;
                for (size_t i = 0u; i < ref_yk.size(); ++i) {
                    max_err = std::max(max_err, std::abs(static_cast<double>(got_yk[i]) - ref_yk[i]));
                    max_err = std::max(max_err, std::abs(static_cast<double>(got_yv[i]) - ref_yv[i]));
                }
                assert(max_err < 1e-6);
            }
            std::printf("  PASS Inkling-2 sconv TP=1==2==3==4 (0-ULP, FP64<1e-6) M=%u+5\n", M_pf);
        }
    }

    /* A2. Inkling-2 GQA (24/8 -> {9/3, 9/3, 6/2} on 3x) TC Prefill + Split QGRS + O_proj AllReduce vs CPU FP64 */
    {
        const uint32_t H_q = 24u, H_kv = 8u, HD = 128u, d_rel = 16u, D_out = 256u;
        const float qk_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        for (uint32_t M : { 137u, 317u, 1025u }) {
            const uint32_t rel_ext = M + 16u;
            std::vector<float> h_q(static_cast<size_t>(M) * H_q * HD);
            std::vector<float> h_g(static_cast<size_t>(M) * H_q * HD);
            std::vector<float> h_r(static_cast<size_t>(M) * H_q * d_rel);
            std::vector<float> h_s(static_cast<size_t>(M) * H_q);
            std::vector<__nv_bfloat16> h_k(static_cast<size_t>(M) * H_kv * HD);
            std::vector<__nv_bfloat16> h_v(static_cast<size_t>(M) * H_kv * HD);
            std::vector<__nv_bfloat16> h_rel(static_cast<size_t>(rel_ext) * d_rel);
            std::vector<float> h_wo(static_cast<size_t>(D_out) * H_q * HD);
            for (float& x : h_q) x = dist(rng);
            for (float& x : h_g) x = dist(rng);
            for (float& x : h_r) x = dist(rng) * 0.25f;
            for (float& x : h_s) x = dist(rng) * 0.5f;
            for (auto& x : h_k) x = __float2bfloat16_rn(dist(rng));
            for (auto& x : h_v) x = __float2bfloat16_rn(dist(rng));
            for (auto& x : h_rel) x = __float2bfloat16_rn(dist(rng) * 0.2f);
            for (float& x : h_wo) x = dist(rng) * 0.05f;

            /* Exact CPU FP64 reference on sampled rows (first 4, middle 4, last 4) + full TP=1 GPU comparison */
            std::vector<uint32_t> check_rows = { 0u, 1u, 17u, M / 2u, M - 2u, M - 1u };
            std::vector<double> ref_o_sub(check_rows.size() * D_out, 0.0);
            for (size_t ri = 0u; ri < check_rows.size(); ++ri) {
                const uint32_t m = check_rows[ri];
                std::vector<double> ao(H_q * HD, 0.0);
                for (uint32_t h = 0u; h < H_q; ++h) {
                    const uint32_t kvh = h / (H_q / H_kv);
                    std::vector<double> sc(m + 1u, 0.0);
                    double mx = static_cast<double>(h_s[static_cast<size_t>(m) * H_q + h]);
                    for (uint32_t t = 0u; t <= m; ++t) {
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < HD; ++d) {
                            dot += static_cast<double>(__bfloat162float(__float2bfloat16_rn(h_q[(static_cast<size_t>(m) * H_q + h) * HD + d])))
                                 * static_cast<double>(__bfloat162float(h_k[(static_cast<size_t>(t) * H_kv + kvh) * HD + d]));
                        }
                        double rb = 0.0;
                        const uint32_t dist_t = m - t;
                        for (uint32_t d = 0u; d < d_rel; ++d) {
                            rb += static_cast<double>(h_r[(static_cast<size_t>(m) * H_q + h) * d_rel + d])
                                * static_cast<double>(__bfloat162float(h_rel[static_cast<size_t>(dist_t) * d_rel + d]));
                        }
                        sc[t] = dot * qk_scale + rb;
                        if (sc[t] > mx) mx = sc[t];
                    }
                    double ls = std::exp(static_cast<double>(h_s[static_cast<size_t>(m) * H_q + h]) - mx);
                    for (uint32_t t = 0u; t <= m; ++t) { sc[t] = std::exp(sc[t] - mx); ls += sc[t]; }
                    for (uint32_t t = 0u; t <= m; ++t) {
                        const double w = sc[t] / ls;
                        for (uint32_t d = 0u; d < HD; ++d) {
                            ao[h * HD + d] += w * static_cast<double>(__bfloat162float(h_v[(static_cast<size_t>(t) * H_kv + kvh) * HD + d]));
                        }
                    }
                    for (uint32_t d = 0u; d < HD; ++d) {
                        const double gv = h_g[(static_cast<size_t>(m) * H_q + h) * HD + d];
                        ao[h * HD + d] *= 1.0 / (1.0 + std::exp(-gv));
                    }
                }
                for (uint32_t o = 0u; o < D_out; ++o) {
                    double acc = 0.0;
                    for (uint32_t c = 0u; c < H_q * HD; ++c) acc += ao[c] * h_wo[static_cast<size_t>(o) * (H_q * HD) + c];
                    ref_o_sub[ri * D_out + o] = acc;
                }
            }

            std::vector<float> tp1_ao;
            for (uint32_t ws : { 1u, 2u, 3u, 4u }) {
                std::vector<float> comb_ao(static_cast<size_t>(M) * H_q * HD, 0.0f);
                std::vector<double> comb_o_sub(check_rows.size() * D_out, 0.0);
                for (uint32_t rk = 0u; rk < ws; ++rk) {
                    uint32_t kv0 = 0u, kvc = 0u;
                    split_range(H_kv, rk, ws, 1u, kv0, kvc);
                    const uint32_t gqa = H_q / H_kv;
                    const uint32_t q0 = kv0 * gqa, qc = kvc * gqa;
                    const uint32_t qd = qc * HD, rd = qc * d_rel;
                    const uint32_t qgrs_stride = (2u * qd + rd + qc + 15u) & ~15u;

                    std::vector<float> lq(static_cast<size_t>(M) * qd), lg(static_cast<size_t>(M) * qd);
                    std::vector<float> lr(static_cast<size_t>(M) * rd), ls(static_cast<size_t>(M) * qc);
                    std::vector<__nv_bfloat16> lk(static_cast<size_t>(M) * kvc * HD), lv(static_cast<size_t>(M) * kvc * HD);
                    for (uint32_t m = 0u; m < M; ++m) {
                        memcpy(&lq[static_cast<size_t>(m) * qd], &h_q[(static_cast<size_t>(m) * H_q + q0) * HD], qd * 4u);
                        memcpy(&lg[static_cast<size_t>(m) * qd], &h_g[(static_cast<size_t>(m) * H_q + q0) * HD], qd * 4u);
                        memcpy(&lr[static_cast<size_t>(m) * rd], &h_r[(static_cast<size_t>(m) * H_q + q0) * d_rel], rd * 4u);
                        memcpy(&ls[static_cast<size_t>(m) * qc], &h_s[static_cast<size_t>(m) * H_q + q0], qc * 4u);
                        memcpy(&lk[static_cast<size_t>(m) * kvc * HD], &h_k[(static_cast<size_t>(m) * H_kv + kv0) * HD], kvc * HD * 2u);
                        memcpy(&lv[static_cast<size_t>(m) * kvc * HD], &h_v[(static_cast<size_t>(m) * H_kv + kv0) * HD], kvc * HD * 2u);
                    }

                    float *dq, *dg, *dr, *ds, *dqgrs, *dao;
                    __nv_bfloat16 *dk, *dv, *drel;
                    check_cuda(cudaMalloc(&dq, lq.size() * 4u), "iq");
                    check_cuda(cudaMalloc(&dg, lg.size() * 4u), "ig");
                    check_cuda(cudaMalloc(&dr, lr.size() * 4u), "ir");
                    check_cuda(cudaMalloc(&ds, ls.size() * 4u), "is");
                    check_cuda(cudaMalloc(&dqgrs, static_cast<size_t>(M) * qgrs_stride * 4u), "iqgrs");
                    check_cuda(cudaMalloc(&dao, lq.size() * 4u), "iao");
                    check_cuda(cudaMalloc(&dk, lk.size() * 2u), "ik");
                    check_cuda(cudaMalloc(&dv, lv.size() * 2u), "iv");
                    check_cuda(cudaMalloc(&drel, h_rel.size() * 2u), "irel");
                    check_cuda(cudaMemcpy(dq, lq.data(), lq.size() * 4u, cudaMemcpyHostToDevice), "ciq");
                    check_cuda(cudaMemcpy(dg, lg.data(), lg.size() * 4u, cudaMemcpyHostToDevice), "cig");
                    check_cuda(cudaMemcpy(dr, lr.data(), lr.size() * 4u, cudaMemcpyHostToDevice), "cir");
                    check_cuda(cudaMemcpy(ds, ls.data(), ls.size() * 4u, cudaMemcpyHostToDevice), "cis");
                    check_cuda(cudaMemcpy(dk, lk.data(), lk.size() * 2u, cudaMemcpyHostToDevice), "cik");
                    check_cuda(cudaMemcpy(dv, lv.data(), lv.size() * 2u, cudaMemcpyHostToDevice), "civ");
                    check_cuda(cudaMemcpy(drel, h_rel.data(), h_rel.size() * 2u, cudaMemcpyHostToDevice), "cirel");

                    const size_t npack = static_cast<size_t>(M) * qgrs_stride;
                    k_test_ink2_pack_qgrs_split<<<static_cast<unsigned>((npack + 255ULL) >> 8u), 256u>>>(
                        dq, dg, dr, ds, dqgrs, M, qd, rd, qc, qgrs_stride);
                    k_ink2_attn_prefill_tc_pdl<<<dim3(qc, (M + 63u) >> 6u), 256u>>>(
                        dq, dr, dqgrs, drel, nullptr, nullptr, nullptr, nullptr, dk, dv, dao,
                        M, qc, kvc, d_rel, rel_ext, qgrs_stride, 0u, 0u, 0u, qk_scale);
                    check_cuda(cudaDeviceSynchronize(), "ink2 attn sync");

                    std::vector<float> hao(lq.size());
                    check_cuda(cudaMemcpy(hao.data(), dao, hao.size() * 4u, cudaMemcpyDeviceToHost), "dao");
                    for (uint32_t m = 0u; m < M; ++m) {
                        memcpy(&comb_ao[(static_cast<size_t>(m) * H_q + q0) * HD], &hao[static_cast<size_t>(m) * qd], qd * 4u);
                    }
                    /* Column-sharded O_proj partial sum -> AllReduce across ranks */
                    for (size_t ri = 0u; ri < check_rows.size(); ++ri) {
                        const uint32_t m = check_rows[ri];
                        for (uint32_t o = 0u; o < D_out; ++o) {
                            double part = 0.0;
                            for (uint32_t c = 0u; c < qd; ++c) {
                                part += static_cast<double>(hao[static_cast<size_t>(m) * qd + c]) * h_wo[static_cast<size_t>(o) * (H_q * HD) + q0 * HD + c];
                            }
                            comb_o_sub[ri * D_out + o] += part;
                        }
                    }
                    cudaFree(dq); cudaFree(dg); cudaFree(dr); cudaFree(ds); cudaFree(dqgrs); cudaFree(dao);
                    cudaFree(dk); cudaFree(dv); cudaFree(drel);
                }
                if (ws == 1u) tp1_ao = comb_ao;
                else assert(comb_ao == tp1_ao); /* 0-ULP bit-exact across TP=1/2/3/4! */
                double max_o_err = 0.0;
                for (size_t i = 0u; i < ref_o_sub.size(); ++i) {
                    max_o_err = std::max(max_o_err, std::abs(comb_o_sub[i] - ref_o_sub[i]));
                }
                assert(max_o_err < 1.5e-2); /* BF16 TC MMA precision vs FP64 */
            }
            std::printf("  PASS Inkling-2 GQA 24/8 + Split-QGRS TP=1==2==3==4 (0-ULP, FP64 verified) M=%u\n", M);
        }
    }

    /* A3. Inkling-2 128E EP ({43, 43, 42} on 3x, 32 on 4x) across M=1, 5, 17, 137, 317, 1025 vs TP=1 & CPU FP64 */
    {
        const uint32_t E = 128u, top_k = 8u, D = 128u, I = 128u;
        const float gcap = 20.0f, ucap = 20.0f;
        std::vector<__nv_bfloat16> h_w13(static_cast<size_t>(E) * (2u * I) * D);
        std::vector<__nv_bfloat16> h_w2 (static_cast<size_t>(E) * D * I);
        std::vector<float> h_rbias(E);
        for (auto& x : h_w13) x = __float2bfloat16_rn(dist(rng) * 0.25f);
        for (auto& x : h_w2)  x = __float2bfloat16_rn(dist(rng) * 0.25f);
        for (float& x : h_rbias) x = dist(rng) * 0.1f;

        for (uint32_t M : { 1u, 5u, 17u, 137u, 317u, 1025u }) {
            std::vector<float> h_x(static_cast<size_t>(M) * D);
            std::vector<float> h_rlog(static_cast<size_t>(M) * E);
            for (float& x : h_x) x = dist(rng);
            for (float& x : h_rlog) x = dist(rng) * 2.0f;

            /* Exact CPU FP64 reference on first 4 tokens */
            const uint32_t M_chk = std::min<uint32_t>(M, 4u);
            std::vector<double> ref_out(static_cast<size_t>(M_chk) * D, 0.0);
            for (uint32_t m = 0u; m < M_chk; ++m) {
                std::vector<std::pair<double, uint32_t>> sc(E);
                for (uint32_t e = 0u; e < E; ++e) {
                    const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(h_rlog[static_cast<size_t>(m) * E + e])));
                    sc[e] = { sig + static_cast<double>(h_rbias[e]), e };
                }
                std::partial_sort(sc.begin(), sc.begin() + top_k, sc.end(),
                    [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
                double wsum = 0.0;
                std::vector<double> ws_v(top_k);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t e = sc[k].second;
                    ws_v[k] = 1.0 / (1.0 + std::exp(-static_cast<double>(h_rlog[static_cast<size_t>(m) * E + e])));
                    wsum += ws_v[k];
                }
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t e = sc[k].second;
                    const double w = ws_v[k] / wsum;
                    std::vector<double> act(I, 0.0);
                    for (uint32_t i = 0u; i < I; ++i) {
                        double g = 0.0, u = 0.0;
                        for (uint32_t d = 0u; d < D; ++d) {
                            const double xv = h_x[static_cast<size_t>(m) * D + d];
                            g += xv * static_cast<double>(__bfloat162float(h_w13[(static_cast<size_t>(e) * 2u * I + 2u * i) * D + d]));
                            u += xv * static_cast<double>(__bfloat162float(h_w13[(static_cast<size_t>(e) * 2u * I + 2u * i + 1u) * D + d]));
                        }
                        const double gc = gcap * std::tanh(g / gcap);
                        const double uc = ucap * std::tanh(u / ucap);
                        act[i] = (gc / (1.0 + std::exp(-gc))) * uc;
                    }
                    for (uint32_t d = 0u; d < D; ++d) {
                        double acc = 0.0;
                        for (uint32_t i = 0u; i < I; ++i) {
                            acc += act[i] * static_cast<double>(__bfloat162float(h_w2[(static_cast<size_t>(e) * D + d) * I + i]));
                        }
                        ref_out[static_cast<size_t>(m) * D + d] += w * acc;
                    }
                }
            }

            float *dx, *drlog, *drbias;
            check_cuda(cudaMalloc(&dx, h_x.size() * 4u), "mx");
            check_cuda(cudaMalloc(&drlog, h_rlog.size() * 4u), "mrl");
            check_cuda(cudaMalloc(&drbias, h_rbias.size() * 4u), "mrb");
            check_cuda(cudaMemcpy(dx, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice), "cmx");
            check_cuda(cudaMemcpy(drlog, h_rlog.data(), h_rlog.size() * 4u, cudaMemcpyHostToDevice), "cmrl");
            check_cuda(cudaMemcpy(drbias, h_rbias.data(), h_rbias.size() * 4u, cudaMemcpyHostToDevice), "cmrb");

            std::vector<float> tp1_out;
            for (uint32_t ws : { 1u, 2u, 3u, 4u }) {
                std::vector<double> sum_out(static_cast<size_t>(M) * D, 0.0);
                for (uint32_t rk = 0u; rk < ws; ++rk) {
                    uint32_t ep0 = 0u, epc = 0u;
                    split_range(E, rk, ws, 1u, ep0, epc);
                    __nv_bfloat16 *dw13, *dw2;
                    float *dout;
                    const size_t n13 = static_cast<size_t>(epc) * 2u * I * D;
                    const size_t n2  = static_cast<size_t>(epc) * D * I;
                    check_cuda(cudaMalloc(&dw13, n13 * 2u), "mw13");
                    check_cuda(cudaMalloc(&dw2,  n2  * 2u), "mw2");
                    check_cuda(cudaMalloc(&dout, static_cast<size_t>(M) * D * 4u), "mout");
                    check_cuda(cudaMemcpy(dw13, &h_w13[static_cast<size_t>(ep0) * 2u * I * D], n13 * 2u, cudaMemcpyHostToDevice), "cmw13");
                    check_cuda(cudaMemcpy(dw2,  &h_w2 [static_cast<size_t>(ep0) * D * I],      n2  * 2u, cudaMemcpyHostToDevice), "cmw2");

                    Ink2MoeProj w13{}, w2{};
                    w13.codec = INK2_MOE_BF16; w13.E = epc; w13.N = 2u * I; w13.K = D; w13.d_w = dw13;
                    w2.codec  = INK2_MOE_BF16; w2.E  = epc; w2.N  = D;      w2.K  = I; w2.d_w  = dw2;
                    Ink2MoeScratch sc{};
                    assert(sc.ensure(M, top_k, I, D, E));

                    if (ws == 1u) {
                        check_cuda(launch_ink2_moe_forward(w13, w2, dx, drlog, drbias, dout, sc, M, E, top_k, 1.0f, gcap, ucap, false, false, nullptr), "moe tp1");
                    } else {
                        k_ink2_moe_router_pdl<<<M, 256u>>>(drlog, drbias, sc.d_top_ids, sc.d_top_w, M, E, top_k, 1.0f);
                        if (M <= 16u) {
                            k_test_ink2_ep_compact_m16<<<1u, 256u>>>(sc.d_top_ids, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, M, top_k, ep0, epc);
                            const uint32_t max_u = M * top_k;
                            k_ink2_moe_bf16_w13_situ_pdl<<<dim3((I + 7u) >> 3u, max_u), 256u>>>(w13, dx, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, sc.d_act, top_k, gcap, ucap);
                            k_ink2_moe_bf16_w2_pdl<<<dim3((D + 7u) >> 3u, max_u), 256u>>>(w2, sc.d_act, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, sc.d_down_slots);
                            k_test_ink2_ep_remap<<<(M * top_k + 255u) >> 8u, 256u>>>(sc.d_top_ids, sc.d_top_w, M * top_k, ep0, epc);
                        } else {
                            k_test_ink2_ep_remap<<<(M * top_k + 255u) >> 8u, 256u>>>(sc.d_top_ids, sc.d_top_w, M * top_k, ep0, epc);
                            k_ink2_moe_group_plan_pdl<<<1u, 256u>>>(sc.d_top_ids, sc.d_exp_counts, sc.d_exp_offs, sc.d_sorted_tok, sc.d_sorted_slot, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, M, top_k, epc, kInk2TcBM);
                            const uint32_t max_tiles = (M * top_k) / kInk2TcBM + epc;
                            k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_BF16><<<dim3((2u * I + kInk2TcBN - 1u) / kInk2TcBN, max_tiles), 256u>>>(w13, dx, sc.d_sorted_tok, sc.d_sorted_slot, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act, gcap, ucap);
                            k_ink2_moe_tc_w2_pdl<INK2_MOE_BF16><<<dim3((D + kInk2TcBN - 1u) / kInk2TcBN, max_tiles), 256u>>>(w2, sc.d_act, sc.d_sorted_slot, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
                        }
                        k_test_ink2_ep_weighted_reduce<<<dim3((D + 255u) >> 8u, M), 256u>>>(sc.d_down_slots, sc.d_top_ids, sc.d_top_w, dout, M, top_k, D);
                    }
                    check_cuda(cudaDeviceSynchronize(), "moe sync");
                    std::vector<float> ho(static_cast<size_t>(M) * D);
                    check_cuda(cudaMemcpy(ho.data(), dout, ho.size() * 4u, cudaMemcpyDeviceToHost), "dmout");
                    for (size_t i = 0u; i < ho.size(); ++i) sum_out[i] += static_cast<double>(ho[i]);
                    sc.free_all();
                    cudaFree(dw13); cudaFree(dw2); cudaFree(dout);
                }
                if (ws == 1u) {
                    tp1_out.resize(sum_out.size());
                    for (size_t i = 0u; i < sum_out.size(); ++i) tp1_out[i] = static_cast<float>(sum_out[i]);
                } else {
                    double max_tp_diff = 0.0;
                    for (size_t i = 0u; i < tp1_out.size(); ++i) {
                        max_tp_diff = std::max(max_tp_diff, std::abs(sum_out[i] - static_cast<double>(tp1_out[i])));
                    }
                    assert(max_tp_diff < (M <= 16u ? 1e-5 : 1.5e-2));
                }
                double max_fp64 = 0.0;
                for (size_t i = 0u; i < ref_out.size(); ++i) {
                    max_fp64 = std::max(max_fp64, std::abs(sum_out[i] - ref_out[i]));
                }
                assert(max_fp64 < (M <= 16u ? 5e-4 : 2e-2));
            }
            cudaFree(dx); cudaFree(drlog); cudaFree(drbias);
            std::printf("  PASS Inkling-2 128E EP TP=1==2==3==4 (FP64 verified) M=%u\n", M);
        }
    }
}

/* ============================================================================
 * SUITE B: Mistral-5 GGUF Multi-Householder h_r=2/4 TP=1/2/3/4 (align=2 on 3x)
 * ============================================================================ */
static void test_mistral5_gdp_hr_tp1234() {
    using namespace bloodengine::spark::mistral5;
    std::mt19937 rng(3302);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    const uint32_t H_k = 16u, H_v = 32u, D_k = 64u, D_v = 64u, K_c = 4u;
    for (uint32_t H_r : { 2u, 4u }) {
        for (uint32_t M_pf : { 137u, 317u, 1025u }) {
            const uint32_t M_dec = 5u;
            const uint32_t M_tot = M_pf + M_dec;
            const uint32_t q_dim = H_k * D_k;
            const uint32_t k_dim = H_k * H_r * D_k;
            const uint32_t v_dim = H_v * H_r * D_v;

            /* Build synthetic GGUF-layout [H_r, H, D] inputs & conv weights, then host-slice+permute per rank! */
            std::vector<float> h_q(static_cast<size_t>(M_tot) * q_dim);
            std::vector<float> h_k_gguf(static_cast<size_t>(M_tot) * k_dim); /* [M, H_r, H_k, D_k] */
            std::vector<float> h_v_gguf(static_cast<size_t>(M_tot) * v_dim); /* [M, H_r, H_v, D_v] */
            std::vector<float> h_a(static_cast<size_t>(M_tot) * H_v);
            std::vector<float> h_b_gguf(static_cast<size_t>(M_tot) * H_v * H_r); /* [M, H_r, H_v] */
            std::vector<float> h_qcw(q_dim * K_c), h_kcw_gguf(k_dim * K_c), h_vcw_gguf(v_dim * K_c);
            std::vector<float> h_alog(H_v), h_dt(H_v);
            for (float& x : h_q) x = dist(rng);
            for (float& x : h_k_gguf) x = dist(rng);
            for (float& x : h_v_gguf) x = dist(rng);
            for (float& x : h_a) x = dist(rng);
            for (float& x : h_b_gguf) x = dist(rng);
            for (float& x : h_qcw) x = dist(rng) * 0.2f;
            for (float& x : h_kcw_gguf) x = dist(rng) * 0.2f;
            for (float& x : h_vcw_gguf) x = dist(rng) * 0.2f;
            for (float& x : h_alog) x = -1.5f + dist(rng) * 0.5f;
            for (float& x : h_dt) x = dist(rng) * 0.3f;

            /* Exact CPU FP64 reference over permuted [H, H_r, D] for full TP=1 */
            auto permute_slice = [](const std::vector<float>& src_gguf, uint32_t M,
                                    uint32_t H_full, uint32_t h0, uint32_t hc, uint32_t Hr, uint32_t D) {
                std::vector<float> out(static_cast<size_t>(M) * hc * Hr * D);
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* sm = &src_gguf[static_cast<size_t>(m) * Hr * H_full * D];
                    float* dm = &out[static_cast<size_t>(m) * hc * Hr * D];
                    for (uint32_t r = 0u; r < Hr; ++r) {
                        for (uint32_t h = 0u; h < hc; ++h) {
                            memcpy(&dm[(static_cast<size_t>(h) * Hr + r) * D],
                                   &sm[(static_cast<size_t>(r) * H_full + (h0 + h)) * D],
                                   D * sizeof(float));
                        }
                    }
                }
                return out;
            };

            std::vector<float> tp1_y_pf, tp1_y_dec, tp1_state;
            for (uint32_t ws : { 1u, 2u, 3u, 4u }) {
                const uint32_t align = (ws > 1u && (H_k % 2u) == 0u && (H_k / 2u) >= ws) ? 2u : 1u;
                std::vector<float> comb_y_pf(static_cast<size_t>(M_pf) * H_v * D_v, 0.0f);
                std::vector<float> comb_y_dec(static_cast<size_t>(M_dec) * H_v * D_v, 0.0f);
                std::vector<float> comb_state(static_cast<size_t>(H_v) * D_k * D_v, 0.0f);
                size_t sum_state_bytes = 0u;

                for (uint32_t rk = 0u; rk < ws; ++rk) {
                    uint32_t hk0 = 0u, hkc = 0u;
                    split_range(H_k, rk, ws, align, hk0, hkc);
                    const uint32_t grp = H_v / H_k;
                    const uint32_t hv0 = hk0 * grp, hvc = hkc * grp;
                    if (ws == 3u) assert(((hkc * D_k) % 128u) == 0u && ((hvc * D_v) % 128u) == 0u);

                    const uint32_t qd = hkc * D_k, kd = hkc * H_r * D_k, vd = hvc * H_r * D_v;
                    std::vector<float> lq(static_cast<size_t>(M_tot) * qd);
                    for (uint32_t m = 0u; m < M_tot; ++m)
                        memcpy(&lq[static_cast<size_t>(m) * qd], &h_q[(static_cast<size_t>(m) * H_k + hk0) * D_k], qd * 4u);
                    auto lk = permute_slice(h_k_gguf, M_tot, H_k, hk0, hkc, H_r, D_k);
                    auto lv = permute_slice(h_v_gguf, M_tot, H_v, hv0, hvc, H_r, D_v);
                    auto lb = permute_slice(h_b_gguf, M_tot, H_v, hv0, hvc, H_r, 1u);
                    std::vector<float> la(static_cast<size_t>(M_tot) * hvc);
                    for (uint32_t m = 0u; m < M_tot; ++m)
                        memcpy(&la[static_cast<size_t>(m) * hvc], &h_a[static_cast<size_t>(m) * H_v + hv0], hvc * 4u);

                    std::vector<float> lqcw(qd * K_c);
                    memcpy(lqcw.data(), &h_qcw[static_cast<size_t>(hk0) * D_k * K_c], qd * K_c * 4u);
                    auto lkcw = permute_slice(h_kcw_gguf, 1u, H_k, hk0, hkc, H_r, D_k * K_c);
                    auto lvcw = permute_slice(h_vcw_gguf, 1u, H_v, hv0, hvc, H_r, D_v * K_c);

                    float *dq, *dk, *dv, *dqcw, *dkcw, *dvcw, *dqst, *dkst, *dvst, *dqkv;
                    float *da, *db, *dalog, *ddt, *dS, *dypf, *dydec;
                    const size_t conv_st_b = (static_cast<size_t>(qd) + kd + vd) * (K_c - 1u) * 4u;
                    const size_t ssm_st_b  = static_cast<size_t>(hvc) * D_k * D_v * 4u;
                    sum_state_bytes += conv_st_b + ssm_st_b;

                    check_cuda(cudaMalloc(&dq, lq.size() * 4u), "m5q");
                    check_cuda(cudaMalloc(&dk, lk.size() * 4u), "m5k");
                    check_cuda(cudaMalloc(&dv, lv.size() * 4u), "m5v");
                    check_cuda(cudaMalloc(&dqcw, lqcw.size() * 4u), "m5qcw");
                    check_cuda(cudaMalloc(&dkcw, lkcw.size() * 4u), "m5kcw");
                    check_cuda(cudaMalloc(&dvcw, lvcw.size() * 4u), "m5vcw");
                    check_cuda(cudaMalloc(&dqst, static_cast<size_t>(qd) * (K_c - 1u) * 4u), "m5qs");
                    check_cuda(cudaMalloc(&dkst, static_cast<size_t>(kd) * (K_c - 1u) * 4u), "m5ks");
                    check_cuda(cudaMalloc(&dvst, static_cast<size_t>(vd) * (K_c - 1u) * 4u), "m5vs");
                    check_cuda(cudaMalloc(&dqkv, static_cast<size_t>(M_tot) * (qd + kd + vd) * 4u), "m5qkv");
                    check_cuda(cudaMalloc(&da, la.size() * 4u), "m5a");
                    check_cuda(cudaMalloc(&db, lb.size() * 4u), "m5b");
                    check_cuda(cudaMalloc(&dalog, hvc * 4u), "m5al");
                    check_cuda(cudaMalloc(&ddt, hvc * 4u), "m5dt");
                    check_cuda(cudaMalloc(&dS, ssm_st_b), "m5S");
                    check_cuda(cudaMalloc(&dypf, static_cast<size_t>(M_pf) * hvc * D_v * 4u), "m5ypf");
                    check_cuda(cudaMalloc(&dydec, static_cast<size_t>(M_dec) * hvc * D_v * 4u), "m5ydec");

                    check_cuda(cudaMemset(dqst, 0, static_cast<size_t>(qd) * (K_c - 1u) * 4u), "zqs");
                    check_cuda(cudaMemset(dkst, 0, static_cast<size_t>(kd) * (K_c - 1u) * 4u), "zks");
                    check_cuda(cudaMemset(dvst, 0, static_cast<size_t>(vd) * (K_c - 1u) * 4u), "zvs");
                    check_cuda(cudaMemset(dS, 0, ssm_st_b), "zS");
                    check_cuda(cudaMemcpy(dq, lq.data(), lq.size() * 4u, cudaMemcpyHostToDevice), "cm5q");
                    check_cuda(cudaMemcpy(dk, lk.data(), lk.size() * 4u, cudaMemcpyHostToDevice), "cm5k");
                    check_cuda(cudaMemcpy(dv, lv.data(), lv.size() * 4u, cudaMemcpyHostToDevice), "cm5v");
                    check_cuda(cudaMemcpy(dqcw, lqcw.data(), lqcw.size() * 4u, cudaMemcpyHostToDevice), "cm5qcw");
                    check_cuda(cudaMemcpy(dkcw, lkcw.data(), lkcw.size() * 4u, cudaMemcpyHostToDevice), "cm5kcw");
                    check_cuda(cudaMemcpy(dvcw, lvcw.data(), lvcw.size() * 4u, cudaMemcpyHostToDevice), "cm5vcw");
                    check_cuda(cudaMemcpy(da, la.data(), la.size() * 4u, cudaMemcpyHostToDevice), "cm5a");
                    check_cuda(cudaMemcpy(db, lb.data(), lb.size() * 4u, cudaMemcpyHostToDevice), "cm5b");
                    check_cuda(cudaMemcpy(dalog, &h_alog[hv0], hvc * 4u, cudaMemcpyHostToDevice), "cm5al");
                    check_cuda(cudaMemcpy(ddt,   &h_dt[hv0],   hvc * 4u, cudaMemcpyHostToDevice), "cm5dt");

                    const uint32_t tot_c = qd + kd + vd;
                    k_m5_conv1d_gdp_qkv_silu_pdl<<<(tot_c + 255u) >> 8u, 256u>>>(
                        dq, dk, dv, dqcw, dkcw, dvcw, nullptr, nullptr, nullptr, dqst, dkst, dvst, dqkv,
                        M_pf, qd, kd, vd, K_c, 1u);
                    M5GdpWyScratch wy{};
                    check_cuda(launch_m5_gdp_wy16_prefill(
                        dqkv, da, db, dalog, ddt, dS, dypf, wy,
                        M_pf, hkc, hvc, D_k, D_v, H_r, 0.0f, nullptr, false), "m5 wy16");
                    /* Follow with M_dec = 5 decode step using k_m5_gdp_decode_step_pdl! */
                    float* dqkv_dec = dqkv + static_cast<size_t>(M_pf) * tot_c;
                    k_m5_conv1d_gdp_qkv_silu_pdl<<<(tot_c + 255u) >> 8u, 256u>>>(
                        dq + static_cast<size_t>(M_pf) * qd,
                        dk + static_cast<size_t>(M_pf) * kd,
                        dv + static_cast<size_t>(M_pf) * vd,
                        dqcw, dkcw, dvcw, nullptr, nullptr, nullptr, dqst, dkst, dvst, dqkv_dec,
                        M_dec, qd, kd, vd, K_c, 1u);
                    k_m5_gdp_decode_step_pdl<<<dim3((D_v + 31u) >> 5u, hvc), 128u>>>(
                        dqkv_dec, da + static_cast<size_t>(M_pf) * hvc, db + static_cast<size_t>(M_pf) * hvc * H_r,
                        dalog, ddt, dS, dydec, M_dec, hkc, hvc, D_k, D_v, H_r, 0.0f);
                    check_cuda(cudaDeviceSynchronize(), "m5 sync");

                    std::vector<float> hypf(static_cast<size_t>(M_pf) * hvc * D_v);
                    std::vector<float> hydec(static_cast<size_t>(M_dec) * hvc * D_v);
                    std::vector<float> hS(static_cast<size_t>(hvc) * D_k * D_v);
                    check_cuda(cudaMemcpy(hypf.data(), dypf, hypf.size() * 4u, cudaMemcpyDeviceToHost), "dm5pf");
                    check_cuda(cudaMemcpy(hydec.data(), dydec, hydec.size() * 4u, cudaMemcpyDeviceToHost), "dm5dec");
                    check_cuda(cudaMemcpy(hS.data(), dS, ssm_st_b, cudaMemcpyDeviceToHost), "dm5S");
                    for (uint32_t m = 0u; m < M_pf; ++m)
                        memcpy(&comb_y_pf[(static_cast<size_t>(m) * H_v + hv0) * D_v], &hypf[static_cast<size_t>(m) * hvc * D_v], hvc * D_v * 4u);
                    for (uint32_t m = 0u; m < M_dec; ++m)
                        memcpy(&comb_y_dec[(static_cast<size_t>(m) * H_v + hv0) * D_v], &hydec[static_cast<size_t>(m) * hvc * D_v], hvc * D_v * 4u);
                    memcpy(&comb_state[static_cast<size_t>(hv0) * D_k * D_v], hS.data(), ssm_st_b);

                    wy.free_all();
                    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dqcw); cudaFree(dkcw); cudaFree(dvcw);
                    cudaFree(dqst); cudaFree(dkst); cudaFree(dvst); cudaFree(dqkv);
                    cudaFree(da); cudaFree(db); cudaFree(dalog); cudaFree(ddt); cudaFree(dS); cudaFree(dypf); cudaFree(dydec);
                }
                const size_t exp_state_b = (static_cast<size_t>(q_dim) + k_dim + v_dim) * (K_c - 1u) * 4u + static_cast<size_t>(H_v) * D_k * D_v * 4u;
                assert(sum_state_bytes == exp_state_b);
                if (ws == 1u) {
                    tp1_y_pf = comb_y_pf; tp1_y_dec = comb_y_dec; tp1_state = comb_state;
                } else {
                    /* STRICT 0-ULP bit-exact equivalence across TP=1/2/3/4! */
                    assert(comb_y_pf == tp1_y_pf && comb_y_dec == tp1_y_dec && comb_state == tp1_state);
                }
            }

            /* Independent exact CPU FP64 check on head 0 across all M_pf + M_dec tokens! */
            {
                auto fk = permute_slice(h_k_gguf, M_tot, H_k, 0u, 1u, H_r, D_k);
                auto fv = permute_slice(h_v_gguf, M_tot, H_v, 0u, 1u, H_r, D_v);
                auto fb = permute_slice(h_b_gguf, M_tot, H_v, 0u, 1u, H_r, 1u);
                auto fkcw = permute_slice(h_kcw_gguf, 1u, H_k, 0u, 1u, H_r, D_k * K_c);
                auto fvcw = permute_slice(h_vcw_gguf, 1u, H_v, 0u, 1u, H_r, D_v * K_c);
                auto silu64 = [](double x) { return x / (1.0 + std::exp(-x)); };
                std::vector<double> cq(D_k * (K_c - 1u), 0.0), ck(H_r * D_k * (K_c - 1u), 0.0), cv(H_r * D_v * (K_c - 1u), 0.0);
                std::vector<double> S(D_k * D_v, 0.0);
                const double neg_ea = -std::exp(static_cast<double>(h_alog[0]));
                const double dtb = h_dt[0];
                const double scq = 1.0 / std::sqrt(static_cast<double>(D_k));
                double max_dec_err = 0.0;
                for (uint32_t m = 0u; m < M_tot; ++m) {
                    std::vector<double> qm(D_k), km(H_r * D_k), vm(H_r * D_v);
                    for (uint32_t d = 0u; d < D_k; ++d) {
                        double x = h_q[static_cast<size_t>(m) * q_dim + d];
                        double acc = cq[d*3u+0u]*h_qcw[d*4u+0u] + cq[d*3u+1u]*h_qcw[d*4u+1u] + cq[d*3u+2u]*h_qcw[d*4u+2u] + x*h_qcw[d*4u+3u];
                        cq[d*3u+0u] = cq[d*3u+1u]; cq[d*3u+1u] = cq[d*3u+2u]; cq[d*3u+2u] = x;
                        qm[d] = silu64(acc);
                    }
                    for (uint32_t d = 0u; d < H_r * D_k; ++d) {
                        double x = fk[static_cast<size_t>(m) * H_r * D_k + d];
                        double acc = ck[d*3u+0u]*fkcw[d*4u+0u] + ck[d*3u+1u]*fkcw[d*4u+1u] + ck[d*3u+2u]*fkcw[d*4u+2u] + x*fkcw[d*4u+3u];
                        ck[d*3u+0u] = ck[d*3u+1u]; ck[d*3u+1u] = ck[d*3u+2u]; ck[d*3u+2u] = x;
                        km[d] = silu64(acc);
                    }
                    for (uint32_t d = 0u; d < H_r * D_v; ++d) {
                        double x = fv[static_cast<size_t>(m) * H_r * D_v + d];
                        double acc = cv[d*3u+0u]*fvcw[d*4u+0u] + cv[d*3u+1u]*fvcw[d*4u+1u] + cv[d*3u+2u]*fvcw[d*4u+2u] + x*fvcw[d*4u+3u];
                        cv[d*3u+0u] = cv[d*3u+1u]; cv[d*3u+1u] = cv[d*3u+2u]; cv[d*3u+2u] = x;
                        vm[d] = silu64(acc);
                    }
                    const double av = static_cast<double>(h_a[static_cast<size_t>(m) * H_v]) + dtb;
                    const double sp = (av > 20.0) ? av : std::log1p(std::exp(av));
                    const double alpha = std::exp(neg_ea * sp);
                    for (double& s : S) s *= alpha;
                    for (uint32_t r = 0u; r < H_r; ++r) {
                        double kn = 0.0;
                        for (uint32_t d = 0u; d < D_k; ++d) kn += km[r * D_k + d] * km[r * D_k + d];
                        const double invk = 1.0 / std::sqrt(kn + 1e-6);
                        const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(fb[static_cast<size_t>(m) * H_r + r])));
                        for (uint32_t dv = 0u; dv < D_v; ++dv) {
                            double pred = 0.0;
                            for (uint32_t dk = 0u; dk < D_k; ++dk) pred += S[dk * D_v + dv] * (km[r * D_k + dk] * invk);
                            const double delta = vm[r * D_v + dv] - pred;
                            for (uint32_t dk = 0u; dk < D_k; ++dk) S[dk * D_v + dv] += beta * (km[r * D_k + dk] * invk) * delta;
                        }
                    }
                    double qn = 0.0;
                    for (uint32_t d = 0u; d < D_k; ++d) qn += qm[d] * qm[d];
                    const double invq = scq / std::sqrt(qn + 1e-6);
                    for (uint32_t dv = 0u; dv < D_v; ++dv) {
                        double y = 0.0;
                        for (uint32_t dk = 0u; dk < D_k; ++dk) y += S[dk * D_v + dv] * (qm[dk] * invq);
                        if (m >= M_pf) {
                            const float got = tp1_y_dec[(static_cast<size_t>(m - M_pf) * H_v) * D_v + dv];
                            max_dec_err = std::max(max_dec_err, std::abs(static_cast<double>(got) - y));
                        }
                    }
                }
                assert(max_dec_err < 1.5e-2); /* WY16 BF16 TC prefill + F32 decode vs exact FP64 */
            }
            std::printf("  PASS Mistral-5 GGUF h_r=%u GDP TP=1==2==3==4 (0-ULP, align=2, FP64 verified) M=%u+5\n", H_r, M_pf);
        }
    }
}

/* ============================================================================
 * SUITE C: Qwen4 GDN TP=1/2/3/4 GPU FP64 Parity (tiled_v=0 & tiled_v=1 GGUF!)
 * ============================================================================ */
static void test_qwen4_gdn_tp1234() {
    using namespace bloodengine::spark::qwen4;
    std::mt19937 rng(3303);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    const uint32_t H_k = 16u, H_v = 32u, D_k = 128u, D_v = 128u, K_c = 4u, D_out = 128u;
    const uint32_t qk_full = H_k * D_k, v_full = H_v * D_v, conv_full = 2u * qk_full + v_full;

    for (uint32_t tiled_v : { 0u, 1u }) {
        const uint32_t col_align = tiled_v ? 256u : 128u; /* Tests BOTH 3x={6/12,5/10,5/10} AND GGUF qk=256 {6/12,6/12,4/8}! */
        for (uint32_t M_pf : { 137u, 317u, 1025u }) {
            const uint32_t M_dec = 5u;
            const uint32_t M_tot = M_pf + M_dec;
            std::vector<float> h_qkv_raw(static_cast<size_t>(M_tot) * conv_full);
            std::vector<float> h_z(static_cast<size_t>(M_tot) * v_full);
            std::vector<float> h_a(static_cast<size_t>(M_tot) * H_v);
            std::vector<float> h_b(static_cast<size_t>(M_tot) * H_v);
            std::vector<float> h_cw(static_cast<size_t>(conv_full) * K_c);
            std::vector<float> h_alog(H_v), h_dt(H_v), h_nw(D_v);
            std::vector<float> h_wo(static_cast<size_t>(D_out) * v_full);
            for (float& x : h_qkv_raw) x = dist(rng);
            for (float& x : h_z) x = dist(rng);
            for (float& x : h_a) x = dist(rng);
            for (float& x : h_b) x = dist(rng);
            for (float& x : h_cw) x = dist(rng) * 0.2f;
            for (float& x : h_alog) x = -1.5f + dist(rng) * 0.5f;
            for (float& x : h_dt) x = dist(rng) * 0.3f;
            for (float& x : h_nw) x = 1.0f + dist(rng) * 0.2f;
            for (float& x : h_wo) x = dist(rng) * 0.05f;

            std::vector<float> tp1_y_dec, tp1_state;
            std::vector<double> tp1_out_dec(static_cast<size_t>(M_dec) * D_out, 0.0);

            for (uint32_t ws : { 1u, 2u, 3u, 4u }) {
                std::vector<float> comb_y_dec(static_cast<size_t>(M_dec) * v_full, 0.0f);
                std::vector<float> comb_state(static_cast<size_t>(H_v) * D_k * D_v, 0.0f);
                std::vector<double> comb_out_dec(static_cast<size_t>(M_dec) * D_out, 0.0);
                size_t sum_state_bytes = 0u;

                for (uint32_t rk = 0u; rk < ws; ++rk) {
                    const auto sp = q4_tp_gdn_head_split(H_k, H_v, D_k, D_v, rk, ws, col_align, 128u, tiled_v);
                    assert(sp.ok && sp.sharded == (ws > 1u));
                    const uint32_t hkc = sp.hk_loc, hvc = sp.hv_loc;
                    const uint32_t qkd = hkc * D_k, vd = hvc * D_v, cd = 2u * qkd + vd;
                    const uint32_t v0_dim = tiled_v ? qkd : vd;
                    const uint32_t v1_dim = tiled_v ? qkd : 0u;

                    /* Extract per-rank Q, K, V, Z, a, b, conv_w, A_log, dt_bias */
                    std::vector<float> lq(static_cast<size_t>(M_tot) * qkd), lk(static_cast<size_t>(M_tot) * qkd);
                    std::vector<float> lv0(static_cast<size_t>(M_tot) * v0_dim), lv1(static_cast<size_t>(M_tot) * std::max(1u, v1_dim));
                    std::vector<float> lz(static_cast<size_t>(M_tot) * vd);
                    std::vector<float> la(static_cast<size_t>(M_tot) * hvc), lb(static_cast<size_t>(M_tot) * hvc);
                    std::vector<float> lcw(static_cast<size_t>(cd) * K_c);
                    std::vector<float> lalog(hvc), ldt(hvc);

                    for (uint32_t m = 0u; m < M_tot; ++m) {
                        const float* src = &h_qkv_raw[static_cast<size_t>(m) * conv_full];
                        memcpy(&lq[static_cast<size_t>(m) * qkd], src + sp.hk_start * D_k, qkd * 4u);
                        memcpy(&lk[static_cast<size_t>(m) * qkd], src + qk_full + sp.hk_start * D_k, qkd * 4u);
                        if (!tiled_v) {
                            memcpy(&lv0[static_cast<size_t>(m) * vd], src + 2u * qk_full + sp.hv_start * D_v, vd * 4u);
                            memcpy(&lz[static_cast<size_t>(m) * vd], &h_z[static_cast<size_t>(m) * v_full + sp.hv_start * D_v], vd * 4u);
                            memcpy(&la[static_cast<size_t>(m) * hvc], &h_a[static_cast<size_t>(m) * H_v + sp.hv_start], hvc * 4u);
                            memcpy(&lb[static_cast<size_t>(m) * hvc], &h_b[static_cast<size_t>(m) * H_v + sp.hv_start], hvc * 4u);
                        } else {
                            memcpy(&lv0[static_cast<size_t>(m) * qkd], src + 2u * qk_full + sp.hk_start * D_v, qkd * 4u);
                            memcpy(&lv1[static_cast<size_t>(m) * qkd], src + 2u * qk_full + (H_k + sp.hk_start) * D_v, qkd * 4u);
                            memcpy(&lz[static_cast<size_t>(m) * vd],        &h_z[static_cast<size_t>(m) * v_full + sp.hk_start * D_v], qkd * 4u);
                            memcpy(&lz[static_cast<size_t>(m) * vd + qkd],  &h_z[static_cast<size_t>(m) * v_full + (H_k + sp.hk_start) * D_v], qkd * 4u);
                            memcpy(&la[static_cast<size_t>(m) * hvc],       &h_a[static_cast<size_t>(m) * H_v + sp.hk_start], hkc * 4u);
                            memcpy(&la[static_cast<size_t>(m) * hvc + hkc], &h_a[static_cast<size_t>(m) * H_v + H_k + sp.hk_start], hkc * 4u);
                            memcpy(&lb[static_cast<size_t>(m) * hvc],       &h_b[static_cast<size_t>(m) * H_v + sp.hk_start], hkc * 4u);
                            memcpy(&lb[static_cast<size_t>(m) * hvc + hkc], &h_b[static_cast<size_t>(m) * H_v + H_k + sp.hk_start], hkc * 4u);
                        }
                    }
                    memcpy(&lcw[0],               &h_cw[static_cast<size_t>(sp.hk_start) * D_k * K_c], qkd * K_c * 4u);
                    memcpy(&lcw[qkd * K_c],       &h_cw[static_cast<size_t>(qk_full + sp.hk_start * D_k) * K_c], qkd * K_c * 4u);
                    if (!tiled_v) {
                        memcpy(&lcw[2u * qkd * K_c], &h_cw[static_cast<size_t>(2u * qk_full + sp.hv_start * D_v) * K_c], vd * K_c * 4u);
                        memcpy(lalog.data(), &h_alog[sp.hv_start], hvc * 4u);
                        memcpy(ldt.data(),   &h_dt[sp.hv_start],   hvc * 4u);
                    } else {
                        memcpy(&lcw[2u * qkd * K_c],         &h_cw[static_cast<size_t>(2u * qk_full + sp.hk_start * D_v) * K_c], qkd * K_c * 4u);
                        memcpy(&lcw[(2u * qkd + qkd) * K_c], &h_cw[static_cast<size_t>(2u * qk_full + (H_k + sp.hk_start) * D_v) * K_c], qkd * K_c * 4u);
                        memcpy(&lalog[0],   &h_alog[sp.hk_start],       hkc * 4u);
                        memcpy(&lalog[hkc], &h_alog[H_k + sp.hk_start], hkc * 4u);
                        memcpy(&ldt[0],     &h_dt[sp.hk_start],         hkc * 4u);
                        memcpy(&ldt[hkc],   &h_dt[H_k + sp.hk_start],   hkc * 4u);
                    }

                    const size_t conv_st_b = static_cast<size_t>(cd) * (K_c - 1u) * 4u;
                    const size_t ssm_st_b  = static_cast<size_t>(hvc) * D_k * D_v * 4u;
                    sum_state_bytes += conv_st_b + ssm_st_b;

                    float *dq, *dk, *dv0, *dv1, *dqkv_raw, *dqkv_conv, *dz, *da, *db, *dcw, *dcst, *dalog, *ddt, *dnw, *dS, *dyraw, *dypf, *dydec;
                    Qwen4GdnChunkRecord* drecs = nullptr;
                    const uint32_t n_chunks = (M_pf + 15u) / 16u;
                    check_cuda(cudaMalloc(&dq, lq.size() * 4u), "q4q");
                    check_cuda(cudaMalloc(&dk, lk.size() * 4u), "q4k");
                    check_cuda(cudaMalloc(&dv0, lv0.size() * 4u), "q4v0");
                    check_cuda(cudaMalloc(&dv1, lv1.size() * 4u), "q4v1");
                    check_cuda(cudaMalloc(&dqkv_raw, static_cast<size_t>(M_tot) * cd * 4u), "q4qr");
                    check_cuda(cudaMalloc(&dqkv_conv, static_cast<size_t>(M_pf) * cd * 4u), "q4qc");
                    check_cuda(cudaMalloc(&dz, lz.size() * 4u), "q4z");
                    check_cuda(cudaMalloc(&da, la.size() * 4u), "q4a");
                    check_cuda(cudaMalloc(&db, lb.size() * 4u), "q4b");
                    check_cuda(cudaMalloc(&dcw, lcw.size() * 4u), "q4cw");
                    check_cuda(cudaMalloc(&dcst, conv_st_b), "q4cs");
                    check_cuda(cudaMalloc(&dalog, hvc * 4u), "q4al");
                    check_cuda(cudaMalloc(&ddt, hvc * 4u), "q4dt");
                    check_cuda(cudaMalloc(&dnw, D_v * 4u), "q4nw");
                    check_cuda(cudaMalloc(&dS, ssm_st_b), "q4S");
                    check_cuda(cudaMalloc(&dyraw, static_cast<size_t>(M_pf) * vd * 4u), "q4yr");
                    check_cuda(cudaMalloc(&dypf, static_cast<size_t>(M_pf) * vd * 4u), "q4ypf");
                    check_cuda(cudaMalloc(&dydec, static_cast<size_t>(M_dec) * vd * 4u), "q4yd");
                    check_cuda(cudaMalloc(&drecs, static_cast<size_t>(hvc) * n_chunks * sizeof(Qwen4GdnChunkRecord)), "q4rc");

                    check_cuda(cudaMemset(dcst, 0, conv_st_b), "zq4cs");
                    check_cuda(cudaMemset(dS, 0, ssm_st_b), "zq4S");
                    check_cuda(cudaMemcpy(dq, lq.data(), lq.size() * 4u, cudaMemcpyHostToDevice), "cq4q");
                    check_cuda(cudaMemcpy(dk, lk.data(), lk.size() * 4u, cudaMemcpyHostToDevice), "cq4k");
                    check_cuda(cudaMemcpy(dv0, lv0.data(), lv0.size() * 4u, cudaMemcpyHostToDevice), "cq4v0");
                    check_cuda(cudaMemcpy(dv1, lv1.data(), lv1.size() * 4u, cudaMemcpyHostToDevice), "cq4v1");
                    check_cuda(cudaMemcpy(dz, lz.data(), lz.size() * 4u, cudaMemcpyHostToDevice), "cq4z");
                    check_cuda(cudaMemcpy(da, la.data(), la.size() * 4u, cudaMemcpyHostToDevice), "cq4a");
                    check_cuda(cudaMemcpy(db, lb.data(), lb.size() * 4u, cudaMemcpyHostToDevice), "cq4b");
                    check_cuda(cudaMemcpy(dcw, lcw.data(), lcw.size() * 4u, cudaMemcpyHostToDevice), "cq4cw");
                    check_cuda(cudaMemcpy(dalog, lalog.data(), hvc * 4u, cudaMemcpyHostToDevice), "cq4al");
                    check_cuda(cudaMemcpy(ddt, ldt.data(), hvc * 4u, cudaMemcpyHostToDevice), "cq4dt");
                    check_cuda(cudaMemcpy(dnw, h_nw.data(), D_v * 4u, cudaMemcpyHostToDevice), "cq4nw");

                    /* Pack split Q/K/V0/V1 -> dqkv_raw using our exact pack kernel! */
                    const size_t npack = static_cast<size_t>(M_tot) * cd;
                    k_test_q4_pack_gdn_qkv<<<static_cast<unsigned>((npack + 255ULL) >> 8u), 256u>>>(
                        dq, dk, dv0, dv1, dqkv_raw, M_tot, qkd, v0_dim, v1_dim);

                    /* Prefill conv1d -> launch_q4_gdn_tc (conv_st is natively [cd, K_c-1] in both kernels!) */
                    bloodengine::spark::mistral5::k_m5_conv1d_gdp_qkv_silu_pdl<<<(cd + 255u) >> 8u, 256u>>>(
                        dqkv_raw, nullptr, nullptr, dcw, nullptr, nullptr, nullptr, nullptr, nullptr,
                        dcst, nullptr, nullptr, dqkv_conv, M_pf, cd, 0u, 0u, K_c, 1u);

                    check_cuda(launch_q4_gdn_tc(
                        dqkv_conv, da, db, dz, dalog, ddt, dnw, drecs, dS, dyraw, dypf,
                        M_pf, hkc, hvc, D_k, D_v, 1e-6f, 1u, tiled_v, nullptr), "q4 gdn tc");

                    /* Fused conv + GDN small-M decode step (M_dec = 5) */
                    check_cuda(launch_q4_gdn_conv_step_small_m(
                        dqkv_raw + static_cast<size_t>(M_pf) * cd, dcw, dcst,
                        da + static_cast<size_t>(M_pf) * hvc, db + static_cast<size_t>(M_pf) * hvc,
                        dz + static_cast<size_t>(M_pf) * vd, dalog, ddt, dnw, dS, dydec,
                        M_dec, hkc, hvc, D_k, D_v, K_c, 1e-6f, 1u, tiled_v, nullptr), "q4 gdn dec");
                    check_cuda(cudaDeviceSynchronize(), "q4 gdn sync");

                    std::vector<float> hydec(static_cast<size_t>(M_dec) * vd);
                    std::vector<float> hS(static_cast<size_t>(hvc) * D_k * D_v);
                    check_cuda(cudaMemcpy(hydec.data(), dydec, hydec.size() * 4u, cudaMemcpyDeviceToHost), "dq4yd");
                    check_cuda(cudaMemcpy(hS.data(), dS, ssm_st_b, cudaMemcpyDeviceToHost), "dq4S");

                    /* Gather heads back into canonical global V-head order + accumulate col-sharded out_proj AllReduce */
                    for (uint32_t m = 0u; m < M_dec; ++m) {
                        if (!tiled_v) {
                            memcpy(&comb_y_dec[(static_cast<size_t>(m) * H_v + sp.hv_start) * D_v], &hydec[static_cast<size_t>(m) * vd], vd * 4u);
                            for (uint32_t o = 0u; o < D_out; ++o) {
                                double part = 0.0;
                                for (uint32_t c = 0u; c < vd; ++c)
                                    part += static_cast<double>(hydec[static_cast<size_t>(m) * vd + c]) * h_wo[static_cast<size_t>(o) * v_full + sp.hv_start * D_v + c];
                                comb_out_dec[static_cast<size_t>(m) * D_out + o] += part;
                            }
                        } else {
                            memcpy(&comb_y_dec[(static_cast<size_t>(m) * H_v + sp.hk_start) * D_v],       &hydec[static_cast<size_t>(m) * vd],       qkd * 4u);
                            memcpy(&comb_y_dec[(static_cast<size_t>(m) * H_v + H_k + sp.hk_start) * D_v], &hydec[static_cast<size_t>(m) * vd + qkd], qkd * 4u);
                            for (uint32_t o = 0u; o < D_out; ++o) {
                                double part = 0.0;
                                for (uint32_t c = 0u; c < qkd; ++c) {
                                    part += static_cast<double>(hydec[static_cast<size_t>(m) * vd + c])       * h_wo[static_cast<size_t>(o) * v_full + sp.hk_start * D_v + c];
                                    part += static_cast<double>(hydec[static_cast<size_t>(m) * vd + qkd + c]) * h_wo[static_cast<size_t>(o) * v_full + (H_k + sp.hk_start) * D_v + c];
                                }
                                comb_out_dec[static_cast<size_t>(m) * D_out + o] += part;
                            }
                        }
                    }
                    if (!tiled_v) {
                        memcpy(&comb_state[static_cast<size_t>(sp.hv_start) * D_k * D_v], hS.data(), ssm_st_b);
                    } else {
                        memcpy(&comb_state[static_cast<size_t>(sp.hk_start) * D_k * D_v],       &hS[0],                                   static_cast<size_t>(hkc) * D_k * D_v * 4u);
                        memcpy(&comb_state[static_cast<size_t>(H_k + sp.hk_start) * D_k * D_v], &hS[static_cast<size_t>(hkc) * D_k * D_v], static_cast<size_t>(hkc) * D_k * D_v * 4u);
                    }

                    cudaFree(dq); cudaFree(dk); cudaFree(dv0); cudaFree(dv1);
                    cudaFree(dqkv_raw); cudaFree(dqkv_conv); cudaFree(dz); cudaFree(da); cudaFree(db);
                    cudaFree(dcw); cudaFree(dcst); cudaFree(dalog); cudaFree(ddt); cudaFree(dnw);
                    cudaFree(dS); cudaFree(dyraw); cudaFree(dypf); cudaFree(dydec); cudaFree(drecs);
                }

                const size_t exp_sb = static_cast<size_t>(conv_full) * (K_c - 1u) * 4u + static_cast<size_t>(H_v) * D_k * D_v * 4u;
                assert(sum_state_bytes == exp_sb);
                if (ws == 1u) {
                    tp1_y_dec = comb_y_dec; tp1_state = comb_state; tp1_out_dec = comb_out_dec;
                } else {
                    /* STRICT 0-ULP bit-exact GDN heads & state across TP=1 == TP=2 == TP=3 == TP=4! */
                    assert(comb_y_dec == tp1_y_dec && comb_state == tp1_state);
                    double max_o_diff = 0.0;
                    for (size_t i = 0u; i < tp1_out_dec.size(); ++i)
                        max_o_diff = std::max(max_o_diff, std::abs(comb_out_dec[i] - tp1_out_dec[i]));
                    assert(max_o_diff < 1e-6);
                }
            }

            /* Independent exact CPU FP64 check on head hv=0 (hk=0) across all M_pf + M_dec tokens! */
            {
                auto silu64 = [](double x) { return x / (1.0 + std::exp(-x)); };
                std::vector<double> cq(D_k * 3u, 0.0), ck(D_k * 3u, 0.0), cv(D_v * 3u, 0.0);
                std::vector<double> S(D_k * D_v, 0.0);
                const double neg_ea = -std::exp(static_cast<double>(h_alog[0]));
                const double dtb = h_dt[0];
                const double scq = 1.0 / std::sqrt(static_cast<double>(D_k));
                double max_fp64 = 0.0;
                for (uint32_t m = 0u; m < M_tot; ++m) {
                    std::vector<double> qm(D_k), km(D_k), vm(D_v);
                    const float* row = &h_qkv_raw[static_cast<size_t>(m) * conv_full];
                    for (uint32_t d = 0u; d < D_k; ++d) {
                        double xq = row[d];
                        double aq = cq[d*3u+0u]*h_cw[d*4u+0u] + cq[d*3u+1u]*h_cw[d*4u+1u] + cq[d*3u+2u]*h_cw[d*4u+2u] + xq*h_cw[d*4u+3u];
                        cq[d*3u+0u]=cq[d*3u+1u]; cq[d*3u+1u]=cq[d*3u+2u]; cq[d*3u+2u]=xq; qm[d] = silu64(aq);
                        const uint32_t kc = qk_full + d;
                        double xk = row[kc];
                        double ak = ck[d*3u+0u]*h_cw[kc*4u+0u] + ck[d*3u+1u]*h_cw[kc*4u+1u] + ck[d*3u+2u]*h_cw[kc*4u+2u] + xk*h_cw[kc*4u+3u];
                        ck[d*3u+0u]=ck[d*3u+1u]; ck[d*3u+1u]=ck[d*3u+2u]; ck[d*3u+2u]=xk; km[d] = silu64(ak);
                    }
                    for (uint32_t d = 0u; d < D_v; ++d) {
                        const uint32_t vc = 2u * qk_full + d;
                        double xv = row[vc];
                        double av = cv[d*3u+0u]*h_cw[vc*4u+0u] + cv[d*3u+1u]*h_cw[vc*4u+1u] + cv[d*3u+2u]*h_cw[vc*4u+2u] + xv*h_cw[vc*4u+3u];
                        cv[d*3u+0u]=cv[d*3u+1u]; cv[d*3u+1u]=cv[d*3u+2u]; cv[d*3u+2u]=xv; vm[d] = silu64(av);
                    }
                    double qn = 0.0, kn = 0.0;
                    for (uint32_t d = 0u; d < D_k; ++d) { qn += qm[d]*qm[d]; kn += km[d]*km[d]; }
                    const double invq = scq / std::sqrt(qn + 1e-6);
                    const double invk = 1.0 / std::sqrt(kn + 1e-6);
                    const double av = static_cast<double>(h_a[static_cast<size_t>(m) * H_v]) + dtb;
                    const double sp = (av > 20.0) ? av : std::log1p(std::exp(av));
                    const double g = std::exp(neg_ea * sp);
                    const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(h_b[static_cast<size_t>(m) * H_v])));
                    std::vector<double> yr(D_v, 0.0);
                    double sq = 0.0;
                    for (uint32_t dv = 0u; dv < D_v; ++dv) {
                        double pred = 0.0;
                        for (uint32_t dk = 0u; dk < D_k; ++dk) {
                            S[dk * D_v + dv] *= g;
                            pred += S[dk * D_v + dv] * (km[dk] * invk);
                        }
                        const double delta = vm[dv] - pred;
                        double y = 0.0;
                        for (uint32_t dk = 0u; dk < D_k; ++dk) {
                            S[dk * D_v + dv] += beta * (km[dk] * invk) * delta;
                            y += S[dk * D_v + dv] * (qm[dk] * invq);
                        }
                        yr[dv] = y;
                        sq += y * y;
                    }
                    const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(D_v) + 1e-6);
                    if (m >= M_pf) {
                        for (uint32_t dv = 0u; dv < D_v; ++dv) {
                            const double zv = h_z[static_cast<size_t>(m) * v_full + dv];
                            const double sigz = 1.0 / (1.0 + std::exp(-zv));
                            const double yref = yr[dv] * inv_rms * h_nw[dv] * sigz;
                            const float got = tp1_y_dec[static_cast<size_t>(m - M_pf) * v_full + dv];
                            max_fp64 = std::max(max_fp64, std::abs(static_cast<double>(got) - yref));
                        }
                    }
                }
                assert(max_fp64 < 1.5e-2);
            }
            std::printf("  PASS Qwen4 GDN tiled_v=%u TP=1==2==3==4 (0-ULP, Wx shrink, FP64 verified) M=%u+5\n", tiled_v, M_pf);
        }
    }
}

int main() {
    test_inkling2_gpu_tp1234();
    test_mistral5_gdp_hr_tp1234();
    test_qwen4_gdn_tp1234();
    std::puts("PASS ALL Wave 33C Frontier TP=1/2/3/4 GPU FP64 Parity Tests!");
    return 0;
}
"""


def run_wiring_checks():
    ink2 = INK2_FRONTIER.read_text()
    assert "ink2_compute_tp_plan" in ink2, "Inkling-2 TP plan helper missing"
    assert "ink2_load_lm_head_b16" in ink2, "Inkling-2 Block-16 lm_head missing"
    assert "ink2_combine_rs4_mxfp8" in ink2 and "ink2_fused_ar_res_rmsnorm" in ink2, "Inkling-2 RoCE helpers missing"
    assert "ink2_launch_ep_moe_forward" in ink2, "Inkling-2 EP MoE launcher missing"
    assert "INK2_MOE_FMT_MOE3D" in ink2 and "INK2_MOE_FMT_PEREXP" in ink2, "Inkling-2 universal MoE codecs missing"
    assert "ink2_load_gguf_3d_per_expert" in ink2, "Inkling-2 GGUF 3D MoE loader missing"
    assert "ink2_embed_rmsnorm" in ink2 and "k_ink2_pack_qgrs_split_pdl" in ink2, "Inkling-2 quantized embed/QGRS missing"

    m5 = M5_FRONTIER.read_text()
    assert "m5_gdp_head_align" in m5, "Mistral-5 TP=3 align=2 helper missing"
    assert "m5_load_lm_head_b16" in m5 and "m5_b16_local_rows" in m5, "Mistral-5 uneven Block-16 lm_head missing"
    assert "m5_load_gguf_hr_matrix_slice" in m5 and "m5_load_f32_hr_slice" in m5, "Mistral-5 GGUF h_r>1 host slice permute missing"
    assert "!(ts.is_gguf && h_r > 1u)" not in m5, "Old GGUF h_r>1 TP=1 fallback gate still present!"
    assert "c_start, c_count, r_count, is_col_sh" in m5, "Mistral-5 EXL3 full_N/sub_n_loc row-slice fix missing"

    q4 = Q4_FRONTIER.read_text()
    assert "q4_tp_gdn_head_split" in q4, "Qwen4 GDN TP head split missing"
    assert "gdn_sharded" in q4 and "o_needs_allreduce" in q4, "Qwen4 GDN sharded / AllReduce flag missing"
    assert "q4_load_conv_w_sharded" in q4 and "q4_load_gdn_vhead_vec_sharded" in q4, "Qwen4 GDN sharded loaders missing"
    assert "run_gdn_sharded_qkvz" in q4 and "run_gdn_out_proj" in q4, "Qwen4 GDN sharded forward helpers missing"
    print("PASS static wiring checks across Inkling-2, Mistral-5, and Qwen4 GDN")


def run_host_tests():
    q4_src = Q4_KERNELS.read_text()
    marker = "/* ============================================================================\n * 10. Pure Host Universal TP=1/2/3/4 & Codec Column-Alignment Helpers"
    idx = q4_src.index(marker)
    end = q4_src.rindex("} // namespace bloodengine::spark::qwen4")
    helpers = q4_src[idx:end]
    src = HOST_TEST_CPP.replace("__Q4_TP_HELPERS__", helpers)
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "host_tp34_test"
        subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-x", "c++", "-", "-o", str(exe)],
                       input=src, text=True, check=True)
        subprocess.run([str(exe)], check=True)


def detect_cuda_arch_flag():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0].strip()
        maj, min_ = out.split(".")
        sm = f"{maj}{min_}"
        if int(maj) >= 9:
            return f"-gencode=arch=compute_{sm}a,code=sm_{sm}a"
        return f"-gencode=arch=compute_{sm},code=sm_{sm}"
    except Exception:
        return "-arch=native"


def run_cuda_tests():
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else None)
    if not nvcc:
        print("SKIP live CUDA GPU tests (nvcc not found on this host)")
        return
    with tempfile.TemporaryDirectory() as td:
        cu = Path(td) / "w33c_tp34_gpu_test.cu"
        exe = Path(td) / "w33c_tp34_gpu_test"
        cu.write_text(CUDA_TEST_CU)
        subprocess.run([
            nvcc, "-std=c++17", "-O3", detect_cuda_arch_flag(), "-Werror=all-warnings",
            f"-I{SPARK_DIR}", f"-I{SPARK_DIR.parent}",
            str(cu), "-o", str(exe),
        ], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    run_wiring_checks()
    run_host_tests()
    run_cuda_tests()

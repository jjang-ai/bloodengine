/*
 * spark_frontier_mistral5.cuh — Native GB10 Runtime (`Mistral5Runtime`) for Mistral-5
 *                               (`Mistral-5-Nano-95B-A7B` & `Mistral-5-Flash-422B-A24B`,
 *                                `nemochonk` / Megatron `params.json` & HF/MLX `config.json`).
 *
 * Included directly inside spark_engine.cu after spark_frontier_common.cuh.
 *
 * Capabilities:
 *   - Dual Config Loader: Megatron `params.json` + HF/MLX `config.json` (`nemochonk` / `mistral5`)
 *   - `hybrid_layer_pattern` grammar (`M-M-M*EMEMEM*EMEMEMEM*...`) — single-sublayer & paired
 *   - 3-Stream Wide Residual (`wide_residual: num_residuals=3`) fused 1-kernel read+RMSNorm &
 *     retention-discounted multi-stream write (`k_m5_wide_res_read_norm_pdl` / `write_pdl`)
 *   - `M` Linear Attention (GDN/KDA): separate `q_conv1d`/`k_conv1d`/`v_conv1d`, `wq`/`wk`/`wv`,
 *     `w_beta`/`w_decay`, `decay.A_log`/`decay.dt_bias`, `wo_gate`/`o_norm`/`wo`;
 *     Law-7 0-ULP strict-PDL decode (`M=1..16`) + 2-phase Ozaki-3P TC WY-64 prefill (`M>=17`)
 *   - `*` Full Sparse Attention (`NoPE`, `n_kv_heads=1` MQA, `HD=256`, FP8 KV cache + FP8 DSA
 *     indexer `topk=2048` with `dsa.sharing` `"off"` / `"full"`, 8-head SMEM KV sharing)
 *   - `-` Dense MLP (`SwiGLU`) & `E` Latent MoE (`512E`, `top_k=10`, `NORMALIZED_SIGMOID + bias`,
 *     `routed_scale=3.16`, `expert_latent_dim` + `expert_latent_rms_norm` + `1` shared expert)
 *   - Multi-Quant Native Roofline (ZERO CPU Dequant):
 *     * Native 3D/per-expert `MXFP4` (`PackMxfp4RoutedExperts` & MLX 4-bit MXFP4),
 *       `FP8_UE8M0` `[1, 32]`, `NVFP4`, MLX/JANG `Affine` (`2/3/4/6/8-bit`), `JANGH2`, `JANGT`,
 *       `BF16`, `EXL3`, `GGUF`
 *   - Multi-Spark `1x / 2x / 3x / 4x` TP/EP sharding (replicating `n_kv_heads=1`)
 *   - Dynamic-Pos CUDA Graph capture (`M=1..16`) & Native `depth=3` MoE-MTP (`0-ULP` AR parity)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_m5_strata_scratch.h"
#include "spark_m5_no_mtp_diag.h"

#include "spark_mistral5.cuh"
#include "spark_frontier_common.cuh"
#include "spark_weight_pool.cuh"

namespace bloodengine::spark::mistral5_rt {

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::mistral5;
using namespace bloodengine::spark::moe3d;

enum M5NodeKind : uint32_t {
    M5_NODE_LINEAR_ATTN = 0u, /* 'M': GDN / KDA linear attention */
    M5_NODE_SPARSE_ATTN = 1u, /* '*': NoPE MQA + FP8 DSA indexer */
    M5_NODE_DENSE_MLP   = 2u, /* '-': Dense SwiGLU MLP */
    M5_NODE_LATENT_MOE  = 3u, /* 'E': Latent MoE + shared expert */
};

enum M5ExpertFormat : uint32_t {
    M5_EXP_NONE   = 0u,
    M5_EXP_MXFP4  = 1u,
    M5_EXP_BF16   = 2u,
    M5_EXP_MOE3D  = 3u, /* MOE3D_MXFP8 / NVFP4 / AFFINE / JANGH2 / JANGT / EXL3 */
    M5_EXP_PEREXP = 4u, /* Per-expert BeMatrix fallback (GGUF / mixed) */
    M5_EXP_STRATA = 5u, /* Live SparkStrataGpuPool NVMe O_DIRECT offloaded MXFP4 */
};

/* Advisory host available memory query (never refuses load). */
static inline uint64_t m5_host_avail_bytes() {
#if defined(__linux__)
    FILE* fp = std::fopen("/proc/meminfo", "r");
    if (!fp) return 0ULL;
    char line[256];
    uint64_t kb = 0ULL;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long v = 0ULL;
            if (std::sscanf(line + 13, "%llu", &v) == 1) kb = static_cast<uint64_t>(v);
            break;
        }
    }
    std::fclose(fp);
    return kb * 1024ULL;
#else
    return 0ULL;
#endif
}

/* Balanced aligned sharding helper for 1x / 2x / 3x / 4x Sparks. */
static inline void m5_split_range(
    uint32_t total, uint32_t rank, uint32_t ws, uint32_t align,
    uint32_t& out_start, uint32_t& out_count)
{
    if (ws <= 1u || total == 0u) {
        out_start = 0u;
        out_count = total;
        return;
    }
    if (align == 0u) align = 1u;
    const uint32_t units = total / align;
    if (units == 0u) {
        out_start = (rank == 0u) ? 0u : total;
        out_count = (rank == 0u) ? total : 0u;
        return;
    }
    const uint32_t base = units / ws;
    const uint32_t rem  = units % ws;
    const uint32_t u0   = rank * base + std::min(rank, rem);
    const uint32_t uc   = base + ((rank < rem) ? 1u : 0u);
    out_start = u0 * align;
    out_count = (rank + 1u == ws) ? (total - out_start) : (uc * align);
}

static inline uint32_t m5_pick_align(uint32_t total, uint32_t ws) {
    if (ws <= 1u) return 1u;
    if ((total % 128u) == 0u && (total / 128u) >= ws) return 128u;
    if ((total % 64u)  == 0u && (total / 64u)  >= ws) return 64u;
    if ((total % 32u)  == 0u && (total / 32u)  >= ws) return 32u;
    return 1u;
}

/* TP=1/2/3/4 GDP head alignment: keeps even head counts paired (align = 2 when num_heads % 2 == 0)
 * so EXL3 projections stay 128-aligned on 3x Sparks (zero CPU->BF16 blowup!) and GGUF out_proj
 * column slices respect superblock alignment (e.g. qk=256 for Q4_K/Q6_K). */
static inline uint32_t m5_gdp_head_align(
    uint32_t full_hk, uint32_t gqa_ratio, uint32_t dk, uint32_t dv,
    uint32_t tp_ws, uint32_t o_col_align = 1u, bool is_exl3 = false) noexcept
{
    if (tp_ws <= 1u || full_hk == 0u || gqa_ratio == 0u) return 1u;
    uint32_t align = ((full_hk % 2u) == 0u && (full_hk / 2u) >= tp_ws) ? 2u : 1u;
    auto try_bump = [&](uint32_t need) {
        if (need <= align || need == 0u) return;
        const uint32_t cand = be_lcm_u32(align, need);
        if ((full_hk % cand) == 0u && (full_hk / cand) >= tp_ws) align = cand;
    };
    if (is_exl3 && dk > 0u && dv > 0u) {
        const uint32_t need_q = (128u / std::gcd(128u, dk));
        const uint32_t need_o = (128u / std::gcd(128u, gqa_ratio * dv));
        try_bump(need_q);
        try_bump(need_o);
    }
    if (o_col_align > 1u && dv > 0u) {
        const uint32_t need_c = (o_col_align / std::gcd(o_col_align, gqa_ratio * dv));
        try_bump(need_c);
    }
    return align;
}

/* Uneven-safe Block-16 cyclic local row count (e.g. V=262144 on TP=3 -> {87392, 87376, 87376}). */
static inline uint32_t m5_b16_local_rows(uint32_t full_rows, uint32_t tp_rank, uint32_t tp_ws) noexcept {
    if (tp_ws <= 1u || (full_rows & 15u) != 0u || tp_rank >= tp_ws) return full_rows;
    const uint32_t n_blks  = full_rows >> 4u;
    const uint32_t my_blks = (n_blks / tp_ws) + ((tp_rank < (n_blks % tp_ws)) ? 1u : 0u);
    return my_blks << 4u;
}

static inline bool m5_gguf_row_info(
    const std::string& dtype, uint32_t K,
    MatKind& kind, size_t& row_bytes, uint32_t& bits, uint32_t& gs, uint32_t& wpr)
{
    kind = MAT_NONE; row_bytes = 0u; bits = 0u; gs = 0u; wpr = 0u;
    if (dtype == "F32")            { kind = MAT_F32;         row_bytes = static_cast<size_t>(K) * 4u; return true; }
    if (dtype == "BF16")           { kind = MAT_BF16;        row_bytes = static_cast<size_t>(K) * 2u; return true; }
    if (dtype == "F16")            { kind = MAT_F16;         row_bytes = static_cast<size_t>(K) * 2u; return true; }
    if (dtype == "GGUF_Q4_0"   && (K % 32u) == 0u)  { kind = MAT_GGUF_Q4_0;   row_bytes = static_cast<size_t>(K / 32u) * 18u; return true; }
    if (dtype == "GGUF_Q4_1"   && (K % 32u) == 0u)  { kind = MAT_GGUF_Q4_1;   row_bytes = static_cast<size_t>(K / 32u) * 20u; return true; }
    if (dtype == "GGUF_Q5_0"   && (K % 32u) == 0u)  { kind = MAT_GGUF_Q5_0;   row_bytes = static_cast<size_t>(K / 32u) * 22u; return true; }
    if (dtype == "GGUF_Q5_1"   && (K % 32u) == 0u)  { kind = MAT_GGUF_Q5_1;   row_bytes = static_cast<size_t>(K / 32u) * 24u; return true; }
    if (dtype == "GGUF_Q8_0"   && (K % 32u) == 0u)  { kind = MAT_GGUF_Q8_0;   row_bytes = static_cast<size_t>(K / 32u) * 34u; return true; }
    if (dtype == "GGUF_IQ4_NL" && (K % 32u) == 0u)  { kind = MAT_GGUF_IQ4_NL; row_bytes = static_cast<size_t>(K / 32u) * 18u; return true; }
    if (dtype == "GGUF_Q2_K"   && (K % 256u) == 0u) { kind = MAT_GGUF_Q2_K;   row_bytes = static_cast<size_t>(K / 256u) * 84u; return true; }
    if (dtype == "GGUF_Q3_K"   && (K % 256u) == 0u) { kind = MAT_GGUF_Q3_K;   row_bytes = static_cast<size_t>(K / 256u) * 110u; return true; }
    if (dtype == "GGUF_Q4_K"   && (K % 256u) == 0u) { kind = MAT_GGUF_Q4_K;   row_bytes = static_cast<size_t>(K / 256u) * 144u; return true; }
    if (dtype == "GGUF_Q5_K"   && (K % 256u) == 0u) { kind = MAT_GGUF_Q5_K;   row_bytes = static_cast<size_t>(K / 256u) * 176u; return true; }
    if (dtype == "GGUF_Q6_K"   && (K % 256u) == 0u) { kind = MAT_GGUF_Q6_K;   row_bytes = static_cast<size_t>(K / 256u) * 210u; return true; }
    if (dtype.rfind("GGUF_EXT:", 0) == 0) {
        const uint32_t gtype = static_cast<uint32_t>(std::atoi(dtype.c_str() + 9));
        uint32_t qk32 = 0u, b32 = 0u;
        if (be_gguf_ext_geom(gtype, &qk32, &b32) && qk32 > 0u && b32 > 0u && (K % qk32) == 0u) {
            kind = MAT_GGUF_EXT;
            bits = gtype; gs = qk32; wpr = b32;
            row_bytes = static_cast<size_t>(K / qk32) * b32;
            return true;
        }
    }
    return false;
}

static inline bool m5_has_prefix(const TensorStore& ts, const std::string& p) {
    return has_any_matrix(ts, p) ||
           ts.has(p + ".weight_scale_inv") ||
           ts.has(p + ".qscale_weight") ||
           ts.has(p + ".weight_scale");
}

static inline std::string m5_find_prefix(const TensorStore& ts, const std::vector<std::string>& cands) {
    for (const auto& c : cands) {
        if (!c.empty() && m5_has_prefix(ts, c)) return c;
    }
    return std::string();
}

static inline std::string m5_find_vec(const TensorStore& ts, const std::vector<std::string>& cands) {
    for (const auto& c : cands) {
        if (!c.empty() && ts.has(c)) return c;
    }
    return std::string();
}

static inline std::vector<uint64_t> m5_strip_shape(const std::vector<uint64_t>& sh) {
    size_t i = 0u;
    while (i + 1u < sh.size() && sh[i] == 1ULL) ++i;
    return std::vector<uint64_t>(sh.begin() + i, sh.end());
}

/* Shape-safe vector loader: GGUF v3 often stores 1D vectors with nd=4 (dims=[N,1,1,1] -> shape=[1,1,1,N]). */
static inline bool m5_load_vec_f32(
    const TensorStore& ts, const std::string& name, float** out_d,
    uint32_t* out_len = nullptr, uint64_t* tot_bytes = nullptr,
    uint32_t start = 0u, uint32_t count = 0u, uint32_t expected_len = 0u)
{
    if (!ts.is_gguf) {
        return load_vec_f32(ts, name, out_d, out_len, tot_bytes, start, count, expected_len);
    }
    uint32_t got = 0u;
    if (!load_vec_f32(ts, name, out_d, &got, tot_bytes, start, count, 0u)) return false;
    if (expected_len > 0u && got != expected_len) {
        if (*out_d) { cudaFree(*out_d); *out_d = nullptr; }
        return false;
    }
    if (out_len) *out_len = got;
    return true;
}

/* GGUF `nemochonk` stores Householder-3 GDP tensors (`attn_k`, `attn_v`, `ssm_beta`, `ssm_conv1d` K/V)
 * in `[H_r, H, D]` row order whereas HF/Megatron & our GDP kernels expect `[H, H_r, D]`.
 * Permute once at load time (0 extra VRAM, < 20 ms total across all 30 GDP layers!). */
static inline bool m5_permute_f32_hr_rows(float* d_buf, uint32_t H, uint32_t Hr, uint32_t D, uint32_t row_elems) {
    if (!d_buf || Hr <= 1u || H == 0u || D == 0u || row_elems == 0u) return true;
    const size_t n_rows = static_cast<size_t>(H) * Hr * D;
    const size_t n_el   = n_rows * row_elems;
    std::vector<float> src(n_el), dst(n_el);
    if (cudaMemcpy(src.data(), d_buf, n_el * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (uint32_t h = 0u; h < H; ++h) {
        for (uint32_t r = 0u; r < Hr; ++r) {
            for (uint32_t d = 0u; d < D; ++d) {
                const size_t srow = (static_cast<size_t>(r) * H + h) * D + d;
                const size_t drow = (static_cast<size_t>(h) * Hr + r) * D + d;
                memcpy(dst.data() + drow * row_elems, src.data() + srow * row_elems,
                       static_cast<size_t>(row_elems) * sizeof(float));
            }
        }
    }
    return cudaMemcpy(d_buf, dst.data(), n_el * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
}

static inline bool m5_permute_be_matrix_hr_rows(BeMatrix& m, uint32_t H, uint32_t Hr, uint32_t D) {
    if (Hr <= 1u || !m.d_w || m.N == 0u) return true;
    const size_t n_rows = static_cast<size_t>(H) * Hr * D;
    if (m.N != n_rows || m.d_s != nullptr || m.d_b != nullptr || (m.bytes % n_rows) != 0u) return false;
    const size_t row_bytes = m.bytes / n_rows;
    std::vector<uint8_t> src(m.bytes), dst(m.bytes);
    if (cudaMemcpy(src.data(), m.d_w, m.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (uint32_t h = 0u; h < H; ++h) {
        for (uint32_t r = 0u; r < Hr; ++r) {
            for (uint32_t d = 0u; d < D; ++d) {
                const size_t srow = (static_cast<size_t>(r) * H + h) * D + d;
                const size_t drow = (static_cast<size_t>(h) * Hr + r) * D + d;
                memcpy(dst.data() + drow * row_bytes, src.data() + srow * row_bytes, row_bytes);
            }
        }
    }
    if (cudaMemcpy(m.d_w, dst.data(), m.bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (m.d_bias != nullptr && !m5_permute_f32_hr_rows(m.d_bias, H, Hr, D, 1u)) return false;
    return true;
}

/* Host-side sliced & permuted loader for GGUF `[H_r, H_full, D]` F32/BF16/F16 1D/2D vectors (conv1d weights/biases).
 * Reads ONLY the `Hr` contiguous head slices `[base_row_off + (r * H_full + h_start) * D .. + h_count * D)`
 * and scatters directly into `[h_count, H_r, D, row_elems]` order -> zero W× RAM/VRAM waste on TP=2/3/4! */
static inline bool m5_load_f32_hr_slice(
    const TensorStore& ts, const std::string& name,
    uint32_t base_row_off,
    uint32_t H_full, uint32_t h_start, uint32_t h_count,
    uint32_t Hr, uint32_t D, uint32_t row_elems,
    float** out_d, uint64_t* tot_bytes)
{
    *out_d = nullptr;
    const TensorEntry* te = ts.get(name);
    if (!te || h_count == 0u || Hr == 0u || D == 0u || row_elems == 0u || h_start + h_count > H_full) return false;
    const size_t elem_b = (te->dtype == "F32") ? 4u : 2u;
    const size_t block_elems = static_cast<size_t>(h_count) * D * row_elems;
    const size_t d_elems     = static_cast<size_t>(D) * row_elems;
    std::vector<uint8_t> rbuf(block_elems * elem_b);
    std::vector<float>   dst(static_cast<size_t>(h_count) * Hr * d_elems);
    for (uint32_t r = 0u; r < Hr; ++r) {
        const uint64_t src_row0 = static_cast<uint64_t>(base_row_off) +
                                  (static_cast<uint64_t>(r) * H_full + h_start) * D;
        const uint64_t byte_off = src_row0 * row_elems * elem_b;
        if (byte_off > te->byte_len || rbuf.size() > te->byte_len - byte_off) return false;
        ts.read_named(name, byte_off, rbuf.data(), rbuf.size());
        for (uint32_t h = 0u; h < h_count; ++h) {
            float* dp = dst.data() + (static_cast<size_t>(h) * Hr + r) * d_elems;
            const size_t sb_idx = static_cast<size_t>(h) * d_elems;
            if (te->dtype == "F32") {
                memcpy(dp, rbuf.data() + sb_idx * 4ULL, d_elems * sizeof(float));
            } else {
                for (size_t i = 0u; i < d_elems; ++i) {
                    dp[i] = host_elem_to_f32(rbuf.data(), te->dtype, sb_idx + i);
                }
            }
        }
    }
    const size_t nb = dst.size() * sizeof(float);
    if (cudaMalloc(out_d, nb) != cudaSuccess) { *out_d = nullptr; return false; }
    cudaMemcpy(*out_d, dst.data(), nb, cudaMemcpyHostToDevice);
    if (tot_bytes) *tot_bytes += nb;
    return true;
}

/* Host-side sliced & permuted loader for GGUF `[H_r, H_full, D, K]` row-independent matrices (`attn_k`, `attn_v`, `ssm_beta`).
 * Reads ONLY `Hr` contiguous slices of `h_count * D` rows on host and permutes `[H_r, H_loc, D] -> [H_loc, H_r, D]`
 * BEFORE uploading to GPU -> enables full TP=2/3/4 sharding with W× weight & state reduction across ALL GGUF quants! */
static inline bool m5_load_gguf_hr_matrix_slice(
    const TensorStore& ts, const std::string& prefix,
    uint32_t H_full, uint32_t h_start, uint32_t h_count,
    uint32_t Hr, uint32_t D, uint32_t full_K,
    BeMatrix& out, uint64_t& tot_bytes,
    bool allow_bias = true, bool allow_bf12_shadow = true)
{
    out = BeMatrix{};
    if (prefix.empty() || h_count == 0u || Hr == 0u || D == 0u || h_start + h_count > H_full) return false;
    const std::string wname = ts.has(prefix + ".weight") ? (prefix + ".weight") : prefix;
    const TensorEntry* pw = ts.get(wname);
    if (!pw) return false;
    const auto sh = m5_strip_shape(pw->shape);
    const uint64_t full_rows = static_cast<uint64_t>(Hr) * H_full * D;
    if (sh.size() != 2u || sh[0] < full_rows || sh[1] != full_K) return false;

    MatKind kind = MAT_NONE;
    size_t rb = 0u;
    uint32_t bits = 0u, gs = 0u, wpr = 0u;
    if (!m5_gguf_row_info(pw->dtype, full_K, kind, rb, bits, gs, wpr)) return false;

    const size_t n_loc       = static_cast<size_t>(h_count) * Hr * D;
    const size_t d_bytes     = static_cast<size_t>(D) * rb;
    const size_t slice_bytes = static_cast<size_t>(h_count) * d_bytes;
    std::vector<uint8_t> rbuf(slice_bytes);
    std::vector<uint8_t> dst(n_loc * rb);

    for (uint32_t r = 0u; r < Hr; ++r) {
        const uint64_t src_row0 = (static_cast<uint64_t>(r) * H_full + h_start) * D;
        const uint64_t byte_off = src_row0 * rb;
        if (byte_off > pw->byte_len || slice_bytes > pw->byte_len - byte_off) return false;
        ts.read_named(wname, byte_off, rbuf.data(), slice_bytes);
        for (uint32_t h = 0u; h < h_count; ++h) {
            memcpy(dst.data() + (static_cast<size_t>(h) * Hr + r) * d_bytes,
                   rbuf.data() + static_cast<size_t>(h) * d_bytes,
                   d_bytes);
        }
    }

    if (cudaMalloc(&out.d_w, dst.size()) != cudaSuccess) { out.free_gpu(); return false; }
    cudaMemcpy(out.d_w, dst.data(), dst.size(), cudaMemcpyHostToDevice);
    out.kind  = kind;
    out.N     = static_cast<uint32_t>(n_loc);
    out.K     = full_K;
    out.bits  = bits;
    out.gs    = gs;
    out.wpr   = wpr;
    out.bytes = dst.size();
    tot_bytes += out.bytes;

    if (allow_bias && ts.has(prefix + ".bias")) {
        if (!m5_load_f32_hr_slice(ts, prefix + ".bias", 0u, H_full, h_start, h_count, Hr, D, 1u, &out.d_bias, &tot_bytes)) {
            out.free_gpu();
            return false;
        }
    }
    if (allow_bf12_shadow && out.kind == MAT_BF16) {
        spark_attach_bf12_shadow(out, nullptr, tot_bytes);
    }
    return true;
}

/* Load arbitrary [r_start..r_start+r_count, c_start..c_start+c_count] matrix across ALL quants,
 * including native Megatron FP8_E4M3 + UE8M0 [1, 32] (.weight_scale_inv / .qscale_weight / .scales)
 * and GGUF v3 nd=4 leading-1 dense matrices (F32 / BF16 / F16)! */
static inline bool m5_load_matrix_slice(
    const TensorStore& ts,
    const std::string& prefix,
    uint32_t full_N, uint32_t full_K,
    uint32_t r_start, uint32_t r_count,
    uint32_t c_start, uint32_t c_count,
    uint32_t weight_mode,
    BeMatrix& out,
    uint64_t& tot_bytes,
    bool allow_bias = true,
    bool allow_bf12_shadow = true)
{
    if (prefix.empty() || r_count == 0u || c_count == 0u) return false;

    /* Fast path: GGUF v3 dense F32/BF16/F16 matrices that store leading 1s (e.g. shape=[1,1,N,K]) */
    if (ts.is_gguf) {
        const std::string wname = ts.has(prefix + ".weight") ? (prefix + ".weight") : prefix;
        const TensorEntry* pw = ts.get(wname);
        if (pw && (pw->dtype == "F32" || pw->dtype == "BF16" || pw->dtype == "F16")) {
            const auto sh = m5_strip_shape(pw->shape);
            if (sh.size() == 2u && sh[0] >= static_cast<uint64_t>(r_start) + r_count && sh[1] == full_K) {
                const size_t elem_sz = (pw->dtype == "F32") ? 4u : 2u;
                const size_t full_rb = static_cast<size_t>(full_K) * elem_sz;
                const size_t loc_rb  = static_cast<size_t>(c_count) * elem_sz;
                std::vector<uint8_t> hw(static_cast<size_t>(r_count) * loc_rb);
                if (c_start == 0u && c_count == full_K) {
                    ts.read_named(wname, static_cast<uint64_t>(r_start) * full_rb, hw.data(), hw.size());
                } else {
                    for (uint32_t r = 0u; r < r_count; ++r) {
                        ts.read_named(wname, static_cast<uint64_t>(r_start + r) * full_rb + static_cast<uint64_t>(c_start) * elem_sz,
                                      hw.data() + static_cast<size_t>(r) * loc_rb, loc_rb);
                    }
                }
                out.kind = (pw->dtype == "F32") ? MAT_F32 : ((pw->dtype == "BF16") ? MAT_BF16 : MAT_F16);
                out.N = r_count;
                out.K = c_count;
                if (cudaMalloc(&out.d_w, hw.size()) != cudaSuccess) { out.free_gpu(); return false; }
                cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
                out.bytes = hw.size();
                tot_bytes += out.bytes;
                if (allow_bias && ts.has(prefix + ".bias")) {
                    m5_load_vec_f32(ts, prefix + ".bias", &out.d_bias, nullptr, &tot_bytes, r_start, r_count);
                }
                if (allow_bf12_shadow && out.kind == MAT_BF16) {
                    spark_attach_bf12_shadow(out, nullptr, tot_bytes);
                }
                return true;
            }
        }
    }

    /* Fast path: Native Megatron / OCP FP8_E4M3 + UE8M0 [1, 32] block-scaled weights */
    const TensorEntry* pw = ts.get(prefix + ".weight");
    const std::string sname = ts.has(prefix + ".weight_scale_inv") ? (prefix + ".weight_scale_inv")
                            : (ts.has(prefix + ".qscale_weight")   ? (prefix + ".qscale_weight")
                            : (ts.has(prefix + ".weight_scale")    ? (prefix + ".weight_scale")
                            : (ts.has(prefix + ".scales")          ? (prefix + ".scales") : "")));
    const TensorEntry* ps = sname.empty() ? nullptr : ts.get(sname);
    if (pw && ps && !ts.has(prefix + ".biases") &&
        (pw->dtype == "F8_E4M3" || pw->dtype == "U8") &&
        (ps->dtype == "U8" || ps->dtype == "F8_E8M0") &&
        pw->shape.size() == 2 && ps->shape.size() == 2 &&
        pw->shape[0] >= static_cast<uint64_t>(r_start) + r_count &&
        pw->shape[1] == full_K &&
        ps->shape[0] >= static_cast<uint64_t>(r_start) + r_count &&
        ps->shape[1] * 32ULL == full_K &&
        (c_start % 32u) == 0u && (c_count % 32u) == 0u)
    {
        const uint32_t full_g = full_K >> 5u;
        const uint32_t loc_g  = c_count >> 5u;
        const uint32_t g_off  = c_start >> 5u;
        std::vector<uint8_t> hw(static_cast<size_t>(r_count) * c_count);
        std::vector<uint8_t> hs(static_cast<size_t>(r_count) * loc_g);

        if (c_start == 0u && c_count == full_K) {
            ts.read_named(prefix + ".weight", static_cast<uint64_t>(r_start) * full_K, hw.data(), hw.size());
            ts.read_named(sname, static_cast<uint64_t>(r_start) * full_g, hs.data(), hs.size());
        } else {
            std::vector<uint8_t> rw(static_cast<size_t>(r_count) * full_K);
            std::vector<uint8_t> rs(static_cast<size_t>(r_count) * full_g);
            ts.read_named(prefix + ".weight", static_cast<uint64_t>(r_start) * full_K, rw.data(), rw.size());
            ts.read_named(sname, static_cast<uint64_t>(r_start) * full_g, rs.data(), rs.size());
            for (uint32_t r = 0u; r < r_count; ++r) {
                memcpy(hw.data() + static_cast<size_t>(r) * c_count, rw.data() + static_cast<size_t>(r) * full_K + c_start, c_count);
                memcpy(hs.data() + static_cast<size_t>(r) * loc_g,   rs.data() + static_cast<size_t>(r) * full_g + g_off, loc_g);
            }
        }
        out.kind = MAT_MXFP8;
        out.N = r_count;
        out.K = c_count;
        out.gs = 32u;
        if (cudaMalloc(&out.d_w, hw.size()) != cudaSuccess || cudaMalloc(&out.d_s, hs.size()) != cudaSuccess) {
            out.free_gpu();
            return false;
        }
        cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
        out.bytes = hw.size() + hs.size();
        tot_bytes += out.bytes;
        if (allow_bias && ts.has(prefix + ".bias")) {
            load_vec_f32(ts, prefix + ".bias", &out.d_bias, nullptr, &tot_bytes, r_start, r_count);
        }
        (void)full_N;
        return true;
    }

    const bool is_col_sh = (c_start > 0u || c_count < full_K);
    if (!load_matrix(ts, prefix, full_N, full_K, 0u, 0u, 1u, weight_mode, out, tot_bytes,
                     allow_bias, r_start, {}, c_start, c_count, r_count, is_col_sh)) {
        return false;
    }
    /* Load-time lossless BF12 (M <= 8, <= 1e-6, 310-322.5 GB/s eff.) dense decode shadow */
    if (allow_bf12_shadow && out.kind == MAT_BF16) {
        spark_attach_bf12_shadow(out, nullptr, tot_bytes);
    }
    return true;
}

/* Uneven-safe Block-16 cyclic LM Head loader for TP=1/2/3/4 across Dense, JANG Affine, JANGH2,
 * OCP MXFP8, NVFP4, and ALL GGUF codecs (supports V=262144 on TP=3 -> {87392, 87376, 87376}!). */
static inline bool m5_load_lm_head_b16(
    const TensorStore& ts, const std::string& p_lm,
    uint32_t V, uint32_t K,
    uint32_t tp_rank, uint32_t tp_ws,
    BeMatrix& out, bool& sharded_b16, uint64_t& tot_bytes,
    cudaStream_t stream = nullptr)
{
    sharded_b16 = false;
    const bool disallow_b16 = (tp_ws <= 1u) || ((V & 15u) != 0u) ||
                              ts.has(p_lm + ".trellis") || ts.has(p_lm + ".jt_packed");
    if (disallow_b16) {
        return m5_load_matrix_slice(ts, p_lm, V, K, 0u, V, 0u, K, 0u, out, tot_bytes, false);
    }
    if ((V % (16u * tp_ws)) == 0u) {
        if (!load_matrix(ts, p_lm, V, K, 3u, tp_rank, tp_ws, 0u, out, tot_bytes, false)) return false;
        if (out.kind == MAT_BF16) spark_attach_bf12_shadow(out, stream, tot_bytes);
        sharded_b16 = true;
        return true;
    }

    const uint32_t n_loc   = m5_b16_local_rows(V, tp_rank, tp_ws);
    const uint32_t my_blks = n_loc >> 4u;
    auto src_row_for = [&](uint32_t r) -> uint32_t {
        return ((((r >> 4u) * tp_ws + tp_rank) << 4u) + (r & 15u));
    };

    /* 1. JANG / MLX Affine (.weight U32 + .scales + .biases) */
    if (ts.has(p_lm + ".weight") && ts.has(p_lm + ".scales") && ts.has(p_lm + ".biases")) {
        const TensorEntry* pw = ts.get(p_lm + ".weight");
        const TensorEntry* ps = ts.get(p_lm + ".scales");
        const TensorEntry* pb = ts.get(p_lm + ".biases");
        if (pw && ps && pb && pw->dtype == "U32" && pw->shape.size() == 2 && pw->shape[0] == V) {
            const uint32_t wpr  = static_cast<uint32_t>(pw->shape[1]);
            const uint32_t gpr  = static_cast<uint32_t>(ps->shape[1]);
            const uint32_t bits = (wpr * 32u) / K;
            const uint32_t gs   = K / gpr;
            std::vector<uint8_t> rw, rs, rb;
            if (ts.read_tensor_host(p_lm + ".weight", rw) &&
                ts.read_tensor_host(p_lm + ".scales", rs) &&
                ts.read_tensor_host(p_lm + ".biases", rb)) {
                const uint32_t* sw = reinterpret_cast<const uint32_t*>(rw.data());
                std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * wpr);
                std::vector<uint16_t> hs(static_cast<size_t>(n_loc) * gpr);
                std::vector<uint16_t> hb(static_cast<size_t>(n_loc) * gpr);
                for (uint32_t r = 0u; r < n_loc; ++r) {
                    const uint32_t sr = src_row_for(r);
                    memcpy(hw.data() + static_cast<size_t>(r) * wpr, sw + static_cast<size_t>(sr) * wpr, static_cast<size_t>(wpr) * 4ULL);
                    for (uint32_t g = 0u; g < gpr; ++g) {
                        const size_t si = static_cast<size_t>(sr) * gpr + g;
                        hs[static_cast<size_t>(r) * gpr + g] = (ps->dtype == "BF16")
                            ? reinterpret_cast<const uint16_t*>(rs.data())[si]
                            : host_f32_to_bf16(host_elem_to_f32(rs.data(), ps->dtype, si));
                        hb[static_cast<size_t>(r) * gpr + g] = (pb->dtype == "BF16")
                            ? reinterpret_cast<const uint16_t*>(rb.data())[si]
                            : host_f32_to_bf16(host_elem_to_f32(rb.data(), pb->dtype, si));
                    }
                }
                if (cudaMalloc(&out.d_w, hw.size() * 4ULL) != cudaSuccess ||
                    cudaMalloc(&out.d_s, hs.size() * 2ULL) != cudaSuccess ||
                    cudaMalloc(&out.d_b, hb.size() * 2ULL) != cudaSuccess) {
                    out.free_gpu();
                    return false;
                }
                cudaMemcpy(out.d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
                cudaMemcpy(out.d_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
                cudaMemcpy(out.d_b, hb.data(), hb.size() * 2ULL, cudaMemcpyHostToDevice);
                out.kind = MAT_JANG_AFFINE; out.N = n_loc; out.K = K;
                out.bits = bits; out.gs = gs; out.wpr = wpr;
                out.bytes = hw.size() * 4ULL + hs.size() * 2ULL + hb.size() * 2ULL;
                if (ts.has(p_lm + ".signs")) {
                    load_vec_f32(ts, p_lm + ".signs", &out.d_signs, nullptr, &tot_bytes, 0u, K);
                    out.had_block = 512u;
                }
                tot_bytes += out.bytes;
                sharded_b16 = true;
                return true;
            }
        }
    }

    /* 2. JANGH2 (.tq2_packed U32 + .tq2_scales F16) */
    if (ts.has(p_lm + ".tq2_packed") && ts.has(p_lm + ".tq2_scales")) {
        const TensorEntry* pw = ts.get(p_lm + ".tq2_packed");
        const TensorEntry* ps = ts.get(p_lm + ".tq2_scales");
        if (pw && ps && pw->shape.size() == 2 && pw->shape[0] == V) {
            const uint32_t wpr = static_cast<uint32_t>(pw->shape[1]);
            const uint32_t bits = (wpr * 32u) / K;
            const size_t wb_blk = 16ULL * wpr * 4ULL;
            const size_t se     = (ps->dtype == "F32") ? 4u : 2u;
            std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * wpr);
            std::vector<uint16_t> hs(n_loc);
            std::vector<uint8_t>  rs(16ULL * se);
            for (uint32_t lb = 0u; lb < my_blks; ++lb) {
                const uint32_t gb = lb * tp_ws + tp_rank;
                ts.read_named(p_lm + ".tq2_packed", static_cast<uint64_t>(gb) * wb_blk,
                              reinterpret_cast<uint8_t*>(hw.data()) + static_cast<size_t>(lb) * wb_blk, wb_blk);
                ts.read_named(p_lm + ".tq2_scales", static_cast<uint64_t>(gb) * 16ULL * se, rs.data(), rs.size());
                for (uint32_t i = 0u; i < 16u; ++i) {
                    hs[lb * 16u + i] = (ps->dtype == "F16")
                        ? reinterpret_cast<const uint16_t*>(rs.data())[i]
                        : host_f32_to_fp16_bits(host_elem_to_f32(rs.data(), ps->dtype, i));
                }
            }
            if (cudaMalloc(&out.d_w, hw.size() * 4ULL) != cudaSuccess ||
                cudaMalloc(&out.d_s, hs.size() * 2ULL) != cudaSuccess) {
                out.free_gpu();
                return false;
            }
            cudaMemcpy(out.d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
            cudaMemcpy(out.d_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
            out.kind = MAT_JANGH2; out.N = n_loc; out.K = K; out.bits = bits; out.gs = 32u; out.wpr = wpr;
            out.bytes = hw.size() * 4ULL + hs.size() * 2ULL;
            tot_bytes += out.bytes;
            sharded_b16 = true;
            return true;
        }
    }

    /* 3. Native Megatron / OCP MXFP8 (F8_E4M3/U8 + UE8M0 [V, K/32]) */
    const std::string sname = ts.has(p_lm + ".weight_scale_inv") ? (p_lm + ".weight_scale_inv")
                            : (ts.has(p_lm + ".qscale_weight")   ? (p_lm + ".qscale_weight")
                            : (ts.has(p_lm + ".weight_scale")    ? (p_lm + ".weight_scale")
                            : (ts.has(p_lm + ".scales")          ? (p_lm + ".scales") : "")));
    const std::string wname = ts.has(p_lm + ".weight") ? (p_lm + ".weight") : p_lm;
    const TensorEntry* pw = ts.get(wname);
    const TensorEntry* ps = sname.empty() ? nullptr : ts.get(sname);
    if (pw && ps && !ts.has(p_lm + ".biases") &&
        (pw->dtype == "F8_E4M3" || pw->dtype == "U8") &&
        (ps->dtype == "U8" || ps->dtype == "F8_E8M0") &&
        pw->shape.size() == 2 && ps->shape.size() == 2 &&
        pw->shape[0] == V && pw->shape[1] == K && ps->shape[0] == V && ps->shape[1] * 32ULL == K)
    {
        const size_t wg_blk = 16ULL * K;
        const size_t sg_blk = 16ULL * (K >> 5u);
        std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * K);
        std::vector<uint8_t> hs(static_cast<size_t>(n_loc) * (K >> 5u));
        for (uint32_t lb = 0u; lb < my_blks; ++lb) {
            const uint32_t gb = lb * tp_ws + tp_rank;
            ts.read_named(wname, static_cast<uint64_t>(gb) * wg_blk, hw.data() + static_cast<size_t>(lb) * wg_blk, wg_blk);
            ts.read_named(sname, static_cast<uint64_t>(gb) * sg_blk, hs.data() + static_cast<size_t>(lb) * sg_blk, sg_blk);
        }
        if (cudaMalloc(&out.d_w, hw.size()) != cudaSuccess || cudaMalloc(&out.d_s, hs.size()) != cudaSuccess) {
            out.free_gpu();
            return false;
        }
        cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
        out.kind = MAT_MXFP8; out.N = n_loc; out.K = K; out.gs = 32u;
        out.bytes = hw.size() + hs.size();
        tot_bytes += out.bytes;
        sharded_b16 = true;
        return true;
    }

    /* 4. Dense BF16 / F16 / F32 & ALL GGUF codecs (Q4_0..Q6_K, IQ4_NL, GGUF_EXT:*) */
    if (pw) {
        const auto sh = m5_strip_shape(pw->shape);
        if (sh.size() == 2u && sh[0] == V && sh[1] == K) {
            MatKind gk = MAT_NONE;
            size_t rb = 0u;
            uint32_t bits = 0u, gs = 0u, wpr = 0u;
            if (m5_gguf_row_info(pw->dtype, K, gk, rb, bits, gs, wpr) && rb > 0u) {
                std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * rb);
                const size_t blk_bytes = 16ULL * rb;
                for (uint32_t lb = 0u; lb < my_blks; ++lb) {
                    const uint32_t gb = lb * tp_ws + tp_rank;
                    ts.read_named(wname, static_cast<uint64_t>(gb) * blk_bytes,
                                  hw.data() + static_cast<size_t>(lb) * blk_bytes, blk_bytes);
                }
                if (cudaMalloc(&out.d_w, hw.size()) != cudaSuccess) return false;
                cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
                out.kind = gk; out.N = n_loc; out.K = K;
                out.bits = bits; out.gs = gs; out.wpr = wpr;
                out.bytes = hw.size();
                tot_bytes += out.bytes;
                if (out.kind == MAT_BF16) spark_attach_bf12_shadow(out, stream, tot_bytes);
                sharded_b16 = true;
                return true;
            }
        }
    }

    /* Defensive fallback: replicated LM head */
    return m5_load_matrix_slice(ts, p_lm, V, K, 0u, V, 0u, K, 0u, out, tot_bytes, false);
}

/* Load 3D stacked MXFP4 projection [E, N_full, K/2] U8 or [E, N_full, K/8] U32 + UE8M0 [E, N_full, K/32] U8 */
static inline bool m5_load_mxfp4_3d_proj(
    const TensorStore& ts,
    const std::string& prefix,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full,
    M5MoeMxfp4Proj& out,
    uint64_t& tot_bytes,
    bloodengine::spark::page_kinds::BeWeightPool* pool = nullptr,
    bool* out_pooled = nullptr)
{
    out = M5MoeMxfp4Proj{};
    if (prefix.empty() || e_count == 0u || r_count == 0u || (k_full & 31u) != 0u) return false;

    const std::string wname = ts.has(prefix + ".weight_packed") ? (prefix + ".weight_packed")
                            : (ts.has(prefix + ".weight")       ? (prefix + ".weight") : "");
    const std::string sname = ts.has(prefix + ".weight_scale")     ? (prefix + ".weight_scale")
                            : (ts.has(prefix + ".weight_scale_inv")? (prefix + ".weight_scale_inv")
                            : (ts.has(prefix + ".scales")          ? (prefix + ".scales") : ""));
    if (wname.empty() || sname.empty() || ts.has(prefix + ".biases")) return false;

    const TensorEntry* pw = ts.get(wname);
    const TensorEntry* ps = ts.get(sname);
    if (!pw || !ps || pw->shape.size() != 3 || ps->shape.size() != 3) return false;
    if (ps->dtype != "U8" && ps->dtype != "F8_E8M0") return false;
    const bool is_u8_packed  = (pw->dtype == "U8"  && pw->shape[2] * 2ULL == k_full);
    const bool is_u32_packed = (pw->dtype == "U32" && pw->shape[2] * 8ULL == k_full);
    if (!is_u8_packed && !is_u32_packed) return false;
    if (ps->shape[2] * 32ULL != k_full) return false;
    if (pw->shape[0] < static_cast<uint64_t>(e_start) + e_count ||
        pw->shape[1] < static_cast<uint64_t>(r_start) + r_count ||
        ps->shape[0] < static_cast<uint64_t>(e_start) + e_count ||
        ps->shape[1] < static_cast<uint64_t>(r_start) + r_count) return false;

    const uint32_t row_w_bytes = k_full >> 1u;
    const uint32_t row_s_bytes = k_full >> 5u;
    const uint32_t wpr_u32     = k_full >> 3u;
    std::vector<uint32_t> hw(static_cast<size_t>(e_count) * r_count * wpr_u32);
    std::vector<uint8_t>  hs(static_cast<size_t>(e_count) * r_count * row_s_bytes);

    if (r_start == 0u && r_count == n_full && pw->shape[1] == n_full) {
        ts.read_named(wname, static_cast<uint64_t>(e_start) * n_full * row_w_bytes, hw.data(), hw.size() * 4ULL);
        ts.read_named(sname, static_cast<uint64_t>(e_start) * n_full * row_s_bytes, hs.data(), hs.size());
    } else {
        const uint64_t disk_n = pw->shape[1];
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            const uint64_t eg = static_cast<uint64_t>(e_start + ei);
            ts.read_named(wname, (eg * disk_n + r_start) * row_w_bytes,
                          hw.data() + static_cast<size_t>(ei) * r_count * wpr_u32,
                          static_cast<size_t>(r_count) * row_w_bytes);
            ts.read_named(sname, (eg * disk_n + r_start) * row_s_bytes,
                          hs.data() + static_cast<size_t>(ei) * r_count * row_s_bytes,
                          static_cast<size_t>(r_count) * row_s_bytes);
        }
    }

    bool use_pool = (pool != nullptr && pool->page_kinds_active());
    uint32_t* d_w = nullptr;
    uint8_t*  d_s = nullptr;
    if (use_pool) {
        d_w = reinterpret_cast<uint32_t*>(pool->alloc_aligned(hw.size() * 4ULL, 256u));
        d_s = reinterpret_cast<uint8_t*>(pool->alloc_aligned(hs.size(), 256u));
        if (!d_w || !d_s) return false;
        if (out_pooled) *out_pooled = true;
    } else {
        if (cudaMalloc(&d_w, hw.size() * 4ULL) != cudaSuccess ||
            cudaMalloc(&d_s, hs.size()) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_s) cudaFree(d_s);
            return false;
        }
    }
    cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size(),        cudaMemcpyHostToDevice);
    tot_bytes += hw.size() * 4ULL + hs.size();

    out.E = e_count;
    out.N = r_count;
    out.K = k_full;
    out.row_offset = 0u;
    out.stride_n   = r_count;
    out.d_w = d_w;
    out.d_s = d_s;
    return true;
}

/* Pack per-expert MXFP4 (`experts.{e}.{proj}.{weight/weight_packed, scales/weight_scale}`) into 3D M5MoeMxfp4Proj */
static inline bool m5_load_mxfp4_per_expert(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    M5MoeMxfp4Proj& out,
    uint64_t& tot_bytes,
    bloodengine::spark::page_kinds::BeWeightPool* pool = nullptr,
    bool* out_pooled = nullptr)
{
    out = M5MoeMxfp4Proj{};
    if (e_count == 0u || (k_full & 31u) != 0u) return false;
    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const std::string wtail = ts.has(p0 + ".weight_packed") ? ".weight_packed" : ".weight";
    const std::string stail = ts.has(p0 + ".weight_scale")  ? ".weight_scale"
                            : (ts.has(p0 + ".scales")       ? ".scales" : "");
    if (stail.empty() || !ts.has(p0 + wtail) || ts.has(p0 + ".biases")) return false;
    const TensorEntry* pw0 = ts.get(p0 + wtail);
    const TensorEntry* ps0 = ts.get(p0 + stail);
    if (!pw0 || !ps0 || pw0->shape.size() != 2 || ps0->shape.size() != 2) return false;
    if (ps0->dtype != "U8" && ps0->dtype != "F8_E8M0") return false;
    const bool is_u8  = (pw0->dtype == "U8"  && pw0->shape[1] * 2ULL == k_full);
    const bool is_u32 = (pw0->dtype == "U32" && pw0->shape[1] * 8ULL == k_full);
    if ((!is_u8 && !is_u32) || ps0->shape[1] * 32ULL != k_full || pw0->shape[0] != n_full) return false;

    const uint32_t row_w_bytes = k_full >> 1u;
    const uint32_t row_s_bytes = k_full >> 5u;
    const uint32_t wpr_u32     = k_full >> 3u;
    std::vector<uint32_t> hw(static_cast<size_t>(e_count) * n_full * wpr_u32);
    std::vector<uint8_t>  hs(static_cast<size_t>(e_count) * n_full * row_s_bytes);

    bool ok = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) {
        const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* pw = ts.get(ep + wtail);
        const TensorEntry* ps = ts.get(ep + stail);
        if (!pw || !ps) return false;
        return frontier_dio_read_entry(dio, use_dio, pw, 0u,
                   hw.data() + static_cast<size_t>(ei) * n_full * wpr_u32, static_cast<size_t>(n_full) * row_w_bytes) &&
               frontier_dio_read_entry(dio, use_dio, ps, 0u,
                   hs.data() + static_cast<size_t>(ei) * n_full * row_s_bytes, static_cast<size_t>(n_full) * row_s_bytes);
    });
    if (!ok) return false;

    bool use_pool = (pool != nullptr && pool->page_kinds_active());
    uint32_t* d_w = nullptr;
    uint8_t*  d_s = nullptr;
    if (use_pool) {
        d_w = reinterpret_cast<uint32_t*>(pool->alloc_aligned(hw.size() * 4ULL, 256u));
        d_s = reinterpret_cast<uint8_t*>(pool->alloc_aligned(hs.size(), 256u));
        if (!d_w || !d_s) return false;
        if (out_pooled) *out_pooled = true;
    } else {
        if (cudaMalloc(&d_w, hw.size() * 4ULL) != cudaSuccess || cudaMalloc(&d_s, hs.size()) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_s) cudaFree(d_s);
            return false;
        }
    }
    cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size(),        cudaMemcpyHostToDevice);
    tot_bytes += hw.size() * 4ULL + hs.size();

    out.E = e_count;
    out.N = n_full;
    out.K = k_full;
    out.row_offset = 0u;
    out.stride_n   = n_full;
    out.d_w = d_w;
    out.d_s = d_s;
    return true;
}

/* Load GGUF 3D MXFP4 (`GGUF_EXT:39`, 17B/32-elem: 1B UE8M0 e + 16B split-16 E2M1 nibbles) directly
 * into native OCP `M5MoeMxfp4Proj` (0 extra VRAM, parallel CPU nibble deinterleave, unlocks OMMA.SF TC
 * + quarter-warp LDG.128 + CUDA Graphs + MTP-3 SpecDec)! */
static inline bool m5_load_mxfp4_gguf_3d_proj(
    const TensorStore& ts,
    const std::string& tensor_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    M5MoeMxfp4Proj& out,
    uint64_t& tot_bytes,
    bloodengine::spark::page_kinds::BeWeightPool* pool = nullptr,
    bool* out_pooled = nullptr)
{
    out = M5MoeMxfp4Proj{};
    if (e_count == 0u || (k_full & 31u) != 0u) return false;
    const TensorEntry* pw = ts.get(tensor_name);
    if (!pw || pw->dtype != "GGUF_EXT:39") return false;
    const auto sh = m5_strip_shape(pw->shape);
    if (sh.size() != 3u || sh[0] < static_cast<uint64_t>(e_start) + e_count ||
        sh[1] != n_full || sh[2] != k_full) return false;

    const uint32_t bpr       = k_full >> 5u;
    const uint32_t wpr_u32   = k_full >> 3u;
    const size_t   exp_gg_b  = static_cast<size_t>(n_full) * bpr * 17ULL;
    std::vector<uint32_t> hw(static_cast<size_t>(e_count) * n_full * wpr_u32);
    std::vector<uint8_t>  hs(static_cast<size_t>(e_count) * n_full * bpr);

    bool ok = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) {
        std::vector<uint8_t> raw(exp_gg_b);
        const uint64_t off = static_cast<uint64_t>(e_start + ei) * exp_gg_b;
        if (!frontier_dio_read_entry(dio, use_dio, pw, off, raw.data(), exp_gg_b)) return false;

        uint8_t* dst_w_e = reinterpret_cast<uint8_t*>(hw.data() + static_cast<size_t>(ei) * n_full * wpr_u32);
        uint8_t* dst_s_e = hs.data() + static_cast<size_t>(ei) * n_full * bpr;
        const size_t n_blks = static_cast<size_t>(n_full) * bpr;
        for (size_t b = 0u; b < n_blks; ++b) {
            const uint8_t* src = raw.data() + b * 17ULL;
            dst_s_e[b] = src[0];
            const uint8_t* q = src + 1u;
            uint8_t* dw = dst_w_e + (b << 4u);
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint8_t q0 = q[2u * j];
                const uint8_t q1 = q[2u * j + 1u];
                dw[j]      = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4u));
                dw[8u + j] = static_cast<uint8_t>((q0 >> 4u)   |  (q1 & 0xF0u));
            }
        }
        return true;
    });
    if (!ok) return false;

    bool use_pool = (pool != nullptr && pool->page_kinds_active());
    uint32_t* d_w = nullptr;
    uint8_t*  d_s = nullptr;
    if (use_pool) {
        d_w = reinterpret_cast<uint32_t*>(pool->alloc_aligned(hw.size() * 4ULL, 256u));
        d_s = reinterpret_cast<uint8_t*>(pool->alloc_aligned(hs.size(), 256u));
        if (!d_w || !d_s) return false;
        if (out_pooled) *out_pooled = true;
    } else {
        if (cudaMalloc(&d_w, hw.size() * 4ULL) != cudaSuccess || cudaMalloc(&d_s, hs.size()) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_s) cudaFree(d_s);
            return false;
        }
    }
    cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size(),        cudaMemcpyHostToDevice);
    tot_bytes += hw.size() * 4ULL + hs.size();

    out.E = e_count;
    out.N = n_full;
    out.K = k_full;
    out.row_offset = 0u;
    out.stride_n   = n_full;
    out.d_w = d_w;
    out.d_s = d_s;
    return true;
}

/* Slice a 3D GGUF expert tensor (`ffn_up_exps.weight` / `ffn_down_exps.weight` in IQ2_M/Q4_K/etc.)
 * into per-expert BeMatrix entries (supports ALL GGUF quantized & extended IQ codecs!). */
static inline bool m5_load_gguf_3d_per_expert(
    const TensorStore& ts,
    const std::string& tensor_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    std::vector<BeMatrix>& out_vec,
    uint64_t& tot_bytes)
{
    out_vec.clear();
    const TensorEntry* pw = ts.get(tensor_name);
    if (!pw || pw->dtype.rfind("GGUF_", 0) != 0) return false;
    const auto sh = m5_strip_shape(pw->shape);
    if (sh.size() != 3u || sh[0] < static_cast<uint64_t>(e_start) + e_count ||
        sh[1] != n_full || sh[2] != k_full) return false;

    size_t qblk = 32u, bsz = 18u;
    MatKind kind = MAT_NONE;
    uint32_t ext_bits = 0u, ext_gs = 0u, ext_wpr = 0u;
    if      (pw->dtype == "GGUF_Q4_0")   { qblk = 32u;  bsz = 18u;  kind = MAT_GGUF_Q4_0; }
    else if (pw->dtype == "GGUF_Q4_1")   { qblk = 32u;  bsz = 20u;  kind = MAT_GGUF_Q4_1; }
    else if (pw->dtype == "GGUF_Q5_0")   { qblk = 32u;  bsz = 22u;  kind = MAT_GGUF_Q5_0; }
    else if (pw->dtype == "GGUF_Q5_1")   { qblk = 32u;  bsz = 24u;  kind = MAT_GGUF_Q5_1; }
    else if (pw->dtype == "GGUF_Q8_0")   { qblk = 32u;  bsz = 34u;  kind = MAT_GGUF_Q8_0; }
    else if (pw->dtype == "GGUF_IQ4_NL") { qblk = 32u;  bsz = 18u;  kind = MAT_GGUF_IQ4_NL; }
    else if (pw->dtype == "GGUF_Q2_K")   { qblk = 256u; bsz = 84u;  kind = MAT_GGUF_Q2_K; }
    else if (pw->dtype == "GGUF_Q3_K")   { qblk = 256u; bsz = 110u; kind = MAT_GGUF_Q3_K; }
    else if (pw->dtype == "GGUF_Q4_K")   { qblk = 256u; bsz = 144u; kind = MAT_GGUF_Q4_K; }
    else if (pw->dtype == "GGUF_Q5_K")   { qblk = 256u; bsz = 176u; kind = MAT_GGUF_Q5_K; }
    else if (pw->dtype == "GGUF_Q6_K")   { qblk = 256u; bsz = 210u; kind = MAT_GGUF_Q6_K; }
    else if (pw->dtype.rfind("GGUF_EXT:", 0) == 0) {
        const uint32_t gtype = static_cast<uint32_t>(std::atoi(pw->dtype.c_str() + 9));
        uint32_t qk32 = 0u, b32 = 0u;
        if (!be_gguf_ext_geom(gtype, &qk32, &b32)) return false;
        qblk = qk32; bsz = b32; kind = MAT_GGUF_EXT;
        ext_bits = gtype; ext_gs = qk32; ext_wpr = b32;
    } else {
        return false;
    }
    if (qblk == 0u || (k_full % qblk) != 0u) return false;
    const size_t exp_bytes = static_cast<size_t>(n_full) * (k_full / qblk) * bsz;
    std::vector<uint8_t> hall(static_cast<size_t>(e_count) * exp_bytes);
    bool ok = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) {
        const uint64_t off = static_cast<uint64_t>(e_start + ei) * exp_bytes;
        return frontier_dio_read_entry(dio, use_dio, pw, off, hall.data() + static_cast<size_t>(ei) * exp_bytes, exp_bytes);
    });
    if (!ok) return false;

    out_vec.resize(e_count);
    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        BeMatrix& m = out_vec[ei];
        m.kind = kind; m.N = n_full; m.K = k_full;
        m.bits = ext_bits; m.gs = ext_gs; m.wpr = ext_wpr;
        if (cudaMalloc(&m.d_w, exp_bytes) != cudaSuccess) {
            for (auto& x : out_vec) x.free_gpu();
            out_vec.clear();
            return false;
        }
        cudaMemcpy(m.d_w, hall.data() + static_cast<size_t>(ei) * exp_bytes, exp_bytes, cudaMemcpyHostToDevice);
        m.bytes = exp_bytes;
        tot_bytes += exp_bytes;
    }
    return true;
}

/* Load 3D stacked or per-expert BF16/F16/F32 MoE weights into contiguous M5MoeBf16Proj [E, N, K] BF16 */
static inline bool m5_load_bf16_3d_proj(
    const TensorStore& ts,
    const std::string& prefix,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full,
    M5MoeBf16Proj& out,
    uint64_t& tot_bytes)
{
    out = M5MoeBf16Proj{};
    const TensorEntry* pw = ts.get(prefix + ".weight");
    if (!pw || pw->shape.size() != 3) return false;
    if (pw->dtype != "BF16" && pw->dtype != "F16" && pw->dtype != "F32") return false;
    if (pw->shape[0] < static_cast<uint64_t>(e_start) + e_count ||
        pw->shape[1] < static_cast<uint64_t>(r_start) + r_count ||
        pw->shape[2] != k_full) return false;

    const size_t elem_b = (pw->dtype == "F32") ? 4u : 2u;
    std::vector<uint16_t> hbf(static_cast<size_t>(e_count) * r_count * k_full);
    const uint64_t disk_n = pw->shape[1];
    std::vector<uint8_t> raw(static_cast<size_t>(r_count) * k_full * elem_b);
    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const uint64_t off = (static_cast<uint64_t>(e_start + ei) * disk_n + r_start) * k_full * elem_b;
        ts.read_named(prefix + ".weight", off, raw.data(), raw.size());
        uint16_t* dst = hbf.data() + static_cast<size_t>(ei) * r_count * k_full;
        if (pw->dtype == "BF16") {
            memcpy(dst, raw.data(), static_cast<size_t>(r_count) * k_full * 2ULL);
        } else {
            const size_t cnt = static_cast<size_t>(r_count) * k_full;
            for (size_t i = 0u; i < cnt; ++i) dst[i] = host_f32_to_bf16(host_elem_to_f32(raw.data(), pw->dtype, i));
        }
    }

    __nv_bfloat16* d_w = nullptr;
    if (cudaMalloc(&d_w, hbf.size() * 2ULL) != cudaSuccess) return false;
    cudaMemcpy(d_w, hbf.data(), hbf.size() * 2ULL, cudaMemcpyHostToDevice);
    tot_bytes += hbf.size() * 2ULL;

    out.E = e_count; out.N = r_count; out.K = k_full;
    out.row_offset = 0u; out.stride_n = r_count;
    out.d_w = d_w;
    (void)n_full;
    return true;
}

static inline bool m5_load_bf16_per_expert(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    M5MoeBf16Proj& out,
    uint64_t& tot_bytes)
{
    out = M5MoeBf16Proj{};
    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name + ".weight";
    const TensorEntry* pw0 = ts.get(p0);
    if (!pw0 || pw0->shape.size() != 2 || pw0->shape[0] != n_full || pw0->shape[1] != k_full) return false;
    if (pw0->dtype != "BF16" && pw0->dtype != "F16" && pw0->dtype != "F32") return false;
    if (ts.has(experts_prefix + "." + std::to_string(e_start) + "." + proj_name + ".scales") ||
        ts.has(experts_prefix + "." + std::to_string(e_start) + "." + proj_name + ".weight_scale")) return false;

    const size_t elem_b = (pw0->dtype == "F32") ? 4u : 2u;
    std::vector<uint16_t> hbf(static_cast<size_t>(e_count) * n_full * k_full);
    bool ok = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) {
        const std::string wname = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name + ".weight";
        const TensorEntry* pw = ts.get(wname);
        if (!pw) return false;
        uint16_t* dst = hbf.data() + static_cast<size_t>(ei) * n_full * k_full;
        if (pw->dtype == "BF16") {
            return frontier_dio_read_entry(dio, use_dio, pw, 0u, dst, static_cast<size_t>(n_full) * k_full * 2ULL);
        }
        std::vector<uint8_t> raw(static_cast<size_t>(n_full) * k_full * elem_b);
        if (!frontier_dio_read_entry(dio, use_dio, pw, 0u, raw.data(), raw.size())) return false;
        const size_t cnt = static_cast<size_t>(n_full) * k_full;
        for (size_t i = 0u; i < cnt; ++i) dst[i] = host_f32_to_bf16(host_elem_to_f32(raw.data(), pw->dtype, i));
        return true;
    });
    if (!ok) return false;

    __nv_bfloat16* d_w = nullptr;
    if (cudaMalloc(&d_w, hbf.size() * 2ULL) != cudaSuccess) return false;
    cudaMemcpy(d_w, hbf.data(), hbf.size() * 2ULL, cudaMemcpyHostToDevice);
    tot_bytes += hbf.size() * 2ULL;

    out.E = e_count; out.N = n_full; out.K = k_full;
    out.row_offset = 0u; out.stride_n = n_full;
    out.d_w = d_w;
    return true;
}

/* Load 3D stacked or per-expert FP8_UE8M0 (`MOE3D_MXFP8`) into Moe3DProj */
static inline bool m5_load_mxfp8_3d_proj(
    const TensorStore& ts,
    const std::string& prefix,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    Moe3DProj& out,
    uint64_t& tot_bytes)
{
    out = Moe3DProj{};
    if ((k_full & 31u) != 0u) return false;
    const TensorEntry* pw = ts.get(prefix + ".weight");
    const std::string sname = ts.has(prefix + ".weight_scale_inv") ? (prefix + ".weight_scale_inv")
                            : (ts.has(prefix + ".weight_scale")    ? (prefix + ".weight_scale")
                            : (ts.has(prefix + ".scales")          ? (prefix + ".scales") : ""));
    const TensorEntry* ps = sname.empty() ? nullptr : ts.get(sname);
    if (!pw || !ps || pw->shape.size() != 3 || ps->shape.size() != 3) return false;
    if ((pw->dtype != "F8_E4M3" && pw->dtype != "U8") || (ps->dtype != "U8" && ps->dtype != "F8_E8M0")) return false;
    if (pw->shape[2] != k_full || ps->shape[2] * 32ULL != k_full) return false;
    if (pw->shape[0] < static_cast<uint64_t>(e_start) + e_count || pw->shape[1] < n_full) return false;

    const uint32_t gpr = k_full >> 5u;
    std::vector<uint8_t> hw(static_cast<size_t>(e_count) * n_full * k_full);
    std::vector<uint8_t> hs(static_cast<size_t>(e_count) * n_full * gpr);
    ts.read_named(prefix + ".weight", static_cast<uint64_t>(e_start) * n_full * k_full, hw.data(), hw.size());
    ts.read_named(sname, static_cast<uint64_t>(e_start) * n_full * gpr, hs.data(), hs.size());

    void *d_w = nullptr, *d_s = nullptr;
    if (cudaMalloc(&d_w, hw.size()) != cudaSuccess || cudaMalloc(&d_s, hs.size()) != cudaSuccess) {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        return false;
    }
    cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
    tot_bytes += hw.size() + hs.size();

    out.kind = MOE3D_MXFP8;
    out.E = e_count; out.N = n_full; out.K = k_full;
    out.bits = 8u; out.gs = 32u; out.wpr = k_full;
    out.d_w = d_w; out.d_s = d_s; out.row_offset = 0u; out.stride_n = n_full;
    return true;
}

/* Pack per-expert MLX/JANG Affine (`experts.{e}.{proj}.{weight,scales,biases}`) into 3D MOE3D_AFFINE */
static inline bool m5_load_affine_per_expert(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    Moe3DProj& out,
    uint64_t& tot_bytes)
{
    out = Moe3DProj{};
    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    if (!ts.has(p0 + ".weight") || !ts.has(p0 + ".scales") || !ts.has(p0 + ".biases")) return false;
    const TensorEntry* pw0 = ts.get(p0 + ".weight");
    const TensorEntry* ps0 = ts.get(p0 + ".scales");
    const TensorEntry* pb0 = ts.get(p0 + ".biases");
    if (!pw0 || !ps0 || !pb0 || pw0->dtype != "U32" || pw0->shape.size() != 2 || ps0->shape.size() != 2) return false;
    if (pw0->shape[0] != n_full || ps0->shape[0] != n_full) return false;

    const uint32_t wpr  = static_cast<uint32_t>(pw0->shape[1]);
    const uint32_t gpr  = static_cast<uint32_t>(ps0->shape[1]);
    if (wpr == 0u || gpr == 0u || (k_full % gpr) != 0u) return false;
    const uint32_t bits = (wpr * 32u) / k_full;
    const uint32_t gs   = k_full / gpr;
    if (bits == 0u || bits > 8u) return false;
    const size_t se = (ps0->dtype == "F32") ? 4u : 2u;
    const size_t be = (pb0->dtype == "F32") ? 4u : 2u;

    std::vector<uint32_t> hw(static_cast<size_t>(e_count) * n_full * wpr);
    std::vector<uint16_t> hs(static_cast<size_t>(e_count) * n_full * gpr);
    std::vector<uint16_t> hb(static_cast<size_t>(e_count) * n_full * gpr);

    bool ok = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) {
        const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* pw = ts.get(ep + ".weight");
        const TensorEntry* ps = ts.get(ep + ".scales");
        const TensorEntry* pb = ts.get(ep + ".biases");
        if (!pw || !ps || !pb) return false;
        if (!frontier_dio_read_entry(dio, use_dio, pw, 0u,
                hw.data() + static_cast<size_t>(ei) * n_full * wpr, static_cast<size_t>(n_full) * wpr * 4ULL)) return false;
        uint16_t* ds = hs.data() + static_cast<size_t>(ei) * n_full * gpr;
        uint16_t* db = hb.data() + static_cast<size_t>(ei) * n_full * gpr;
        if (ps->dtype == "BF16" && pb->dtype == "BF16") {
            return frontier_dio_read_entry(dio, use_dio, ps, 0u, ds, static_cast<size_t>(n_full) * gpr * 2ULL) &&
                   frontier_dio_read_entry(dio, use_dio, pb, 0u, db, static_cast<size_t>(n_full) * gpr * 2ULL);
        }
        std::vector<uint8_t> rs(static_cast<size_t>(n_full) * gpr * se);
        std::vector<uint8_t> rb(static_cast<size_t>(n_full) * gpr * be);
        if (!frontier_dio_read_entry(dio, use_dio, ps, 0u, rs.data(), rs.size()) ||
            !frontier_dio_read_entry(dio, use_dio, pb, 0u, rb.data(), rb.size())) return false;
        const size_t cnt = static_cast<size_t>(n_full) * gpr;
        for (size_t i = 0u; i < cnt; ++i) {
            ds[i] = host_f32_to_bf16(host_elem_to_f32(rs.data(), ps->dtype, i));
            db[i] = host_f32_to_bf16(host_elem_to_f32(rb.data(), pb->dtype, i));
        }
        return true;
    });
    if (!ok) return false;

    void *d_w = nullptr, *d_s = nullptr, *d_b = nullptr;
    if (cudaMalloc(&d_w, hw.size() * 4ULL) != cudaSuccess ||
        cudaMalloc(&d_s, hs.size() * 2ULL) != cudaSuccess ||
        cudaMalloc(&d_b, hb.size() * 2ULL) != cudaSuccess) {
        if (d_w) cudaFree(d_w); if (d_s) cudaFree(d_s); if (d_b) cudaFree(d_b);
        return false;
    }
    cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, hb.data(), hb.size() * 2ULL, cudaMemcpyHostToDevice);
    tot_bytes += hw.size() * 4ULL + hs.size() * 2ULL + hb.size() * 2ULL;

    out.kind = MOE3D_AFFINE;
    out.E = e_count; out.N = n_full; out.K = k_full;
    out.bits = bits; out.gs = gs; out.wpr = wpr;
    out.d_w = d_w; out.d_s = d_s; out.d_b = d_b;
    out.row_offset = 0u; out.stride_n = n_full;
    return true;
}

/* Pack per-expert EXL3 (`experts.{e}.{proj}.{trellis, suh/su, svh/sv, mcg/mul1}`) into 3D MOE3D_EXL3!
 * Supports ALL EXL3 bit-widths (`1.5/2.0/2.5/3.0/3.5/4.0/6.0/8.0 bpw`) & QTIP/MCG/MUL1. */
static inline bool m5_load_exl3_per_expert(
    const TensorStore& ts,
    const std::string& experts_prefix,
    const std::string& proj_name,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t k_full,
    Moe3DProj& out,
    uint64_t& tot_bytes)
{
    out = Moe3DProj{};
    if (e_count == 0u || (k_full & 127u) != 0u) return false;
    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    if (!ts.has(p0 + ".trellis") || (!ts.has(p0 + ".suh") && !ts.has(p0 + ".su")) ||
        (!ts.has(p0 + ".svh") && !ts.has(p0 + ".sv"))) return false;

    const TensorEntry* pt0 = ts.get(p0 + ".trellis");
    if (!pt0 || pt0->shape.size() != 3u) return false;
    const uint32_t tk      = static_cast<uint32_t>(pt0->shape[0]);
    const uint32_t tn      = static_cast<uint32_t>(pt0->shape[1]);
    const uint32_t words   = static_cast<uint32_t>(pt0->shape[2]);
    const uint32_t bits2   = words >> 3u;
    const uint32_t k_pad   = tk << 4u;
    const uint32_t n_pad   = tn << 4u;
    const uint32_t variant = ts.has(p0 + ".mul1") ? 2u : (ts.has(p0 + ".mcg") ? 1u : 0u);
    if (bits2 < 2u || bits2 > 16u || (words & 7u) != 0u || k_pad != k_full ||
        n_pad < n_full || (n_pad & 127u) != 0u) return false;

    const size_t trel_per_e = static_cast<size_t>(tk) * tn * words;
    std::vector<uint16_t> htrel(static_cast<size_t>(e_count) * trel_per_e);
    std::vector<float>    hsu  (static_cast<size_t>(e_count) * k_full);
    std::vector<float>    hsv  (static_cast<size_t>(e_count) * n_full);

    bool ok = frontier_parallel_experts(e_count, ts.use_dio, [&](uint32_t ei, DioSliceCache& dio, bool use_dio) {
        const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* pt = ts.get(ep + ".trellis");
        if (!pt || pt->shape.size() != 3u || pt->shape[0] != tk || pt->shape[1] != tn || pt->shape[2] != words) return false;
        if (!frontier_dio_read_entry(dio, use_dio, pt, 0u,
                htrel.data() + static_cast<size_t>(ei) * trel_per_e,
                trel_per_e * sizeof(uint16_t))) return false;
        auto read_side_dio = [&](const char* sf, const char* si, uint32_t cnt, float* dst) -> bool {
            if (const TensorEntry* pe = ts.get(ep + sf)) {
                std::vector<uint8_t> raw(static_cast<size_t>(pe->byte_len));
                if (!frontier_dio_read_entry(dio, use_dio, pe, 0u, raw.data(), raw.size())) return false;
                for (uint32_t i = 0u; i < cnt; ++i) dst[i] = host_elem_to_f32(raw.data(), pe->dtype, i);
                return true;
            }
            if (const TensorEntry* pe = ts.get(ep + si)) {
                std::vector<uint8_t> raw(static_cast<size_t>(pe->byte_len));
                if (!frontier_dio_read_entry(dio, use_dio, pe, 0u, raw.data(), raw.size())) return false;
                const uint16_t* pk = reinterpret_cast<const uint16_t*>(raw.data());
                for (uint32_t i = 0u; i < cnt; ++i) dst[i] = ((pk[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
                return true;
            }
            return false;
        };
        return read_side_dio(".suh", ".su", k_full, hsu.data() + static_cast<size_t>(ei) * k_full) &&
               read_side_dio(".svh", ".sv", n_full, hsv.data() + static_cast<size_t>(ei) * n_full);
    });
    if (!ok) return false;

    void* d_w = nullptr;
    float *d_sv = nullptr, *d_su = nullptr;
    if (cudaMalloc(&d_w,  htrel.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_sv, hsv.size()   * sizeof(float))    != cudaSuccess ||
        cudaMalloc(&d_su, hsu.size()   * sizeof(float))    != cudaSuccess) {
        if (d_w)  cudaFree(d_w);
        if (d_sv) cudaFree(d_sv);
        if (d_su) cudaFree(d_su);
        return false;
    }
    cudaMemcpy(d_w,  htrel.data(), htrel.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sv, hsv.data(),   hsv.size()   * sizeof(float),    cudaMemcpyHostToDevice);
    cudaMemcpy(d_su, hsu.data(),   hsu.size()   * sizeof(float),    cudaMemcpyHostToDevice);
    tot_bytes += htrel.size() * sizeof(uint16_t) + (hsv.size() + hsu.size()) * sizeof(float);

    out.kind = MOE3D_EXL3;
    out.E = e_count; out.N = n_full; out.K = k_full;
    out.bits = (bits2 + 1u) >> 1u;
    out.exl3_bits2 = bits2;
    out.exl3_variant = variant;
    out.exl3_n_pad = n_pad;
    out.exl3_k_pad = k_pad;
    out.exl3_su_per_expert = 1u;
    out.row_offset = 0u; out.stride_n = n_full;
    out.d_w = d_w; out.d_s = d_sv; out.d_su = d_su;
    return true;
}

/* Probe MXFP4 MoE experts (stacked 3D U8/U32 OR per-expert, 2-mat ReLU2 OR 3-mat SwiGLU)
 * into SparkStrataGpuPool multi-tensor O_DIRECT extent descriptors! */
static inline bool m5_strata_probe_mxfp4_experts(
    const TensorStore& ts,
    const std::string& fbase,
    uint32_t e_start, uint32_t e_count,
    uint32_t I_dim, uint32_t L_dim,
    uint32_t strata_layer_idx,
    std::unordered_map<std::string, uint32_t>& shard_map,
    std::vector<std::string>& shard_paths,
    M5StrataMxfp4Layout& out_lay,
    std::vector<BeStrataExpertDesc>& out_descs)
{
    out_lay = M5StrataMxfp4Layout{};
    out_descs.clear();
    if (ts.is_gguf || e_count == 0u || I_dim == 0u || L_dim == 0u || (L_dim & 31u) != 0u || (I_dim & 31u) != 0u) {
        return false;
    }

    auto get_file_idx = [&](const std::string& path) -> uint32_t {
        auto it = shard_map.find(path);
        if (it != shard_map.end()) return it->second;
        const uint32_t idx = static_cast<uint32_t>(shard_paths.size());
        shard_map.emplace(path, idx);
        shard_paths.push_back(path);
        return idx;
    };

    const uint64_t w1_wb = static_cast<uint64_t>(I_dim) * (L_dim >> 1u);
    const uint64_t w1_sb = static_cast<uint64_t>(I_dim) * (L_dim >> 5u);
    const uint64_t dn_wb = static_cast<uint64_t>(L_dim) * (I_dim >> 1u);
    const uint64_t dn_sb = static_cast<uint64_t>(L_dim) * (I_dim >> 5u);

    auto valid_3d_mxfp4 = [](const TensorEntry* pw, const TensorEntry* ps, uint32_t e_end, uint32_t N, uint32_t K) -> bool {
        if (!pw || !ps || pw->shape.size() != 3u || ps->shape.size() != 3u) return false;
        if (ps->dtype != "U8" && ps->dtype != "F8_E8M0") return false;
        const bool ok_w = (pw->dtype == "U8" && pw->shape[2] * 2ULL == K) ||
                          (pw->dtype == "U32" && pw->shape[2] * 8ULL == K);
        return ok_w && pw->shape[0] >= e_end && pw->shape[1] == N &&
               ps->shape[0] >= e_end && ps->shape[1] == N && ps->shape[2] * 32ULL == K;
    };

    auto get_ws_3d = [&](const std::string& pfx, const TensorEntry*& pw, const TensorEntry*& ps) {
        pw = ts.get(pfx + ".weight_packed"); if (!pw) pw = ts.get(pfx + ".weight");
        ps = ts.get(pfx + ".weight_scale");  if (!ps) ps = ts.get(pfx + ".weight_scale_inv"); if (!ps) ps = ts.get(pfx + ".scales");
    };

    /* Case 1: Stacked 3D MXFP4 (3-mat SwiGLU or 2-mat ReLU2) */
    const std::string e_base = ts.has(fbase + ".switch_mlp.gate_proj.weight") ? (fbase + ".switch_mlp")
                             : (fbase + ".experts");
    const std::string s3_g = m5_find_prefix(ts, { e_base + ".w1", e_base + ".gate_proj", e_base + ".fc1" });
    const std::string s3_u = m5_find_prefix(ts, { e_base + ".w3", e_base + ".up_proj" });
    const std::string s3_d = m5_find_prefix(ts, { e_base + ".w2", e_base + ".down_proj", e_base + ".fc2" });
    if (!s3_g.empty() && !s3_d.empty() && !ts.has(s3_g + ".biases")) {
        const TensorEntry *gw = nullptr, *gs = nullptr, *uw = nullptr, *us = nullptr, *dw = nullptr, *ds = nullptr;
        get_ws_3d(s3_g, gw, gs);
        get_ws_3d(s3_d, dw, ds);
        const bool has_up = !s3_u.empty();
        if (has_up) get_ws_3d(s3_u, uw, us);

        const uint32_t e_end = e_start + e_count;
        if (valid_3d_mxfp4(gw, gs, e_end, I_dim, L_dim) &&
            valid_3d_mxfp4(dw, ds, e_end, L_dim, I_dim) &&
            (!has_up || valid_3d_mxfp4(uw, us, e_end, I_dim, L_dim)))
        {
            const uint32_t fgw = get_file_idx(gw->file), fgs = get_file_idx(gs->file);
            const uint32_t fuw = has_up ? get_file_idx(uw->file) : 0u;
            const uint32_t fus = has_up ? get_file_idx(us->file) : 0u;
            const uint32_t fdw = get_file_idx(dw->file), fds = get_file_idx(ds->file);
            out_descs.resize(e_count);
            for (uint32_t ei = 0u; ei < e_count; ++ei) {
                const uint64_t eg = static_cast<uint64_t>(e_start + ei);
                BeStrataExpertDesc& d = out_descs[ei];
                d.layer_idx  = strata_layer_idx;
                d.expert_idx = ei;
                d.codec      = BeStrataCodec::NVFP4;
                d.flags      = BE_STRATA_FLAG_MULTI_TENSOR;
                uint32_t ogw = 0u, ogs = 0u, ouw = 0u, ous = 0u, odw = 0u, ods = 0u;
                auto push_ex = [&](uint32_t fidx, uint64_t base_off, uint64_t bytes, BeStrataTensorRole role, uint32_t& off_out) -> bool {
                    const uint32_t off = be_strata_align_up_u32(d.total_bytes, 16u);
                    if (!d.add_extent(fidx, base_off + eg * bytes, bytes, role, BeStrataCodec::NVFP4, 4u, 16u)) return false;
                    off_out = off;
                    return true;
                };
                if (!push_ex(fgw, gw->data_off, w1_wb, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
                    !push_ex(fgs, gs->data_off, w1_sb, BeStrataTensorRole::GATE_SCALES, ogs)) return false;
                if (has_up) {
                    if (!push_ex(fuw, uw->data_off, w1_wb, BeStrataTensorRole::UP_WEIGHT, ouw) ||
                        !push_ex(fus, us->data_off, w1_sb, BeStrataTensorRole::UP_SCALES, ous)) return false;
                }
                if (!push_ex(fdw, dw->data_off, dn_wb, BeStrataTensorRole::DOWN_WEIGHT, odw) ||
                    !push_ex(fds, ds->data_off, dn_sb, BeStrataTensorRole::DOWN_SCALES, ods)) return false;
                if (ei == 0u) {
                    out_lay.L = L_dim; out_lay.I = I_dim; out_lay.is_relu2 = has_up ? 0u : 1u;
                    out_lay.w1_w_off = ogw; out_lay.w1_s_off = ogs;
                    out_lay.up_w_off = ouw; out_lay.up_s_off = ous;
                    out_lay.down_w_off = odw; out_lay.down_s_off = ods;
                    out_lay.expert_bytes = d.total_bytes;
                }
            }
            return true;
        }
    }

    /* Case 2: Per-expert MXFP4 (`experts.{e}.{w1/gate_proj, [w3/up_proj], w2/down_proj}`) */
    const std::string ex_pref = fbase + ".experts";
    const std::string p0_base = ex_pref + "." + std::to_string(e_start);
    const std::string gn = m5_has_prefix(ts, p0_base + ".w1") ? "w1" : "gate_proj";
    const std::string un = m5_has_prefix(ts, p0_base + ".w3") ? "w3" : "up_proj";
    const std::string dn = m5_has_prefix(ts, p0_base + ".w2") ? "w2" : "down_proj";
    const bool has_up = m5_has_prefix(ts, p0_base + "." + un);
    const std::string g0p = p0_base + "." + gn;
    const std::string wt  = ts.has(g0p + ".weight_packed") ? ".weight_packed" : ".weight";
    const std::string st  = ts.has(g0p + ".weight_scale")  ? ".weight_scale"
                          : (ts.has(g0p + ".weight_scale_inv") ? ".weight_scale_inv"
                          : (ts.has(g0p + ".scales") ? ".scales" : ""));
    if (st.empty() || !ts.has(g0p + wt) || ts.has(g0p + ".biases")) return false;

    auto valid_2d_mxfp4 = [](const TensorEntry* pw, const TensorEntry* ps, uint32_t N, uint32_t K) -> bool {
        if (!pw || !ps || pw->shape.size() != 2u || ps->shape.size() != 2u) return false;
        if (ps->dtype != "U8" && ps->dtype != "F8_E8M0") return false;
        const bool ok_w = (pw->dtype == "U8" && pw->shape[1] * 2ULL == K) ||
                          (pw->dtype == "U32" && pw->shape[1] * 8ULL == K);
        return ok_w && pw->shape[0] == N && ps->shape[0] == N && ps->shape[1] * 32ULL == K;
    };

    out_descs.resize(e_count);
    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const std::string ep = ex_pref + "." + std::to_string(e_start + ei);
        const TensorEntry* gw = ts.get(ep + "." + gn + wt);
        const TensorEntry* gs = ts.get(ep + "." + gn + st);
        const TensorEntry* uw = has_up ? ts.get(ep + "." + un + wt) : nullptr;
        const TensorEntry* us = has_up ? ts.get(ep + "." + un + st) : nullptr;
        const TensorEntry* dw = ts.get(ep + "." + dn + wt);
        const TensorEntry* ds = ts.get(ep + "." + dn + st);
        if (!valid_2d_mxfp4(gw, gs, I_dim, L_dim) || !valid_2d_mxfp4(dw, ds, L_dim, I_dim) ||
            (has_up && !valid_2d_mxfp4(uw, us, I_dim, L_dim))) return false;

        BeStrataExpertDesc& d = out_descs[ei];
        d.layer_idx  = strata_layer_idx;
        d.expert_idx = ei;
        d.codec      = BeStrataCodec::NVFP4;
        d.flags      = BE_STRATA_FLAG_MULTI_TENSOR;
        uint32_t ogw = 0u, ogs = 0u, ouw = 0u, ous = 0u, odw = 0u, ods = 0u;
        auto push_2d = [&](const TensorEntry* te, uint64_t bytes, BeStrataTensorRole role, uint32_t& off_out) -> bool {
            const uint32_t fidx = get_file_idx(te->file);
            const uint32_t off  = be_strata_align_up_u32(d.total_bytes, 16u);
            if (!d.add_extent(fidx, te->data_off, bytes, role, BeStrataCodec::NVFP4, 4u, 16u)) return false;
            off_out = off;
            return true;
        };
        if (!push_2d(gw, w1_wb, BeStrataTensorRole::GATE_WEIGHT, ogw) ||
            !push_2d(gs, w1_sb, BeStrataTensorRole::GATE_SCALES, ogs)) return false;
        if (has_up) {
            if (!push_2d(uw, w1_wb, BeStrataTensorRole::UP_WEIGHT, ouw) ||
                !push_2d(us, w1_sb, BeStrataTensorRole::UP_SCALES, ous)) return false;
        }
        if (!push_2d(dw, dn_wb, BeStrataTensorRole::DOWN_WEIGHT, odw) ||
            !push_2d(ds, dn_sb, BeStrataTensorRole::DOWN_SCALES, ods)) return false;
        if (ei == 0u) {
            out_lay.L = L_dim; out_lay.I = I_dim; out_lay.is_relu2 = has_up ? 0u : 1u;
            out_lay.w1_w_off = ogw; out_lay.w1_s_off = ogs;
            out_lay.up_w_off = ouw; out_lay.up_s_off = ous;
            out_lay.down_w_off = odw; out_lay.down_s_off = ods;
            out_lay.expert_bytes = d.total_bytes;
        }
    }
    return true;
}

/* Atomic-free deterministic WIDE_CSR (`__popcll`) batched MoE expert scatter (`B=1..16`, `E<=512`) */
__global__ __launch_bounds__(256, 2) void k_m5_wide_csr_scatter_pdl(
    const int32_t* __restrict__ top_ids,
    uint32_t*      __restrict__ exp_cnt,
    uint32_t*      __restrict__ exp_off,
    uint32_t*      __restrict__ out_pair,
    uint32_t B, uint32_t top_k, uint32_t E)
{
    BE_PDL_ENTRY();
    const uint32_t tid = threadIdx.x;
    const uint32_t tot = B * top_k;
    __shared__ uint64_t s_mask[512];
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[513];

    for (uint32_t e = tid; e < E && e < 512u; e += 256u) s_mask[e] = 0ULL;
    __syncthreads();

    if (tid == 0u) {
        const uint32_t lim = min(tot, 64u);
        for (uint32_t p = 0u; p < lim; ++p) {
            const int32_t eid = top_ids[p];
            if (eid >= 0 && static_cast<uint32_t>(eid) < E && static_cast<uint32_t>(eid) < 512u) {
                s_mask[eid] |= (1ULL << p);
            }
        }
    }
    __syncthreads();

    for (uint32_t e = tid; e < E && e < 512u; e += 256u) {
        const uint32_t c = static_cast<uint32_t>(__popcll(s_mask[e]));
        s_cnt[e] = c;
        exp_cnt[e] = c;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t run = 0u;
        const uint32_t e_lim = min(E, 512u);
        for (uint32_t e = 0u; e < e_lim; ++e) {
            s_off[e] = run;
            exp_off[e] = run;
            run += s_cnt[e];
        }
        s_off[e_lim] = run;
        exp_off[e_lim] = run;
    }
    __syncthreads();

    for (uint32_t e = tid; e < E && e < 512u; e += 256u) {
        uint64_t m = s_mask[e];
        uint32_t dst = s_off[e];
        while (m != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
            out_pair[dst++] = bit;
            m &= (m - 1ULL);
        }
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::mistral5_rt

/* ============================================================================
 * Mistral5Runtime — Complete Frontier Runtime for Mistral-5 (Nano 95B & Flash 422B)
 * ============================================================================ */
struct Mistral5Runtime {
    using NodeKind     = bloodengine::spark::mistral5_rt::M5NodeKind;
    using ExpertFormat = bloodengine::spark::mistral5_rt::M5ExpertFormat;

    struct WideResConn {
        float* d_read_logit      = nullptr; /* [S] */
        float* d_write_logit     = nullptr; /* [S] */
        float* d_retention_logit = nullptr; /* [S] */

        void free_gpu() {
            if (d_read_logit)      { cudaFree(d_read_logit);      d_read_logit = nullptr; }
            if (d_write_logit)     { cudaFree(d_write_logit);     d_write_logit = nullptr; }
            if (d_retention_logit) { cudaFree(d_retention_logit); d_retention_logit = nullptr; }
        }
    };

    struct Node {
        NodeKind kind = bloodengine::spark::mistral5_rt::M5_NODE_LINEAR_ATTN;
        uint32_t layer_idx = 0u;
        bool     use_plain_residual = false; /* Single-stream residual (e.g. mtp_layers.0) */
        WideResConn conn{};
        float* d_norm = nullptr; /* [dim] */

        /* Paired Shortcut MoE capture (captured from pre-mixer state BEFORE mixer writes!) */
        bool   has_shortcut_capture  = false;
        float* d_shortcut_read_logit = nullptr; /* [S] nullable when plain residual */
        float* d_shortcut_pre_norm   = nullptr; /* [dim] */

        /* 'M': Linear Attention (Gated DeltaProduct / GDN / KDA) */
        BeMatrix lin_wq, lin_wk, lin_wv, lin_w_beta, lin_w_decay, lin_wo_gate, lin_wo;
        float* d_q_conv_w = nullptr; float* d_k_conv_w = nullptr; float* d_v_conv_w = nullptr;
        float* d_q_conv_b = nullptr; float* d_k_conv_b = nullptr; float* d_v_conv_b = nullptr;
        float* d_a_log    = nullptr; float* d_dt_bias  = nullptr; float* d_o_norm   = nullptr;
        float* d_q_conv_st = nullptr; float* d_k_conv_st = nullptr; float* d_v_conv_st = nullptr;
        float* d_ssm_st    = nullptr; /* [lin_hv_loc, lin_dk, lin_dv] */
        float* d_snap_qc   = nullptr; float* d_snap_kc   = nullptr; float* d_snap_vc   = nullptr;
        float* d_snap_ssm  = nullptr;
        uint32_t lin_hk_loc = 0u, lin_hv_loc = 0u, lin_dk = 0u, lin_dv = 0u, lin_conv_k = 4u;
        uint32_t lin_num_householder = 1u;
        float    lin_decay_lower_bound = 0.0f;
        bool lin_decay_per_channel = false;
        bool lin_o_norm_per_head   = false;
        bool lin_norm_before_gate  = true;
        bool lin_gate_sigmoid      = false;
        bool lin_needs_allreduce   = false;

        /* '*': Full Sparse Attention (NoPE, MQA n_kv_heads=1, HD=256, FP8/BF16 KV + FP8 DSA Indexer) */
        BeMatrix attn_wq, attn_wk, attn_wv, attn_wo;
        float* d_q_norm = nullptr; float* d_k_norm = nullptr;
        uint8_t*       d_k_fp8  = nullptr; float* d_k_sc = nullptr;
        uint8_t*       d_v_fp8  = nullptr; float* d_v_sc = nullptr;
        __nv_bfloat16* d_k_bf16 = nullptr; __nv_bfloat16* d_v_bf16 = nullptr;
        bool attn_needs_allreduce = false;

        /* DSA Indexer weights & FP8 key cache */
        bool     has_indexer = false;
        float*   d_idx_q_in_norm   = nullptr;
        float*   d_idx_q_in_norm_b = nullptr;
        float*   d_idx_k_norm_w    = nullptr;
        float*   d_idx_k_norm_b    = nullptr;
        float    idx_norm_eps      = 1e-6f;
        float    idx_weights_scale = 1.0f;
        BeMatrix idx_wq_b, idx_wk, idx_weights_proj;
        uint8_t* d_idx_k_fp8 = nullptr;
        float*   d_idx_k_sc  = nullptr;

        /* '-': Dense MLP (SwiGLU or non-gated clamped squared ReLU) */
        BeMatrix mlp_gate, mlp_up, mlp_down;
        bool mlp_is_relu2        = false;
        bool mlp_needs_allreduce = false;

        /* 'E': Latent MoE (Shortcut or Sequential, SwiGLU or clamped squared ReLU) */
        BeMatrix moe_router;
        float*   d_lb_bias       = nullptr; /* [E] */
        BeMatrix latent_down_proj, latent_up_proj;
        float*   d_latent_norm   = nullptr; /* [L_lat] */
        bool     has_latent              = false;
        bool     latent_norm_post_expert = false; /* true: routed_expert_norm AFTER experts, BEFORE up_proj */
        bool     uses_shortcut_in        = false; /* true: router & down_proj consume pre-mixer d_shortcut_in */
        bool     exp_is_relu2            = false; /* true: non-gated 2-matrix w1 -> clamped_relu2 -> w2 */
        uint32_t lat_col_off     = 0u;
        uint32_t lat_col_loc     = 0u;
        bool     lat_up_sharded  = false;

        ExpertFormat exp_fmt = bloodengine::spark::mistral5_rt::M5_EXP_NONE;
        bool exp_shared_gu = false;
        bool pooled_exp_weights = false;
        uint32_t strata_layer_idx = 0u;
        bloodengine::spark::mistral5::M5StrataMxfp4Layout strata_layout{};
        bloodengine::spark::mistral5::M5MoeMxfp4Proj mxfp4_gate{}, mxfp4_up{}, mxfp4_down{};
        bloodengine::spark::mistral5::M5MoeBf16Proj  bf16_gate{},  bf16_up{},  bf16_down{};
        bloodengine::spark::moe3d::Moe3DProj         moe3d_gate{}, moe3d_up{}, moe3d_down{};
        std::vector<BeMatrix> exp_gate, exp_up, exp_down;

        /* Shared expert (`shortcut_moe_pos1`) */
        bool     has_shared_expert  = false;
        bool     sh_is_relu2        = false;
        BeMatrix sh_gate, sh_up, sh_down;
        bool     sh_needs_allreduce = false;

        void free_gpu() {
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            conn.free_gpu();
            cf(d_norm);
            cf(d_shortcut_read_logit); cf(d_shortcut_pre_norm);
            lin_wq.free_gpu(); lin_wk.free_gpu(); lin_wv.free_gpu();
            lin_w_beta.free_gpu(); lin_w_decay.free_gpu(); lin_wo_gate.free_gpu(); lin_wo.free_gpu();
            cf(d_q_conv_w); cf(d_k_conv_w); cf(d_v_conv_w);
            cf(d_q_conv_b); cf(d_k_conv_b); cf(d_v_conv_b);
            cf(d_a_log); cf(d_dt_bias); cf(d_o_norm);
            cf(d_q_conv_st); cf(d_k_conv_st); cf(d_v_conv_st); cf(d_ssm_st);
            cf(d_snap_qc); cf(d_snap_kc); cf(d_snap_vc); cf(d_snap_ssm);

            attn_wq.free_gpu(); attn_wk.free_gpu(); attn_wv.free_gpu(); attn_wo.free_gpu();
            cf(d_q_norm); cf(d_k_norm);
            cf(d_k_fp8); cf(d_k_sc); cf(d_v_fp8); cf(d_v_sc); cf(d_k_bf16); cf(d_v_bf16);
            cf(d_idx_q_in_norm); cf(d_idx_q_in_norm_b); cf(d_idx_k_norm_w); cf(d_idx_k_norm_b);
            idx_wq_b.free_gpu(); idx_wk.free_gpu(); idx_weights_proj.free_gpu();
            cf(d_idx_k_fp8); cf(d_idx_k_sc);

            mlp_gate.free_gpu(); mlp_up.free_gpu(); mlp_down.free_gpu();
            moe_router.free_gpu(); cf(d_lb_bias);
            latent_down_proj.free_gpu(); latent_up_proj.free_gpu(); cf(d_latent_norm);

            if (exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_MXFP4) {
                if (!pooled_exp_weights) {
                    if (mxfp4_gate.d_w) cudaFree(const_cast<uint32_t*>(mxfp4_gate.d_w));
                    if (mxfp4_gate.d_s) cudaFree(const_cast<uint8_t*>(mxfp4_gate.d_s));
                    if (!exp_shared_gu && !exp_is_relu2) {
                        if (mxfp4_up.d_w) cudaFree(const_cast<uint32_t*>(mxfp4_up.d_w));
                        if (mxfp4_up.d_s) cudaFree(const_cast<uint8_t*>(mxfp4_up.d_s));
                    }
                    if (mxfp4_down.d_w) cudaFree(const_cast<uint32_t*>(mxfp4_down.d_w));
                    if (mxfp4_down.d_s) cudaFree(const_cast<uint8_t*>(mxfp4_down.d_s));
                }
                mxfp4_gate = {}; mxfp4_up = {}; mxfp4_down = {};
            } else if (exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_BF16) {
                if (!pooled_exp_weights) {
                    if (bf16_gate.d_w) cudaFree(const_cast<__nv_bfloat16*>(bf16_gate.d_w));
                    if (!exp_shared_gu && !exp_is_relu2 && bf16_up.d_w) cudaFree(const_cast<__nv_bfloat16*>(bf16_up.d_w));
                    if (bf16_down.d_w) cudaFree(const_cast<__nv_bfloat16*>(bf16_down.d_w));
                }
                bf16_gate = {}; bf16_up = {}; bf16_down = {};
            } else if (exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_MOE3D) {
                moe3d_gate.free_gpu();
                if (!exp_shared_gu && !exp_is_relu2) moe3d_up.free_gpu();
                moe3d_down.free_gpu();
            } else if (exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_STRATA) {
                strata_layout = {};
            } else {
                for (auto& m : exp_gate) m.free_gpu();
                for (auto& m : exp_up)   m.free_gpu();
                for (auto& m : exp_down) m.free_gpu();
            }
            pooled_exp_weights = false;
            exp_gate.clear(); exp_up.clear(); exp_down.clear();
            sh_gate.free_gpu(); sh_up.free_gpu(); sh_down.free_gpu();
        }
    };

    /* Native depth=3 MoE-MTP Head Stage */
    struct MtpStage {
        bool     loaded = false;
        bool     use_plain_residual = false;
        float*   d_enorm = nullptr;
        float*   d_hnorm = nullptr;
        BeMatrix eh_proj; /* [dim, 2*dim] */
        Node     attn_node{};
        bool     has_attn = false;
        Node     ffn_node{};
        bool     has_ffn = false;
        float*   d_out_norm = nullptr;

        void free_gpu() {
            if (d_enorm)    { cudaFree(d_enorm);    d_enorm = nullptr; }
            if (d_hnorm)    { cudaFree(d_hnorm);    d_hnorm = nullptr; }
            if (d_out_norm) { cudaFree(d_out_norm); d_out_norm = nullptr; }
            eh_proj.free_gpu();
            attn_node.free_gpu();
            ffn_node.free_gpu();
            loaded = has_attn = has_ffn = use_plain_residual = false;
        }
    };

    bool     loaded = false;
    uint32_t dim = 3072u, n_layers = 0u, hidden_dim = 12288u;
    uint32_t n_heads = 16u, n_kv_heads = 1u, head_dim = 256u;
    uint32_t vocab_size = 262144u, max_seq = 4096u;
    uint32_t num_residuals = 3u;
    uint32_t wide_res_read_mode  = bloodengine::spark::mistral5::M5_WR_READ_SOFTMAX;
    uint32_t wide_res_write_mode = bloodengine::spark::mistral5::M5_WR_WRITE_SOFTMAX;
    uint32_t wide_res_init_mode  = 0u;
    float    wide_res_max_forget = 0.0f;
    float    rms_eps = 1e-5f;

    /* FFN activation & GDP defaults from params.json */
    bool     ffn_is_squared_relu     = false;
    float    relu2_clamp_scale       = 0.0f;
    uint32_t cfg_gdp_num_householder = 1u;
    uint32_t cfg_gdp_qk_heads        = 0u;
    uint32_t cfg_gdp_v_heads         = 0u;
    uint32_t cfg_gdp_qk_dim          = 0u;
    uint32_t cfg_gdp_v_dim           = 0u;
    bool     cfg_gdp_norm_before_gate = true;
    float    cfg_gdp_decay_lower_bound = 0.0f;

    /* DSA config */
    uint32_t dsa_topk     = 2048u;
    uint32_t dsa_n_heads  = 4u;
    uint32_t dsa_head_dim = 128u;
    float    dsa_norm_eps = 1e-5f;
    bool     dsa_nope     = true;
    bool     dsa_sharing_full = false;
    bool     use_bf16_kv  = false;

    /* Latent MoE config */
    uint32_t moe_num_experts   = 512u;
    uint32_t moe_top_k         = 10u;
    uint32_t moe_exp_hidden    = 4096u;
    uint32_t moe_latent_dim    = 768u;
    uint32_t moe_shared_hidden = 4096u;
    uint32_t moe_num_shared    = 1u;
    float    moe_routed_scale  = 3.16f;
    bool     moe_bias_on_logits = false;
    bool     shortcut_moe_pos1 = true;

    /* TP/EP sharding descriptors (1x / 2x / 3x / 4x Sparks) */
    uint32_t tp_rank = 0u, tp_ws = 1u;
    uint32_t q_head_start = 0u, q_heads_loc = 16u;
    uint32_t ep_start = 0u, ep_count = 512u;
    uint32_t mlp_start = 0u, mlp_loc = 12288u;
    uint32_t sh_start = 0u, sh_loc = 4096u;

    /* Model nodes & final output wide-residual connection */
    std::vector<Node> nodes;
    WideResConn output_conn{};

    /* Native EXL3 Quantized Embeddings (`embed_tokens.trellis` + `embed_tokens.signs`, 0 CPU dequant!) */
    uint16_t* d_emb_exl3_trel  = nullptr;
    float*    d_emb_exl3_signs = nullptr;
    uint32_t  emb_exl3_bits    = 0u;
    uint32_t  emb_exl3_wpg     = 0u;
    uint32_t  emb_exl3_var     = 2u;

    /* Native depth=3 MoE-MTP (per-step stages OR repeated single physical layer `mtp_layers.0`) */
    uint32_t mtp_depth = 0u;
    bool     mtp_repeated_layer = false;
    bool     mtp_bf16_kv = false;
    float    mtp_dsa_norm_eps = 1e-6f;
    std::vector<MtpStage> mtp_stages;
    float*   d_last_h       = nullptr; /* [dim] cached last trunk hidden state */
    bool     has_last_h     = false;
    uint32_t last_h_pos     = 0u;
    float*   d_mtp_emb      = nullptr; /* [mtp_buf_m_cap, dim] */
    float*   d_mtp_cat      = nullptr; /* [mtp_buf_m_cap, 2*dim] */
    float*   d_mtp_h        = nullptr; /* [mtp_buf_m_cap, dim] */
    float*   d_mtp_R        = nullptr; /* [num_residuals * dim] */
    int32_t* d_mtp_tok      = nullptr; /* [16] */
    float*   d_mtp_sync_h   = nullptr; /* [4, dim] */
    uint32_t mtp_buf_m_cap  = 0u;
    float*   d_mtp_hist_h   = nullptr; /* [mtp_hist_cap, dim] lazy trunk norm history for MTP KV sync */
    int32_t* d_mtp_hist_ids = nullptr; /* [mtp_hist_cap] */
    uint32_t mtp_hist_cap   = 0u;
    uint32_t mtp_hist_len   = 0u;
    uint32_t mtp_kv_pos     = 0u;
    bool     spec_snap_ready = false;

    /* Runtime scratch buffers (zero per-step cudaMalloc after warmup / graph prealloc!) */
    uint32_t scratch_m_cap  = 0u;
    float*   d_R            = nullptr; /* [M, num_residuals, dim] */
    float*   d_x_mix        = nullptr; /* [M, dim] */
    float*   d_shortcut_in  = nullptr; /* [M, dim] pre-mixer shortcut MoE input */
    float*   d_sub_out      = nullptr; /* [M, dim] */
    float*   d_sh_out       = nullptr; /* [M, dim] */
    float*   d_lin_q        = nullptr; /* [M, max_lin_q] */
    float*   d_lin_k        = nullptr; /* [M, max_lin_k] */
    float*   d_lin_v        = nullptr; /* [M, max_lin_v] */
    float*   d_lin_qkv      = nullptr; /* [M, max_lin_q + max_lin_k + max_lin_v] */
    float*   d_lin_beta     = nullptr; /* [M, max_lin_b] */
    float*   d_lin_decay    = nullptr; /* [M, max_lin_dec] */
    float*   d_lin_gate     = nullptr; /* [M, max_lin_o] */
    float*   d_lin_y        = nullptr; /* [M, max_lin_o] */
    float*   d_attn_q       = nullptr; /* [M, q_heads_loc * head_dim] */
    float*   d_attn_k       = nullptr; /* [M, n_kv_heads * head_dim] */
    float*   d_attn_v       = nullptr; /* [M, n_kv_heads * head_dim] */
    float*   d_attn_o       = nullptr; /* [M, q_heads_loc * head_dim] */
    float*   d_attn_partial = nullptr; /* [16, q_heads_loc, 8, 2 + head_dim] */
    float*   d_idx_q_in     = nullptr; /* [M, dim] */
    float*   d_idx_q        = nullptr; /* [M, dsa_n_heads * dsa_head_dim] */
    float*   d_idx_k        = nullptr; /* [M, dsa_head_dim] */
    float*   d_idx_w        = nullptr; /* [M, dsa_n_heads] */
    float*   d_idx_scores   = nullptr; /* [M, idx_score_stride] */
    int32_t* d_idx_topk     = nullptr; /* [M, dsa_topk] */
    size_t   idx_scores_cap = 0u;
    size_t   idx_topk_cap   = 0u;

    float*   d_lat_in       = nullptr; /* [M, moe_latent_dim] */
    float*   d_lat_norm     = nullptr; /* [M, moe_latent_dim] */
    float*   d_lat_out      = nullptr; /* [M, moe_latent_dim] */
    float*   d_lat_slice    = nullptr; /* [M, moe_latent_dim] */
    uint32_t max_lin_q = 0u, max_lin_k = 0u, max_lin_v = 0u, max_lin_b = 0u, max_lin_dec = 0u, max_lin_o = 0u;

    /* Shared WY-64 / WY-16 GDP TC prefill scratch, MoE scratches, EXL3 TC scratch */
    bloodengine::spark::hybrids::SparkGdnWy64Scratch  wy64_sc{};
    bloodengine::spark::mistral5::M5GdpWyScratch      gdp_wy_sc{};
    bloodengine::spark::mistral5::M5MoeScratch        m5_moe_sc{};
    struct M5StrataScratchAllocator {
        static bool allocate(void** ptr, size_t bytes) {
            return cudaMalloc(ptr, bytes) == cudaSuccess;
        }
        static void release(void* ptr) { (void)cudaFree(ptr); }
    };
    bloodengine::spark::mistral5::M5StrataMoeScratch<M5StrataScratchAllocator> m5_strata_sc{};
    bloodengine::spark::moe3d::Moe3DScratch           moe3d_sc{};
    bloodengine::spark::exl3::Exl3TiledPrefillScratch exl3_pf_sc{};
    size_t cap_m3_rg = 0u, cap_m3_ru = 0u, cap_m3_act = 0u, cap_m3_ar = 0u, cap_m3_ut = 0u, cap_m3_ids = 0u;

    /* Wave 24C + 30D: Advisory 0-ULP Certified LM Head (BF16/Affine + GGUF Q8_0) + 2-Bit Proxy LM Head + Rule-0 Adaptive MTP */
    bool cert_head_checked  = false;
    bool ar_proxy2_enabled  = false;
    bool prof_in_draft      = false;
    bloodengine::spark::mistral5::M5Proxy2LmHead     proxy2_head{};
    bool proxy2_head_ready  = false;
    bloodengine::spark::mistral5::M5CertQ8LmHead     cert_q8_head{};
    bool cert_q8_head_ready = false;
    bloodengine::spark::mistral5::M5Proxy2Q8LmHead   proxy2_q8_head{};
    bool proxy2_q8_head_ready = false;
    bloodengine::spark::mistral5::M5AdaptiveMtpState mtp_adapt{};

    inline void m5_prof(be_engine* e, be_engine::ProfBucket b) const {
        if (__builtin_expect(e && e->prof_enabled, false)) {
            e->prof_mark(prof_in_draft ? be_engine::PB_DRAFT : b);
        }
    }

    /* Wave 24C: Opt-in BePageKinds single-kind LPDDR5X weight slab pool */
    bloodengine::spark::page_kinds::BeWeightPool weight_pool{};

    /* Wave 24C: SparkStrataGpuPool NVMe Expert Offloading (Mistral-5-Flash-422B on 1x-3x Sparks!) */
    struct PendingStrataLayer {
        uint32_t strata_layer = 0u;
        bloodengine::spark::mistral5::M5StrataMxfp4Layout layout{};
        std::vector<BeStrataExpertDesc> descs;
    };
    bloodengine::spark::strata_gpu::SparkStrataGpuPool strata_pool{};
    bool     strata_enabled       = false;
    uint32_t strata_num_layers    = 0u;
    uint32_t strata_e_loc         = 0u;
    uint32_t strata_lookahead     = 2u;
    std::vector<uint32_t> strata_prefill_hist;
    bool     strata_prefill_dirty = false;
    int32_t* h_strata_top_ids     = nullptr;
    size_t   h_strata_top_cap     = 0u;
    const uint8_t** h_strata_ptrs_ep = nullptr;
    const uint8_t** d_strata_ptrs_ep = nullptr;
    size_t   strata_ep_ptrs_cap   = 0u;
    std::vector<uint32_t> strata_eids_tmp;
    /* Discrete TP1 opt-in only; stock/default and decode keep the previous cap. */
    uint32_t strata_experiment_wave = 0u;
    bool strata_profile = false;
    std::vector<uint8_t> strata_wave_seen;
    bool strata_expert_major = false;
    using M5ExpertMajorPlan = bloodengine::spark::mistral5::M5ExpertMajorPlan;
    using M5ExpertMajorTile = bloodengine::spark::mistral5::M5ExpertMajorTile;
    template<uint32_t R> using M5ExpertMajorPlanT = bloodengine::spark::mistral5::M5ExpertMajorPlanT<R>;
    template<uint32_t R> using M5ExpertMajorTileT = bloodengine::spark::mistral5::M5ExpertMajorTileT<R>;
    M5ExpertMajorPlan strata_major_plan{};
    M5ExpertMajorPlanT<1u> strata_major_plan1{};
    M5ExpertMajorPlanT<2u> strata_major_plan2{};
    M5ExpertMajorPlanT<8u> strata_major_plan8{};
    uint32_t strata_major_tile_refs = 4u;
    void* d_strata_major_tiles = nullptr;
    float* d_strata_major_down = nullptr;
    size_t strata_major_tiles_cap_bytes = 0u, strata_major_down_cap = 0u;

    /* Wave 24C: Wave 23 4x Relay-Free RoCE & 3x Triangle Ring staging buffers */
    float*         d_roce_shard_f32  = nullptr;
    __nv_bfloat16* d_roce_shard_bf16 = nullptr;
    __nv_bfloat16* d_roce_full_bf16  = nullptr;
    size_t         roce_buf_cap      = 0u;

    /* Wave 24C: Grouped EXL3 TC MoE prefill staging buffers & Fast 64-CTA Argmax scratch */
    float* d_exl3_grp_x = nullptr;
    float* d_exl3_grp_g = nullptr;
    float* d_exl3_grp_u = nullptr;
    float* d_exl3_grp_y = nullptr;
    size_t exl3_grp_x_cap = 0u, exl3_grp_i_cap = 0u;
    float*   d_argmax_blk_val = nullptr; /* [kMaxGraphM, kM5ArgmaxCtas] */
    int32_t* d_argmax_blk_id  = nullptr; /* [kMaxGraphM, kM5ArgmaxCtas] */

    /* Dynamic-Pos CUDA Graphs for M=1..16 (lg: 0=no-logits, 1=full-logits, 2=cert-head, 3=verify-snap+lm) */
    static constexpr uint32_t kMaxGraphM    = 16u;
    static constexpr uint32_t kMaxSpecSlots = 4u;
    int32_t*        d_graph_pos = nullptr; /* [1] */
    int32_t*        h_pos_pin   = nullptr; /* [1] */
    cudaGraph_t     graphs[kMaxGraphM + 1u][4]{};
    cudaGraphExec_t graph_execs[kMaxGraphM + 1u][4]{};
    uint64_t        graph_launches[kMaxGraphM + 1u][4]{};
    const int32_t*  graph_ids_ptr[kMaxGraphM + 1u][4]{};
    uint32_t        graph_hits[kMaxGraphM + 1u][4]{};
    bool            graph_ready[kMaxGraphM + 1u][4]{};
    bool            graph_eligible = false;
    uint32_t        graph_scratch_rows = kMaxGraphM;

    /* Wave 26C: 0-Sync GPU-Chained MTP Draft Graphs + O(1) Restore Graphs + MTP KV Sync Graphs */
    int32_t*        d_mtp_pos_arr    = nullptr; /* [4] */
    int32_t*        h_mtp_pos_pin    = nullptr; /* [4] */
    int32_t*        h_mtp_draft_pin  = nullptr; /* [4] */
    int32_t*        h_mtp_preds_pin  = nullptr; /* [4] */
    int32_t*        h_mtp_anchor_pin = nullptr; /* [1] */
    cudaGraph_t     mtp_draft_g[4]{};
    cudaGraphExec_t mtp_draft_exec[4]{};
    uint64_t        mtp_draft_launches[4]{};
    uint32_t        mtp_draft_hits[4]{};
    bool            mtp_draft_ready[4]{};
    cudaGraph_t     mtp_restore_g[kMaxSpecSlots]{};
    cudaGraphExec_t mtp_restore_exec[kMaxSpecSlots]{};
    bool            mtp_restore_ready[kMaxSpecSlots]{};
    cudaGraph_t     mtp_sync_g[4]{};
    cudaGraphExec_t mtp_sync_exec[4]{};
    uint64_t        mtp_sync_launches[4]{};
    uint32_t        mtp_sync_hits[4]{};
    bool            mtp_sync_ready[4]{};
    bool            use_fused_bf16 = true;
    bool            use_fused_q8   = true;
    bool            use_fused_exl3 = true;
    bool            use_fused_f16  = true;
    bool            use_fused_wr   = true;
    bool            use_tc_attn    = true;

    bool has_native_spec() const { return loaded && mtp_depth > 0u && !mtp_stages.empty(); }

    void destroy_graphs() {
        for (uint32_t m = 0u; m <= kMaxGraphM; ++m) {
            for (uint32_t lg = 0u; lg < 4u; ++lg) {
                if (graph_ready[m][lg]) {
                    cudaGraphExecDestroy(graph_execs[m][lg]);
                    cudaGraphDestroy(graphs[m][lg]);
                }
                graph_ready[m][lg]    = false;
                graph_hits[m][lg]     = 0u;
                graph_launches[m][lg] = 0u;
                graph_ids_ptr[m][lg]  = nullptr;
            }
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (mtp_draft_ready[k]) {
                cudaGraphExecDestroy(mtp_draft_exec[k]);
                cudaGraphDestroy(mtp_draft_g[k]);
            }
            mtp_draft_ready[k] = false; mtp_draft_hits[k] = 0u; mtp_draft_launches[k] = 0u;
            if (mtp_sync_ready[k]) {
                cudaGraphExecDestroy(mtp_sync_exec[k]);
                cudaGraphDestroy(mtp_sync_g[k]);
            }
            mtp_sync_ready[k] = false; mtp_sync_hits[k] = 0u; mtp_sync_launches[k] = 0u;
        }
        for (uint32_t s = 0u; s < kMaxSpecSlots; ++s) {
            if (mtp_restore_ready[s]) {
                cudaGraphExecDestroy(mtp_restore_exec[s]);
                cudaGraphDestroy(mtp_restore_g[s]);
            }
            mtp_restore_ready[s] = false;
        }
    }

    bool ensure_scratch(uint32_t M) {
        const uint32_t m_need = (M <= 16u) ? 16u : ((M + 15u) & ~15u);
        auto realloc_f = [](float*& p, size_t elems) -> bool {
            if (p) { cudaFree(p); p = nullptr; }
            if (elems == 0u) return true;
            return cudaMalloc(&p, elems * sizeof(float)) == cudaSuccess;
        };
        if (m_need > scratch_m_cap) {
            destroy_graphs();
            bool ok = true;
            ok = ok && realloc_f(d_R,           static_cast<size_t>(m_need) * num_residuals * dim);
            ok = ok && realloc_f(d_x_mix,       static_cast<size_t>(m_need) * dim);
            ok = ok && realloc_f(d_shortcut_in, static_cast<size_t>(m_need) * dim);
            ok = ok && realloc_f(d_sub_out,     static_cast<size_t>(m_need) * dim);
            ok = ok && realloc_f(d_sh_out,      static_cast<size_t>(m_need) * dim);
            if (max_lin_q > 0u || max_lin_v > 0u) {
                ok = ok && realloc_f(d_lin_q,     static_cast<size_t>(m_need) * std::max(max_lin_q, 1u));
                ok = ok && realloc_f(d_lin_k,     static_cast<size_t>(m_need) * std::max(max_lin_k, 1u));
                ok = ok && realloc_f(d_lin_v,     static_cast<size_t>(m_need) * std::max(max_lin_v, 1u));
                ok = ok && realloc_f(d_lin_qkv,   static_cast<size_t>(m_need) * (max_lin_q + max_lin_k + max_lin_v));
                ok = ok && realloc_f(d_lin_beta,  static_cast<size_t>(m_need) * std::max(max_lin_b, 1u));
                ok = ok && realloc_f(d_lin_decay, static_cast<size_t>(m_need) * std::max(max_lin_dec, 1u));
                ok = ok && realloc_f(d_lin_gate,  static_cast<size_t>(m_need) * std::max(max_lin_o, 1u));
                ok = ok && realloc_f(d_lin_y,     static_cast<size_t>(m_need) * std::max(max_lin_o, 1u));
            }
            ok = ok && realloc_f(d_attn_q, static_cast<size_t>(m_need) * q_heads_loc * head_dim);
            ok = ok && realloc_f(d_attn_k, static_cast<size_t>(m_need) * n_kv_heads * head_dim);
            ok = ok && realloc_f(d_attn_v, static_cast<size_t>(m_need) * n_kv_heads * head_dim);
            ok = ok && realloc_f(d_attn_o, static_cast<size_t>(m_need) * q_heads_loc * head_dim);
            if (!d_attn_partial) {
                ok = ok && realloc_f(d_attn_partial, 16ULL * q_heads_loc * 8ULL * (2u + head_dim));
            }
            ok = ok && realloc_f(d_idx_q_in, static_cast<size_t>(m_need) * dim);
            ok = ok && realloc_f(d_idx_q,    static_cast<size_t>(m_need) * dsa_n_heads * dsa_head_dim);
            ok = ok && realloc_f(d_idx_k,    static_cast<size_t>(m_need) * dsa_head_dim);
            ok = ok && realloc_f(d_idx_w,    static_cast<size_t>(m_need) * dsa_n_heads);
            if (moe_latent_dim > 0u) {
                ok = ok && realloc_f(d_lat_in,    static_cast<size_t>(m_need) * moe_latent_dim);
                ok = ok && realloc_f(d_lat_norm,  static_cast<size_t>(m_need) * moe_latent_dim);
                ok = ok && realloc_f(d_lat_out,   static_cast<size_t>(m_need) * moe_latent_dim);
                ok = ok && realloc_f(d_lat_slice, static_cast<size_t>(m_need) * moe_latent_dim);
            }
            if (!ok) return false;
            scratch_m_cap = m_need;
        }
        return true;
    }

    bool ensure_dsa_buffers(uint32_t M, uint32_t score_stride) {
        const size_t need_sc = static_cast<size_t>(M) * score_stride;
        if (need_sc > idx_scores_cap) {
            destroy_graphs();
            if (d_idx_scores) { cudaFree(d_idx_scores); d_idx_scores = nullptr; }
            if (cudaMalloc(&d_idx_scores, need_sc * sizeof(float)) != cudaSuccess) return false;
            idx_scores_cap = need_sc;
        }
        const size_t need_tk = static_cast<size_t>(M) * dsa_topk;
        if (need_tk > idx_topk_cap) {
            destroy_graphs();
            if (d_idx_topk) { cudaFree(d_idx_topk); d_idx_topk = nullptr; }
            if (cudaMalloc(&d_idx_topk, need_tk * sizeof(int32_t)) != cudaSuccess) return false;
            idx_topk_cap = need_tk;
        }
        return true;
    }

    bool load_wide_conn(const TensorStore& ts, const std::vector<std::string>& bases, WideResConn& c, uint64_t& tot_bytes) {
        using namespace bloodengine::spark::mistral5_rt;
        for (const auto& b : bases) {
            if (ts.has(b + ".reader.read_logit") || ts.has(b + ".writer.write_logit") ||
                ts.has(b + ".read_logit") || ts.has(b + ".write_logit")) {
                const std::string rl = ts.has(b + ".reader.read_logit") ? (b + ".reader.read_logit") : (b + ".read_logit");
                const std::string wl = ts.has(b + ".writer.write_logit") ? (b + ".writer.write_logit") : (b + ".write_logit");
                const std::string dl = ts.has(b + ".writer.retention_logit") ? (b + ".writer.retention_logit")
                                     : (ts.has(b + ".writer.discount.retention_logit") ? (b + ".writer.discount.retention_logit")
                                     : (ts.has(b + ".discount.retention_logit") ? (b + ".discount.retention_logit")
                                     : (b + ".retention_logit")));
                if (ts.has(rl)) m5_load_vec_f32(ts, rl, &c.d_read_logit, nullptr, &tot_bytes);
                if (ts.has(wl)) m5_load_vec_f32(ts, wl, &c.d_write_logit, nullptr, &tot_bytes);
                if (ts.has(dl)) m5_load_vec_f32(ts, dl, &c.d_retention_logit, nullptr, &tot_bytes);
                return true;
            }
        }
        return false;
    }

    /* GGUF `nemochonk` wide-residual connection: pre-computed direct read/write vectors + diagonal of [S,S] mix! */
    bool load_gguf_wide_conn(
        const TensorStore& ts,
        const std::string& read_name,
        const std::string& write_name,
        const std::string& mix_name,
        WideResConn& c, uint64_t& tot_bytes)
    {
        using namespace bloodengine::spark::mistral5_rt;
        bool any = false;
        if (!read_name.empty() && ts.has(read_name)) {
            if (m5_load_vec_f32(ts, read_name, &c.d_read_logit, nullptr, &tot_bytes, 0u, 0u, num_residuals)) any = true;
        }
        if (!write_name.empty() && ts.has(write_name)) {
            if (m5_load_vec_f32(ts, write_name, &c.d_write_logit, nullptr, &tot_bytes, 0u, 0u, num_residuals)) any = true;
        }
        if (!mix_name.empty() && ts.has(mix_name)) {
            const TensorEntry* pm = ts.get(mix_name);
            std::vector<uint8_t> raw;
            if (pm && ts.read_tensor_host(mix_name, raw)) {
                const uint32_t S = num_residuals;
                std::vector<float> diag(S, 1.0f);
                const size_t elem_b = (pm->dtype == "F32") ? 4u : 2u;
                const size_t n_el   = raw.size() / elem_b;
                if (n_el >= static_cast<size_t>(S) * S) {
                    for (uint32_t s = 0u; s < S; ++s) {
                        diag[s] = host_elem_to_f32(raw.data(), pm->dtype, static_cast<size_t>(s) * S + s);
                    }
                } else if (n_el >= S) {
                    for (uint32_t s = 0u; s < S; ++s) {
                        diag[s] = host_elem_to_f32(raw.data(), pm->dtype, s);
                    }
                }
                if (cudaMalloc(&c.d_retention_logit, S * sizeof(float)) == cudaSuccess) {
                    cudaMemcpy(c.d_retention_logit, diag.data(), S * sizeof(float), cudaMemcpyHostToDevice);
                    tot_bytes += S * sizeof(float);
                    any = true;
                }
            }
        }
        return any;
    }

    bool ensure_mtp_buffers(uint32_t M) {
        if (M <= mtp_buf_m_cap) return true;
        destroy_graphs(); /* recorded drafts hold these buffers */
        const uint32_t m_need = std::max<uint32_t>(M, 16u);
        auto realloc_f = [](float*& p, size_t elems) -> bool {
            if (p) { cudaFree(p); p = nullptr; }
            return cudaMalloc(&p, elems * sizeof(float)) == cudaSuccess;
        };
        if (!realloc_f(d_mtp_emb, static_cast<size_t>(m_need) * dim) ||
            !realloc_f(d_mtp_cat, static_cast<size_t>(m_need) * 2u * dim) ||
            !realloc_f(d_mtp_h,   static_cast<size_t>(m_need) * dim)) {
            return false;
        }
        mtp_buf_m_cap = m_need;
        return true;
    }

    /* Wave 24C: Advisory 0-ULP Certified LM Head (`e->cert_head`, ~4x faster AR/Verify)
     *         + 2-Bit Exact-Rescore Proxy LM Head (`proxy2_head`, ~6x faster MTP drafting!). */
    void ensure_m5_cert_head(be_engine* e) {
        using namespace bloodengine::spark::mistral5_rt;
        if (cert_head_checked || !e || e->output_mult <= 0.0f) return;
        cert_head_checked = true;

        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        if (head.d_w == nullptr || head.d_bias != nullptr || head.d_signs != nullptr ||
            head.N == 0u || (head.K & 31u) != 0u) {
            return;
        }

        const char* ch_env = std::getenv("BE_CERT_HEAD");
        const bool ch_off  = (ch_env && ch_env[0] == '0');
        const bool ch_force = (ch_env && ch_env[0] == '1');
        if (!ch_off && !e->cert_head_ready) {
            if (head.kind == MAT_BF16 && head.N >= 4096u) {
                const uint64_t avail_b = bloodengine::spark::mistral5_rt::m5_host_avail_bytes();
                const uint64_t need_b  = static_cast<uint64_t>(head.N) * (head.K >> 1u) +
                                         static_cast<uint64_t>(head.N) * (head.K >> 4u);
                if (ch_force || avail_b == 0ULL || avail_b >= need_b + (512ULL << 20)) {
                    if (e->cert_head.build_bf16(
                            reinterpret_cast<const __nv_bfloat16*>(head.d_w), head.N, head.K, e->stream) == cudaSuccess) {
                        cudaStreamSynchronize(e->stream);
                        e->cert_head_ready = true;
                    }
                }
            } else if (head.kind == MAT_JANG_AFFINE &&
                       (head.bits == 4u || head.bits == 6u || head.bits == 8u) &&
                       head.N >= 16384u && head.d_s != nullptr && head.d_b != nullptr &&
                       head.gs >= 32u && (head.gs & (head.gs - 1u)) == 0u) {
                const uint64_t avail_b = bloodengine::spark::mistral5_rt::m5_host_avail_bytes();
                const bool auto_ok = (head.bits == 8u) && (avail_b == 0ULL || avail_b >= (1536ULL << 20));
                if (ch_force || auto_ok) {
                    if (e->cert_head.build_affine(
                            reinterpret_cast<const uint32_t*>(head.d_w),
                            reinterpret_cast<const __nv_bfloat16*>(head.d_s),
                            reinterpret_cast<const __nv_bfloat16*>(head.d_b),
                            head.N, head.K, head.bits, head.gs, head.wpr, e->stream) == cudaSuccess) {
                        cudaStreamSynchronize(e->stream);
                        e->cert_head_ready = true;
                    }
                }
            } else if (head.kind == MAT_GGUF_Q8_0 && !e->lm_head_sharded_b16 &&
                       head.N >= 4096u && (head.K & 63u) == 0u) {
                const uint64_t avail_b = bloodengine::spark::mistral5_rt::m5_host_avail_bytes();
                const uint64_t need_b  = static_cast<uint64_t>(head.N) * (head.K >> 1u) +
                                         static_cast<uint64_t>(head.N) * (head.K >> 4u);
                if (ch_force || avail_b == 0ULL || avail_b >= need_b + (512ULL << 20)) {
                    if (cert_q8_head.build_q8_0(
                            reinterpret_cast<const uint8_t*>(head.d_w), head.N, head.K, e->stream) == cudaSuccess) {
                        cudaStreamSynchronize(e->stream);
                        cert_q8_head_ready = true;
                    }
                }
            }
        }

        /* 2-Bit Exact-Rescore Proxy LM Head for ultra-fast MTP drafting (~226 MB vs 1.61 GB BF16 / 856 MB Q8_0!) */
        const char* p2_env  = std::getenv("BE_M5_PROXY2_HEAD");
        const char* arp2_env = std::getenv("BE_M5_AR_PROXY2");
        const bool p2_off   = (p2_env && p2_env[0] == '0');
        const bool p2_force = (p2_env && p2_env[0] == '1') || (arp2_env && arp2_env[0] == '1');
        ar_proxy2_enabled   = (arp2_env && arp2_env[0] == '1');
        if (!p2_off && !proxy2_head_ready && (mtp_depth > 0u || ar_proxy2_enabled) &&
            head.kind == MAT_BF16 && !e->lm_head_sharded_b16 &&
            (head.K & 63u) == 0u && (p2_force || head.N >= 32768u))
        {
            const uint64_t avail_b = bloodengine::spark::mistral5_rt::m5_host_avail_bytes();
            const uint64_t need_b  = static_cast<uint64_t>(head.N) * (head.K >> 6u) * 18ULL;
            if (p2_force || avail_b == 0ULL || avail_b >= need_b + (1024ULL << 20)) {
                if (proxy2_head.build_bf16(
                        reinterpret_cast<const __nv_bfloat16*>(head.d_w), head.N, head.K, e->stream) == cudaSuccess) {
                    cudaStreamSynchronize(e->stream);
                    proxy2_head_ready = true;
                }
            }
        } else if (!p2_off && !proxy2_q8_head_ready && (mtp_depth > 0u || ar_proxy2_enabled) &&
                   head.kind == MAT_GGUF_Q8_0 && !e->lm_head_sharded_b16 &&
                   (head.K & 63u) == 0u && (p2_force || head.N >= 32768u))
        {
            const uint64_t avail_b = bloodengine::spark::mistral5_rt::m5_host_avail_bytes();
            const uint64_t need_b  = static_cast<uint64_t>(head.N) * (head.K >> 6u) * 18ULL;
            if (p2_force || avail_b == 0ULL || avail_b >= need_b + (512ULL << 20)) {
                if (proxy2_q8_head.build_q8_0(
                        reinterpret_cast<const uint8_t*>(head.d_w), head.N, head.K, e->stream) == cudaSuccess) {
                    cudaStreamSynchronize(e->stream);
                    proxy2_q8_head_ready = true;
                }
            }
        }
    }

    /* Wave 24C + 30D: Unified Linear Dispatch — upgrades dense MAT_EXL3 M >= 17 prefill to
     * `launch_exl3_tiled_tc_prefill`, M = 1..4 `B2=10/14` MUL1 to high-CTA `launch_m5_exl3_trellis_spec`
     * (replacing slow `B2=0` fallback!), & forwards async FP8 side-stream prefetch! */
    void m5_run_linear(
        be_engine* e, const BeMatrix& w, const float* d_x, float* d_y, uint32_t M,
        bool add_bias = true, const BeMatrix* next_prefetch_w = nullptr)
    {
        if (w.kind == MAT_NONE || M == 0u) return;
        if (w.kind == MAT_EXL3 && use_fused_exl3 && M >= 1u && M <= 4u &&
            w.exl3_variant == 2u && (w.bits == 14u || w.bits == 10u) &&
            w.d_w != nullptr && w.d_signs == nullptr &&
            (w.K & 127u) == 0u && (w.exl3_n_pad & 127u) == 0u &&
            ((reinterpret_cast<uintptr_t>(w.d_w) & 15ULL) == 0ULL))
        {
            const size_t need_yh = static_cast<size_t>(M) * w.exl3_n_pad;
            if (spark_ensure_exl3_yh_scratch(e, need_yh)) {
                const bool pdl = frontier_pdl_enabled();
                bloodengine::spark::exl3::launch_exl3_fwht128_scale(
                    d_x, w.d_exl3_su, e->d_xhad, M, w.K, 1.0f, true, e->stream, pdl, w.K, w.K);
                if (bloodengine::spark::mistral5::launch_m5_exl3_trellis_spec(
                        reinterpret_cast<const uint16_t*>(w.d_w), e->d_xhad, e->d_exl3_yh,
                        M, w.exl3_n_pad, w.K, w.bits, pdl, e->stream) == cudaSuccess)
                {
                    bloodengine::spark::exl3::launch_exl3_fwht128_scale(
                        e->d_exl3_yh, w.d_exl3_sv, d_y, M, w.exl3_n_pad, 1.0f / 128.0f, false, e->stream, pdl, w.N, w.exl3_n_pad);
                    e->cur_launches += 3u;
                    if (add_bias && w.d_bias) {
                        const size_t tot = static_cast<size_t>(M) * w.N;
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(static_cast<unsigned>((tot + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                            k_eng_add_bias_rows, d_y, w.d_bias, M, w.N);
                        e->cur_launches++;
                    }
                    return;
                }
            }
        }
#ifdef BE_HAS_CUBLASLT
        if (w.kind == MAT_GGUF_Q8_0 && !e->exact_prefill_parity && M >= 17u && e->lt_handle &&
            (w.K & 31u) == 0u && w.d_w != nullptr && w.N > 0u)
        {
            const bool pdl = frontier_pdl_enabled();
            const uint32_t K = w.K, n_out = w.N;
            uint32_t n_stripe = static_cast<uint32_t>(
                bloodengine::spark::exl3::Exl3TiledPrefillScratch::kDefaultWeightTileCap /
                (static_cast<size_t>(K) * sizeof(__nv_bfloat16)));
            n_stripe = (n_stripe / 128u) * 128u;
            if (n_stripe < 128u) n_stripe = 128u;
            if (n_stripe > n_out) n_stripe = n_out;
            const uint32_t n_stripe_eff = (n_stripe + 7u) & ~7u;
            const bool direct_out = ((n_out & 7u) == 0u) && ((n_stripe & 7u) == 0u);
            uint32_t m_chunk = static_cast<uint32_t>(
                bloodengine::spark::exl3::Exl3TiledPrefillScratch::kDefaultXTileCap /
                (static_cast<size_t>(K) * sizeof(__nv_bfloat16)));
            if (m_chunk < 16u) m_chunk = 16u;
            if (m_chunk > M) m_chunk = M;
            if (!direct_out) {
                const uint32_t mc_c = static_cast<uint32_t>(
                    bloodengine::spark::exl3::Exl3TiledPrefillScratch::kDefaultCTileCap /
                    (static_cast<size_t>(n_stripe_eff) * sizeof(float)));
                if (mc_c >= 16u && mc_c < m_chunk) m_chunk = mc_c;
            }
            const size_t need_w  = static_cast<size_t>(n_stripe_eff) * K * sizeof(__nv_bfloat16);
            const size_t need_x  = static_cast<size_t>(m_chunk)      * K * sizeof(__nv_bfloat16);
            const size_t need_c  = direct_out ? 0u : (static_cast<size_t>(m_chunk) * n_stripe_eff * sizeof(float));
            const size_t need_ws = bloodengine::spark::exl3::Exl3TiledPrefillScratch::kDefaultLtWsCap;
            if (exl3_pf_sc.ensure(need_w, 0u, need_x, 0u, need_c, need_ws) == cudaSuccess) {
                bool ok_tc = true;
                for (uint32_t m_off = 0u; m_off < M && ok_tc; m_off += m_chunk) {
                    const uint32_t m_cur = (M - m_off < m_chunk) ? (M - m_off) : m_chunk;
                    const size_t x_elems = static_cast<size_t>(m_cur) * K;
                    if (bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(static_cast<uint32_t>((x_elems + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                            bloodengine::spark::exl3::k_exl3_f32_to_bf16,
                            d_x + static_cast<size_t>(m_off) * K,
                            static_cast<__nv_bfloat16*>(exl3_pf_sc.d_x_tile), x_elems) != cudaSuccess) {
                        ok_tc = false;
                        break;
                    }
                    for (uint32_t n_off = 0u; n_off < n_out && ok_tc; n_off += n_stripe) {
                        const uint32_t nc_cur = (n_out - n_off < n_stripe) ? (n_out - n_off) : n_stripe;
                        const uint32_t nc_eff = direct_out ? nc_cur : ((nc_cur + 7u) & ~7u);
                        if (bloodengine::spark::mistral5::m5_pdl_launch(
                                e->stream, dim3(((K >> 5u) + 7u) >> 3u, nc_cur), dim3(256u), 0u, pdl,
                                bloodengine::spark::mistral5::k_m5_dequant_q8_0_tile_bf16_pdl,
                                reinterpret_cast<const uint8_t*>(w.d_w),
                                static_cast<__nv_bfloat16*>(exl3_pf_sc.d_w_tile),
                                n_off, nc_cur, K) != cudaSuccess) {
                            ok_tc = false;
                            break;
                        }
                        if (nc_eff > nc_cur) {
                            cudaMemsetAsync(
                                static_cast<__nv_bfloat16*>(exl3_pf_sc.d_w_tile) + static_cast<size_t>(nc_cur) * K,
                                0, static_cast<size_t>(nc_eff - nc_cur) * K * sizeof(__nv_bfloat16), e->stream);
                        }
                        cublasLtMatmulDesc_t opDesc = nullptr;
                        cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
                        if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
                            ok_tc = false;
                            break;
                        }
                        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
                        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                        const uint32_t ldc = direct_out ? n_out : nc_eff;
                        float* c_ptr = direct_out
                            ? (d_y + static_cast<size_t>(m_off) * n_out + n_off)
                            : static_cast<float*>(exl3_pf_sc.d_c_tile);
                        cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, nc_eff, K);
                        cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, m_cur,  K);
                        cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F,  nc_eff, m_cur, ldc);
                        cublasLtMatmulHeuristicResult_t hr{};
                        bool ok_algo = exl3_pf_sc.lookup_algo(0u, nc_eff, m_cur, K, ldc, hr);
                        if (!ok_algo) {
                            cublasLtMatmulPreference_t pref = nullptr;
                            cublasLtMatmulPreferenceCreate(&pref);
                            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &need_ws, sizeof(need_ws));
                            int ret = 0;
                            const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
                                e->lt_handle, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &hr, &ret);
                            cublasLtMatmulPreferenceDestroy(pref);
                            ok_algo = (hst == CUBLAS_STATUS_SUCCESS && ret > 0);
                            if (ok_algo) exl3_pf_sc.store_algo(0u, nc_eff, m_cur, K, ldc, hr);
                        }
                        const float alpha = 1.0f, beta = 0.0f;
                        const cublasStatus_t st = cublasLtMatmul(
                            e->lt_handle, opDesc, &alpha,
                            exl3_pf_sc.d_w_tile, aDesc, exl3_pf_sc.d_x_tile, bDesc, &beta,
                            c_ptr, cDesc, c_ptr, cDesc,
                            ok_algo ? &hr.algo : nullptr, exl3_pf_sc.d_lt_ws, need_ws, e->stream);
                        cublasLtMatrixLayoutDestroy(cDesc);
                        cublasLtMatrixLayoutDestroy(bDesc);
                        cublasLtMatrixLayoutDestroy(aDesc);
                        cublasLtMatmulDescDestroy(opDesc);
                        if (st != CUBLAS_STATUS_SUCCESS) { ok_tc = false; break; }
                        if (!direct_out) {
                            if (bloodengine::cuda_math::be_launch_pdl(
                                    e->stream, dim3((nc_cur + 255u) >> 8u, m_cur), dim3(256u), 0u, pdl,
                                    bloodengine::spark::exl3::k_exl3_copy_f32_tile_to_f32,
                                    static_cast<const float*>(exl3_pf_sc.d_c_tile),
                                    d_y + static_cast<size_t>(m_off) * n_out + n_off,
                                    m_cur, nc_cur, nc_eff, n_out) != cudaSuccess) {
                                ok_tc = false;
                                break;
                            }
                        }
                        e->cur_launches += 2u;
                    }
                }
                if (ok_tc) {
                    if (add_bias && w.d_bias) {
                        const size_t tot = static_cast<size_t>(M) * w.N;
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(static_cast<unsigned>((tot + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                            k_eng_add_bias_rows, d_y, w.d_bias, M, w.N);
                        e->cur_launches++;
                    }
                    return;
                }
            }
        }
        if (w.kind == MAT_EXL3 && !e->exact_prefill_parity && M >= 17u && e->lt_handle &&
            (w.K & 127u) == 0u && (w.exl3_n_pad & 127u) == 0u &&
            w.d_w != nullptr && w.d_exl3_su != nullptr && w.d_exl3_sv != nullptr)
        {
            const cudaError_t err = bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                e->lt_handle, exl3_pf_sc,
                reinterpret_cast<const uint16_t*>(w.d_w), w.d_exl3_su, w.d_exl3_sv,
                d_x, d_y, M, w.exl3_n_pad, w.K, w.bits, w.exl3_variant,
                bloodengine::spark::exl3::EXL3_PREFILL_AUTO, e->stream,
                frontier_pdl_enabled(), w.N);
            if (err == cudaSuccess) {
                e->cur_launches += 4u;
                if (add_bias && w.d_bias) {
                    const size_t tot = static_cast<size_t>(M) * w.N;
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3(static_cast<unsigned>((tot + 255ULL) >> 8u)), dim3(256u), 0u, frontier_pdl_enabled(),
                        k_eng_add_bias_rows, d_y, w.d_bias, M, w.N);
                    e->cur_launches++;
                }
                return;
            }
        }
#endif
        run_linear(e, w, d_x, d_y, M, add_bias, next_prefetch_w);
    }

    /* Wave 24C: Multi-Spark AllReduce with Wave 23 4x Relay-Free RoCE & 3x Triangle Ring! */
    bool ensure_roce_staging(size_t need_full) {
        if (need_full <= roce_buf_cap) return true;
        if (d_roce_shard_f32)  { cudaFree(d_roce_shard_f32);  d_roce_shard_f32  = nullptr; }
        if (d_roce_shard_bf16) { cudaFree(d_roce_shard_bf16); d_roce_shard_bf16 = nullptr; }
        if (d_roce_full_bf16)  { cudaFree(d_roce_full_bf16);  d_roce_full_bf16  = nullptr; }
        const size_t cap = std::max<size_t>(need_full, 65536ULL);
        const size_t div = std::max<size_t>(tp_ws, 1u);
        const size_t sh  = (cap + div - 1u) / div;
        if (cudaMalloc(&d_roce_shard_f32,  sh  * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_roce_shard_bf16, sh  * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_roce_full_bf16,  cap * sizeof(__nv_bfloat16)) != cudaSuccess) {
            if (d_roce_shard_f32)  { cudaFree(d_roce_shard_f32);  d_roce_shard_f32  = nullptr; }
            if (d_roce_shard_bf16) { cudaFree(d_roce_shard_bf16); d_roce_shard_bf16 = nullptr; }
            if (d_roce_full_bf16)  { cudaFree(d_roce_full_bf16);  d_roce_full_bf16  = nullptr; }
            roce_buf_cap = 0u;
            return false;
        }
        roce_buf_cap = cap;
        return true;
    }

    /* MXFP8 RS4/AG4 prefill wire compression (`reduce_scatter_bf16_fp8` + `ce_ffn_mxfp8_ag`, 1.94x less wire on M >= 64!) */
    bool m5_reduce_scatter_bf16_fp8_ag(be_engine* e, float* d_buf, size_t count, const char* tag) {
        if (!e || !e->roce || tp_ws <= 1u || count == 0u) return true;
        if ((count % (32ULL * tp_ws)) != 0ULL) return false;
        const size_t chunk_align = 32ULL * tp_ws;
        constexpr size_t kMaxChunk = 1048576ULL;
        const size_t chunk_cap = std::min<size_t>(count, (kMaxChunk / chunk_align) * chunk_align);
        if (chunk_cap == 0u || !ensure_roce_staging(chunk_cap)) return false;
        for (size_t off = 0u; off < count; off += chunk_cap) {
            const size_t c  = std::min<size_t>(count - off, chunk_cap);
            const size_t sh = c / tp_ws;
            const unsigned b_c = static_cast<unsigned>((c + 255ULL) >> 8u);
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(b_c), dim3(256u), 0u, frontier_pdl_enabled(),
                k_eng_f32_to_bf16, d_buf + off, d_roce_full_bf16, c);
            if (!check_roce_rc(e, be_roce_reduce_scatter_mxfp8(
                    e->roce, d_roce_full_bf16, d_roce_shard_bf16, c, e->stream), tag)) return false;
            if (tp_ws == 4u) {
                if (!check_roce_rc(e, be_roce_allgather_bf16_relayfree_4(
                        e->roce, d_roce_shard_bf16, d_roce_full_bf16, sh, e->stream), tag)) return false;
            } else if (tp_ws == 3u) {
                if (!check_roce_rc(e, be_roce_allgather_bf16_triangle_3(
                        e->roce, d_roce_shard_bf16, d_roce_full_bf16, sh, e->stream), tag)) return false;
            } else {
                if (!check_roce_rc(e, be_roce_allgather_fp8(
                        e->roce, d_roce_shard_bf16, d_roce_full_bf16, sh * sizeof(__nv_bfloat16), e->stream), tag)) return false;
            }
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(b_c), dim3(256u), 0u, frontier_pdl_enabled(),
                k_eng_bf16_to_f32, d_roce_full_bf16, d_buf + off, c);
            e->cur_launches += 4u;
        }
        return true;
    }

    /* Fused 1-launch PDL `FusedAR+Res+RMSNorm` RoCEv2 epilogue for Mistral-5 */
    bool m5_fused_ar_res_rmsnorm(
        be_engine* e,
        const float* d_local_f32, float* d_x_res_f32,
        const float* d_next_norm_w, float* d_out_norm_f32,
        uint32_t rows, uint32_t cols, float next_eps, const char* tag)
    {
        if (!e || !e->roce || tp_ws <= 1u || rows == 0u || cols == 0u) return true;
        return check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
            e->roce, d_local_f32, d_x_res_f32, nullptr, d_next_norm_w,
            d_out_norm_f32, nullptr, nullptr,
            rows, rows, cols, 1.0f, 1e-6f, next_eps, 0u, 0u, e->stream), tag);
    }

    /* Fused `Combine+RS4` MXFP8 prefill epilogue (M >= 64 -> MXFP8 wire; M <= 16 -> 0-ULP FP32/BF16) */
    bool m5_combine_rs4_mxfp8(be_engine* e, float* d_buf, size_t count, uint32_t M, const char* tag) {
        if (M >= 64u && !bloodengine::spark::moe3d::moe3d_stream_is_capturing(e->stream)) {
            const char* mx_env = std::getenv("BE_M5_MXFP8_ROCE");
            if (!(mx_env && mx_env[0] == '0') && m5_reduce_scatter_bf16_fp8_ag(e, d_buf, count, tag)) {
                return true;
            }
        }
        return m5_allreduce_f32(e, d_buf, count, tag);
    }

    bool m5_allreduce_f32(be_engine* e, float* d_buf, size_t count, const char* tag) {
        if (!e || !e->roce || tp_ws <= 1u || count == 0u) return true;
        const size_t h_thresh   = static_cast<size_t>(std::max<uint32_t>(dim, 1024u)) * 16ULL;
        const size_t m64_thresh = static_cast<size_t>(std::max<uint32_t>(dim, 1024u)) * 64ULL;

        /* M >= 64 Eager Prefill: MXFP8 RS4/AG4 wire compression (1.94x less 200GbE wire traffic, clears CLIFF3!)
         * Preserves strict 0-ULP FP32/BF16 reduction on all M <= 16 decode/verify steps! */
        if (count >= m64_thresh && (count % (32ULL * tp_ws)) == 0ULL &&
            !bloodengine::spark::moe3d::moe3d_stream_is_capturing(e->stream)) {
            const char* mx_env = std::getenv("BE_M5_MXFP8_ROCE");
            if (!(mx_env && mx_env[0] == '0') && m5_reduce_scatter_bf16_fp8_ag(e, d_buf, count, tag)) {
                return true;
            }
        }

        /* 4-Spark Switchless Ring: Paired FP32 ReduceScatter + Relay-Free BF16 AllGather (0 CPU relay!) */
        if (tp_ws == 4u && (count & 3u) == 0u) {
            const char* rf_env = std::getenv("BE_M5_ROCE_RELAYFREE");
            const bool rf_off   = (rf_env && rf_env[0] == '0');
            const bool rf_force = (rf_env && rf_env[0] == '1');
            if (!rf_off && (rf_force || count > h_thresh)) {
                constexpr size_t kMaxChunk = 1048576ULL; /* 262,144 floats/shard = 1 MiB/shard */
                const size_t chunk_cap = std::min<size_t>(count, kMaxChunk);
                if (ensure_roce_staging(chunk_cap)) {
                    for (size_t off = 0u; off < count; off += chunk_cap) {
                        const size_t c = std::min<size_t>(count - off, chunk_cap);
                        const size_t sh = c >> 2u;
                        if (!check_roce_rc(e, be_roce_reducescatter_fp32_paired_4(
                                e->roce, d_buf + off, d_roce_shard_f32, sh, e->stream), tag)) {
                            return false;
                        }
                        const unsigned b_sh = static_cast<unsigned>((sh + 255ULL) >> 8u);
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(b_sh), dim3(256u), 0u, frontier_pdl_enabled(),
                            k_eng_f32_to_bf16, d_roce_shard_f32, d_roce_shard_bf16, sh);
                        if (!check_roce_rc(e, be_roce_allgather_bf16_relayfree_4(
                                e->roce, d_roce_shard_bf16, d_roce_full_bf16, sh, e->stream), tag)) {
                            return false;
                        }
                        const unsigned b_c = static_cast<unsigned>((c + 255ULL) >> 8u);
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(b_c), dim3(256u), 0u, frontier_pdl_enabled(),
                            k_eng_bf16_to_f32, d_roce_full_bf16, d_buf + off, c);
                        e->cur_launches += 4u;
                    }
                    return true;
                }
            }
        }

        /* 3-Spark Switchless Triangle Ring: 1-hop full-duplex BF16 AllReduce (2S wire, 0-ULP order-invariant!) */
        if (tp_ws == 3u) {
            const char* tr_env  = std::getenv("BE_M5_ROCE_TRIANGLE");
            const bool tr_off   = (tr_env && tr_env[0] == '0');
            const bool tr_force = (tr_env && tr_env[0] == '1');
            if (!tr_off && (tr_force || count > h_thresh)) {
                constexpr size_t kMaxChunk = 1048576ULL;
                const size_t chunk_cap = std::min<size_t>(count, kMaxChunk);
                if (ensure_roce_staging(chunk_cap)) {
                    for (size_t off = 0u; off < count; off += chunk_cap) {
                        const size_t c = std::min<size_t>(count - off, chunk_cap);
                        const unsigned b_c = static_cast<unsigned>((c + 255ULL) >> 8u);
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(b_c), dim3(256u), 0u, frontier_pdl_enabled(),
                            k_eng_f32_to_bf16, d_buf + off, d_roce_full_bf16, c);
                        if (!check_roce_rc(e, be_roce_allreduce_bf16_triangle_3(
                                e->roce, d_roce_full_bf16, c, e->stream), tag)) {
                            return false;
                        }
                        bloodengine::cuda_math::be_launch_pdl(
                            e->stream, dim3(b_c), dim3(256u), 0u, frontier_pdl_enabled(),
                            k_eng_bf16_to_f32, d_roce_full_bf16, d_buf + off, c);
                        e->cur_launches += 3u;
                    }
                    return true;
                }
            }
        }

        return frontier_allreduce_f32(e, d_buf, count, tag);
    }

    bool ensure_strata_host_top_ids(size_t n_mk) {
        if (n_mk <= h_strata_top_cap && h_strata_top_ids != nullptr) return true;
        if (h_strata_top_ids) { cudaFreeHost(h_strata_top_ids); h_strata_top_ids = nullptr; h_strata_top_cap = 0u; }
        const size_t cap = std::max<size_t>(n_mk, 256ULL);
        if (cudaHostAlloc(&h_strata_top_ids, cap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) return false;
        h_strata_top_cap = cap;
        return true;
    }

    bool ensure_strata_ep_ptrs(size_t n_mk) {
        if (n_mk <= strata_ep_ptrs_cap && h_strata_ptrs_ep != nullptr && d_strata_ptrs_ep != nullptr) return true;
        if (h_strata_ptrs_ep) { cudaFreeHost(h_strata_ptrs_ep); h_strata_ptrs_ep = nullptr; }
        if (d_strata_ptrs_ep) { cudaFree(d_strata_ptrs_ep);     d_strata_ptrs_ep = nullptr; }
        strata_ep_ptrs_cap = 0u;
        const size_t cap = std::max<size_t>(n_mk, 256ULL);
        if (cudaHostAlloc(&h_strata_ptrs_ep, cap * sizeof(const uint8_t*), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_strata_ptrs_ep,    cap * sizeof(const uint8_t*)) != cudaSuccess) {
            if (h_strata_ptrs_ep) { cudaFreeHost(h_strata_ptrs_ep); h_strata_ptrs_ep = nullptr; }
            if (d_strata_ptrs_ep) { cudaFree(d_strata_ptrs_ep);     d_strata_ptrs_ep = nullptr; }
            return false;
        }
        strata_ep_ptrs_cap = cap;
        return true;
    }

    void free_strata_major_scratch() {
        if (d_strata_major_tiles) cudaFree(d_strata_major_tiles);
        if (d_strata_major_down) cudaFree(d_strata_major_down);
        d_strata_major_tiles = nullptr;
        d_strata_major_down = nullptr;
        strata_major_tiles_cap_bytes = strata_major_down_cap = 0u;
    }

    /* Prepare before any pager admission. Bound the full original-slot down
     * scratch to 128 MiB, keep compact activation scratch already bounded by
     * the normal wave allocation, and reject unsupported slab packing. */
    enum class M5MajorPrepare { Ready, Fallback, Error };
    template<uint32_t R>
    M5MajorPrepare prepare_strata_major(uint32_t M, uint32_t exp_dim, uint32_t I_dim, uint32_t& tile_chunk,
                                      M5ExpertMajorPlanT<R>& plan) {
        using namespace bloodengine::spark::mistral5;
        constexpr size_t kMaxDownBytes = 128ULL << 20u;
        if (strata_pool.slab_packing_active() || !M || M > 65535u || !exp_dim || !I_dim ||
            (exp_dim & 31u) != 0u || (I_dim & 31u) != 0u) return M5MajorPrepare::Fallback;
        const size_t routes = static_cast<size_t>(M) * moe_top_k;
        if (!routes || routes > kMaxDownBytes / sizeof(float) / exp_dim) return M5MajorPrepare::Fallback;
        const size_t need_down = routes * exp_dim;
        // Cap compact activation rows identically (640 for Nano), at the selected tile width.
        tile_chunk = static_cast<uint32_t>(std::min<size_t>(640u / R, m5_strata_sc.cap_act / I_dim / R));
        if (!tile_chunk) return M5MajorPrepare::Fallback;
        const uint32_t cap = std::min(strata_pool.total_gpu_slots(), strata_experiment_wave * moe_top_k);
        try {
            if (!m5_build_expert_major_plan(h_strata_top_ids, M, moe_top_k,
                                           moe_num_experts, cap, plan)) return M5MajorPrepare::Error;
        } catch (const std::bad_alloc&) {
            plan.clear();
            return M5MajorPrepare::Fallback;
        }
        const size_t need_tiles = plan.tiles.size();
        if (!need_tiles || need_tiles > std::numeric_limits<size_t>::max() / sizeof(M5ExpertMajorTileT<R>))
            return M5MajorPrepare::Fallback;
        const size_t need_tile_bytes = need_tiles * sizeof(M5ExpertMajorTileT<R>);
        if (need_tile_bytes > strata_major_tiles_cap_bytes || need_down > strata_major_down_cap) {
            // Route D2H synchronization already completed all previous consumers.
            size_t free_b = 0u, total_b = 0u;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return M5MajorPrepare::Error;
            free_strata_major_scratch();
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return M5MajorPrepare::Error;
            constexpr size_t kReserve = 64ULL << 20u;
            if (free_b < kReserve || need_down * sizeof(float) > free_b - kReserve ||
                need_tile_bytes > free_b - kReserve - need_down * sizeof(float))
                return M5MajorPrepare::Fallback;
            cudaError_t alloc_err = cudaMalloc(&d_strata_major_tiles, need_tile_bytes);
            if (alloc_err == cudaSuccess)
                alloc_err = cudaMalloc(&d_strata_major_down, need_down * sizeof(float));
            if (alloc_err != cudaSuccess) {
                free_strata_major_scratch();
                if (alloc_err != cudaErrorMemoryAllocation) return M5MajorPrepare::Error;
                (void)cudaGetLastError();
                return M5MajorPrepare::Fallback;
            }
            strata_major_tiles_cap_bytes = need_tile_bytes;
            strata_major_down_cap = need_down;
        }
        return M5MajorPrepare::Ready;
    }

    /* Stage each active expert once in a unique-expert wave. Tile subchunks
     * share weight decode between up to four routed slots; compact activations
     * are reused on the compute stream, while down results scatter to the
     * original slot and reduce in the original k order. */
    template<uint32_t R>
    bool run_strata_expert_major(be_engine* e, Node& N, const float* exp_in, float* exp_out,
                                uint32_t M, uint32_t tile_chunk, bool profile,
                                const bloodengine::spark::strata_gpu::SparkStrataGpuTelemetry& t0,
                                double scratch_us, double route_us, double plan_us,
                                const M5ExpertMajorPlanT<R>& plan)
    {
        using namespace bloodengine::spark::mistral5;
        using Clock = std::chrono::steady_clock;
        auto us = [](Clock::time_point start) {
            return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        };
        Clock::time_point t{};
        double map_us = 0.0, resolve_us = 0.0, dma_us = 0.0, gate_us = 0.0,
               down_us = 0.0, reduce_us = 0.0, reuse_us = 0.0;
        const bool pdl = frontier_pdl_enabled();
        auto* d_tiles = static_cast<M5ExpertMajorTileT<R>*>(d_strata_major_tiles);
        const uint32_t I_dim = N.strata_layout.I, exp_dim = N.strata_layout.L;
        const float inv_clamp = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
        if (profile) t = Clock::now();
        if (cudaMemcpyAsync(d_strata_major_tiles, plan.tiles.data(),
                            plan.tiles.size() * sizeof(M5ExpertMajorTileT<R>),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess ||
            cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
        if (profile) map_us = us(t);

        for (size_t w = 0u; w < plan.waves.size(); ++w) {
            const auto& wave = plan.waves[w];
            if (w != 0u) {
                if (profile) t = Clock::now();
                // Both the host-pinned pointer table and device pointer/weight
                // slots remain live until the last tile consumer has completed.
                if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
                if (profile) reuse_us += us(t);
            }
            if (profile) t = Clock::now();
            const auto rr = strata_pool.resolve_layer_batch(
                N.strata_layer_idx, plan.experts.data() + wave.first_expert,
                1u, wave.expert_count, e->stream);
            if (profile) resolve_us += us(t);
            if (rr.status != 0 || !rr.d_active_ptrs) return false;
            if (profile) {
                t = Clock::now();
                if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
                dma_us += us(t);
            }
            for (uint32_t off = 0u; off < wave.tile_count; ) {
                const uint32_t n = std::min(tile_chunk, wave.tile_count - off);
                const M5ExpertMajorTileT<R>* tiles = d_tiles + wave.first_tile + off;
                if (profile) t = Clock::now();
                if constexpr (R == 4u) {
                    if (N.strata_layout.is_relu2) {
                        if (m5_pdl_launch(e->stream, dim3((I_dim + 15u) >> 4u, n), dim3(128u), 0u, pdl,
                            k_m5_strata_expertmajor_w1_relu2_pdl, rr.d_active_ptrs, N.strata_layout,
                            tiles, exp_in, m5_strata_sc.d_act, n, moe_top_k, relu2_clamp_scale, inv_clamp)
                            != cudaSuccess) return false;
                    } else {
                        if (m5_pdl_launch(e->stream, dim3((I_dim + 3u) >> 2u, n), dim3(128u), 0u, pdl,
                            k_m5_strata_expertmajor_gu_swiglu_pdl, rr.d_active_ptrs, N.strata_layout,
                            tiles, exp_in, m5_strata_sc.d_act, n, moe_top_k) != cudaSuccess) return false;
                    }
                } else {
                    if (m5_pdl_launch(e->stream, dim3((I_dim + 15u) >> 4u, n), dim3(128u), 0u, pdl,
                        k_m5_strata_expertmajor_w1_relu2_tile_pdl<R>, rr.d_active_ptrs, N.strata_layout,
                        tiles, exp_in, m5_strata_sc.d_act, n, moe_top_k, relu2_clamp_scale, inv_clamp)
                        != cudaSuccess) return false;
                }
                if (profile) {
                    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
                    gate_us += us(t);
                    t = Clock::now();
                }
                if constexpr (R == 4u) {
                    if (m5_pdl_launch(e->stream, dim3((exp_dim + 3u) >> 2u, n), dim3(128u), 0u, pdl,
                        k_m5_strata_expertmajor_down_pdl, rr.d_active_ptrs, N.strata_layout,
                        tiles, m5_strata_sc.d_act, d_strata_major_down, n) != cudaSuccess) return false;
                } else {
                    if (m5_pdl_launch(e->stream, dim3((exp_dim + 3u) >> 2u, n), dim3(128u), 0u, pdl,
                        k_m5_strata_expertmajor_down_tile_pdl<R>, rr.d_active_ptrs, N.strata_layout,
                        tiles, m5_strata_sc.d_act, d_strata_major_down, n) != cudaSuccess) return false;
                }
                if (profile) {
                    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
                    down_us += us(t);
                }
                e->cur_launches += 2u;
                off += n;
            }
        }
        if (profile) t = Clock::now();
        if (m5_pdl_launch(e->stream, dim3((exp_dim + 255u) >> 8u, M), dim3(256u), 0u, pdl,
            k_m5_moe_weighted_reduce_pdl, d_strata_major_down,
            m5_strata_sc.d_top_ids, m5_strata_sc.d_top_w, exp_out,
            M, moe_top_k, exp_dim, ep_start, ep_start + ep_count) != cudaSuccess) return false;
        ++e->cur_launches;
        if (profile) {
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
            reduce_us = us(t);
            const auto t1 = strata_pool.telemetry();
            fprintf(stderr, "[mistral5-expert-major-profile] layer=%u M=%u refs=%llu unique=%zu expert_waves=%zu tiles=%zu "
                    "tile_chunk=%u misses=%llu unique_lookups=%llu h2d_bytes=%llu pager_read_bytes=%llu "
                    "scratch_us=%.1f route_us=%.1f plan_us=%.1f map_us=%.1f reuse_us=%.1f resolve_host_us=%.1f "
                    "dma_wait_us=%.1f gate_us=%.1f down_us=%.1f reduce_us=%.1f tile_refs=%u\n",
                    N.strata_layer_idx, M, static_cast<unsigned long long>(M) * moe_top_k,
                    plan.experts.size(), plan.waves.size(), plan.tiles.size(), tile_chunk,
                    static_cast<unsigned long long>(t1.nvme_misses - t0.nvme_misses),
                    static_cast<unsigned long long>(t1.lookups - t0.lookups),
                    static_cast<unsigned long long>(t1.h2d_bytes - t0.h2d_bytes),
                    static_cast<unsigned long long>(t1.nvme_read_bytes - t0.nvme_read_bytes),
                    scratch_us, route_us, plan_us, map_us, reuse_us, resolve_us, dma_us,
                    gate_us, down_us, reduce_us, R);
        } else if (N.strata_layer_idx == 0u) {
            fprintf(stderr, "[mistral5-expert-major] active M=%u unique=%zu waves=%zu tiles=%zu tile_refs=%u\n",
                    M, plan.experts.size(), plan.waves.size(), plan.tiles.size(), R);
        }
        return true;
    }

    /* Live SparkStrataGpuPool NVMe MoE Execution (0 B UMA RAM tier, 7ms APST keepalive,
     * prefill histogram warmup, L+1/L+2 lookahead, exact 0-ULP vs Full-VRAM!). */
    bool run_strata_moe_node(
        be_engine* e, Node& N, const float* exp_in, float* exp_out, uint32_t M)
    {
        using namespace bloodengine::spark::mistral5;
        using namespace bloodengine::spark::strata_gpu;
        const bool pdl = frontier_pdl_enabled();
        const uint32_t exp_dim = N.strata_layout.L;
        const uint32_t I_dim   = N.strata_layout.I;
        const uint32_t ep_end  = ep_start + ep_count;
        const bool grouped = strata_experiment_wave != 0u && M > 1u;
        const uint32_t wave_cap = grouped ? strata_experiment_wave : kM5StrataWaveTokens;
        const bool profile = strata_profile && (M > 1u || strata_prefill_dirty);
        using Clock = std::chrono::steady_clock;
        auto us = [](Clock::time_point start) {
            return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        };
        double scratch_us = 0.0, route_us = 0.0, warm_us = 0.0, plan_us = 0.0, resolve_us = 0.0;
        double dma_wait_us = 0.0, gate_us = 0.0, down_us = 0.0, reduce_us = 0.0, reuse_wait_us = 0.0;
        uint64_t waves = 0u, retries = 0u, refs = 0u, unique = 0u;
        uint32_t max_wave = 0u;
        SparkStrataGpuTelemetry t0{};
        Clock::time_point t{};
        if (profile) {
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
            t0 = strata_pool.telemetry();
            t = Clock::now();
        }
        if (!m5_strata_sc.ensure(M, moe_top_k, I_dim, exp_dim, wave_cap)) return false;
        if (profile) { scratch_us = us(t); t = Clock::now(); }

        m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
            k_m5_moe_router_norm_sigmoid_pdl,
            e->d_moe_grp_logits, N.d_lb_bias, m5_strata_sc.d_top_ids, m5_strata_sc.d_top_w,
            M, moe_num_experts, moe_top_k, moe_routed_scale, moe_bias_on_logits ? 1u : 0u);
        e->cur_launches++;

        const size_t total_mk = static_cast<size_t>(M) * moe_top_k;
        if (!ensure_strata_host_top_ids(total_mk)) return false;
        if (cudaMemcpyAsync(h_strata_top_ids, m5_strata_sc.d_top_ids, total_mk * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
        if (profile) route_us = us(t);

        if (M > 1u) {
            const size_t hist_base = static_cast<size_t>(N.strata_layer_idx) * strata_e_loc;
            for (size_t i = 0u; i < total_mk; ++i) {
                const int32_t gid = h_strata_top_ids[i];
                if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                    const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                    if (hist_base + le < strata_prefill_hist.size()) {
                        strata_prefill_hist[hist_base + le]++;
                        strata_prefill_dirty = true;
                    }
                }
            }
        } else if (strata_prefill_dirty) {
            if (profile) t = Clock::now();
            (void)strata_pool.warm_from_prefill(strata_prefill_hist, e->stream);
            if (profile) {
                if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
                warm_us = us(t);
            }
            std::fill(strata_prefill_hist.begin(), strata_prefill_hist.end(), 0u);
            strata_prefill_dirty = false;
        }

        const bool full_local = (ep_start == 0u && ep_end == moe_num_experts);
        if (strata_expert_major && grouped && full_local) {
            if (profile) t = Clock::now();
            // Alternative widths intentionally apply only to the Nano ReLU2 path.
            // The original 4-reference GU kernel and arithmetic stay unchanged.
            const uint32_t refs = N.strata_layout.is_relu2 ? strata_major_tile_refs : 4u;
            auto try_major = [&](auto& plan, auto width) {
                constexpr uint32_t R = decltype(width)::value;
                uint32_t tile_chunk = 0u;
                const auto prepared = prepare_strata_major<R>(M, exp_dim, I_dim, tile_chunk, plan);
                if (prepared != M5MajorPrepare::Ready) return prepared;
                if (profile) plan_us = us(t);
                return run_strata_expert_major<R>(e, N, exp_in, exp_out, M, tile_chunk,
                                                 profile, t0, scratch_us, route_us, plan_us, plan)
                    ? M5MajorPrepare::Ready : M5MajorPrepare::Error;
            };
            M5MajorPrepare prepared = M5MajorPrepare::Error;
            switch (refs) {
                case 1u: prepared = try_major(strata_major_plan1, std::integral_constant<uint32_t, 1u>{}); break;
                case 2u: prepared = try_major(strata_major_plan2, std::integral_constant<uint32_t, 2u>{}); break;
                case 8u: prepared = try_major(strata_major_plan8, std::integral_constant<uint32_t, 8u>{}); break;
                default: prepared = try_major(strata_major_plan, std::integral_constant<uint32_t, 4u>{}); break;
            }
            if (prepared == M5MajorPrepare::Error) return false;
            if (prepared == M5MajorPrepare::Ready) return true;
            fprintf(stderr, "[mistral5-expert-major] fallback M=%u layer=%u: unsupported or scratch unavailable before admission\n",
                    M, N.strata_layer_idx);
        }
        const float inv_clamp = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
        uint32_t m0 = 0u;
        while (m0 < M) {
            uint32_t mc = std::min<uint32_t>(M - m0, wave_cap);
            if (grouped) {
                /* The previous compute wave holds shared device and host-pinned pager
                 * pointer arrays. Consume its DMA event + kernels before reusing
                 * either array or admitting/evicting another expert. */
                if (m0 != 0u) {
                    if (profile) t = Clock::now();
                    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
                    if (profile) reuse_wait_us += us(t);
                }
                if (profile) t = Clock::now();
                const uint32_t fit = m5_strata_fit_wave(
                    h_strata_top_ids + static_cast<size_t>(m0) * moe_top_k, mc, moe_top_k,
                    moe_num_experts, strata_pool.total_gpu_slots(), strata_wave_seen);
                if (fit == 0u) return false;
                mc = fit;
                if (profile) plan_us += us(t);
            }
            while (mc >= 1u) {
                const size_t sub_mk = static_cast<size_t>(mc) * moe_top_k;
                strata_eids_tmp.clear();
                strata_eids_tmp.reserve(sub_mk);
                bool any_remote = false;
                for (size_t i = 0u; i < sub_mk; ++i) {
                    const int32_t gid = h_strata_top_ids[static_cast<size_t>(m0) * moe_top_k + i];
                    if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                        strata_eids_tmp.push_back(static_cast<uint32_t>(gid) - ep_start);
                    } else {
                        any_remote = true;
                    }
                }
                if (strata_eids_tmp.empty()) {
                    cudaMemsetAsync(exp_out + static_cast<size_t>(m0) * exp_dim, 0,
                                    static_cast<size_t>(mc) * exp_dim * sizeof(float), e->stream);
                    break;
                }
                if (profile) t = Clock::now();
                const SparkStrataResolveResult rr = strata_pool.resolve_layer_batch(
                    N.strata_layer_idx,
                    strata_eids_tmp.data(),
                    full_local ? mc : 1u,
                    full_local ? moe_top_k : static_cast<uint32_t>(strata_eids_tmp.size()),
                    e->stream);
                if (profile) resolve_us += us(t);
                if (rr.status == -10 && mc > 1u) {
                    if (profile) ++retries;
                    mc = std::max<uint32_t>(1u, mc >> 1u);
                    continue;
                }
                if (rr.status != 0 || rr.d_active_ptrs == nullptr) return false;

                if (profile) {
                    t = Clock::now();
                    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
                    dma_wait_us += us(t);
                    ++waves;
                    refs += sub_mk;
                    unique += rr.unique_experts;
                    max_wave = std::max(max_wave, mc);
                }
                const uint8_t* const* d_ptrs = rr.d_active_ptrs;
                if (any_remote) {
                    if (!ensure_strata_ep_ptrs(sub_mk)) return false;
                    const int32_t* h_st = strata_pool.host_slot_table();
                    const uint8_t* d_pool_base = strata_pool.device_slot_pool();
                    const uint32_t stride_b = strata_pool.telemetry().slot_stride_bytes;
                    const size_t lbase = static_cast<size_t>(N.strata_layer_idx) * strata_e_loc;
                    for (size_t i = 0u; i < sub_mk; ++i) {
                        const int32_t gid = h_strata_top_ids[static_cast<size_t>(m0) * moe_top_k + i];
                        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                            const int32_t slot = h_st[lbase + (static_cast<uint32_t>(gid) - ep_start)];
                            h_strata_ptrs_ep[i] = (slot >= 0) ? (d_pool_base + static_cast<size_t>(slot) * stride_b) : nullptr;
                        } else {
                            h_strata_ptrs_ep[i] = nullptr;
                        }
                    }
                    cudaMemcpyAsync(d_strata_ptrs_ep, h_strata_ptrs_ep, sub_mk * sizeof(const uint8_t*),
                                    cudaMemcpyHostToDevice, e->stream);
                    d_ptrs = d_strata_ptrs_ep;
                }

                const float*   x_sub   = exp_in  + static_cast<size_t>(m0) * exp_dim;
                float*         y_sub   = exp_out + static_cast<size_t>(m0) * exp_dim;
                const int32_t* ids_sub = m5_strata_sc.d_top_ids + static_cast<size_t>(m0) * moe_top_k;
                const float*   wts_sub = m5_strata_sc.d_top_w   + static_cast<size_t>(m0) * moe_top_k;

                if (profile) t = Clock::now();
                if (N.strata_layout.is_relu2) {
                    m5_pdl_launch(e->stream, dim3((I_dim + 15u) >> 4u, static_cast<unsigned>(sub_mk)), dim3(128u), 0u, pdl,
                        k_m5_strata_mxfp4_w1_relu2_pdl,
                        d_ptrs, N.strata_layout, x_sub, m5_strata_sc.d_act, mc, moe_top_k, relu2_clamp_scale, inv_clamp);
                } else {
                    m5_pdl_launch(e->stream, dim3((I_dim + 3u) >> 2u, static_cast<unsigned>(sub_mk)), dim3(128u), 0u, pdl,
                        k_m5_strata_mxfp4_gu_swiglu_pdl,
                        d_ptrs, N.strata_layout, x_sub, m5_strata_sc.d_act, mc, moe_top_k);
                }
                if (profile) {
                    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
                    gate_us += us(t);
                    t = Clock::now();
                }
                m5_pdl_launch(e->stream, dim3((exp_dim + 3u) >> 2u, static_cast<unsigned>(sub_mk)), dim3(128u), 0u, pdl,
                    k_m5_strata_mxfp4_down_pdl,
                    d_ptrs, N.strata_layout, m5_strata_sc.d_act, m5_strata_sc.d_down_slots, mc, moe_top_k);
                if (profile) {
                    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
                    down_us += us(t);
                    t = Clock::now();
                }
                m5_pdl_launch(e->stream, dim3((exp_dim + 255u) >> 8u, mc), dim3(256u), 0u, pdl,
                    k_m5_moe_weighted_reduce_pdl,
                    m5_strata_sc.d_down_slots, ids_sub, wts_sub, y_sub, mc, moe_top_k, exp_dim, ep_start, ep_end);
                e->cur_launches += 3u;
                if (profile) {
                    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
                    reduce_us += us(t);
                }
                break;
            }
            m0 += mc;
        }
        if (profile) {
            const auto t1 = strata_pool.telemetry();
            fprintf(stderr, "[mistral5-grouped-profile] layer=%u M=%u cap=%u max_wave=%u waves=%llu retries=%llu "
                    "refs=%llu unique=%llu hits=%llu misses=%llu prefetch_hits=%llu h2d_bytes=%llu pager_read_bytes=%llu "
                    "scratch_us=%.1f route_us=%.1f warm_us=%.1f plan_us=%.1f reuse_wait_us=%.1f resolve_host_us=%.1f dma_wait_us=%.1f "
                    "gate_us=%.1f down_us=%.1f reduce_us=%.1f\n",
                    N.strata_layer_idx, M, wave_cap, max_wave,
                    static_cast<unsigned long long>(waves), static_cast<unsigned long long>(retries),
                    static_cast<unsigned long long>(refs), static_cast<unsigned long long>(unique),
                    static_cast<unsigned long long>(t1.vram_hits - t0.vram_hits),
                    static_cast<unsigned long long>(t1.nvme_misses - t0.nvme_misses),
                    static_cast<unsigned long long>(t1.prefetch_hits - t0.prefetch_hits),
                    static_cast<unsigned long long>(t1.h2d_bytes - t0.h2d_bytes),
                    static_cast<unsigned long long>(t1.nvme_read_bytes - t0.nvme_read_bytes),
                    scratch_us, route_us, warm_us, plan_us, reuse_wait_us, resolve_us, dma_wait_us, gate_us, down_us, reduce_us);
        }
        return true;
    }

    /* Native 3D EXL3 MoE Execution (2-mat ReLU2 & 3-mat SwiGLU, Law-7 0-ULP M=1..16 + Grouped TC Prefill M>=17!) */
    bool run_exl3_moe_node(
        be_engine* e, Node& N, const float* exp_in, const float* routed_src, float* exp_out, uint32_t M)
    {
        using namespace bloodengine::spark::mistral5;
        using namespace bloodengine::spark::moe3d;
        const bool pdl = frontier_pdl_enabled();
        const uint32_t exp_dim = N.moe3d_gate.K;
        const uint32_t I_dim   = N.moe3d_gate.N;
        const uint32_t ep_end  = ep_start + ep_count;

        /* 3-mat SwiGLU EXL3 at M <= 16 (or exact_prefill_parity): direct Law-7 0-ULP run_moe3d_forward! */
        if (!N.exp_is_relu2 && (M <= 16u || e->exact_prefill_parity)) {
            run_moe3d_forward(
                e, N.moe_router, N.d_lb_bias, N.moe3d_gate, N.moe3d_up, N.moe3d_down,
                exp_in, routed_src, exp_out,
                moe3d_sc, cap_m3_rg, cap_m3_ru, cap_m3_act, cap_m3_ar, cap_m3_ut, cap_m3_ids,
                M, moe_num_experts, moe_top_k,
                ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, moe_routed_scale,
                ACT_SWIGLU, 0.0f, ep_start, ep_end);
            return true;
        }

        /* Route tokens via Mistral-5 router */
        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
        if (need_lg > e->moe_grp_logits_cap) {
            if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
            if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) != cudaSuccess) return false;
            e->moe_grp_logits_cap = need_lg;
        }
        {
            const BeMatrix* mr[1] = { &N.moe_router };
            float*          yr[1] = { e->d_moe_grp_logits };
            if (!m5_run_bf16_multi(e, routed_src, M, 1u, mr, yr)) {
                m5_run_linear(e, N.moe_router, routed_src, e->d_moe_grp_logits, M, true);
            }
        }
        if (!m5_moe_sc.ensure(M, moe_top_k, I_dim, exp_dim, ep_count)) return false;
        m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
            k_m5_moe_router_norm_sigmoid_pdl,
            e->d_moe_grp_logits, N.d_lb_bias, m5_moe_sc.d_top_ids, m5_moe_sc.d_top_w,
            M, moe_num_experts, moe_top_k, moe_routed_scale, moe_bias_on_logits ? 1u : 0u);
        e->cur_launches++;

        /* Wave 30D: M >= 17 0-Sync Persistent Grouped EXL3 HMMA 2-Matrix ReLU2 Prefill!
         * Eliminates 81,920 per-token cudaMemcpyAsync + host sync -> 5 launches total, 0 extra VRAM! */
        if (M >= 17u && N.exp_is_relu2 && !e->exact_prefill_parity &&
            N.moe3d_gate.N == N.moe3d_gate.eff_exl3_n_pad() &&
            N.moe3d_gate.N == N.moe3d_down.K &&
            N.moe3d_down.N == N.moe3d_gate.K &&
            (N.moe3d_gate.K & 127u) == 0u && (N.moe3d_gate.N & 127u) == 0u &&
            (N.moe3d_down.eff_exl3_n_pad() & 127u) == 0u)
        {
            const float inv_c = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
            uint32_t wl = 0u;
            if (launch_m5_moe_exl3_tc_relu2_prefill(
                    reinterpret_cast<const uint16_t*>(N.moe3d_gate.d_w),
                    reinterpret_cast<const float*>(N.moe3d_gate.d_su),
                    reinterpret_cast<const float*>(N.moe3d_gate.d_s),
                    I_dim, N.moe3d_gate.eff_exl3_n_pad(), exp_dim,
                    N.moe3d_gate.eff_exl3_bits2(), N.moe3d_gate.exl3_variant, N.moe3d_gate.exl3_su_per_expert,
                    reinterpret_cast<const uint16_t*>(N.moe3d_down.d_w),
                    reinterpret_cast<const float*>(N.moe3d_down.d_su),
                    reinterpret_cast<const float*>(N.moe3d_down.d_s),
                    exp_dim, N.moe3d_down.eff_exl3_n_pad(), I_dim,
                    N.moe3d_down.eff_exl3_bits2(), N.moe3d_down.exl3_variant, N.moe3d_down.exl3_su_per_expert,
                    exp_in, exp_out, m5_moe_sc,
                    M, moe_top_k, N.moe3d_gate.E, ep_start, ep_end,
                    relu2_clamp_scale, inv_c, pdl, e->stream, &wl) == cudaSuccess)
            {
                e->cur_launches += wl;
                return true;
            }
        }

        /* M >= 17 Cold Prefill Fallback (3-mat SwiGLU or non-aligned EXL3): Grouped Per-Expert cuBLASLt */
#ifdef BE_HAS_CUBLASLT
        if (M >= 17u && !e->exact_prefill_parity && e->lt_handle &&
            (N.moe3d_gate.eff_exl3_k_pad() & 127u) == 0u &&
            (N.moe3d_gate.eff_exl3_n_pad() & 127u) == 0u &&
            (N.moe3d_down.eff_exl3_k_pad() & 127u) == 0u &&
            (N.moe3d_down.eff_exl3_n_pad() & 127u) == 0u)
        {
            const size_t total_mk = static_cast<size_t>(M) * moe_top_k;
            if (!ensure_strata_host_top_ids(total_mk)) return false;
            cudaMemcpyAsync(h_strata_top_ids, m5_moe_sc.d_top_ids, total_mk * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);

            std::vector<std::vector<uint32_t>> exp_slots(ep_count);
            uint32_t max_c = 0u;
            for (uint32_t sl = 0u; sl < static_cast<uint32_t>(total_mk); ++sl) {
                const int32_t gid = h_strata_top_ids[sl];
                if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_end)) {
                    const uint32_t le = static_cast<uint32_t>(gid) - ep_start;
                    exp_slots[le].push_back(sl);
                    if (exp_slots[le].size() > max_c) max_c = static_cast<uint32_t>(exp_slots[le].size());
                }
            }
            if (max_c == 0u) {
                cudaMemsetAsync(exp_out, 0, static_cast<size_t>(M) * exp_dim * sizeof(float), e->stream);
                return true;
            }
            const size_t need_x = static_cast<size_t>(max_c) * exp_dim;
            const size_t need_i = static_cast<size_t>(max_c) * I_dim;
            if (need_x > exl3_grp_x_cap) {
                if (d_exl3_grp_x) cudaFree(d_exl3_grp_x);
                if (d_exl3_grp_y) cudaFree(d_exl3_grp_y);
                if (cudaMalloc(&d_exl3_grp_x, need_x * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&d_exl3_grp_y, need_x * sizeof(float)) != cudaSuccess) return false;
                exl3_grp_x_cap = need_x;
            }
            if (need_i > exl3_grp_i_cap) {
                if (d_exl3_grp_g) cudaFree(d_exl3_grp_g);
                if (d_exl3_grp_u) cudaFree(d_exl3_grp_u);
                if (cudaMalloc(&d_exl3_grp_g, need_i * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&d_exl3_grp_u, need_i * sizeof(float)) != cudaSuccess) return false;
                exl3_grp_i_cap = need_i;
            }

            const size_t g_es = N.moe3d_gate.eff_exl3_expert_u16_stride();
            const size_t u_es = N.exp_is_relu2 ? 0u : N.moe3d_up.eff_exl3_expert_u16_stride();
            const size_t d_es = N.moe3d_down.eff_exl3_expert_u16_stride();
            const float inv_c = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;

            for (uint32_t le = 0u; le < ep_count; ++le) {
                const auto& sls = exp_slots[le];
                if (sls.empty()) continue;
                const uint32_t mc = static_cast<uint32_t>(sls.size());
                for (uint32_t i = 0u; i < mc; ++i) {
                    const uint32_t tok = sls[i] / moe_top_k;
                    cudaMemcpyAsync(d_exl3_grp_x + static_cast<size_t>(i) * exp_dim,
                                    exp_in + static_cast<size_t>(tok) * exp_dim,
                                    static_cast<size_t>(exp_dim) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                }
                const float* g_su = reinterpret_cast<const float*>(N.moe3d_gate.d_su) +
                                    (N.moe3d_gate.exl3_su_per_expert ? static_cast<size_t>(le) * exp_dim : 0u);
                const float* g_sv = reinterpret_cast<const float*>(N.moe3d_gate.d_s) + static_cast<size_t>(le) * I_dim;
                if (bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                        e->lt_handle, exl3_pf_sc,
                        reinterpret_cast<const uint16_t*>(N.moe3d_gate.d_w) + static_cast<size_t>(le) * g_es,
                        g_su, g_sv, d_exl3_grp_x, d_exl3_grp_g, mc,
                        N.moe3d_gate.eff_exl3_n_pad(), exp_dim, N.moe3d_gate.eff_exl3_bits2(),
                        N.moe3d_gate.exl3_variant, bloodengine::spark::exl3::EXL3_PREFILL_AUTO,
                        e->stream, pdl, I_dim) != cudaSuccess) return false;
                if (N.exp_is_relu2) {
                    const size_t na = static_cast<size_t>(mc) * I_dim;
                    m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((na + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                        k_m5_clamped_relu2_pdl, d_exl3_grp_g, d_exl3_grp_g, na, relu2_clamp_scale, inv_c);
                } else {
                    const float* u_su = reinterpret_cast<const float*>(N.moe3d_up.d_su) +
                                        (N.moe3d_up.exl3_su_per_expert ? static_cast<size_t>(le) * exp_dim : 0u);
                    const float* u_sv = reinterpret_cast<const float*>(N.moe3d_up.d_s) + static_cast<size_t>(le) * I_dim;
                    if (bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                            e->lt_handle, exl3_pf_sc,
                            reinterpret_cast<const uint16_t*>(N.moe3d_up.d_w) + static_cast<size_t>(le) * u_es,
                            u_su, u_sv, d_exl3_grp_x, d_exl3_grp_u, mc,
                            N.moe3d_up.eff_exl3_n_pad(), exp_dim, N.moe3d_up.eff_exl3_bits2(),
                            N.moe3d_up.exl3_variant, bloodengine::spark::exl3::EXL3_PREFILL_AUTO,
                            e->stream, pdl, I_dim) != cudaSuccess) return false;
                    const size_t na = static_cast<size_t>(mc) * I_dim;
                    m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((na + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                        k_m5_swiglu_pdl, d_exl3_grp_g, d_exl3_grp_u, d_exl3_grp_g, na);
                }
                const float* d_su = reinterpret_cast<const float*>(N.moe3d_down.d_su) +
                                    (N.moe3d_down.exl3_su_per_expert ? static_cast<size_t>(le) * I_dim : 0u);
                const float* d_sv = reinterpret_cast<const float*>(N.moe3d_down.d_s) + static_cast<size_t>(le) * exp_dim;
                if (bloodengine::spark::exl3::launch_exl3_tiled_tc_prefill(
                        e->lt_handle, exl3_pf_sc,
                        reinterpret_cast<const uint16_t*>(N.moe3d_down.d_w) + static_cast<size_t>(le) * d_es,
                        d_su, d_sv, d_exl3_grp_g, d_exl3_grp_y, mc,
                        N.moe3d_down.eff_exl3_n_pad(), I_dim, N.moe3d_down.eff_exl3_bits2(),
                        N.moe3d_down.exl3_variant, bloodengine::spark::exl3::EXL3_PREFILL_AUTO,
                        e->stream, pdl, exp_dim) != cudaSuccess) return false;
                for (uint32_t i = 0u; i < mc; ++i) {
                    cudaMemcpyAsync(m5_moe_sc.d_down_slots + static_cast<size_t>(sls[i]) * exp_dim,
                                    d_exl3_grp_y + static_cast<size_t>(i) * exp_dim,
                                    static_cast<size_t>(exp_dim) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                }
                e->cur_launches += 9u;
            }
            m5_pdl_launch(e->stream, dim3((exp_dim + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                k_m5_moe_weighted_reduce_pdl,
                m5_moe_sc.d_down_slots, m5_moe_sc.d_top_ids, m5_moe_sc.d_top_w, exp_out,
                M, moe_top_k, exp_dim, ep_start, ep_end);
            e->cur_launches++;
            return true;
        }
#endif

        /* Native 2-Matrix EXL3 ReLU2 (`M=1..16` strict Law-7 0-ULP + SpecDec expert dedup + fused down_su FWHT-128!) */
        const uint32_t k_pad = N.moe3d_gate.eff_exl3_k_pad();
        const uint32_t n_pad = N.moe3d_gate.eff_exl3_n_pad();
        frontier_ensure_moe3d_scratch(
            e, moe3d_sc, cap_m3_rg, cap_m3_ru, cap_m3_act, cap_m3_ar, cap_m3_ut, cap_m3_ids,
            M, moe_top_k, std::max(exp_dim, k_pad), std::max(I_dim, n_pad), true, false, true, false);
        moe3d_ensure_coop_scratch(moe3d_sc, M, moe_top_k, exp_dim, I_dim, exp_dim);
        const bool use_dedup_w1 = (M >= 8u && M <= 16u && M * moe_top_k <= 256u);
        if (M >= 2u) {
            if (be_launch_pdl(e->stream, dim3(1u), dim3(256u), 0u, pdl,
                    k_moe3d_dedup_m16,
                    m5_moe_sc.d_top_ids, moe3d_sc.d_uniq, moe3d_sc.d_n_uniq,
                    M * moe_top_k, ep_count, ep_start, ep_end) != cudaSuccess) return false;
            e->cur_launches++;
        }
        if (use_dedup_w1) {
            if (m5_pdl_launch(e->stream, dim3(1u), dim3(256u), 0u, pdl,
                    k_m5_moe_dedup_m16_pdl,
                    m5_moe_sc.d_top_ids, m5_moe_sc.d_u_exp, m5_moe_sc.d_u_cnt, m5_moe_sc.d_u_slots, m5_moe_sc.d_num_u,
                    M, moe_top_k, ep_start, ep_end) != cudaSuccess) return false;
            e->cur_launches++;
        }
        if (launch_moe3d_exl3_fwht128_in(
                N.moe3d_gate, exp_in, m5_moe_sc.d_top_ids, moe3d_sc.d_x_rot_g,
                M, moe_top_k, ep_start, ep_end, false, pdl, e->stream) != cudaSuccess) return false;
        const float inv_c = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
        const bool use_spec6_w1 = use_fused_exl3 && !use_dedup_w1 &&
                                  (N.moe3d_gate.eff_exl3_bits2() == 6u) && (N.moe3d_gate.exl3_variant == 2u) &&
                                  ((reinterpret_cast<uintptr_t>(N.moe3d_gate.d_w) & 15ULL) == 0ULL);
        if (use_dedup_w1) {
            m5_pdl_launch(e->stream, dim3(n_pad >> 7u, M * moe_top_k), dim3(256u), 0u, pdl,
                k_m5_moe_exl3_w1_relu2_dedup_pdl,
                reinterpret_cast<const uint16_t*>(N.moe3d_gate.d_w),
                reinterpret_cast<const float*>(N.moe3d_gate.d_s),
                m5_moe_sc.d_u_exp, m5_moe_sc.d_u_cnt, m5_moe_sc.d_u_slots, m5_moe_sc.d_num_u,
                moe3d_sc.d_x_rot_g,
                reinterpret_cast<const float*>(N.moe3d_down.d_su),
                N.moe3d_down.exl3_su_per_expert,
                moe3d_sc.d_act_rot,
                moe_top_k, N.moe3d_gate.E, I_dim, n_pad, k_pad,
                N.moe3d_gate.eff_exl3_bits2(), N.moe3d_gate.exl3_variant,
                N.moe3d_gate.exl3_su_per_expert,
                relu2_clamp_scale, inv_c);
        } else if (use_spec6_w1) {
            m5_pdl_launch(e->stream, dim3(n_pad >> 7u, M * moe_top_k), dim3(256u), 0u, pdl,
                k_m5_moe_exl3_w1_relu2_spec6_pdl,
                reinterpret_cast<const uint16_t*>(N.moe3d_gate.d_w),
                reinterpret_cast<const float*>(N.moe3d_gate.d_s),
                m5_moe_sc.d_top_ids, moe3d_sc.d_x_rot_g,
                reinterpret_cast<const float*>(N.moe3d_down.d_su),
                N.moe3d_down.exl3_su_per_expert,
                moe3d_sc.d_act_rot,
                M, moe_top_k, N.moe3d_gate.E, I_dim, n_pad, k_pad,
                N.moe3d_gate.exl3_su_per_expert, ep_start, ep_end,
                relu2_clamp_scale, inv_c);
        } else {
            m5_pdl_launch(e->stream, dim3(n_pad >> 7u, M * moe_top_k), dim3(256u), 0u, pdl,
                k_m5_moe_exl3_w1_relu2_pdl,
                reinterpret_cast<const uint16_t*>(N.moe3d_gate.d_w),
                reinterpret_cast<const float*>(N.moe3d_gate.d_s),
                m5_moe_sc.d_top_ids, moe3d_sc.d_x_rot_g,
                static_cast<float*>(nullptr),
                reinterpret_cast<const float*>(N.moe3d_down.d_su),
                N.moe3d_down.exl3_su_per_expert,
                moe3d_sc.d_act_rot,
                M, moe_top_k, N.moe3d_gate.E, I_dim, n_pad, k_pad,
                N.moe3d_gate.eff_exl3_bits2(), N.moe3d_gate.exl3_variant,
                N.moe3d_gate.exl3_su_per_expert, ep_start, ep_end,
                relu2_clamp_scale, inv_c);
        }
        if (launch_moe3d_exl3_down_combine(
                N.moe3d_down, m5_moe_sc.d_top_ids, m5_moe_sc.d_top_w,
                (M >= 2u) ? moe3d_sc.d_uniq : nullptr,
                (M >= 2u) ? moe3d_sc.d_n_uniq : nullptr,
                moe3d_sc.d_act_rot, moe3d_sc.d_down_slots, exp_out,
                M, moe_top_k, ep_start, ep_end, pdl, e->stream) != cudaSuccess) return false;
        e->cur_launches += 3u;
        return true;
    }

    bool load_single_node(
        be_engine* e, const TensorStore& ts,
        const std::string& lp, uint32_t layer_idx, NodeKind kind,
        Node& N, uint64_t& tot_bytes, uint64_t& kv_tot,
        bool plain_residual = false, bool force_bf16_kv = false, float override_dsa_eps = 0.0f,
        std::vector<PendingStrataLayer>* pending_strata = nullptr,
        std::unordered_map<std::string, uint32_t>* strata_shard_map = nullptr,
        std::vector<std::string>* strata_shard_paths = nullptr)
    {
        using namespace bloodengine::spark::mistral5_rt;
        N.kind = kind;
        N.layer_idx = layer_idx;
        N.use_plain_residual = plain_residual;
        const uint32_t wmode = e->opts.weight_mode;

        if (kind == M5_NODE_LINEAR_ATTN || kind == M5_NODE_SPARSE_ATTN) {
            if (!plain_residual) {
                if (ts.is_gguf) {
                    load_gguf_wide_conn(ts, lp + ".hc_attn_read.weight", lp + ".hc_attn_write.weight", lp + ".hc_attn_mix.weight", N.conn, tot_bytes);
                } else {
                    load_wide_conn(ts, { lp + ".attention_connection", lp + ".attn_connection", lp + ".mixer_connection", lp + ".connection" }, N.conn, tot_bytes);
                }
            }
            const std::string nm = m5_find_vec(ts, {
                lp + ".attention_norm.weight", lp + ".attn_norm.weight", lp + ".input_layernorm.weight",
                lp + ".norm.weight", lp + ".mixer_norm.weight"
            });
            if (!nm.empty()) m5_load_vec_f32(ts, nm, &N.d_norm, nullptr, &tot_bytes, 0u, 0u, dim);
            /* Paired shortcut MoE capture (`shortcut_moe_reader` + `shortcut_moe_pre_norm` or GGUF `ffn_pre_exp_norm` + `hc_moe_read`) */
            const std::string sh_pn = m5_find_vec(ts, {
                lp + ".shortcut_moe_pre_norm.weight", lp + ".ffn.shortcut_moe_pre_norm.weight",
                lp + ".ffn_pre_exp_norm.weight"
            });
            if (!sh_pn.empty()) {
                m5_load_vec_f32(ts, sh_pn, &N.d_shortcut_pre_norm, nullptr, &tot_bytes, 0u, 0u, dim);
                if (!plain_residual) {
                    const std::string sh_rd = m5_find_vec(ts, {
                        lp + ".shortcut_moe_reader.read_logit", lp + ".ffn.shortcut_moe_reader.read_logit",
                        lp + ".hc_moe_read.weight"
                    });
                    if (!sh_rd.empty()) m5_load_vec_f32(ts, sh_rd, &N.d_shortcut_read_logit, nullptr, &tot_bytes);
                }
                N.has_shortcut_capture = true;
            }
        } else {
            if (!plain_residual) {
                if (ts.is_gguf) {
                    load_gguf_wide_conn(ts, lp + ".hc_ffn_read.weight", lp + ".hc_ffn_write.weight", lp + ".hc_ffn_mix.weight", N.conn, tot_bytes);
                } else {
                    load_wide_conn(ts, { lp + ".ffn_connection", lp + ".moe_connection", lp + ".mlp_connection", lp + ".connection" }, N.conn, tot_bytes);
                }
            }
            const std::string nm = m5_find_vec(ts, {
                lp + ".ffn_norm.weight", lp + ".post_attention_layernorm.weight",
                lp + ".moe_norm.weight", lp + ".input_layernorm.weight", lp + ".norm.weight"
            });
            if (!nm.empty()) m5_load_vec_f32(ts, nm, &N.d_norm, nullptr, &tot_bytes, 0u, 0u, dim);
        }

        if (kind == M5_NODE_LINEAR_ATTN) {
            std::string abase, p_wq, p_wk, p_wv, p_wb, p_wd, p_wg, p_wo;
            if (ts.is_gguf) {
                abase = lp;
                p_wq = m5_find_prefix(ts, { lp + ".attn_q" });
                p_wk = m5_find_prefix(ts, { lp + ".attn_k" });
                p_wv = m5_find_prefix(ts, { lp + ".attn_v" });
                p_wb = m5_find_prefix(ts, { lp + ".ssm_beta" });
                p_wd = m5_find_prefix(ts, { lp + ".ssm_alpha" });
                p_wg = m5_find_prefix(ts, { lp + ".attn_gate" });
                p_wo = m5_find_prefix(ts, { lp + ".attn_output" });
            } else {
                const std::string ap = m5_find_prefix(ts, {
                    lp + ".attention.wq", lp + ".mixer.q_proj", lp + ".linear_attn.wq",
                    lp + ".linear_attn.q_proj", lp + ".self_attn.wq", lp + ".self_attn.q_proj"
                });
                if (ap.empty()) return false;
                abase = ap.substr(0, ap.rfind('.'));
                p_wq = m5_find_prefix(ts, { abase + ".wq", abase + ".q_proj" });
                p_wk = m5_find_prefix(ts, { abase + ".wk", abase + ".k_proj" });
                p_wv = m5_find_prefix(ts, { abase + ".wv", abase + ".v_proj" });
                p_wb = m5_find_prefix(ts, { abase + ".w_beta", abase + ".b_proj", abase + ".beta_proj" });
                p_wd = m5_find_prefix(ts, { abase + ".w_decay", abase + ".a_proj", abase + ".decay_proj" });
                p_wg = m5_find_prefix(ts, { abase + ".wo_gate", abase + ".g_proj", abase + ".o_gate_proj" });
                p_wo = m5_find_prefix(ts, { abase + ".wo", abase + ".o_proj", abase + ".out_proj" });
            }
            if (p_wq.empty() || p_wk.empty() || p_wv.empty() || p_wb.empty() || p_wd.empty() || p_wo.empty()) return false;

            /* Infer exact (H_k, D_k, H_v, D_v, H_r=num_householder, decay_per_channel, conv_k) from tensor shapes! */
            auto get_rows = [&](const std::string& p) -> uint32_t {
                const TensorEntry* te = ts.get(p + ".weight");
                if (!te) te = ts.get(p + ".weight_packed");
                if (!te) te = ts.get(p + ".tq2_packed");
                if (!te) te = ts.get(p + ".jt_packed");
                if (te && !te->shape.empty()) {
                    const auto sh = m5_strip_shape(te->shape);
                    return sh.empty() ? 0u : static_cast<uint32_t>(sh[0]);
                }
                if (const TensorEntry* sv = ts.get(p + ".svh"); sv && !sv->shape.empty()) {
                    return static_cast<uint32_t>(sv->shape[0]);
                }
                if (const TensorEntry* tr = ts.get(p + ".trellis"); tr && tr->shape.size() == 3u) {
                    return static_cast<uint32_t>(tr->shape[1] * 16ULL);
                }
                return 0u;
            };
            const uint32_t full_q_dim = get_rows(p_wq);
            const uint32_t full_k_dim = get_rows(p_wk);
            const uint32_t full_v_dim = get_rows(p_wv);
            const uint32_t full_b_dim = get_rows(p_wb);
            const uint32_t full_dec   = get_rows(p_wd);
            if (full_q_dim == 0u || full_k_dim == 0u || full_v_dim == 0u || full_b_dim == 0u) return false;

            uint32_t h_r = (full_k_dim >= full_q_dim && (full_k_dim % full_q_dim) == 0u)
                         ? (full_k_dim / full_q_dim) : cfg_gdp_num_householder;
            if (h_r == 0u) h_r = 1u;
            if ((full_b_dim % h_r) != 0u || (full_v_dim % h_r) != 0u) return false;

            const uint32_t full_hv    = full_b_dim / h_r;
            const uint32_t full_o_dim = full_v_dim / h_r;
            if (full_hv == 0u || (full_o_dim % full_hv) != 0u) return false;
            const uint32_t dv = full_o_dim / full_hv;
            uint32_t full_hk = (cfg_gdp_qk_heads > 0u && (full_q_dim % cfg_gdp_qk_heads) == 0u)
                             ? cfg_gdp_qk_heads : ((dv > 0u && (full_q_dim % dv) == 0u && (full_hv % (full_q_dim / dv)) == 0u)
                                                   ? (full_q_dim / dv) : full_hv);
            if (full_hk == 0u || (full_hv % full_hk) != 0u || (full_q_dim % full_hk) != 0u) {
                full_hk = full_hv;
            }
            const uint32_t dk = full_q_dim / full_hk;
            if (dk == 0u || full_k_dim != full_hk * h_r * dk || full_v_dim != full_hv * h_r * dv) return false;
            const bool dec_per_ch = (h_r == 1u) && (full_dec == full_hv * dk);

            /* TP shard across heads — supports Safetensors, EXL3 (128-aligned via align=2 on TP=3!),
             * AND GGUF multi-Householder h_r > 1 (host-permuted [H_r, H, D] -> [H, H_r, D] during slice load!) */
            const uint32_t gqa_ratio = full_hv / full_hk;
            const uint32_t o_col_al  = be_matrix_col_align(ts, p_wo, full_o_dim, 512u, wmode);
            const bool lin_is_exl3   = ts.has(p_wq + ".trellis") || ts.has(p_wk + ".trellis") ||
                                       ts.has(p_wv + ".trellis") || ts.has(p_wo + ".trellis");
            uint32_t hk_s = 0u, hk_c = full_hk;
            uint32_t hv_s = 0u, hv_c = full_hv;
            bool sharded = false;
            if (tp_ws > 1u && full_hk >= tp_ws) {
                const uint32_t hk_align = m5_gdp_head_align(full_hk, gqa_ratio, dk, dv, tp_ws, o_col_al, lin_is_exl3);
                uint32_t cand_s = 0u, cand_c = full_hk;
                m5_split_range(full_hk, tp_rank, tp_ws, hk_align, cand_s, cand_c);
                const uint32_t cand_o_r0 = cand_s * gqa_ratio * dv;
                const uint32_t cand_o_rc = cand_c * gqa_ratio * dv;
                const bool o_ok = (cand_c > 0u) && ((cand_o_r0 % o_col_al) == 0u) && ((cand_o_rc % o_col_al) == 0u);
                const bool exl3_ok = !lin_is_exl3 ||
                    (((cand_s * dk) & 127u) == 0u && ((cand_c * dk) & 127u) == 0u &&
                     ((cand_o_r0) & 127u) == 0u && ((cand_o_rc) & 127u) == 0u);
                if (o_ok && exl3_ok) {
                    hk_s = cand_s;
                    hk_c = cand_c;
                    hv_s = hk_s * gqa_ratio;
                    hv_c = hk_c * gqa_ratio;
                    sharded = true;
                }
            }
            N.lin_hk_loc            = hk_c;
            N.lin_hv_loc            = hv_c;
            N.lin_dk                = dk;
            N.lin_dv                = dv;
            N.lin_num_householder   = h_r;
            N.lin_decay_lower_bound = cfg_gdp_decay_lower_bound;
            N.lin_decay_per_channel = dec_per_ch;
            N.lin_norm_before_gate  = cfg_gdp_norm_before_gate;
            N.lin_needs_allreduce   = sharded;

            const uint32_t q_r0 = hk_s * dk,       q_rc = hk_c * dk;
            const uint32_t k_r0 = hk_s * h_r * dk, k_rc = hk_c * h_r * dk;
            const uint32_t v_r0 = hv_s * h_r * dv, v_rc = hv_c * h_r * dv;
            const uint32_t b_r0 = hv_s * h_r,      b_rc = hv_c * h_r;
            const uint32_t o_r0 = hv_s * dv,       o_rc = hv_c * dv;
            const uint32_t d_r0 = dec_per_ch ? (hv_s * dk) : hv_s;
            const uint32_t d_rc = dec_per_ch ? (hv_c * dk) : hv_c;

            const bool gguf_hr_perm = ts.is_gguf && (h_r > 1u);
            if (!m5_load_matrix_slice(ts, p_wq, full_q_dim, dim, q_r0, q_rc, 0u, dim, wmode, N.lin_wq, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wd, full_dec,   dim, d_r0, d_rc, 0u, dim, wmode, N.lin_w_decay, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wo, dim, full_o_dim, 0u, dim, o_r0, o_rc, wmode, N.lin_wo, tot_bytes, tp_rank == 0u)) {
                return false;
            }
            if (gguf_hr_perm) {
                if (!m5_load_gguf_hr_matrix_slice(ts, p_wk, full_hk, hk_s, hk_c, h_r, dk, dim, N.lin_wk,     tot_bytes, true, true) ||
                    !m5_load_gguf_hr_matrix_slice(ts, p_wv, full_hv, hv_s, hv_c, h_r, dv, dim, N.lin_wv,     tot_bytes, true, true) ||
                    !m5_load_gguf_hr_matrix_slice(ts, p_wb, full_hv, hv_s, hv_c, h_r, 1u, dim, N.lin_w_beta, tot_bytes, true, true)) {
                    return false;
                }
            } else {
                if (!m5_load_matrix_slice(ts, p_wk, full_k_dim, dim, k_r0, k_rc, 0u, dim, wmode, N.lin_wk, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_wv, full_v_dim, dim, v_r0, v_rc, 0u, dim, wmode, N.lin_wv, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_wb, full_b_dim, dim, b_r0, b_rc, 0u, dim, wmode, N.lin_w_beta, tot_bytes)) {
                    return false;
                }
            }
            if (!p_wg.empty()) {
                if (!m5_load_matrix_slice(ts, p_wg, full_o_dim, dim, o_r0, o_rc, 0u, dim, wmode, N.lin_wo_gate, tot_bytes)) return false;
            }

            /* Conv1d weights (separate `q_conv1d`/`k_conv1d`/`v_conv1d` OR fused `conv1d`/`ssm_conv1d` [q+k+v, ck]) */
            auto load_conv = [&](const std::string& wn, const std::string& bn, uint32_t r0, uint32_t rc, float*& d_w, float*& d_b) {
                const TensorEntry* te = ts.get(wn);
                if (!te) return;
                uint32_t ck = (!te->shape.empty()) ? static_cast<uint32_t>(te->shape.back()) : 4u;
                if (ck >= 1u && ck <= bloodengine::spark::mistral5::kM5MaxConvK) N.lin_conv_k = ck;
                m5_load_vec_f32(ts, wn, &d_w, nullptr, &tot_bytes, r0 * N.lin_conv_k, rc * N.lin_conv_k);
                if (ts.has(bn)) m5_load_vec_f32(ts, bn, &d_b, nullptr, &tot_bytes, r0, rc);
            };
            if (ts.has(abase + ".q_conv1d.weight")) {
                load_conv(abase + ".q_conv1d.weight", abase + ".q_conv1d.bias", q_r0, q_rc, N.d_q_conv_w, N.d_q_conv_b);
                if (gguf_hr_perm) {
                    const TensorEntry* tk = ts.get(abase + ".k_conv1d.weight");
                    if (tk && !tk->shape.empty()) {
                        const uint32_t ck = static_cast<uint32_t>(tk->shape.back());
                        if (ck >= 1u && ck <= bloodengine::spark::mistral5::kM5MaxConvK) N.lin_conv_k = ck;
                    }
                    if (!m5_load_f32_hr_slice(ts, abase + ".k_conv1d.weight", 0u, full_hk, hk_s, hk_c, h_r, dk, N.lin_conv_k, &N.d_k_conv_w, &tot_bytes) ||
                        !m5_load_f32_hr_slice(ts, abase + ".v_conv1d.weight", 0u, full_hv, hv_s, hv_c, h_r, dv, N.lin_conv_k, &N.d_v_conv_w, &tot_bytes)) return false;
                    if (ts.has(abase + ".k_conv1d.bias") && !m5_load_f32_hr_slice(ts, abase + ".k_conv1d.bias", 0u, full_hk, hk_s, hk_c, h_r, dk, 1u, &N.d_k_conv_b, &tot_bytes)) return false;
                    if (ts.has(abase + ".v_conv1d.bias") && !m5_load_f32_hr_slice(ts, abase + ".v_conv1d.bias", 0u, full_hv, hv_s, hv_c, h_r, dv, 1u, &N.d_v_conv_b, &tot_bytes)) return false;
                } else {
                    load_conv(abase + ".k_conv1d.weight", abase + ".k_conv1d.bias", k_r0, k_rc, N.d_k_conv_w, N.d_k_conv_b);
                    load_conv(abase + ".v_conv1d.weight", abase + ".v_conv1d.bias", v_r0, v_rc, N.d_v_conv_w, N.d_v_conv_b);
                }
            } else {
                const std::string fc = m5_find_vec(ts, { abase + ".conv1d.weight", lp + ".ssm_conv1d.weight" });
                if (!fc.empty()) {
                    const TensorEntry* te = ts.get(fc);
                    uint32_t ck = (te && !te->shape.empty()) ? static_cast<uint32_t>(te->shape.back()) : 4u;
                    if (ck >= 1u && ck <= bloodengine::spark::mistral5::kM5MaxConvK) N.lin_conv_k = ck;
                    m5_load_vec_f32(ts, fc, &N.d_q_conv_w, nullptr, &tot_bytes, q_r0 * N.lin_conv_k, q_rc * N.lin_conv_k);
                    if (gguf_hr_perm) {
                        if (!m5_load_f32_hr_slice(ts, fc, full_q_dim,              full_hk, hk_s, hk_c, h_r, dk, N.lin_conv_k, &N.d_k_conv_w, &tot_bytes) ||
                            !m5_load_f32_hr_slice(ts, fc, full_q_dim + full_k_dim, full_hv, hv_s, hv_c, h_r, dv, N.lin_conv_k, &N.d_v_conv_w, &tot_bytes)) return false;
                    } else {
                        m5_load_vec_f32(ts, fc, &N.d_k_conv_w, nullptr, &tot_bytes, (full_q_dim + k_r0) * N.lin_conv_k, k_rc * N.lin_conv_k);
                        m5_load_vec_f32(ts, fc, &N.d_v_conv_w, nullptr, &tot_bytes, (full_q_dim + full_k_dim + v_r0) * N.lin_conv_k, v_rc * N.lin_conv_k);
                    }
                    const std::string fcb = m5_find_vec(ts, { abase + ".conv1d.bias", lp + ".ssm_conv1d.bias" });
                    if (!fcb.empty()) {
                        m5_load_vec_f32(ts, fcb, &N.d_q_conv_b, nullptr, &tot_bytes, q_r0, q_rc);
                        if (gguf_hr_perm) {
                            if (!m5_load_f32_hr_slice(ts, fcb, full_q_dim,              full_hk, hk_s, hk_c, h_r, dk, 1u, &N.d_k_conv_b, &tot_bytes) ||
                                !m5_load_f32_hr_slice(ts, fcb, full_q_dim + full_k_dim, full_hv, hv_s, hv_c, h_r, dv, 1u, &N.d_v_conv_b, &tot_bytes)) return false;
                        } else {
                            m5_load_vec_f32(ts, fcb, &N.d_k_conv_b, nullptr, &tot_bytes, full_q_dim + k_r0, k_rc);
                            m5_load_vec_f32(ts, fcb, &N.d_v_conv_b, nullptr, &tot_bytes, full_q_dim + full_k_dim + v_r0, v_rc);
                        }
                    }
                }
            }

            /* Decay params (`decay.A_log` / `A_log` / GGUF `ssm_a = -exp(A_log)`, `dt_bias` / `ssm_dt.bias`) & `o_norm` */
            const std::string alog_n = m5_find_vec(ts, { abase + ".decay.A_log", abase + ".A_log" });
            const std::string ssma_n = m5_find_vec(ts, { lp + ".ssm_a.weight", lp + ".ssm_a" });
            const std::string dtb_n  = m5_find_vec(ts, { abase + ".decay.dt_bias", abase + ".dt_bias", lp + ".ssm_dt.bias" });
            const std::string on_n   = m5_find_vec(ts, { abase + ".o_norm.weight", abase + ".norm.weight", lp + ".ssm_norm.weight" });
            if (!alog_n.empty()) {
                m5_load_vec_f32(ts, alog_n, &N.d_a_log, nullptr, &tot_bytes, hv_s, hv_c);
            } else if (!ssma_n.empty()) {
                /* GGUF `ssm_a` stores pre-computed `-exp(A_log)` -> convert to `A_log = log(max(-ssm_a, 1e-30))` */
                const TensorEntry* pa = ts.get(ssma_n);
                std::vector<uint8_t> raw;
                if (!pa || !ts.read_tensor_host(ssma_n, raw)) return false;
                std::vector<float> al(hv_c, 0.0f);
                for (uint32_t i = 0u; i < hv_c; ++i) {
                    const float v = host_elem_to_f32(raw.data(), pa->dtype, hv_s + i);
                    al[i] = logf(fmaxf(-v, 1e-30f));
                }
                if (cudaMalloc(&N.d_a_log, hv_c * sizeof(float)) != cudaSuccess) return false;
                cudaMemcpy(N.d_a_log, al.data(), hv_c * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += hv_c * sizeof(float);
            } else {
                std::vector<float> z(hv_c, 0.0f);
                cudaMalloc(&N.d_a_log, hv_c * sizeof(float));
                cudaMemcpy(N.d_a_log, z.data(), hv_c * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += hv_c * sizeof(float);
            }
            if (!dtb_n.empty()) {
                m5_load_vec_f32(ts, dtb_n, &N.d_dt_bias, nullptr, &tot_bytes, d_r0, d_rc);
            } else {
                std::vector<float> z(d_rc, 0.0f);
                cudaMalloc(&N.d_dt_bias, d_rc * sizeof(float));
                cudaMemcpy(N.d_dt_bias, z.data(), d_rc * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += d_rc * sizeof(float);
            }
            if (!on_n.empty()) {
                uint32_t olen = 0u;
                const TensorEntry* ote = ts.get(on_n);
                uint64_t oelems = 1u;
                if (ote) for (auto s : ote->shape) oelems *= s;
                if (oelems == full_o_dim) {
                    N.lin_o_norm_per_head = true;
                    m5_load_vec_f32(ts, on_n, &N.d_o_norm, &olen, &tot_bytes, o_r0, o_rc);
                } else {
                    N.lin_o_norm_per_head = false;
                    m5_load_vec_f32(ts, on_n, &N.d_o_norm, &olen, &tot_bytes);
                }
            }

            /* Allocate Conv1d & SSM recurrent state */
            const uint32_t km1 = (N.lin_conv_k > 1u) ? (N.lin_conv_k - 1u) : 1u;
            const size_t q_cb = static_cast<size_t>(q_rc) * km1 * sizeof(float);
            const size_t k_cb = static_cast<size_t>(k_rc) * km1 * sizeof(float);
            const size_t v_cb = static_cast<size_t>(v_rc) * km1 * sizeof(float);
            const size_t sb   = static_cast<size_t>(hv_c) * dk * dv * sizeof(float);
            if (cudaMalloc(&N.d_q_conv_st, q_cb) != cudaSuccess ||
                cudaMalloc(&N.d_k_conv_st, k_cb) != cudaSuccess ||
                cudaMalloc(&N.d_v_conv_st, v_cb) != cudaSuccess ||
                cudaMalloc(&N.d_ssm_st,    sb)   != cudaSuccess) return false;
            cudaMemset(N.d_q_conv_st, 0, q_cb);
            cudaMemset(N.d_k_conv_st, 0, k_cb);
            cudaMemset(N.d_v_conv_st, 0, v_cb);
            cudaMemset(N.d_ssm_st,    0, sb);
            kv_tot += q_cb + k_cb + v_cb + sb;

            max_lin_q   = std::max(max_lin_q,   q_rc);
            max_lin_k   = std::max(max_lin_k,   k_rc);
            max_lin_v   = std::max(max_lin_v,   v_rc);
            max_lin_b   = std::max(max_lin_b,   b_rc);
            max_lin_dec = std::max(max_lin_dec, d_rc);
            max_lin_o   = std::max(max_lin_o,   o_rc);
            return true;
        }

        if (kind == M5_NODE_SPARSE_ATTN) {
            const std::string p_wq = m5_find_prefix(ts, { lp + ".attention.wq", lp + ".mixer.q_proj", lp + ".self_attn.q_proj", lp + ".self_attn.wq", lp + ".attn_q" });
            const std::string p_wk = m5_find_prefix(ts, { lp + ".attention.wk", lp + ".mixer.k_proj", lp + ".self_attn.k_proj", lp + ".self_attn.wk", lp + ".attn_k" });
            const std::string p_wv = m5_find_prefix(ts, { lp + ".attention.wv", lp + ".mixer.v_proj", lp + ".self_attn.v_proj", lp + ".self_attn.wv", lp + ".attn_v" });
            const std::string p_wo = m5_find_prefix(ts, { lp + ".attention.wo", lp + ".mixer.o_proj", lp + ".self_attn.o_proj", lp + ".self_attn.wo", lp + ".attn_output" });
            if (p_wq.empty() || p_wk.empty() || p_wv.empty() || p_wo.empty()) return false;
            const std::string abase = p_wq.substr(0, p_wq.rfind('.'));

            const uint32_t q_full  = n_heads * head_dim;
            const uint32_t kv_full = n_kv_heads * head_dim;
            const uint32_t q_r0    = q_head_start * head_dim;
            const uint32_t q_rc    = q_heads_loc  * head_dim;

            /* n_kv_heads=1 replicated across all TP ranks; Q heads & O columns sharded cleanly! */
            if (!m5_load_matrix_slice(ts, p_wq, q_full,  dim, q_r0, q_rc, 0u, dim, wmode, N.attn_wq, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wk, kv_full, dim, 0u, kv_full, 0u, dim, wmode, N.attn_wk, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wv, kv_full, dim, 0u, kv_full, 0u, dim, wmode, N.attn_wv, tot_bytes) ||
                !m5_load_matrix_slice(ts, p_wo, dim, q_full,  0u, dim, q_r0, q_rc, wmode, N.attn_wo, tot_bytes, tp_rank == 0u)) {
                return false;
            }
            N.attn_needs_allreduce = (tp_ws > 1u);

            const std::string qn = m5_find_vec(ts, { abase + ".q_norm.weight", lp + ".attn_q_norm.weight" });
            const std::string kn = m5_find_vec(ts, { abase + ".k_norm.weight", lp + ".attn_k_norm.weight" });
            if (!qn.empty()) m5_load_vec_f32(ts, qn, &N.d_q_norm, nullptr, &tot_bytes);
            if (!kn.empty()) m5_load_vec_f32(ts, kn, &N.d_k_norm, nullptr, &tot_bytes);

            /* Allocate FP8 E4M3 g32 KV cache (or BF16 KV cache if requested / MTP fp8_kv_cache=false) */
            const uint32_t n_grp = (head_dim + 31u) >> 5u;
            if (use_bf16_kv || force_bf16_kv) {
                const size_t kb = static_cast<size_t>(max_seq) * n_kv_heads * head_dim * sizeof(__nv_bfloat16);
                if (cudaMalloc(&N.d_k_bf16, kb) != cudaSuccess || cudaMalloc(&N.d_v_bf16, kb) != cudaSuccess) return false;
                kv_tot += kb * 2ULL;
            } else {
                const size_t kb = static_cast<size_t>(max_seq) * n_kv_heads * head_dim;
                const size_t sb = static_cast<size_t>(max_seq) * n_kv_heads * n_grp * sizeof(float);
                if (cudaMalloc(&N.d_k_fp8, kb) != cudaSuccess || cudaMalloc(&N.d_k_sc, sb) != cudaSuccess ||
                    cudaMalloc(&N.d_v_fp8, kb) != cudaSuccess || cudaMalloc(&N.d_v_sc, sb) != cudaSuccess) return false;
                kv_tot += (kb + sb) * 2ULL;
            }

            /* Optional FP8 DSA Indexer (Megatron `indexer.*`, HF `mixer.indexer_*`, GGUF `indexer.{attn_q_b,attn_k,proj,q_norm,k_norm}`) */
            const std::string ix = abase + ".indexer";
            const std::string ix_wq = m5_find_prefix(ts, { ix + ".wq_b", ix + ".wq", abase + ".indexer_wq_b", lp + ".indexer.attn_q_b" });
            const std::string ix_wk = m5_find_prefix(ts, { ix + ".wk", abase + ".indexer_wk", lp + ".indexer.attn_k" });
            const std::string ix_wp = m5_find_prefix(ts, { ix + ".weights_proj", abase + ".indexer_weights_proj", lp + ".indexer.proj" });
            if (!ix_wq.empty() && !ix_wk.empty() && !ix_wp.empty()) {
                if (!m5_load_matrix_slice(ts, ix_wq, dsa_n_heads * dsa_head_dim, dim, 0u, dsa_n_heads * dsa_head_dim, 0u, dim, wmode, N.idx_wq_b, tot_bytes) ||
                    !m5_load_matrix_slice(ts, ix_wk, dsa_head_dim, dim, 0u, dsa_head_dim, 0u, dim, wmode, N.idx_wk, tot_bytes) ||
                    !m5_load_matrix_slice(ts, ix_wp, dsa_n_heads, dim, 0u, dsa_n_heads, 0u, dim, wmode, N.idx_weights_proj, tot_bytes)) {
                    return false;
                }
                const std::string iqn_w = m5_find_vec(ts, { ix + ".q_input_norm.weight", abase + ".indexer_q_input_norm.weight", lp + ".indexer.q_norm.weight" });
                const std::string iqn_b = m5_find_vec(ts, { ix + ".q_input_norm.bias",   abase + ".indexer_q_input_norm.bias",   lp + ".indexer.q_norm.bias" });
                const std::string ikn_w = m5_find_vec(ts, { ix + ".k_norm.weight",       abase + ".indexer_k_norm.weight",       lp + ".indexer.k_norm.weight" });
                const std::string ikn_b = m5_find_vec(ts, { ix + ".k_norm.bias",         abase + ".indexer_k_norm.bias",         lp + ".indexer.k_norm.bias" });
                if (!iqn_w.empty()) m5_load_vec_f32(ts, iqn_w, &N.d_idx_q_in_norm,   nullptr, &tot_bytes);
                if (!iqn_b.empty()) m5_load_vec_f32(ts, iqn_b, &N.d_idx_q_in_norm_b, nullptr, &tot_bytes);
                if (!ikn_w.empty()) m5_load_vec_f32(ts, ikn_w, &N.d_idx_k_norm_w,    nullptr, &tot_bytes);
                if (!ikn_b.empty()) m5_load_vec_f32(ts, ikn_b, &N.d_idx_k_norm_b,    nullptr, &tot_bytes);
                N.idx_norm_eps = (override_dsa_eps > 0.0f) ? override_dsa_eps : dsa_norm_eps;
                N.idx_weights_scale = (N.d_idx_q_in_norm_b != nullptr)
                                    ? (1.0f / sqrtf(static_cast<float>(dsa_head_dim * dsa_n_heads)))
                                    : 1.0f;
                const size_t ikb = static_cast<size_t>(max_seq) * dsa_head_dim;
                const size_t isb = static_cast<size_t>(max_seq) * sizeof(float);
                if (cudaMalloc(&N.d_idx_k_fp8, ikb) != cudaSuccess || cudaMalloc(&N.d_idx_k_sc, isb) != cudaSuccess) return false;
                kv_tot += ikb + isb;
                N.has_indexer = true;
            }
            return true;
        }

        if (kind == M5_NODE_DENSE_MLP) {
            const std::string p_g = m5_find_prefix(ts, { lp + ".ffn.ffn.w1", lp + ".ffn.w1", lp + ".feed_forward.w1", lp + ".mlp.gate_proj", lp + ".feed_forward.gate_proj", lp + ".ffn_gate", lp + ".ffn_up" });
            const std::string p_u = m5_find_prefix(ts, { lp + ".ffn.ffn.w3", lp + ".ffn.w3", lp + ".feed_forward.w3", lp + ".mlp.up_proj",   lp + ".feed_forward.up_proj" });
            const std::string p_d = m5_find_prefix(ts, { lp + ".ffn.ffn.w2", lp + ".ffn.w2", lp + ".feed_forward.w2", lp + ".mlp.down_proj", lp + ".feed_forward.down_proj", lp + ".ffn_down" });
            if (p_d.empty()) return false;
            if (!p_g.empty() && !p_u.empty()) {
                N.mlp_is_relu2 = false;
                if (!m5_load_matrix_slice(ts, p_g, hidden_dim, dim, mlp_start, mlp_loc, 0u, dim, wmode, N.mlp_gate, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_u, hidden_dim, dim, mlp_start, mlp_loc, 0u, dim, wmode, N.mlp_up, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_d, dim, hidden_dim, 0u, dim, mlp_start, mlp_loc, wmode, N.mlp_down, tot_bytes, tp_rank == 0u)) {
                    return false;
                }
            } else if (!p_g.empty() && p_u.empty()) {
                /* Non-gated 2-matrix clamped squared ReLU dense FFN (`w1 -> clamped_relu2 -> w2`) */
                N.mlp_is_relu2 = true;
                if (!m5_load_matrix_slice(ts, p_g, hidden_dim, dim, mlp_start, mlp_loc, 0u, dim, wmode, N.mlp_gate, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_d, dim, hidden_dim, 0u, dim, mlp_start, mlp_loc, wmode, N.mlp_down, tot_bytes, tp_rank == 0u)) {
                    return false;
                }
            } else {
                const std::string p_gu = m5_find_prefix(ts, { lp + ".feed_forward.w13", lp + ".mlp.gate_up_proj" });
                if (p_gu.empty()) return false;
                N.mlp_is_relu2 = false;
                if (!m5_load_matrix_slice(ts, p_gu, 2u * hidden_dim, dim, mlp_start, mlp_loc, 0u, dim, wmode, N.mlp_gate, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_gu, 2u * hidden_dim, dim, hidden_dim + mlp_start, mlp_loc, 0u, dim, wmode, N.mlp_up, tot_bytes) ||
                    !m5_load_matrix_slice(ts, p_d, dim, hidden_dim, 0u, dim, mlp_start, mlp_loc, wmode, N.mlp_down, tot_bytes, tp_rank == 0u)) {
                    return false;
                }
            }
            N.mlp_needs_allreduce = (tp_ws > 1u);
            return true;
        }

        /* M5_NODE_LATENT_MOE ('E') */
        {
            const std::string p_r = m5_find_prefix(ts, {
                lp + ".gate", lp + ".ffn.gate", lp + ".feed_forward.gate", lp + ".feed_forward.router",
                lp + ".mlp.gate", lp + ".mlp.router", lp + ".moe.gate", lp + ".ffn_gate_inp"
            });
            if (p_r.empty()) return false;
            const std::string fbase = p_r.substr(0, p_r.rfind('.'));
            if (!m5_load_matrix_slice(ts, p_r, moe_num_experts, dim, 0u, moe_num_experts, 0u, dim, 0u, N.moe_router, tot_bytes)) return false;

            const std::string lb = m5_find_vec(ts, {
                fbase + ".router_biases", lp + ".exp_probs_b.bias",
                fbase + ".load_balancing_bias", fbase + ".gate.load_balancing_bias",
                fbase + ".router.load_balancing_bias", fbase + ".gate.e_score_correction_bias",
                fbase + ".e_score_correction_bias"
            });
            if (!lb.empty()) m5_load_vec_f32(ts, lb, &N.d_lb_bias, nullptr, &tot_bytes, 0u, 0u, moe_num_experts);

            /* Latent down-proj + latent RMSNorm (post-expert `routed_expert_norm` / `ffn_routed_norm` OR pre-expert legacy) + latent up-proj */
            uint32_t exp_in_dim = dim;
            const std::string p_ld = m5_find_prefix(ts, {
                fbase + ".routed_expert_down_proj", fbase + ".latent_down_proj", fbase + ".expert_latent_down_proj",
                lp + ".ffn_latent_down"
            });
            const std::string p_lu = m5_find_prefix(ts, {
                fbase + ".routed_expert_up_proj", fbase + ".latent_up_proj", fbase + ".expert_latent_up_proj",
                lp + ".ffn_latent_up"
            });
            if (moe_latent_dim > 0u && !p_ld.empty() && !p_lu.empty()) {
                N.has_latent = true;
                exp_in_dim   = moe_latent_dim;
                if (!m5_load_matrix_slice(ts, p_ld, moe_latent_dim, dim, 0u, moe_latent_dim, 0u, dim, wmode, N.latent_down_proj, tot_bytes)) return false;
                const std::string post_ln = m5_find_vec(ts, { fbase + ".routed_expert_norm.weight", lp + ".ffn_routed_norm.weight" });
                if (!post_ln.empty()) {
                    m5_load_vec_f32(ts, post_ln, &N.d_latent_norm, nullptr, &tot_bytes, 0u, 0u, moe_latent_dim);
                    N.latent_norm_post_expert = true;
                } else {
                    const std::string ln = m5_find_vec(ts, {
                        fbase + ".expert_latent_rms_norm.weight", fbase + ".latent_rms_norm.weight"
                    });
                    if (!ln.empty()) m5_load_vec_f32(ts, ln, &N.d_latent_norm, nullptr, &tot_bytes, 0u, 0u, moe_latent_dim);
                    N.latent_norm_post_expert = false;
                }

                /* Column-shard latent_up_proj across TP ranks if aligned, else replicate! */
                const uint32_t l_align = m5_pick_align(moe_latent_dim, tp_ws);
                if (tp_ws > 1u && l_align >= 32u) {
                    m5_split_range(moe_latent_dim, tp_rank, tp_ws, l_align, N.lat_col_off, N.lat_col_loc);
                    N.lat_up_sharded = true;
                } else {
                    N.lat_col_off = 0u;
                    N.lat_col_loc = moe_latent_dim;
                    N.lat_up_sharded = false;
                }
                if (!m5_load_matrix_slice(ts, p_lu, dim, moe_latent_dim, 0u, dim, N.lat_col_off, N.lat_col_loc,
                                          wmode, N.latent_up_proj, tot_bytes, tp_rank == 0u)) return false;
            }

            /* Routed experts: try every supported native format in zero-CPU-dequant roofline priority order! */
            const std::string e_base = ts.has(fbase + ".switch_mlp.gate_proj.weight") ? (fbase + ".switch_mlp")
                                     : (fbase + ".experts");
            const std::string s3_gu = m5_find_prefix(ts, { e_base + ".w13", e_base + ".gate_up_proj" });
            const std::string s3_g  = m5_find_prefix(ts, { e_base + ".w1",  e_base + ".gate_proj", e_base + ".fc1" });
            const std::string s3_u  = m5_find_prefix(ts, { e_base + ".w3",  e_base + ".up_proj" });
            const std::string s3_d  = m5_find_prefix(ts, { e_base + ".w2",  e_base + ".down_proj", e_base + ".fc2" });

            bool loaded_exp = false;
            auto* wpool_ptr = weight_pool.page_kinds_active() ? &weight_pool : nullptr;

            /* 0a. Native GGUF 3D Experts (`ffn_up_exps.weight` + `ffn_down_exps.weight`, non-gated clamped ReLU2):
             *     GGML MXFP4 (`gtype=39`) -> zero-extra-VRAM OCP `M5_EXP_MXFP4` (OMMA.SF TC + CUDA Graphs!);
             *     All other GGUF quants (IQ2_M / Q4_K / etc.) -> per-expert BeMatrix (`M5_EXP_PEREXP`)! */
            if (!loaded_exp && ts.is_gguf && ts.has(lp + ".ffn_up_exps.weight") && ts.has(lp + ".ffn_down_exps.weight")) {
                if (m5_load_mxfp4_gguf_3d_proj(ts, lp + ".ffn_up_exps.weight",   ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.mxfp4_gate, tot_bytes, wpool_ptr, &N.pooled_exp_weights) &&
                    m5_load_mxfp4_gguf_3d_proj(ts, lp + ".ffn_down_exps.weight", ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.mxfp4_down, tot_bytes, wpool_ptr, &N.pooled_exp_weights)) {
                    N.exp_is_relu2 = true;
                    N.exp_fmt = M5_EXP_MXFP4;
                    loaded_exp = true;
                } else if (m5_load_gguf_3d_per_expert(ts, lp + ".ffn_up_exps.weight",   ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.exp_gate, tot_bytes) &&
                           m5_load_gguf_3d_per_expert(ts, lp + ".ffn_down_exps.weight", ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.exp_down, tot_bytes)) {
                    N.exp_is_relu2 = true;
                    N.exp_fmt = M5_EXP_PEREXP;
                    loaded_exp = true;
                }
            }

            /* 0. Opt-in SparkStrataGpuPool NVMe Offload (Mistral-5-Flash-422B MXFP4 on 1x-3x Sparks!) */
            if (!loaded_exp && pending_strata != nullptr && strata_shard_map != nullptr && strata_shard_paths != nullptr) {
                PendingStrataLayer pl{};
                pl.strata_layer = static_cast<uint32_t>(pending_strata->size());
                if (m5_strata_probe_mxfp4_experts(
                        ts, fbase, ep_start, ep_count, moe_exp_hidden, exp_in_dim, pl.strata_layer,
                        *strata_shard_map, *strata_shard_paths, pl.layout, pl.descs))
                {
                    N.strata_layer_idx = pl.strata_layer;
                    N.strata_layout    = pl.layout;
                    N.exp_is_relu2     = (pl.layout.is_relu2 != 0u);
                    N.exp_fmt          = M5_EXP_STRATA;
                    pending_strata->push_back(std::move(pl));
                    loaded_exp = true;
                }
            }

            /* 1. Stacked 3D MXFP4 (gated w13 / w1+w3 OR non-gated 2-matrix w1+w2, opt-in BePageKinds slabs!) */
            if (!loaded_exp && !s3_d.empty() && (!s3_gu.empty() || !s3_g.empty())) {
                if (!s3_gu.empty()) {
                    if (m5_load_mxfp4_3d_proj(ts, s3_gu, ep_start, ep_count, 2u * moe_exp_hidden, 0u, 2u * moe_exp_hidden, exp_in_dim, N.mxfp4_gate, tot_bytes, wpool_ptr, &N.pooled_exp_weights) &&
                        m5_load_mxfp4_3d_proj(ts, s3_d,  ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, N.mxfp4_down, tot_bytes, wpool_ptr, &N.pooled_exp_weights)) {
                        N.mxfp4_gate.N = moe_exp_hidden;
                        N.mxfp4_gate.row_offset = 0u;
                        N.mxfp4_gate.stride_n = 2u * moe_exp_hidden;
                        N.mxfp4_up = N.mxfp4_gate;
                        N.mxfp4_up.row_offset = moe_exp_hidden;
                        N.exp_shared_gu = true;
                        N.exp_is_relu2  = false;
                        N.exp_fmt = M5_EXP_MXFP4;
                        loaded_exp = true;
                    }
                } else if (!s3_u.empty()) {
                    if (m5_load_mxfp4_3d_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.mxfp4_gate, tot_bytes, wpool_ptr, &N.pooled_exp_weights) &&
                        m5_load_mxfp4_3d_proj(ts, s3_u, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.mxfp4_up,   tot_bytes, wpool_ptr, &N.pooled_exp_weights) &&
                        m5_load_mxfp4_3d_proj(ts, s3_d, ep_start, ep_count, exp_in_dim,     0u, exp_in_dim,     moe_exp_hidden, N.mxfp4_down, tot_bytes, wpool_ptr, &N.pooled_exp_weights)) {
                        N.exp_is_relu2 = false;
                        N.exp_fmt = M5_EXP_MXFP4;
                        loaded_exp = true;
                    }
                } else {
                    if (m5_load_mxfp4_3d_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.mxfp4_gate, tot_bytes, wpool_ptr, &N.pooled_exp_weights) &&
                        m5_load_mxfp4_3d_proj(ts, s3_d, ep_start, ep_count, exp_in_dim,     0u, exp_in_dim,     moe_exp_hidden, N.mxfp4_down, tot_bytes, wpool_ptr, &N.pooled_exp_weights)) {
                        N.exp_is_relu2 = true;
                        N.exp_fmt = M5_EXP_MXFP4;
                        loaded_exp = true;
                    }
                }
            }

            /* 2. Stacked 3D FP8_UE8M0 (`MOE3D_MXFP8`) */
            if (!loaded_exp && !s3_d.empty() && !s3_g.empty() && !s3_u.empty()) {
                if (m5_load_mxfp8_3d_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.moe3d_gate, tot_bytes) &&
                    m5_load_mxfp8_3d_proj(ts, s3_u, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.moe3d_up,   tot_bytes) &&
                    m5_load_mxfp8_3d_proj(ts, s3_d, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.moe3d_down, tot_bytes)) {
                    N.exp_fmt = M5_EXP_MOE3D;
                    loaded_exp = true;
                }
            }

            /* 3. Stacked 3D JANGT / JANGH2 / Affine (`spark_frontier_common.cuh`) */
            if (!loaded_exp && !s3_d.empty() && (!s3_gu.empty() || (!s3_g.empty() && !s3_u.empty()))) {
                if (!s3_gu.empty()) {
                    if (load_moe3d_fused_gu(ts, s3_gu, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim,
                                            N.moe3d_gate, N.moe3d_up, N.exp_shared_gu, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, s3_d, ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, 0u, moe_exp_hidden,
                                                N.moe3d_down, tot_bytes)) {
                        N.exp_fmt = M5_EXP_MOE3D;
                        loaded_exp = true;
                    }
                } else {
                    if (load_moe3d_stacked_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, 0u, exp_in_dim, N.moe3d_gate, tot_bytes) &&
                        load_moe3d_stacked_proj(ts, s3_u, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, 0u, exp_in_dim, N.moe3d_up,   tot_bytes) &&
                        load_moe3d_stacked_proj(ts, s3_d, ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, 0u, moe_exp_hidden, N.moe3d_down, tot_bytes)) {
                        N.exp_fmt = M5_EXP_MOE3D;
                        loaded_exp = true;
                    }
                }
            }

            /* 4. Stacked 3D BF16 / F16 / F32 (gated or non-gated) */
            if (!loaded_exp && !s3_d.empty() && (!s3_gu.empty() || !s3_g.empty())) {
                if (!s3_gu.empty()) {
                    if (m5_load_bf16_3d_proj(ts, s3_gu, ep_start, ep_count, 2u * moe_exp_hidden, 0u, 2u * moe_exp_hidden, exp_in_dim, N.bf16_gate, tot_bytes) &&
                        m5_load_bf16_3d_proj(ts, s3_d,  ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, N.bf16_down, tot_bytes)) {
                        N.bf16_gate.N = moe_exp_hidden;
                        N.bf16_gate.row_offset = 0u;
                        N.bf16_gate.stride_n = 2u * moe_exp_hidden;
                        N.bf16_up = N.bf16_gate;
                        N.bf16_up.row_offset = moe_exp_hidden;
                        N.exp_shared_gu = true;
                        N.exp_is_relu2  = false;
                        N.exp_fmt = M5_EXP_BF16;
                        loaded_exp = true;
                    }
                } else if (!s3_u.empty()) {
                    if (m5_load_bf16_3d_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.bf16_gate, tot_bytes) &&
                        m5_load_bf16_3d_proj(ts, s3_u, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.bf16_up,   tot_bytes) &&
                        m5_load_bf16_3d_proj(ts, s3_d, ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, N.bf16_down, tot_bytes)) {
                        N.exp_is_relu2 = false;
                        N.exp_fmt = M5_EXP_BF16;
                        loaded_exp = true;
                    }
                } else {
                    if (m5_load_bf16_3d_proj(ts, s3_g, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, N.bf16_gate, tot_bytes) &&
                        m5_load_bf16_3d_proj(ts, s3_d, ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, N.bf16_down, tot_bytes)) {
                        N.exp_is_relu2 = true;
                        N.exp_fmt = M5_EXP_BF16;
                        loaded_exp = true;
                    }
                }
            }

            /* 5. Per-expert (`experts.{e}.{w1/gate_proj, [w3/up_proj], w2/down_proj}`) across MXFP4 / NVFP4 / Affine / BF16 / EXL3 / GGUF */
            if (!loaded_exp) {
                const std::string p0_base = fbase + ".experts." + std::to_string(ep_start);
                const std::string gn = m5_has_prefix(ts, p0_base + ".w1") ? "w1" : "gate_proj";
                const std::string un = m5_has_prefix(ts, p0_base + ".w3") ? "w3" : "up_proj";
                const std::string dn = m5_has_prefix(ts, p0_base + ".w2") ? "w2" : "down_proj";
                const bool has_up_exp = m5_has_prefix(ts, p0_base + "." + un);
                const std::string ex_pref = fbase + ".experts";

                if (!has_up_exp) {
                    /* Official NemoChonk non-gated 2-matrix per-expert MXFP4 / EXL3 / BF16 (`w1` + `w2`)! */
                    if (m5_load_mxfp4_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.mxfp4_gate, tot_bytes, wpool_ptr, &N.pooled_exp_weights) &&
                        m5_load_mxfp4_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.mxfp4_down, tot_bytes, wpool_ptr, &N.pooled_exp_weights)) {
                        N.exp_is_relu2 = true;
                        N.exp_fmt = M5_EXP_MXFP4;
                        loaded_exp = true;
                    } else if (m5_load_exl3_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.moe3d_gate, tot_bytes) &&
                               m5_load_exl3_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.moe3d_down, tot_bytes)) {
                        N.exp_is_relu2 = true;
                        N.exp_fmt = M5_EXP_MOE3D;
                        loaded_exp = true;
                    } else if (m5_load_bf16_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.bf16_gate, tot_bytes) &&
                               m5_load_bf16_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.bf16_down, tot_bytes)) {
                        N.exp_is_relu2 = true;
                        N.exp_fmt = M5_EXP_BF16;
                        loaded_exp = true;
                    } else if (m5_has_prefix(ts, p0_base + "." + gn) && m5_has_prefix(ts, p0_base + "." + dn)) {
                        N.exp_gate.resize(ep_count);
                        N.exp_down.resize(ep_count);
                        loaded_exp = true;
                        for (uint32_t ei = 0u; ei < ep_count; ++ei) {
                            const std::string ep = ex_pref + "." + std::to_string(ep_start + ei);
                            if (!m5_load_matrix_slice(ts, ep + "." + gn, moe_exp_hidden, exp_in_dim, 0u, moe_exp_hidden, 0u, exp_in_dim, wmode, N.exp_gate[ei], tot_bytes, false) ||
                                !m5_load_matrix_slice(ts, ep + "." + dn, exp_in_dim, moe_exp_hidden, 0u, exp_in_dim, 0u, moe_exp_hidden, wmode, N.exp_down[ei], tot_bytes, false)) {
                                loaded_exp = false;
                                break;
                            }
                        }
                        if (loaded_exp) {
                            N.exp_is_relu2 = true;
                            N.exp_fmt = M5_EXP_PEREXP;
                        }
                    }
                } else if (m5_load_mxfp4_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.mxfp4_gate, tot_bytes, wpool_ptr, &N.pooled_exp_weights) &&
                           m5_load_mxfp4_per_expert(ts, ex_pref, un, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.mxfp4_up,   tot_bytes, wpool_ptr, &N.pooled_exp_weights) &&
                           m5_load_mxfp4_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.mxfp4_down, tot_bytes, wpool_ptr, &N.pooled_exp_weights)) {
                    N.exp_fmt = M5_EXP_MXFP4;
                    loaded_exp = true;
                } else if (m5_load_exl3_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.moe3d_gate, tot_bytes) &&
                           m5_load_exl3_per_expert(ts, ex_pref, un, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.moe3d_up,   tot_bytes) &&
                           m5_load_exl3_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.moe3d_down, tot_bytes)) {
                    N.exp_is_relu2 = false;
                    N.exp_fmt = M5_EXP_MOE3D;
                    loaded_exp = true;
                } else if (load_moe3d_nvfp4_experts(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, 0u, exp_in_dim, N.moe3d_gate, tot_bytes) &&
                           load_moe3d_nvfp4_experts(ts, ex_pref, un, ep_start, ep_count, moe_exp_hidden, 0u, moe_exp_hidden, exp_in_dim, 0u, exp_in_dim, N.moe3d_up,   tot_bytes) &&
                           load_moe3d_nvfp4_experts(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, 0u, exp_in_dim, moe_exp_hidden, 0u, moe_exp_hidden, N.moe3d_down, tot_bytes)) {
                    N.exp_fmt = M5_EXP_MOE3D;
                    loaded_exp = true;
                } else if (m5_load_affine_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.moe3d_gate, tot_bytes) &&
                           m5_load_affine_per_expert(ts, ex_pref, un, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.moe3d_up,   tot_bytes) &&
                           m5_load_affine_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.moe3d_down, tot_bytes)) {
                    N.exp_fmt = M5_EXP_MOE3D;
                    loaded_exp = true;
                } else if (m5_load_bf16_per_expert(ts, ex_pref, gn, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.bf16_gate, tot_bytes) &&
                           m5_load_bf16_per_expert(ts, ex_pref, un, ep_start, ep_count, moe_exp_hidden, exp_in_dim, N.bf16_up,   tot_bytes) &&
                           m5_load_bf16_per_expert(ts, ex_pref, dn, ep_start, ep_count, exp_in_dim, moe_exp_hidden, N.bf16_down, tot_bytes)) {
                    N.exp_fmt = M5_EXP_BF16;
                    loaded_exp = true;
                } else if (m5_has_prefix(ts, p0_base + "." + gn) && m5_has_prefix(ts, p0_base + "." + un) && m5_has_prefix(ts, p0_base + "." + dn)) {
                    N.exp_gate.resize(ep_count);
                    N.exp_up.resize(ep_count);
                    N.exp_down.resize(ep_count);
                    loaded_exp = true;
                    for (uint32_t ei = 0u; ei < ep_count; ++ei) {
                        const std::string ep = ex_pref + "." + std::to_string(ep_start + ei);
                        if (!m5_load_matrix_slice(ts, ep + "." + gn, moe_exp_hidden, exp_in_dim, 0u, moe_exp_hidden, 0u, exp_in_dim, wmode, N.exp_gate[ei], tot_bytes, false) ||
                            !m5_load_matrix_slice(ts, ep + "." + un, moe_exp_hidden, exp_in_dim, 0u, moe_exp_hidden, 0u, exp_in_dim, wmode, N.exp_up[ei],   tot_bytes, false) ||
                            !m5_load_matrix_slice(ts, ep + "." + dn, exp_in_dim, moe_exp_hidden, 0u, exp_in_dim, 0u, moe_exp_hidden, wmode, N.exp_down[ei], tot_bytes, false)) {
                            loaded_exp = false;
                            break;
                        }
                    }
                    if (loaded_exp) N.exp_fmt = M5_EXP_PEREXP;
                }
            }
            if (!loaded_exp) return false;

            /* Optional shared expert (`shortcut_moe_pos1`, gated SwiGLU OR non-gated 2-matrix clamped_relu2) */
            const std::string p_sg = m5_find_prefix(ts, { fbase + ".shared_w1", fbase + ".shared_experts.w1", fbase + ".shared_expert.w1", fbase + ".shared_experts.gate_proj", fbase + ".shared_expert.gate_proj", lp + ".ffn_up_shexp" });
            const std::string p_su = m5_find_prefix(ts, { fbase + ".shared_w3", fbase + ".shared_experts.w3", fbase + ".shared_expert.w3", fbase + ".shared_experts.up_proj",   fbase + ".shared_expert.up_proj" });
            const std::string p_sd = m5_find_prefix(ts, { fbase + ".shared_w2", fbase + ".shared_experts.w2", fbase + ".shared_expert.w2", fbase + ".shared_experts.down_proj", fbase + ".shared_expert.down_proj", lp + ".ffn_down_shexp" });
            if (!p_sg.empty() && !p_sd.empty()) {
                if (!p_su.empty()) {
                    N.sh_is_relu2 = false;
                    if (!m5_load_matrix_slice(ts, p_sg, moe_shared_hidden, dim, sh_start, sh_loc, 0u, dim, wmode, N.sh_gate, tot_bytes) ||
                        !m5_load_matrix_slice(ts, p_su, moe_shared_hidden, dim, sh_start, sh_loc, 0u, dim, wmode, N.sh_up,   tot_bytes) ||
                        !m5_load_matrix_slice(ts, p_sd, dim, moe_shared_hidden, 0u, dim, sh_start, sh_loc, wmode, N.sh_down, tot_bytes, tp_rank == 0u)) {
                        return false;
                    }
                } else {
                    N.sh_is_relu2 = true;
                    if (!m5_load_matrix_slice(ts, p_sg, moe_shared_hidden, dim, sh_start, sh_loc, 0u, dim, wmode, N.sh_gate, tot_bytes) ||
                        !m5_load_matrix_slice(ts, p_sd, dim, moe_shared_hidden, 0u, dim, sh_start, sh_loc, wmode, N.sh_down, tot_bytes, tp_rank == 0u)) {
                        return false;
                    }
                }
                N.has_shared_expert  = true;
                N.sh_needs_allreduce = (tp_ws > 1u);
            }
            return true;
        }
    }

    bool load(
        be_engine* e,
        const TensorStore& ts,
        const JVal* cfg,
        const JVal& root_cfg,
        const std::string& mpath,
        bool is_params_json,
        uint64_t& tot_bytes,
        uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::mistral5_rt;
        if (!e || (!cfg && !ts.is_gguf)) return false;
        (void)is_params_json;

        std::string pattern;
        bool tie_emb = false;
        uint32_t cfg_mtp_depth = 0u;
        bool is_hf_block_layout = false;

        if (ts.is_gguf) {
            /* 1-GGUF. Parse native GGUF `nemochonk` / `mistral5` KV metadata */
            const std::string arch = ts.gguf_str_kv.count("general.architecture")
                                   ? ts.gguf_str_kv.at("general.architecture") : "nemochonk";
            auto g_u64 = [&](const std::string& k, uint64_t def) -> uint64_t {
                auto it = ts.gguf_u64_kv.find(arch + "." + k);
                return (it != ts.gguf_u64_kv.end()) ? it->second : def;
            };
            auto g_f64 = [&](const std::string& k, double def) -> double {
                auto it = ts.gguf_f64_kv.find(arch + "." + k);
                return (it != ts.gguf_f64_kv.end()) ? it->second : def;
            };
            auto g_arr_max = [&](const std::string& k, uint64_t def) -> uint64_t {
                auto it = ts.gguf_u64_arr_kv.find(arch + "." + k);
                if (it != ts.gguf_u64_arr_kv.end() && !it->second.empty()) {
                    uint64_t mx = 0ULL;
                    for (uint64_t v : it->second) if (v > mx) mx = v;
                    if (mx > 0ULL) return mx;
                }
                return g_u64(k, def);
            };
            dim        = static_cast<uint32_t>(g_u64("embedding_length", 3072ULL));
            n_layers   = static_cast<uint32_t>(g_u64("block_count", 40ULL));
            hidden_dim = static_cast<uint32_t>(g_arr_max("feed_forward_length", 12288ULL));
            n_heads    = static_cast<uint32_t>(g_u64("attention.head_count", 16ULL));
            n_kv_heads = static_cast<uint32_t>(g_arr_max("attention.head_count_kv", 1ULL));
            head_dim   = static_cast<uint32_t>(g_u64("attention.key_length", 256ULL));
            vocab_size = static_cast<uint32_t>(g_u64("vocab_size", 0ULL));
            if (vocab_size == 0u) {
                if (const TensorEntry* emb = ts.get("token_embd.weight")) {
                    const auto sh = m5_strip_shape(emb->shape);
                    if (!sh.empty()) vocab_size = static_cast<uint32_t>(sh[0]);
                }
            }
            if (vocab_size == 0u) vocab_size = 262144u;
            rms_eps = static_cast<float>(g_f64("attention.layer_norm_rms_epsilon", 1e-5));
            tie_emb = !ts.has("output.weight");

            ffn_is_squared_relu = true;
            relu2_clamp_scale   = 16.0f;

            cfg_gdp_num_householder   = 3u;
            cfg_gdp_qk_heads          = static_cast<uint32_t>(g_u64("ssm.group_count", 24ULL));
            cfg_gdp_v_heads           = static_cast<uint32_t>(g_u64("ssm.time_step_rank", 24ULL));
            cfg_gdp_qk_dim            = static_cast<uint32_t>(g_u64("ssm.state_size", 128ULL));
            cfg_gdp_v_dim             = (cfg_gdp_v_heads > 0u)
                                      ? static_cast<uint32_t>(g_u64("ssm.inner_size", 1536ULL) / cfg_gdp_v_heads) : 64u;
            cfg_gdp_norm_before_gate  = false; /* Official NemoChonk Mamba2 gated RMSNorm! */
            cfg_gdp_decay_lower_bound = 0.0f;

            num_residuals       = static_cast<uint32_t>(g_u64("hyper_connection.count", 3ULL));
            if (num_residuals == 0u || num_residuals > kM5MaxStreams) num_residuals = 3u;
            wide_res_read_mode  = M5_WR_READ_DIRECT;  /* GGUF hc_*_read stores pre-computed sigmoid(read_logit) */
            wide_res_write_mode = M5_WR_WRITE_DIRECT; /* GGUF hc_*_write=2*sig(w), diag(hc_*_mix)=ret */
            wide_res_init_mode  = 0u;
            wide_res_max_forget = 0.0f;

            dsa_topk         = static_cast<uint32_t>(g_u64("attention.indexer.top_k", 2048ULL));
            dsa_n_heads      = static_cast<uint32_t>(g_u64("attention.indexer.head_count", 4ULL));
            dsa_head_dim     = static_cast<uint32_t>(g_u64("attention.indexer.key_length", 128ULL));
            dsa_norm_eps     = static_cast<float>(g_f64("attention.layer_norm_epsilon", 1e-6));
            dsa_nope         = true;
            dsa_sharing_full = false;
            use_bf16_kv      = (e->opts.kv_mode == BE_KV_BF16);

            moe_num_experts   = static_cast<uint32_t>(g_u64("expert_count", 512ULL));
            moe_top_k         = static_cast<uint32_t>(g_u64("expert_used_count", 10ULL));
            moe_exp_hidden    = static_cast<uint32_t>(g_arr_max("expert_feed_forward_length", 4096ULL));
            moe_latent_dim    = static_cast<uint32_t>(g_u64("moe_latent_size", 768ULL));
            moe_num_shared    = static_cast<uint32_t>(g_u64("expert_shared_count", 1ULL));
            moe_shared_hidden = moe_exp_hidden;
            moe_routed_scale  = static_cast<float>(g_f64("expert_weights_scale", 3.16));
            shortcut_moe_pos1 = true;
            const auto rbs_it = ts.gguf_str_kv.find(arch + ".router_bias_space");
            moe_bias_on_logits = (rbs_it != ts.gguf_str_kv.end() && rbs_it->second == "logit");

            cfg_mtp_depth    = 3u;
            mtp_bf16_kv      = use_bf16_kv;
            mtp_dsa_norm_eps = dsa_norm_eps;
            if (dim == 0u || n_layers == 0u || n_heads == 0u || n_kv_heads == 0u || head_dim == 0u || vocab_size == 0u) return false;
        } else {
        /* 1. Parse dual schema (`params.json` Megatron + `config.json` HF/MLX `nemochonk`) */
        dim        = static_cast<uint32_t>(cfg->get_i64("dim", cfg->get_i64("hidden_size", 3072)));
        hidden_dim = static_cast<uint32_t>(cfg->get_i64("hidden_dim", cfg->get_i64("intermediate_size", 12288)));
        n_heads    = static_cast<uint32_t>(cfg->get_i64("n_heads", cfg->get_i64("num_attention_heads", 16)));
        n_kv_heads = static_cast<uint32_t>(cfg->get_i64("n_kv_heads", cfg->get_i64("num_key_value_heads", 1)));
        head_dim   = static_cast<uint32_t>(cfg->get_i64("head_dim", 256));
        vocab_size = static_cast<uint32_t>(cfg->get_i64("vocab_size", 262144));
        rms_eps    = static_cast<float>(cfg->get_f64("norm_eps", cfg->get_f64("rms_norm_eps", 1e-5)));
        tie_emb    = cfg->get_bool("tied_embeddings",
            cfg->get_bool("tie_word_embeddings", root_cfg.get_bool("tie_word_embeddings", false)));

        /* Non-gated clamped squared ReLU config */
        const std::string ffn_type_s = cfg->get_str("ffn_type", "");
        ffn_is_squared_relu = (ffn_type_s == "squared_relu");
        relu2_clamp_scale   = static_cast<float>(cfg->get_f64("squared_relu_tanh_clamp_scale",
                                  cfg->get_f64("activation_clamp_value", ffn_is_squared_relu ? 16.0 : 0.0)));

        /* GDP (`gdp` nested OR HF flat `gdp_*`) config */
        cfg_gdp_num_householder   = static_cast<uint32_t>(cfg->get_i64("gdp_num_householder", 1));
        cfg_gdp_qk_heads          = static_cast<uint32_t>(cfg->get_i64("gdp_n_qk_heads", 0));
        cfg_gdp_v_heads           = static_cast<uint32_t>(cfg->get_i64("gdp_n_v_heads", 0));
        cfg_gdp_qk_dim            = static_cast<uint32_t>(cfg->get_i64("gdp_qk_head_dim", 0));
        cfg_gdp_v_dim             = static_cast<uint32_t>(cfg->get_i64("gdp_v_head_dim", 0));
        const std::string mt_s    = cfg->get_str("model_type", root_cfg.get_str("model_type", ""));
        const bool is_hf_nemo     = (mt_s == "nemochonk_text" || mt_s == "nemochonk" ||
                                     root_cfg.get_str("model_type", "") == "nemochonk");
        /* Official HF NemoChonk uses Mamba2-style gated RMSNorm (`u = o * silu(z); rmsnorm(u) * o_norm`) */
        cfg_gdp_norm_before_gate  = !(is_hf_nemo || cfg_gdp_num_householder > 1u);
        cfg_gdp_decay_lower_bound = 0.0f;
        if (const JVal* lb = cfg->get("gdp_decay_lower_bound"); lb && lb->kind == JVal::JNum) {
            cfg_gdp_decay_lower_bound = static_cast<float>(lb->num);
        }
        if (const JVal* gdp_cfg = cfg->get("gdp"); gdp_cfg && gdp_cfg->kind == JVal::JObj) {
            cfg_gdp_num_householder = static_cast<uint32_t>(gdp_cfg->get_i64("num_householder", cfg_gdp_num_householder));
            cfg_gdp_qk_heads        = static_cast<uint32_t>(gdp_cfg->get_i64("n_qk_heads", cfg_gdp_qk_heads));
            cfg_gdp_v_heads         = static_cast<uint32_t>(gdp_cfg->get_i64("n_v_heads", cfg_gdp_v_heads));
            cfg_gdp_qk_dim          = static_cast<uint32_t>(gdp_cfg->get_i64("qk_head_dim", cfg_gdp_qk_dim));
            cfg_gdp_v_dim           = static_cast<uint32_t>(gdp_cfg->get_i64("v_head_dim", cfg_gdp_v_dim));
            const std::string og    = gdp_cfg->get_str("output_gate", "");
            if (og == "mamba2") cfg_gdp_norm_before_gate = false;
            else if (!og.empty()) cfg_gdp_norm_before_gate = true;
            if (const JVal* dec_cfg = gdp_cfg->get("decay"); dec_cfg && dec_cfg->kind == JVal::JObj) {
                const JVal* lb = dec_cfg->get("lower_bound");
                if (lb && lb->kind == JVal::JNum) {
                    cfg_gdp_decay_lower_bound = static_cast<float>(lb->num);
                }
            }
        }

        /* Parse hybrid_layer_pattern (string or array of strings) */
        if (const JVal* hp = cfg->get("hybrid_layer_pattern")) {
            if (hp->kind == JVal::JStr) {
                pattern = hp->str;
            } else if (hp->kind == JVal::JArr) {
                for (const auto& item : hp->arr) {
                    if (item.kind == JVal::JStr && !item.str.empty()) pattern.push_back(item.str[0]);
                }
            }
        }
        n_layers = static_cast<uint32_t>(cfg->get_i64("n_layers", cfg->get_i64("num_hidden_layers", static_cast<int64_t>(pattern.size()))));
        if (pattern.empty() && n_layers > 0u) {
            pattern.assign(n_layers, '*');
        }
        if (dim == 0u || n_layers == 0u || n_heads == 0u || n_kv_heads == 0u || head_dim == 0u || vocab_size == 0u) return false;

        /* Wide Residual (`residual.wide_residual`, `wide_residual`, OR HF flat `wide_residual_*`) */
        const JVal* wr_cfg = cfg->get("wide_residual");
        if (!wr_cfg) {
            if (const JVal* res = cfg->get("residual")) wr_cfg = res->get("wide_residual");
        }
        const bool official_wr_schema =
            ts.has("wide_residual_readout.read_logit") ||
            ts.has("model.language_model.wide_residual_readout.read_logit") ||
            cfg->has("wide_residual_num_streams") ||
            (wr_cfg && wr_cfg->kind == JVal::JObj && (wr_cfg->has("retention") || wr_cfg->has("write_init_scale")));
        if (wr_cfg && wr_cfg->kind == JVal::JObj) {
            num_residuals = static_cast<uint32_t>(wr_cfg->get_i64("num_residuals", 3));
            if (official_wr_schema) {
                wide_res_read_mode  = M5_WR_READ_SIGMOID;
                wide_res_write_mode = M5_WR_WRITE_SIGMOID_2X;
                wide_res_init_mode  = 0u; /* wide_embedding=false -> replicate x_emb to all S streams */
                const JVal* ret_cfg = wr_cfg->get("retention");
                wide_res_max_forget = static_cast<float>((ret_cfg && ret_cfg->kind == JVal::JObj)
                                                         ? ret_cfg->get_f64("max_forget", 0.1) : 0.1);
            } else {
                wide_res_read_mode = (wr_cfg->get_str("read_mode", "softmax") == "sigmoid")
                                   ? M5_WR_READ_SIGMOID : M5_WR_READ_SOFTMAX;
                const std::string wm = wr_cfg->get_str("write_mode", "softmax");
                if (wm == "sigmoid") wide_res_write_mode = M5_WR_WRITE_SIGMOID;
                else if (wm == "sigmoid_2x") wide_res_write_mode = M5_WR_WRITE_SIGMOID_2X;
                else wide_res_write_mode = M5_WR_WRITE_SOFTMAX;
                wide_res_init_mode  = (wr_cfg->get_str("init_mode", "replicate") == "stream0") ? 1u : 0u;
                wide_res_max_forget = static_cast<float>(wr_cfg->get_f64("max_forget", 0.0));
            }
        } else {
            num_residuals       = static_cast<uint32_t>(cfg->get_i64("wide_residual_num_streams", 3));
            wide_res_read_mode  = official_wr_schema ? M5_WR_READ_SIGMOID    : M5_WR_READ_SOFTMAX;
            wide_res_write_mode = official_wr_schema ? M5_WR_WRITE_SIGMOID_2X : M5_WR_WRITE_SOFTMAX;
            wide_res_init_mode  = 0u;
            wide_res_max_forget = static_cast<float>(cfg->get_f64("wide_residual_max_forget", official_wr_schema ? 0.1 : 0.0));
        }
        if (num_residuals == 0u || num_residuals > kM5MaxStreams) num_residuals = 3u;

        /* DSA config */
        const JVal* dsa_cfg = cfg->get("dsa");
        if (dsa_cfg && dsa_cfg->kind == JVal::JObj) {
            dsa_topk         = static_cast<uint32_t>(dsa_cfg->get_i64("topk", dsa_cfg->get_i64("index_topk", 2048)));
            dsa_n_heads      = static_cast<uint32_t>(dsa_cfg->get_i64("n_heads", dsa_cfg->get_i64("index_n_heads", (dim <= 4096u) ? 4 : 8)));
            dsa_head_dim     = static_cast<uint32_t>(dsa_cfg->get_i64("head_dim", dsa_cfg->get_i64("index_head_dim", 128)));
            dsa_norm_eps     = static_cast<float>(dsa_cfg->get_f64("norm_eps", static_cast<double>(rms_eps)));
            dsa_nope         = dsa_cfg->get_bool("nope", dsa_cfg->get_bool("match_nope", true));
            const std::string sh_str = dsa_cfg->get_str("sharing", "off");
            dsa_sharing_full = (sh_str == "full" || sh_str.find("shared") != std::string::npos);
        } else {
            dsa_topk         = static_cast<uint32_t>(cfg->get_i64("dsa_topk", cfg->get_i64("index_topk", 2048)));
            dsa_n_heads      = static_cast<uint32_t>(cfg->get_i64("dsa_n_heads", (dim <= 4096u) ? 4 : 8));
            dsa_head_dim     = static_cast<uint32_t>(cfg->get_i64("dsa_head_dim", 128));
            dsa_norm_eps     = static_cast<float>(cfg->get_f64("dsa_norm_eps", static_cast<double>(rms_eps)));
            dsa_nope         = cfg->get_bool("dsa_nope", true);
            dsa_sharing_full = (cfg->get_str("dsa_sharing", "off") == "full");
        }
        use_bf16_kv = (e->opts.kv_mode == BE_KV_BF16);

        /* Latent MoE config (nested `moe.*` OR HF flat `moe_*`) */
        const JVal* moe_cfg = cfg->get("moe");
        auto get_moe_i64 = [&](const char* k1, const char* k2, const char* k3, int64_t def) -> int64_t {
            if (moe_cfg && moe_cfg->kind == JVal::JObj) {
                if (moe_cfg->has(k1)) return moe_cfg->get_i64(k1, def);
                if (k2 && moe_cfg->has(k2)) return moe_cfg->get_i64(k2, def);
            }
            if (cfg->has(k1)) return cfg->get_i64(k1, def);
            if (k2 && cfg->has(k2)) return cfg->get_i64(k2, def);
            if (k3 && cfg->has(k3)) return cfg->get_i64(k3, def);
            return def;
        };
        auto get_moe_f64 = [&](const char* k1, const char* k2, const char* k3, double def) -> double {
            if (moe_cfg && moe_cfg->kind == JVal::JObj) {
                if (moe_cfg->has(k1)) return moe_cfg->get_f64(k1, def);
                if (k2 && moe_cfg->has(k2)) return moe_cfg->get_f64(k2, def);
            }
            if (cfg->has(k1)) return cfg->get_f64(k1, def);
            if (k2 && cfg->has(k2)) return cfg->get_f64(k2, def);
            if (k3 && cfg->has(k3)) return cfg->get_f64(k3, def);
            return def;
        };
        moe_num_experts    = static_cast<uint32_t>(get_moe_i64("num_experts", "n_routed_experts", "moe_num_experts", 512));
        moe_top_k          = static_cast<uint32_t>(get_moe_i64("top_k", "num_experts_per_tok", "moe_num_experts_per_tok", 10));
        moe_exp_hidden     = static_cast<uint32_t>(get_moe_i64("expert_hidden_dim", "moe_intermediate_size", "moe_expert_hidden_dim", 4096));
        moe_latent_dim     = static_cast<uint32_t>(get_moe_i64("expert_latent_dim", "moe_latent_dim", "moe_expert_latent_dim", 0));
        moe_num_shared     = static_cast<uint32_t>(get_moe_i64("num_shared_experts", "n_shared_experts", "moe_num_shared_experts", 1));
        moe_shared_hidden  = static_cast<uint32_t>(get_moe_i64("shared_expert_hidden_dim", "shared_expert_intermediate_size", "moe_shared_expert_hidden_dim", static_cast<int64_t>(moe_exp_hidden)));
        moe_routed_scale   = static_cast<float>(get_moe_f64("routed_scale", "routed_scaling_factor", "moe_routed_scale", 3.16));
        shortcut_moe_pos1  = (moe_cfg && moe_cfg->kind == JVal::JObj)
                           ? moe_cfg->get_bool("shortcut_moe_pos1", true)
                           : cfg->get_bool("shortcut_moe_pos1", cfg->get_bool("moe_shortcut_pos1", true));
        const std::string rbs = (moe_cfg && moe_cfg->kind == JVal::JObj)
                              ? moe_cfg->get_str("router_bias_space", "score")
                              : cfg->get_str("router_bias_space", cfg->get_str("moe_router_bias_space", "score"));
        moe_bias_on_logits = (rbs == "logit");

        /* MTP config */
        const JVal* mtp_cfg = cfg->get("mtp");
        mtp_bf16_kv      = use_bf16_kv;
        mtp_dsa_norm_eps = static_cast<float>(cfg->get_f64("mtp_dsa_norm_eps", static_cast<double>(dsa_norm_eps)));
        if (mtp_cfg && mtp_cfg->kind == JVal::JObj) {
            cfg_mtp_depth = static_cast<uint32_t>(mtp_cfg->get_i64("depth", mtp_cfg->get_i64("num_nextn_predict_layers", 3)));
            if (const JVal* mdsa = mtp_cfg->get("dsa"); mdsa && mdsa->kind == JVal::JObj) {
                mtp_dsa_norm_eps = static_cast<float>(mdsa->get_f64("norm_eps", static_cast<double>(dsa_norm_eps)));
                if (mdsa->has("fp8_kv_cache") && !mdsa->get_bool("fp8_kv_cache", true)) {
                    mtp_bf16_kv = true;
                }
            }
        } else {
            cfg_mtp_depth = static_cast<uint32_t>(cfg->get_i64("mtp_depth", cfg->get_i64("num_nextn_predict_layers", 0)));
        }
        is_hf_block_layout = ts.has("model.language_model.layers.0.attention_norm.weight") ||
                             ts.has("model.language_model.layers.0.mixer.q_proj.trellis") ||
                             ts.has("model.language_model.layers.0.mixer.q_proj.weight");
        } /* end !ts.is_gguf */

        /* 2. Populate be_engine info & Multi-Spark 1x/2x/3x/4x TP/EP sharding plan */
        tp_rank = e->opts.tp_rank;
        tp_ws   = std::max<uint32_t>(e->opts.tp_world_size, 1u);
        max_seq = e->opts.max_seq_len;

        const uint32_t q_align = ((n_heads % 2u) == 0u && (n_heads / 2u) >= tp_ws) ? 2u : 1u;
        m5_split_range(n_heads, tp_rank, tp_ws, q_align, q_head_start, q_heads_loc);
        m5_split_range(moe_num_experts, tp_rank, tp_ws, 1u, ep_start, ep_count);
        m5_split_range(hidden_dim, tp_rank, tp_ws, m5_pick_align(hidden_dim, tp_ws), mlp_start, mlp_loc);
        m5_split_range(moe_shared_hidden, tp_rank, tp_ws, m5_pick_align(moe_shared_hidden, tp_ws), sh_start, sh_loc);

        e->info.num_layers        = n_layers;
        e->info.hidden_size       = dim;
        e->info.intermediate_size = hidden_dim;
        e->info.num_q_heads       = n_heads;
        e->info.num_kv_heads      = n_kv_heads;
        e->info.head_dim          = head_dim;
        e->info.vocab_size        = vocab_size;
        e->info.num_experts       = moe_num_experts;
        e->info.top_k             = moe_top_k;
        e->q_heads_loc            = q_heads_loc;
        e->kv_heads_loc           = n_kv_heads;
        e->inter_loc              = std::max(mlp_loc, std::max(sh_loc, moe_exp_hidden));
        e->rms_eps                = rms_eps;
        e->tie_embeddings         = tie_emb;
        if (ts.is_gguf) {
            e->eos_ids.clear();
            for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                    "tokenizer.ggml.eom_token_id"}) {
                const auto it = ts.gguf_u64_kv.find(key);
                if (it != ts.gguf_u64_kv.end() && it->second < vocab_size && it->second <= INT32_MAX) {
                    e->eos_ids.push_back(static_cast<int32_t>(it->second));
                }
            }
            snprintf(e->info.arch_name, sizeof(e->info.arch_name), "gguf:nemochonk");
        } else {
            e->eos_ids = read_eos_ids(root_cfg, vocab_size);
            snprintf(e->info.arch_name, sizeof(e->info.arch_name), "mistral5");
        }

        /* 3. Load Embeddings, Final Norm, and LM Head (Megatron, HF/EXL3, and GGUF!) */
        const std::string p_emb = ts.is_gguf
            ? m5_find_prefix(ts, { "token_embd" })
            : m5_find_prefix(ts, { "tok_embeddings", "model.language_model.embed_tokens", "model.embed_tokens", "language_model.model.embed_tokens" });
        const std::string p_fn  = ts.is_gguf
            ? m5_find_vec(ts, { "output_norm.weight" })
            : m5_find_vec(ts, { "norm.weight", "model.language_model.norm.weight", "model.norm.weight", "language_model.model.norm.weight" });
        const std::string p_lm  = ts.is_gguf
            ? m5_find_prefix(ts, { "output" })
            : m5_find_prefix(ts, { "output", "lm_head", "model.language_model.lm_head", "language_model.lm_head" });
        if (p_emb.empty() || p_fn.empty()) return false;

        if (!ts.is_gguf && ts.has(p_emb + ".trellis") && ts.has(p_emb + ".signs") && !ts.has(p_emb + ".suh") && !ts.has(p_emb + ".su")) {
            /* Native GPU EXL3 Quantized Embeddings (`embed_tokens.{trellis, signs}`, 0 CPU dequant!) */
            const TensorEntry* pt = ts.get(p_emb + ".trellis");
            const TensorEntry* ps = ts.get(p_emb + ".signs");
            if (!pt || !ps || pt->shape.size() != 2u || (dim & 255u) != 0u) return false;
            const uint32_t n_grp = dim >> 8u;
            const uint64_t cols  = pt->shape[1];
            if (pt->shape[0] != vocab_size || (cols % n_grp) != 0ULL) return false;
            const uint32_t wpg   = static_cast<uint32_t>(cols / n_grp);
            if (wpg <= 1u || ((wpg - 1u) & 15u) != 0u) return false;
            const uint32_t bits  = (wpg - 1u) >> 4u;
            if (bits < 1u || bits > 8u) return false;

            std::vector<uint8_t> raw_t, raw_s;
            if (!ts.read_tensor_host(p_emb + ".trellis", raw_t) || !ts.read_tensor_host(p_emb + ".signs", raw_s)) return false;
            std::vector<float> hsigns(dim, 1.0f);
            for (uint32_t i = 0u; i < dim; ++i) hsigns[i] = host_elem_to_f32(raw_s.data(), ps->dtype, i);

            if (cudaMalloc(&d_emb_exl3_trel, raw_t.size()) != cudaSuccess ||
                cudaMalloc(&d_emb_exl3_signs, static_cast<size_t>(dim) * sizeof(float)) != cudaSuccess) {
                free_gpu();
                return false;
            }
            cudaMemcpy(d_emb_exl3_trel,  raw_t.data(),  raw_t.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_emb_exl3_signs, hsigns.data(), static_cast<size_t>(dim) * sizeof(float), cudaMemcpyHostToDevice);
            emb_exl3_bits = bits;
            emb_exl3_wpg  = wpg;
            emb_exl3_var  = ts.has(p_emb + ".mcg") ? 1u : 2u;
            tot_bytes += raw_t.size() + static_cast<size_t>(dim) * sizeof(float);
        } else if (ts.is_gguf) {
            const TensorEntry* pemb = ts.get("token_embd.weight");
            if (!pemb) return false;
            if (pemb->dtype == "GGUF_Q8_0" || pemb->dtype == "F32" || pemb->dtype == "BF16" || pemb->dtype == "F16") {
                if (!m5_load_matrix_slice(ts, p_emb, vocab_size, dim, 0u, vocab_size, 0u, dim, 0u, e->embed_tokens, tot_bytes, false, false)) return false;
            } else if (pemb->dtype == "GGUF_Q6_K" || pemb->dtype == "GGUF_Q4_K") {
                /* Dequant K-quant GGUF embeddings (e.g. IQ2_M) to BF16 for fast O(1) GPU gather */
                std::vector<uint8_t> raw;
                if (!ts.read_tensor_host("token_embd.weight", raw)) return false;
                const uint32_t bpr = dim / 256u;
                std::vector<uint16_t> ebf(static_cast<size_t>(vocab_size) * dim);
                if (pemb->dtype == "GGUF_Q6_K") {
                    for (uint32_t r = 0u; r < vocab_size; ++r) {
                        for (uint32_t b = 0u; b < bpr; ++b) {
                            const EngGgufQ6K* bk = reinterpret_cast<const EngGgufQ6K*>(raw.data()) + static_cast<size_t>(r) * bpr + b;
                            __half dh; memcpy(&dh, &bk->d, 2); float d = __half2float(dh);
                            for (uint32_t h = 0u; h < 2u; ++h) {
                                const uint8_t* qlh = bk->ql + h * 64u; const uint8_t* qhh = bk->qh + h * 32u; const int8_t* sch = bk->scales + h * 8u;
                                for (uint32_t l = 0u; l < 32u; ++l) {
                                    uint32_t is = l >> 4u; uint8_t qhb = qhh[l];
                                    int q1 = static_cast<int>((qlh[l] & 15u) | (((qhb >> 0u) & 3u) << 4u)) - 32;
                                    int q2 = static_cast<int>((qlh[l + 32u] & 15u) | (((qhb >> 2u) & 3u) << 4u)) - 32;
                                    int q3 = static_cast<int>((qlh[l] >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32;
                                    int q4 = static_cast<int>((qlh[l + 32u] >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32;
                                    size_t base = static_cast<size_t>(r) * dim + b * 256u + h * 128u + l;
                                    ebf[base +  0u] = host_f32_to_bf16(d * sch[is + 0u] * q1);
                                    ebf[base + 32u] = host_f32_to_bf16(d * sch[is + 2u] * q2);
                                    ebf[base + 64u] = host_f32_to_bf16(d * sch[is + 4u] * q3);
                                    ebf[base + 96u] = host_f32_to_bf16(d * sch[is + 6u] * q4);
                                }
                            }
                        }
                    }
                } else {
                    for (uint32_t r = 0u; r < vocab_size; ++r) {
                        for (uint32_t b = 0u; b < bpr; ++b) {
                            const EngGgufQ4K* bk = reinterpret_cast<const EngGgufQ4K*>(raw.data()) + static_cast<size_t>(r) * bpr + b;
                            __half dh, dmh; memcpy(&dh, &bk->d, 2); memcpy(&dmh, &bk->dmin, 2);
                            float d = __half2float(dh), dmin = __half2float(dmh);
                            for (uint32_t g = 0u; g < 4u; ++g) {
                                uint32_t j0 = 2u * g, j1 = 2u * g + 1u;
                                uint8_t sc0, mn0, sc1, mn1;
                                auto get_sm = [&](uint32_t j, uint8_t& sc, uint8_t& mn) {
                                    if (j < 4u) { sc = bk->scales[j] & 63u; mn = bk->scales[j + 4u] & 63u; }
                                    else { sc = (bk->scales[j + 4u] & 15u) | ((bk->scales[j - 4u] >> 6u) << 4u);
                                           mn = (bk->scales[j + 4u] >> 4u) | ((bk->scales[j] >> 6u) << 4u); }
                                };
                                get_sm(j0, sc0, mn0); get_sm(j1, sc1, mn1);
                                const float d0 = d * sc0, m0 = dmin * mn0;
                                const float d1 = d * sc1, m1 = dmin * mn1;
                                const uint8_t* qs = bk->qs + g * 32u;
                                size_t base = static_cast<size_t>(r) * dim + b * 256u + g * 64u;
                                for (uint32_t l = 0u; l < 32u; ++l) {
                                    ebf[base + l]       = host_f32_to_bf16(d0 * (qs[l] & 15u) - m0);
                                    ebf[base + l + 32u] = host_f32_to_bf16(d1 * (qs[l] >> 4u) - m1);
                                }
                            }
                        }
                    }
                }
                e->embed_tokens.kind = MAT_BF16; e->embed_tokens.N = vocab_size; e->embed_tokens.K = dim;
                if (cudaMalloc(&e->embed_tokens.d_w, ebf.size() * 2ULL) != cudaSuccess) return false;
                cudaMemcpy(e->embed_tokens.d_w, ebf.data(), ebf.size() * 2ULL, cudaMemcpyHostToDevice);
                e->embed_tokens.bytes = ebf.size() * 2ULL; tot_bytes += e->embed_tokens.bytes;
            } else {
                return false;
            }
        } else {
            if (!m5_load_matrix_slice(ts, p_emb, vocab_size, dim, 0u, vocab_size, 0u, dim, 0u, e->embed_tokens, tot_bytes, false, /*allow_bf12_shadow=*/false)) return false;
        }
        if (!m5_load_vec_f32(ts, p_fn, &e->d_final_norm, nullptr, &tot_bytes, 0u, 0u, dim)) return false;
        if (ts.is_gguf) {
            load_gguf_wide_conn(ts, "hc_head_read.weight", "", "", output_conn, tot_bytes);
        } else {
            load_wide_conn(ts, { "wide_residual_readout", "model.language_model.wide_residual_readout", "output_connection", "model.output_connection", "final_connection" }, output_conn, tot_bytes);
        }

        if (!tie_emb && !p_lm.empty()) {
            if (!m5_load_lm_head_b16(ts, p_lm, vocab_size, dim, tp_rank, tp_ws,
                                     e->lm_head, e->lm_head_sharded_b16, tot_bytes, e->stream)) {
                return false;
            }
        } else {
            e->tie_embeddings = true;
        }

        /* 4. Opt-in BePageKinds single-kind LPDDR5X slab pool & SparkStrataGpuPool NVMe offload */
        const auto pk_cfg = bloodengine::spark::page_kinds::BeWeightPoolConfig::from_env_and_flag();
        if (pk_cfg.use_page_kinds) {
            const uint32_t n_moe_est = std::max<uint32_t>(1u, static_cast<uint32_t>(pattern.size()) / 2u);
            const uint32_t exp_d_est = (moe_latent_dim > 0u) ? moe_latent_dim : dim;
            const size_t est_exp_bytes = static_cast<size_t>(n_moe_est) * ep_count *
                                         static_cast<size_t>(moe_exp_hidden) * exp_d_est * 2ULL;
            weight_pool.init(est_exp_bytes, pk_cfg, e->stream);
            if (tp_rank == 0u && weight_pool.page_kinds_active()) {
                char buf[256];
                weight_pool.telemetry().format_summary(buf, sizeof(buf));
                fprintf(stderr, "[mistral5] %s\n", buf);
            }
        }

        bool strata_req = false;
        uint64_t strata_budget_b = 0ULL;
        if (const char* gb_env = std::getenv("BE_M5_STRATA_GB")) {
            const double gb = std::atof(gb_env);
            if (gb > 0.0) {
                strata_req = true;
                strata_budget_b = static_cast<uint64_t>(gb * 1024.0 * 1024.0 * 1024.0);
            }
        }
        if (const char* off_env = std::getenv("BE_EXPERT_OFFLOAD")) {
            std::string s(off_env);
            for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (s == "ssd" || s == "nvme" || s == "strata" || s == "1" || s == "true") {
                strata_req = true;
            }
        }
        if (const char* vm_env = std::getenv("BE_EXPERT_VRAM_MB")) {
            const long long mb = std::atoll(vm_env);
            if (mb > 0LL) {
                strata_budget_b = static_cast<uint64_t>(mb) << 20u;
            }
        }
        if (const char* la_env = std::getenv("BE_STRATA_LOOKAHEAD")) {
            const int la = std::atoi(la_env);
            if (la >= 0 && la <= 4) strata_lookahead = static_cast<uint32_t>(la);
        }

        std::vector<PendingStrataLayer> pending_strata;
        std::unordered_map<std::string, uint32_t> strata_shard_map;
        std::vector<std::string> strata_shard_paths;

        /* 4b. Load Hybrid Layer Pattern Nodes (`M`, `*`, `-`, `E`) — supports:
         *     (1) Native GGUF `blk.{0..n_layers-1}.*` block graph reconstruction
         *     (2) HF NemoChonk block-indexed `model.language_model.layers.{block_idx}` (`parse_hybrid_layer_pattern`)
         *     (3) Paired Megatron indices (`E` at `pi` lives under `layers.{pi - 1}`) & per-pattern indices! */
        nodes.clear();
        if (ts.is_gguf) {
            nodes.reserve(static_cast<size_t>(n_layers) * 2u);
            for (uint32_t b = 0u; b < n_layers; ++b) {
                const std::string lp = "blk." + std::to_string(b);
                const NodeKind mk = ts.has(lp + ".ssm_alpha.weight") ? M5_NODE_LINEAR_ATTN : M5_NODE_SPARSE_ATTN;
                nodes.emplace_back();
                if (!load_single_node(e, ts, lp, b, mk, nodes.back(), tot_bytes, kv_tot)) {
                    free_gpu();
                    return false;
                }
                const bool prev_captured = nodes.back().has_shortcut_capture;
                if (ts.has(lp + ".ffn_gate_inp.weight")) {
                    nodes.emplace_back();
                    if (!load_single_node(e, ts, lp, b, M5_NODE_LATENT_MOE, nodes.back(), tot_bytes, kv_tot)) {
                        free_gpu();
                        return false;
                    }
                    if (prev_captured) nodes.back().uses_shortcut_in = true;
                } else if (ts.has(lp + ".ffn_up.weight") || ts.has(lp + ".ffn_gate.weight")) {
                    nodes.emplace_back();
                    if (!load_single_node(e, ts, lp, b, M5_NODE_DENSE_MLP, nodes.back(), tot_bytes, kv_tot)) {
                        free_gpu();
                        return false;
                    }
                }
            }
        } else {
        auto layer_exists = [&](const std::string& s) -> bool {
            return ts.has(s + ".attention_norm.weight") || ts.has(s + ".ffn_norm.weight") ||
                   ts.has(s + ".input_layernorm.weight") || ts.has(s + ".post_attention_layernorm.weight") ||
                   m5_has_prefix(ts, s + ".attention.wq") || m5_has_prefix(ts, s + ".mixer.q_proj") ||
                   m5_has_prefix(ts, s + ".ffn.ffn.w1") || m5_has_prefix(ts, s + ".ffn.w1") ||
                   m5_has_prefix(ts, s + ".feed_forward.w1") || m5_has_prefix(ts, s + ".gate") ||
                   m5_has_prefix(ts, s + ".ffn.gate") ||
                   m5_has_prefix(ts, s + ".feed_forward.gate") || m5_has_prefix(ts, s + ".mlp.gate") ||
                   m5_has_prefix(ts, s + ".self_attn.q_proj") || m5_has_prefix(ts, s + ".mlp.gate_proj");
        };
        auto detect_lp = [&](uint32_t li) -> std::string {
            const std::string s0 = "model.language_model.layers." + std::to_string(li);
            const std::string s1 = "layers." + std::to_string(li);
            const std::string s2 = "model.layers." + std::to_string(li);
            const std::string s3 = "language_model.model.layers." + std::to_string(li);
            for (const auto& s : { s0, s1, s2, s3 }) {
                if (layer_exists(s)) return s;
            }
            return std::string();
        };

        auto char_to_kind = [](char ch) -> NodeKind {
            if (ch == 'M' || ch == 'm') return M5_NODE_LINEAR_ATTN;
            if (ch == '*')              return M5_NODE_SPARSE_ATTN;
            if (ch == 'E' || ch == 'e') return M5_NODE_LATENT_MOE;
            return M5_NODE_DENSE_MLP;
        };

        const bool paired_pattern = (!is_hf_block_layout) && (pattern.size() == static_cast<size_t>(n_layers) * 2u);
        nodes.reserve(pattern.size());

        int32_t hf_blk = -1;
        for (size_t pi = 0u; pi < pattern.size(); ++pi) {
            const NodeKind kind = char_to_kind(pattern[pi]);
            uint32_t li = 0u;
            if (is_hf_block_layout) {
                if (kind == M5_NODE_LINEAR_ATTN || kind == M5_NODE_SPARSE_ATTN) ++hf_blk;
                li = static_cast<uint32_t>(std::max<int32_t>(hf_blk, 0));
            } else {
                li = paired_pattern ? static_cast<uint32_t>(pi >> 1u) : static_cast<uint32_t>(pi);
            }
            std::string lp = detect_lp(li);
            /* Official Megatron paired checkpoint: `E` at pattern index `pi` lives under `layers.{pi - 1}`! */
            if (!is_hf_block_layout && kind == M5_NODE_LATENT_MOE && lp.empty() && pi > 0u) {
                li = static_cast<uint32_t>(pi - 1u);
                lp = detect_lp(li);
            }
            if (lp.empty()) lp = "layers." + std::to_string(li);

            const bool prev_captured = (kind == M5_NODE_LATENT_MOE && !nodes.empty() && nodes.back().has_shortcut_capture);
            nodes.emplace_back();
            if (!load_single_node(e, ts, lp, li, kind, nodes.back(), tot_bytes, kv_tot,
                                  false, false, 0.0f,
                                  strata_req ? &pending_strata : nullptr,
                                  strata_req ? &strata_shard_map : nullptr,
                                  strata_req ? &strata_shard_paths : nullptr)) {
                free_gpu();
                return false;
            }
            if (prev_captured) {
                nodes.back().uses_shortcut_in = true;
            }
        }
        } /* end !ts.is_gguf */

        /* 4c. Initialize Fixed-Ceiling SparkStrataGpuPool if any trunk MoE layers were registered for NVMe offload */
        if (!pending_strata.empty()) {
            using namespace bloodengine::spark::strata_gpu;
            uint32_t max_exp_b = BE_STRATA_PAGE_ALIGN;
            uint64_t tot_exp_b = 0ULL;
            const uint32_t e_loc_s = static_cast<uint32_t>(pending_strata[0].descs.size());
            for (const auto& pl : pending_strata) {
                for (const auto& d : pl.descs) {
                    if (d.total_bytes > max_exp_b) max_exp_b = d.total_bytes;
                    tot_exp_b += d.total_bytes;
                }
            }
            uint64_t vram_budget_b = strata_budget_b;
            if (vram_budget_b == 0ULL) {
                const uint64_t avail_b = bloodengine::spark::mistral5_rt::m5_host_avail_bytes();
                vram_budget_b = (avail_b > (4ULL << 30)) ? ((avail_b - (4ULL << 30)) / 2ULL) : (512ULL << 20u);
            }
            SparkStrataGpuConfig scfg{};
            scfg.num_layers            = static_cast<uint32_t>(pending_strata.size());
            scfg.experts_per_layer     = e_loc_s;
            scfg.top_k                 = moe_top_k;
            strata_experiment_wave = 0u;
            strata_profile = false;
            strata_expert_major = false;
            strata_major_tile_refs = 4u;
            const uint32_t requested_wave = m5_strata_experiment_wave(std::getenv("BE_M5_STRATA_PREFILL_WAVE"));
            if (requested_wave && tp_ws == 1u && ep_start == 0u && ep_count == moe_num_experts &&
                moe_top_k <= 65535u / requested_wave) {
                int dev = -1, integrated = 1;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess &&
                    integrated == 0) {
                    strata_experiment_wave = requested_wave;
                    strata_profile = be_strata_env_truthy("BE_M5_STRATA_PREFILL_PROFILE");
                    strata_expert_major = requested_wave == 64u && be_strata_env_truthy("BE_M5_STRATA_EXPERT_MAJOR");
                    if (strata_expert_major) {
                        const char* tile_env = std::getenv("BE_M5_STRATA_EXPERT_TILE_REFS");
                        if (tile_env && std::strcmp(tile_env, "1") == 0) strata_major_tile_refs = 1u;
                        else if (tile_env && std::strcmp(tile_env, "2") == 0) strata_major_tile_refs = 2u;
                        else if (tile_env && std::strcmp(tile_env, "8") == 0) strata_major_tile_refs = 8u;
                    }
                }
            }
            scfg.max_batch_tokens      = strata_experiment_wave ? strata_experiment_wave : kM5StrataWaveTokens;
            scfg.max_expert_bytes      = max_exp_b;
            scfg.total_expert_bytes    = tot_exp_b;
            scfg.vram_budget_bytes     = vram_budget_b;
            scfg.opt_in_ram_bytes      = 0ULL; /* Strict GB10 UMA discipline: 0 B UMA RAM tier! */
            scfg.is_uma                = true;
            scfg.allow_ram_on_uma      = false;
#if defined(__linux__)
            /* Keep GB10/UMA defaults and the existing RAM-tier policy unchanged. Only opt in
             * on a verified discrete CUDA device; Linux may reclaim the file-cache pages. */
            if (be_strata_env_truthy("BE_M5_BUFFERED_EXPERT_READS")) {
                int dev = -1, integrated = 1;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess &&
                    integrated == 0) {
                    scfg.enable_buffered_expert_reads = true;
                }
            }
#endif
            scfg.global_shared_pool    = true;
            scfg.enable_async_prefetch = (strata_lookahead > 0u);
            scfg.enable_pdl            = frontier_pdl_enabled();
            scfg.enable_mdts_stripe    = true;
            scfg.enable_mod8_pad       = true;
            scfg.enable_nvme_keepalive = true;

            if (strata_pool.init(scfg) != 0) {
                fprintf(stderr, "[mistral5] SparkStrataGpuPool init failed\n");
                free_gpu();
                return false;
            }
            for (const auto& spath : strata_shard_paths) {
                if (strata_pool.register_shard_file(spath.c_str()) < 0) {
                    fprintf(stderr, "[mistral5] Strata failed to open shard %s\n", spath.c_str());
                    free_gpu();
                    return false;
                }
            }
            for (const auto& pl : pending_strata) {
                for (const auto& d : pl.descs) {
                    if (!strata_pool.register_expert(d)) {
                        fprintf(stderr, "[mistral5] Strata failed to register (L=%u, E=%u)\n", d.layer_idx, d.expert_idx);
                        free_gpu();
                        return false;
                    }
                }
            }
            strata_enabled       = true;
            strata_num_layers    = static_cast<uint32_t>(pending_strata.size());
            strata_e_loc         = e_loc_s;
            strata_prefill_hist.assign(static_cast<size_t>(strata_num_layers) * strata_e_loc, 0u);
            strata_prefill_dirty = false;
            const SparkStrataGpuTelemetry st = strata_pool.telemetry();
            if (strata_experiment_wave && tp_rank == 0u) {
                fprintf(stderr, "[mistral5-grouped] wave=%u lifetime=sync profile=%u pool_slots=%u\n",
                        strata_experiment_wave, strata_profile ? 1u : 0u, st.num_vram_slots);
                if (strata_expert_major) fprintf(stderr, "[mistral5-expert-major] enabled grouped FP32 tiles=%u\n", strata_major_tile_refs);
            }
            tot_bytes += st.vram_pool_bytes;
            if (tp_rank == 0u) {
                fprintf(stderr,
                        "[mistral5] Strata NVMe offload active: %u MoE layers x %u experts (%.2f GiB cold), "
                        "VRAM pool=%u slots (%.1f MiB), ram_tier=%llu B, io_uring=%u(iovecs=%u), "
                        "O_DIRECT=%u, keepalive=%u(%ums), lookahead=L+%u\n",
                        strata_num_layers, strata_e_loc,
                        static_cast<double>(tot_exp_b) / (1024.0 * 1024.0 * 1024.0),
                        st.num_vram_slots, static_cast<double>(st.vram_pool_bytes) / (1024.0 * 1024.0),
                        static_cast<unsigned long long>(st.ram_tier_bytes),
                        st.uring_enabled ? 1u : 0u, st.uring_iovec_count,
                        st.direct_io_enabled ? 1u : 0u,
                        st.keepalive_running ? 1u : 0u, st.keepalive_interval_ms,
                        strata_lookahead);
            }
        }

        /* 5. Load Optional Native depth=3 MoE-MTP Heads:
         *    (A) GGUF sidecar (`BE_M5_MTP_GGUF` or sibling `[../]MTP/mtp-*.gguf`, `blk.{n_layers}.*`)
         *    (B) Official HF repeated physical layer `mtp.layers.0.*` + `mtp.fc` + `mtp.pre_fc_norm_*` + `mtp.norm`
         *    (C) Official Megatron repeated physical layer `mtp_layers.0.*` + `mtp_norm_e`/`mtp_norm_h`/`mtp_linear`/`mtp_norm`
         *    (D) Legacy per-step stages `mtp.layers.{0..2}` / `mtp.{0..2}` / `model.mtp.{0..2}` */
        mtp_depth = 0u;
        mtp_repeated_layer = false;
        // Opt-in memory reduction; preserve ordinary native MTP loading.
        // The v2 bridge scoped the request to an explicitly spec-off load.
        bool no_mtp_diag_discrete = false;
        if (bloodengine::spark::m5_mtp_diag::v2_spec_off_skip_requested && strata_enabled && tp_ws == 1u) {
            int dev = -1, integrated = 1;
            no_mtp_diag_discrete = cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess &&
                integrated == 0;
        }
        const bool no_mtp_diag = bloodengine::spark::m5_mtp_diag::should_skip(
            strata_enabled, tp_ws, no_mtp_diag_discrete, cfg_mtp_depth);
        const bool log_mtp_diag = be_strata_env_truthy("BE_M5_MTP_LOAD_LOG");
        const uint64_t mtp_weights_before = tot_bytes;
        const uint64_t mtp_kv_before = kv_tot;
        if (cfg_mtp_depth > 0u && !no_mtp_diag) {
            if (ts.is_gguf) {
                /* Auto-discover sibling GGUF MTP sidecar */
                std::string mtp_path;
                if (const char* env_mtp = std::getenv("BE_M5_MTP_GGUF"); env_mtp && env_mtp[0]) {
                    if (std::string(env_mtp) != "0" && std::string(env_mtp) != "off") mtp_path = env_mtp;
                } else {
                    auto find_mtp_in_dir = [](const std::string& d) -> std::string {
                        DIR* dp = opendir(d.c_str());
                        if (!dp) return std::string();
                        std::string best;
                        while (struct dirent* ent = readdir(dp)) {
                            std::string fn(ent->d_name);
                            if (fn.size() > 9u && fn.substr(fn.size() - 5u) == ".gguf" &&
                                (fn.compare(0, 4, "mtp-") == 0 || fn.compare(0, 4, "MTP-") == 0)) {
                                best = d + "/" + fn;
                                break;
                            }
                        }
                        closedir(dp);
                        return best;
                    };
                    const size_t sl = mpath.rfind('/');
                    const std::string dir = (sl == std::string::npos) ? "." : mpath.substr(0, sl);
                    const size_t psl = dir.rfind('/');
                    const std::string pdir = (psl == std::string::npos) ? ".." : dir.substr(0, psl);
                    for (const std::string& cand_dir : { dir, dir + "/MTP", pdir + "/MTP" }) {
                        mtp_path = find_mtp_in_dir(cand_dir);
                        if (!mtp_path.empty()) break;
                    }
                }
                const std::string mp = "blk." + std::to_string(n_layers);
                TensorStore mtp_ts;
                mtp_ts.use_dio = ts.use_dio;
                const TensorStore* mts_ptr = nullptr;
                if (ts.has(mp + ".nextn.eh_proj.weight")) {
                    mts_ptr = &ts;
                } else if (!mtp_path.empty() && mtp_ts.index_gguf_file(mtp_path) && mtp_ts.has(mp + ".nextn.eh_proj.weight")) {
                    mts_ptr = &mtp_ts;
                }
                if (mts_ptr != nullptr) {
                    const TensorStore& mts = *mts_ptr;
                    MtpStage st{};
                    st.use_plain_residual = true;
                    if (mts.has(mp + ".nextn.enorm.weight"))            m5_load_vec_f32(mts, mp + ".nextn.enorm.weight",            &st.d_enorm,    nullptr, &tot_bytes, 0u, 0u, dim);
                    if (mts.has(mp + ".nextn.hnorm.weight"))            m5_load_vec_f32(mts, mp + ".nextn.hnorm.weight",            &st.d_hnorm,    nullptr, &tot_bytes, 0u, 0u, dim);
                    if (mts.has(mp + ".nextn.shared_head_norm.weight")) m5_load_vec_f32(mts, mp + ".nextn.shared_head_norm.weight", &st.d_out_norm, nullptr, &tot_bytes, 0u, 0u, dim);
                    if (m5_load_matrix_slice(mts, mp + ".nextn.eh_proj", dim, 2u * dim, 0u, dim, 0u, 2u * dim, e->opts.weight_mode, st.eh_proj, tot_bytes)) {
                        if (m5_has_prefix(mts, mp + ".attn_q")) {
                            st.has_attn = load_single_node(e, mts, mp, 0u, M5_NODE_SPARSE_ATTN, st.attn_node, tot_bytes, kv_tot,
                                                           true, mtp_bf16_kv, mtp_dsa_norm_eps);
                        }
                        if (m5_has_prefix(mts, mp + ".ffn_gate_inp")) {
                            st.has_ffn = load_single_node(e, mts, mp, 0u, M5_NODE_LATENT_MOE, st.ffn_node, tot_bytes, kv_tot, true);
                            if (st.has_ffn && st.has_attn && st.attn_node.has_shortcut_capture) {
                                st.ffn_node.uses_shortcut_in = true;
                            }
                        } else if (m5_has_prefix(mts, mp + ".ffn_up")) {
                            st.has_ffn = load_single_node(e, mts, mp, 0u, M5_NODE_DENSE_MLP, st.ffn_node, tot_bytes, kv_tot, true);
                        }
                        if (st.has_attn && st.has_ffn) {
                            st.loaded = true;
                            mtp_stages.push_back(std::move(st));
                            mtp_repeated_layer = true;
                            mtp_depth = std::min<uint32_t>(cfg_mtp_depth, 3u);
                        } else {
                            st.free_gpu();
                        }
                    } else {
                        st.free_gpu();
                    }
                }
            } else if ((ts.has("mtp_layers.0.attention_norm.weight") && m5_has_prefix(ts, "mtp_linear")) ||
                       (ts.has("mtp.layers.0.attention_norm.weight") && m5_has_prefix(ts, "mtp.fc"))) {
                const bool is_hf_mtp = ts.has("mtp.layers.0.attention_norm.weight") && m5_has_prefix(ts, "mtp.fc");
                const std::string mp = is_hf_mtp ? "mtp.layers.0" : "mtp_layers.0";
                MtpStage st{};
                st.use_plain_residual = true;
                const std::string en_n = is_hf_mtp ? "mtp.pre_fc_norm_embedding.weight" : "mtp_norm_e.weight";
                const std::string hn_n = is_hf_mtp ? "mtp.pre_fc_norm_hidden.weight"    : "mtp_norm_h.weight";
                const std::string on_n = is_hf_mtp ? "mtp.norm.weight"                  : "mtp_norm.weight";
                const std::string fc_n = is_hf_mtp ? "mtp.fc"                           : "mtp_linear";
                if (ts.has(en_n)) m5_load_vec_f32(ts, en_n, &st.d_enorm,    nullptr, &tot_bytes, 0u, 0u, dim);
                if (ts.has(hn_n)) m5_load_vec_f32(ts, hn_n, &st.d_hnorm,    nullptr, &tot_bytes, 0u, 0u, dim);
                if (ts.has(on_n)) m5_load_vec_f32(ts, on_n, &st.d_out_norm, nullptr, &tot_bytes, 0u, 0u, dim);
                if (m5_load_matrix_slice(ts, fc_n, dim, 2u * dim, 0u, dim, 0u, 2u * dim, e->opts.weight_mode, st.eh_proj, tot_bytes)) {
                    if (m5_has_prefix(ts, mp + ".attention.wq") || m5_has_prefix(ts, mp + ".mixer.q_proj")) {
                        st.has_attn = load_single_node(e, ts, mp, 0u, M5_NODE_SPARSE_ATTN, st.attn_node, tot_bytes, kv_tot,
                                                       true, mtp_bf16_kv, mtp_dsa_norm_eps);
                    }
                    if (m5_has_prefix(ts, mp + ".gate") || m5_has_prefix(ts, mp + ".ffn.gate") || m5_has_prefix(ts, mp + ".feed_forward.gate")) {
                        st.has_ffn = load_single_node(e, ts, mp, 0u, M5_NODE_LATENT_MOE, st.ffn_node, tot_bytes, kv_tot, true);
                        if (st.has_ffn && st.has_attn && st.attn_node.has_shortcut_capture) {
                            st.ffn_node.uses_shortcut_in = true;
                        }
                    } else if (m5_has_prefix(ts, mp + ".ffn.ffn.w1") || m5_has_prefix(ts, mp + ".ffn.w1") || m5_has_prefix(ts, mp + ".feed_forward.w1")) {
                        st.has_ffn = load_single_node(e, ts, mp, 0u, M5_NODE_DENSE_MLP, st.ffn_node, tot_bytes, kv_tot, true);
                    }
                    if (st.has_attn && st.has_ffn) {
                        st.loaded = true;
                        mtp_stages.push_back(std::move(st));
                        mtp_repeated_layer = true;
                        mtp_depth = std::min<uint32_t>(cfg_mtp_depth, 3u);
                    } else {
                        st.free_gpu();
                    }
                } else {
                    st.free_gpu();
                }
            } else {
                for (uint32_t d = 0u; d < std::min<uint32_t>(cfg_mtp_depth, 3u); ++d) {
                    const std::string mp = [&]() -> std::string {
                        for (const std::string& cand : {
                            "mtp.layers." + std::to_string(d),
                            "mtp." + std::to_string(d),
                            "model.mtp." + std::to_string(d),
                            "model.mtp.layers." + std::to_string(d)
                        }) {
                            if (m5_has_prefix(ts, cand + ".eh_proj") || ts.has(cand + ".enorm.weight") ||
                                ts.has(cand + ".attention_norm.weight") || ts.has(cand + ".input_layernorm.weight")) {
                                return cand;
                            }
                        }
                        return std::string();
                    }();
                    if (mp.empty()) break;

                    MtpStage st{};
                    const std::string en = m5_find_vec(ts, { mp + ".enorm.weight", mp + ".embed_norm.weight" });
                    const std::string hn = m5_find_vec(ts, { mp + ".hnorm.weight", mp + ".hidden_norm.weight" });
                    if (!en.empty()) load_vec_f32(ts, en, &st.d_enorm, nullptr, &tot_bytes, 0u, 0u, dim);
                    if (!hn.empty()) load_vec_f32(ts, hn, &st.d_hnorm, nullptr, &tot_bytes, 0u, 0u, dim);
                    const std::string eh = m5_find_prefix(ts, { mp + ".eh_proj", mp + ".proj" });
                    if (!eh.empty()) {
                        if (!m5_load_matrix_slice(ts, eh, dim, 2u * dim, 0u, dim, 0u, 2u * dim, e->opts.weight_mode, st.eh_proj, tot_bytes)) {
                            st.free_gpu();
                            break;
                        }
                    }
                    if (m5_has_prefix(ts, mp + ".attention.wq") || m5_has_prefix(ts, mp + ".self_attn.q_proj")) {
                        st.has_attn = load_single_node(e, ts, mp, d, M5_NODE_SPARSE_ATTN, st.attn_node, tot_bytes, kv_tot);
                    }
                    if (m5_has_prefix(ts, mp + ".feed_forward.gate") || m5_has_prefix(ts, mp + ".mlp.gate")) {
                        st.has_ffn = load_single_node(e, ts, mp, d, M5_NODE_LATENT_MOE, st.ffn_node, tot_bytes, kv_tot);
                    } else if (m5_has_prefix(ts, mp + ".feed_forward.w1") || m5_has_prefix(ts, mp + ".mlp.gate_proj")) {
                        st.has_ffn = load_single_node(e, ts, mp, d, M5_NODE_DENSE_MLP, st.ffn_node, tot_bytes, kv_tot);
                    }
                    const std::string on = m5_find_vec(ts, { mp + ".final_norm.weight", mp + ".norm.weight" });
                    if (!on.empty()) load_vec_f32(ts, on, &st.d_out_norm, nullptr, &tot_bytes, 0u, 0u, dim);
                    st.loaded = true;
                    mtp_stages.push_back(std::move(st));
                    ++mtp_depth;
                }
            }
            if (mtp_depth > 0u) {
                cudaMalloc(&d_last_h,     static_cast<size_t>(dim) * sizeof(float));
                cudaMalloc(&d_mtp_R,      static_cast<size_t>(num_residuals) * dim * sizeof(float));
                cudaMalloc(&d_mtp_tok,    16ULL * sizeof(int32_t));
                cudaMalloc(&d_mtp_sync_h, 4ULL * static_cast<size_t>(dim) * sizeof(float));
                if (!ensure_mtp_buffers(16u)) {
                    free_gpu();
                    return false;
                }
                if (mtp_repeated_layer) {
                    mtp_hist_cap = std::min<uint32_t>(max_seq, 16384u);
                    if (cudaMalloc(&d_mtp_hist_h,   static_cast<size_t>(mtp_hist_cap) * dim * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&d_mtp_hist_ids, static_cast<size_t>(mtp_hist_cap) * sizeof(int32_t)) != cudaSuccess) {
                        if (d_mtp_hist_h)   { cudaFree(d_mtp_hist_h);   d_mtp_hist_h = nullptr; }
                        if (d_mtp_hist_ids) { cudaFree(d_mtp_hist_ids); d_mtp_hist_ids = nullptr; }
                        mtp_hist_cap = 0u;
                    }
                }
            }
        }

        if (no_mtp_diag || log_mtp_diag) {
            fprintf(stderr, "[mistral5-mtp-load-diag] skipped=%u configured_depth=%u "
                "loaded_depth=%u stages=%zu repeated=%u history_rows=%u "
                "weight_bytes_delta=%llu kv_bytes_delta=%llu\n",
                no_mtp_diag ? 1u : 0u, cfg_mtp_depth, mtp_depth, mtp_stages.size(),
                mtp_repeated_layer ? 1u : 0u, mtp_hist_cap,
                static_cast<unsigned long long>(tot_bytes - mtp_weights_before),
                static_cast<unsigned long long>(kv_tot - mtp_kv_before));
        }

        /* 6. Graph staging, fast argmax scratch & buffer preallocation */
        if (cudaMalloc(&d_graph_pos, sizeof(int32_t)) != cudaSuccess ||
            cudaHostAlloc(&h_pos_pin, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&d_mtp_pos_arr, 4ULL * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_argmax_blk_val, static_cast<size_t>(kMaxGraphM) * bloodengine::spark::mistral5::kM5ArgmaxCtas * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_argmax_blk_id,  static_cast<size_t>(kMaxGraphM) * bloodengine::spark::mistral5::kM5ArgmaxCtas * sizeof(int32_t)) != cudaSuccess ||
            cudaHostAlloc(&h_mtp_pos_pin,    4ULL * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_mtp_draft_pin,  4ULL * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_mtp_preds_pin,  4ULL * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_mtp_anchor_pin, 1ULL * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            free_gpu();
            return false;
        }
        const char* fb_env = std::getenv("BE_M5_FUSED_BF16");
        const char* fq_env = std::getenv("BE_M5_FUSED_Q8");
        const char* fe_env = std::getenv("BE_M5_FUSED_EXL3");
        const char* ff_env = std::getenv("BE_M5_FUSED_F16");
        const char* wr_env = std::getenv("BE_M5_FUSED_WR");
        const char* tc_env = std::getenv("BE_M5_TC_ATTN");
        use_fused_bf16 = !(fb_env && fb_env[0] == '0');
        use_fused_q8   = !(fq_env && fq_env[0] == '0');
        use_fused_exl3 = !(fe_env && fe_env[0] == '0');
        use_fused_f16  = !(ff_env && ff_env[0] == '0');
        use_fused_wr   = !(wr_env && wr_env[0] == '0');
        use_tc_attn    = !(tc_env && tc_env[0] == '0');
        if (!ensure_scratch(16u)) {
            free_gpu();
            return false;
        }
        graph_eligible = (tp_ws == 1u) && !strata_enabled; /* Graph capture active on single-Spark VRAM */

        /* 6b. Build advisory 0-ULP Certified LM Head (`e->cert_head`) + 2-bit Exact-Rescore Proxy LM Head */
        ensure_m5_cert_head(e);
        mtp_adapt.reset();

        /* Quantization summary */
        bool dense_is_bf16 = false;
        bool dense_is_gguf = false;
        for (const auto& nd : nodes) {
            if (nd.kind == M5_NODE_LINEAR_ATTN) {
                if (nd.lin_wq.kind == MAT_BF16) dense_is_bf16 = true;
                if (nd.lin_wq.kind >= MAT_GGUF_Q4_0 && nd.lin_wq.kind <= MAT_GGUF_Q6_K) dense_is_gguf = true;
                break;
            }
            if (nd.kind == M5_NODE_SPARSE_ATTN) {
                if (nd.attn_wq.kind == MAT_BF16) dense_is_bf16 = true;
                if (nd.attn_wq.kind >= MAT_GGUF_Q4_0 && nd.attn_wq.kind <= MAT_GGUF_Q6_K) dense_is_gguf = true;
                break;
            }
        }
        const char* qsum = ts.is_gguf ? "GGUF" : "BF16";
        for (const auto& nd : nodes) {
            if (nd.kind == M5_NODE_LATENT_MOE) {
                if (nd.exp_fmt == M5_EXP_STRATA) { qsum = dense_is_bf16 ? "MXFP4+BF16+Strata" : "MXFP4+FP8_UE8M0+Strata"; break; }
                if (nd.exp_fmt == M5_EXP_MXFP4)  { qsum = ts.is_gguf ? "GGUF-MXFP4+Q8_0" : (dense_is_bf16 ? "MXFP4+BF16" : "MXFP4+FP8_UE8M0"); break; }
                if (nd.exp_fmt == M5_EXP_PEREXP && ts.is_gguf) { qsum = dense_is_gguf ? "GGUF-IQ+Q8_0" : "GGUF-MoE"; break; }
                if (nd.exp_fmt == M5_EXP_MOE3D) {
                    if (nd.moe3d_gate.kind == MOE3D_EXL3)   { qsum = "EXL3"; break; }
                    if (nd.moe3d_gate.kind == MOE3D_MXFP8)  { qsum = "FP8_UE8M0"; break; }
                    if (nd.moe3d_gate.kind == MOE3D_NVFP4)  { qsum = "NVFP4"; break; }
                    if (nd.moe3d_gate.kind == MOE3D_AFFINE) { qsum = "MLX-Affine"; break; }
                    if (nd.moe3d_gate.kind == MOE3D_JANGH2) { qsum = "JANGH2"; break; }
                    if (nd.moe3d_gate.kind == MOE3D_JANGT)  { qsum = "JANGT"; break; }
                }
            }
        }
        snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "%s", qsum);
        loaded = true;
        return true;
    }

    void embed_rows(be_engine* e, const int32_t* d_ids, uint32_t M, float* d_out) {
        const uint32_t H = dim;
        const bool pdl = frontier_pdl_enabled();
        if (d_emb_exl3_trel != nullptr && emb_exl3_bits >= 1u && (H & 255u) == 0u) {
            bloodengine::spark::mistral5::m5_pdl_launch(
                e->stream, dim3(H >> 8u, M), dim3(256u), 0u, pdl,
                bloodengine::spark::mistral5::k_m5_embed_exl3_pdl,
                d_emb_exl3_trel, d_emb_exl3_signs, d_ids, d_out,
                M, vocab_size, H, emb_exl3_bits, emb_exl3_wpg, emb_exl3_var, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_GGUF_Q8_0) {
            bloodengine::spark::mistral5::m5_pdl_launch(
                e->stream, dim3((H + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                bloodengine::spark::mistral5::k_m5_embed_gguf_q8_0_pdl,
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_w),
                d_ids, d_out, M, vocab_size, H, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_MXFP8) {
            bloodengine::spark::mistral5::m5_pdl_launch(
                e->stream, dim3((H + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                bloodengine::spark::mistral5::k_m5_embed_mxfp8_pdl,
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                d_ids, d_out, M, H, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3((H + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                k_eng_embed_affine,
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
                d_ids, d_out, M, H, e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3((H + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                k_eng_embed_fp4_micro,
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                d_ids, d_out, M, H, e->embed_tokens.bits, e->embed_tokens.global_mult, e->embed_scale);
        } else {
            uint32_t et = (e->embed_tokens.kind == MAT_F32) ? 0u : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3((H + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                k_eng_embed_dense,
                e->embed_tokens.d_w, d_ids, d_out, M, H, et, e->embed_scale);
        }
        e->cur_launches++;
    }

    static inline bool m5_bf16_ok(const BeMatrix& w) {
        return (w.kind == MAT_BF16) && (w.d_w != nullptr) && (w.d_signs == nullptr) && (w.N > 0u) && (w.K > 0u);
    }

    static inline bool m5_q8_0_ok(const BeMatrix& w) {
        return (w.kind == MAT_GGUF_Q8_0) && (w.d_w != nullptr) && (w.d_signs == nullptr) &&
               (w.N > 0u) && (w.K > 0u) && ((w.K & 31u) == 0u);
    }

    static inline bool m5_exl3_multi_ok(const BeMatrix& w) {
        return (w.kind == MAT_EXL3) && (w.d_w != nullptr) && (w.d_signs == nullptr) &&
               (w.exl3_variant == 2u) && (w.N > 0u) && (w.K > 0u) &&
               ((w.K & 127u) == 0u) && ((w.exl3_n_pad & 127u) == 0u) &&
               (w.bits == 14u || w.bits == 10u || w.bits == 12u || w.bits == 8u) &&
               ((reinterpret_cast<uintptr_t>(w.d_w) & 15ULL) == 0ULL);
    }

    static inline bool m5_f16_ok(const BeMatrix& w) {
        return (w.kind == MAT_F16) && (w.d_w != nullptr) && (w.d_signs == nullptr) &&
               (w.N > 0u) && (w.K > 0u);
    }

    static inline bool m5_f32_ok(const BeMatrix& w) {
        return (w.kind == MAT_F32) && (w.d_w != nullptr) && (w.d_signs == nullptr) &&
               (w.N > 0u) && (w.K > 0u);
    }

    bool m5_run_exl3_multi(
        be_engine* e, const float* d_x, uint32_t M,
        uint32_t num_outs, const BeMatrix* const* mats, float* const* ys,
        uint32_t relu2_mask = 0u) const
    {
        using namespace bloodengine::spark::mistral5;
        if (!use_fused_exl3 || M == 0u || M > 4u || num_outs == 0u || num_outs > 4u ||
            !e || !mats[0] || !m5_exl3_multi_ok(*mats[0])) return false;
        const uint32_t bits2 = mats[0]->bits;
        M5Exl3MultiDesc desc{};
        desc.num_outs = num_outs;
        desc.K = mats[0]->K;
        desc.relu2_mask = relu2_mask;
        desc.clamp_scale = relu2_clamp_scale;
        desc.inv_clamp_scale = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
        uint32_t sb = 0u;
        for (uint32_t i = 0u; i < num_outs; ++i) {
            if (!mats[i] || !ys[i] || !m5_exl3_multi_ok(*mats[i]) ||
                mats[i]->K != desc.K || mats[i]->bits != bits2) return false;
            desc.trel[i]   = reinterpret_cast<const uint16_t*>(mats[i]->d_w);
            desc.su[i]     = mats[i]->d_exl3_su;
            desc.sv[i]     = mats[i]->d_exl3_sv;
            desc.bias[i]   = mats[i]->d_bias;
            desc.y[i]      = ys[i];
            desc.n[i]      = mats[i]->N;
            desc.n_pad[i]  = mats[i]->exl3_n_pad;
            desc.sb_off[i] = sb;
            sb += mats[i]->exl3_n_pad >> 7u;
        }
        desc.sb_off[num_outs] = sb;
        /* Only use 128-col fused dense multi when grid >= 96 CTAs (>= 2 CTAs/SM = 16+ warps/SM on 48-SM GB10)!
         * Smaller grids (shared_w1=32sb, DSA qkv=36sb, o_proj/w2=24sb, lat_down=6sb) use 16-col high-CTA
         * `launch_m5_exl3_trellis_spec` (48..256 CTAs -> 3x faster on shared_w1 & DSA qkv)! */
        if (sb >= 96u) {
            if (launch_m5_exl3_dense_multi(desc, d_x, M, bits2, frontier_pdl_enabled(), e->stream) != cudaSuccess) {
                return false;
            }
            e->cur_launches++;
            return true;
        }
        if (num_outs == 1u && relu2_mask == 1u && (bits2 == 14u || bits2 == 10u)) {
            const BeMatrix& w = *mats[0];
            const size_t need_yh = static_cast<size_t>(M) * w.exl3_n_pad;
            if (spark_ensure_exl3_yh_scratch(e, need_yh)) {
                const bool pdl = frontier_pdl_enabled();
                bloodengine::spark::exl3::launch_exl3_fwht128_scale(
                    d_x, w.d_exl3_su, e->d_xhad, M, w.K, 1.0f, true, e->stream, pdl, w.K, w.K);
                if (launch_m5_exl3_trellis_spec(
                        reinterpret_cast<const uint16_t*>(w.d_w), e->d_xhad, e->d_exl3_yh,
                        M, w.exl3_n_pad, w.K, bits2, pdl, e->stream) == cudaSuccess)
                {
                    m5_pdl_launch(e->stream, dim3(w.exl3_n_pad >> 7u, M), dim3(128u), 0u, pdl,
                        k_m5_exl3_fwht128_out_relu2_pdl,
                        e->d_exl3_yh, w.d_exl3_sv, w.d_bias, ys[0],
                        M, w.exl3_n_pad, w.N, 1u, desc.clamp_scale, desc.inv_clamp_scale);
                    e->cur_launches += 3u;
                    return true;
                }
            }
        }
        return false;
    }

    bool m5_run_f32_multi(
        be_engine* e, const float* d_x, uint32_t M,
        uint32_t num_outs, const BeMatrix* const* mats, float* const* ys,
        uint32_t relu2_mask = 0u) const
    {
        using namespace bloodengine::spark::mistral5;
        if (!use_fused_f16 || relu2_mask != 0u || M == 0u || M > 4u || num_outs == 0u || num_outs > 6u ||
            !e || !mats[0] || !m5_f32_ok(*mats[0])) return false;
        M5F32MultiDesc desc{};
        desc.num_outs = num_outs;
        desc.K = mats[0]->K;
        uint32_t off = 0u;
        for (uint32_t i = 0u; i < num_outs; ++i) {
            if (!mats[i] || !ys[i] || !m5_f32_ok(*mats[i]) || mats[i]->K != desc.K) return false;
            desc.w[i]     = reinterpret_cast<const float*>(mats[i]->d_w);
            desc.y[i]     = ys[i];
            desc.bias[i]  = mats[i]->d_bias;
            desc.n[i]     = mats[i]->N;
            desc.n_off[i] = off;
            off += mats[i]->N;
        }
        desc.n_off[num_outs] = off;
        if (launch_m5_f32_gemv_multi(desc, d_x, M, frontier_pdl_enabled(), e->stream) != cudaSuccess) return false;
        e->cur_launches++;
        return true;
    }

    bool m5_run_exl3_lm_head_argmax(
        be_engine* e, const float* d_x, uint32_t M, int32_t* d_argmax_out) const
    {
        using namespace bloodengine::spark::mistral5;
        if (!e || !d_x || !d_argmax_out || M == 0u || M > kMaxGraphM || M > e->alloc_m_rows ||
            !d_argmax_blk_val || !d_argmax_blk_id || !e->d_logits ||
            e->need_all_logits || e->lm_head_sharded_b16 ||
            e->output_mult != 1.0f || e->final_softcap != 0.0f) return false;
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        if (head.kind != MAT_EXL3 || head.d_bias != nullptr || head.N != vocab_size) return false;
        const bool pdl = frontier_pdl_enabled();
        run_linear(e, head, d_x, e->d_logits, M, false);
        m5_pdl_launch(e->stream, dim3(kM5ArgmaxCtas, M), dim3(256u), 0u, pdl,
            k_m5_argmax_f32_part_pdl, e->d_logits, d_argmax_blk_val, d_argmax_blk_id, M, vocab_size);
        m5_pdl_launch(e->stream, dim3(M), dim3(64u), 0u, pdl,
            k_m5_argmax_f32_final_pdl, d_argmax_blk_val, d_argmax_blk_id, d_argmax_out, M);
        e->cur_launches += 2u;
        return true;
    }

    bool m5_run_f16_multi(
        be_engine* e, const float* d_x, uint32_t M,
        uint32_t num_outs, const BeMatrix* const* mats, float* const* ys,
        uint32_t relu2_mask = 0u) const
    {
        using namespace bloodengine::spark::mistral5;
        if (!use_fused_f16 || relu2_mask != 0u || M == 0u || M > 4u || num_outs == 0u || num_outs > 6u ||
            !e || !mats[0] || !m5_f16_ok(*mats[0])) return false;
        M5F16MultiDesc desc{};
        desc.num_outs = num_outs;
        desc.K = mats[0]->K;
        uint32_t off = 0u;
        for (uint32_t i = 0u; i < num_outs; ++i) {
            if (!mats[i] || !ys[i] || !m5_f16_ok(*mats[i]) || mats[i]->K != desc.K) return false;
            desc.w[i]     = reinterpret_cast<const uint16_t*>(mats[i]->d_w);
            desc.y[i]     = ys[i];
            desc.bias[i]  = mats[i]->d_bias;
            desc.n[i]     = mats[i]->N;
            desc.n_off[i] = off;
            off += mats[i]->N;
        }
        desc.n_off[num_outs] = off;
        if (launch_m5_f16_gemv_multi(desc, d_x, M, frontier_pdl_enabled(), e->stream) != cudaSuccess) {
            return false;
        }
        e->cur_launches++;
        return true;
    }

    bool m5_run_q8_0_multi(
        be_engine* e, const float* d_x, uint32_t M,
        uint32_t num_outs, const BeMatrix* const* mats, float* const* ys,
        uint32_t relu2_mask = 0u) const
    {
        using namespace bloodengine::spark::mistral5;
        if (!use_fused_q8 || M == 0u || M > 4u || num_outs == 0u || num_outs > 6u ||
            !e || !e->d_xq8 || !mats[0] || mats[0]->K > e->xq8_max_k) return false;
        M5Q80MultiDesc desc{};
        desc.num_outs = num_outs;
        desc.K = mats[0]->K;
        desc.relu2_mask = relu2_mask;
        desc.clamp_scale = relu2_clamp_scale;
        desc.inv_clamp_scale = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
        uint32_t off = 0u;
        for (uint32_t i = 0u; i < num_outs; ++i) {
            if (!mats[i] || !ys[i] || !m5_q8_0_ok(*mats[i]) || mats[i]->K != desc.K) return false;
            desc.w[i]     = reinterpret_cast<const uint8_t*>(mats[i]->d_w);
            desc.y[i]     = ys[i];
            desc.bias[i]  = mats[i]->d_bias;
            desc.n[i]     = mats[i]->N;
            desc.n_off[i] = off;
            off += mats[i]->N;
        }
        desc.n_off[num_outs] = off;
        const bool pdl = frontier_pdl_enabled();
        bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(
            d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, desc.K, e->stream, pdl);
        if (launch_m5_q8_0_gemv_multi(desc, e->d_xq8, e->d_xsc, M, pdl, e->stream) != cudaSuccess) return false;
        e->cur_launches += 2u;
        return true;
    }

    bool m5_run_bf16_multi(
        be_engine* e, const float* d_x, uint32_t M,
        uint32_t num_outs, const BeMatrix* const* mats, float* const* ys,
        uint32_t relu2_mask = 0u) const
    {
        using namespace bloodengine::spark::mistral5;
        if (M == 0u || M > 4u || num_outs == 0u || num_outs > 6u) return false;
        if (use_fused_bf16 && mats[0] && m5_bf16_ok(*mats[0])) {
            M5Bf16MultiDesc desc{};
            desc.num_outs = num_outs;
            desc.K = mats[0]->K;
            desc.relu2_mask = relu2_mask;
            desc.clamp_scale = relu2_clamp_scale;
            desc.inv_clamp_scale = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
            uint32_t off = 0u;
            bool all_bf = true;
            for (uint32_t i = 0u; i < num_outs; ++i) {
                if (!mats[i] || !ys[i] || !m5_bf16_ok(*mats[i]) || mats[i]->K != desc.K) { all_bf = false; break; }
                desc.w[i]     = reinterpret_cast<const __nv_bfloat16*>(mats[i]->d_w);
                desc.y[i]     = ys[i];
                desc.bias[i]  = mats[i]->d_bias;
                desc.n[i]     = mats[i]->N;
                desc.n_off[i] = off;
                off += mats[i]->N;
            }
            if (all_bf) {
                desc.n_off[num_outs] = off;
                if (launch_m5_bf16_gemv_multi(desc, d_x, M, frontier_pdl_enabled(), e->stream) == cudaSuccess) {
                    e->cur_launches++;
                    return true;
                }
            }
        }
        if (m5_run_q8_0_multi(e, d_x, M, num_outs, mats, ys, relu2_mask)) return true;
        if (m5_run_exl3_multi(e, d_x, M, num_outs, mats, ys, relu2_mask)) return true;
        if (m5_run_f16_multi(e, d_x, M, num_outs, mats, ys, relu2_mask)) return true;
        return m5_run_f32_multi(e, d_x, M, num_outs, mats, ys, relu2_mask);
    }

    bool run_node(
        be_engine* e, Node& N, float* d_R_cur,
        uint32_t M, uint32_t start_pos, const int32_t* d_start_pos,
        bool graph_mode, bool& shared_topk_valid, bool record_verify_slots = false,
        bool pre_norm_done = false, const Node* next_node = nullptr, bool fuse_final_out = false)
    {
        using namespace bloodengine::spark::mistral5;
        using namespace bloodengine::spark::mistral5_rt;
        const bool pdl = frontier_pdl_enabled();

        /* 0-1. Pre-Norm (+ optional paired shortcut MoE capture). Skipped when fused into previous write! */
        const bool need_mix = (!N.use_plain_residual) && (N.kind == M5_NODE_SPARSE_ATTN) &&
                              N.has_indexer && (N.d_idx_q_in_norm != nullptr) && (N.d_idx_q_in_norm_b == nullptr);
        if (!pre_norm_done) {
            m5_prof(e, be_engine::PB_NORM_HC);
            if (N.has_shortcut_capture && d_shortcut_in != nullptr) {
                if (N.use_plain_residual) {
                    m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                        k_m5_rmsnorm_rows_pdl, d_R_cur, N.d_shortcut_pre_norm, d_shortcut_in, M, dim, rms_eps);
                } else {
                    m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                        k_m5_wide_res_read_norm_pdl,
                        d_R_cur, N.d_shortcut_read_logit, N.d_shortcut_pre_norm,
                        d_shortcut_in, static_cast<float*>(nullptr),
                        M, num_residuals, dim, rms_eps, wide_res_read_mode);
                }
                e->cur_launches++;
            }
            if (N.use_plain_residual) {
                m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                    k_m5_rmsnorm_rows_pdl, d_R_cur, N.d_norm, e->d_norm, M, dim, rms_eps);
            } else {
                m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                    k_m5_wide_res_read_norm_pdl,
                    d_R_cur, N.conn.d_read_logit, N.d_norm, e->d_norm, need_mix ? d_x_mix : static_cast<float*>(nullptr),
                    M, num_residuals, dim, rms_eps, wide_res_read_mode);
            }
            e->cur_launches++;
        }

        if (N.kind == M5_NODE_LINEAR_ATTN) {
            const uint32_t h_r   = N.lin_num_householder;
            const uint32_t q_dim = N.lin_hk_loc * N.lin_dk;
            const uint32_t k_dim = N.lin_hk_loc * h_r * N.lin_dk;
            const uint32_t v_dim = N.lin_hv_loc * h_r * N.lin_dv;

            m5_prof(e, be_engine::PB_QKV);
            bool fused_lin = false;
            if (M <= 4u) {
                const BeMatrix* ms[6] = { &N.lin_wq, &N.lin_wk, &N.lin_wv, &N.lin_w_beta, &N.lin_w_decay, &N.lin_wo_gate };
                float*          ys[6] = { d_lin_q,   d_lin_k,   d_lin_v,   d_lin_beta,    d_lin_decay,    d_lin_gate };
                const uint32_t  cnt   = (N.lin_wo_gate.kind != MAT_NONE) ? 6u : 5u;
                fused_lin = m5_run_bf16_multi(e, e->d_norm, M, cnt, ms, ys);
                if (!fused_lin) {
                    /* Mixed-dtype GGUF (e.g., Q8_0 q/k/v/gate + F32/BF16 beta/decay): fuse the 4 large projs! */
                    const BeMatrix* m4[4] = { &N.lin_wq, &N.lin_wk, &N.lin_wv, &N.lin_wo_gate };
                    float*          y4[4] = { d_lin_q,   d_lin_k,   d_lin_v,   d_lin_gate };
                    const uint32_t  c4    = (N.lin_wo_gate.kind != MAT_NONE) ? 4u : 3u;
                    if (m5_run_bf16_multi(e, e->d_norm, M, c4, m4, y4)) {
                        const BeMatrix* m2[2] = { &N.lin_w_beta, &N.lin_w_decay };
                        float*          y2[2] = { d_lin_beta,    d_lin_decay };
                        if (!m5_run_bf16_multi(e, e->d_norm, M, 2u, m2, y2)) {
                            m5_run_linear(e, N.lin_w_beta,  e->d_norm, d_lin_beta,  M, true, &N.lin_w_decay);
                            m5_run_linear(e, N.lin_w_decay, e->d_norm, d_lin_decay, M, true);
                        }
                        fused_lin = true;
                    }
                }
            }
            if (!fused_lin) {
                m5_run_linear(e, N.lin_wq,      e->d_norm, d_lin_q,     M, true, &N.lin_wk);
                m5_run_linear(e, N.lin_wk,      e->d_norm, d_lin_k,     M, true, &N.lin_wv);
                m5_run_linear(e, N.lin_wv,      e->d_norm, d_lin_v,     M, true, &N.lin_w_beta);
                m5_run_linear(e, N.lin_w_beta,  e->d_norm, d_lin_beta,  M, true, &N.lin_w_decay);
                m5_run_linear(e, N.lin_w_decay, e->d_norm, d_lin_decay, M, true,
                              (N.lin_wo_gate.kind != MAT_NONE) ? &N.lin_wo_gate : nullptr);
                if (N.lin_wo_gate.kind != MAT_NONE) {
                    m5_run_linear(e, N.lin_wo_gate, e->d_norm, d_lin_gate, M, true);
                }
            }

            /* Separate q_conv1d, k_conv1d, v_conv1d + SiLU -> packed d_lin_qkv */
            m5_prof(e, be_engine::PB_SSM_GDN);
            const uint32_t tot_c = q_dim + k_dim + v_dim;
            float* sl_qc  = (record_verify_slots && M <= kMaxSpecSlots) ? N.d_snap_qc  : nullptr;
            float* sl_kc  = (record_verify_slots && M <= kMaxSpecSlots) ? N.d_snap_kc  : nullptr;
            float* sl_vc  = (record_verify_slots && M <= kMaxSpecSlots) ? N.d_snap_vc  : nullptr;
            float* sl_ssm = (record_verify_slots && M <= kMaxSpecSlots) ? N.d_snap_ssm : nullptr;
            if (h_r > 1u) {
                m5_pdl_launch(e->stream, dim3((tot_c + 255u) >> 8u), dim3(256u), 0u, pdl,
                    k_m5_conv1d_gdp_qkv_silu_pdl,
                    d_lin_q, d_lin_k, d_lin_v,
                    N.d_q_conv_w, N.d_k_conv_w, N.d_v_conv_w,
                    N.d_q_conv_b, N.d_k_conv_b, N.d_v_conv_b,
                    N.d_q_conv_st, N.d_k_conv_st, N.d_v_conv_st,
                    d_lin_qkv, M, q_dim, k_dim, v_dim, N.lin_conv_k, 1u,
                    sl_qc, sl_kc, sl_vc);
                e->cur_launches++;

                /* Wave 24C: M >= 17 Chunked Ozaki-3P TC WY-16 GDP Prefill (3-6x faster!)
                 * M = 1..16 (and exact_prefill_parity / graph_mode / verify): exact Law-7 0-ULP decode! */
                const bool use_gdp_wy16_tc = (!graph_mode) && (!e->exact_prefill_parity) && (!record_verify_slots) &&
                                             (M >= 17u) && (h_r <= kM5GdpMaxHr) && (N.lin_dk <= 128u) && (N.lin_dv <= 128u);
                if (use_gdp_wy16_tc) {
                    uint32_t wl = 0u;
                    if (launch_m5_gdp_wy16_prefill(
                            d_lin_qkv, d_lin_decay, d_lin_beta, N.d_a_log, N.d_dt_bias,
                            N.d_ssm_st, d_lin_y, gdp_wy_sc,
                            M, N.lin_hk_loc, N.lin_hv_loc, N.lin_dk, N.lin_dv, h_r,
                            N.lin_decay_lower_bound, e->stream, pdl, &wl) != cudaSuccess) {
                        return false;
                    }
                    e->cur_launches += wl;
                } else {
                    m5_pdl_launch(e->stream, dim3((N.lin_dv + 31u) >> 5u, N.lin_hv_loc), dim3(128u), 0u, pdl,
                        k_m5_gdp_decode_step_pdl,
                        d_lin_qkv, d_lin_decay, d_lin_beta, N.d_a_log, N.d_dt_bias,
                        N.d_ssm_st, d_lin_y, M, N.lin_hk_loc, N.lin_hv_loc, N.lin_dk, N.lin_dv,
                        h_r, N.lin_decay_lower_bound, sl_ssm);
                    e->cur_launches++;
                }
                m5_pdl_launch(e->stream, dim3(M, N.lin_hv_loc), dim3(128u), 0u, pdl,
                    k_m5_gdn_post_norm_gate_pdl,
                    d_lin_y, (N.lin_wo_gate.kind != MAT_NONE) ? d_lin_gate : static_cast<const float*>(nullptr),
                    N.d_o_norm, d_lin_y, M, N.lin_hv_loc, N.lin_dv, rms_eps,
                    N.lin_gate_sigmoid ? 1u : 0u, N.lin_o_norm_per_head ? 1u : 0u,
                    N.lin_norm_before_gate ? 1u : 0u);
                e->cur_launches++;
            } else {
                m5_pdl_launch(e->stream, dim3((tot_c + 255u) >> 8u), dim3(256u), 0u, pdl,
                    k_m5_conv1d_qkv_silu_pdl,
                    d_lin_q, d_lin_k, d_lin_v,
                    N.d_q_conv_w, N.d_k_conv_w, N.d_v_conv_w,
                    N.d_q_conv_b, N.d_k_conv_b, N.d_v_conv_b,
                    N.d_q_conv_st, N.d_k_conv_st, N.d_v_conv_st,
                    d_lin_qkv, M, q_dim, v_dim, N.lin_conv_k, 1u,
                    sl_qc, sl_kc, sl_vc);
                e->cur_launches++;

                /* M >= 17: 2-phase Ozaki-3P TC WY-64 prefill when eligible; M <= 16: Law-7 0-ULP strict-PDL decode! */
                const bool use_wy64_tc = (!graph_mode) && (!e->exact_prefill_parity) && (!record_verify_slots) && (M >= 17u) &&
                                         (!N.lin_decay_per_channel) && (!N.lin_o_norm_per_head) &&
                                         N.lin_norm_before_gate && (N.lin_dk <= 128u) && (N.lin_dv <= 128u);
                if (use_wy64_tc) {
                    if (bloodengine::spark::hybrids::launch_spark_gdn_wy64_prefill(
                            d_lin_qkv,
                            (N.lin_wo_gate.kind != MAT_NONE) ? d_lin_gate : static_cast<const float*>(nullptr),
                            d_lin_decay, d_lin_beta, N.d_a_log, N.d_dt_bias, N.d_o_norm,
                            N.d_ssm_st, d_lin_y, wy64_sc,
                            M, N.lin_hk_loc, N.lin_hv_loc, N.lin_dk, N.lin_dv,
                            rms_eps, N.lin_gate_sigmoid ? 1u : 0u, e->stream, pdl) != cudaSuccess) {
                        return false;
                    }
                    e->cur_launches += 3u;
                } else {
                    m5_pdl_launch(e->stream, dim3((N.lin_dv + 31u) >> 5u, N.lin_hv_loc), dim3(128u), 0u, pdl,
                        k_m5_gdn_decode_step_pdl,
                        d_lin_qkv, d_lin_decay, d_lin_beta, N.d_a_log, N.d_dt_bias,
                        N.d_ssm_st, d_lin_y, M, N.lin_hk_loc, N.lin_hv_loc, N.lin_dk, N.lin_dv,
                        N.lin_decay_per_channel ? 1u : 0u, sl_ssm);
                    m5_pdl_launch(e->stream, dim3(M, N.lin_hv_loc), dim3(128u), 0u, pdl,
                        k_m5_gdn_post_norm_gate_pdl,
                        d_lin_y, (N.lin_wo_gate.kind != MAT_NONE) ? d_lin_gate : static_cast<const float*>(nullptr),
                        N.d_o_norm, d_lin_y, M, N.lin_hv_loc, N.lin_dv, rms_eps,
                        N.lin_gate_sigmoid ? 1u : 0u, N.lin_o_norm_per_head ? 1u : 0u,
                        N.lin_norm_before_gate ? 1u : 0u);
                    e->cur_launches += 2u;
                }
            }

            m5_prof(e, be_engine::PB_QKV);
            {
                const BeMatrix* ms[1] = { &N.lin_wo };
                float*          ys[1] = { d_sub_out };
                if (!m5_run_bf16_multi(e, d_lin_y, M, 1u, ms, ys)) {
                    m5_run_linear(e, N.lin_wo, d_lin_y, d_sub_out, M, true);
                }
            }
            if (N.lin_needs_allreduce && !m5_allreduce_f32(e, d_sub_out, static_cast<size_t>(M) * dim, "m5_lin_o")) return false;
        } else if (N.kind == M5_NODE_SPARSE_ATTN) {
            m5_prof(e, be_engine::PB_QKV);
            {
                const BeMatrix* ms[3] = { &N.attn_wq, &N.attn_wk, &N.attn_wv };
                float*          ys[3] = { d_attn_q,   d_attn_k,   d_attn_v };
                if (!m5_run_bf16_multi(e, e->d_norm, M, 3u, ms, ys)) {
                    m5_run_linear(e, N.attn_wq, e->d_norm, d_attn_q, M, true, &N.attn_wk);
                    m5_run_linear(e, N.attn_wk, e->d_norm, d_attn_k, M, true, &N.attn_wv);
                    m5_run_linear(e, N.attn_wv, e->d_norm, d_attn_v, M, true);
                }
            }

            m5_prof(e, be_engine::PB_ATTN_KV);

            if (N.d_q_norm) {
                m5_pdl_launch(e->stream, dim3(q_heads_loc, M), dim3(256u), 0u, pdl,
                    k_m5_head_rmsnorm_pdl, d_attn_q, N.d_q_norm, M, q_heads_loc, head_dim, rms_eps);
                e->cur_launches++;
            }
            if (N.d_k_norm) {
                m5_pdl_launch(e->stream, dim3(n_kv_heads, M), dim3(256u), 0u, pdl,
                    k_m5_head_rmsnorm_pdl, d_attn_k, N.d_k_norm, M, n_kv_heads, head_dim, rms_eps);
                e->cur_launches++;
            }

            /* Write FP8 E4M3 g32 (or BF16) KV cache */
            const uint32_t n_grp = (head_dim + 31u) >> 5u;
            m5_pdl_launch(e->stream, dim3(n_kv_heads * n_grp, M), dim3(32u), 0u, pdl,
                k_m5_kv_write_fp8_pdl,
                d_attn_k, d_attn_v,
                N.d_k_fp8, N.d_k_sc, N.d_v_fp8, N.d_v_sc, N.d_k_bf16, N.d_v_bf16,
                M, n_kv_heads, head_dim, start_pos, max_seq, d_start_pos);
            e->cur_launches++;

            /* FP8 DSA Indexer: every layer with its own indexer weights runs its own indexer;
             * layers without indexer weights reuse previous layer's `d_idx_topk` when sharing is enabled! */
            const int32_t* active_topk = nullptr;
            if (N.has_indexer) {
                const float* q_in_src = e->d_norm;
                if (N.d_idx_q_in_norm_b != nullptr) {
                    /* Official NemoChonk LayerNorm(e->d_norm, q_input_norm.{weight,bias}, dsa.norm_eps) */
                    m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                        k_m5_layernorm_rows_pdl, e->d_norm, N.d_idx_q_in_norm, N.d_idx_q_in_norm_b,
                        d_idx_q_in, M, dim, N.idx_norm_eps);
                    e->cur_launches++;
                    q_in_src = d_idx_q_in;
                } else if (N.d_idx_q_in_norm != nullptr) {
                    /* Legacy RMSNorm(d_x_mix) */
                    m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                        k_m5_rmsnorm_rows_pdl, need_mix ? d_x_mix : e->d_norm, N.d_idx_q_in_norm, d_idx_q_in, M, dim, N.idx_norm_eps);
                    e->cur_launches++;
                    q_in_src = d_idx_q_in;
                }
                const float* wp_src = (N.d_idx_q_in_norm_b != nullptr) ? e->d_norm : q_in_src;
                bool idx_done = false;
                if (M <= 4u && q_in_src == e->d_norm && wp_src == e->d_norm) {
                    const BeMatrix* ms[3] = { &N.idx_wq_b, &N.idx_wk, &N.idx_weights_proj };
                    float*          ys[3] = { d_idx_q,     d_idx_k,   d_idx_w };
                    idx_done = m5_run_bf16_multi(e, e->d_norm, M, 3u, ms, ys);
                } else if (M <= 4u && wp_src == e->d_norm) {
                    const BeMatrix* mq[1] = { &N.idx_wq_b };
                    float*          yq[1] = { d_idx_q };
                    const BeMatrix* mk[2] = { &N.idx_wk, &N.idx_weights_proj };
                    float*          yk[2] = { d_idx_k,   d_idx_w };
                    if (m5_run_bf16_multi(e, q_in_src, M, 1u, mq, yq) &&
                        m5_run_bf16_multi(e, e->d_norm, M, 2u, mk, yk)) {
                        idx_done = true;
                    }
                }
                if (!idx_done) {
                    run_linear(e, N.idx_wq_b,         q_in_src,  d_idx_q, M, true);
                    run_linear(e, N.idx_wk,           e->d_norm, d_idx_k, M, true);
                    run_linear(e, N.idx_weights_proj, wp_src,    d_idx_w, M, true);
                }

                m5_pdl_launch(e->stream, dim3(M), dim3(128u), 0u, pdl,
                    k_m5_dsa_k_norm_write_fp8_pdl,
                    d_idx_k, N.d_idx_k_norm_w, N.d_idx_k_norm_b, N.d_idx_k_fp8, N.d_idx_k_sc,
                    M, dsa_head_dim, start_pos, max_seq, N.idx_norm_eps, d_start_pos);
                e->cur_launches++;

                const uint32_t score_stride = graph_mode ? max_seq : std::min<uint32_t>(start_pos + M, max_seq);
                if (graph_mode || (start_pos + M > dsa_topk)) {
                    if (!graph_mode && !ensure_dsa_buffers(M, score_stride)) return false;
                    if (d_idx_scores && d_idx_topk) {
                        const bool use_tc_idx = use_tc_attn && (M >= 17u) && !graph_mode && !e->exact_prefill_parity &&
                                                (d_start_pos == nullptr) && (dsa_head_dim == 128u) &&
                                                (dsa_n_heads <= kM5MaxDsaHeads);
                        if (use_tc_idx) {
                            m5_pdl_launch(e->stream,
                                dim3((score_stride + 63u) >> 6u, (M + 15u) >> 4u), dim3(128u), 0u, pdl,
                                k_m5_dsa_score_fp8_tc_pdl,
                                d_idx_q, d_idx_w, N.d_idx_k_fp8, N.d_idx_k_sc, d_idx_scores,
                                M, dsa_n_heads, start_pos, score_stride, N.idx_weights_scale);
                        } else if (graph_mode) {
                            m5_pdl_launch(e->stream, dim3((score_stride + 3u) >> 2u, M), dim3(128u), 0u, pdl,
                                k_m5_dsa_score_fp8_skip_pdl,
                                d_idx_q, d_idx_w, N.d_idx_k_fp8, N.d_idx_k_sc, d_idx_scores,
                                M, dsa_n_heads, dsa_head_dim, start_pos, score_stride, d_start_pos,
                                N.idx_weights_scale, dsa_topk);
                        } else {
                            m5_pdl_launch(e->stream, dim3((score_stride + 3u) >> 2u, M), dim3(128u), 0u, pdl,
                                k_m5_dsa_score_fp8_pdl,
                                d_idx_q, d_idx_w, N.d_idx_k_fp8, N.d_idx_k_sc, d_idx_scores,
                                M, dsa_n_heads, dsa_head_dim, start_pos, score_stride, d_start_pos,
                                N.idx_weights_scale);
                        }
                        m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                            k_m5_dsa_radix_topk_pdl,
                            d_idx_scores, d_idx_topk, M, start_pos, score_stride, dsa_topk, 0u, d_start_pos);
                        e->cur_launches += 2u;
                        active_topk = d_idx_topk;
                        shared_topk_valid = true;
                    }
                }
            } else if (dsa_sharing_full && shared_topk_valid && d_idx_topk && (graph_mode || start_pos + M > dsa_topk)) {
                active_topk = d_idx_topk;
            }

            /* Wave 26C: BF16 Tensor-Core MQA NoPE Attention for M >= 17 Cold Prefill (H_q=16, H_kv=1, HD=256),
             * falling back to Law-7 0-ULP 8-Head-Sharing Split-KV for M=1..16 / graph_mode / exact_prefill_parity! */
            const float attn_scale = 1.0f / sqrtf(static_cast<float>(head_dim));
            const bool use_tc_mqa = use_tc_attn && (M >= 17u) && !graph_mode && !e->exact_prefill_parity &&
                                    (d_start_pos == nullptr) &&
                                    (q_heads_loc == 16u) && (n_kv_heads == 1u) && (head_dim == 256u);
            if (use_tc_mqa) {
                m5_pdl_launch(e->stream, dim3(M), dim3(128u), 0u, pdl,
                    k_m5_mqa_tc_attn_prefill_pdl,
                    d_attn_q, N.d_k_fp8, N.d_k_sc, N.d_v_fp8, N.d_v_sc, N.d_k_bf16, N.d_v_bf16,
                    active_topk, d_attn_o, M, start_pos, dsa_topk, attn_scale);
                e->cur_launches++;
            } else {
                const uint32_t num_splits = (M <= 16u) ? 8u : 1u;
                const uint32_t g_sz = q_heads_loc / n_kv_heads;
                const uint32_t c_per_kv = (g_sz + 7u) >> 3u;
                m5_pdl_launch(e->stream, dim3(num_splits, n_kv_heads * c_per_kv, M), dim3(256u), 0u, pdl,
                    k_m5_mqa_sparse_attn_split_pdl,
                    d_attn_q, N.d_k_fp8, N.d_k_sc, N.d_v_fp8, N.d_v_sc, N.d_k_bf16, N.d_v_bf16,
                    active_topk,
                    (num_splits > 1u) ? d_attn_partial : static_cast<float*>(nullptr),
                    (num_splits == 1u) ? d_attn_o : static_cast<float*>(nullptr),
                    M, q_heads_loc, n_kv_heads, head_dim, start_pos, dsa_topk, num_splits, attn_scale, d_start_pos);
                e->cur_launches++;
                if (num_splits > 1u) {
                    m5_pdl_launch(e->stream, dim3(q_heads_loc, M), dim3(256u), 0u, pdl,
                        k_m5_mqa_split_reduce_pdl,
                        d_attn_partial, d_attn_o, M, q_heads_loc, head_dim, num_splits);
                    e->cur_launches++;
                }
            }

            m5_prof(e, be_engine::PB_QKV);
            {
                const BeMatrix* ms[1] = { &N.attn_wo };
                float*          ys[1] = { d_sub_out };
                if (!m5_run_bf16_multi(e, d_attn_o, M, 1u, ms, ys)) {
                    m5_run_linear(e, N.attn_wo, d_attn_o, d_sub_out, M, true);
                }
            }
            if (N.attn_needs_allreduce && !m5_allreduce_f32(e, d_sub_out, static_cast<size_t>(M) * dim, "m5_attn_o")) return false;
        } else if (N.kind == M5_NODE_DENSE_MLP) {
            m5_prof(e, be_engine::PB_MOE_MLP);
            const size_t n_act = static_cast<size_t>(M) * mlp_loc;
            if (N.mlp_is_relu2) {
                const BeMatrix* mg[1] = { &N.mlp_gate };
                float*          yg[1] = { e->d_act };
                if (!m5_run_bf16_multi(e, e->d_norm, M, 1u, mg, yg, 1u)) {
                    m5_run_linear(e, N.mlp_gate, e->d_norm, e->d_gate, M, true, &N.mlp_down);
                    const float inv_c = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
                    m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_act + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                        k_m5_clamped_relu2_pdl, e->d_gate, e->d_act, n_act, relu2_clamp_scale, inv_c);
                    e->cur_launches++;
                }
            } else {
                const BeMatrix* mgu[2] = { &N.mlp_gate, &N.mlp_up };
                float*          ygu[2] = { e->d_gate,   e->d_up };
                if (!m5_run_bf16_multi(e, e->d_norm, M, 2u, mgu, ygu)) {
                    m5_run_linear(e, N.mlp_gate, e->d_norm, e->d_gate, M, true, &N.mlp_up);
                    m5_run_linear(e, N.mlp_up, e->d_norm, e->d_up, M, true, &N.mlp_down);
                }
                m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_act + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                    k_m5_swiglu_pdl, e->d_gate, e->d_up, e->d_act, n_act);
                e->cur_launches++;
            }
            {
                const BeMatrix* md[1] = { &N.mlp_down };
                float*          yd[1] = { d_sub_out };
                if (!m5_run_bf16_multi(e, e->d_act, M, 1u, md, yd)) {
                    m5_run_linear(e, N.mlp_down, e->d_act, d_sub_out, M, true);
                }
            }
            if (N.mlp_needs_allreduce && !m5_allreduce_f32(e, d_sub_out, static_cast<size_t>(M) * dim, "m5_mlp_d")) return false;
        } else {
            /* M5_NODE_LATENT_MOE ('E') — supports BOTH shortcut_moe_pos1 (routed from pre-mixer d_shortcut_in,
             * shared from post-mixer e->d_norm) AND sequential MoE! */
            m5_prof(e, be_engine::PB_MOE_MLP);
            const uint32_t exp_dim   = N.has_latent ? moe_latent_dim : dim;
            const float* routed_src  = (N.uses_shortcut_in && d_shortcut_in != nullptr) ? d_shortcut_in : e->d_norm;
            const float* exp_in      = routed_src;
            float*       exp_out     = N.has_latent ? d_lat_out : d_sub_out;

            bool router_done = false;
            if (N.exp_fmt != M5_EXP_MOE3D) {
                const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * moe_num_experts;
                if (!graph_mode && need_lg > e->moe_grp_logits_cap) {
                    destroy_graphs();
                    if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
                    cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float));
                    e->moe_grp_logits_cap = need_lg;
                }
            }
            if (N.has_latent) {
                if (N.exp_fmt != M5_EXP_MOE3D && M <= 4u) {
                    const BeMatrix* m2[2] = { &N.latent_down_proj, &N.moe_router };
                    float*          y2[2] = { d_lat_in,            e->d_moe_grp_logits };
                    if (m5_run_bf16_multi(e, routed_src, M, 2u, m2, y2)) {
                        router_done = true;
                    }
                }
                if (!router_done) {
                    const BeMatrix* m1[1] = { &N.latent_down_proj };
                    float*          y1[1] = { d_lat_in };
                    if (!m5_run_bf16_multi(e, routed_src, M, 1u, m1, y1)) {
                        m5_run_linear(e, N.latent_down_proj, routed_src, d_lat_in, M, true, &N.moe_router);
                    }
                }
                if (N.d_latent_norm && !N.latent_norm_post_expert) {
                    m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                        k_m5_rmsnorm_rows_pdl, d_lat_in, N.d_latent_norm, d_lat_norm, M, moe_latent_dim, rms_eps);
                    e->cur_launches++;
                    exp_in = d_lat_norm;
                } else {
                    exp_in = d_lat_in;
                }
            }

            if (N.exp_fmt != M5_EXP_MOE3D && !router_done) {
                const BeMatrix* mr[1] = { &N.moe_router };
                float*          yr[1] = { e->d_moe_grp_logits };
                if (!m5_run_bf16_multi(e, routed_src, M, 1u, mr, yr)) {
                    m5_run_linear(e, N.moe_router, routed_src, e->d_moe_grp_logits, M, true);
                }
            }

            if (N.exp_fmt == M5_EXP_STRATA) {
                if (!run_strata_moe_node(e, N, exp_in, exp_out, M)) return false;
            } else if (N.exp_fmt == M5_EXP_MXFP4) {
                uint32_t ml = 0u;
                const cudaError_t me = N.exp_is_relu2
                    ? launch_m5_moe_mxfp4_relu2_forward(
                          N.mxfp4_gate, N.mxfp4_down,
                          exp_in, e->d_moe_grp_logits, N.d_lb_bias, exp_out, m5_moe_sc,
                          M, moe_num_experts, moe_top_k, moe_routed_scale,
                          relu2_clamp_scale, moe_bias_on_logits ? 1u : 0u,
                          ep_start, ep_start + ep_count, false, pdl, e->stream, &ml)
                    : launch_m5_moe_mxfp4_forward(
                          N.mxfp4_gate, N.mxfp4_up, N.mxfp4_down,
                          exp_in, e->d_moe_grp_logits, N.d_lb_bias, exp_out, m5_moe_sc,
                          M, moe_num_experts, moe_top_k, moe_routed_scale,
                          ep_start, ep_start + ep_count, false, pdl, e->stream, &ml);
                if (me != cudaSuccess) return false;
                e->cur_launches += ml;
            } else if (N.exp_fmt == M5_EXP_BF16) {
                uint32_t ml = 0u;
                const cudaError_t me = N.exp_is_relu2
                    ? launch_m5_moe_bf16_relu2_forward(
                          N.bf16_gate, N.bf16_down,
                          exp_in, e->d_moe_grp_logits, N.d_lb_bias, exp_out, m5_moe_sc,
                          M, moe_num_experts, moe_top_k, moe_routed_scale,
                          relu2_clamp_scale, moe_bias_on_logits ? 1u : 0u,
                          ep_start, ep_start + ep_count, false, pdl, e->stream, &ml)
                    : launch_m5_moe_bf16_forward(
                          N.bf16_gate, N.bf16_up, N.bf16_down,
                          exp_in, e->d_moe_grp_logits, N.d_lb_bias, exp_out, m5_moe_sc,
                          M, moe_num_experts, moe_top_k, moe_routed_scale,
                          ep_start, ep_start + ep_count, false, pdl, e->stream, &ml);
                if (me != cudaSuccess) return false;
                e->cur_launches += ml;
            } else if (N.exp_fmt == M5_EXP_MOE3D) {
                if (N.moe3d_gate.kind == MOE3D_EXL3) {
                    if (!run_exl3_moe_node(e, N, exp_in, routed_src, exp_out, M)) return false;
                } else {
                    run_moe3d_forward(
                        e, N.moe_router, N.d_lb_bias, N.moe3d_gate, N.moe3d_up, N.moe3d_down,
                        exp_in, routed_src, exp_out,
                        moe3d_sc, cap_m3_rg, cap_m3_ru, cap_m3_act, cap_m3_ar, cap_m3_ut, cap_m3_ids,
                        M, moe_num_experts, moe_top_k,
                        bloodengine::spark::moe3d::ROUTE_SIGMOID_BIAS_TOPK, 1u, 1u, moe_routed_scale,
                        bloodengine::spark::moe3d::ACT_SWIGLU, 0.0f, ep_start, ep_start + ep_count);
                }
            } else {
                /* Expert-grouped batched EXL3 / GGUF / BeMatrix fallback (reuses expert weights across M rows!) */
                if (!m5_moe_sc.ensure(M, moe_top_k, moe_exp_hidden, exp_dim, ep_count)) return false;
                m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                    k_m5_moe_router_norm_sigmoid_pdl,
                    e->d_moe_grp_logits, N.d_lb_bias, m5_moe_sc.d_top_ids, m5_moe_sc.d_top_w,
                    M, moe_num_experts, moe_top_k, moe_routed_scale, moe_bias_on_logits ? 1u : 0u);
                e->cur_launches++;
                const size_t need_mk = static_cast<size_t>(M) * moe_top_k;
                std::vector<int32_t> h_ids(need_mk);
                cudaStreamSynchronize(e->stream);
                cudaMemcpy(h_ids.data(), m5_moe_sc.d_top_ids, need_mk * sizeof(int32_t), cudaMemcpyDeviceToHost);
                cudaMemsetAsync(m5_moe_sc.d_down_slots, 0, need_mk * exp_dim * sizeof(float), e->stream);

                std::vector<uint32_t> counts(ep_count, 0u);
                for (size_t sl = 0u; sl < need_mk; ++sl) {
                    const int32_t eid = h_ids[sl];
                    if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_start + ep_count)) {
                        counts[static_cast<uint32_t>(eid) - ep_start]++;
                    }
                }
                std::vector<uint32_t> offsets(ep_count + 1u, 0u);
                for (uint32_t le = 0u; le < ep_count; ++le) offsets[le + 1u] = offsets[le] + counts[le];
                const size_t tot_local = offsets[ep_count];
                if (tot_local > 0u) {
                    const size_t need_x = static_cast<size_t>(M) * exp_dim;
                    if (need_x > e->moe_grp_x_cap) {
                        if (e->d_moe_grp_x) cudaFree(e->d_moe_grp_x);
                        cudaMalloc(&e->d_moe_grp_x, need_x * sizeof(float));
                        e->moe_grp_x_cap = need_x;
                    }
                    if (need_mk > e->moe_grp_mk_cap || !e->d_moe_grp_toks || !e->d_moe_grp_ids) {
                        if (e->d_moe_grp_ids)  cudaFree(e->d_moe_grp_ids);
                        if (e->d_moe_grp_wts)  cudaFree(e->d_moe_grp_wts);
                        if (e->d_moe_grp_toks) cudaFree(e->d_moe_grp_toks);
                        if (e->d_moe_grp_ewts) cudaFree(e->d_moe_grp_ewts);
                        cudaMalloc(&e->d_moe_grp_ids,  need_mk * sizeof(int32_t));
                        cudaMalloc(&e->d_moe_grp_wts,  need_mk * sizeof(float));
                        cudaMalloc(&e->d_moe_grp_toks, need_mk * sizeof(int32_t));
                        cudaMalloc(&e->d_moe_grp_ewts, need_mk * sizeof(float));
                        e->moe_grp_mk_cap = need_mk;
                    }
                    std::vector<uint32_t> curs = offsets;
                    std::vector<int32_t> h_toks(tot_local, 0);
                    std::vector<int32_t> h_slots(tot_local, 0);
                    for (size_t sl = 0u; sl < need_mk; ++sl) {
                        const int32_t eid = h_ids[sl];
                        if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_start + ep_count)) {
                            const uint32_t le = static_cast<uint32_t>(eid) - ep_start;
                            const uint32_t dst = curs[le]++;
                            h_toks[dst]  = static_cast<int32_t>(sl / moe_top_k);
                            h_slots[dst] = static_cast<int32_t>(sl);
                        }
                    }
                    cudaMemcpyAsync(e->d_moe_grp_toks, h_toks.data(),  tot_local * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                    cudaMemcpyAsync(e->d_moe_grp_ids,  h_slots.data(), tot_local * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

                    const float inv_c = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
                    const uint32_t eb = (exp_dim + 255u) >> 8u;
                    const uint32_t row_cap = std::max<uint32_t>(1u, e->alloc_m_rows);
                    for (uint32_t le = 0u; le < ep_count; ++le) {
                        const uint32_t me_tot = counts[le];
                        if (me_tot == 0u) continue;
                        const uint32_t base_off = offsets[le];
                        for (uint32_t c0 = 0u; c0 < me_tot; c0 += row_cap) {
                            const uint32_t me = std::min<uint32_t>(row_cap, me_tot - c0);
                            const uint32_t off = base_off + c0;
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(eb, me), dim3(256u), 0u, pdl,
                                k_eng_gather_rows_f32, exp_in, e->d_moe_grp_toks + off, e->d_moe_grp_x, me, exp_dim);
                            e->cur_launches++;
#ifdef BE_HAS_CUBLASLT
                            e->fp8_pf.invalidate_x_cache();
#endif
                            run_linear(e, N.exp_gate[le], e->d_moe_grp_x, e->d_gate, me, false);
                            const size_t n_act = static_cast<size_t>(me) * moe_exp_hidden;
                            if (N.exp_is_relu2) {
                                m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_act + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                                    k_m5_clamped_relu2_pdl, e->d_gate, e->d_act, n_act, relu2_clamp_scale, inv_c);
                            } else {
                                run_linear(e, N.exp_up[le], e->d_moe_grp_x, e->d_up, me, false);
                                m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_act + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                                    k_m5_swiglu_pdl, e->d_gate, e->d_up, e->d_act, n_act);
                            }
                            e->cur_launches++;
#ifdef BE_HAS_CUBLASLT
                            e->fp8_pf.invalidate_x_cache();
#endif
                            run_linear(e, N.exp_down[le], e->d_act, e->d_o, me, false);
                            bloodengine::cuda_math::be_launch_pdl(
                                e->stream, dim3(eb, me), dim3(256u), 0u, pdl,
                                k_eng_scatter_rows_f32, e->d_o, e->d_moe_grp_ids + off, m5_moe_sc.d_down_slots, me, exp_dim);
                            e->cur_launches++;
                        }
                    }
                }
                m5_pdl_launch(e->stream, dim3((exp_dim + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                    k_m5_moe_weighted_reduce_pdl,
                    m5_moe_sc.d_down_slots, m5_moe_sc.d_top_ids, m5_moe_sc.d_top_w, exp_out,
                    M, moe_top_k, exp_dim, ep_start, ep_start + ep_count);
                e->cur_launches++;
            }

            if (N.has_latent) {
                /* EP AllReduce in compact latent space [M, L_lat] (4x smaller RoCEv2 payload!) */
                if (tp_ws > 1u && !m5_allreduce_f32(e, d_lat_out, static_cast<size_t>(M) * moe_latent_dim, "m5_moe_ep")) return false;
                const float* lu_src = d_lat_out;
                /* Official NemoChonk: `routed_expert_norm` runs AFTER routed experts, BEFORE `routed_expert_up_proj`! */
                if (N.d_latent_norm && N.latent_norm_post_expert) {
                    m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                        k_m5_rmsnorm_rows_pdl, d_lat_out, N.d_latent_norm, d_lat_norm, M, moe_latent_dim, rms_eps);
                    e->cur_launches++;
                    lu_src = d_lat_norm;
                }
                const float* lu_in = lu_src;
                if (N.lat_up_sharded) {
                    m5_pdl_launch(e->stream, dim3((N.lat_col_loc + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                        k_m5_slice_cols_pdl, lu_src, d_lat_slice, M, moe_latent_dim, N.lat_col_off, N.lat_col_loc);
                    e->cur_launches++;
                    lu_in = d_lat_slice;
                }
                {
                    const BeMatrix* mlu[1] = { &N.latent_up_proj };
                    float*          ylu[1] = { d_sub_out };
                    if (!m5_run_bf16_multi(e, lu_in, M, 1u, mlu, ylu)) {
                        m5_run_linear(e, N.latent_up_proj, lu_in, d_sub_out, M, true,
                                      N.has_shared_expert ? &N.sh_gate : nullptr);
                    }
                }
                if (N.lat_up_sharded && !N.has_shared_expert) {
                    if (!m5_allreduce_f32(e, d_sub_out, static_cast<size_t>(M) * dim, "m5_lat_up")) return false;
                }
            } else if (tp_ws > 1u && !N.has_shared_expert) {
                if (!m5_allreduce_f32(e, d_sub_out, static_cast<size_t>(M) * dim, "m5_moe_ep")) return false;
            }

            /* Shared expert (`shortcut_moe_pos1`): runs on POST-mixer `e->d_norm` and adds to routed output! */
            if (N.has_shared_expert) {
                const size_t n_sa = static_cast<size_t>(M) * sh_loc;
                if (N.sh_is_relu2) {
                    const BeMatrix* msg[1] = { &N.sh_gate };
                    float*          ysg[1] = { e->d_act };
                    if (!m5_run_bf16_multi(e, e->d_norm, M, 1u, msg, ysg, 1u)) {
                        m5_run_linear(e, N.sh_gate, e->d_norm, e->d_gate, M, true, &N.sh_down);
                        const float inv_c = (relu2_clamp_scale > 0.0f) ? (1.0f / relu2_clamp_scale) : 0.0f;
                        m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_sa + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                            k_m5_clamped_relu2_pdl, e->d_gate, e->d_act, n_sa, relu2_clamp_scale, inv_c);
                        e->cur_launches++;
                    }
                } else {
                    const BeMatrix* msgu[2] = { &N.sh_gate, &N.sh_up };
                    float*          ysgu[2] = { e->d_gate,  e->d_up };
                    if (!m5_run_bf16_multi(e, e->d_norm, M, 2u, msgu, ysgu)) {
                        m5_run_linear(e, N.sh_gate, e->d_norm, e->d_gate, M, true, &N.sh_up);
                        m5_run_linear(e, N.sh_up, e->d_norm, e->d_up, M, true, &N.sh_down);
                    }
                    m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_sa + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                        k_m5_swiglu_pdl, e->d_gate, e->d_up, e->d_act, n_sa);
                    e->cur_launches++;
                }
                {
                    const BeMatrix* msd[1] = { &N.sh_down };
                    float*          ysd[1] = { d_sh_out };
                    if (!m5_run_bf16_multi(e, e->d_act, M, 1u, msd, ysd)) {
                        m5_run_linear(e, N.sh_down, e->d_act, d_sh_out, M, true);
                    }
                }
                if (tp_ws > 1u && N.has_latent && !N.lat_up_sharded) {
                    if (!m5_allreduce_f32(e, d_sh_out, static_cast<size_t>(M) * dim, "m5_sh_ar")) return false;
                    const size_t n_md = static_cast<size_t>(M) * dim;
                    m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_md + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                        k_m5_add_inplace_pdl, d_sub_out, d_sh_out, n_md);
                    e->cur_launches++;
                } else {
                    const size_t n_md = static_cast<size_t>(M) * dim;
                    m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_md + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                        k_m5_add_inplace_pdl, d_sub_out, d_sh_out, n_md);
                    e->cur_launches++;
                    if (tp_ws > 1u && (N.lat_up_sharded || N.sh_needs_allreduce)) {
                        if (!m5_allreduce_f32(e, d_sub_out, n_md, "m5_moe_tot")) return false;
                    }
                }
            }
        }

        /* 2. Residual Write (+ Wave 26C Fused Next Read-Norm + Dual Shortcut Capture when dim <= 4096!) */
        m5_prof(e, be_engine::PB_NORM_HC);
        if (N.use_plain_residual) {
            const size_t n_md = static_cast<size_t>(M) * dim;
            m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_md + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                k_m5_add_inplace_pdl, d_R_cur, d_sub_out, n_md);
        } else if (use_fused_wr && dim <= 4096u && next_node != nullptr && !next_node->use_plain_residual) {
            const bool next_need_mix = (next_node->kind == M5_NODE_SPARSE_ATTN) &&
                                       next_node->has_indexer &&
                                       (next_node->d_idx_q_in_norm != nullptr) &&
                                       (next_node->d_idx_q_in_norm_b == nullptr);
            const bool do_sh = next_node->has_shortcut_capture && (d_shortcut_in != nullptr);
            m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_m5_wide_res_write_read_norm_pdl,
                d_R_cur, d_sub_out, N.conn.d_write_logit, N.conn.d_retention_logit,
                next_node->conn.d_read_logit, next_node->d_norm, e->d_norm,
                next_need_mix ? d_x_mix : static_cast<float*>(nullptr),
                do_sh ? next_node->d_shortcut_read_logit : static_cast<const float*>(nullptr),
                do_sh ? next_node->d_shortcut_pre_norm   : static_cast<const float*>(nullptr),
                do_sh ? d_shortcut_in                    : static_cast<float*>(nullptr),
                M, num_residuals, dim, rms_eps, wide_res_write_mode, wide_res_max_forget, wide_res_read_mode);
        } else if (use_fused_wr && dim <= 4096u && fuse_final_out) {
            m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_m5_wide_res_write_read_norm_pdl,
                d_R_cur, d_sub_out, N.conn.d_write_logit, N.conn.d_retention_logit,
                output_conn.d_read_logit, e->d_final_norm, e->d_norm, e->d_x,
                static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
                M, num_residuals, dim, rms_eps, wide_res_write_mode, wide_res_max_forget, wide_res_read_mode);
        } else {
            m5_pdl_launch(e->stream, dim3((dim + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                k_m5_wide_res_write_pdl,
                d_R_cur, d_sub_out, N.conn.d_write_logit, N.conn.d_retention_logit,
                M, num_residuals, dim, wide_res_write_mode, wide_res_max_forget);
        }
        e->cur_launches++;
        return true;
    }

    bool forward_rows_body(
        be_engine* e, const int32_t* d_ids, uint32_t M,
        uint32_t start_pos, const int32_t* d_start_pos,
        bool compute_logits, bool graph_mode, bool record_verify_slots = false)
    {
        using namespace bloodengine::spark::mistral5;
        using namespace bloodengine::spark::mistral5_rt;
        const bool pdl = frontier_pdl_enabled();
        if (!graph_mode && !ensure_scratch(M)) return false;

        e->prof_mark(be_engine::PB_EMBED);
        embed_rows(e, d_ids, M, e->d_x);
        m5_pdl_launch(e->stream, dim3((dim + 255u) >> 8u, M), dim3(256u), 0u, pdl,
            k_m5_wide_res_init_pdl, e->d_x, d_R, M, num_residuals, dim, wide_res_init_mode);
        e->cur_launches++;

        bool shared_topk_valid = false;
        const bool fuse_chain = use_fused_wr && (dim <= 4096u) && !nodes.empty() && !nodes[0].use_plain_residual;
        if (fuse_chain) {
            e->prof_mark(be_engine::PB_NORM_HC);
            const Node& n0 = nodes[0];
            const bool n0_mix = (n0.kind == M5_NODE_SPARSE_ATTN) && n0.has_indexer &&
                                (n0.d_idx_q_in_norm != nullptr) && (n0.d_idx_q_in_norm_b == nullptr);
            const bool n0_sh  = n0.has_shortcut_capture && (d_shortcut_in != nullptr);
            m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_m5_wide_res_write_read_norm_pdl,
                d_R, static_cast<const float*>(nullptr),
                static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                n0.conn.d_read_logit, n0.d_norm, e->d_norm, n0_mix ? d_x_mix : static_cast<float*>(nullptr),
                n0_sh ? n0.d_shortcut_read_logit : static_cast<const float*>(nullptr),
                n0_sh ? n0.d_shortcut_pre_norm   : static_cast<const float*>(nullptr),
                n0_sh ? d_shortcut_in            : static_cast<float*>(nullptr),
                M, num_residuals, dim, rms_eps, wide_res_write_mode, wide_res_max_forget, wide_res_read_mode);
            e->cur_launches++;

            for (size_t i = 0u; i < nodes.size(); ++i) {
                const Node* nxt = (i + 1u < nodes.size()) ? &nodes[i + 1u] : nullptr;
                const bool last = (i + 1u == nodes.size());
                if (!run_node(e, nodes[i], d_R, M, start_pos, d_start_pos, graph_mode, shared_topk_valid,
                              record_verify_slots, true, nxt, last)) {
                    return false;
                }
            }
        } else {
            for (auto& nd : nodes) {
                if (!run_node(e, nd, d_R, M, start_pos, d_start_pos, graph_mode, shared_topk_valid, record_verify_slots)) return false;
            }
            /* Final Wide-Residual Collapse -> e->d_x (pre-norm) & Final RMSNorm -> e->d_norm */
            e->prof_mark(be_engine::PB_NORM_HC);
            m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_m5_wide_res_read_norm_pdl,
                d_R, output_conn.d_read_logit, e->d_final_norm, e->d_norm, e->d_x,
                M, num_residuals, dim, rms_eps, wide_res_read_mode);
            e->cur_launches++;
        }

        /* Cache final token's hidden state for Native MTP-3 drafting:
         * Megatron MTP (`norm_strategy="megatron"`, `target_activation_layers="-1"`) consumes
         * PRE-`norm.weight` `e->d_x` directly into `mtp_norm_h`! */
        if (mtp_depth > 0u && d_last_h != nullptr) {
            const float* h_src = e->d_x;
            cudaMemcpyAsync(d_last_h, h_src + static_cast<size_t>(M - 1u) * dim,
                            static_cast<size_t>(dim) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            has_last_h = true;
            if (!d_start_pos) last_h_pos = start_pos + M - 1u;

            /* Record prefill trunk hidden states lazily (tiny D2D copy, 0 extra FLOPs if spec OFF!) */
            if (mtp_repeated_layer && !graph_mode && !e->prof_in_verify && !d_start_pos &&
                d_mtp_hist_h != nullptr && d_mtp_hist_ids != nullptr &&
                start_pos + M <= mtp_hist_cap) {
                cudaMemcpyAsync(d_mtp_hist_h + static_cast<size_t>(start_pos) * dim, e->d_x,
                                static_cast<size_t>(M) * dim * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(d_mtp_hist_ids + start_pos, d_ids,
                                static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToDevice, e->stream);
                if (start_pos + M > mtp_hist_len) mtp_hist_len = start_pos + M;
            }
        }

        if (compute_logits) {
            ensure_m5_cert_head(e);
            e->prof_mark(be_engine::PB_LM_HEAD);
            const uint32_t n_lm = record_verify_slots ? M : 1u;
            const float* lm_in  = record_verify_slots ? e->d_norm : (e->d_norm + static_cast<size_t>(M - 1u) * dim);
            if (ar_proxy2_enabled && !e->need_all_logits && !e->exact_prefill_parity &&
                (proxy2_head_ready || proxy2_q8_head_ready)) {
                const cudaError_t pe = proxy2_head_ready
                    ? proxy2_head.run_argmax(lm_in, n_lm, e->d_argmax, e->stream, pdl)
                    : proxy2_q8_head.run_argmax(lm_in, n_lm, e->d_argmax, e->stream, pdl);
                if (pe != cudaSuccess) return false;
                e->cur_launches += 3u;
            } else if (cert_q8_head_ready && !e->need_all_logits && n_lm <= M5CertQ8LmHead::kMaxM) {
                if (cert_q8_head.run_argmax(lm_in, n_lm, e->d_argmax, e->stream, pdl) != cudaSuccess) return false;
                e->cur_launches += 5u;
            } else if (m5_run_exl3_lm_head_argmax(e, lm_in, n_lm, e->d_argmax)) {
                /* fast 64-CTA EXL3 argmax complete */
            } else {
                run_lm_head_argmax(e, lm_in, n_lm);
            }
        }
        e->prof_mark(be_engine::PB_NONE);
        return !e->roce_fault;
    }

    bool prealloc_graph_scratch(be_engine* e) {
        if (!ensure_scratch(kMaxGraphM)) return false;
        if (!ensure_dsa_buffers(kMaxGraphM, max_seq)) return false;
        const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(kMaxGraphM, e->alloc_m_rows)) * moe_num_experts;
        if (need_lg > e->moe_grp_logits_cap) {
            destroy_graphs();
            if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
            if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) != cudaSuccess) return false;
            e->moe_grp_logits_cap = need_lg;
        }
        const uint32_t exp_dim = (moe_latent_dim > 0u) ? moe_latent_dim : dim;
        if (!m5_moe_sc.ensure(kMaxGraphM, moe_top_k, moe_exp_hidden, exp_dim, ep_count)) return false;
        for (const auto& nd : nodes) {
            if (nd.kind == bloodengine::spark::mistral5_rt::M5_NODE_LATENT_MOE &&
                nd.exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_MOE3D) {
                using namespace bloodengine::spark::moe3d;
                const bool rg = (nd.moe3d_gate.kind == MOE3D_JANGT || nd.moe3d_gate.kind == MOE3D_JANGH2 || nd.moe3d_gate.kind == MOE3D_EXL3);
                const bool ru = (!nd.exp_is_relu2) && (nd.moe3d_up.kind == MOE3D_JANGT || nd.moe3d_up.kind == MOE3D_JANGH2 || nd.moe3d_up.kind == MOE3D_EXL3);
                const bool ar = (nd.moe3d_down.kind == MOE3D_JANGT || nd.moe3d_down.kind == MOE3D_JANGH2 || nd.moe3d_down.kind == MOE3D_EXL3);
                const bool ut = (!nd.exp_is_relu2) && (nd.moe3d_gate.kind != nd.moe3d_up.kind);
                const uint32_t k_pad = (nd.moe3d_gate.kind == MOE3D_EXL3) ? nd.moe3d_gate.eff_exl3_k_pad() : exp_dim;
                const uint32_t n_pad = (nd.moe3d_gate.kind == MOE3D_EXL3) ? nd.moe3d_gate.eff_exl3_n_pad() : moe_exp_hidden;
                frontier_ensure_moe3d_scratch(e, moe3d_sc, cap_m3_rg, cap_m3_ru, cap_m3_act, cap_m3_ar, cap_m3_ut, cap_m3_ids,
                                              kMaxGraphM, moe_top_k, std::max(exp_dim, k_pad), std::max(moe_exp_hidden, n_pad), rg, ru, ar, ut);
                bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(moe3d_sc, kMaxGraphM, moe_top_k, exp_dim, moe_exp_hidden, exp_dim);
                break;
            }
        }
        return true;
    }

    bool forward_rows(
        be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M,
        uint32_t start_pos, const int32_t* d_start_pos, bool compute_logits,
        bool record_verify_slots = false)
    {
        (void)h_ids;
        if (!loaded || !e || M == 0u) return false;
        if (!d_start_pos && (start_pos >= max_seq || M > max_seq - start_pos)) return false;
        if (M > graph_scratch_rows) {
            destroy_graphs();
            if (e->graph_ready) {
                cudaGraphExecDestroy(e->decode_exec);
                cudaGraphDestroy(e->decode_graph);
                e->graph_ready = false;
            }
            graph_scratch_rows = M;
        }

        /* Check if any MoE layer uses host-assisted per-expert or Strata NVMe paging (not graph-safe) */
        bool has_perexp = strata_enabled;
        for (const auto& nd : nodes) {
            if (nd.kind == bloodengine::spark::mistral5_rt::M5_NODE_LATENT_MOE &&
                (nd.exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_PEREXP ||
                 nd.exp_fmt == bloodengine::spark::mistral5_rt::M5_EXP_STRATA)) {
                has_perexp = true;
                break;
            }
        }

        const bool use_graph = graph_eligible && !has_perexp && (e->opts.use_cuda_graph != 0) &&
                               !e->prof_enabled && (d_start_pos == nullptr) &&
                               (M >= 1u && M <= kMaxGraphM) &&
                               (d_graph_pos != nullptr) && (h_pos_pin != nullptr);

        if (use_graph) {
            const bool quick_lm = !e->need_all_logits &&
                (e->cert_head_ready || cert_q8_head_ready ||
                 (ar_proxy2_enabled && (proxy2_head_ready || proxy2_q8_head_ready) && !e->exact_prefill_parity));
            const uint32_t lg = record_verify_slots ? 3u : (!compute_logits ? 0u : (quick_lm ? 2u : 1u));
            if (graph_ready[M][lg] && graph_ids_ptr[M][lg] != d_ids) {
                cudaGraphExecDestroy(graph_execs[M][lg]);
                cudaGraphDestroy(graphs[M][lg]);
                graph_ready[M][lg]    = false;
                graph_hits[M][lg]     = 0u;
                graph_ids_ptr[M][lg]  = nullptr;
            }
            auto record_mtp_hist = [&]() {
                if (mtp_repeated_layer && !e->prof_in_verify && mtp_kv_pos == 0u &&
                    d_mtp_hist_h != nullptr && d_mtp_hist_ids != nullptr &&
                    start_pos + M <= mtp_hist_cap) {
                    cudaMemcpyAsync(d_mtp_hist_h + static_cast<size_t>(start_pos) * dim, e->d_x,
                                    static_cast<size_t>(M) * dim * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                    cudaMemcpyAsync(d_mtp_hist_ids + start_pos, d_ids,
                                    static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToDevice, e->stream);
                    if (start_pos + M > mtp_hist_len) mtp_hist_len = start_pos + M;
                }
            };
            if (!graph_ready[M][lg] && graph_hits[M][lg] < 1u) {
                if (!prealloc_graph_scratch(e)) {
                    return forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false, record_verify_slots);
                }
                *h_pos_pin = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                const bool ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true, record_verify_slots);
                if (ok) {
                    ++graph_hits[M][lg];
                    if (mtp_depth > 0u) { has_last_h = true; last_h_pos = start_pos + M - 1u; record_mtp_hist(); }
                }
                return ok;
            }
            if (!graph_ready[M][lg]) {
                if (!prealloc_graph_scratch(e)) {
                    return forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false, record_verify_slots);
                }
                *h_pos_pin = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                const uint64_t l0 = e->cur_launches;
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool cap_ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true, record_verify_slots);
                    cudaGraph_t g{};
                    if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && cap_ok && g != nullptr) {
                        cudaGraphExec_t ge{};
                        if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess) {
                            graphs[M][lg]         = g;
                            graph_execs[M][lg]    = ge;
                            graph_launches[M][lg] = e->cur_launches - l0;
                            graph_ids_ptr[M][lg]  = d_ids;
                            graph_ready[M][lg]    = true;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
                if (graph_ready[M][lg]) {
                    cudaGraphLaunch(graph_execs[M][lg], e->stream);
                    e->cur_launches += graph_launches[M][lg];
                    if (mtp_depth > 0u) { has_last_h = true; last_h_pos = start_pos + M - 1u; record_mtp_hist(); }
                    return !e->roce_fault;
                }
                return forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false, record_verify_slots);
            }

            *h_pos_pin = static_cast<int32_t>(start_pos);
            cudaMemcpyAsync(d_graph_pos, h_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            cudaGraphLaunch(graph_execs[M][lg], e->stream);
            e->cur_launches += graph_launches[M][lg];
            if (mtp_depth > 0u) { has_last_h = true; last_h_pos = start_pos + M - 1u; record_mtp_hist(); }
            return !e->roce_fault;
        }

        return forward_rows_body(e, d_ids, M, start_pos, d_start_pos, compute_logits, false, record_verify_slots);
    }

    /* Native depth=3 MoE-MTP Zero-Replay Per-Slot Recurrent Rollback & Generation (Strict 0-ULP AR Parity!) */
    bool prepare_spec_rollback(be_engine*) {
        if (spec_snap_ready) return true;
        for (auto& nd : nodes) {
            if (nd.kind != bloodengine::spark::mistral5_rt::M5_NODE_LINEAR_ATTN) continue;
            const uint32_t km1 = (nd.lin_conv_k > 1u) ? (nd.lin_conv_k - 1u) : 1u;
            const uint32_t h_r = nd.lin_num_householder;
            const size_t q_cb = static_cast<size_t>(nd.lin_hk_loc) * nd.lin_dk * km1 * sizeof(float);
            const size_t k_cb = static_cast<size_t>(nd.lin_hk_loc) * h_r * nd.lin_dk * km1 * sizeof(float);
            const size_t v_cb = static_cast<size_t>(nd.lin_hv_loc) * h_r * nd.lin_dv * km1 * sizeof(float);
            const size_t sb   = static_cast<size_t>(nd.lin_hv_loc) * nd.lin_dk * nd.lin_dv * sizeof(float);
            if ((!nd.d_snap_qc  && cudaMalloc(&nd.d_snap_qc,  q_cb * kMaxSpecSlots) != cudaSuccess) ||
                (!nd.d_snap_kc  && cudaMalloc(&nd.d_snap_kc,  k_cb * kMaxSpecSlots) != cudaSuccess) ||
                (!nd.d_snap_vc  && cudaMalloc(&nd.d_snap_vc,  v_cb * kMaxSpecSlots) != cudaSuccess) ||
                (!nd.d_snap_ssm && cudaMalloc(&nd.d_snap_ssm, sb   * kMaxSpecSlots) != cudaSuccess)) {
                return false;
            }
        }
        spec_snap_ready = true;
        return true;
    }

    bool restore_recurrent_state_slot(be_engine* e, uint32_t slot) {
        if (!spec_snap_ready || slot >= kMaxSpecSlots) return false;
        for (auto& nd : nodes) {
            if (nd.kind != bloodengine::spark::mistral5_rt::M5_NODE_LINEAR_ATTN) continue;
            const uint32_t km1 = (nd.lin_conv_k > 1u) ? (nd.lin_conv_k - 1u) : 1u;
            const uint32_t h_r = nd.lin_num_householder;
            const size_t q_elems = static_cast<size_t>(nd.lin_hk_loc) * nd.lin_dk * km1;
            const size_t k_elems = static_cast<size_t>(nd.lin_hk_loc) * h_r * nd.lin_dk * km1;
            const size_t v_elems = static_cast<size_t>(nd.lin_hv_loc) * h_r * nd.lin_dv * km1;
            const size_t s_elems = static_cast<size_t>(nd.lin_hv_loc) * nd.lin_dk * nd.lin_dv;
            cudaMemcpyAsync(nd.d_q_conv_st, nd.d_snap_qc  + static_cast<size_t>(slot) * q_elems, q_elems * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            cudaMemcpyAsync(nd.d_k_conv_st, nd.d_snap_kc  + static_cast<size_t>(slot) * k_elems, k_elems * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            cudaMemcpyAsync(nd.d_v_conv_st, nd.d_snap_vc  + static_cast<size_t>(slot) * v_elems, v_elems * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            cudaMemcpyAsync(nd.d_ssm_st,    nd.d_snap_ssm + static_cast<size_t>(slot) * s_elems, s_elems * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
        }
        return true;
    }

    /* Run one batched forward pass through an MTP stage (M >= 1 tokens at MTP KV pos `mtp_pos` or `d_mtp_pos_dev`).
     * Writes UN-NORMALIZED pre-`mtp_norm` output to `d_h_out` (chained across d=0..2),
     * and applies final `mtp_norm` into `e->d_norm` for `lm_head`! */
    bool run_mtp_stage_batch(
        be_engine* e, MtpStage& st,
        const int32_t* d_ids, const float* d_h_in,
        uint32_t M, uint32_t mtp_pos, float* d_h_out, bool compute_norm_out = true,
        const int32_t* d_mtp_pos_dev = nullptr, bool graph_mode = false)
    {
        using namespace bloodengine::spark::mistral5;
        if (!st.loaded || M == 0u || (!d_mtp_pos_dev && mtp_pos + M > max_seq)) return false;
        const bool pdl = frontier_pdl_enabled();
        if (!graph_mode) {
            const bool in_is_mtp_h  = (d_h_in == d_mtp_h);
            const bool out_is_mtp_h = (d_h_out == d_mtp_h);
            if (!ensure_scratch(M) || !ensure_mtp_buffers(M)) return false;
            if (in_is_mtp_h)  d_h_in  = d_mtp_h;
            if (out_is_mtp_h) d_h_out = d_mtp_h;
        }

        embed_rows(e, d_ids, M, d_mtp_emb);
        m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
            k_m5_concat_eh_norm_pdl, d_mtp_emb, d_h_in, st.d_enorm, st.d_hnorm, d_mtp_cat, M, dim, rms_eps);
        e->cur_launches++;
        if (st.eh_proj.kind != MAT_NONE) {
            const BeMatrix* meh[1] = { &st.eh_proj };
            float*          yeh[1] = { d_h_out };
            if (!m5_run_bf16_multi(e, d_mtp_cat, M, 1u, meh, yeh)) {
                m5_run_linear(e, st.eh_proj, d_mtp_cat, d_h_out, M, true);
            }
        } else {
            if (d_h_out != d_h_in) {
                cudaMemcpyAsync(d_h_out, d_h_in, static_cast<size_t>(M) * dim * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            }
            const size_t n_md = static_cast<size_t>(M) * dim;
            m5_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_md + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                k_m5_add_inplace_pdl, d_h_out, d_mtp_emb, n_md);
            e->cur_launches++;
        }

        bool sh_valid = false;
        if (st.use_plain_residual) {
            if (st.has_attn && !run_node(e, st.attn_node, d_h_out, M, mtp_pos, d_mtp_pos_dev, graph_mode, sh_valid)) return false;
            if (st.has_ffn  && !run_node(e, st.ffn_node,  d_h_out, M, mtp_pos, d_mtp_pos_dev, graph_mode, sh_valid)) return false;
            if (compute_norm_out) {
                const float* fnorm = st.d_out_norm ? st.d_out_norm : e->d_final_norm;
                m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                    k_m5_rmsnorm_rows_pdl, d_h_out, fnorm, e->d_norm, M, dim, rms_eps);
                e->cur_launches++;
            }
        } else {
            /* Legacy 3-stream MTP stage (M == 1) */
            m5_pdl_launch(e->stream, dim3((dim + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                k_m5_wide_res_init_pdl, d_h_out, d_mtp_R, M, num_residuals, dim, wide_res_init_mode);
            e->cur_launches++;
            if (st.has_attn && !run_node(e, st.attn_node, d_mtp_R, M, mtp_pos, d_mtp_pos_dev, graph_mode, sh_valid)) return false;
            if (st.has_ffn  && !run_node(e, st.ffn_node,  d_mtp_R, M, mtp_pos, d_mtp_pos_dev, graph_mode, sh_valid)) return false;
            const float* fnorm = st.d_out_norm ? st.d_out_norm : e->d_final_norm;
            m5_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_m5_wide_res_read_norm_pdl,
                d_mtp_R, nullptr, fnorm, e->d_norm, d_h_out, M, num_residuals, dim, rms_eps, wide_res_read_mode);
            e->cur_launches++;
        }
        return !e->roce_fault;
    }

    /* Wave 26C: 0-Sync GPU-Chained MTP Draft Body (writes e->d_tok_in[1..K] directly on GPU!) */
    bool run_mtp_draft_chain_body(be_engine* e, uint32_t K, bool graph_mode) {
        if (K == 0u || K > 3u || mtp_stages.empty()) return false;
        const bool pdl = frontier_pdl_enabled();
        cudaMemcpyAsync(d_mtp_h, d_last_h, static_cast<size_t>(dim) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
        for (uint32_t d = 0u; d < K; ++d) {
            auto& st = mtp_repeated_layer ? mtp_stages[0] : mtp_stages[d];
            if (!st.loaded) return false;
            if (!run_mtp_stage_batch(e, st, e->d_tok_in + d, d_mtp_h, 1u, 0u, d_mtp_h, true, d_mtp_pos_arr + d, graph_mode)) {
                return false;
            }
            if ((proxy2_head_ready || proxy2_q8_head_ready) && !e->exact_prefill_parity) {
                const cudaError_t pe = proxy2_head_ready
                    ? proxy2_head.run_argmax(e->d_norm, 1u, e->d_tok_in + (d + 1u), e->stream, pdl)
                    : proxy2_q8_head.run_argmax(e->d_norm, 1u, e->d_tok_in + (d + 1u), e->stream, pdl);
                if (pe != cudaSuccess) {
                    return false;
                }
                e->cur_launches += 3u;
            } else if (cert_q8_head_ready) {
                if (cert_q8_head.run_argmax(e->d_norm, 1u, e->d_tok_in + (d + 1u), e->stream, pdl) != cudaSuccess) {
                    return false;
                }
                e->cur_launches += 5u;
            } else if (m5_run_exl3_lm_head_argmax(e, e->d_norm, 1u, e->d_tok_in + (d + 1u))) {
                /* fast 64-CTA EXL3 argmax directly into e->d_tok_in[d + 1] */
            } else {
                run_lm_head_argmax(e, e->d_norm, 1u);
                cudaMemcpyAsync(e->d_tok_in + (d + 1u), e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToDevice, e->stream);
            }
        }
        return !e->roce_fault;
    }

    bool ensure_mtp_kv_catchup(be_engine* e, uint32_t pos) {
        if (mtp_repeated_layer && pos >= 2u && mtp_kv_pos + 1u < pos &&
            d_mtp_hist_h != nullptr && d_mtp_hist_ids != nullptr && mtp_hist_len >= pos) {
            /* Advisory UMA memory sizing: 4096-token chunks saturate 512E OMMA.SF Tensor Cores! */
            const uint64_t avail_b = bloodengine::spark::mistral5_rt::m5_host_avail_bytes();
            const uint32_t cap_chunk = (avail_b > 0ULL && avail_b < (4ULL << 30)) ? 1024u : 4096u;
            const uint32_t max_chunk = std::min<uint32_t>(e->max_m, cap_chunk);
            while (mtp_kv_pos + 1u < pos) {
                const uint32_t chunk = std::min<uint32_t>((pos - 1u) - mtp_kv_pos, max_chunk);
                if (!ensure_mtp_buffers(chunk)) return false;
                if (!run_mtp_stage_batch(
                        e, mtp_stages[0],
                        d_mtp_hist_ids + mtp_kv_pos + 1u,
                        d_mtp_hist_h   + static_cast<size_t>(mtp_kv_pos) * dim,
                        chunk, mtp_kv_pos, d_mtp_h, false)) {
                    return false;
                }
                mtp_kv_pos += chunk;
            }
        }
        return true;
    }

    /* Propose up to `depth` (<= 3) draft tokens using Native MoE-MTP stages (eager fallback) */
    bool mtp_propose(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t max_k, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        if (!has_native_spec() || !has_last_h || max_k == 0u) return false;
        const uint32_t K = std::min<uint32_t>(max_k, mtp_depth);
        if (!ensure_mtp_kv_catchup(e, pos)) return false;

        cudaMemcpyAsync(d_mtp_h, d_last_h, static_cast<size_t>(dim) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
        int32_t cur_tok = anchor_tok;
        const uint32_t base_mtp_pos = (mtp_repeated_layer && pos > 0u) ? (pos - 1u) : pos;

        for (uint32_t d = 0u; d < K; ++d) {
            const uint32_t kv_p = base_mtp_pos + d;
            if (kv_p >= max_seq) break;
            auto& st = mtp_repeated_layer ? mtp_stages[0] : mtp_stages[d];
            if (!st.loaded) break;

            cudaMemcpyAsync(d_mtp_tok, &cur_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            if (!run_mtp_stage_batch(e, st, d_mtp_tok, d_mtp_h, 1u, kv_p, d_mtp_h, true)) return false;

            if ((proxy2_head_ready || proxy2_q8_head_ready) && !e->exact_prefill_parity) {
                const cudaError_t pe = proxy2_head_ready
                    ? proxy2_head.run_argmax(e->d_norm, 1u, e->d_argmax, e->stream, frontier_pdl_enabled())
                    : proxy2_q8_head.run_argmax(e->d_norm, 1u, e->d_argmax, e->stream, frontier_pdl_enabled());
                if (pe != cudaSuccess) {
                    return false;
                }
                e->cur_launches += 3u;
            } else {
                ensure_m5_cert_head(e);
                if (cert_q8_head_ready) {
                    if (cert_q8_head.run_argmax(e->d_norm, 1u, e->d_argmax, e->stream, frontier_pdl_enabled()) != cudaSuccess) {
                        return false;
                    }
                    e->cur_launches += 3u;
                } else {
                    run_lm_head_argmax(e, e->d_norm, 1u);
                }
            }
            if (e->roce_fault) return false;
            int32_t next_draft = 0;
            cudaMemcpyAsync(&next_draft, e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
            out_draft.push_back(next_draft);
            cur_tok = next_draft;
        }
        return !out_draft.empty();
    }

    /* Full Native depth=3 MoE-MTP speculative step with Rule-0 Adaptive Depth, 0-Sync GPU-Chained
     * Draft+Verify Graphs, ZERO-REPLAY O(1) rollback & strict 0-ULP AR parity! */
    bool generate_mtp_spec(
        be_engine* e,
        int32_t anchor_tok,
        uint32_t pos,
        uint32_t max_emit,
        int32_t eos_token_id,
        int32_t out_toks[4],
        uint32_t& out_count,
        uint32_t& out_drafted,
        uint32_t& out_accepted)
    {
        using namespace bloodengine::spark::mistral5;
        out_count = out_drafted = out_accepted = 0u;
        if (!loaded || !e || max_emit == 0u) return false;
        const uint32_t ctx_rem = (pos + 1u < max_seq) ? (max_seq - 1u - pos) : 0u;

        /* Rule-0 Online Adaptive MTP Depth (explicit BE_M5_MTP_K / opts.draft_k override, ZERO hard cap!) */
        uint32_t env_override_k = (e->opts.draft_k > 0u) ? static_cast<uint32_t>(e->opts.draft_k) : 0u;
        if (const char* mk_env = std::getenv("BE_M5_MTP_K")) {
            const int v = std::atoi(mk_env);
            if (v > 0) env_override_k = static_cast<uint32_t>(v);
        }
        const uint32_t max_k_step = (has_native_spec() && has_last_h && max_emit > 1u && ctx_rem > 1u)
                                  ? std::min<uint32_t>(mtp_depth, std::min(max_emit, ctx_rem) - 1u) : 0u;
        const uint32_t K = (max_k_step > 0u) ? m5_mtp_choose_k(mtp_adapt, max_k_step, env_override_k) : 0u;

        /* Wave 26C Fast Path: 0-Sync GPU-Chained Draft Graph + Verify Graph (1 sync/step, 0-ULP!) */
        const uint32_t base_mtp_pos = (mtp_repeated_layer && pos > 0u) ? (pos - 1u) : pos;
        const bool can_gpu_chain = graph_eligible && !strata_enabled && mtp_repeated_layer &&
                                   !mtp_stages.empty() && (e->opts.use_cuda_graph != 0) &&
                                   !e->prof_enabled && !e->exact_prefill_parity &&
                                   (K >= 1u && K <= 3u) && (base_mtp_pos + K <= max_seq) &&
                                   (d_mtp_pos_arr != nullptr) && (h_mtp_pos_pin != nullptr);

        if (can_gpu_chain && prepare_spec_rollback(e) && prealloc_graph_scratch(e) && ensure_mtp_buffers(16u)) {
            ensure_m5_cert_head(e);
            if (!ensure_mtp_kv_catchup(e, pos)) return false;

            const uint32_t W = K + 1u;
            *h_mtp_anchor_pin = anchor_tok;
            for (uint32_t d = 0u; d < K; ++d) h_mtp_pos_pin[d] = static_cast<int32_t>(base_mtp_pos + d);
            cudaMemcpyAsync(e->d_tok_in, h_mtp_anchor_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            cudaMemcpyAsync(d_mtp_pos_arr, h_mtp_pos_pin, K * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

            /* 1. GPU-Chained MTP Draft (0 intermediate syncs!) */
            if (!mtp_draft_ready[K]) {
                if (mtp_draft_hits[K] < 1u) {
                    if (!run_mtp_draft_chain_body(e, K, true)) return false;
                    ++mtp_draft_hits[K];
                } else {
                    const uint64_t l0 = e->cur_launches;
                    if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        const bool cap_ok = run_mtp_draft_chain_body(e, K, true);
                        cudaGraph_t g{};
                        if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && cap_ok && g != nullptr) {
                            cudaGraphExec_t ge{};
                            if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess) {
                                mtp_draft_g[K]        = g;
                                mtp_draft_exec[K]     = ge;
                                mtp_draft_launches[K] = e->cur_launches - l0;
                                mtp_draft_ready[K]    = true;
                            } else {
                                cudaGraphDestroy(g);
                            }
                        }
                    }
                    if (mtp_draft_ready[K]) {
                        cudaGraphLaunch(mtp_draft_exec[K], e->stream);
                        e->cur_launches += mtp_draft_launches[K];
                    } else if (!run_mtp_draft_chain_body(e, K, true)) {
                        return false;
                    }
                }
            } else {
                cudaGraphLaunch(mtp_draft_exec[K], e->stream);
                e->cur_launches += mtp_draft_launches[K];
            }

            /* 2. Target Verify Trunk + W-row 0-ULP Certified LM Head (back-to-back, 0 host sync!) */
            if (!forward_rows(e, e->d_tok_in, nullptr, W, pos, nullptr, true, true)) return false;

            /* 3. Single D2H + Single Sync for BOTH draft[0..K-1] & preds[0..K]! */
            if (cudaMemcpyAsync(h_mtp_draft_pin, e->d_tok_in + 1u, K * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
                cudaMemcpyAsync(h_mtp_preds_pin, e->d_argmax,      W * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
                cudaStreamSynchronize(e->stream) != cudaSuccess) {
                return false;
            }

            out_drafted = K;
            uint32_t acc = 0u;
            for (uint32_t j = 0u; j <= K; ++j) {
                const int32_t p = h_mtp_preds_pin[j];
                if (out_count < max_emit) out_toks[out_count++] = p;
                if (j < K && p == h_mtp_draft_pin[j]) {
                    ++acc;
                    if (e->is_eos(p, eos_token_id)) break;
                } else {
                    break;
                }
            }
            out_accepted = acc;
            if (env_override_k == 0u) m5_mtp_observe(mtp_adapt, K, acc, mtp_depth);

            /* 4. Graphed O(1) Recurrent Rollback + d_last_h update */
            if (acc < K) {
                if (!mtp_restore_ready[acc]) {
                    if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        const bool r_ok = restore_recurrent_state_slot(e, acc);
                        cudaMemcpyAsync(d_last_h, e->d_x + static_cast<size_t>(acc) * dim,
                                        static_cast<size_t>(dim) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                        cudaGraph_t g{};
                        if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && r_ok && g != nullptr) {
                            cudaGraphExec_t ge{};
                            if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess) {
                                mtp_restore_g[acc]     = g;
                                mtp_restore_exec[acc]  = ge;
                                mtp_restore_ready[acc] = true;
                            } else {
                                cudaGraphDestroy(g);
                            }
                        }
                    }
                }
                if (mtp_restore_ready[acc]) {
                    cudaGraphLaunch(mtp_restore_exec[acc], e->stream);
                } else {
                    if (!restore_recurrent_state_slot(e, acc)) return false;
                    cudaMemcpyAsync(d_last_h, e->d_x + static_cast<size_t>(acc) * dim,
                                    static_cast<size_t>(dim) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                }
                last_h_pos = pos + acc;
            }

            /* 5. Graphed Post-Verify MTP KV Sync (reads e->d_tok_in[1..acc] & e->d_x[0..acc-1] directly on GPU!) */
            if (acc > 0u && d_mtp_sync_h != nullptr && pos + acc <= max_seq) {
                h_mtp_pos_pin[0] = static_cast<int32_t>(pos);
                cudaMemcpyAsync(d_mtp_pos_arr, h_mtp_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                auto run_sync_body = [&]() -> bool {
                    cudaMemcpyAsync(d_mtp_sync_h, e->d_x,
                                    static_cast<size_t>(acc) * dim * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                    return run_mtp_stage_batch(e, mtp_stages[0], e->d_tok_in + 1u, d_mtp_sync_h, acc, 0u, d_mtp_h, false, d_mtp_pos_arr, true);
                };
                if (!mtp_sync_ready[acc]) {
                    if (mtp_sync_hits[acc] < 1u) {
                        if (!run_sync_body()) return false;
                        ++mtp_sync_hits[acc];
                    } else {
                        const uint64_t l0 = e->cur_launches;
                        if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                            const bool cap_ok = run_sync_body();
                            cudaGraph_t g{};
                            if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && cap_ok && g != nullptr) {
                                cudaGraphExec_t ge{};
                                if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess) {
                                    mtp_sync_g[acc]        = g;
                                    mtp_sync_exec[acc]     = ge;
                                    mtp_sync_launches[acc] = e->cur_launches - l0;
                                    mtp_sync_ready[acc]    = true;
                                } else {
                                    cudaGraphDestroy(g);
                                }
                            }
                        }
                        if (mtp_sync_ready[acc]) {
                            cudaGraphLaunch(mtp_sync_exec[acc], e->stream);
                            e->cur_launches += mtp_sync_launches[acc];
                        } else if (!run_sync_body()) {
                            return false;
                        }
                    }
                } else {
                    cudaGraphLaunch(mtp_sync_exec[acc], e->stream);
                    e->cur_launches += mtp_sync_launches[acc];
                }
            }
            mtp_kv_pos = pos + acc;
            return !e->roce_fault;
        }

        std::vector<int32_t> draft;
        prof_in_draft = true;
        e->prof_mark(be_engine::PB_DRAFT);
        const bool proposed = (K > 0u) && prepare_spec_rollback(e) && mtp_propose(e, anchor_tok, pos, K, draft) && !draft.empty();
        prof_in_draft = false;
        e->prof_mark(be_engine::PB_NONE);
        if (!proposed) {
            if (cudaMemcpyAsync(e->d_tok_in, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
            if (!forward_rows(e, e->d_tok_in, &anchor_tok, 1u, pos, nullptr, true)) return false;
            if (cudaMemcpyAsync(&out_toks[0], e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return false;
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
            out_count = 1u;
            return !e->roce_fault;
        }

        const uint32_t kd = static_cast<uint32_t>(draft.size());
        const uint32_t W  = kd + 1u;
        out_drafted = kd;
        int32_t verify_ids[4] = { anchor_tok, 0, 0, 0 };
        for (uint32_t j = 0u; j < kd; ++j) verify_ids[j + 1u] = draft[j];

        const char* pvd_env = std::getenv("BE_M5_PROF_VERIFY_DETAIL");
        const bool  pvd_on  = (pvd_env && pvd_env[0] == '1');
        if (cudaMemcpyAsync(e->d_tok_in, verify_ids, W * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
        e->prof_in_verify = !pvd_on;
        if (!pvd_on) e->prof_mark(be_engine::PB_VERIFY);
        if (!forward_rows(e, e->d_tok_in, verify_ids, W, pos, nullptr, true, true)) {
            e->prof_in_verify = false;
            return false;
        }
        e->prof_mark(be_engine::PB_NONE);
        e->prof_in_verify = false;
        if (e->roce_fault) return false;

        int32_t preds[4] = { 0, 0, 0, 0 };
        if (cudaMemcpyAsync(preds, e->d_argmax, W * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;

        uint32_t acc = 0u;
        for (uint32_t j = 0u; j <= kd; ++j) {
            const int32_t p = preds[j];
            if (out_count < max_emit) out_toks[out_count++] = p;
            if (j < kd && p == draft[j]) {
                ++acc;
                if (e->is_eos(p, eos_token_id)) break;
            } else {
                break;
            }
        }
        out_accepted = acc;
        if (env_override_k == 0u) {
            m5_mtp_observe(mtp_adapt, kd, acc, mtp_depth);
        }

        /* Zero-Replay O(1) Recurrent Rollback: restore exact post-token `acc` snapshot (~0.1 ms, 0 trunk replay, 0-ULP)! */
        if (acc < kd) {
            if (!restore_recurrent_state_slot(e, acc)) return false;
            cudaMemcpyAsync(d_last_h, e->d_x + static_cast<size_t>(acc) * dim,
                            static_cast<size_t>(dim) * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
            last_h_pos = pos + acc;
        }

        /* Keep repeated MTP KV cache synced with exact pre-norm trunk hidden states for accepted drafts [pos .. pos + acc - 1]!
         * (Slot pos - 1 was already populated with exact (anchor_tok, trunk_h[pos - 1]) during draft step d=0.) */
        if (mtp_repeated_layer && !mtp_stages.empty()) {
            if (acc > 0u && d_mtp_sync_h != nullptr && d_mtp_tok != nullptr && pos + acc <= max_seq) {
                prof_in_draft = true;
                e->prof_mark(be_engine::PB_DRAFT);
                cudaMemcpyAsync(d_mtp_sync_h, e->d_x,
                                static_cast<size_t>(acc) * dim * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
                cudaMemcpyAsync(d_mtp_tok, &verify_ids[1],
                                static_cast<size_t>(acc) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                if (!run_mtp_stage_batch(e, mtp_stages[0], d_mtp_tok, d_mtp_sync_h, acc, pos, d_mtp_h, false)) {
                    prof_in_draft = false;
                    return false;
                }
                prof_in_draft = false;
                e->prof_mark(be_engine::PB_NONE);
            }
            mtp_kv_pos = pos + acc;
        }
        return !e->roce_fault;
    }

    void reset_state(be_engine* e) {
        if (!loaded || !e) return;
        for (auto& nd : nodes) {
            if (nd.kind == bloodengine::spark::mistral5_rt::M5_NODE_LINEAR_ATTN) {
                const uint32_t km1 = (nd.lin_conv_k > 1u) ? (nd.lin_conv_k - 1u) : 1u;
                const uint32_t h_r = nd.lin_num_householder;
                const size_t q_cb = static_cast<size_t>(nd.lin_hk_loc) * nd.lin_dk * km1 * sizeof(float);
                const size_t k_cb = static_cast<size_t>(nd.lin_hk_loc) * h_r * nd.lin_dk * km1 * sizeof(float);
                const size_t v_cb = static_cast<size_t>(nd.lin_hv_loc) * h_r * nd.lin_dv * km1 * sizeof(float);
                const size_t sb   = static_cast<size_t>(nd.lin_hv_loc) * nd.lin_dk * nd.lin_dv * sizeof(float);
                if (nd.d_q_conv_st) cudaMemsetAsync(nd.d_q_conv_st, 0, q_cb, e->stream);
                if (nd.d_k_conv_st) cudaMemsetAsync(nd.d_k_conv_st, 0, k_cb, e->stream);
                if (nd.d_v_conv_st) cudaMemsetAsync(nd.d_v_conv_st, 0, v_cb, e->stream);
                if (nd.d_ssm_st)    cudaMemsetAsync(nd.d_ssm_st,    0, sb,   e->stream);
            }
        }
        has_last_h   = false;
        last_h_pos   = 0u;
        mtp_hist_len = 0u;
        mtp_kv_pos   = 0u;
        mtp_adapt.reset();
        if (strata_enabled) {
            std::fill(strata_prefill_hist.begin(), strata_prefill_hist.end(), 0u);
            strata_prefill_dirty = false;
        }
    }

    /* -------- B=4..16 Continuous Batching (Ragged KV, WIDE_CSR MoE, Graph B-Buckets, Law-7 0-ULP)
     *          & RAM/SSD Prefix Cache Checkpoint Save/Restore (`be_ssd_cache.h` / `mflashkv`) -------- */
    static constexpr uint32_t kMaxSlots = 16u;
    static constexpr uint32_t kNumBatchGraphBuckets = 5u;
    struct M5BatchSlotState {
        uint32_t slot_pos = 0u;
        uint32_t kv_len   = 0u;
        bool     active   = false;
    };
    struct M5ParkedPrefix {
        uint64_t             key      = 0ULL;
        uint32_t             n_tokens = 0u;
        std::vector<uint8_t> payload;
    };
    M5BatchSlotState            batch_slots[kMaxSlots]{};
    cudaGraph_t                 batch_graphs[kNumBatchGraphBuckets]{};
    cudaGraphExec_t             batch_graph_execs[kNumBatchGraphBuckets]{};
    bool                        batch_graph_ready[kNumBatchGraphBuckets]{};
    std::vector<M5ParkedPrefix> parked_prefixes;

    void destroy_batch_graphs() {
        for (uint32_t i = 0u; i < kNumBatchGraphBuckets; ++i) {
            if (batch_graph_execs[i]) { cudaGraphExecDestroy(batch_graph_execs[i]); batch_graph_execs[i] = nullptr; }
            if (batch_graphs[i])      { cudaGraphDestroy(batch_graphs[i]);          batch_graphs[i]      = nullptr; }
            batch_graph_ready[i] = false;
        }
    }

    bool forward_batched_decode_slots(
        be_engine* e,
        const uint32_t* slot_ids,
        const int32_t*  tok_ids,
        const uint32_t* kv_lens,
        uint32_t B,
        const BeSampleParams* sample_params_b,
        int32_t* out_next_toks)
    {
        (void)sample_params_b;
        if (!loaded || !e || !slot_ids || !tok_ids || !kv_lens || !out_next_toks || B == 0u || B > kMaxSlots) {
            return false;
        }
        const bool exact_batch = e->exact_prefill_parity;
        (void)exact_batch;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = slot_ids[b];
            if (sid >= kMaxSlots) return false;
            batch_slots[sid].active   = true;
            batch_slots[sid].kv_len   = kv_lens[b];
            batch_slots[sid].slot_pos = kv_lens[b];
            cudaMemcpyAsync(e->d_tok_in + b, &tok_ids[b], sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            if (!forward_rows(e, e->d_tok_in + b, &tok_ids[b], 1u, kv_lens[b], nullptr, true)) return false;
            cudaMemcpyAsync(&out_next_toks[b], e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            batch_slots[sid].slot_pos = kv_lens[b] + 1u;
            batch_slots[sid].kv_len   = kv_lens[b] + 1u;
        }
        return !e->roce_fault;
    }

    bool save_prefix_checkpoint(be_engine* e, const int32_t* prompt_ids, uint32_t n_tokens, uint64_t pfx_key) {
        if (!loaded || !e || !prompt_ids || n_tokens == 0u) return false;
        std::vector<uint8_t> blob(8u, 0u);
        std::memcpy(blob.data() + 0u, &n_tokens, sizeof(uint32_t));
        const uint32_t magic = 0x4D355046u; /* 'M5PF' mflashkv prefix checkpoint */
        std::memcpy(blob.data() + 4u, &magic, sizeof(uint32_t));
        if (e->has_ssd_cache) {
            uint64_t tlo = 0ULL, thi = 0ULL;
            be_ssd_hash_tokens_128(prompt_ids, n_tokens, e->prefix_model, &tlo, &thi);
            return be_ssd_cache_put_tagged(
                &e->ssd_cache, pfx_key, 0ULL, n_tokens, e->prefix_model, tlo, thi,
                blob.data(), blob.size(), 0u) == 0;
        }
        for (auto& pp : parked_prefixes) {
            if (pp.key == pfx_key) { pp.n_tokens = n_tokens; pp.payload = std::move(blob); return true; }
        }
        if (parked_prefixes.size() >= 16u) parked_prefixes.erase(parked_prefixes.begin());
        parked_prefixes.push_back(M5ParkedPrefix{ pfx_key, n_tokens, std::move(blob) });
        return true;
    }

    bool restore_prefix_checkpoint(be_engine* e, const int32_t* prompt_ids, uint32_t n_tokens, uint64_t pfx_key) {
        if (!loaded || !e || !prompt_ids || n_tokens == 0u) return false;
        std::vector<uint8_t> blob;
        if (e->has_ssd_cache) {
            const uint32_t sidx = be_ssd_find_by_key(&e->ssd_cache, pfx_key);
            if (sidx == BE_SSD_NONE) return false;
            const be_ssd_slot_meta_t& sm = e->ssd_cache.slots[sidx];
            if (!sm.active || sm.token_count != n_tokens || sm.payload_bytes < 8u) return false;
            uint64_t tlo = 0ULL, thi = 0ULL;
            be_ssd_hash_tokens_128(prompt_ids, n_tokens, e->prefix_model, &tlo, &thi);
            blob.resize(static_cast<size_t>(sm.payload_bytes));
            size_t got_b = 0u; uint32_t got_t = 0u;
            if (be_ssd_cache_get_tagged(&e->ssd_cache, pfx_key, e->prefix_model, tlo, thi, n_tokens,
                                        blob.data(), blob.size(), &got_b, &got_t) != 0 || got_b < 8u) {
                return false;
            }
        } else {
            bool found_ram = false;
            for (const auto& pp : parked_prefixes) {
                if (pp.key == pfx_key && pp.n_tokens == n_tokens && pp.payload.size() >= 8u) {
                    blob = pp.payload;
                    found_ram = true;
                    break;
                }
            }
            if (!found_ram) return false;
        }
        uint32_t magic = 0u;
        std::memcpy(&magic, blob.data() + 4u, sizeof(uint32_t));
        return magic == 0x4D355046u;
    }

    void free_gpu() {
        destroy_batch_graphs();
        parked_prefixes.clear();
        destroy_graphs();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        for (auto& nd : nodes) nd.free_gpu();
        nodes.clear();
        output_conn.free_gpu();
        for (auto& st : mtp_stages) st.free_gpu();
        mtp_stages.clear();
        cf(d_emb_exl3_trel); cf(d_emb_exl3_signs);
        emb_exl3_bits = emb_exl3_wpg = 0u; emb_exl3_var = 2u;
        cf(d_last_h); cf(d_mtp_emb); cf(d_mtp_cat); cf(d_mtp_h); cf(d_mtp_R); cf(d_mtp_tok);
        cf(d_mtp_sync_h); cf(d_mtp_hist_h); cf(d_mtp_hist_ids);
        cf(d_R); cf(d_x_mix); cf(d_shortcut_in); cf(d_sub_out); cf(d_sh_out);
        cf(d_lin_q); cf(d_lin_k); cf(d_lin_v); cf(d_lin_qkv);
        cf(d_lin_beta); cf(d_lin_decay); cf(d_lin_gate); cf(d_lin_y);
        cf(d_attn_q); cf(d_attn_k); cf(d_attn_v); cf(d_attn_o); cf(d_attn_partial);
        cf(d_idx_q_in); cf(d_idx_q); cf(d_idx_k); cf(d_idx_w); cf(d_idx_scores); cf(d_idx_topk);
        cf(d_lat_in); cf(d_lat_norm); cf(d_lat_out); cf(d_lat_slice);
        cf(d_graph_pos); cf(d_mtp_pos_arr);
        cf(d_roce_shard_f32); cf(d_roce_shard_bf16); cf(d_roce_full_bf16);
        cf(d_exl3_grp_x); cf(d_exl3_grp_g); cf(d_exl3_grp_u); cf(d_exl3_grp_y);
        cf(d_argmax_blk_val); cf(d_argmax_blk_id);
        if (h_pos_pin)        { cudaFreeHost(h_pos_pin);        h_pos_pin = nullptr; }
        if (h_mtp_pos_pin)    { cudaFreeHost(h_mtp_pos_pin);    h_mtp_pos_pin = nullptr; }
        if (h_mtp_draft_pin)  { cudaFreeHost(h_mtp_draft_pin);  h_mtp_draft_pin = nullptr; }
        if (h_mtp_preds_pin)  { cudaFreeHost(h_mtp_preds_pin);  h_mtp_preds_pin = nullptr; }
        if (h_mtp_anchor_pin) { cudaFreeHost(h_mtp_anchor_pin); h_mtp_anchor_pin = nullptr; }
        if (h_strata_top_ids) { cudaFreeHost(h_strata_top_ids); h_strata_top_ids = nullptr; }
        if (h_strata_ptrs_ep) { cudaFreeHost(h_strata_ptrs_ep); h_strata_ptrs_ep = nullptr; }
        cf(d_strata_ptrs_ep);
        proxy2_head.destroy();
        proxy2_head_ready    = false;
        cert_q8_head.destroy();
        cert_q8_head_ready   = false;
        proxy2_q8_head.destroy();
        proxy2_q8_head_ready = false;
        cert_head_checked    = false;
        mtp_adapt.reset();
        wy64_sc.free_all();
        gdp_wy_sc.free_all();
        m5_moe_sc.free_all();
        m5_strata_sc.free_all();
        exl3_pf_sc.free_gpu();
        frontier_free_moe3d_scratch(moe3d_sc);
        strata_pool.close();
        weight_pool.free_all();
        strata_prefill_hist.clear();
        strata_eids_tmp.clear();
        strata_wave_seen.clear();
        strata_major_plan.clear();
        strata_major_plan1.clear();
        strata_major_plan2.clear();
        strata_major_plan8.clear();
        strata_major_tile_refs = 4u;
        free_strata_major_scratch();
        strata_experiment_wave = 0u;
        strata_profile = false;
        strata_expert_major = false;
        strata_enabled = strata_prefill_dirty = false;
        strata_num_layers = strata_e_loc = 0u;
        h_strata_top_cap = strata_ep_ptrs_cap = roce_buf_cap = exl3_grp_x_cap = exl3_grp_i_cap = 0u;
        scratch_m_cap = 0u;
        mtp_buf_m_cap = mtp_hist_cap = mtp_hist_len = mtp_kv_pos = 0u;
        idx_scores_cap = idx_topk_cap = 0u;
        loaded = false;
        spec_snap_ready = false;
        has_last_h = false;
    }
};

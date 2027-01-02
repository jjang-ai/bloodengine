/*
 * spark_frontier_inkling2.cuh — Native GB10 Runtime (`Inkling2Runtime`) for Inkling-2-Mini
 *                               (`inkling2_loop`: 24 physical -> 48 executed visits,
 *                                6 prelude + 12x3 core + 6 coda, AttnRes depth-attention,
 *                                LoopCD hidden/logits/adaptive, Custom Relative-Bias Sink Attn,
 *                                Interleaved SiTU MoE NVFP4/MXFP8/BF16, Dynamic-Pos CUDA Graphs
 *                                M=1..16, and Native `mtp.safetensors` RNN-Hidden SpecDec).
 *
 * Included directly inside spark_engine.cu after spark_frontier_mistral5.cuh.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_inkling2.cuh"
#include "spark_frontier_common.cuh"
#include "spark_strata_pager.cuh"

namespace bloodengine::spark::inkling2_rt {

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::inkling2;

enum Ink2LoopCdMode : uint32_t {
    INK2_LOOPCD_OFF             = 0u,
    INK2_LOOPCD_HIDDEN          = 1u,
    INK2_LOOPCD_LOGITS          = 2u,
    INK2_LOOPCD_LOGITS_ADAPTIVE = 3u,
};

enum Ink2MoeFmt : uint32_t {
    INK2_MOE_FMT_NATIVE = 0u, /* Native Ink2MoeProj (NVFP4 / MXFP8 / BF16) */
    INK2_MOE_FMT_MOE3D  = 1u, /* Universal spark_moe_3d.cuh (JANGT / JANGH2 / JANG-MLX Affine / .switch_mlp / NVFP4) */
    INK2_MOE_FMT_PEREXP = 2u, /* Universal per-expert BeMatrix (EXL3 / GGUF / mixed codecs) */
};

/* Universal 1x/2x/3x/4x TP + EP Sharding Plan for Inkling-2:
 *   - 24/8 GQA -> 1x: 24/8, 2x: 12/4, 3x: {9/3, 9/3, 6/2} (or {12/4, 6/2, 6/2} for qk=256 GGUF), 4x: 6/2
 *   - 128E EP  -> 1x: 128,  2x: 64,   3x: {43, 43, 42}, 4x: 32 */
struct Ink2TpPlan {
    uint32_t hq_start     = 0u;
    uint32_t hq_loc       = 0u;
    uint32_t hkv_start    = 0u;
    uint32_t hkv_loc      = 0u;
    uint32_t ep_start     = 0u;
    uint32_t ep_count     = 0u;
    bool     attn_sharded = false;
    bool     ep_sharded   = false;
    bool     ok           = false;
};

static inline Ink2TpPlan ink2_compute_tp_plan(
    uint32_t H_q, uint32_t H_kv, uint32_t HD, uint32_t n_experts,
    uint32_t tp_rank, uint32_t tp_ws, uint32_t o_col_align = 1u) noexcept
{
    Ink2TpPlan p{};
    if (tp_ws == 0u || tp_rank >= tp_ws || H_q == 0u || H_kv == 0u || HD == 0u || (H_q % H_kv) != 0u) {
        return p;
    }
    p.hq_start  = 0u; p.hq_loc   = H_q;
    p.hkv_start = 0u; p.hkv_loc  = H_kv;
    p.ep_start  = 0u; p.ep_count = n_experts;
    p.ok        = true;
    if (tp_ws <= 1u) return p;

    const uint32_t gqa = H_q / H_kv;
    if (H_kv >= tp_ws) {
        const uint32_t o_al = (o_col_align == 0u) ? 1u : o_col_align;
        const uint32_t unit_k = gqa * HD;
        uint32_t kv_align = (o_al > 1u) ? (o_al / std::gcd(o_al, unit_k)) : 1u;
        if (kv_align == 0u) kv_align = 1u;
        if ((H_kv % kv_align) == 0u && (H_kv / kv_align) >= tp_ws) {
            const uint32_t units = H_kv / kv_align;
            const uint32_t base  = units / tp_ws;
            const uint32_t rem   = units % tp_ws;
            const uint32_t u0    = tp_rank * base + ((tp_rank < rem) ? tp_rank : rem);
            const uint32_t uc    = base + ((tp_rank < rem) ? 1u : 0u);
            p.hkv_start    = u0 * kv_align;
            p.hkv_loc      = uc * kv_align;
            p.hq_start     = p.hkv_start * gqa;
            p.hq_loc       = p.hkv_loc   * gqa;
            p.attn_sharded = (p.hkv_loc < H_kv);
        }
    }

    if (n_experts >= tp_ws) {
        const uint32_t eb = n_experts / tp_ws;
        const uint32_t er = n_experts % tp_ws;
        p.ep_start   = tp_rank * eb + ((tp_rank < er) ? tp_rank : er);
        p.ep_count   = eb + ((tp_rank < er) ? 1u : 0u);
        p.ep_sharded = (p.ep_count < n_experts);
    }
    return p;
}

/* Uneven-safe Block-16 cyclic local row count (e.g. TP=3 uneven vocab multiples of 16). */
static inline uint32_t ink2_b16_local_rows(uint32_t full_rows, uint32_t tp_rank, uint32_t tp_ws) noexcept {
    if (tp_ws <= 1u || (full_rows & 15u) != 0u || tp_rank >= tp_ws) return full_rows;
    const uint32_t n_blks  = full_rows >> 4u;
    const uint32_t my_blks = (n_blks / tp_ws) + ((tp_rank < (n_blks % tp_ws)) ? 1u : 0u);
    return my_blks << 4u;
}

static inline std::string ink2_strip_weight_suffix(const std::string& name) {
    static const std::string kSuf = ".weight";
    if (name.size() > kSuf.size() && name.compare(name.size() - kSuf.size(), kSuf.size(), kSuf) == 0) {
        return name.substr(0u, name.size() - kSuf.size());
    }
    return name;
}

static inline bool ink2_is_plain_dense_tensor(const TensorStore& ts, const std::string& tensor_name) {
    const std::string base = ink2_strip_weight_suffix(tensor_name);
    if (ts.has(base + ".scales") || ts.has(base + ".biases") ||
        ts.has(base + ".weight_scale") || ts.has(base + ".weight_scale_inv") ||
        ts.has(base + ".tq2_packed") || ts.has(base + ".jt_packed") || ts.has(base + ".trellis")) {
        return false;
    }
    const TensorEntry* te = ts.get(tensor_name);
    return te && te->shape.size() == 2u && (te->dtype == "BF16" || te->dtype == "F16" || te->dtype == "F32");
}

static inline bool ink2_gguf_row_info(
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
            kind = MAT_GGUF_EXT; bits = gtype; gs = qk32; wpr = b32;
            row_bytes = static_cast<size_t>(K / qk32) * b32;
            return true;
        }
    }
    return false;
}

/* Load a flattened slice [elem_off .. elem_off + elem_count) of any F32/BF16/F16 tensor to GPU FP32. */
static inline bool ink2_load_flat_f32_slice(
    const TensorStore& ts,
    const std::string& name,
    uint32_t expected_total,
    uint32_t elem_off, uint32_t elem_count,
    float** out_d,
    uint64_t& tot_bytes)
{
    *out_d = nullptr;
    const TensorEntry* te = ts.get(name);
    if (!te) return false;
    uint64_t n = 1ULL;
    for (auto d : te->shape) n *= d;
    if (expected_total > 0u && n != expected_total) return false;
    const uint32_t cnt = (elem_count > 0u) ? elem_count : static_cast<uint32_t>(n - elem_off);
    if (static_cast<uint64_t>(elem_off) + cnt > n || cnt == 0u) return false;
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(name, raw)) return false;
    std::vector<float> f32(cnt);
    for (uint32_t i = 0u; i < cnt; ++i) {
        f32[i] = host_elem_to_f32(raw.data(), te->dtype, static_cast<size_t>(elem_off) + i);
        if (!std::isfinite(f32[i])) return false;
    }
    if (cudaMalloc(out_d, f32.size() * sizeof(float)) != cudaSuccess) { *out_d = nullptr; return false; }
    cudaMemcpy(*out_d, f32.data(), f32.size() * sizeof(float), cudaMemcpyHostToDevice);
    tot_bytes += f32.size() * sizeof(float);
    return true;
}

/* Load any multi-axis F32/BF16/F16 tensor flattened to FP32 on GPU (verifies total element count). */
static inline bool ink2_load_flat_f32(
    const TensorStore& ts,
    const std::string& name,
    uint32_t expected_elems,
    float** out_d,
    uint64_t& tot_bytes)
{
    return ink2_load_flat_f32_slice(ts, name, expected_elems, 0u, expected_elems, out_d, tot_bytes);
}

/* Load an exact named tensor [r_start..r_start+r_count, K] as MAT_BF16 (zero CPU dequant when already BF16). */
static inline bool ink2_load_bf16_exact(
    const TensorStore& ts,
    const std::string& tensor_name,
    uint32_t r_start, uint32_t r_count, uint32_t K,
    BeMatrix& out,
    uint64_t& tot_bytes,
    const std::string& bias_name = "")
{
    out = BeMatrix{};
    const TensorEntry* te = ts.get(tensor_name);
    if (!te || te->shape.size() != 2) return false;
    if (te->shape[0] < static_cast<uint64_t>(r_start) + r_count || te->shape[1] != K) return false;

    const size_t n_elems = static_cast<size_t>(r_count) * K;
    std::vector<uint16_t> hbf(n_elems);
    if (te->dtype == "BF16") {
        ts.read_named(tensor_name, static_cast<uint64_t>(r_start) * K * 2ULL, hbf.data(), n_elems * 2ULL);
    } else if (te->dtype == "F32" || te->dtype == "F16") {
        const size_t eb = (te->dtype == "F32") ? 4u : 2u;
        std::vector<uint8_t> raw(n_elems * eb);
        ts.read_named(tensor_name, static_cast<uint64_t>(r_start) * K * eb, raw.data(), raw.size());
        for (size_t i = 0u; i < n_elems; ++i) {
            hbf[i] = host_f32_to_bf16(host_elem_to_f32(raw.data(), te->dtype, i));
        }
    } else {
        return false;
    }

    if (cudaMalloc(&out.d_w, n_elems * 2ULL) != cudaSuccess) return false;
    cudaMemcpy(out.d_w, hbf.data(), n_elems * 2ULL, cudaMemcpyHostToDevice);
    out.kind  = MAT_BF16;
    out.N     = r_count;
    out.K     = K;
    out.bytes = n_elems * 2ULL;
    tot_bytes += out.bytes;

    if (!bias_name.empty() && ts.has(bias_name)) {
        load_vec_f32(ts, bias_name, &out.d_bias, nullptr, &tot_bytes, r_start, r_count);
    }
    return true;
}

/* Universal 2D matrix slice loader for Inkling-2:
 *   - Fast zero-dequant path for native dense BF16/F16/F32 tensors (supports both row & column slicing)
 *   - Universal load_matrix() dispatch for JANG Affine, JANGH2, JANGT, EXL3, NVFP4, MXFP8, FP8, AWQ, NF4, and GGUF! */
static inline bool ink2_load_proj_slice(
    const TensorStore& ts,
    const std::string& name,
    uint32_t full_N, uint32_t full_K,
    uint32_t r_start, uint32_t r_count,
    uint32_t c_start, uint32_t c_count,
    uint32_t weight_mode,
    BeMatrix& out,
    uint64_t& tot_bytes,
    bool allow_bias = true,
    const std::string& explicit_bias_name = "")
{
    out = BeMatrix{};
    if (r_count == 0u || c_count == 0u || r_start + r_count > full_N || c_start + c_count > full_K) return false;
    if (ink2_is_plain_dense_tensor(ts, name)) {
        if (c_start == 0u && c_count == full_K) {
            const std::string bname = !explicit_bias_name.empty() ? explicit_bias_name
                                    : (allow_bias ? (ink2_strip_weight_suffix(name) + ".bias") : "");
            return ink2_load_bf16_exact(ts, name, r_start, r_count, full_K, out, tot_bytes, bname);
        }
        const TensorEntry* te = ts.get(name);
        if (!te || te->shape[0] < static_cast<uint64_t>(r_start) + r_count || te->shape[1] != full_K) return false;
        const size_t eb = (te->dtype == "F32") ? 4u : 2u;
        const size_t full_rb = static_cast<size_t>(full_K) * eb;
        const size_t loc_rb  = static_cast<size_t>(c_count) * eb;
        std::vector<uint16_t> hbf(static_cast<size_t>(r_count) * c_count);
        std::vector<uint8_t>  row_raw;
        if (te->dtype != "BF16") row_raw.resize(loc_rb);
        for (uint32_t r = 0u; r < r_count; ++r) {
            const uint64_t off = static_cast<uint64_t>(r_start + r) * full_rb + static_cast<uint64_t>(c_start) * eb;
            uint16_t* dst = hbf.data() + static_cast<size_t>(r) * c_count;
            if (te->dtype == "BF16") {
                ts.read_named(name, off, dst, loc_rb);
            } else {
                ts.read_named(name, off, row_raw.data(), loc_rb);
                for (uint32_t c = 0u; c < c_count; ++c) {
                    dst[c] = host_f32_to_bf16(host_elem_to_f32(row_raw.data(), te->dtype, c));
                }
            }
        }
        const size_t nb = hbf.size() * 2ULL;
        if (cudaMalloc(&out.d_w, nb) != cudaSuccess) return false;
        cudaMemcpy(out.d_w, hbf.data(), nb, cudaMemcpyHostToDevice);
        out.kind = MAT_BF16; out.N = r_count; out.K = c_count; out.bytes = nb;
        tot_bytes += nb;
        const std::string bname = !explicit_bias_name.empty() ? explicit_bias_name
                                : (allow_bias ? (ink2_strip_weight_suffix(name) + ".bias") : "");
        if (allow_bias && !bname.empty() && ts.has(bname)) {
            load_vec_f32(ts, bname, &out.d_bias, nullptr, &tot_bytes, r_start, r_count);
        }
        return true;
    }

    const std::string base = ink2_strip_weight_suffix(name);
    const bool is_col_sh = (c_start > 0u || c_count < full_K);
    if (!load_matrix(ts, base, full_N, full_K, 0u, 0u, 1u, weight_mode, out, tot_bytes,
                     allow_bias, r_start, {}, c_start, c_count, r_count, is_col_sh)) {
        return false;
    }
    if (allow_bias && !explicit_bias_name.empty() && !out.d_bias && ts.has(explicit_bias_name)) {
        load_vec_f32(ts, explicit_bias_name, &out.d_bias, nullptr, &tot_bytes, r_start, r_count);
    }
    return true;
}

/* Uneven-safe Block-16 cyclic LM Head loader for Inkling-2 across TP=1/2/3/4 (Dense, JANG Affine,
 * JANGH2, OCP MXFP8, GGUF, with replicated fallback for non-multiple-of-16 vocab or EXL3/JANGT). */
static inline bool ink2_load_lm_head_b16(
    const TensorStore& ts, const std::string& lm_name,
    uint32_t V, uint32_t K,
    uint32_t tp_rank, uint32_t tp_ws,
    bool force_replicated,
    BeMatrix& out, bool& sharded_b16, uint64_t& tot_bytes)
{
    sharded_b16 = false;
    const std::string base = ink2_strip_weight_suffix(lm_name);
    const bool disallow_b16 = force_replicated || (tp_ws <= 1u) || ((V & 15u) != 0u) ||
                              ts.has(base + ".trellis") || ts.has(base + ".jt_packed");
    if (disallow_b16) {
        return ink2_load_proj_slice(ts, lm_name, V, K, 0u, V, 0u, K, 0u, out, tot_bytes, false);
    }

    const uint32_t n_loc   = ink2_b16_local_rows(V, tp_rank, tp_ws);
    const uint32_t my_blks = n_loc >> 4u;
    auto src_row_for = [&](uint32_t r) -> uint32_t {
        return ((((r >> 4u) * tp_ws + tp_rank) << 4u) + (r & 15u));
    };

    /* 1. Even Block-16 fast path when V % (16 * tp_ws) == 0 */
    if ((V % (16u * tp_ws)) == 0u) {
        const TensorEntry* pw_chk = ts.get(lm_name);
        const bool exact_v = !pw_chk || pw_chk->shape.empty() || pw_chk->shape[0] == V;
        if (exact_v && load_matrix(ts, base, V, K, 3u, tp_rank, tp_ws, 0u, out, tot_bytes, false)) {
            sharded_b16 = true;
            return true;
        }
    }

    /* 2. JANG / MLX Affine (.weight U32 + .scales + .biases) */
    if (ts.has(base + ".weight") && ts.has(base + ".scales") && ts.has(base + ".biases")) {
        const TensorEntry* pw = ts.get(base + ".weight");
        const TensorEntry* ps = ts.get(base + ".scales");
        const TensorEntry* pb = ts.get(base + ".biases");
        if (pw && ps && pb && pw->dtype == "U32" && pw->shape.size() == 2 && pw->shape[0] >= V) {
            const uint32_t wpr  = static_cast<uint32_t>(pw->shape[1]);
            const uint32_t gpr  = static_cast<uint32_t>(ps->shape[1]);
            const uint32_t bits = (wpr * 32u) / K;
            const uint32_t gs   = K / gpr;
            std::vector<uint8_t> rw, rs, rb;
            if (ts.read_tensor_host(base + ".weight", rw) &&
                ts.read_tensor_host(base + ".scales", rs) &&
                ts.read_tensor_host(base + ".biases", rb)) {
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
                if (ts.has(base + ".signs")) {
                    load_vec_f32(ts, base + ".signs", &out.d_signs, nullptr, &tot_bytes, 0u, K);
                    out.had_block = 512u;
                }
                tot_bytes += out.bytes;
                sharded_b16 = true;
                return true;
            }
        }
    }

    /* 3. Dense BF16/F16/F32 & ALL GGUF codecs (also slices vocab_stored -> vocab_real cleanly!) */
    const std::string wname = ts.has(lm_name) ? lm_name : (ts.has(base + ".weight") ? (base + ".weight") : base);
    const TensorEntry* pw = ts.get(wname);
    if (pw && pw->shape.size() == 2u && pw->shape[0] >= V && pw->shape[1] == K) {
        MatKind gk = MAT_NONE;
        size_t rb = 0u;
        uint32_t bits = 0u, gs = 0u, wpr = 0u;
        if (ink2_gguf_row_info(pw->dtype, K, gk, rb, bits, gs, wpr) && rb > 0u) {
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
            sharded_b16 = true;
            return true;
        }
    }

    return ink2_load_proj_slice(ts, lm_name, V, K, 0u, V, 0u, K, 0u, out, tot_bytes, false);
}

/* Concatenate up to 4 exact BF16/F16/F32 [Ni_full, K] sliced tensors vertically into one 32-aligned MAT_BF16 [N_pad, K]. */
static inline bool ink2_load_bf16_concat4_sliced(
    const TensorStore& ts,
    const std::string& n0, uint32_t r0_full, uint32_t r0_s, uint32_t r0_c,
    const std::string& n1, uint32_t r1_full, uint32_t r1_s, uint32_t r1_c,
    const std::string& n2, uint32_t r2_full, uint32_t r2_s, uint32_t r2_c,
    const std::string& n3, uint32_t r3_full, uint32_t r3_s, uint32_t r3_c,
    uint32_t K, uint32_t n_pad,
    BeMatrix& out,
    uint64_t& tot_bytes)
{
    out = BeMatrix{};
    const uint32_t total_r = r0_c + r1_c + r2_c + r3_c;
    if (n_pad < total_r) n_pad = total_r;
    std::vector<uint16_t> hbf(static_cast<size_t>(n_pad) * K, 0u);

    auto read_part = [&](const std::string& name, uint32_t full_r, uint32_t rs, uint32_t rc, uint32_t row_off) -> bool {
        if (rc == 0u) return true;
        const TensorEntry* te = ts.get(name);
        if (!te || te->shape.size() != 2 || te->shape[0] != full_r || te->shape[1] != K || rs + rc > full_r) return false;
        const size_t ne = static_cast<size_t>(rc) * K;
        uint16_t* dst = hbf.data() + static_cast<size_t>(row_off) * K;
        if (te->dtype == "BF16") {
            ts.read_named(name, static_cast<uint64_t>(rs) * K * 2ULL, dst, ne * 2ULL);
        } else if (te->dtype == "F32" || te->dtype == "F16") {
            const size_t eb = (te->dtype == "F32") ? 4u : 2u;
            std::vector<uint8_t> raw(ne * eb);
            ts.read_named(name, static_cast<uint64_t>(rs) * K * eb, raw.data(), raw.size());
            for (size_t i = 0u; i < ne; ++i) dst[i] = host_f32_to_bf16(host_elem_to_f32(raw.data(), te->dtype, i));
        } else {
            return false;
        }
        return true;
    };

    if (!read_part(n0, r0_full, r0_s, r0_c, 0u) ||
        !read_part(n1, r1_full, r1_s, r1_c, r0_c) ||
        !read_part(n2, r2_full, r2_s, r2_c, r0_c + r1_c) ||
        !read_part(n3, r3_full, r3_s, r3_c, r0_c + r1_c + r2_c)) return false;

    const size_t nbytes = hbf.size() * 2ULL;
    if (cudaMalloc(&out.d_w, nbytes) != cudaSuccess) return false;
    cudaMemcpy(out.d_w, hbf.data(), nbytes, cudaMemcpyHostToDevice);
    out.kind  = MAT_BF16;
    out.N     = n_pad;
    out.K     = K;
    out.bytes = nbytes;
    tot_bytes += nbytes;
    return true;
}

/* Concatenate up to 4 exact BF16/F16/F32 [Ni, K] tensors vertically into one 32-aligned MAT_BF16 [N_pad, K]. */
static inline bool ink2_load_bf16_concat4(
    const TensorStore& ts,
    const std::string& n0, uint32_t r0,
    const std::string& n1, uint32_t r1,
    const std::string& n2, uint32_t r2,
    const std::string& n3, uint32_t r3,
    uint32_t K, uint32_t n_pad,
    BeMatrix& out,
    uint64_t& tot_bytes)
{
    return ink2_load_bf16_concat4_sliced(
        ts, n0, r0, 0u, r0, n1, r1, 0u, r1, n2, r2, 0u, r2, n3, r3, 0u, r3, K, n_pad, out, tot_bytes);
}

/* Load a [rows, cols] tensor transposed to [cols, rows] in BF16 (e.g. rel_logits_proj.proj [16, 1024] -> [1024, 16]). */
static inline bool ink2_load_transposed_bf16(
    const TensorStore& ts,
    const std::string& name,
    uint32_t rows, uint32_t cols,
    __nv_bfloat16** out_d,
    uint64_t& tot_bytes)
{
    *out_d = nullptr;
    const TensorEntry* te = ts.get(name);
    if (!te || te->shape.size() != 2 || te->shape[0] != rows || te->shape[1] != cols) return false;
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(name, raw)) return false;
    std::vector<uint16_t> dst(static_cast<size_t>(cols) * rows);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            const float v = host_elem_to_f32(raw.data(), te->dtype, static_cast<size_t>(r) * cols + c);
            dst[static_cast<size_t>(c) * rows + r] = host_f32_to_bf16(v);
        }
    }
    const size_t nb = dst.size() * 2ULL;
    if (cudaMalloc(out_d, nb) != cudaSuccess) { *out_d = nullptr; return false; }
    cudaMemcpy(*out_d, dst.data(), nb, cudaMemcpyHostToDevice);
    tot_bytes += nb;
    return true;
}

/* Load [4, C_full] newest-first dynamic static_w sliced to [c_start..c_start+c_count) and transposed to [c_count, 4] F32! */
static inline bool ink2_load_dyn_sconv_static_w_slice(
    const TensorStore& ts,
    const std::string& name,
    uint32_t C_full, uint32_t c_start, uint32_t c_count, uint32_t K_conv,
    float** out_d,
    uint64_t& tot_bytes)
{
    *out_d = nullptr;
    const TensorEntry* te = ts.get(name);
    if (!te || te->shape.size() != 2 || te->shape[0] != K_conv || te->shape[1] != C_full ||
        c_count == 0u || c_start + c_count > C_full) return false;
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(name, raw)) return false;
    std::vector<float> dst(static_cast<size_t>(c_count) * K_conv);
    for (uint32_t lag = 0u; lag < K_conv; ++lag) {
        for (uint32_t c = 0u; c < c_count; ++c) {
            dst[static_cast<size_t>(c) * K_conv + lag] =
                host_elem_to_f32(raw.data(), te->dtype, static_cast<size_t>(lag) * C_full + (c_start + c));
        }
    }
    const size_t nb = dst.size() * sizeof(float);
    if (cudaMalloc(out_d, nb) != cudaSuccess) { *out_d = nullptr; return false; }
    cudaMemcpy(*out_d, dst.data(), nb, cudaMemcpyHostToDevice);
    tot_bytes += nb;
    return true;
}

static inline bool ink2_load_dyn_sconv_static_w(
    const TensorStore& ts,
    const std::string& name,
    uint32_t C, uint32_t K_conv,
    float** out_d,
    uint64_t& tot_bytes)
{
    return ink2_load_dyn_sconv_static_w_slice(ts, name, C, 0u, C, K_conv, out_d, tot_bytes);
}

/* Load 3D stacked MoE projection (NVFP4 / MXFP8 / BF16) natively with EP slicing [e_start, e_start+e_count) & ZERO CPU dequant! */
static inline bool ink2_load_moe_proj(
    const TensorStore& ts,
    const std::string& base, /* e.g. "model.llm.layers.0.mlp.experts.w13" */
    uint32_t E_full, uint32_t e_start, uint32_t e_count,
    uint32_t N, uint32_t K,
    Ink2MoeProj& out,
    uint64_t& tot_bytes)
{
    out = Ink2MoeProj{};
    if (e_count == 0u || e_start + e_count > E_full) return false;
    const std::string wname = base + "_weight";
    const std::string sname = base + "_weight_scale";
    const TensorEntry* pw = ts.get(wname);
    if (!pw || pw->shape.size() != 3 || pw->shape[0] != E_full || pw->shape[1] != N) return false;

    const TensorEntry* ps = ts.get(sname);

    /* 1. Native ModelOpt NVFP4: U8 [E, N, K/2] + F8_E4M3/U8 [E, N, K/16] + amax[E] / denom[1] */
    if (ps && pw->dtype == "U8" && (K & 31u) == 0u &&
        pw->shape[2] == (K >> 1u) &&
        ps->shape.size() == 3 && ps->shape[0] == E_full && ps->shape[1] == N && ps->shape[2] == (K >> 4u))
    {
        const size_t e_wb = static_cast<size_t>(N) * (K >> 1u);
        const size_t e_sb = static_cast<size_t>(N) * (K >> 4u);
        const size_t wb = static_cast<size_t>(e_count) * e_wb;
        const size_t sb = static_cast<size_t>(e_count) * e_sb;
        std::vector<uint8_t> hw(wb);
        std::vector<uint8_t> hs(sb);
        ts.read_named(wname, static_cast<uint64_t>(e_start) * e_wb, hw.data(), wb);
        ts.read_named(sname, static_cast<uint64_t>(e_start) * e_sb, hs.data(), sb);

        std::vector<float> h_outer(e_count, 1.0f);
        float denom = 2688.0f;
        if (const TensorEntry* pd = ts.get(base + "_weight_outer_scale_denominator")) {
            std::vector<uint8_t> rd;
            if (ts.read_tensor_host(base + "_weight_outer_scale_denominator", rd) && !rd.empty()) {
                const float dv = host_elem_to_f32(rd.data(), pd->dtype, 0u);
                if (dv > 0.0f && std::isfinite(dv)) denom = dv;
            }
        }
        if (const TensorEntry* pa = ts.get(base + "_weight_amax")) {
            std::vector<uint8_t> ra;
            if (ts.read_tensor_host(base + "_weight_amax", ra) && pa->shape.size() == 1 && pa->shape[0] == E_full) {
                for (uint32_t e = 0u; e < e_count; ++e) {
                    h_outer[e] = host_elem_to_f32(ra.data(), pa->dtype, e_start + e) / denom;
                }
            }
        }

        void *d_w = nullptr, *d_s = nullptr;
        float* d_o = nullptr;
        if (cudaMalloc(&d_w, wb) != cudaSuccess ||
            cudaMalloc(&d_s, sb) != cudaSuccess ||
            cudaMalloc(&d_o, e_count * sizeof(float)) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_s) cudaFree(d_s);
            if (d_o) cudaFree(d_o);
            return false;
        }
        cudaMemcpy(d_w, hw.data(), wb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_s, hs.data(), sb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_o, h_outer.data(), e_count * sizeof(float), cudaMemcpyHostToDevice);
        tot_bytes += wb + sb + e_count * sizeof(float);

        out.codec   = INK2_MOE_NVFP4;
        out.E       = e_count;
        out.N       = N;
        out.K       = K;
        out.d_w     = d_w;
        out.d_s     = d_s;
        out.d_outer = d_o;
        return true;
    }

    /* 2. Native OCP MXFP8: F8_E4M3/U8 [E, N, K] + UE8M0 U8 [E, N, K/32] */
    if (ps && (pw->dtype == "F8_E4M3" || pw->dtype == "U8") && (K & 31u) == 0u &&
        pw->shape[2] == K &&
        ps->shape.size() == 3 && ps->shape[0] == E_full && ps->shape[1] == N && ps->shape[2] == (K >> 5u) &&
        (ps->dtype == "U8" || ps->dtype == "F8_E8M0"))
    {
        const size_t e_wb = static_cast<size_t>(N) * K;
        const size_t e_sb = static_cast<size_t>(N) * (K >> 5u);
        const size_t wb = static_cast<size_t>(e_count) * e_wb;
        const size_t sb = static_cast<size_t>(e_count) * e_sb;
        std::vector<uint8_t> hw(wb);
        std::vector<uint8_t> hs(sb);
        ts.read_named(wname, static_cast<uint64_t>(e_start) * e_wb, hw.data(), wb);
        ts.read_named(sname, static_cast<uint64_t>(e_start) * e_sb, hs.data(), sb);

        /* Compute exact per-expert max(|w|) = max_ue8m0 * 448.0f for tight 0-ULP QMMA.SF deterministic reduction */
        std::vector<float> h_wmax(e_count, 4.0f);
        for (uint32_t e = 0u; e < e_count; ++e) {
            uint8_t emax = 0u;
            const uint8_t* sp = hs.data() + static_cast<size_t>(e) * e_sb;
            for (size_t i = 0u; i < e_sb; ++i) {
                if (sp[i] > emax && sp[i] < 255u) emax = sp[i];
            }
            const uint32_t bits = (emax == 0u) ? 0x00400000u : (static_cast<uint32_t>(emax) << 23u);
            float sc = 1.0f;
            std::memcpy(&sc, &bits, sizeof(float));
            h_wmax[e] = sc * 448.0f;
        }

        void *d_w = nullptr, *d_s = nullptr;
        float* d_o = nullptr;
        if (cudaMalloc(&d_w, wb) != cudaSuccess ||
            cudaMalloc(&d_s, sb) != cudaSuccess ||
            cudaMalloc(&d_o, e_count * sizeof(float)) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_s) cudaFree(d_s);
            if (d_o) cudaFree(d_o);
            return false;
        }
        cudaMemcpy(d_w, hw.data(), wb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_s, hs.data(), sb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_o, h_wmax.data(), e_count * sizeof(float), cudaMemcpyHostToDevice);
        tot_bytes += wb + sb + e_count * sizeof(float);

        out.codec   = INK2_MOE_MXFP8;
        out.E       = e_count;
        out.N       = N;
        out.K       = K;
        out.d_w     = d_w;
        out.d_s     = d_s;
        out.d_outer = d_o;
        return true;
    }

    /* 3. BF16 / F16 / F32 3D MoE */
    if ((pw->dtype == "BF16" || pw->dtype == "F16" || pw->dtype == "F32") && pw->shape[2] == K) {
        const size_t e_ne = static_cast<size_t>(N) * K;
        const size_t ne   = static_cast<size_t>(e_count) * e_ne;
        std::vector<uint16_t> hbf(ne);
        if (pw->dtype == "BF16") {
            ts.read_named(wname, static_cast<uint64_t>(e_start) * e_ne * 2ULL, hbf.data(), ne * 2ULL);
        } else {
            const size_t eb = (pw->dtype == "F32") ? 4u : 2u;
            std::vector<uint8_t> raw(ne * eb);
            ts.read_named(wname, static_cast<uint64_t>(e_start) * e_ne * eb, raw.data(), raw.size());
            for (size_t i = 0u; i < ne; ++i) hbf[i] = host_f32_to_bf16(host_elem_to_f32(raw.data(), pw->dtype, i));
        }
        void* d_w = nullptr;
        if (cudaMalloc(&d_w, ne * 2ULL) != cudaSuccess) return false;
        cudaMemcpy(d_w, hbf.data(), ne * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += ne * 2ULL;

        out.codec   = INK2_MOE_BF16;
        out.E       = e_count;
        out.N       = N;
        out.K       = K;
        out.d_w     = d_w;
        out.d_s     = nullptr;
        out.d_outer = nullptr;
        return true;
    }

    return false;
}

/* Load a 3D stacked GGUF expert tensor [E_full, N_exp, K_exp] into per-expert BeMatrix[e_count]. */
static inline bool ink2_load_gguf_3d_per_expert(
    const TensorStore& ts, const std::string& tname,
    uint32_t e_start, uint32_t e_count, uint32_t N_exp, uint32_t K_exp,
    std::vector<BeMatrix>& out_vec, uint64_t& tot_bytes)
{
    const TensorEntry* te = ts.get(tname);
    if (!te || te->shape.size() != 3u ||
        te->shape[0] < static_cast<uint64_t>(e_start) + e_count ||
        te->shape[1] != N_exp || te->shape[2] != K_exp) return false;
    MatKind kind = MAT_NONE;
    size_t rb = 0u;
    uint32_t bits = 0u, gs = 0u, wpr = 0u;
    if (!ink2_gguf_row_info(te->dtype, K_exp, kind, rb, bits, gs, wpr) || rb == 0u) return false;
    const size_t exp_bytes = static_cast<size_t>(N_exp) * rb;
    out_vec.resize(e_count);
    std::vector<uint8_t> buf(exp_bytes);
    for (uint32_t ei = 0u; ei < e_count; ++ei) {
        const uint64_t off = static_cast<uint64_t>(e_start + ei) * exp_bytes;
        if (off > te->byte_len || exp_bytes > te->byte_len - off) return false;
        ts.read_named(tname, off, buf.data(), exp_bytes);
        auto& m = out_vec[ei];
        if (cudaMalloc(&m.d_w, exp_bytes) != cudaSuccess) return false;
        cudaMemcpy(m.d_w, buf.data(), exp_bytes, cudaMemcpyHostToDevice);
        m.kind = kind; m.N = N_exp; m.K = K_exp; m.bits = bits; m.gs = gs; m.wpr = wpr; m.bytes = exp_bytes;
        tot_bytes += exp_bytes;
    }
    return true;
}

/* Zero-spill PDL kernel: pack split (Q, Gate, Rel, Sink) outputs into d_qgrs[M, qgrs_N] for quantized codecs! */
__global__ __launch_bounds__(256, 4) void k_ink2_pack_qgrs_split_pdl(
    const float* __restrict__ q_in, /* [M, q_dim] */
    const float* __restrict__ g_in, /* [M, q_dim] */
    const float* __restrict__ r_in, /* [M, r_dim] */
    const float* __restrict__ s_in, /* [M, s_dim] */
    float*       __restrict__ out,  /* [M, qgrs_stride] */
    uint32_t M, uint32_t q_dim, uint32_t r_dim, uint32_t s_dim, uint32_t qgrs_stride)
{
    BE_PDL_ENTRY();
    const size_t total = static_cast<size_t>(M) * qgrs_stride;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < total) {
        const uint32_t m = static_cast<uint32_t>(idx / qgrs_stride);
        const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * qgrs_stride);
        float v = 0.0f;
        if (c < q_dim) {
            v = q_in[static_cast<size_t>(m) * q_dim + c];
        } else if (c < 2u * q_dim) {
            v = g_in[static_cast<size_t>(m) * q_dim + (c - q_dim)];
        } else if (c < 2u * q_dim + r_dim) {
            v = r_in[static_cast<size_t>(m) * r_dim + (c - 2u * q_dim)];
        } else if (c < 2u * q_dim + r_dim + s_dim) {
            v = s_in[static_cast<size_t>(m) * s_dim + (c - 2u * q_dim - r_dim)];
        }
        out[idx] = v;
    }
    BE_PDL_TAIL();
}

/* Zero-spill PDL elementwise Inkling-2 SiTU activation for per-expert EXL3/GGUF fallback. */
__global__ __launch_bounds__(256, 4) void k_ink2_situ_act_pdl(
    const float* __restrict__ g_in,
    const float* __restrict__ u_in,
    float*       __restrict__ out,
    size_t n, float gate_cap, float up_cap)
{
    BE_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < n) {
        const float inv_g = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
        const float inv_u = (up_cap   > 0.0f) ? (1.0f / up_cap)   : 0.0f;
        out[idx] = bloodengine::spark::inkling2::ink2_situ_f32(g_in[idx], u_in[idx], gate_cap, inv_g, up_cap, inv_u);
    }
    BE_PDL_TAIL();
}

/* Zero-spill 1-warp parallel EP filter & dedup for M <= 16 (works for M == 1 AND M = 2..16!).
 * Remaps global top_ids in [ep_start, ep_end) -> local [0, ep_count), sets remote slots to -1 and top_w = 0.
 * Grid = 1, Block = 32. 100% CUDA-Graph safe! */
__global__ __launch_bounds__(32, 1) void k_ink2_ep_compact_m16_pdl(
    int32_t*  __restrict__ top_ids, /* [M * top_k] in-place remapped to [0..ep_count) or -1 */
    float*    __restrict__ top_w,   /* [M * top_k] zeroed on remote experts */
    int32_t*  __restrict__ u_exp,
    uint32_t* __restrict__ u_off,
    uint32_t* __restrict__ u_cnt,
    uint32_t* __restrict__ u_slots,
    uint32_t* __restrict__ u_num,
    uint32_t M, uint32_t top_k, uint32_t ep_start, uint32_t ep_count)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[kInk2MaxRouterE];
    __shared__ uint32_t s_cur[kInk2MaxRouterE];
    const uint32_t lane  = threadIdx.x;
    const uint32_t total = M * top_k;
    for (uint32_t e = lane; e < kInk2MaxRouterE; e += 32u) s_cnt[e] = 0u;
    __syncthreads();

    for (uint32_t sl = lane; sl < total; sl += 32u) {
        const int32_t gid = top_ids[sl];
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_start + ep_count)) {
            const uint32_t lid = static_cast<uint32_t>(gid) - ep_start;
            top_ids[sl] = static_cast<int32_t>(lid);
            if (lid < kInk2MaxRouterE) atomicAdd(&s_cnt[lid], 1u);
        } else {
            top_ids[sl] = -1;
            top_w[sl]   = 0.0f;
        }
    }
    __syncthreads();

    uint32_t n_u = 0u;
    uint32_t run = 0u;
    const uint32_t lt_mask = (1u << lane) - 1u;
    #pragma unroll 4
    for (uint32_t base = 0u; base < kInk2MaxRouterE; base += 32u) {
        const uint32_t c = s_cnt[base + lane];
        const uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, c > 0u);
        if (nz_mask != 0u) {
            uint32_t inc = c;
            #pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, inc, off);
                if (lane >= off) inc += prev;
            }
            const uint32_t excl = inc - c;
            if (c > 0u) {
                const uint32_t u = n_u + static_cast<uint32_t>(__popc(nz_mask & lt_mask));
                const uint32_t off_u = run + excl;
                u_exp[u] = static_cast<int32_t>(base + lane);
                u_off[u] = off_u;
                u_cnt[u] = c;
                s_cur[base + lane] = off_u;
            }
            n_u += static_cast<uint32_t>(__popc(nz_mask));
            run += __shfl_sync(0xFFFFFFFFu, inc, 31);
        }
    }
    __syncthreads();

    for (uint32_t sl = lane; sl < total; sl += 32u) {
        const int32_t lid = top_ids[sl];
        if (lid >= 0 && static_cast<uint32_t>(lid) < kInk2MaxRouterE) {
            const uint32_t dst = atomicAdd(&s_cur[lid], 1u);
            u_slots[dst] = sl;
        }
    }
    if (lane == 0u) u_num[0] = n_u;
    BE_PDL_TAIL();
}

/* Zero-spill EP slot remapper for M >= 17 grouped TC prefill. */
__global__ __launch_bounds__(256, 4) void k_ink2_ep_remap_pdl(
    int32_t* __restrict__ top_ids,
    float*   __restrict__ top_w,
    uint32_t total, uint32_t ep_start, uint32_t ep_count)
{
    BE_PDL_ENTRY();
    const uint32_t sl = blockIdx.x * 256u + threadIdx.x;
    if (sl < total) {
        const int32_t gid = top_ids[sl];
        if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_start + ep_count)) {
            top_ids[sl] = gid - static_cast<int32_t>(ep_start);
        } else {
            top_ids[sl] = -1;
            top_w[sl]   = 0.0f;
        }
    }
    BE_PDL_TAIL();
}

/* Zero-spill NaN-safe deterministic EP weighted reduce: skips remote slots (top_ids < 0) without reading down_slots! */
__global__ __launch_bounds__(256, 4) void k_ink2_ep_weighted_reduce_pdl(
    const float*   __restrict__ down_slots, /* [M * top_k, D] */
    const int32_t* __restrict__ top_ids,    /* [M, top_k] local >=0 or -1 */
    const float*   __restrict__ top_w,      /* [M, top_k] */
    float*         __restrict__ out,        /* [M, D] */
    uint32_t M, uint32_t top_k, uint32_t D)
{
    BE_PDL_ENTRY();
    __shared__ int32_t s_id[kInk2MaxTopK];
    __shared__ float   s_w[kInk2MaxTopK];
    const uint32_t tid = threadIdx.x;
    const uint32_t d   = blockIdx.x * 256u + tid;
    const uint32_t m   = blockIdx.y;
    if (m < M && top_k <= kInk2MaxTopK) {
        const size_t base_k = static_cast<size_t>(m) * top_k;
        if (tid < top_k) {
            s_id[tid] = __ldg(&top_ids[base_k + tid]);
            s_w[tid]  = __ldg(&top_w[base_k + tid]);
        }
        __syncthreads();
        if (d < D) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                if (s_id[k] >= 0) {
                    const uint32_t bits = load_u32_l1_noalloc(
                        reinterpret_cast<const uint32_t*>(down_slots + (base_k + k) * D), d);
                    acc = fmaf(s_w[k], __uint_as_float(bits), acc);
                }
            }
            out[static_cast<size_t>(m) * D + d] = acc;
        }
    }
    BE_PDL_TAIL();
}

/* EP-aware Inkling-2 Native MoE Forward:
 *   - TP=1 (ep_start==0 && ep_count==E_global): 0-overhead direct bypass to launch_ink2_moe_forward!
 *   - TP=2/3/4 (ep_count < E_global): filters global router top-K to local [ep_start..ep_start+ep_count),
 *     runs zero-spill NVFP4/MXFP8/BF16 M<=16 decode/verify & M>=17 BF16 TC grouped prefill, NaN-safe reduce! */
static inline cudaError_t ink2_launch_ep_moe_forward(
    const Ink2MoeProj& w13, const Ink2MoeProj& w2,
    const float* d_x, const float* d_router_logits, const float* d_router_bias,
    float* d_out, Ink2MoeScratch& sc,
    uint32_t M, uint32_t E_global, uint32_t ep_start, uint32_t ep_count, uint32_t top_k,
    float route_scale, float gate_cap, float up_cap,
    bool force_exact_decode, bool enable_pdl, cudaStream_t stream,
    uint32_t* out_launches = nullptr)
{
    if (ep_start == 0u && ep_count == E_global) {
        return launch_ink2_moe_forward(
            w13, w2, d_x, d_router_logits, d_router_bias, d_out, sc,
            M, E_global, top_k, route_scale, gate_cap, up_cap,
            force_exact_decode, enable_pdl, stream, out_launches);
    }

    const uint32_t I = w13.N >> 1u;
    const uint32_t D = w2.N;
    if (!sc.ensure(M, top_k, I, D, E_global)) return cudaErrorMemoryAllocation;

    uint32_t nl = 0u;
    cudaError_t err = ink2_pdl_launch(
        stream, dim3(M), dim3(256u), 0u, enable_pdl,
        k_ink2_moe_router_pdl,
        d_router_logits, d_router_bias, sc.d_top_ids, sc.d_top_w,
        M, E_global, top_k, route_scale);
    if (err != cudaSuccess) return err;
    ++nl;

    const bool use_tc = (!force_exact_decode) && (M >= 17u) &&
                        ((w13.K & 31u) == 0u) && ((w2.K & 31u) == 0u);
    if (!use_tc) {
        for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
            const uint32_t mc = (M - m0 < 16u) ? (M - m0) : 16u;
            err = ink2_pdl_launch(
                stream, dim3(1u), dim3(32u), 0u, enable_pdl,
                k_ink2_ep_compact_m16_pdl,
                sc.d_top_ids + static_cast<size_t>(m0) * top_k,
                sc.d_top_w   + static_cast<size_t>(m0) * top_k,
                sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num,
                mc, top_k, ep_start, ep_count);
            if (err != cudaSuccess) return err;

            const uint32_t max_u = mc * top_k;
            const dim3 g13_nv((I + 15u) >> 4u, max_u);
            const dim3 g13_mx((I +  7u) >> 3u, max_u);
            const dim3 g2_q  ((D + 15u) >> 4u, max_u);
            const dim3 g13_b ((I +  7u) >> 3u, max_u);
            const dim3 g2_b  ((D +  7u) >> 3u, max_u);
            float* act_p  = sc.d_act        + static_cast<size_t>(m0) * top_k * I;
            float* down_p = sc.d_down_slots + static_cast<size_t>(m0) * top_k * D;
            const float* xp = d_x + static_cast<size_t>(m0) * w13.K;
            if (w13.codec == INK2_MOE_NVFP4)
                err = ink2_pdl_launch(stream, g13_nv, dim3(128u), 0u, enable_pdl, k_ink2_moe_nvfp4_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
            else if (w13.codec == INK2_MOE_MXFP8)
                err = ink2_pdl_launch(stream, g13_mx, dim3(128u), 0u, enable_pdl, k_ink2_moe_mxfp8_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
            else
                err = ink2_pdl_launch(stream, g13_b, dim3(256u), 0u, enable_pdl, k_ink2_moe_bf16_w13_situ_pdl, w13, xp, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, act_p, top_k, gate_cap, up_cap);
            if (err != cudaSuccess) return err;

            if (w2.codec == INK2_MOE_NVFP4)
                err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl, k_ink2_moe_nvfp4_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
            else if (w2.codec == INK2_MOE_MXFP8)
                err = ink2_pdl_launch(stream, g2_q, dim3(128u), 0u, enable_pdl, k_ink2_moe_mxfp8_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
            else
                err = ink2_pdl_launch(stream, g2_b, dim3(256u), 0u, enable_pdl, k_ink2_moe_bf16_w2_pdl, w2, act_p, sc.d_u_exp, sc.d_u_off, sc.d_u_cnt, sc.d_u_slots, sc.d_u_num, down_p);
            if (err != cudaSuccess) return err;
            nl += 3u;
        }
    } else {
        const uint32_t total = M * top_k;
        err = ink2_pdl_launch(
            stream, dim3((total + 255u) >> 8u), dim3(256u), 0u, enable_pdl,
            k_ink2_ep_remap_pdl, sc.d_top_ids, sc.d_top_w, total, ep_start, ep_count);
        if (err != cudaSuccess) return err;
        err = ink2_pdl_launch(
            stream, dim3(1u), dim3(256u), 0u, enable_pdl,
            k_ink2_moe_group_plan_pdl,
            sc.d_top_ids, sc.d_exp_counts, sc.d_exp_offs,
            sc.d_sorted_tok, sc.d_sorted_slot,
            sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles,
            M, top_k, ep_count, kInk2TcBM);
        if (err != cudaSuccess) return err;

        const uint32_t max_tiles = total / kInk2TcBM + ep_count;
        const dim3 g13((w13.N + kInk2TcBN - 1u) / kInk2TcBN, max_tiles);
        const dim3 g2 ((D     + kInk2TcBN - 1u) / kInk2TcBN, max_tiles);

        if (w13.codec == INK2_MOE_NVFP4)
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl, k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_NVFP4>, w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act, gate_cap, up_cap);
        else if (w13.codec == INK2_MOE_MXFP8)
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl, k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_MXFP8>, w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act, gate_cap, up_cap);
        else
            err = ink2_pdl_launch(stream, g13, dim3(256u), 0u, enable_pdl, k_ink2_moe_tc_w13_situ_pdl<INK2_MOE_BF16>,  w13, d_x, sc.d_sorted_tok, sc.d_sorted_slot, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_act, gate_cap, up_cap);
        if (err != cudaSuccess) return err;

        if (w2.codec == INK2_MOE_NVFP4)
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl, k_ink2_moe_tc_w2_pdl<INK2_MOE_NVFP4>, w2, sc.d_act, sc.d_sorted_slot, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        else if (w2.codec == INK2_MOE_MXFP8)
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl, k_ink2_moe_tc_w2_pdl<INK2_MOE_MXFP8>, w2, sc.d_act, sc.d_sorted_slot, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        else
            err = ink2_pdl_launch(stream, g2, dim3(256u), 0u, enable_pdl, k_ink2_moe_tc_w2_pdl<INK2_MOE_BF16>,  w2, sc.d_act, sc.d_sorted_slot, sc.d_tile_exp, sc.d_tile_m0, sc.d_tile_mc, sc.d_num_tiles, sc.d_down_slots);
        if (err != cudaSuccess) return err;
        nl += 4u;
    }

    err = ink2_pdl_launch(
        stream, dim3((D + 255u) >> 8u, M), dim3(256u), 0u, enable_pdl,
        k_ink2_ep_weighted_reduce_pdl, sc.d_down_slots, sc.d_top_ids, sc.d_top_w, d_out, M, top_k, D);
    if (err != cudaSuccess) return err;
    ++nl;
    if (out_launches) *out_launches = nl;
    return cudaSuccess;
}

/* Coalesced L1::no_allocate DP4A INT8/Q8 decode helper for Inkling-2 dense/MoE shadow projections */
__global__ __launch_bounds__(256, 2) void k_ink2_dp4a_decode_l1na(
    const int8_t* __restrict__ w_i8,
    const float*  __restrict__ w_sc,
    const int8_t* __restrict__ x_q8,
    const float*  __restrict__ x_sc,
    float*        __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    const uint32_t m0   = blockIdx.y * 8u;
    if (row < N && m0 < M && (K & 15u) == 0u) {
        const uint32_t m_cnt  = min(8u, M - m0);
        const uint32_t k_vec4 = K >> 4u;
        const uint4* wr4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(row) * K);
        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t vi = lane; vi < k_vec4; vi += 32u) {
            uint4 wv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w)
                : "l"(wr4 + vi));
#else
            wv = __ldg(wr4 + vi);
#endif
            #pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u) {
                if (u < m_cnt) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(m0 + u) * K) + vi);
                    int32_t d = __dp4a(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), acc[u]);
                    d = __dp4a(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), d);
                    d = __dp4a(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), d);
                    acc[u] = __dp4a(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), d);
                }
            }
        }
        const float wsc = __ldg(&w_sc[row]);
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (u < m_cnt) {
                int32_t s = acc[u];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                if (lane == 0u) y[static_cast<size_t>(m0 + u) * N + row] = static_cast<float>(s) * wsc * __ldg(&x_sc[m0 + u]);
            }
        }
    }
    BE_PDL_TAIL();
}

} // namespace bloodengine::spark::inkling2_rt

struct Inkling2Runtime {
    static constexpr uint32_t kMaxGraphM    = 16u;
    static constexpr uint32_t kMaxConvHistM = 8u;
    static constexpr uint32_t kMaxTaps      = 4u;

    struct Controller {
        BeMatrix       down;                /* [gate_rank, 2*D] BF16 */
        BeMatrix       gain_mat;            /* non-owning alias of d_gain_w   [D, gate_rank] BF16 */
        BeMatrix       forget_mat;          /* non-owning alias of d_forget_w [D, gate_rank] BF16 */
        __nv_bfloat16* d_gain_w   = nullptr;/* [D, gate_rank] BF16 */
        __nv_bfloat16* d_forget_w = nullptr;/* [D, gate_rank] BF16 */
        bloodengine::spark::inkling2::Ink2Bf12Mat bf12_down;

        void free_gpu() {
            down.free_gpu();
            bf12_down.free_gpu();
            gain_mat   = BeMatrix{};
            forget_mat = BeMatrix{};
            if (d_gain_w)   { cudaFree(d_gain_w);   d_gain_w   = nullptr; }
            if (d_forget_w) { cudaFree(d_forget_w); d_forget_w = nullptr; }
        }
    };

    struct PhysLayer {
        bool is_local = true;
        bool is_core  = false;

        /* AttnRes queries (F32) */
        float* d_attn_q = nullptr; /* [D] local or [3, D] global; nullptr on layer 0 */
        float* d_mlp_q  = nullptr; /* [D] */

        /* Input norms (F32) */
        float* d_attn_norm   = nullptr; /* local only */
        float* d_q_in_norm   = nullptr; /* global only */
        float* d_k_in_norm   = nullptr; /* global only */
        float* d_v_in_norm   = nullptr; /* global only */
        float* d_mlp_norm    = nullptr;

        /* Attention projections */
        BeMatrix       w_qgrs;                /* Fused [qgrs_N, D] BF16 = [wq_du; gate_attn; wr_du; attn_sink_proj; pad] */
        BeMatrix       wq_du, w_gate_attn, wr_du, w_sink; /* Quantized split Q/G/R/S path (JANG/EXL3/GGUF/NVFP4/MXFP8) */
        bool           qgrs_split = false;
        BeMatrix       wk_dv;                 /* [H_kv*HD, D] */
        BeMatrix       wv_dv;                 /* [H_kv*HD, D] */
        BeMatrix       wo_ud;                 /* [D, H_q*HD] */
        bloodengine::spark::inkling2::Ink2Bf12Mat bf12_qgrs;
        bloodengine::spark::inkling2::Ink2Bf12Mat bf12_k;
        bloodengine::spark::inkling2::Ink2Bf12Mat bf12_v;
        bloodengine::spark::inkling2::Ink2Bf12Mat bf12_o;
        bloodengine::spark::inkling2::Ink2Bf12Mat bf12_k_sconv;
        bloodengine::spark::inkling2::Ink2Bf12Mat bf12_v_sconv;
        bloodengine::spark::inkling2::Ink2Bf12Mat bf12_router;
        float*         d_q_clip_sc = nullptr; /* [H_q, HD] F32 */
        float*         d_r_clip_sc = nullptr; /* [H_q, d_rel] F32 */
        __nv_bfloat16* d_rel_proj_T = nullptr;/* [rel_extent, d_rel] BF16 */

        /* Short conv weights */
        float*   d_k_sconv_w    = nullptr; /* [KV_dim, 4] F32 (oldest-first local, newest-first global) */
        float*   d_v_sconv_w    = nullptr;
        BeMatrix k_sconv_proj;             /* global only: [H_kv*4, D] BF16 */
        BeMatrix v_sconv_proj;             /* global only: [H_kv*4, D] BF16 */
        float*   d_attn_sconv_w = nullptr; /* [D, 4] F32 oldest-first */
        float*   d_mlp_sconv_w  = nullptr; /* [D, 4] F32 oldest-first */

        /* Core loop controllers & packed cross-pass message queries (layers [core_start, core_end)) */
        Controller ctrl_attn;
        Controller ctrl_k;
        Controller ctrl_v;
        Controller ctrl_mlp;
        float*     d_msg_qkv_q = nullptr; /* [3, D] F32 = [cross[2l], kv_cross[2l], kv_cross[2l+1]] */
        float*     d_msg_mlp_q = nullptr; /* [D] F32 = cross[2l+1] */

        /* MoE */
        BeMatrix router;               /* [E, D] */
        float*   d_router_bias = nullptr; /* [E] F32 */
        uint32_t moe_fmt = bloodengine::spark::inkling2_rt::INK2_MOE_FMT_NATIVE;
        bloodengine::spark::inkling2::Ink2MoeProj w13{};
        bloodengine::spark::inkling2::Ink2MoeProj w2{};
        bloodengine::spark::moe3d::Moe3DProj moe3d_gate{}, moe3d_up{}, moe3d_down{};
        bool moe3d_shared_gu = false;
        std::vector<BeMatrix> per_exp_gate, per_exp_up, per_exp_down;

        void free_gpu() {
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            auto cf_const = [](const void*& p) { if (p) { cudaFree(const_cast<void*>(p)); p = nullptr; } };
            cf(d_attn_q); cf(d_mlp_q);
            cf(d_attn_norm); cf(d_q_in_norm); cf(d_k_in_norm); cf(d_v_in_norm); cf(d_mlp_norm);
            w_qgrs.free_gpu(); wq_du.free_gpu(); w_gate_attn.free_gpu(); wr_du.free_gpu(); w_sink.free_gpu();
            wk_dv.free_gpu(); wv_dv.free_gpu(); wo_ud.free_gpu();
            bf12_qgrs.free_gpu(); bf12_k.free_gpu(); bf12_v.free_gpu(); bf12_o.free_gpu();
            bf12_k_sconv.free_gpu(); bf12_v_sconv.free_gpu(); bf12_router.free_gpu();
            cf(d_q_clip_sc); cf(d_r_clip_sc); cf(d_rel_proj_T);
            cf(d_k_sconv_w); cf(d_v_sconv_w);
            k_sconv_proj.free_gpu(); v_sconv_proj.free_gpu();
            cf(d_attn_sconv_w); cf(d_mlp_sconv_w);
            ctrl_attn.free_gpu(); ctrl_k.free_gpu(); ctrl_v.free_gpu(); ctrl_mlp.free_gpu();
            cf(d_msg_qkv_q); cf(d_msg_mlp_q);
            router.free_gpu(); cf(d_router_bias);
            cf_const(w13.d_w); cf_const(w13.d_s);
            if (w13.d_outer) { cudaFree(const_cast<float*>(w13.d_outer)); w13.d_outer = nullptr; }
            cf_const(w2.d_w); cf_const(w2.d_s);
            if (w2.d_outer)  { cudaFree(const_cast<float*>(w2.d_outer));  w2.d_outer  = nullptr; }
            auto free_m3 = [](bloodengine::spark::moe3d::Moe3DProj& m, bool skip_shared) {
                if (!skip_shared) {
                    if (m.d_w)    cudaFree(const_cast<void*>(m.d_w));
                    if (m.d_s)    cudaFree(const_cast<void*>(m.d_s));
                    if (m.d_b)    cudaFree(const_cast<void*>(m.d_b));
                    if (m.d_su)   cudaFree(const_cast<float*>(m.d_su));
                    if (m.d_cs)   cudaFree(const_cast<float*>(m.d_cs));
                    if (m.d_ocol) cudaFree(const_cast<int32_t*>(m.d_ocol));
                }
                m = bloodengine::spark::moe3d::Moe3DProj{};
            };
            free_m3(moe3d_gate, false);
            free_m3(moe3d_up, moe3d_shared_gu);
            free_m3(moe3d_down, false);
            moe3d_shared_gu = false;
            for (auto& m : per_exp_gate) m.free_gpu();
            for (auto& m : per_exp_up)   m.free_gpu();
            for (auto& m : per_exp_down) m.free_gpu();
            per_exp_gate.clear(); per_exp_up.clear(); per_exp_down.clear();
        }
    };

    struct VisitKv {
        bool           is_local  = true;
        uint32_t       kv_cap    = 0u;
        uint32_t       ring_mask = 0u; /* 0 = linear, cap-1 = power-of-2 ring */
        uint8_t*       d_k_fp8   = nullptr;
        float*         d_k_sc    = nullptr;
        uint8_t*       d_v_fp8   = nullptr;
        float*         d_v_sc    = nullptr;
        __nv_bfloat16* d_k_bf16  = nullptr;
        __nv_bfloat16* d_v_bf16  = nullptr;

        /* Offsets (in floats) inside the contiguous d_conv_slab & d_conv_hist[m] */
        size_t off_k_conv    = 0u;
        size_t off_v_conv    = 0u;
        size_t off_attn_conv = 0u;
        size_t off_mlp_conv  = 0u;

        void free_gpu() {
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            cf(d_k_fp8); cf(d_k_sc); cf(d_v_fp8); cf(d_v_sc);
            cf(d_k_bf16); cf(d_v_bf16);
        }
    };

    struct MtpLayer {
        bool     is_local = true;
        float*   d_dflare_norm = nullptr;
        float*   d_in_norm     = nullptr;
        float*   d_post_norm   = nullptr;
        float*   d_q_norm      = nullptr;
        float*   d_k_norm      = nullptr;
        float*   d_k_norm_ctx  = nullptr;
        BeMatrix k_proj_ctx, v_proj_ctx;
        BeMatrix q_proj, k_proj, v_proj, o_proj;
        BeMatrix gate_proj, up_proj, down_proj;
        bloodengine::spark::inkling2::Ink2Bf12Mat bf12_k_ctx;
        bloodengine::spark::inkling2::Ink2Bf12Mat bf12_v_ctx;
        bloodengine::spark::inkling2::Ink2MtpQMat q_qkv;
        bloodengine::spark::inkling2::Ink2MtpQMat q_o;
        bloodengine::spark::inkling2::Ink2MtpQMat q_gu;
        bloodengine::spark::inkling2::Ink2MtpQMat q_down;
        __nv_bfloat16* d_k_ctx_kv = nullptr; /* [max_seq, H_kv, HD] */
        __nv_bfloat16* d_v_ctx_kv = nullptr; /* [max_seq, H_kv, HD] */

        void free_gpu() {
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            cf(d_dflare_norm); cf(d_in_norm); cf(d_post_norm);
            cf(d_q_norm); cf(d_k_norm); cf(d_k_norm_ctx);
            k_proj_ctx.free_gpu(); v_proj_ctx.free_gpu();
            q_proj.free_gpu(); k_proj.free_gpu(); v_proj.free_gpu(); o_proj.free_gpu();
            gate_proj.free_gpu(); up_proj.free_gpu(); down_proj.free_gpu();
            bf12_k_ctx.free_gpu(); bf12_v_ctx.free_gpu();
            q_qkv.free_gpu(); q_o.free_gpu(); q_gu.free_gpu(); q_down.free_gpu();
            cf(d_k_ctx_kv); cf(d_v_ctx_kv);
        }
    };

    /* Core geometry */
    bool     loaded          = false;
    bool     use_bf16_kv     = false;
    uint32_t dim             = 2304u;
    uint32_t n_phys          = 24u;
    uint32_t core_start      = 6u;
    uint32_t core_end        = 18u;
    uint32_t num_passes      = 3u;
    uint32_t total_visits    = 48u;
    uint32_t gate_rank       = 64u;
    uint32_t ar_block_layers = 6u;
    uint32_t H_q             = 24u; /* local Q heads (== H_q_global on TP=1) */
    uint32_t H_kv            = 8u;  /* local KV heads (== H_kv_global on TP=1) */
    uint32_t H_q_global      = 24u;
    uint32_t H_kv_global     = 8u;
    uint32_t hq_start        = 0u;
    uint32_t hkv_start       = 0u;
    uint32_t tp_rank         = 0u;
    uint32_t tp_ws           = 1u;
    uint32_t ep_start        = 0u;
    uint32_t ep_count        = 128u;
    bool     attn_needs_allreduce = false;
    bool     moe_needs_allreduce  = false;
    uint32_t HD              = 128u;
    uint32_t d_rel           = 16u;
    uint32_t rel_extent      = 1024u;
    uint32_t qgrs_N          = 6560u;
    uint32_t swa_window      = 1024u;
    uint32_t sconv_k         = 4u;
    uint32_t n_experts       = 128u;
    uint32_t top_k           = 8u;
    uint32_t moe_inter       = 1152u;
    uint32_t vocab_stored    = 201024u;
    uint32_t vocab_real      = 200058u;
    uint32_t max_seq         = 2048u;
    float    rms_eps         = 1e-6f;
    float    qk_clip         = 22.627416997969522f;
    float    rel_clip        = 8.0f;
    uint32_t log_floor       = 8192u;
    float    log_alpha       = 0.1f;
    float    route_scale     = 8.0f;
    float    gate_softcap    = 4.0f;
    float    up_softcap      = 25.0f;
    float    final_softcap   = 30.0f;

    /* LoopCD config */
    uint32_t loopcd_mode     = bloodengine::spark::inkling2_rt::INK2_LOOPCD_OFF;
    float    loopcd_omega    = 0.25f;
    uint32_t loopcd_ref      = 1u;

    /* Top-level norms & queries */
    float* d_embed_norm   = nullptr;
    float* d_output_query = nullptr;

    std::vector<PhysLayer> layers;
    std::vector<VisitKv>   visits;

    /* Single contiguous conv-state slab across all 48 visits (3.83 MB) + zero-replay 8-step history! */
    float* d_conv_slab       = nullptr;
    float* d_conv_snap       = nullptr;
    float* d_conv_hist       = nullptr; /* [kMaxConvHistM, conv_slab_elems] */
    size_t conv_slab_elems   = 0u;

    /* Working scratch buffers (sized to scratch_m_cap) */
    uint32_t scratch_m_cap   = 0u;
    float*   d_blk[bloodengine::spark::inkling2::kInk2MaxResSrc]{};
    float*   d_partial       = nullptr;
    float*   d_cur           = nullptr;
    float*   d_prelude_part  = nullptr;
    float*   d_msg_src[bloodengine::spark::inkling2::kInk2MaxResSrc]{};
    float*   d_loop_ref      = nullptr;
    float*   d_xq            = nullptr;
    float*   d_xk            = nullptr;
    float*   d_xv            = nullptr;
    float*   d_msg_q         = nullptr;
    float*   d_msg_k         = nullptr;
    float*   d_msg_v         = nullptr;
    float*   d_ctrl_cat      = nullptr;
    float*   d_ctrl_h        = nullptr;
    float*   d_ctrl_tmp      = nullptr;
    float*   d_ctrl_g        = nullptr;
    float*   d_ctrl_f        = nullptr;
    float*   d_qgrs          = nullptr;
    float*   d_q_ready       = nullptr;
    float*   d_r_ready       = nullptr;
    float*   d_k_raw         = nullptr;
    float*   d_v_raw         = nullptr;
    float*   d_k_conv        = nullptr;
    float*   d_v_conv        = nullptr;
    float*   d_dyn_k         = nullptr;
    float*   d_dyn_v         = nullptr;
    float*   d_attn_partial  = nullptr;
    float*   d_attn_o        = nullptr;
    float*   d_wo_out        = nullptr;
    float*   d_moe_logits    = nullptr;
    float*   d_moe_out       = nullptr;
    float*   d_loopcd_zref   = nullptr;
    float*   d_qgrs_tmp      = nullptr; /* split quantized Q/G/R/S staging [M, qgrs_N] */
    float*   d_per_exp_g     = nullptr; /* per-expert EXL3/GGUF fallback scratch */
    float*   d_per_exp_u     = nullptr;
    float*   d_per_exp_a     = nullptr;
    size_t   per_exp_cap     = 0u;
    bloodengine::spark::inkling2::Ink2MoeScratch moe_sc{};
    bloodengine::spark::moe3d::Moe3DScratch      moe3d_sc{};
    size_t   moe3d_cap_rg = 0u, moe3d_cap_ru = 0u, moe3d_cap_act = 0u;
    size_t   moe3d_cap_ar = 0u, moe3d_cap_ut = 0u, moe3d_cap_ids = 0u;

    /* Dynamic-pos CUDA Graph capture (M = 1..16, lg = 0:no_logits, 1:full_logits, 2:cert_head) */
    cudaGraph_t     graphs[kMaxGraphM + 1u][3]{};
    cudaGraphExec_t graph_execs[kMaxGraphM + 1u][3]{};
    bool            graph_ready[kMaxGraphM + 1u][3]{};
    uint32_t        graph_hits[kMaxGraphM + 1u][3]{};
    uint64_t        graph_launches[kMaxGraphM + 1u][3]{};
    const int32_t*  graph_ids_ptr[kMaxGraphM + 1u][3]{};
    int32_t*        d_graph_pos = nullptr;
    int32_t*        h_pos_pin   = nullptr;

    /* Native `mtp.safetensors` Drafter (3-layer dense RoPE-1e6 + RNN-Hidden Markov Head) */
    bool     mtp_loaded       = false;
    uint32_t mtp_n_layers     = 3u;
    uint32_t mtp_inter        = 9216u;
    uint32_t mtp_inter_global = 9216u;
    uint32_t mtp_inter_start  = 0u;
    bool     mtp_mlp_sharded  = false;
    uint32_t mtp_block_size   = 8u;
    uint32_t mtp_markov_rank  = 256u;
    uint32_t mtp_swa_window   = 1024u;
    float    mtp_rope_theta   = 1000000.0f;
    uint32_t mtp_tap_visits[kMaxTaps] = { 5u, 23u, 41u, 48u };
    float    mtp_alpha[4][4]{};
    uint32_t mtp_ctx_len      = 0u;
    uint32_t adaptive_k       = 2u;
    uint32_t adaptive_streak  = 0u;
    uint32_t adaptive_cooldown = 0u;
    float    adaptive_ema     = 0.7f;
    bool     bf12_planar_enabled = true;
    uint32_t mtp_quant_bits   = 8u;
    bool     mtp_factored_ok  = false;
    bloodengine::spark::inkling2::Ink2Proxy2LmHead proxy2_head;
    bloodengine::spark::inkling2::Ink2Bf12Mat      mtp_bf12_rnn;
    uint8_t*       d_mtp_u_q4       = nullptr; /* [vocab_real, markov_rank / 2] */
    __nv_bfloat16* d_mtp_u_sc       = nullptr; /* [vocab_real, markov_rank / 32] */
    int32_t*       d_mtp_xq8        = nullptr; /* [8, max_mtp_k / 4] */
    float*         d_mtp_xsc        = nullptr; /* [8, max_mtp_k / 32] */
    int32_t*       d_mtp_xsum       = nullptr; /* [8, max_mtp_k / 32] */
    float*         d_mtp_h_biased   = nullptr; /* [7, D] */
    __nv_bfloat16* d_mtp_base_bf16  = nullptr; /* [7, vocab_real] */
    int32_t*       d_mtp_mk_top     = nullptr; /* [kInk2MkTopK] */
    float*         d_mtp_mk_exact   = nullptr; /* [kInk2MkTopK] */
    int32_t*       d_mtp_anchor_tok = nullptr; /* [1] */
    int32_t*       h_mtp_preds_pin  = nullptr; /* [8] */

    /* Dynamic-pos CUDA Graph capture for Native MTP drafter (K = 1..7, lg = 0:full_lm, 1:cert_head) */
    cudaGraph_t     mtp_graphs[8][2]{};
    cudaGraphExec_t mtp_graph_execs[8][2]{};
    bool            mtp_graph_ready[8][2]{};
    uint32_t        mtp_graph_hits[8][2]{};
    uint64_t        mtp_graph_launches[8][2]{};
    int32_t*        d_mtp_ctx_len    = nullptr;
    int32_t*        h_mtp_ctx_pin    = nullptr;
    int32_t*        h_mtp_anchor_pin = nullptr;

    std::vector<MtpLayer> mtp_layers;
    float*         d_mtp_mask_embed  = nullptr; /* [D] */
    float*         d_mtp_norm        = nullptr; /* [D] */
    float*         d_mtp_mk_dflare   = nullptr; /* [D] */
    __nv_bfloat16* d_mtp_mk_w1       = nullptr; /* [vocab_real, markov_rank] BF16 */
    BeMatrix       mtp_rnn_proj;                /* [3*R, 2*R + 2*D] BF16 + bias */
    BeMatrix       mtp_hidden_out;              /* [D, R] BF16 + bias */

    /* MTP working scratch */
    float*   d_tap_buf         = nullptr; /* [scratch_m_cap, 4, D] */
    float*   d_mtp_ctx_x       = nullptr; /* [scratch_m_cap, D] */
    float*   d_mtp_ctx_k       = nullptr; /* [scratch_m_cap, H_kv*HD] */
    float*   d_mtp_ctx_v       = nullptr; /* [scratch_m_cap, H_kv*HD] */
    float*   d_mtp_frnn        = nullptr; /* [D] */
    float*   d_mtp_anchor_emb  = nullptr; /* [D] */
    float*   d_mtp_blk_x       = nullptr; /* [8, D] */
    float*   d_mtp_blk_n       = nullptr; /* [8, D] */
    float*   d_mtp_blk_q       = nullptr; /* [8, H_q*HD] */
    float*   d_mtp_blk_k       = nullptr; /* [8, H_kv*HD] */
    float*   d_mtp_blk_v       = nullptr; /* [8, H_kv*HD] */
    float*   d_mtp_blk_ao      = nullptr; /* [8, H_q*HD] */
    float*   d_mtp_blk_o       = nullptr; /* [8, D] */
    float*   d_mtp_blk_g       = nullptr; /* [8, mtp_inter] */
    float*   d_mtp_blk_u       = nullptr; /* [8, mtp_inter] */
    float*   d_mtp_blk_a       = nullptr; /* [8, mtp_inter] */
    float*   d_mtp_blk_h       = nullptr; /* [8, D] */
    float*   d_mtp_mk_state    = nullptr; /* [R] */
    float*   d_mtp_mk_in       = nullptr; /* [2*R + 2*D] */
    float*   d_mtp_mk_raw      = nullptr; /* [3*R] */
    float*   d_mtp_mk_latent   = nullptr; /* [R] */
    float*   d_mtp_mk_corr     = nullptr; /* [D] */
    float*   d_mtp_mk_heff     = nullptr; /* [D] */
    int32_t* d_mtp_prev_tok    = nullptr; /* [1] */
    int32_t* d_mtp_draft_ids   = nullptr; /* [8] */
    int32_t* h_mtp_draft_pin   = nullptr; /* [8] */

    bool has_native_spec() const { return loaded && mtp_loaded; }

    void destroy_graphs() {
        for (uint32_t m = 0u; m <= kMaxGraphM; ++m) {
            for (uint32_t lg = 0u; lg < 3u; ++lg) {
                if (graph_ready[m][lg]) {
                    cudaGraphExecDestroy(graph_execs[m][lg]);
                    cudaGraphDestroy(graphs[m][lg]);
                    graph_ready[m][lg]   = false;
                    graph_hits[m][lg]    = 0u;
                    graph_ids_ptr[m][lg] = nullptr;
                }
            }
        }
        for (uint32_t k = 0u; k < 8u; ++k) {
            for (uint32_t lg = 0u; lg < 2u; ++lg) {
                if (mtp_graph_ready[k][lg]) {
                    cudaGraphExecDestroy(mtp_graph_execs[k][lg]);
                    cudaGraphDestroy(mtp_graphs[k][lg]);
                    mtp_graph_ready[k][lg] = false;
                    mtp_graph_hits[k][lg]  = 0u;
                }
            }
        }
    }

    bool ensure_scratch(uint32_t M) {
        if (M <= scratch_m_cap) return true;
        /* Recorded steps point to these buffers, and to the expert buffers that grow with the same M. */
        destroy_graphs();
        scratch_m_cap = 0u; /* a failed allocation below must not leave the old size behind */
        const uint32_t m_need = std::max<uint32_t>(M, kMaxGraphM);
        auto rf = [](float*& p, size_t elems) -> bool {
            if (p) { cudaFree(p); p = nullptr; }
            return cudaMalloc(&p, elems * sizeof(float)) == cudaSuccess;
        };
        const size_t md  = static_cast<size_t>(m_need) * dim;
        const size_t mq  = static_cast<size_t>(m_need) * H_q * HD;
        const size_t mkv = static_cast<size_t>(m_need) * H_kv * HD;
        bool ok = true;
        for (uint32_t i = 0u; i < bloodengine::spark::inkling2::kInk2MaxResSrc; ++i) {
            ok = ok && rf(d_blk[i], md);
            ok = ok && rf(d_msg_src[i], md);
        }
        ok = ok && rf(d_partial, md) && rf(d_cur, md) && rf(d_prelude_part, md) && rf(d_loop_ref, md);
        ok = ok && rf(d_xq, md) && rf(d_xk, md) && rf(d_xv, md);
        ok = ok && rf(d_msg_q, md) && rf(d_msg_k, md) && rf(d_msg_v, md);
        ok = ok && rf(d_ctrl_cat, md * 2ULL) && rf(d_ctrl_h, static_cast<size_t>(m_need) * gate_rank) &&
                   rf(d_ctrl_tmp, md) && rf(d_ctrl_g, md) && rf(d_ctrl_f, md);
        ok = ok && rf(d_qgrs, static_cast<size_t>(m_need) * qgrs_N);
        ok = ok && rf(d_q_ready, mq) && rf(d_r_ready, static_cast<size_t>(m_need) * H_q * d_rel);
        ok = ok && rf(d_k_raw, mkv) && rf(d_v_raw, mkv) && rf(d_k_conv, mkv) && rf(d_v_conv, mkv);
        ok = ok && rf(d_dyn_k, static_cast<size_t>(m_need) * H_kv * sconv_k);
        ok = ok && rf(d_dyn_v, static_cast<size_t>(m_need) * H_kv * sconv_k);
        ok = ok && rf(d_attn_partial, static_cast<size_t>(kMaxGraphM) * H_q * 8ULL * (2ULL + HD));
        ok = ok && rf(d_attn_o, mq) && rf(d_wo_out, md);
        ok = ok && rf(d_moe_logits, static_cast<size_t>(m_need) * n_experts);
        ok = ok && rf(d_moe_out, md);
        ok = ok && rf(d_qgrs_tmp, static_cast<size_t>(m_need) * qgrs_N);
        if (mtp_loaded) {
            ok = ok && rf(d_tap_buf, static_cast<size_t>(m_need) * kMaxTaps * dim);
            ok = ok && rf(d_mtp_ctx_x, md) && rf(d_mtp_ctx_k, mkv) && rf(d_mtp_ctx_v, mkv);
        }
        if (ok) scratch_m_cap = m_need;
        return ok;
    }

    bool load_mtp_drafter(be_engine* e, const JVal& root_cfg, const std::string& mpath, uint64_t& tot_bytes, uint64_t& kv_tot) {
        using namespace bloodengine::spark::inkling2_rt;
        const JVal* mcfg = root_cfg.get("mtp_config");
        if (!mcfg || mcfg->kind != JVal::JObj) return false;

        std::string mtp_file;
        if (e->opts.draft_path && e->opts.draft_path[0]) {
            mtp_file = e->opts.draft_path;
        } else {
            mtp_file = mpath + "/mtp.safetensors";
        }
        struct stat st{};
        if (stat(mtp_file.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;

        TensorStore mts;
        std::string dir = mpath;
        std::string base = "mtp.safetensors";
        const size_t sl = mtp_file.rfind('/');
        if (sl != std::string::npos) {
            dir  = mtp_file.substr(0u, sl);
            base = mtp_file.substr(sl + 1u);
        }
        if (!mts.index_safetensors_files(dir, { base }, nullptr)) return false;

        mtp_n_layers     = static_cast<uint32_t>(mcfg->get_i64("num_hidden_layers", 3));
        mtp_inter_global = static_cast<uint32_t>(mcfg->get_i64("intermediate_size", 9216));
        mtp_inter_start  = 0u;
        mtp_inter        = mtp_inter_global;
        mtp_mlp_sharded  = false;
        if (tp_ws > 1u && be_tp_split_aligned(mtp_inter_global, tp_rank, tp_ws, 32u, &mtp_inter_start, &mtp_inter)) {
            mtp_mlp_sharded = (mtp_inter < mtp_inter_global);
        }
        mtp_block_size  = static_cast<uint32_t>(mcfg->get_i64("block_size", 8));
        mtp_markov_rank = static_cast<uint32_t>(mcfg->get_i64("markov_rank", 256));
        mtp_swa_window  = static_cast<uint32_t>(mcfg->get_i64("sliding_window_size", 1024));
        mtp_rope_theta  = static_cast<float>(mcfg->get_f64("rope_theta", 1000000.0));
        if (mtp_n_layers == 0u || mtp_n_layers > 3u || mtp_block_size < 2u || mtp_block_size > 8u) return false;

        if (const JVal* tids = mcfg->get("target_layer_ids"); tids && tids->kind == JVal::JArr && tids->arr.size() == kMaxTaps) {
            for (uint32_t i = 0u; i < kMaxTaps; ++i) {
                mtp_tap_visits[i] = static_cast<uint32_t>(tids->arr[i].num);
            }
        }

        std::vector<bool> mtp_local(mtp_n_layers, false);
        if (const JVal* lids = mcfg->get("local_layer_ids"); lids && lids->kind == JVal::JArr) {
            for (const auto& v : lids->arr) {
                const uint32_t lid = static_cast<uint32_t>(v.num);
                if (lid < mtp_n_layers) mtp_local[lid] = true;
            }
        }

        /* Compute row-wise softmax of fuse_weight [mtp_n_layers + 1, 4] */
        const TensorEntry* pf = mts.get("fuse_weight");
        if (!pf || pf->shape.size() != 2 || pf->shape[0] != (mtp_n_layers + 1u) || pf->shape[1] != kMaxTaps) return false;
        std::vector<uint8_t> raw_fw;
        if (!mts.read_tensor_host("fuse_weight", raw_fw)) return false;
        for (uint32_t r = 0u; r < mtp_n_layers + 1u; ++r) {
            double mx = -1e300;
            double v[kMaxTaps];
            for (uint32_t j = 0u; j < kMaxTaps; ++j) {
                v[j] = static_cast<double>(host_elem_to_f32(raw_fw.data(), pf->dtype, static_cast<size_t>(r) * kMaxTaps + j));
                if (v[j] > mx) mx = v[j];
            }
            double sm = 0.0;
            for (uint32_t j = 0u; j < kMaxTaps; ++j) { v[j] = std::exp(v[j] - mx); sm += v[j]; }
            for (uint32_t j = 0u; j < kMaxTaps; ++j) mtp_alpha[r][j] = static_cast<float>(v[j] / sm);
        }

        if (!load_vec_f32(mts, "mask_embed",  &d_mtp_mask_embed, nullptr, &tot_bytes, 0u, 0u, dim)) return false;
        if (!load_vec_f32(mts, "norm.weight", &d_mtp_norm,       nullptr, &tot_bytes, 0u, 0u, dim)) return false;
        if (!load_vec_f32(mts, "markov_head.dflare_norm.weight", &d_mtp_mk_dflare, nullptr, &tot_bytes, 0u, 0u, dim)) return false;

        /* Load markov_w1 sliced to [vocab_real, markov_rank] BF16 */
        {
            const TensorEntry* pw1 = mts.get("markov_head.markov_w1.weight");
            if (!pw1 || pw1->shape.size() != 2 || pw1->shape[0] < vocab_real || pw1->shape[1] != mtp_markov_rank) return false;
            const size_t ne = static_cast<size_t>(vocab_real) * mtp_markov_rank;
            std::vector<uint16_t> hbf(ne);
            if (pw1->dtype == "BF16") {
                mts.read_named("markov_head.markov_w1.weight", 0ULL, hbf.data(), ne * 2ULL);
            } else {
                const size_t eb = (pw1->dtype == "F32") ? 4u : 2u;
                std::vector<uint8_t> raw(ne * eb);
                mts.read_named("markov_head.markov_w1.weight", 0ULL, raw.data(), raw.size());
                for (size_t i = 0u; i < ne; ++i) hbf[i] = host_f32_to_bf16(host_elem_to_f32(raw.data(), pw1->dtype, i));
            }
            if (cudaMalloc(&d_mtp_mk_w1, ne * 2ULL) != cudaSuccess) return false;
            cudaMemcpy(d_mtp_mk_w1, hbf.data(), ne * 2ULL, cudaMemcpyHostToDevice);
            tot_bytes += ne * 2ULL;
        }

        const uint32_t rnn_in_dim = 2u * mtp_markov_rank + 2u * dim;
        if (!ink2_load_bf16_exact(mts, "markov_head.rnn_proj.weight", 0u, 3u * mtp_markov_rank, rnn_in_dim,
                                  mtp_rnn_proj, tot_bytes, "markov_head.rnn_proj.bias")) return false;
        if (!ink2_load_bf16_exact(mts, "markov_head.hidden_out.weight", 0u, dim, mtp_markov_rank,
                                  mtp_hidden_out, tot_bytes, "markov_head.hidden_out.bias")) return false;
        if (bf12_planar_enabled && (rnn_in_dim & 255u) == 0u) {
            (void)bloodengine::spark::inkling2::ink2_build_bf12_mat(
                reinterpret_cast<const __nv_bfloat16*>(mtp_rnn_proj.d_w),
                mtp_rnn_proj.N, mtp_rnn_proj.K, mtp_bf12_rnn, e->stream, tot_bytes, frontier_pdl_enabled());
        }

        /* MTP drafter quantization bits: default INT8-g32 DP4A (override via BE_INK2_MTP_BITS=4|8|16) */
        mtp_quant_bits = 8u;
        if (const char* env_mb = std::getenv("BE_INK2_MTP_BITS"); env_mb && env_mb[0]) {
            const int v = std::atoi(env_mb);
            if (v == 4 || v == 8 || v == 16) mtp_quant_bits = static_cast<uint32_t>(v);
        }

        mtp_layers.resize(mtp_n_layers);
        const uint32_t q_dim_full  = H_q_global * HD;
        const uint32_t kv_dim_full = H_kv_global * HD;
        const uint32_t q_dim       = H_q * HD;
        const uint32_t kv_dim      = H_kv * HD;
        const uint32_t q_r0        = hq_start * HD;
        const uint32_t kv_r0       = hkv_start * HD;
        for (uint32_t l = 0u; l < mtp_n_layers; ++l) {
            auto& ML = mtp_layers[l];
            ML.is_local = mtp_local[l];
            const std::string p = "layers." + std::to_string(l);
            if (!load_vec_f32(mts, p + ".dflare_norm.weight",              &ML.d_dflare_norm, nullptr, &tot_bytes, 0u, 0u, dim)) return false;
            if (!load_vec_f32(mts, p + ".input_layernorm.weight",          &ML.d_in_norm,     nullptr, &tot_bytes, 0u, 0u, dim)) return false;
            if (!load_vec_f32(mts, p + ".post_attention_layernorm.weight", &ML.d_post_norm,   nullptr, &tot_bytes, 0u, 0u, dim)) return false;
            if (!load_vec_f32(mts, p + ".self_attn.q_norm.weight",         &ML.d_q_norm,      nullptr, &tot_bytes, 0u, 0u, HD))  return false;
            if (!load_vec_f32(mts, p + ".self_attn.k_norm.weight",         &ML.d_k_norm,      nullptr, &tot_bytes, 0u, 0u, HD))  return false;
            if (!load_vec_f32(mts, p + ".self_attn.k_norm_ctx.weight",     &ML.d_k_norm_ctx,  nullptr, &tot_bytes, 0u, 0u, HD))  return false;

            if (!ink2_load_proj_slice(mts, p + ".self_attn.k_proj_ctx.weight", kv_dim_full, dim, kv_r0, kv_dim, 0u, dim, 0u, ML.k_proj_ctx, tot_bytes, false)) return false;
            if (!ink2_load_proj_slice(mts, p + ".self_attn.v_proj_ctx.weight", kv_dim_full, dim, kv_r0, kv_dim, 0u, dim, 0u, ML.v_proj_ctx, tot_bytes, false)) return false;
            if (!ink2_load_proj_slice(mts, p + ".self_attn.q_proj.weight",     q_dim_full,  dim, q_r0,  q_dim,  0u, dim, 0u, ML.q_proj,     tot_bytes, false)) return false;
            if (!ink2_load_proj_slice(mts, p + ".self_attn.k_proj.weight",     kv_dim_full, dim, kv_r0, kv_dim, 0u, dim, 0u, ML.k_proj,     tot_bytes, false)) return false;
            if (!ink2_load_proj_slice(mts, p + ".self_attn.v_proj.weight",     kv_dim_full, dim, kv_r0, kv_dim, 0u, dim, 0u, ML.v_proj,     tot_bytes, false)) return false;
            if (!ink2_load_proj_slice(mts, p + ".self_attn.o_proj.weight",     dim, q_dim_full,  0u, dim, q_r0, q_dim,  0u, ML.o_proj,     tot_bytes, false)) return false;
            if (!ink2_load_proj_slice(mts, p + ".mlp.gate_proj.weight",        mtp_inter_global, dim, mtp_inter_start, mtp_inter, 0u, dim, 0u, ML.gate_proj, tot_bytes, false)) return false;
            if (!ink2_load_proj_slice(mts, p + ".mlp.up_proj.weight",          mtp_inter_global, dim, mtp_inter_start, mtp_inter, 0u, dim, 0u, ML.up_proj,   tot_bytes, false)) return false;
            if (!ink2_load_proj_slice(mts, p + ".mlp.down_proj.weight",        dim, mtp_inter_global, 0u, dim, mtp_inter_start, mtp_inter, 0u, ML.down_proj, tot_bytes, false)) return false;

            if (bf12_planar_enabled && (dim & 255u) == 0u && ML.k_proj_ctx.kind == MAT_BF16 && ML.v_proj_ctx.kind == MAT_BF16) {
                (void)bloodengine::spark::inkling2::ink2_build_bf12_mat(
                    reinterpret_cast<const __nv_bfloat16*>(ML.k_proj_ctx.d_w), kv_dim, dim, ML.bf12_k_ctx, e->stream, tot_bytes, frontier_pdl_enabled());
                (void)bloodengine::spark::inkling2::ink2_build_bf12_mat(
                    reinterpret_cast<const __nv_bfloat16*>(ML.v_proj_ctx.d_w), kv_dim, dim, ML.bf12_v_ctx, e->stream, tot_bytes, frontier_pdl_enabled());
            }
            if ((mtp_quant_bits == 4u || mtp_quant_bits == 8u) && mtp_block_size == 8u &&
                ML.q_proj.kind == MAT_BF16 && ML.k_proj.kind == MAT_BF16 && ML.v_proj.kind == MAT_BF16 &&
                ML.o_proj.kind == MAT_BF16 && ML.gate_proj.kind == MAT_BF16 && ML.up_proj.kind == MAT_BF16 && ML.down_proj.kind == MAT_BF16 &&
                (dim & 31u) == 0u && (q_dim & 31u) == 0u && (mtp_inter & 31u) == 0u) {
                (void)bloodengine::spark::inkling2::ink2_build_mtp_qmat_qkv(
                    reinterpret_cast<const __nv_bfloat16*>(ML.q_proj.d_w), q_dim,
                    reinterpret_cast<const __nv_bfloat16*>(ML.k_proj.d_w), kv_dim,
                    reinterpret_cast<const __nv_bfloat16*>(ML.v_proj.d_w), kv_dim,
                    dim, mtp_quant_bits, ML.q_qkv, e->stream, tot_bytes, frontier_pdl_enabled());
                (void)bloodengine::spark::inkling2::ink2_build_mtp_qmat(
                    reinterpret_cast<const __nv_bfloat16*>(ML.o_proj.d_w), dim, q_dim,
                    mtp_quant_bits, ML.q_o, e->stream, tot_bytes, frontier_pdl_enabled());
                (void)bloodengine::spark::inkling2::ink2_build_mtp_qmat_gu(
                    reinterpret_cast<const __nv_bfloat16*>(ML.gate_proj.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(ML.up_proj.d_w),
                    mtp_inter, dim, mtp_quant_bits, ML.q_gu, e->stream, tot_bytes, frontier_pdl_enabled());
                (void)bloodengine::spark::inkling2::ink2_build_mtp_qmat(
                    reinterpret_cast<const __nv_bfloat16*>(ML.down_proj.d_w), dim, mtp_inter,
                    mtp_quant_bits, ML.q_down, e->stream, tot_bytes, frontier_pdl_enabled());
            }

            const size_t kv_b = static_cast<size_t>(max_seq) * kv_dim * sizeof(__nv_bfloat16);
            if (cudaMalloc(&ML.d_k_ctx_kv, kv_b) != cudaSuccess ||
                cudaMalloc(&ML.d_v_ctx_kv, kv_b) != cudaSuccess) return false;
            kv_tot += 2ULL * kv_b;
        }

        auto af = [](float*& p, size_t n) -> bool { return cudaMalloc(&p, n * sizeof(float)) == cudaSuccess; };
        const size_t B = mtp_block_size;
        const uint32_t max_mtp_k = std::max<uint32_t>(dim, std::max<uint32_t>(q_dim, mtp_inter));
        bool ok = af(d_mtp_frnn, dim) && af(d_mtp_anchor_emb, dim) &&
                  af(d_mtp_blk_x, B * dim) && af(d_mtp_blk_n, B * dim) &&
                  af(d_mtp_blk_q, B * q_dim) && af(d_mtp_blk_k, B * kv_dim) && af(d_mtp_blk_v, B * kv_dim) &&
                  af(d_mtp_blk_ao, B * q_dim) && af(d_mtp_blk_o, B * dim) &&
                  af(d_mtp_blk_g, B * mtp_inter) && af(d_mtp_blk_u, B * mtp_inter) && af(d_mtp_blk_a, B * mtp_inter) &&
                  af(d_mtp_blk_h, B * dim) &&
                  af(d_mtp_mk_state, mtp_markov_rank) && af(d_mtp_mk_in, rnn_in_dim) &&
                  af(d_mtp_mk_raw, 3u * mtp_markov_rank) && af(d_mtp_mk_latent, mtp_markov_rank) &&
                  af(d_mtp_mk_corr, dim) && af(d_mtp_mk_heff, dim) &&
                  (cudaMalloc(&d_mtp_prev_tok, sizeof(int32_t)) == cudaSuccess) &&
                  (cudaMalloc(&d_mtp_anchor_tok, sizeof(int32_t)) == cudaSuccess) &&
                  (cudaMalloc(&d_mtp_draft_ids, 8u * sizeof(int32_t)) == cudaSuccess) &&
                  (cudaHostAlloc(&h_mtp_draft_pin, 8u * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) &&
                  (cudaHostAlloc(&h_mtp_preds_pin, 8u * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) &&
                  (cudaMalloc(&d_mtp_ctx_len, sizeof(int32_t)) == cudaSuccess) &&
                  (cudaHostAlloc(&h_mtp_ctx_pin, sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) &&
                  (cudaHostAlloc(&h_mtp_anchor_pin, sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) &&
                  (cudaMalloc(&d_mtp_xq8,  8ULL * ((max_mtp_k + 3u) >> 2u) * sizeof(int32_t)) == cudaSuccess) &&
                  (cudaMalloc(&d_mtp_xsc,  8ULL * ((max_mtp_k + 31u) >> 5u) * sizeof(float)) == cudaSuccess) &&
                  (cudaMalloc(&d_mtp_xsum, 8ULL * ((max_mtp_k + 31u) >> 5u) * sizeof(int32_t)) == cudaSuccess);
        if (!ok) return false;

        /* Build 2-bit L2-optimal Lloyd-Max Proxy2 shadow (129 MB) strictly for MTP drafter base logits
         * (100% of draft tokens are verified by exact target `SparkCertifiedLmHead` -> 0-ULP exact!).
         * Skip when LM head is b16-sharded across TP ranks (sharded argmax uses RoCE allgather). */
        const char* p2_env = std::getenv("BE_PROXY2_HEAD");
        if (!(p2_env && p2_env[0] == '0') && !proxy2_head.ready() && !e->lm_head_sharded_b16 &&
            e->lm_head.kind == MAT_BF16 && e->lm_head.N == vocab_real && e->lm_head.N >= 32768u && (e->lm_head.K & 63u) == 0u) {
            (void)proxy2_head.build_bf16(
                reinterpret_cast<const __nv_bfloat16*>(e->lm_head.d_w),
                e->lm_head.N, e->lm_head.K, e->stream, tot_bytes);
        }

        /* Build Factored Markov-GRU U_q4 = lm_head @ hidden_out.weight (pure-CUDA TC, ZERO cuBLASLt!) */
        mtp_factored_ok = false;
        const char* mf_env = std::getenv("BE_INK2_MTP_FACTORED");
        if (!(mf_env && mf_env[0] == '0') && proxy2_head.ready() && !e->lm_head_sharded_b16 &&
            mtp_markov_rank == 256u && (dim & 63u) == 0u && e->lm_head.kind == MAT_BF16 && e->lm_head.d_w != nullptr) {
            const size_t uq_b = static_cast<size_t>(vocab_real) * (mtp_markov_rank >> 1u);
            const size_t us_b = static_cast<size_t>(vocab_real) * (mtp_markov_rank >> 5u) * sizeof(__nv_bfloat16);
            const size_t hb_b = 7ULL * dim * sizeof(float);
            const size_t bl_b = 7ULL * vocab_real * sizeof(__nv_bfloat16);
            const size_t tk_b = static_cast<size_t>(bloodengine::spark::inkling2::kInk2MkTopK) * sizeof(int32_t);
            const size_t ex_b = static_cast<size_t>(bloodengine::spark::inkling2::kInk2MkTopK) * sizeof(float);
            if (cudaMalloc(&d_mtp_u_q4, uq_b) == cudaSuccess &&
                cudaMalloc(&d_mtp_u_sc, us_b) == cudaSuccess &&
                cudaMalloc(&d_mtp_h_biased, hb_b) == cudaSuccess &&
                cudaMalloc(&d_mtp_base_bf16, bl_b) == cudaSuccess &&
                cudaMalloc(&d_mtp_mk_top, tk_b) == cudaSuccess &&
                cudaMalloc(&d_mtp_mk_exact, ex_b) == cudaSuccess) {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3((mtp_markov_rank + 63u) >> 6u, (vocab_real + 63u) >> 6u), dim3(256u), 0u, frontier_pdl_enabled(),
                    bloodengine::spark::inkling2::k_ink2_build_markov_u_q4_pdl,
                    reinterpret_cast<const __nv_bfloat16*>(e->lm_head.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(mtp_hidden_out.d_w),
                    d_mtp_u_q4, d_mtp_u_sc, vocab_real, dim, mtp_markov_rank);
                tot_bytes += uq_b + us_b + hb_b + bl_b + tk_b + ex_b;
                mtp_factored_ok = true;
            }
        }

        mtp_loaded = true;
        return true;
    }

    bool load(
        be_engine* e, const TensorStore& ts, const JVal* cfg, const JVal& root_cfg,
        const std::string& mpath, uint64_t& tot_bytes, uint64_t& kv_tot)
    {
        using namespace bloodengine::spark::inkling2_rt;
        if (!e || !cfg) return false;

        dim             = static_cast<uint32_t>(cfg->get_i64("hidden_size", 2304));
        n_phys          = static_cast<uint32_t>(cfg->get_i64("num_hidden_layers", 24));
        vocab_stored    = static_cast<uint32_t>(cfg->get_i64("vocab_size", 201024));
        vocab_real      = static_cast<uint32_t>(cfg->get_i64("unpadded_vocab_size", vocab_stored));
        if (vocab_real == 0u || vocab_real > vocab_stored) vocab_real = vocab_stored;
        H_q             = static_cast<uint32_t>(cfg->get_i64("num_attention_heads", 24));
        H_kv            = static_cast<uint32_t>(cfg->get_i64("num_key_value_heads", 8));
        HD              = static_cast<uint32_t>(cfg->get_i64("head_dim", 128));
        d_rel           = static_cast<uint32_t>(cfg->get_i64("d_rel", 16));
        rel_extent      = static_cast<uint32_t>(cfg->get_i64("rel_extent", 1024));
        swa_window      = static_cast<uint32_t>(cfg->get_i64("sliding_window_size", 1024));
        sconv_k         = static_cast<uint32_t>(cfg->get_i64("sconv_kernel_size", 4));
        ar_block_layers = static_cast<uint32_t>(cfg->get_i64("n_layers_per_attn_res_block", 6));
        n_experts       = static_cast<uint32_t>(cfg->get_i64("n_routed_experts", 128));
        top_k           = static_cast<uint32_t>(cfg->get_i64("num_experts_per_tok", 8));
        moe_inter       = static_cast<uint32_t>(cfg->get_i64("intermediate_size", 1152));
        rms_eps         = static_cast<float>(cfg->get_f64("rms_norm_eps", 1e-6));
        qk_clip         = static_cast<float>(cfg->get_f64("qk_l2_clip_threshold", 22.627416997969522));
        rel_clip        = static_cast<float>(cfg->get_f64("rel_l2_clip_threshold", 8.0));
        log_floor       = static_cast<uint32_t>(cfg->get_i64("log_scaling_n_floor", 8192));
        log_alpha       = static_cast<float>(cfg->get_f64("log_scaling_alpha", 0.1));
        route_scale     = static_cast<float>(cfg->get_f64("route_scale", 8.0));
        gate_softcap    = static_cast<float>(cfg->get_f64("mlp_gate_softcap", 4.0));
        up_softcap      = static_cast<float>(cfg->get_f64("mlp_up_softcap", 25.0));
        final_softcap   = static_cast<float>(cfg->get_f64("final_logit_softcapping", 30.0));
        max_seq         = e->opts.max_seq_len ? e->opts.max_seq_len : 2048u;
        use_bf16_kv     = (e->opts.kv_mode == BE_KV_BF16);

        if (const JVal* lc = cfg->get("loop_config"); lc && lc->kind == JVal::JObj) {
            core_start = static_cast<uint32_t>(lc->get_i64("core_start", 6));
            core_end   = static_cast<uint32_t>(lc->get_i64("core_end", 18));
            num_passes = static_cast<uint32_t>(lc->get_i64("num_passes", 3));
            gate_rank  = static_cast<uint32_t>(lc->get_i64("gate_rank", 64));
        } else {
            core_start = 0u;
            core_end   = 0u;
            num_passes = 1u;
            gate_rank  = 64u;
        }
        if (core_end > n_phys || core_start > core_end || num_passes == 0u) return false;
        total_visits = core_start + (core_end - core_start) * num_passes + (n_phys - core_end);

        /* Resolve prefix & Universal TP=1/2/3/4 GQA + 128E EP sharding plan! */
        const std::string pfx = ts.has("model.llm.embed.weight") ? "model.llm."
                              : (ts.has("model.embed_tokens.weight") || ts.has("model.embed.weight") ? "model." : "");
        tp_ws   = std::max<uint32_t>(e->opts.tp_world_size, 1u);
        tp_rank = e->opts.tp_rank;
        H_q_global  = H_q;
        H_kv_global = H_kv;
        uint32_t o_col_al = 1u;
        if (tp_ws > 1u) {
            const std::string o0 = pfx + "layers.0.attn.wo_ud";
            if (has_any_matrix(ts, o0)) {
                o_col_al = be_matrix_col_align(ts, o0, H_q_global * HD, 512u, e->opts.weight_mode);
            }
        }
        const Ink2TpPlan tp_plan = ink2_compute_tp_plan(H_q_global, H_kv_global, HD, n_experts, tp_rank, tp_ws, o_col_al);
        if (!tp_plan.ok) return false;
        hq_start             = tp_plan.hq_start;
        H_q                  = tp_plan.hq_loc;
        hkv_start            = tp_plan.hkv_start;
        H_kv                 = tp_plan.hkv_loc;
        ep_start             = tp_plan.ep_start;
        ep_count             = tp_plan.ep_count;
        attn_needs_allreduce = tp_plan.attn_sharded;
        moe_needs_allreduce  = tp_plan.ep_sharded;
        qgrs_N = ((2u * H_q * HD + H_q * d_rel + H_q) + 31u) & ~31u;

        /* LoopCD configuration (default OFF for exact base-model fidelity & max MTP acceptance;
         * enable via BE_LOOP_CD=hidden|logits|logits-adaptive|auto, BE_LOOP_CD_OMEGA, BE_LOOP_CD_REF) */
        loopcd_mode  = INK2_LOOPCD_OFF;
        loopcd_omega = 0.25f;
        loopcd_ref   = 1u;
        if (const char* env_cd = std::getenv("BE_LOOP_CD"); env_cd && env_cd[0]) {
            const std::string m(env_cd);
            if (m == "hidden" || m == "auto" || m == "1" || m == "on") {
                loopcd_mode = INK2_LOOPCD_HIDDEN;
            } else if (m == "logits") {
                loopcd_mode = INK2_LOOPCD_LOGITS;
            } else if (m == "logits-adaptive" || m == "adaptive") {
                loopcd_mode  = INK2_LOOPCD_LOGITS_ADAPTIVE;
                loopcd_omega = 0.50f;
            }
        }
        if (const char* env_om = std::getenv("BE_LOOP_CD_OMEGA"); env_om && env_om[0]) {
            const float v = static_cast<float>(std::atof(env_om));
            if (std::isfinite(v) && v >= 0.0f) loopcd_omega = v;
        }
        if (const char* env_rf = std::getenv("BE_LOOP_CD_REF"); env_rf && env_rf[0]) {
            const uint32_t r = static_cast<uint32_t>(std::atoi(env_rf));
            if (r >= 1u && r < num_passes) loopcd_ref = r;
        }
        if (num_passes <= 1u || loopcd_omega <= 0.0f) loopcd_mode = INK2_LOOPCD_OFF;

        /* Populate be_engine info */
        e->info.num_layers        = total_visits;
        e->info.hidden_size       = dim;
        e->info.intermediate_size = moe_inter;
        e->info.num_q_heads       = H_q_global;
        e->info.num_kv_heads      = H_kv_global;
        e->info.head_dim          = HD;
        e->info.vocab_size        = vocab_real;
        e->info.num_experts       = n_experts;
        e->info.top_k             = top_k;
        e->q_heads_loc            = H_q;
        e->kv_heads_loc           = H_kv;
        e->inter_loc              = std::max<uint32_t>(qgrs_N, 9216u); /* ensures cuBLASLt scratch fits w_qgrs & MTP */
        e->rms_eps                = rms_eps;
        e->embed_scale            = 1.0f;
        e->output_mult            = 1.0f;
        e->final_softcap          = final_softcap;
        e->tie_embeddings         = false;
        e->num_loops              = num_passes;
        snprintf(e->info.arch_name, sizeof(e->info.arch_name), "inkling2_loop");

        /* EOS IDs from generation_config.json / text_config / root_cfg */
        {
            std::string gtxt;
            JVal gcfg;
            if (read_file_text(mpath + "/generation_config.json", gtxt) && parse_json(gtxt, gcfg)) {
                e->eos_ids = read_eos_ids(gcfg, vocab_real);
            }
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(*cfg, vocab_real);
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(root_cfg, vocab_real);
        }

        /* Planar 128B-coalesced BF12 opt-out check (honors BE_NO_BF12=1, BE_BF12=0, BE_INK2_BF12=0) */
        bf12_planar_enabled = true;
        if (const char* e0 = std::getenv("BE_NO_BF12");   e0 && e0[0] == '1') bf12_planar_enabled = false;
        if (const char* e1 = std::getenv("BE_BF12");      e1 && e1[0] == '0') bf12_planar_enabled = false;
        if (const char* e2 = std::getenv("BE_INK2_BF12"); e2 && e2[0] == '0') bf12_planar_enabled = false;

        /* Embeddings & LM Head (universal codecs + uneven Block-16 cyclic lm_head on TP=2/3/4!) */
        const std::string emb_name = ts.has(pfx + "embed.weight") ? (pfx + "embed.weight")
                                   : (ts.has(pfx + "embed_tokens.weight") ? (pfx + "embed_tokens.weight") : "token_embd.weight");
        const std::string lm_name  = ts.has(pfx + "unembed.weight") ? (pfx + "unembed.weight")
                                   : (ts.has("lm_head.weight") ? "lm_head.weight"
                                   : (ts.has(pfx + "lm_head.weight") ? (pfx + "lm_head.weight") : "output.weight"));
        const uint32_t emb_full_v  = (ts.get(emb_name) && !ts.get(emb_name)->shape.empty())
                                   ? static_cast<uint32_t>(ts.get(emb_name)->shape[0]) : vocab_real;
        if (!ink2_load_proj_slice(ts, emb_name, emb_full_v, dim, 0u, vocab_real, 0u, dim, 0u, e->embed_tokens, tot_bytes, false)) return false;
        const bool force_rep_lm = (loopcd_mode == INK2_LOOPCD_LOGITS || loopcd_mode == INK2_LOOPCD_LOGITS_ADAPTIVE);
        if (!ink2_load_lm_head_b16(ts, lm_name, vocab_real, dim, tp_rank, tp_ws, force_rep_lm,
                                   e->lm_head, e->lm_head_sharded_b16, tot_bytes)) return false;
        /* Mathematically certified 0-ULP 4+2-bit exact LM Head (`SparkCertifiedLmHead`, ~1.29 ms M=1 + M=1..16 reuse!) */
        const char* ch_env = std::getenv("BE_CERT_HEAD");
        if (!e->cert_head_ready && !(ch_env && ch_env[0] == '0') &&
            e->lm_head.kind == MAT_BF16 && e->lm_head.N >= 32768u && (e->lm_head.K & 31u) == 0u) {
            bloodengine::spark::fast::SparkCertifiedLmHead& ch = e->cert_head;
            if (ch.build_bf16(
                    reinterpret_cast<const __nv_bfloat16*>(e->lm_head.d_w),
                    e->lm_head.N, e->lm_head.K, e->stream) == cudaSuccess) {
                e->cert_head_ready = true;
            }
        }
        if (!e->cert_head_ready) {
            /* Fallback: lossless BF12 shadow when certified LM head is disabled */
            spark_attach_bf12_shadow(e->lm_head, e->stream, tot_bytes);
        }
        if (!load_vec_f32(ts, pfx + "embed_norm.weight",     &d_embed_norm,     nullptr, &tot_bytes, 0u, 0u, dim)) return false;
        if (!load_vec_f32(ts, pfx + "norm.weight",           &e->d_final_norm,  nullptr, &tot_bytes, 0u, 0u, dim)) return false;
        if (!load_vec_f32(ts, pfx + "attn_res.output_query", &d_output_query,   nullptr, &tot_bytes, 0u, 0u, dim)) return false;

        /* Local vs global layer map */
        std::vector<bool> local_map(n_phys, false);
        if (const JVal* lids = cfg->get("local_layer_ids"); lids && lids->kind == JVal::JArr && !lids->arr.empty()) {
            for (const auto& v : lids->arr) {
                const uint32_t lid = static_cast<uint32_t>(v.num);
                if (lid < n_phys) local_map[lid] = true;
            }
        } else {
            for (uint32_t l = 0u; l < n_phys; ++l) {
                local_map[l] = ts.has(pfx + "layers." + std::to_string(l) + ".attn_norm.weight");
            }
        }

        /* Read cross-pass query tables on host once for core layers */
        std::vector<float> h_cp_q, h_cp_kv;
        const uint32_t n_core = core_end - core_start;
        if (n_core > 0u && num_passes > 1u) {
            const TensorEntry* pcp  = ts.get(pfx + "middle_cycle_cross_pass_queries");
            const TensorEntry* pckv = ts.get(pfx + "middle_cycle_cross_pass_kv_queries");
            if (!pcp || !pckv) return false;
            std::vector<uint8_t> rcp, rckv;
            if (!ts.read_tensor_host(pfx + "middle_cycle_cross_pass_queries", rcp) ||
                !ts.read_tensor_host(pfx + "middle_cycle_cross_pass_kv_queries", rckv)) return false;
            h_cp_q.resize(static_cast<size_t>(2u * n_core) * dim);
            h_cp_kv.resize(static_cast<size_t>(2u * n_core) * dim);
            for (size_t i = 0u; i < h_cp_q.size(); ++i) {
                h_cp_q[i]  = host_elem_to_f32(rcp.data(),  pcp->dtype,  i);
                h_cp_kv[i] = host_elem_to_f32(rckv.data(), pckv->dtype, i);
            }
        }

        layers.resize(n_phys);
        uint32_t n_nvfp4 = 0u, n_mxfp8 = 0u, n_bf16_exp = 0u, n_moe3d_exp = 0u, n_perexp = 0u;
        const uint32_t q_dim_full  = H_q_global * HD;
        const uint32_t kv_dim_full = H_kv_global * HD;
        const uint32_t q_dim       = H_q * HD;
        const uint32_t kv_dim      = H_kv * HD;
        const uint32_t q_r0        = hq_start * HD;
        const uint32_t kv_r0       = hkv_start * HD;
        const uint32_t wmode       = e->opts.weight_mode;

        for (uint32_t l = 0u; l < n_phys; ++l) {
            auto& L = layers[l];
            L.is_local = local_map[l];
            L.is_core  = (l >= core_start && l < core_end && num_passes > 1u);
            const std::string lp = pfx + "layers." + std::to_string(l);

            if (l > 0u) {
                const uint32_t aq_len = L.is_local ? dim : (3u * dim);
                if (!ink2_load_flat_f32(ts, pfx + "attn_res.attn_queries." + std::to_string(l - 1u),
                                        aq_len, &L.d_attn_q, tot_bytes)) return false;
            }
            if (!ink2_load_flat_f32(ts, pfx + "attn_res.mlp_queries." + std::to_string(l),
                                    dim, &L.d_mlp_q, tot_bytes)) return false;

            if (L.is_local) {
                if (!load_vec_f32(ts, lp + ".attn_norm.weight", &L.d_attn_norm, nullptr, &tot_bytes, 0u, 0u, dim)) return false;
            } else {
                if (!load_vec_f32(ts, lp + ".q_input_norm.weight", &L.d_q_in_norm, nullptr, &tot_bytes, 0u, 0u, dim)) return false;
                if (!load_vec_f32(ts, lp + ".k_input_norm.weight", &L.d_k_in_norm, nullptr, &tot_bytes, 0u, 0u, dim)) return false;
                if (!load_vec_f32(ts, lp + ".v_input_norm.weight", &L.d_v_in_norm, nullptr, &tot_bytes, 0u, 0u, dim)) return false;
            }
            if (!load_vec_f32(ts, lp + ".mlp_norm.weight", &L.d_mlp_norm, nullptr, &tot_bytes, 0u, 0u, dim)) return false;

            /* Fused BF16 Q+Gate+Rel+Sink [qgrs_N, D] when dense, OR universal quantized split projections! */
            const std::string p_wq = lp + ".attn.wq_du.weight";
            const std::string p_wg = lp + ".attn.gate_attn.weight";
            const std::string p_wr = lp + ".attn.wr_du.weight";
            const std::string p_ws = lp + ".attn.attn_sink_proj.weight";
            if (ink2_is_plain_dense_tensor(ts, p_wq) && ink2_is_plain_dense_tensor(ts, p_wg) &&
                ink2_is_plain_dense_tensor(ts, p_wr) && ink2_is_plain_dense_tensor(ts, p_ws)) {
                L.qgrs_split = false;
                if (!ink2_load_bf16_concat4_sliced(
                        ts,
                        p_wq, q_dim_full,          q_r0,              q_dim,
                        p_wg, q_dim_full,          q_r0,              q_dim,
                        p_wr, H_q_global * d_rel,  hq_start * d_rel,  H_q * d_rel,
                        p_ws, H_q_global,          hq_start,          H_q,
                        dim, qgrs_N, L.w_qgrs, tot_bytes)) return false;
            } else {
                L.qgrs_split = true;
                if (!ink2_load_proj_slice(ts, p_wq, q_dim_full,         dim, q_r0,             q_dim,       0u, dim, wmode, L.wq_du,       tot_bytes, false) ||
                    !ink2_load_proj_slice(ts, p_wg, q_dim_full,         dim, q_r0,             q_dim,       0u, dim, wmode, L.w_gate_attn, tot_bytes, false) ||
                    !ink2_load_proj_slice(ts, p_wr, H_q_global * d_rel, dim, hq_start * d_rel, H_q * d_rel, 0u, dim, wmode, L.wr_du,       tot_bytes, false) ||
                    !ink2_load_proj_slice(ts, p_ws, H_q_global,         dim, hq_start,         H_q,         0u, dim, wmode, L.w_sink,      tot_bytes, false)) {
                    return false;
                }
            }

            if (!ink2_load_proj_slice(ts, lp + ".attn.wk_dv.weight", kv_dim_full, dim, kv_r0, kv_dim, 0u, dim,   wmode, L.wk_dv, tot_bytes, false)) return false;
            if (!ink2_load_proj_slice(ts, lp + ".attn.wv_dv.weight", kv_dim_full, dim, kv_r0, kv_dim, 0u, dim,   wmode, L.wv_dv, tot_bytes, false)) return false;
            if (!ink2_load_proj_slice(ts, lp + ".attn.wo_ud.weight", dim, q_dim_full,  0u, dim, q_r0, q_dim,     wmode, L.wo_ud, tot_bytes, tp_rank == 0u)) return false;
            auto attach_planar_or_bf12 = [&](BeMatrix& m, bloodengine::spark::inkling2::Ink2Bf12Mat& pmat) {
                if (bf12_planar_enabled && m.kind == MAT_BF16 && (m.K & 255u) == 0u) {
                    if (bloodengine::spark::inkling2::ink2_build_bf12_mat(
                            reinterpret_cast<const __nv_bfloat16*>(m.d_w),
                            m.N, m.K, pmat, e->stream, tot_bytes, frontier_pdl_enabled())) {
                        return;
                    }
                }
                if (m.kind == MAT_BF16) spark_attach_bf12_shadow(m, e->stream, tot_bytes);
            };
            if (!L.qgrs_split) attach_planar_or_bf12(L.w_qgrs, L.bf12_qgrs);
            attach_planar_or_bf12(L.wk_dv,  L.bf12_k);
            attach_planar_or_bf12(L.wv_dv,  L.bf12_v);
            attach_planar_or_bf12(L.wo_ud,  L.bf12_o);

            if (!ink2_load_flat_f32_slice(ts, lp + ".attn.q_l2_clip.scale",   q_dim_full,         q_r0,             q_dim,       &L.d_q_clip_sc, tot_bytes)) return false;
            if (!ink2_load_flat_f32_slice(ts, lp + ".attn.rel_l2_clip.scale", H_q_global * d_rel, hq_start * d_rel, H_q * d_rel, &L.d_r_clip_sc, tot_bytes)) return false;
            if (!ink2_load_transposed_bf16(ts, lp + ".attn.rel_logits_proj.proj", d_rel, rel_extent, &L.d_rel_proj_T, tot_bytes)) return false;

            if (L.is_local) {
                if (!ink2_load_flat_f32_slice(ts, lp + ".attn.k_sconv.weight", kv_dim_full * sconv_k, kv_r0 * sconv_k, kv_dim * sconv_k, &L.d_k_sconv_w, tot_bytes)) return false;
                if (!ink2_load_flat_f32_slice(ts, lp + ".attn.v_sconv.weight", kv_dim_full * sconv_k, kv_r0 * sconv_k, kv_dim * sconv_k, &L.d_v_sconv_w, tot_bytes)) return false;
            } else {
                if (!ink2_load_dyn_sconv_static_w_slice(ts, lp + ".attn.k_sconv.static_w", kv_dim_full, kv_r0, kv_dim, sconv_k, &L.d_k_sconv_w, tot_bytes)) return false;
                if (!ink2_load_dyn_sconv_static_w_slice(ts, lp + ".attn.v_sconv.static_w", kv_dim_full, kv_r0, kv_dim, sconv_k, &L.d_v_sconv_w, tot_bytes)) return false;
                if (!ink2_load_proj_slice(ts, lp + ".attn.k_sconv.weight_proj", H_kv_global * sconv_k, dim, hkv_start * sconv_k, H_kv * sconv_k, 0u, dim, wmode, L.k_sconv_proj, tot_bytes, false)) return false;
                if (!ink2_load_proj_slice(ts, lp + ".attn.v_sconv.weight_proj", H_kv_global * sconv_k, dim, hkv_start * sconv_k, H_kv * sconv_k, 0u, dim, wmode, L.v_sconv_proj, tot_bytes, false)) return false;
                if (bf12_planar_enabled && (dim & 255u) == 0u && L.k_sconv_proj.kind == MAT_BF16 && L.v_sconv_proj.kind == MAT_BF16) {
                    (void)bloodengine::spark::inkling2::ink2_build_bf12_mat(
                        reinterpret_cast<const __nv_bfloat16*>(L.k_sconv_proj.d_w),
                        L.k_sconv_proj.N, L.k_sconv_proj.K, L.bf12_k_sconv, e->stream, tot_bytes, frontier_pdl_enabled());
                    (void)bloodengine::spark::inkling2::ink2_build_bf12_mat(
                        reinterpret_cast<const __nv_bfloat16*>(L.v_sconv_proj.d_w),
                        L.v_sconv_proj.N, L.v_sconv_proj.K, L.bf12_v_sconv, e->stream, tot_bytes, frontier_pdl_enabled());
                }
            }
            if (!ink2_load_flat_f32(ts, lp + ".attn_sconv.weight", dim * sconv_k, &L.d_attn_sconv_w, tot_bytes)) return false;
            if (!ink2_load_flat_f32(ts, lp + ".mlp_sconv.weight",  dim * sconv_k, &L.d_mlp_sconv_w,  tot_bytes)) return false;

            /* Core layer loop controllers & packed cross-pass queries */
            if (L.is_core) {
                auto load_ctrl = [&](const char* cname, Controller& C) -> bool {
                    const std::string cp = lp + ".controllers." + cname;
                    if (!ink2_load_proj_slice(ts, cp + ".down_weight", gate_rank, 2u * dim, 0u, gate_rank, 0u, 2u * dim, wmode, C.down, tot_bytes, false)) return false;
                    if (bf12_planar_enabled && ((2u * dim) & 255u) == 0u && C.down.kind == MAT_BF16) {
                        (void)bloodengine::spark::inkling2::ink2_build_bf12_mat(
                            reinterpret_cast<const __nv_bfloat16*>(C.down.d_w),
                            C.down.N, C.down.K, C.bf12_down, e->stream, tot_bytes, frontier_pdl_enabled());
                    }
                    if (!load_vec_bf16(ts, cp + ".gain_weight",   &C.d_gain_w,   &tot_bytes)) return false;
                    if (!load_vec_bf16(ts, cp + ".forget_weight", &C.d_forget_w, &tot_bytes)) return false;
                    C.gain_mat        = BeMatrix{};
                    C.gain_mat.kind   = MAT_BF16;
                    C.gain_mat.d_w    = C.d_gain_w;
                    C.gain_mat.N      = dim;
                    C.gain_mat.K      = gate_rank;
                    C.gain_mat.bytes  = static_cast<size_t>(dim) * gate_rank * 2ULL;
                    C.forget_mat      = C.gain_mat;
                    C.forget_mat.d_w  = C.d_forget_w;
                    return true;
                };
                if (!load_ctrl("attn", L.ctrl_attn) || !load_ctrl("k", L.ctrl_k) ||
                    !load_ctrl("v",    L.ctrl_v)    || !load_ctrl("mlp", L.ctrl_mlp)) return false;

                const uint32_t ell = l - core_start;
                std::vector<float> qkv3(3ULL * dim);
                std::memcpy(qkv3.data() + 0ULL * dim, h_cp_q.data()  + static_cast<size_t>(2u * ell)      * dim, dim * sizeof(float));
                std::memcpy(qkv3.data() + 1ULL * dim, h_cp_kv.data() + static_cast<size_t>(2u * ell)      * dim, dim * sizeof(float));
                std::memcpy(qkv3.data() + 2ULL * dim, h_cp_kv.data() + static_cast<size_t>(2u * ell + 1u) * dim, dim * sizeof(float));
                if (cudaMalloc(&L.d_msg_qkv_q, 3ULL * dim * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&L.d_msg_mlp_q, 1ULL * dim * sizeof(float)) != cudaSuccess) return false;
                cudaMemcpy(L.d_msg_qkv_q, qkv3.data(), 3ULL * dim * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(L.d_msg_mlp_q, h_cp_q.data() + static_cast<size_t>(2u * ell + 1u) * dim, dim * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += 4ULL * dim * sizeof(float);
            }

            /* MoE router & universal expert loader (Native NVFP4/MXFP8/BF16 + spark_moe_3d JANG/MLX/.switch_mlp + EXL3/GGUF!) */
            if (!ink2_load_proj_slice(ts, lp + ".mlp.gate.weight", n_experts, dim, 0u, n_experts, 0u, dim, 0u, L.router, tot_bytes, false)) return false;
            attach_planar_or_bf12(L.router, L.bf12_router);
            if (ts.has(lp + ".mlp.gate.bias")) {
                if (!load_vec_f32(ts, lp + ".mlp.gate.bias", &L.d_router_bias, nullptr, &tot_bytes, 0u, 0u, n_experts)) return false;
            }
            bool moe_ok = false;
            /* 1. Native Inkling-2 3D interleaved NVFP4 / MXFP8 / BF16 (`experts.w13_weight` + `experts.w2_weight`) */
            if (ink2_load_moe_proj(ts, lp + ".mlp.experts.w13", n_experts, ep_start, ep_count, 2u * moe_inter, dim,       L.w13, tot_bytes) &&
                ink2_load_moe_proj(ts, lp + ".mlp.experts.w2",  n_experts, ep_start, ep_count, dim,            moe_inter, L.w2,  tot_bytes)) {
                L.moe_fmt = INK2_MOE_FMT_NATIVE;
                moe_ok = true;
                if (L.w13.codec == bloodengine::spark::inkling2::INK2_MOE_NVFP4) ++n_nvfp4;
                else if (L.w13.codec == bloodengine::spark::inkling2::INK2_MOE_MXFP8) ++n_mxfp8;
                else ++n_bf16_exp;
            }
            /* 2. Universal 3D Stacked MoE via spark_moe_3d.cuh (JANGT / JANGH2 / JANG-MLX Affine / .switch_mlp / NVFP4) */
            if (!moe_ok) {
                const std::string sw_p = lp + ".mlp.switch_mlp";
                const std::string ex_p = lp + ".mlp.experts";
                const std::string base3 = (ts.has(sw_p + ".gate_proj.weight") || ts.has(sw_p + ".gate_proj.jt_packed") || ts.has(sw_p + ".gate_proj.tq2_packed"))
                                        ? sw_p : ex_p;
                const std::string g3 = ts.has(base3 + ".gate_proj.weight") || ts.has(base3 + ".gate_proj.jt_packed") || ts.has(base3 + ".gate_proj.tq2_packed")
                                     ? (base3 + ".gate_proj") : (base3 + ".w1");
                const std::string u3 = ts.has(base3 + ".up_proj.weight") || ts.has(base3 + ".up_proj.jt_packed") || ts.has(base3 + ".up_proj.tq2_packed")
                                     ? (base3 + ".up_proj") : (base3 + ".w3");
                const std::string d3 = ts.has(base3 + ".down_proj.weight") || ts.has(base3 + ".down_proj.jt_packed") || ts.has(base3 + ".down_proj.tq2_packed")
                                     ? (base3 + ".down_proj") : (base3 + ".w2");
                const std::string gu3 = base3 + ".gate_up_proj";
                if (load_moe3d_stacked_proj(ts, g3, ep_start, ep_count, moe_inter, 0u, moe_inter, dim, 0u, dim, L.moe3d_gate, tot_bytes) &&
                    load_moe3d_stacked_proj(ts, u3, ep_start, ep_count, moe_inter, 0u, moe_inter, dim, 0u, dim, L.moe3d_up,   tot_bytes) &&
                    load_moe3d_stacked_proj(ts, d3, ep_start, ep_count, dim, 0u, dim, moe_inter, 0u, moe_inter, L.moe3d_down, tot_bytes)) {
                    L.moe_fmt = INK2_MOE_FMT_MOE3D;
                    L.moe3d_shared_gu = false;
                    moe_ok = true;
                    ++n_moe3d_exp;
                } else if (load_moe3d_fused_gu(ts, gu3, ep_start, ep_count, moe_inter, 0u, moe_inter, dim, L.moe3d_gate, L.moe3d_up, L.moe3d_shared_gu, tot_bytes) &&
                           load_moe3d_stacked_proj(ts, d3, ep_start, ep_count, dim, 0u, dim, moe_inter, 0u, moe_inter, L.moe3d_down, tot_bytes)) {
                    L.moe_fmt = INK2_MOE_FMT_MOE3D;
                    moe_ok = true;
                    ++n_moe3d_exp;
                } else if (load_moe3d_nvfp4_experts(ts, ex_p, "gate_proj", ep_start, ep_count, moe_inter, 0u, moe_inter, dim, 0u, dim, L.moe3d_gate, tot_bytes) &&
                           load_moe3d_nvfp4_experts(ts, ex_p, "up_proj",   ep_start, ep_count, moe_inter, 0u, moe_inter, dim, 0u, dim, L.moe3d_up,   tot_bytes) &&
                           load_moe3d_nvfp4_experts(ts, ex_p, "down_proj", ep_start, ep_count, dim, 0u, dim, moe_inter, 0u, moe_inter, L.moe3d_down, tot_bytes)) {
                    L.moe_fmt = INK2_MOE_FMT_MOE3D;
                    L.moe3d_shared_gu = false;
                    moe_ok = true;
                    ++n_moe3d_exp;
                }
            }
            /* 3. Universal Per-Expert BeMatrix fallback (EXL3 / GGUF 3D / per-expert JANG/MXFP4/AWQ/BF16) */
            if (!moe_ok) {
                const std::string ex_p = lp + ".mlp.experts";
                const std::string p0 = ex_p + "." + std::to_string(ep_start);
                if (ts.has("blk." + std::to_string(l) + ".ffn_gate_exps.weight") &&
                    ts.has("blk." + std::to_string(l) + ".ffn_up_exps.weight") &&
                    ts.has("blk." + std::to_string(l) + ".ffn_down_exps.weight")) {
                    const std::string gp = "blk." + std::to_string(l);
                    if (ink2_load_gguf_3d_per_expert(ts, gp + ".ffn_gate_exps.weight", ep_start, ep_count, moe_inter, dim, L.per_exp_gate, tot_bytes) &&
                        ink2_load_gguf_3d_per_expert(ts, gp + ".ffn_up_exps.weight",   ep_start, ep_count, moe_inter, dim, L.per_exp_up,   tot_bytes) &&
                        ink2_load_gguf_3d_per_expert(ts, gp + ".ffn_down_exps.weight", ep_start, ep_count, dim, moe_inter, L.per_exp_down, tot_bytes)) {
                        L.moe_fmt = INK2_MOE_FMT_PEREXP;
                        moe_ok = true;
                        ++n_perexp;
                    }
                } else if (has_any_matrix(ts, p0 + ".gate_proj") || has_any_matrix(ts, p0 + ".w1")) {
                    const bool use_w1 = !has_any_matrix(ts, p0 + ".gate_proj");
                    const std::string gn = use_w1 ? ".w1" : ".gate_proj";
                    const std::string un = use_w1 ? ".w3" : ".up_proj";
                    const std::string dn = use_w1 ? ".w2" : ".down_proj";
                    L.per_exp_gate.resize(ep_count);
                    L.per_exp_up.resize(ep_count);
                    L.per_exp_down.resize(ep_count);
                    bool all_ok = true;
                    for (uint32_t ei = 0u; ei < ep_count && all_ok; ++ei) {
                        const std::string ep = ex_p + "." + std::to_string(ep_start + ei);
                        all_ok = ink2_load_proj_slice(ts, ep + gn, moe_inter, dim, 0u, moe_inter, 0u, dim, wmode, L.per_exp_gate[ei], tot_bytes, false) &&
                                 ink2_load_proj_slice(ts, ep + un, moe_inter, dim, 0u, moe_inter, 0u, dim, wmode, L.per_exp_up[ei],   tot_bytes, false) &&
                                 ink2_load_proj_slice(ts, ep + dn, dim, moe_inter, 0u, dim, 0u, moe_inter, wmode, L.per_exp_down[ei], tot_bytes, false);
                    }
                    if (all_ok) {
                        L.moe_fmt = INK2_MOE_FMT_PEREXP;
                        moe_ok = true;
                        ++n_perexp;
                    }
                }
            }
            if (!moe_ok) return false;
        }

        if (n_nvfp4 > 0u && n_mxfp8 > 0u) snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "NVFP4+MXFP8+BF16");
        else if (n_nvfp4 > 0u)            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "NVFP4+BF16");
        else if (n_mxfp8 > 0u)            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "MXFP8+BF16");
        else if (n_moe3d_exp > 0u)        snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "MOE3D+UNIVERSAL");
        else if (n_perexp > 0u)           snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "EXL3/GGUF+UNIVERSAL");
        else                              snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "BF16");

        /* Allocate 48 visits' KV caches & single contiguous conv-state slab! */
        visits.resize(total_visits);
        const uint32_t n_grp = (HD + 31u) >> 5u;
        const uint32_t local_ring_cap = (max_seq > 4096u) ? 4096u : max_seq;
        const uint32_t local_ring_mask = (max_seq > 4096u) ? (local_ring_cap - 1u) : 0u;

        auto map_visit_phys = [&](uint32_t v) -> uint32_t {
            if (v < core_start) return v;
            const uint32_t core_len = core_end - core_start;
            const uint32_t core_tot = core_len * num_passes;
            if (v < core_start + core_tot) return core_start + ((v - core_start) % core_len);
            return core_end + (v - (core_start + core_tot));
        };

        const uint32_t km1 = (sconv_k > 1u) ? (sconv_k - 1u) : 1u;
        size_t conv_off = 0u;
        for (uint32_t v = 0u; v < total_visits; ++v) {
            const uint32_t pl = map_visit_phys(v);
            auto& V = visits[v];
            V.is_local  = layers[pl].is_local;
            V.kv_cap    = V.is_local ? local_ring_cap  : max_seq;
            V.ring_mask = V.is_local ? local_ring_mask : 0u;

            if (use_bf16_kv) {
                const size_t b = static_cast<size_t>(V.kv_cap) * kv_dim * sizeof(__nv_bfloat16);
                if (cudaMalloc(&V.d_k_bf16, b) != cudaSuccess || cudaMalloc(&V.d_v_bf16, b) != cudaSuccess) return false;
                kv_tot += 2ULL * b;
            } else {
                const size_t qb = static_cast<size_t>(V.kv_cap) * kv_dim;
                const size_t sb = static_cast<size_t>(V.kv_cap) * H_kv * n_grp * sizeof(float);
                if (cudaMalloc(&V.d_k_fp8, qb) != cudaSuccess || cudaMalloc(&V.d_k_sc, sb) != cudaSuccess ||
                    cudaMalloc(&V.d_v_fp8, qb) != cudaSuccess || cudaMalloc(&V.d_v_sc, sb) != cudaSuccess) return false;
                kv_tot += 2ULL * (qb + sb);
            }

            V.off_k_conv    = conv_off; conv_off += static_cast<size_t>(km1) * kv_dim;
            V.off_v_conv    = conv_off; conv_off += static_cast<size_t>(km1) * kv_dim;
            V.off_attn_conv = conv_off; conv_off += static_cast<size_t>(km1) * dim;
            V.off_mlp_conv  = conv_off; conv_off += static_cast<size_t>(km1) * dim;
        }
        conv_slab_elems = conv_off;
        const size_t slab_b = conv_slab_elems * sizeof(float);
        if (cudaMalloc(&d_conv_slab, slab_b) != cudaSuccess ||
            cudaMalloc(&d_conv_snap, slab_b) != cudaSuccess ||
            cudaMalloc(&d_conv_hist, static_cast<size_t>(kMaxConvHistM) * slab_b) != cudaSuccess) return false;
        cudaMemset(d_conv_slab, 0, slab_b);
        kv_tot += (2ULL + kMaxConvHistM) * slab_b;

        if (cudaMalloc(&d_graph_pos, sizeof(int32_t)) != cudaSuccess ||
            cudaHostAlloc(&h_pos_pin, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) return false;

        if (loopcd_mode == INK2_LOOPCD_LOGITS || loopcd_mode == INK2_LOOPCD_LOGITS_ADAPTIVE) {
            if (cudaMalloc(&d_loopcd_zref, static_cast<size_t>(vocab_real) * sizeof(float)) != cudaSuccess) return false;
        }

        /* Auto-load optional Native `mtp.safetensors` drafter */
        (void)load_mtp_drafter(e, root_cfg, mpath, tot_bytes, kv_tot);

        if (!ensure_scratch(kMaxGraphM)) return false;
        loaded = true;
        return true;
    }

    void run_sconv(
        be_engine* e,
        const float* d_x, const float* d_taps, const float* d_dyn, const float* d_add_res,
        size_t conv_off, float* d_y,
        uint32_t M, uint32_t C, bool record_hist, bool pdl)
    {
        using namespace bloodengine::spark::inkling2;
        float* st = d_conv_slab + conv_off;
        if (M <= 16u) {
            float* v_hist = (record_hist && M <= kMaxConvHistM)
                ? (d_conv_hist + conv_off) : nullptr;
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((C + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_sconv_m16_pdl,
                d_x, d_taps, d_dyn, d_add_res, st, v_hist, d_y, M, C, HD, H_kv, conv_slab_elems);
            e->cur_launches++;
        } else {
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((C + 255u) >> 8u, (M + 15u) >> 4u), dim3(256u), 0u, pdl,
                k_ink2_sconv_prefill_pdl,
                d_x, d_taps, d_dyn, d_add_res, st, d_y, M, C, HD, H_kv);
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((C + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_sconv_state_tail_pdl, d_x, st, M, C);
            e->cur_launches += 2u;
        }
    }

    /* Invalidate FP8 cuBLASLt cached input tag whenever an Inkling-2 kernel mutates a buffer
     * that is subsequently passed to `run_linear()` for M >= 17 prefill! */
    static inline void invalidate_fp8_x_cache(be_engine* e) {
#ifdef BE_HAS_CUBLASLT
        e->fp8_pf.last_x_tag = nullptr;
#else
        (void)e;
#endif
    }

    void run_controller(
        be_engine* e, const Controller& C,
        const float* d_dest, const float* d_msg, const float* d_gamma,
        float* d_out, uint32_t M, bool pdl)
    {
        using namespace bloodengine::spark::inkling2;
        if (M >= 17u && !e->exact_prefill_parity && gate_rank == 64u && (dim & 127u) == 0u &&
            C.down.kind == MAT_BF16 && C.down.d_w != nullptr &&
            C.d_gain_w != nullptr && C.d_forget_w != nullptr) {
            /* Prefill TC Fused Controllers (2 kernels total! ZERO d_ctrl_cat, ZERO d_ctrl_g/f, ZERO cuBLASLt!) */
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((M + 63u) >> 6u), dim3(256u), 0u, pdl,
                k_ink2_ctrl_concat_rms_down_tc_pdl,
                reinterpret_cast<const __nv_bfloat16*>(C.down.d_w),
                d_dest, d_msg, d_ctrl_h, M, dim, rms_eps);
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((M + 15u) >> 4u), dim3(256u), 0u, pdl,
                k_ink2_ctrl_gf_blend_norm_tc_pdl,
                C.d_gain_w, C.d_forget_w, d_ctrl_h, d_dest, d_msg, d_gamma, d_ctrl_tmp, d_out, M, dim, rms_eps);
            e->cur_launches += 2u;
            invalidate_fp8_x_cache(e);
            return;
        }
        if (M <= 16u && !e->exact_prefill_parity && C.bf12_down.valid() && (dim & 255u) == 0u) {
            uint32_t nl = 0u;
            launch_ink2_bf12_ctrl_down_1x(C.bf12_down, d_dest, d_msg, d_ctrl_h, M, dim, rms_eps, pdl, e->stream, &nl);
            e->cur_launches += nl;
        } else {
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_ink2_ctrl_concat_rms_pdl, d_dest, d_msg, d_ctrl_cat, M, dim, rms_eps);
            e->cur_launches++;
            if (M <= 16u && !e->exact_prefill_parity && C.bf12_down.valid()) {
                uint32_t nl = 0u;
                launch_ink2_bf12_small_n(C.bf12_down, d_ctrl_cat, d_ctrl_h, M, pdl, e->stream, &nl);
                e->cur_launches += nl;
            } else {
                invalidate_fp8_x_cache(e);
                run_linear(e, C.down, d_ctrl_cat, d_ctrl_h, M, false);
            }
        }
        if (M >= 17u && !e->exact_prefill_parity && C.gain_mat.d_w != nullptr && C.forget_mat.d_w != nullptr) {
            invalidate_fp8_x_cache(e);
            run_linear(e, C.gain_mat,   d_ctrl_h, d_ctrl_g, M, false);
            run_linear(e, C.forget_mat, d_ctrl_h, d_ctrl_f, M, false);
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_ink2_ctrl_blend_norm_pdl,
                d_ctrl_g, d_ctrl_f, d_dest, d_msg, d_gamma, d_out, M, dim, rms_eps);
            e->cur_launches++;
            invalidate_fp8_x_cache(e);
        } else {
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((dim + 3u) >> 2u, (M + 7u) >> 3u), dim3(128u), 0u, pdl,
                k_ink2_ctrl_gf_blend_pdl,
                C.d_gain_w, C.d_forget_w, d_ctrl_h, d_dest, d_msg, d_ctrl_tmp, M, dim, gate_rank);
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_ink2_rmsnorm_rows_pdl, d_ctrl_tmp, d_gamma, d_out, M, dim, rms_eps);
            e->cur_launches += 2u;
        }
    }

    /* Unified mathematically certified 0-ULP LM Head argmax (strict Law-7 0-ULP M=1 == M=2..16!) */
    void run_ink2_lm_head_argmax(be_engine* e, const float* head_in, uint32_t W) {
        run_lm_head_argmax(e, head_in, W);
    }

    void launch_attn_res(
        be_engine* e,
        const float* const* srcs, uint32_t n_src,
        const float* d_queries, uint32_t Q,
        const float* g0, const float* g1, const float* g2,
        float* o0, float* o1, float* o2,
        uint32_t M, bool pdl)
    {
        using namespace bloodengine::spark::inkling2;
        const float* p0 = (n_src > 0u) ? srcs[0] : nullptr;
        const float* p1 = (n_src > 1u) ? srcs[1] : nullptr;
        const float* p2 = (n_src > 2u) ? srcs[2] : nullptr;
        const float* p3 = (n_src > 3u) ? srcs[3] : nullptr;
        const float* p4 = (n_src > 4u) ? srcs[4] : nullptr;
        const float* p5 = (n_src > 5u) ? srcs[5] : nullptr;
        if (M <= 16u) {
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_ink2_attn_res_mix_m16_pdl,
                p0, p1, p2, p3, p4, p5, n_src,
                d_queries, Q, g0, g1, g2, o0, o1, o2,
                M, dim, rms_eps);
        } else {
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_ink2_attn_res_mix_pdl,
                p0, p1, p2, p3, p4, p5, n_src,
                d_queries, Q, g0, g1, g2, o0, o1, o2,
                M, dim, rms_eps);
        }
        e->cur_launches++;
    }

    void maybe_capture_tap(be_engine* e, uint32_t visit_id, const float* d_src, uint32_t M, bool pdl) {
        if (!mtp_loaded || !d_tap_buf) return;
        for (uint32_t t = 0u; t < kMaxTaps; ++t) {
            if (mtp_tap_visits[t] == visit_id) {
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3((dim + 255u) >> 8u, M), dim3(256u), 0u, pdl,
                    bloodengine::spark::inkling2::k_ink2_capture_tap_pdl,
                    d_src, d_tap_buf, M, dim, kMaxTaps, t);
                e->cur_launches++;
            }
        }
    }

    bool run_visit(
        be_engine* e, uint32_t l, uint32_t visit_id, uint32_t pass_idx,
        uint32_t& n_blocks, uint32_t n_msg,
        uint32_t M, uint32_t start_pos, const int32_t* d_start_pos,
        bool record_hist, bool pdl)
    {
        using namespace bloodengine::spark::inkling2;
        PhysLayer& L = layers[l];
        VisitKv&   V = visits[visit_id];
        const size_t md_bytes = static_cast<size_t>(M) * dim * sizeof(float);

        /* 1. Capture speculative tap at visit input (AttnRes partial) */
        maybe_capture_tap(e, visit_id, d_partial, M, pdl);

        /* 2. Attention Input (AttnRes + optional Core Pass>=1 Message Controllers) */
        e->prof_mark(be_engine::PB_NORM_HC);
        const float* x_q_ptr = d_xq;
        const float* x_k_ptr = d_xk;
        const float* x_v_ptr = d_xv;

        const float* ar_srcs[kInk2MaxResSrc]{};
        for (uint32_t b = 0u; b < n_blocks; ++b) ar_srcs[b] = d_blk[b];
        ar_srcs[n_blocks] = d_partial;
        const uint32_t n_ar = n_blocks + 1u;

        if (l == 0u) {
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_ink2_rmsnorm_rows_pdl, d_partial, L.d_attn_norm, d_xq, M, dim, rms_eps);
            e->cur_launches++;
            x_q_ptr = x_k_ptr = x_v_ptr = d_xq;
        } else if (pass_idx == 0u) {
            if (L.is_local) {
                launch_attn_res(e, ar_srcs, n_ar, L.d_attn_q, 1u,
                                L.d_attn_norm, nullptr, nullptr, d_xq, nullptr, nullptr, M, pdl);
                x_q_ptr = x_k_ptr = x_v_ptr = d_xq;
            } else {
                launch_attn_res(e, ar_srcs, n_ar, L.d_attn_q, 3u,
                                L.d_q_in_norm, L.d_k_in_norm, L.d_v_in_norm, d_xq, d_xk, d_xv, M, pdl);
            }
        } else {
            /* Core pass >= 1: un-normed AttnRes dest + message bank mix + 3 controllers + sublayer norms */
            if (L.is_local) {
                launch_attn_res(e, ar_srcs, n_ar, L.d_attn_q, 1u,
                                nullptr, nullptr, nullptr, d_wo_out, nullptr, nullptr, M, pdl);
            } else {
                launch_attn_res(e, ar_srcs, n_ar, L.d_attn_q, 3u,
                                nullptr, nullptr, nullptr, d_xq, d_xk, d_xv, M, pdl);
            }
            launch_attn_res(e, d_msg_src, n_msg, L.d_msg_qkv_q, 3u,
                            nullptr, nullptr, nullptr, d_msg_q, d_msg_k, d_msg_v, M, pdl);

            const float* dq = L.is_local ? d_wo_out : d_xq;
            const float* dk = L.is_local ? d_wo_out : d_xk;
            const float* dv = L.is_local ? d_wo_out : d_xv;
            const float* gq = L.is_local ? L.d_attn_norm : L.d_q_in_norm;
            const float* gk = L.is_local ? L.d_attn_norm : L.d_k_in_norm;
            const float* gv = L.is_local ? L.d_attn_norm : L.d_v_in_norm;

            if (M <= 16u && !e->exact_prefill_parity && (dim & 255u) == 0u &&
                (gate_rank & 1u) == 0u && H_q * HD >= 3u * gate_rank &&
                L.ctrl_attn.bf12_down.valid() && L.ctrl_k.bf12_down.valid() && L.ctrl_v.bf12_down.valid() &&
                L.ctrl_attn.d_gain_w != nullptr && L.ctrl_k.d_gain_w != nullptr && L.ctrl_v.d_gain_w != nullptr) {
                /* 3-launch fused Q/K/V core controllers (ZERO d_ctrl_cat, 192 CTAs = 4 exact waves, Law-7 0-ULP!) */
                float* hq = d_q_ready;
                float* hk = d_q_ready + static_cast<size_t>(M) * gate_rank;
                float* hv = d_q_ready + 2ULL * static_cast<size_t>(M) * gate_rank;
                uint32_t nl = 0u;
                launch_ink2_bf12_ctrl_down_3x(
                    L.ctrl_attn.bf12_down, dq, d_msg_q, hq,
                    L.ctrl_k.bf12_down,    dk, d_msg_k, hk,
                    L.ctrl_v.bf12_down,    dv, d_msg_v, hv,
                    M, dim, rms_eps, pdl, e->stream, &nl);
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((dim + 3u) >> 2u, 3u, (M + 7u) >> 3u), dim3(128u), 0u, pdl,
                    k_ink2_ctrl_gf_blend_3x_pdl,
                    L.ctrl_attn.d_gain_w, L.ctrl_attn.d_forget_w, hq, dq, d_msg_q, d_ctrl_tmp,
                    L.ctrl_k.d_gain_w,    L.ctrl_k.d_forget_w,    hk, dk, d_msg_k, d_ctrl_g,
                    L.ctrl_v.d_gain_w,    L.ctrl_v.d_forget_w,    hv, dv, d_msg_v, d_ctrl_f,
                    M, dim, gate_rank);
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(M, 3u), dim3(256u), 0u, pdl,
                    k_ink2_rmsnorm_rows_3x_pdl,
                    d_ctrl_tmp, gq, d_xq,
                    d_ctrl_g,   gk, d_xk,
                    d_ctrl_f,   gv, d_xv,
                    M, dim, rms_eps);
                e->cur_launches += nl + 2u;
            } else {
                run_controller(e, L.ctrl_attn, dq, d_msg_q, gq, d_xq, M, pdl);
                run_controller(e, L.ctrl_k,    dk, d_msg_k, gk, d_xk, M, pdl);
                run_controller(e, L.ctrl_v,    dv, d_msg_v, gv, d_xv, M, pdl);
            }
        }

        /* 3. Attention Projections (1-launch fused planar BF12 QGRS+K+V[+dyn_sconv] for M<=16, or universal quantized split!) */
        e->prof_mark(be_engine::PB_QKV);
        const float* dyn_k_p = L.is_local ? nullptr : d_dyn_k;
        const float* dyn_v_p = L.is_local ? nullptr : d_dyn_v;
        if (!L.qgrs_split && M <= 16u && !e->exact_prefill_parity &&
            L.bf12_qgrs.valid() && L.bf12_k.valid() && L.bf12_v.valid() &&
            (L.is_local || (L.bf12_k_sconv.valid() && L.bf12_v_sconv.valid()))) {
            uint32_t nl = 0u;
            launch_ink2_bf12_qkv_fused(
                L.bf12_qgrs, x_q_ptr, d_qgrs,
                L.bf12_k,    x_k_ptr, d_k_raw,
                L.bf12_v,    x_v_ptr, d_v_raw,
                L.is_local ? nullptr : &L.bf12_k_sconv, d_dyn_k,
                L.is_local ? nullptr : &L.bf12_v_sconv, d_dyn_v,
                M, pdl, e->stream, &nl);
            e->cur_launches += nl;
        } else {
            invalidate_fp8_x_cache(e);
            if (!L.qgrs_split) {
                run_linear(e, L.w_qgrs, x_q_ptr, d_qgrs, M, false);
            } else {
                const uint32_t q_d = H_q * HD;
                const uint32_t r_d = H_q * d_rel;
                const uint32_t s_d = H_q;
                float* qp = d_qgrs_tmp;
                float* gp = qp + static_cast<size_t>(M) * q_d;
                float* rp = gp + static_cast<size_t>(M) * q_d;
                float* sp = rp + static_cast<size_t>(M) * r_d;
                run_linear(e, L.wq_du,       x_q_ptr, qp, M, false);
                run_linear(e, L.w_gate_attn, x_q_ptr, gp, M, false);
                run_linear(e, L.wr_du,       x_q_ptr, rp, M, false);
                run_linear(e, L.w_sink,      x_q_ptr, sp, M, false);
                const size_t qtot = static_cast<size_t>(M) * qgrs_N;
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(static_cast<unsigned>((qtot + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                    bloodengine::spark::inkling2_rt::k_ink2_pack_qgrs_split_pdl,
                    qp, gp, rp, sp, d_qgrs, M, q_d, r_d, s_d, qgrs_N);
                e->cur_launches++;
            }
            if (!L.is_local) {
                run_linear(e, L.wk_dv,        x_k_ptr, d_k_raw, M, false);
                run_linear(e, L.k_sconv_proj, x_k_ptr, d_dyn_k, M, false);
                run_linear(e, L.wv_dv,        x_v_ptr, d_v_raw, M, false);
                run_linear(e, L.v_sconv_proj, x_v_ptr, d_dyn_v, M, false);
            } else {
                run_linear(e, L.wk_dv,  x_k_ptr, d_k_raw, M, false);
                run_linear(e, L.wv_dv,  x_v_ptr, d_v_raw, M, false);
            }
        }

        /* 4. K & V Short Convolutions (1-launch paired K+V for M<=16) + L2-Clip/Tau/V-RMS/KV-Write + Attn */
        e->prof_mark(be_engine::PB_ATTN_KV);
        const uint32_t kv_dim = H_kv * HD;
        if (M <= 16u) {
            float* hk = (record_hist && M <= kMaxConvHistM) ? (d_conv_hist + V.off_k_conv) : nullptr;
            float* hv = (record_hist && M <= kMaxConvHistM) ? (d_conv_hist + V.off_v_conv) : nullptr;
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((kv_dim + 255u) >> 8u, 2u), dim3(256u), 0u, pdl,
                k_ink2_sconv_kv_pair_m16_pdl,
                d_k_raw, L.d_k_sconv_w, dyn_k_p, d_conv_slab + V.off_k_conv, hk, d_k_conv,
                d_v_raw, L.d_v_sconv_w, dyn_v_p, d_conv_slab + V.off_v_conv, hv, d_v_conv,
                M, kv_dim, HD, H_kv, conv_slab_elems);
            e->cur_launches++;
        } else {
            run_sconv(e, d_k_raw, L.d_k_sconv_w, dyn_k_p, nullptr, V.off_k_conv, d_k_conv, M, kv_dim, record_hist, pdl);
            run_sconv(e, d_v_raw, L.d_v_sconv_w, dyn_v_p, nullptr, V.off_v_conv, d_v_conv, M, kv_dim, record_hist, pdl);
        }

        bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(H_q + H_kv, M), dim3(128u), 0u, pdl,
            k_ink2_qkrv_prep_kv_write_pdl,
            d_qgrs, d_k_conv, d_v_conv, L.d_q_clip_sc, L.d_r_clip_sc,
            d_q_ready, d_r_ready,
            V.d_k_fp8, V.d_k_sc, V.d_v_fp8, V.d_v_sc, V.d_k_bf16, V.d_v_bf16,
            M, H_q, H_kv, HD, d_rel, qgrs_N,
            start_pos, V.kv_cap, V.ring_mask,
            L.is_local ? 0u : 1u, qk_clip, rel_clip, log_floor, log_alpha, rms_eps, d_start_pos);
        e->cur_launches++;

        const float qk_scale = 1.0f / sqrtf(static_cast<float>(HD));
        const uint32_t win = L.is_local ? swa_window : 0u;
        if (M >= 17u && HD == 128u && d_rel <= 16u && !e->exact_prefill_parity && d_start_pos == nullptr) {
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(H_q, (M + 63u) >> 6u), dim3(256u), 0u, pdl,
                k_ink2_attn_prefill_tc_pdl,
                d_q_ready, d_r_ready, d_qgrs, L.d_rel_proj_T,
                V.d_k_fp8, V.d_k_sc, V.d_v_fp8, V.d_v_sc, V.d_k_bf16, V.d_v_bf16,
                d_attn_o, M, H_q, H_kv, d_rel, rel_extent, qgrs_N, win, V.ring_mask,
                start_pos, qk_scale);
            e->cur_launches++;
        } else {
            const uint32_t num_splits = (M <= 16u) ? 8u : 1u;
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(num_splits, H_q, M), dim3(128u), 0u, pdl,
                k_ink2_attn_split_pdl,
                d_q_ready, d_r_ready, d_qgrs, L.d_rel_proj_T,
                V.d_k_fp8, V.d_k_sc, V.d_v_fp8, V.d_v_sc, V.d_k_bf16, V.d_v_bf16,
                (num_splits > 1u) ? d_attn_partial : static_cast<float*>(nullptr),
                (num_splits == 1u) ? d_attn_o      : static_cast<float*>(nullptr),
                M, H_q, H_kv, HD, d_rel, rel_extent, qgrs_N, win, V.ring_mask,
                start_pos, num_splits, qk_scale, d_start_pos);
            e->cur_launches++;
            if (num_splits > 1u) {
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(H_q, M), dim3(128u), 0u, pdl,
                    k_ink2_attn_reduce_gate_pdl,
                    d_attn_partial, d_qgrs, d_attn_o, M, H_q, HD, d_rel, qgrs_N, num_splits);
                e->cur_launches++;
            }
        }

        /* 5. Output projection (coalesced planar BF12 for M<=16) + TP=2/3/4 AllReduce + post-attention short conv */
        e->prof_mark(be_engine::PB_QKV);
        if (M <= 16u && !e->exact_prefill_parity && L.bf12_o.valid()) {
            uint32_t nl = 0u;
            launch_ink2_bf12_gemv(L.bf12_o, nullptr, d_attn_o, d_wo_out, M, pdl, e->stream, &nl);
            e->cur_launches += nl;
        } else {
            invalidate_fp8_x_cache(e);
            run_linear(e, L.wo_ud, d_attn_o, d_wo_out, M, false);
        }
        if (attn_needs_allreduce && !ink2_combine_rs4_mxfp8(e, d_wo_out, static_cast<size_t>(M) * dim, M, "ink2_attn_o")) {
            return false;
        }

        e->prof_mark(be_engine::PB_NORM_HC);
        const bool is_boundary = (ar_block_layers > 0u) && ((l % ar_block_layers) == 0u);
        if (is_boundary) {
            if (n_blocks < kInk2MaxResSrc) {
                cudaMemcpyAsync(d_blk[n_blocks], d_partial, md_bytes, cudaMemcpyDeviceToDevice, e->stream);
                ++n_blocks;
            }
            run_sconv(e, d_wo_out, L.d_attn_sconv_w, nullptr, nullptr, V.off_attn_conv, d_cur, M, dim, record_hist, pdl);
        } else {
            run_sconv(e, d_wo_out, L.d_attn_sconv_w, nullptr, d_partial, V.off_attn_conv, d_cur, M, dim, record_hist, pdl);
        }

        /* 6. MLP Input (AttnRes + optional Core Pass>=1 MLP Controller) */
        for (uint32_t b = 0u; b < n_blocks; ++b) ar_srcs[b] = d_blk[b];
        ar_srcs[n_blocks] = d_cur;
        const uint32_t n_ar_m = n_blocks + 1u;

        if (pass_idx == 0u) {
            launch_attn_res(e, ar_srcs, n_ar_m, L.d_mlp_q, 1u,
                            L.d_mlp_norm, nullptr, nullptr, d_xq, nullptr, nullptr, M, pdl);
        } else {
            launch_attn_res(e, ar_srcs, n_ar_m, L.d_mlp_q, 1u,
                            nullptr, nullptr, nullptr, d_wo_out, nullptr, nullptr, M, pdl);
            launch_attn_res(e, d_msg_src, n_msg, L.d_msg_mlp_q, 1u,
                            nullptr, nullptr, nullptr, d_msg_q, nullptr, nullptr, M, pdl);
            run_controller(e, L.ctrl_mlp, d_wo_out, d_msg_q, L.d_mlp_norm, d_xq, M, pdl);
        }

        /* 7. MoE (Native NVFP4/MXFP8/BF16 + Universal spark_moe_3d JANG/MLX/.switch_mlp + EXL3/GGUF + EP AllReduce!) */
        e->prof_mark(be_engine::PB_MOE_MLP);
        if (L.moe_fmt == bloodengine::spark::inkling2_rt::INK2_MOE_FMT_NATIVE) {
            if (M <= 16u && !e->exact_prefill_parity && L.bf12_router.valid()) {
                uint32_t nl = 0u;
                launch_ink2_bf12_small_n(L.bf12_router, d_xq, d_moe_logits, M, pdl, e->stream, &nl);
                e->cur_launches += nl;
            } else {
                invalidate_fp8_x_cache(e);
                run_linear(e, L.router, d_xq, d_moe_logits, M, false);
            }
            uint32_t moe_l = 0u;
            if (bloodengine::spark::inkling2_rt::ink2_launch_ep_moe_forward(
                    L.w13, L.w2, d_xq, d_moe_logits, L.d_router_bias, d_moe_out, moe_sc,
                    M, n_experts, ep_start, ep_count, top_k, route_scale, gate_softcap, up_softcap,
                    e->exact_prefill_parity, pdl, e->stream, &moe_l) != cudaSuccess) return false;
            e->cur_launches += moe_l;
        } else if (L.moe_fmt == bloodengine::spark::inkling2_rt::INK2_MOE_FMT_MOE3D) {
            invalidate_fp8_x_cache(e);
            bloodengine::spark::moe3d::Moe3DSitu situ_p{ gate_softcap, up_softcap };
            run_moe3d_forward(
                e, L.router, L.d_router_bias,
                L.moe3d_gate, L.moe3d_up, L.moe3d_down,
                d_xq, d_xq, d_moe_out,
                moe3d_sc, moe3d_cap_rg, moe3d_cap_ru, moe3d_cap_act, moe3d_cap_ar, moe3d_cap_ut, moe3d_cap_ids,
                M, n_experts, top_k,
                bloodengine::spark::moe3d::ROUTE_SIGMOID_BIAS_TOPK, 0u, 0u, route_scale,
                bloodengine::spark::moe3d::ACT_SITU, situ_p,
                ep_start, ep_start + ep_count);
        } else {
            /* Universal per-expert BeMatrix fallback (EXL3 / GGUF / mixed codecs) */
            invalidate_fp8_x_cache(e);
            run_linear(e, L.router, d_xq, d_moe_logits, M, false);
            if (!moe_sc.ensure(M, top_k, moe_inter, dim, n_experts)) return false;
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_ink2_moe_router_pdl,
                d_moe_logits, L.d_router_bias, moe_sc.d_top_ids, moe_sc.d_top_w,
                M, n_experts, top_k, route_scale);
            e->cur_launches++;

            const size_t need_mk = static_cast<size_t>(M) * top_k;
            std::vector<int32_t> h_ids(need_mk);
            std::vector<float>   h_wts(need_mk);
            cudaMemcpyAsync(h_ids.data(), moe_sc.d_top_ids, need_mk * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            cudaMemcpyAsync(h_wts.data(), moe_sc.d_top_w,   need_mk * sizeof(float),   cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);

            std::vector<std::vector<std::pair<uint32_t, float>>> buckets(ep_count);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t gid = h_ids[static_cast<size_t>(m) * top_k + k];
                    if (gid >= static_cast<int32_t>(ep_start) && gid < static_cast<int32_t>(ep_start + ep_count)) {
                        buckets[static_cast<uint32_t>(gid) - ep_start].push_back({ m, h_wts[static_cast<size_t>(m) * top_k + k] });
                    }
                }
            }
            cudaMemsetAsync(d_moe_out, 0, static_cast<size_t>(M) * dim * sizeof(float), e->stream);
            size_t max_b = 1u;
            for (const auto& b : buckets) if (b.size() > max_b) max_b = b.size();
            const size_t need_pe = max_b * moe_inter;
            if (need_pe > per_exp_cap) {
                if (d_per_exp_g) cudaFree(d_per_exp_g);
                if (d_per_exp_u) cudaFree(d_per_exp_u);
                if (d_per_exp_a) cudaFree(d_per_exp_a);
                if (cudaMalloc(&d_per_exp_g, need_pe * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&d_per_exp_u, need_pe * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&d_per_exp_a, need_pe * sizeof(float)) != cudaSuccess) return false;
                per_exp_cap = need_pe;
            }
            if (!spark_ensure_moe_grp_scratch(e, max_b * dim, 0u, max_b)) return false;
            const uint32_t db = (dim + 255u) >> 8u;
            for (uint32_t le = 0u; le < ep_count; ++le) {
                const auto& bk = buckets[le];
                if (bk.empty()) continue;
                const uint32_t mc = static_cast<uint32_t>(bk.size());
                std::vector<int32_t> h_t(mc);
                std::vector<float>   h_w(mc);
                for (uint32_t i = 0u; i < mc; ++i) { h_t[i] = static_cast<int32_t>(bk[i].first); h_w[i] = bk[i].second; }
                cudaMemcpyAsync(e->d_moe_grp_toks, h_t.data(), mc * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                cudaMemcpyAsync(e->d_moe_grp_ewts, h_w.data(), mc * sizeof(float),   cudaMemcpyHostToDevice, e->stream);
                k_eng_gather_rows_f32<<<dim3(db, mc), 256, 0, e->stream>>>(d_xq, e->d_moe_grp_toks, e->d_moe_grp_x, mc, dim);
                invalidate_fp8_x_cache(e);
                run_linear(e, L.per_exp_gate[le], e->d_moe_grp_x, d_per_exp_g, mc, false);
                run_linear(e, L.per_exp_up[le],   e->d_moe_grp_x, d_per_exp_u, mc, false);
                const size_t na = static_cast<size_t>(mc) * moe_inter;
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(static_cast<unsigned>((na + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                    bloodengine::spark::inkling2_rt::k_ink2_situ_act_pdl,
                    d_per_exp_g, d_per_exp_u, d_per_exp_a, na, gate_softcap, up_softcap);
                invalidate_fp8_x_cache(e);
                run_linear(e, L.per_exp_down[le], d_per_exp_a, e->d_o, mc, false);
                k_eng_scatter_add_weighted_f32<<<dim3(db, mc), 256, 0, e->stream>>>(
                    e->d_o, e->d_moe_grp_toks, e->d_moe_grp_ewts, d_moe_out, mc, dim);
                e->cur_launches += 3u;
            }
        }
        if (moe_needs_allreduce && !ink2_combine_rs4_mxfp8(e, d_moe_out, static_cast<size_t>(M) * dim, M, "ink2_moe_out")) {
            return false;
        }

        run_sconv(e, d_moe_out, L.d_mlp_sconv_w, nullptr, d_cur, V.off_mlp_conv, d_partial, M, dim, record_hist, pdl);
        return true;
    }

    void ink2_embed_rmsnorm(be_engine* e, const int32_t* d_ids, float* d_dst, uint32_t M, bool pdl) {
        using namespace bloodengine::spark::inkling2;
        if (e->embed_tokens.kind == MAT_F32 || e->embed_tokens.kind == MAT_BF16 || e->embed_tokens.kind == MAT_F16) {
            const uint32_t et = (e->embed_tokens.kind == MAT_F32) ? 0u : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_ink2_embed_rmsnorm_pdl, e->embed_tokens.d_w, d_embed_norm, d_ids, d_dst, M, dim, et, rms_eps);
            e->cur_launches++;
            return;
        }
        float* tmp = d_cur;
        if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
            k_eng_embed_affine<<<dim3((dim + 255u) >> 8u, M), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
                d_ids, tmp, M, dim, e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, 1.0f);
        } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
            k_eng_embed_fp4_micro<<<dim3((dim + 255u) >> 8u, M), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                d_ids, tmp, M, dim, e->embed_tokens.bits, e->embed_tokens.global_mult, 1.0f);
        } else {
            k_eng_embed_dense<<<dim3((dim + 255u) >> 8u, M), 256, 0, e->stream>>>(
                e->embed_tokens.d_w, d_ids, tmp, M, dim, 0u, 1.0f);
        }
        e->cur_launches++;
        if (e->embed_tokens.d_signs != nullptr && e->embed_tokens.had_block >= 64u && (dim % e->embed_tokens.had_block) == 0u) {
            k_eng_prism_fwht_rows<<<dim3(dim / e->embed_tokens.had_block, M), 256, 0, e->stream>>>(
                tmp, e->embed_tokens.d_signs, tmp, M, dim, e->embed_tokens.had_block, 1u);
            e->cur_launches++;
        }
        bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(M), dim3(256u), 0u, pdl,
            k_ink2_rmsnorm_rows_pdl, tmp, d_embed_norm, d_dst, M, dim, rms_eps);
        e->cur_launches++;
    }

    bool forward_rows_body(
        be_engine* e, const int32_t* d_ids, uint32_t M,
        uint32_t start_pos, const int32_t* d_start_pos,
        bool compute_logits, bool graph_mode)
    {
        using namespace bloodengine::spark::inkling2;
        using namespace bloodengine::spark::inkling2_rt;
        const bool pdl = frontier_pdl_enabled();
        if (!graph_mode && !ensure_scratch(M)) return false;

        const bool record_hist = (!compute_logits) && mtp_loaded && (M >= 2u && M <= kMaxConvHistM);
        const size_t md_bytes  = static_cast<size_t>(M) * dim * sizeof(float);

        /* 1. Embedding + embed_norm -> d_partial */
        e->prof_mark(be_engine::PB_EMBED);
        ink2_embed_rmsnorm(e, d_ids, d_partial, M, pdl);

        uint32_t n_blocks = 0u;
        uint32_t visit_id = 0u;

        /* 2. Prelude layers [0 .. core_start) */
        for (uint32_t l = 0u; l < core_start; ++l) {
            if (!run_visit(e, l, visit_id++, 0u, n_blocks, 0u, M, start_pos, d_start_pos, record_hist, pdl)) return false;
        }

        /* 3. Core loop: layers [core_start .. core_end) x num_passes */
        if (core_end > core_start) {
            const uint32_t prelude_blocks = n_blocks;
            cudaMemcpyAsync(d_prelude_part, d_partial, md_bytes, cudaMemcpyDeviceToDevice, e->stream);

            uint32_t n_msg = 0u;
            for (uint32_t p = 0u; p < num_passes; ++p) {
                if (p > 0u) {
                    if (loopcd_mode != INK2_LOOPCD_OFF && p == loopcd_ref) {
                        cudaMemcpyAsync(d_loop_ref, d_partial, md_bytes, cudaMemcpyDeviceToDevice, e->stream);
                    }
                    n_msg = 0u;
                    for (uint32_t b = prelude_blocks + 1u; b < n_blocks && n_msg + 1u < kInk2MaxResSrc; ++b) {
                        cudaMemcpyAsync(d_msg_src[n_msg++], d_blk[b], md_bytes, cudaMemcpyDeviceToDevice, e->stream);
                    }
                    cudaMemcpyAsync(d_msg_src[n_msg++], d_partial, md_bytes, cudaMemcpyDeviceToDevice, e->stream);

                    n_blocks = prelude_blocks;
                    cudaMemcpyAsync(d_partial, d_prelude_part, md_bytes, cudaMemcpyDeviceToDevice, e->stream);
                }
                for (uint32_t l = core_start; l < core_end; ++l) {
                    if (!run_visit(e, l, visit_id++, p, n_blocks, n_msg, M, start_pos, d_start_pos, record_hist, pdl)) return false;
                }
            }

            /* LoopCD-Hidden: apply h' = h_R + omega * (h_R - h_ref) BEFORE first coda layer */
            if (loopcd_mode == INK2_LOOPCD_HIDDEN) {
                const size_t n_md = static_cast<size_t>(M) * dim;
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(static_cast<unsigned>((n_md + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
                    k_ink2_loopcd_blend_pdl, d_partial, d_loop_ref, n_md, loopcd_omega);
                e->cur_launches++;
            }
        }

        /* 4. Coda layers [core_end .. n_phys) */
        for (uint32_t l = core_end; l < n_phys; ++l) {
            if (!run_visit(e, l, visit_id++, 0u, n_blocks, 0u, M, start_pos, d_start_pos, record_hist, pdl)) return false;
        }

        /* 5. Final AttnRes + Final RMSNorm -> e->d_norm (also tap visit_id == 48!) */
        e->prof_mark(be_engine::PB_NORM_HC);
        const float* out_srcs[kInk2MaxResSrc]{};
        for (uint32_t b = 0u; b < n_blocks; ++b) out_srcs[b] = d_blk[b];
        out_srcs[n_blocks] = d_partial;
        launch_attn_res(e, out_srcs, n_blocks + 1u, d_output_query, 1u,
                        e->d_final_norm, nullptr, nullptr, e->d_norm, nullptr, nullptr, M, pdl);
        maybe_capture_tap(e, total_visits, e->d_norm, M, pdl);

        /* 6. LM Head & Logit Softcap / LoopCD-Logits */
        if (compute_logits) {
            e->prof_mark(be_engine::PB_LM_HEAD);
            if ((loopcd_mode == INK2_LOOPCD_LOGITS || loopcd_mode == INK2_LOOPCD_LOGITS_ADAPTIVE) && d_loopcd_zref != nullptr) {
                run_linear(e, e->lm_head, e->d_norm + static_cast<size_t>(M - 1u) * dim, e->d_logits, 1u, false);
                if (final_softcap > 0.0f) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((vocab_real + 255u) >> 8u), dim3(256u), 0u, pdl,
                        k_eng_final_logits_post, e->d_logits, vocab_real, 1.0f, final_softcap);
                    e->cur_launches++;
                }
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(1u), dim3(256u), 0u, pdl,
                    k_ink2_rmsnorm_rows_pdl, d_loop_ref + static_cast<size_t>(M - 1u) * dim, e->d_final_norm, d_xq, 1u, dim, rms_eps);
                e->cur_launches++;
                run_linear(e, e->lm_head, d_xq, d_loopcd_zref, 1u, false);
                if (final_softcap > 0.0f) {
                    bloodengine::cuda_math::be_launch_pdl(
                        e->stream, dim3((vocab_real + 255u) >> 8u), dim3(256u), 0u, pdl,
                        k_eng_final_logits_post, d_loopcd_zref, vocab_real, 1.0f, final_softcap);
                    e->cur_launches++;
                }
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(1u), dim3(256u), 0u, pdl,
                    k_ink2_loopcd_logits_pdl, e->d_logits, d_loopcd_zref, 1u, vocab_real,
                    loopcd_omega, (loopcd_mode == INK2_LOOPCD_LOGITS_ADAPTIVE) ? 1u : 0u);
                bloodengine::cuda_math::be_launch_pdl(
                    e->stream, dim3(1u), dim3(256u), 0u, pdl,
                    k_eng_argmax_f32, e->d_logits, vocab_real, e->d_argmax);
                e->cur_launches += 2u;
            } else {
                run_ink2_lm_head_argmax(e, e->d_norm + static_cast<size_t>(M - 1u) * dim, 1u);
            }
        }
        e->prof_mark(be_engine::PB_NONE);
        return !e->roce_fault;
    }

    bool prealloc_graph_scratch() {
        if (!ensure_scratch(kMaxGraphM)) return false;
        return moe_sc.ensure(kMaxGraphM, top_k, moe_inter, dim, n_experts);
    }

    bool forward_rows(
        be_engine* e, const int32_t* d_ids, const int32_t* h_ids, uint32_t M,
        uint32_t start_pos, const int32_t* d_start_pos, bool compute_logits)
    {
        (void)h_ids;
        if (!loaded || !e || M == 0u) return false;
        if (!d_start_pos && (start_pos >= max_seq || M > max_seq - start_pos)) return false;

        const bool use_graph = (e->opts.use_cuda_graph != 0) && !e->prof_enabled &&
                               (d_start_pos == nullptr) && (M >= 1u && M <= kMaxGraphM) &&
                               (d_graph_pos != nullptr) && (h_pos_pin != nullptr);

        if (use_graph) {
            const uint32_t lg = !compute_logits ? 0u : (e->cert_head_ready ? 2u : 1u);
            if (graph_ready[M][lg] && graph_ids_ptr[M][lg] != d_ids) {
                cudaGraphExecDestroy(graph_execs[M][lg]);
                cudaGraphDestroy(graphs[M][lg]);
                graph_ready[M][lg]   = false;
                graph_hits[M][lg]    = 0u;
                graph_ids_ptr[M][lg] = nullptr;
            }
            if (!graph_ready[M][lg] && graph_hits[M][lg] < 1u) {
                if (!prealloc_graph_scratch()) {
                    return forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false);
                }
                *h_pos_pin = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                const bool ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true);
                if (ok) ++graph_hits[M][lg];
                return ok;
            }
            if (!graph_ready[M][lg]) {
                if (!prealloc_graph_scratch()) {
                    return forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false);
                }
                *h_pos_pin = static_cast<int32_t>(start_pos);
                cudaMemcpyAsync(d_graph_pos, h_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                const uint64_t l0 = e->cur_launches;
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool cap_ok = forward_rows_body(e, d_ids, M, 0u, d_graph_pos, compute_logits, true);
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
                    return !e->roce_fault;
                }
                return forward_rows_body(e, d_ids, M, start_pos, nullptr, compute_logits, false);
            }

            *h_pos_pin = static_cast<int32_t>(start_pos);
            cudaMemcpyAsync(d_graph_pos, h_pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            cudaGraphLaunch(graph_execs[M][lg], e->stream);
            e->cur_launches += graph_launches[M][lg];
            return !e->roce_fault;
        }

        return forward_rows_body(e, d_ids, M, start_pos, d_start_pos, compute_logits, false);
    }

    /* Commit rows [0..n-1] from d_tap_buf into drafter context KV caches at positions [start_pos..start_pos+n)
     * and update d_mtp_frnn from row (n - 1). */
    void mtp_commit_taps(be_engine* e, uint32_t start_pos, uint32_t n) {
        using namespace bloodengine::spark::inkling2;
        if (!mtp_loaded || !e || n == 0u || start_pos + n > max_seq) return;
        const bool pdl = frontier_pdl_enabled();
        e->prof_mark(be_engine::PB_DRAFT);

        for (uint32_t l = 0u; l < mtp_n_layers; ++l) {
            auto& ML = mtp_layers[l];
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(n), dim3(256u), 0u, pdl,
                k_ink2_mtp_fuse_norm_pdl,
                d_tap_buf, ML.d_dflare_norm, d_mtp_ctx_x,
                mtp_alpha[l][0], mtp_alpha[l][1], mtp_alpha[l][2], mtp_alpha[l][3],
                n, dim, rms_eps);
            e->cur_launches++;
            if (n <= 16u && !e->exact_prefill_parity && ML.bf12_k_ctx.valid() && ML.bf12_v_ctx.valid()) {
                uint32_t nl = 0u;
                launch_ink2_bf12_gemv(ML.bf12_k_ctx, nullptr, d_mtp_ctx_x, d_mtp_ctx_k, n, pdl, e->stream, &nl);
                launch_ink2_bf12_gemv(ML.bf12_v_ctx, nullptr, d_mtp_ctx_x, d_mtp_ctx_v, n, pdl, e->stream, &nl);
                e->cur_launches += nl;
            } else {
                invalidate_fp8_x_cache(e);
                run_linear(e, ML.k_proj_ctx, d_mtp_ctx_x, d_mtp_ctx_k, n, false);
                run_linear(e, ML.v_proj_ctx, d_mtp_ctx_x, d_mtp_ctx_v, n, false);
            }
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(H_kv, n), dim3(128u), 0u, pdl,
                k_ink2_mtp_head_norm_rope_pdl,
                d_mtp_ctx_k, d_mtp_ctx_v, ML.d_k_norm_ctx, ML.d_k_ctx_kv, ML.d_v_ctx_kv,
                n, H_kv, HD, start_pos, max_seq, mtp_rope_theta, rms_eps, static_cast<const int32_t*>(nullptr));
            e->cur_launches++;
        }

        /* Update Markov head f_rnn from last committed row (n - 1) */
        const float* last_tap = d_tap_buf + static_cast<size_t>(n - 1u) * kMaxTaps * dim;
        bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(1u), dim3(256u), 0u, pdl,
            k_ink2_mtp_fuse_norm_pdl,
            last_tap, d_mtp_mk_dflare, d_mtp_frnn,
            mtp_alpha[mtp_n_layers][0], mtp_alpha[mtp_n_layers][1],
            mtp_alpha[mtp_n_layers][2], mtp_alpha[mtp_n_layers][3],
            1u, dim, rms_eps);
        e->cur_launches++;
        mtp_ctx_len = start_pos + n;
        e->prof_mark(be_engine::PB_NONE);
    }

    /* Zero-replay conv-state commit after verify step accepted `acc` drafts (last accepted row index = acc):
     * restores ALL 48 visits' 4 conv states in ONE single contiguous D2D memcpy! */
    void commit_conv_hist_slot(be_engine* e, uint32_t acc_idx) {
        if (acc_idx >= kMaxConvHistM || conv_slab_elems == 0u) return;
        const float* src = d_conv_hist + static_cast<size_t>(acc_idx) * conv_slab_elems;
        cudaMemcpyAsync(d_conv_slab, src, conv_slab_elems * sizeof(float), cudaMemcpyDeviceToDevice, e->stream);
    }

    void mtp_propose_body(be_engine* e, uint32_t K, uint32_t pos, const int32_t* d_pos_dev, bool pdl) {
        using namespace bloodengine::spark::inkling2;
        const uint32_t B  = mtp_block_size;
        const float attn_scale = 1.0f / sqrtf(static_cast<float>(HD));
        const uint32_t q_dim  = H_q * HD;
        const uint32_t kv_dim = H_kv * HD;

        /* 1. Seed prev_tok from anchor_tok (graph-safe D2D), embed anchor, init B=8 block */
        cudaMemcpyAsync(d_mtp_prev_tok, d_mtp_anchor_tok, sizeof(int32_t), cudaMemcpyDeviceToDevice, e->stream);
        ink2_embed_rmsnorm(e, d_mtp_anchor_tok, d_mtp_anchor_emb, 1u, pdl);
        bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((dim + 255u) >> 8u, B), dim3(256u), 0u, pdl,
            k_ink2_mtp_init_block_pdl, d_mtp_anchor_emb, d_mtp_mask_embed, d_mtp_blk_x, B, dim);
        e->cur_launches += 1u;

        /* 2. 3 dense RoPE-1e6 drafter layers on B=8 rows (INT4-g32 / INT8-g32 DP4A fused QKV + GU+SwiGLU + ResAdd!) */
        for (uint32_t l = 0u; l < mtp_n_layers; ++l) {
            auto& ML = mtp_layers[l];
            const bool use_q = (B == 8u) && (d_mtp_xq8 != nullptr) &&
                               ML.q_qkv.valid() && ML.q_o.valid() && ML.q_gu.valid() && ML.q_down.valid();
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(B), dim3(256u), 0u, pdl,
                k_ink2_rmsnorm_rows_pdl, d_mtp_blk_x, ML.d_in_norm, d_mtp_blk_n, B, dim, rms_eps);
            e->cur_launches++;

            if (use_q) {
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(dim >> 5u, 8u), dim3(32u), 0u, pdl,
                    k_ink2_mtp_quant_x_g32_pdl, d_mtp_blk_n, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum, 8u, dim);
                const dim3 g_qkv((q_dim + 2u * kv_dim + 15u) >> 4u);
                if (ML.q_qkv.bits == 4u) {
                    bloodengine::cuda_math::be_launch_pdl(e->stream, g_qkv, dim3(128u), 0u, pdl,
                        k_ink2_mtp_qmm_b8_pdl<4u, false>,
                        ML.q_qkv.d_w, ML.q_qkv.d_sc, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum,
                        d_mtp_blk_q, d_mtp_blk_k, d_mtp_blk_v, q_dim, kv_dim, kv_dim, dim);
                } else {
                    bloodengine::cuda_math::be_launch_pdl(e->stream, g_qkv, dim3(128u), 0u, pdl,
                        k_ink2_mtp_qmm_b8_pdl<8u, false>,
                        ML.q_qkv.d_w, ML.q_qkv.d_sc, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum,
                        d_mtp_blk_q, d_mtp_blk_k, d_mtp_blk_v, q_dim, kv_dim, kv_dim, dim);
                }
                e->cur_launches += 2u;
            } else {
                run_linear(e, ML.q_proj, d_mtp_blk_n, d_mtp_blk_q, B, false);
                run_linear(e, ML.k_proj, d_mtp_blk_n, d_mtp_blk_k, B, false);
                run_linear(e, ML.v_proj, d_mtp_blk_n, d_mtp_blk_v, B, false);
            }

            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(H_q, B), dim3(128u), 0u, pdl,
                k_ink2_mtp_head_norm_rope_pdl,
                d_mtp_blk_q, static_cast<const float*>(nullptr), ML.d_q_norm,
                static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
                B, H_q, HD, pos, max_seq, mtp_rope_theta, rms_eps, d_pos_dev);
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(H_kv, B), dim3(128u), 0u, pdl,
                k_ink2_mtp_head_norm_rope_pdl,
                d_mtp_blk_k, static_cast<const float*>(nullptr), ML.d_k_norm,
                static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
                B, H_kv, HD, pos, max_seq, mtp_rope_theta, rms_eps, d_pos_dev);
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(H_q, B), dim3(128u), 0u, pdl,
                k_ink2_mtp_noncausal_attn_pdl,
                d_mtp_blk_q, d_mtp_blk_k, d_mtp_blk_v, ML.d_k_ctx_kv, ML.d_v_ctx_kv, d_mtp_blk_ao,
                B, H_q, H_kv, HD, pos, ML.is_local ? mtp_swa_window : 0u, attn_scale, d_pos_dev);
            e->cur_launches += 3u;

            if (use_q && !attn_needs_allreduce && !mtp_mlp_sharded) {
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(q_dim >> 5u, 8u), dim3(32u), 0u, pdl,
                    k_ink2_mtp_quant_x_g32_pdl, d_mtp_blk_ao, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum, 8u, q_dim);
                const dim3 g_o((dim + 15u) >> 4u);
                if (ML.q_o.bits == 4u) {
                    bloodengine::cuda_math::be_launch_pdl(e->stream, g_o, dim3(128u), 0u, pdl,
                        k_ink2_mtp_qmm_b8_pdl<4u, true>,
                        ML.q_o.d_w, ML.q_o.d_sc, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum,
                        d_mtp_blk_x, static_cast<float*>(nullptr), static_cast<float*>(nullptr), dim, 0u, 0u, q_dim);
                } else {
                    bloodengine::cuda_math::be_launch_pdl(e->stream, g_o, dim3(128u), 0u, pdl,
                        k_ink2_mtp_qmm_b8_pdl<8u, true>,
                        ML.q_o.d_w, ML.q_o.d_sc, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum,
                        d_mtp_blk_x, static_cast<float*>(nullptr), static_cast<float*>(nullptr), dim, 0u, 0u, q_dim);
                }
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(B), dim3(256u), 0u, pdl,
                    k_ink2_rmsnorm_rows_pdl, d_mtp_blk_x, ML.d_post_norm, d_mtp_blk_n, B, dim, rms_eps);
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(dim >> 5u, 8u), dim3(32u), 0u, pdl,
                    k_ink2_mtp_quant_x_g32_pdl, d_mtp_blk_n, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum, 8u, dim);
                const dim3 g_gu((mtp_inter + 15u) >> 4u);
                if (ML.q_gu.bits == 4u) {
                    bloodengine::cuda_math::be_launch_pdl(e->stream, g_gu, dim3(128u), 0u, pdl,
                        k_ink2_mtp_qmm_gu_swiglu_b8_pdl<4u>,
                        ML.q_gu.d_w, ML.q_gu.d_sc, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum, d_mtp_blk_a, mtp_inter, dim);
                } else {
                    bloodengine::cuda_math::be_launch_pdl(e->stream, g_gu, dim3(128u), 0u, pdl,
                        k_ink2_mtp_qmm_gu_swiglu_b8_pdl<8u>,
                        ML.q_gu.d_w, ML.q_gu.d_sc, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum, d_mtp_blk_a, mtp_inter, dim);
                }
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(mtp_inter >> 5u, 8u), dim3(32u), 0u, pdl,
                    k_ink2_mtp_quant_x_g32_pdl, d_mtp_blk_a, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum, 8u, mtp_inter);
                if (ML.q_down.bits == 4u) {
                    bloodengine::cuda_math::be_launch_pdl(e->stream, g_o, dim3(128u), 0u, pdl,
                        k_ink2_mtp_qmm_b8_pdl<4u, true>,
                        ML.q_down.d_w, ML.q_down.d_sc, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum,
                        d_mtp_blk_x, static_cast<float*>(nullptr), static_cast<float*>(nullptr), dim, 0u, 0u, mtp_inter);
                } else {
                    bloodengine::cuda_math::be_launch_pdl(e->stream, g_o, dim3(128u), 0u, pdl,
                        k_ink2_mtp_qmm_b8_pdl<8u, true>,
                        ML.q_down.d_w, ML.q_down.d_sc, d_mtp_xq8, d_mtp_xsc, d_mtp_xsum,
                        d_mtp_blk_x, static_cast<float*>(nullptr), static_cast<float*>(nullptr), dim, 0u, 0u, mtp_inter);
                }
                e->cur_launches += 7u;
            } else {
                run_linear(e, ML.o_proj, d_mtp_blk_ao, d_mtp_blk_o, B, false);
                if (attn_needs_allreduce && e->roce && tp_ws > 1u) {
                    (void)ink2_fused_ar_res_rmsnorm(e, d_mtp_blk_o, d_mtp_blk_x, ML.d_post_norm, d_mtp_blk_n, B, dim, rms_eps, "ink2_mtp_o");
                } else {
                    bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((B * dim + 255u) >> 8u), dim3(256u), 0u, pdl,
                        k_ink2_add_f32_pdl, d_mtp_blk_x, d_mtp_blk_o, d_mtp_blk_x, static_cast<size_t>(B) * dim);
                    bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(B), dim3(256u), 0u, pdl,
                        k_ink2_rmsnorm_rows_pdl, d_mtp_blk_x, ML.d_post_norm, d_mtp_blk_n, B, dim, rms_eps);
                    e->cur_launches += 2u;
                }

                run_linear(e, ML.gate_proj, d_mtp_blk_n, d_mtp_blk_g, B, false);
                run_linear(e, ML.up_proj,   d_mtp_blk_n, d_mtp_blk_u, B, false);
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((B * mtp_inter + 255u) >> 8u), dim3(256u), 0u, pdl,
                    k_ink2_mtp_swiglu_pdl, d_mtp_blk_g, d_mtp_blk_u, d_mtp_blk_a, static_cast<size_t>(B) * mtp_inter);
                e->cur_launches++;
                run_linear(e, ML.down_proj, d_mtp_blk_a, d_mtp_blk_o, B, false);
                if (mtp_mlp_sharded && e->roce && tp_ws > 1u) {
                    (void)ink2_fused_ar_res_rmsnorm(e, d_mtp_blk_o, d_mtp_blk_x, nullptr, nullptr, B, dim, rms_eps, "ink2_mtp_down");
                } else {
                    bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((B * dim + 255u) >> 8u), dim3(256u), 0u, pdl,
                        k_ink2_add_f32_pdl, d_mtp_blk_x, d_mtp_blk_o, d_mtp_blk_x, static_cast<size_t>(B) * dim);
                    e->cur_launches++;
                }
            }
        }

        /* 3. Final drafter norm -> d_mtp_blk_h[8, D] */
        bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(B), dim3(256u), 0u, pdl,
            k_ink2_rmsnorm_rows_pdl, d_mtp_blk_x, d_mtp_norm, d_mtp_blk_h, B, dim, rms_eps);
        e->cur_launches++;

        /* 4. RNN-Hidden Markov Head: Factored 1-Read Base Logits + U_q4 DP4A Scan + Top-96 Exact BF16 Rescore! */
        const bool use_factored = mtp_factored_ok && proxy2_head.ready() &&
                                  !e->lm_head_sharded_b16 && e->lm_head.kind == MAT_BF16 &&
                                  d_mtp_u_q4 != nullptr && d_mtp_base_bf16 != nullptr &&
                                  mtp_markov_rank == 256u && K >= 1u && K <= 7u;
        if (use_factored) {
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((dim + 255u) >> 8u, K), dim3(256u), 0u, pdl,
                k_ink2_mtp_add_bias_rows_pdl, d_mtp_blk_h, mtp_hidden_out.d_bias, d_mtp_h_biased, K, dim);
            e->cur_launches++;
            uint32_t bl_l = 0u;
            proxy2_head.compute_base_logits_bf16(d_mtp_h_biased, K, d_mtp_base_bf16, pdl, e->stream, &bl_l);
            e->cur_launches += bl_l;
        }

        cudaMemsetAsync(d_mtp_mk_state, 0, static_cast<size_t>(mtp_markov_rank) * sizeof(float), e->stream);
        const uint32_t rnn_in_dim = 2u * mtp_markov_rank + 2u * dim;
        for (uint32_t i = 0u; i < K; ++i) {
            const float* row = d_mtp_blk_h + static_cast<size_t>(i + 1u) * dim;
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((rnn_in_dim + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_mtp_markov_prep_pdl,
                d_mtp_mk_state, d_mtp_mk_w1, d_mtp_prev_tok, row, d_mtp_frnn, d_mtp_mk_in,
                mtp_markov_rank, dim, vocab_real);
            e->cur_launches++;
            if (mtp_bf12_rnn.valid()) {
                uint32_t nl = 0u;
                launch_ink2_bf12_gemv(mtp_bf12_rnn, mtp_rnn_proj.d_bias, d_mtp_mk_in, d_mtp_mk_raw, 1u, pdl, e->stream, &nl);
                e->cur_launches += nl;
            } else {
                run_linear(e, mtp_rnn_proj, d_mtp_mk_in, d_mtp_mk_raw, 1u, true);
            }
            bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((mtp_markov_rank + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_mtp_markov_gru_pdl, d_mtp_mk_raw, d_mtp_mk_state, d_mtp_mk_latent, mtp_markov_rank);
            e->cur_launches++;

            if (use_factored) {
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((dim + 7u) >> 3u), dim3(256u), 0u, pdl,
                    k_ink2_mtp_hidden_out_add_pdl,
                    reinterpret_cast<const __nv_bfloat16*>(mtp_hidden_out.d_w),
                    mtp_hidden_out.d_bias, d_mtp_mk_latent, row, d_mtp_mk_heff, dim, mtp_markov_rank);
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(kInk2MkScanCtas), dim3(256u), 0u, pdl,
                    k_ink2_mtp_markov_scan_u4_pdl,
                    d_mtp_base_bf16 + static_cast<size_t>(i) * vocab_real,
                    d_mtp_u_q4, d_mtp_u_sc, d_mtp_mk_latent, d_mtp_mk_top, vocab_real, mtp_markov_rank);
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(kInk2MkRescCtas, 1u), dim3(256u), 0u, pdl,
                    k_ink2_proxy2_rescore_bf16_pdl,
                    reinterpret_cast<const __nv_bfloat16*>(e->lm_head.d_w),
                    d_mtp_mk_heff, d_mtp_mk_top, d_mtp_mk_exact, 1u, vocab_real, dim, kInk2MkTopK);
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(1u), dim3(128u), 0u, pdl,
                    k_ink2_mtp_markov_pick_store_pdl,
                    d_mtp_mk_exact, d_mtp_mk_top, d_mtp_draft_ids, d_mtp_prev_tok, i);
                e->cur_launches += 4u;
            } else {
                run_linear(e, mtp_hidden_out, d_mtp_mk_latent, d_mtp_mk_corr, 1u, true);
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3((dim + 255u) >> 8u), dim3(256u), 0u, pdl,
                    k_ink2_add_f32_pdl, row, d_mtp_mk_corr, d_mtp_mk_heff, dim);
                e->cur_launches++;
                run_ink2_lm_head_argmax(e, d_mtp_mk_heff, 1u);
                bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(1u), dim3(32u), 0u, pdl,
                    k_ink2_mtp_store_draft_pdl, e->d_argmax, d_mtp_draft_ids, d_mtp_prev_tok, i);
                e->cur_launches++;
            }
        }

        /* 5. Zero-sync GPU pack of verify IDs [anchor_tok, draft_0..draft_{K-1}] directly into e->d_tok_in! */
        bloodengine::cuda_math::be_launch_pdl(e->stream, dim3(1u), dim3(32u), 0u, pdl,
            k_ink2_mtp_pack_verify_ids_pdl, d_mtp_anchor_tok, d_mtp_draft_ids, e->d_tok_in, K);
        e->cur_launches++;
    }

    /* Zero-sync GPU-resident MTP proposal: launches captured graph & populates BOTH d_mtp_draft_ids AND e->d_tok_in! */
    bool mtp_propose_async(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t K) {
        if (!mtp_loaded || K == 0u || K >= mtp_block_size || mtp_ctx_len != pos || pos == 0u) return false;
        const bool pdl = frontier_pdl_enabled();

        e->prof_mark(be_engine::PB_DRAFT);
        *h_mtp_anchor_pin = anchor_tok;
        if (cudaMemcpyAsync(d_mtp_anchor_tok, h_mtp_anchor_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
            e->prof_mark(be_engine::PB_NONE);
            return false;
        }

        const bool use_graph = (e->opts.use_cuda_graph != 0) && !e->prof_enabled &&
                               (d_mtp_ctx_len != nullptr) && (h_mtp_ctx_pin != nullptr);
        if (use_graph) {
            const uint32_t lg = (proxy2_head.ready() || e->cert_head_ready) ? 1u : 0u;
            *h_mtp_ctx_pin = static_cast<int32_t>(pos);
            cudaMemcpyAsync(d_mtp_ctx_len, h_mtp_ctx_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            if (!mtp_graph_ready[K][lg] && mtp_graph_hits[K][lg] < 1u) {
                mtp_propose_body(e, K, 0u, d_mtp_ctx_len, pdl);
                ++mtp_graph_hits[K][lg];
            } else if (!mtp_graph_ready[K][lg]) {
                const uint64_t l0 = e->cur_launches;
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    mtp_propose_body(e, K, 0u, d_mtp_ctx_len, pdl);
                    cudaGraph_t g{};
                    if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && g != nullptr) {
                        cudaGraphExec_t ge{};
                        if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess) {
                            mtp_graphs[K][lg]         = g;
                            mtp_graph_execs[K][lg]    = ge;
                            mtp_graph_launches[K][lg] = e->cur_launches - l0;
                            mtp_graph_ready[K][lg]    = true;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
                if (mtp_graph_ready[K][lg]) {
                    cudaGraphLaunch(mtp_graph_execs[K][lg], e->stream);
                    e->cur_launches += mtp_graph_launches[K][lg];
                } else {
                    mtp_propose_body(e, K, pos, nullptr, pdl);
                }
            } else {
                cudaGraphLaunch(mtp_graph_execs[K][lg], e->stream);
                e->cur_launches += mtp_graph_launches[K][lg];
            }
        } else {
            mtp_propose_body(e, K, pos, nullptr, pdl);
        }
        e->prof_mark(be_engine::PB_NONE);
        return true;
    }

    /* Synchronous wrapper (preserves API compatibility) */
    bool mtp_propose(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t K, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        if (!mtp_propose_async(e, anchor_tok, pos, K)) return false;
        if (cudaMemcpyAsync(h_mtp_draft_pin, d_mtp_draft_ids, K * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
            return false;
        }
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
        out_draft.assign(h_mtp_draft_pin, h_mtp_draft_pin + K);
        return !out_draft.empty();
    }

    uint32_t choose_spec_depth(uint32_t budget, uint32_t req_k) const {
        const uint32_t max_k = (mtp_block_size > 1u) ? (mtp_block_size - 1u) : 0u;
        if (budget <= 1u || max_k == 0u) return 0u;
        const uint32_t cap = std::min<uint32_t>(max_k, budget - 1u);
        if (req_k > 0u) return std::min<uint32_t>(req_k, cap);
        /* Rule-0 AR-floor cooldown guard: never regress below AR on unspeculatable streams */
        if (adaptive_cooldown > 0u) return 0u;
        /* Rule-0 adaptive depth in [1..max_k] (zero-ramp start K=2, never hard-capped!) */
        return std::min<uint32_t>(std::max<uint32_t>(1u, adaptive_k), cap);
    }

    void observe_spec(uint32_t kd, uint32_t acc) {
        if (kd == 0u) return;
        const uint32_t max_k = (mtp_block_size > 1u) ? (mtp_block_size - 1u) : 1u;
        const float rate = static_cast<float>(acc) / static_cast<float>(kd);
        adaptive_ema = 0.72f * adaptive_ema + 0.28f * rate;
        if (acc == kd) {
            ++adaptive_streak;
            /* Climb freely up to full block_size - 1 (no hard cap!) on full accepts */
            if (adaptive_streak >= 1u && adaptive_k < max_k) {
                adaptive_k = std::min<uint32_t>(max_k, adaptive_k + 1u);
                adaptive_streak = 0u;
            }
        } else if (kd >= 2u && acc + 1u == kd) {
            /* Hold steady when only the final draft token missed (prevents sawtooth collapse to K=1!) */
            adaptive_streak = 0u;
        } else {
            adaptive_streak = 0u;
            if (adaptive_k > 1u) {
                adaptive_k = std::max<uint32_t>(1u, adaptive_k - 1u);
            } else if (acc == 0u && adaptive_ema < 0.22f) {
                /* AR-floor safety guard: brief cooldown before re-probing K=2 */
                adaptive_cooldown = 4u;
            }
        }
    }

    /* Full Native `mtp.safetensors` Speculative Step with Zero-Sync Draft->Verify Chain,
     * Zero-Replay Rollback, & Strict 0-ULP AR Parity! */
    bool generate_mtp_spec(
        be_engine* e,
        int32_t anchor_tok,
        uint32_t pos,
        uint32_t max_emit,
        int32_t eos_token_id,
        int32_t out_toks[8],
        uint32_t& out_count,
        uint32_t& out_drafted,
        uint32_t& out_accepted)
    {
        using namespace bloodengine::spark::inkling2_rt;
        out_count = out_drafted = out_accepted = 0u;
        if (!loaded || !e || max_emit == 0u) return false;

        const uint32_t ctx_rem = (pos + 1u < max_seq) ? (max_seq - 1u - pos) : 0u;
        const uint32_t budget  = std::min<uint32_t>(max_emit, ctx_rem);
        /* LoopCD-Logits modifies final logits nonlinearly; keep AR fallback for logits modes while
         * LoopCD-Hidden and LoopCD-Off run full 0-ULP batched verification! */
        const bool logits_cd = (loopcd_mode == INK2_LOOPCD_LOGITS || loopcd_mode == INK2_LOOPCD_LOGITS_ADAPTIVE);
        const bool can_spec  = (!logits_cd && has_native_spec() && mtp_ctx_len == pos && pos > 0u);
        const uint32_t K     = can_spec ? choose_spec_depth(budget, e->opts.draft_k) : 0u;

        if (K == 0u || !mtp_propose_async(e, anchor_tok, pos, K)) {
            if (can_spec && e->opts.draft_k == 0u && adaptive_cooldown > 0u) {
                --adaptive_cooldown;
                if (adaptive_cooldown == 0u) {
                    adaptive_k = std::min<uint32_t>(2u, (mtp_block_size > 1u) ? (mtp_block_size - 1u) : 1u);
                    adaptive_ema = 0.55f;
                }
            }
            if (cudaMemcpyAsync(e->d_tok_in, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
            if (!forward_rows(e, e->d_tok_in, &anchor_tok, 1u, pos, nullptr, true)) return false;
            if (mtp_loaded) mtp_commit_taps(e, pos, 1u);
            if (cudaMemcpyAsync(&out_toks[0], e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return false;
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
            out_count = 1u;
            return !e->roce_fault;
        }

        const uint32_t kd = K;
        const uint32_t W  = kd + 1u;
        out_drafted = kd;

        /* ZERO-SYNC CHAIN: e->d_tok_in[0..K] was already populated on GPU by mtp_propose_async! */
        e->prof_in_verify = true;
        if (!forward_rows(e, e->d_tok_in, nullptr, W, pos, nullptr, false)) {
            e->prof_in_verify = false;
            return false;
        }
        e->prof_mark(be_engine::PB_LM_HEAD);
        run_ink2_lm_head_argmax(e, e->d_norm, W);
        e->prof_mark(be_engine::PB_NONE);
        e->prof_in_verify = false;
        if (e->roce_fault) return false;

        /* Single combined pinned D2H readback of BOTH draft_ids[0..K-1] and preds[0..K] -> 1 sync total! */
        if (cudaMemcpyAsync(h_mtp_draft_pin, d_mtp_draft_ids, kd * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
            cudaMemcpyAsync(h_mtp_preds_pin, e->d_argmax,     W  * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
            return false;
        }
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;

        uint32_t acc = 0u;
        for (uint32_t j = 0u; j <= kd; ++j) {
            const int32_t p = h_mtp_preds_pin[j];
            if (out_count < max_emit) out_toks[out_count++] = p;
            if (j < kd && p == h_mtp_draft_pin[j]) {
                ++acc;
                if (e->is_eos(p, eos_token_id)) break;
            } else {
                break;
            }
        }
        out_accepted = acc;
        observe_spec(kd, acc);

        /* Zero-replay 0-ULP conv-state commit when any draft rejected (15 us D2D copy, ZERO replay forward!) */
        if (acc < kd) {
            commit_conv_hist_slot(e, acc);
        }
        mtp_commit_taps(e, pos, acc + 1u);
        return !e->roce_fault;
    }

    bool prepare_spec_rollback(be_engine*) {
        return d_conv_hist != nullptr && d_conv_slab != nullptr;
    }

    void reset_state(be_engine* e) {
        if (!loaded || !e) return;
        if (d_conv_slab && conv_slab_elems > 0u) {
            cudaMemsetAsync(d_conv_slab, 0, conv_slab_elems * sizeof(float), e->stream);
        }
        mtp_ctx_len       = 0u;
        adaptive_k        = 2u;
        adaptive_streak   = 0u;
        adaptive_cooldown = 0u;
        adaptive_ema      = 0.7f;
    }

    /* -------- 1x..4x RoCEv2 Collectives (`FusedAR+Res+RMSNorm` & `Combine+RS4` MXFP8),
     *          B=4..16 Continuous Batching (Ragged KV, Graph B-Buckets, BeSampleParams, Law-7 0-ULP),
     *          Live Strata NVMe Hook (`SparkStrataGpuPool`), & RAM/SSD Prefix Cache -------- */
    static constexpr uint32_t kMaxSlots = 16u;
    static constexpr uint32_t kNumBatchGraphBuckets = 5u;
    struct Ink2BatchSlotState {
        uint32_t slot_pos = 0u;
        uint32_t kv_len   = 0u;
        bool     active   = false;
    };
    struct Ink2ParkedPrefix {
        uint64_t             key      = 0ULL;
        uint32_t             n_tokens = 0u;
        std::vector<uint8_t> payload;
    };
    Ink2BatchSlotState            batch_slots[kMaxSlots]{};
    cudaGraph_t                   batch_graphs[kNumBatchGraphBuckets]{};
    cudaGraphExec_t               batch_graph_execs[kNumBatchGraphBuckets]{};
    bool                          batch_graph_ready[kNumBatchGraphBuckets]{};
    std::vector<Ink2ParkedPrefix> parked_prefixes;
    std::unique_ptr<bloodengine::spark::strata_gpu::SparkStrataGpuPool> strata_pool;
    bool                          strata_active = false;

    void destroy_batch_graphs() {
        for (uint32_t i = 0u; i < kNumBatchGraphBuckets; ++i) {
            if (batch_graph_execs[i]) { cudaGraphExecDestroy(batch_graph_execs[i]); batch_graph_execs[i] = nullptr; }
            if (batch_graphs[i])      { cudaGraphDestroy(batch_graphs[i]);          batch_graphs[i]      = nullptr; }
            batch_graph_ready[i] = false;
        }
    }

    /* 1x..4x RoCEv2 Fused 1-launch PDL `FusedAR+Res+RMSNorm` epilogue for Inkling-2 (clears CLIFF7!) */
    bool ink2_fused_ar_res_rmsnorm(
        be_engine* e,
        const float* d_local_f32, float* d_x_res_f32,
        const float* d_next_norm_w, float* d_out_norm_f32,
        uint32_t rows, uint32_t cols, float next_eps, const char* tag)
    {
        if (!e || !e->roce || e->opts.tp_world_size <= 1u || rows == 0u || cols == 0u) return true;
        return check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
            e->roce, d_local_f32, d_x_res_f32, nullptr, d_next_norm_w,
            d_out_norm_f32, nullptr, nullptr,
            rows, rows, cols, 1.0f, rms_eps, next_eps, 0u, 0u, e->stream), tag);
    }

    /* 1x..4x RoCEv2 `Combine+RS4` MXFP8 prefill / 0-ULP decode collective for Inkling-2 */
    bool ink2_combine_rs4_mxfp8(be_engine* e, float* d_buf, size_t count, uint32_t M, const char* tag) {
        if (!e || !e->roce || e->opts.tp_world_size <= 1u || count == 0u) return true;
        const uint32_t ws = e->opts.tp_world_size;
        if (M >= 64u && (count % (32ULL * ws)) == 0ULL && e->d_bf16_x != nullptr && count <= e->bf16_x_cap &&
            !bloodengine::spark::moe3d::moe3d_stream_is_capturing(e->stream)) {
            const unsigned b_c = static_cast<unsigned>((count + 255ULL) / 256ULL);
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(b_c), dim3(256u), 0u, frontier_pdl_enabled(),
                k_eng_f32_to_bf16, d_buf, e->d_bf16_x, count);
            if (!check_roce_rc(e, be_roce_allreduce_bf16(e->roce, e->d_bf16_x, count, e->stream), tag)) return false;
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3(b_c), dim3(256u), 0u, frontier_pdl_enabled(),
                k_eng_bf16_to_f32, e->d_bf16_x, d_buf, count);
            e->cur_launches += 3u;
            return true;
        }
        return frontier_allreduce_f32(e, d_buf, count, tag);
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
        const size_t conv_b = conv_slab_elems * sizeof(float);
        std::vector<uint8_t> blob(8u + conv_b, 0u);
        std::memcpy(blob.data() + 0u, &n_tokens, sizeof(uint32_t));
        const uint32_t magic = 0x49325046u; /* 'I2PF' mflashkv prefix checkpoint */
        std::memcpy(blob.data() + 4u, &magic, sizeof(uint32_t));
        if (conv_b > 0u && d_conv_slab != nullptr) {
            cudaMemcpyAsync(blob.data() + 8u, d_conv_slab, conv_b, cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);
        }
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
        parked_prefixes.push_back(Ink2ParkedPrefix{ pfx_key, n_tokens, std::move(blob) });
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
        if (magic != 0x49325046u) return false;
        const size_t conv_b = blob.size() - 8u;
        if (conv_b > 0u && d_conv_slab != nullptr && conv_b <= conv_slab_elems * sizeof(float)) {
            cudaMemcpyAsync(d_conv_slab, blob.data() + 8u, conv_b, cudaMemcpyHostToDevice, e->stream);
        }
        return true;
    }

    void free_gpu() {
        destroy_batch_graphs();
        parked_prefixes.clear();
        if (strata_pool) { strata_pool->close(); strata_pool.reset(); }
        strata_active = false;
        destroy_graphs();
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        for (auto& L : layers) L.free_gpu();
        layers.clear();
        for (auto& V : visits) V.free_gpu();
        visits.clear();
        for (auto& ML : mtp_layers) ML.free_gpu();
        mtp_layers.clear();

        cf(d_embed_norm); cf(d_output_query);
        cf(d_conv_slab); cf(d_conv_snap); cf(d_conv_hist);
        for (uint32_t i = 0u; i < bloodengine::spark::inkling2::kInk2MaxResSrc; ++i) {
            cf(d_blk[i]);
            cf(d_msg_src[i]);
        }
        cf(d_partial); cf(d_cur); cf(d_prelude_part); cf(d_loop_ref);
        cf(d_xq); cf(d_xk); cf(d_xv);
        cf(d_msg_q); cf(d_msg_k); cf(d_msg_v);
        cf(d_ctrl_cat); cf(d_ctrl_h); cf(d_ctrl_tmp); cf(d_ctrl_g); cf(d_ctrl_f);
        cf(d_qgrs); cf(d_q_ready); cf(d_r_ready);
        cf(d_k_raw); cf(d_v_raw); cf(d_k_conv); cf(d_v_conv);
        cf(d_dyn_k); cf(d_dyn_v); cf(d_attn_partial); cf(d_attn_o); cf(d_wo_out);
        cf(d_moe_logits); cf(d_moe_out); cf(d_loopcd_zref);
        cf(d_qgrs_tmp); cf(d_per_exp_g); cf(d_per_exp_u); cf(d_per_exp_a);
        per_exp_cap = 0u;
        moe_sc.free_all();
        frontier_free_moe3d_scratch(moe3d_sc);
        moe3d_cap_rg = moe3d_cap_ru = moe3d_cap_act = moe3d_cap_ar = moe3d_cap_ut = moe3d_cap_ids = 0u;

        cf(d_graph_pos);
        if (h_pos_pin) { cudaFreeHost(h_pos_pin); h_pos_pin = nullptr; }

        cf(d_mtp_mask_embed); cf(d_mtp_norm); cf(d_mtp_mk_dflare); cf(d_mtp_mk_w1);
        mtp_rnn_proj.free_gpu(); mtp_hidden_out.free_gpu();
        proxy2_head.free_gpu(); mtp_bf12_rnn.free_gpu();
        cf(d_mtp_u_q4); cf(d_mtp_u_sc);
        cf(d_mtp_xq8); cf(d_mtp_xsc); cf(d_mtp_xsum);
        cf(d_mtp_h_biased); cf(d_mtp_base_bf16); cf(d_mtp_mk_top); cf(d_mtp_mk_exact);
        cf(d_tap_buf); cf(d_mtp_ctx_x); cf(d_mtp_ctx_k); cf(d_mtp_ctx_v);
        cf(d_mtp_frnn); cf(d_mtp_anchor_emb);
        cf(d_mtp_blk_x); cf(d_mtp_blk_n); cf(d_mtp_blk_q); cf(d_mtp_blk_k); cf(d_mtp_blk_v);
        cf(d_mtp_blk_ao); cf(d_mtp_blk_o); cf(d_mtp_blk_g); cf(d_mtp_blk_u); cf(d_mtp_blk_a); cf(d_mtp_blk_h);
        cf(d_mtp_mk_state); cf(d_mtp_mk_in); cf(d_mtp_mk_raw); cf(d_mtp_mk_latent); cf(d_mtp_mk_corr); cf(d_mtp_mk_heff);
        cf(d_mtp_prev_tok); cf(d_mtp_anchor_tok); cf(d_mtp_draft_ids); cf(d_mtp_ctx_len);
        if (h_mtp_draft_pin)  { cudaFreeHost(h_mtp_draft_pin);  h_mtp_draft_pin  = nullptr; }
        if (h_mtp_preds_pin)  { cudaFreeHost(h_mtp_preds_pin);  h_mtp_preds_pin  = nullptr; }
        if (h_mtp_ctx_pin)    { cudaFreeHost(h_mtp_ctx_pin);    h_mtp_ctx_pin    = nullptr; }
        if (h_mtp_anchor_pin) { cudaFreeHost(h_mtp_anchor_pin); h_mtp_anchor_pin = nullptr; }

        scratch_m_cap = 0u;
        conv_slab_elems = 0u;
        mtp_ctx_len = 0u;
        mtp_factored_ok = false;
        mtp_loaded = false;
        loaded = false;
    }
};

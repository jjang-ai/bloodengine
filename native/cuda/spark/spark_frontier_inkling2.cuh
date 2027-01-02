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

namespace bloodengine::spark::inkling2_rt {

using namespace bloodengine::cuda_math;
using namespace bloodengine::spark::inkling2;

enum Ink2LoopCdMode : uint32_t {
    INK2_LOOPCD_OFF             = 0u,
    INK2_LOOPCD_HIDDEN          = 1u,
    INK2_LOOPCD_LOGITS          = 2u,
    INK2_LOOPCD_LOGITS_ADAPTIVE = 3u,
};

/* Load any multi-axis F32/BF16/F16 tensor flattened to FP32 on GPU (verifies total element count). */
static inline bool ink2_load_flat_f32(
    const TensorStore& ts,
    const std::string& name,
    uint32_t expected_elems,
    float** out_d,
    uint64_t& tot_bytes)
{
    *out_d = nullptr;
    const TensorEntry* te = ts.get(name);
    if (!te) return false;
    uint64_t n = 1ULL;
    for (auto d : te->shape) n *= d;
    if (expected_elems > 0u && n != expected_elems) return false;
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(name, raw)) return false;
    std::vector<float> f32(static_cast<size_t>(n));
    for (size_t i = 0u; i < static_cast<size_t>(n); ++i) {
        f32[i] = host_elem_to_f32(raw.data(), te->dtype, i);
        if (!std::isfinite(f32[i])) return false;
    }
    if (cudaMalloc(out_d, f32.size() * sizeof(float)) != cudaSuccess) { *out_d = nullptr; return false; }
    cudaMemcpy(*out_d, f32.data(), f32.size() * sizeof(float), cudaMemcpyHostToDevice);
    tot_bytes += f32.size() * sizeof(float);
    return true;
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
    out = BeMatrix{};
    const uint32_t total_r = r0 + r1 + r2 + r3;
    if (n_pad < total_r) n_pad = total_r;
    std::vector<uint16_t> hbf(static_cast<size_t>(n_pad) * K, 0u);

    auto read_part = [&](const std::string& name, uint32_t rows, uint32_t row_off) -> bool {
        if (rows == 0u) return true;
        const TensorEntry* te = ts.get(name);
        if (!te || te->shape.size() != 2 || te->shape[0] != rows || te->shape[1] != K) return false;
        const size_t ne = static_cast<size_t>(rows) * K;
        uint16_t* dst = hbf.data() + static_cast<size_t>(row_off) * K;
        if (te->dtype == "BF16") {
            ts.read_named(name, 0ULL, dst, ne * 2ULL);
        } else if (te->dtype == "F32" || te->dtype == "F16") {
            const size_t eb = (te->dtype == "F32") ? 4u : 2u;
            std::vector<uint8_t> raw(ne * eb);
            ts.read_named(name, 0ULL, raw.data(), raw.size());
            for (size_t i = 0u; i < ne; ++i) dst[i] = host_f32_to_bf16(host_elem_to_f32(raw.data(), te->dtype, i));
        } else {
            return false;
        }
        return true;
    };

    if (!read_part(n0, r0, 0u) ||
        !read_part(n1, r1, r0) ||
        !read_part(n2, r2, r0 + r1) ||
        !read_part(n3, r3, r0 + r1 + r2)) return false;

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

/* Load [4, C] newest-first dynamic static_w transposed to [C, 4] newest-first F32! */
static inline bool ink2_load_dyn_sconv_static_w(
    const TensorStore& ts,
    const std::string& name,
    uint32_t C, uint32_t K_conv,
    float** out_d,
    uint64_t& tot_bytes)
{
    *out_d = nullptr;
    const TensorEntry* te = ts.get(name);
    if (!te || te->shape.size() != 2 || te->shape[0] != K_conv || te->shape[1] != C) return false;
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(name, raw)) return false;
    std::vector<float> dst(static_cast<size_t>(C) * K_conv);
    for (uint32_t lag = 0u; lag < K_conv; ++lag) {
        for (uint32_t c = 0u; c < C; ++c) {
            dst[static_cast<size_t>(c) * K_conv + lag] =
                host_elem_to_f32(raw.data(), te->dtype, static_cast<size_t>(lag) * C + c);
        }
    }
    const size_t nb = dst.size() * sizeof(float);
    if (cudaMalloc(out_d, nb) != cudaSuccess) { *out_d = nullptr; return false; }
    cudaMemcpy(*out_d, dst.data(), nb, cudaMemcpyHostToDevice);
    tot_bytes += nb;
    return true;
}

/* Load 3D stacked MoE projection (NVFP4 / MXFP8 / BF16) natively with ZERO CPU dequant! */
static inline bool ink2_load_moe_proj(
    const TensorStore& ts,
    const std::string& base, /* e.g. "model.llm.layers.0.mlp.experts.w13" */
    uint32_t E, uint32_t N, uint32_t K,
    Ink2MoeProj& out,
    uint64_t& tot_bytes)
{
    out = Ink2MoeProj{};
    const std::string wname = base + "_weight";
    const std::string sname = base + "_weight_scale";
    const TensorEntry* pw = ts.get(wname);
    if (!pw || pw->shape.size() != 3 || pw->shape[0] != E || pw->shape[1] != N) return false;

    const TensorEntry* ps = ts.get(sname);

    /* 1. Native ModelOpt NVFP4: U8 [E, N, K/2] + F8_E4M3/U8 [E, N, K/16] + amax[E] / denom[1] */
    if (ps && pw->dtype == "U8" && (K & 31u) == 0u &&
        pw->shape[2] == (K >> 1u) &&
        ps->shape.size() == 3 && ps->shape[0] == E && ps->shape[1] == N && ps->shape[2] == (K >> 4u))
    {
        const size_t wb = static_cast<size_t>(E) * N * (K >> 1u);
        const size_t sb = static_cast<size_t>(E) * N * (K >> 4u);
        std::vector<uint8_t> hw(wb);
        std::vector<uint8_t> hs(sb);
        ts.read_named(wname, 0ULL, hw.data(), wb);
        ts.read_named(sname, 0ULL, hs.data(), sb);

        std::vector<float> h_outer(E, 1.0f);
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
            if (ts.read_tensor_host(base + "_weight_amax", ra) && pa->shape.size() == 1 && pa->shape[0] == E) {
                for (uint32_t e = 0u; e < E; ++e) {
                    h_outer[e] = host_elem_to_f32(ra.data(), pa->dtype, e) / denom;
                }
            }
        }

        void *d_w = nullptr, *d_s = nullptr;
        float* d_o = nullptr;
        if (cudaMalloc(&d_w, wb) != cudaSuccess ||
            cudaMalloc(&d_s, sb) != cudaSuccess ||
            cudaMalloc(&d_o, E * sizeof(float)) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_s) cudaFree(d_s);
            if (d_o) cudaFree(d_o);
            return false;
        }
        cudaMemcpy(d_w, hw.data(), wb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_s, hs.data(), sb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_o, h_outer.data(), E * sizeof(float), cudaMemcpyHostToDevice);
        tot_bytes += wb + sb + E * sizeof(float);

        out.codec   = INK2_MOE_NVFP4;
        out.E       = E;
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
        ps->shape.size() == 3 && ps->shape[0] == E && ps->shape[1] == N && ps->shape[2] == (K >> 5u) &&
        (ps->dtype == "U8" || ps->dtype == "F8_E8M0"))
    {
        const size_t wb = static_cast<size_t>(E) * N * K;
        const size_t sb = static_cast<size_t>(E) * N * (K >> 5u);
        std::vector<uint8_t> hw(wb);
        std::vector<uint8_t> hs(sb);
        ts.read_named(wname, 0ULL, hw.data(), wb);
        ts.read_named(sname, 0ULL, hs.data(), sb);

        void *d_w = nullptr, *d_s = nullptr;
        if (cudaMalloc(&d_w, wb) != cudaSuccess || cudaMalloc(&d_s, sb) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_s) cudaFree(d_s);
            return false;
        }
        cudaMemcpy(d_w, hw.data(), wb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_s, hs.data(), sb, cudaMemcpyHostToDevice);
        tot_bytes += wb + sb;

        out.codec   = INK2_MOE_MXFP8;
        out.E       = E;
        out.N       = N;
        out.K       = K;
        out.d_w     = d_w;
        out.d_s     = d_s;
        out.d_outer = nullptr;
        return true;
    }

    /* 3. BF16 / F16 / F32 3D MoE */
    if ((pw->dtype == "BF16" || pw->dtype == "F16" || pw->dtype == "F32") && pw->shape[2] == K) {
        const size_t ne = static_cast<size_t>(E) * N * K;
        std::vector<uint16_t> hbf(ne);
        if (pw->dtype == "BF16") {
            ts.read_named(wname, 0ULL, hbf.data(), ne * 2ULL);
        } else {
            const size_t eb = (pw->dtype == "F32") ? 4u : 2u;
            std::vector<uint8_t> raw(ne * eb);
            ts.read_named(wname, 0ULL, raw.data(), raw.size());
            for (size_t i = 0u; i < ne; ++i) hbf[i] = host_f32_to_bf16(host_elem_to_f32(raw.data(), pw->dtype, i));
        }
        void* d_w = nullptr;
        if (cudaMalloc(&d_w, ne * 2ULL) != cudaSuccess) return false;
        cudaMemcpy(d_w, hbf.data(), ne * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += ne * 2ULL;

        out.codec   = INK2_MOE_BF16;
        out.E       = E;
        out.N       = N;
        out.K       = K;
        out.d_w     = d_w;
        out.d_s     = nullptr;
        out.d_outer = nullptr;
        return true;
    }

    return false;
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

        void free_gpu() {
            down.free_gpu();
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
        BeMatrix       wk_dv;                 /* [H_kv*HD, D] BF16 */
        BeMatrix       wv_dv;                 /* [H_kv*HD, D] BF16 */
        BeMatrix       wo_ud;                 /* [D, H_q*HD] BF16 */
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
        BeMatrix router;               /* [E, D] BF16 */
        float*   d_router_bias = nullptr; /* [E] F32 */
        bloodengine::spark::inkling2::Ink2MoeProj w13{};
        bloodengine::spark::inkling2::Ink2MoeProj w2{};

        void free_gpu() {
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            auto cf_const = [](const void*& p) { if (p) { cudaFree(const_cast<void*>(p)); p = nullptr; } };
            cf(d_attn_q); cf(d_mlp_q);
            cf(d_attn_norm); cf(d_q_in_norm); cf(d_k_in_norm); cf(d_v_in_norm); cf(d_mlp_norm);
            w_qgrs.free_gpu(); wk_dv.free_gpu(); wv_dv.free_gpu(); wo_ud.free_gpu();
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
        __nv_bfloat16* d_k_ctx_kv = nullptr; /* [max_seq, H_kv, HD] */
        __nv_bfloat16* d_v_ctx_kv = nullptr; /* [max_seq, H_kv, HD] */

        void free_gpu() {
            auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            cf(d_dflare_norm); cf(d_in_norm); cf(d_post_norm);
            cf(d_q_norm); cf(d_k_norm); cf(d_k_norm_ctx);
            k_proj_ctx.free_gpu(); v_proj_ctx.free_gpu();
            q_proj.free_gpu(); k_proj.free_gpu(); v_proj.free_gpu(); o_proj.free_gpu();
            gate_proj.free_gpu(); up_proj.free_gpu(); down_proj.free_gpu();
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
    uint32_t H_q             = 24u;
    uint32_t H_kv            = 8u;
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
    bloodengine::spark::inkling2::Ink2MoeScratch moe_sc{};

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
    uint32_t mtp_block_size   = 8u;
    uint32_t mtp_markov_rank  = 256u;
    uint32_t mtp_swa_window   = 1024u;
    float    mtp_rope_theta   = 1000000.0f;
    uint32_t mtp_tap_visits[kMaxTaps] = { 5u, 23u, 41u, 48u };
    float    mtp_alpha[4][4]{};
    uint32_t mtp_ctx_len      = 0u;
    uint32_t adaptive_k       = 1u;
    uint32_t adaptive_streak  = 0u;
    float    adaptive_ema     = 0.7f;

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

        mtp_n_layers    = static_cast<uint32_t>(mcfg->get_i64("num_hidden_layers", 3));
        mtp_inter       = static_cast<uint32_t>(mcfg->get_i64("intermediate_size", 9216));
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

        mtp_layers.resize(mtp_n_layers);
        const uint32_t q_dim  = H_q * HD;
        const uint32_t kv_dim = H_kv * HD;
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

            if (!ink2_load_bf16_exact(mts, p + ".self_attn.k_proj_ctx.weight", 0u, kv_dim, dim, ML.k_proj_ctx, tot_bytes)) return false;
            if (!ink2_load_bf16_exact(mts, p + ".self_attn.v_proj_ctx.weight", 0u, kv_dim, dim, ML.v_proj_ctx, tot_bytes)) return false;
            if (!ink2_load_bf16_exact(mts, p + ".self_attn.q_proj.weight",     0u, q_dim,  dim, ML.q_proj,     tot_bytes)) return false;
            if (!ink2_load_bf16_exact(mts, p + ".self_attn.k_proj.weight",     0u, kv_dim, dim, ML.k_proj,     tot_bytes)) return false;
            if (!ink2_load_bf16_exact(mts, p + ".self_attn.v_proj.weight",     0u, kv_dim, dim, ML.v_proj,     tot_bytes)) return false;
            if (!ink2_load_bf16_exact(mts, p + ".self_attn.o_proj.weight",     0u, dim,  q_dim, ML.o_proj,     tot_bytes)) return false;
            if (!ink2_load_bf16_exact(mts, p + ".mlp.gate_proj.weight",        0u, mtp_inter, dim, ML.gate_proj, tot_bytes)) return false;
            if (!ink2_load_bf16_exact(mts, p + ".mlp.up_proj.weight",          0u, mtp_inter, dim, ML.up_proj,   tot_bytes)) return false;
            if (!ink2_load_bf16_exact(mts, p + ".mlp.down_proj.weight",        0u, dim, mtp_inter, ML.down_proj, tot_bytes)) return false;

            const size_t kv_b = static_cast<size_t>(max_seq) * kv_dim * sizeof(__nv_bfloat16);
            if (cudaMalloc(&ML.d_k_ctx_kv, kv_b) != cudaSuccess ||
                cudaMalloc(&ML.d_v_ctx_kv, kv_b) != cudaSuccess) return false;
            kv_tot += 2ULL * kv_b;
        }

        auto af = [](float*& p, size_t n) -> bool { return cudaMalloc(&p, n * sizeof(float)) == cudaSuccess; };
        const size_t B = mtp_block_size;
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
                  (cudaMalloc(&d_mtp_draft_ids, 8u * sizeof(int32_t)) == cudaSuccess) &&
                  (cudaHostAlloc(&h_mtp_draft_pin, 8u * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) &&
                  (cudaMalloc(&d_mtp_ctx_len, sizeof(int32_t)) == cudaSuccess) &&
                  (cudaHostAlloc(&h_mtp_ctx_pin, sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) &&
                  (cudaHostAlloc(&h_mtp_anchor_pin, sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
        if (!ok) return false;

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
        e->info.num_q_heads       = H_q;
        e->info.num_kv_heads      = H_kv;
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

        const std::string pfx = ts.has("model.llm.embed.weight") ? "model.llm." : "model.";

        /* Embeddings, embed_norm, output_query, final_norm, lm_head (sliced to vocab_real!) */
        if (!ink2_load_bf16_exact(ts, pfx + "embed.weight",   0u, vocab_real, dim, e->embed_tokens, tot_bytes)) return false;
        if (!ink2_load_bf16_exact(ts, pfx + "unembed.weight", 0u, vocab_real, dim, e->lm_head,      tot_bytes)) return false;
        /* Load-time lossless BF12 (M <= 8, <= 1e-6, 310-322.5 GB/s eff.) shadow + SparkCertifiedLmHead on V >= 32K */
        spark_attach_bf12_shadow(e->lm_head, e->stream, tot_bytes);
        if (!e->cert_head_ready && e->lm_head.kind == MAT_BF16 && e->lm_head.N >= 32768u && (e->lm_head.K & 31u) == 0u) {
            const char* ch_env = std::getenv("BE_CERT_HEAD");
            if (!(ch_env && ch_env[0] == '0')) {
                bloodengine::spark::fast::SparkCertifiedLmHead& ch = e->cert_head;
                if (ch.build_bf16(
                        reinterpret_cast<const __nv_bfloat16*>(e->lm_head.d_w),
                        e->lm_head.N, e->lm_head.K, e->stream) == cudaSuccess) {
                    e->cert_head_ready = true;
                }
            }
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
        uint32_t n_nvfp4 = 0u, n_mxfp8 = 0u, n_bf16_exp = 0u;
        const uint32_t q_dim  = H_q * HD;
        const uint32_t kv_dim = H_kv * HD;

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

            /* Fused Q + Gate + Rel + Sink projection [qgrs_N, D] BF16 */
            if (!ink2_load_bf16_concat4(
                    ts,
                    lp + ".attn.wq_du.weight",          q_dim,
                    lp + ".attn.gate_attn.weight",      q_dim,
                    lp + ".attn.wr_du.weight",          H_q * d_rel,
                    lp + ".attn.attn_sink_proj.weight", H_q,
                    dim, qgrs_N, L.w_qgrs, tot_bytes)) return false;

            if (!ink2_load_bf16_exact(ts, lp + ".attn.wk_dv.weight", 0u, kv_dim, dim,   L.wk_dv, tot_bytes)) return false;
            if (!ink2_load_bf16_exact(ts, lp + ".attn.wv_dv.weight", 0u, kv_dim, dim,   L.wv_dv, tot_bytes)) return false;
            if (!ink2_load_bf16_exact(ts, lp + ".attn.wo_ud.weight", 0u, dim,    q_dim, L.wo_ud, tot_bytes)) return false;
            spark_attach_bf12_shadow(L.w_qgrs, e->stream, tot_bytes);
            spark_attach_bf12_shadow(L.wk_dv,  e->stream, tot_bytes);
            spark_attach_bf12_shadow(L.wv_dv,  e->stream, tot_bytes);
            spark_attach_bf12_shadow(L.wo_ud,  e->stream, tot_bytes);

            if (!ink2_load_flat_f32(ts, lp + ".attn.q_l2_clip.scale",   q_dim,       &L.d_q_clip_sc, tot_bytes)) return false;
            if (!ink2_load_flat_f32(ts, lp + ".attn.rel_l2_clip.scale", H_q * d_rel, &L.d_r_clip_sc, tot_bytes)) return false;
            if (!ink2_load_transposed_bf16(ts, lp + ".attn.rel_logits_proj.proj", d_rel, rel_extent, &L.d_rel_proj_T, tot_bytes)) return false;

            if (L.is_local) {
                if (!ink2_load_flat_f32(ts, lp + ".attn.k_sconv.weight", kv_dim * sconv_k, &L.d_k_sconv_w, tot_bytes)) return false;
                if (!ink2_load_flat_f32(ts, lp + ".attn.v_sconv.weight", kv_dim * sconv_k, &L.d_v_sconv_w, tot_bytes)) return false;
            } else {
                if (!ink2_load_dyn_sconv_static_w(ts, lp + ".attn.k_sconv.static_w", kv_dim, sconv_k, &L.d_k_sconv_w, tot_bytes)) return false;
                if (!ink2_load_dyn_sconv_static_w(ts, lp + ".attn.v_sconv.static_w", kv_dim, sconv_k, &L.d_v_sconv_w, tot_bytes)) return false;
                if (!ink2_load_bf16_exact(ts, lp + ".attn.k_sconv.weight_proj", 0u, H_kv * sconv_k, dim, L.k_sconv_proj, tot_bytes)) return false;
                if (!ink2_load_bf16_exact(ts, lp + ".attn.v_sconv.weight_proj", 0u, H_kv * sconv_k, dim, L.v_sconv_proj, tot_bytes)) return false;
            }
            if (!ink2_load_flat_f32(ts, lp + ".attn_sconv.weight", dim * sconv_k, &L.d_attn_sconv_w, tot_bytes)) return false;
            if (!ink2_load_flat_f32(ts, lp + ".mlp_sconv.weight",  dim * sconv_k, &L.d_mlp_sconv_w,  tot_bytes)) return false;

            /* Core layer loop controllers & packed cross-pass queries */
            if (L.is_core) {
                auto load_ctrl = [&](const char* cname, Controller& C) -> bool {
                    const std::string cp = lp + ".controllers." + cname;
                    if (!ink2_load_bf16_exact(ts, cp + ".down_weight", 0u, gate_rank, 2u * dim, C.down, tot_bytes)) return false;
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

            /* MoE router & native experts */
            if (!ink2_load_bf16_exact(ts, lp + ".mlp.gate.weight", 0u, n_experts, dim, L.router, tot_bytes)) return false;
            spark_attach_bf12_shadow(L.router, e->stream, tot_bytes);
            if (ts.has(lp + ".mlp.gate.bias")) {
                if (!load_vec_f32(ts, lp + ".mlp.gate.bias", &L.d_router_bias, nullptr, &tot_bytes, 0u, 0u, n_experts)) return false;
            }
            if (!ink2_load_moe_proj(ts, lp + ".mlp.experts.w13", n_experts, 2u * moe_inter, dim,       L.w13, tot_bytes)) return false;
            if (!ink2_load_moe_proj(ts, lp + ".mlp.experts.w2",  n_experts, dim,            moe_inter, L.w2,  tot_bytes)) return false;
            if (L.w13.codec == bloodengine::spark::inkling2::INK2_MOE_NVFP4) ++n_nvfp4;
            else if (L.w13.codec == bloodengine::spark::inkling2::INK2_MOE_MXFP8) ++n_mxfp8;
            else ++n_bf16_exp;
        }

        if (n_nvfp4 > 0u && n_mxfp8 > 0u) snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "NVFP4+MXFP8+BF16");
        else if (n_nvfp4 > 0u)            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "NVFP4+BF16");
        else if (n_mxfp8 > 0u)            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "MXFP8+BF16");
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
            ink2_pdl_launch(e->stream, dim3((C + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_sconv_m16_pdl,
                d_x, d_taps, d_dyn, d_add_res, st, v_hist, d_y, M, C, HD, H_kv, conv_slab_elems);
            e->cur_launches++;
        } else {
            ink2_pdl_launch(e->stream, dim3((C + 255u) >> 8u, (M + 15u) >> 4u), dim3(256u), 0u, pdl,
                k_ink2_sconv_prefill_pdl,
                d_x, d_taps, d_dyn, d_add_res, st, d_y, M, C, HD, H_kv);
            ink2_pdl_launch(e->stream, dim3((C + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_sconv_state_tail_pdl, d_x, st, M, C);
            e->cur_launches += 2u;
        }
    }

    void run_controller(
        be_engine* e, const Controller& C,
        const float* d_dest, const float* d_msg, const float* d_gamma,
        float* d_out, uint32_t M, bool pdl)
    {
        using namespace bloodengine::spark::inkling2;
        ink2_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
            k_ink2_ctrl_concat_rms_pdl, d_dest, d_msg, d_ctrl_cat, M, dim, rms_eps);
        e->cur_launches++;
        run_linear(e, C.down, d_ctrl_cat, d_ctrl_h, M, false);
        if (M >= 17u && !e->exact_prefill_parity && C.gain_mat.d_w != nullptr && C.forget_mat.d_w != nullptr) {
            run_linear(e, C.gain_mat,   d_ctrl_h, d_ctrl_g, M, false);
            run_linear(e, C.forget_mat, d_ctrl_h, d_ctrl_f, M, false);
            ink2_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_ink2_ctrl_blend_norm_pdl,
                d_ctrl_g, d_ctrl_f, d_dest, d_msg, d_gamma, d_out, M, dim, rms_eps);
            e->cur_launches++;
        } else {
            ink2_pdl_launch(e->stream, dim3((dim + 3u) >> 2u, (M + 7u) >> 3u), dim3(128u), 0u, pdl,
                k_ink2_ctrl_gf_blend_pdl,
                C.d_gain_w, C.d_forget_w, d_ctrl_h, d_dest, d_msg, d_ctrl_tmp, M, dim, gate_rank);
            ink2_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
                k_ink2_rmsnorm_rows_pdl, d_ctrl_tmp, d_gamma, d_out, M, dim, rms_eps);
            e->cur_launches += 2u;
        }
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
        ink2_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
            k_ink2_attn_res_mix_pdl,
            p0, p1, p2, p3, p4, p5, n_src,
            d_queries, Q, g0, g1, g2, o0, o1, o2,
            M, dim, rms_eps);
        e->cur_launches++;
    }

    void maybe_capture_tap(be_engine* e, uint32_t visit_id, const float* d_src, uint32_t M, bool pdl) {
        if (!mtp_loaded || !d_tap_buf) return;
        for (uint32_t t = 0u; t < kMaxTaps; ++t) {
            if (mtp_tap_visits[t] == visit_id) {
                bloodengine::spark::inkling2::ink2_pdl_launch(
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
            ink2_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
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

            run_controller(e, L.ctrl_attn, dq, d_msg_q, gq, d_xq, M, pdl);
            run_controller(e, L.ctrl_k,    dk, d_msg_k, gk, d_xk, M, pdl);
            run_controller(e, L.ctrl_v,    dv, d_msg_v, gv, d_xv, M, pdl);
        }

        /* 3. Attention Projections (fused w_qgrs + wk + wv + optional dynamic conv proj) */
        e->prof_mark(be_engine::PB_QKV);
        run_linear(e, L.w_qgrs, x_q_ptr, d_qgrs,  M, false);
        run_linear(e, L.wk_dv,  x_k_ptr, d_k_raw, M, false);
        run_linear(e, L.wv_dv,  x_v_ptr, d_v_raw, M, false);
        const float* dyn_k_p = nullptr;
        const float* dyn_v_p = nullptr;
        if (!L.is_local) {
            run_linear(e, L.k_sconv_proj, x_k_ptr, d_dyn_k, M, false);
            run_linear(e, L.v_sconv_proj, x_v_ptr, d_dyn_v, M, false);
            dyn_k_p = d_dyn_k;
            dyn_v_p = d_dyn_v;
        }

        /* 4. K & V Short Convolutions + L2-Clip/Tau/V-RMS/KV-Write + Relative-Bias Sink Attention */
        e->prof_mark(be_engine::PB_ATTN_KV);
        const uint32_t kv_dim = H_kv * HD;
        run_sconv(e, d_k_raw, L.d_k_sconv_w, dyn_k_p, nullptr, V.off_k_conv, d_k_conv, M, kv_dim, record_hist, pdl);
        run_sconv(e, d_v_raw, L.d_v_sconv_w, dyn_v_p, nullptr, V.off_v_conv, d_v_conv, M, kv_dim, record_hist, pdl);

        ink2_pdl_launch(e->stream, dim3(H_q + H_kv, M), dim3(128u), 0u, pdl,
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
            ink2_pdl_launch(e->stream, dim3(H_q, (M + 63u) >> 6u), dim3(256u), 0u, pdl,
                k_ink2_attn_prefill_tc_pdl,
                d_q_ready, d_r_ready, d_qgrs, L.d_rel_proj_T,
                V.d_k_fp8, V.d_k_sc, V.d_v_fp8, V.d_v_sc, V.d_k_bf16, V.d_v_bf16,
                d_attn_o, M, H_q, H_kv, d_rel, rel_extent, qgrs_N, win, V.ring_mask,
                start_pos, qk_scale);
            e->cur_launches++;
        } else {
            const uint32_t num_splits = (M <= 16u) ? 8u : 1u;
            ink2_pdl_launch(e->stream, dim3(num_splits, H_q, M), dim3(128u), 0u, pdl,
                k_ink2_attn_split_pdl,
                d_q_ready, d_r_ready, d_qgrs, L.d_rel_proj_T,
                V.d_k_fp8, V.d_k_sc, V.d_v_fp8, V.d_v_sc, V.d_k_bf16, V.d_v_bf16,
                (num_splits > 1u) ? d_attn_partial : static_cast<float*>(nullptr),
                (num_splits == 1u) ? d_attn_o      : static_cast<float*>(nullptr),
                M, H_q, H_kv, HD, d_rel, rel_extent, qgrs_N, win, V.ring_mask,
                start_pos, num_splits, qk_scale, d_start_pos);
            e->cur_launches++;
            if (num_splits > 1u) {
                ink2_pdl_launch(e->stream, dim3(H_q, M), dim3(128u), 0u, pdl,
                    k_ink2_attn_reduce_gate_pdl,
                    d_attn_partial, d_qgrs, d_attn_o, M, H_q, HD, d_rel, qgrs_N, num_splits);
                e->cur_launches++;
            }
        }

        /* 5. Output projection + post-attention short conv + AttnRes block boundary */
        e->prof_mark(be_engine::PB_QKV);
        run_linear(e, L.wo_ud, d_attn_o, d_wo_out, M, false);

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

        /* 7. MoE (128E top-8 SiTU NVFP4/MXFP8/BF16) + Post-MLP Conv + Fused Residual (+ cur) */
        e->prof_mark(be_engine::PB_MOE_MLP);
        run_linear(e, L.router, d_xq, d_moe_logits, M, false);
        uint32_t moe_l = 0u;
        if (launch_ink2_moe_forward(
                L.w13, L.w2, d_xq, d_moe_logits, L.d_router_bias, d_moe_out, moe_sc,
                M, n_experts, top_k, route_scale, gate_softcap, up_softcap,
                e->exact_prefill_parity, pdl, e->stream, &moe_l) != cudaSuccess) return false;
        e->cur_launches += moe_l;

        run_sconv(e, d_moe_out, L.d_mlp_sconv_w, nullptr, d_cur, V.off_mlp_conv, d_partial, M, dim, record_hist, pdl);
        return true;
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
        const uint32_t et = (e->embed_tokens.kind == MAT_F32) ? 0u : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
        ink2_pdl_launch(e->stream, dim3(M), dim3(256u), 0u, pdl,
            k_ink2_embed_rmsnorm_pdl, e->embed_tokens.d_w, d_embed_norm, d_ids, d_partial, M, dim, et, rms_eps);
        e->cur_launches++;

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
                ink2_pdl_launch(e->stream, dim3(static_cast<unsigned>((n_md + 255ULL) >> 8u)), dim3(256u), 0u, pdl,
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
                run_lm_head_argmax(e, e->d_norm + static_cast<size_t>(M - 1u) * dim, 1u);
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
            ink2_pdl_launch(e->stream, dim3(n), dim3(256u), 0u, pdl,
                k_ink2_mtp_fuse_norm_pdl,
                d_tap_buf, ML.d_dflare_norm, d_mtp_ctx_x,
                mtp_alpha[l][0], mtp_alpha[l][1], mtp_alpha[l][2], mtp_alpha[l][3],
                n, dim, rms_eps);
            e->cur_launches++;
            run_linear(e, ML.k_proj_ctx, d_mtp_ctx_x, d_mtp_ctx_k, n, false);
            run_linear(e, ML.v_proj_ctx, d_mtp_ctx_x, d_mtp_ctx_v, n, false);
            ink2_pdl_launch(e->stream, dim3(H_kv, n), dim3(128u), 0u, pdl,
                k_ink2_mtp_head_norm_rope_pdl,
                d_mtp_ctx_k, d_mtp_ctx_v, ML.d_k_norm_ctx, ML.d_k_ctx_kv, ML.d_v_ctx_kv,
                n, H_kv, HD, start_pos, max_seq, mtp_rope_theta, rms_eps, static_cast<const int32_t*>(nullptr));
            e->cur_launches++;
        }

        /* Update Markov head f_rnn from last committed row (n - 1) */
        const float* last_tap = d_tap_buf + static_cast<size_t>(n - 1u) * kMaxTaps * dim;
        ink2_pdl_launch(e->stream, dim3(1u), dim3(256u), 0u, pdl,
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
        const uint32_t et = (e->embed_tokens.kind == MAT_F32) ? 0u : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
        const float attn_scale = 1.0f / sqrtf(static_cast<float>(HD));

        /* 1. Anchor embedding + embed_norm, initialize 8-row block [anchor_emb; mask_embed x 7] */
        ink2_pdl_launch(e->stream, dim3(1u), dim3(256u), 0u, pdl,
            k_ink2_embed_rmsnorm_pdl, e->embed_tokens.d_w, d_embed_norm, d_mtp_prev_tok, d_mtp_anchor_emb, 1u, dim, et, rms_eps);
        ink2_pdl_launch(e->stream, dim3((dim + 255u) >> 8u, B), dim3(256u), 0u, pdl,
            k_ink2_mtp_init_block_pdl, d_mtp_anchor_emb, d_mtp_mask_embed, d_mtp_blk_x, B, dim);
        e->cur_launches += 2u;

        /* 2. 3 dense RoPE-1e6 drafter layers on B=8 rows attending to context KV [0..pos) + block KV [0..7] */
        for (uint32_t l = 0u; l < mtp_n_layers; ++l) {
            auto& ML = mtp_layers[l];
            ink2_pdl_launch(e->stream, dim3(B), dim3(256u), 0u, pdl,
                k_ink2_rmsnorm_rows_pdl, d_mtp_blk_x, ML.d_in_norm, d_mtp_blk_n, B, dim, rms_eps);
            e->cur_launches++;

            run_linear(e, ML.q_proj, d_mtp_blk_n, d_mtp_blk_q, B, false);
            run_linear(e, ML.k_proj, d_mtp_blk_n, d_mtp_blk_k, B, false);
            run_linear(e, ML.v_proj, d_mtp_blk_n, d_mtp_blk_v, B, false);

            ink2_pdl_launch(e->stream, dim3(H_q, B), dim3(128u), 0u, pdl,
                k_ink2_mtp_head_norm_rope_pdl,
                d_mtp_blk_q, static_cast<const float*>(nullptr), ML.d_q_norm,
                static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
                B, H_q, HD, pos, max_seq, mtp_rope_theta, rms_eps, d_pos_dev);
            ink2_pdl_launch(e->stream, dim3(H_kv, B), dim3(128u), 0u, pdl,
                k_ink2_mtp_head_norm_rope_pdl,
                d_mtp_blk_k, static_cast<const float*>(nullptr), ML.d_k_norm,
                static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
                B, H_kv, HD, pos, max_seq, mtp_rope_theta, rms_eps, d_pos_dev);
            ink2_pdl_launch(e->stream, dim3(H_q, B), dim3(128u), 0u, pdl,
                k_ink2_mtp_noncausal_attn_pdl,
                d_mtp_blk_q, d_mtp_blk_k, d_mtp_blk_v, ML.d_k_ctx_kv, ML.d_v_ctx_kv, d_mtp_blk_ao,
                B, H_q, H_kv, HD, pos, ML.is_local ? mtp_swa_window : 0u, attn_scale, d_pos_dev);
            e->cur_launches += 3u;

            run_linear(e, ML.o_proj, d_mtp_blk_ao, d_mtp_blk_o, B, false);
            ink2_pdl_launch(e->stream, dim3((B * dim + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_add_f32_pdl, d_mtp_blk_x, d_mtp_blk_o, d_mtp_blk_x, static_cast<size_t>(B) * dim);
            ink2_pdl_launch(e->stream, dim3(B), dim3(256u), 0u, pdl,
                k_ink2_rmsnorm_rows_pdl, d_mtp_blk_x, ML.d_post_norm, d_mtp_blk_n, B, dim, rms_eps);
            e->cur_launches += 2u;

            run_linear(e, ML.gate_proj, d_mtp_blk_n, d_mtp_blk_g, B, false);
            run_linear(e, ML.up_proj,   d_mtp_blk_n, d_mtp_blk_u, B, false);
            ink2_pdl_launch(e->stream, dim3((B * mtp_inter + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_mtp_swiglu_pdl, d_mtp_blk_g, d_mtp_blk_u, d_mtp_blk_a, static_cast<size_t>(B) * mtp_inter);
            e->cur_launches++;
            run_linear(e, ML.down_proj, d_mtp_blk_a, d_mtp_blk_o, B, false);
            ink2_pdl_launch(e->stream, dim3((B * dim + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_add_f32_pdl, d_mtp_blk_x, d_mtp_blk_o, d_mtp_blk_x, static_cast<size_t>(B) * dim);
            e->cur_launches++;
        }

        /* 3. Final drafter norm -> d_mtp_blk_h[8, D] */
        ink2_pdl_launch(e->stream, dim3(B), dim3(256u), 0u, pdl,
            k_ink2_rmsnorm_rows_pdl, d_mtp_blk_x, d_mtp_norm, d_mtp_blk_h, B, dim, rms_eps);
        e->cur_launches++;

        /* 4. RNN-Hidden Markov Head: K steps, 100% GPU-resident using cert_head(row + corr)! */
        cudaMemsetAsync(d_mtp_mk_state, 0, static_cast<size_t>(mtp_markov_rank) * sizeof(float), e->stream);
        const uint32_t rnn_in_dim = 2u * mtp_markov_rank + 2u * dim;
        for (uint32_t i = 0u; i < K; ++i) {
            const float* row = d_mtp_blk_h + static_cast<size_t>(i + 1u) * dim;
            ink2_pdl_launch(e->stream, dim3((rnn_in_dim + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_mtp_markov_prep_pdl,
                d_mtp_mk_state, d_mtp_mk_w1, d_mtp_prev_tok, row, d_mtp_frnn, d_mtp_mk_in,
                mtp_markov_rank, dim, vocab_real);
            e->cur_launches++;
            run_linear(e, mtp_rnn_proj, d_mtp_mk_in, d_mtp_mk_raw, 1u, true);
            ink2_pdl_launch(e->stream, dim3((mtp_markov_rank + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_mtp_markov_gru_pdl, d_mtp_mk_raw, d_mtp_mk_state, d_mtp_mk_latent, mtp_markov_rank);
            e->cur_launches++;
            run_linear(e, mtp_hidden_out, d_mtp_mk_latent, d_mtp_mk_corr, 1u, true);
            ink2_pdl_launch(e->stream, dim3((dim + 255u) >> 8u), dim3(256u), 0u, pdl,
                k_ink2_add_f32_pdl, row, d_mtp_mk_corr, d_mtp_mk_heff, dim);
            e->cur_launches++;
            run_lm_head_argmax(e, d_mtp_mk_heff, 1u);
            ink2_pdl_launch(e->stream, dim3(1u), dim3(32u), 0u, pdl,
                k_ink2_mtp_store_draft_pdl, e->d_argmax, d_mtp_draft_ids, d_mtp_prev_tok, i);
            e->cur_launches++;
        }
    }

    /* Propose K <= block_size - 1 (<= 7) draft tokens using Native `mtp.safetensors` drafter
     * with dynamic-pos CUDA Graph capture (100% GPU-resident!). */
    bool mtp_propose(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t K, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        if (!mtp_loaded || K == 0u || K >= mtp_block_size || mtp_ctx_len != pos || pos == 0u) return false;
        const bool pdl = frontier_pdl_enabled();

        e->prof_mark(be_engine::PB_DRAFT);
        *h_mtp_anchor_pin = anchor_tok;
        if (cudaMemcpyAsync(d_mtp_prev_tok, h_mtp_anchor_pin, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
            e->prof_mark(be_engine::PB_NONE);
            return false;
        }

        const bool use_graph = (e->opts.use_cuda_graph != 0) && !e->prof_enabled &&
                               (d_mtp_ctx_len != nullptr) && (h_mtp_ctx_pin != nullptr);
        if (use_graph) {
            const uint32_t lg = e->cert_head_ready ? 1u : 0u;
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

        if (cudaMemcpyAsync(h_mtp_draft_pin, d_mtp_draft_ids, K * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
            e->prof_mark(be_engine::PB_NONE);
            return false;
        }
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) {
            e->prof_mark(be_engine::PB_NONE);
            return false;
        }
        e->prof_mark(be_engine::PB_NONE);
        out_draft.assign(h_mtp_draft_pin, h_mtp_draft_pin + K);
        return !out_draft.empty();
    }

    uint32_t choose_spec_depth(uint32_t budget, uint32_t req_k) const {
        const uint32_t max_k = (mtp_block_size > 1u) ? (mtp_block_size - 1u) : 0u;
        if (budget <= 1u || max_k == 0u) return 0u;
        const uint32_t cap = std::min<uint32_t>(max_k, budget - 1u);
        if (req_k > 0u) return std::min<uint32_t>(req_k, cap);
        /* Rule-0 adaptive depth in [1..max_k] (never hard-capped!) */
        return std::min<uint32_t>(std::max<uint32_t>(1u, adaptive_k), cap);
    }

    void observe_spec(uint32_t kd, uint32_t acc) {
        if (kd == 0u) return;
        const uint32_t max_k = (mtp_block_size > 1u) ? (mtp_block_size - 1u) : 1u;
        adaptive_ema = 0.7f * adaptive_ema + 0.3f * (static_cast<float>(acc) / static_cast<float>(kd));
        if (acc == kd) {
            ++adaptive_streak;
            /* Climb freely up to full block_size - 1 (no hard cap!) on sustained full accepts */
            if (adaptive_streak >= 2u && adaptive_k < max_k) {
                adaptive_k = std::min<uint32_t>(max_k, adaptive_k + 1u);
                adaptive_streak = 0u;
            }
        } else {
            adaptive_streak = 0u;
            if (adaptive_k > 1u) {
                adaptive_k = std::max<uint32_t>(1u, adaptive_k - 1u);
            }
        }
    }

    /* Full Native `mtp.safetensors` Speculative Step with Zero-Replay Rollback & Strict 0-ULP AR Parity! */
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
        const uint32_t K = (!logits_cd && has_native_spec() && mtp_ctx_len == pos && pos > 0u)
                         ? choose_spec_depth(budget, e->opts.draft_k) : 0u;

        std::vector<int32_t> draft;
        if (K == 0u || !mtp_propose(e, anchor_tok, pos, K, draft) || draft.empty()) {
            if (cudaMemcpyAsync(e->d_tok_in, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
            if (!forward_rows(e, e->d_tok_in, &anchor_tok, 1u, pos, nullptr, true)) return false;
            if (mtp_loaded) mtp_commit_taps(e, pos, 1u);
            if (cudaMemcpyAsync(&out_toks[0], e->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return false;
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
            out_count = 1u;
            return !e->roce_fault;
        }

        const uint32_t kd = static_cast<uint32_t>(draft.size());
        const uint32_t W  = kd + 1u;
        out_drafted = kd;
        int32_t verify_ids[8]{};
        verify_ids[0] = anchor_tok;
        for (uint32_t j = 0u; j < kd; ++j) verify_ids[j + 1u] = draft[j];

        if (cudaMemcpyAsync(e->d_tok_in, verify_ids, W * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
        e->prof_in_verify = true;
        if (!forward_rows(e, e->d_tok_in, verify_ids, W, pos, nullptr, false)) {
            e->prof_in_verify = false;
            return false;
        }
        run_lm_head_argmax(e, e->d_norm, W);
        e->prof_in_verify = false;
        if (e->roce_fault) return false;

        int32_t preds[8]{};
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
        mtp_ctx_len     = 0u;
        adaptive_k      = 1u;
        adaptive_streak = 0u;
        adaptive_ema    = 0.7f;
    }

    void free_gpu() {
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
        moe_sc.free_all();

        cf(d_graph_pos);
        if (h_pos_pin) { cudaFreeHost(h_pos_pin); h_pos_pin = nullptr; }

        cf(d_mtp_mask_embed); cf(d_mtp_norm); cf(d_mtp_mk_dflare); cf(d_mtp_mk_w1);
        mtp_rnn_proj.free_gpu(); mtp_hidden_out.free_gpu();
        cf(d_tap_buf); cf(d_mtp_ctx_x); cf(d_mtp_ctx_k); cf(d_mtp_ctx_v);
        cf(d_mtp_frnn); cf(d_mtp_anchor_emb);
        cf(d_mtp_blk_x); cf(d_mtp_blk_n); cf(d_mtp_blk_q); cf(d_mtp_blk_k); cf(d_mtp_blk_v);
        cf(d_mtp_blk_ao); cf(d_mtp_blk_o); cf(d_mtp_blk_g); cf(d_mtp_blk_u); cf(d_mtp_blk_a); cf(d_mtp_blk_h);
        cf(d_mtp_mk_state); cf(d_mtp_mk_in); cf(d_mtp_mk_raw); cf(d_mtp_mk_latent); cf(d_mtp_mk_corr); cf(d_mtp_mk_heff);
        cf(d_mtp_prev_tok); cf(d_mtp_draft_ids); cf(d_mtp_ctx_len);
        if (h_mtp_draft_pin)  { cudaFreeHost(h_mtp_draft_pin);  h_mtp_draft_pin  = nullptr; }
        if (h_mtp_ctx_pin)    { cudaFreeHost(h_mtp_ctx_pin);    h_mtp_ctx_pin    = nullptr; }
        if (h_mtp_anchor_pin) { cudaFreeHost(h_mtp_anchor_pin); h_mtp_anchor_pin = nullptr; }

        scratch_m_cap = 0u;
        conv_slab_elems = 0u;
        mtp_ctx_len = 0u;
        mtp_loaded = false;
        loaded = false;
    }
};

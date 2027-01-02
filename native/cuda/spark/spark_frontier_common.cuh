/*
 * spark_frontier_common.cuh — Unified 3D MoE loader, M=1..16 decode/verify & M>=17 FP8/BF16 TC
 *                             Expert-Grouped Prefill dispatcher for Frontier Spark Models
 *                             (Qwen4-35B-A3B, Hy4.1-Flash, Ling-3.3-Flash, DeepSeek-V4.1-1214).
 *
 * Included directly inside spark_engine.cu after run_linear() / run_lm_head_argmax().
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <atomic>
#include <thread>
#include "spark_moe_3d.cuh"

namespace {

using bloodengine::spark::moe3d::Moe3DKind;
using bloodengine::spark::moe3d::Moe3DRouteKind;
using bloodengine::spark::moe3d::Moe3DActKind;
using bloodengine::spark::moe3d::Moe3DProj;
using bloodengine::spark::moe3d::Moe3DScratch;

static inline bool frontier_allreduce_f32(be_engine* e, float* d_buf, size_t count, const char* tag) {
    if (!e || !e->roce || e->opts.tp_world_size <= 1u || count == 0u) return true;
    /* Use 2x-faster BF16 wire (still deterministic rank-ordered FP32 sum) on M >= 17 prefill
     * while preserving exact FP32 wire on all M <= 16 decode/verify for 0-ULP SpecDec parity. */
    const size_t h_thresh = static_cast<size_t>(std::max<uint32_t>(e->info.hidden_size, 1024u)) * 16ULL;
    if (count > h_thresh && e->d_bf16_x && count <= e->bf16_x_cap) {
        const unsigned blocks = static_cast<unsigned>((count + 255ULL) / 256ULL);
        k_eng_f32_to_bf16<<<blocks, 256, 0, e->stream>>>(d_buf, e->d_bf16_x, count);
        if (!check_roce_rc(e, be_roce_allreduce_bf16(e->roce, e->d_bf16_x, count, e->stream), tag)) return false;
        k_eng_bf16_to_f32<<<blocks, 256, 0, e->stream>>>(e->d_bf16_x, d_buf, count);
        e->cur_launches += 3u;
        return true;
    }
    return check_roce_rc(e, be_roce_allreduce_f32(e->roce, d_buf, count, e->stream), tag);
}

/* Thread-safe 8-worker parallel expert loader helper (each worker owns a private DioSliceCache). */
template <typename Fn>
static inline bool frontier_parallel_experts(uint32_t e_count, bool use_dio, Fn&& fn) {
    const uint32_t n_th = std::min<uint32_t>(8u, std::max<uint32_t>(1u, e_count));
    if (n_th <= 1u) {
        DioSliceCache local_dio;
        for (uint32_t ei = 0u; ei < e_count; ++ei) {
            if (!fn(ei, local_dio, use_dio)) return false;
        }
        return true;
    }
    std::atomic<uint32_t> next_ei{0u};
    std::atomic<int> failed{0};
    auto worker = [&]() {
        DioSliceCache local_dio;
        while (failed.load(std::memory_order_relaxed) == 0) {
            const uint32_t ei = next_ei.fetch_add(1u, std::memory_order_relaxed);
            if (ei >= e_count) break;
            if (!fn(ei, local_dio, use_dio)) {
                failed.store(1, std::memory_order_relaxed);
                break;
            }
        }
    };
    std::vector<std::thread> ths;
    ths.reserve(n_th);
    for (uint32_t t = 0u; t < n_th; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();
    return failed.load(std::memory_order_relaxed) == 0;
}

static inline bool frontier_dio_read_entry(
    DioSliceCache& dio, bool use_dio, const TensorEntry* te, uint64_t off, void* dst, size_t len)
{
    if (!te || off > te->byte_len || len > te->byte_len - off) return false;
    return dio.read_slice(te->file, te->data_off + off, dst, len, use_dio);
}

/* Host-side FP8 E4M3 -> F32 helper for NVFP4 loader if needed */
static inline bool frontier_ensure_moe3d_scratch(
    be_engine* e,
    Moe3DScratch& sc,
    size_t& cap_rot_g, size_t& cap_rot_u, size_t& cap_act, size_t& cap_act_rot, size_t& cap_up_tmp,
    size_t& cap_ids,
    uint32_t M, uint32_t top_k, uint32_t K_in, uint32_t I_loc,
    bool need_rot_g, bool need_rot_u, bool need_act_rot, bool need_up_tmp)
{
    const size_t n_mk = static_cast<size_t>(M) * top_k;
    if (n_mk > cap_ids) {
        if (sc.d_top_ids) cudaFree(sc.d_top_ids);
        if (sc.d_top_w)   cudaFree(sc.d_top_w);
        cudaMalloc(&sc.d_top_ids, n_mk * sizeof(int32_t));
        cudaMalloc(&sc.d_top_w,   n_mk * sizeof(float));
        cap_ids = n_mk;
    }
    const size_t n_rot = n_mk * K_in;
    if (need_rot_g && n_rot > cap_rot_g) {
        if (sc.d_x_rot_g) cudaFree(sc.d_x_rot_g);
        cudaMalloc(&sc.d_x_rot_g, n_rot * sizeof(float));
        cap_rot_g = n_rot;
    }
    if (need_rot_u && n_rot > cap_rot_u) {
        if (sc.d_x_rot_u) cudaFree(sc.d_x_rot_u);
        cudaMalloc(&sc.d_x_rot_u, n_rot * sizeof(float));
        cap_rot_u = n_rot;
    }
    const size_t n_act = n_mk * I_loc;
    if (n_act > cap_act) {
        if (sc.d_act) cudaFree(sc.d_act);
        cudaMalloc(&sc.d_act, n_act * sizeof(float));
        cap_act = n_act;
    }
    if (need_act_rot && n_act > cap_act_rot) {
        if (sc.d_act_rot) cudaFree(sc.d_act_rot);
        cudaMalloc(&sc.d_act_rot, n_act * sizeof(float));
        cap_act_rot = n_act;
    }
    if (need_up_tmp && n_act > cap_up_tmp) {
        if (sc.d_up_tmp) cudaFree(sc.d_up_tmp);
        cudaMalloc(&sc.d_up_tmp, n_act * sizeof(float));
        cap_up_tmp = n_act;
    }
    if (M <= 16u) {
        bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(sc, M, top_k, K_in, I_loc, K_in);
    }
    (void)e;
    return true;
}

static inline bool frontier_ensure_moe3d_top_ids(
    Moe3DScratch& sc, size_t& cap_ids, size_t need_mk)
{
    if (need_mk <= cap_ids && sc.d_top_ids && sc.d_top_w) return true;
    if (sc.d_top_ids) { cudaFree(sc.d_top_ids); sc.d_top_ids = nullptr; }
    if (sc.d_top_w)   { cudaFree(sc.d_top_w);   sc.d_top_w   = nullptr; }
    if (cudaMalloc(&sc.d_top_ids, need_mk * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc.d_top_w,   need_mk * sizeof(float))   != cudaSuccess) {
        if (sc.d_top_ids) { cudaFree(sc.d_top_ids); sc.d_top_ids = nullptr; }
        if (sc.d_top_w)   { cudaFree(sc.d_top_w);   sc.d_top_w   = nullptr; }
        cap_ids = 0u;
        return false;
    }
    cap_ids = need_mk;
    return true;
}

static inline void frontier_free_moe3d_scratch(Moe3DScratch& sc) {
    if (sc.d_top_ids) { cudaFree(sc.d_top_ids); sc.d_top_ids = nullptr; }
    if (sc.d_top_w)   { cudaFree(sc.d_top_w);   sc.d_top_w   = nullptr; }
    if (sc.d_x_rot_g) { cudaFree(sc.d_x_rot_g); sc.d_x_rot_g = nullptr; }
    if (sc.d_x_rot_u) { cudaFree(sc.d_x_rot_u); sc.d_x_rot_u = nullptr; }
    if (sc.d_act)     { cudaFree(sc.d_act);     sc.d_act     = nullptr; }
    if (sc.d_act_rot) { cudaFree(sc.d_act_rot); sc.d_act_rot = nullptr; }
    if (sc.d_up_tmp)  { cudaFree(sc.d_up_tmp);  sc.d_up_tmp  = nullptr; }
    bloodengine::spark::moe3d::moe3d_free_extra_scratch(sc);
}

/* Load a single 3D stacked MoE projection [E_full, N_full, ...] with flexible EP + row/col slicing:
 *   - Expert range: [e_start, e_start + e_count)
 *   - Row range:    [r_start, r_start + r_count)   (for gate/up row-sharding)
 *   - Col range:    [c_start, c_start + c_count)   (for down col-sharding, H128/H32/gs aligned)
 * Supports:
 *   1. JANGT (.jt_packed U32, .jt_scale F32, .jt_su F32, opt .jt_cs F32, opt .jt_ocol I32, opt .jt_wout F16)
 *   2. JANGH2 (.tq2_packed U32, .tq2_scales F16)
 *   3. JANG Affine (.weight U32, .scales BF16/F16/F32, .biases BF16/F16/F32)
 */
static bool load_moe3d_stacked_proj(
    const TensorStore& ts,
    const std::string& prefix,
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Moe3DProj& out,
    uint64_t& tot_bytes)
{
    out = Moe3DProj{};
    if (e_count == 0u || r_count == 0u || c_count == 0u) return false;

    /* 1. JANGT (.jt_packed + .jt_scale + .jt_su) */
    if (ts.has(prefix + ".jt_packed") && ts.has(prefix + ".jt_scale") && ts.has(prefix + ".jt_su")) {
        const TensorEntry* pw = ts.get(prefix + ".jt_packed");
        const TensorEntry* ps = ts.get(prefix + ".jt_scale");
        const TensorEntry* psu = ts.get(prefix + ".jt_su");
        if (!pw || !ps || !psu || pw->shape.size() != 3 || (c_start % 128u) != 0u || (c_count % 128u) != 0u) {
            return false;
        }
        const uint32_t full_w = static_cast<uint32_t>(pw->shape[2]);
        BeJangtParams jp{};
        if (!be_jangt_resolve_rate(k_full, full_w, &jp)) return false;
        const uint32_t w_loc = be_jangt_words_for_rate(c_count, jp.b2);
        const uint32_t w_off = (c_start / 64u) * jp.b2;

        std::vector<uint32_t> hw(static_cast<size_t>(e_count) * r_count * w_loc, 0u);
        std::vector<float>    hs(static_cast<size_t>(e_count) * r_count, 0.0f);
        const bool full_row_slice = (r_start == 0u && r_count == n_full && w_off == 0u && w_loc == full_w);
        if (full_row_slice) {
            const uint64_t w_byte_off = static_cast<uint64_t>(e_start) * n_full * full_w * 4ULL;
            ts.read_named(prefix + ".jt_packed", w_byte_off, hw.data(), hw.size() * 4ULL);
            std::vector<uint8_t> rs(static_cast<size_t>(e_count) * n_full * (ps->dtype == "F32" ? 4u : 2u));
            const size_t se = (ps->dtype == "F32") ? 4u : 2u;
            ts.read_named(prefix + ".jt_scale", static_cast<uint64_t>(e_start) * n_full * se, rs.data(), rs.size());
            if (ps->dtype == "F32") memcpy(hs.data(), rs.data(), hs.size() * 4ULL);
            else for (size_t i = 0; i < hs.size(); ++i) hs[i] = host_elem_to_f32(rs.data(), ps->dtype, i);
        } else {
            const size_t se = (ps->dtype == "F32") ? 4u : 2u;
            std::vector<uint32_t> exp_w;
            if (w_off != 0u || w_loc != full_w) exp_w.resize(static_cast<size_t>(r_count) * full_w);
            std::vector<uint8_t>  row_s(static_cast<size_t>(r_count) * se);
            for (uint32_t ei = 0; ei < e_count; ++ei) {
                const uint32_t e_glob = e_start + ei;
                const uint64_t s_off = (static_cast<uint64_t>(e_glob) * n_full + r_start) * se;
                ts.read_named(prefix + ".jt_scale", s_off, row_s.data(), row_s.size());
                for (uint32_t r = 0; r < r_count; ++r) {
                    hs[static_cast<size_t>(ei) * r_count + r] = host_elem_to_f32(row_s.data(), ps->dtype, r);
                }
                const uint64_t wb = (static_cast<uint64_t>(e_glob) * n_full + r_start) * full_w * 4ULL;
                if (w_off == 0u && w_loc == full_w) {
                    ts.read_named(prefix + ".jt_packed", wb,
                                  hw.data() + static_cast<size_t>(ei) * r_count * w_loc,
                                  static_cast<size_t>(r_count) * w_loc * 4ULL);
                } else {
                    ts.read_named(prefix + ".jt_packed", wb, exp_w.data(), exp_w.size() * 4ULL);
                    const size_t avail_w = (w_off < full_w) ? std::min<size_t>(w_loc, full_w - w_off) : 0u;
                    if (avail_w > 0u) {
                        for (uint32_t r = 0; r < r_count; ++r) {
                            memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * w_loc,
                                   exp_w.data() + static_cast<size_t>(r) * full_w + w_off,
                                   avail_w * 4ULL);
                        }
                    }
                }
            }
        }

        float* d_su = nullptr;
        if (!load_vec_f32(ts, prefix + ".jt_su", &d_su, nullptr, &tot_bytes, c_start, c_count)) return false;

        float* d_cs = nullptr;
        if (ts.has(prefix + ".jt_cs")) {
            const TensorEntry* pcs = ts.get(prefix + ".jt_cs");
            if (pcs && pcs->shape.size() == 2) {
                const size_t cse = (pcs->dtype == "F32") ? 4u : 2u;
                std::vector<float> hcs(static_cast<size_t>(e_count) * c_count);
                std::vector<uint8_t> rcs(static_cast<size_t>(c_count) * cse);
                for (uint32_t ei = 0; ei < e_count; ++ei) {
                    const uint64_t co = (static_cast<uint64_t>(e_start + ei) * k_full + c_start) * cse;
                    ts.read_named(prefix + ".jt_cs", co, rcs.data(), rcs.size());
                    for (uint32_t c = 0; c < c_count; ++c) hcs[static_cast<size_t>(ei) * c_count + c] = host_elem_to_f32(rcs.data(), pcs->dtype, c);
                }
                cudaMalloc(&d_cs, hcs.size() * 4ULL);
                cudaMemcpy(d_cs, hcs.data(), hcs.size() * 4ULL, cudaMemcpyHostToDevice);
                tot_bytes += hcs.size() * 4ULL;
            }
        }

        int32_t* d_ocol = nullptr;
        void*    d_wout = nullptr;
        uint32_t O = 0u;
        if (ts.has(prefix + ".jt_ocol") && ts.has(prefix + ".jt_wout")) {
            const TensorEntry* po = ts.get(prefix + ".jt_ocol");
            const TensorEntry* pwo = ts.get(prefix + ".jt_wout");
            if (po && pwo && !po->shape.empty() && po->shape.back() > 0) {
                O = static_cast<uint32_t>(po->shape.back());
                std::vector<int32_t> hoc(static_cast<size_t>(e_count) * O, -1);
                ts.read_named(prefix + ".jt_ocol", static_cast<uint64_t>(e_start) * O * 4ULL, hoc.data(), hoc.size() * 4ULL);
                if (c_start > 0u || c_count < k_full) {
                    for (int32_t& idx : hoc) {
                        if (idx >= 0) {
                            const uint32_t rel = static_cast<uint32_t>(idx) - c_start;
                            idx = (static_cast<uint32_t>(idx) >= c_start && rel < c_count) ? static_cast<int32_t>(rel) : -1;
                        }
                    }
                }
                std::vector<uint16_t> hwo(static_cast<size_t>(e_count) * r_count * O, 0u);
                const size_t woe = (pwo->dtype == "F32") ? 4u : 2u;
                if (r_start == 0u && r_count == n_full && pwo->dtype == "F16") {
                    ts.read_named(prefix + ".jt_wout", static_cast<uint64_t>(e_start) * n_full * O * 2ULL, hwo.data(), hwo.size() * 2ULL);
                } else {
                    std::vector<uint8_t> rwo(static_cast<size_t>(r_count) * O * woe);
                    for (uint32_t ei = 0; ei < e_count; ++ei) {
                        const uint64_t oo = (static_cast<uint64_t>(e_start + ei) * n_full + r_start) * O * woe;
                        ts.read_named(prefix + ".jt_wout", oo, rwo.data(), rwo.size());
                        uint16_t* dst = hwo.data() + static_cast<size_t>(ei) * r_count * O;
                        if (pwo->dtype == "F16") memcpy(dst, rwo.data(), static_cast<size_t>(r_count) * O * 2ULL);
                        else for (size_t i = 0; i < static_cast<size_t>(r_count) * O; ++i) dst[i] = host_f32_to_fp16_bits(host_elem_to_f32(rwo.data(), pwo->dtype, i));
                    }
                }
                cudaMalloc(&d_ocol, hoc.size() * 4ULL); cudaMemcpy(d_ocol, hoc.data(), hoc.size() * 4ULL, cudaMemcpyHostToDevice);
                cudaMalloc(&d_wout, hwo.size() * 2ULL); cudaMemcpy(d_wout, hwo.data(), hwo.size() * 2ULL, cudaMemcpyHostToDevice);
                tot_bytes += hoc.size() * 4ULL + hwo.size() * 2ULL;
            }
        }

        void *d_w = nullptr, *d_s = nullptr;
        cudaMalloc(&d_w, hw.size() * 4ULL); cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_s, hs.size() * 4ULL); cudaMemcpy(d_s, hs.data(), hs.size() * 4ULL, cudaMemcpyHostToDevice);
        tot_bytes += hw.size() * 4ULL + hs.size() * 4ULL;

        out.kind = bloodengine::spark::moe3d::MOE3D_JANGT;
        out.E = e_count; out.N = r_count; out.K = c_count;
        out.bits = jp.b2; out.wpr = w_loc; out.O = O; out.jp = jp;
        out.d_w = d_w; out.d_s = d_s; out.d_b = d_wout;
        out.d_su = d_su; out.d_cs = d_cs; out.d_ocol = d_ocol;
        out.row_offset = 0u; out.stride_n = r_count;
        return true;
    }

    /* 2. JANGH2 (.tq2_packed U32 + .tq2_scales F16; supports 2/3/4/5/6/8-bit OddCubicV2) */
    if (ts.has(prefix + ".tq2_packed") && ts.has(prefix + ".tq2_scales")) {
        const TensorEntry* pw = ts.get(prefix + ".tq2_packed");
        const TensorEntry* ps = ts.get(prefix + ".tq2_scales");
        if (!pw || !ps || pw->shape.size() != 3 || (c_start % 32u) != 0u || (c_count % 32u) != 0u) return false;
        const uint32_t full_w = static_cast<uint32_t>(pw->shape[2]);
        const uint32_t bits = (full_w * 32u) / k_full;
        if (bits != 2u && bits != 3u && bits != 4u && bits != 5u && bits != 6u && bits != 8u) return false;
        if (static_cast<uint64_t>(full_w) * 32ULL != static_cast<uint64_t>(k_full) * bits) return false;
        if (((c_start * bits) % 32u) != 0u || ((c_count * bits) % 32u) != 0u) return false;
        const uint32_t w_loc = (c_count * bits) / 32u;
        const uint32_t w_off = (c_start * bits) / 32u;

        std::vector<uint32_t> hw(static_cast<size_t>(e_count) * r_count * w_loc);
        std::vector<uint16_t> hs(static_cast<size_t>(e_count) * r_count);
        const size_t se = (ps->dtype == "F32") ? 4u : 2u;
        if (r_start == 0u && r_count == n_full && w_off == 0u && w_loc == full_w) {
            ts.read_named(prefix + ".tq2_packed", static_cast<uint64_t>(e_start) * n_full * full_w * 4ULL, hw.data(), hw.size() * 4ULL);
            if (ps->dtype == "F16") {
                ts.read_named(prefix + ".tq2_scales", static_cast<uint64_t>(e_start) * n_full * 2ULL, hs.data(), hs.size() * 2ULL);
            } else {
                std::vector<uint8_t> rs(hs.size() * se);
                ts.read_named(prefix + ".tq2_scales", static_cast<uint64_t>(e_start) * n_full * se, rs.data(), rs.size());
                for (size_t i = 0; i < hs.size(); ++i) hs[i] = host_f32_to_fp16_bits(host_elem_to_f32(rs.data(), ps->dtype, i));
            }
        } else {
            std::vector<uint8_t> rs(static_cast<size_t>(r_count) * se);
            std::vector<uint32_t> exp_w;
            if (w_off != 0u || w_loc != full_w) exp_w.resize(static_cast<size_t>(r_count) * full_w);
            for (uint32_t ei = 0; ei < e_count; ++ei) {
                const uint32_t eg = e_start + ei;
                ts.read_named(prefix + ".tq2_scales", (static_cast<uint64_t>(eg) * n_full + r_start) * se, rs.data(), rs.size());
                for (uint32_t r = 0; r < r_count; ++r) {
                    hs[static_cast<size_t>(ei) * r_count + r] = (ps->dtype == "F16")
                        ? reinterpret_cast<const uint16_t*>(rs.data())[r]
                        : host_f32_to_fp16_bits(host_elem_to_f32(rs.data(), ps->dtype, r));
                }
                const uint64_t wb = (static_cast<uint64_t>(eg) * n_full + r_start) * full_w * 4ULL;
                if (w_off == 0u && w_loc == full_w) {
                    ts.read_named(prefix + ".tq2_packed", wb,
                                  hw.data() + static_cast<size_t>(ei) * r_count * w_loc,
                                  static_cast<size_t>(r_count) * w_loc * 4ULL);
                } else {
                    ts.read_named(prefix + ".tq2_packed", wb, exp_w.data(), exp_w.size() * 4ULL);
                    for (uint32_t r = 0; r < r_count; ++r) {
                        memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * w_loc,
                               exp_w.data() + static_cast<size_t>(r) * full_w + w_off,
                               static_cast<size_t>(w_loc) * 4ULL);
                    }
                }
            }
        }
        void *d_w = nullptr, *d_s = nullptr;
        cudaMalloc(&d_w, hw.size() * 4ULL); cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_s, hs.size() * 2ULL); cudaMemcpy(d_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += hw.size() * 4ULL + hs.size() * 2ULL;

        out.kind = bloodengine::spark::moe3d::MOE3D_JANGH2;
        out.E = e_count; out.N = r_count; out.K = c_count;
        out.bits = bits; out.gs = 32u; out.wpr = w_loc;
        out.d_w = d_w; out.d_s = d_s; out.row_offset = 0u; out.stride_n = r_count;
        return true;
    }

    /* 3. JANG Affine (.weight U32 + .scales + .biases) */
    if (ts.has(prefix + ".weight") && ts.has(prefix + ".scales") && ts.has(prefix + ".biases")) {
        const TensorEntry* pw = ts.get(prefix + ".weight");
        const TensorEntry* ps = ts.get(prefix + ".scales");
        const TensorEntry* pb = ts.get(prefix + ".biases");
        if (!pw || !ps || !pb || pw->dtype != "U32" || pw->shape.size() != 3 || ps->shape.size() != 3) return false;
        const uint32_t full_w = static_cast<uint32_t>(pw->shape[2]);
        const uint32_t full_g = static_cast<uint32_t>(ps->shape[2]);
        const uint32_t bits = (full_w * 32u) / k_full;
        const uint32_t gs   = k_full / full_g;
        if ((c_start % gs) != 0u || (c_count % gs) != 0u || ((c_start * bits) % 32u) != 0u || ((c_count * bits) % 32u) != 0u) return false;
        const uint32_t w_loc = (c_count * bits) / 32u, w_off = (c_start * bits) / 32u;
        const uint32_t g_loc = c_count / gs, g_off = c_start / gs;
        const size_t se = (ps->dtype == "F32") ? 4u : 2u;
        const size_t be = (pb->dtype == "F32") ? 4u : 2u;

        std::vector<uint32_t> hw(static_cast<size_t>(e_count) * r_count * w_loc);
        std::vector<uint16_t> hs(static_cast<size_t>(e_count) * r_count * g_loc);
        std::vector<uint16_t> hb(static_cast<size_t>(e_count) * r_count * g_loc);
        if (r_start == 0u && r_count == n_full && w_off == 0u && w_loc == full_w) {
            ts.read_named(prefix + ".weight", static_cast<uint64_t>(e_start) * n_full * full_w * 4ULL, hw.data(), hw.size() * 4ULL);
            if (ps->dtype == "BF16" && pb->dtype == "BF16") {
                ts.read_named(prefix + ".scales", static_cast<uint64_t>(e_start) * n_full * full_g * 2ULL, hs.data(), hs.size() * 2ULL);
                ts.read_named(prefix + ".biases", static_cast<uint64_t>(e_start) * n_full * full_g * 2ULL, hb.data(), hb.size() * 2ULL);
            } else {
                std::vector<uint8_t> rs(hs.size() * se), rb(hb.size() * be);
                ts.read_named(prefix + ".scales", static_cast<uint64_t>(e_start) * n_full * full_g * se, rs.data(), rs.size());
                ts.read_named(prefix + ".biases", static_cast<uint64_t>(e_start) * n_full * full_g * be, rb.data(), rb.size());
                for (size_t i = 0; i < hs.size(); ++i) {
                    hs[i] = host_f32_to_bf16(host_elem_to_f32(rs.data(), ps->dtype, i));
                    hb[i] = host_f32_to_bf16(host_elem_to_f32(rb.data(), pb->dtype, i));
                }
            }
        } else {
            std::vector<uint32_t> exp_w;
            if (w_off != 0u || w_loc != full_w) exp_w.resize(static_cast<size_t>(r_count) * full_w);
            std::vector<uint8_t> exp_s(static_cast<size_t>(r_count) * full_g * se);
            std::vector<uint8_t> exp_b(static_cast<size_t>(r_count) * full_g * be);
            for (uint32_t ei = 0; ei < e_count; ++ei) {
                const uint32_t eg = e_start + ei;
                const uint64_t row0 = static_cast<uint64_t>(eg) * n_full + r_start;
                if (w_off == 0u && w_loc == full_w) {
                    ts.read_named(prefix + ".weight", row0 * full_w * 4ULL,
                                  hw.data() + static_cast<size_t>(ei) * r_count * w_loc,
                                  static_cast<size_t>(r_count) * w_loc * 4ULL);
                } else {
                    ts.read_named(prefix + ".weight", row0 * full_w * 4ULL, exp_w.data(), exp_w.size() * 4ULL);
                    for (uint32_t r = 0; r < r_count; ++r) {
                        memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * w_loc,
                               exp_w.data() + static_cast<size_t>(r) * full_w + w_off,
                               static_cast<size_t>(w_loc) * 4ULL);
                    }
                }
                ts.read_named(prefix + ".scales", row0 * full_g * se, exp_s.data(), exp_s.size());
                ts.read_named(prefix + ".biases", row0 * full_g * be, exp_b.data(), exp_b.size());
                for (uint32_t r = 0; r < r_count; ++r) {
                    uint16_t* ds = hs.data() + (static_cast<size_t>(ei) * r_count + r) * g_loc;
                    uint16_t* db = hb.data() + (static_cast<size_t>(ei) * r_count + r) * g_loc;
                    const uint8_t* srow = exp_s.data() + (static_cast<size_t>(r) * full_g + g_off) * se;
                    const uint8_t* brow = exp_b.data() + (static_cast<size_t>(r) * full_g + g_off) * be;
                    if (ps->dtype == "BF16") memcpy(ds, srow, static_cast<size_t>(g_loc) * 2ULL);
                    else for (uint32_t g = 0; g < g_loc; ++g) ds[g] = host_f32_to_bf16(host_elem_to_f32(srow, ps->dtype, g));
                    if (pb->dtype == "BF16") memcpy(db, brow, static_cast<size_t>(g_loc) * 2ULL);
                    else for (uint32_t g = 0; g < g_loc; ++g) db[g] = host_f32_to_bf16(host_elem_to_f32(brow, pb->dtype, g));
                }
            }
        }
        void *d_w = nullptr, *d_s = nullptr, *d_b = nullptr;
        cudaMalloc(&d_w, hw.size() * 4ULL); cudaMemcpy(d_w, hw.data(), hw.size() * 4ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_s, hs.size() * 2ULL); cudaMemcpy(d_s, hs.data(), hs.size() * 2ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_b, hb.size() * 2ULL); cudaMemcpy(d_b, hb.data(), hb.size() * 2ULL, cudaMemcpyHostToDevice);
        tot_bytes += hw.size() * 4ULL + hs.size() * 2ULL + hb.size() * 2ULL;

        out.kind = bloodengine::spark::moe3d::MOE3D_AFFINE;
        out.E = e_count; out.N = r_count; out.K = c_count;
        out.bits = bits; out.gs = gs; out.wpr = w_loc;
        out.d_w = d_w; out.d_s = d_s; out.d_b = d_b;
        out.row_offset = 0u; out.stride_n = r_count;
        return true;
    }

    return false;
}

/* Load a fused 3D gate_up_proj [E, 2*I_full, ...] into split (gate, up) Moe3DProj pair!
 * If TP=1 (r_start==0 && r_count==I_full), shares ONE GPU allocation with row_offset=0 / I_full, stride_n=2*I_full.
 * If TP>1, loads two clean slices [r_start..r_start+r_count) and [I_full+r_start..I_full+r_start+r_count). */
static bool load_moe3d_fused_gu(
    const TensorStore& ts,
    const std::string& prefix,
    uint32_t e_start, uint32_t e_count,
    uint32_t inter_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full,
    Moe3DProj& out_gate, Moe3DProj& out_up, bool& out_shared_gu,
    uint64_t& tot_bytes)
{
    out_shared_gu = false;
    if (r_start == 0u && r_count == inter_full) {
        if (!load_moe3d_stacked_proj(ts, prefix, e_start, e_count, 2u * inter_full, 0u, 2u * inter_full, k_full, 0u, k_full, out_gate, tot_bytes)) {
            return false;
        }
        out_gate.N = inter_full;
        out_gate.row_offset = 0u;
        out_gate.stride_n = 2u * inter_full;
        out_up = out_gate;
        out_up.row_offset = inter_full;
        out_shared_gu = true;
        return true;
    }
    return load_moe3d_stacked_proj(ts, prefix, e_start, e_count, 2u * inter_full, r_start, r_count, k_full, 0u, k_full, out_gate, tot_bytes) &&
           load_moe3d_stacked_proj(ts, prefix, e_start, e_count, 2u * inter_full, inter_full + r_start, r_count, k_full, 0u, k_full, out_up, tot_bytes);
}

/* Pack per-expert NVFP4 safetensors (experts.{0..E-1}.{proj_name}.{weight_packed,weight_scale,weight_global_scale})
 * into ONE contiguous 3D MOE3D_NVFP4 buffer!
 * ModelOpt files name the same bytes ".weight" and carry a scalar .weight_scale_2, which multiplies directly. */
static bool load_moe3d_nvfp4_experts(
    const TensorStore& ts,
    const std::string& experts_prefix, /* e.g. "model.layers.1.mlp.experts" */
    const std::string& proj_name,      /* e.g. "gate_proj", "up_proj", "down_proj" */
    uint32_t e_start, uint32_t e_count,
    uint32_t n_full, uint32_t r_start, uint32_t r_count,
    uint32_t k_full, uint32_t c_start, uint32_t c_count,
    Moe3DProj& out,
    uint64_t& tot_bytes)
{
    out = Moe3DProj{};
    const std::string p0 = experts_prefix + "." + std::to_string(e_start) + "." + proj_name;
    const bool modelopt = !ts.has(p0 + ".weight_packed");
    const std::string wname = modelopt ? ".weight" : ".weight_packed";
    if (!ts.has(p0 + wname) || !ts.has(p0 + ".weight_scale")) return false;
    if ((c_start % 16u) != 0u || (c_count % 16u) != 0u) return false;
    const uint32_t k_bytes_full = k_full / 2u, k_bytes_loc = c_count / 2u, c_byte_off = c_start / 2u;
    const uint32_t g_full = k_full / 16u, g_loc = c_count / 16u, g_off = c_start / 16u;

    std::vector<uint8_t> hw(static_cast<size_t>(e_count) * r_count * k_bytes_loc);
    std::vector<uint8_t> hs(static_cast<size_t>(e_count) * r_count * g_loc);
    std::vector<float>   hinv(e_count, 1.0f);
    std::vector<uint8_t> exp_w, exp_s;
    if (c_byte_off != 0u || k_bytes_loc != k_bytes_full) {
        exp_w.resize(static_cast<size_t>(r_count) * k_bytes_full);
        exp_s.resize(static_cast<size_t>(r_count) * g_full);
    }

    for (uint32_t ei = 0; ei < e_count; ++ei) {
        const std::string ep = experts_prefix + "." + std::to_string(e_start + ei) + "." + proj_name;
        const TensorEntry* pw = ts.get(ep + wname);
        const TensorEntry* ps = ts.get(ep + ".weight_scale");
        if (!pw || !ps) return false;
        /* Other formats use the same names (INT4, INT8, MXFP4): leave those to their own loaders, as load_matrix does. */
        const bool nv_scale = ps->dtype == "F8_E4M3" || (!modelopt && ps->dtype == "U8" &&
            (ts.has(ep + ".weight_global_scale") || ts.has(ep + ".weight_scale_2")));
        if (!nv_scale || pw->dtype != "U8" ||
            pw->shape != std::vector<uint64_t>{ n_full, k_bytes_full } ||
            ps->shape != std::vector<uint64_t>{ n_full, g_full }) return false;
        if (const TensorEntry* pgs = ts.get(ep + ".weight_global_scale")) {
            std::vector<uint8_t> rgs;
            if (ts.read_tensor_host(ep + ".weight_global_scale", rgs) && !rgs.empty()) {
                float gs_val = host_elem_to_f32(rgs.data(), pgs->dtype, 0);
                hinv[ei] = (gs_val != 0.0f && std::isfinite(gs_val)) ? (1.0f / gs_val) : 1.0f;
            }
        } else if (const TensorEntry* ps2 = ts.get(ep + ".weight_scale_2")) {
            std::vector<uint8_t> rs2;
            if (!ts.read_tensor_host(ep + ".weight_scale_2", rs2) || rs2.empty()) return false;
            hinv[ei] = host_elem_to_f32(rs2.data(), ps2->dtype, 0);
        }
        if (c_byte_off == 0u && k_bytes_loc == k_bytes_full) {
            ts.read_named(ep + wname, static_cast<uint64_t>(r_start) * k_bytes_full,
                          hw.data() + static_cast<size_t>(ei) * r_count * k_bytes_loc, static_cast<size_t>(r_count) * k_bytes_loc);
            ts.read_named(ep + ".weight_scale", static_cast<uint64_t>(r_start) * g_full,
                          hs.data() + static_cast<size_t>(ei) * r_count * g_loc, static_cast<size_t>(r_count) * g_loc);
        } else {
            ts.read_named(ep + wname, static_cast<uint64_t>(r_start) * k_bytes_full,
                          exp_w.data(), exp_w.size());
            ts.read_named(ep + ".weight_scale", static_cast<uint64_t>(r_start) * g_full,
                          exp_s.data(), exp_s.size());
            for (uint32_t r = 0; r < r_count; ++r) {
                memcpy(hw.data() + (static_cast<size_t>(ei) * r_count + r) * k_bytes_loc,
                       exp_w.data() + static_cast<size_t>(r) * k_bytes_full + c_byte_off, k_bytes_loc);
                memcpy(hs.data() + (static_cast<size_t>(ei) * r_count + r) * g_loc,
                       exp_s.data() + static_cast<size_t>(r) * g_full + g_off, g_loc);
            }
        }
    }
    void *d_w = nullptr, *d_s = nullptr, *d_inv = nullptr;
    cudaMalloc(&d_w, hw.size()); cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&d_s, hs.size()); cudaMemcpy(d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&d_inv, hinv.size() * 4ULL); cudaMemcpy(d_inv, hinv.data(), hinv.size() * 4ULL, cudaMemcpyHostToDevice);
    tot_bytes += hw.size() + hs.size() + hinv.size() * 4ULL;

    out.kind = bloodengine::spark::moe3d::MOE3D_NVFP4;
    out.E = e_count; out.N = r_count; out.K = c_count;
    out.bits = 4u; out.gs = 16u; out.wpr = k_bytes_loc;
    out.d_w = d_w; out.d_s = d_s; out.d_b = d_inv;
    out.row_offset = 0u; out.stride_n = r_count;
    (void)n_full;
    return true;
}

/* Helper to run FP8 TC GEMM via e->fp8_pf on an already-dequantized [N, K] FP8 weight in d_w_fp8[slot], d_sw[slot]! */
#ifdef BE_HAS_CUBLASLT
[[maybe_unused]] static inline bool run_fp8_tc_from_dequant(
    be_engine* e,
    const __nv_fp8_e4m3* d_w_fp8, const float* d_sw,
    const __nv_fp8_e4m3* d_x_fp8, const float* d_sx,
    float* d_y, uint32_t M, uint32_t M_pad, uint32_t N, uint32_t K)
{
    auto& pf = e->fp8_pf;
    const auto* plan = pf.get_plan(M_pad, N, N, K, d_w_fp8, d_x_fp8, pf.d_c0, e->stream);
    const float alpha = 1.0f, beta = 0.0f;
    if (!plan || cublasLtMatmul(
            pf.lt, plan->op, &alpha,
            d_w_fp8, plan->lA,
            d_x_fp8, plan->lB,
            &beta,
            pf.d_c0, plan->lC,
            pf.d_c0, plan->lC,
            &plan->algo, pf.d_ws, pf.ws_bytes, e->stream) != CUBLAS_STATUS_SUCCESS) {
        const size_t nwarps = static_cast<size_t>(M_pad) * N;
        bloodengine::spark::prefill::k_fp8pf_row_fallback<<<static_cast<unsigned>((nwarps + 7ULL) >> 3ULL), 256, 0, e->stream>>>(
            d_x_fp8, d_w_fp8, pf.d_c0, M_pad, N, N, K);
    }
    const size_t tot = ((N & 1u) == 0u) ? (static_cast<size_t>(M) * (N >> 1u)) : (static_cast<size_t>(M) * N);
    bloodengine::spark::prefill::k_fp8pf_rescale_to_f32<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
        pf.d_c0, d_sx, d_sw, nullptr, d_y, M, N, 1.0f, 0.0f);
    e->cur_launches += 2u;
    return true;
}
#endif

/* Graph-safe cached PDL enable gate (ON by default on sm_121a; disable via BE_NO_PDL=1). */
static inline bool frontier_pdl_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("BE_NO_PDL");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    return enabled;
}

/* Unified 3D MoE Forward for M=1..16 (Law-7 Zero-Spill) AND M>=17 (Expert-Grouped FP8 TC Prefill!) */
template <class ActParams>
static void run_moe3d_forward(
    be_engine* e,
    const BeMatrix& router, const float* d_router_bias,
    const Moe3DProj& gate, const Moe3DProj& up, const Moe3DProj& down,
    const float* d_x_in,        /* [M, K_in] (hidden or latent dim) */
    const float* d_router_in,   /* [M, H_router] (may differ from d_x_in for LatentMoE!) */
    float* d_y_out,             /* [M, H_out] */
    Moe3DScratch& sc,
    size_t& cap_rg, size_t& cap_ru, size_t& cap_act, size_t& cap_ar, size_t& cap_ut, size_t& cap_ids,
    uint32_t M, uint32_t E_global, uint32_t top_k,
    Moe3DRouteKind route_kind, uint32_t n_group, uint32_t topk_group, float route_scale,
    Moe3DActKind act_kind, ActParams act_params,
    uint32_t ep_start, uint32_t ep_end)
{
    const uint32_t K_in  = gate.K;
    const uint32_t I_loc = gate.N;
    const uint32_t H_out = down.N;
    const bool need_rg = (gate.kind == bloodengine::spark::moe3d::MOE3D_JANGT || gate.kind == bloodengine::spark::moe3d::MOE3D_JANGH2);
    const bool need_ru = (up.kind   == bloodengine::spark::moe3d::MOE3D_JANGT || up.kind   == bloodengine::spark::moe3d::MOE3D_JANGH2);
    const bool need_ar = (down.kind == bloodengine::spark::moe3d::MOE3D_JANGT || down.kind == bloodengine::spark::moe3d::MOE3D_JANGH2);
    const bool need_ut = (gate.kind != up.kind);

    /* Ensure router logits buffer has at least max(M, alloc_m_rows) * E_global (persistent scratch) */
    const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * E_global;
    if (!spark_ensure_moe_grp_scratch(e, 0u, need_lg, 0u)) return;
    run_linear(e, router, d_router_in, e->d_moe_grp_logits, M, /*add_bias=*/true);

    if (M <= 16u) {
        frontier_ensure_moe3d_scratch(e, sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                                      M, top_k, K_in, I_loc, need_rg, need_ru, need_ar, need_ut);
        bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(sc, M, top_k, K_in, I_loc, H_out);
        bloodengine::spark::moe3d::launch_moe3d_forward_m1_16(
            gate, up, down, d_x_in, e->d_moe_grp_logits, d_router_bias, d_y_out, sc,
            M, E_global, top_k, route_kind, n_group, topk_group, route_scale,
            act_kind, act_params, ep_start, ep_end, /*pre_routed=*/false, /*enable_pdl=*/frontier_pdl_enabled(), e->stream);
        e->cur_launches += (M >= 2u) ? 7u : 5u;
        return;
    }

    /* M >= 17: Zero-Sync 5-Launch GPU-Native Grouped 3D MoE Tensor-Core Prefill!
     * Note: JANGH2 TC prefill uses a 16-entry BF16 LUT (bits <= 4), so 5/6/8-bit JANGH2 routes
     * through the exact generic odd-cubic path below without out-of-bounds LUT indexing. */
    const uint32_t eff_ep_end = (ep_start == 0u && ep_end == 0u) ? gate.E : ep_end;
    const uint32_t E_loc = (eff_ep_end > ep_start) ? (eff_ep_end - ep_start) : 0u;
    const size_t need_mk = static_cast<size_t>(M) * top_k;
    const bool jangh2_tc_safe =
        (gate.kind != bloodengine::spark::moe3d::MOE3D_JANGH2 || gate.bits <= 4u) &&
        (up.kind   != bloodengine::spark::moe3d::MOE3D_JANGH2 || up.bits   <= 4u) &&
        (down.kind != bloodengine::spark::moe3d::MOE3D_JANGH2 || down.bits <= 4u);
    if (E_loc <= 1024u && jangh2_tc_safe) {
        if (!frontier_ensure_moe3d_top_ids(sc, cap_ids, need_mk)) return;
        uint32_t pf_launches = 0u;
        if (bloodengine::spark::moe3d::launch_moe3d_prefill_tc(
                gate, up, down, d_x_in, e->d_moe_grp_logits, d_router_bias, d_y_out, sc,
                M, E_global, top_k, route_kind, n_group, topk_group, route_scale,
                act_kind, act_params, ep_start, eff_ep_end,
                /*pre_routed=*/false, /*enable_pdl=*/frontier_pdl_enabled(), e->stream, &pf_launches) == cudaSuccess)
        {
            e->cur_launches += pf_launches;
            return;
        }
    }

    /* Defensive fallback ONLY if E_loc > 1024 */
    const size_t need_x  = static_cast<size_t>(M) * std::max(K_in, H_out);
    if (!spark_ensure_moe_grp_scratch(e, need_x, need_lg, need_mk)) return;
    bloodengine::spark::moe3d::k_moe3d_route_batch<<<M, 256, 0, e->stream>>>(
        e->d_moe_grp_logits, d_router_bias, e->d_moe_grp_ids, e->d_moe_grp_wts,
        M, E_global, top_k, route_kind, n_group, topk_group, route_scale);
    e->cur_launches++;

    std::vector<int32_t> h_ids(need_mk);
    std::vector<float>   h_wts(need_mk);
    cudaMemcpyAsync(h_ids.data(), e->d_moe_grp_ids, need_mk * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    cudaMemcpyAsync(h_wts.data(), e->d_moe_grp_wts, need_mk * sizeof(float),   cudaMemcpyDeviceToHost, e->stream);
    cudaStreamSynchronize(e->stream);

    std::vector<uint32_t> counts(E_loc, 0u);
    for (size_t i = 0; i < need_mk; ++i) {
        const int32_t eid = h_ids[i];
        if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(eff_ep_end)) {
            counts[static_cast<uint32_t>(eid) - ep_start]++;
        }
    }
    std::vector<uint32_t> offsets(E_loc + 1u, 0u);
    for (uint32_t ex = 0u; ex < E_loc; ++ex) offsets[ex + 1u] = offsets[ex] + counts[ex];
    const uint32_t total_loc = offsets[E_loc];
    std::vector<uint32_t> curs = offsets;
    std::vector<int32_t> h_toks(std::max<uint32_t>(total_loc, 1u), 0);
    std::vector<float>   h_ewts(std::max<uint32_t>(total_loc, 1u), 0.0f);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const size_t idx = static_cast<size_t>(m) * top_k + k;
            const int32_t eid = h_ids[idx];
            if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(eff_ep_end)) {
                const uint32_t dst = curs[static_cast<uint32_t>(eid) - ep_start]++;
                h_toks[dst] = static_cast<int32_t>(m);
                h_ewts[dst] = h_wts[idx];
            }
        }
    }
    cudaMemsetAsync(d_y_out, 0, static_cast<size_t>(M) * H_out * sizeof(float), e->stream);
    if (total_loc == 0u) return;

    cudaMemcpyAsync(e->d_moe_grp_toks, h_toks.data(), total_loc * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_moe_grp_ewts, h_ewts.data(), total_loc * sizeof(float),   cudaMemcpyHostToDevice, e->stream);

    uint32_t max_me = 1u;
    for (uint32_t c : counts) if (c > max_me) max_me = c;
    frontier_ensure_moe3d_scratch(e, sc, cap_rg, cap_ru, cap_act, cap_ar, cap_ut, cap_ids,
                                  std::min<uint32_t>(max_me, 16u), 1u, K_in, I_loc, need_rg, need_ru, need_ar, need_ut);
    bloodengine::spark::moe3d::moe3d_ensure_coop_scratch(sc, std::min<uint32_t>(max_me, 16u), 1u, K_in, I_loc, H_out);

    const uint32_t kb = (K_in + 255u) / 256u;
    const uint32_t hb = (H_out + 255u) / 256u;
    for (uint32_t le = 0u; le < E_loc; ++le) {
        const uint32_t me = counts[le];
        if (me == 0u) continue;
        const uint32_t off = offsets[le];
        k_eng_gather_rows_f32<<<dim3(kb, me), 256, 0, e->stream>>>(
            d_x_in, e->d_moe_grp_toks + off, e->d_moe_grp_x, me, K_in);
        e->cur_launches++;
        const int32_t e_glob = static_cast<int32_t>(ep_start + le);
        for (uint32_t m0 = 0u; m0 < me; m0 += 16u) {
            const uint32_t mc = std::min<uint32_t>(16u, me - m0);
            std::vector<int32_t> h_ones(mc, e_glob);
            std::vector<float>   h_w1(mc, 1.0f);
            cudaMemcpyAsync(sc.d_top_ids, h_ones.data(), mc * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
            cudaMemcpyAsync(sc.d_top_w,   h_w1.data(),   mc * sizeof(float),   cudaMemcpyHostToDevice, e->stream);
            bloodengine::spark::moe3d::launch_moe3d_forward_m1_16(
                gate, up, down,
                e->d_moe_grp_x + static_cast<size_t>(m0) * K_in,
                nullptr, nullptr, e->d_o, sc,
                mc, E_global, 1u, route_kind, n_group, topk_group, 1.0f,
                act_kind, act_params, ep_start, eff_ep_end, /*pre_routed=*/true, /*enable_pdl=*/frontier_pdl_enabled(), e->stream);
            k_eng_scatter_add_weighted_f32<<<dim3(hb, mc), 256, 0, e->stream>>>(
                e->d_o, e->d_moe_grp_toks + off + m0, e->d_moe_grp_ewts + off + m0, d_y_out, mc, H_out);
            e->cur_launches += 5u;
        }
    }
}

} // namespace

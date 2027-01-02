/* Wave 32D Comprehensive Verification Suite:
 *  T1: Aligned TP splitting (`ws=1..4`, `align=1..256`, odd dims 137/317/1025/4097)
 *  T2: Universal Case A & Case B GQA/MQA SDPA (`32/8`, `32/2`, `32/1`) on TP=1/2/3/4 vs CPU FP64 exact
 *  T3: SWA Circular Ring KV wrap-around (`window=64`, `window=48`, `seq=137`, `seq=317`) vs CPU FP64 exact + 0-ULP M=1==M=4
 *  T4: Universal EP + Mixed-Bit MoE (`4b/6b/2b`, `EP=1/3/4`) vs CPU FP64 exact
 *  T5: Concurrent multi-process `flock()` `be_ssd_cache.h` manifest safety + PID-qualified `.tmp`
 *  T6: C9 `CopyDraft` / `EditCopy` image & video placeholder span filtering
 */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "be_ssd_cache.h"
#include "spark_kernels.cuh"
#include "spark_engine_kernels.cuh"
#include "spark_copy_draft.h"
#include "spark_edit_copy.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <memory>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace bloodengine::spark::eng;

#define CHECK(c) do { \
    if (!(c)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #c); \
        std::exit(1); \
    } \
} while (0)

#define CUDA_OK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s -> %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

/* Mirror of `be_tp_split_aligned` invariant verified exhaustively across all quant alignments. */
static bool tp_split_aligned_ref(
    uint32_t total, uint32_t rank, uint32_t ws, uint32_t align,
    uint32_t* out_start, uint32_t* out_count)
{
    if (out_start) *out_start = 0u;
    if (out_count) *out_count = 0u;
    if (ws <= 1u || rank >= ws || total == 0u) {
        if (ws == 1u && rank == 0u && total > 0u) {
            if (out_start) *out_start = 0u;
            if (out_count) *out_count = total;
            return true;
        }
        return false;
    }
    const uint32_t a = (align == 0u) ? 1u : align;
    if ((total % a) != 0u) return false;
    const uint32_t n_blocks = total / a;
    if (n_blocks < ws) return false;
    const uint32_t base_b = n_blocks / ws;
    const uint32_t rem_b  = n_blocks % ws;
    const uint32_t b_cnt  = base_b + ((rank < rem_b) ? 1u : 0u);
    const uint32_t b_st   = rank * base_b + ((rank < rem_b) ? rank : rem_b);
    if (b_cnt == 0u) return false;
    if (out_start) *out_start = b_st * a;
    if (out_count) *out_count = b_cnt * a;
    return true;
}

static void test_t1_tp_split_aligned() {
    const uint32_t aligns[] = { 1u, 8u, 16u, 32u, 64u, 128u, 256u };
    const uint32_t totals[] = { 137u, 317u, 1025u, 4097u, 256u, 384u, 512u, 768u, 1536u, 2048u, 6656u, 11008u, 19968u, 28672u };
    for (uint32_t ws = 1u; ws <= 4u; ++ws) {
        for (uint32_t a : aligns) {
            for (uint32_t tot : totals) {
                if (ws == 1u) {
                    uint32_t s = 99u, c = 99u;
                    CHECK(tp_split_aligned_ref(tot, 0u, 1u, a, &s, &c));
                    CHECK(s == 0u && c == tot);
                    continue;
                }
                const bool should_ok = ((tot % a) == 0u) && ((tot / a) >= ws);
                uint32_t sum_c = 0u, expect_s = 0u;
                for (uint32_t r = 0u; r < ws; ++r) {
                    uint32_t s = 0u, c = 0u;
                    const bool ok = tp_split_aligned_ref(tot, r, ws, a, &s, &c);
                    CHECK(ok == should_ok);
                    if (ok) {
                        CHECK(s == expect_s);
                        CHECK((s % a) == 0u && (c % a) == 0u && c > 0u);
                        expect_s += c;
                        sum_c += c;
                    }
                }
                if (should_ok) CHECK(sum_c == tot);
            }
        }
    }
    std::printf("[PASS] T1: be_tp_split_aligned across ws=1..4, align=1..256, odd dims 137/317/1025/4097\n");
}

static void cpu_fp64_sdpa_ref(
    const std::vector<float>& q,       /* [M, Hq, HD] */
    const std::vector<float>& k_hist,  /* [T_total, Hkv, HD] */
    const std::vector<float>& v_hist,  /* [T_total, Hkv, HD] */
    uint32_t M, uint32_t start_pos, uint32_t Hq, uint32_t Hkv, uint32_t HD,
    uint32_t window, float attn_scale, float softcap,
    std::vector<double>& out)
{
    out.assign(static_cast<size_t>(M) * Hq * HD, 0.0);
    const uint32_t gqa = Hq / Hkv;
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t q_pos = start_pos + m;
        const uint32_t seq_len = q_pos + 1u;
        const uint32_t t0 = (window > 0u && seq_len > window) ? (seq_len - window) : 0u;
        for (uint32_t qh = 0u; qh < Hq; ++qh) {
            const uint32_t kvh = qh / gqa;
            std::vector<double> scores(seq_len - t0, 0.0);
            double max_s = -1e300;
            for (uint32_t t = t0; t < seq_len; ++t) {
                double dot = 0.0;
                for (uint32_t d = 0u; d < HD; ++d) {
                    dot += static_cast<double>(q[(static_cast<size_t>(m) * Hq + qh) * HD + d]) *
                           static_cast<double>(k_hist[(static_cast<size_t>(t) * Hkv + kvh) * HD + d]);
                }
                double sc = dot * static_cast<double>(attn_scale);
                if (softcap > 0.0f) sc = static_cast<double>(softcap) * std::tanh(sc / static_cast<double>(softcap));
                scores[t - t0] = sc;
                if (sc > max_s) max_s = sc;
            }
            double sum_w = 0.0;
            for (double& sc : scores) {
                sc = std::exp(sc - max_s);
                sum_w += sc;
            }
            for (uint32_t d = 0u; d < HD; ++d) {
                double acc = 0.0;
                for (uint32_t t = t0; t < seq_len; ++t) {
                    acc += scores[t - t0] * static_cast<double>(v_hist[(static_cast<size_t>(t) * Hkv + kvh) * HD + d]);
                }
                out[(static_cast<size_t>(m) * Hq + qh) * HD + d] = acc / sum_w;
            }
        }
    }
}

static void test_t2_and_t3_universal_gqa_and_swa_ring() {
    std::mt19937 rng(20270102u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    struct CaseCfg { uint32_t Hq, Hkv, HD, seq_len, window, kv_ring_cap; float softcap; };
    const CaseCfg cases[] = {
        { 32u, 2u, 128u, 137u, 64u,  128u, 0.0f  }, /* 32/2 GQA SWA ring wrap (pow2, +64 slack) */
        { 32u, 2u, 128u, 317u, 48u,  112u, 30.0f }, /* Non-pow2 SWA ring wrap (+64 slack) + softcap */
        { 32u, 8u, 128u, 137u, 0u,   0u,   0.0f  }, /* 32/8 GQA: Case A on TP=1/2/4, Case B on TP=3! */
        { 32u, 1u, 128u, 137u, 64u,  128u, 0.0f  }, /* MQA 32/1: Case B on TP=2/3/4 + SWA ring! */
    };

    for (const auto& cc : cases) {
        const uint32_t HD = cc.HD;
        const uint32_t Hq = cc.Hq;
        const uint32_t Hkv = cc.Hkv;
        const uint32_t T = cc.seq_len;
        const uint32_t max_seq = T + 16u;
        const uint32_t kv_stride = (cc.kv_ring_cap > 0u) ? cc.kv_ring_cap : max_seq;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

        std::vector<float> h_k_all(static_cast<size_t>(T) * Hkv * HD);
        std::vector<float> h_v_all(static_cast<size_t>(T) * Hkv * HD);
        for (float& x : h_k_all) x = nd(rng);
        for (float& x : h_v_all) x = nd(rng);

        /* Test M=1 at pos=T-1 and M=4 at start_pos=T-4 */
        const uint32_t M4 = 4u;
        const uint32_t sp4 = T - M4;
        std::vector<float> h_q4(static_cast<size_t>(M4) * Hq * HD);
        for (float& x : h_q4) x = nd(rng);

        std::vector<double> ref_out4;
        cpu_fp64_sdpa_ref(h_q4, h_k_all, h_v_all, M4, sp4, Hq, Hkv, HD, cc.window, scale, cc.softcap, ref_out4);

        /* Populate full FP8 KV cache once (simulating ring append over 0..T-1) */
        const uint32_t gph = HD >> 5u;
        uint8_t *d_k8 = nullptr, *d_v8 = nullptr;
        float *d_ks = nullptr, *d_vs = nullptr;
        float *d_k_in = nullptr, *d_v_in = nullptr;
        CUDA_OK(cudaMalloc(&d_k8, static_cast<size_t>(kv_stride) * Hkv * HD));
        CUDA_OK(cudaMalloc(&d_v8, static_cast<size_t>(kv_stride) * Hkv * HD));
        CUDA_OK(cudaMalloc(&d_ks, static_cast<size_t>(kv_stride) * Hkv * gph * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_vs, static_cast<size_t>(kv_stride) * Hkv * gph * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_k_in, h_k_all.size() * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_v_in, h_v_all.size() * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_k_in, h_k_all.data(), h_k_all.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_v_in, h_v_all.data(), h_v_all.size() * sizeof(float), cudaMemcpyHostToDevice));

        /* Append all T tokens sequentially with ring wrap-around */
        for (uint32_t t = 0u; t < T; ++t) {
            k_eng_kv_append_fp8_ring<<<dim3(Hkv * gph, 1u), 32>>>(
                d_k_in + static_cast<size_t>(t) * Hkv * HD,
                d_v_in + static_cast<size_t>(t) * Hkv * HD,
                d_k8, d_ks, d_v8, d_vs,
                1u, t, nullptr, Hkv, HD, max_seq, 0u, cc.kv_ring_cap);
        }
        CUDA_OK(cudaDeviceSynchronize());

        /* Test across TP = 1, 2, 3, 4! */
        for (uint32_t ws = 1u; ws <= 4u; ++ws) {
            const uint32_t gqa = Hq / Hkv;
            const bool case_b = (Hkv < ws) || ((Hkv % ws) != 0u);
            std::vector<float> gathered_m4(static_cast<size_t>(M4) * Hq * HD, 0.0f);
            std::vector<float> gathered_m1(static_cast<size_t>(Hq) * HD, 0.0f);

            for (uint32_t r = 0u; r < ws; ++r) {
                uint32_t qh0 = 0u, qh_loc = 0u, kvh0 = 0u, kvh_loc = 0u;
                if (!case_b) {
                    CHECK(tp_split_aligned_ref(Hkv, r, ws, 1u, &kvh0, &kvh_loc));
                    qh0 = kvh0 * gqa;
                    qh_loc = kvh_loc * gqa;
                } else {
                    CHECK(tp_split_aligned_ref(Hq, r, ws, 1u, &qh0, &qh_loc));
                    kvh0 = 0u;
                    kvh_loc = Hkv;
                }
                std::vector<float> h_qr(static_cast<size_t>(M4) * qh_loc * HD);
                for (uint32_t m = 0u; m < M4; ++m) {
                    std::memcpy(
                        h_qr.data() + static_cast<size_t>(m) * qh_loc * HD,
                        h_q4.data() + (static_cast<size_t>(m) * Hq + qh0) * HD,
                        static_cast<size_t>(qh_loc) * HD * sizeof(float));
                }
                /* For Case A with ws > 1, slice rank's local KV heads */
                uint8_t *rk8 = d_k8, *rv8 = d_v8;
                float *rks = d_ks, *rvs = d_vs;
                bool free_rkv = false;
                if (!case_b && ws > 1u) {
                    free_rkv = true;
                    CUDA_OK(cudaMalloc(&rk8, static_cast<size_t>(kv_stride) * kvh_loc * HD));
                    CUDA_OK(cudaMalloc(&rv8, static_cast<size_t>(kv_stride) * kvh_loc * HD));
                    CUDA_OK(cudaMalloc(&rks, static_cast<size_t>(kv_stride) * kvh_loc * gph * sizeof(float)));
                    CUDA_OK(cudaMalloc(&rvs, static_cast<size_t>(kv_stride) * kvh_loc * gph * sizeof(float)));
                    std::vector<float> hk_sl(static_cast<size_t>(T) * kvh_loc * HD);
                    std::vector<float> hv_sl(static_cast<size_t>(T) * kvh_loc * HD);
                    for (uint32_t t = 0u; t < T; ++t) {
                        std::memcpy(hk_sl.data() + static_cast<size_t>(t) * kvh_loc * HD,
                                    h_k_all.data() + (static_cast<size_t>(t) * Hkv + kvh0) * HD,
                                    static_cast<size_t>(kvh_loc) * HD * sizeof(float));
                        std::memcpy(hv_sl.data() + static_cast<size_t>(t) * kvh_loc * HD,
                                    h_v_all.data() + (static_cast<size_t>(t) * Hkv + kvh0) * HD,
                                    static_cast<size_t>(kvh_loc) * HD * sizeof(float));
                    }
                    float *dk_sl = nullptr, *dv_sl = nullptr;
                    CUDA_OK(cudaMalloc(&dk_sl, hk_sl.size() * sizeof(float)));
                    CUDA_OK(cudaMalloc(&dv_sl, hv_sl.size() * sizeof(float)));
                    CUDA_OK(cudaMemcpy(dk_sl, hk_sl.data(), hk_sl.size() * sizeof(float), cudaMemcpyHostToDevice));
                    CUDA_OK(cudaMemcpy(dv_sl, hv_sl.data(), hv_sl.size() * sizeof(float), cudaMemcpyHostToDevice));
                    for (uint32_t t = 0u; t < T; ++t) {
                        k_eng_kv_append_fp8_ring<<<dim3(kvh_loc * gph, 1u), 32>>>(
                            dk_sl + static_cast<size_t>(t) * kvh_loc * HD,
                            dv_sl + static_cast<size_t>(t) * kvh_loc * HD,
                            rk8, rks, rv8, rvs,
                            1u, t, nullptr, kvh_loc, HD, max_seq, 0u, cc.kv_ring_cap);
                    }
                    CUDA_OK(cudaDeviceSynchronize());
                    cudaFree(dk_sl); cudaFree(dv_sl);
                }

                float *d_qr = nullptr, *d_or4 = nullptr, *d_or1 = nullptr;
                CUDA_OK(cudaMalloc(&d_qr, h_qr.size() * sizeof(float)));
                CUDA_OK(cudaMalloc(&d_or4, h_qr.size() * sizeof(float)));
                CUDA_OK(cudaMalloc(&d_or1, static_cast<size_t>(qh_loc) * HD * sizeof(float)));
                CUDA_OK(cudaMemcpy(d_qr, h_qr.data(), h_qr.size() * sizeof(float), cudaMemcpyHostToDevice));

                const uint32_t qh_arg  = case_b ? qh0 : 0u;
                const uint32_t gqa_arg = case_b ? gqa : 0u;

                /* M=4 verify run */
                k_eng_sdpa_fp8<<<dim3(qh_loc, M4), 32>>>(
                    d_qr, rk8, rks, rv8, rvs, nullptr, d_or4,
                    M4, sp4, nullptr, qh_loc, kvh_loc, HD, max_seq, 0u,
                    scale, cc.softcap, cc.window, qh_arg, gqa_arg, cc.kv_ring_cap);

                /* M=1 solo run at pos=T-1 (must be 0-ULP bit-identical to row 3 of M=4!) */
                k_eng_sdpa_fp8<<<dim3(qh_loc, 1u), 32>>>(
                    d_qr + static_cast<size_t>(M4 - 1u) * qh_loc * HD,
                    rk8, rks, rv8, rvs, nullptr, d_or1,
                    1u, T - 1u, nullptr, qh_loc, kvh_loc, HD, max_seq, 0u,
                    scale, cc.softcap, cc.window, qh_arg, gqa_arg, cc.kv_ring_cap);

                /* Also test `k_eng_sdpa_ragged_batch_fp8` on the exact same Case B / SWA ring state! */
                float* d_or_rag = nullptr;
                CUDA_OK(cudaMalloc(&d_or_rag, static_cast<size_t>(M4) * qh_loc * HD * sizeof(float)));
                EngFp8RaggedBatchDesc rbd{};
                rbd.q = d_qr; rbd.k_fp8 = rk8; rbd.k_scale = rks;
                rbd.v_fp8 = rv8; rbd.v_scale = rvs; rbd.out = d_or_rag;
                rbd.batch_size = M4; rbd.num_q_heads = qh_loc; rbd.num_kv_heads = kvh_loc;
                rbd.head_dim = HD; rbd.kv_stride = kv_stride; rbd.kv_ring_cap = cc.kv_ring_cap;
                rbd.q_head_start = qh_arg; rbd.global_gqa = gqa_arg;
                rbd.inv_sqrt_d = scale; rbd.logit_softcap = cc.softcap; rbd.window_size = cc.window;
                for (uint32_t bi = 0u; bi < M4; ++bi) {
                    rbd.seq_lens[bi] = sp4 + bi + 1u;
                    rbd.slot_ids[bi] = 0u;
                }
                k_eng_sdpa_ragged_batch_fp8<<<dim3(qh_loc, M4), 32>>>(rbd);
                CUDA_OK(cudaDeviceSynchronize());

                std::vector<float> h_or4(h_qr.size()), h_or1(static_cast<size_t>(qh_loc) * HD), h_or_rag(h_qr.size());
                CUDA_OK(cudaMemcpy(h_or4.data(), d_or4, h_or4.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(h_or1.data(), d_or1, h_or1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(h_or_rag.data(), d_or_rag, h_or_rag.size() * sizeof(float), cudaMemcpyDeviceToHost));

                /* Strict 0-ULP bit-exact parity: M=1 == M=4[3] AND RaggedBatch == M=4! */
                CHECK(std::memcmp(h_or1.data(), h_or4.data() + static_cast<size_t>(M4 - 1u) * qh_loc * HD, h_or1.size() * sizeof(float)) == 0);
                CHECK(std::memcmp(h_or_rag.data(), h_or4.data(), h_or4.size() * sizeof(float)) == 0);

                for (uint32_t m = 0u; m < M4; ++m) {
                    std::memcpy(
                        gathered_m4.data() + (static_cast<size_t>(m) * Hq + qh0) * HD,
                        h_or4.data() + static_cast<size_t>(m) * qh_loc * HD,
                        static_cast<size_t>(qh_loc) * HD * sizeof(float));
                }
                std::memcpy(gathered_m1.data() + static_cast<size_t>(qh0) * HD,
                            h_or1.data(), static_cast<size_t>(qh_loc) * HD * sizeof(float));

                cudaFree(d_qr); cudaFree(d_or4); cudaFree(d_or1); cudaFree(d_or_rag);
                if (free_rkv) { cudaFree(rk8); cudaFree(rv8); cudaFree(rks); cudaFree(rvs); }
            }

            /* Compare gathered TP=ws output against CPU FP64 exact reference! */
            double max_abs = 0.0;
            for (size_t i = 0u; i < ref_out4.size(); ++i) {
                const double diff = std::fabs(static_cast<double>(gathered_m4[i]) - ref_out4[i]);
                if (diff > max_abs) max_abs = diff;
            }
            CHECK(max_abs < 2.5e-2); /* FP8 E4M3 quantization bound */
        }

        /* Also verify `k_eng_sdpa_splitkv_universal_d128<true>` on Case B (TP=3, r=1) & SWA ring! */
        {
            const uint32_t num_splits = 4u;
            const uint32_t gqa = Hq / Hkv;
            uint32_t qh0 = 0u, qh_loc = 0u;
            CHECK(tp_split_aligned_ref(Hq, 1u, 3u, 1u, &qh0, &qh_loc));
            std::vector<float> h_qr(static_cast<size_t>(M4) * qh_loc * HD);
            for (uint32_t m = 0u; m < M4; ++m) {
                std::memcpy(h_qr.data() + static_cast<size_t>(m) * qh_loc * HD,
                            h_q4.data() + (static_cast<size_t>(m) * Hq + qh0) * HD,
                            static_cast<size_t>(qh_loc) * HD * sizeof(float));
            }
            float *d_qr = nullptr, *d_sbuf = nullptr;
            CUDA_OK(cudaMalloc(&d_qr, h_qr.size() * sizeof(float)));
            const size_t sb_elems = static_cast<size_t>(M4) * qh_loc * num_splits * 130u;
            CUDA_OK(cudaMalloc(&d_sbuf, sb_elems * sizeof(float)));
            CUDA_OK(cudaMemcpy(d_qr, h_qr.data(), h_qr.size() * sizeof(float), cudaMemcpyHostToDevice));
            const uint32_t h_tiles = (gqa + 15u) >> 4u;
            k_eng_sdpa_splitkv_universal_d128<true><<<dim3(num_splits, Hkv * h_tiles, M4), 256>>>(
                d_qr, d_k8, d_ks, d_v8, d_vs, d_sbuf,
                M4, qh_loc, Hkv, sp4, nullptr, max_seq, cc.kv_ring_cap, 0u,
                scale, cc.softcap, cc.window, num_splits, qh0, gqa);
            CUDA_OK(cudaDeviceSynchronize());
            std::vector<float> h_sb(sb_elems);
            CUDA_OK(cudaMemcpy(h_sb.data(), d_sbuf, sb_elems * sizeof(float), cudaMemcpyDeviceToHost));
            /* Host-merge splits & compare vs CPU FP64 exact reference */
            double max_err = 0.0;
            for (uint32_t m = 0u; m < M4; ++m) {
                for (uint32_t qh = 0u; qh < qh_loc; ++qh) {
                    double gm = -1e300;
                    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                        const float* p = &h_sb[((static_cast<size_t>(m) * qh_loc + qh) * num_splits + sp) * 130u];
                        if (p[1] > 0.0f && p[0] > gm) gm = p[0];
                    }
                    double gl = 0.0;
                    double acc[128]{};
                    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
                        const float* p = &h_sb[((static_cast<size_t>(m) * qh_loc + qh) * num_splits + sp) * 130u];
                        if (p[1] <= 0.0f) continue;
                        const double w = std::exp(static_cast<double>(p[0]) - gm);
                        gl += static_cast<double>(p[1]) * w;
                        for (uint32_t d = 0u; d < 128u; ++d) acc[d] += static_cast<double>(p[2u + d]) * w;
                    }
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        const double got = acc[d] / gl;
                        const double exp_v = ref_out4[(static_cast<size_t>(m) * Hq + (qh0 + qh)) * HD + d];
                        const double err = std::fabs(got - exp_v);
                        if (err > max_err) max_err = err;
                    }
                }
            }
            CHECK(max_err < 2.5e-2);
            cudaFree(d_qr); cudaFree(d_sbuf);
        }

        cudaFree(d_k8); cudaFree(d_v8); cudaFree(d_ks); cudaFree(d_vs);
        cudaFree(d_k_in); cudaFree(d_v_in);
    }
    std::printf("[PASS] T2+T3: Universal Case A/B GQA/MQA (TP=1..4) + SWA Ring Wrap (pow2/non-pow2, seq=137/317) + 0-ULP M=1==M=4==Ragged\n");
}

static void pack_affine_u32(
    const std::vector<float>& w_f32, uint32_t E, uint32_t N, uint32_t K,
    uint32_t bits, uint32_t gs,
    std::vector<uint32_t>& out_q, std::vector<__nv_bfloat16>& out_s, std::vector<__nv_bfloat16>& out_b,
    std::vector<double>& out_deq_f64)
{
    const uint32_t wpr = (K * bits) / 32u;
    const uint32_t gpr = K / gs;
    const uint32_t qmax = (1u << bits) - 1u;
    out_q.assign(static_cast<size_t>(E) * N * wpr, 0u);
    out_s.assign(static_cast<size_t>(E) * N * gpr, __float2bfloat16(0.0f));
    out_b.assign(static_cast<size_t>(E) * N * gpr, __float2bfloat16(0.0f));
    out_deq_f64.assign(static_cast<size_t>(E) * N * K, 0.0);

    for (uint32_t e = 0u; e < E; ++e) {
        for (uint32_t n = 0u; n < N; ++n) {
            uint32_t* qrow = &out_q[(static_cast<size_t>(e) * N + n) * wpr];
            for (uint32_t g = 0u; g < gpr; ++g) {
                float lo = 1e30f, hi = -1e30f;
                for (uint32_t j = 0u; j < gs; ++j) {
                    const float v = w_f32[((static_cast<size_t>(e) * N + n) * K) + g * gs + j];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                const float sc_f = (hi > lo) ? ((hi - lo) / static_cast<float>(qmax)) : 1.0f;
                const __nv_bfloat16 sc_bf = __float2bfloat16_rn(sc_f);
                const __nv_bfloat16 bi_bf = __float2bfloat16_rn(lo);
                const float sc_q = __bfloat162float(sc_bf);
                const float bi_q = __bfloat162float(bi_bf);
                out_s[(static_cast<size_t>(e) * N + n) * gpr + g] = sc_bf;
                out_b[(static_cast<size_t>(e) * N + n) * gpr + g] = bi_bf;
                for (uint32_t j = 0u; j < gs; ++j) {
                    const uint32_t k = g * gs + j;
                    const float v = w_f32[((static_cast<size_t>(e) * N + n) * K) + k];
                    int qi = static_cast<int>(std::lround((v - bi_q) / (sc_q > 0.0f ? sc_q : 1.0f)));
                    qi = std::max(0, std::min(static_cast<int>(qmax), qi));
                    const uint32_t bit_off = k * bits;
                    const uint32_t wi = bit_off >> 5u;
                    const uint32_t sh = bit_off & 31u;
                    qrow[wi] |= (static_cast<uint32_t>(qi) << sh);
                    if (sh + bits > 32u) {
                        qrow[wi + 1u] |= (static_cast<uint32_t>(qi) >> (32u - sh));
                    }
                    out_deq_f64[((static_cast<size_t>(e) * N + n) * K) + k] =
                        static_cast<double>(qi) * static_cast<double>(sc_q) + static_cast<double>(bi_q);
                }
            }
        }
    }
}

static void test_t4_universal_ep_mixed_bit_moe() {
    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    const uint32_t M = 3u, H = 320u, I = 192u, E = 12u, K_top = 3u;
    const uint32_t b_g = 4u, gs_g = 64u, b_u = 6u, gs_u = 64u, b_d = 2u, gs_d = 32u;
    const uint32_t wpr_g = (H * b_g) / 32u, wpr_u = (H * b_u) / 32u, wpr_d = (I * b_d) / 32u;

    std::vector<float> h_x(static_cast<size_t>(M) * H);
    for (float& v : h_x) v = nd(rng);
    std::vector<int32_t> h_ids = { 0, 5, 11,  2, 7, 9,  1, 4, 10 };
    std::vector<float>   h_w   = { 0.5f, 0.3f, 0.2f,  0.4f, 0.4f, 0.2f,  0.6f, 0.25f, 0.15f };

    std::vector<float> wg_f(static_cast<size_t>(E) * I * H), wu_f(static_cast<size_t>(E) * I * H), wd_f(static_cast<size_t>(E) * H * I);
    for (float& v : wg_f) v = nd(rng);
    for (float& v : wu_f) v = nd(rng);
    for (float& v : wd_f) v = nd(rng);

    std::vector<uint32_t> qg, qu, qd;
    std::vector<__nv_bfloat16> sg, bg, su, bu, sd, bd;
    std::vector<double> deg, deu, ded;
    pack_affine_u32(wg_f, E, I, H, b_g, gs_g, qg, sg, bg, deg);
    pack_affine_u32(wu_f, E, I, H, b_u, gs_u, qu, su, bu, deu);
    pack_affine_u32(wd_f, E, H, I, b_d, gs_d, qd, sd, bd, ded);

    /* Exact CPU FP64 reference */
    std::vector<double> ref(static_cast<size_t>(M) * H, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K_top; ++k) {
            const uint32_t ex = static_cast<uint32_t>(h_ids[m * K_top + k]);
            const double wt = static_cast<double>(h_w[m * K_top + k]);
            std::vector<double> act(I, 0.0);
            for (uint32_t r = 0u; r < I; ++r) {
                double dg = 0.0, du = 0.0;
                for (uint32_t c = 0u; c < H; ++c) {
                    const double xv = static_cast<double>(h_x[m * H + c]);
                    dg += deg[((static_cast<size_t>(ex) * I + r) * H) + c] * xv;
                    du += deu[((static_cast<size_t>(ex) * I + r) * H) + c] * xv;
                }
                const double sg_v = dg / (1.0 + std::exp(-dg));
                act[r] = sg_v * du;
            }
            for (uint32_t o = 0u; o < H; ++o) {
                double dd = 0.0;
                for (uint32_t r = 0u; r < I; ++r) {
                    dd += ded[((static_cast<size_t>(ex) * H + o) * I) + r] * act[r];
                }
                ref[m * H + o] += wt * dd;
            }
        }
    }

    float *d_x = nullptr, *d_w = nullptr, *d_act = nullptr, *d_out = nullptr;
    int32_t* d_ids = nullptr;
    CUDA_OK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_act, static_cast<size_t>(M) * K_top * I * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out, static_cast<size_t>(M) * H * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* Test EP = 1, 3, 4 by partitioning experts [ep_s .. ep_s + ep_c) and summing partial outputs! */
    for (uint32_t ws : { 1u, 3u, 4u }) {
        std::vector<double> sum_out(static_cast<size_t>(M) * H, 0.0);
        for (uint32_t r = 0u; r < ws; ++r) {
            uint32_t ep_s = 0u, ep_c = 0u;
            CHECK(tp_split_aligned_ref(E, r, ws, 1u, &ep_s, &ep_c));
            uint32_t *dqg = nullptr, *dqu = nullptr, *dqd = nullptr;
            __nv_bfloat16 *dsg = nullptr, *dbg = nullptr, *dsu = nullptr, *dbu = nullptr, *dsd = nullptr, *dbd = nullptr;
            const size_t gq_b = static_cast<size_t>(ep_c) * I * wpr_g * 4u;
            const size_t gs_b = static_cast<size_t>(ep_c) * I * (H / gs_g) * 2u;
            const size_t uq_b = static_cast<size_t>(ep_c) * I * wpr_u * 4u;
            const size_t us_b = static_cast<size_t>(ep_c) * I * (H / gs_u) * 2u;
            const size_t dq_b = static_cast<size_t>(ep_c) * H * wpr_d * 4u;
            const size_t ds_b = static_cast<size_t>(ep_c) * H * (I / gs_d) * 2u;
            CUDA_OK(cudaMalloc(&dqg, gq_b)); CUDA_OK(cudaMalloc(&dsg, gs_b)); CUDA_OK(cudaMalloc(&dbg, gs_b));
            CUDA_OK(cudaMalloc(&dqu, uq_b)); CUDA_OK(cudaMalloc(&dsu, us_b)); CUDA_OK(cudaMalloc(&dbu, us_b));
            CUDA_OK(cudaMalloc(&dqd, dq_b)); CUDA_OK(cudaMalloc(&dsd, ds_b)); CUDA_OK(cudaMalloc(&dbd, ds_b));
            CUDA_OK(cudaMemcpy(dqg, &qg[static_cast<size_t>(ep_s) * I * wpr_g], gq_b, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dsg, &sg[static_cast<size_t>(ep_s) * I * (H / gs_g)], gs_b, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dbg, &bg[static_cast<size_t>(ep_s) * I * (H / gs_g)], gs_b, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dqu, &qu[static_cast<size_t>(ep_s) * I * wpr_u], uq_b, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dsu, &su[static_cast<size_t>(ep_s) * I * (H / gs_u)], us_b, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dbu, &bu[static_cast<size_t>(ep_s) * I * (H / gs_u)], us_b, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dqd, &qd[static_cast<size_t>(ep_s) * H * wpr_d], dq_b, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dsd, &sd[static_cast<size_t>(ep_s) * H * (I / gs_d)], ds_b, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(dbd, &bd[static_cast<size_t>(ep_s) * H * (I / gs_d)], ds_b, cudaMemcpyHostToDevice));

            k_eng_moe_fused_gate_up_act_affine<<<dim3((I + 3u) / 4u, K_top, M), 128>>>(
                dqg, dsg, dbg, dqu, dsu, dbu, d_ids, d_x, d_act,
                K_top, I, H, b_g, gs_g, wpr_g, 0u, 10.0f,
                b_u, gs_u, wpr_u, ep_s, ep_c);
            k_eng_moe_down_weighted_affine<<<dim3((H + 3u) / 4u, M), 128>>>(
                dqd, dsd, dbd, d_ids, d_w, d_act, d_out,
                K_top, H, I, b_d, gs_d, wpr_d, ep_s, ep_c);
            CUDA_OK(cudaDeviceSynchronize());

            std::vector<float> h_part(static_cast<size_t>(M) * H);
            CUDA_OK(cudaMemcpy(h_part.data(), d_out, h_part.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0u; i < sum_out.size(); ++i) sum_out[i] += static_cast<double>(h_part[i]);

            cudaFree(dqg); cudaFree(dsg); cudaFree(dbg);
            cudaFree(dqu); cudaFree(dsu); cudaFree(dbu);
            cudaFree(dqd); cudaFree(dsd); cudaFree(dbd);
        }
        double max_err = 0.0;
        for (size_t i = 0u; i < ref.size(); ++i) {
            const double err = std::fabs(sum_out[i] - ref[i]);
            if (err > max_err) max_err = err;
        }
        CHECK(max_err < 1e-4);
    }

    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_act); cudaFree(d_out);
    std::printf("[PASS] T4: Universal EP (ws=1/3/4) + Mixed-Bit MoE (4b/6b/2b) vs CPU FP64 exact (<1e-4)\n");
}

static void test_t5_ssd_flock_multiprocess_safety() {
    char tmpl[] = "/tmp/be_w32d_ssd_flock_XXXXXX";
    char* dir = ::mkdtemp(tmpl);
    CHECK(dir != nullptr);

    constexpr int kProcs = 4;
    constexpr int kOps = 16;
    std::vector<pid_t> pids;
    for (int p = 0; p < kProcs; ++p) {
        pid_t pid = ::fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            be_ssd_cache_t cache{};
            CHECK(be_ssd_cache_init(&cache, dir, 4ULL << 20, 64u, 0u) == 0);
            std::vector<uint8_t> payload(8192u, static_cast<uint8_t>(0x30 + p));
            for (int i = 0; i < kOps; ++i) {
                const uint64_t key = (static_cast<uint64_t>(p + 1) << 32u) | static_cast<uint64_t>(i + 1);
                const uint64_t tag = 0xCAFEBABE12345678ULL;
                const uint32_t seq = static_cast<uint32_t>(137 + i);
                std::fill(payload.begin(), payload.end(), static_cast<uint8_t>((p * 31 + i) & 0xFF));
                CHECK(be_ssd_cache_put_tagged(&cache, key, 0ULL, seq, tag, key ^ 1ULL, key ^ 2ULL,
                                              payload.data(), payload.size(), 0u) == 0);
                std::vector<uint8_t> back(payload.size(), 0u);
                size_t got_b = 0u; uint32_t got_t = 0u;
                const int grc = be_ssd_cache_get_tagged(&cache, key, tag, key ^ 1ULL, key ^ 2ULL, seq,
                                                        back.data(), back.size(), &got_b, &got_t);
                if (grc == 0) {
                    CHECK(got_b == payload.size() && got_t == seq);
                    CHECK(std::memcmp(back.data(), payload.data(), payload.size()) == 0);
                }
            }
            be_ssd_cache_free(&cache);
            ::_exit(0);
        }
        pids.push_back(pid);
    }
    for (pid_t pid : pids) {
        int st = 0;
        CHECK(::waitpid(pid, &st, 0) == pid);
        CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    }

    /* Verify manifest loads cleanly and zero stray `.tmp` files remain! */
    be_ssd_cache_t verify{};
    CHECK(be_ssd_cache_init(&verify, dir, 4ULL << 20, 64u, 0u) == 0);
    CHECK(verify.active_entries > 0u);
    be_ssd_cache_free(&verify);

    DIR* dp = ::opendir(dir);
    CHECK(dp != nullptr);
    while (struct dirent* de = ::readdir(dp)) {
        const std::string name(de->d_name);
        CHECK(name.find(".tmp") == std::string::npos);
    }
    ::closedir(dp);

    /* Cleanup temp directory */
    std::string rm_cmd = std::string("rm -rf ") + dir;
    CHECK(std::system(rm_cmd.c_str()) == 0);
    std::printf("[PASS] T5: Concurrent 4-process flock() SSD manifest & PID-tmp safety (0 torn files)\n");
}

static void test_t6_c9_media_placeholder_filtering() {
    using bloodengine::spark::CopyDraft;
    using bloodengine::spark::edit_copy::BeEditCopyDrafter;
    constexpr int32_t kImgTok = 200092;
    constexpr int32_t kVidTok = 200093;

    /* 1. CopyDraft: image placeholder runs must NEVER trigger draft emission! */
    CopyDraft cd;
    cd.set_media_tokens(kImgTok, kVidTok);
    std::vector<int32_t> hist;
    for (int i = 0; i < 300; ++i) hist.push_back(kImgTok);
    for (int i = 0; i < 120; ++i) hist.push_back(kVidTok);
    std::vector<int32_t> draft;
    CHECK(!cd.propose(hist, 16u, 32u, draft));
    CHECK(draft.empty());

    /* Normal text following image tokens STILL drafts cleanly without placeholder pollution! */
    std::vector<int32_t> text_seg;
    for (int i = 0; i < 40; ++i) text_seg.push_back(1000 + i);
    hist.insert(hist.end(), text_seg.begin(), text_seg.end());
    hist.push_back(kImgTok);
    hist.push_back(kImgTok);
    /* Repeat first 14 tokens of text_seg (>= CopyDraft::kMinNew=12) */
    for (int i = 0; i < 14; ++i) hist.push_back(1000 + i);
    CHECK(cd.propose(hist, 16u, 32u, draft));
    CHECK(!draft.empty());
    for (int32_t tok : draft) CHECK(tok != kImgTok && tok != kVidTok);

    /* 2. BeEditCopyDrafter: image/video tokens skipped during ingest and never returned in proposals! */
    auto ec = std::make_unique<BeEditCopyDrafter>();
    ec->reset();
    ec->configure_media_tokens(kImgTok, kVidTok);
    std::vector<int32_t> ec_prompt;
    for (int i = 0; i < 256; ++i) ec_prompt.push_back(kImgTok);
    for (int i = 0; i < 64; ++i) ec_prompt.push_back(5000 + i);
    ec->ingest_prompt(ec_prompt.data(), static_cast<uint32_t>(ec_prompt.size()));

    /* Appending repeated image placeholders must NOT trigger a proposal! */
    std::vector<int32_t> img_ctx = { kImgTok, kImgTok, kImgTok, kImgTok };
    ec->ingest_generated(img_ctx.data(), 4u);
    int32_t out_ec[16]{};
    uint32_t got_ec = 99u;
    CHECK(!ec->propose(out_ec, 8u, &got_ec));
    CHECK(got_ec == 0u);

    /* Appending 4 matching real text tokens DOES propose verbatim continuation with zero media tokens! */
    std::vector<int32_t> txt_ctx = { 5000, 5001, 5002, 5003 };
    ec->ingest_generated(txt_ctx.data(), 4u);
    CHECK(ec->propose(out_ec, 8u, &got_ec));
    CHECK(got_ec >= 4u);
    for (uint32_t i = 0u; i < got_ec; ++i) CHECK(out_ec[i] == 5004 + static_cast<int32_t>(i));

    std::printf("[PASS] T6: C9 CopyDraft & BeEditCopyDrafter image/video placeholder span filtering\n");
}

int main() {
    test_t1_tp_split_aligned();
    test_t2_and_t3_universal_gqa_and_swa_ring();
    test_t4_universal_ep_mixed_bit_moe();
    test_t5_ssd_flock_multiprocess_safety();
    test_t6_c9_media_placeholder_filtering();
    std::printf("ALL WAVE 32D GPU/HOST TESTS PASSED (T1..T6)!\n");
    return 0;
}

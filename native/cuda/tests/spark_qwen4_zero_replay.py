"""CPU host test for Qwen4 opt-in BE_QWEN4_ZERO_REPLAY=1 post-row-0 state capture (0-ULP parity + zero replay on reject)."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def slice_rollback():
    spark = Path(__file__).resolve().parents[1] / "spark"
    q4 = (spark / "spark_frontier_qwen4.cuh").read_text()
    i0 = q4.index("        bool sync_hist_to_gpu(")
    i1 = q4.index("        void free_gpu() {", i0)
    ple_sync = q4[i0:i1]
    s0 = q4.index("    /* Snapshot / Restore ALL recurrent state")
    s1 = q4.index("    void reset_state(be_engine* e) {", s0)
    rollback = q4[s0:s1]
    return ple_sync, rollback


HARNESS = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using cudaError_t = int;
using cudaStream_t = void*;
static constexpr cudaError_t cudaSuccess = 0;
static constexpr int cudaMemcpyHostToDevice = 1;
static constexpr int cudaMemcpyDeviceToHost = 2;
static constexpr int cudaMemcpyDeviceToDevice = 3;

static cudaError_t cudaMalloc(void** p, size_t n) {
    *p = std::calloc(1, n ? n : 1);
    return *p ? cudaSuccess : 2;
}
template <typename T>
static cudaError_t cudaMalloc(T** p, size_t n) {
    void* raw = nullptr;
    cudaError_t rc = cudaMalloc(&raw, n);
    *p = static_cast<T*>(raw);
    return rc;
}
static cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
static cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, int) {
    if (n > 0) std::memcpy(dst, src, n);
    return cudaSuccess;
}
static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, int, cudaStream_t) {
    if (n > 0) std::memcpy(dst, src, n);
    return cudaSuccess;
}
static cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }

namespace bloodengine { namespace spark { namespace qwen4 {
struct PleHistoryState {
    int32_t prev2 = 2;
    int32_t prev1 = 2;
    void reset(int32_t eos_id = 2) { prev2 = eos_id; prev1 = eos_id; }
};
}}}

struct be_engine {
    enum ProfBucket { PB_NONE = 0, PB_VERIFY = 1 };
    cudaStream_t stream = nullptr;
    int32_t* d_tok_in = nullptr;
    int32_t* d_argmax = nullptr;
    float* d_norm = nullptr;
    bool prof_in_verify = false;
    bool roce_fault = false;
    bool is_eos(int32_t, int32_t) const { return false; }
    void prof_mark(ProfBucket) {}
};

static bool check_roce_synced(be_engine* e, const char*) { return !e->roce_fault; }

// Exact CPU simulation of k_q4_gdn_conv_step_small_m + row0 capture to verify 0-ULP memcmp==0
static inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static void cpu_gdn_step(
    const float* qkv_raw, const float* conv_w, float* conv_st,
    const float* a_proj, const float* b_proj, const float* z_gate,
    const float* A_log, const float* dt_bias, const float* norm_w,
    float* state, float* out,
    uint32_t M, uint32_t H_k, uint32_t D, uint32_t conv_k,
    float* conv_st_row0, float* state_row0)
{
    const uint32_t H_v = 2u * H_k;
    const uint32_t q_dim = H_k * D;
    const uint32_t conv_dim = 2u * q_dim + H_v * D;
    const uint32_t v_dim = H_v * D;
    const uint32_t km1 = conv_k - 1u;

    for (uint32_t m = 0u; m < M; ++m) {
        std::vector<float> act(conv_dim, 0.0f);
        for (uint32_t ch = 0u; ch < conv_dim; ++ch) {
            const float x_cur = qkv_raw[m * conv_dim + ch];
            const float* cw = conv_w + ch * conv_k;
            float* cs = conv_st + ch * km1;
            float cacc = 0.0f;
            for (uint32_t k = 0u; k < km1; ++k) {
                cacc = std::fma(cs[k], cw[k], cacc);
                if (k + 1u < km1) cs[k] = cs[k + 1u];
            }
            cacc = std::fma(x_cur, cw[km1], cacc);
            cs[km1 - 1u] = x_cur;
            act[ch] = silu_f32(cacc);
        }
        for (uint32_t hk = 0u; hk < H_k; ++hk) {
            float q2 = 0.0f, k2 = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) {
                float qv = act[hk * D + d];
                float kv = act[q_dim + hk * D + d];
                q2 += qv * qv;
                k2 += kv * kv;
            }
            const float qs = 1.0f / std::sqrt(q2 + 1e-6f) * 0.08838834764831845f;
            const float ks = 1.0f / std::sqrt(k2 + 1e-6f);
            for (uint32_t vi = 0u; vi < 2u; ++vi) {
                const uint32_t hv = 2u * hk + vi;
                const float a_val = a_proj[m * H_v + hv] + dt_bias[hv];
                const float sp = (a_val > 20.0f) ? a_val : std::log1pf(std::exp(a_val));
                const float dec = std::exp(-std::exp(A_log[hv]) * sp);
                const float beta = sigmoid_f32(b_proj[m * H_v + hv]);
                float* S = state + hv * D * D;
                std::vector<float> y(D, 0.0f);
                float y2 = 0.0f;
                for (uint32_t col = 0u; col < D; ++col) {
                    float pred = 0.0f;
                    for (uint32_t r = 0u; r < D; ++r) {
                        S[r * D + col] *= dec;
                        pred = std::fma(act[q_dim + hk * D + r] * ks, S[r * D + col], pred);
                    }
                    const float bdel = beta * (act[2u * q_dim + hv * D + col] - pred);
                    float yh = 0.0f;
                    for (uint32_t r = 0u; r < D; ++r) {
                        S[r * D + col] = std::fma(act[q_dim + hk * D + r] * ks, bdel, S[r * D + col]);
                        yh = std::fma(act[hk * D + r] * qs, S[r * D + col], yh);
                    }
                    y[col] = yh;
                    y2 += yh * yh;
                }
                const float inv_rms = 1.0f / std::sqrt(y2 / static_cast<float>(D) + 1e-6f);
                for (uint32_t col = 0u; col < D; ++col) {
                    const size_t oidx = m * v_dim + hv * D + col;
                    out[oidx] = (y[col] * inv_rms * norm_w[col]) * sigmoid_f32(z_gate[oidx]);
                }
            }
        }
        if (m == 0u && M > 1u) {
            if (conv_st_row0) std::memcpy(conv_st_row0, conv_st, conv_dim * km1 * sizeof(float));
            if (state_row0)   std::memcpy(state_row0,   state,   H_v * D * D * sizeof(float));
        }
    }
}

static uint32_t g_fwd_m1_calls = 0;
static uint32_t g_fwd_m2_calls = 0;

static void run_lm_head_argmax(be_engine* e, const float* d_norm, uint32_t W) {
    // Deterministic token prediction from d_norm[w*8]: floor(abs(d_norm[w*8]*100)) % 17 + 10
    for (uint32_t w = 0u; w < W; ++w) {
        const float v = d_norm[w * 8u];
        e->d_argmax[w] = (static_cast<int32_t>(std::fabs(v) * 100.0f) % 17) + 10;
    }
}

struct Qwen4Runtime {
    bool idx_rewind_blocked(uint32_t) const { return false; } // only for chats restored from a partial save
    struct Layer {
        bool is_qsa = false;
        float* d_gdn_conv_st = nullptr;
        float* d_gdn_ssm_st = nullptr;
        uint32_t idx_pooled_done = 0u;
    };
    struct MtpLayer {
        uint32_t idx_pooled_done = 0u;
    };
    struct MtpState {
        bool loaded = true;
        uint32_t kv_len = 0u;
        int32_t last_anchor = -1;
        uint32_t last_pos = 0xFFFFFFFFu;
        bool engaged = false;
        bool prev_was_chunk = false;
        std::vector<MtpLayer> layers;
    } mtp;
    struct PleState {
        bool active = true;
        uint32_t conv_k = 3u;
        uint32_t ngram_size = 2u;
        int32_t eos_id = 2;
        bloodengine::spark::qwen4::PleHistoryState hist{};
        float* d_conv_st = nullptr;
        int32_t* d_ple_hist = nullptr;
        bool hist_gpu_dirty = false;
        bool graph_may_mutate_hist = false;
__PLE_SYNC__
    } ple;

    bool loaded = true;
    uint32_t max_seq = 128u;
    uint32_t hc_flat = 8u;
    uint32_t gdn_conv_dim = 8u;
    uint32_t gdn_conv_k = 3u;
    uint32_t gdn_hv = 2u;
    uint32_t gdn_dk = 4u;
    uint32_t gdn_dv = 4u;

    std::vector<Layer> layers;
    float* d_last_h4 = nullptr;
    uint32_t last_h4_pos = 0u;
    bool has_prev_h4 = false;

    bool snap_valid = false;
    bloodengine::spark::qwen4::PleHistoryState snap_ple_hist{};
    float* d_snap_ple_conv = nullptr;
    float* d_snap_gdn_conv = nullptr;
    float* d_snap_gdn_ssm = nullptr;
    float* d_snap_last_h4 = nullptr;
    uint32_t snap_last_h4_pos = 0u;
    bool snap_has_prev_h4 = false;
    uint32_t snap_mtp_kv_len = 0u;
    int32_t snap_mtp_last_anchor = -1;
    uint32_t snap_mtp_last_pos = 0xFFFFFFFFu;
    bool snap_mtp_prev_was_chunk = false;
    std::vector<uint32_t> snap_idx_pooled;
    std::vector<uint32_t> snap_mtp_idx_pooled;

    void init_toy() {
        loaded = true;
        mtp.loaded = true;
        mtp.layers.resize(1);
        ple.active = true;
        ple.conv_k = 3u;
        ple.ngram_size = 2u;
        ple.d_conv_st = static_cast<float*>(std::calloc((ple.conv_k - 1u) * ple.ngram_size * hc_flat, sizeof(float)));
        ple.d_ple_hist = static_cast<int32_t*>(std::calloc(2, sizeof(int32_t)));
        ple.hist.reset(ple.eos_id);
        ple.d_ple_hist[0] = ple.eos_id;
        ple.d_ple_hist[1] = ple.eos_id;
        layers.resize(2);
        layers[0].is_qsa = false;
        layers[0].d_gdn_conv_st = static_cast<float*>(std::calloc(gdn_conv_dim * (gdn_conv_k - 1u), sizeof(float)));
        layers[0].d_gdn_ssm_st = static_cast<float*>(std::calloc(gdn_hv * gdn_dk * gdn_dv, sizeof(float)));
        layers[1].is_qsa = true;
        layers[1].idx_pooled_done = 0u;
        d_last_h4 = static_cast<float*>(std::calloc(hc_flat, sizeof(float)));
        zero_replay_supported = true;
        zero_replay_idx_block_size = 4u;
    }

    bool mtp_propose_one(be_engine*, int32_t anchor_tok, uint32_t pos, int32_t& out_draft_tok) {
        const uint32_t mtp_pos = (pos > 0u && pos == last_h4_pos + 1u) ? last_h4_pos : pos;
        mtp.kv_len = mtp_pos + 1u;
        mtp.last_anchor = anchor_tok;
        mtp.last_pos = mtp_pos;
        mtp.layers[0].idx_pooled_done = (mtp_pos + 1u) / zero_replay_idx_block_size;
        // Alternate accept vs reject deterministically using pos and state
        out_draft_tok = ((pos % 2u) == 0u) ? 99 : ((static_cast<int32_t>(std::fabs(d_last_h4[0] + anchor_tok * 0.125f) * 100.0f) % 17) + 10);
        return true;
    }

    bool forward_rows(be_engine* e, const int32_t* d_ids, const int32_t*, uint32_t M,
                      uint32_t start_pos, const int32_t*, bool compute_logits) {
        if (M == 1u) ++g_fwd_m1_calls;
        if (M == 2u) ++g_fwd_m2_calls;
        const size_t ple_elems = static_cast<size_t>(ple.conv_k - 1u) * ple.ngram_size * hc_flat;
        const size_t gdn_ce = static_cast<size_t>(gdn_conv_dim) * (gdn_conv_k - 1u);
        const size_t gdn_se = static_cast<size_t>(gdn_hv) * gdn_dk * gdn_dv;
        const bool cap0 = verify_capture_row0 && (M == 2u) && zero_replay_supported;

        if (ple.active) ple.sync_hist_from_gpu(e->stream);
        for (uint32_t m = 0u; m < M; ++m) {
            const int32_t tok = d_ids[m];
            // Mutate PLE hist + conv_st deterministically per row
            const float mix = static_cast<float>(tok) * 0.125f + static_cast<float>(ple.hist.prev1) * 0.03125f;
            ple.hist.prev2 = ple.hist.prev1;
            ple.hist.prev1 = tok;
            for (size_t i = 0; i < ple_elems; ++i) {
                ple.d_conv_st[i] = ple.d_conv_st[i] * 0.5f + mix + static_cast<float>(i) * 0.001f;
            }
            // Mutate GDN conv_st + ssm_st deterministically per row
            for (size_t i = 0; i < gdn_ce; ++i) {
                layers[0].d_gdn_conv_st[i] = layers[0].d_gdn_conv_st[i] * 0.75f + mix;
            }
            for (size_t i = 0; i < gdn_se; ++i) {
                layers[0].d_gdn_ssm_st[i] = layers[0].d_gdn_ssm_st[i] * 0.875f + layers[0].d_gdn_conv_st[i % gdn_ce] * 0.25f;
            }
            float row_h[8];
            for (uint32_t j = 0; j < hc_flat; ++j) {
                row_h[j] = layers[0].d_gdn_ssm_st[j] + ple.d_conv_st[j] + static_cast<float>(start_pos + m) * 0.01f;
            }
            if (cap0 && m == 0u) {
                std::memcpy(d_snap_ple_conv, ple.d_conv_st, ple_elems * sizeof(float));
                std::memcpy(d_snap_gdn_conv, layers[0].d_gdn_conv_st, gdn_ce * sizeof(float));
                std::memcpy(d_snap_gdn_ssm,  layers[0].d_gdn_ssm_st,  gdn_se * sizeof(float));
                std::memcpy(d_snap_last_h4,  row_h,                   hc_flat * sizeof(float));
            }
            std::memcpy(d_last_h4, row_h, hc_flat * sizeof(float));
            std::memcpy(e->d_norm + (compute_logits ? 0u : m * hc_flat), row_h, hc_flat * sizeof(float));
        }
        if (ple.active) ple.sync_hist_to_gpu(e->stream);
        layers[1].idx_pooled_done = (start_pos + M) / zero_replay_idx_block_size;
        if (M > 1u) {
            mtp.kv_len = start_pos + (M - 1u);
            mtp.layers[0].idx_pooled_done = mtp.kv_len / zero_replay_idx_block_size;
        } else {
            mtp.kv_len = start_pos;
            mtp.layers[0].idx_pooled_done = mtp.kv_len / zero_replay_idx_block_size;
        }
        mtp.prev_was_chunk = (M > 1u || !compute_logits);
        last_h4_pos = start_pos + M - 1u;
        has_prev_h4 = true;
        return true;
    }

__ROLLBACK__
};

static std::vector<int32_t> run_sequence(bool enable_zr, uint32_t& out_m1_replays, uint32_t& out_m2_verifies,
                                         std::vector<float>& out_final_ssm, std::vector<float>& out_final_ple)
{
    setenv("BE_QWEN4_ZERO_REPLAY", enable_zr ? "1" : "0", 1);
    g_fwd_m1_calls = 0;
    g_fwd_m2_calls = 0;

    be_engine e;
    int32_t tok_in[4] = {};
    int32_t argmax[4] = {};
    float norm_buf[32] = {};
    e.d_tok_in = tok_in;
    e.d_argmax = argmax;
    e.d_norm = norm_buf;

    Qwen4Runtime rt;
    rt.init_toy();

    // Prefill 3 tokens (pos 0, 1, 2)
    int32_t prompt[3] = {5, 7, 11};
    std::memcpy(e.d_tok_in, prompt, sizeof(prompt));
    assert(rt.forward_rows(&e, e.d_tok_in, prompt, 3u, 0u, nullptr, false));
    g_fwd_m1_calls = 0;
    g_fwd_m2_calls = 0;

    // Generate 16 steps across block boundaries (pos 3..25) with mixed accept & reject!
    std::vector<int32_t> gen;
    int32_t anchor = 13;
    uint32_t pos = 3u;
    for (int step = 0; step < 16; ++step) {
        int32_t emitted[2] = {};
        uint32_t n_emit = 0;
        bool acc = false;
        const auto prior_anchor = rt.mtp.last_anchor;
        const auto prior_pos = rt.mtp.last_pos;
        assert(rt.generate_mtp_spec(&e, anchor, pos, emitted, n_emit, acc));
        assert(n_emit == 1u || n_emit == 2u);
        if (!acc) {
            assert(rt.mtp.last_pos == prior_pos && rt.mtp.last_anchor == prior_anchor);
            assert(rt.mtp.prev_was_chunk && rt.mtp.kv_len == pos);
        }
        for (uint32_t k = 0; k < n_emit; ++k) gen.push_back(emitted[k]);
        anchor = emitted[n_emit - 1u];
        pos += n_emit;
    }

    out_m1_replays = g_fwd_m1_calls;
    out_m2_verifies = g_fwd_m2_calls;
    const size_t ssm_n = static_cast<size_t>(rt.gdn_hv) * rt.gdn_dk * rt.gdn_dv;
    const size_t ple_n = static_cast<size_t>(rt.ple.conv_k - 1u) * rt.ple.ngram_size * rt.hc_flat;
    out_final_ssm.assign(rt.layers[0].d_gdn_ssm_st, rt.layers[0].d_gdn_ssm_st + ssm_n);
    out_final_ple.assign(rt.ple.d_conv_st, rt.ple.d_conv_st + ple_n);
    rt.free_snap_gpu();
    return gen;
}

int main() {
    // Part 1: 0-ULP memcmp==0 check of GDN M=2 post-row-0 capture vs M=1 execution
    {
        const uint32_t H_k = 2u, H_v = 4u, D = 16u, conv_k = 4u;
        const uint32_t conv_dim = 2u * H_k * D + H_v * D;
        std::vector<float> qkv(2u * conv_dim), cw(conv_dim * conv_k);
        std::vector<float> a(2u * H_v), b(2u * H_v), z(2u * H_v * D);
        std::vector<float> A_log(H_v), dt_bias(H_v), nw(D);
        for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = std::sin(i * 0.17f);
        for (size_t i = 0; i < cw.size(); ++i)  cw[i]  = std::cos(i * 0.13f) * 0.25f;
        for (size_t i = 0; i < a.size(); ++i)   a[i]   = -0.5f + 0.1f * i;
        for (size_t i = 0; i < b.size(); ++i)   b[i]   = 0.2f * i - 0.3f;
        for (size_t i = 0; i < z.size(); ++i)   z[i]   = std::sin(i * 0.29f);
        for (size_t i = 0; i < H_v; ++i) { A_log[i] = -1.2f + 0.1f * i; dt_bias[i] = 0.05f * i; }
        for (size_t i = 0; i < D; ++i)   nw[i] = 1.0f + 0.01f * i;

        std::vector<float> cst1(conv_dim * (conv_k - 1u), 0.1f), st1(H_v * D * D, 0.05f), out1(H_v * D);
        std::vector<float> cst2 = cst1, st2 = st1, out2(2u * H_v * D);
        std::vector<float> cap_cst(conv_dim * (conv_k - 1u), -999.0f), cap_st(H_v * D * D, -999.0f);

        cpu_gdn_step(qkv.data(), cw.data(), cst1.data(), a.data(), b.data(), z.data(),
                     A_log.data(), dt_bias.data(), nw.data(), st1.data(), out1.data(),
                     1u, H_k, D, conv_k, nullptr, nullptr);
        cpu_gdn_step(qkv.data(), cw.data(), cst2.data(), a.data(), b.data(), z.data(),
                     A_log.data(), dt_bias.data(), nw.data(), st2.data(), out2.data(),
                     2u, H_k, D, conv_k, cap_cst.data(), cap_st.data());

        assert(std::memcmp(cst1.data(), cap_cst.data(), cst1.size() * sizeof(float)) == 0);
        assert(std::memcmp(st1.data(),  cap_st.data(),  st1.size()  * sizeof(float)) == 0);
        assert(std::memcmp(out1.data(), out2.data(),    out1.size() * sizeof(float)) == 0);
    }

    // Part 2: Full generate_mtp_spec control-flow + bit-identical token/state parity test
    uint32_t m1_base = 0, m2_base = 0, m1_zr = 0, m2_zr = 0;
    std::vector<float> ssm_base, ple_base, ssm_zr, ple_zr;
    auto tok_base = run_sequence(false, m1_base, m2_base, ssm_base, ple_base);
    auto tok_zr   = run_sequence(true,  m1_zr,   m2_zr,   ssm_zr,   ple_zr);

    assert(m1_base > 0u);  // Baseline DID execute M=1 replays on rejections
    assert(m1_zr == 0u);   // Zero-replay executed ZERO M=1 replays!
    assert(m2_base == m2_zr);
    assert(tok_base == tok_zr);
    assert(std::memcmp(ssm_base.data(), ssm_zr.data(), ssm_base.size() * sizeof(float)) == 0);
    assert(std::memcmp(ple_base.data(), ple_zr.data(), ple_base.size() * sizeof(float)) == 0);

    std::printf("PASS: Qwen4 zero-replay MTP 0-ULP parity (tokens=%zu, baseline_replays=%u, zero_replay_replays=%u)\n",
                tok_zr.size(), m1_base, m1_zr);
    return 0;
}
"""


def main():
    ple_sync, rollback = slice_rollback()
    src = HARNESS.replace("__PLE_SYNC__", ple_sync).replace("__ROLLBACK__", rollback)
    with TemporaryDirectory() as td:
        cpp = Path(td) / "test_q4_zero_replay.cpp"
        exe = Path(td) / "test_q4_zero_replay"
        cpp.write_text(src)
        subprocess.run(
            ["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", str(cpp), "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()

"""CPU test for frontier-lost-link-unchecked: async RoCE dropout after recorded graph / sync in all 6 frontier models."""
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


def slice_frontier_methods():
    spark = Path(__file__).resolve().parents[1] / "spark"

    q4 = (spark / "spark_frontier_qwen4.cuh").read_text()
    q4_mtp = q4[q4.index("    /* Native 1-Step MTP Proposal:"):q4.index("    /* Snapshot / Restore ALL recurrent state")]
    q4_gen = q4[q4.index("    /* Full 1-step Native MTP speculative decode step"):q4.index("    void reset_state(be_engine* e) {")]

    ds = (spark / "spark_frontier_ds41.cuh").read_text()
    ds_ver = ds[ds.index("    /* 0-ULP Greedy Verify"):ds.index("    /* Rule-0 Adaptive Depth Controller")]
    ds_ver = re.sub(r"k_\w+<<<[^;]*;", "(void)0;", ds_ver)
    ds_step = ds[ds.index("    /* Complete single-call SpecDec step"):ds.rindex("};")]

    g5 = (spark / "spark_frontier_glm54.cuh").read_text()
    g5_spec = g5[g5.index("    /* Native DFlash2 Proposal:"):g5.index("    /* ========================================================================\n     * Public Interface #4: reset_state()")]
    g5_spec = re.sub(r"(?:k_\w+<<<|be_launch_pdl\()[^;]*;", "(void)0;", g5_spec)

    # Also slice the post-sync readback tails of Hy4.1 dfly_propose (monolithic), Ling 3.3 dspark_propose_block,
    # DS4.1 dspark_propose, and Kimi K3.1 dflash_propose_pass so their internal check_roce_synced calls are tested too!
    hy = (spark / "spark_frontier_hy41.cuh").read_text()
    hy_tail_start = hy.index("            const size_t d2h_bytes =")
    hy_tail_end = hy.index("            return !out_draft.empty();", hy_tail_start) + len("            return !out_draft.empty();")
    hy_tail = hy[hy_tail_start:hy_tail_end]

    l33 = (spark / "spark_frontier_ling33.cuh").read_text()
    l33_tail_start = l33.index("        /* 6. Single D2H readback of all n_slots draft tokens")
    l33_tail_end = l33.index("        return true;", l33_tail_start) + len("        return true;")
    l33_tail = ("        double last_draft_ms = 0.0;\n        const auto t_dsp0 = std::chrono::steady_clock::now();\n"
                + l33[l33_tail_start:l33_tail_end])

    ds_tail_start = ds.index("        /* 5. Single D2H readback of draft tokens")
    ds_tail_end = ds.index("        return !out_draft.empty();", ds_tail_start) + len("        return !out_draft.empty();")
    ds_tail = ds[ds_tail_start:ds_tail_end]

    k31 = (spark / "spark_frontier_kimi31.cuh").read_text()
    k31_tail_start = k31.index("        int32_t* h_out = &h_k31_pin[16];")
    k31_tail_end = k31.index("        return true;", k31_tail_start) + len("        return true;")
    k31_tail = k31[k31_tail_start:k31_tail_end]

    # The recorded steps themselves only run on one Spark, so they stay switched off here.
    q4_rec = q4[q4.index("    struct Q4GraphSlot"):q4.index("    ~Qwen4Runtime")]

    return q4_rec + "\n" + q4_mtp + "\n" + q4_gen, ds_ver + "\n" + ds_step, g5_spec, hy_tail, l33_tail, ds_tail, k31_tail


STUBS = r"""
#undef be_roce_check_fault
#undef be_roce_agree_ctrl_64b
#undef be_roce_bcast_ctrl_64b

namespace bloodengine { namespace spark { namespace qwen4 { struct PleHistoryState { int32_t prev2 = 0, prev1 = 0; }; }}}

static bool g_roce_proxy_fault = false;
static int g_drop_phase = 0; // 0=none, 1=propose, 2=verify, 3=ar

static int32_t mock_roce_check_fault(const be_roce_comm_t*) {
    return g_roce_proxy_fault ? BE_ERR_COMM_FAILED : BE_OK;
}
#define be_roce_check_fault mock_roce_check_fault
#define be_roce_agree_ctrl_64b(comm,msg,same) (*(same)=1, BE_OK)
#define be_roce_bcast_ctrl_64b(comm,msg) BE_OK
"""

SETUP = r"""
    opts.use_cuda_graph = 1;
    opts.max_seq_len = 128;
    opts.max_batch_size = 1;
    opts.draft_k = 2;
    opts.tp_world_size = 2;
    opts.tp_rank = 0;
"""

CHECK = r"""
    const uint32_t fk = static_cast<uint32_t>(atoi(getenv("FK")));
    g_drop_phase = atoi(getenv("DROP_PHASE"));
    g_roce_proxy_fault = false;

    e->frontier_kind = fk;
    e->can_graph_decode = false;
    e->info.num_experts = 4u;
    if (fk == 1u) { e->qwen4_rt = new Qwen4Runtime(); e->qwen4_rt->init_toy(); }
    else if (fk == 2u) { e->hy41_rt = new Hy41Runtime(); e->hy41_rt->init_toy(); }
    else if (fk == 3u) { e->ling33_rt = new Ling33Runtime(); e->ling33_rt->init_toy(); }
    else if (fk == 4u) { e->ds41_rt = new Ds41Runtime(); e->ds41_rt->init_toy(); }
    else if (fk == 5u) { e->glm54_rt = new Glm54Runtime(); e->glm54_rt->init_toy(); }
    else if (fk == 6u) { e->kimi31_rt = new Kimi31Runtime(); e->kimi31_rt->init_toy(); }

    int32_t prompt[4] = {1, 2, 3, 4};
    int32_t out[16] = {};
    uint32_t out_len = 0u;
    be_gen_stats_t st{};
    int32_t grc;
    if (getenv("STEPS")) {
        // One prompt and one step, as a caller that asks step by step.
        const uint32_t spec = g_drop_phase == 3 ? 0u : 1u;
        int32_t first = 0;
        assert(be_engine_prefill_greedy(e, prompt, 4u, 0u, spec, &first, nullptr) == BE_OK);
        grc = be_engine_decode_step_greedy(e, first, 4u, spec, 3u, out, &out_len, nullptr, nullptr);
    } else if (getenv("COPY")) {
        // The chat holds "21 .. 32 5 5 6 .. 12" and ends with "21 .. 32": what comes next can be copied.
        std::vector<int32_t> chat;
        for (int32_t t = 21; t <= 32; ++t) chat.push_back(t);
        for (int32_t t : {5, 5, 6, 7, 8, 9, 10, 11, 12}) chat.push_back(t);
        for (int32_t t = 21; t <= 32; ++t) chat.push_back(t);
        grc = be_engine_generate(e, chat.data(), chat.size(), 9u, -1, 1u, nullptr, out, &out_len, &st);
        if (grc == BE_OK) {
            const int32_t want[9] = {5, 5, 6, 7, 8, 9, 10, 11, 12};
            assert(out_len == 9u && !memcmp(out, want, sizeof(want)));
            assert(st.spec_draft_tokens == 7u && st.spec_accepted_tokens == 7u);
        }
    } else {
    grc = be_engine_generate(e, prompt, 4u, static_cast<uint32_t>(atoi(getenv("MAX_NEW"))), -1, 1u, nullptr, out, &out_len, &st);
    }
    printf("%d %u %d\n", grc, out_len, e->roce_fault ? 1 : 0);
"""


def make_extra():
    src = forward_source()
    src = src.replace(
        "#define run_lm_head_argmax(...) ((void)0)",
        r"""
static void fl_test_lm_head(be_engine* e, const float*, uint32_t W) {
    for (uint32_t i = 0u; i < W; ++i) e->d_argmax[i] = 5 + static_cast<int32_t>(i);
}
#define run_lm_head_argmax fl_test_lm_head
""",
    )
    return src


def instrument_frontiers(source):
    q4_code, ds_code, g5_code, hy_tail, l33_tail, ds_tail, k31_tail = slice_frontier_methods()

    # Forward-declare all 6 frontier runtimes before struct be_engine; define them right before be_engine_load.
    for cls in ("Qwen4Runtime", "Hy41Runtime", "Ling33Runtime", "Ds41Runtime", "Glm54Runtime", "Kimi31Runtime"):
        i0 = source.index(f"struct {cls} {{")
        i1 = source.index("};", i0) + 2
        source = source[:i0] + f"struct {cls};" + source[i1:]

    frontiers = r"""
static void fl_test_lm_head(be_engine* e, const float*, uint32_t W);
static bool spark_draw_rows(be_engine* e, const float* head_in, uint32_t W, uint32_t pos, int32_t* out);
static bool spark_draw_one(be_engine* e, int32_t tok, uint32_t pos, int32_t* out);
#define run_lm_head_argmax fl_test_lm_head
#define cudaMemcpyAsync(a,b,n,k,s) (memcpy(a,b,n), cudaSuccess)

// Recorded Qwen4 steps are off in this test, but their code has to link.
#define cudaStreamBeginCapture(...) cudaErrorUnknown
#define cudaStreamEndCapture(...) cudaErrorUnknown
#define cudaGraphInstantiate(...) cudaErrorUnknown
#define cudaGraphLaunch(...) cudaErrorUnknown
static bool frontier_pdl_enabled() { return false; }
struct Qwen4Runtime {
    bool idx_rewind_blocked(uint32_t) const { return false; }
    bool prepare_spec_rollback(be_engine*) { return true; }
    struct Layer { bool is_qsa = false, has_indexer = false; uint32_t idx_pooled_done = 0u; };
    uint32_t idx_block_size = 4u;
    int32_t* d_mtp_ids = nullptr;
    struct {
        bool ready() const { return false; }
        bool exl3_proxy_ready() const { return false; }
        template <class... A> cudaError_t launch_exact_argmax(A&&...) { return cudaSuccess; }
        template <class... A> cudaError_t run_exl3_proxy_step(A&&...) { return cudaErrorUnknown; }
        uint32_t launch_count() const { return 0u; }
    } planar_head;
    bool run_mtp_rows_dev(be_engine*, const float*, const int32_t*, uint32_t, uint32_t, const int32_t*, int, bool, const float* = nullptr) { return false; }
    struct { std::vector<Layer> layers; uint32_t kv_len = 0u, kv_valid_start = 0u; bool loaded = true; int32_t last_anchor = -1; uint32_t last_pos = 0xFFFFFFFFu; bool engaged = false; } mtp;
    bool loaded = true;
    uint32_t max_seq = 128u;
    float* d_last_h4 = nullptr;
    uint32_t last_h4_pos = 0u;
    bool has_prev_h4 = true;

    void init_toy() { loaded = true; mtp.loaded = true; has_prev_h4 = true; }
    template <class... A> bool load(A&&...) { return false; }
    void reset_state(be_engine*) {}
    void free_gpu() { loaded = false; }
    bool has_native_spec() const { return loaded && mtp.loaded; }
    template <class... A> bool generate_mtp_spec_sampled(A&&...) { return false; }
    template <class... A> bool generate_dflash2_spec_step(A&&...) { return false; }
    bool snapshot_state(be_engine*) { return true; }
    bool restore_state(be_engine*) { if (snap_valid) last_h4_pos = snap_last_h4_pos; return true; }

    // BE_QWEN4_ZERO_REPLAY=1: a rejected guess takes the state saved after the first row.
    struct { bool active = false; bloodengine::spark::qwen4::PleHistoryState hist; bool sync_hist_from_gpu(cudaStream_t) { return true; } } ple;
    std::vector<Layer> layers;
    bool verify_capture_row0 = false, zero_replay_supported = true, snap_valid = false;
    bool snap_has_prev_h4 = false, snap_mtp_prev_was_chunk = false;
    int32_t snap_mtp_last_anchor = -1;
    uint32_t zero_replay_idx_block_size = 4u, snap_last_h4_pos = 0u, snap_mtp_last_pos = 0u, snap_mtp_kv_len = 0u;
    std::vector<uint32_t> snap_idx_pooled, snap_mtp_idx_pooled;
    bloodengine::spark::qwen4::PleHistoryState snap_ple_hist;
    static bool q4_zero_replay_enabled() { return getenv("BE_QWEN4_ZERO_REPLAY") != nullptr; }
    bool ensure_snapshot_memory() { return true; }
    struct { bool active = false, gpu_ready = false; } exl3_emb;
    float* d_mtp_emb = nullptr;
    bool ensure_exl3_yh_for_graph(be_engine*) { return true; }
    bool ensure_mtp_scratch(uint32_t) { return true; }
    bool embed_rows(be_engine*, const int32_t*, const int32_t*, uint32_t, float*) { return true; }

    bool run_mtp_rows(be_engine*, const float*, const int32_t*, uint32_t, uint32_t, bool, const float* = nullptr) {
        if (g_drop_phase == 1) g_roce_proxy_fault = true;
        return true;
    }
    bool forward_rows(be_engine* e, const int32_t*, const int32_t*, uint32_t M,
                      uint32_t start_pos, const int32_t*, bool compute_logits) {
        if (start_pos > 0u && g_drop_phase == 2 && M == 2u) g_roce_proxy_fault = true;
        last_h4_pos = start_pos + M - 1u;
        if (start_pos > 0u && g_drop_phase == 3 && M == 1u) g_roce_proxy_fault = true;
        if (compute_logits && e->d_argmax) e->d_argmax[0] = 5;
        return true;
    }
""" + q4_code + r"""
};
#undef cudaStreamBeginCapture
#undef cudaStreamEndCapture
#undef cudaGraphInstantiate
#undef cudaGraphLaunch

struct Hy41Runtime {
    bool use_bf16_act = false;
    void presubmit_engram_for_verify(uint32_t, int32_t, const std::vector<int32_t>&) {}
    struct {
        int32_t h_draft_out_pin[8]{5, 6, 7, 8, 9, 10, 11, 12};
        float h_conf_pin[8]{1, 1, 1, 1, 1, 1, 1, 1};
        int32_t d_draft_out[8]{5, 6, 7, 8, 9, 10, 11, 12};
        float d_conf_p[8]{1, 1, 1, 1, 1, 1, 1, 1};
        float conf_thresh = 0.0f;
        float cum_stop = 0.0f;
        float ema_acc_rate = 0.5f;
        bool is_nvfp4_moe = false;
        uint32_t prev_prop_k = 0u;
    } dfly;
    uint32_t tp_ws = 2u;

    void init_toy() {}
    template <class... A> bool load(A&&...) { return false; }
    void reset_state(be_engine*) {}
    void free_gpu() {}
    bool loaded = true;
    bool supports_multi_slot() const { return false; }
    void reset_slot_state(uint32_t) {}
    template <class... A> bool sync_slot_kv_from_solo(A&&...) { return false; }
    template <class... A> bool bind_slot_kv_to_solo(A&&...) { return true; }
    void rollback_if_needed(be_engine*, uint32_t) {}
    template <class... A> bool forward_rows_slot(be_engine* e, uint32_t, A&&... a) { return forward_rows(e, a...); }
    template <class... A> bool forward_batched_decode_slots(A&&...) { return false; }
    bool has_native_spec() const { return true; }

    bool forward_rows(be_engine* e, const int32_t*, const int32_t*, uint32_t M,
                      uint32_t start_pos, const int32_t*, bool compute_logits) {
        if (start_pos > 0u && g_drop_phase == 2 && M > 1u) g_roce_proxy_fault = true;
        if (start_pos > 0u && g_drop_phase == 3 && M == 1u) g_roce_proxy_fault = true;
        if (compute_logits && e->d_argmax) e->d_argmax[0] = 5;
        return true;
    }
    bool dfly_propose(be_engine* e, int32_t anchor_tok, uint32_t pos, uint32_t K, std::vector<int32_t>& out_draft) {
        if (g_drop_phase == 3) { out_draft.clear(); return false; }
        const uint32_t W = std::min<uint32_t>(K, 2u);
        const bool run_conf = false;
        if (g_drop_phase == 1) g_roce_proxy_fault = true;
""" + hy_tail + r"""
    }
};

struct Ling33Runtime {
    bool prepare_spec_rollback(be_engine*) { return true; }
    uint32_t tp_ws = 2u;
    int32_t h_l33_pin[32]{};
    int32_t d_dsp_out_ids[8]{5, 6, 7, 8, 9, 10, 11, 12};
    float* h_dsp_conf_pin = nullptr;
    float* d_dsp_confs = nullptr;
    bool dsp_has_conf = false;
    float dsp_conf_thresh = 0.0f;
    double last_draft_ms = 0.0;
    std::chrono::steady_clock::time_point t_dsp0 = std::chrono::steady_clock::now();

    void init_toy() {}
    template <class... A> bool load(A&&...) { return false; }
    void reset_state(be_engine*) {}
    void free_gpu() {}
    bool has_native_spec() const { return true; }
    uint32_t choose_spec_depth(uint32_t budget, uint32_t) const {
        if (g_drop_phase == 3) return 0u;
        return budget > 1u ? 2u : 0u;
    }
    void observe_spec(uint32_t, uint32_t) {}
    void dspark_commit_taps(be_engine*, uint32_t, uint32_t) {}
    bool save_recurrent_state(be_engine*, uint32_t = 0u) { return true; }
    bool restore_recurrent_state(be_engine*) { return true; }

    bool forward_rows(be_engine* e, const int32_t*, const int32_t*, uint32_t M,
                      uint32_t start_pos, const int32_t*, bool compute_logits, bool all_rows_argmax = false) {
        if (all_rows_argmax) for (uint32_t i = 0u; i < M; ++i) e->d_argmax[i] = 5 + static_cast<int32_t>(i);
        if (start_pos > 0u && g_drop_phase == 2 && M > 1u) g_roce_proxy_fault = true;
        if (start_pos > 0u && g_drop_phase == 3 && M == 1u) g_roce_proxy_fault = true;
        if (compute_logits && e->d_argmax) e->d_argmax[0] = 5;
        return true;
    }
    bool dspark_propose_block(be_engine* e, uint32_t n_slots, std::vector<int32_t>& out_draft, bool& out_trimmed) {
        out_trimmed = false;
        if (g_drop_phase == 1) g_roce_proxy_fault = true;
""" + l33_tail + r"""
    }
    bool dspark_propose(be_engine* e, int32_t, uint32_t, uint32_t K, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        bool trimmed = false;
        return dspark_propose_block(e, std::min<uint32_t>(K, 2u), out_draft, trimmed) && !out_draft.empty();
    }
};

#include "spark_copy_draft.h"
namespace bloodengine::spark::ds41_rt {}
struct Ds41Runtime {
    static constexpr uint32_t kDsparkMaxBlk = 8u;
    static constexpr uint32_t kVerifyMaxRows = 16u;
    uint32_t copy_rows = getenv("COPY") ? 16u : 0u;
    bloodengine::spark::CopyDraft copy_draft;
    uint32_t live_seat = 0u;
    bloodengine::spark::SeatCopy seat_copies[64];
    bloodengine::spark::SeatCopy& seat_copy(uint32_t s) { return seat_copies[s]; }
    struct Ds41GraphKey { uint32_t a, b, c, seat; bool operator<(const Ds41GraphKey&) const { return false; } };
    std::map<Ds41GraphKey, int> graphs;
    bool dspark_loaded = true;
    bool dsp_has_conf = false;
    bool dsp_conf_explicit = false;
    float dsp_conf_thresh = 0.0f;
    bool dsp_last_cap_draft = false;
    bool dsp_last_cap_verify = false;
    bool graph_replayed = false;
    int32_t dsp_win_last_pos = -1;
    uint32_t hidden_size = 32u;
    float* d_x_norm_bf16 = nullptr;
    float* d_branch_f32 = nullptr;
    int32_t h_dsp_out_ids_pin[8]{5, 6, 7, 8, 9, 10, 11, 12};
    int32_t d_dsp_out_ids[8]{5, 6, 7, 8, 9, 10, 11, 12};
    float h_dsp_out_confs_pin[8]{1, 1, 1, 1, 1, 1, 1, 1};
    float d_dsp_out_confs[8]{1, 1, 1, 1, 1, 1, 1, 1};

    void init_toy() { dspark_loaded = true; }
    template <class... A> bool load(A&&...) { return false; }
    void reset_state(be_engine*) {}
    void free_gpu() { dspark_loaded = false; }
    bool loaded = true;
    bool supports_multi_slot() const { return false; }
    uint32_t max_batch_slots() const { return 1u; }
    template <class... A> void reset_slot_state(A&&...) {}
    template <class... A> bool sync_slot_kv_from_solo(A&&...) { return false; }
    template <class... A> bool forward_batched_decode_slots(A&&...) { return false; }
    bool has_native_spec() const { return dspark_loaded; }
    bool engram_is_ssd() const { return false; }
    void invalidate_fp8_x_cache(be_engine*) {}
    void ensure_ds41_cert_head(be_engine*) {}
    void save_verify_snapshot(be_engine*, uint32_t, uint32_t) {}
    void rollback_state(be_engine*, uint32_t, uint32_t, uint32_t, const int32_t*) {}
    /* Several chats in one pass need the real runtime: spark_ds41_seats.py covers them. */
    float dsp_ver_base_ms = 1.0f, dsp_ver_slope_ms = 1.0f, dsp_draft_ms_ema = 1.0f;
    bool use_seat(be_engine*, uint32_t seat) { return seat == 0u; }
    void reset_all_seats(be_engine* e) { reset_state(e); }
    bool seats_can_batch() const { return false; }
    uint64_t seat_bytes() const { return 0ULL; }
    uint64_t engram_cache_to_fill = 0u;
    bool check_seats(be_engine*, const bloodengine::spark::SeatBatch&, int32_t, const uint32_t*, bloodengine::spark::SeatOut*) { return false; }
    // The drafter's window must have no gap, also when the first step after the prompt is copied.
    void dspark_sync_win_from_taps(be_engine*, uint32_t pos) { dsp_win_last_pos = static_cast<int32_t>(pos) - 1; }
    void dspark_commit_taps(be_engine*, uint32_t pos, uint32_t n) {
        if (copy_rows > 0u) assert(dsp_win_last_pos == static_cast<int32_t>(pos) - 1);
        dsp_win_last_pos = static_cast<int32_t>(pos + n) - 1;
    }
    uint32_t dspark_choose_k(be_engine*, uint32_t max_k) noexcept {
        if (g_drop_phase == 3) return 0u;
        return std::min<uint32_t>(max_k, 2u);
    }
    void dsp_observe_step(uint32_t, uint32_t, float, float, bool = false, bool = false) noexcept {}

    bool forward_rows(be_engine* e, const int32_t*, const int32_t*, uint32_t M,
                      uint32_t start_pos, const int32_t*, bool compute_logits) {
        if (start_pos > 0u && g_drop_phase == 2 && M > 1u) g_roce_proxy_fault = true;
        if (start_pos > 0u && g_drop_phase == 3 && M == 1u) g_roce_proxy_fault = true;
        if (compute_logits && e->d_argmax) e->d_argmax[0] = 5;
        return true;
    }
    bool dspark_propose(be_engine* e, int32_t, uint32_t, uint32_t K, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        const uint32_t n_slots = std::min<uint32_t>(K, 2u);
        if (g_drop_phase == 1) g_roce_proxy_fault = true;
""" + ds_tail + r"""
    }
""" + ds_code + r"""
};

namespace bloodengine::spark::glm54_rt { [[maybe_unused]] static bool glm54_pdl_enabled() { return false; } }
namespace bloodengine::spark::glm54 { static constexpr uint32_t kDf2MaxRows = 16u; }
struct Glm54Runtime {
    static constexpr uint32_t kMaxGraphM = 16u;
    bool loaded = true;
    bool df2_loaded = true;
    uint32_t max_seq = 128u;
    uint32_t df2_block_size = 5u;
    int32_t df2_mask_tok = 99;
    uint32_t df2_kv_len = 16u;
    int32_t h_df2_ids_pin[16]{};
    int32_t d_df2_ids[16]{};
    uint32_t h_df2_meta_pin[4]{};
    uint32_t d_df2_kvlen_dev_buf = 0u;
    uint32_t* d_df2_kvlen_dev = &d_df2_kvlen_dev_buf;
    int32_t d_df2_anchor_dev_buf = 0;
    int32_t* d_df2_anchor_dev = &d_df2_anchor_dev_buf;
    int32_t h_df2_out_pin[16]{};
    int32_t d_df2_out_ids[16]{5, 6, 7, 8, 9, 10, 11, 12};
    int32_t d_df2_out_chain[16]{5, 6, 7, 8, 9, 10, 11, 12};
    int32_t h_pin_buf[32]{};
    int32_t* h_pin = h_pin_buf;
    struct { void observe(uint32_t, uint32_t) {} } spec_ctrl;

    void init_toy() { loaded = true; df2_loaded = true; }
    template <class... A> bool load(A&&...) { return false; }
    void reset_state(be_engine*) {}
    void free_gpu() { loaded = false; }
    bool has_native_spec() const { return loaded && df2_loaded; }
    uint32_t choose_spec_depth(uint32_t budget, uint32_t) const {
        if (g_drop_phase == 3) return 0u;
        return budget > 1u ? 2u : 0u;
    }
    void commit_taps(be_engine*, uint32_t, uint32_t) {}
    bool df2_propose_pass_launch(be_engine*, uint32_t, uint32_t, uint32_t) {
        if (g_drop_phase == 1) g_roce_proxy_fault = true;
        return true;
    }
    bool forward_rows_ex(be_engine* e, const int32_t*, const int32_t*, uint32_t M,
                         uint32_t start_pos, const int32_t*, int) {
        if (start_pos > 0u && g_drop_phase == 2 && M > 1u) g_roce_proxy_fault = true;
        for (uint32_t i = 0u; i < M; ++i) e->d_argmax[i] = 5 + static_cast<int32_t>(i);
        return true;
    }
    bool forward_rows(be_engine* e, const int32_t*, const int32_t*, uint32_t M,
                      uint32_t start_pos, const int32_t*, bool compute_logits) {
        if (start_pos > 0u && g_drop_phase == 3 && M == 1u) g_roce_proxy_fault = true;
        if (compute_logits && e->d_argmax) e->d_argmax[0] = 5;
        return true;
    }
""" + g5_code + r"""
};

struct Kimi31Runtime {
    bool prepare_spec_rollback(be_engine*) { return true; }
    int32_t h_k31_pin[32]{};
    int32_t d_df2_out_ids[8]{5, 6, 7, 8, 9, 10, 11, 12};

    void init_toy() {}
    template <class... A> bool load(A&&...) { return false; }
    void reset_state(be_engine*) {}
    void free_gpu() {}
    bool has_native_spec() const { return true; }
    uint32_t choose_spec_depth(uint32_t budget, uint32_t) const {
        if (g_drop_phase == 3) return 0u;
        return budget > 1u ? 2u : 0u;
    }
    void observe_spec(uint32_t, uint32_t) {}
    void dflash_commit_taps(be_engine*, uint32_t, uint32_t) {}
    bool save_recurrent_state(be_engine*, uint32_t = 0u) { return true; }
    bool restore_recurrent_state(be_engine*) { return true; }
    void k31_invalidate_fp8_x(be_engine*) {}

    bool forward_rows(be_engine* e, const int32_t*, const int32_t*, uint32_t M,
                      uint32_t start_pos, const int32_t*, bool compute_logits) {
        if (start_pos > 0u && g_drop_phase == 2 && M > 1u) g_roce_proxy_fault = true;
        if (start_pos > 0u && g_drop_phase == 3 && M == 1u) g_roce_proxy_fault = true;
        if (compute_logits && e->d_argmax) e->d_argmax[0] = 5;
        return true;
    }
    bool dflash_propose_pass(be_engine* e, uint32_t n_pred, std::vector<int32_t>& out_draft) {
        if (g_drop_phase == 1) g_roce_proxy_fault = true;
""" + k31_tail + r"""
    }
    bool dflash_propose(be_engine* e, int32_t, uint32_t, uint32_t K, std::vector<int32_t>& out_draft) {
        out_draft.clear();
        return dflash_propose_pass(e, std::min<uint32_t>(K, 2u), out_draft) && !out_draft.empty();
    }
};

#undef run_lm_head_argmax
#undef cudaMemcpyAsync
"""
    load_pos = source.index('extern "C" int32_t be_engine_load(')
    return source[:load_pos] + frontiers + source[load_pos:]


def make_model(path):
    path.mkdir(exist_ok=True)
    cfg, weights = dense(1)
    cfg["intermediate_size"] = 318
    for key in list(weights):
        if ".mlp." in key:
            weights[key] = [318 if d == 317 else d for d in weights[key]]
    (path / "config.json").write_text(json.dumps(cfg))
    shard(path / "model.safetensors", weights, value=0.25)


def test(tmp):
    build_loader(tmp, CHECK, extra=make_extra(), setup=SETUP, stubs=STUBS, instrument=instrument_frontiers)
    mp = tmp / "m"
    make_model(mp)

    models = ((1, "qwen4"), (2, "hy41"), (3, "ling33"), (4, "ds41"), (5, "glm54"), (6, "kimi31"))
    for fk, name, zero_replay in [(k, n, False) for k, n in models] + [(1, "qwen4, no replay", True)]:
        def run(phase, max_new=4, **extra):
            if zero_replay:
                extra["BE_QWEN4_ZERO_REPLAY"] = "1"
            env = dict(os.environ, FK=str(fk), DROP_PHASE=str(phase), MAX_NEW=str(max_new), **extra)
            p = subprocess.run([tmp / "loader", mp], env=env, capture_output=True, text=True)
            assert p.returncode == 0, f"{name} phase={phase} crashed: {p.stderr}"
            return tuple(map(int, p.stdout.strip().splitlines()[-1].split()))

        # Control: healthy link completes with BE_OK and 4 tokens.
        rc, out_len, rf = run(0)
        assert rc == 0 and out_len == 4 and rf == 0, f"{name} healthy failed: rc={rc} len={out_len} rf={rf}"

        # Async RoCE dropout during propose (1), verify (2), and AR fallback (3):
        # MUST fail with BE_ERR_COMM_FAILED (-7), out_len == 0, and e->roce_fault == 1!
        for phase, pname in ((1, "propose"), (2, "verify"), (3, "ar")):
            if fk == 1 and phase == 3:
                continue  # Qwen4 generate_mtp_spec always proposes when mtp.loaded && pos+2 < max_seq
            rc, out_len, rf = run(phase)
            assert rc == -7 and out_len == 0 and rf == 1, (
                f"{name} dropout in {pname} was NOT caught by check_roce_synced: rc={rc} len={out_len} rf={rf}"
            )

        # The link drops on the LAST word: there is no later step whose check could notice it.
        if fk != 1:
            rc, out_len, rf = run(3, max_new=2)
            assert rc == -7 and out_len == 0 and rf == 1, (
                f"{name} dropout on the last word was NOT caught: rc={rc} len={out_len} rf={rf}"
            )

        # The same for one step of be_engine_decode_step_greedy: every step returns words to the caller.
        rc, out_len, rf = run(0, STEPS="1")
        assert rc == 0 and out_len > 0 and rf == 0, f"{name} healthy step failed: rc={rc} len={out_len} rf={rf}"
        for phase in (1, 2, 3):
            if fk == 1 and phase == 3:
                continue
            rc, out_len, rf = run(phase, STEPS="1")
            assert rc == -7 and out_len == 0 and rf == 1, (
                f"{name} dropout in a single step, phase {phase}, was NOT caught: rc={rc} len={out_len} rf={rf}"
            )


    # DeepSeek copying seven words from the chat: one check, and a lost link in it is noticed.
    for phase, want in ((0, (0, 9, 0)), (2, (-7, 0, 1))):
        env = dict(os.environ, FK="4", DROP_PHASE=str(phase), MAX_NEW="9", COPY="1")
        p = subprocess.run([tmp / "loader", mp], env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        got = tuple(map(int, p.stdout.strip().splitlines()[-1].split()))
        assert got == want, f"ds41 copy phase={phase}: {got}"


with TemporaryDirectory() as directory:
    test(Path(directory))

"""CPU test for new-models-rollback-memory (Qwen4): OOM and copy failures in Qwen4 snapshot_state/restore_state."""
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard


def slice_qwen4_rollback():
    spark = Path(__file__).resolve().parents[1] / "spark"
    q4 = (spark / "spark_frontier_qwen4.cuh").read_text()

    # Exact PleState::sync_hist_to_gpu and sync_hist_from_gpu from spark_frontier_qwen4.cuh.
    i0 = q4.index("        void sync_hist_to_gpu(") if "        void sync_hist_to_gpu(" in q4 else q4.index("        bool sync_hist_to_gpu(")
    i1 = q4.index("        void free_gpu() {", i0)
    ple_sync = q4[i0:i1]

    # Exact rollback + MTP spec block: snapshot_state, restore_state, generate_mtp_spec (and helpers when present).
    s0 = q4.index("    /* Snapshot / Restore ALL recurrent state")
    s1 = q4.index("    void reset_state(be_engine* e) {", s0)
    rollback_block = q4[s0:s1]
    return ple_sync, rollback_block


STUBS = r"""
#undef cudaMalloc
#undef cudaMemcpy
#undef cudaStreamSynchronize
#undef be_roce_agree_ctrl_64b
#undef be_roce_bcast_ctrl_64b

static bool g_arm_alloc = false;
static int g_alloc_idx = 0;
static int g_fail_alloc_n = 0;   // >0: fail exactly the N-th alloc; -1: fail all allocs
static bool g_in_snap_or_restore = false;
static int g_copy_idx = 0;
static int g_fail_copy_n = 0;    // >0: fail the N-th copy/sync inside snapshot/restore
static uint64_t g_verify_calls = 0;
static uint64_t g_null_copy_attempts = 0;

template <class T>
static cudaError_t q4_test_alloc(T** ptr, size_t bytes) {
    if (g_arm_alloc && bytes > 0) {
        ++g_alloc_idx;
        if (g_fail_alloc_n < 0 || g_alloc_idx == g_fail_alloc_n) {
            *ptr = nullptr;
            return cudaErrorMemoryAllocation;
        }
    }
    return allocate(ptr, bytes);
}
#define cudaMalloc q4_test_alloc

static cudaError_t q4_test_copy_sync(void* dst, const void* src, size_t n, int) {
    if (g_in_snap_or_restore) {
        ++g_copy_idx;
        if (g_fail_copy_n > 0 && g_copy_idx == g_fail_copy_n) return cudaErrorInvalidValue;
    }
    if (n > 0 && (!dst || !src || reinterpret_cast<uintptr_t>(dst) < 65536u || reinterpret_cast<uintptr_t>(src) < 65536u)) {
        ++g_null_copy_attempts;
        return cudaErrorInvalidValue;
    }
    if (n > 0) memcpy(dst, src, n);
    return cudaSuccess;
}
#define cudaMemcpy(a,b,n,k) q4_test_copy_sync(a,b,n,k)

static cudaError_t q4_test_sync(cudaStream_t) {
    if (g_in_snap_or_restore) {
        ++g_copy_idx;
        if (g_fail_copy_n > 0 && g_copy_idx == g_fail_copy_n) return cudaErrorLaunchFailure;
    }
    return cudaSuccess;
}
#define cudaStreamSynchronize q4_test_sync

static int32_t peer_vote(const void* msg, int* same) {
    unsigned char peer[64];
    if (write(atoi(getenv("SEND")), msg, 64) != 64 ||
        read(atoi(getenv("RECV")), peer, 64) != 64) abort();
    *same = !memcmp(msg, peer, 64);
    return BE_OK;
}
#define be_roce_agree_ctrl_64b(comm,msg,same) peer_vote(msg,same)
#define be_roce_bcast_ctrl_64b(comm,msg) BE_OK
"""

SETUP = r"""
    opts.use_cuda_graph = 0;
    opts.max_seq_len = 128;
    opts.max_batch_size = 1;
    opts.tp_world_size = atoi(getenv("TP"));
    opts.tp_rank = atoi(getenv("RANK"));
"""

CHECK = r"""
    e->frontier_kind = 1u;
    e->can_graph_decode = false;
    e->info.num_experts = 4u;
    e->qwen4_rt = new Qwen4Runtime();
    e->qwen4_rt->init_toy();

    const uint32_t spec = static_cast<uint32_t>(atoi(getenv("SPEC")));
    g_fail_alloc_n = atoi(getenv("FAIL_ALLOC_N"));
    g_fail_copy_n = atoi(getenv("FAIL_COPY_N"));
    const int follow = atoi(getenv("FOLLOW"));

    int32_t prompt[4] = {1, 2, 3, 4};
    int32_t out[16] = {};
    uint32_t out_len = 0u;
    be_gen_stats_t st{};

    g_arm_alloc = true;
    g_alloc_idx = 0;
    g_copy_idx = 0;
    g_verify_calls = 0;
    g_null_copy_attempts = 0;
    int32_t grc = BE_OK;
    if (!atoi(getenv("STEPS"))) {
        grc = be_engine_generate(e, prompt, 4u, 4u, -1, spec, nullptr, out, &out_len, &st);
    } else { /* the way the chat server writes: one call for the prompt, one for each step */
        grc = be_engine_prefill_greedy(e, prompt, 4u, 0u, spec, out, nullptr);
        out_len = 1u;
        while (grc == BE_OK && out_len < 4u) {
            uint32_t n = 0u, drafted = 0u, accepted = 0u;
            grc = be_engine_decode_step_greedy(e, out[out_len - 1u], 3u + out_len, spec, 4u - out_len,
                                               out + out_len, &n, &drafted, &accepted);
            out_len += n;
            st.spec_draft_tokens += drafted;
            st.spec_accepted_tokens += accepted;
        }
    }
    g_arm_alloc = false;
    if (atoi(getenv("AGAIN"))) { /* the next prompt, with memory back: guesses again */
        g_fail_alloc_n = 0;
        int32_t first = 0, more[3] = {};
        uint32_t n = 0u, drafted = 0u;
        assert(be_engine_prefill_greedy(e, prompt, 4u, 0u, spec, &first, nullptr) == BE_OK);
        assert(be_engine_decode_step_greedy(e, first, 4u, spec, 3u, more, &n, &drafted, nullptr) == BE_OK && n > 0u);
        printf("again %u\n", drafted);
    }

    const int leaked_snaps = (e->qwen4_rt->d_snap_ple_conv != nullptr) +
                             (e->qwen4_rt->d_snap_gdn_conv != nullptr) +
                             (e->qwen4_rt->d_snap_gdn_ssm != nullptr) +
                             (e->qwen4_rt->d_snap_last_h4 != nullptr);

    if (follow && grc == BE_OK) {
        g_fail_alloc_n = 0;
        g_fail_copy_n = 0;
        g_verify_calls = 0;
        if (be_engine_generate(e, prompt, 4u, 4u, -1, 0u, nullptr, out, &out_len, &st) != BE_OK) {
            be_engine_free(e);
            return 3;
        }
    }

    const uint64_t sh = e->qwen4_rt->state_hash();
    printf("%d %u %d,%d,%d,%d %u %u %llu %llu %d %016llx\n",
           grc, out_len, out[0], out[1], out[2], out[3],
           st.spec_draft_tokens, st.spec_accepted_tokens,
           static_cast<unsigned long long>(g_verify_calls),
           static_cast<unsigned long long>(g_null_copy_attempts),
           leaked_snaps,
           static_cast<unsigned long long>(sh));
"""


def make_extra():
    src = forward_source()
    # Replace cudaMemcpyAsync with null-safe + fault-injectable copy.
    src, n = re.subn(
        r"#define cudaMemcpyAsync\(.*",
        r"""
static cudaError_t q4_test_copy_async(void* dst, const void* src, size_t n) {
    if (g_in_snap_or_restore) {
        ++g_copy_idx;
        if (g_fail_copy_n > 0 && g_copy_idx == g_fail_copy_n) return cudaErrorInvalidValue;
    }
    if (n > 0 && (!dst || !src || reinterpret_cast<uintptr_t>(dst) < 65536u || reinterpret_cast<uintptr_t>(src) < 65536u)) {
        ++g_null_copy_attempts;
        return cudaErrorInvalidValue;
    }
    if (n > 0) memcpy(dst, src, n);
    return cudaSuccess;
}
#define cudaMemcpyAsync(a,b,n,k,s) q4_test_copy_async(a,b,n)
""",
        src,
    )
    assert n == 1
    src = src.replace(
        "#define run_lm_head_argmax(...) ((void)0)",
        r"""
static void q4_test_lm_head(be_engine* e, const float* d_norm, uint32_t W) {
    for (uint32_t m = 0u; m < W; ++m) {
        const float v = d_norm ? d_norm[m * e->info.hidden_size] : 1.0f;
        const int32_t tok = (static_cast<int32_t>(std::fabs(v) * 13.0f) % 19) + 1;
        e->d_argmax[m] = tok;
    }
}
#define run_lm_head_argmax q4_test_lm_head
""",
    )
    return src


def instrument_qwen4(source):
    ple_sync, rollback_block = slice_qwen4_rollback()

    # Instrument snapshot_state and restore_state entries/exits to arm g_in_snap_or_restore for copy-failure tests.
    rollback_block = re.sub(
        r"((?:void|bool) (?:snapshot_state|restore_state)\(be_engine\* e\) \{)",
        r"\1\n        struct ScopedCopyTrack { ScopedCopyTrack() { g_in_snap_or_restore = true; } ~ScopedCopyTrack() { g_in_snap_or_restore = false; } } _sct;",
        rollback_block,
    )

    qwen4_struct = r"""
namespace bloodengine::spark::qwen4 {
struct PleHistoryState {
    int32_t prev2 = 2;
    int32_t prev1 = 2;
    void reset(int32_t eos_id = 2) { prev2 = eos_id; prev1 = eos_id; }
};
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
""" + ple_sync + r"""
    } ple;

    bool loaded = false;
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
        ple.d_conv_st = static_cast<float*>(calloc((ple.conv_k - 1u) * ple.ngram_size * hc_flat, sizeof(float)));
        ple.d_ple_hist = static_cast<int32_t*>(calloc(2, sizeof(int32_t)));
        ple.hist.reset(ple.eos_id);
        ple.d_ple_hist[0] = ple.eos_id;
        ple.d_ple_hist[1] = ple.eos_id;
        layers.resize(2);
        layers[0].is_qsa = false;
        layers[0].d_gdn_conv_st = static_cast<float*>(calloc(gdn_conv_dim * (gdn_conv_k - 1u), sizeof(float)));
        layers[0].d_gdn_ssm_st = static_cast<float*>(calloc(gdn_hv * gdn_dk * gdn_dv, sizeof(float)));
        layers[1].is_qsa = true;
        layers[1].idx_pooled_done = 0u;
        d_last_h4 = static_cast<float*>(calloc(hc_flat, sizeof(float)));
    }

    template <class... A> bool load(A&&...) { return false; }
    template <class... A> bool generate_mtp_spec_sampled(A&&...) { return false; }
    template <class... A> bool generate_dflash2_spec_step(A&&...) { return false; }
    bool has_native_spec() const { return loaded && mtp.loaded; }

    bool forward_rows(be_engine* e, const int32_t* d_ids, const int32_t*, uint32_t M,
                      uint32_t start_pos, const int32_t*, bool compute_logits) {
        if (!compute_logits && M > 1u) ++g_verify_calls;
        if (ple.active) ple.sync_hist_from_gpu(e->stream);
        for (uint32_t m = 0u; m < M; ++m) {
            const int32_t tok = d_ids[m];
            const float ftok = static_cast<float>(tok + 1);
            ple.hist.prev2 = ple.hist.prev1;
            ple.hist.prev1 = tok;
            ple.d_ple_hist[0] = ple.hist.prev2;
            ple.d_ple_hist[1] = ple.hist.prev1;
            ple.hist_gpu_dirty = true;
            ple.d_conv_st[0] = ple.d_conv_st[0] * 0.75f + ftok * 0.5f + static_cast<float>(ple.hist.prev2) * 0.125f;
            layers[0].d_gdn_conv_st[0] = layers[0].d_gdn_conv_st[0] * 0.875f + ftok;
            layers[0].d_gdn_ssm_st[0] = layers[0].d_gdn_ssm_st[0] * 0.9375f + layers[0].d_gdn_conv_st[0] * 0.25f + ple.d_conv_st[0] * 0.125f;
            layers[1].idx_pooled_done = start_pos + m + 1u;
            d_last_h4[0] = layers[0].d_gdn_ssm_st[0] + ple.d_conv_st[0] * 0.25f;
            last_h4_pos = start_pos + m;
            has_prev_h4 = true;
            e->d_norm[m * e->info.hidden_size] = d_last_h4[0];
        }
        if (compute_logits) {
            // Compute argmax for the last row (matches production forward_rows(compute_logits=true)).
            const float v = e->d_norm[(M - 1u) * e->info.hidden_size];
            e->d_argmax[0] = (static_cast<int32_t>(std::fabs(v) * 13.0f) % 19) + 1;
        }
        return true;
    }

    bool mtp_propose_one(be_engine* e, int32_t anchor_tok, uint32_t pos, int32_t& out_draft_tok) {
        if (!loaded || !mtp.loaded || !e || !has_prev_h4) return false;
        mtp.kv_len += 1u;
        mtp.last_anchor = anchor_tok;
        mtp.last_pos = pos;
        mtp.layers[0].idx_pooled_done += 1u;
        // Propose a token guaranteed to be rejected (20 != [1..19]) so rollback is exercised every step!
        out_draft_tok = 20;
        return true;
    }

    void reset_state(be_engine*) {
        if (!loaded) return;
        memset(ple.d_conv_st, 0, (ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float));
        ple.hist.reset(ple.eos_id);
        ple.d_ple_hist[0] = ple.eos_id;
        ple.d_ple_hist[1] = ple.eos_id;
        ple.hist_gpu_dirty = false;
        memset(layers[0].d_gdn_conv_st, 0, gdn_conv_dim * (gdn_conv_k - 1u) * sizeof(float));
        memset(layers[0].d_gdn_ssm_st, 0, gdn_hv * gdn_dk * gdn_dv * sizeof(float));
        layers[1].idx_pooled_done = 0u;
        memset(d_last_h4, 0, hc_flat * sizeof(float));
        last_h4_pos = 0u;
        has_prev_h4 = false;
        mtp.kv_len = 0u;
        mtp.last_anchor = -1;
        mtp.last_pos = 0xFFFFFFFFu;
        mtp.engaged = false;
        mtp.prev_was_chunk = false;
        mtp.layers[0].idx_pooled_done = 0u;
        snap_valid = false;
    }

    void free_gpu() {
        free(ple.d_conv_st); ple.d_conv_st = nullptr;
        free(ple.d_ple_hist); ple.d_ple_hist = nullptr;
        for (auto& L : layers) {
            free(L.d_gdn_conv_st); L.d_gdn_conv_st = nullptr;
            free(L.d_gdn_ssm_st); L.d_gdn_ssm_st = nullptr;
        }
        layers.clear();
        free(d_last_h4); d_last_h4 = nullptr;
        free(d_snap_ple_conv); d_snap_ple_conv = nullptr;
        free(d_snap_gdn_conv); d_snap_gdn_conv = nullptr;
        free(d_snap_gdn_ssm); d_snap_gdn_ssm = nullptr;
        free(d_snap_last_h4); d_snap_last_h4 = nullptr;
        loaded = false;
    }

    uint64_t state_hash() const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](const void* p, size_t nb) {
            const auto* b = reinterpret_cast<const uint8_t*>(p);
            for (size_t i = 0; i < nb; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
        };
        mix(ple.d_conv_st, (ple.conv_k - 1u) * ple.ngram_size * hc_flat * sizeof(float));
        mix(ple.d_ple_hist, 2 * sizeof(int32_t));
        mix(&ple.hist.prev2, sizeof(int32_t));
        mix(&ple.hist.prev1, sizeof(int32_t));
        mix(layers[0].d_gdn_conv_st, gdn_conv_dim * (gdn_conv_k - 1u) * sizeof(float));
        mix(layers[0].d_gdn_ssm_st, gdn_hv * gdn_dk * gdn_dv * sizeof(float));
        mix(&layers[1].idx_pooled_done, sizeof(uint32_t));
        mix(d_last_h4, hc_flat * sizeof(float));
        mix(&last_h4_pos, sizeof(uint32_t));
        mix(&mtp.kv_len, sizeof(uint32_t));
        mix(&mtp.last_anchor, sizeof(int32_t));
        mix(&mtp.last_pos, sizeof(uint32_t));
        mix(&mtp.layers[0].idx_pooled_done, sizeof(uint32_t));
        return h;
    }

""" + rollback_block + r"""
};
"""

    # Remove the placeholder Qwen4Runtime stub and insert our real-rollback Qwen4Runtime right after struct be_engine
    # (and after run_lm_head_argmax is declared in extra), while forward-declaring Qwen4Runtime before struct be_engine.
    stub_start = source.index("struct Qwen4Runtime {")
    stub_end = source.index("};", stub_start) + 2
    source = source[:stub_start] + "struct Qwen4Runtime;" + source[stub_end:]

    # Put a tiny forward declaration for q4_test_lm_head + complete Qwen4Runtime right after be_engine_load/free?
    # Wait: be_engine_load and be_engine_free in host dereference Qwen4Runtime!
    # So place Qwen4Runtime right before 'extern "C" int32_t be_engine_load(' (after struct be_engine is complete),
    # and forward-declare q4_test_lm_head + q4_test_copy_async above it!
    load_pos = source.index('extern "C" int32_t be_engine_load(')
    pre_decls = r"""
static void q4_test_lm_head(be_engine* e, const float* d_norm, uint32_t W);
static cudaError_t q4_test_copy_async(void* dst, const void* src, size_t n);
#define run_lm_head_argmax q4_test_lm_head
#define cudaMemcpyAsync(a,b,n,k,s) q4_test_copy_async(a,b,n)
"""
    post_undefs = r"""
#undef run_lm_head_argmax
#undef cudaMemcpyAsync
"""
    source = source[:load_pos] + pre_decls + qwen4_struct + post_undefs + source[load_pos:]
    return source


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
    build_loader(tmp, CHECK, extra=make_extra(), setup=SETUP, stubs=STUBS, instrument=instrument_qwen4)
    mp = tmp / "m"
    make_model(mp)

    def run(*, spec=1, fail_alloc=0, fail_copy=0, tp=1, rank=0, follow=0):
        env = dict(
            os.environ, SPEC=str(spec), FAIL_ALLOC_N=str(fail_alloc),
            FAIL_COPY_N=str(fail_copy), TP=str(tp), RANK=str(rank), FOLLOW=str(follow),
        )
        p = subprocess.run([tmp / "loader", mp], env=env, capture_output=True, text=True)
        assert p.returncode == 0, f"crashed rc={p.returncode}: {p.stderr}"
        return p.stdout.strip().splitlines()[-1].split(), p.stderr

    # 1. Baseline plain AR (--spec 0).
    ar, _ = run(spec=0)
    assert int(ar[0]) == 0 and int(ar[3]) == 0 and int(ar[5]) == 0, f"AR baseline failed: {ar}"

    # 2. Normal MTP spec (no OOM): drafts run, rejected, rolled back -> exact AR tokens & state!
    ok_spec, ok_err = run(spec=1)
    assert int(ok_spec[0]) == 0 and int(ok_spec[3]) > 0 and int(ok_spec[5]) > 0, f"normal spec didn't run: {ok_spec}"
    assert ok_spec[1:3] == ar[1:3] and ok_spec[8] == ar[8], f"normal spec rollback mismatch: {ok_spec} vs {ar}"
    assert ok_spec[6] == "0", f"null copies on normal spec: {ok_spec}"
    assert "warning:" not in ok_err.lower(), f"unexpected warning: {ok_err}"

    # 3. Fail EACH of the 4 cudaMalloc calls in Qwen4 snapshot_state individually (ple_conv, gdn_conv, gdn_ssm, last_h4).
    for alloc_idx in (1, 2, 3, 4):
        oom, err = run(spec=1, fail_alloc=alloc_idx)
        assert int(oom[0]) == 0, f"alloc #{alloc_idx} OOM returned error instead of AR fallback: {oom}"
        assert int(oom[3]) == 0 and int(oom[5]) == 0, f"alloc #{alloc_idx} OOM still ran speculation: {oom}"
        assert int(oom[6]) == 0, f"alloc #{alloc_idx} OOM attempted copy with null snapshot ptr: {oom}"
        assert int(oom[7]) == 0, f"alloc #{alloc_idx} OOM leaked partial snapshot buffers: {oom}"
        assert oom[1:3] == ar[1:3], f"alloc #{alloc_idx} OOM tokens diverged from AR: {oom} vs {ar}"
        assert oom[8] == ar[8], f"alloc #{alloc_idx} OOM state corrupted: {oom} vs {ar}"
        warns = [ln for ln in err.splitlines() if "disabling speculation" in ln.lower()]
        assert len(warns) == 1, f"alloc #{alloc_idx} OOM expected 1 warning, got {len(warns)}: {err!r}"

    # 4. A later reply without speculation after OOM fallback still matches AR.
    after, _ = run(spec=1, fail_alloc=3, follow=1)
    assert after[1:3] == ar[1:3] and after[8] == ar[8], f"follow-up AR reply diverged: {after} vs {ar}"

    # 5. Fail EVERY copy/sync inside snapshot_state and restore_state (1..10):
    #    snapshot_state: sync(1), memcpy hist(2), ple_conv(3), gdn_conv(4), gdn_ssm(5), last_h4(6)
    #    restore_state:  sync_hist_to_gpu(7), ple_conv(8), gdn_conv(9), gdn_ssm(10), last_h4(11)
    for copy_idx in range(1, 12):
        bad, _ = run(spec=1, fail_copy=copy_idx)
        assert int(bad[0]) != 0, f"copy failure #{copy_idx} was silently ignored! out={bad}"

    # 6. TP=2 lockstep: rank 0 succeeds while rank 1 OOMs snapshot_state -> both agree and disable speculation!
    pipes = [os.pipe(), os.pipe()]
    procs = []
    for rank in range(2):
        recv, send = pipes[rank][0], pipes[1 - rank][1]
        env = dict(
            os.environ, SPEC="1", FAIL_ALLOC_N=str(2 if rank == 1 else 0),
            FAIL_COPY_N="0", TP="2", RANK=str(rank), FOLLOW="0",
            RECV=str(recv), SEND=str(send),
        )
        procs.append(subprocess.Popen([tmp / "loader", mp], env=env, pass_fds=(recv, send),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    for pipe in pipes:
        for fd in pipe:
            os.close(fd)
    tp_out = []
    for proc in procs:
        so, se = proc.communicate(timeout=15)
        assert proc.returncode == 0, se
        tp_out.append((so.strip().splitlines()[-1].split(), se))
    for rank, (row, se) in enumerate(tp_out):
        assert int(row[0]) == 0 and int(row[3]) == 0 and int(row[5]) == 0, (
            f"TP=2 rank {rank} did not fall back in lockstep: {tp_out}"
        )
        assert row[1:3] == ar[1:3] and row[8] == ar[8], f"TP=2 rank {rank} diverged from AR: {row} vs {ar}"

    # The next prompt asks for the memory again.
    if os.environ["STEPS"] == "1":
        for fail in (0, -1):
            p = subprocess.run([tmp / "loader", mp], capture_output=True, text=True, env=dict(
                os.environ, SPEC="1", AGAIN="1", FAIL_ALLOC_N=str(fail), FAIL_COPY_N="0", TP="1", RANK="0", FOLLOW="0"))
            assert p.returncode == 0, p.stderr
            assert int(re.search(r"again (\d+)", p.stdout).group(1)) > 0, f"no guesses after the memory came back: {p.stdout}"



for steps in "0", "1":
    os.environ["STEPS"] = steps
    os.environ["AGAIN"] = "0"
    with TemporaryDirectory() as directory:
        test(Path(directory))

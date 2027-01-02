"""Recorded steps on a model with a gated delta layer, then save, restore and go on, on a CPU.

The engine's own step, save and restore code runs. Only the model is a stand-in: each row moves the delta state and the
convolution window and writes one K/V row, and a recorded step does so when it is launched, not while it is recorded.
Odd head, key and value sizes, odd prompt lengths, full and partial hits, all against the same sums in FP64.
"""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, forward_source, shard

MODEL = r"""
static bool recording;
static unsigned launches;
static uint32_t recorded_slot;
static be_engine* owner;
static cudaError_t finish_recording(cudaGraph_t* g) {
    recording = false;
    *g = reinterpret_cast<cudaGraph_t>(size_t(recorded_slot + 1));
    return cudaSuccess;
}
static void model_row(be_engine* e, uint32_t slot, int token, uint32_t pos) {
    auto& L = e->layers[1];
    const size_t C = 2*L.gdn_hk*L.gdn_dk + L.gdn_hv*L.gdn_dv, W = L.gdn_conv_k - 1;
    const size_t S = L.gdn_hv*L.gdn_dk*L.gdn_dv;
    float* conv = L.d_gdn_conv_st + slot*C*W;
    float* state = L.d_gdn_ssm_st + slot*S;
    for (size_t i = 0; i < S; ++i)
        state[i] = state[i]*0.9f + conv[i%(C*W)]*0.5f + float((token*7 + int(i)) % 31)/31.0f;
    memmove(conv, conv + C, C*(W - 1)*sizeof(float));
    for (size_t i = 0; i < C; ++i) conv[C*(W - 1) + i] = float((token*13 + int(i)) % 17)/17.0f;
    auto& A = e->layers[0];
    const size_t row = e->kv_heads_loc*e->info.head_dim*2, at = (size_t(slot)*e->opts.max_seq_len + pos)*row;
    memset(static_cast<uint8_t*>(A.d_k_cache) + at, 1 + token%50, row);
    memset(static_cast<uint8_t*>(A.d_v_cache) + at, 51 + token%50, row);
    e->d_argmax[0] = 5;
}
static cudaError_t launch_recorded(cudaGraphExec_t exec) {
    ++launches;
    model_row(owner, uint32_t(reinterpret_cast<size_t>(exec)) - 1, owner->d_tok_in[0], uint32_t(owner->d_pos_dev[0]));
    return cudaSuccess;
}
static cudaError_t make_exec(cudaGraphExec_t* exec, cudaGraph_t g) {
    *exec = reinterpret_cast<cudaGraphExec_t>(g);
    return cudaSuccess;
}
"""

STUBS = """
#undef cudaGraphDestroy
#undef cudaGraphExecDestroy
#define cudaGraphDestroy(x) cudaSuccess
#define cudaGraphExecDestroy(x) cudaSuccess
"""

FORWARD = r"""
    owner = e;
    if (d_start_pos) {
        assert(recording && M == 1);
        recorded_slot = slot;
        return true;
    }
    assert(!recording);
    for (uint32_t i = 0; i < M; ++i) model_row(e, slot, d_ids[i], start_pos + i);
    /* As at the end of the real pass. */
    e->slot_recurrent_pos[slot] = start_pos + M;
    return true;
"""

CHECK = r"""
    const int way = atoi(getenv("WAY"));          /* 0 greedy, 1 drawn, 2 the single-chat greedy step */
    const uint32_t P = atoi(getenv("PROMPT")), N = 5, slot = way == 2 ? 0 : 1;
    assert(e->prefix_model && e->has_ssd_cache);
    auto& L = e->layers[1];
    assert(L.gdn_hk == 3 && L.gdn_dk == 17 && L.gdn_dv == 19 && L.gdn_state_slots == 2);
    const size_t C = 2*L.gdn_hk*L.gdn_dk + L.gdn_hv*L.gdn_dv, W = L.gdn_conv_k - 1;
    const size_t S = L.gdn_hv*L.gdn_dk*L.gdn_dv;
    std::vector<int32_t> ids(P + N + 9);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = int((i*i*3 + i*11 + 7*way + 5) % 137);

    /* The state after n tokens against FP64, and the K/V rows before n. */
    auto right = [&](const std::vector<int32_t>& t, uint32_t n) {
        std::vector<double> state(S), conv(C*W);
        for (uint32_t r = 0; r < n; ++r) {
            for (size_t i = 0; i < S; ++i)
                state[i] = state[i]*0.9 + conv[i%(C*W)]*0.5 + double((t[r]*7 + int(i)) % 31)/31.0;
            conv.erase(conv.begin(), conv.begin() + long(C));
            for (size_t i = 0; i < C; ++i) conv.push_back(double((t[r]*13 + int(i)) % 17)/17.0);
        }
        for (size_t i = 0; i < S; ++i)
            if (std::abs(L.d_gdn_ssm_st[slot*S + i] - state[i]) > 2e-6*(1 + std::abs(state[i]))) return false;
        for (size_t i = 0; i < C*W; ++i)
            if (std::abs(L.d_gdn_conv_st[slot*C*W + i] - conv[i]) > 1e-7) return false;
        const size_t row = e->kv_heads_loc*e->info.head_dim*2;
        for (uint32_t r = 0; r < n; ++r) for (size_t b = 0; b < row; ++b) {
            const size_t at = (size_t(slot)*e->opts.max_seq_len + r)*row + b;
            if (static_cast<uint8_t*>(e->layers[0].d_k_cache)[at] != 1 + t[r]%50 ||
                static_cast<uint8_t*>(e->layers[0].d_v_cache)[at] != 51 + t[r]%50) return false;
        }
        return true;
    };
    be_sampling_desc_v2_t drawn{};
    drawn.temperature = 0.7f;
    auto step = [&](const std::vector<int32_t>& t, uint32_t pos) {
        const unsigned before = launches;
        if (way == 2) {
            int32_t out[16];
            uint32_t n = 0;
            assert(be_engine_decode_step_greedy(e, t[pos], pos, 0, 1, out, &n, nullptr, nullptr) == BE_OK && n == 1);
        } else {
            bloodengine::spark::sampling::SparkGpuSampleResult res{};
            assert(put_tokens(e, &t[pos], 1));
            assert(spark_forward_and_sample_slot(e, slot, e->d_tok_in, nullptr, 1, pos, false,
                                                 way ? &drawn : nullptr, nullptr, 0, pos, &res));
        }
        assert(launches == before + 1); /* a recorded step, not the plain one */
    };
    auto save = [&](uint32_t n, uint32_t base) {
        const int32_t rc = be_engine_save_prefix_verified_slot(e, slot, ids.data(), n, base, nullptr, nullptr, nullptr);
        be_engine_drain_prefix_flusher(e);
        return rc;
    };
    auto restore = [&](const std::vector<int32_t>& t) {
        assert(be_engine_reset_slot_state(e, slot) == BE_OK);
        uint32_t n = 0;
        assert(be_engine_match_and_restore_prefix_slot(e, slot, t.data(), uint32_t(t.size()), nullptr, &n,
                                                       nullptr, nullptr) == BE_OK);
        return n;
    };

    assert(be_engine_reset_slot_state(e, slot) == BE_OK);
    assert(forward_causal_internal(e, ids.data(), P, 0, nullptr, slot, false));
    assert(right(ids, P) && save(P, 0) == BE_OK);
    for (uint32_t i = 0; i < N; ++i) step(ids, P + i);
    assert(right(ids, P + N));
    assert(save(P + N - 1, P) != BE_OK); /* the state has moved on */
    const int32_t saved = save(P + N, P);
    if (saved != BE_OK) {
        printf("the chat after %u recorded steps was not saved: %d, place %u\n", N, saved, e->slot_recurrent_pos[slot]);
        return 3;
    }

    /* Full hit: everything up to the last recorded step. */
    std::vector<int32_t> next(ids.begin(), ids.begin() + P + N + 1);
    assert(restore(next) == P + N && right(ids, P + N));
    for (uint32_t i = 0; i < 4; ++i) step(ids, P + N + i);
    assert(right(ids, P + N + 4));
    assert(save(P + N + 4, P + N) == BE_OK); /* and the restored chat can be saved again */
    next.assign(ids.begin(), ids.begin() + P + N + 5);
    assert(restore(next) == P + N + 4 && right(ids, P + N + 4));

    /* Partial hit: the same prompt, but another word two tokens into the reply. Only the prompt may come back. */
    std::vector<int32_t> other(ids.begin(), ids.begin() + P + N + 2);
    other[P + 2] = (other[P + 2] + 1) % 137;
    assert(restore(other) == P && right(other, P));
    for (uint32_t i = 0; i < N; ++i) step(other, P + i);
    assert(right(other, P + N));
"""


def main():
    source = forward_source()
    for old, new in (("cudaStreamBeginCapture(...) cudaErrorNotSupported", "cudaStreamBeginCapture(...) (recording = true, cudaSuccess)"),
                     ("cudaStreamEndCapture(...) (abort(),cudaSuccess)", "cudaStreamEndCapture(s,g) finish_recording(g)"),
                     ("cudaGraphInstantiate(...) (abort(),cudaSuccess)", "cudaGraphInstantiate(x,g,...) make_exec(x,g)"),
                     ("cudaGraphLaunch(...) (abort(),cudaSuccess)", "cudaGraphLaunch(x,s) launch_recorded(x)")):
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    start = source.index("static bool forward_causal_internal(")
    body = source.index("{", start) + 1
    end = source.index("\n}", body)
    source = source[:start] + MODEL + source[start:body] + FORWARD + source[end:]

    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        # Saving is off for recurrent layers without their kernels; here the stand-in moves their state.
        keep = "if (cacheable) e->prefix_model"
        build_loader(tmp, CHECK, extra=source, stubs=STUBS, instrument=lambda s: s.replace(keep, "if (cacheable || e) e->prefix_model"),
                     setup="""
    opts.max_seq_len = 1100;
    opts.max_batch_size = 2;
    opts.kv_mode = BE_KV_BF16;
    opts.ssd_cache_dir = getenv("POOL");
""")
        cfg, weights = dense(2)
        cfg.update(layer_types=["full_attention", "linear_attention"], linear_num_key_heads=3,
                   linear_num_value_heads=3, linear_key_head_dim=17, linear_value_head_dim=19)
        p = "model.layers.1."
        weights = {k: v for k, v in weights.items() if not k.startswith(p + "self_attn.")}
        for key, dims in (("in_proj_qkv.weight", [159, 32]), ("in_proj_z.weight", [57, 32]), ("in_proj_a.weight", [3, 32]),
                          ("in_proj_b.weight", [3, 32]), ("out_proj.weight", [32, 57]), ("conv1d.weight", [159, 1, 4]),
                          ("A_log", [3]), ("dt_bias", [3]), ("norm.weight", [19])):
            weights[p + "linear_attn." + key] = dims
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / "model.safetensors", weights)
        bad = []
        for way in range(3):
            for prompt in (1, 137, 317, 1025):
                run = subprocess.run([tmp / "loader", tmp], capture_output=True, text=True,
                                     env=dict(os.environ, WAY=str(way), PROMPT=str(prompt), POOL=str(tmp / f"pool{way}-{prompt}")))
                if run.returncode:
                    bad.append((way, prompt, run.returncode, run.stdout[-200:], run.stderr[-400:]))
        assert not bad, bad


if __name__ == "__main__":
    main()

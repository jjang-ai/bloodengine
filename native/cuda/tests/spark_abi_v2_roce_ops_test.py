#!/usr/bin/env python3
"""Deterministic host + 2-rank threaded RoCE lockstep tests for spark_engine_abi_v2.cpp.

Verifies:
1. Static coverage: every collective/stateful be_engine_v2_* entrypoint maps to a
   canonical SRV2_OP_* opcode and is handled in be_engine_v2_run_worker_loop().
2. Zero-warning C++17 compilation of spark_engine_abi_v2.cpp under -Wall -Wextra -Werror.
3. Live in-process 2-rank (Rank 0 + Rank 1 worker) lockstep execution across ALL 14
   SRV2 opcodes, including:
   - be_engine_v2_eval_logits (post-prefill tail re-eval on both standard & recurrent
     architectures + step-by-step decoding as used by JSON Schema & repetition+logprobs)
   - be_engine_v2_prefill_ids / be_engine_v2_prefill_sampled (with bias, FSM, cancel_cb)
   - be_engine_v2_decode_next / be_engine_v2_decode_sampled / be_engine_v2_decode_next_logprobs
   - be_engine_v2_decode_batch_v2 / be_engine_v2_decode_batch_sampled_v2 (with & without FSM)
   - be_engine_v2_step_batch (greedy multi-slot + logits multi-slot)
   - be_engine_v2_bind_batch_slot_io + be_engine_v2_submit_step + be_engine_v2_await_step
   - be_engine_v2_save_prefix_ssd / be_engine_v2_save_prefix_tokens_ssd /
     be_engine_v2_load_prefix_ssd / be_engine_v2_match_and_restore_prefix
   - be_engine_v2_set_session_sampling / be_engine_v2_reset_session / be_engine_v2_destroy
4. Single-node (tp_world_size == 1) zero-RoCE fast path: 0 RoCE calls across every API.
"""
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIR = ROOT.parent / "include"
COMMON_DIR = ROOT / "common"
SPARK_DIR = ROOT / "spark"
ABI_V2_CPP = SPARK_DIR / "spark_engine_abi_v2.cpp"


def test_static_srv2_opcode_coverage():
    src = ABI_V2_CPP.read_text()

    expected_ops = {
        "SRV2_OP_PREFILL": 1,
        "SRV2_OP_DECODE": 2,
        "SRV2_OP_EVAL_LOGITS": 3,
        "SRV2_OP_DECODE_BATCH": 4,
        "SRV2_OP_DECODE_BATCH_SAMPLED": 5,
        "SRV2_OP_RESET_SESSION": 6,
        "SRV2_OP_STEP_BATCH": 7,
        "SRV2_OP_SHUTDOWN": 8,
        "SRV2_OP_MATCH_RESTORE_PREFIX": 9,
        "SRV2_OP_SAVE_PREFIX_SSD": 10,
        "SRV2_OP_SAVE_PREFIX_TOKENS": 11,
        "SRV2_OP_LOAD_PREFIX_SSD": 12,
        "SRV2_OP_SET_SESSION_SAMPLING": 13,
        "SRV2_OP_SUBMIT_STEP": 14,
    }
    for name, val in expected_ops.items():
        pat = rf"{name}\s*=\s*{val}u"
        assert re.search(pat, src), f"Missing enum definition {name} = {val}u"

    worker_idx = src.index("int32_t be_engine_v2_run_worker_loop(")
    worker_body = src[worker_idx:]
    for name in expected_ops:
        assert f"case {name}:" in worker_body, f"{name} is not handled in be_engine_v2_run_worker_loop"
    assert "default:\n                return BE_ERR_COMM_FAILED;" in worker_body, (
        "be_engine_v2_run_worker_loop must fail closed on unknown opcodes"
    )

    # Every collective-broadcasting opcode (except SHUTDOWN) must be emitted by Rank 0 via should_bcast_roce_op().
    pre_worker = src[:worker_idx]
    for name in expected_ops:
        assert f"static_cast<uint64_t>({name}) << 32u" in pre_worker, (
            f"Rank 0 emitter missing for {name}"
        )

    # Verify single-node guard exists and guards tp_world_size > 1u.
    assert "tp_world_size > 1u && tp_rank == 0u && !worker_loop_active && !roce_op_active" in src


HARNESS_CPP = r"""
#include "bloodengine_abi.h"
#include "bloodengine_engine_abi.h"
#include "spark_engine.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kVocab = 256u;
constexpr uint32_t kMaxSeq = 2048u;
constexpr uint32_t kMaxSlots = 8u;

struct MockRoceBus {
    std::mutex mu;
    std::condition_variable cv;
    uint32_t world = 2u;

    /* 2-rank synchronous broadcast channel (per-seq slots avoid producer race before consumer wakes) */
    uint64_t bcast_seq[2]{0ULL, 0ULL};
    std::unordered_map<uint64_t, std::vector<uint8_t>> bcast_msgs;
    std::unordered_map<uint64_t, uint32_t> bcast_done;

    /* 2-rank collective signature lockstep checker */
    uint64_t coll_seq[2]{0ULL, 0ULL};
    std::unordered_map<uint64_t, uint64_t> coll_sig0;
    std::unordered_map<uint64_t, uint64_t> coll_sig1;
    bool coll_mismatch = false;

    std::atomic<uint64_t> ctrl_bcast_calls{0ULL};
    std::atomic<uint64_t> host_bcast_calls{0ULL};
    std::atomic<uint64_t> collective_calls{0ULL};
    std::atomic<uint64_t> eval_logits_calls{0ULL};
    std::atomic<uint64_t> decode_batch_calls{0ULL};
    std::atomic<uint64_t> decode_batch_sampled_calls{0ULL};
    std::atomic<uint64_t> step_batch_greedy_calls{0ULL};
    std::atomic<uint64_t> step_batch_logits_calls{0ULL};
    std::atomic<uint64_t> match_prefix_calls{0ULL};
    std::atomic<uint64_t> save_prefix_calls{0ULL};

    void reset(uint32_t w) {
        std::lock_guard<std::mutex> lk(mu);
        world = w;
        bcast_seq[0] = bcast_seq[1] = 0ULL;
        bcast_msgs.clear();
        bcast_done.clear();
        coll_seq[0] = coll_seq[1] = 0ULL;
        coll_sig0.clear();
        coll_sig1.clear();
        coll_mismatch = false;
        ctrl_bcast_calls.store(0ULL);
        host_bcast_calls.store(0ULL);
        collective_calls.store(0ULL);
        eval_logits_calls.store(0ULL);
        decode_batch_calls.store(0ULL);
        decode_batch_sampled_calls.store(0ULL);
        step_batch_greedy_calls.store(0ULL);
        step_batch_logits_calls.store(0ULL);
        match_prefix_calls.store(0ULL);
        save_prefix_calls.store(0ULL);
    }

    int32_t bcast(uint32_t rank, void *buf, size_t nbytes, uint32_t root) {
        if (world <= 1u) return BE_OK;
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t my_seq = bcast_seq[rank & 1u]++;
        if (rank == root) {
            auto &v = bcast_msgs[my_seq];
            v.resize(nbytes);
            if (nbytes > 0u) std::memcpy(v.data(), buf, nbytes);
        }
        bcast_done[my_seq] += 1u;
        cv.notify_all();
        const bool ok = cv.wait_for(lk, std::chrono::seconds(5), [&]() {
            return bcast_done[my_seq] >= world;
        });
        if (!ok) {
            std::fprintf(stderr, "FATAL: MockRoceBus::bcast deadlock on rank=%u seq=%llu nbytes=%zu\n",
                         rank, static_cast<unsigned long long>(my_seq), nbytes);
            return BE_ERR_COMM_FAILED;
        }
        if (rank != root) {
            const auto &v = bcast_msgs[my_seq];
            if (v.size() != nbytes) {
                std::fprintf(stderr, "FATAL: MockRoceBus::bcast size mismatch rank=%u seq=%llu got=%zu want=%zu\n",
                             rank, static_cast<unsigned long long>(my_seq), v.size(), nbytes);
                return BE_ERR_COMM_FAILED;
            }
            if (nbytes > 0u) std::memcpy(buf, v.data(), nbytes);
        }
        return BE_OK;
    }

    int32_t collective_barrier(uint32_t rank, uint64_t sig, const char *tag) {
        collective_calls.fetch_add(1ULL);
        if (world <= 1u) return BE_OK;
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t my_seq = coll_seq[rank & 1u]++;
        if ((rank & 1u) == 0u) coll_sig0[my_seq] = sig;
        else                   coll_sig1[my_seq] = sig;
        cv.notify_all();
        const bool ok = cv.wait_for(lk, std::chrono::seconds(5), [&]() {
            return coll_sig0.count(my_seq) && coll_sig1.count(my_seq);
        });
        if (!ok) {
            std::fprintf(stderr, "FATAL: RoCE collective DEADLOCK in %s on rank=%u seq=%llu\n",
                         tag, rank, static_cast<unsigned long long>(my_seq));
            return BE_ERR_COMM_FAILED;
        }
        if (coll_sig0[my_seq] != coll_sig1[my_seq]) {
            std::fprintf(stderr, "FATAL: RoCE collective signature mismatch in %s seq=%llu: r0=0x%llx r1=0x%llx\n",
                         tag, static_cast<unsigned long long>(my_seq),
                         static_cast<unsigned long long>(coll_sig0[my_seq]),
                         static_cast<unsigned long long>(coll_sig1[my_seq]));
            coll_mismatch = true;
            return BE_ERR_COMM_FAILED;
        }
        return BE_OK;
    }
};

static MockRoceBus g_bus;
static std::atomic<bool> g_mock_recurrent{false};
static std::atomic<bool> g_mock_slots_share_pass{false};
static std::atomic<bool> g_mock_canonical_dedup{false};

static uint64_t mix_u64(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u);
    return h;
}

static uint64_t hash_sampling_sig(const be_sampling_desc_v2_t *s) noexcept {
    if (!s) return 0x1111ULL;
    uint64_t h = 0x2222ULL;
    uint32_t tbits = 0u, pbits = 0u, rbits = 0u;
    std::memcpy(&tbits, &s->temperature, 4);
    std::memcpy(&pbits, &s->top_p, 4);
    std::memcpy(&rbits, &s->repetition_penalty, 4);
    h = mix_u64(h, tbits);
    h = mix_u64(h, pbits);
    h = mix_u64(h, rbits);
    h = mix_u64(h, s->top_k);
    h = mix_u64(h, s->want_logprobs);
    h = mix_u64(h, s->top_logprobs);
    h = mix_u64(h, s->logit_bias_len);
    h = mix_u64(h, s->fsm_bitmask_words);
    h = mix_u64(h, s->gen_history_len);
    h = mix_u64(h, s->cancel_cb_ptr != 0ULL ? 1ULL : 0ULL);
    if (s->logit_bias_len > 0u && s->logit_bias_ptr != 0ULL) {
        const auto *bp = reinterpret_cast<const be_logit_bias_entry_v2_t *>(static_cast<uintptr_t>(s->logit_bias_ptr));
        for (uint32_t i = 0u; i < s->logit_bias_len; ++i) {
            uint32_t bb = 0u;
            std::memcpy(&bb, &bp[i].bias, 4);
            h = mix_u64(h, static_cast<uint64_t>(bp[i].token_id) ^ (static_cast<uint64_t>(bb) << 32u));
        }
    }
    if (s->fsm_bitmask_words > 0u && s->fsm_bitmask_ptr != 0ULL) {
        const auto *fp = reinterpret_cast<const uint32_t *>(static_cast<uintptr_t>(s->fsm_bitmask_ptr));
        for (uint32_t i = 0u; i < s->fsm_bitmask_words; ++i) h = mix_u64(h, fp[i]);
    }
    if (s->gen_history_len > 0u && s->gen_history_ptr != 0ULL) {
        const auto *gp = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(s->gen_history_ptr));
        for (uint32_t i = 0u; i < s->gen_history_len; ++i) h = mix_u64(h, static_cast<uint64_t>(gp[i]));
    }
    return h;
}

} /* namespace */

struct be_engine {
    uint32_t rank = 0u;
    uint32_t world = 1u;
    uint32_t max_slots = kMaxSlots;
    uint32_t max_seq = kMaxSeq;
    bool recurrent = false;
    std::unordered_map<std::string, uint32_t> saved_keys;
    uint64_t slot_media_digest[kMaxSlots]{};
};

extern "C" {

int32_t be_engine_load(const be_engine_opts_t *opts, be_engine_t **out_eng, be_engine_info_t *out_info) {
    auto *e = new be_engine();
    e->rank = opts->tp_rank;
    e->world = opts->tp_world_size;
    e->max_slots = (opts->max_batch_size > 0u) ? opts->max_batch_size : 1u;
    e->max_seq = (opts->max_seq_len > 0u) ? opts->max_seq_len : kMaxSeq;
    e->recurrent = g_mock_recurrent.load();
    *out_eng = e;
    if (out_info) {
        std::memset(out_info, 0, sizeof(*out_info));
        std::snprintf(out_info->arch_name, sizeof(out_info->arch_name), "%s",
                      e->recurrent ? "lfm2" : "qwen3_moe");
        out_info->vocab_size = kVocab;
        out_info->hidden_size = 1024u;
        out_info->num_layers = 4u;
        out_info->kv_bytes = 65536ULL;
    }
    return BE_OK;
}

void be_engine_free(be_engine_t *eng) { delete eng; }

int32_t be_engine_reset_state(be_engine_t *) { return BE_OK; }
int32_t be_engine_reset_slot_state(be_engine_t *, uint32_t) { return BE_OK; }
uint32_t be_engine_max_batch_slots(const be_engine_t *eng) { return eng ? eng->max_slots : 1u; }
uint32_t be_engine_context_tokens(const be_engine_t *eng) { return eng ? eng->max_seq : kMaxSeq; }
uint32_t be_engine_has_verified_prefix_pool(const be_engine_t *) { return 1u; }
uint32_t be_engine_slots_share_pass(const be_engine_t *) { return g_mock_slots_share_pass.load() ? 1u : 0u; }

int32_t be_engine_set_slot_media_digest(be_engine_t *eng, uint32_t slot_idx, uint64_t media_digest, uint32_t) {
    if (eng && slot_idx < kMaxSlots) eng->slot_media_digest[slot_idx] = media_digest;
    return BE_OK;
}

int32_t be_engine_roce_bcast_ctrl(be_engine_t *eng, void *msg_64b) {
    if (!eng || eng->world <= 1u) return BE_OK;
    if (eng->rank == 0u) g_bus.ctrl_bcast_calls.fetch_add(1ULL);
    return g_bus.bcast(eng->rank, msg_64b, 64u, 0u);
}

int32_t be_engine_roce_bcast_host_bytes(be_engine_t *eng, void *host_buf, size_t nbytes, uint32_t root_rank) {
    if (!eng || eng->world <= 1u || nbytes == 0u) return BE_OK;
    if (eng->rank == root_rank) g_bus.host_bcast_calls.fetch_add(1ULL);
    return g_bus.bcast(eng->rank, host_buf, nbytes, root_rank);
}

int32_t be_engine_prefill_greedy(be_engine_t *, const int32_t *, uint32_t, uint32_t, uint32_t, int32_t *out, double *) {
    if (out) *out = 7;
    return BE_OK;
}
int32_t be_engine_decode_step_greedy(be_engine_t *, int32_t tok, uint32_t, uint32_t, uint32_t, int32_t *out, uint32_t *cnt, uint32_t *d, uint32_t *a) {
    if (out) out[0] = (tok + 1) % static_cast<int32_t>(kVocab);
    if (cnt) *cnt = 1u;
    if (d) *d = 0u;
    if (a) *a = 0u;
    return BE_OK;
}
int32_t be_engine_forward_logits(be_engine_t *, const int32_t *, uint32_t, uint32_t, float *out) {
    for (uint32_t i = 0u; i < kVocab; ++i) out[i] = static_cast<float>(i) * 0.01f;
    return BE_OK;
}
int32_t be_engine_save_kv_ssd(be_engine_t *, const char *, uint32_t, double *) { return BE_OK; }
int32_t be_engine_load_kv_ssd(be_engine_t *, const char *, uint32_t *out, double *) {
    if (out) *out = 0u;
    return BE_OK;
}

int32_t be_engine_forward_logits_slot(
    be_engine_t *eng, uint32_t slot_idx, const int32_t *token_ids, uint32_t seq_len, uint32_t start_pos,
    float *out_logits_f32, uint32_t vocab_cap, uint32_t *out_vocab_len)
{
    g_bus.eval_logits_calls.fetch_add(1ULL);
    uint64_t sig = 0xE100ULL;
    sig = mix_u64(sig, slot_idx);
    sig = mix_u64(sig, seq_len);
    sig = mix_u64(sig, start_pos);
    for (uint32_t i = 0u; i < seq_len; ++i) sig = mix_u64(sig, static_cast<uint64_t>(token_ids[i]));
    const int32_t brc = g_bus.collective_barrier(eng->rank, sig, "forward_logits_slot");
    if (brc != BE_OK) return brc;

    const uint32_t n = std::min<uint32_t>(kVocab, vocab_cap);
    const int32_t peak = (token_ids[seq_len - 1u] + static_cast<int32_t>(start_pos) + 3) % static_cast<int32_t>(n);
    for (uint32_t i = 0u; i < n; ++i) out_logits_f32[i] = (static_cast<int32_t>(i) == peak) ? 8.0f : -1.0f;
    *out_vocab_len = n;
    return BE_OK;
}

int32_t be_engine_prefill_sampled_slot(
    be_engine_t *eng, uint32_t slot_idx, const int32_t *token_ids, uint32_t seq_len, uint32_t start_pos,
    uint32_t enable_spec, uint32_t auto_save, const int32_t *, uint32_t,
    const be_sampling_desc_v2_t *sampling, int32_t *out_first_token, double *out_ms, uint64_t *out_w)
{
    uint64_t sig = 0xA100ULL;
    sig = mix_u64(sig, slot_idx);
    sig = mix_u64(sig, seq_len);
    sig = mix_u64(sig, start_pos);
    sig = mix_u64(sig, enable_spec);
    sig = mix_u64(sig, auto_save);
    sig = mix_u64(sig, eng->slot_media_digest[slot_idx]);
    sig = mix_u64(sig, hash_sampling_sig(sampling));
    for (uint32_t i = 0u; i < seq_len; ++i) sig = mix_u64(sig, static_cast<uint64_t>(token_ids[i]));
    const int32_t brc = g_bus.collective_barrier(eng->rank, sig, "prefill_sampled_slot");
    if (brc != BE_OK) return brc;

    *out_first_token = (token_ids[seq_len - 1u] + 1) % static_cast<int32_t>(kVocab);
    if (out_ms) *out_ms = 0.1;
    if (out_w) *out_w = 0ULL;
    return BE_OK;
}

int32_t be_engine_decode_sampled_slot(
    be_engine_t *eng, uint32_t slot_idx, int32_t cur_token, uint32_t pos, uint32_t enable_spec,
    uint32_t max_burst, const be_sampling_desc_v2_t *sampling, const int32_t *, uint32_t fallback_gen_len,
    int32_t *out_tokens, uint32_t *out_count, uint32_t *out_drafted, uint32_t *out_accepted)
{
    uint64_t sig = 0xB200ULL;
    sig = mix_u64(sig, slot_idx);
    sig = mix_u64(sig, static_cast<uint64_t>(cur_token));
    sig = mix_u64(sig, pos);
    sig = mix_u64(sig, enable_spec);
    sig = mix_u64(sig, max_burst);
    sig = mix_u64(sig, fallback_gen_len);
    sig = mix_u64(sig, hash_sampling_sig(sampling));
    const int32_t brc = g_bus.collective_barrier(eng->rank, sig, "decode_sampled_slot");
    if (brc != BE_OK) return brc;

    const uint32_t emit = (enable_spec != 0u && max_burst >= 3u) ? 3u : 1u;
    for (uint32_t i = 0u; i < emit; ++i) {
        out_tokens[i] = (cur_token + 1 + static_cast<int32_t>(i)) % static_cast<int32_t>(kVocab);
    }
    *out_count = emit;
    if (out_drafted) *out_drafted = (emit > 1u) ? (emit - 1u) : 0u;
    if (out_accepted) *out_accepted = (emit > 1u) ? (emit - 1u) : 0u;
    if (sampling && sampling->want_logprobs != 0u && sampling->out_sampled_logprobs_ptr != 0ULL) {
        *reinterpret_cast<float *>(static_cast<uintptr_t>(sampling->out_sampled_logprobs_ptr)) = -0.25f;
    }
    if (sampling && sampling->top_logprobs > 0u && sampling->out_top_logprobs_ptr != 0ULL) {
        auto *dst = reinterpret_cast<be_token_logprob_v2_t *>(static_cast<uintptr_t>(sampling->out_top_logprobs_ptr));
        for (uint32_t k = 0u; k < sampling->top_logprobs; ++k) {
            dst[k].token_id = (out_tokens[0] + static_cast<int32_t>(k)) % static_cast<int32_t>(kVocab);
            dst[k].logprob = -0.25f - 0.1f * static_cast<float>(k);
        }
    }
    return BE_OK;
}

int32_t be_engine_step_multi_slot_async(
    be_engine_t *eng, const be_spark_batch_slot_req_t *reqs, uint32_t num_reqs,
    void *, int32_t *out_tokens_pinned, float *out_logprobs_pinned)
{
    g_bus.decode_batch_calls.fetch_add(1ULL);
    uint64_t sig = 0xC300ULL;
    sig = mix_u64(sig, num_reqs);
    for (uint32_t b = 0u; b < num_reqs; ++b) {
        sig = mix_u64(sig, reqs[b].slot_idx);
        sig = mix_u64(sig, reqs[b].start_pos);
        sig = mix_u64(sig, reqs[b].token_count);
        sig = mix_u64(sig, reqs[b].gen_hist_len);
        sig = mix_u64(sig, hash_sampling_sig(reqs[b].sampling));
        for (uint32_t t = 0u; t < reqs[b].token_count; ++t) sig = mix_u64(sig, static_cast<uint64_t>(reqs[b].tokens[t]));
    }
    const int32_t brc = g_bus.collective_barrier(eng->rank, sig, "step_multi_slot_async");
    if (brc != BE_OK) return brc;

    for (uint32_t b = 0u; b < num_reqs; ++b) {
        out_tokens_pinned[b] = (reqs[b].tokens[reqs[b].token_count - 1u] + 5 + static_cast<int32_t>(b)) % static_cast<int32_t>(kVocab);
        if (out_logprobs_pinned) out_logprobs_pinned[b] = -0.5f;
    }
    return BE_OK;
}

int32_t be_engine_step_multi_slot_sampled(
    be_engine_t *eng, const be_spark_batch_sampled_slot_t *slots, uint32_t num_slots, int32_t *out_tokens)
{
    g_bus.decode_batch_sampled_calls.fetch_add(1ULL);
    uint64_t sig = 0xD400ULL;
    sig = mix_u64(sig, num_slots);
    for (uint32_t b = 0u; b < num_slots; ++b) {
        sig = mix_u64(sig, slots[b].slot_idx);
        sig = mix_u64(sig, slots[b].start_pos);
        sig = mix_u64(sig, static_cast<uint64_t>(slots[b].token_id));
        sig = mix_u64(sig, slots[b].seed);
    }
    const int32_t brc = g_bus.collective_barrier(eng->rank, sig, "step_multi_slot_sampled");
    if (brc != BE_OK) return brc;

    for (uint32_t b = 0u; b < num_slots; ++b) {
        out_tokens[b] = (slots[b].token_id + 9 + static_cast<int32_t>(b)) % static_cast<int32_t>(kVocab);
    }
    return BE_OK;
}

int32_t be_engine_decode_multi_slot_greedy(
    be_engine_t *eng, const be_spark_seat_step_t *steps, uint32_t num_steps, uint32_t enable_spec,
    int32_t *out_tokens, uint32_t *out_counts, uint32_t *out_drafted, uint32_t *out_accepted)
{
    g_bus.step_batch_greedy_calls.fetch_add(1ULL);
    uint64_t sig = 0xF500ULL;
    sig = mix_u64(sig, num_steps);
    sig = mix_u64(sig, enable_spec);
    for (uint32_t b = 0u; b < num_steps; ++b) {
        sig = mix_u64(sig, steps[b].slot_idx);
        sig = mix_u64(sig, steps[b].pos);
        sig = mix_u64(sig, static_cast<uint64_t>(steps[b].cur_token));
        sig = mix_u64(sig, steps[b].max_emit);
    }
    const int32_t brc = g_bus.collective_barrier(eng->rank, sig, "decode_multi_slot_greedy");
    if (brc != BE_OK) return brc;

    for (uint32_t b = 0u; b < num_steps; ++b) {
        out_tokens[b * BE_STEP_BATCH_MAX_TOKENS] = (steps[b].cur_token + 2) % static_cast<int32_t>(kVocab);
        out_counts[b] = 1u;
        if (out_drafted) out_drafted[b] = 0u;
        if (out_accepted) out_accepted[b] = 0u;
    }
    return BE_OK;
}

int32_t be_engine_logits_multi_slot(
    be_engine_t *eng, const be_spark_seat_step_t *steps, uint32_t num_steps,
    float *out_logits, uint32_t vocab_cap, uint32_t *out_vocab_len)
{
    g_bus.step_batch_logits_calls.fetch_add(1ULL);
    uint64_t sig = 0xF600ULL;
    sig = mix_u64(sig, num_steps);
    for (uint32_t b = 0u; b < num_steps; ++b) {
        sig = mix_u64(sig, steps[b].slot_idx);
        sig = mix_u64(sig, steps[b].pos);
        sig = mix_u64(sig, static_cast<uint64_t>(steps[b].cur_token));
    }
    const int32_t brc = g_bus.collective_barrier(eng->rank, sig, "logits_multi_slot");
    if (brc != BE_OK) return brc;

    const uint32_t n = std::min<uint32_t>(kVocab, vocab_cap);
    for (uint32_t b = 0u; b < num_steps; ++b) {
        for (uint32_t i = 0u; i < n; ++i) out_logits[b * vocab_cap + i] = static_cast<float>(i + b) * 0.01f;
    }
    *out_vocab_len = n;
    return BE_OK;
}

int32_t be_engine_save_prefix_verified_slot(
    be_engine_t *eng, uint32_t slot_idx, const int32_t *, uint32_t seq_len, uint32_t,
    const char *explicit_key_hex, uint64_t *out_w, double *out_ms)
{
    g_bus.save_prefix_calls.fetch_add(1ULL);
    if (out_w) *out_w = 4096ULL;
    if (out_ms) *out_ms = 0.05;
    if (g_mock_canonical_dedup.load() && eng->rank > 0u) return BE_OK;
    const std::string key = (explicit_key_hex && explicit_key_hex[0] != '\0') ? std::string(explicit_key_hex) : std::string("auto");
    eng->saved_keys[key] = seq_len;
    (void)slot_idx;
    return BE_OK;
}

int32_t be_engine_peek_prefix_key_tokens(be_engine_t *eng, const char *explicit_key_hex, uint32_t *out_saved_tokens) {
    if (!eng || !explicit_key_hex || !out_saved_tokens) return BE_ERR_INVALID_ARG;
    auto it = eng->saved_keys.find(explicit_key_hex);
    if (it == eng->saved_keys.end()) return BE_ERR_IO_FAILED;
    *out_saved_tokens = it->second;
    return BE_OK;
}

int32_t be_engine_match_and_restore_prefix_slot(
    be_engine_t *eng, uint32_t slot_idx, const int32_t *, uint32_t prompt_len,
    const char *explicit_key_hex, uint32_t *out_restored, uint64_t *out_r, double *out_ms)
{
    g_bus.match_prefix_calls.fetch_add(1ULL);
    uint64_t sig = 0x7700ULL;
    sig = mix_u64(sig, slot_idx);
    sig = mix_u64(sig, prompt_len);
    sig = mix_u64(sig, eng->slot_media_digest[slot_idx]);
    const std::string key = (explicit_key_hex && explicit_key_hex[0] != '\0') ? std::string(explicit_key_hex) : std::string("auto");
    for (char c : key) sig = mix_u64(sig, static_cast<uint64_t>(static_cast<unsigned char>(c)));
    const int32_t brc = g_bus.collective_barrier(eng->rank, sig, "match_and_restore_prefix_slot");
    if (brc != BE_OK) return brc;

    uint32_t found = 0u;
    if (!g_mock_canonical_dedup.load() || eng->rank == 0u) {
        auto it = eng->saved_keys.find(key);
        if (it != eng->saved_keys.end()) {
            const bool explicit_req = (explicit_key_hex && explicit_key_hex[0] != '\0');
            if (!explicit_req || it->second <= prompt_len) {
                found = std::min<uint32_t>(it->second, prompt_len - 1u);
            }
        }
    }
    if (eng->world > 1u && g_mock_canonical_dedup.load()) {
        uint64_t bmsg[8]{ found };
        if (g_bus.bcast(eng->rank, bmsg, sizeof(bmsg), 0u) != BE_OK) return BE_ERR_COMM_FAILED;
        found = static_cast<uint32_t>(bmsg[0]);
    }
    *out_restored = found;
    if (out_r) *out_r = (found > 0u) ? 4096ULL : 0ULL;
    if (out_ms) *out_ms = 0.05;
    return BE_OK;
}

} /* extern "C" */

static bool dummy_user_cancel_cb(void *) { return false; }

static be_runtime_config_v2_t make_cfg(uint32_t tp_world, uint32_t tp_rank, const char *model_dir) {
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = kMaxSeq;
    cfg.max_batch = kMaxSlots;
    cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(model_dir));
    cfg.reserved0 = (tp_world & 0xFFu) | ((tp_rank & 0xFFu) << 8u);
    cfg.reserved1 = 29520u;
    return cfg;
}

static void run_two_rank_suite(bool recurrent, bool canonical_dedup) {
    g_mock_recurrent.store(recurrent);
    g_mock_canonical_dedup.store(canonical_dedup);
    g_mock_slots_share_pass.store(false);
    g_bus.reset(2u);

    const char *mpath = "/mock/model";
    auto cfg0 = make_cfg(2u, 0u, mpath);
    auto cfg1 = make_cfg(2u, 1u, mpath);
    be_engine_v2_t *e0 = nullptr;
    be_engine_v2_t *e1 = nullptr;
    assert(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg0, &e0) == BE_OK);
    assert(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg1, &e1) == BE_OK);

    int32_t worker_rc = -999;
    std::thread worker([&]() {
        worker_rc = be_engine_v2_await_step(e1, BE_SERVE_WORKER_TICKET, nullptr, nullptr);
    });

    /* 1. Odd-length prefill (137 tokens) + immediate post-prefill eval_logits (JSON Schema Token #0 + step tokens). */
    std::vector<int32_t> prompt137(137u);
    for (uint32_t i = 0u; i < 137u; ++i) prompt137[i] = static_cast<int32_t>((i * 7u + 3u) % kVocab);
    int32_t first_tok = -1;
    be_session_step_out_v2_t st{};
    assert(be_engine_v2_prefill_ids(e0, 10ULL, prompt137.data(), 137u, &first_tok, &st) == BE_OK);

    std::vector<float> logits(512u, 0.0f);
    uint32_t vlen = 0u;
    /* Re-eval prefill tail (seed_tok == prompt137.back()) -> tests both standard & recurrent replay! */
    assert(be_engine_v2_eval_logits(e0, 10ULL, prompt137.back(), logits.data(), 512u, &vlen, &st) == BE_OK);
    assert(vlen == kVocab);
    /* Step-by-step eval_logits (JSON Schema tokens 1..3). */
    for (int32_t step = 0; step < 3; ++step) {
        assert(be_engine_v2_eval_logits(e0, 10ULL, 20 + step, logits.data(), 512u, &vlen, &st) == BE_OK);
        assert(vlen == kVocab);
    }
    assert(g_bus.eval_logits_calls.load() == 8ULL); /* 4 calls * 2 ranks! */

    /* Invalid-arg eval_logits on Rank 0 must NOT poison Rank 1! */
    assert(be_engine_v2_eval_logits(e0, 10ULL, static_cast<int32_t>(kVocab + 5u), logits.data(), 512u, &vlen, &st) == BE_ERR_INVALID_ARG);

    /* 2. prefill_sampled with logit_bias + fsm_bitmask + cancel_cb_ptr! */
    be_logit_bias_entry_v2_t biases[2] = { { 11, 1.5f }, { 42, -2.0f } };
    uint32_t fsm_mask[8] = { 0xFFFFFFFFu, 0x0000FFFFu, 0xAAAAAAAAu, 0x55555555u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
    be_sampling_desc_v2_t full_s{};
    full_s.abi_version = BLOODENGINE_ABI_V2;
    full_s.temperature = 0.0f; /* greedy temp WITH FSM/bias -> MUST NOT diverge on Rank 1! */
    full_s.top_p = 1.0f;
    full_s.repetition_penalty = 1.0f;
    full_s.logit_bias_len = 2u;
    full_s.logit_bias_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(biases));
    full_s.fsm_bitmask_words = 8u;
    full_s.fsm_bitmask_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fsm_mask));
    full_s.cancel_cb_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&dummy_user_cancel_cb));
    assert(be_engine_v2_prefill_sampled(e0, 11ULL, prompt137.data(), 37u, &full_s, &first_tok, &st) == BE_OK);

    /* 3. decode_next (greedy SpecDec burst + FIFO pop) + decode_sampled (with penalties/bias/FSM) + decode_next_logprobs! */
    int32_t out_toks[16]{};
    assert(be_engine_v2_decode_next(e0, 11ULL, first_tok, 0.0f, 1.0f, 0u, 0ULL, out_toks, 1u, &st) == BE_OK);
    assert(be_engine_v2_decode_next(e0, 11ULL, out_toks[0], 0.0f, 1.0f, 0u, 0ULL, out_toks, 1u, &st) == BE_OK);

    full_s.cancel_cb_ptr = 0ULL;
    full_s.temperature = 0.7f;
    full_s.repetition_penalty = 1.15f;
    int32_t exp_hist[3] = { 1, 2, 3 };
    full_s.gen_history_len = 3u;
    full_s.gen_history_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(exp_hist));
    assert(be_engine_v2_decode_sampled(e0, 10ULL, 22, &full_s, out_toks, 1u, &st) == BE_OK);

    BeSampleParams lp_params{};
    lp_params.struct_size = sizeof(BeSampleParams);
    lp_params.abi_version = BLOODENGINE_ABI_VERSION_V2;
    lp_params.session_id = 10ULL;
    lp_params.temperature = 0.0f;
    lp_params.top_p = 1.0f;
    lp_params.repetition_penalty = 1.0f;
    int32_t lp_tok = -1;
    float lp_val = 0.0f;
    BeTopLogprob top_lps[5]{};
    uint32_t top_cnt = 0u;
    assert(be_engine_v2_decode_next_logprobs(e0, out_toks[0], &lp_params, 5u, &lp_tok, &lp_val, top_lps, &top_cnt) == BE_OK);
    assert(top_cnt == 5u && std::isfinite(lp_val));

    /* 4. set_session_sampling + C=4 concurrent decode_batch_v2 & decode_batch_sampled_v2 (pure & FSM)! */
    be_sampling_desc_v2_t sess_s{};
    sess_s.abi_version = BLOODENGINE_ABI_V2;
    sess_s.temperature = 0.6f;
    sess_s.top_p = 0.9f;
    sess_s.repetition_penalty = 1.1f;
    sess_s.logit_bias_len = 2u;
    sess_s.logit_bias_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(biases));
    assert(be_engine_v2_set_session_sampling(e0, 21ULL, &sess_s) == BE_OK);

    const uint64_t sids4[4] = { 21ULL, 22ULL, 23ULL, 24ULL };
    int32_t last4[4]{};
    for (uint32_t b = 0u; b < 4u; ++b) {
        assert(be_engine_v2_prefill_ids(e0, sids4[b], prompt137.data(), 17u + b, &last4[b], &st) == BE_OK);
    }
    int32_t batch_out[4]{};
    assert(be_engine_v2_decode_batch_v2(e0, 4u, sids4, last4, batch_out, &st) == BE_OK);

    BeSampleParams bp4[4]{};
    for (uint32_t b = 0u; b < 4u; ++b) {
        bp4[b].struct_size = sizeof(BeSampleParams);
        bp4[b].abi_version = BLOODENGINE_ABI_VERSION_V2;
        bp4[b].session_id = sids4[b];
        bp4[b].temperature = 0.7f;
        bp4[b].top_p = 0.95f;
        bp4[b].repetition_penalty = 1.0f;
        bp4[b].rng_seed = 100ULL + b;
    }
    assert(be_engine_v2_decode_batch_sampled_v2(e0, 4u, sids4, batch_out, bp4, batch_out, &st) == BE_OK);
    /* With FSM bitmask on slot 2 + repetition penalty on slot 3! */
    bp4[2].fsm_bitmask_words = 8u;
    bp4[2].fsm_bitmask_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fsm_mask));
    bp4[3].repetition_penalty = 1.15f;
    assert(be_engine_v2_decode_batch_sampled_v2(e0, 4u, sids4, batch_out, bp4, batch_out, &st) == BE_OK);

    /* 5. Prefix save/load/match_and_restore across Rank 0 + Rank 1 (including canonical_dedup & over-saved alias fallback!). */
    assert(be_engine_v2_set_prefix_controls(e0, 0xCAFEBABEULL, 0u) == BE_OK);
    assert(be_engine_v2_save_prefix_ssd(e0, 10ULL, "key_alpha_01", &st) == BE_OK);
    uint32_t restored = 0u;
    assert(be_engine_v2_load_prefix_ssd(e0, 30ULL, "key_alpha_01", &restored, &st) == BE_OK);
    assert(be_engine_v2_prefill_ids(e0, 30ULL, prompt137.data(), 137u, &first_tok, &st) == BE_OK);
    /* Session 10 had emitted_pos = 140 (> 137), so key_alpha_01 held 140 > 137 tokens;
     * prefill_ids must fall back to token-verified scan in lockstep across both ranks! */

    assert(be_engine_v2_save_prefix_tokens_ssd(e0, 30ULL, prompt137.data(), 137u, "key_beta_02", &st) == BE_OK);
    assert(be_engine_v2_match_and_restore_prefix(e0, 31ULL, prompt137.data(), 137u, "key_beta_02", &restored, &st) == BE_OK);
    assert(restored == 136u);
    assert(be_engine_v2_set_prefix_controls(e0, 0ULL, 0u) == BE_OK);

    /* 6. bind_batch_slot_io + submit_step + await_step (B=2 ragged batch!). */
    const int32_t ragged_toks[4] = { 5, 6, 7, 8 };
    const uint32_t ragged_lens[2] = { 3u, 1u };
    const uint64_t ragged_sids[2] = { 40ULL, 22ULL };
    int32_t sub_out[2]{};
    assert(be_engine_v2_bind_batch_slot_io(e0, 0u, ragged_toks, 4u, &sess_s, 1u, sub_out, nullptr, 2u) == BE_OK);
    be_batch_ragged_desc_v2_t rdesc{};
    rdesc.abi_version = BLOODENGINE_ABI_V2;
    rdesc.active_slots = 2u;
    rdesc.prefill_slots = 1u;
    rdesc.decode_slots = 1u;
    rdesc.total_prefill_tokens = 3u;
    rdesc.request_ids_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ragged_sids));
    rdesc.kv_page_counts_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ragged_lens));
    be_flight_ticket_v2_t tkt = 0ULL;
    assert(be_engine_v2_submit_step(e0, 0u, &rdesc, &tkt) == BE_OK);
    be_step_plan_v2_t plan{};
    be_step_result_v2_t sres{};
    assert(be_engine_v2_await_step(e0, tkt, &plan, &sres) == BE_OK);
    assert(sres.emitted_count == 2u);

    /* 7. step_batch (both greedy & logits mode when slots_share_pass == 1). */
    g_mock_slots_share_pass.store(true);
    const uint64_t sb_sids[2] = { 23ULL, 24ULL };
    const int32_t sb_toks[2] = { batch_out[2], batch_out[3] };
    const uint32_t sb_max[2] = { 2u, 2u };
    int32_t sb_out[2 * BE_STEP_BATCH_MAX_TOKENS]{};
    uint32_t sb_cnt[2]{};
    assert(be_engine_v2_step_batch(e0, 2u, sb_sids, sb_toks, sb_max, sb_out, sb_cnt, nullptr, 0u, nullptr, &st) == BE_OK);
    std::vector<float> sb_logits(2u * 512u, 0.0f);
    const int32_t sb_toks2[2] = { sb_out[0], sb_out[BE_STEP_BATCH_MAX_TOKENS] };
    assert(be_engine_v2_step_batch(e0, 2u, sb_sids, sb_toks2, nullptr, nullptr, nullptr, sb_logits.data(), 512u, &vlen, &st) == BE_OK);
    assert(vlen == kVocab);
    assert(g_bus.step_batch_greedy_calls.load() == 2ULL);
    assert(g_bus.step_batch_logits_calls.load() == 2ULL);
    g_mock_slots_share_pass.store(false);

    /* 8. reset_session (single + global) + clean destroy (SRV2_OP_SHUTDOWN). */
    assert(be_engine_v2_reset_session(e0, 10ULL) == BE_OK);
    assert(be_engine_v2_reset_session(e0, 0ULL) == BE_OK);

    be_engine_v2_destroy(e0);
    worker.join();
    assert(worker_rc == BE_OK);
    assert(!g_bus.coll_mismatch);
    be_engine_v2_destroy(e1);
}

static void run_single_node_zero_overhead_check() {
    g_mock_recurrent.store(false);
    g_mock_canonical_dedup.store(false);
    g_mock_slots_share_pass.store(false);
    g_bus.reset(1u);

    auto cfg = make_cfg(1u, 0u, "/mock/model");
    be_engine_v2_t *e = nullptr;
    assert(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &e) == BE_OK);

    std::vector<int32_t> p(31u, 5);
    int32_t tok = -1;
    be_session_step_out_v2_t st{};
    assert(be_engine_v2_prefill_ids(e, 1ULL, p.data(), 31u, &tok, &st) == BE_OK);
    std::vector<float> logits(kVocab, 0.0f);
    uint32_t vlen = 0u;
    assert(be_engine_v2_eval_logits(e, 1ULL, p.back(), logits.data(), kVocab, &vlen, &st) == BE_OK);
    assert(be_engine_v2_eval_logits(e, 1ULL, 12, logits.data(), kVocab, &vlen, &st) == BE_OK);
    int32_t out_t[4]{};
    assert(be_engine_v2_decode_next(e, 1ULL, 12, 0.0f, 1.0f, 0u, 0ULL, out_t, 1u, &st) == BE_OK);
    assert(be_engine_v2_reset_session(e, 1ULL) == BE_OK);
    be_engine_v2_destroy(e);

    /* Single-node fast path MUST invoke ZERO RoCE broadcasts! */
    assert(g_bus.ctrl_bcast_calls.load() == 0ULL);
    assert(g_bus.host_bcast_calls.load() == 0ULL);
}

int main() {
    run_two_rank_suite(/*recurrent=*/false, /*canonical_dedup=*/false);
    run_two_rank_suite(/*recurrent=*/false, /*canonical_dedup=*/true);
    run_two_rank_suite(/*recurrent=*/true,  /*canonical_dedup=*/false);
    run_single_node_zero_overhead_check();
    std::printf("ALL_SRV2_ROCE_ABI_V2_TESTS_PASSED\n");
    return 0;
}
"""


def test_two_rank_threaded_roce_lockstep():
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    assert cxx, "No C++17 compiler found"
    with TemporaryDirectory() as d:
        tmp = Path(d)
        harness_path = tmp / "harness.cpp"
        bin_path = tmp / "roce_abi2_test"
        harness_path.write_text(HARNESS_CPP)
        cmd = [
            cxx,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f"-I{INCLUDE_DIR}",
            f"-I{COMMON_DIR}",
            f"-I{SPARK_DIR}",
            str(ABI_V2_CPP),
            str(harness_path),
            "-o",
            str(bin_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"Compile failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, f"Test binary failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        assert "ALL_SRV2_ROCE_ABI_V2_TESTS_PASSED" in run.stdout


if __name__ == "__main__":
    test_static_srv2_opcode_coverage()
    test_two_rank_threaded_roce_lockstep()
    print("PASS: spark_abi_v2_roce_ops_test.py (static + 2-rank threaded RoCE lockstep + TP=1 zero-overhead)")
    sys.exit(0)

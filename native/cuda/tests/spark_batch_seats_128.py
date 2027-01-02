#!/usr/bin/env python3
"""CPU regression test for batch-seats-over-64 in spark_engine_abi_v2.cpp.

Links directly against spark_engine_abi_v2.cpp with minimal C mocks for spark_engine.h
(reporting max_batch_slots=128) and verifies that be_engine_v2_decode_batch_v2 and
be_engine_v2_decode_batch_sampled_v2 handle slots >= 64 without uint64_t shift UB:
  1. Slots 0 and 64 together succeed (fails with BE_ERR_INVALID_ARG when 1ULL << 64 wraps).
  2. Slots 0, 63, 64, 127 together succeed and forward exact slot_idx values.
  3. Full 128-slot batch (0..127) succeeds in one call.
  4. Duplicate slot 64 and duplicate slot 127 are rejected with BE_ERR_INVALID_ARG.
"""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[3]
CUDA = REPO / "native" / "cuda"
SPARK = CUDA / "spark"

HARNESS = r'''
#include "bloodengine_abi.h"
#include "bloodengine_engine_abi.h"
#include "spark_engine.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct be_engine {
    be_engine_opts_t opts{};
    be_engine_info_t info{};
};

static std::vector<uint32_t> g_seen_async_slots;
static std::vector<uint32_t> g_seen_sampled_slots;

extern "C" {

int32_t be_engine_load(const be_engine_opts_t *opts, be_engine_t **out_eng, be_engine_info_t *out_info) {
    if (!opts || !out_eng) return BE_ERR_INVALID_ARG;
    auto *e = new be_engine();
    e->opts = *opts;
    std::snprintf(e->info.arch_name, sizeof(e->info.arch_name), "qwen3");
    std::snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "BF16");
    e->info.num_layers = 2u;
    e->info.hidden_size = 64u;
    e->info.intermediate_size = 128u;
    e->info.num_q_heads = 2u;
    e->info.num_kv_heads = 2u;
    e->info.head_dim = 32u;
    e->info.vocab_size = 256u;
    e->info.kv_bytes = 4096ULL;
    if (out_info) *out_info = e->info;
    *out_eng = e;
    return BE_OK;
}
void be_engine_free(be_engine_t *eng) { delete eng; }
int32_t be_engine_reset_state(be_engine_t *) { return BE_OK; }
uint32_t be_engine_max_batch_slots(const be_engine_t *eng) { return eng ? eng->opts.max_batch_size : 0u; }
uint64_t be_engine_slot_kv_bytes_for_tokens(const be_engine_t *, uint32_t seq_len) { return uint64_t(seq_len) * 64ULL; }
int32_t be_engine_reset_slot_state(be_engine_t *, uint32_t) { return BE_OK; }
void be_engine_set_cancel_callback(be_engine_t *, be_cancel_cb_t, void *) {}
void be_engine_drain_prefix_flusher(be_engine_t *) {}
void be_engine_set_exact_prefill_parity(be_engine_t *, uint32_t) {}

int32_t be_engine_forward_logits(be_engine_t *, const int32_t *, uint32_t, uint32_t, float *out) {
    if (out) std::memset(out, 0, 256u * sizeof(float));
    return BE_OK;
}
int32_t be_engine_forward_logits_slot(be_engine_t *, uint32_t, const int32_t *, uint32_t, uint32_t, float *out, uint32_t cap, uint32_t *out_v) {
    if (out && cap >= 256u) std::memset(out, 0, 256u * sizeof(float));
    if (out_v) *out_v = 256u;
    return BE_OK;
}
int32_t be_engine_save_kv_ssd(be_engine_t *, const char *, uint32_t, double *) { return BE_OK; }
int32_t be_engine_load_kv_ssd(be_engine_t *, const char *, uint32_t *, double *) { return BE_ERR_UNAVAILABLE; }
int32_t be_engine_prefill_greedy(be_engine_t *, const int32_t *, uint32_t, uint32_t, uint32_t, int32_t *out_tok, double *) {
    if (out_tok) *out_tok = 7;
    return BE_OK;
}
int32_t be_engine_decode_step_greedy(be_engine_t *, int32_t cur, uint32_t, uint32_t, uint32_t, int32_t *out, uint32_t *cnt, uint32_t *d, uint32_t *a) {
    if (out) out[0] = (cur + 1) % 256;
    if (cnt) *cnt = 1u;
    if (d) *d = 0u;
    if (a) *a = 0u;
    return BE_OK;
}
int32_t be_engine_prefill_sampled_slot(
    be_engine_t *, uint32_t slot_idx, const int32_t *, uint32_t, uint32_t, uint32_t, uint32_t,
    const int32_t *, uint32_t, const be_sampling_desc_v2_t *, int32_t *out_tok, double *ms, uint64_t *wb)
{
    if (out_tok) *out_tok = static_cast<int32_t>((slot_idx + 11u) % 256u);
    if (ms) *ms = 0.1;
    if (wb) *wb = 0ULL;
    return BE_OK;
}
int32_t be_engine_decode_sampled_slot(
    be_engine_t *, uint32_t, int32_t cur, uint32_t, uint32_t, uint32_t,
    const be_sampling_desc_v2_t *, const int32_t *, uint32_t,
    int32_t *out, uint32_t *cnt, uint32_t *d, uint32_t *a)
{
    if (out) out[0] = (cur + 1) % 256;
    if (cnt) *cnt = 1u;
    if (d) *d = 0u;
    if (a) *a = 0u;
    return BE_OK;
}
int32_t be_engine_match_and_restore_prefix_slot(be_engine_t *, uint32_t, const int32_t *, uint32_t, const char *, uint32_t *r, uint64_t *b, double *ms) {
    if (r) *r = 0u;
    if (b) *b = 0ULL;
    if (ms) *ms = 0.0;
    return BE_OK;
}
int32_t be_engine_save_prefix_verified_slot(be_engine_t *, uint32_t, const int32_t *, uint32_t, uint32_t, const char *, uint64_t *b, double *ms) {
    if (b) *b = 0ULL;
    if (ms) *ms = 0.0;
    return BE_OK;
}
int32_t be_engine_step_multi_slot_async(
    be_engine_t *, const be_spark_batch_slot_req_t *reqs, uint32_t num_reqs,
    void *, int32_t *out_tokens, float *)
{
    g_seen_async_slots.clear();
    for (uint32_t i = 0u; i < num_reqs; ++i) {
        g_seen_async_slots.push_back(reqs[i].slot_idx);
        out_tokens[i] = static_cast<int32_t>((reqs[i].slot_idx + 100u) % 256u);
    }
    return BE_OK;
}
int32_t be_engine_step_multi_slot_sampled(
    be_engine_t *, const be_spark_batch_sampled_slot_t *slots, uint32_t num_slots, int32_t *out_tokens)
{
    g_seen_sampled_slots.clear();
    for (uint32_t i = 0u; i < num_slots; ++i) {
        g_seen_sampled_slots.push_back(slots[i].slot_idx);
        out_tokens[i] = static_cast<int32_t>((slots[i].slot_idx + 120u) % 256u);
    }
    return BE_OK;
}
int32_t be_engine_get_strata_telemetry(const be_engine_t *, be_strata_telemetry_v2_t *out) {
    if (out) std::memset(out, 0, sizeof(*out));
    return BE_OK;
}
int32_t be_engine_get_device_info(uint32_t, be_device_info_t *out) {
    if (out) std::memset(out, 0, sizeof(*out));
    return BE_OK;
}
int32_t be_engine_get_prefix_cache_telemetry(const be_engine_t *, uint64_t *a, uint64_t *b, uint64_t *c, uint64_t *d) {
    if (a) *a = 0;
    if (b) *b = 0;
    if (c) *c = 0;
    if (d) *d = 0;
    return BE_OK;
}
int32_t be_engine_get_sampling_telemetry(const be_engine_t *, uint64_t *a, uint64_t *b) {
    if (a) *a = 0;
    if (b) *b = 0;
    return BE_OK;
}
int32_t be_engine_get_last_top_logprobs(const be_engine_t *, be_token_logprob_v2_t *, uint32_t, uint32_t *n) {
    if (n) *n = 0u;
    return BE_OK;
}
int32_t be_engine_get_last_step_stats(const be_engine_t *, double *a, double *b, uint64_t *c) {
    if (a) *a = 0;
    if (b) *b = 0;
    if (c) *c = 0;
    return BE_OK;
}
int32_t be_engine_has_native_spec(const be_engine_t *) { return 0; }
int32_t be_engine_slots_share_pass(const be_engine_t *) { return 1; }

} /* extern "C" */

int main() {
    const char *mdir = "/tmp/mock_128";
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = 512u;
    cfg.max_batch = 128u;
    cfg.kv_mode = BE_KV_MODE_FP8;
    cfg.prefix_cache_mode = BE_PREFIX_CACHE_OFF;
    cfg.spec_mode = BE_SPEC_MODE_OFF;
    cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mdir));

    be_engine_v2_t *eng = nullptr;
    int32_t rc = be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &eng);
    assert(rc == BE_OK && eng != nullptr);
    assert(be_engine_v2_batch_slots(eng) == 128u);

    /* Allocate all 128 sessions (session_id = 1..128 -> slot_idx = 0..127). */
    const int32_t prompt[3] = {1, 2, 3};
    std::vector<int32_t> last_tok(128u, 0);
    for (uint32_t i = 0u; i < 128u; ++i) {
        BeSampleParams sp{};
        sp.session_id = uint64_t(i + 1u);
        sp.temperature = 0.0f;
        int32_t first = -1;
        be_session_step_out_v2_t st{};
        rc = be_engine_v2_prefill_ids(eng, sp.session_id, prompt, 3u, &first, &st);
        if (rc != BE_OK) {
            std::fprintf(stderr, "FAIL prefill session %u rc=%d\n", i + 1u, rc);
            return 1;
        }
        last_tok[i] = first;
    }

    /* 1. Greedy batch with slots 0 and 64 together (triggers 1ULL << 64 wrap bug on main). */
    {
        const uint64_t sids[2] = {1ULL, 65ULL};
        const int32_t lts[2] = {last_tok[0], last_tok[64]};
        int32_t out[2] = {-1, -1};
        be_session_step_out_v2_t st{};
        rc = be_engine_v2_decode_batch_v2(eng, 2u, sids, lts, out, &st);
        if (rc != BE_OK) {
            std::fprintf(stderr, "FAIL decode_batch_v2 [slot 0, slot 64] rc=%d (expected BE_OK)\n", rc);
            return 2;
        }
        assert(g_seen_async_slots.size() == 2u && g_seen_async_slots[0] == 0u && g_seen_async_slots[1] == 64u);
    }

    /* 2. Greedy batch with slots 0, 63, 64, 127 together. */
    {
        const uint64_t sids[4] = {1ULL, 64ULL, 65ULL, 128ULL};
        const int32_t lts[4] = {last_tok[0], last_tok[63], last_tok[64], last_tok[127]};
        int32_t out[4]{};
        be_session_step_out_v2_t st{};
        rc = be_engine_v2_decode_batch_v2(eng, 4u, sids, lts, out, &st);
        if (rc != BE_OK) {
            std::fprintf(stderr, "FAIL decode_batch_v2 [0,63,64,127] rc=%d\n", rc);
            return 3;
        }
        assert(g_seen_async_slots == std::vector<uint32_t>({0u, 63u, 64u, 127u}));
    }

    /* 3. Duplicate slot 64 and duplicate slot 127 must still be rejected. */
    {
        const uint64_t dup64[2] = {65ULL, 65ULL};
        const uint64_t dup127[2] = {128ULL, 128ULL};
        const int32_t lts[2] = {1, 1};
        int32_t out[2]{};
        assert(be_engine_v2_decode_batch_v2(eng, 2u, dup64, lts, out, nullptr) == BE_ERR_INVALID_ARG);
        assert(be_engine_v2_decode_batch_v2(eng, 2u, dup127, lts, out, nullptr) == BE_ERR_INVALID_ARG);
    }

    /* 4. Sampled batch with slots 0 and 64, slots 0/63/64/127, duplicates, and all 128 slots. */
    {
        const uint64_t sids[2] = {1ULL, 65ULL};
        const int32_t lts[2] = {last_tok[0], last_tok[64]};
        BeSampleParams sps[2]{};
        sps[0].session_id = 1ULL; sps[0].temperature = 0.7f; sps[0].top_p = 0.9f; sps[0].rng_seed = 1u;
        sps[1].session_id = 65ULL; sps[1].temperature = 0.7f; sps[1].top_p = 0.9f; sps[1].rng_seed = 2u;
        int32_t out[2]{};
        rc = be_engine_v2_decode_batch_sampled_v2(eng, 2u, sids, lts, sps, out, nullptr);
        if (rc != BE_OK) {
            std::fprintf(stderr, "FAIL decode_batch_sampled_v2 [slot 0, slot 64] rc=%d (expected BE_OK)\n", rc);
            return 4;
        }
        assert(g_seen_sampled_slots == std::vector<uint32_t>({0u, 64u}));

        const uint64_t dup64[2] = {65ULL, 65ULL};
        const uint64_t dup127[2] = {128ULL, 128ULL};
        sps[0].session_id = 65ULL; sps[1].session_id = 65ULL;
        assert(be_engine_v2_decode_batch_sampled_v2(eng, 2u, dup64, lts, sps, out, nullptr) == BE_ERR_INVALID_ARG);
        sps[0].session_id = 128ULL; sps[1].session_id = 128ULL;
        assert(be_engine_v2_decode_batch_sampled_v2(eng, 2u, dup127, lts, sps, out, nullptr) == BE_ERR_INVALID_ARG);
    }

    /* 5. All 128 seats simultaneously in one decode_batch_v2 and one decode_batch_sampled_v2 call. */
    {
        std::vector<uint64_t> sids(128u);
        std::vector<BeSampleParams> sps(128u);
        std::vector<int32_t> out(128u, -1);
        for (uint32_t i = 0u; i < 128u; ++i) {
            sids[i] = uint64_t(i + 1u);
            sps[i].session_id = sids[i];
            sps[i].temperature = 0.7f;
            sps[i].top_p = 0.9f;
            sps[i].rng_seed = uint64_t(i + 1u);
        }
        rc = be_engine_v2_decode_batch_v2(eng, 128u, sids.data(), last_tok.data(), out.data(), nullptr);
        if (rc != BE_OK || g_seen_async_slots.size() != 128u) {
            std::fprintf(stderr, "FAIL decode_batch_v2 128 seats rc=%d\n", rc);
            return 5;
        }
        rc = be_engine_v2_decode_batch_sampled_v2(eng, 128u, sids.data(), last_tok.data(), sps.data(), out.data(), nullptr);
        if (rc != BE_OK || g_seen_sampled_slots.size() != 128u) {
            std::fprintf(stderr, "FAIL decode_batch_sampled_v2 128 seats rc=%d\n", rc);
            return 6;
        }
    }

    be_engine_v2_destroy(eng);
    std::printf("PASS spark_batch_seats_128: 128 seats (0..127) greedy + sampled + duplicate checks\n");
    return 0;
}
'''


def main():
    cuda_inc = Path(os.getenv("CUDA_HOME", "/usr/local/cuda-13.1")) / "include"
    if not cuda_inc.exists():
        cuda_inc = Path("/usr/local/cuda/include")
    includes = [
        SPARK,
        CUDA / "common",
        CUDA.parent / "common",
        CUDA.parent / "include",
        cuda_inc,
    ]
    with TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        harness = tmp_p / "harness.cpp"
        exe = tmp_p / "test_seats_128"
        harness.write_text(HARNESS)
        cmd = [
            "c++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-parameter",
            *[f"-I{d}" for d in includes],
            str(SPARK / "spark_engine_abi_v2.cpp"),
            str(harness),
            "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()

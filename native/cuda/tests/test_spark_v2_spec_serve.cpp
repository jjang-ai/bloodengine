/*
 * test_spark_v2_spec_serve.cpp — Host unit tests for Wave 16A CUDA-Graphed Greedy &
 * Native SpecDec Burst Ring Buffer in `spark_engine_abi_v2.cpp`.
 *
 * Links directly against `spark_engine_abi_v2.cpp` with deterministic `spark_engine.h` mocks
 * and verifies:
 *   1. Fast greedy prefill (`be_engine_prefill_greedy`) + SpecDec burst FIFO ordering across
 *      `max_out_tokens = 1, 3, 8, 16` with 0 GPU calls while draining buffered tokens.
 *   2. `top_k == 1` routing to greedy path (0 `be_engine_forward_logits` calls).
 *   3. `T == 0` <-> `T > 0` handoff on step 0 and mid-stream (pure-attention resync vs
 *      recurrent-arch rewind protection).
 *   4. Early stop (`emitted_pos < kv_pos`) safety on `be_engine_v2_save_prefix_ssd`,
 *      `be_engine_v2_load_prefix_ssd` (exact & partial prefix hits), and `be_engine_v2_reset_session`.
 *   5. `BE_SPEC_MODE_OFF` M=1 graphed AR fallback (`enable_spec == 0`, `max_burst == 1`).
 *   6. Odd/unaligned context sizes (`1`, `137`, `317`, `1025`, `4097`) and `max_seq_len` boundary.
 *   7. Exact `specdec_accepted` slicing (`0 <= specdec_accepted <= emitted_count`, exact sum).
 */
#include "bloodengine_abi.h"
#include "bloodengine_engine_abi.h"
#include "spark_engine.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct be_engine {
    be_engine_opts_t opts{};
    be_engine_info_t info{};
    uint32_t saved_kv_len = 0u;
    std::string saved_kv_path;
    std::vector<uint8_t> retry_storage;
};

namespace {

struct MockState {
    std::string arch_name = "muse_glimmer";
    uint32_t vocab_size = 256u;

    uint32_t reset_calls = 0u;
    uint32_t prefill_greedy_calls = 0u;
    uint32_t decode_greedy_calls = 0u;
    uint32_t forward_logits_calls = 0u;
    uint32_t save_kv_calls = 0u;
    uint32_t load_kv_calls = 0u;

    uint32_t last_prefill_seq_len = 0u;
    uint32_t last_prefill_start_pos = 0u;
    uint32_t last_prefill_enable_spec = 0u;

    int32_t  last_decode_cur_token = -1;
    uint32_t last_decode_pos = 0u;
    uint32_t last_decode_enable_spec = 0u;
    uint32_t last_decode_max_burst = 0u;

    uint32_t last_forward_logits_pos = 0u;
    int32_t  last_forward_logits_tok = -1;

    uint32_t last_save_seq_len = 0u;
    uint32_t stored_prefix_len = 0u;

    /* Scripted burst responses (drafted, accepted) for SpecDec greedy steps */
    uint32_t script_drafted = 12u;
    uint32_t script_accepted = 10u; /* emits accepted + 1 = 11 tokens */
    bool     fail_save_recurrent = false;
    bool     verified_pool = false;
    uint32_t matched_prefix = 0u;
    uint32_t batch_slots = 1u;
    uint32_t retry_allocations = 0u;
    bool     fail_retry_restore = false;
    uint32_t retry_pos = 0u;

    void reset_counters() {
        reset_calls = 0u;
        prefill_greedy_calls = 0u;
        decode_greedy_calls = 0u;
        forward_logits_calls = 0u;
        save_kv_calls = 0u;
        load_kv_calls = 0u;
        last_prefill_seq_len = 0u;
        last_prefill_start_pos = 0u;
        last_prefill_enable_spec = 0u;
        last_decode_cur_token = -1;
        last_decode_pos = 0u;
        last_decode_enable_spec = 0u;
        last_decode_max_burst = 0u;
        last_forward_logits_pos = 0u;
        last_forward_logits_tok = -1;
        last_save_seq_len = 0u;
    }

    int32_t det_next_tok(int32_t prev_tok, uint32_t pos) const {
        return static_cast<int32_t>((static_cast<uint32_t>(prev_tok) * 7u + pos * 13u + 5u) % vocab_size);
    }
};

MockState g_mock;

} /* namespace */

extern "C" {

uint32_t be_engine_context_tokens(const be_engine_t *eng) { return eng->opts.max_seq_len; }
int32_t be_engine_load(const be_engine_opts_t *opts, be_engine_t **out_eng, be_engine_info_t *out_info) {
    if (!opts || !out_eng) return BE_ERR_INVALID_ARG;
    be_engine *e = new be_engine();
    e->opts = *opts;
    if (e->opts.max_seq_len == 0u) e->opts.max_seq_len = 9000u; /* what the engine picks itself */
    std::snprintf(e->info.arch_name, sizeof(e->info.arch_name), "%s", g_mock.arch_name.c_str());
    std::snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "JANG_4M");
    e->info.num_layers = 4u;
    e->info.hidden_size = 128u;
    e->info.intermediate_size = 256u;
    e->info.num_q_heads = 4u;
    e->info.num_kv_heads = 2u;
    e->info.head_dim = 32u;
    e->info.vocab_size = g_mock.vocab_size;
    e->info.kv_bytes = 65536ULL;
    if (out_info) *out_info = e->info;
    *out_eng = e;
    return BE_OK;
}

void be_engine_free(be_engine_t *eng) {
    delete eng;
}

int32_t be_engine_reset_state(be_engine_t *eng) {
    if (!eng) return BE_ERR_INVALID_ARG;
    g_mock.reset_calls++;
    g_mock.retry_pos = 0u;
    return BE_OK;
}

uint32_t be_engine_has_verified_prefix_pool(const be_engine_t *) {
    return g_mock.verified_pool;
}

uint32_t be_engine_max_batch_slots(const be_engine_t *) {
    return g_mock.batch_slots;
}

int32_t be_engine_peek_prefix_key_tokens(be_engine_t *, const char *, uint32_t *found) {
    *found = g_mock.matched_prefix;
    return *found ? BE_OK : BE_ERR_UNAVAILABLE;
}

int32_t be_engine_match_and_restore_prefix_slot(
    be_engine_t *, uint32_t, const int32_t *, uint32_t n, const char *,
    uint32_t *restored, uint64_t *bytes, double *ms) {
    assert(g_mock.matched_prefix < n);
    *restored = g_mock.retry_pos = g_mock.matched_prefix;
    *bytes = 0;
    *ms = 0;
    return BE_OK;
}

// Model the two different boundaries and force eviction in a 1 MiB cache.
size_t be_engine_retry_bytes(const be_engine_t *e, uint32_t n, bool opening) {
    if (n > e->opts.max_seq_len) return 0u;
    if (n == 1025u && !opening) return 1100u * 1024u;
    if (n == 318u && opening) return 700u * 1024u;
    return opening ? sizeof(n) : 400u * 1024u;
}

uint8_t *be_engine_retry_storage(be_engine_t *e, size_t bytes) {
    ++g_mock.retry_allocations;
    e->retry_storage.resize(bytes);
    return e->retry_storage.data();
}

int32_t be_engine_copy_retry(be_engine_t *e, uint32_t n, bool opening,
                             uint8_t *data, size_t bytes, bool restore) {
    assert(bytes == be_engine_retry_bytes(e, n, opening));
    if (restore) {
        if (opening) assert(g_mock.retry_pos == n - 1u);
        if (g_mock.fail_retry_restore) {
            g_mock.retry_pos = UINT32_MAX;
            return BE_ERR_IO_FAILED;
        }
        std::memcpy(&g_mock.retry_pos, data, sizeof(n));
        assert(g_mock.retry_pos == n);
    } else {
        assert(g_mock.retry_pos == n);
        std::memcpy(data, &n, sizeof(n));
    }
    return BE_OK;
}

int32_t be_engine_forward_logits(
    be_engine_t *eng, const int32_t *token_ids, uint32_t seq_len, uint32_t start_pos,
    float *out_logits_f32)
{
    if (!eng || !token_ids || seq_len == 0u || !out_logits_f32) return BE_ERR_INVALID_ARG;
    g_mock.forward_logits_calls++;
    g_mock.last_forward_logits_pos = start_pos;
    g_mock.last_forward_logits_tok = token_ids[seq_len - 1u];
    const int32_t peak = g_mock.det_next_tok(token_ids[seq_len - 1u], start_pos + seq_len - 1u);
    for (uint32_t v = 0u; v < eng->info.vocab_size; ++v) {
        out_logits_f32[v] = (static_cast<int32_t>(v) == peak) ? 8.0f : -2.0f + 0.01f * static_cast<float>(v & 15u);
    }
    return BE_OK;
}

int32_t be_engine_save_kv_ssd(be_engine_t *eng, const char *path, uint32_t seq_len, double *out_ms) {
    if (!eng || !path || seq_len == 0u) return BE_ERR_INVALID_ARG;
    g_mock.save_kv_calls++;
    g_mock.last_save_seq_len = seq_len;
    if (g_mock.fail_save_recurrent) return BE_ERR_UNAVAILABLE;
    g_mock.stored_prefix_len = seq_len;
    eng->saved_kv_len = seq_len;
    eng->saved_kv_path = path;
    if (FILE *fp = std::fopen(path, "wb")) {
        const char dummy[64] = "BEK3_TEST_PREFIX";
        std::fwrite(dummy, 1, sizeof(dummy), fp);
        std::fclose(fp);
    }
    if (out_ms) *out_ms = 0.25;
    return BE_OK;
}

int32_t be_engine_load_kv_ssd(be_engine_t *eng, const char *path, uint32_t *out_seq_len, double *out_ms) {
    if (!eng || !path || !out_seq_len) return BE_ERR_INVALID_ARG;
    g_mock.load_kv_calls++;
    if (g_mock.stored_prefix_len == 0u) return BE_ERR_IO_FAILED;
    *out_seq_len = g_mock.stored_prefix_len;
    if (out_ms) *out_ms = 0.15;
    return BE_OK;
}

int32_t be_engine_prefill_greedy(
    be_engine_t *eng,
    const int32_t *token_ids,
    uint32_t seq_len,
    uint32_t start_pos,
    uint32_t enable_spec,
    int32_t *out_first_token,
    double *out_prefill_ms)
{
    if (!eng || !token_ids || seq_len == 0u || !out_first_token ||
        start_pos >= eng->opts.max_seq_len || seq_len > eng->opts.max_seq_len - start_pos) {
        return BE_ERR_INVALID_ARG;
    }
    g_mock.prefill_greedy_calls++;
    g_mock.retry_pos = start_pos + seq_len;
    g_mock.last_prefill_seq_len = seq_len;
    g_mock.last_prefill_start_pos = start_pos;
    g_mock.last_prefill_enable_spec = enable_spec;
    *out_first_token = g_mock.det_next_tok(token_ids[seq_len - 1u], start_pos + seq_len - 1u);
    if (out_prefill_ms) *out_prefill_ms = 1.25;
    return BE_OK;
}

int32_t be_engine_decode_step_greedy(
    be_engine_t *eng,
    int32_t cur_token,
    uint32_t pos,
    uint32_t enable_spec,
    uint32_t max_burst,
    int32_t *out_tokens,
    uint32_t *out_count,
    uint32_t *out_drafted,
    uint32_t *out_accepted)
{
    if (out_count) *out_count = 0u;
    if (out_drafted) *out_drafted = 0u;
    if (out_accepted) *out_accepted = 0u;
    if (!eng || !out_tokens || !out_count || max_burst == 0u || pos >= eng->opts.max_seq_len) {
        return BE_ERR_INVALID_ARG;
    }
    g_mock.decode_greedy_calls++;
    g_mock.retry_pos = pos + 1u;
    g_mock.last_decode_cur_token = cur_token;
    g_mock.last_decode_pos = pos;
    g_mock.last_decode_enable_spec = enable_spec;
    g_mock.last_decode_max_burst = max_burst;

    uint32_t emit = 1u;
    uint32_t drafted = 0u;
    uint32_t accepted = 0u;
    if (enable_spec != 0u && max_burst >= 2u && pos + 2u < eng->opts.max_seq_len) {
        const uint32_t cap = std::min<uint32_t>(max_burst, eng->opts.max_seq_len - 1u - pos);
        if (cap >= 2u) {
            accepted = std::min<uint32_t>(g_mock.script_accepted, cap - 1u);
            drafted = std::max<uint32_t>(accepted, std::min<uint32_t>(g_mock.script_drafted, cap - 1u));
            emit = accepted + 1u;
        }
    }

    int32_t prev = cur_token;
    for (uint32_t i = 0u; i < emit; ++i) {
        const int32_t nxt = g_mock.det_next_tok(prev, pos + i);
        out_tokens[i] = nxt;
        prev = nxt;
    }
    *out_count = emit;
    if (out_drafted) *out_drafted = drafted;
    if (out_accepted) *out_accepted = accepted;
    return BE_OK;
}

} /* extern "C" */

static be_engine_v2_t *make_engine(const char *arch, uint32_t max_ctx, uint32_t spec_mode,
                                   uint32_t ram_mb = 0u, uint32_t flags = 0u) {
    g_mock.arch_name = arch;
    g_mock.reset_counters();
    g_mock.stored_prefix_len = 0u;
    g_mock.fail_save_recurrent = false;

    const std::string model_dir = "/tmp/mock_model";
    const std::string pfx_dir = "/tmp";
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = max_ctx;
    cfg.max_batch = 1u;
    cfg.kv_mode = BE_KV_MODE_FP8;
    cfg.expert_offload_mode = BE_EXPERT_OFFLOAD_AUTO;
    cfg.prefix_cache_mode = BE_PREFIX_CACHE_SSD;
    cfg.engram_mode = BE_ENGRAM_MODE_OFF;
    cfg.ple_mode = BE_PLE_MODE_AUTO;
    cfg.spec_mode = spec_mode;
    cfg.ram_cache_mb = ram_mb;
    cfg.flags = flags;
    cfg.draft_k = 0u;
    cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(model_dir.c_str()));
    cfg.prefix_cache_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pfx_dir.c_str()));

    be_engine_v2_t *eng = nullptr;
    assert(be_engine_v2_create_configured(BE_BACKEND_CUDA_SPARK, &cfg, &eng) == BE_OK);
    assert(eng != nullptr);
    return eng;
}

static void test_burst_fifo_and_accounting() {
    be_engine_v2_t *eng = make_engine("muse_glimmer", 8192u, BE_SPEC_MODE_DFLASH2);
    assert(be_engine_v2_batch_slots(eng) == 1u && be_engine_v2_batch_slots(nullptr) == 0u);
    g_mock.script_drafted = 12u;
    g_mock.script_accepted = 10u; /* 11 tokens per SpecDec burst */

    /* Odd/unaligned prompt length 137 */
    std::vector<int32_t> prompt(137u);
    for (uint32_t i = 0u; i < 137u; ++i) prompt[i] = static_cast<int32_t>((i * 5u + 3u) % 256u);

    /* Compute ground-truth autoregressive token sequence from prompt */
    int32_t expected_first = g_mock.det_next_tok(prompt.back(), 136u);
    std::vector<int32_t> expected_seq;
    {
        int32_t cur = expected_first;
        for (uint32_t step = 0u; step < 30u; ++step) {
            cur = g_mock.det_next_tok(cur, 137u + step);
            expected_seq.push_back(cur);
        }
    }

    /* Verify exact FIFO token equality and GPU call reduction across max_out = 1, 3, 8, 16 */
    for (uint32_t max_out : { 1u, 3u, 8u, 16u }) {
        g_mock.reset_counters();
        int32_t first_tok = -1;
        be_session_step_out_v2_t pf_st{};
        assert(be_engine_v2_prefill_ids(eng, 100u + max_out, prompt.data(), 137u, &first_tok, &pf_st) == BE_OK);
        assert(first_tok == expected_first);
        assert(g_mock.prefill_greedy_calls == 1u);
        assert(g_mock.last_prefill_enable_spec == 1u);
        assert(g_mock.forward_logits_calls == 0u);
        assert(pf_st.total_tokens_in_ctx == 137u);

        std::vector<int32_t> got;
        int32_t last_tok = first_tok;
        uint32_t total_acc = 0u;
        int32_t buf[32]{};
        while (got.size() < 22u) { /* exact 2 bursts of 11 tokens = 22 tokens */
            const uint32_t req = std::min<uint32_t>(max_out, static_cast<uint32_t>(22u - got.size()));
            be_session_step_out_v2_t st{};
            assert(be_engine_v2_decode_next(eng, 100u + max_out, last_tok, 0.0f, 1.0f, 0u, 42ULL, buf, req, &st) == BE_OK);
            assert(st.emitted_count >= 1u && st.emitted_count <= req);
            assert(st.specdec_accepted <= st.emitted_count);
            total_acc += st.specdec_accepted;
            for (uint32_t i = 0u; i < st.emitted_count; ++i) {
                got.push_back(buf[i]);
                last_tok = buf[i];
            }
            assert(st.total_tokens_in_ctx == 137u + got.size());
        }
        assert(got.size() == 22u);
        for (size_t i = 0u; i < 22u; ++i) assert(got[i] == expected_seq[i]);
        /* 22 tokens / 11 per burst = EXACTLY 2 GPU SpecDec calls regardless of max_out (even max_out=1)! */
        assert(g_mock.decode_greedy_calls == 2u);
        assert(g_mock.forward_logits_calls == 0u);
        /* 2 bursts * 10 accepted = EXACTLY 20 accepted draft tokens reported! */
        assert(total_acc == 20u);
    }

    /* Also test top_k == 1 with temperature > 0 routes to greedy path */
    {
        g_mock.reset_counters();
        int32_t first_tok = -1;
        assert(be_engine_v2_prefill_ids(eng, 200u, prompt.data(), 137u, &first_tok, nullptr) == BE_OK);
        int32_t buf[8]{};
        be_session_step_out_v2_t st{};
        assert(be_engine_v2_decode_next(eng, 200u, first_tok, 0.85f, 0.95f, 1u, 99ULL, buf, 8u, &st) == BE_OK);
        assert(g_mock.decode_greedy_calls == 1u);
        assert(g_mock.forward_logits_calls == 0u);
        assert(st.emitted_count == 8u);
        assert(st.specdec_accepted == 8u);
    }

    be_engine_v2_destroy(eng);
    std::printf("[PASS] test_burst_fifo_and_accounting\n");
}

static void test_temperature_handoff_and_recurrent_safety() {
    /* 1. Pure-attention model: T > 0 on step 0, then back to T == 0, AND mid-stream T == 0 -> T > 0 */
    {
        be_engine_v2_t *eng = make_engine("muse_glimmer", 2048u, BE_SPEC_MODE_AUTO);
        g_mock.script_drafted = 10u;
        g_mock.script_accepted = 9u; /* 10-token burst */
        int32_t prompt[17];
        for (int i = 0; i < 17; ++i) prompt[i] = i + 1;

        /* 1a: Step 0 immediately T > 0 after greedy prefill */
        int32_t first_tok = -1;
        assert(be_engine_v2_prefill_ids(eng, 1u, prompt, 17u, &first_tok, nullptr) == BE_OK);
        int32_t out[8]{};
        be_session_step_out_v2_t st{};
        assert(be_engine_v2_decode_next(eng, 1u, first_tok, 0.7f, 0.9f, 40u, 77ULL, out, 8u, &st) == BE_OK);
        assert(g_mock.forward_logits_calls == 1u);
        assert(g_mock.last_forward_logits_pos == 17u);
        assert(g_mock.last_forward_logits_tok == first_tok);
        assert(st.emitted_count == 1u && st.specdec_accepted == 0u && st.total_tokens_in_ctx == 18u);

        /* Switch back to T == 0 after T > 0: drafter taps out of sync -> must call decode_step_greedy with enable_spec=0, max_burst=1! */
        assert(be_engine_v2_decode_next(eng, 1u, out[0], 0.0f, 1.0f, 0u, 78ULL, out, 8u, &st) == BE_OK);
        assert(g_mock.decode_greedy_calls == 1u);
        assert(g_mock.last_decode_enable_spec == 0u);
        assert(g_mock.last_decode_max_burst == 1u);
        assert(g_mock.last_decode_pos == 18u);
        assert(st.emitted_count == 1u && st.total_tokens_in_ctx == 19u);

        /* 1b: Mid-stream T == 0 (burst has unconsumed lookahead) -> T > 0 on pure-attention model */
        g_mock.reset_counters();
        assert(be_engine_v2_prefill_ids(eng, 2u, prompt, 17u, &first_tok, nullptr) == BE_OK);
        /* Pop only 4 of the 10-token burst -> emitted_pos = 21, kv_pos = 27 (6 unconsumed) */
        assert(be_engine_v2_decode_next(eng, 2u, first_tok, 0.0f, 1.0f, 0u, 1ULL, out, 4u, &st) == BE_OK);
        assert(st.emitted_count == 4u && st.total_tokens_in_ctx == 21u);
        /* Switch to T > 0 -> must rewind to emitted_pos = 21 (NOT 27!) and run forward_logits! */
        const int32_t tok_at_21 = out[3];
        assert(be_engine_v2_decode_next(eng, 2u, tok_at_21, 0.6f, 0.95f, 0u, 2ULL, out, 4u, &st) == BE_OK);
        assert(g_mock.forward_logits_calls == 1u);
        assert(g_mock.last_forward_logits_pos == 21u);
        assert(st.emitted_count == 1u && st.total_tokens_in_ctx == 22u);

        /* 1c: Mismatched last_token while burst has unconsumed lookahead -> rewinds cleanly on pure-attention */
        g_mock.reset_counters();
        assert(be_engine_v2_prefill_ids(eng, 3u, prompt, 17u, &first_tok, nullptr) == BE_OK);
        assert(be_engine_v2_decode_next(eng, 3u, first_tok, 0.0f, 1.0f, 0u, 1ULL, out, 3u, &st) == BE_OK);
        assert(st.total_tokens_in_ctx == 20u);
        const int32_t forced_tok = (out[2] + 1) % 256;
        assert(be_engine_v2_decode_next(eng, 3u, forced_tok, 0.0f, 1.0f, 0u, 2ULL, out, 3u, &st) == BE_OK);
        assert(g_mock.decode_greedy_calls == 2u);
        assert(g_mock.last_decode_pos == 20u);
        assert(g_mock.last_decode_enable_spec == 0u);
        assert(st.emitted_count == 1u && st.total_tokens_in_ctx == 21u);

        be_engine_v2_destroy(eng);
    }

    /* 2. Recurrent model ("qwen3_5"): mid-stream abandonment while kv_pos > emitted_pos must refuse rewind cleanly */
    {
        be_engine_v2_t *eng = make_engine("qwen3_5", 2048u, BE_SPEC_MODE_DFLASH2);
        g_mock.script_drafted = 10u;
        g_mock.script_accepted = 9u;
        int32_t prompt[17];
        for (int i = 0; i < 17; ++i) prompt[i] = i + 2;

        int32_t first_tok = -1;
        assert(be_engine_v2_prefill_ids(eng, 10u, prompt, 17u, &first_tok, nullptr) == BE_OK);
        int32_t out[8]{};
        be_session_step_out_v2_t st{};
        /* Pop 4 of 10 -> kv_pos = 27 > emitted_pos = 21 */
        assert(be_engine_v2_decode_next(eng, 10u, first_tok, 0.0f, 1.0f, 0u, 1ULL, out, 4u, &st) == BE_OK);
        assert(st.total_tokens_in_ctx == 21u);
        /* Continuing greedily drains remaining 6 tokens with 0 errors and 0 GPU calls! */
        assert(be_engine_v2_decode_next(eng, 10u, out[3], 0.0f, 1.0f, 0u, 2ULL, out, 2u, &st) == BE_OK);
        assert(st.emitted_count == 2u && st.total_tokens_in_ctx == 23u && g_mock.decode_greedy_calls == 1u);
        /* Now switching to T > 0 while 4 unconsumed tokens remain -> must refuse rewind (BE_ERR_INVALID_ARG) */
        assert(be_engine_v2_decode_next(eng, 10u, out[1], 0.8f, 0.9f, 40u, 3ULL, out, 4u, &st) == BE_ERR_INVALID_ARG);
        assert(st.status_code == BE_ERR_INVALID_ARG);
        /* Session stays blocked until reset_session / fresh prefill_ids */
        assert(be_engine_v2_decode_next(eng, 10u, out[1], 0.0f, 1.0f, 0u, 4ULL, out, 4u, &st) == BE_ERR_INVALID_ARG);
        assert(be_engine_v2_reset_session(eng, 10u) == BE_OK);
        assert(be_engine_v2_prefill_ids(eng, 11u, prompt, 17u, &first_tok, nullptr) == BE_OK);
        assert(be_engine_v2_decode_next(eng, 11u, first_tok, 0.0f, 1.0f, 0u, 5ULL, out, 4u, &st) == BE_OK);

        be_engine_v2_destroy(eng);
    }

    std::printf("[PASS] test_temperature_handoff_and_recurrent_safety\n");
}

static void test_early_stop_prefix_ssd_and_spec_off() {
    // A Qwen4 session has one live recurrent state. With one output left
    // the save position must agree with the last row consumed by the engine.
    {
        be_engine_v2_t *eng = make_engine("qwen4_moe", 4096u, BE_SPEC_MODE_MTP);
        g_mock.script_drafted = g_mock.script_accepted = 1u;
        std::vector<int32_t> prompt(143u, 7);
        int32_t first = -1, out[2]{};
        be_session_step_out_v2_t st{};
        assert(be_engine_v2_prefill_ids(eng, 49u, prompt.data(), 143u, &first, nullptr) == BE_OK);
        assert(be_engine_v2_decode_next(eng, 49u, first, 0.0f, 1.0f, 0u, 1ULL, out, 2u, &st) == BE_OK);
        assert(st.emitted_count == 2u);
        prompt.insert(prompt.end(), {first, out[0], out[1]});
        assert(be_engine_v2_decode_next(eng, 49u, out[1], 0.0f, 1.0f, 0u, 1ULL, out, 1u, &st) == BE_OK);
        assert(st.emitted_count == 1u);
        prompt.push_back(out[0]); // Last prediction has not been consumed.
        for (uint32_t len : {147u, 143u, 145u}) {
            assert(be_engine_v2_save_prefix_tokens_ssd(eng, 49u, prompt.data(), len, "q4-final", &st) == BE_ERR_INVALID_ARG);
            assert(st.status_code == BE_ERR_INVALID_ARG);
        }
        assert(be_engine_v2_save_prefix_tokens_ssd(eng, 49u, prompt.data(), 146u, "q4-final", &st) == BE_OK);
        assert(be_engine_v2_save_prefix_ssd(eng, 49u, "q4-final", &st) == BE_OK);
        assert(g_mock.last_save_seq_len == 146u && g_mock.last_decode_max_burst == 1u);
        be_engine_v2_destroy(eng);
    }
    /* 1. Early stop (kv_pos > emitted_pos) saves at emitted_pos, then restores exact & partial hits cleanly */
    {
        be_engine_v2_t *eng = make_engine("muse_glimmer", 8192u, BE_SPEC_MODE_DFLASH2);
        g_mock.script_drafted = 12u;
        g_mock.script_accepted = 11u; /* 12-token burst */

        std::vector<int32_t> prompt(317u);
        for (uint32_t i = 0u; i < 317u; ++i) prompt[i] = static_cast<int32_t>((i * 11u + 7u) % 256u);

        int32_t first_tok = -1;
        assert(be_engine_v2_prefill_ids(eng, 50u, prompt.data(), 317u, &first_tok, nullptr) == BE_OK);
        int32_t out[8]{};
        be_session_step_out_v2_t st{};
        /* Consume only 5 of 12 tokens -> emitted_pos = 322, kv_pos = 329 */
        assert(be_engine_v2_decode_next(eng, 50u, first_tok, 0.0f, 1.0f, 0u, 1ULL, out, 5u, &st) == BE_OK);
        assert(st.emitted_count == 5u && st.total_tokens_in_ctx == 322u);

        /* Save prefix SSD: MUST save 322 (emitted_pos), NEVER 329 (kv_pos)! */
        be_session_step_out_v2_t save_st{};
        assert(be_engine_v2_save_prefix_ssd(eng, 50u, "deadbeef_w16a", &save_st) == BE_OK);
        assert(g_mock.last_save_seq_len == 322u);
        assert(save_st.total_tokens_in_ctx == 322u);
        assert(be_engine_v2_reset_session(eng, 50u) == BE_OK);

        /* Load prefix SSD into new session 51 + exact-hit 1-token replay */
        uint32_t restored = 0u;
        assert(be_engine_v2_load_prefix_ssd(eng, 51u, "deadbeef_w16a", &restored, nullptr) == BE_OK);
        assert(restored == 322u);
        int32_t last_prompt_tok = 99;
        be_session_step_out_v2_t pf_st{};
        assert(be_engine_v2_prefill_ids(eng, 51u, &last_prompt_tok, 1u, &first_tok, &pf_st) == BE_OK);
        assert(g_mock.last_prefill_start_pos == 321u);
        assert(g_mock.last_prefill_seq_len == 1u);
        assert(pf_st.prefix_hit_tokens == 321u);
        assert(pf_st.total_tokens_in_ctx == 322u);

        /* Subsequent decode_next immediately runs SpecDec at pos = 322! */
        assert(be_engine_v2_decode_next(eng, 51u, first_tok, 0.0f, 1.0f, 0u, 2ULL, out, 8u, &st) == BE_OK);
        assert(g_mock.last_decode_pos == 322u);
        assert(g_mock.last_decode_enable_spec == 1u);
        assert(st.emitted_count == 8u && st.specdec_accepted == 8u);

        /* Load prefix SSD into session 52 + partial suffix (55 tokens) */
        assert(be_engine_v2_load_prefix_ssd(eng, 52u, "deadbeef_w16a", &restored, nullptr) == BE_OK);
        std::vector<int32_t> suffix(55u, 19);
        assert(be_engine_v2_prefill_ids(eng, 52u, suffix.data(), 55u, &first_tok, &pf_st) == BE_OK);
        assert(g_mock.last_prefill_start_pos == 322u);
        assert(g_mock.last_prefill_seq_len == 55u);
        assert(pf_st.prefix_hit_tokens == 322u);
        assert(pf_st.total_tokens_in_ctx == 377u);

        std::remove("/tmp/be_spark_v2_deadbeef_w16a.bekv");
        be_engine_v2_destroy(eng);
    }

    /* 2. BE_SPEC_MODE_OFF: greedy prefill + M=1 graphed AR (enable_spec=0, max_burst=1, 0 forward_logits) */
    {
        be_engine_v2_t *eng = make_engine("llama", 4120u, BE_SPEC_MODE_OFF);
        /* Odd/unaligned large prompt 4097 */
        std::vector<int32_t> prompt(4097u, 11);
        int32_t first_tok = -1;
        be_session_step_out_v2_t pf_st{};
        assert(be_engine_v2_prefill_ids(eng, 70u, prompt.data(), 4097u, &first_tok, &pf_st) == BE_OK);
        assert(g_mock.prefill_greedy_calls == 1u);
        assert(g_mock.last_prefill_enable_spec == 0u);
        assert(g_mock.forward_logits_calls == 0u);

        int32_t out[8]{};
        be_session_step_out_v2_t st{};
        assert(be_engine_v2_decode_next(eng, 70u, first_tok, 0.0f, 1.0f, 0u, 1ULL, out, 8u, &st) == BE_OK);
        assert(g_mock.decode_greedy_calls == 1u);
        assert(g_mock.last_decode_enable_spec == 0u);
        assert(g_mock.last_decode_max_burst == 1u);
        assert(g_mock.forward_logits_calls == 0u);
        assert(st.emitted_count == 1u && st.specdec_accepted == 0u && st.total_tokens_in_ctx == 4098u);

        be_engine_v2_destroy(eng);
    }

    /* No context named: the engine gets the 0 and picks it, and the server gets what it picked. */
    {
        be_engine_v2_t *eng = make_engine("muse_glimmer", 0u, BE_SPEC_MODE_DFLASH2);
        assert(be_engine_v2_context_tokens(eng) == 9000u);
        std::vector<int32_t> prompt(8500u, 1);
        int32_t first_tok = -1;
        assert(be_engine_v2_prefill_ids(eng, 79u, prompt.data(), 8500u, &first_tok, nullptr) == BE_OK);
        be_engine_v2_destroy(eng);
    }

    /* 3. Context limit boundary (max_context = 20): burst clamps cleanly and rejects at emitted_pos == max_seq_len */
    {
        be_engine_v2_t *eng = make_engine("muse_glimmer", 20u, BE_SPEC_MODE_DFLASH2);
        g_mock.script_drafted = 12u;
        g_mock.script_accepted = 10u;
        int32_t prompt[15];
        for (int i = 0; i < 15; ++i) prompt[i] = i + 1;
        int32_t first_tok = -1;
        assert(be_engine_v2_prefill_ids(eng, 80u, prompt, 15u, &first_tok, nullptr) == BE_OK);

        int32_t out[16]{};
        be_session_step_out_v2_t st{};
        /* ctx_rem = 5 -> req_burst = 5 -> mock emits at most 4 (pos + 2 < 20 -> cap = 4 -> acc = 3, emit = 4) -> pos = 19 */
        assert(be_engine_v2_decode_next(eng, 80u, first_tok, 0.0f, 1.0f, 0u, 1ULL, out, 16u, &st) == BE_OK);
        assert(g_mock.last_decode_max_burst == 5u);
        assert(st.total_tokens_in_ctx == 19u);
        /* Final slot at pos = 19 -> M=1 AR emits 1 token -> pos = 20 */
        assert(be_engine_v2_decode_next(eng, 80u, out[st.emitted_count - 1u], 0.0f, 1.0f, 0u, 2ULL, out, 16u, &st) == BE_OK);
        assert(st.emitted_count == 1u && st.total_tokens_in_ctx == 20u);
        /* Next call at pos == 20 must return BE_ERR_INVALID_ARG */
        assert(be_engine_v2_decode_next(eng, 80u, out[0], 0.0f, 1.0f, 0u, 3ULL, out, 16u, &st) == BE_ERR_INVALID_ARG);

        be_engine_v2_destroy(eng);
    }

    std::printf("[PASS] test_early_stop_prefix_ssd_and_spec_off\n");
}

static void test_exact_retry() {
    g_mock.verified_pool = true;
    auto *e = make_engine("mistral5", 4097u, BE_SPEC_MODE_OFF, 1u);
    uint64_t sid = 0u;
    int32_t t = -1;
    be_session_step_out_v2_t stats{};
    std::vector<int32_t> ids(137u, 0);
    auto prefill = [&](int32_t middle, bool hit) {
        ids[5] = middle;
        const uint32_t calls = g_mock.prefill_greedy_calls;
        assert(be_engine_v2_prefill_ids(e, ++sid, ids.data(), ids.size(), &t, &stats) == BE_OK);
        assert(t == g_mock.det_next_tok(ids.back(), ids.size() - 1u));
        assert(g_mock.prefill_greedy_calls == calls + !hit);
        assert(stats.prefix_hit_tokens == (hit ? ids.size() : 0u));
        assert(stats.total_tokens_in_ctx == ids.size() && g_mock.retry_pos == ids.size());
    };
    auto step = [&](int32_t input, uint32_t pos, bool hit) {
        const uint32_t calls = g_mock.decode_greedy_calls;
        assert(be_engine_v2_decode_next(e, sid, input, 0, 1, 0, 0, &t, 1u, &stats) == BE_OK);
        assert(g_mock.decode_greedy_calls == calls + !hit);
        assert(t == g_mock.det_next_tok(input, pos) && g_mock.retry_pos == pos + 1u);
        assert(stats.total_tokens_in_ctx == pos + 1u && stats.specdec_accepted == 0u);
    };
    prefill(1, false);
    step(t, 137u, false);
    step(t, 138u, false);
    assert(be_engine_v2_reset_session(e, sid) == BE_OK);
    prefill(2, false);
    prefill(1, true);
    step(t, 137u, true);
    step(t, 138u, false);
    // A verified restore lets the caller send just the 137-token suffix. It
    // happens to be an entire, cached prompt in its own right.
    std::vector<int32_t> whole(17u, 2);
    whole.insert(whole.end(), ids.begin(), ids.end());
    g_mock.matched_prefix = 17u;
    uint32_t restored = 0;
    assert(be_engine_v2_match_and_restore_prefix(e, ++sid, whole.data(), whole.size(),
                                                nullptr, &restored, &stats) == BE_OK);
    assert(restored == 17u);
    g_mock.matched_prefix = 0u;
    assert(be_engine_v2_prefill_ids(e, sid, ids.data(), ids.size(), &t, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 17u && stats.total_tokens_in_ctx == whole.size());
    assert(g_mock.last_prefill_start_pos == 17u && g_mock.last_prefill_seq_len == ids.size());
    step(t, whole.size(), false);
    prefill(3, false);  // Evict 2, keep 1.
    prefill(1, true);
    step(t ^ 1, 137u, false);
    prefill(1, true);
    step(t, 137u, true);
    prefill(2, false);
    assert(be_engine_v2_set_prefix_controls(e, 123u, 0u) == BE_OK);
    prefill(2, false);
    assert(be_engine_v2_set_prefix_controls(e, 0u, 1u) == BE_OK);
    prefill(2, false);
    assert(be_engine_v2_set_prefix_controls(e, 0u, 0u) == BE_OK);
    prefill(2, true);
    // A sampled continuation must still use the live post-prompt state.
    assert(be_engine_v2_decode_next(e, sid, t, 0.7f, 1.0f, 4u, 9u, &t, 1u, &stats) == BE_OK);
    assert(g_mock.forward_logits_calls == 1u && g_mock.last_forward_logits_pos == 137u);
    be_sampling_desc_v2_t samp{};
    samp.abi_version = BLOODENGINE_ABI_V2;
    samp.top_p = 1.f;
    samp.temperature = 0.7f;
    assert(be_engine_v2_prefill_sampled(e, ++sid, ids.data(), ids.size(), &samp, &t, &stats) == BE_OK);
    assert(g_mock.forward_logits_calls == 2u && stats.prefix_hit_tokens == 0u);
    // Native sampling can lower top-k=1 to greedy. Keep positive temperature
    // calls on their usual path even in this case.
    samp.top_k = 1u;
    assert(be_engine_v2_prefill_sampled(e, ++sid, ids.data(), ids.size(), &samp, &t, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 0u);
    samp.top_k = 0u;
    samp.temperature = 0.f;
    assert(be_engine_v2_prefill_sampled(e, ++sid, ids.data(), ids.size(), &samp, &t, &stats) == BE_OK);
    assert(stats.prefix_hit_tokens == 0u);
    samp.cancel_cb_ptr = reinterpret_cast<uintptr_t>(+[](void*) { return true; });
    assert(be_engine_v2_prefill_sampled(e, ++sid, ids.data(), ids.size(), &samp, &t, &stats) == BE_ERR_CANCELLED);

    // Discard a bad checkpoint even if the copy already changed the live slot.
    prefill(2, true);
    step(t, 137u, false);
    prefill(2, true);
    g_mock.fail_retry_restore = true;
    assert(be_engine_v2_decode_next(e, sid, t, 0, 1, 0, 0, &t, 1u, &stats) == BE_ERR_IO_FAILED);
    assert(g_mock.retry_pos == 0u);
    g_mock.fail_retry_restore = false;
    prefill(2, false);
    g_mock.fail_retry_restore = true;
    assert(be_engine_v2_prefill_ids(e, ++sid, ids.data(), ids.size(), &t, &stats) == BE_ERR_IO_FAILED);
    assert(g_mock.retry_pos == 0u);
    g_mock.fail_retry_restore = false;
    prefill(2, false);
    // A bypass may populate RAM. A no-store request may neither read nor
    // populate it. Staging the next request must not affect this decode.
    const uint32_t skip = BE_SPARK_PREFIX_BYPASS_READ | BE_SPARK_PREFIX_NO_AUTO_SAVE;
    assert(be_engine_v2_set_prefix_controls(e, 0u, skip) == BE_OK);
    prefill(4, false);
    prefill(4, false);
    assert(be_engine_v2_set_prefix_controls(e, 0u, skip) == BE_OK);
    prefill(4, false);
    assert(be_engine_v2_set_prefix_controls(e, 0u, BE_SPARK_PREFIX_BYPASS_READ) == BE_OK);
    prefill(5, false);
    step(t, 137u, false);
    prefill(5, true);
    assert(be_engine_v2_set_prefix_controls(e, 123u, skip) == BE_OK);
    step(t, 137u, true);
    prefill(5, false);
    prefill(5, true);
    // HTTP looks up file keys before sending the full prompt. A successful
    // probe alone must not turn an exact retry into a partial disk read.
    g_mock.matched_prefix = 136u;
    for (uint32_t flags : {0u, BE_SPARK_PREFIX_BYPASS_READ, 0u, skip}) {
        assert(be_engine_v2_load_prefix_ssd(e, sid + 1u, "abcd", &restored, &stats) == BE_OK);
        assert(restored == 0u && stats.prefix_hit_tokens == 136u);
        assert(be_engine_v2_set_prefix_controls(e, 0u, flags) == BE_OK);
        prefill(5, !flags);
    }
    g_mock.matched_prefix = 0u;
    for (uint32_t n : {317u, 1025u, 4097u}) {
        ids.resize(n, 0);
        prefill(1, false);
        if (n == 317u) step(t, n, false);
        prefill(1, n != 1025u); // 1025 won't fit, 317 fits without its opening.
        if (n == 317u) step(t, n, false);
    }
    be_engine_v2_destroy(e);
    ids.resize(137u);
    const auto allocations = g_mock.retry_allocations;
    for (uint32_t flags : {0u, BE_CFG_FLAG_PURE_SSD_ZERO_RAM, BE_CFG_FLAG_VISION_ON}) {
        e = make_engine("mistral5", 4097u, BE_SPEC_MODE_OFF, flags ? 1u : 0u, flags);
        prefill(1, false);
        prefill(1, false);
        be_engine_v2_destroy(e);
    }
    e = make_engine("mistral5", 4097u, BE_SPEC_MODE_AUTO, 1u);
    prefill(1, false);
    prefill(1, false);
    be_engine_v2_destroy(e);
    g_mock.batch_slots = 4u;
    e = make_engine("mistral5", 4097u, BE_SPEC_MODE_OFF, 1u);
    assert(be_engine_v2_batch_slots(e) == 4u);
    assert(g_mock.retry_allocations == allocations);
    be_engine_v2_destroy(e);
    g_mock.batch_slots = 1u;
    for (const char *arch : {"mamba", "Mamba2", "falcon_h1", "Falcon-H1", "gguf:nemotron_h_moe", "Nemotron-H"}) {
        e = make_engine(arch, 4097u, BE_SPEC_MODE_OFF, 1u);
        prefill(1, false);
        prefill(1, false);
        be_engine_v2_destroy(e);
    }
    assert(g_mock.retry_allocations == allocations);
    g_mock.verified_pool = false;
    std::printf("[PASS] test_exact_retry\n");
}

int main() {
    test_burst_fifo_and_accounting();
    test_exact_retry();
    test_temperature_handoff_and_recurrent_safety();
    test_early_stop_prefix_ssd_and_spec_off();
    std::printf("ALL spark_v2_spec_serve tests PASSED!\n");
    return 0;
}

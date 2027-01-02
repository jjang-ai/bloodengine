/*
 * spark_engine_abi_v2.cpp — Canonical C ABI v2 (`bloodengine_engine_abi.h`) implementation
 * for Engine 2: NVIDIA DGX Spark GB10 (`sm_121a`/`sm_121f`).
 *
 * Exports the canonical `be_engine_v2_*` symbols backed by `spark_engine.h` &
 * `spark_sampling_gpu.cuh`, providing:
 *   1. Zero-spill PDL GPU sampling (`T >= 0`, `top_k`, `top_p`, `min_p`, `top_a`,
 *      generated-only `repetition`/`frequency`/`presence` penalties, sparse `logit_bias`,
 *      packed 32-bit `fsm_bitmask`, exact online Top-20 logprobs, and exact token-#0 sampling).
 *   2. Token-verified incremental 4K/row-delta async SSD prefix caching (`BeAsyncSsdFlusher`
 *      pinned host DMA + `d2h_stream`, strict `restored_tokens < prompt_len` clamping,
 *      NaN/Inf quarantine, hybrid `ShortConv`/`GDN` + frontier + warm DFlash2 persistence).
 *   3. Multi-session KV & recurrent slot table (`session_id -> slot_idx`, `B = 1..64`) +
 *      live async `be_engine_v2_submit_step` / `be_engine_v2_await_step` ragged batch execution.
 *
 * Copyright (c) 2026 Jinho Jang <eric@jangq.ai>
 * Licensed under the MIT License.
 */
#include "bloodengine_abi.h"
#include "bloodengine_engine_abi.h"
#include "spark_engine.h"
#include "spark_m5_no_mtp_diag.h"
#include "spark_sampling_gpu.cuh"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4068) /* the same: `#pragma unroll` is for nvcc */
#endif
#include "spark_certified_sampler.cuh"
#include "spark_specdec_tpos.cuh"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

/* C++17 compile-time ABI size assertions matching `bloodengine_engine_abi.h` */
static_assert(sizeof(be_batch_ragged_desc_v2_t) == 64u, "be_batch_ragged_desc_v2_t must be 64 B");
static_assert(sizeof(be_step_plan_v2_t) == 64u, "be_step_plan_v2_t must be 64 B");
static_assert(sizeof(be_step_result_v2_t) == 64u, "be_step_result_v2_t must be 64 B");
static_assert(sizeof(be_expert_dma_desc_v2_t) == 32u, "be_expert_dma_desc_v2_t must be 32 B");
static_assert(sizeof(be_runtime_config_v2_t) == 128u, "be_runtime_config_v2_t must be 128 B");
static_assert(sizeof(be_session_step_out_v2_t) == 64u, "be_session_step_out_v2_t must be 64 B");
static_assert(sizeof(be_logit_bias_entry_v2_t) == 8u, "be_logit_bias_entry_v2_t must be 8 B");
static_assert(sizeof(be_token_logprob_v2_t) == 8u, "be_token_logprob_v2_t must be 8 B");
static_assert(sizeof(be_sampling_desc_v2_t) == 128u, "be_sampling_desc_v2_t must be 128 B");
static_assert(sizeof(BeTopLogprob) == 8u, "BeTopLogprob must be 8 B");
static_assert(sizeof(BeSampleParams) == 64u, "BeSampleParams must be 64 B");
static_assert(sizeof(BeTopLogprob) == sizeof(be_token_logprob_v2_t),
              "BeTopLogprob must match be_token_logprob_v2_t layout");

/* ============================================================================
 * Weak Host Fallback Definitions for Standalone 8-Symbol Mock Harness Linking
 * (Overridden by strong CUDA symbols when linked with `spark_engine.cu`!)
 * ============================================================================ */
#if !defined(_WIN32) /* MSVC has no weak functions; the DLL always links `spark_engine.cu`, which has them all. */
extern "C" {

__attribute__((weak)) void be_engine_set_cancel_callback(be_engine_t *eng, be_cancel_cb_t cb, void *ctx) {
    (void)eng;
    (void)cb;
    (void)ctx;
}

__attribute__((weak)) uint32_t be_engine_max_batch_slots(const be_engine_t *eng) {
    (void)eng;
    return 1u;
}

__attribute__((weak)) uint32_t be_engine_context_tokens(const be_engine_t *eng) {
    (void)eng;
    return 2048u;
}

__attribute__((weak)) uint32_t be_engine_kv_mode(const be_engine_t *eng) {
    (void)eng;
    return UINT32_MAX;
}

__attribute__((weak)) uint64_t be_engine_slot_kv_bytes_for_tokens(const be_engine_t *eng, uint32_t seq_len) {
    (void)eng;
    (void)seq_len;
    return 0ULL;
}

__attribute__((weak)) int32_t be_engine_reset_slot_state(be_engine_t *eng, uint32_t slot_idx) {
    if (!eng || slot_idx != 0u) return BE_ERR_INVALID_ARG;
    return be_engine_reset_state(eng);
}

__attribute__((weak)) uint32_t be_engine_has_verified_prefix_pool(const be_engine_t *eng) {
    (void)eng;
    return 0u;
}

__attribute__((weak)) uint32_t be_engine_longest_saved_prefix(
    be_engine_t *eng, const int32_t *prompt_ids, uint32_t prompt_len)
{
    (void)eng;
    (void)prompt_ids;
    (void)prompt_len;
    return 0u;
}

__attribute__((weak)) int32_t be_engine_peek_prefix_key_tokens(
    be_engine_t *eng, const char *explicit_key_hex, uint32_t *out_saved_tokens)
{
    (void)eng;
    (void)explicit_key_hex;
    if (out_saved_tokens) *out_saved_tokens = 0u;
    return BE_ERR_UNAVAILABLE;
}

__attribute__((weak)) void be_engine_drain_prefix_flusher(be_engine_t *eng) {
    (void)eng;
}

__attribute__((weak)) int32_t be_engine_match_and_restore_prefix_slot(
    be_engine_t *eng,
    uint32_t slot_idx,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    const char *explicit_key_hex,
    uint32_t *out_restored_tokens,
    uint64_t *out_ssd_read_bytes,
    double *out_load_ms)
{
    (void)eng;
    (void)slot_idx;
    (void)prompt_ids;
    (void)prompt_len;
    (void)explicit_key_hex;
    if (out_restored_tokens) *out_restored_tokens = 0u;
    if (out_ssd_read_bytes)  *out_ssd_read_bytes  = 0ULL;
    if (out_load_ms)         *out_load_ms         = 0.0;
    return BE_OK;
}

__attribute__((weak)) int32_t be_engine_save_prefix_verified_slot(
    be_engine_t *eng,
    uint32_t slot_idx,
    const int32_t *token_ids,
    uint32_t seq_len,
    uint32_t base_hit_seq,
    const char *explicit_key_hex,
    uint64_t *out_ssd_write_bytes,
    double *out_save_ms)
{
    (void)token_ids;
    (void)base_hit_seq;
    if (out_ssd_write_bytes) *out_ssd_write_bytes = 0ULL;
    if (out_save_ms)         *out_save_ms         = 0.0;
    if (!eng || slot_idx != 0u || !explicit_key_hex || explicit_key_hex[0] == '\0') {
        return BE_ERR_INVALID_ARG;
    }
    const std::string path = std::string("/tmp/be_spark_v2_") + explicit_key_hex + ".bekv";
    double ms = 0.0;
    const int32_t rc = be_engine_save_kv_ssd(eng, path.c_str(), seq_len, &ms);
    if (rc == BE_OK) {
        if (out_save_ms) *out_save_ms = ms;
        struct stat st{};
        if (stat(path.c_str(), &st) == 0 && st.st_size > 0) {
            if (out_ssd_write_bytes) *out_ssd_write_bytes = static_cast<uint64_t>(st.st_size);
        }
    }
    return rc;
}

__attribute__((weak)) void be_engine_set_exact_prefill_parity(be_engine_t *eng, uint32_t enable) {
    (void)eng;
    (void)enable;
}

__attribute__((weak)) int32_t be_engine_forward_logits_slot(
    be_engine_t *eng,
    uint32_t slot_idx,
    const int32_t *token_ids,
    uint32_t seq_len,
    uint32_t start_pos,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len)
{
    if (out_vocab_len) *out_vocab_len = 0u;
    if (!eng || slot_idx != 0u || !token_ids || seq_len == 0u || !out_logits_f32 || vocab_cap == 0u || !out_vocab_len) {
        return BE_ERR_INVALID_ARG;
    }
    std::vector<float> tmp(std::max<uint32_t>(vocab_cap, 262144u), -1.0e30f);
    const int32_t rc = be_engine_forward_logits(eng, token_ids, seq_len, start_pos, tmp.data());
    if (rc != BE_OK) return rc;
    uint32_t eff_vocab = static_cast<uint32_t>(tmp.size());
    while (eff_vocab > 1u && tmp[eff_vocab - 1u] <= -0.9e30f) {
        --eff_vocab;
    }
    const uint32_t copy_n = std::min<uint32_t>(eff_vocab, vocab_cap);
    std::memcpy(out_logits_f32, tmp.data(), static_cast<size_t>(copy_n) * sizeof(float));
    *out_vocab_len = copy_n;
    return BE_OK;
}

__attribute__((weak)) int32_t be_engine_prefill_sampled_slot(
    be_engine_t *eng,
    uint32_t slot_idx,
    const int32_t *token_ids,
    uint32_t seq_len,
    uint32_t start_pos,
    uint32_t enable_spec,
    uint32_t auto_save_prefix_m1,
    const int32_t *full_prompt_ids,
    uint32_t full_prompt_len,
    const be_sampling_desc_v2_t *sampling,
    int32_t *out_first_token,
    double *out_prefill_ms,
    uint64_t *out_ssd_write_bytes)
{
    (void)auto_save_prefix_m1;
    (void)full_prompt_ids;
    (void)full_prompt_len;
    if (out_ssd_write_bytes) *out_ssd_write_bytes = 0ULL;
    if (!eng || slot_idx != 0u || !token_ids || seq_len == 0u || !out_first_token) {
        return BE_ERR_INVALID_ARG;
    }
    if (sampling && sampling->cancel_cb_ptr != 0ULL) {
        auto cb = reinterpret_cast<be_cancel_cb_v2_t>(static_cast<uintptr_t>(sampling->cancel_cb_ptr));
        void *ctx = reinterpret_cast<void *>(static_cast<uintptr_t>(sampling->cancel_ctx_ptr));
        if (cb(ctx)) return BE_ERR_CANCELLED;
    }
    if (bloodengine::spark::sampling::sampling_is_unconstrained_greedy(sampling)) {
        return be_engine_prefill_greedy(
            eng, token_ids, seq_len, start_pos, enable_spec, out_first_token, out_prefill_ms);
    }
    /* Non-greedy / constrained prefill fallback via be_engine_forward_logits + bit-exact host sampler */
    std::vector<float> logits(262144u, -1.0e30f);
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t rc = be_engine_forward_logits(eng, token_ids, seq_len, start_pos, logits.data());
    if (rc != BE_OK) return rc;
    uint32_t eff_vocab = static_cast<uint32_t>(logits.size());
    while (eff_vocab > 1u && logits[eff_vocab - 1u] <= -0.9e30f) {
        --eff_vocab;
    }
    bloodengine::spark::sampling::SparkGpuSampleResult sres{};
    bloodengine::spark::sampling::spark_sample_logits_host(
        logits.data(), eff_vocab, sampling, nullptr, 0u,
        static_cast<uint64_t>(start_pos + seq_len - 1u), &sres);
    *out_first_token = sres.sampled_token_id;
    if (sampling) {
        if (sampling->want_logprobs != 0u && sampling->out_sampled_logprobs_ptr != 0ULL) {
            *reinterpret_cast<float *>(static_cast<uintptr_t>(sampling->out_sampled_logprobs_ptr)) =
                sres.sampled_logprob;
        }
        if (sampling->top_logprobs > 0u && sampling->out_top_logprobs_ptr != 0ULL) {
            const uint32_t k = std::min<uint32_t>(sampling->top_logprobs, BE_MAX_TOP_LOGPROBS_V2);
            auto *dst = reinterpret_cast<be_token_logprob_v2_t *>(
                static_cast<uintptr_t>(sampling->out_top_logprobs_ptr));
            for (uint32_t r = 0u; r < k; ++r) dst[r] = sres.top_logprobs[r];
        }
    }
    if (out_prefill_ms) {
        *out_prefill_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    return BE_OK;
}

__attribute__((weak)) int32_t be_engine_decode_sampled_slot(
    be_engine_t *eng,
    uint32_t slot_idx,
    int32_t cur_token,
    uint32_t pos,
    uint32_t enable_spec,
    uint32_t max_burst,
    const be_sampling_desc_v2_t *sampling,
    const int32_t *fallback_gen_hist,
    uint32_t fallback_gen_len,
    int32_t *out_tokens,
    uint32_t *out_count,
    uint32_t *out_drafted,
    uint32_t *out_accepted)
{
    if (out_count)    *out_count    = 0u;
    if (out_drafted)  *out_drafted  = 0u;
    if (out_accepted) *out_accepted = 0u;
    if (!eng || slot_idx != 0u || !out_tokens || !out_count || max_burst == 0u) {
        return BE_ERR_INVALID_ARG;
    }
    if (bloodengine::spark::sampling::sampling_is_unconstrained_greedy(sampling)) {
        return be_engine_decode_step_greedy(
            eng, cur_token, pos, enable_spec, max_burst,
            out_tokens, out_count, out_drafted, out_accepted);
    }
    std::vector<float> logits(262144u, -1.0e30f);
    const int32_t rc = be_engine_forward_logits(eng, &cur_token, 1u, pos, logits.data());
    if (rc != BE_OK) return rc;
    uint32_t eff_vocab = static_cast<uint32_t>(logits.size());
    while (eff_vocab > 1u && logits[eff_vocab - 1u] <= -0.9e30f) {
        --eff_vocab;
    }
    bloodengine::spark::sampling::SparkGpuSampleResult sres{};
    bloodengine::spark::sampling::spark_sample_logits_host(
        logits.data(), eff_vocab, sampling, fallback_gen_hist, fallback_gen_len,
        static_cast<uint64_t>(pos), &sres);
    out_tokens[0] = sres.sampled_token_id;
    *out_count = 1u;
    if (sampling) {
        if (sampling->want_logprobs != 0u && sampling->out_sampled_logprobs_ptr != 0ULL) {
            *reinterpret_cast<float *>(static_cast<uintptr_t>(sampling->out_sampled_logprobs_ptr)) =
                sres.sampled_logprob;
        }
        if (sampling->top_logprobs > 0u && sampling->out_top_logprobs_ptr != 0ULL) {
            const uint32_t k = std::min<uint32_t>(sampling->top_logprobs, BE_MAX_TOP_LOGPROBS_V2);
            auto *dst = reinterpret_cast<be_token_logprob_v2_t *>(
                static_cast<uintptr_t>(sampling->out_top_logprobs_ptr));
            for (uint32_t r = 0u; r < k; ++r) dst[r] = sres.top_logprobs[r];
        }
    }
    return BE_OK;
}

__attribute__((weak)) uint32_t be_engine_slots_share_pass(const be_engine_t *eng) {
    (void)eng;
    return 0u;
}

__attribute__((weak)) int32_t be_engine_decode_multi_slot_greedy(
    be_engine_t *eng, const be_spark_seat_step_t *steps, uint32_t num_steps, uint32_t enable_spec,
    int32_t *out_tokens, uint32_t *out_counts, uint32_t *out_drafted, uint32_t *out_accepted)
{
    (void)eng; (void)steps; (void)num_steps; (void)enable_spec;
    (void)out_tokens; (void)out_counts; (void)out_drafted; (void)out_accepted;
    return BE_ERR_UNAVAILABLE;
}

__attribute__((weak)) int32_t be_engine_logits_multi_slot(
    be_engine_t *eng, const be_spark_seat_step_t *steps, uint32_t num_steps,
    float *out_logits, uint32_t vocab_cap, uint32_t *out_vocab_len)
{
    (void)eng; (void)steps; (void)num_steps; (void)out_logits; (void)vocab_cap; (void)out_vocab_len;
    return BE_ERR_UNAVAILABLE;
}

__attribute__((weak)) int32_t be_engine_prefill_logits(
    const be_engine_t *eng, uint32_t slot_idx, uint32_t next_pos,
    float *out_logits, uint32_t vocab_cap, uint32_t *out_vocab_len)
{
    (void)eng; (void)slot_idx; (void)next_pos; (void)out_logits; (void)vocab_cap; (void)out_vocab_len;
    return BE_ERR_UNAVAILABLE;
}

__attribute__((weak)) int32_t be_engine_step_multi_slot_async(
    be_engine_t *eng,
    const be_spark_batch_slot_req_t *reqs,
    uint32_t num_reqs,
    void *done_cuda_event,
    int32_t *out_tokens_pinned,
    float *out_logprobs_pinned)
{
    (void)done_cuda_event;
    if (!eng || !reqs || num_reqs != 1u || !out_tokens_pinned) return BE_ERR_UNAVAILABLE;
    const auto &r = reqs[0];
    be_sampling_desc_v2_t local{};
    const be_sampling_desc_v2_t *eff = r.sampling;
    if (r.use_rng_override != 0u) {
        if (r.sampling) local = *r.sampling;
        else            local.abi_version = BLOODENGINE_ABI_V2;
        local.rng_seed = r.rng_seed_override;
        eff = &local;
    }
    float lp = 0.0f;
    if (out_logprobs_pinned) {
        if (eff != &local) {
            if (eff) local = *eff;
            else     local.abi_version = BLOODENGINE_ABI_V2;
            eff = &local;
        }
        local.want_logprobs = 1u;
        local.out_sampled_logprobs_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&lp));
    }
    if (r.token_count > 1u || r.start_pos == 0u) {
        double ms = 0.0;
        const int32_t rc = be_engine_prefill_sampled_slot(
            eng, r.slot_idx, r.tokens, r.token_count, r.start_pos,
            0u, 0u, nullptr, 0u, eff, &out_tokens_pinned[0], &ms, nullptr);
        if (out_logprobs_pinned) out_logprobs_pinned[0] = lp;
        return rc;
    }
    uint32_t cnt = 0u;
    const int32_t rc = be_engine_decode_sampled_slot(
        eng, r.slot_idx, r.tokens[0], r.start_pos, 0u, 1u,
        eff, r.gen_hist, r.gen_hist_len, &out_tokens_pinned[0], &cnt, nullptr, nullptr);
    if (out_logprobs_pinned) out_logprobs_pinned[0] = lp;
    return rc;
}

__attribute__((weak)) int32_t be_engine_step_multi_slot_sampled(
    be_engine_t *eng,
    const be_spark_batch_sampled_slot_t *slots,
    uint32_t num_slots,
    int32_t *out_tokens)
{
    if (!eng || !slots || num_slots == 0u || !out_tokens) return BE_ERR_INVALID_ARG;
    if (num_slots != 1u || slots[0].slot_idx != 0u) return BE_ERR_UNAVAILABLE;
    const auto &s = slots[0];
    if (s.temperature <= 0.0f || s.top_k == 1u) {
        uint32_t cnt = 0u;
        return be_engine_decode_step_greedy(
            eng, s.token_id, s.start_pos, 0u, 1u, &out_tokens[0], &cnt, nullptr, nullptr);
    }
    std::vector<float> logits(262144u, -1.0e30f);
    const int32_t rc = be_engine_forward_logits(eng, &s.token_id, 1u, s.start_pos, logits.data());
    if (rc != BE_OK) return rc;
    uint32_t eff_vocab = static_cast<uint32_t>(logits.size());
    while (eff_vocab > 1u && logits[eff_vocab - 1u] <= -0.9e30f) {
        --eff_vocab;
    }
    const auto ccfg = bloodengine::spark::certified_sampler::make_cert_config(
        eff_vocab, 0u, s.temperature, s.top_p, s.top_k, s.min_p, 0u,
        s.seed, s.session_id, static_cast<uint64_t>(s.start_pos), 0u);
    bloodengine::spark::certified_sampler::CertSampleResult cres{};
    bloodengine::spark::certified_sampler::spark_certified_sample_host_ref(
        logits.data(), nullptr, ccfg, &cres);
    out_tokens[0] = cres.sampled_token_id;
    return BE_OK;
}

__attribute__((weak)) int32_t be_spark_ring_io_alloc(
    uint32_t max_slots, void **out_start_ev, void **out_done_ev,
    int32_t **out_toks_pin, float **out_lps_pin)
{
    if (!out_start_ev || !out_done_ev || !out_toks_pin || !out_lps_pin || max_slots == 0u) {
        return BE_ERR_INVALID_ARG;
    }
    *out_start_ev = nullptr;
    *out_done_ev  = nullptr;
    *out_toks_pin = static_cast<int32_t *>(std::calloc(max_slots, sizeof(int32_t)));
    *out_lps_pin  = static_cast<float *>(std::calloc(max_slots, sizeof(float)));
    if (!*out_toks_pin || !*out_lps_pin) {
        std::free(*out_toks_pin);
        std::free(*out_lps_pin);
        *out_toks_pin = nullptr;
        *out_lps_pin  = nullptr;
        return BE_ERR_ALLOC_FAILED;
    }
    return BE_OK;
}

__attribute__((weak)) void be_spark_ring_io_free(
    void *start_ev, void *done_ev, int32_t *toks_pin, float *lps_pin)
{
    (void)start_ev;
    (void)done_ev;
    std::free(toks_pin);
    std::free(lps_pin);
}

__attribute__((weak)) int32_t be_spark_ring_event_sync(
    void *start_ev, void *done_ev, double *out_elapsed_us)
{
    (void)start_ev;
    (void)done_ev;
    (void)out_elapsed_us;
    return BE_OK;
}

__attribute__((weak)) int32_t be_spark_record_stream_event(be_engine_t *eng, void *ev) {
    (void)eng;
    (void)ev;
    return BE_OK;
}

__attribute__((weak)) int32_t be_engine_set_slot_media_digest(
    be_engine_t *eng, uint32_t slot_idx, uint64_t media_digest, uint32_t prefix_flags)
{
    (void)eng; (void)slot_idx; (void)media_digest; (void)prefix_flags;
    return BE_OK;
}

__attribute__((weak)) int32_t be_engine_roce_bcast_ctrl(be_engine_t *eng, void *msg_64b) {
    (void)eng; (void)msg_64b;
    return BE_OK;
}

__attribute__((weak)) int32_t be_engine_roce_bcast_host_bytes(
    be_engine_t *eng, void *host_buf, size_t nbytes, uint32_t root_rank)
{
    (void)eng; (void)host_buf; (void)nbytes; (void)root_rank;
    return BE_OK;
}

} /* extern "C" */
#endif

namespace {

constexpr uint32_t kSparkOverlapSlots     = 3u;
constexpr uint32_t kSparkDmaSlots         = 64u;
constexpr uint32_t kSparkMaxBatchV2       = 128u;
constexpr uint32_t kSparkEngineMaxBatch   = 128u;

struct SlotMask128 {
    uint64_t w[2] = { 0ULL, 0ULL };
    bool test(uint32_t s) const noexcept {
        return (s < kSparkMaxBatchV2) && (((w[s >> 6u] >> (s & 63u)) & 1ULL) != 0ULL);
    }
    void set(uint32_t s) noexcept {
        if (s < kSparkMaxBatchV2) w[s >> 6u] |= (1ULL << (s & 63u));
    }
};
constexpr uint32_t kSparkBurstBufCap      = 32u;
constexpr uint32_t kSparkMaxSpecBurst     = 16u;
constexpr size_t   kSparkMaxKeyTokenIndex = 512u;
constexpr uint32_t kSparkKnownStepFlags =
    BE_STEP_FLAG_OVERLAP_RING | BE_STEP_FLAG_ENABLE_NAX |
    BE_STEP_FLAG_CAPTURE_GRAPH | BE_STEP_FLAG_RETURN_LOGPROBS;
/* Additive `be_runtime_config_v2_t.flags` bits (backward-compatible with callers setting bits 0..6). */
constexpr uint32_t kSparkCfgFlagSsdSyncFlush      = (1u << 7);
constexpr uint32_t kSparkCfgFlagExpertLookaheadL2 = (1u << 8);

/* Canonical Multi-Node RoCE Control Protocol ("SRV2") for Rank 0 -> Rank 1..W-1 lockstep. */
constexpr uint32_t kSrv2Magic = 0x53525632u;

enum Srv2Op : uint32_t {
    SRV2_OP_PREFILL              = 1u,  /* be_engine_v2_prefill_ids / be_engine_v2_prefill_sampled */
    SRV2_OP_DECODE               = 2u,  /* be_engine_v2_decode_next / be_engine_v2_decode_sampled / be_engine_v2_decode_next_logprobs */
    SRV2_OP_EVAL_LOGITS          = 3u,  /* be_engine_v2_eval_logits */
    SRV2_OP_DECODE_BATCH         = 4u,  /* be_engine_v2_decode_batch_v2 */
    SRV2_OP_DECODE_BATCH_SAMPLED = 5u,  /* be_engine_v2_decode_batch_sampled_v2 */
    SRV2_OP_RESET_SESSION        = 6u,  /* be_engine_v2_reset_session */
    SRV2_OP_STEP_BATCH           = 7u,  /* be_engine_v2_step_batch */
    SRV2_OP_SHUTDOWN             = 8u,  /* be_engine_v2_destroy */
    SRV2_OP_MATCH_RESTORE_PREFIX = 9u,  /* be_engine_v2_match_and_restore_prefix */
    SRV2_OP_SAVE_PREFIX_SSD      = 10u, /* be_engine_v2_save_prefix_ssd */
    SRV2_OP_SAVE_PREFIX_TOKENS   = 11u, /* be_engine_v2_save_prefix_tokens_ssd */
    SRV2_OP_LOAD_PREFIX_SSD      = 12u, /* be_engine_v2_load_prefix_ssd */
    SRV2_OP_SET_SESSION_SAMPLING = 13u, /* be_engine_v2_set_session_sampling */
    SRV2_OP_SUBMIT_STEP          = 14u, /* be_engine_v2_submit_step (GPU multi-slot ragged step) */
};

static bool roce_worker_dummy_cancel_cb(void *) noexcept {
    return false;
}

struct ScopedRoceOpGuard {
    bool &flag;
    bool prev;
    explicit ScopedRoceOpGuard(bool &f) noexcept : flag(f), prev(f) { flag = true; }
    ~ScopedRoceOpGuard() { flag = prev; }
};

struct Srv2SubmitSlotHdr {
    uint64_t session_id;
    uint32_t start_pos;
    uint32_t token_count;
    uint32_t use_rng_override;
    uint32_t has_bound_sampling;
    uint64_t rng_seed_override;
};
static_assert(sizeof(Srv2SubmitSlotHdr) == 32u, "Srv2SubmitSlotHdr must be 32 B");

struct UnpackedSampling {
    be_sampling_desc_v2_t desc{};
    std::vector<be_logit_bias_entry_v2_t> biases;
    std::vector<uint32_t> fsm;
    std::vector<int32_t> gen_hist;
};

static inline void wire_append_raw(std::vector<uint8_t> &buf, const void *src, size_t n) {
    if (n == 0u) return;
    const size_t off = buf.size();
    buf.resize(off + n);
    std::memcpy(buf.data() + off, src, n);
}

static inline bool wire_read_raw(const uint8_t *&p, const uint8_t *end, void *dst, size_t n) noexcept {
    if (n == 0u) return true;
    if (static_cast<size_t>(end - p) < n) return false;
    std::memcpy(dst, p, n);
    p += n;
    return true;
}

static inline be_sampling_desc_v2_t sanitize_sampling_for_wire(const be_sampling_desc_v2_t &src) noexcept {
    be_sampling_desc_v2_t w = src;
    if (w.logit_bias_ptr == 0ULL) w.logit_bias_len = 0u;
    w.logit_bias_ptr = 0ULL;
    if (w.fsm_bitmask_ptr == 0ULL) w.fsm_bitmask_words = 0u;
    w.fsm_bitmask_ptr = 0ULL;
    if (w.gen_history_ptr == 0ULL) w.gen_history_len = 0u;
    w.gen_history_ptr = 0ULL;
    w.out_sampled_logprobs_ptr = 0ULL;
    w.out_top_logprobs_ptr = 0ULL;
    w.cancel_cb_ptr = (src.cancel_cb_ptr != 0ULL) ? 1ULL : 0ULL;
    w.cancel_ctx_ptr = 0ULL;
    return w;
}

static inline size_t sampling_extra_wire_bytes(const be_sampling_desc_v2_t &s) noexcept {
    size_t extra = 0u;
    if (s.logit_bias_ptr != 0ULL && s.logit_bias_len > 0u) {
        extra += static_cast<size_t>(s.logit_bias_len) * sizeof(be_logit_bias_entry_v2_t);
    }
    if (s.fsm_bitmask_ptr != 0ULL && s.fsm_bitmask_words > 0u) {
        extra += static_cast<size_t>(s.fsm_bitmask_words) * sizeof(uint32_t);
    }
    if (s.gen_history_ptr != 0ULL && s.gen_history_len > 0u) {
        extra += static_cast<size_t>(s.gen_history_len) * sizeof(int32_t);
    }
    return extra;
}

static void pack_sampling_wire(const be_sampling_desc_v2_t &src, std::vector<uint8_t> &buf) {
    const be_sampling_desc_v2_t w = sanitize_sampling_for_wire(src);
    wire_append_raw(buf, &w, sizeof(w));
    if (src.logit_bias_ptr != 0ULL && src.logit_bias_len > 0u) {
        const auto *p = reinterpret_cast<const be_logit_bias_entry_v2_t *>(
            static_cast<uintptr_t>(src.logit_bias_ptr));
        wire_append_raw(buf, p, static_cast<size_t>(src.logit_bias_len) * sizeof(be_logit_bias_entry_v2_t));
    }
    if (src.fsm_bitmask_ptr != 0ULL && src.fsm_bitmask_words > 0u) {
        const auto *p = reinterpret_cast<const uint32_t *>(
            static_cast<uintptr_t>(src.fsm_bitmask_ptr));
        wire_append_raw(buf, p, static_cast<size_t>(src.fsm_bitmask_words) * sizeof(uint32_t));
    }
    if (src.gen_history_ptr != 0ULL && src.gen_history_len > 0u) {
        const auto *p = reinterpret_cast<const int32_t *>(
            static_cast<uintptr_t>(src.gen_history_ptr));
        wire_append_raw(buf, p, static_cast<size_t>(src.gen_history_len) * sizeof(int32_t));
    }
}

static bool unpack_sampling_wire(const uint8_t *&p, const uint8_t *end, UnpackedSampling &out) {
    if (!wire_read_raw(p, end, &out.desc, sizeof(out.desc))) return false;
    const uint32_t blen = out.desc.logit_bias_len;
    const uint32_t flen = out.desc.fsm_bitmask_words;
    const uint32_t glen = out.desc.gen_history_len;
    if (blen > 1048576u || flen > 1048576u || glen > 1048576u) return false;
    const size_t need =
        static_cast<size_t>(blen) * sizeof(be_logit_bias_entry_v2_t) +
        static_cast<size_t>(flen) * sizeof(uint32_t) +
        static_cast<size_t>(glen) * sizeof(int32_t);
    if (static_cast<size_t>(end - p) < need) return false;

    out.biases.resize(blen);
    if (blen > 0u) {
        if (!wire_read_raw(p, end, out.biases.data(), static_cast<size_t>(blen) * sizeof(be_logit_bias_entry_v2_t))) {
            return false;
        }
        out.desc.logit_bias_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out.biases.data()));
    } else {
        out.desc.logit_bias_ptr = 0ULL;
    }

    out.fsm.resize(flen);
    if (flen > 0u) {
        if (!wire_read_raw(p, end, out.fsm.data(), static_cast<size_t>(flen) * sizeof(uint32_t))) {
            return false;
        }
        out.desc.fsm_bitmask_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out.fsm.data()));
    } else {
        out.desc.fsm_bitmask_ptr = 0ULL;
    }

    out.gen_hist.resize(glen);
    if (glen > 0u) {
        if (!wire_read_raw(p, end, out.gen_hist.data(), static_cast<size_t>(glen) * sizeof(int32_t))) {
            return false;
        }
        out.desc.gen_history_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out.gen_hist.data()));
    } else {
        out.desc.gen_history_ptr = 0ULL;
    }

    out.desc.out_sampled_logprobs_ptr = 0ULL;
    out.desc.out_top_logprobs_ptr = 0ULL;
    out.desc.cancel_cb_ptr = (out.desc.cancel_cb_ptr != 0ULL)
        ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&roce_worker_dummy_cancel_cb))
        : 0ULL;
    out.desc.cancel_ctx_ptr = 0ULL;
    return true;
}

struct InFlightSlotCommit {
    uint64_t session_id = 0ULL;
    uint32_t slot_idx   = 0u;
    uint32_t start_pos  = 0u;
    std::vector<int32_t> input_tokens;
};

struct BoundRingSlotIo {
    bool     bound = false;
    std::vector<int32_t> in_tokens;
    std::vector<be_sampling_desc_v2_t> sampling_descs;
    std::vector<std::vector<be_logit_bias_entry_v2_t>> owned_biases;
    std::vector<std::vector<uint32_t>> owned_bitmasks;
    int32_t *user_out_tokens   = nullptr;
    float   *user_out_logprobs = nullptr;
    uint32_t user_max_out      = 0u;
};

struct RingFlightSlot {
    bool in_flight = false;
    bool executed_gpu = false;
    be_flight_ticket_v2_t ticket = 0ULL;
    be_batch_ragged_desc_v2_t desc{};
    std::chrono::steady_clock::time_point submit_ts{};

    bool     io_ready       = false;
    void    *start_ev       = nullptr;
    void    *done_ev        = nullptr;
    int32_t *out_tokens_pin = nullptr;
    float   *out_lps_pin    = nullptr;

    BoundRingSlotIo bound_io{};
    int32_t *await_user_tokens   = nullptr;
    float   *await_user_logprobs = nullptr;
    uint32_t await_user_max_out  = 0u;
    std::vector<InFlightSlotCommit> commits;
};

struct DmaFlightSlot {
    bool in_flight = false;
    be_flight_ticket_v2_t ticket = 0ULL;
    be_expert_dma_desc_v2_t desc{};
};

struct SessionRecord {
    uint32_t slot_idx    = 0u;
    uint64_t lru_tick    = 0ULL;
    uint32_t emitted_pos = 0u;
    uint32_t kv_pos      = 0u;
    uint32_t prefix_hit_tokens = 0u;
    int32_t  last_token  = -1;
    uint64_t media_digest = 0ULL;

    /* Exact token sequence resident in KV rows [0 .. emitted_pos - 1], and generated-only history. */
    std::vector<int32_t> kv_tokens;
    std::vector<int32_t> gen_only_tokens;

    /* Deferred / verified prefix restore state for legacy `load_prefix_ssd` -> `prefill_ids`. */
    bool        just_prefilled           = false;
    bool        restored_prefix_pending  = false;
    bool        restored_verified_on_gpu = false;
    uint32_t    pending_restore_len      = 0u;
    std::string pending_restore_key;

    /* Session-bound sampling configuration (`be_engine_v2_set_session_sampling`) with owned buffers. */
    bool                  has_sampling_cfg = false;
    be_sampling_desc_v2_t sampling_cfg{};
    std::vector<be_logit_bias_entry_v2_t> owned_biases;
    std::vector<uint32_t>                 owned_fsm_bitmask;

    /* SpecDec FIFO burst ring buffer (active on slot 0 for greedy SpecDec and lossless Leviathan T > 0 MTP). */
    int32_t  burst_buf[kSparkBurstBufCap]{};
    uint32_t burst_head = 0u;
    uint32_t burst_tail = 0u;
    uint32_t burst_base_pos = 0u;
    uint32_t burst_accepted_count = 0u;
    uint32_t burst_drafted_total  = 0u;
    uint64_t spec_drafted  = 0ULL;
    uint64_t spec_accepted = 0ULL;
    bool     burst_is_sampled     = false;
    be_sampling_desc_v2_t burst_samp_sig{};
    bool     greedy_session_ready = false;
    bool     append_blocked       = false;

    void clear_burst() noexcept {
        burst_head = 0u;
        burst_tail = 0u;
        burst_base_pos = emitted_pos;
        burst_accepted_count = 0u;
        burst_drafted_total = 0u;
        burst_is_sampled = false;
    }

    uint32_t burst_available() const noexcept {
        return (burst_tail > burst_head) ? (burst_tail - burst_head) : 0u;
    }

    void reset_inference_state() {
        emitted_pos = 0u;
        kv_pos = 0u;
        prefix_hit_tokens = 0u;
        last_token = -1;
        media_digest = 0ULL;
        kv_tokens.clear();
        gen_only_tokens.clear();
        just_prefilled = false;
        restored_prefix_pending = false;
        restored_verified_on_gpu = false;
        pending_restore_len = 0u;
        pending_restore_key.clear();
        clear_burst();
        greedy_session_ready = false;
        append_blocked = false;
    }
};

static bool is_recurrent_arch_name(const char *arch) noexcept {
    if (!arch || arch[0] == '\0') return false;
    char lower[64]{};
    size_t n = 0u;
    for (; n + 1u < sizeof(lower) && arch[n] != '\0'; ++n) {
        const unsigned char c = static_cast<unsigned char>(arch[n]);
        lower[n] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
    }
    lower[n] = '\0';
    static constexpr const char *kRecurrentTags[] = {
        "lfm2", "qwen3_5", "qwen35", "qwen4", "mamba", "falcon_h1",
        "bailing", "ling33", "kimi", "hybrid", "gdn", "shortconv", "rwkv"
    };
    for (const char *tag : kRecurrentTags) {
        if (std::strstr(lower, tag) != nullptr) return true;
    }
    return false;
}

static const char *ptr_to_cstr(uint64_t raw_ptr) noexcept {
    if (raw_ptr == 0ULL) return nullptr;
    return reinterpret_cast<const char *>(static_cast<uintptr_t>(raw_ptr));
}

static uint64_t query_process_rss_bytes() noexcept {
#if defined(__linux__)
    FILE *fp = std::fopen("/proc/self/statm", "r");
    if (!fp) return 0ULL;
    unsigned long long size_pages = 0ULL;
    unsigned long long resident_pages = 0ULL;
    const int n = std::fscanf(fp, "%llu %llu", &size_pages, &resident_pages);
    std::fclose(fp);
    if (n != 2) return 0ULL;
    const long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) return 0ULL;
    return static_cast<uint64_t>(resident_pages) * static_cast<uint64_t>(page_sz);
#elif defined(_WIN32)
    return be_win32_rss_bytes();
#elif defined(__APPLE__)
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) != KERN_SUCCESS) {
        return 0ULL;
    }
    return static_cast<uint64_t>(vm_info.phys_footprint);
#else
    return 0ULL;
#endif
}

static uint64_t query_file_size_bytes(const std::string &path) noexcept {
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || st.st_size < 0) return 0ULL;
    return static_cast<uint64_t>(st.st_size);
}

static bool is_valid_cache_key(const char *key) noexcept {
    if (!key || key[0] == '\0') return false;
    size_t len = 0u;
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(key); *p != 0u; ++p) {
        const unsigned char c = *p;
        const bool ok = (c >= '0' && c <= '9') ||
                        (c >= 'a' && c <= 'f') ||
                        (c >= 'A' && c <= 'F') ||
                        (c >= 'g' && c <= 'z') ||
                        (c >= 'G' && c <= 'Z') ||
                        c == '_' || c == '-';
        if (!ok) return false;
        ++len;
        if (len > 128u) return false;
    }
    return len > 0u;
}

static int32_t validate_sampling_desc(const be_sampling_desc_v2_t *s, uint32_t vocab_size) noexcept {
    if (!s) return BE_OK;
    if (s->abi_version != BLOODENGINE_ABI_V2) return BE_ERR_ABI_MISMATCH;
    if (!std::isfinite(s->temperature) || s->temperature < 0.0f) return BE_ERR_INVALID_ARG;
    const float eff_top_p = (s->temperature <= 1.0e-7f && s->top_p == 0.0f) ? 1.0f : s->top_p;
    if (!std::isfinite(eff_top_p) || eff_top_p <= 0.0f || eff_top_p > 1.0f) return BE_ERR_INVALID_ARG;
    if (!std::isfinite(s->min_p) || s->min_p < 0.0f || s->min_p > 1.0f) return BE_ERR_INVALID_ARG;
    if (!std::isfinite(s->top_a) || s->top_a < 0.0f) return BE_ERR_INVALID_ARG;
    if (!std::isfinite(s->repetition_penalty) || s->repetition_penalty < 0.0f) return BE_ERR_INVALID_ARG;
    if (!std::isfinite(s->frequency_penalty) || !std::isfinite(s->presence_penalty)) return BE_ERR_INVALID_ARG;
    if (s->top_logprobs > BE_MAX_TOP_LOGPROBS_V2) return BE_ERR_INVALID_ARG;
    if (s->logit_bias_len > 0u && s->logit_bias_ptr == 0ULL) return BE_ERR_INVALID_ARG;
    if (s->fsm_bitmask_words > 0u && s->fsm_bitmask_ptr == 0ULL) return BE_ERR_INVALID_ARG;
    if (s->gen_history_len > 0u && s->gen_history_ptr == 0ULL) return BE_ERR_INVALID_ARG;
    if (vocab_size > 0u && s->fsm_bitmask_words > ((vocab_size + 31u) >> 5u) + 64u) {
        return BE_ERR_INVALID_ARG;
    }
    return BE_OK;
}

static int32_t validate_ragged_desc(const be_batch_ragged_desc_v2_t *desc) noexcept {
    if (!desc) return BE_ERR_INVALID_ARG;
    if (desc->abi_version != BLOODENGINE_ABI_V2) return BE_ERR_ABI_MISMATCH;
    if (desc->active_slots == 0u || desc->active_slots > kSparkMaxBatchV2) return BE_ERR_INVALID_ARG;
    if (desc->prefill_slots > desc->active_slots ||
        desc->decode_slots != (desc->active_slots - desc->prefill_slots)) {
        return BE_ERR_INVALID_ARG;
    }
    if (desc->prefill_slots > 0u && desc->total_prefill_tokens == 0u) return BE_ERR_INVALID_ARG;
    if (desc->prefill_slots == 0u && desc->total_prefill_tokens != 0u) return BE_ERR_INVALID_ARG;
    if (desc->greedy_t0_slots > desc->active_slots || desc->vl_prefill_slots > desc->prefill_slots) {
        return BE_ERR_INVALID_ARG;
    }
    if ((desc->flags & ~kSparkKnownStepFlags) != 0u) return BE_ERR_INVALID_ARG;
    return BE_OK;
}

static bool parse_env_u32(const char *name, uint32_t *out_val) noexcept {
    if (!name || !out_val) return false;
    const char *env = std::getenv(name);
    if (!env || env[0] == '\0') return false;
    char *endp = nullptr;
    const unsigned long v = std::strtoul(env, &endp, 10);
    if (!endp || *endp != '\0' || v > UINT32_MAX) return false;
    *out_val = static_cast<uint32_t>(v);
    return true;
}

} /* namespace */

struct be_engine_v2_s {
    std::mutex mu;
    be_engine_t *eng = nullptr;
    be_engine_info_t info{};
    be_runtime_config_v2_t cfg{};

    std::string model_dir;
    std::string draft_dir;
    std::string prefix_cache_dir;
    std::string expert_ssd_dir;
    std::string engram_dir;
    std::string peer_host;

    uint32_t tp_world_size = 1u;
    uint32_t tp_rank = 0u;
    uint32_t dcp_size = 1u;
    uint32_t roce_port = 29520u;
    uint32_t max_seq_len = 2048u;
    uint32_t num_batch_slots = 1u;
    bool spec_enabled = true;
    bool prefix_cache_enabled = true;
    bool has_verified_pool = false;
    bool is_recurrent_arch = false;
    bool is_qwen4 = false;
    uint64_t req_media_digest = 0ULL;
    uint32_t bypass_cache_read = 0u;
    bool worker_loop_active = false;
    bool roce_op_active = false;
    std::vector<uint8_t> roce_wire_buf;

    bool should_bcast_roce_op() const noexcept {
        return tp_world_size > 1u && tp_rank == 0u && !worker_loop_active && !roce_op_active;
    }

    uint64_t lru_clock = 1ULL;
    std::array<uint64_t, kSparkMaxBatchV2> slot_owners{};
    std::array<bool, kSparkMaxBatchV2> slot_occupied{};
    std::unordered_map<uint64_t, SessionRecord> sessions;
    int32_t last_emitted_token = -1;

    /* Bounded LRU token-sequence ledger for `save_prefix_ssd(key)` -> `load_prefix_ssd(key)` callers. */
    std::unordered_map<std::string, std::vector<int32_t>> key_token_index;
    std::deque<std::string> key_token_order;

    uint64_t total_spec_drafted = 0ULL;
    uint64_t total_spec_accepted = 0ULL;

    std::array<RingFlightSlot, kSparkOverlapSlots> ring{};
    be_flight_ticket_v2_t next_step_ticket = 1ULL;

    std::array<DmaFlightSlot, kSparkDmaSlots> dma_slots{};
    be_flight_ticket_v2_t next_dma_ticket = 1ULL;
    uint64_t dma_committed_count = 0ULL;
    uint64_t dma_committed_bytes = 0ULL;
    uint64_t dma_cancelled_count = 0ULL;
    uint64_t dma_cancelled_bytes = 0ULL;

    uint64_t total_ssd_read_bytes = 0ULL;
    uint64_t total_ssd_write_bytes = 0ULL;

    void remember_key_tokens(const std::string &key, const int32_t *toks, uint32_t len) {
        if (key.empty() || !toks || len == 0u) return;
        auto it = key_token_index.find(key);
        if (it == key_token_index.end()) {
            while (key_token_order.size() >= kSparkMaxKeyTokenIndex) {
                key_token_index.erase(key_token_order.front());
                key_token_order.pop_front();
            }
            key_token_order.push_back(key);
        }
        key_token_index[key].assign(toks, toks + len);
    }

    bool is_slot_in_flight(uint32_t hw_slot) const noexcept {
        for (const auto &rs : ring) {
            if (!rs.in_flight) continue;
            for (const auto &c : rs.commits) {
                if (c.slot_idx == hw_slot) return true;
            }
        }
        return false;
    }

    /* Acquire existing or allocate distinct hardware `slot_idx` (`0 .. num_batch_slots - 1`) without
     * wiping active peer slots (`pinned_slot_mask` protects slots participating in the current batch!). */
    int32_t acquire_session_slot(
        uint64_t session_id,
        const SlotMask128 &pinned_slot_mask,
        SessionRecord **out_rec,
        bool *out_fresh_slot)
    {
        if (out_rec) *out_rec = nullptr;
        if (out_fresh_slot) *out_fresh_slot = false;
        if (session_id == 0ULL) session_id = 1ULL;

        auto it = sessions.find(session_id);
        if (it != sessions.end()) {
            it->second.lru_tick = ++lru_clock;
            if (out_rec) *out_rec = &it->second;
            return BE_OK;
        }

        uint32_t chosen = num_batch_slots;
        for (uint32_t s = 0u; s < num_batch_slots; ++s) {
            if (!slot_occupied[s] && !pinned_slot_mask.test(s) && !is_slot_in_flight(s)) {
                chosen = s;
                break;
            }
        }

        if (chosen >= num_batch_slots) {
            /* Evict oldest LRU unpinned, non-in-flight session slot. */
            uint64_t best_tick = UINT64_MAX;
            for (uint32_t s = 0u; s < num_batch_slots; ++s) {
                if (pinned_slot_mask.test(s) || is_slot_in_flight(s)) continue;
                const uint64_t owner = slot_owners[s];
                auto oit = sessions.find(owner);
                const uint64_t tick = (oit != sessions.end()) ? oit->second.lru_tick : 0ULL;
                if (tick < best_tick) {
                    best_tick = tick;
                    chosen = s;
                }
            }
            if (chosen >= num_batch_slots) {
                return BE_ERR_DISPATCH_FAILED;
            }
            const uint64_t old_owner = slot_owners[chosen];
            sessions.erase(old_owner);
            slot_occupied[chosen] = false;
            slot_owners[chosen] = 0ULL;
        }

        const int32_t rrc = (num_batch_slots <= 1u)
            ? be_engine_reset_state(eng)
            : be_engine_reset_slot_state(eng, chosen);
        if (rrc != BE_OK) return rrc;

        SessionRecord rec{};
        rec.slot_idx = chosen;
        rec.lru_tick = ++lru_clock;
        auto ins = sessions.emplace(session_id, std::move(rec));
        slot_occupied[chosen] = true;
        slot_owners[chosen] = session_id;
        if (out_rec) *out_rec = &ins.first->second;
        if (out_fresh_slot) *out_fresh_slot = true;
        return BE_OK;
    }
};

static int32_t roce_sync_tokens_locked(be_engine_v2_t *engine, int32_t *tokens, uint32_t count) {
    if (!engine || engine->tp_world_size <= 1u || count == 0u) return BE_OK;
    if (!tokens) return BE_ERR_INVALID_ARG;
    if (count <= 16u) {
        int32_t msg[16]{};
        if (engine->tp_rank == 0u) {
            std::memcpy(msg, tokens, static_cast<size_t>(count) * sizeof(int32_t));
        }
        const int32_t rc = be_engine_roce_bcast_ctrl(engine->eng, msg);
        if (rc != BE_OK) return BE_ERR_COMM_FAILED;
        if (engine->tp_rank != 0u) {
            std::memcpy(tokens, msg, static_cast<size_t>(count) * sizeof(int32_t));
        }
        return BE_OK;
    }
    const int32_t rc = be_engine_roce_bcast_host_bytes(
        engine->eng, tokens, static_cast<size_t>(count) * sizeof(int32_t), 0u);
    return (rc == BE_OK) ? BE_OK : BE_ERR_COMM_FAILED;
}

static std::string make_prefix_ssd_path(const be_engine_v2_s &st, const char *cache_key_hex) {
    const std::string base = st.prefix_cache_dir.empty() ? std::string("/tmp") : st.prefix_cache_dir;
    std::string out = base;
    if (!out.empty() && out.back() != '/') out.push_back('/');
    out.append("be_spark_v2_");
    out.append(cache_key_hex);
    out.append(".bekv");
    return out;
}

static void copy_sampling_into_record(SessionRecord &rec, const be_sampling_desc_v2_t *sampling) {
    if (!sampling) {
        rec.has_sampling_cfg = false;
        rec.sampling_cfg = be_sampling_desc_v2_t{};
        rec.owned_biases.clear();
        rec.owned_fsm_bitmask.clear();
        return;
    }
    rec.has_sampling_cfg = true;
    rec.sampling_cfg = *sampling;
    if (sampling->temperature <= 1.0e-7f && sampling->top_p == 0.0f) {
        rec.sampling_cfg.top_p = 1.0f;
    }
    rec.owned_biases.clear();
    if (sampling->logit_bias_len > 0u && sampling->logit_bias_ptr != 0ULL) {
        const auto *src = reinterpret_cast<const be_logit_bias_entry_v2_t *>(
            static_cast<uintptr_t>(sampling->logit_bias_ptr));
        rec.owned_biases.assign(src, src + sampling->logit_bias_len);
        rec.sampling_cfg.logit_bias_ptr =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rec.owned_biases.data()));
    } else {
        rec.sampling_cfg.logit_bias_len = 0u;
        rec.sampling_cfg.logit_bias_ptr = 0ULL;
    }

    rec.owned_fsm_bitmask.clear();
    if (sampling->fsm_bitmask_words > 0u && sampling->fsm_bitmask_ptr != 0ULL) {
        const auto *src = reinterpret_cast<const uint32_t *>(
            static_cast<uintptr_t>(sampling->fsm_bitmask_ptr));
        rec.owned_fsm_bitmask.assign(src, src + sampling->fsm_bitmask_words);
        rec.sampling_cfg.fsm_bitmask_ptr =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rec.owned_fsm_bitmask.data()));
    } else {
        rec.sampling_cfg.fsm_bitmask_words = 0u;
        rec.sampling_cfg.fsm_bitmask_ptr = 0ULL;
    }
}

static int32_t prefill_session_locked(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    const be_sampling_desc_v2_t *explicit_sampling,
    int32_t *out_first_token,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_first_token) *out_first_token = -1;

    if (!engine || !prompt_ids || prompt_len == 0u || !out_first_token) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!engine->eng || engine->info.vocab_size == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    if (prompt_len > engine->max_seq_len) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < prompt_len; ++i) {
        if (prompt_ids[i] < 0 || static_cast<uint32_t>(prompt_ids[i]) >= engine->info.vocab_size) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
    }

    const int32_t svrc = validate_sampling_desc(explicit_sampling, engine->info.vocab_size);
    if (svrc != BE_OK) {
        if (out_stats) out_stats->status_code = svrc;
        return svrc;
    }

    if (engine->should_bcast_roce_op()) {
        engine->roce_wire_buf.clear();
        wire_append_raw(engine->roce_wire_buf, prompt_ids, static_cast<size_t>(prompt_len) * sizeof(int32_t));
        if (explicit_sampling) {
            pack_sampling_wire(*explicit_sampling, engine->roce_wire_buf);
        }
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_PREFILL) << 32u);
        ctrl[1] = session_id;
        ctrl[2] = static_cast<uint64_t>(prompt_len) |
                  ((explicit_sampling ? 1ULL : 0ULL) << 32u);
        ctrl[3] = engine->req_media_digest;
        ctrl[4] = static_cast<uint64_t>(engine->bypass_cache_read);
        ctrl[5] = static_cast<uint64_t>(engine->roce_wire_buf.size());
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK) {
            if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
            return BE_ERR_COMM_FAILED;
        }
        if (be_engine_roce_bcast_host_bytes(engine->eng, engine->roce_wire_buf.data(),
                                            engine->roce_wire_buf.size(), 0u) != BE_OK) {
            if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
            return BE_ERR_COMM_FAILED;
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    const uint64_t req_media_digest = engine->req_media_digest;
    const auto t0 = std::chrono::steady_clock::now();

    SessionRecord *rec_ptr = nullptr;
    bool fresh_slot = false;
    const int32_t arc = engine->acquire_session_slot(session_id, SlotMask128{}, &rec_ptr, &fresh_slot);
    if (arc != BE_OK || !rec_ptr) {
        const int32_t err = (arc != BE_OK) ? arc : BE_ERR_DISPATCH_FAILED;
        if (out_stats) out_stats->status_code = err;
        return err;
    }
    SessionRecord &rec = *rec_ptr;

    const be_sampling_desc_v2_t *base_samp = explicit_sampling
        ? explicit_sampling
        : (rec.has_sampling_cfg ? &rec.sampling_cfg : nullptr);

    be_sampling_desc_v2_t call_samp{};
    const be_sampling_desc_v2_t *eff_samp = nullptr;
    if (base_samp) {
        call_samp = *base_samp;
        if (call_samp.temperature <= 1.0e-7f && call_samp.top_p == 0.0f) {
            call_samp.top_p = 1.0f;
        }
        /* Before token #0 is generated, session generated-only history is empty (prompt tokens
         * MUST NEVER trigger generated-only penalties unless caller supplied explicit gen_history_ptr). */
        if (base_samp->gen_history_ptr == 0ULL) {
            call_samp.gen_history_len = 0u;
        }
        eff_samp = &call_samp;
    }

    uint32_t input_off = 0u;
    uint32_t kv_start_pos = 0u;
    uint32_t prefix_hit_tokens = 0u;
    uint32_t final_ctx_pos = prompt_len;
    uint64_t step_ssd_read = 0ULL;
    uint64_t step_ssd_write = 0ULL;
    std::vector<int32_t> reconstructed_full;
    const int32_t *full_prompt_for_cache = prompt_ids;
    uint32_t full_prompt_len_for_cache = prompt_len;

    /* Set again once this part is read. If it is cancelled, the record no longer describes the state. */
    const bool still_reading = rec.just_prefilled;
    rec.just_prefilled = false;

    if (rec.restored_prefix_pending) {
        const uint32_t saved_pos = rec.restored_verified_on_gpu ? rec.emitted_pos : rec.pending_restore_len;
        const std::string pending_key = rec.pending_restore_key;
        const bool verified_already = rec.restored_verified_on_gpu;
        rec.restored_prefix_pending = false;
        rec.pending_restore_key.clear();
        rec.pending_restore_len = 0u;

        if (verified_already) {
            /* Already restored via `be_engine_v2_match_and_restore_prefix` (`saved_pos < full_prompt_len`). */
            if (prompt_len > saved_pos &&
                rec.kv_tokens.size() == saved_pos &&
                std::memcmp(rec.kv_tokens.data(), prompt_ids, static_cast<size_t>(saved_pos) * sizeof(int32_t)) == 0) {
                /* Full prompt passed: skip verified `[0 .. saved_pos)` and run `[saved_pos .. prompt_len)`. */
                input_off = saved_pos;
                kv_start_pos = saved_pos;
                prefix_hit_tokens = saved_pos;
                final_ctx_pos = prompt_len;
            } else {
                /* Pre-sliced uncached suffix passed directly after verified match_and_restore_prefix! */
                if (saved_pos + prompt_len > engine->max_seq_len) {
                    if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
                    return BE_ERR_INVALID_ARG;
                }
                reconstructed_full = rec.kv_tokens;
                reconstructed_full.insert(reconstructed_full.end(), prompt_ids, prompt_ids + prompt_len);
                full_prompt_for_cache = reconstructed_full.data();
                full_prompt_len_for_cache = static_cast<uint32_t>(reconstructed_full.size());
                input_off = 0u;
                kv_start_pos = saved_pos;
                prefix_hit_tokens = saved_pos;
                final_ctx_pos = saved_pos + prompt_len;
            }
        } else if (engine->has_verified_pool) {
            /* Deferred `be_engine_v2_load_prefix_ssd` on live `spark_engine.cu`: it reports 0 tokens, so `prompt_ids` is
             * the whole prompt. `be_engine_match_and_restore_prefix_slot` verifies its tokens against the pool and
             * clamps strictly to `<= prompt_len - 1`. */
            const int32_t rrc = (engine->num_batch_slots <= 1u)
                ? be_engine_reset_state(engine->eng)
                : be_engine_reset_slot_state(engine->eng, rec.slot_idx);
            if (rrc != BE_OK) {
                if (out_stats) out_stats->status_code = rrc;
                return rrc;
            }
            (void)be_engine_set_slot_media_digest(
                engine->eng, rec.slot_idx, req_media_digest,
                (req_media_digest != 0ULL) ? BE_PREFIX_FLAG_HAS_MEDIA : 0u);
            uint32_t got = 0u;
            if (prompt_len >= 2u) {
                double lms = 0.0;
                const int32_t mrc = be_engine_match_and_restore_prefix_slot(
                    engine->eng, rec.slot_idx, prompt_ids, prompt_len,
                    pending_key.empty() ? nullptr : pending_key.c_str(),
                    &got, &step_ssd_read, &lms);
                if (mrc != BE_OK) {
                    if (out_stats) out_stats->status_code = mrc;
                    return mrc;
                }
                /* If an explicit post-reply alias key held > prompt_len tokens (e.g. exact repeat
                 * prompt after a post-reply checkpoint), fall back to token-verified longest-prefix scan
                 * so the exact auto-saved (prompt_len - 1) prefix hits in lockstep across all TP ranks. */
                if (got == 0u && !pending_key.empty() && saved_pos > prompt_len &&
                    engine->prefix_cache_enabled && engine->bypass_cache_read == 0u) {
                    uint64_t fb_read = 0ULL;
                    const int32_t fb_rc = be_engine_match_and_restore_prefix_slot(
                        engine->eng, rec.slot_idx, prompt_ids, prompt_len,
                        nullptr, &got, &fb_read, &lms);
                    if (fb_rc != BE_OK) {
                        if (out_stats) out_stats->status_code = fb_rc;
                        return fb_rc;
                    }
                    step_ssd_read += fb_read;
                }
            }
            engine->total_ssd_read_bytes += step_ssd_read;
            input_off = got;
            kv_start_pos = got;
            prefix_hit_tokens = got;
            final_ctx_pos = prompt_len;
        } else {
            /* Legacy mock harness (`!has_verified_pool`, e.g. `test_spark_v2_spec_serve.cpp`). */
            auto kit = !pending_key.empty() ? engine->key_token_index.find(pending_key) : engine->key_token_index.end();
            const std::vector<int32_t> *known_saved =
                (kit != engine->key_token_index.end() && kit->second.size() == saved_pos) ? &kit->second : nullptr;
            const bool is_repeated_full =
                (prompt_len >= 2u) && (known_saved != nullptr) && (prompt_len <= saved_pos) &&
                (std::memcmp(prompt_ids, known_saved->data(), static_cast<size_t>(prompt_len) * sizeof(int32_t)) == 0);

            if (is_repeated_full) {
                const uint32_t clamped = prompt_len - 1u;
                input_off = clamped;
                kv_start_pos = clamped;
                prefix_hit_tokens = clamped;
                final_ctx_pos = prompt_len;
            } else if (prompt_len == 1u && saved_pos > 0u) {
                input_off = 0u;
                kv_start_pos = saved_pos - 1u;
                prefix_hit_tokens = kv_start_pos;
                final_ctx_pos = saved_pos;
                if (known_saved) {
                    reconstructed_full = *known_saved;
                    reconstructed_full.back() = prompt_ids[0];
                    full_prompt_for_cache = reconstructed_full.data();
                    full_prompt_len_for_cache = saved_pos;
                }
            } else if (prompt_len < saved_pos) {
                if (saved_pos + prompt_len > engine->max_seq_len) {
                    if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
                    return BE_ERR_INVALID_ARG;
                }
                input_off = 0u;
                kv_start_pos = saved_pos;
                prefix_hit_tokens = saved_pos;
                final_ctx_pos = saved_pos + prompt_len;
                if (known_saved) {
                    reconstructed_full = *known_saved;
                    reconstructed_full.insert(reconstructed_full.end(), prompt_ids, prompt_ids + prompt_len);
                    full_prompt_for_cache = reconstructed_full.data();
                    full_prompt_len_for_cache = static_cast<uint32_t>(reconstructed_full.size());
                }
            } else {
                const uint32_t start_pos = (saved_pos >= prompt_len) ? (prompt_len - 1u) : saved_pos;
                input_off = start_pos;
                kv_start_pos = start_pos;
                prefix_hit_tokens = start_pos;
                final_ctx_pos = prompt_len;
            }
        }
    } else if (!fresh_slot && still_reading && !rec.append_blocked &&
               rec.media_digest == req_media_digest &&
               rec.emitted_pos > 0u && rec.kv_pos == rec.emitted_pos &&
               rec.kv_tokens.size() == rec.emitted_pos && prompt_len > rec.emitted_pos &&
               std::memcmp(rec.kv_tokens.data(), prompt_ids,
                           static_cast<size_t>(rec.emitted_pos) * sizeof(int32_t)) == 0 &&
               !(engine->prefix_cache_enabled && engine->has_verified_pool &&
                 engine->bypass_cache_read == 0u && req_media_digest == 0ULL &&
                 be_engine_longest_saved_prefix(engine->eng, prompt_ids, prompt_len) > rec.emitted_pos)) {
        /* This chat already holds the start of the prompt: read only what is new, unless more of it is saved
         * (loading clears this state first, so look before). The server sends a prompt as [0..512), [0..1024), ...
         * while other chats write, and every part was read again from the first token. Once a word was written the
         * prompt starts over, because a drafter may have taken the state further than the reply. */
        input_off = rec.emitted_pos;
        kv_start_pos = rec.emitted_pos;
        prefix_hit_tokens = rec.prefix_hit_tokens; /* only what came from saved chats */
        final_ctx_pos = prompt_len;
    } else {
        if (!fresh_slot) {
            const int32_t rrc = (engine->num_batch_slots <= 1u)
                ? be_engine_reset_state(engine->eng)
                : be_engine_reset_slot_state(engine->eng, rec.slot_idx);
            if (rrc != BE_OK) {
                if (out_stats) out_stats->status_code = rrc;
                return rrc;
            }
        }
        (void)be_engine_set_slot_media_digest(
            engine->eng, rec.slot_idx, req_media_digest,
            (req_media_digest != 0ULL) ? BE_PREFIX_FLAG_HAS_MEDIA : 0u);
        /* Automatic token-verified longest-prefix match across multi-turn chats when prefix pool is active! */
        if (engine->prefix_cache_enabled && engine->has_verified_pool &&
            engine->bypass_cache_read == 0u && prompt_len >= 2u) {
            uint32_t auto_hit = 0u;
            double lms = 0.0;
            const int32_t mrc = be_engine_match_and_restore_prefix_slot(
                engine->eng, rec.slot_idx, prompt_ids, prompt_len, nullptr,
                &auto_hit, &step_ssd_read, &lms);
            if (mrc == BE_OK && auto_hit > 0u && auto_hit < prompt_len) {
                engine->total_ssd_read_bytes += step_ssd_read;
                input_off = auto_hit;
                kv_start_pos = auto_hit;
                prefix_hit_tokens = auto_hit;
                final_ctx_pos = prompt_len;
            }
        }
    }

    (void)be_engine_set_slot_media_digest(
        engine->eng, rec.slot_idx, req_media_digest,
        (req_media_digest != 0ULL) ? BE_PREFIX_FLAG_HAS_MEDIA : 0u);

    const uint32_t to_run = prompt_len - input_off;
    /* Decouple prefill drafter tap capture from plain_draw/logprobs/FSM: prompt forward is
     * identical regardless of token-#0 sampling, so VL/logprobs/FSM prefills warm drafter taps! */
    const bool slot_can_guess = (rec.slot_idx == 0u) || (be_engine_slots_share_pass(engine->eng) != 0u);
    const uint32_t enable_spec = (engine->spec_enabled && slot_can_guess) ? 1u : 0u;
    const uint32_t auto_save_m1 = (engine->prefix_cache_enabled && engine->has_verified_pool &&
                                   full_prompt_len_for_cache >= 2u) ? 1u : 0u;

    int32_t first_tok = -1;
    double prefill_ms = 0.0;
    const int32_t rc = be_engine_prefill_sampled_slot(
        engine->eng,
        rec.slot_idx,
        prompt_ids + input_off,
        to_run,
        kv_start_pos,
        enable_spec,
        auto_save_m1,
        full_prompt_for_cache,
        full_prompt_len_for_cache,
        eff_samp,
        &first_tok,
        &prefill_ms,
        &step_ssd_write);
    if (rc != BE_OK) {
        if (out_stats) out_stats->status_code = rc;
        return rc;
    }

    engine->total_ssd_write_bytes += step_ssd_write;
    *out_first_token = first_tok;

    rec.emitted_pos = final_ctx_pos;
    rec.kv_pos = final_ctx_pos;
    rec.prefix_hit_tokens = (auto_save_m1 != 0u && final_ctx_pos >= 2u)
        ? (final_ctx_pos - 1u)
        : prefix_hit_tokens;
    rec.last_token = first_tok;
    rec.media_digest = req_media_digest;
    rec.kv_tokens.assign(full_prompt_for_cache, full_prompt_for_cache + final_ctx_pos);
    rec.gen_only_tokens.clear();
    rec.gen_only_tokens.push_back(first_tok);
    rec.just_prefilled = true;
    rec.restored_prefix_pending = false;
    rec.restored_verified_on_gpu = false;
    rec.clear_burst();
    rec.burst_base_pos = final_ctx_pos;
    rec.greedy_session_ready = (enable_spec != 0u);
    rec.append_blocked = false;
    rec.lru_tick = ++engine->lru_clock;

    engine->last_emitted_token = first_tok;

    const auto t1 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->emitted_count = 1u;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = prefix_hit_tokens;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = final_ctx_pos;
    }
    return BE_OK;
}

static int32_t decode_session_locked(
    be_engine_v2_t *engine,
    uint64_t session_id,
    int32_t last_token,
    const be_sampling_desc_v2_t *eff_samp,
    int32_t *out_tokens,
    uint32_t max_out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (!engine || !out_tokens || max_out_tokens == 0u || last_token < 0) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!engine->eng || engine->info.vocab_size == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    const int32_t svrc = validate_sampling_desc(eff_samp, engine->info.vocab_size);
    if (svrc != BE_OK) {
        if (out_stats) out_stats->status_code = svrc;
        return svrc;
    }

    const uint64_t norm_sid = (session_id == 0ULL) ? 1ULL : session_id;
    auto sit = engine->sessions.find(norm_sid);
    if (static_cast<uint32_t>(last_token) >= engine->info.vocab_size ||
        sit == engine->sessions.end() ||
        sit->second.append_blocked ||
        sit->second.emitted_pos >= engine->max_seq_len) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    if (eff_samp != nullptr &&
        bloodengine::spark::sampling::sampling_is_unconstrained_greedy(eff_samp)) {
        eff_samp = nullptr;
    }

    if (engine->should_bcast_roce_op()) {
        const bool need_wire_samp = (eff_samp != nullptr);
        const size_t extra_bytes = need_wire_samp ? sampling_extra_wire_bytes(*eff_samp) : 0u;
        const size_t samp_bytes  = need_wire_samp ? (sizeof(be_sampling_desc_v2_t) + extra_bytes) : 0u;
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_DECODE) << 32u);
        ctrl[1] = session_id;
        ctrl[2] = static_cast<uint64_t>(static_cast<uint32_t>(last_token)) |
                  (static_cast<uint64_t>(max_out_tokens) << 32u);
        ctrl[3] = need_wire_samp ? 1ULL : 0ULL;
        ctrl[4] = static_cast<uint64_t>(samp_bytes);
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK) {
            if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
            return BE_ERR_COMM_FAILED;
        }
        if (need_wire_samp) {
            if (extra_bytes == 0u) {
                be_sampling_desc_v2_t wire_s = sanitize_sampling_for_wire(*eff_samp);
                if (be_engine_roce_bcast_host_bytes(engine->eng, &wire_s, sizeof(wire_s), 0u) != BE_OK) {
                    if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
                    return BE_ERR_COMM_FAILED;
                }
            } else {
                engine->roce_wire_buf.clear();
                pack_sampling_wire(*eff_samp, engine->roce_wire_buf);
                if (be_engine_roce_bcast_host_bytes(engine->eng, engine->roce_wire_buf.data(),
                                                    engine->roce_wire_buf.size(), 0u) != BE_OK) {
                    if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
                    return BE_ERR_COMM_FAILED;
                }
            }
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    SessionRecord &rec = sit->second;
    rec.lru_tick = ++engine->lru_clock;
    rec.just_prefilled = false;

    const auto t0 = std::chrono::steady_clock::now();
    const bool unconstrained_greedy =
        bloodengine::spark::sampling::sampling_is_unconstrained_greedy(eff_samp) &&
        (rec.slot_idx == 0u || be_engine_slots_share_pass(engine->eng) != 0u);

    uint32_t emitted_count = 0u;
    uint32_t spec_acc_out = 0u;

    auto commit_emitted_to_session_history = [&](int32_t input_tok, const int32_t *emitted, uint32_t n) {
        if (n == 0u) return;
        if (rec.kv_tokens.size() > rec.emitted_pos) {
            rec.kv_tokens.resize(rec.emitted_pos);
        }
        /* `input_tok` occupies KV row `emitted_pos`, and `emitted[0 .. n - 2]` occupy rows `emitted_pos + 1 ..` */
        rec.kv_tokens.push_back(input_tok);
        for (uint32_t i = 0u; i + 1u < n; ++i) {
            rec.kv_tokens.push_back(emitted[i]);
        }
        for (uint32_t i = 0u; i < n; ++i) {
            rec.gen_only_tokens.push_back(emitted[i]);
        }
    };

    if (unconstrained_greedy) {
        /* 1. Fast FIFO burst-buffer pop (0 GPU calls) when lookahead tokens are already verified. */
        if (!rec.burst_is_sampled && rec.burst_available() > 0u && last_token == rec.last_token) {
            const uint32_t avail = rec.burst_available();
            const uint32_t emit_n = std::min<uint32_t>(max_out_tokens, avail);
            for (uint32_t i = 0u; i < emit_n; ++i) {
                out_tokens[i] = rec.burst_buf[rec.burst_head + i];
            }
            if (rec.burst_head < rec.burst_accepted_count) {
                spec_acc_out = std::min<uint32_t>(emit_n, rec.burst_accepted_count - rec.burst_head);
            }
            commit_emitted_to_session_history(last_token, out_tokens, emit_n);
            rec.burst_head += emit_n;
            rec.emitted_pos += emit_n;
            rec.last_token = out_tokens[emit_n - 1u];
            if (rec.burst_head == rec.burst_tail) {
                rec.clear_burst();
            }
            emitted_count = emit_n;
            engine->last_emitted_token = rec.last_token;
        } else {
            /* Mismatched last_token while unconsumed burst exists: resync or block recurrent rewind. */
            if (rec.kv_pos > rec.emitted_pos) {
                if (engine->is_recurrent_arch) {
                    rec.append_blocked = true;
                    rec.clear_burst();
                    if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
                    return BE_ERR_INVALID_ARG;
                }
                rec.clear_burst();
                rec.kv_pos = rec.emitted_pos;
                rec.greedy_session_ready = false;
            } else {
                rec.clear_burst();
            }

            /* 2. Refill burst via native SpecDec (or CUDA-graphed M=1 AR) with 4-byte GPU argmax. */
            const uint32_t ctx_rem = engine->max_seq_len - rec.emitted_pos;
            const uint32_t use_spec = (engine->spec_enabled && rec.greedy_session_ready) ? 1u : 0u;
            // Qwen4 saves at emitted_pos. Its live recurrent state cannot
            // rewind an unconsumed second row when the reply ends here.
            const bool single_q4 = engine->is_qwen4 && max_out_tokens == 1u;
            const uint32_t req_burst = use_spec && !single_q4 ? std::min<uint32_t>(kSparkMaxSpecBurst, ctx_rem) : 1u;

            int32_t step_toks[kSparkBurstBufCap]{};
            uint32_t step_count = 0u;
            uint32_t step_drafted = 0u;
            uint32_t step_accepted = 0u;
            const int32_t rc = be_engine_decode_sampled_slot(
                engine->eng,
                rec.slot_idx,
                last_token,
                rec.kv_pos,
                use_spec,
                req_burst,
                nullptr,
                nullptr,
                0u,
                step_toks,
                &step_count,
                &step_drafted,
                &step_accepted);
            if (rc != BE_OK || step_count == 0u || step_count > kSparkBurstBufCap) {
                const int32_t err = (rc != BE_OK) ? rc : BE_ERR_DISPATCH_FAILED;
                if (out_stats) out_stats->status_code = err;
                return err;
            }

            rec.burst_base_pos = rec.kv_pos;
            for (uint32_t i = 0u; i < step_count; ++i) {
                rec.burst_buf[i] = step_toks[i];
            }
            rec.burst_head = 0u;
            rec.burst_tail = step_count;
            rec.burst_drafted_total = step_drafted;
            rec.burst_accepted_count = std::min<uint32_t>(step_accepted, step_count);
            rec.kv_pos += step_count;
            rec.spec_drafted += static_cast<uint64_t>(step_drafted);
            rec.spec_accepted += static_cast<uint64_t>(step_accepted);
            engine->total_spec_drafted += static_cast<uint64_t>(step_drafted);
            engine->total_spec_accepted += static_cast<uint64_t>(step_accepted);

            const uint32_t emit_n = std::min<uint32_t>(max_out_tokens, step_count);
            for (uint32_t i = 0u; i < emit_n; ++i) {
                out_tokens[i] = rec.burst_buf[i];
            }
            spec_acc_out = std::min<uint32_t>(emit_n, rec.burst_accepted_count);
            commit_emitted_to_session_history(last_token, out_tokens, emit_n);
            rec.burst_head = emit_n;
            rec.emitted_pos += emit_n;
            rec.last_token = out_tokens[emit_n - 1u];
            if (rec.burst_head == rec.burst_tail) {
                rec.clear_burst();
            }
            emitted_count = emit_n;
            engine->last_emitted_token = rec.last_token;
        }
    } else {
        /* GPU-sampled (`T >= 0`, penalties, `min_p`, bias, JSON-FSM bitmask) or multi-slot (`slot_idx > 0`):
         * Zero 1 MB D2H logits copy — executes entirely on GPU via `be_engine_decode_sampled_slot`!
         * Universal Wave 28D Leviathan et al. rejection-sampled GPU SpecDec across ALL model families,
         * ALL 6 SpecDec lanes (`DFlash2`/`DFly2.1`/`DSpark`/`MTP`/`SAM`/`EditCopy`), Rule-0 depth K=1..16,
         * and `TP=1..4` (deterministic per-step Philox-4x32-10 PRNG synced across ranks)! */
        auto samp_burst_matches = [&](const be_sampling_desc_v2_t *a, const be_sampling_desc_v2_t &b) -> bool {
            if (!a) return false;
            /* Dynamic per-token JSON-FSM masks advance after each emitted token: never reuse stale burst. */
            if ((a->fsm_bitmask_words != 0u && a->fsm_bitmask_ptr != 0ULL) ||
                (b.fsm_bitmask_words != 0u && b.fsm_bitmask_ptr != 0ULL)) {
                return false;
            }
            return a->temperature == b.temperature &&
                   a->top_p == b.top_p &&
                   a->top_k == b.top_k &&
                   a->min_p == b.min_p &&
                   a->top_a == b.top_a &&
                   a->repetition_penalty == b.repetition_penalty &&
                   a->frequency_penalty == b.frequency_penalty &&
                   a->presence_penalty == b.presence_penalty &&
                   a->rng_seed == b.rng_seed &&
                   a->want_logprobs == b.want_logprobs &&
                   a->top_logprobs == b.top_logprobs &&
                   a->fsm_bitmask_words == b.fsm_bitmask_words &&
                   a->logit_bias_len == b.logit_bias_len;
        };
        const bool sampled_mtp_ok =
            engine->has_verified_pool && engine->spec_enabled &&
            (rec.slot_idx == 0u) &&
            bloodengine::spark::specdec_tpos::specdec_tpos_eligible(eff_samp, engine->tp_world_size);

        if (sampled_mtp_ok && rec.burst_is_sampled && rec.burst_available() > 0u &&
            last_token == rec.last_token && samp_burst_matches(eff_samp, rec.burst_samp_sig)) {
            const uint32_t avail = rec.burst_available();
            const uint32_t emit_n = std::min<uint32_t>(max_out_tokens, avail);
            for (uint32_t i = 0u; i < emit_n; ++i) {
                out_tokens[i] = rec.burst_buf[rec.burst_head + i];
            }
            if (rec.burst_head < rec.burst_accepted_count) {
                spec_acc_out = std::min<uint32_t>(emit_n, rec.burst_accepted_count - rec.burst_head);
            }
            commit_emitted_to_session_history(last_token, out_tokens, emit_n);
            rec.burst_head += emit_n;
            rec.emitted_pos += emit_n;
            rec.last_token = out_tokens[emit_n - 1u];
            if (rec.burst_head == rec.burst_tail) {
                rec.clear_burst();
            }
            emitted_count = emit_n;
            engine->last_emitted_token = rec.last_token;
        } else {
            if (rec.kv_pos > rec.emitted_pos) {
                if (engine->is_recurrent_arch) {
                    rec.append_blocked = true;
                    rec.clear_burst();
                    if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
                    return BE_ERR_INVALID_ARG;
                }
                rec.kv_pos = rec.emitted_pos;
            }
            rec.clear_burst();
            rec.greedy_session_ready = false;

            const uint32_t ctx_rem = engine->max_seq_len - rec.emitted_pos;
            const bool single_q4 = engine->is_qwen4 && max_out_tokens == 1u;
            const bool has_fsm = (eff_samp != nullptr) &&
                                 (eff_samp->fsm_bitmask_words > 0u) &&
                                 (eff_samp->fsm_bitmask_ptr != 0ULL);
            const uint32_t use_spec = (sampled_mtp_ok && !single_q4 && ctx_rem >= 2u) ? 1u : 0u;
            const uint32_t burst_lim = has_fsm
                ? std::min<uint32_t>(kSparkMaxSpecBurst, max_out_tokens)
                : kSparkMaxSpecBurst;
            const uint32_t req_burst = use_spec ? std::min<uint32_t>(burst_lim, ctx_rem) : 1u;

            int32_t step_toks[kSparkBurstBufCap]{};
            uint32_t step_count = 0u;
            uint32_t step_drafted = 0u;
            uint32_t step_accepted = 0u;
            const int32_t rc = be_engine_decode_sampled_slot(
                engine->eng,
                rec.slot_idx,
                last_token,
                rec.emitted_pos,
                use_spec,
                req_burst,
                eff_samp,
                rec.gen_only_tokens.data(),
                static_cast<uint32_t>(rec.gen_only_tokens.size()),
                step_toks,
                &step_count,
                &step_drafted,
                &step_accepted);
            if (rc != BE_OK || step_count == 0u || step_count > kSparkBurstBufCap) {
                const int32_t err = (rc != BE_OK) ? rc : BE_ERR_DISPATCH_FAILED;
                if (out_stats) out_stats->status_code = err;
                return err;
            }

            if (step_count > 1u && eff_samp != nullptr) {
                rec.burst_base_pos = rec.emitted_pos;
                for (uint32_t i = 0u; i < step_count; ++i) {
                    rec.burst_buf[i] = step_toks[i];
                }
                rec.burst_head = 0u;
                rec.burst_tail = step_count;
                rec.burst_drafted_total = step_drafted;
                rec.burst_accepted_count = std::min<uint32_t>(step_accepted, step_count);
                rec.burst_is_sampled = true;
                rec.burst_samp_sig = *eff_samp;
                rec.kv_pos = rec.emitted_pos + step_count;
                rec.spec_drafted += static_cast<uint64_t>(step_drafted);
                rec.spec_accepted += static_cast<uint64_t>(step_accepted);
                engine->total_spec_drafted += static_cast<uint64_t>(step_drafted);
                engine->total_spec_accepted += static_cast<uint64_t>(step_accepted);

                const uint32_t emit_n = std::min<uint32_t>(max_out_tokens, step_count);
                for (uint32_t i = 0u; i < emit_n; ++i) {
                    out_tokens[i] = rec.burst_buf[i];
                }
                spec_acc_out = std::min<uint32_t>(emit_n, rec.burst_accepted_count);
                commit_emitted_to_session_history(last_token, out_tokens, emit_n);
                rec.burst_head = emit_n;
                rec.emitted_pos += emit_n;
                rec.last_token = out_tokens[emit_n - 1u];
                if (rec.burst_head == rec.burst_tail) {
                    rec.clear_burst();
                }
                emitted_count = emit_n;
                engine->last_emitted_token = rec.last_token;
            } else {
                out_tokens[0] = step_toks[0];
                commit_emitted_to_session_history(last_token, out_tokens, 1u);
                emitted_count = 1u;
                spec_acc_out = 0u;
                rec.spec_drafted += static_cast<uint64_t>(step_drafted);
                engine->total_spec_drafted += static_cast<uint64_t>(step_drafted);
                rec.emitted_pos += 1u;
                rec.kv_pos = rec.emitted_pos;
                rec.last_token = step_toks[0];
                engine->last_emitted_token = step_toks[0];
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->emitted_count = emitted_count;
        out_stats->specdec_accepted = spec_acc_out;
        out_stats->prefix_hit_tokens = 0u;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = rec.emitted_pos;
    }
    return BE_OK;
}

static int32_t set_session_sampling_locked(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const be_sampling_desc_v2_t *sampling)
{
    if (!engine) return BE_ERR_INVALID_ARG;
    if (!engine->eng) return BE_ERR_UNAVAILABLE;

    const int32_t vrc = validate_sampling_desc(sampling, engine->info.vocab_size);
    if (vrc != BE_OK) return vrc;

    if (engine->should_bcast_roce_op()) {
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_SET_SESSION_SAMPLING) << 32u);
        ctrl[1] = session_id;
        ctrl[2] = sampling ? 1ULL : 0ULL;
        if (sampling) {
            engine->roce_wire_buf.clear();
            pack_sampling_wire(*sampling, engine->roce_wire_buf);
            ctrl[3] = static_cast<uint64_t>(engine->roce_wire_buf.size());
        }
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK) {
            return BE_ERR_COMM_FAILED;
        }
        if (sampling && !engine->roce_wire_buf.empty()) {
            if (be_engine_roce_bcast_host_bytes(engine->eng, engine->roce_wire_buf.data(),
                                                engine->roce_wire_buf.size(), 0u) != BE_OK) {
                return BE_ERR_COMM_FAILED;
            }
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    SessionRecord *rec = nullptr;
    bool fresh = false;
    const int32_t arc = engine->acquire_session_slot(session_id, SlotMask128{}, &rec, &fresh);
    if (arc != BE_OK || !rec) return (arc != BE_OK) ? arc : BE_ERR_DISPATCH_FAILED;
    (void)fresh;

    copy_sampling_into_record(*rec, sampling);
    return BE_OK;
}

static int32_t match_and_restore_prefix_locked(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_restored_tokens) *out_restored_tokens = 0u;

    if (!engine || !prompt_ids || !out_restored_tokens || prompt_len <= 1u) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    const bool has_key = (cache_key_hex && cache_key_hex[0] != '\0');
    if (has_key && !is_valid_cache_key(cache_key_hex)) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!engine->eng || prompt_len > engine->max_seq_len) {
        const int32_t err = (!engine->eng) ? BE_ERR_UNAVAILABLE : BE_ERR_INVALID_ARG;
        if (out_stats) out_stats->status_code = err;
        return err;
    }

    if (engine->should_bcast_roce_op()) {
        const uint32_t key_len = has_key ? static_cast<uint32_t>(std::strlen(cache_key_hex)) : 0u;
        engine->roce_wire_buf.clear();
        wire_append_raw(engine->roce_wire_buf, prompt_ids, static_cast<size_t>(prompt_len) * sizeof(int32_t));
        if (key_len > 0u) {
            wire_append_raw(engine->roce_wire_buf, cache_key_hex, key_len);
        }
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_MATCH_RESTORE_PREFIX) << 32u);
        ctrl[1] = session_id;
        ctrl[2] = static_cast<uint64_t>(prompt_len) | (static_cast<uint64_t>(key_len) << 32u);
        ctrl[3] = engine->req_media_digest;
        ctrl[4] = static_cast<uint64_t>(engine->bypass_cache_read);
        ctrl[5] = static_cast<uint64_t>(engine->roce_wire_buf.size());
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK ||
            be_engine_roce_bcast_host_bytes(engine->eng, engine->roce_wire_buf.data(),
                                            engine->roce_wire_buf.size(), 0u) != BE_OK) {
            if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
            return BE_ERR_COMM_FAILED;
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    SessionRecord *rec = nullptr;
    bool fresh = false;
    const int32_t arc = engine->acquire_session_slot(session_id, SlotMask128{}, &rec, &fresh);
    if (arc != BE_OK || !rec) {
        const int32_t err = (arc != BE_OK) ? arc : BE_ERR_DISPATCH_FAILED;
        if (out_stats) out_stats->status_code = err;
        return err;
    }
    if (!fresh) {
        const int32_t rrc = (engine->num_batch_slots <= 1u)
            ? be_engine_reset_state(engine->eng)
            : be_engine_reset_slot_state(engine->eng, rec->slot_idx);
        if (rrc != BE_OK) {
            if (out_stats) out_stats->status_code = rrc;
            return rrc;
        }
    }
    rec->reset_inference_state();
    (void)be_engine_set_slot_media_digest(
        engine->eng, rec->slot_idx, engine->req_media_digest,
        (engine->req_media_digest != 0ULL) ? BE_PREFIX_FLAG_HAS_MEDIA : 0u);

    uint32_t restored = 0u;
    uint64_t read_bytes = 0ULL;
    double load_ms = 0.0;
    const int32_t rc = be_engine_match_and_restore_prefix_slot(
        engine->eng,
        rec->slot_idx,
        prompt_ids,
        prompt_len,
        has_key ? cache_key_hex : nullptr,
        &restored,
        &read_bytes,
        &load_ms);
    if (rc != BE_OK) {
        if (out_stats) out_stats->status_code = rc;
        return rc;
    }

    /* Hard mathematical invariant (P0-1): restored_tokens MUST NEVER be >= prompt_len! */
    if (restored >= prompt_len) {
        restored = prompt_len - 1u;
    }

    engine->total_ssd_read_bytes += read_bytes;
    rec->emitted_pos = restored;
    rec->kv_pos = restored;
    rec->prefix_hit_tokens = restored;
    rec->media_digest = engine->req_media_digest;
    rec->kv_tokens.assign(prompt_ids, prompt_ids + restored);
    rec->restored_prefix_pending = (restored > 0u);
    rec->restored_verified_on_gpu = (restored > 0u);
    rec->lru_tick = ++engine->lru_clock;

    *out_restored_tokens = restored;
    if (out_stats) {
        out_stats->emitted_count = 0u;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = restored;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = load_ms * 1000.0;
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = restored;
    }
    return BE_OK;
}

static int32_t save_prefix_tokens_ssd_locked(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t token_count,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (!engine || !prompt_ids || token_count == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    const bool has_key = (cache_key_hex && cache_key_hex[0] != '\0');
    if (has_key && !is_valid_cache_key(cache_key_hex)) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!engine->eng) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    const uint64_t norm_sid = (session_id == 0ULL) ? 1ULL : session_id;
    auto sit = engine->sessions.find(norm_sid);
    if (sit == engine->sessions.end() || sit->second.emitted_pos == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    SessionRecord &rec = sit->second;
    if (engine->is_qwen4 && token_count != rec.emitted_pos) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    if (engine->should_bcast_roce_op()) {
        const uint32_t key_len = has_key ? static_cast<uint32_t>(std::strlen(cache_key_hex)) : 0u;
        engine->roce_wire_buf.clear();
        wire_append_raw(engine->roce_wire_buf, prompt_ids, static_cast<size_t>(token_count) * sizeof(int32_t));
        if (key_len > 0u) {
            wire_append_raw(engine->roce_wire_buf, cache_key_hex, key_len);
        }
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_SAVE_PREFIX_TOKENS) << 32u);
        ctrl[1] = session_id;
        ctrl[2] = static_cast<uint64_t>(token_count) | (static_cast<uint64_t>(key_len) << 32u);
        ctrl[3] = engine->req_media_digest;
        ctrl[4] = static_cast<uint64_t>(engine->bypass_cache_read);
        ctrl[5] = static_cast<uint64_t>(engine->roce_wire_buf.size());
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK ||
            be_engine_roce_bcast_host_bytes(engine->eng, engine->roce_wire_buf.data(),
                                            engine->roce_wire_buf.size(), 0u) != BE_OK) {
            if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
            return BE_ERR_COMM_FAILED;
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    const uint32_t save_pos = std::min<uint32_t>(token_count, rec.emitted_pos);
    const uint32_t base_hit = (rec.prefix_hit_tokens < save_pos) ? rec.prefix_hit_tokens : 0u;

    uint64_t written = 0ULL;
    double save_ms = 0.0;
    const int32_t rc = be_engine_save_prefix_verified_slot(
        engine->eng,
        rec.slot_idx,
        prompt_ids,
        save_pos,
        base_hit,
        has_key ? cache_key_hex : nullptr,
        &written,
        &save_ms);
    if (rc != BE_OK) {
        if (out_stats) out_stats->status_code = rc;
        return rc;
    }

    if (has_key) {
        engine->remember_key_tokens(cache_key_hex, prompt_ids, save_pos);
    }
    rec.prefix_hit_tokens = save_pos;
    engine->total_ssd_write_bytes += written;

    if (out_stats) {
        out_stats->emitted_count = 0u;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = 0u;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = save_ms * 1000.0;
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = written;
        out_stats->total_tokens_in_ctx = save_pos;
    }
    return BE_OK;
}

static int32_t save_prefix_ssd_locked(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (!engine || !is_valid_cache_key(cache_key_hex)) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!engine->eng) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    const uint64_t norm_sid = (session_id == 0ULL) ? 1ULL : session_id;
    auto sit = engine->sessions.find(norm_sid);
    if (sit == engine->sessions.end() || sit->second.emitted_pos == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    if (engine->should_bcast_roce_op()) {
        const uint32_t key_len = static_cast<uint32_t>(std::strlen(cache_key_hex));
        engine->roce_wire_buf.clear();
        wire_append_raw(engine->roce_wire_buf, cache_key_hex, key_len);
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_SAVE_PREFIX_SSD) << 32u);
        ctrl[1] = session_id;
        ctrl[2] = static_cast<uint64_t>(key_len);
        ctrl[3] = engine->req_media_digest;
        ctrl[4] = static_cast<uint64_t>(engine->bypass_cache_read);
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK ||
            be_engine_roce_bcast_host_bytes(engine->eng, engine->roce_wire_buf.data(),
                                            engine->roce_wire_buf.size(), 0u) != BE_OK) {
            if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
            return BE_ERR_COMM_FAILED;
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    SessionRecord &rec = sit->second;
    /* Always save at emitted_pos (never kv_pos), excluding any unconsumed SpecDec lookahead tokens. */
    const uint32_t save_pos = rec.emitted_pos;
    uint64_t written = 0ULL;
    double save_ms = 0.0;
    int32_t rc = BE_OK;

    if (engine->has_verified_pool && rec.kv_tokens.size() >= save_pos) {
        const uint32_t base_hit = (rec.prefix_hit_tokens < save_pos) ? rec.prefix_hit_tokens : 0u;
        rc = be_engine_save_prefix_verified_slot(
            engine->eng,
            rec.slot_idx,
            rec.kv_tokens.data(),
            save_pos,
            base_hit,
            cache_key_hex,
            &written,
            &save_ms);
    } else {
        const std::string path = make_prefix_ssd_path(*engine, cache_key_hex);
        rc = be_engine_save_kv_ssd(engine->eng, path.c_str(), save_pos, &save_ms);
        if (rc == BE_OK) {
            written = query_file_size_bytes(path);
        }
    }
    if (rc != BE_OK) {
        if (out_stats) out_stats->status_code = rc;
        return rc;
    }

    if (rec.kv_tokens.size() >= save_pos) {
        engine->remember_key_tokens(cache_key_hex, rec.kv_tokens.data(), save_pos);
    }
    rec.prefix_hit_tokens = save_pos;
    engine->total_ssd_write_bytes += written;

    if (out_stats) {
        out_stats->emitted_count = 0u;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = 0u;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = save_ms * 1000.0;
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = written;
        out_stats->total_tokens_in_ctx = save_pos;
    }
    return BE_OK;
}

static int32_t load_prefix_ssd_locked(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats,
    bool use_prepeeked,
    int32_t prepeeked_prc,
    uint32_t prepeeked_restored,
    double prepeeked_ms)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_restored_tokens) *out_restored_tokens = 0u;

    if (!engine || !out_restored_tokens || !is_valid_cache_key(cache_key_hex)) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!engine->eng) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    if (engine->should_bcast_roce_op()) {
        int32_t peek_prc = BE_OK;
        uint32_t peek_restored = 0u;
        double peek_ms = 0.0;
        if (engine->has_verified_pool) {
            const auto tp0 = std::chrono::steady_clock::now();
            peek_prc = be_engine_peek_prefix_key_tokens(engine->eng, cache_key_hex, &peek_restored);
            peek_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            use_prepeeked = true;
            prepeeked_prc = peek_prc;
            prepeeked_restored = peek_restored;
            prepeeked_ms = peek_ms;
        }
        const uint32_t key_len = static_cast<uint32_t>(std::strlen(cache_key_hex));
        engine->roce_wire_buf.clear();
        wire_append_raw(engine->roce_wire_buf, cache_key_hex, key_len);
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_LOAD_PREFIX_SSD) << 32u);
        ctrl[1] = session_id;
        ctrl[2] = static_cast<uint64_t>(key_len) | (static_cast<uint64_t>(peek_restored) << 32u);
        ctrl[3] = engine->req_media_digest;
        ctrl[4] = static_cast<uint64_t>(engine->bypass_cache_read) |
                  (static_cast<uint64_t>(static_cast<uint32_t>(peek_prc)) << 32u);
        ctrl[5] = engine->has_verified_pool ? 1ULL : 0ULL;
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK ||
            be_engine_roce_bcast_host_bytes(engine->eng, engine->roce_wire_buf.data(),
                                            engine->roce_wire_buf.size(), 0u) != BE_OK) {
            if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
            return BE_ERR_COMM_FAILED;
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    SessionRecord *rec = nullptr;
    bool fresh = false;
    const int32_t arc = engine->acquire_session_slot(session_id, SlotMask128{}, &rec, &fresh);
    if (arc != BE_OK || !rec) {
        const int32_t err = (arc != BE_OK) ? arc : BE_ERR_DISPATCH_FAILED;
        if (out_stats) out_stats->status_code = err;
        return err;
    }
    if (!fresh) {
        const int32_t rrc = (engine->num_batch_slots <= 1u)
            ? be_engine_reset_state(engine->eng)
            : be_engine_reset_slot_state(engine->eng, rec->slot_idx);
        if (rrc != BE_OK) {
            if (out_stats) out_stats->status_code = rrc;
            return rrc;
        }
    }
    /* A caller may ask for several keys before it sends its prompt: the longest one counts. */
    const std::string earlier_key = rec->pending_restore_key;
    const uint32_t earlier_len =
        (rec->restored_prefix_pending && !rec->restored_verified_on_gpu) ? rec->pending_restore_len : 0u;
    rec->reset_inference_state();
    (void)be_engine_set_slot_media_digest(
        engine->eng, rec->slot_idx, engine->req_media_digest,
        (engine->req_media_digest != 0ULL) ? BE_PREFIX_FLAG_HAS_MEDIA : 0u);

    uint32_t restored = 0u;
    uint32_t found = 0u;
    uint64_t read_bytes = 0ULL;
    double load_ms = 0.0;

    if (engine->has_verified_pool) {
        /* Probe verified pool entry count; defer actual GPU KV upload until `prefill_ids` /
         * `prefill_sampled` supplies `prompt_ids` so 128-bit token hash AND `restored < prompt_len`
         * clamping are strictly enforced before touching GPU KV! */
        int32_t prc = BE_OK;
        if (use_prepeeked) {
            prc = prepeeked_prc;
            restored = prepeeked_restored;
            load_ms = prepeeked_ms;
        } else {
            const auto tp0 = std::chrono::steady_clock::now();
            prc = be_engine_peek_prefix_key_tokens(engine->eng, cache_key_hex, &restored);
            load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
        const bool keep_earlier = earlier_len > 0u && (prc != BE_OK || restored <= earlier_len);
        const uint32_t pending_len = keep_earlier ? earlier_len : (prc == BE_OK ? restored : 0u);
        rec->restored_prefix_pending = (pending_len > 0u);
        rec->restored_verified_on_gpu = false;
        rec->pending_restore_len = pending_len;
        rec->pending_restore_key = keep_earlier ? earlier_key : std::string(cache_key_hex);
        rec->emitted_pos = pending_len;
        rec->kv_pos = pending_len;
        rec->burst_base_pos = pending_len;
        if (prc != BE_OK) {
            if (out_stats) out_stats->status_code = prc;
            return prc;
        }
        found = restored;
        restored = 0u;
    } else {
        const std::string path = make_prefix_ssd_path(*engine, cache_key_hex);
        const int32_t rc = be_engine_load_kv_ssd(engine->eng, path.c_str(), &restored, &load_ms);
        if (rc != BE_OK) {
            if (out_stats) out_stats->status_code = rc;
            return rc;
        }
        read_bytes = query_file_size_bytes(path);
        engine->total_ssd_read_bytes += read_bytes;
        rec->restored_prefix_pending = (restored > 0u);
        rec->restored_verified_on_gpu = false;
        rec->pending_restore_len = restored;
        rec->pending_restore_key = cache_key_hex;
        rec->emitted_pos = restored;
        rec->kv_pos = restored;
        rec->burst_base_pos = restored;
        found = restored;
    }

    *out_restored_tokens = restored;
    if (out_stats) {
        out_stats->emitted_count = 0u;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = found;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = load_ms * 1000.0;
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = restored;
    }
    return BE_OK;
}

static int32_t reset_session_locked(
    be_engine_v2_t *engine,
    uint64_t session_id)
{
    if (!engine) return BE_ERR_INVALID_ARG;
    if (!engine->eng) return BE_ERR_UNAVAILABLE;

    if (engine->should_bcast_roce_op()) {
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_RESET_SESSION) << 32u);
        ctrl[1] = session_id;
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK) {
            return BE_ERR_COMM_FAILED;
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    if (session_id == 0ULL) {
        engine->sessions.clear();
        engine->slot_occupied.fill(false);
        engine->slot_owners.fill(0ULL);
        engine->last_emitted_token = -1;
        return be_engine_reset_state(engine->eng);
    }

    auto it = engine->sessions.find(session_id);
    if (it != engine->sessions.end()) {
        const uint32_t hw_slot = it->second.slot_idx;
        engine->sessions.erase(it);
        if (hw_slot < engine->num_batch_slots) {
            engine->slot_occupied[hw_slot] = false;
            engine->slot_owners[hw_slot] = 0ULL;
            const int32_t rc = (engine->num_batch_slots <= 1u)
                ? be_engine_reset_state(engine->eng)
                : be_engine_reset_slot_state(engine->eng, hw_slot);
            return rc;
        }
    }
    return BE_OK;
}

static int32_t eval_logits_locked(
    be_engine_v2_t *engine,
    uint64_t session_id,
    int32_t token_id,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats)
{
    if (out_vocab_len) *out_vocab_len = 0u;
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (!engine || !out_logits_f32 || vocab_cap == 0u || !out_vocab_len || token_id < 0) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!engine->eng || engine->info.vocab_size == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    if (static_cast<uint32_t>(token_id) >= engine->info.vocab_size) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    const uint64_t norm_sid = (session_id == 0ULL) ? 1ULL : session_id;
    auto pre_sit = engine->sessions.find(norm_sid);
    if (pre_sit != engine->sessions.end()) {
        const SessionRecord &pre_rec = pre_sit->second;
        if (pre_rec.append_blocked) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        const bool pre_reeval =
            pre_rec.just_prefilled &&
            (pre_rec.emitted_pos >= 1u) &&
            !pre_rec.kv_tokens.empty() &&
            (pre_rec.kv_tokens.back() == token_id);
        if (!pre_reeval &&
            !(pre_rec.kv_pos > pre_rec.emitted_pos && engine->is_recurrent_arch) &&
            pre_rec.emitted_pos >= engine->max_seq_len) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
    }

    if (engine->should_bcast_roce_op()) {
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_EVAL_LOGITS) << 32u);
        ctrl[1] = session_id;
        ctrl[2] = static_cast<uint64_t>(static_cast<uint32_t>(token_id)) |
                  (static_cast<uint64_t>(vocab_cap) << 32u);
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK) {
            if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
            return BE_ERR_COMM_FAILED;
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    const auto t0 = std::chrono::steady_clock::now();
    SessionRecord *rec_ptr = nullptr;
    auto sit = engine->sessions.find(norm_sid);
    if (sit == engine->sessions.end()) {
        bool evicted = false;
        const int32_t arc = engine->acquire_session_slot(norm_sid, SlotMask128{}, &rec_ptr, &evicted);
        if (arc != BE_OK || !rec_ptr) {
            const int32_t err = (arc != BE_OK) ? arc : BE_ERR_UNAVAILABLE;
            if (out_stats) out_stats->status_code = err;
            return err;
        }
        const int32_t rrc = (engine->num_batch_slots <= 1u)
            ? be_engine_reset_state(engine->eng)
            : be_engine_reset_slot_state(engine->eng, rec_ptr->slot_idx);
        if (rrc != BE_OK) {
            if (out_stats) out_stats->status_code = rrc;
            return rrc;
        }
    } else {
        rec_ptr = &sit->second;
    }

    SessionRecord &rec = *rec_ptr;
    if (rec.append_blocked) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    rec.lru_tick = ++engine->lru_clock;

    /* Discard any unconsumed SpecDec lookahead burst before step-by-step raw logits evaluation. */
    if (rec.kv_pos > rec.emitted_pos) {
        if (engine->is_recurrent_arch) {
            rec.append_blocked = true;
            rec.clear_burst();
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        rec.clear_burst();
        rec.kv_pos = rec.emitted_pos;
        rec.greedy_session_ready = false;
    } else {
        rec.clear_burst();
    }

    const bool was_just_prefilled = rec.just_prefilled;
    const bool reeval_prefill_tail =
        was_just_prefilled &&
        (rec.emitted_pos >= 1u) &&
        !rec.kv_tokens.empty() &&
        (rec.kv_tokens.back() == token_id);
    rec.just_prefilled = false;

    int32_t rc = BE_OK;
    if (reeval_prefill_tail) {
        /* Immediate post-prefill Token-#0 logits hook (`seed_tok == prompt_ids[prompt_len - 1]`):
         * Evaluate at exact RoPE position `emitted_pos - 1` without duplicating `seed_tok`! */
        rc = be_engine_prefill_logits(engine->eng, rec.slot_idx, rec.emitted_pos,
                                      out_logits_f32, vocab_cap, out_vocab_len);
        if (rc == BE_OK) {
            /* nothing to run */
        } else if (engine->is_recurrent_arch) {
            const int32_t rrc = (engine->num_batch_slots <= 1u)
                ? be_engine_reset_state(engine->eng)
                : be_engine_reset_slot_state(engine->eng, rec.slot_idx);
            if (rrc != BE_OK) {
                if (out_stats) out_stats->status_code = rrc;
                return rrc;
            }
            rc = be_engine_forward_logits_slot(
                engine->eng, rec.slot_idx, rec.kv_tokens.data(),
                static_cast<uint32_t>(rec.kv_tokens.size()), 0u,
                out_logits_f32, vocab_cap, out_vocab_len);
        } else {
            rc = be_engine_forward_logits_slot(
                engine->eng, rec.slot_idx, &token_id, 1u, rec.emitted_pos - 1u,
                out_logits_f32, vocab_cap, out_vocab_len);
        }
        if (rc != BE_OK) {
            if (out_stats) out_stats->status_code = rc;
            return rc;
        }
        rec.gen_only_tokens.clear();
    } else {
        if (rec.emitted_pos >= engine->max_seq_len) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        rc = be_engine_forward_logits_slot(
            engine->eng, rec.slot_idx, &token_id, 1u, rec.emitted_pos,
            out_logits_f32, vocab_cap, out_vocab_len);
        if (rc != BE_OK) {
            if (out_stats) out_stats->status_code = rc;
            return rc;
        }
        if (rec.kv_tokens.size() > rec.emitted_pos) {
            rec.kv_tokens.resize(rec.emitted_pos);
        }
        rec.kv_tokens.push_back(token_id);
        if (was_just_prefilled) {
            rec.gen_only_tokens.assign(1u, token_id);
        } else if (rec.emitted_pos > 0u) {
            rec.gen_only_tokens.push_back(token_id);
        }
        rec.emitted_pos += 1u;
        rec.kv_pos = rec.emitted_pos;
        rec.last_token = token_id;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->emitted_count = 1u;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = 0u;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = rec.emitted_pos;
    }
    return BE_OK;
}

static int32_t decode_batch_v2_locked(
    be_engine_v2_t *engine,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (!engine || slot_count == 0u || slot_count > kSparkMaxBatchV2 ||
        !session_ids || !last_tokens || !out_tokens) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!engine->eng || engine->info.vocab_size == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    if (slot_count > engine->num_batch_slots) {
        if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
        return BE_ERR_UNSUPPORTED;
    }

    SessionRecord *recs[kSparkMaxBatchV2]{};
    SlotMask128 seen_slots;
    for (uint32_t b = 0u; b < slot_count; ++b) {
        const int32_t lt = last_tokens[b];
        if (lt < 0 || static_cast<uint32_t>(lt) >= engine->info.vocab_size) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        const uint64_t norm_sid = (session_ids[b] == 0ULL) ? 1ULL : session_ids[b];
        auto sit = engine->sessions.find(norm_sid);
        if (sit == engine->sessions.end()) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        SessionRecord &rec = sit->second;
        if (rec.append_blocked || rec.emitted_pos >= engine->max_seq_len || rec.slot_idx >= engine->num_batch_slots) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        if (seen_slots.test(rec.slot_idx)) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        seen_slots.set(rec.slot_idx);
        recs[b] = &rec;
    }

    if (engine->should_bcast_roce_op()) {
        engine->roce_wire_buf.clear();
        wire_append_raw(engine->roce_wire_buf, session_ids, static_cast<size_t>(slot_count) * sizeof(uint64_t));
        wire_append_raw(engine->roce_wire_buf, last_tokens, static_cast<size_t>(slot_count) * sizeof(int32_t));
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_DECODE_BATCH) << 32u);
        ctrl[1] = static_cast<uint64_t>(slot_count);
        ctrl[2] = static_cast<uint64_t>(engine->roce_wire_buf.size());
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK ||
            be_engine_roce_bcast_host_bytes(engine->eng, engine->roce_wire_buf.data(),
                                            engine->roce_wire_buf.size(), 0u) != BE_OK) {
            if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
            return BE_ERR_COMM_FAILED;
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    const auto t0 = std::chrono::steady_clock::now();
    be_spark_batch_slot_req_t reqs[kSparkMaxBatchV2]{};

    for (uint32_t b = 0u; b < slot_count; ++b) {
        SessionRecord &rec = *recs[b];
        if (rec.kv_pos > rec.emitted_pos) {
            if (engine->is_recurrent_arch) {
                rec.append_blocked = true;
                rec.clear_burst();
                if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
                return BE_ERR_INVALID_ARG;
            }
            rec.clear_burst();
            rec.kv_pos = rec.emitted_pos;
            rec.greedy_session_ready = false;
        } else {
            rec.clear_burst();
        }
        rec.just_prefilled = false;
        rec.lru_tick = ++engine->lru_clock;

        be_spark_batch_slot_req_t &rq = reqs[b];
        rq.slot_idx = rec.slot_idx;
        rq.start_pos = rec.emitted_pos;
        rq.token_count = 1u;
        rq.tokens = &last_tokens[b];
        rq.gen_hist = rec.gen_only_tokens.empty() ? nullptr : rec.gen_only_tokens.data();
        rq.gen_hist_len = static_cast<uint32_t>(rec.gen_only_tokens.size());
        rq.sampling = rec.has_sampling_cfg ? &rec.sampling_cfg : nullptr;
        rq.rng_seed_override = 0ULL;
        rq.use_rng_override = 0u;
    }

    const int32_t rc = be_engine_step_multi_slot_async(
        engine->eng, reqs, slot_count, nullptr, out_tokens, nullptr);
    if (rc != BE_OK) {
        if (out_stats) out_stats->status_code = rc;
        return rc;
    }
    const int32_t trc = roce_sync_tokens_locked(engine, out_tokens, slot_count);
    if (trc != BE_OK) {
        if (out_stats) out_stats->status_code = trc;
        return trc;
    }

    uint64_t total_ctx = 0ULL;
    for (uint32_t b = 0u; b < slot_count; ++b) {
        SessionRecord &rec = *recs[b];
        if (rec.kv_tokens.size() > rec.emitted_pos) {
            rec.kv_tokens.resize(rec.emitted_pos);
        }
        rec.kv_tokens.push_back(last_tokens[b]);
        rec.gen_only_tokens.push_back(out_tokens[b]);
        rec.emitted_pos += 1u;
        rec.kv_pos = rec.emitted_pos;
        rec.last_token = out_tokens[b];
        engine->last_emitted_token = out_tokens[b];
        total_ctx += rec.emitted_pos;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->emitted_count = slot_count;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = 0u;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = total_ctx;
    }
    return BE_OK;
}

static int32_t decode_batch_sampled_v2_locked(
    be_engine_v2_t *engine,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const BeSampleParams *slot_params,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (!engine || slot_count == 0u || slot_count > kSparkMaxBatchV2 ||
        !session_ids || !last_tokens || !slot_params || !out_tokens) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    float eff_top_ps[kSparkMaxBatchV2]{};
    float eff_reps[kSparkMaxBatchV2]{};
    bool need_pen_or_fsm = false;

    for (uint32_t b = 0u; b < slot_count; ++b) {
        const BeSampleParams &sp = slot_params[b];
        uint32_t hdr_size = 0u;
        uint32_t hdr_ver  = 0u;
        const auto *raw = reinterpret_cast<const uint8_t *>(&sp);
        std::memcpy(&hdr_size, raw, sizeof(hdr_size));
        std::memcpy(&hdr_ver, raw + sizeof(hdr_size), sizeof(hdr_ver));
        if ((hdr_size != 0u || hdr_ver != 0u) &&
            (hdr_size != static_cast<uint32_t>(sizeof(BeSampleParams)) ||
             hdr_ver != BLOODENGINE_ABI_VERSION_V2)) {
            if (out_stats) out_stats->status_code = BE_ERR_ABI_MISMATCH;
            return BE_ERR_ABI_MISMATCH;
        }
        if (!std::isfinite(sp.temperature) || sp.temperature < 0.0f) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        const float eff_top_p = (sp.top_p == 0.0f) ? 1.0f : sp.top_p;
        if (!std::isfinite(eff_top_p) || eff_top_p <= 0.0f || eff_top_p > 1.0f) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        if (!std::isfinite(sp.min_p) || sp.min_p < 0.0f || sp.min_p > 1.0f) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        const float eff_rep = (sp.repetition_penalty == 0.0f) ? 1.0f : sp.repetition_penalty;
        if (!std::isfinite(eff_rep) || eff_rep < 0.0f ||
            !std::isfinite(sp.frequency_penalty) || !std::isfinite(sp.presence_penalty)) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        if (sp.fsm_bitmask_words > 0u && sp.fsm_bitmask_ptr == 0ULL) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        eff_top_ps[b] = eff_top_p;
        eff_reps[b]   = eff_rep;
        if (eff_rep != 1.0f || sp.frequency_penalty != 0.0f || sp.presence_penalty != 0.0f ||
            sp.fsm_bitmask_words > 0u) {
            need_pen_or_fsm = true;
        }
    }

    if (!engine->eng || engine->info.vocab_size == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }
    const bool seats_share = be_engine_slots_share_pass(engine->eng) != 0u;
    bool refused = slot_count > engine->num_batch_slots;
    for (uint32_t b = 0u; seats_share && b < slot_count; ++b) {
        const BeSampleParams &sp = slot_params[b];
        refused |= (sp.temperature <= 0.0f || sp.top_k == 1u) && eff_reps[b] == 1.0f && sp.frequency_penalty == 0.0f &&
                   sp.presence_penalty == 0.0f && sp.fsm_bitmask_words == 0u;
    }
    if (refused) {
        if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
        return BE_ERR_UNSUPPORTED;
    }
    need_pen_or_fsm |= seats_share;

    const uint32_t max_fsm_words = ((engine->info.vocab_size + 31u) >> 5u) + 64u;
    SessionRecord *recs[kSparkMaxBatchV2]{};
    SlotMask128 seen_slots;

    for (uint32_t b = 0u; b < slot_count; ++b) {
        const BeSampleParams &sp = slot_params[b];
        if (sp.fsm_bitmask_words > max_fsm_words) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        const int32_t lt = last_tokens[b];
        if (lt < 0 || static_cast<uint32_t>(lt) >= engine->info.vocab_size) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        uint64_t norm_sid = session_ids[b];
        if (norm_sid == 0ULL) norm_sid = (sp.session_id != 0ULL) ? sp.session_id : 1ULL;
        auto sit = engine->sessions.find(norm_sid);
        if (sit == engine->sessions.end()) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        SessionRecord &rec = sit->second;
        if (rec.append_blocked || rec.emitted_pos >= engine->max_seq_len || rec.slot_idx >= engine->num_batch_slots) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        if (seen_slots.test(rec.slot_idx)) {
            if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
            return BE_ERR_INVALID_ARG;
        }
        seen_slots.set(rec.slot_idx);
        recs[b] = &rec;
    }

    if (engine->should_bcast_roce_op()) {
        engine->roce_wire_buf.clear();
        wire_append_raw(engine->roce_wire_buf, session_ids, static_cast<size_t>(slot_count) * sizeof(uint64_t));
        wire_append_raw(engine->roce_wire_buf, last_tokens, static_cast<size_t>(slot_count) * sizeof(int32_t));
        for (uint32_t b = 0u; b < slot_count; ++b) {
            BeSampleParams wp = slot_params[b];
            if (wp.fsm_bitmask_ptr == 0ULL) wp.fsm_bitmask_words = 0u;
            wp.fsm_bitmask_ptr = 0ULL;
            wire_append_raw(engine->roce_wire_buf, &wp, sizeof(wp));
        }
        for (uint32_t b = 0u; b < slot_count; ++b) {
            const BeSampleParams &sp = slot_params[b];
            if (sp.fsm_bitmask_words > 0u && sp.fsm_bitmask_ptr != 0ULL) {
                const auto *fp = reinterpret_cast<const uint32_t *>(static_cast<uintptr_t>(sp.fsm_bitmask_ptr));
                wire_append_raw(engine->roce_wire_buf, fp, static_cast<size_t>(sp.fsm_bitmask_words) * sizeof(uint32_t));
            }
        }
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_DECODE_BATCH_SAMPLED) << 32u);
        ctrl[1] = static_cast<uint64_t>(slot_count);
        ctrl[2] = static_cast<uint64_t>(engine->roce_wire_buf.size());
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK ||
            be_engine_roce_bcast_host_bytes(engine->eng, engine->roce_wire_buf.data(),
                                            engine->roce_wire_buf.size(), 0u) != BE_OK) {
            if (out_stats) out_stats->status_code = BE_ERR_COMM_FAILED;
            return BE_ERR_COMM_FAILED;
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    const auto t0 = std::chrono::steady_clock::now();
    be_spark_batch_sampled_slot_t slots[kSparkMaxBatchV2]{};
    be_spark_batch_slot_req_t reqs[kSparkMaxBatchV2]{};
    be_sampling_desc_v2_t sdescs[kSparkMaxBatchV2]{};

    for (uint32_t b = 0u; b < slot_count; ++b) {
        const BeSampleParams &sp = slot_params[b];
        const int32_t lt = last_tokens[b];
        SessionRecord &rec = *recs[b];

        if (rec.kv_pos > rec.emitted_pos) {
            if (engine->is_recurrent_arch) {
                rec.append_blocked = true;
                rec.clear_burst();
                if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
                return BE_ERR_INVALID_ARG;
            }
            rec.clear_burst();
            rec.kv_pos = rec.emitted_pos;
            rec.greedy_session_ready = false;
        } else {
            rec.clear_burst();
        }
        rec.just_prefilled = false;
        rec.lru_tick = ++engine->lru_clock;

        if (!need_pen_or_fsm) {
            be_spark_batch_sampled_slot_t &sl = slots[b];
            sl.slot_idx    = rec.slot_idx;
            sl.start_pos   = rec.emitted_pos;
            sl.token_id    = lt;
            sl.top_k       = sp.top_k;
            sl.temperature = sp.temperature;
            sl.top_p       = eff_top_ps[b];
            sl.min_p       = sp.min_p;
            sl.reserved0   = 0u;
            sl.session_id  = 0ULL;
            sl.seed        = sp.rng_seed;
        } else {
            be_sampling_desc_v2_t &sd = sdescs[b];
            sd.abi_version        = BLOODENGINE_ABI_V2;
            sd.temperature        = sp.temperature;
            sd.top_p              = eff_top_ps[b];
            sd.top_k              = sp.top_k;
            sd.min_p              = sp.min_p;
            sd.repetition_penalty = eff_reps[b];
            sd.frequency_penalty  = sp.frequency_penalty;
            sd.presence_penalty   = sp.presence_penalty;
            sd.fsm_bitmask_words  = sp.fsm_bitmask_words;
            sd.fsm_bitmask_ptr    = sp.fsm_bitmask_ptr;
            sd.rng_seed           = sp.rng_seed;

            be_spark_batch_slot_req_t &rq = reqs[b];
            rq.slot_idx          = rec.slot_idx;
            rq.start_pos         = rec.emitted_pos;
            rq.token_count       = 1u;
            rq.tokens            = &last_tokens[b];
            rq.gen_hist          = rec.gen_only_tokens.empty() ? nullptr : rec.gen_only_tokens.data();
            rq.gen_hist_len      = static_cast<uint32_t>(rec.gen_only_tokens.size());
            rq.sampling          = &sd;
            rq.rng_seed_override = sp.rng_seed;
            rq.use_rng_override  = 1u;
        }
    }

    const int32_t rc = !need_pen_or_fsm
        ? be_engine_step_multi_slot_sampled(engine->eng, slots, slot_count, out_tokens)
        : be_engine_step_multi_slot_async(engine->eng, reqs, slot_count, nullptr, out_tokens, nullptr);
    if (rc != BE_OK) {
        if (out_stats) out_stats->status_code = rc;
        return rc;
    }
    const int32_t trc = roce_sync_tokens_locked(engine, out_tokens, slot_count);
    if (trc != BE_OK) {
        if (out_stats) out_stats->status_code = trc;
        return trc;
    }

    uint64_t total_ctx = 0ULL;
    for (uint32_t b = 0u; b < slot_count; ++b) {
        SessionRecord &rec = *recs[b];
        if (rec.kv_tokens.size() > rec.emitted_pos) {
            rec.kv_tokens.resize(rec.emitted_pos);
        }
        rec.kv_tokens.push_back(last_tokens[b]);
        rec.gen_only_tokens.push_back(out_tokens[b]);
        rec.emitted_pos += 1u;
        rec.kv_pos = rec.emitted_pos;
        rec.last_token = out_tokens[b];
        engine->last_emitted_token = out_tokens[b];
        total_ctx += rec.emitted_pos;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->emitted_count = slot_count;
        out_stats->specdec_accepted = 0u;
        out_stats->prefix_hit_tokens = 0u;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = total_ctx;
    }
    return BE_OK;
}

static int32_t step_batch_locked(
    be_engine_v2_t *engine,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const uint32_t *max_out,
    int32_t *out_tokens,
    uint32_t *out_counts,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_vocab_len) *out_vocab_len = 0u;
    const auto fail = [&](int32_t rc) {
        if (out_stats) out_stats->status_code = rc;
        return rc;
    };
    const bool want_logits = (vocab_cap > 0u);
    if (!engine || slot_count == 0u || slot_count > BE_STEP_BATCH_MAX_SLOTS || !session_ids || !last_tokens) {
        return fail(BE_ERR_INVALID_ARG);
    }
    if (want_logits ? (!out_logits_f32 || !out_vocab_len) : (!max_out || !out_tokens || !out_counts)) {
        return fail(BE_ERR_INVALID_ARG);
    }
    if (!engine->eng || engine->info.vocab_size == 0u) return fail(BE_ERR_UNAVAILABLE);
    if (slot_count > engine->num_batch_slots || be_engine_slots_share_pass(engine->eng) == 0u) {
        return fail(BE_ERR_UNSUPPORTED);
    }

    /* Look at every chat before any of them moves. */
    const auto t0 = std::chrono::steady_clock::now();
    SessionRecord *recs[BE_STEP_BATCH_MAX_SLOTS]{};
    SlotMask128 seen;
    for (uint32_t b = 0u; b < slot_count; ++b) {
        if (last_tokens[b] < 0 || static_cast<uint32_t>(last_tokens[b]) >= engine->info.vocab_size ||
            (!want_logits && max_out[b] == 0u)) {
            return fail(BE_ERR_INVALID_ARG);
        }
        auto sit = engine->sessions.find((session_ids[b] == 0ULL) ? 1ULL : session_ids[b]);
        if (sit == engine->sessions.end()) return fail(BE_ERR_INVALID_ARG);
        SessionRecord &rec = sit->second;
        if (rec.append_blocked || rec.emitted_pos >= engine->max_seq_len || rec.slot_idx >= engine->num_batch_slots ||
            seen.test(rec.slot_idx)) {
            return fail(BE_ERR_INVALID_ARG);
        }
        if (rec.burst_available() > 0u && (want_logits || last_tokens[b] != rec.last_token)) {
            return fail(want_logits ? BE_ERR_UNAVAILABLE : BE_ERR_UNSUPPORTED);
        }
        if (!want_logits && rec.has_sampling_cfg &&
            !bloodengine::spark::sampling::sampling_is_unconstrained_greedy(&rec.sampling_cfg)) {
            return fail(BE_ERR_UNSUPPORTED);
        }
        seen.set(rec.slot_idx);
        recs[b] = &rec;
    }

    if (engine->should_bcast_roce_op()) {
        engine->roce_wire_buf.clear();
        wire_append_raw(engine->roce_wire_buf, session_ids, static_cast<size_t>(slot_count) * sizeof(uint64_t));
        wire_append_raw(engine->roce_wire_buf, last_tokens, static_cast<size_t>(slot_count) * sizeof(int32_t));
        if (!want_logits) {
            wire_append_raw(engine->roce_wire_buf, max_out, static_cast<size_t>(slot_count) * sizeof(uint32_t));
        }
        uint64_t ctrl[8]{};
        ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_STEP_BATCH) << 32u);
        ctrl[1] = static_cast<uint64_t>(slot_count);
        ctrl[2] = want_logits ? static_cast<uint64_t>(vocab_cap) : 0ULL;
        ctrl[3] = static_cast<uint64_t>(engine->roce_wire_buf.size());
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK ||
            be_engine_roce_bcast_host_bytes(engine->eng, engine->roce_wire_buf.data(),
                                            engine->roce_wire_buf.size(), 0u) != BE_OK) {
            return fail(BE_ERR_COMM_FAILED);
        }
    }
    ScopedRoceOpGuard roce_guard(engine->roce_op_active);

    be_spark_seat_step_t steps[BE_STEP_BATCH_MAX_SLOTS]{};
    uint32_t who[BE_STEP_BATCH_MAX_SLOTS]{};
    uint32_t n_run = 0u;
    for (uint32_t b = 0u; b < slot_count; ++b) {
        if (!want_logits && recs[b]->burst_available() > 0u) continue;
        be_spark_seat_step_t &st = steps[n_run];
        st.slot_idx  = recs[b]->slot_idx;
        st.pos       = recs[b]->emitted_pos;
        st.cur_token = last_tokens[b];
        st.max_emit  = want_logits ? 1u : std::min<uint32_t>(max_out[b], BE_STEP_BATCH_MAX_TOKENS);
        who[n_run++] = b;
    }

    int32_t  toks[BE_STEP_BATCH_MAX_SLOTS * BE_STEP_BATCH_MAX_TOKENS]{};
    uint32_t cnts[BE_STEP_BATCH_MAX_SLOTS]{};
    uint32_t drf[BE_STEP_BATCH_MAX_SLOTS]{};
    uint32_t acc[BE_STEP_BATCH_MAX_SLOTS]{};
    if (n_run > 0u) {
        const int32_t rc = want_logits
            ? be_engine_logits_multi_slot(engine->eng, steps, n_run, out_logits_f32, vocab_cap, out_vocab_len)
            : be_engine_decode_multi_slot_greedy(engine->eng, steps, n_run, engine->spec_enabled ? 1u : 0u,
                                                 toks, cnts, drf, acc);
        if (rc != BE_OK) return fail(rc == BE_ERR_UNAVAILABLE ? BE_ERR_UNSUPPORTED : rc);
    }

    uint64_t total_ctx = 0ULL;
    uint32_t total_out = 0u;
    uint32_t total_acc = 0u;
    for (uint32_t r = 0u; r < n_run; ++r) {
        const uint32_t b = who[r];
        SessionRecord &rec = *recs[b];
        rec.clear_burst();
        rec.just_prefilled = false;
        rec.kv_tokens.resize(rec.emitted_pos);
        rec.kv_tokens.push_back(last_tokens[b]);
        if (want_logits) {
            rec.gen_only_tokens.push_back(last_tokens[b]);
            rec.last_token = last_tokens[b];
            rec.emitted_pos += 1u;
            total_out += 1u;
        } else {
            const uint32_t n = cnts[r];
            const int32_t *t = toks + static_cast<size_t>(r) * BE_STEP_BATCH_MAX_TOKENS;
            for (uint32_t k = 0u; k < n; ++k) {
                out_tokens[b * BE_STEP_BATCH_MAX_TOKENS + k] = t[k];
                rec.gen_only_tokens.push_back(t[k]);
                if (k + 1u < n) rec.kv_tokens.push_back(t[k]);
            }
            out_counts[b] = n;
            rec.last_token = t[n - 1u];
            rec.emitted_pos += n;
            rec.spec_drafted += drf[r];
            rec.spec_accepted += acc[r];
            engine->total_spec_drafted += drf[r];
            engine->total_spec_accepted += acc[r];
            total_out += n;
            total_acc += acc[r];
        }
        rec.kv_pos = rec.emitted_pos;
        rec.lru_tick = ++engine->lru_clock;
        engine->last_emitted_token = rec.last_token;
    }
    if (!want_logits) {
        for (uint32_t b = 0u; b < slot_count; ++b) {
            SessionRecord &rec = *recs[b];
            if (rec.burst_available() == 0u) continue;
            be_session_step_out_v2_t one{};
            uint32_t want = std::min<uint32_t>(max_out[b], BE_STEP_BATCH_MAX_TOKENS);
            want = std::min<uint32_t>(want, rec.burst_available());
            const int32_t rc = decode_session_locked(engine, (session_ids[b] == 0ULL) ? 1ULL : session_ids[b],
                                                     last_tokens[b], nullptr,
                                                     out_tokens + b * BE_STEP_BATCH_MAX_TOKENS, want, &one);
            if (rc != BE_OK) return fail(rc);
            out_counts[b] = one.emitted_count;
            total_out += one.emitted_count;
        }
    }
    for (uint32_t b = 0u; b < slot_count; ++b) total_ctx += recs[b]->emitted_pos;

    if (out_stats) {
        out_stats->emitted_count = total_out;
        out_stats->specdec_accepted = total_acc;
        out_stats->status_code = BE_OK;
        out_stats->ttft_or_step_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
        out_stats->phys_footprint_bytes = query_process_rss_bytes();
        out_stats->kv_bytes_resident = engine->info.kv_bytes;
        out_stats->ssd_read_bytes = engine->total_ssd_read_bytes;
        out_stats->ssd_write_bytes = engine->total_ssd_write_bytes;
        out_stats->total_tokens_in_ctx = total_ctx;
    }
    return BE_OK;
}

static int32_t execute_submit_step_worker_locked(
    be_engine_v2_t *engine,
    uint32_t active_slots,
    uint32_t total_tokens,
    const uint8_t *payload,
    size_t payload_bytes,
    std::vector<UnpackedSampling> &samp_scratch,
    std::vector<int32_t> &tok_scratch,
    std::vector<int32_t> &out_tok_scratch)
{
    if (!engine || !engine->eng || active_slots == 0u || active_slots > kSparkMaxBatchV2 ||
        active_slots > engine->num_batch_slots || total_tokens == 0u) {
        return BE_ERR_INVALID_ARG;
    }
    const uint8_t *p = payload;
    const uint8_t *end = payload + payload_bytes;

    std::array<Srv2SubmitSlotHdr, kSparkMaxBatchV2> hdrs{};
    if (!wire_read_raw(p, end, hdrs.data(), static_cast<size_t>(active_slots) * sizeof(Srv2SubmitSlotHdr))) {
        return BE_ERR_COMM_FAILED;
    }
    tok_scratch.resize(total_tokens);
    if (!wire_read_raw(p, end, tok_scratch.data(), static_cast<size_t>(total_tokens) * sizeof(int32_t))) {
        return BE_ERR_COMM_FAILED;
    }
    if (samp_scratch.size() < active_slots) samp_scratch.resize(active_slots);
    for (uint32_t b = 0u; b < active_slots; ++b) {
        if (hdrs[b].has_bound_sampling != 0u) {
            if (!unpack_sampling_wire(p, end, samp_scratch[b])) return BE_ERR_COMM_FAILED;
        }
    }

    ScopedRoceOpGuard roce_guard(engine->roce_op_active);
    SlotMask128 pinned_mask{};
    be_spark_batch_slot_req_t reqs[kSparkMaxBatchV2]{};
    SessionRecord *recs[kSparkMaxBatchV2]{};
    uint32_t tok_cursor = 0u;

    for (uint32_t b = 0u; b < active_slots; ++b) {
        const Srv2SubmitSlotHdr &h = hdrs[b];
        if (h.token_count == 0u || tok_cursor + h.token_count > total_tokens) return BE_ERR_INVALID_ARG;

        SessionRecord *rec = nullptr;
        bool fresh = false;
        const int32_t arc = engine->acquire_session_slot(h.session_id, pinned_mask, &rec, &fresh);
        if (arc != BE_OK || !rec) return (arc != BE_OK) ? arc : BE_ERR_DISPATCH_FAILED;
        pinned_mask.set(rec->slot_idx);
        recs[b] = rec;

        if (h.start_pos == 0u && !fresh && rec->emitted_pos > 0u) {
            const int32_t rrc = (engine->num_batch_slots <= 1u)
                ? be_engine_reset_state(engine->eng)
                : be_engine_reset_slot_state(engine->eng, rec->slot_idx);
            if (rrc != BE_OK) return rrc;
            rec->reset_inference_state();
        }

        const be_sampling_desc_v2_t *slot_samp = nullptr;
        if (h.has_bound_sampling != 0u) {
            slot_samp = &samp_scratch[b].desc;
        } else if (rec->has_sampling_cfg) {
            slot_samp = &rec->sampling_cfg;
        }

        rec->just_prefilled = false;
        be_spark_batch_slot_req_t &sr = reqs[b];
        std::memset(&sr, 0, sizeof(sr));
        sr.slot_idx     = rec->slot_idx;
        sr.start_pos    = h.start_pos;
        sr.token_count  = h.token_count;
        sr.tokens       = tok_scratch.data() + tok_cursor;
        sr.gen_hist     = (h.start_pos == 0u || rec->gen_only_tokens.empty())
                          ? nullptr : rec->gen_only_tokens.data();
        sr.gen_hist_len = (h.start_pos == 0u)
                          ? 0u : static_cast<uint32_t>(rec->gen_only_tokens.size());
        sr.sampling     = slot_samp;
        if (h.use_rng_override != 0u) {
            sr.rng_seed_override = h.rng_seed_override;
            sr.use_rng_override  = 1u;
        }
        tok_cursor += h.token_count;
    }

    if (out_tok_scratch.size() < active_slots) out_tok_scratch.resize(active_slots, -1);
    const int32_t xrc = be_engine_step_multi_slot_async(
        engine->eng, reqs, active_slots, nullptr, out_tok_scratch.data(), nullptr);
    if (xrc != BE_OK) return xrc;

    const int32_t trc = roce_sync_tokens_locked(engine, out_tok_scratch.data(), active_slots);
    if (trc != BE_OK) return trc;

    tok_cursor = 0u;
    for (uint32_t b = 0u; b < active_slots; ++b) {
        const Srv2SubmitSlotHdr &h = hdrs[b];
        SessionRecord &rec = *recs[b];
        const int32_t emitted_tok = out_tok_scratch[b];
        engine->last_emitted_token = emitted_tok;
        if (rec.kv_tokens.size() > h.start_pos) {
            rec.kv_tokens.resize(h.start_pos);
        } else if (rec.kv_tokens.size() < h.start_pos) {
            rec.kv_tokens.resize(h.start_pos, 0);
        }
        rec.kv_tokens.insert(rec.kv_tokens.end(),
                             tok_scratch.data() + tok_cursor,
                             tok_scratch.data() + tok_cursor + h.token_count);
        if (h.start_pos == 0u) rec.gen_only_tokens.clear();
        rec.gen_only_tokens.push_back(emitted_tok);
        rec.emitted_pos = h.start_pos + h.token_count;
        rec.kv_pos = rec.emitted_pos;
        rec.last_token = emitted_tok;
        rec.clear_burst();
        rec.greedy_session_ready = false;
        rec.lru_tick = ++engine->lru_clock;
        tok_cursor += h.token_count;
    }
    return BE_OK;
}

extern "C" {

uint32_t be_engine_v2_abi_version(void) {
    return BLOODENGINE_ABI_V2;
}

uint64_t be_process_phys_footprint_bytes(void) {
    return query_process_rss_bytes();
}

be_app_nap_token_t be_app_nap_begin_v2(const char *reason_utf8) {
    (void)reason_utf8;
    return 1ULL;
}

void be_app_nap_end_v2(be_app_nap_token_t token) {
    (void)token;
}

int32_t be_engine_v2_create_configured(
    uint32_t backend_kind,
    const be_runtime_config_v2_t *cfg,
    be_engine_v2_t **out_engine)
{
    if (!out_engine) return BE_ERR_INVALID_ARG;
    *out_engine = nullptr;

    if (backend_kind != static_cast<uint32_t>(BE_BACKEND_CUDA_SPARK)) {
        return BE_ERR_INVALID_ARG;
    }
    if (!cfg) return BE_ERR_INVALID_ARG;
    if (cfg->abi_version != BLOODENGINE_ABI_V2) return BE_ERR_ABI_MISMATCH;
    if ((cfg->reserved0 >> 24u) != 0u || cfg->reserved1 > 65535u) return BE_ERR_INVALID_ARG;
    if (cfg->kv_mode > BE_KV_MODE_FP4) return BE_ERR_INVALID_ARG;
    if (cfg->expert_offload_mode > BE_EXPERT_OFFLOAD_SSD) return BE_ERR_INVALID_ARG;
    if (cfg->prefix_cache_mode > BE_PREFIX_CACHE_SSD) return BE_ERR_INVALID_ARG;
    if (cfg->engram_mode > BE_ENGRAM_MODE_VRAM) return BE_ERR_INVALID_ARG;
    if (cfg->ple_mode > BE_PLE_MODE_VRAM) return BE_ERR_INVALID_ARG;
    if (cfg->spec_mode > BE_SPEC_MODE_SAM) return BE_ERR_INVALID_ARG;
    if (cfg->max_batch > kSparkMaxBatchV2) return BE_ERR_INVALID_ARG;

    const char *model_dir = ptr_to_cstr(cfg->model_dir_ptr);
    if (!model_dir || model_dir[0] == '\0') return BE_ERR_INVALID_ARG;

    const uint32_t cfg_tp_world  = cfg->reserved0 & 0xFFu;
    const uint32_t cfg_tp_rank   = (cfg->reserved0 >> 8u) & 0xFFu;
    const uint32_t cfg_dcp_size  = (cfg->reserved0 >> 16u) & 0xFFu;
    const uint32_t cfg_roce_port = cfg->reserved1 & 0xFFFFu;

    uint32_t tp_world_size = 1u;
    uint32_t tp_rank = 0u;
    uint32_t dcp_size = 1u;
    uint32_t roce_port = 29520u;
    uint32_t env_val = 0u;

    if (cfg_tp_world > 0u) {
        tp_world_size = cfg_tp_world;
        tp_rank = cfg_tp_rank;
    } else {
        if (parse_env_u32("BE_TP_WORLD_SIZE", &env_val) && env_val > 0u) {
            tp_world_size = env_val;
        }
        if (parse_env_u32("BE_TP_RANK", &env_val)) {
            tp_rank = env_val;
        }
    }
    if (cfg_dcp_size > 0u) {
        dcp_size = cfg_dcp_size;
    } else if (parse_env_u32("BE_DCP_SIZE", &env_val) && env_val > 0u) {
        dcp_size = env_val;
    }
    if (cfg_roce_port > 0u) {
        roce_port = cfg_roce_port;
    } else if (parse_env_u32("BE_ROCE_PORT", &env_val) && env_val > 0u && env_val <= 65535u) {
        roce_port = env_val;
    }
    if (tp_world_size < 1u || tp_world_size > 4u || tp_rank >= tp_world_size) {
        return BE_ERR_INVALID_ARG;
    }
    if (dcp_size < 1u || dcp_size > 4u) {
        return BE_ERR_INVALID_ARG;
    }

    std::unique_ptr<be_engine_v2_s> st(new (std::nothrow) be_engine_v2_s());
    if (!st) return BE_ERR_ALLOC_FAILED;

    st->cfg = *cfg;
    st->model_dir = model_dir;
    if (const char *p = ptr_to_cstr(cfg->draft_dir_ptr); p && p[0] != '\0') st->draft_dir = p;
    if (const char *p = ptr_to_cstr(cfg->prefix_cache_dir_ptr); p && p[0] != '\0') st->prefix_cache_dir = p;
    if (const char *p = ptr_to_cstr(cfg->expert_ssd_dir_ptr); p && p[0] != '\0') st->expert_ssd_dir = p;
    if (const char *p = ptr_to_cstr(cfg->engram_dir_ptr); p && p[0] != '\0') st->engram_dir = p;
    if (const char *p = ptr_to_cstr(cfg->reserved_ptrs[0]); p && p[0] != '\0') {
        st->peer_host = p;
    } else if (const char *env_peer = std::getenv("BE_PEER_HOST"); env_peer && env_peer[0] != '\0') {
        st->peer_host = env_peer;
    }
    if (const uint64_t chunk = cfg->reserved_ptrs[1]; chunk > 0u) { /* --prefill-chunk wins over the variable */
        setenv("BE_PREFILL_CHUNK", std::to_string(std::clamp<uint64_t>(chunk, 256u, 32768u)).c_str(), 1);
    }
    st->tp_world_size = tp_world_size;
    st->tp_rank = tp_rank;
    st->dcp_size = dcp_size;
    st->roce_port = roce_port;

    be_engine_opts_t opts{};
    opts.struct_size = static_cast<uint32_t>(sizeof(be_engine_opts_t));
    opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    opts.model_path = st->model_dir.c_str();

    if (cfg->kv_mode == BE_KV_MODE_BF16) {
        opts.kv_mode = static_cast<uint32_t>(BE_KV_BF16);
    } else if (cfg->kv_mode == BE_KV_MODE_TQ4 || cfg->kv_mode == BE_KV_MODE_FP4) {
        opts.kv_mode = static_cast<uint32_t>(BE_KV_TQ4);
        if (!std::getenv("BE_MLA_KV_INT4")) {
            setenv("BE_MLA_KV_INT4", "1", 0);
        }
    } else {
        opts.kv_mode = static_cast<uint32_t>(BE_KV_FP8_DEFAULT);
    }

    if (cfg->expert_offload_mode == BE_EXPERT_OFFLOAD_OFF) {
        setenv("BE_EXPERT_OFFLOAD", "off", 0);
    } else if (cfg->expert_offload_mode == BE_EXPERT_OFFLOAD_RAM) {
        setenv("BE_EXPERT_OFFLOAD", "ram", 0);
    } else if (cfg->expert_offload_mode == BE_EXPERT_OFFLOAD_SSD) {
        setenv("BE_EXPERT_OFFLOAD", "ssd", 0);
    }
    if (!st->expert_ssd_dir.empty()) {
        setenv("BE_EXPERT_SSD_DIR", st->expert_ssd_dir.c_str(), 0);
    }
    if ((cfg->flags & kSparkCfgFlagExpertLookaheadL2) != 0u) {
        setenv("BE_EXPERT_LOOKAHEAD", "2", 0);
    } else if (cfg->expert_offload_mode != BE_EXPERT_OFFLOAD_AUTO) {
        setenv("BE_EXPERT_LOOKAHEAD", ((cfg->flags & BE_CFG_FLAG_EXPERT_LOOKAHEAD) != 0u) ? "1" : "0", 0);
    }
    if ((cfg->flags & kSparkCfgFlagSsdSyncFlush) != 0u) {
        setenv("BE_SSD_ASYNC_FLUSH", "0", 0);
    }

    if (cfg->engram_mode == BE_ENGRAM_MODE_OFF) {
        setenv("BE_ENGRAM_MODE", "off", 0);
    } else if (cfg->engram_mode == BE_ENGRAM_MODE_VRAM) {
        setenv("BE_ENGRAM_MODE", "vram", 0);
    } else if (cfg->engram_mode == BE_ENGRAM_MODE_SSD) {
        setenv("BE_ENGRAM_MODE", "ssd", 0);
        if (!std::getenv("BE_ENGRAM_FP8_CACHE_MB")) {
            const char *ram_gb_env = std::getenv("BE_ENGRAM_RAM_GB");
            if (ram_gb_env && ram_gb_env[0] != '\0') {
                const double gb = std::atof(ram_gb_env);
                if (gb >= 0.0) {
                    char mb_buf[32];
                    std::snprintf(mb_buf, sizeof(mb_buf), "%u", static_cast<unsigned>(gb * 1024.0));
                    setenv("BE_ENGRAM_FP8_CACHE_MB", mb_buf, 0);
                }
            } else {
                setenv("BE_ENGRAM_FP8_CACHE_MB", "2048", 0);
            }
        }
    } else if (!std::getenv("BE_ENGRAM_FP8_CACHE_MB")) {
        const char *ram_gb_env = std::getenv("BE_ENGRAM_RAM_GB");
        if (ram_gb_env && ram_gb_env[0] != '\0') {
            const double gb = std::atof(ram_gb_env);
            if (gb >= 0.0) {
                char mb_buf[32];
                std::snprintf(mb_buf, sizeof(mb_buf), "%u", static_cast<unsigned>(gb * 1024.0));
                setenv("BE_ENGRAM_FP8_CACHE_MB", mb_buf, 0);
            }
        } else if (!st->engram_dir.empty()) {
            setenv("BE_ENGRAM_FP8_CACHE_MB", "2048", 0);
        }
    }

    if (cfg->ple_mode == BE_PLE_MODE_VRAM) {
        setenv("BE_PLE_MODE", "vram", 0);
    } else if (cfg->ple_mode == BE_PLE_MODE_SSD) {
        setenv("BE_PLE_MODE", "ssd", 0);
    }

    opts.weight_mode = static_cast<uint32_t>(BE_WEIGHT_NATIVE);
    opts.max_seq_len = cfg->max_context;
    const uint32_t req_batch = (cfg->max_batch > 0u) ? cfg->max_batch : 1u;
    opts.max_batch_size = std::min<uint32_t>(req_batch, kSparkEngineMaxBatch);
    opts.use_cuda_graph = 1u;
    opts.use_direct_io = ((cfg->flags & BE_CFG_FLAG_DIRECT_IO) != 0u) ? 1u : 0u;
    opts.tp_rank = st->tp_rank;
    opts.tp_world_size = st->tp_world_size;
    opts.dcp_size = st->dcp_size;
    opts.roce_port = st->roce_port;
    opts.roce_peer_host = st->peer_host.empty() ? nullptr : st->peer_host.c_str();
    opts.load_vision = ((cfg->flags & BE_CFG_FLAG_VISION_ON) != 0u) ? 1u : 0u;

    st->prefix_cache_enabled = (cfg->prefix_cache_mode != BE_PREFIX_CACHE_OFF);
    if (st->prefix_cache_enabled) {
        if (st->prefix_cache_dir.empty()) {
            if (const char *env_dir = std::getenv("BE_SSD_CACHE_DIR"); env_dir && env_dir[0] != '\0') {
                st->prefix_cache_dir = env_dir;
            } else {
                st->prefix_cache_dir =
                    std::string("/tmp/be_spark_v2_ssd_pool_") +
                    std::to_string(static_cast<unsigned long long>(::getuid()));
                (void)::mkdir(st->prefix_cache_dir.c_str(), 0700);
            }
        }
        if (st->tp_world_size > 1u) {
            const std::string rank_tag =
                std::string("/tp") + std::to_string(st->tp_world_size) +
                "_r" + std::to_string(st->tp_rank);
            if (st->prefix_cache_dir.size() < rank_tag.size() ||
                st->prefix_cache_dir.compare(
                    st->prefix_cache_dir.size() - rank_tag.size(), rank_tag.size(), rank_tag) != 0) {
                (void)::mkdir(st->prefix_cache_dir.c_str(), 0755);
                st->prefix_cache_dir += rank_tag;
            }
            (void)::mkdir(st->prefix_cache_dir.c_str(), 0755);
        }
        opts.ssd_cache_dir = st->prefix_cache_dir.c_str();
        opts.ssd_cache_mb = (cfg->ssd_cache_mb > 0u) ? cfg->ssd_cache_mb : 512u;
    } else {
        opts.ssd_cache_dir = nullptr;
        opts.ssd_cache_mb = 0u;
    }

    opts.profile_ms = 0u;
    if (cfg->spec_mode != BE_SPEC_MODE_OFF) {
        opts.draft_path = st->draft_dir.empty() ? nullptr : st->draft_dir.c_str();
        opts.draft_k = cfg->draft_k;
    } else {
        opts.draft_path = nullptr;
        opts.draft_k = 0u;
    }

    if (cfg->engram_mode != BE_ENGRAM_MODE_OFF && !st->engram_dir.empty()) {
        opts.engram_dir = st->engram_dir.c_str();
    } else {
        opts.engram_dir = nullptr;
    }

    // Opt-in M5 no-MTP memory diagnostic: only an explicit ABI-v2 spec-off
    // load may opt in. Keep this scope around the native load, not later API
    // requests; the legacy opts.draft_k==0 can also mean adaptive drafting.
    int32_t rc = BE_ERR_UNAVAILABLE;
    {
        bloodengine::spark::m5_mtp_diag::ScopedV2LoadRequest request(
            std::getenv("BE_M5_NO_MTP_LOAD"), cfg->spec_mode == BE_SPEC_MODE_OFF);
        rc = be_engine_load(&opts, &st->eng, &st->info);
    }
    if (rc != BE_OK || !st->eng) {
        return (rc != BE_OK) ? rc : BE_ERR_UNAVAILABLE;
    }
    if ((cfg->flags & BE_CFG_FLAG_SPEC_PARITY) != 0u) {
        be_engine_set_exact_prefill_parity(st->eng, 1u);
    }

    st->max_seq_len = (opts.max_seq_len > 0u) ? opts.max_seq_len : be_engine_context_tokens(st->eng);
    st->num_batch_slots = std::min<uint32_t>(
        std::max<uint32_t>(be_engine_max_batch_slots(st->eng), 1u),
        kSparkMaxBatchV2);
    st->spec_enabled = (cfg->spec_mode != BE_SPEC_MODE_OFF);
    st->has_verified_pool = (be_engine_has_verified_prefix_pool(st->eng) != 0u);
    st->is_recurrent_arch = is_recurrent_arch_name(st->info.arch_name);
    st->is_qwen4 = std::strstr(st->info.arch_name, "qwen4") != nullptr;

    *out_engine = st.release();
    return BE_OK;
}

int32_t be_engine_v2_create(
    uint32_t backend_kind,
    const char *model_dir,
    uint32_t max_context,
    uint32_t max_batch,
    be_engine_v2_t **out_engine)
{
    if (!model_dir || model_dir[0] == '\0' || !out_engine) return BE_ERR_INVALID_ARG;
    be_runtime_config_v2_t cfg{};
    cfg.abi_version = BLOODENGINE_ABI_V2;
    cfg.max_context = max_context;
    cfg.max_batch = (max_batch > 0u) ? max_batch : 1u;
    cfg.kv_mode = BE_KV_MODE_FP8;
    cfg.expert_offload_mode = BE_EXPERT_OFFLOAD_AUTO;
    cfg.prefix_cache_mode = BE_PREFIX_CACHE_AUTO;
    cfg.engram_mode = BE_ENGRAM_MODE_AUTO;
    cfg.ple_mode = BE_PLE_MODE_AUTO;
    cfg.spec_mode = BE_SPEC_MODE_AUTO;
    cfg.flags = BE_CFG_FLAG_DIRECT_IO | BE_CFG_FLAG_EXPERT_LOOKAHEAD | BE_CFG_FLAG_PURE_SSD_ZERO_RAM;
    cfg.model_dir_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(model_dir));
    return be_engine_v2_create_configured(backend_kind, &cfg, out_engine);
}

void be_engine_v2_destroy(be_engine_v2_t *engine) {
    if (!engine) return;
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        for (auto &rs : engine->ring) {
            if (rs.io_ready) {
                be_spark_ring_io_free(rs.start_ev, rs.done_ev, rs.out_tokens_pin, rs.out_lps_pin);
                rs.start_ev = nullptr;
                rs.done_ev = nullptr;
                rs.out_tokens_pin = nullptr;
                rs.out_lps_pin = nullptr;
                rs.io_ready = false;
            }
            rs.in_flight = false;
        }
        if (engine->eng) {
            if (engine->should_bcast_roce_op()) {
                uint64_t ctrl[8]{};
                ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_SHUTDOWN) << 32u);
                (void)be_engine_roce_bcast_ctrl(engine->eng, ctrl);
            }
            be_engine_drain_prefix_flusher(engine->eng);
            be_engine_free(engine->eng);
            engine->eng = nullptr;
        }
    }
    delete engine;
}

int32_t be_engine_v2_bind_batch_slot_io(
    be_engine_v2_t *engine,
    uint32_t ring_slot,
    const int32_t *in_tokens_flat,
    uint32_t total_in_tokens,
    const be_sampling_desc_v2_t *slot_sampling_descs,
    uint32_t num_sampling_descs,
    int32_t *out_tokens_buf,
    float *out_logprobs_buf,
    uint32_t max_out_slots)
{
    if (!engine || ring_slot >= kSparkOverlapSlots) return BE_ERR_INVALID_ARG;
    if (total_in_tokens > 0u && !in_tokens_flat) return BE_ERR_INVALID_ARG;
    if (num_sampling_descs > 0u && (!slot_sampling_descs || num_sampling_descs > kSparkMaxBatchV2)) {
        return BE_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_ERR_UNAVAILABLE;
    RingFlightSlot &slot = engine->ring[ring_slot];
    if (slot.in_flight) return BE_ERR_DISPATCH_FAILED;

    for (uint32_t i = 0u; i < num_sampling_descs; ++i) {
        const int32_t vrc = validate_sampling_desc(&slot_sampling_descs[i], engine->info.vocab_size);
        if (vrc != BE_OK) return vrc;
    }

    BoundRingSlotIo &bio = slot.bound_io;
    bio = BoundRingSlotIo{};
    bio.bound = true;
    if (total_in_tokens > 0u) {
        bio.in_tokens.assign(in_tokens_flat, in_tokens_flat + total_in_tokens);
    }
    if (num_sampling_descs > 0u) {
        bio.sampling_descs.resize(num_sampling_descs);
        bio.owned_biases.resize(num_sampling_descs);
        bio.owned_bitmasks.resize(num_sampling_descs);
        for (uint32_t i = 0u; i < num_sampling_descs; ++i) {
            bio.sampling_descs[i] = slot_sampling_descs[i];
            if (bio.sampling_descs[i].temperature <= 1.0e-7f && bio.sampling_descs[i].top_p == 0.0f) {
                bio.sampling_descs[i].top_p = 1.0f;
            }
            if (slot_sampling_descs[i].logit_bias_len > 0u && slot_sampling_descs[i].logit_bias_ptr != 0ULL) {
                const auto *src = reinterpret_cast<const be_logit_bias_entry_v2_t *>(
                    static_cast<uintptr_t>(slot_sampling_descs[i].logit_bias_ptr));
                bio.owned_biases[i].assign(src, src + slot_sampling_descs[i].logit_bias_len);
                bio.sampling_descs[i].logit_bias_ptr =
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bio.owned_biases[i].data()));
            }
            if (slot_sampling_descs[i].fsm_bitmask_words > 0u && slot_sampling_descs[i].fsm_bitmask_ptr != 0ULL) {
                const auto *src = reinterpret_cast<const uint32_t *>(
                    static_cast<uintptr_t>(slot_sampling_descs[i].fsm_bitmask_ptr));
                bio.owned_bitmasks[i].assign(src, src + slot_sampling_descs[i].fsm_bitmask_words);
                bio.sampling_descs[i].fsm_bitmask_ptr =
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bio.owned_bitmasks[i].data()));
            }
        }
    }
    bio.user_out_tokens   = out_tokens_buf;
    bio.user_out_logprobs = out_logprobs_buf;
    bio.user_max_out      = max_out_slots;
    return BE_OK;
}

int32_t be_engine_v2_submit_step(
    be_engine_v2_t *engine,
    uint32_t ring_slot,
    const be_batch_ragged_desc_v2_t *desc,
    be_flight_ticket_v2_t *out_ticket)
{
    if (!engine || !desc || !out_ticket || ring_slot >= kSparkOverlapSlots) {
        return BE_ERR_INVALID_ARG;
    }
    const int32_t vrc = validate_ragged_desc(desc);
    if (vrc != BE_OK) return vrc;

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_ERR_UNAVAILABLE;

    RingFlightSlot &slot = engine->ring[ring_slot];
    if (slot.in_flight) {
        return BE_ERR_DISPATCH_FAILED;
    }

    const uint32_t want_total_tokens = desc->total_prefill_tokens + desc->decode_slots;
    std::vector<int32_t> auto_decode_tokens;
    const int32_t *flat_tokens = nullptr;
    uint32_t flat_tokens_avail = 0u;

    if (slot.bound_io.bound && !slot.bound_io.in_tokens.empty()) {
        flat_tokens = slot.bound_io.in_tokens.data();
        flat_tokens_avail = static_cast<uint32_t>(slot.bound_io.in_tokens.size());
    } else if (desc->prefill_slots == 0u && desc->decode_slots == desc->active_slots &&
               desc->request_ids_ptr != 0ULL) {
        /* Pure multi-slot decode step: if all referenced sessions are active with a valid
         * `last_token`, step them directly without requiring a separate `bind_batch_slot_io` call! */
        const auto *req_ids_probe = reinterpret_cast<const uint64_t *>(
            static_cast<uintptr_t>(desc->request_ids_ptr));
        bool all_have_last = true;
        auto_decode_tokens.resize(desc->active_slots, 0);
        for (uint32_t b = 0u; b < desc->active_slots; ++b) {
            const uint64_t sid = (req_ids_probe[b] == 0ULL) ? static_cast<uint64_t>(b + 1u) : req_ids_probe[b];
            auto sit = engine->sessions.find(sid);
            if (sit == engine->sessions.end() || sit->second.last_token < 0) {
                all_have_last = false;
                break;
            }
            auto_decode_tokens[b] = sit->second.last_token;
        }
        if (all_have_last) {
            flat_tokens = auto_decode_tokens.data();
            flat_tokens_avail = desc->active_slots;
        }
    }

    slot.commits.clear();
    slot.executed_gpu = false;
    slot.await_user_tokens = slot.bound_io.bound ? slot.bound_io.user_out_tokens : nullptr;
    slot.await_user_logprobs = slot.bound_io.bound ? slot.bound_io.user_out_logprobs : nullptr;
    slot.await_user_max_out = slot.bound_io.bound ? slot.bound_io.user_max_out : 0u;

    /* Live Multi-Slot Ragged Prefill + Decode GPU Execution (`B = 1..64`) whenever token inputs are bound! */
    if (flat_tokens != nullptr) {
        if (desc->active_slots > engine->num_batch_slots || flat_tokens_avail < want_total_tokens) {
            slot.bound_io = BoundRingSlotIo{};
            return BE_ERR_INVALID_ARG;
        }
        if (!slot.io_ready) {
            const int32_t iorc = be_spark_ring_io_alloc(
                kSparkMaxBatchV2, &slot.start_ev, &slot.done_ev,
                &slot.out_tokens_pin, &slot.out_lps_pin);
            if (iorc != BE_OK) {
                slot.bound_io = BoundRingSlotIo{};
                return iorc;
            }
            slot.io_ready = true;
        }

        const uint32_t *seq_lens = (desc->kv_page_counts_ptr != 0ULL)
            ? reinterpret_cast<const uint32_t *>(static_cast<uintptr_t>(desc->kv_page_counts_ptr))
            : nullptr;
        const uint32_t *explicit_pos = (desc->kv_page_starts_ptr != 0ULL)
            ? reinterpret_cast<const uint32_t *>(static_cast<uintptr_t>(desc->kv_page_starts_ptr))
            : nullptr;
        const uint64_t *req_ids = (desc->request_ids_ptr != 0ULL)
            ? reinterpret_cast<const uint64_t *>(static_cast<uintptr_t>(desc->request_ids_ptr))
            : nullptr;
        const uint64_t *rng_states = (desc->rng_states_ptr != 0ULL)
            ? reinterpret_cast<const uint64_t *>(static_cast<uintptr_t>(desc->rng_states_ptr))
            : nullptr;

        std::array<uint32_t, kSparkMaxBatchV2> slot_tok_counts{};
        uint32_t sum_toks = 0u;
        for (uint32_t b = 0u; b < desc->active_slots; ++b) {
            uint32_t cnt = 1u;
            if (seq_lens != nullptr) {
                cnt = seq_lens[b];
            } else if (desc->prefill_slots == 0u) {
                cnt = 1u;
            } else if (desc->active_slots == 1u && desc->prefill_slots == 1u) {
                cnt = desc->total_prefill_tokens;
            } else if (b < desc->prefill_slots && desc->prefill_slots == 1u) {
                cnt = desc->total_prefill_tokens;
            } else {
                slot.bound_io = BoundRingSlotIo{};
                return BE_ERR_INVALID_ARG;
            }
            if (cnt == 0u) {
                slot.bound_io = BoundRingSlotIo{};
                return BE_ERR_INVALID_ARG;
            }
            slot_tok_counts[b] = cnt;
            sum_toks += cnt;
        }
        if (sum_toks != want_total_tokens) {
            slot.bound_io = BoundRingSlotIo{};
            return BE_ERR_INVALID_ARG;
        }

        /* Pre-validate all batch slots, unique sessions, start_pos, and token bounds BEFORE mutating state or RoCE! */
        uint64_t seen_sids[kSparkMaxBatchV2]{};
        uint32_t resolved_start_pos[kSparkMaxBatchV2]{};
        {
            uint32_t probe_cursor = 0u;
            for (uint32_t b = 0u; b < desc->active_slots; ++b) {
                const uint64_t raw_sid = req_ids ? req_ids[b] : static_cast<uint64_t>(b + 1u);
                const uint64_t sid = (raw_sid == 0ULL) ? static_cast<uint64_t>(b + 1u) : raw_sid;
                for (uint32_t prev = 0u; prev < b; ++prev) {
                    if (seen_sids[prev] == sid) {
                        slot.bound_io = BoundRingSlotIo{};
                        return BE_ERR_INVALID_ARG;
                    }
                }
                seen_sids[b] = sid;
                auto sit = engine->sessions.find(sid);
                const uint32_t start_pos = explicit_pos
                    ? explicit_pos[b]
                    : ((sit != engine->sessions.end()) ? sit->second.emitted_pos : 0u);
                const uint32_t cnt = slot_tok_counts[b];
                if (start_pos >= engine->max_seq_len || cnt > engine->max_seq_len - start_pos) {
                    slot.bound_io = BoundRingSlotIo{};
                    return BE_ERR_INVALID_ARG;
                }
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const int32_t tok = flat_tokens[probe_cursor + t];
                    if (tok < 0 || static_cast<uint32_t>(tok) >= engine->info.vocab_size) {
                        slot.bound_io = BoundRingSlotIo{};
                        return BE_ERR_INVALID_ARG;
                    }
                }
                resolved_start_pos[b] = start_pos;
                probe_cursor += cnt;
            }
        }

        if (engine->should_bcast_roce_op()) {
            engine->roce_wire_buf.clear();
            for (uint32_t b = 0u; b < desc->active_slots; ++b) {
                Srv2SubmitSlotHdr hdr{};
                hdr.session_id = seen_sids[b];
                hdr.start_pos = resolved_start_pos[b];
                hdr.token_count = slot_tok_counts[b];
                hdr.use_rng_override = (rng_states != nullptr) ? 1u : 0u;
                hdr.has_bound_sampling = (slot.bound_io.bound && b < slot.bound_io.sampling_descs.size()) ? 1u : 0u;
                hdr.rng_seed_override = (rng_states != nullptr) ? rng_states[b] : 0ULL;
                wire_append_raw(engine->roce_wire_buf, &hdr, sizeof(hdr));
            }
            wire_append_raw(engine->roce_wire_buf, flat_tokens,
                            static_cast<size_t>(want_total_tokens) * sizeof(int32_t));
            for (uint32_t b = 0u; b < desc->active_slots; ++b) {
                if (slot.bound_io.bound && b < slot.bound_io.sampling_descs.size()) {
                    pack_sampling_wire(slot.bound_io.sampling_descs[b], engine->roce_wire_buf);
                }
            }
            uint64_t ctrl[8]{};
            ctrl[0] = static_cast<uint64_t>(kSrv2Magic) | (static_cast<uint64_t>(SRV2_OP_SUBMIT_STEP) << 32u);
            ctrl[1] = static_cast<uint64_t>(desc->active_slots) |
                      (static_cast<uint64_t>(want_total_tokens) << 32u);
            ctrl[2] = static_cast<uint64_t>(engine->roce_wire_buf.size());
            ctrl[3] = static_cast<uint64_t>(desc->flags);
            if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK ||
                be_engine_roce_bcast_host_bytes(engine->eng, engine->roce_wire_buf.data(),
                                                engine->roce_wire_buf.size(), 0u) != BE_OK) {
                slot.bound_io = BoundRingSlotIo{};
                return BE_ERR_COMM_FAILED;
            }
        }
        ScopedRoceOpGuard roce_guard(engine->roce_op_active);

        /* Ensure every slot in the batch has a distinct `session_id` and distinct hardware `slot_idx`. */
        SlotMask128 pinned_mask{};
        std::vector<be_spark_batch_slot_req_t> reqs(desc->active_slots);
        slot.commits.resize(desc->active_slots);

        uint32_t tok_cursor = 0u;
        for (uint32_t b = 0u; b < desc->active_slots; ++b) {
            const uint64_t sid = seen_sids[b];

            SessionRecord *rec = nullptr;
            bool fresh = false;
            const int32_t arc = engine->acquire_session_slot(sid, pinned_mask, &rec, &fresh);
            if (arc != BE_OK || !rec) {
                slot.commits.clear();
                slot.bound_io = BoundRingSlotIo{};
                return (arc != BE_OK) ? arc : BE_ERR_DISPATCH_FAILED;
            }
            pinned_mask.set(rec->slot_idx);

            const uint32_t start_pos = resolved_start_pos[b];
            const uint32_t cnt = slot_tok_counts[b];

            /* Starting a fresh prefill at `start_pos == 0` on an existing session resets its recurrent state! */
            if (start_pos == 0u && !fresh && rec->emitted_pos > 0u) {
                const int32_t rrc = (engine->num_batch_slots <= 1u)
                    ? be_engine_reset_state(engine->eng)
                    : be_engine_reset_slot_state(engine->eng, rec->slot_idx);
                if (rrc != BE_OK) {
                    slot.commits.clear();
                    slot.bound_io = BoundRingSlotIo{};
                    return rrc;
                }
                rec->reset_inference_state();
            }

            const be_sampling_desc_v2_t *slot_samp = nullptr;
            if (slot.bound_io.bound && b < slot.bound_io.sampling_descs.size()) {
                slot_samp = &slot.bound_io.sampling_descs[b];
            } else if (rec->has_sampling_cfg) {
                slot_samp = &rec->sampling_cfg;
            }

            rec->just_prefilled = false;  /* the state moves on without a prefill */
            be_spark_batch_slot_req_t &sr = reqs[b];
            std::memset(&sr, 0, sizeof(sr));
            sr.slot_idx    = rec->slot_idx;
            sr.start_pos   = start_pos;
            sr.token_count = cnt;
            sr.tokens      = flat_tokens + tok_cursor;
            sr.gen_hist    = (start_pos == 0u || rec->gen_only_tokens.empty())
                             ? nullptr : rec->gen_only_tokens.data();
            sr.gen_hist_len = (start_pos == 0u)
                             ? 0u : static_cast<uint32_t>(rec->gen_only_tokens.size());
            sr.sampling    = slot_samp;
            if (rng_states != nullptr) {
                sr.rng_seed_override = rng_states[b];
                sr.use_rng_override  = 1u;
            }

            InFlightSlotCommit &cm = slot.commits[b];
            cm.session_id = sid;
            cm.slot_idx   = rec->slot_idx;
            cm.start_pos  = start_pos;
            cm.input_tokens.assign(flat_tokens + tok_cursor, flat_tokens + tok_cursor + cnt);
            tok_cursor += cnt;
        }

        (void)be_spark_record_stream_event(engine->eng, slot.start_ev);
        const int32_t xrc = be_engine_step_multi_slot_async(
            engine->eng,
            reqs.data(),
            desc->active_slots,
            slot.done_ev,
            slot.out_tokens_pin,
            ((desc->flags & BE_STEP_FLAG_RETURN_LOGPROBS) != 0u || slot.await_user_logprobs != nullptr)
                ? slot.out_lps_pin
                : slot.out_lps_pin);
        if (xrc != BE_OK) {
            slot.commits.clear();
            slot.bound_io = BoundRingSlotIo{};
            return xrc;
        }
        if (engine->tp_world_size > 1u) {
            const int32_t src = be_spark_ring_event_sync(slot.start_ev, slot.done_ev, nullptr);
            if (src != BE_OK) {
                slot.commits.clear();
                slot.bound_io = BoundRingSlotIo{};
                return src;
            }
            const int32_t trc = roce_sync_tokens_locked(engine, slot.out_tokens_pin, desc->active_slots);
            if (trc != BE_OK) {
                slot.commits.clear();
                slot.bound_io = BoundRingSlotIo{};
                return trc;
            }
        }
        slot.executed_gpu = true;
    }

    const be_flight_ticket_v2_t ticket = engine->next_step_ticket++;
    slot.in_flight = true;
    slot.ticket = ticket;
    slot.desc = *desc;
    slot.submit_ts = std::chrono::steady_clock::now();
    *out_ticket = ticket;
    return BE_OK;
}

int32_t be_engine_v2_await_step(
    be_engine_v2_t *engine,
    be_flight_ticket_v2_t ticket,
    be_step_plan_v2_t *out_plan,
    be_step_result_v2_t *out_result)
{
    if (!engine || ticket == 0ULL) return BE_ERR_INVALID_ARG;
    if (ticket == BE_SERVE_WORKER_TICKET) {
        return be_engine_v2_run_worker_loop(engine);
    }

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_ERR_UNAVAILABLE;

    uint32_t found_idx = kSparkOverlapSlots;
    for (uint32_t i = 0u; i < kSparkOverlapSlots; ++i) {
        if (engine->ring[i].in_flight && engine->ring[i].ticket == ticket) {
            found_idx = i;
            break;
        }
    }
    if (found_idx >= kSparkOverlapSlots) {
        return BE_ERR_INVALID_ARG;
    }

    RingFlightSlot &slot = engine->ring[found_idx];
    const auto now = std::chrono::steady_clock::now();
    double elapsed_us = std::chrono::duration<double, std::micro>(now - slot.submit_ts).count();
    const be_batch_ragged_desc_v2_t desc = slot.desc;
    const bool ran_gpu = slot.executed_gpu;

    int32_t sync_rc = BE_OK;
    if (ran_gpu) {
        double gpu_ev_us = -1.0;
        sync_rc = be_spark_ring_event_sync(slot.start_ev, slot.done_ev, &gpu_ev_us);
        if (gpu_ev_us >= 0.0) elapsed_us = gpu_ev_us;
    }

    uint64_t out_tok_ptr = 0ULL;
    uint64_t out_lp_ptr  = 0ULL;
    uint32_t emitted_cnt = desc.decode_slots;
    int32_t  lead_tok    = engine->last_emitted_token;

    if (ran_gpu && sync_rc == BE_OK) {
        emitted_cnt = desc.active_slots;
        for (uint32_t b = 0u; b < desc.active_slots; ++b) {
            const int32_t emitted_tok = slot.out_tokens_pin[b];
            if (b == 0u) lead_tok = emitted_tok;
            engine->last_emitted_token = emitted_tok;

            if (b < slot.commits.size()) {
                const InFlightSlotCommit &cm = slot.commits[b];
                auto sit = engine->sessions.find(cm.session_id);
                if (sit != engine->sessions.end() && sit->second.slot_idx == cm.slot_idx) {
                    SessionRecord &rec = sit->second;
                    if (rec.kv_tokens.size() > cm.start_pos) {
                        rec.kv_tokens.resize(cm.start_pos);
                    } else if (rec.kv_tokens.size() < cm.start_pos) {
                        rec.kv_tokens.resize(cm.start_pos, 0);
                    }
                    rec.kv_tokens.insert(rec.kv_tokens.end(), cm.input_tokens.begin(), cm.input_tokens.end());
                    if (cm.start_pos == 0u) rec.gen_only_tokens.clear();
                    rec.gen_only_tokens.push_back(emitted_tok);
                    rec.emitted_pos = cm.start_pos + static_cast<uint32_t>(cm.input_tokens.size());
                    rec.kv_pos = rec.emitted_pos;
                    rec.last_token = emitted_tok;
                    rec.clear_burst();
                    rec.greedy_session_ready = false;
                    rec.lru_tick = ++engine->lru_clock;
                }
            }
        }

        if (slot.await_user_tokens != nullptr && slot.await_user_max_out > 0u) {
            const uint32_t ncopy = std::min<uint32_t>(desc.active_slots, slot.await_user_max_out);
            std::memcpy(slot.await_user_tokens, slot.out_tokens_pin, static_cast<size_t>(ncopy) * sizeof(int32_t));
            out_tok_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(slot.await_user_tokens));
        } else {
            out_tok_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(slot.out_tokens_pin));
        }

        if (slot.await_user_logprobs != nullptr && slot.await_user_max_out > 0u) {
            const uint32_t ncopy = std::min<uint32_t>(desc.active_slots, slot.await_user_max_out);
            std::memcpy(slot.await_user_logprobs, slot.out_lps_pin, static_cast<size_t>(ncopy) * sizeof(float));
            out_lp_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(slot.await_user_logprobs));
        } else if ((desc.flags & BE_STEP_FLAG_RETURN_LOGPROBS) != 0u) {
            out_lp_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(slot.out_lps_pin));
        }
    }

    slot.in_flight = false;
    slot.executed_gpu = false;
    slot.ticket = 0ULL;
    slot.commits.clear();
    slot.bound_io = BoundRingSlotIo{};
    slot.await_user_tokens = nullptr;
    slot.await_user_logprobs = nullptr;
    slot.await_user_max_out = 0u;

    if (sync_rc != BE_OK) {
        return sync_rc;
    }

    const uint64_t total_tokens =
        static_cast<uint64_t>(desc.total_prefill_tokens) + static_cast<uint64_t>(desc.decode_slots);
    const uint64_t hidden = (engine->info.hidden_size > 0u) ? static_cast<uint64_t>(engine->info.hidden_size) : 4096ULL;
    uint64_t scratch_bytes = total_tokens * hidden * sizeof(float) * 4ULL;
    if (scratch_bytes > 0ULL && (scratch_bytes % 4096ULL) == 0ULL) {
        scratch_bytes += 512ULL; /* GB10 LPDDR5X stride padding */
    }

    uint32_t out_flags = BE_STEP_FLAG_OVERLAP_RING | (desc.flags & BE_STEP_FLAG_RETURN_LOGPROBS);
    if (desc.prefill_slots == 0u && desc.decode_slots > 0u && desc.decode_slots <= 8u) {
        out_flags |= BE_STEP_FLAG_CAPTURE_GRAPH;
    }

    if (out_plan) {
        std::memset(out_plan, 0, sizeof(*out_plan));
        out_plan->step_seq = ticket;
        out_plan->gpu_elapsed_us = elapsed_us;
        out_plan->scratch_bytes_used = scratch_bytes;
        out_plan->kv_bytes_resident = engine->info.kv_bytes;
        out_plan->ring_slot = found_idx;
        out_plan->emitted_tokens = emitted_cnt;
        out_plan->argmax_token_id = lead_tok;
        out_plan->verify_accepted = 0u;
        out_plan->status_code = BE_OK;
        out_plan->flags = out_flags;
    }
    if (out_result) {
        std::memset(out_result, 0, sizeof(*out_result));
        out_result->step_seq = ticket;
        out_result->gpu_elapsed_us = elapsed_us;
        out_result->out_tokens_ptr = out_tok_ptr;
        out_result->out_logprobs_ptr = out_lp_ptr;
        out_result->resident_kv_bytes = engine->info.kv_bytes;
        out_result->status_code = BE_OK;
        out_result->ring_slot = found_idx;
        out_result->emitted_count = emitted_cnt;
        out_result->specdec_accepted = 0u;
        out_result->active_batch_slots = desc.active_slots;
        out_result->flags = out_flags;
    }
    return BE_OK;
}

int32_t be_engine_v2_submit_expert_dma(
    be_engine_v2_t *engine,
    const be_expert_dma_desc_v2_t *desc,
    be_flight_ticket_v2_t *out_dma_ticket)
{
    if (!engine || !desc || !out_dma_ticket) return BE_ERR_INVALID_ARG;
    if (desc->byte_size == 0ULL || (desc->ssd_offset % 512ULL) != 0ULL) return BE_ERR_INVALID_ARG;
    if (desc->staging_slot >= kSparkDmaSlots || desc->codec_kind > BE_CODEC_BONSAI) return BE_ERR_INVALID_ARG;

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_ERR_UNAVAILABLE;

    DmaFlightSlot &slot = engine->dma_slots[desc->staging_slot];
    if (slot.in_flight) {
        return BE_ERR_DISPATCH_FAILED;
    }

    const be_flight_ticket_v2_t ticket = engine->next_dma_ticket++;
    slot.in_flight = true;
    slot.ticket = ticket;
    slot.desc = *desc;
    *out_dma_ticket = ticket;
    return BE_OK;
}

int32_t be_engine_v2_retire_expert_dma(
    be_engine_v2_t *engine,
    be_flight_ticket_v2_t dma_ticket,
    uint32_t commit_to_gpu)
{
    if (!engine || dma_ticket == 0ULL) return BE_ERR_INVALID_ARG;

    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_ERR_UNAVAILABLE;

    for (uint32_t i = 0u; i < kSparkDmaSlots; ++i) {
        DmaFlightSlot &slot = engine->dma_slots[i];
        if (slot.in_flight && slot.ticket == dma_ticket) {
            if (commit_to_gpu != 0u) {
                engine->dma_committed_count += 1ULL;
                engine->dma_committed_bytes += slot.desc.byte_size;
            } else {
                engine->dma_cancelled_count += 1ULL;
                engine->dma_cancelled_bytes += slot.desc.byte_size;
            }
            slot.in_flight = false;
            slot.ticket = 0ULL;
            return BE_OK;
        }
    }
    return BE_ERR_INVALID_ARG;
}

int32_t be_engine_v2_set_session_sampling(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const be_sampling_desc_v2_t *sampling)
{
    if (!engine) return BE_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->mu);
    return set_session_sampling_locked(engine, session_id, sampling);
}

int32_t be_engine_v2_prefill_ids(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    int32_t *out_first_token,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        if (out_first_token) *out_first_token = -1;
        return BE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(engine->mu);
    return prefill_session_locked(
        engine, session_id, prompt_ids, prompt_len, nullptr, out_first_token, out_stats);
}

int32_t be_engine_v2_prefill_sampled(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    const be_sampling_desc_v2_t *sampling,
    int32_t *out_first_token,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        if (out_first_token) *out_first_token = -1;
        return BE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(engine->mu);
    return prefill_session_locked(
        engine, session_id, prompt_ids, prompt_len, sampling, out_first_token, out_stats);
}

int32_t be_engine_v2_decode_next(
    be_engine_v2_t *engine,
    uint64_t session_id,
    int32_t last_token,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t rng_seed,
    int32_t *out_tokens,
    uint32_t max_out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        return BE_ERR_INVALID_ARG;
    }
    const float eff_top_p = (temperature <= 1.0e-7f && top_p == 0.0f) ? 1.0f : top_p;
    if (!std::isfinite(temperature) || temperature < 0.0f ||
        !std::isfinite(eff_top_p) || eff_top_p <= 0.0f || eff_top_p > 1.0f) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        return BE_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(engine->mu);
    const uint64_t norm_sid = (session_id == 0ULL) ? 1ULL : session_id;
    auto sit = engine->sessions.find(norm_sid);

    be_sampling_desc_v2_t merged{};
    if (sit != engine->sessions.end() && sit->second.has_sampling_cfg) {
        merged = sit->second.sampling_cfg;
    } else {
        merged.abi_version = BLOODENGINE_ABI_V2;
        merged.repetition_penalty = 1.0f;
    }
    merged.abi_version = BLOODENGINE_ABI_V2;
    merged.temperature = temperature;
    merged.top_p       = eff_top_p;
    merged.top_k       = top_k;
    merged.rng_seed    = rng_seed;

    return decode_session_locked(
        engine, session_id, last_token, &merged, out_tokens, max_out_tokens, out_stats);
}

int32_t be_engine_v2_decode_sampled(
    be_engine_v2_t *engine,
    uint64_t session_id,
    int32_t last_token,
    const be_sampling_desc_v2_t *sampling,
    int32_t *out_tokens,
    uint32_t max_out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        return BE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(engine->mu);
    const uint64_t norm_sid = (session_id == 0ULL) ? 1ULL : session_id;
    auto sit = engine->sessions.find(norm_sid);
    const be_sampling_desc_v2_t *eff = sampling
        ? sampling
        : ((sit != engine->sessions.end() && sit->second.has_sampling_cfg) ? &sit->second.sampling_cfg : nullptr);
    return decode_session_locked(
        engine, session_id, last_token, eff, out_tokens, max_out_tokens, out_stats);
}

BeStatus be_engine_v2_decode_next_logprobs(
    BeEngineV2*           engine,
    int32_t               token_id,
    const BeSampleParams* params,
    uint32_t              top_logprobs_k,
    int32_t*              out_next_token,
    float*                out_chosen_logprob,
    BeTopLogprob*         out_top_logprobs,
    uint32_t*             out_top_count)
{
    if (out_next_token)     *out_next_token     = -1;
    if (out_chosen_logprob) *out_chosen_logprob = -1000.0f;
    if (out_top_count)      *out_top_count      = 0u;

    if (!engine || !out_next_token || token_id < 0) {
        return BE_ERR_INVALID_ARG;
    }
    if (top_logprobs_k > BE_TOP_LOGPROBS_MAX) {
        return BE_ERR_INVALID_ARG;
    }
    if (top_logprobs_k > 0u && !out_top_logprobs) {
        return BE_ERR_INVALID_ARG;
    }

    uint64_t session_id = 1ULL;
    be_sampling_desc_v2_t samp{};
    samp.abi_version        = BLOODENGINE_ABI_V2;
    samp.temperature        = 0.0f;
    samp.top_p              = 1.0f;
    samp.top_k              = 0u;
    samp.min_p              = 0.0f;
    samp.repetition_penalty = 1.0f;
    samp.frequency_penalty  = 0.0f;
    samp.presence_penalty   = 0.0f;
    samp.rng_seed           = 0ULL;

    if (params != nullptr) {
        uint32_t hdr_size = 0u;
        uint32_t hdr_ver  = 0u;
        const auto *raw = reinterpret_cast<const uint8_t *>(params);
        std::memcpy(&hdr_size, raw, sizeof(hdr_size));
        std::memcpy(&hdr_ver, raw + sizeof(hdr_size), sizeof(hdr_ver));
        if ((hdr_size != 0u || hdr_ver != 0u) &&
            (hdr_size != static_cast<uint32_t>(sizeof(BeSampleParams)) ||
             hdr_ver != BLOODENGINE_ABI_VERSION_V2)) {
            return BE_ERR_ABI_MISMATCH;
        }
        session_id              = (params->session_id == 0ULL) ? 1ULL : params->session_id;
        samp.temperature        = params->temperature;
        samp.top_p              = (params->top_p == 0.0f) ? 1.0f : params->top_p;
        samp.top_k              = params->top_k;
        samp.min_p              = params->min_p;
        samp.repetition_penalty = (params->repetition_penalty == 0.0f) ? 1.0f : params->repetition_penalty;
        samp.frequency_penalty  = params->frequency_penalty;
        samp.presence_penalty   = params->presence_penalty;
        samp.rng_seed           = params->rng_seed;
        samp.fsm_bitmask_words  = params->fsm_bitmask_words;
        samp.fsm_bitmask_ptr    = params->fsm_bitmask_ptr;
    }

    float chosen_lp = -1000.0f;
    be_token_logprob_v2_t tmp_top[BE_TOP_LOGPROBS_MAX]{};
    for (uint32_t r = 0u; r < BE_TOP_LOGPROBS_MAX; ++r) {
        tmp_top[r].token_id = -1;
        tmp_top[r].logprob  = -1000.0f;
    }

    samp.want_logprobs            = 1u;
    samp.top_logprobs             = top_logprobs_k;
    samp.out_sampled_logprobs_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&chosen_lp));
    samp.out_top_logprobs_ptr     = (top_logprobs_k > 0u)
        ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tmp_top))
        : 0ULL;

    int32_t next_tok = -1;
    be_session_step_out_v2_t step_stats{};
    int32_t rc = BE_OK;
    {
        std::lock_guard<std::mutex> lock(engine->mu);
        if (!engine->eng || engine->info.vocab_size == 0u) {
            return BE_ERR_UNAVAILABLE;
        }
        /* Merge session-bound logit_bias / FSM defaults when caller did not override FSM. */
        auto sit = engine->sessions.find(session_id);
        if (sit != engine->sessions.end() && sit->second.has_sampling_cfg) {
            if (samp.fsm_bitmask_words == 0u && samp.fsm_bitmask_ptr == 0ULL) {
                samp.fsm_bitmask_words = sit->second.sampling_cfg.fsm_bitmask_words;
                samp.fsm_bitmask_ptr   = sit->second.sampling_cfg.fsm_bitmask_ptr;
            }
            if (sit->second.sampling_cfg.logit_bias_len > 0u &&
                sit->second.sampling_cfg.logit_bias_ptr != 0ULL) {
                samp.logit_bias_len = sit->second.sampling_cfg.logit_bias_len;
                samp.logit_bias_ptr = sit->second.sampling_cfg.logit_bias_ptr;
            }
        }
        rc = decode_session_locked(
            engine, session_id, token_id, &samp, &next_tok, 1u, &step_stats);
    }
    if (rc != BE_OK) {
        return rc;
    }

    *out_next_token = next_tok;
    if (out_chosen_logprob) {
        *out_chosen_logprob = chosen_lp;
    }
    uint32_t valid_top = 0u;
    if (top_logprobs_k > 0u && out_top_logprobs != nullptr) {
        for (uint32_t r = 0u; r < top_logprobs_k; ++r) {
            if (tmp_top[r].token_id < 0) break;
            out_top_logprobs[valid_top].token_id = tmp_top[r].token_id;
            out_top_logprobs[valid_top].logprob  = tmp_top[r].logprob;
            ++valid_top;
        }
    }
    if (out_top_count) {
        *out_top_count = valid_top;
    }
    return BE_OK;
}

int32_t be_engine_v2_match_and_restore_prefix(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        if (out_restored_tokens) *out_restored_tokens = 0u;
        return BE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(engine->mu);
    return match_and_restore_prefix_locked(
        engine, session_id, prompt_ids, prompt_len, cache_key_hex, out_restored_tokens, out_stats);
}

int32_t be_engine_v2_save_prefix_tokens_ssd(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t token_count,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        return BE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(engine->mu);
    return save_prefix_tokens_ssd_locked(
        engine, session_id, prompt_ids, token_count, cache_key_hex, out_stats);
}

int32_t be_engine_v2_save_prefix_ssd(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        return BE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(engine->mu);
    return save_prefix_ssd_locked(engine, session_id, cache_key_hex, out_stats);
}

int32_t be_engine_v2_load_prefix_ssd(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        if (out_restored_tokens) *out_restored_tokens = 0u;
        return BE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(engine->mu);
    return load_prefix_ssd_locked(
        engine, session_id, cache_key_hex, out_restored_tokens, out_stats, false, BE_OK, 0u, 0.0);
}

int32_t be_engine_v2_reset_session(
    be_engine_v2_t *engine,
    uint64_t session_id)
{
    if (!engine) return BE_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->mu);
    return reset_session_locked(engine, session_id);
}

int32_t be_engine_v2_eval_logits(
    be_engine_v2_t *engine,
    uint64_t session_id,
    int32_t token_id,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_vocab_len) *out_vocab_len = 0u;
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        return BE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(engine->mu);
    return eval_logits_locked(
        engine, session_id, token_id, out_logits_f32, vocab_cap, out_vocab_len, out_stats);
}

uint32_t be_engine_v2_batch_slots(be_engine_v2_t *engine) {
    if (!engine) return 0u;
    std::lock_guard<std::mutex> lock(engine->mu);
    return engine->num_batch_slots;
}

uint32_t be_engine_v2_context_tokens(be_engine_v2_t *engine) {
    if (!engine) return 0u;
    std::lock_guard<std::mutex> lock(engine->mu);
    return engine->max_seq_len;
}

uint32_t be_engine_v2_kv_mode(be_engine_v2_t *engine) {
    if (!engine) return BE_KV_MODE_AUTO;
    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_KV_MODE_AUTO;
    switch (be_engine_kv_mode(engine->eng)) {
        case BE_KV_FP8_DEFAULT: return BE_KV_MODE_FP8;
        case BE_KV_BF16: return BE_KV_MODE_BF16;
        case BE_KV_TQ4: return BE_KV_MODE_TQ4;
        default: return BE_KV_MODE_AUTO;
    }
}

int32_t be_engine_v2_decode_batch_v2(
    be_engine_v2_t *engine,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        return BE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(engine->mu);
    return decode_batch_v2_locked(engine, slot_count, session_ids, last_tokens, out_tokens, out_stats);
}

int32_t be_engine_v2_decode_batch_sampled_v2(
    be_engine_v2_t *engine,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const BeSampleParams *slot_params,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        return BE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(engine->mu);
    return decode_batch_sampled_v2_locked(
        engine, slot_count, session_ids, last_tokens, slot_params, out_tokens, out_stats);
}

int32_t be_engine_v2_step_batch(
    be_engine_v2_t *engine,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const uint32_t *max_out,
    int32_t *out_tokens,
    uint32_t *out_counts,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats)
{
    if (!engine) {
        if (out_stats) {
            std::memset(out_stats, 0, sizeof(*out_stats));
            out_stats->status_code = BE_ERR_INVALID_ARG;
        }
        if (out_vocab_len) *out_vocab_len = 0u;
        return BE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(engine->mu);
    return step_batch_locked(
        engine, slot_count, session_ids, last_tokens, max_out,
        out_tokens, out_counts, out_logits_f32, vocab_cap, out_vocab_len, out_stats);
}

int32_t be_engine_v2_set_prefix_controls(
    be_engine_v2_t *engine,
    uint64_t cache_salt_hash,
    uint32_t bypass_cache_read)
{
    if (!engine) return BE_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->mu);
    engine->req_media_digest  = cache_salt_hash;
    engine->bypass_cache_read = bypass_cache_read;
    return BE_OK;
}

int32_t be_engine_v2_run_worker_loop(be_engine_v2_t *engine) {
    if (!engine) return BE_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->mu);
    if (!engine->eng) return BE_ERR_UNAVAILABLE;
    if (engine->tp_world_size <= 1u || engine->tp_rank == 0u) return BE_OK;

    engine->worker_loop_active = true;
    struct WorkerGuard {
        bool &flag;
        ~WorkerGuard() { flag = false; }
    } wg{ engine->worker_loop_active };

    /* Persistent worker scratch buffers: reused across all steps (zero per-step alloc / cudaMalloc). */
    std::vector<uint8_t>  wire_buf;
    std::vector<int32_t>  prompt_buf;
    std::vector<int32_t>  out_tok_buf(kSparkMaxSpecBurst, -1);
    std::vector<float>    logits_scratch;
    std::vector<uint64_t> batch_sids;
    std::vector<int32_t>  batch_last_toks;
    std::vector<uint32_t> batch_max_out;
    std::vector<int32_t>  batch_out_toks(kSparkMaxBatchV2, -1);
    std::vector<int32_t>  step_toks_scratch;
    std::vector<uint32_t> step_counts_scratch;
    std::vector<BeSampleParams> batch_params;
    std::vector<uint32_t> batch_fsm_scratch;
    std::vector<UnpackedSampling> submit_samps;
    std::vector<int32_t>  submit_toks;
    std::vector<int32_t>  submit_out_toks(kSparkMaxBatchV2, -1);
    UnpackedSampling unpacked_samp{};
    std::string key_buf;

    for (;;) {
        uint64_t ctrl[8]{};
        if (be_engine_roce_bcast_ctrl(engine->eng, ctrl) != BE_OK) {
            return BE_ERR_COMM_FAILED;
        }
        const uint32_t magic = static_cast<uint32_t>(ctrl[0] & 0xFFFFFFFFULL);
        const uint32_t op    = static_cast<uint32_t>((ctrl[0] >> 32u) & 0xFFFFFFFFULL);
        if (magic != kSrv2Magic) return BE_ERR_COMM_FAILED;

        const uint64_t sid = ctrl[1];
        switch (op) {
            case SRV2_OP_SHUTDOWN:
                return BE_OK;

            case SRV2_OP_PREFILL: {
                const uint32_t plen = static_cast<uint32_t>(ctrl[2] & 0xFFFFFFFFULL);
                const bool has_samp = ((ctrl[2] >> 32u) != 0ULL);
                engine->req_media_digest  = ctrl[3];
                engine->bypass_cache_read = static_cast<uint32_t>(ctrl[4]);
                const size_t wire_bytes = static_cast<size_t>(ctrl[5]);
                if (plen == 0u || plen > engine->max_seq_len ||
                    wire_bytes < static_cast<size_t>(plen) * sizeof(int32_t)) {
                    return BE_ERR_COMM_FAILED;
                }
                wire_buf.resize(wire_bytes);
                if (be_engine_roce_bcast_host_bytes(engine->eng, wire_buf.data(), wire_bytes, 0u) != BE_OK) {
                    return BE_ERR_COMM_FAILED;
                }
                const uint8_t *p = wire_buf.data();
                const uint8_t *end = p + wire_bytes;
                prompt_buf.resize(plen);
                if (!wire_read_raw(p, end, prompt_buf.data(), static_cast<size_t>(plen) * sizeof(int32_t))) {
                    return BE_ERR_COMM_FAILED;
                }
                const be_sampling_desc_v2_t *samp_ptr = nullptr;
                if (has_samp) {
                    if (!unpack_sampling_wire(p, end, unpacked_samp)) return BE_ERR_COMM_FAILED;
                    samp_ptr = &unpacked_samp.desc;
                }
                int32_t first_tok = -1;
                be_session_step_out_v2_t stats{};
                const int32_t rc = prefill_session_locked(
                    engine, sid, prompt_buf.data(), plen, samp_ptr, &first_tok, &stats);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_DECODE: {
                const int32_t last_tok = static_cast<int32_t>(static_cast<uint32_t>(ctrl[2] & 0xFFFFFFFFULL));
                const uint32_t max_out = std::max<uint32_t>(1u, static_cast<uint32_t>(ctrl[2] >> 32u));
                const bool has_samp    = (ctrl[3] != 0ULL);
                const size_t samp_bytes = static_cast<size_t>(ctrl[4]);
                be_sampling_desc_v2_t inline_samp{};
                const be_sampling_desc_v2_t *samp_ptr = nullptr;
                if (has_samp) {
                    if (samp_bytes == sizeof(be_sampling_desc_v2_t)) {
                        if (be_engine_roce_bcast_host_bytes(engine->eng, &inline_samp, sizeof(inline_samp), 0u) != BE_OK) {
                            return BE_ERR_COMM_FAILED;
                        }
                        inline_samp.logit_bias_ptr = 0ULL;
                        inline_samp.logit_bias_len = 0u;
                        inline_samp.fsm_bitmask_ptr = 0ULL;
                        inline_samp.fsm_bitmask_words = 0u;
                        inline_samp.gen_history_ptr = 0ULL;
                        inline_samp.gen_history_len = 0u;
                        inline_samp.out_sampled_logprobs_ptr = 0ULL;
                        inline_samp.out_top_logprobs_ptr = 0ULL;
                        inline_samp.cancel_cb_ptr = (inline_samp.cancel_cb_ptr != 0ULL)
                            ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&roce_worker_dummy_cancel_cb))
                            : 0ULL;
                        inline_samp.cancel_ctx_ptr = 0ULL;
                        samp_ptr = &inline_samp;
                    } else {
                        if (samp_bytes < sizeof(be_sampling_desc_v2_t)) return BE_ERR_COMM_FAILED;
                        wire_buf.resize(samp_bytes);
                        if (be_engine_roce_bcast_host_bytes(engine->eng, wire_buf.data(), samp_bytes, 0u) != BE_OK) {
                            return BE_ERR_COMM_FAILED;
                        }
                        const uint8_t *p = wire_buf.data();
                        const uint8_t *end = p + samp_bytes;
                        if (!unpack_sampling_wire(p, end, unpacked_samp)) return BE_ERR_COMM_FAILED;
                        samp_ptr = &unpacked_samp.desc;
                    }
                }
                if (out_tok_buf.size() < max_out) out_tok_buf.resize(max_out, -1);
                be_session_step_out_v2_t stats{};
                const int32_t rc = decode_session_locked(
                    engine, sid, last_tok, samp_ptr, out_tok_buf.data(), max_out, &stats);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_EVAL_LOGITS: {
                const int32_t tok_id    = static_cast<int32_t>(static_cast<uint32_t>(ctrl[2] & 0xFFFFFFFFULL));
                const uint32_t req_vcap = static_cast<uint32_t>(ctrl[2] >> 32u);
                const uint32_t vocab_sz = (engine->info.vocab_size > 0u) ? engine->info.vocab_size : 1u;
                const uint32_t eff_vcap = std::max<uint32_t>(1u, std::min<uint32_t>(req_vcap, vocab_sz));
                if (logits_scratch.size() < eff_vcap) {
                    logits_scratch.resize(eff_vcap, 0.0f);
                }
                uint32_t out_vlen = 0u;
                be_session_step_out_v2_t stats{};
                const int32_t rc = eval_logits_locked(
                    engine, sid, tok_id, logits_scratch.data(), eff_vcap, &out_vlen, &stats);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_DECODE_BATCH: {
                const uint32_t slot_count = static_cast<uint32_t>(ctrl[1] & 0xFFFFFFFFULL);
                const size_t wire_bytes   = static_cast<size_t>(ctrl[2]);
                if (slot_count == 0u || slot_count > kSparkMaxBatchV2) return BE_ERR_COMM_FAILED;
                const size_t need = static_cast<size_t>(slot_count) * (sizeof(uint64_t) + sizeof(int32_t));
                if (wire_bytes < need) return BE_ERR_COMM_FAILED;
                wire_buf.resize(wire_bytes);
                if (be_engine_roce_bcast_host_bytes(engine->eng, wire_buf.data(), wire_bytes, 0u) != BE_OK) {
                    return BE_ERR_COMM_FAILED;
                }
                const uint8_t *p = wire_buf.data();
                const uint8_t *end = p + wire_bytes;
                batch_sids.resize(slot_count);
                batch_last_toks.resize(slot_count);
                if (!wire_read_raw(p, end, batch_sids.data(), static_cast<size_t>(slot_count) * sizeof(uint64_t)) ||
                    !wire_read_raw(p, end, batch_last_toks.data(), static_cast<size_t>(slot_count) * sizeof(int32_t))) {
                    return BE_ERR_COMM_FAILED;
                }
                if (batch_out_toks.size() < slot_count) batch_out_toks.resize(slot_count, -1);
                be_session_step_out_v2_t stats{};
                const int32_t rc = decode_batch_v2_locked(
                    engine, slot_count, batch_sids.data(), batch_last_toks.data(),
                    batch_out_toks.data(), &stats);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_DECODE_BATCH_SAMPLED: {
                const uint32_t slot_count = static_cast<uint32_t>(ctrl[1] & 0xFFFFFFFFULL);
                const size_t wire_bytes   = static_cast<size_t>(ctrl[2]);
                if (slot_count == 0u || slot_count > kSparkMaxBatchV2) return BE_ERR_COMM_FAILED;
                const size_t hdr_need = static_cast<size_t>(slot_count) *
                    (sizeof(uint64_t) + sizeof(int32_t) + sizeof(BeSampleParams));
                if (wire_bytes < hdr_need) return BE_ERR_COMM_FAILED;
                wire_buf.resize(wire_bytes);
                if (be_engine_roce_bcast_host_bytes(engine->eng, wire_buf.data(), wire_bytes, 0u) != BE_OK) {
                    return BE_ERR_COMM_FAILED;
                }
                const uint8_t *p = wire_buf.data();
                const uint8_t *end = p + wire_bytes;
                batch_sids.resize(slot_count);
                batch_last_toks.resize(slot_count);
                batch_params.resize(slot_count);
                if (!wire_read_raw(p, end, batch_sids.data(), static_cast<size_t>(slot_count) * sizeof(uint64_t)) ||
                    !wire_read_raw(p, end, batch_last_toks.data(), static_cast<size_t>(slot_count) * sizeof(int32_t)) ||
                    !wire_read_raw(p, end, batch_params.data(), static_cast<size_t>(slot_count) * sizeof(BeSampleParams))) {
                    return BE_ERR_COMM_FAILED;
                }
                size_t total_fsm_words = 0u;
                for (uint32_t b = 0u; b < slot_count; ++b) {
                    total_fsm_words += batch_params[b].fsm_bitmask_words;
                }
                if (static_cast<size_t>(end - p) < total_fsm_words * sizeof(uint32_t)) {
                    return BE_ERR_COMM_FAILED;
                }
                batch_fsm_scratch.resize(total_fsm_words);
                if (total_fsm_words > 0u) {
                    if (!wire_read_raw(p, end, batch_fsm_scratch.data(), total_fsm_words * sizeof(uint32_t))) {
                        return BE_ERR_COMM_FAILED;
                    }
                    size_t off = 0u;
                    for (uint32_t b = 0u; b < slot_count; ++b) {
                        if (batch_params[b].fsm_bitmask_words > 0u) {
                            batch_params[b].fsm_bitmask_ptr = static_cast<uint64_t>(
                                reinterpret_cast<uintptr_t>(batch_fsm_scratch.data() + off));
                            off += batch_params[b].fsm_bitmask_words;
                        } else {
                            batch_params[b].fsm_bitmask_ptr = 0ULL;
                        }
                    }
                } else {
                    for (uint32_t b = 0u; b < slot_count; ++b) {
                        batch_params[b].fsm_bitmask_ptr = 0ULL;
                    }
                }
                if (batch_out_toks.size() < slot_count) batch_out_toks.resize(slot_count, -1);
                be_session_step_out_v2_t stats{};
                const int32_t rc = decode_batch_sampled_v2_locked(
                    engine, slot_count, batch_sids.data(), batch_last_toks.data(),
                    batch_params.data(), batch_out_toks.data(), &stats);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_RESET_SESSION: {
                const int32_t rc = reset_session_locked(engine, sid);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_STEP_BATCH: {
                const uint32_t slot_count = static_cast<uint32_t>(ctrl[1] & 0xFFFFFFFFULL);
                const uint32_t req_vcap   = static_cast<uint32_t>(ctrl[2] & 0xFFFFFFFFULL);
                const size_t wire_bytes   = static_cast<size_t>(ctrl[3]);
                const bool want_logits    = (req_vcap > 0u);
                if (slot_count == 0u || slot_count > BE_STEP_BATCH_MAX_SLOTS) return BE_ERR_COMM_FAILED;
                const size_t need = static_cast<size_t>(slot_count) *
                    (sizeof(uint64_t) + sizeof(int32_t) + (want_logits ? 0u : sizeof(uint32_t)));
                if (wire_bytes < need) return BE_ERR_COMM_FAILED;
                wire_buf.resize(wire_bytes);
                if (be_engine_roce_bcast_host_bytes(engine->eng, wire_buf.data(), wire_bytes, 0u) != BE_OK) {
                    return BE_ERR_COMM_FAILED;
                }
                const uint8_t *p = wire_buf.data();
                const uint8_t *end = p + wire_bytes;
                batch_sids.resize(slot_count);
                batch_last_toks.resize(slot_count);
                if (!wire_read_raw(p, end, batch_sids.data(), static_cast<size_t>(slot_count) * sizeof(uint64_t)) ||
                    !wire_read_raw(p, end, batch_last_toks.data(), static_cast<size_t>(slot_count) * sizeof(int32_t))) {
                    return BE_ERR_COMM_FAILED;
                }
                be_session_step_out_v2_t stats{};
                int32_t rc = BE_OK;
                if (want_logits) {
                    const uint32_t vocab_sz = (engine->info.vocab_size > 0u) ? engine->info.vocab_size : 1u;
                    const uint32_t eff_vcap = std::max<uint32_t>(1u, std::min<uint32_t>(req_vcap, vocab_sz));
                    const size_t total_floats = static_cast<size_t>(slot_count) * eff_vcap;
                    if (logits_scratch.size() < total_floats) logits_scratch.resize(total_floats, 0.0f);
                    uint32_t out_vlen = 0u;
                    rc = step_batch_locked(
                        engine, slot_count, batch_sids.data(), batch_last_toks.data(),
                        nullptr, nullptr, nullptr,
                        logits_scratch.data(), eff_vcap, &out_vlen, &stats);
                } else {
                    batch_max_out.resize(slot_count);
                    if (!wire_read_raw(p, end, batch_max_out.data(), static_cast<size_t>(slot_count) * sizeof(uint32_t))) {
                        return BE_ERR_COMM_FAILED;
                    }
                    const size_t tok_cap = static_cast<size_t>(slot_count) * BE_STEP_BATCH_MAX_TOKENS;
                    if (step_toks_scratch.size() < tok_cap) step_toks_scratch.resize(tok_cap, -1);
                    if (step_counts_scratch.size() < slot_count) step_counts_scratch.resize(slot_count, 0u);
                    rc = step_batch_locked(
                        engine, slot_count, batch_sids.data(), batch_last_toks.data(),
                        batch_max_out.data(), step_toks_scratch.data(), step_counts_scratch.data(),
                        nullptr, 0u, nullptr, &stats);
                }
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_MATCH_RESTORE_PREFIX: {
                const uint32_t plen    = static_cast<uint32_t>(ctrl[2] & 0xFFFFFFFFULL);
                const uint32_t key_len = static_cast<uint32_t>(ctrl[2] >> 32u);
                engine->req_media_digest  = ctrl[3];
                engine->bypass_cache_read = static_cast<uint32_t>(ctrl[4]);
                const size_t wire_bytes = static_cast<size_t>(ctrl[5]);
                if (plen <= 1u || plen > engine->max_seq_len || key_len > 128u) return BE_ERR_COMM_FAILED;
                const size_t need = static_cast<size_t>(plen) * sizeof(int32_t) + key_len;
                if (wire_bytes < need) return BE_ERR_COMM_FAILED;
                wire_buf.resize(wire_bytes);
                if (be_engine_roce_bcast_host_bytes(engine->eng, wire_buf.data(), wire_bytes, 0u) != BE_OK) {
                    return BE_ERR_COMM_FAILED;
                }
                const uint8_t *p = wire_buf.data();
                const uint8_t *end = p + wire_bytes;
                prompt_buf.resize(plen);
                if (!wire_read_raw(p, end, prompt_buf.data(), static_cast<size_t>(plen) * sizeof(int32_t))) {
                    return BE_ERR_COMM_FAILED;
                }
                key_buf.resize(key_len);
                if (key_len > 0u && !wire_read_raw(p, end, &key_buf[0], key_len)) {
                    return BE_ERR_COMM_FAILED;
                }
                uint32_t restored = 0u;
                be_session_step_out_v2_t stats{};
                const int32_t rc = match_and_restore_prefix_locked(
                    engine, sid, prompt_buf.data(), plen,
                    (key_len > 0u) ? key_buf.c_str() : nullptr, &restored, &stats);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_SAVE_PREFIX_SSD: {
                const uint32_t key_len = static_cast<uint32_t>(ctrl[2] & 0xFFFFFFFFULL);
                engine->req_media_digest  = ctrl[3];
                engine->bypass_cache_read = static_cast<uint32_t>(ctrl[4]);
                if (key_len == 0u || key_len > 128u) return BE_ERR_COMM_FAILED;
                key_buf.resize(key_len);
                if (be_engine_roce_bcast_host_bytes(engine->eng, &key_buf[0], key_len, 0u) != BE_OK) {
                    return BE_ERR_COMM_FAILED;
                }
                be_session_step_out_v2_t stats{};
                const int32_t rc = save_prefix_ssd_locked(engine, sid, key_buf.c_str(), &stats);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_SAVE_PREFIX_TOKENS: {
                const uint32_t tok_cnt = static_cast<uint32_t>(ctrl[2] & 0xFFFFFFFFULL);
                const uint32_t key_len = static_cast<uint32_t>(ctrl[2] >> 32u);
                engine->req_media_digest  = ctrl[3];
                engine->bypass_cache_read = static_cast<uint32_t>(ctrl[4]);
                const size_t wire_bytes = static_cast<size_t>(ctrl[5]);
                if (tok_cnt == 0u || tok_cnt > engine->max_seq_len || key_len > 128u) return BE_ERR_COMM_FAILED;
                const size_t need = static_cast<size_t>(tok_cnt) * sizeof(int32_t) + key_len;
                if (wire_bytes < need) return BE_ERR_COMM_FAILED;
                wire_buf.resize(wire_bytes);
                if (be_engine_roce_bcast_host_bytes(engine->eng, wire_buf.data(), wire_bytes, 0u) != BE_OK) {
                    return BE_ERR_COMM_FAILED;
                }
                const uint8_t *p = wire_buf.data();
                const uint8_t *end = p + wire_bytes;
                prompt_buf.resize(tok_cnt);
                if (!wire_read_raw(p, end, prompt_buf.data(), static_cast<size_t>(tok_cnt) * sizeof(int32_t))) {
                    return BE_ERR_COMM_FAILED;
                }
                key_buf.resize(key_len);
                if (key_len > 0u && !wire_read_raw(p, end, &key_buf[0], key_len)) {
                    return BE_ERR_COMM_FAILED;
                }
                be_session_step_out_v2_t stats{};
                const int32_t rc = save_prefix_tokens_ssd_locked(
                    engine, sid, prompt_buf.data(), tok_cnt,
                    (key_len > 0u) ? key_buf.c_str() : nullptr, &stats);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_LOAD_PREFIX_SSD: {
                const uint32_t key_len       = static_cast<uint32_t>(ctrl[2] & 0xFFFFFFFFULL);
                const uint32_t peek_restored = static_cast<uint32_t>(ctrl[2] >> 32u);
                engine->req_media_digest     = ctrl[3];
                engine->bypass_cache_read    = static_cast<uint32_t>(ctrl[4] & 0xFFFFFFFFULL);
                const int32_t peek_prc       = static_cast<int32_t>(static_cast<uint32_t>(ctrl[4] >> 32u));
                const bool use_prepeeked     = (ctrl[5] != 0ULL);
                if (key_len == 0u || key_len > 128u) return BE_ERR_COMM_FAILED;
                key_buf.resize(key_len);
                if (be_engine_roce_bcast_host_bytes(engine->eng, &key_buf[0], key_len, 0u) != BE_OK) {
                    return BE_ERR_COMM_FAILED;
                }
                uint32_t restored = 0u;
                be_session_step_out_v2_t stats{};
                const int32_t rc = load_prefix_ssd_locked(
                    engine, sid, key_buf.c_str(), &restored, &stats,
                    use_prepeeked, peek_prc, peek_restored, 0.0);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_SET_SESSION_SAMPLING: {
                const bool has_samp     = (ctrl[2] != 0ULL);
                const size_t wire_bytes = static_cast<size_t>(ctrl[3]);
                const be_sampling_desc_v2_t *samp_ptr = nullptr;
                if (has_samp) {
                    if (wire_bytes < sizeof(be_sampling_desc_v2_t)) return BE_ERR_COMM_FAILED;
                    wire_buf.resize(wire_bytes);
                    if (be_engine_roce_bcast_host_bytes(engine->eng, wire_buf.data(), wire_bytes, 0u) != BE_OK) {
                        return BE_ERR_COMM_FAILED;
                    }
                    const uint8_t *p = wire_buf.data();
                    const uint8_t *end = p + wire_bytes;
                    if (!unpack_sampling_wire(p, end, unpacked_samp)) return BE_ERR_COMM_FAILED;
                    samp_ptr = &unpacked_samp.desc;
                }
                const int32_t rc = set_session_sampling_locked(engine, sid, samp_ptr);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            case SRV2_OP_SUBMIT_STEP: {
                const uint32_t active_slots = static_cast<uint32_t>(ctrl[1] & 0xFFFFFFFFULL);
                const uint32_t total_tokens = static_cast<uint32_t>(ctrl[1] >> 32u);
                const size_t wire_bytes     = static_cast<size_t>(ctrl[2]);
                if (active_slots == 0u || active_slots > kSparkMaxBatchV2 || total_tokens == 0u || wire_bytes == 0u) {
                    return BE_ERR_COMM_FAILED;
                }
                wire_buf.resize(wire_bytes);
                if (be_engine_roce_bcast_host_bytes(engine->eng, wire_buf.data(), wire_bytes, 0u) != BE_OK) {
                    return BE_ERR_COMM_FAILED;
                }
                const int32_t rc = execute_submit_step_worker_locked(
                    engine, active_slots, total_tokens, wire_buf.data(), wire_bytes,
                    submit_samps, submit_toks, submit_out_toks);
                if (rc == BE_ERR_COMM_FAILED) return BE_ERR_COMM_FAILED;
                break;
            }

            default:
                return BE_ERR_COMM_FAILED;
        }
    }
}

} /* extern "C" */

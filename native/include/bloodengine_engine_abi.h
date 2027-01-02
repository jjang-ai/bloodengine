/*
 * bloodengine_engine_abi.h — Canonical Single-Crossing C11 Engine ABI v2 for BloodEngine.
 *
 * Exact `@repr(C)` binary counterpart to `pkg/metal/engine_v2.blood` and
 * `pkg/runtime/scheduler.blood` / `pkg/runtime/ssd_offload.blood`:
 *   - Blood owns 100% of `@derive(std.SoA)` control-plane tables (`BatchSlotRow.SoA`,
 *     `ExpertSlotRow.SoA`, `LookaheadSlotRow.SoA`, `MerkleBlock4kRow.SoA`)
 *   - Native GPU engines (Apple Silicon Metal 3 / Metal 4 NAX, CUDA Spark GB10, CUDA Blackwell)
 *     are invoked ONCE per decode/prefill step across a single ~150 ns C ABI v2 crossing.
 *   - Every hot descriptor is exact 64 B (2 per Apple Silicon 128 B cache line) or 32 B
 *     (4 per 128 B line) with zero implicit C struct padding holes.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_ENGINE_ABI_H
#define BLOODENGINE_ENGINE_ABI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "bloodengine_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BLOODENGINE_ABI_V2 2u

/* Mid-prefill / mid-step client disconnect cancellation status (additive to be_status_t). */
#ifndef BE_ERR_CANCELLED
#define BE_ERR_CANCELLED (-10)
#endif

/* Maximum top-logprobs alternatives extracted on GPU per emitted token (OpenAI / 4-Door cap). */
#define BE_MAX_TOP_LOGPROBS_V2 20u

/* Sampling descriptor flags (be_sampling_desc_v2_t.flags). */
#define BE_SAMP_FLAG_SEEDED          (1u << 0)
#define BE_SAMP_FLAG_FORCE_EXACT_T0  (1u << 1)

/* Continuous-batching slot flags (matches pkg/runtime/scheduler.blood) */
#define BE_SLOT_FLAG_IS_VL          (1u << 0)
#define BE_SLOT_FLAG_GREEDY_T0      (1u << 1)
#define BE_SLOT_FLAG_SPECDEC_ACTIVE (1u << 2)
#define BE_SLOT_FLAG_HAS_FSM        (1u << 3)

/* Step submission flags */
#define BE_STEP_FLAG_OVERLAP_RING   (1u << 0)
#define BE_STEP_FLAG_ENABLE_NAX     (1u << 1)
#define BE_STEP_FLAG_CAPTURE_GRAPH  (1u << 2)
#define BE_STEP_FLAG_RETURN_LOGPROBS (1u << 3)

/* Universal 15-codec quant format IDs (matches pkg/runtime/ssd_offload.blood) */
#define BE_CODEC_AFFINE    0u
#define BE_CODEC_JANGH     1u
#define BE_CODEC_JANGT     2u
#define BE_CODEC_JANGHT    3u
#define BE_CODEC_EXL3      4u
#define BE_CODEC_GGUF_Q4K  5u
#define BE_CODEC_GGUF_Q6K  6u
#define BE_CODEC_GGUF_Q8   7u
#define BE_CODEC_GGUF_IQ   8u
#define BE_CODEC_NVFP4     9u
#define BE_CODEC_MXFP4     10u
#define BE_CODEC_MXFP8     11u
#define BE_CODEC_FP8       12u
#define BE_CODEC_NF4       13u
#define BE_CODEC_BONSAI    14u

/* Standardized cross-backend KV cache modes (be_runtime_config_v2_t.kv_mode) */
#define BE_KV_MODE_AUTO 0u
#define BE_KV_MODE_INT8 1u
#define BE_KV_MODE_FP8  2u
#define BE_KV_MODE_BF16 3u
#define BE_KV_MODE_TQ4  4u
#define BE_KV_MODE_FP4  5u

/* Standardized MoE expert offload modes (be_runtime_config_v2_t.expert_offload_mode) */
#define BE_EXPERT_OFFLOAD_AUTO 0u
#define BE_EXPERT_OFFLOAD_OFF  1u
#define BE_EXPERT_OFFLOAD_RAM  2u
#define BE_EXPERT_OFFLOAD_SSD  3u

/* Standardized prefix cache modes (be_runtime_config_v2_t.prefix_cache_mode) */
#define BE_PREFIX_CACHE_AUTO 0u
#define BE_PREFIX_CACHE_OFF  1u
#define BE_PREFIX_CACHE_RAM  2u
#define BE_PREFIX_CACHE_SSD  3u

/* Standardized Engram placement modes (be_runtime_config_v2_t.engram_mode) */
#define BE_ENGRAM_MODE_AUTO 0u
#define BE_ENGRAM_MODE_OFF  1u
#define BE_ENGRAM_MODE_SSD  2u
#define BE_ENGRAM_MODE_VRAM 3u

/* Standardized PLE placement modes (be_runtime_config_v2_t.ple_mode) */
#define BE_PLE_MODE_AUTO 0u
#define BE_PLE_MODE_SSD  1u
#define BE_PLE_MODE_VRAM 2u

/* Standardized speculative decoding modes (be_runtime_config_v2_t.spec_mode) */
#define BE_SPEC_MODE_AUTO    0u
#define BE_SPEC_MODE_OFF     1u
#define BE_SPEC_MODE_DFLASH2 2u
#define BE_SPEC_MODE_DFLY2   3u
#define BE_SPEC_MODE_DSPARK  4u
#define BE_SPEC_MODE_MTP     5u
#define BE_SPEC_MODE_NGRAM   6u
#define BE_SPEC_MODE_SAM     7u

/* Runtime configuration bitmask flags (be_runtime_config_v2_t.flags) */
#define BE_CFG_FLAG_DIRECT_IO         (1u << 0)
#define BE_CFG_FLAG_EXPERT_LOOKAHEAD  (1u << 1)
#define BE_CFG_FLAG_METAL_AOT         (1u << 2)
#define BE_CFG_FLAG_EMULATE_NO_NAX    (1u << 3)
#define BE_CFG_FLAG_VISION_ON         (1u << 4)
#define BE_CFG_FLAG_SPEC_PARITY        (1u << 5)
#define BE_CFG_FLAG_PURE_SSD_ZERO_RAM  (1u << 6)
/* Bits 7..8 reserved for CLI_CFG_FLAG_SSD_SYNC_FLUSH / CLI_CFG_FLAG_EXPERT_LOOKAHEAD_L2 */
#define BE_CFG_FLAG_VISION_OFF         (1u << 9)
#define BE_CFG_FLAG_MAX_BATCH_EXPLICIT (1u << 10)

/* Opaque native engine handle and linear flight/activity tokens */
typedef struct be_engine_v2_s be_engine_v2_t;
typedef uint64_t be_flight_ticket_v2_t;
typedef uint64_t be_app_nap_token_t;

/*
 * Single-crossing ragged batch descriptor (exact 64 B, zero padding holes).
 * Binary-identical to `bloodengine.metal.BeBatchRaggedDescV2`.
 */
typedef struct be_batch_ragged_desc_v2_t {
    uint32_t abi_version;
    uint32_t active_slots;
    uint32_t prefill_slots;
    uint32_t decode_slots;
    uint32_t total_prefill_tokens;
    uint32_t greedy_t0_slots;
    uint32_t vl_prefill_slots;
    uint32_t flags;
    uint64_t request_ids_ptr;
    uint64_t kv_page_starts_ptr;
    uint64_t kv_page_counts_ptr;
    uint64_t rng_states_ptr;
} be_batch_ragged_desc_v2_t;

/*
 * Single-crossing step execution plan / GPU completion summary (exact 64 B, zero padding holes).
 * Binary-identical to `bloodengine.metal.BeStepPlanV2`.
 */
typedef struct be_step_plan_v2_t {
    uint64_t step_seq;
    double   gpu_elapsed_us;
    uint64_t scratch_bytes_used;
    uint64_t kv_bytes_resident;
    uint32_t ring_slot;
    uint32_t emitted_tokens;
    int32_t  argmax_token_id;
    uint32_t verify_accepted;
    int32_t  status_code;
    uint32_t flags;
    uint32_t reserved0;
    uint32_t reserved1;
} be_step_plan_v2_t;

/*
 * Extended step result envelope carrying output token/logprob buffer addresses and residency
 * telemetry back to Blood's control plane (exact 64 B, zero padding holes).
 */
typedef struct be_step_result_v2_t {
    uint64_t step_seq;
    double   gpu_elapsed_us;
    uint64_t out_tokens_ptr;
    uint64_t out_logprobs_ptr;
    uint64_t resident_kv_bytes;
    int32_t  status_code;
    uint32_t ring_slot;
    uint32_t emitted_count;
    uint32_t specdec_accepted;
    uint32_t active_batch_slots;
    uint32_t flags;
} be_step_result_v2_t;

/*
 * Async SSD -> GPU MoE expert DMA submission descriptor (exact 32 B, 4 per 128 B line).
 * Matches Blood `linear struct ExpertSsdDmaTicket` and `LookaheadSlotRow`.
 */
typedef struct be_expert_dma_desc_v2_t {
    uint64_t ssd_offset;
    uint64_t byte_size;
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t staging_slot;
    uint16_t ticket_epoch_lo;
    uint8_t  codec_kind;
    uint8_t  shard_fd_idx;
} be_expert_dma_desc_v2_t;

/*
 * Standardized cross-backend runtime configuration (exact 128 B, zero padding holes).
 * Binary-identical to `bloodengine.metal.BeRuntimeConfigV2`.
 */
typedef struct be_runtime_config_v2_t {
    uint32_t abi_version;
    uint32_t max_context;
    uint32_t max_batch;
    uint32_t kv_mode;
    uint32_t expert_offload_mode;
    uint32_t expert_offload_pct;
    uint32_t prefix_cache_mode;
    uint32_t ram_cache_mb;
    uint32_t ssd_cache_mb;
    uint32_t engram_mode;
    uint32_t ple_mode;
    uint32_t spec_mode;
    uint32_t draft_k;
    uint32_t flags;
    uint32_t reserved0;
    uint32_t reserved1;
    uint64_t model_dir_ptr;
    uint64_t draft_dir_ptr;
    uint64_t prefix_cache_dir_ptr;
    uint64_t expert_ssd_dir_ptr;
    uint64_t engram_dir_ptr;
    uint64_t reserved_ptrs[3]; /* CUDA: [0] = peer host string, [1] = prompt tokens per pass (0 = auto) */
} be_runtime_config_v2_t;

/*
 * Per-step session telemetry returned by prefill, decode, and SSD prefix save/load
 * (exact 64 B, zero padding holes).
 * Binary-identical to `bloodengine.metal.BeSessionStepOutV2`.
 */
typedef struct be_session_step_out_v2_t {
    uint32_t emitted_count;
    uint32_t specdec_accepted;
    uint32_t prefix_hit_tokens;
    int32_t  status_code;
    double   ttft_or_step_us;
    uint64_t phys_footprint_bytes;
    uint64_t kv_bytes_resident;
    uint64_t ssd_read_bytes;
    uint64_t ssd_write_bytes;
    uint64_t total_tokens_in_ctx;
} be_session_step_out_v2_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(be_batch_ragged_desc_v2_t) == 64u, "be_batch_ragged_desc_v2_t must be 64 B");
_Static_assert(sizeof(be_step_plan_v2_t) == 64u, "be_step_plan_v2_t must be 64 B");
_Static_assert(sizeof(be_step_result_v2_t) == 64u, "be_step_result_v2_t must be 64 B");
_Static_assert(sizeof(be_expert_dma_desc_v2_t) == 32u, "be_expert_dma_desc_v2_t must be 32 B");
_Static_assert(sizeof(be_runtime_config_v2_t) == 128u, "be_runtime_config_v2_t must be 128 B");
_Static_assert(sizeof(be_session_step_out_v2_t) == 64u, "be_session_step_out_v2_t must be 64 B");
#endif

/*
 * Sparse logit-bias entry and GPU-extracted top-logprob pair (exact 8 B each, zero padding holes).
 */
typedef struct be_logit_bias_entry_v2_t {
    int32_t token_id;
    float   bias;
} be_logit_bias_entry_v2_t;

typedef struct be_token_logprob_v2_t {
    int32_t token_id;
    float   logprob;
} be_token_logprob_v2_t;

/* Cooperative prefill / step cancellation callback: return true to abort within 1 chunk. */
typedef bool (*be_cancel_cb_v2_t)(void *ctx);

/*
 * Full GPU sampling, generated-only penalties, sparse logit_bias, 32-bit packed FSM bitmask,
 * exact online logprobs, and cooperative cancellation descriptor (exact 128 B, zero padding holes).
 */
typedef struct be_sampling_desc_v2_t {
    uint32_t abi_version;              /* BLOODENGINE_ABI_V2 (2) */
    float    temperature;              /* <= 0.0f selects exact greedy argmax */
    float    top_p;                    /* (0.0f, 1.0f] full-vocab nucleus threshold */
    uint32_t top_k;                    /* 0 = disabled, 1 = greedy, >1 = exact top-K */
    float    min_p;                    /* [0.0f, 1.0f] relative probability floor p_i >= min_p * p_max */
    float    top_a;                    /* >= 0.0f adaptive floor p_i >= top_a * p_max^2 */
    float    repetition_penalty;       /* 1.0f = disabled; applied strictly ONCE per unique generated token */
    float    frequency_penalty;        /* subtracted as count * frequency_penalty on generated tokens */
    float    presence_penalty;         /* subtracted once per unique generated token */
    uint32_t logit_bias_len;           /* number of be_logit_bias_entry_v2_t entries at logit_bias_ptr */
    uint32_t fsm_bitmask_words;        /* number of uint32_t words at fsm_bitmask_ptr ((vocab + 31) / 32) */
    uint32_t gen_history_len;          /* optional explicit generated-only token history length */
    uint32_t want_logprobs;            /* non-zero writes exact online logprob of sampled token(s) */
    uint32_t top_logprobs;             /* 0..BE_MAX_TOP_LOGPROBS_V2 (20) sorted top alternatives per token */
    uint32_t flags;                    /* BE_SAMP_FLAG_* */
    uint32_t reserved0;
    uint64_t rng_seed;                 /* full 64-bit deterministic seed (all 64 bits preserved) */
    uint64_t logit_bias_ptr;           /* const be_logit_bias_entry_v2_t* */
    uint64_t fsm_bitmask_ptr;          /* const uint32_t* */
    uint64_t gen_history_ptr;          /* optional const int32_t* (0 = use session generated history) */
    uint64_t out_sampled_logprobs_ptr; /* float* [emitted_count] */
    uint64_t out_top_logprobs_ptr;     /* be_token_logprob_v2_t* [emitted_count * top_logprobs] */
    uint64_t cancel_cb_ptr;            /* optional be_cancel_cb_v2_t */
    uint64_t cancel_ctx_ptr;           /* void* passed to cancel_cb_ptr */
} be_sampling_desc_v2_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(be_logit_bias_entry_v2_t) == 8u, "be_logit_bias_entry_v2_t must be 8 B");
_Static_assert(sizeof(be_token_logprob_v2_t) == 8u, "be_token_logprob_v2_t must be 8 B");
_Static_assert(sizeof(be_sampling_desc_v2_t) == 128u, "be_sampling_desc_v2_t must be 128 B");
#endif

/* Query compiled native engine ABI version (must equal BLOODENGINE_ABI_V2). */
uint32_t be_engine_v2_abi_version(void);

/* Create and destroy a native v2 engine instance for the selected backend. */
int32_t be_engine_v2_create(
    uint32_t backend_kind,
    const char *model_dir,
    uint32_t max_context,
    uint32_t max_batch,
    be_engine_v2_t **out_engine
);
void be_engine_v2_destroy(be_engine_v2_t *engine);

/*
 * Single-crossing 3-slot GPU/CPU overlap ring submission and await.
 * `be_engine_v2_submit_step` enqueues the entire ragged batch into `ring_slot` (0..2) and returns
 * a monotonic `out_ticket`; `be_engine_v2_await_step` waits on `ticket` and fills `out_plan` / `out_result`.
 */
int32_t be_engine_v2_submit_step(
    be_engine_v2_t *engine,
    uint32_t ring_slot,
    const be_batch_ragged_desc_v2_t *desc,
    be_flight_ticket_v2_t *out_ticket
);

int32_t be_engine_v2_await_step(
    be_engine_v2_t *engine,
    be_flight_ticket_v2_t ticket,
    be_step_plan_v2_t *out_plan,
    be_step_result_v2_t *out_result
);

/*
 * Async zero-page-cache (`F_NOCACHE` / `io_uring O_DIRECT`) MoE expert DMA submission & retirement.
 * Passing `commit_to_gpu == 0` cancels a stale SpecDec lookahead transfer without committing weights.
 */
int32_t be_engine_v2_submit_expert_dma(
    be_engine_v2_t *engine,
    const be_expert_dma_desc_v2_t *desc,
    be_flight_ticket_v2_t *out_dma_ticket
);

int32_t be_engine_v2_retire_expert_dma(
    be_engine_v2_t *engine,
    be_flight_ticket_v2_t dma_ticket,
    uint32_t commit_to_gpu
);

/*
 * macOS `NSProcessInfo` `NSActivityLatencyCritical` App Nap assertion helpers
 * matching Blood's compile-time `linear struct AppNapLease`.
 */
be_app_nap_token_t be_app_nap_begin_v2(const char *reason_utf8);
void be_app_nap_end_v2(be_app_nap_token_t token);

/*
 * Dynamic-dispatch C ABI v2 session lifecycle, inference, SSD prefix cache, and footprint APIs.
 */
int32_t be_engine_v2_create_configured(
    uint32_t backend_kind,
    const be_runtime_config_v2_t *cfg,
    be_engine_v2_t **out_engine
);

int32_t be_engine_v2_prefill_ids(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    int32_t *out_first_token,
    be_session_step_out_v2_t *out_stats
);

/*
 * Optional (dlsym may return NULL): read a long prompt in parts, so that other chats get their turn in between.
 * Always pass the WHOLE prompt: the saved-prefix lookup sees all of it, and the engine reads on to `end_pos`
 * (< prompt_len) without producing a token. `out_stats->total_tokens_in_ctx` is the position reached, which is
 * past `end_pos` after a longer saved prefix. Finish with be_engine_v2_prefill_ids on the same prompt.
 */
int32_t be_engine_v2_prefill_part(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    uint32_t end_pos,
    be_session_step_out_v2_t *out_stats
);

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
    be_session_step_out_v2_t *out_stats
);

int32_t be_engine_v2_save_prefix_ssd(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats
);

int32_t be_engine_v2_load_prefix_ssd(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats
);

int32_t be_engine_v2_reset_session(
    be_engine_v2_t *engine,
    uint64_t session_id
);

/* Exact macOS `task_vm_info.phys_footprint` (bytes) for unified-memory telemetry. */
uint64_t be_process_phys_footprint_bytes(void);

/*
 * Additive Engine ABI v2 Extensions:
 *   1. GPU sampling, generated-only penalties, sparse logit_bias, packed FSM bitmask, exact Top-20
 *      online logprobs, and cooperative prefill cancellation (`be_sampling_desc_v2_t`).
 *   2. Token-verified incremental 4K/row-delta SSD prefix matching & persistence (`restored < prompt_len`).
 *   3. Multi-slot ragged prefill/decode I/O binding for `be_engine_v2_submit_step` / `await_step` (`B=1..64`).
 */
int32_t be_engine_v2_set_session_sampling(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const be_sampling_desc_v2_t *sampling
);

int32_t be_engine_v2_prefill_sampled(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    const be_sampling_desc_v2_t *sampling,
    int32_t *out_first_token,
    be_session_step_out_v2_t *out_stats
);

int32_t be_engine_v2_decode_sampled(
    be_engine_v2_t *engine,
    uint64_t session_id,
    int32_t last_token,
    const be_sampling_desc_v2_t *sampling,
    int32_t *out_tokens,
    uint32_t max_out_tokens,
    be_session_step_out_v2_t *out_stats
);

int32_t be_engine_v2_match_and_restore_prefix(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats
);

int32_t be_engine_v2_save_prefix_tokens_ssd(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t token_count,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats
);

int32_t be_engine_v2_bind_batch_slot_io(
    be_engine_v2_t *engine,
    uint32_t ring_slot,
    const int32_t *in_tokens_flat,
    uint32_t total_in_tokens,
    const be_sampling_desc_v2_t *slot_sampling_descs,
    uint32_t num_sampling_descs,
    int32_t *out_tokens_buf,
    float *out_logprobs_buf,
    uint32_t max_out_slots
);

/* ============================================================================
 * Append-Only Optional C ABI v2 Extensions (Backwards-Compatible via dlsym)
 *
 * Existing native engine libraries that do not yet export these optional symbols
 * continue working unchanged; bridge wrappers return BE_ERR_UNSUPPORTED (-10).
 * ============================================================================ */

#ifndef BE_ERR_UNSUPPORTED
#define BE_ERR_UNSUPPORTED (-10)
#endif

#ifndef BE_ERR_NON_FINITE_STATE
#define BE_ERR_NON_FINITE_STATE (-11)
#endif

/*
 * Evaluate raw next-token FP32 logits for `session_id` after feeding `token_id`
 * without running native-side sampling, enabling Blood's full composable sampler
 * (`DRY`/`XTC`/`TFS`/`typical_p`/split-history penalties), `CompiledJsonSchemaFsm`
 * masking, exact `f64` `logprobs`/`top_logprobs`, and live `/v1/probes`.
 */
int32_t be_engine_v2_eval_logits(
    be_engine_v2_t *engine,
    uint64_t session_id,
    int32_t token_id,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats
);

/*
 * Single-crossing batched multi-slot decode step for concurrent HTTP batching
 * (`slot_count` in 1..64). Callers fall back cleanly per slot on BE_ERR_UNSUPPORTED.
 */
int32_t be_engine_v2_decode_batch_v2(
    be_engine_v2_t *engine,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats
);

/*
 * Single-crossing batched multi-slot decode step with per-slot GPU sampling parameters
 * (`slot_count` in 1..64). Greedy slots (`temperature <= 0.0f || top_k == 1u`) use exact
 * GPU argmax, while non-greedy slots sample on GPU using `slot_params[s]` in the same
 * batched forward pass. Callers fall back cleanly on BE_ERR_UNSUPPORTED.
 */
int32_t be_engine_v2_decode_batch_sampled_v2(
    be_engine_v2_t *engine,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const BeSampleParams *slot_params,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats
);

/*
 * How many chats the loaded engine keeps apart at once. A server must not start more replies than this.
 */
uint32_t be_engine_v2_batch_slots(be_engine_v2_t *engine);

/*
 * Tokens (prompt + reply) one chat may hold. With max_context = 0, or when memory is short, the engine picks it itself.
 */
uint32_t be_engine_v2_context_tokens(be_engine_v2_t *engine);

/*
 * One step for several chats that share a pass, each moving by one or more tokens.
 * - Tokens: chat b gets 1..min(max_out[b], BE_STEP_BATCH_MAX_TOKENS) greedy tokens at
 *   out_tokens[b * BE_STEP_BATCH_MAX_TOKENS ...] and their number in out_counts[b].
 * - Scores, with vocab_cap > 0: last_tokens[b] is read and its scores land at out_logits_f32[b * vocab_cap ...];
 *   the caller chooses the token. max_out, out_tokens and out_counts are not used.
 * BE_ERR_UNSUPPORTED, with no chat moved, where the model can't do it: fall back to one chat at a time.
 * BE_ERR_UNAVAILABLE, with no chat moved, where scores can't be had just now: ask again at the next step.
 */
#define BE_STEP_BATCH_MAX_SLOTS  16u
#define BE_STEP_BATCH_MAX_TOKENS 8u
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
    be_session_step_out_v2_t *out_stats
);

/* Dynamic-dispatch bridge wrappers exported by metal_bridge.m / metal_stub.c */
uint32_t be_metal_v2_batch_slots(uint64_t handle);
uint32_t be_metal_v2_context_tokens(uint64_t handle);
int32_t be_metal_v2_prefill_part(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    uint32_t end_pos,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_step_batch(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const uint32_t *max_out,
    int32_t *out_tokens,
    uint32_t *out_counts,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_eval_logits(
    uint64_t handle,
    uint64_t session_id,
    int32_t token_id,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_decode_batch_v2(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_decode_batch_sampled_v2(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const BeSampleParams *slot_params,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats
);

/*
 * Configure per-request native prefix cache isolation salt (`cache_salt_hash`, 0 = unsalted)
 * and cache read bypass (`bypass_cache_read != 0` skips native lookup_prefix_lcp completely).
 * Backwards-compatible via dlsym (returns BE_ERR_UNSUPPORTED on older dylibs).
 */
int32_t be_engine_v2_set_prefix_controls(
    be_engine_v2_t *engine,
    uint64_t cache_salt_hash,
    uint32_t bypass_cache_read
);

/*
 * Drain active work and release GPU model weights, KV/SSM/drafter buffers, and RAM prefix
 * cache cleanly (e.g. keep_alive=0 unload) without tearing down the engine handle.
 * Backwards-compatible via dlsym (returns BE_ERR_UNSUPPORTED on older dylibs).
 */
int32_t be_engine_v2_unload(be_engine_v2_t *engine);

int32_t be_metal_v2_set_prefix_controls(
    uint64_t handle,
    uint64_t cache_salt_hash,
    uint32_t bypass_cache_read
);

int32_t be_metal_v2_unload(uint64_t handle);

/*
 * Lock-Free SPSC Async Pipelined Decode Token-Mirror (Wave 29C):
 *   - `be_engine_v2_submit_decode_async` enqueues decode step `t+1` non-blockingly over
 *     an `alignas(128)` lock-free SPSC ring (~110 ns host crossing!) so Metal GPU starts
 *     encoding & executing `t+1` immediately while Blood detokenizer + reasoning/tool parser
 *     + JSON-FSM + SSE framer emits step `t` in parallel (0.0 ms inter-token host bubble!).
 *   - `be_engine_v2_await_decode_async` awaits `ticket` and fills `out_tokens` / `out_stats`.
 *   - `be_engine_v2_set_prefix_save_cutoff` stages a pre-`<think>` KV/recurrent checkpoint at
 *     `save_token_count` during the next `BE_V2_OP_PREFILL` so Turn-2 `< 4096` hits SSD immediately.
 * All three symbols are backwards-compatible optional `dlsym` extensions (`BE_ERR_UNSUPPORTED` on older dylibs).
 */
int32_t be_engine_v2_submit_decode_async(
    be_engine_v2_t *engine,
    uint64_t session_id,
    int32_t last_token,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t rng_seed,
    uint32_t max_out_tokens,
    be_flight_ticket_v2_t *out_ticket
);

int32_t be_engine_v2_await_decode_async(
    be_engine_v2_t *engine,
    be_flight_ticket_v2_t ticket,
    int32_t *out_tokens,
    uint32_t max_out_tokens,
    be_session_step_out_v2_t *out_stats
);

int32_t be_engine_v2_set_prefix_save_cutoff(
    be_engine_v2_t *engine,
    uint64_t session_id,
    uint32_t save_token_count
);

int32_t be_metal_v2_submit_decode_async(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    uint32_t max_out,
    uint64_t *out_ticket
);

int32_t be_metal_v2_await_decode_async(
    uint64_t handle,
    uint64_t ticket,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_set_prefix_save_cutoff(
    uint64_t handle,
    uint64_t session_id,
    uint32_t save_token_count
);

/* Multi-node serve worker entry (Ranks 1..W-1 driven by Rank 0 over RoCEv2).
 * Also reachable via `be_engine_v2_await_step(eng, BE_SERVE_WORKER_TICKET, ...)` for unified v2 bridges. */
#define BE_SERVE_WORKER_TICKET 0x574F524B45525632ULL
int32_t be_engine_v2_run_worker_loop(be_engine_v2_t *engine);

/*
 * Optional Vision Tower & Multimodal Prefill C ABI v2 Extensions (backwards-compatible via dlsym).
 *
 * - `be_engine_v2_encode_image`: runs the loaded vision tower + multimodal projector on an RGB CHW
 *   FP32 image `[3, height, width]` into `[out_num_tokens, out_hidden_dim]` LLM-space embeddings.
 *   Passing `out_embeds == NULL` queries `out_num_tokens` and `out_hidden_dim` without running.
 * - `be_engine_v2_prefill_multimodal`: prefills `prompt_ids[0..prompt_len)` where each contiguous
 *   run of `image_token_id` tokens is replaced on GPU by the corresponding rows of `image_embeds`
 *   (`num_image_tokens * hidden_dim` floats) and uses bidirectional attention within image spans.
 */
int32_t be_engine_v2_encode_image(
    be_engine_v2_t *engine,
    const float *rgb_chw,
    uint32_t height,
    uint32_t width,
    float *out_embeds,
    uint32_t max_floats,
    uint32_t *out_num_tokens,
    uint32_t *out_hidden_dim,
    be_session_step_out_v2_t *out_stats
);

int32_t be_engine_v2_prefill_multimodal(
    be_engine_v2_t *engine,
    uint64_t session_id,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    const float *image_embeds,
    uint32_t num_image_tokens,
    int32_t image_token_id,
    int32_t *out_first_token,
    be_session_step_out_v2_t *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_ENGINE_ABI_H */

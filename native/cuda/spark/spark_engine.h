/*
 * spark_engine.h — Native GB10 Multi-Family LLM / Embedding / Vision Inference Engine ABI.
 *
 * Supports:
 *   - Architectures: BERT/BGE, Llama, Qwen2, Qwen3, Qwen3-MoE, Qwen3.5 (GDN+GQA),
 *     Gemma-2/3 (1+w norm, GeGLU, SWA, softcap), Muse-Glimmer (gated attn, 4-norm, NoPE+SWA),
 *     LFM2/2.5 (ShortConv+GQA+MoE), Mamba-2/Falcon-H1, and Vision Towers (ViT/SigLIP/Muse-Vision)
 *   - Formats: Safetensors (F32, BF16, F16, Compact BF12, JANG Affine 1..8-bit, JANGH2 H32,
 *     Block-FP8, NVFP4, W8A16) & Native GGUF (F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q6_K)
 *   - Default CUDA FP8 E4M3 KV cache (switchable to Lossless BF16 or Compact TQ4)
 *   - Zero-page-cache O_DIRECT weight & prefix-cache I/O
 *   - cuBLASLt Tensor Core prefill + CUDA Graph decode + Continuous Batching B=1..16
 *   - Rule-0 Adaptive SpecDec + Dual-Rail ConnectX-7 RoCEv2 TP=2
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_SPARK_ENGINE_H
#define BLOODENGINE_SPARK_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct be_sampling_desc_v2_t be_sampling_desc_v2_t;

typedef struct be_engine be_engine_t;

typedef enum be_kv_mode_t {
    BE_KV_FP8_DEFAULT = 0, /* Default CUDA FP8 E4M3 per-32 block KV */
    BE_KV_BF16        = 1, /* Lossless BF16 KV */
    BE_KV_TQ4         = 2, /* Compact 4-bit FWHT32 word-packed KV */
    BE_KV_TQ2         = 3, /* Ultra-compact 2-bit FWHT32 KV */
} be_kv_mode_t;

typedef enum be_weight_mode_t {
    BE_WEIGHT_NATIVE  = 0, /* Use model's native quant/dtype */
    BE_WEIGHT_BF12    = 1, /* Auto-pack BF16 linear weights into compact 12-bit lossy BF12 (1.5 B/param) */
} be_weight_mode_t;

#define BE_SPARK_ENGINE_OPTS_ABI_VERSION 1u

typedef struct be_engine_opts_t {
    uint32_t    struct_size;      /* sizeof(be_engine_opts_t) for forward/backward ABI safety (0 = current) */
    uint32_t    abi_version;      /* BE_SPARK_ENGINE_OPTS_ABI_VERSION (1) */
    const char *model_path;       /* Directory with config.json + *.safetensors, OR a .gguf file */
    uint32_t    kv_mode;          /* be_kv_mode_t (default 0 = FP8 E4M3) */
    uint32_t    weight_mode;      /* be_weight_mode_t (default 0 = native, 1 = BF12) */
    uint32_t    max_seq_len;      /* Max KV context capacity (0 = automatic: 32768, less if the model or the memory holds less) */
    uint32_t    max_batch_size;   /* Max concurrent batch slots (default 1, up to 16) */
    uint32_t    use_cuda_graph;   /* 1 = capture M=1 decode CUDA Graph */
    uint32_t    use_direct_io;    /* 1 = O_DIRECT zero-page-cache weight load */
    uint32_t    tp_rank;          /* 0 or 1 */
    uint32_t    tp_world_size;    /* 1 (single Spark) or 2 (dual-rail ConnectX-7 RoCEv2) */
    uint32_t    roce_port;        /* Bootstrap TCP port for TP=2 */
    const char *roce_peer_host;   /* Rank 0 peer host for TP=2 */
    uint32_t    load_vision;      /* 1 = load vision tower if present */
    const char *ssd_cache_dir;    /* Optional bounded O(1) oldest-cache evicting SSD prefix cache dir */
    uint32_t    ssd_cache_mb;     /* Disk quota in MiB for ssd_cache_dir (default 512 MiB) */
    uint32_t    profile_ms;       /* 1 = record & print exact per-component GPU event ms breakdown */
    const char *draft_path;       /* Optional explicit DFlash2 drafter directory (auto-detects <model>/dflash2) */
    uint32_t    draft_k;          /* Optional max draft tokens K (0 = auto 8..15) */
    const char *engram_dir;       /* Optional SSD Engram shard directory for conditional memory layers */
    uint32_t    dcp_size;         /* Distributed Context Parallelism degree (0 or 1 = off, 2..4 = MLA KV sharding) */
} be_engine_opts_t;

typedef struct be_engine_info_t {
    char     arch_name[64];
    char     quant_summary[64];
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t is_bert;
    uint32_t has_vision;
    uint32_t tp_world_size;
    uint64_t weight_bytes;
    uint64_t kv_bytes;
    double   load_ms;
    double   page_cache_delta_mb; /* Linux /proc/meminfo Cached delta during load */
} be_engine_info_t;

typedef struct be_gen_stats_t {
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    uint32_t prefix_hit_tokens;
    uint32_t spec_draft_tokens;
    uint32_t spec_accepted_tokens;
    double   ttft_ms;
    double   prefill_tok_s;
    double   decode_tok_s;
    double   ssd_save_ms;
    double   ssd_load_ms;
    uint64_t ssd_evictions;
    uint64_t ssd_recycled_slabs;
    double   ssd_used_mb;
} be_gen_stats_t;

int32_t be_engine_load(const be_engine_opts_t *opts, be_engine_t **out_eng, be_engine_info_t *out_info);
void    be_engine_free(be_engine_t *eng);

/* BERT / BGE encoder forward -> CLS + L2 normalized embedding */
int32_t be_engine_embed(
    be_engine_t *eng, const int32_t *token_ids, uint32_t seq_len,
    float *out_embed, uint32_t *out_dim, double *out_ms);

/* Single-step / prefill logits forward (writes vocab_size F32 logits for last token) */
int32_t be_engine_forward_logits(
    be_engine_t *eng, const int32_t *token_ids, uint32_t seq_len, uint32_t start_pos,
    float *out_logits_f32);

/* Reset KV / SSM state for slot 0 */
int32_t be_engine_reset_state(be_engine_t *eng);

/* Save / restore slot 0 for the same local checkpoint, KV mode and TP rank.
 * Recurrent layers return BE_ERR_UNAVAILABLE. Manual snapshots carry no prompt
 * identity and must be restored explicitly. Generation checks tokens separately. */
int32_t be_engine_save_kv_ssd(be_engine_t *eng, const char *path, uint32_t seq_len, double *out_ms);
int32_t be_engine_load_kv_ssd(be_engine_t *eng, const char *path, uint32_t *out_seq_len, double *out_ms);

/* Greedy autoregressive / N-gram speculative generation.
 * Pass a single EOS ID, -1 to disable stopping, or BE_EOS_FROM_CONFIG. */
#define BE_EOS_FROM_CONFIG (-2)
int32_t be_engine_generate(
    be_engine_t *eng,
    const int32_t *prompt_ids, uint32_t prompt_len,
    uint32_t max_new_tokens,
    int32_t eos_token_id,
    uint32_t enable_ngram_spec,
    const char *ssd_prefix_path,
    int32_t *out_tokens, uint32_t *out_len,
    be_gen_stats_t *out_stats);

/* Continuous Batched Ragged-KV FP8 Decode across B concurrent prompts (B <= 16) */
int32_t be_engine_bench_batch(
    be_engine_t *eng,
    uint32_t batch_size,
    const int32_t *prompt_ids, uint32_t prompt_len,
    uint32_t gen_steps,
    int32_t *out_first_tokens,
    double *out_agg_tok_s);

/* Vision Tower forward (Muse-Glimmer / SigLIP / ViT) */
int32_t be_engine_vision_forward(
    be_engine_t *eng, const float *patch_feats, uint32_t num_patches,
    float *out_feats, uint32_t *out_dim, double *out_ms);

/* GPU vs FP64 CPU Codec & Chunked-WY16 Self-Test (JANGT, JANGH, MXFP8, KDA, GGUF-IQ/TQ, GDN-WY16) */
int32_t be_engine_selftest_codecs(void);

/* Dual-Mode Engram Conditional Memory Benchmark (--engram-ssd O_DIRECT vs --engram-vram GPU gather) */
int32_t be_engine_engram_bench(const char *path, uint32_t test_vram);

/* Fast chunked greedy prefill: commits native drafter taps and returns GPU argmax (4 B D2H).
 * Caller should call be_engine_reset_state before starting a fresh sequence at start_pos == 0. */
int32_t be_engine_prefill_greedy(
    be_engine_t *eng,
    const int32_t *token_ids,
    uint32_t seq_len,
    uint32_t start_pos,
    uint32_t enable_spec,
    int32_t *out_first_token,
    double *out_prefill_ms);

/* Single greedy decode step starting from (cur_token, pos):
 * - When enable_spec != 0, max_burst >= 2, pos + 2 < max_seq_len, and a native drafter
 *   (DFlash2 / MTP / DFly2 / DSpark) is loaded: runs ONE native propose+verify+commit cycle,
 *   emitting 1..min(max_burst, acc + 1) exact greedy tokens into out_tokens[0..*out_count-1].
 * - Otherwise: runs ONE CUDA-graphed M=1 AR step with 4-byte GPU argmax (*out_count = 1). */
int32_t be_engine_decode_step_greedy(
    be_engine_t *eng,
    int32_t cur_token,
    uint32_t pos,
    uint32_t enable_spec,
    uint32_t max_burst,
    int32_t *out_tokens,
    uint32_t *out_count,
    uint32_t *out_drafted,
    uint32_t *out_accepted);

/* Cooperative prefill cancellation callback (`return true` aborts prefill within 1 chunk). */
typedef bool (*be_cancel_cb_t)(void *ctx);
void be_engine_set_cancel_callback(be_engine_t *eng, be_cancel_cb_t cb, void *ctx);

/* Multi-slot (`B = 1..64`) state management & telemetry queries. */
uint32_t be_engine_max_batch_slots(const be_engine_t *eng);
uint32_t be_engine_context_tokens(const be_engine_t *eng);
uint64_t be_engine_slot_kv_bytes_for_tokens(const be_engine_t *eng, uint32_t seq_len);
int32_t  be_engine_reset_slot_state(be_engine_t *eng, uint32_t slot_idx);

/* Slot-aware chunked prefill with exact GPU sampling (`T >= 0`, penalties, bias, FSM, Top-20 logprobs),
 * cooperative mid-prefill cancellation (`BE_ERR_CANCELLED`), and optional exact `prompt_len - 1`
 * token-verified 4K/row-delta SSD prefix capture (`auto_save_prefix_m1 != 0`). */
int32_t be_engine_prefill_sampled_slot(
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
    uint64_t *out_ssd_write_bytes);

/* Slot-aware single decode step with exact GPU sampling (or Rule-0 SpecDec burst when unconstrained greedy). */
int32_t be_engine_decode_sampled_slot(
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
    uint32_t *out_accepted);

/* Private v2 RAM replay. The opening step stores only its new attention row and the
 * updated recurrent state. Neither format is written to the shared prefix pool. */
size_t be_engine_retry_bytes(const be_engine_t *eng, uint32_t seq_len, bool opening);
uint8_t *be_engine_retry_storage(be_engine_t *eng, size_t bytes);
int32_t be_engine_copy_retry(be_engine_t *eng, uint32_t seq_len, bool opening,
                            uint8_t *data, size_t bytes, bool restore);

/* Token-verified async/4K-delta prefix match+restore (`*out_restored_tokens < prompt_len` strictly enforced!)
 * and incremental row-delta save supporting dense, MoE, hybrid (`ShortConv`/`GDN`), frontier runtimes,
 * and warm DFlash2 circular-ring KV. */
int32_t be_engine_match_and_restore_prefix_slot(
    be_engine_t *eng,
    uint32_t slot_idx,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    const char *explicit_key_hex,
    uint32_t *out_restored_tokens,
    uint64_t *out_ssd_read_bytes,
    double *out_load_ms);

int32_t be_engine_save_prefix_verified_slot(
    be_engine_t *eng,
    uint32_t slot_idx,
    const int32_t *token_ids,
    uint32_t seq_len,
    uint32_t base_hit_seq,
    const char *explicit_key_hex,
    uint64_t *out_ssd_write_bytes,
    double *out_save_ms);

void be_engine_drain_prefix_flusher(be_engine_t *eng);
void be_engine_set_exact_prefill_parity(be_engine_t *eng, uint32_t enable);

/* Slot-aware raw FP32 next-token logits evaluation (`be_engine_v2_eval_logits`). */
int32_t be_engine_forward_logits_slot(
    be_engine_t *eng,
    uint32_t slot_idx,
    const int32_t *token_ids,
    uint32_t seq_len,
    uint32_t start_pos,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len);

/* Multi-slot ragged prefill-chunk + decode + GPU sampling batch execution (`B = 1..64`)
 * for `be_engine_v2_submit_step` / `be_engine_v2_await_step` (`0-ULP` `B>1 == B=1` parity). */
typedef struct be_spark_batch_slot_req_t {
    uint32_t slot_idx;
    uint32_t start_pos;
    uint32_t token_count;
    uint32_t gen_hist_len;
    const int32_t *tokens;
    const int32_t *gen_hist;
    const be_sampling_desc_v2_t *sampling;
    uint64_t rng_seed_override;
    uint32_t use_rng_override;
    uint32_t reserved0;
} be_spark_batch_slot_req_t;

int32_t be_engine_step_multi_slot_async(
    be_engine_t *eng,
    const be_spark_batch_slot_req_t *reqs,
    uint32_t num_reqs,
    void *done_cuda_event,
    int32_t *out_tokens_pinned,
    float *out_logprobs_pinned);

/* One greedy step for several chats at once, each with its own guesses, all checked in one pass.
 * DeepSeek V4.1 on one Spark; BE_ERR_UNAVAILABLE elsewhere. Every slot must have been read with
 * be_engine_prefill_sampled_slot or be_engine_step_multi_slot_async. Slot b's new tokens land in
 * out_tokens[b * 8 ...], out_counts[b] of them (at least one). */
typedef struct be_spark_seat_step_t {
    uint32_t slot_idx;
    uint32_t pos;        /* position of cur_token */
    int32_t  cur_token;
    uint32_t max_emit;   /* 1..8 */
} be_spark_seat_step_t;

int32_t be_engine_decode_multi_slot_greedy(
    be_engine_t *eng,
    const be_spark_seat_step_t *steps,
    uint32_t num_steps,
    uint32_t enable_spec,
    int32_t *out_tokens,
    uint32_t *out_counts,
    uint32_t *out_drafted,
    uint32_t *out_accepted);

/* Nonzero when several slots can go through the model in one pass with be_engine_decode_multi_slot_greedy
 * and be_engine_logits_multi_slot. */
uint32_t be_engine_slots_share_pass(const be_engine_t *eng);

/* Read one token for each of several chats in one pass and give back every chat's scores: row i lands at
 * out_logits[i * vocab_cap ...], *out_vocab_len of them. max_emit is not used. Same slots and same
 * BE_ERR_UNAVAILABLE as be_engine_decode_multi_slot_greedy. */
int32_t be_engine_logits_multi_slot(
    be_engine_t *eng,
    const be_spark_seat_step_t *steps,
    uint32_t num_steps,
    float *out_logits,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len);

/* The scores the last be_engine_prefill_sampled_slot of this slot ended with, for the token at next_pos.
 * Models whose state moves with every token keep them, on one Spark; BE_ERR_UNAVAILABLE when there are none. */
int32_t be_engine_prefill_logits(
    const be_engine_t *eng,
    uint32_t slot_idx,
    uint32_t next_pos,
    float *out_logits,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len);
/* Single-pass multi-slot batched sampled decode (`B = 1..64`) using `spark_certified_sampler.cuh`:
 * Executes ONE `forward_batched_decode_slots` pass to produce `[B, V]` logits on GPU (zero extra
 * weight sweeps), takes exact GPU argmax for greedy slots (`temperature <= 0.0f || top_k == 1u`),
 * and runs the certified position-keyed Philox-4x32 GPU sampler keyed by
 * `(seed, session_id, start_pos, vocab_id)` for sampled slots (`0-ULP` solo == batch). */
typedef struct be_spark_batch_sampled_slot_t {
    uint32_t slot_idx;
    uint32_t start_pos;
    int32_t  token_id;
    uint32_t top_k;
    float    temperature;
    float    top_p;
    float    min_p;
    uint32_t reserved0;
    uint64_t session_id;
    uint64_t seed;
} be_spark_batch_sampled_slot_t;

int32_t be_engine_step_multi_slot_sampled(
    be_engine_t *eng,
    const be_spark_batch_sampled_slot_t *slots,
    uint32_t num_slots,
    int32_t *out_tokens);

/* Live Strata 3-Tier NVMe Expert Pager (`SparkStrataGpuPool`) telemetry (`0 B` UMA RAM tier). */
typedef struct be_strata_telemetry_v2_t {
    uint64_t vram_pool_bytes;
    uint64_t staging_ring_bytes;
    uint64_t ram_tier_bytes;
    uint64_t lookups;
    uint64_t vram_hits;
    uint64_t prefetch_hits;
    uint64_t nvme_misses;
    uint64_t nvme_read_bytes;
    uint64_t l1_prefetches_enq;
    uint64_t l2_prefetches_enq;
    uint64_t prefill_warmed_slots;
    uint32_t num_vram_slots;
    uint32_t offload_active;
    double   read_amp;
} be_strata_telemetry_v2_t;

int32_t be_engine_get_strata_telemetry(
    const be_engine_t *eng,
    be_strata_telemetry_v2_t *out_tel);

/* Pure-C helpers for `spark_engine_abi_v2.cpp` verified prefix pool & async ring pinned DMA events. */
#define BE_PREFIX_FLAG_HAS_MEDIA (1u << 0)

uint32_t be_engine_has_verified_prefix_pool(const be_engine_t *eng);
/* Length of the longest saved start of this prompt (< prompt_len), 0 if none. Looks only, loads nothing. */
uint32_t be_engine_longest_saved_prefix(be_engine_t *eng, const int32_t *prompt_ids, uint32_t prompt_len);
int32_t  be_engine_peek_prefix_key_tokens(be_engine_t *eng, const char *explicit_key_hex, uint32_t *out_saved_tokens);
int32_t  be_engine_set_slot_media_digest(be_engine_t *eng, uint32_t slot_idx, uint64_t media_digest, uint32_t prefix_flags);
int32_t  be_engine_roce_bcast_ctrl(be_engine_t *eng, void *msg_64b);
int32_t  be_engine_roce_bcast_host_bytes(be_engine_t *eng, void *host_buf, size_t nbytes, uint32_t root_rank);
int32_t  be_spark_ring_io_alloc(uint32_t max_slots, void **out_start_ev, void **out_done_ev,
                                int32_t **out_toks_pin, float **out_lps_pin);
void     be_spark_ring_io_free(void *start_ev, void *done_ev, int32_t *toks_pin, float *lps_pin);
int32_t  be_spark_ring_event_sync(void *start_ev, void *done_ev, double *out_elapsed_us);
int32_t  be_spark_record_stream_event(be_engine_t *eng, void *ev);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_SPARK_ENGINE_H */

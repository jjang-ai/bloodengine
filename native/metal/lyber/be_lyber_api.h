#ifndef BLOODENGINE_LYBER_API_H
#define BLOODENGINE_LYBER_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// BloodEngine Native Apple Silicon Metal Runtime for Lyber Packages
// Pure Objective-C++ / Metal 3.2 (M1-M4) & Metal 4.0 MPP/NAX (M5+)
// Zero Python / MLX / vMLX runtime dependencies.
// ============================================================================

typedef enum be_model_family {
    BE_FAMILY_UNKNOWN = 0,
    BE_FAMILY_HY41    = 1,  // Hy4.1 Flash (JANGH3 + Engram + DFly2 + ViT)
    BE_FAMILY_LING33  = 2,  // Ling-3.3 Flash (JANGT15 + KDA + MLA + DSpark + ViT)
} be_model_family_t;

typedef enum be_kv_quant {
    BE_KV_BF16 = 0,
    BE_KV_Q8   = 1,
} be_kv_quant_t;

typedef enum be_ssd_cache_mode {
    BE_CACHE_OFF       = 0,
    BE_CACHE_RAM       = 1,
    BE_CACHE_SSD_FULL  = 2,
    BE_CACHE_SSD_DELTA = 3,  // MFlashKV 4 KiB delta blocks
} be_ssd_cache_mode_t;

typedef enum be_evict_policy {
    BE_EVICT_LRU  = 0,
    BE_EVICT_FIFO = 1,
} be_evict_policy_t;

typedef enum be_expert_prefetch_mode {
    BE_PREFETCH_RESIDENT   = 0,
    BE_PREFETCH_DEMAND     = 1,
    BE_PREFETCH_HOT_SET    = 2,
    BE_PREFETCH_L1_PRED    = 3,
    BE_PREFETCH_ADAPTIVE   = 4,
    BE_PREFETCH_SPEC_AWARE = 5,
} be_expert_prefetch_mode_t;

typedef enum be_io_mode {
    BE_IO_PREAD_NOCACHE = 0,
    BE_IO_MMAP          = 1,
    BE_IO_PREAD_CACHED  = 2,
} be_io_mode_t;

typedef struct be_device_caps {
    char     device_name[128];
    char     os_version[64];
    char     metal_sdk_version[64];
    uint32_t gpu_family_gen;      // 7=M1, 8=M2, 9=M3/M4, 10=M5 (or Apple9/Apple10)
    uint32_t chip_generation;     // 1=M1, 2=M2, 3=M3, 4=M4, 5=M5
    uint64_t unified_memory_bytes;
    uint64_t recommended_working_set_bytes;
    uint32_t has_metal3;
    uint32_t has_metal4;
    uint32_t has_nax_mpp;         // True ONLY after runtime numerical probe passes
    uint32_t has_nax_int8;        // True ONLY after INT8 matmul2d numerical probe passes
    uint32_t force_metal3;        // True when forced to portable Metal 3 path
    uint32_t dual_die_ultra;      // True on Ultra chips
    float    nax_bf16_probe_max_err;
    float    nax_int8_probe_max_err;
    char     metallib_m3_path[512];
    char     metallib_m4_path[512];
} be_device_caps_t;

typedef struct be_runtime_config {
    uint32_t force_metal3;         // Disable Metal 4 MPP/NAX even on M5
    uint32_t use_fused_kernels;    // 1 = fused megakernels, 0 = unfused reference
    uint32_t use_nax_int8_prefill; // 1 = allow INT8 NAX on eligible large prefills
    uint32_t use_speculation;      // 1 = enable DFly2 / DSpark when bundled
    uint32_t spec_draft_tokens;    // Draft depth (default 4 for DFly2, 4 for DSpark)
    uint32_t kv_quant;             // be_kv_quant_t (default BE_KV_Q8)
    uint32_t max_context_len;      // Max KV capacity (default 36864)
    uint32_t engram_prefetch;      // 1 = async 9-layer background Engram prefetch
    uint32_t engram_cache_mb;      // RAM cache budget for SSD Engram rows (default 1024 MiB)
    uint32_t media_cache_enable;   // 1 = cache vision embeddings keyed by content/grid hash
    uint32_t ssd_cache_mode;       // be_ssd_cache_mode_t
    uint32_t evict_policy;         // be_evict_policy_t
    uint64_t ssd_cache_quota_bytes;// Bounded scratch quota (default 16 GiB max)
    char     ssd_cache_dir[512];   // Dedicated private cache directory outside packages
    uint32_t expert_prefetch_mode; // be_expert_prefetch_mode_t
    uint32_t expert_io_mode;       // be_io_mode_t
    uint64_t expert_budget_bytes;  // 0 = fully resident; >0 = constrained expert RAM pool
    uint32_t max_inflight_io_mb;   // Bounded outstanding SSD prefetch bytes (default 64 MiB)
    uint32_t trace_gpu_timestamps; // 1 = record MTLCommandBuffer GPUStartTime/GPUEndTime
    uint32_t seed;                 // Deterministic RNG seed
    float    temperature;          // 0.0 = greedy deterministic
    float    top_p;                // Default 1.0
    int32_t  top_k;                // Default 0
} be_runtime_config_t;

typedef struct be_run_telemetry {
    // Wall-clock timings (ms)
    double load_ms;
    double vision_preprocess_ms;
    double vision_encode_ms;
    double cache_restore_ms;
    double prefill_ms;
    double ttft_ms;
    double decode_ms;
    double spec_draft_ms;
    double spec_verify_ms;
    double cache_save_block_ms;    // Blocking time before tool dispatch
    double cache_save_async_ms;    // Background async write completion time
    double total_wall_ms;

    // GPU hardware timestamps (ms) from MTLCommandBuffer
    double gpu_vision_ms;
    double gpu_prefill_ms;
    double gpu_decode_ms;

    // Execution counters (prove native vs fallback!)
    uint64_t native_metal3_dispatches;
    uint64_t native_m4_nax_bf16_dispatches;
    uint64_t native_m4_nax_int8_dispatches;
    uint64_t mlx_bridge_dispatches;  // Always 0 in native Lyber path
    uint64_t cpu_fallback_ops;       // Token sampling / Engram hash / disk I/O orchestration
    uint64_t command_buffers_submitted;
    uint64_t cpu_sync_waits;

    // Token & speculation metrics
    uint32_t prompt_tokens;
    uint32_t cached_prefix_tokens;
    uint32_t generated_tokens;
    uint32_t spec_draft_proposed;
    uint32_t spec_draft_accepted;
    uint32_t spec_verify_steps;
    double   prefill_tok_s;
    double   decode_tok_s;

    // Memory & SSD I/O (separate unified memory accounting!)
    uint64_t phys_footprint_bytes;
    uint64_t resident_weights_bytes;
    uint64_t expert_pool_bytes;
    uint64_t kv_kda_state_bytes;
    uint64_t engram_cache_bytes;
    uint64_t media_cache_bytes;
    uint64_t ssd_engram_bytes_read;
    uint64_t ssd_expert_bytes_read;
    uint64_t ssd_prefix_bytes_read;
    uint64_t ssd_prefix_bytes_written;
    uint64_t expert_cache_hits;
    uint64_t expert_cache_misses;
    uint64_t expert_prefetch_useful;
    uint64_t expert_prefetch_wasted;
    uint64_t expert_prefetch_late;
    double   expert_stall_ms;
    double   engram_stall_ms;
    double   p95_token_ms;
    double   max_token_ms;

    // Active kernel/cache descriptors
    char     active_backend[64];
    char     active_moe_kernel[64];
    char     active_prefill_kernel[64];
    char     active_kv_cache[64];
    char     active_spec_mode[64];
} be_run_telemetry_t;

typedef struct be_image_input {
    const float* rgb_hwc_f32;  // Or normalized pixel values [H * W * 3]
    uint32_t     width;
    uint32_t     height;
    uint32_t     grid_t;       // Temporal patches (1 for static image)
    uint32_t     grid_h;       // Patch height grid
    uint32_t     grid_w;       // Patch width grid
    uint64_t     content_hash; // SHA/FNV64 identity hash for media cache key
} be_image_input_t;

// Streaming callback invoked immediately per generated token (return 0 to continue, non-zero to cancel)
typedef int (*be_token_callback_t)(int32_t token_id, double elapsed_ms, void* user_data);

// Opaque handles
typedef struct be_engine be_engine_t;
typedef struct be_session be_session_t;

// ---- Initialization & Device Probe ----
void be_default_config(be_runtime_config_t* out_cfg);
int  be_probe_device(uint32_t force_metal3, be_device_caps_t* out_caps);

// ---- Model Lifecycle ----
be_engine_t* be_engine_load(const char* model_dir,
                            const be_runtime_config_t* cfg,
                            be_run_telemetry_t* out_load_tel,
                            char* err_buf,
                            size_t err_buf_sz);
void be_engine_destroy(be_engine_t* engine);
uint32_t be_engine_vocab_size(const be_engine_t* engine);
uint64_t be_media_identity(const be_image_input_t* images, uint32_t count);
be_model_family_t be_engine_family(const be_engine_t* engine);
int be_engine_get_caps(const be_engine_t* engine, be_device_caps_t* out_caps);

// ---- Session & Generation ----
be_session_t* be_session_create(be_engine_t* engine, const char* session_namespace);
void be_session_destroy(be_session_t* session);
void be_session_reset(be_session_t* session);

// Generate from exact token IDs (optional images attached at image placeholder positions)
int be_session_generate(be_session_t* session,
                        const int32_t* prompt_ids,
                        uint32_t num_prompt_ids,
                        const be_image_input_t* images,
                        uint32_t num_images,
                        uint32_t max_new_tokens,
                        const int32_t* stop_ids,
                        uint32_t num_stop_ids,
                        int32_t* out_tokens,
                        uint32_t* out_num_tokens,
                        be_token_callback_t stream_cb,
                        void* stream_user_data,
                        be_run_telemetry_t* out_tel);

// Compute exact log-probabilities / logits for verification & PPL on exact token IDs
// out_nll_sum: sum of -log P(token[t+1] | token[<=t]) over t in [eval_start, num_ids-2]
// out_last_logits: optional [vocab_size] float32 buffer for final token logits
int be_session_eval_logits(be_session_t* session,
                           const int32_t* token_ids,
                           uint32_t num_ids,
                           uint32_t eval_start,
                           float* out_last_logits,
                           uint32_t vocab_size,
                           double* out_nll_sum,
                           uint32_t* out_nll_count,
                           be_run_telemetry_t* out_tel);

// Asynchronous tool-call boundary snapshot & resume
int be_session_snapshot_async(be_session_t* session,
                              uint64_t prefix_hash,
                              uint64_t parent_hash,
                              uint64_t media_hash,
                              double* out_blocking_ms);
int be_session_wait_snapshots(be_session_t* session, double* out_async_ms);
int be_session_restore_prefix(be_session_t* session,
                              const int32_t* prompt_ids,
                              uint32_t num_prompt_ids,
                              uint64_t media_hash,
                              uint32_t* out_restored_tokens,
                              double* out_restore_ms);

// ---- Diagnostics & Parity Probes ----
// Verify JANGH3 / JANGT15 / Affine Q8 unpacker directly on a real model package tensor
int be_verify_quant_tensor(const char* model_dir,
                           const char* tensor_prefix,
                           int32_t expert_idx,
                           int32_t row_start,
                           int32_t num_rows,
                           float* out_dequant_f32,
                           size_t out_floats,
                           char* err_buf,
                           size_t err_buf_sz);

// Run microbenchmark comparing Metal 3 vs Metal 4 NAX (BF16 & INT8) + fused vs unfused MoE
int be_run_kernel_selftest(uint32_t force_metal3, char* report_json, size_t report_sz);

// Exact held-out perplexity / teacher-forcing NLL evaluation on a fresh state.
// Computes sum_{t=0..n-2} -log_softmax(logits[t])[tokens[t+1]] in float64.
int be_engine_score_tokens(be_engine_t* engine,
                           const int32_t* tokens,
                           uint32_t n_tokens,
                           double* out_nll_sum,
                           uint32_t* out_scored_tokens,
                           int32_t* out_last_argmax,
                           double* out_prefill_ms,
                           char* err_buf,
                           size_t err_buf_sz);

// Format telemetry as clean JSON string
int be_telemetry_to_json(const be_run_telemetry_t* tel, char* out_json, size_t out_sz);

// Top-level CLI entrypoint callable directly from Blood (pkg/cli/main.blood)
int be_lyber_cli_main(int argc, const char* const* argv);

#ifdef __cplusplus
}
#endif

#endif // BLOODENGINE_LYBER_API_H

#ifndef BLOODENGINE_METAL_BRIDGE_H
#define BLOODENGINE_METAL_BRIDGE_H

#include "../../../native/include/bloodengine_abi.h"
#include "../../../native/include/bloodengine_engine_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Optional upstream ml-explore/mlx-c probe snapshot */
typedef struct be_mlxc_info_t {
    uint32_t available;
    uint32_t metal_available;
    uint64_t active_bytes;
    uint64_t cache_bytes;
    uint32_t version_len;
    uint8_t  version[64];
} be_mlxc_info_t;

int32_t be_mlxc_probe(be_mlxc_info_t *out_info);
int32_t be_mlxc_set_limits(uint64_t cache_limit_bytes, uint64_t wired_limit_bytes);

/* Core Metal device probe and compute primitives */
int32_t be_metal_probe(be_device_info_t *out_info);

int32_t be_metal_rmsnorm_f32(
    const float *x, size_t x_len,
    const float *weight, size_t weight_len,
    float eps,
    float *out, size_t out_len,
    be_kernel_probe_t *out_probe
);

int32_t be_metal_gemv_f32(
    const float *w, size_t w_len,
    const float *x, size_t x_len,
    uint32_t rows, uint32_t cols,
    float *y, size_t y_len,
    be_kernel_probe_t *out_probe
);

int32_t be_metal_swiglu_f32(
    const float *gate, size_t gate_len,
    const float *up, size_t up_len,
    float *out, size_t out_len,
    be_kernel_probe_t *out_probe
);

int32_t be_metal_rope_f32(
    const float *x, size_t x_len,
    uint32_t num_heads, uint32_t head_dim,
    uint32_t pos, float theta, float yarn_scale, uint32_t interleaved,
    float *out, size_t out_len,
    be_kernel_probe_t *out_probe
);

/* Mac default INT8 (Q8_0) KV cache quantize + zero-dequant GQA SDPA decode */
int32_t be_metal_q8_kv_sdpa_verify(
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    be_kernel_probe_t *out_probe
);

/* Multi-format quantized GEMV live Metal verification suite (vs CPU FP64):
 *   format_id:
 *     1 = Affine/JANG 4-bit (g64)
 *     2 = Affine/JANG 6-bit (g64)
 *     3 = JANGH OddCubicV2 H32 (bits=3)
 *     4 = JANGT 12-bit Trellis H128 (bits_x2=5 -> 2.5 bpw)
 *     5 = OCP MXFP4 (E2M1 + block-32 UE8M0)
 *     6 = NVIDIA NVFP4 (E2M1 + block-16 E4M3 + FP32 global scale)
 *     7 = GGUF Q4_0 (block-32)
 *     8 = EXL3 MUL1 Trellis H128
 */
int32_t be_metal_quant_gemv_verify(
    uint32_t format_id,
    uint32_t rows,
    uint32_t cols,
    be_kernel_probe_t *out_probe
);

/* MoE Top-K router verification (use_sigmoid=0 softmax, use_sigmoid=1 DeepSeek sigmoid+bias) */
int32_t be_metal_moe_route_verify(
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t use_sigmoid,
    be_kernel_probe_t *out_probe
);

/* Zero-copy pread + F_NOCACHE direct disk-to-Metal-arena loader + GPU checksum verification */
int32_t be_metal_arena_pread_verify(
    const uint8_t *path_bytes,
    size_t path_len,
    uint64_t expected_fnv1a,
    be_kernel_probe_t *out_probe
);

/* Extended Metal 3/4 NAX + Hybrid Family + macOS F_NOCACHE O(1) SSD Eviction Verifiers:
 *   op_id:
 *     1 = Metal 3 M1-M4 safe simdgroup_half8x8 -> float8x8 GEMM (BF_MMA == 0, <= 16 KiB TG)
 *     2 = Metal 4.0 M5 NAX INT8 x INT8 -> INT32 hardware Tensor Core (bit_exact == 0; skips M1-M4)
 *     3 = LayerNorm (BERT / ViT / SigLIP)
 *     4 = Gated DeltaNet (GDN, Qwen3.5 / Qwen4) recurrent step
 *     5 = ShortConv (LFM2 / LFM2.5) gated depthwise conv step
 *     6 = Mamba-2 SSD recurrent step
 *     7 = macOS F_NOCACHE O(1) Oldest-Cache SSD Evictor & In-Place Slab Recycling
 */
int32_t be_metal_ext_op_verify(
    uint32_t op_id,
    be_kernel_probe_t *out_probe
);

/* ============================================================================
 * Wave 13C-1: Live macOS App Nap, Phys Footprint & C ABI v2 Dynamic Engine FFI
 * ============================================================================ */

/* Real macOS NSProcessInfo (NSActivityUserInitiated | NSActivityLatencyCritical) assertion */
uint64_t be_metal_app_nap_begin(const char *reason);
void     be_metal_app_nap_end(uint64_t token);

/* Real macOS task_info(TASK_VM_INFO).phys_footprint in bytes */
uint64_t be_metal_phys_footprint_bytes(void);

/* Dynamic dlopen loader for native C ABI v2 engine libraries (Metal / CUDA Spark / Blackwell) */
int32_t  be_metal_v2_load_dylib(const char *explicit_path);
int32_t  be_metal_v2_load(const char *path);
uint32_t be_metal_v2_is_loaded(void);
uint32_t be_metal_v2_backend_label(uint8_t *out_buf, size_t out_cap);

/* Live C ABI v2 engine lifecycle & session execution bridge */
uint64_t be_metal_v2_create(
    const be_runtime_config_v2_t *cfg,
    const char *model_dir,
    const char *draft_dir,
    const char *prefix_cache_dir,
    const char *expert_ssd_dir,
    const char *engram_dir
);
void be_metal_v2_destroy(uint64_t handle);

int32_t be_metal_v2_prefill_ids(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    int32_t *out_tok,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_prefill_sampled(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    float temp,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed,
    int32_t *out_tok,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_decode_next(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_decode_sampled(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    float min_p,
    float repetition_penalty,
    float frequency_penalty,
    float presence_penalty,
    uint64_t seed,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_save_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_load_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_reset_session(
    uint64_t handle,
    uint64_t session_id
);

int32_t be_metal_v2_submit_step(
    uint64_t handle,
    uint32_t ring_slot,
    const be_batch_ragged_desc_v2_t *desc,
    uint64_t *out_ticket
);

int32_t be_metal_v2_await_step(
    uint64_t handle,
    uint64_t ticket,
    be_step_plan_v2_t *out_plan,
    be_step_result_v2_t *out_result
);

int32_t be_metal_v2_decode_next_logprobs(
    uint64_t handle,
    uint64_t session_id,
    int32_t token_id,
    const BeSampleParams *params,
    uint32_t top_logprobs_k,
    int32_t *out_next_token,
    float *out_chosen_logprob,
    BeTopLogprob *out_top_logprobs,
    uint32_t *out_top_count,
    be_session_step_out_v2_t *out_stats
);

int32_t be_metal_v2_set_prefix_controls(
    uint64_t handle,
    uint64_t cache_salt_hash,
    uint32_t bypass_cache_read
);

int32_t be_metal_v2_unload(uint64_t handle);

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

/* Live Metal IMP-cached + flat SoA plan dispatch parity & host-speedup verifier */
int32_t be_metal_imp_soa_verify(
    uint32_t dispatch_count,
    be_kernel_probe_t *out_probe
);

/* End-to-end native Metal inference via libbe_lyber.dylib (HY4.1 / Ling-3.3 JANGH3, JANGT15, JANGHT) */
typedef struct be_metal_infer_stats_t {
    int32_t  status;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t generated_tokens;
    uint64_t weight_bytes;
    uint64_t kv_bytes;
    double   load_ms;
    double   ttft_ms;
    double   decode_tok_s;
    double   prefill_tok_s;
    uint64_t m3_dispatches;
    uint64_t m4_nax_dispatches;
    uint32_t spec_proposed;
    uint32_t spec_accepted;
} be_metal_infer_stats_t;

int32_t be_metal_run_generate(
    const uint8_t *model_path,
    size_t model_path_len,
    const int32_t *prompt_ids,
    size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t flags,
    int32_t *out_tokens,
    size_t out_tokens_cap,
    be_metal_infer_stats_t *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_METAL_BRIDGE_H */

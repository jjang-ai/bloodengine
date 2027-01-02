/*
 * bloodengine_abi.h — Unified Clean-Room C11 Backend ABI for BloodEngine.
 *
 * Shared across all three native GPU backends:
 *   1. Apple Silicon Metal (M1–M5 Max/Ultra, Metal 3 & Metal 4 NAX/MPP)
 *   2. NVIDIA DGX Spark (GB10 sm_121a/sm_121f UMA + ConnectX-7 RoCEv2 + io_uring)
 *   3. NVIDIA Blackwell Datacenter & Workstation (DGX Station GB300 / B300 sm_103a/sm_100a + RTX PRO 6000 sm_120a)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_ABI_H
#define BLOODENGINE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BLOODENGINE_ABI_VERSION 1u

/* Backend engine identifiers */
typedef enum be_backend_kind_t {
    BE_BACKEND_METAL          = 1,
    BE_BACKEND_CUDA_SPARK     = 2,
    BE_BACKEND_CUDA_BLACKWELL = 3,
    BE_BACKEND_VULKAN         = 4,
    BE_BACKEND_HEXAGON        = 5,
    BE_BACKEND_HIP            = 6,
} be_backend_kind_t;

/* Uniform return codes across all FFI entry points */
typedef enum be_status_t {
    BE_OK                  =  0,
    BE_ERR_UNAVAILABLE     = -1,
    BE_ERR_INVALID_ARG     = -2,
    BE_ERR_ABI_MISMATCH    = -3,
    BE_ERR_ALLOC_FAILED    = -4,
    BE_ERR_COMPILE_FAILED  = -5,
    BE_ERR_DISPATCH_FAILED = -6,
    BE_ERR_COMM_FAILED     = -7,
    BE_ERR_IO_FAILED       = -8,
    BE_ERR_INTERNAL        = -9,
} be_status_t;

/* Feature bitmask reported by backend probes */
#define BE_FEAT_UNIFIED_MEMORY  (1ULL << 0)
#define BE_FEAT_METAL3_SG_MMA   (1ULL << 1)
#define BE_FEAT_METAL4_NAX      (1ULL << 2)
#define BE_FEAT_BLACKWELL_FP4   (1ULL << 3)
#define BE_FEAT_BLACKWELL_MXFP8 (1ULL << 4)
#define BE_FEAT_TCGEN05_TMEM    (1ULL << 5)
#define BE_FEAT_CUDA_GRAPHS     (1ULL << 6)
#define BE_FEAT_ROCEV2_RDMA     (1ULL << 7)
#define BE_FEAT_NVLINK_P2P      (1ULL << 8)
#define BE_FEAT_NVLINK_C2C      (1ULL << 9)
#define BE_FEAT_PCIE_P2P        (1ULL << 10)
#define BE_FEAT_IO_URING_DIRECT (1ULL << 11)
#define BE_FEAT_HOST_MAPPED_OVF (1ULL << 12)

/* Hardware device probe snapshot (flat C layout matching Blood @repr(C)) */
typedef struct be_device_info_t {
    uint32_t abi_version;
    uint32_t backend_kind;        /* be_backend_kind_t */
    uint32_t available;           /* 1 if native GPU backend initialized */
    uint32_t device_count;        /* number of GPUs visible on this host */
    uint32_t compute_major;       /* CUDA SM major (e.g. 12, 10) or Apple GPU gen (13..18) */
    uint32_t compute_minor;       /* CUDA SM minor (e.g. 1 for sm_121, 3 for sm_103) or macOS minor */
    uint32_t sm_or_core_count;    /* CUDA SM count or Apple GPU core count */
    uint32_t unified_memory;      /* 1 for Apple UMA / GB10 UMA / Grace-Blackwell coherent */
    uint32_t has_nax;             /* 1 for verified Apple Metal 4 NAX (excluding g17p) */
    uint32_t current_clock_mhz;   /* live SM/GPU clock when readable, else 0 */
    uint64_t vram_bytes;          /* GPU HBM/GDDR or Metal recommendedMaxWorkingSetSize */
    uint64_t host_ram_bytes;      /* host coherent/system RAM in bytes */
    uint64_t feature_flags;       /* bitmask of BE_FEAT_* */
    uint32_t name_len;            /* valid UTF-8 byte length in name[] */
    uint32_t arch_len;            /* valid UTF-8 byte length in arch[] */
    uint8_t  name[128];           /* ASCII/UTF-8 device name */
    uint8_t  arch[64];            /* e.g. "applegpu_g17s", "sm_121a", "sm_103a", "sm_120a" */
} be_device_info_t;

/* Compute kernel verification result for built-in backend self-tests */
typedef struct be_kernel_probe_t {
    int32_t  status;              /* be_status_t */
    uint32_t elements;            /* elements evaluated */
    double   max_abs_err;         /* max |gpu - cpu_f64_ref| */
    double   elapsed_us;          /* measured GPU execution time in microseconds */
} be_kernel_probe_t;

/* ============================================================================
 * Additive C ABI v2 — Unified Standardized Inference & Spark Runtime Contract
 *
 * Strictly additive: all v1 types, constants, field layouts, and functions
 * above remain unchanged. Callers MUST set:
 *   opts.struct_size = (uint32_t)sizeof(be_spark_engine_opts_v2);
 *   opts.abi_version = BLOODENGINE_ABI_VERSION_V2;
 * Bridges validate the 8-byte header BEFORE reading any later fields so a
 * truncated or mismatched struct never causes a stack over-read.
 * ============================================================================ */

#define BLOODENGINE_ABI_VERSION_V2 2u

/* Additive v2 hardware/runtime feature bits */
#define BE_FEAT_PREFIX_DELTA_4K    (1ULL << 13)
#define BE_FEAT_STRATA_SSD_OFFLOAD (1ULL << 14)
#define BE_FEAT_ENGRAM_DIO_512B    (1ULL << 15)
#define BE_FEAT_RULE0_ADAPTIVE_SD  (1ULL << 16)

#define BE_SPARK_PATH_CAP 256u
#define BE_SPARK_PEER_CAP 128u

/* Unified KV cache storage precision (v2) */
typedef enum be_kv_cache_mode_v2_t {
    BE_KV_V2_FP8_E4M3 = 0, /* Default CUDA FP8 E4M3 g32 */
    BE_KV_V2_BF16     = 1, /* Lossless BF16 */
    BE_KV_V2_INT8     = 2, /* INT8 / Q8_0 */
    BE_KV_V2_Q4       = 3, /* Compact 4-bit (TQ4 / FP4 paged) */
} be_kv_cache_mode_v2_t;

/* Strata 3-tier MoE expert offloading policy (advisory only — never refuses load) */
typedef enum be_spark_expert_offload_mode_t {
    BE_SPARK_EXPERT_OFFLOAD_AUTO       = 0, /* Advisory auto placement */
    BE_SPARK_EXPERT_OFFLOAD_VRAM       = 1, /* Prefer VRAM/UMA resident */
    BE_SPARK_EXPERT_OFFLOAD_STRATA_SSD = 2, /* Strata 3-tier SSD offload */
} be_spark_expert_offload_mode_t;

/* Rule-0 Adaptive speculative decoding lane (draft_k_seed is seed only, never hard-capped) */
typedef enum be_spec_mode_t {
    BE_SPEC_OFF     = 0,
    BE_SPEC_AUTO    = 1,
    BE_SPEC_DFLASH2 = 2,
    BE_SPEC_DFLY2   = 3,
    BE_SPEC_DSPARK  = 4,
    BE_SPEC_MTP     = 5,
    BE_SPEC_NGRAM   = 6,
} be_spec_mode_t;

/* Agentic structured-output JSON schema constraint mode */
typedef enum be_json_schema_mode_t {
    BE_JSON_SCHEMA_OFF    = 0,
    BE_JSON_SCHEMA_STRICT = 1,
    BE_JSON_SCHEMA_TOOLS  = 2,
} be_json_schema_mode_t;

/* Unified Spark Engine Options v2 (flat POD layout matching Blood @repr(C), 1072 bytes, zero padding) */
typedef struct be_spark_engine_opts_v2 {
    /* ABI header (offsets 0..7): validated before any later field is read */
    uint32_t struct_size;          /* sizeof(be_spark_engine_opts_v2) == 1072 */
    uint32_t abi_version;          /* BLOODENGINE_ABI_VERSION_V2 (2u) */

    /* 64-bit RNG seed (offsets 8..15) */
    uint64_t seed;                 /* 0 = deterministic default */

    /* Prefix caching (offsets 16..31) */
    uint32_t ssd_cache_mb;         /* bounded O(1) SSD prefix cache quota in MiB */
    uint32_t ram_cache_mb;         /* hot RAM prefix cache budget in MiB */
    uint32_t use_direct_io;        /* 1 = O_DIRECT / F_NOCACHE zero page-cache bloat */
    uint32_t prefix_delta_4k;      /* 1 = terminal-wait 4K-delta SSD prefix chains */

    /* Engram conditional memory (offsets 32..43) */
    uint32_t engram_in_ram;        /* 1 = pin Engram in RAM/UMA, 0 = SSD Direct I/O */
    uint32_t engram_ram_mb;        /* Engram RAM LRU cache budget in MiB */
    uint32_t engram_dio_align;     /* Direct-I/O alignment bytes (512 or 4096; 0 = auto 512) */

    /* Strata 3-tier MoE expert offloading (offsets 44..59; advisory only) */
    uint32_t expert_offload_mode;  /* be_expert_offload_mode_t (0=auto, 1=vram, 2=strata_ssd) */
    uint32_t expert_vram_mb;       /* advisory GPU hot-set MiB (never refuses load) */
    uint32_t expert_ram_mb;        /* host-RAM expert cache MiB (default 0 on GB10 UMA) */
    uint32_t expert_lookahead;     /* 1 = enable LookaheadRouter layer-ahead prefetch */

    /* SpecDec — Rule-0 Adaptive (offsets 60..71; seed only, never hard-capped) */
    uint32_t spec_mode;            /* be_spec_mode_t */
    uint32_t draft_k_seed;         /* starting draft depth seed (0 = pure adaptive) */
    uint32_t verify_tree_width;    /* Y-Tree / verify tree width (default 1, max 64) */

    /* Cluster, KV & runtime execution (offsets 72..111) */
    uint32_t kv_mode;              /* be_kv_cache_mode_v2_t (0=fp8_e4m3, 1=bf16, 2=int8, 3=q4) */
    uint32_t weight_mode;          /* 0 = native, 1 = compact BF12 */
    uint32_t tp_world_size;        /* 1..4 */
    uint32_t tp_rank;              /* 0..tp_world_size-1 */
    uint32_t port;                 /* RoCEv2 bootstrap TCP port (default 29520) */
    uint32_t max_context;          /* max KV context window (0 = auto) */
    uint32_t max_batch_size;       /* continuous batching slots B=1..64 */
    uint32_t use_cuda_graph;       /* 1 = CUDA Graph decode/verify/draft */
    uint32_t prefill_chunk;        /* prefill chunk tokens (0 = auto) */
    uint32_t dcp_size;             /* distributed context parallelism (1, 2, 4) */

    /* Sampling & Agentic API (offsets 112..147) */
    float    temperature;          /* >= 0.0 (0.0 = greedy) */
    float    top_p;                /* (0.0, 1.0] */
    uint32_t top_k;                /* 0 = disabled */
    float    min_p;                /* [0.0, 1.0] */
    float    repeat_penalty;       /* >= 1.0 (1.0 = disabled) */
    uint32_t reasoning_budget;     /* 0 = uncapped */
    uint32_t enable_thinking;      /* 0 = off, 1 = on */
    uint32_t json_schema_mode;     /* be_json_schema_mode_t */
    uint32_t logprobs_top_k;       /* 0..20 */

    /* Auxiliary flags & inline string lengths (offsets 148..175) */
    uint32_t load_vision;          /* 0 = auto/off, 1 = load vision tower */
    uint32_t profile_ms;           /* 1 = record per-component GPU event ms breakdown */
    uint32_t ssd_cache_dir_len;    /* valid UTF-8 byte length in ssd_cache_dir[] */
    uint32_t peer_addr_len;        /* valid UTF-8 byte length in peer_addr[] */
    uint32_t draft_dir_len;        /* valid UTF-8 byte length in draft_dir[] */
    uint32_t engram_dir_len;       /* valid UTF-8 byte length in engram_dir[] */
    uint32_t reserved0;            /* must be 0 */

    /* Inline UTF-8 path/address buffers (offsets 176..1071) */
    uint8_t  ssd_cache_dir[BE_SPARK_PATH_CAP];
    uint8_t  peer_addr[BE_SPARK_PEER_CAP];
    uint8_t  draft_dir[BE_SPARK_PATH_CAP];
    uint8_t  engram_dir[BE_SPARK_PATH_CAP];
} be_spark_engine_opts_v2;

typedef be_spark_engine_opts_v2 be_spark_engine_opts_v2_t;

/* C11 ABI layout reflection snapshot for cross-language sizeof/offset verification */
typedef struct be_spark_abi_v2_layout_t {
    uint32_t v2_struct_size;
    uint32_t v2_abi_version;
    uint32_t v1_engine_opts_size;
    uint32_t v1_engine_opts_abi_version;
    uint32_t seed_offset;
    uint32_t ssd_cache_dir_offset;
    uint32_t peer_addr_offset;
    uint32_t reserved;
} be_spark_abi_v2_layout_t;

int32_t be_spark_validate_opts_v2(const be_spark_engine_opts_v2 *opts);
int32_t be_spark_abi_v2_layout(be_spark_abi_v2_layout_t *out_layout);

/* ============================================================================
 * Additive C ABI v2 Extension — Single-Pass Decode + Exact Top-K Logprobs
 *
 * Strictly backward-compatible: backends that do not implement fused logprobs
 * return BE_ERR_UNSUPPORTED (-10).
 * ============================================================================ */

#ifndef BE_ERR_UNSUPPORTED
#define BE_ERR_UNSUPPORTED (-10)
#endif

#define BE_TOP_LOGPROBS_MAX 20u

/* Opaque C ABI v2 engine handle (shared with bloodengine_engine_abi.h) */
struct be_engine_v2_s;
typedef struct be_engine_v2_s BeEngineV2;
typedef int32_t BeStatus;

/* GPU-extracted top-logprob pair (exact 8 B, zero padding holes) */
typedef struct BeTopLogprob {
    int32_t token_id;
    float   logprob;
} BeTopLogprob;

typedef BeTopLogprob BeTopLogprobEntry;

/* Compact sampling parameters for single-pass decode + logprobs (exact 64 B, zero padding holes) */
typedef struct BeSampleParams {
    uint32_t struct_size;        /* sizeof(BeSampleParams) == 64 (or 0 for default header) */
    uint32_t abi_version;        /* BLOODENGINE_ABI_VERSION_V2 (2u) (or 0 for default header) */
    uint64_t session_id;         /* session identifier (0 defaults to session 1) */
    uint64_t rng_seed;           /* full 64-bit deterministic RNG seed */
    float    temperature;        /* >= 0.0 (0.0 = greedy) */
    float    top_p;              /* (0.0, 1.0] (0.0 defaults to 1.0) */
    uint32_t top_k;              /* 0 = disabled, 1 = greedy */
    float    min_p;              /* [0.0, 1.0] */
    float    repetition_penalty; /* 0.0 or 1.0 = disabled */
    float    frequency_penalty;  /* 0.0 = disabled */
    float    presence_penalty;   /* 0.0 = disabled */
    uint32_t fsm_bitmask_words;  /* packed uint32_t words at fsm_bitmask_ptr (0 = unconstrained) */
    uint64_t fsm_bitmask_ptr;    /* optional const uint32_t* packed 1-bit-per-vocab JSON-FSM mask */
} BeSampleParams;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(BeTopLogprob) == 8u, "BeTopLogprob must be 8 B");
_Static_assert(sizeof(BeSampleParams) == 64u, "BeSampleParams must be 64 B");
#endif

/* Single-pass decode + exact chosen logprob + top-K logprobs (K <= 20), avoiding a second eval_logits call.
 * Returns BE_OK on success, BE_ERR_UNSUPPORTED if backend does not implement fused logprobs. */
BeStatus be_engine_v2_decode_next_logprobs(
    BeEngineV2*           engine,
    int32_t               token_id,
    const BeSampleParams* params,
    uint32_t              top_logprobs_k,
    int32_t*              out_next_token,
    float*                out_chosen_logprob,
    BeTopLogprob*         out_top_logprobs,
    uint32_t*             out_top_count);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_ABI_H */

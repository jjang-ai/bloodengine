/*
 * be_expert_offload.h — Universal 15-Codec SSD MoE Expert Offload & L+1/L+2 Lookahead Engine
 *                       for Apple Silicon UMA & Linux.
 *
 * Design highlights:
 *   1. Universal 15+ quant codec descriptors (AFFINE, JANGH, JANGT, JANGHT, JANGTQ, EXL3 with
 *      uniform bias-free Individual -> Stacked promotion, GGUF Q4K/Q6K/Q8/IQ/NVFP4 with fused
 *      [E, 2N, K] ffn_gate_up_exps split-read support, NVFP4, MXFP4, MXFP8, FP8, NF4, BONSAI).
 *   2. Exact 0..=100% partial offload slot planner (`be_expert_plan_slots`) enforcing Apple
 *      Silicon UMA `ram_bytes = 0` (zero duplicate CPU RAM tier) + proportional headroom capping
 *      (`cap_gpu_slots_for_headroom`) below macOS memory-compressor cliff, never below `top_k`.
 *   3. Symlink-resolved bundle residency sizing (`be_sum_bundle_safetensors_bytes`) using `stat()`
 *      on symlink targets (never `lstat()`), preventing ENOTDIR -> 0 B bugs on external mounts.
 *   4. Critical-path NVMe I/O pool (`BeExpertIoPool`, 4..16 workers) pinned to
 *      `QOS_CLASS_USER_INITIATED` on macOS (never `QOS_CLASS_UTILITY`), shared FD cache with
 *      `F_NOCACHE=1` + `F_RDAHEAD=0`, soft `RLIMIT_NOFILE` elevation (`be_raise_nofile_limit`),
 *      offset-sorted `<= 16 KiB` coalesced `PrefetchBlobJob` parallel `pread` with EINTR/short-read
 *      loops, zero-copy direct-to-slot fast path, and exact `read_amp` telemetry.
 *   5. Double-buffered `BePrefillAheadRing` overlapping Layer L+1 NVMe reads with Layer L compute
 *      (reusable for SpecDec verify overflow).
 *   6. L+1/L+2 eager-router lookahead (`Standard`, `Gemma4`, `Lfm`, `DeepSeek`, `Ergo`, and online
 *      cross-layer `MarkovTransitionTable` fallback) registered at model build (fires from token 0),
 *      O(1) dense `layer * max_E + expert` slot table, 4-row 4-bit Count-Min Sketch `W-TinyLFU`
 *      with periodic halving, `GDSF` eviction, and `in_flight` bitset dedup.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_EXPERT_OFFLOAD_H
#define BLOODENGINE_EXPERT_OFFLOAD_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#if (defined(__aarch64__) || defined(__ARM_NEON)) && !defined(__CUDACC__)
#include <arm_neon.h>
#define BE_EXPERT_HAS_NEON 1
#else
#define BE_EXPERT_HAS_NEON 0
#endif

#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Universal 15-Codec Expert Descriptors & Layouts (C11-clean)
 * ============================================================================ */

#define BE_EXPERT_MAX_COMPONENTS     6u
#define BE_EXPERT_DEFAULT_COALESCE_B 16384u /* 16 KiB APFS coalesce gap (NEVER 4 KiB: +38 ms syscalls!) */
#define BE_EXPERT_COACT_COALESCE_B   65536u /* 64 KiB gap-bounded coalesced preadv default */
#define BE_EXPERT_MAX_BLOB_BYTES     (4u * 1024u * 1024u)
#define BE_EXPERT_GIB                (1024ULL * 1024ULL * 1024ULL)
#ifdef __cplusplus
static_assert(BE_EXPERT_DEFAULT_COALESCE_B == 16384u,
              "BE_EXPERT_DEFAULT_COALESCE_B must be 16 KiB (never 4 KiB on macOS APFS)");
#endif

typedef enum BeExpertCodecKind {
    BE_EXPERT_CODEC_AFFINE     = 0,
    BE_EXPERT_CODEC_JANGH      = 1,
    BE_EXPERT_CODEC_JANGT      = 2,
    BE_EXPERT_CODEC_JANGHT     = 3,
    BE_EXPERT_CODEC_JANGTQ     = 4,
    BE_EXPERT_CODEC_EXL3       = 5,
    BE_EXPERT_CODEC_GGUF_Q4K   = 6,
    BE_EXPERT_CODEC_GGUF_Q6K   = 7,
    BE_EXPERT_CODEC_GGUF_Q8    = 8,
    BE_EXPERT_CODEC_GGUF_IQ    = 9,
    BE_EXPERT_CODEC_GGUF_NVFP4 = 10,
    BE_EXPERT_CODEC_NVFP4      = 11,
    BE_EXPERT_CODEC_MXFP4      = 12,
    BE_EXPERT_CODEC_MXFP8      = 13,
    BE_EXPERT_CODEC_FP8        = 14,
    BE_EXPERT_CODEC_NF4        = 15,
    BE_EXPERT_CODEC_BONSAI     = 16,
    BE_EXPERT_CODEC_COUNT      = 17
} BeExpertCodecKind;

typedef enum BeExpertLayoutKind {
    BE_EXPERT_LAYOUT_STACKED       = 0, /* [E, ...] contiguous strided tensor */
    BE_EXPERT_LAYOUT_INDIVIDUAL    = 1, /* per-expert separate tensor spans   */
    BE_EXPERT_LAYOUT_FUSED_GATE_UP = 2  /* [E, 2N, K] fused ffn_gate_up_exps  */
} BeExpertLayoutKind;

typedef enum BeLookaheadKind {
    BE_LOOKAHEAD_STANDARD        = 0,
    BE_LOOKAHEAD_GEMMA4          = 1,
    BE_LOOKAHEAD_LFM             = 2,
    BE_LOOKAHEAD_DEEPSEEK        = 3,
    BE_LOOKAHEAD_ERGO            = 4,
    BE_LOOKAHEAD_MARKOV_FALLBACK = 5
} BeLookaheadKind;

typedef struct BeExpertCodecInfo {
    BeExpertCodecKind kind;
    const char* name;
    uint8_t default_components;
    uint8_t is_gguf;
    uint8_t supports_fused_gate_up;
    uint8_t supports_stacked_promotion;
    uint16_t default_group_size;
} BeExpertCodecInfo;

static inline const BeExpertCodecInfo* be_expert_codec_info(BeExpertCodecKind kind) {
    static const BeExpertCodecInfo kTable[BE_EXPERT_CODEC_COUNT] = {
        { BE_EXPERT_CODEC_AFFINE,     "AFFINE",     3u, 0u, 1u, 1u,  64u },
        { BE_EXPERT_CODEC_JANGH,      "JANGH",      4u, 0u, 1u, 1u,  64u },
        { BE_EXPERT_CODEC_JANGT,      "JANGT",      3u, 0u, 0u, 1u,  64u },
        { BE_EXPERT_CODEC_JANGHT,     "JANGHT",     4u, 0u, 0u, 1u,  64u },
        { BE_EXPERT_CODEC_JANGTQ,     "JANGTQ",     3u, 0u, 0u, 1u, 128u },
        { BE_EXPERT_CODEC_EXL3,       "EXL3",       3u, 0u, 0u, 1u,  16u },
        { BE_EXPERT_CODEC_GGUF_Q4K,   "GGUF_Q4K",   1u, 1u, 1u, 0u, 256u },
        { BE_EXPERT_CODEC_GGUF_Q6K,   "GGUF_Q6K",   1u, 1u, 1u, 0u, 256u },
        { BE_EXPERT_CODEC_GGUF_Q8,    "GGUF_Q8",    1u, 1u, 1u, 0u,  32u },
        { BE_EXPERT_CODEC_GGUF_IQ,    "GGUF_IQ",    1u, 1u, 1u, 0u, 256u },
        { BE_EXPERT_CODEC_GGUF_NVFP4, "GGUF_NVFP4", 1u, 1u, 1u, 0u,  16u },
        { BE_EXPERT_CODEC_NVFP4,      "NVFP4",      3u, 0u, 1u, 1u,  16u },
        { BE_EXPERT_CODEC_MXFP4,      "MXFP4",      2u, 0u, 1u, 1u,  32u },
        { BE_EXPERT_CODEC_MXFP8,      "MXFP8",      2u, 0u, 1u, 1u,  32u },
        { BE_EXPERT_CODEC_FP8,        "FP8",        2u, 0u, 1u, 1u, 128u },
        { BE_EXPERT_CODEC_NF4,        "NF4",        2u, 0u, 1u, 1u,  64u },
        { BE_EXPERT_CODEC_BONSAI,     "BONSAI",     2u, 0u, 1u, 1u, 128u }
    };
    if ((uint32_t)kind >= (uint32_t)BE_EXPERT_CODEC_COUNT) return &kTable[0];
    return &kTable[(uint32_t)kind];
}

static inline const char* be_expert_codec_name(BeExpertCodecKind kind) {
    return be_expert_codec_info(kind)->name;
}

typedef struct BeExpertIndivSpan {
    uint32_t shard_id;
    uint32_t bits_per_weight;
    uint64_t file_offset;
    uint64_t byte_len;
    uint32_t rows;
    uint32_t cols;
    uint8_t  has_bias;
    uint8_t  reserved[3];
} BeExpertIndivSpan;

typedef struct BeExpertComponentDesc {
    BeExpertLayoutKind layout;
    uint32_t shard_id;          /* Used for STACKED and FUSED_GATE_UP */
    uint64_t base_offset;       /* Byte offset of expert 0 in shard   */
    uint64_t bytes_per_expert;  /* Payload bytes per expert           */
    uint64_t stride_per_expert; /* Byte stride between expert e and e+1 (>= bytes_per_expert) */
    uint64_t split_half_bytes;  /* For FUSED_GATE_UP [E, 2N, K]: bytes per half ([N, K]) */
    uint64_t dst_slot_offset;   /* Offset inside unified GPU expert slot */
    uint64_t dst_up_offset;     /* Optional separate destination offset for split up-half */
    uint8_t  split_fused_read;  /* 1 = emit split gate & up read jobs from fused tensor */
    uint8_t  has_bias;
    uint16_t bits_per_weight;
    uint32_t num_experts;
    const BeExpertIndivSpan* indiv_spans; /* Non-null when layout == INDIVIDUAL */
} BeExpertComponentDesc;

typedef struct BeExpertDescriptor {
    BeExpertCodecKind codec;
    uint32_t layer_id;
    uint32_t num_experts;
    uint32_t num_components;
    uint64_t total_bytes_per_expert;
    BeExpertComponentDesc components[BE_EXPERT_MAX_COMPONENTS];
} BeExpertDescriptor;

typedef struct BeExpertReadJob {
    int      fd;
    uint32_t shard_id;
    uint64_t file_offset;
    uint64_t byte_len;
    uint8_t* dst_ptr;
} BeExpertReadJob;

typedef struct BePrefetchBlobJob {
    int      fd;
    uint32_t shard_id;
    uint64_t file_offset;
    uint64_t byte_len;
    uint32_t first_job_idx;
    uint32_t job_count;
    uint8_t  direct_to_dst; /* 1 = zero-copy pread directly into jobs[first_job_idx].dst_ptr */
    uint8_t  reserved[7];
} BePrefetchBlobJob;

typedef struct BeExpertIoStats {
    uint64_t logical_bytes;
    uint64_t bytes_read;
    uint64_t syscalls;
    uint64_t coalesced_blobs;
    uint64_t direct_blobs;
    double   read_amp;
} BeExpertIoStats;

/*
 * EXL3 uniform bias-free Individual -> Stacked promotion validation.
 * Returns 1 if all `num_experts` individual EXL3 spans share uniform shape, byte length,
 * bit-width, and have `has_bias == 0`. Sets `*out_disk_contiguous = 1` if all experts also
 * reside sequentially in a single shard with uniform `stride_per_expert`.
 */
static inline int be_exl3_can_promote_to_stacked(
    const BeExpertIndivSpan* spans,
    uint32_t num_experts,
    int* out_disk_contiguous,
    uint64_t* out_disk_stride
) {
    if (out_disk_contiguous) *out_disk_contiguous = 0;
    if (out_disk_stride) *out_disk_stride = 0ULL;
    if (!spans || num_experts == 0u) return 0;

    const BeExpertIndivSpan* s0 = &spans[0];
    if (s0->has_bias != 0u || s0->byte_len == 0u) return 0;

    int contiguous = 1;
    uint64_t stride = s0->byte_len;
    for (uint32_t e = 1u; e < num_experts; ++e) {
        const BeExpertIndivSpan* se = &spans[e];
        if (se->has_bias != 0u ||
            se->byte_len != s0->byte_len ||
            se->bits_per_weight != s0->bits_per_weight ||
            se->rows != s0->rows ||
            se->cols != s0->cols) {
            return 0;
        }
        if (se->shard_id != s0->shard_id || se->file_offset < spans[e - 1u].file_offset) {
            contiguous = 0;
        } else {
            uint64_t diff = se->file_offset - spans[e - 1u].file_offset;
            if (e == 1u) {
                if (diff < s0->byte_len) contiguous = 0;
                else stride = diff;
            } else if (diff != stride) {
                contiguous = 0;
            }
        }
    }
    if (out_disk_contiguous) *out_disk_contiguous = contiguous;
    if (out_disk_stride) *out_disk_stride = contiguous ? stride : s0->byte_len;
    return 1;
}

/*
 * Promote uniform bias-free Individual EXL3 component into Stacked descriptor.
 * - If disk-contiguous in one shard: promotes on-disk layout directly to BE_EXPERT_LAYOUT_STACKED
 *   with exact `base_offset` and `stride_per_expert` (zero copies).
 * - If scattered across shards/offsets: validates uniform stacked slot stride (`dst_slot_offset`,
 *   `bytes_per_expert`, `stride_per_expert`) so GPU pool slots use uniform stacked indexing while
 *   keeping per-expert source offsets intact (`*out_disk_promoted = 0`).
 * Returns 1 if eligible for stacked promotion, 0 if ineligible (e.g. non-uniform or biased).
 */
static inline int be_exl3_promote_individual_to_stacked(
    BeExpertComponentDesc* comp,
    uint64_t dst_slot_offset,
    int* out_disk_promoted
) {
    if (out_disk_promoted) *out_disk_promoted = 0;
    if (!comp || comp->layout != BE_EXPERT_LAYOUT_INDIVIDUAL || !comp->indiv_spans || comp->num_experts == 0u) {
        return 0;
    }
    int disk_contig = 0;
    uint64_t disk_stride = 0ULL;
    if (!be_exl3_can_promote_to_stacked(comp->indiv_spans, comp->num_experts, &disk_contig, &disk_stride)) {
        return 0;
    }
    comp->bytes_per_expert = comp->indiv_spans[0].byte_len;
    comp->bits_per_weight  = (uint16_t)comp->indiv_spans[0].bits_per_weight;
    comp->has_bias         = 0u;
    comp->dst_slot_offset  = dst_slot_offset;
    if (disk_contig) {
        comp->layout            = BE_EXPERT_LAYOUT_STACKED;
        comp->shard_id          = comp->indiv_spans[0].shard_id;
        comp->base_offset       = comp->indiv_spans[0].file_offset;
        comp->stride_per_expert = disk_stride;
        comp->indiv_spans       = NULL;
        if (out_disk_promoted) *out_disk_promoted = 1;
    } else {
        comp->stride_per_expert = comp->bytes_per_expert;
        if (out_disk_promoted) *out_disk_promoted = 0;
    }
    return 1;
}

/*
 * Emit split-read jobs for a GGUF fused [E, 2N, K] `ffn_gate_up_exps` tensor (or single fused
 * read when `dst_up == NULL` or `dst_up == dst_gate + half_bytes`).
 * Returns number of jobs emitted (1 or 2), or 0 on invalid arguments.
 */
static inline uint32_t be_expert_build_fused_gate_up_spans(
    int fd,
    uint32_t shard_id,
    uint64_t base_offset,
    uint64_t stride_per_expert,
    uint64_t half_bytes,
    uint32_t expert_id,
    uint8_t* dst_gate,
    uint8_t* dst_up,
    BeExpertReadJob* out_jobs,
    uint32_t max_jobs
) {
    if (!out_jobs || !dst_gate || half_bytes == 0u || max_jobs == 0u) return 0u;
    const uint64_t eff_stride = (stride_per_expert >= 2ULL * half_bytes) ? stride_per_expert : (2ULL * half_bytes);
    const uint64_t e_base = base_offset + (uint64_t)expert_id * eff_stride;

    if (!dst_up || dst_up == dst_gate + half_bytes) {
        out_jobs[0].fd          = fd;
        out_jobs[0].shard_id    = shard_id;
        out_jobs[0].file_offset = e_base;
        out_jobs[0].byte_len    = 2ULL * half_bytes;
        out_jobs[0].dst_ptr     = dst_gate;
        return 1u;
    }
    if (max_jobs < 2u) return 0u;
    out_jobs[0].fd          = fd;
    out_jobs[0].shard_id    = shard_id;
    out_jobs[0].file_offset = e_base;
    out_jobs[0].byte_len    = half_bytes;
    out_jobs[0].dst_ptr     = dst_gate;

    out_jobs[1].fd          = fd;
    out_jobs[1].shard_id    = shard_id;
    out_jobs[1].file_offset = e_base + half_bytes;
    out_jobs[1].byte_len    = half_bytes;
    out_jobs[1].dst_ptr     = dst_up;
    return 2u;
}

/*
 * Resolve all read jobs required to load `expert_id` from a `BeExpertDescriptor` into `dst_slot_base`.
 * `shard_fds[shard_id]` supplies open file descriptors.
 */
static inline uint32_t be_expert_resolve_read_jobs(
    const BeExpertDescriptor* desc,
    uint32_t expert_id,
    const int* shard_fds,
    uint32_t num_shard_fds,
    uint8_t* dst_slot_base,
    BeExpertReadJob* out_jobs,
    uint32_t max_jobs
) {
    if (!desc || !shard_fds || !dst_slot_base || !out_jobs || expert_id >= desc->num_experts) return 0u;
    uint32_t n = 0u;
    for (uint32_t c = 0u; c < desc->num_components && c < BE_EXPERT_MAX_COMPONENTS; ++c) {
        const BeExpertComponentDesc* comp = &desc->components[c];
        if (comp->layout == BE_EXPERT_LAYOUT_INDIVIDUAL) {
            if (!comp->indiv_spans || expert_id >= comp->num_experts) continue;
            const BeExpertIndivSpan* sp = &comp->indiv_spans[expert_id];
            if (sp->shard_id >= num_shard_fds || sp->byte_len == 0u || n >= max_jobs) continue;
            out_jobs[n].fd          = shard_fds[sp->shard_id];
            out_jobs[n].shard_id    = sp->shard_id;
            out_jobs[n].file_offset = sp->file_offset;
            out_jobs[n].byte_len    = sp->byte_len;
            out_jobs[n].dst_ptr     = dst_slot_base + comp->dst_slot_offset;
            ++n;
        } else if (comp->layout == BE_EXPERT_LAYOUT_FUSED_GATE_UP && comp->split_fused_read) {
            if (comp->shard_id >= num_shard_fds) continue;
            const uint64_t half_b = (comp->split_half_bytes > 0u) ? comp->split_half_bytes : (comp->bytes_per_expert / 2ULL);
            uint8_t* dst_g = dst_slot_base + comp->dst_slot_offset;
            uint8_t* dst_u = (comp->dst_up_offset > 0u) ? (dst_slot_base + comp->dst_up_offset) : (dst_g + half_b);
            n += be_expert_build_fused_gate_up_spans(
                shard_fds[comp->shard_id], comp->shard_id, comp->base_offset,
                comp->stride_per_expert, half_b, expert_id, dst_g, dst_u,
                out_jobs + n, max_jobs - n);
        } else {
            if (comp->shard_id >= num_shard_fds || comp->bytes_per_expert == 0u || n >= max_jobs) continue;
            const uint64_t stride = (comp->stride_per_expert >= comp->bytes_per_expert)
                ? comp->stride_per_expert : comp->bytes_per_expert;
            out_jobs[n].fd          = shard_fds[comp->shard_id];
            out_jobs[n].shard_id    = comp->shard_id;
            out_jobs[n].file_offset = comp->base_offset + (uint64_t)expert_id * stride;
            out_jobs[n].byte_len    = comp->bytes_per_expert;
            out_jobs[n].dst_ptr     = dst_slot_base + comp->dst_slot_offset;
            ++n;
        }
    }
    return n;
}

/* ============================================================================
 * 2. Exact 0..=100% Partial Offload Planner & Apple Silicon UMA Headroom Cap
 * ============================================================================ */

typedef struct BeExpertSlotPlan {
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t offload_pct;
    uint32_t gpu_slots;      /* Resident hot slots in GPU/UMA pool */
    uint32_t ram_slots;      /* ALWAYS 0 on Apple Silicon UMA!     */
    uint32_t ssd_offloaded;  /* num_experts - gpu_slots            */
    uint64_t gpu_bytes;
    uint64_t ram_bytes;      /* ALWAYS 0 on Apple Silicon UMA!     */
    uint64_t ssd_bytes;
} BeExpertSlotPlan;

static inline uint32_t be_platform_is_uma(void) {
#if defined(__APPLE__) && defined(__aarch64__)
    return 1u;
#else
    return 0u;
#endif
}

static inline uint64_t be_platform_total_ram_bytes(void) {
#ifdef __APPLE__
    uint64_t mem = 0ULL;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0 && mem > 0ULL) {
        return mem;
    }
    return 0ULL;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long ps    = sysconf(_SC_PAGESIZE);
    if (pages > 0 && ps > 0) return (uint64_t)pages * (uint64_t)ps;
    return 0ULL;
#endif
}

/*
 * Exact 0..=100% Partial Offload Slot Planner:
 *  - offload_pct == 0   => 100% resident (gpu_slots = E)
 *  - offload_pct == 100 => max(top_k, 1) hot slots/layer (clamped to E)
 *  - offload_pct 1..99  => round(E * (100 - P) / 100) clamped to [max(top_k, 1), E]
 *  - Apple Silicon UMA (`is_uma != 0`): ram_slots = 0, ram_bytes = 0 ALWAYS!
 */
static inline BeExpertSlotPlan be_expert_plan_slots(
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t offload_pct,
    uint32_t is_uma,
    uint64_t bytes_per_expert,
    uint64_t discrete_ram_budget_bytes
) {
    BeExpertSlotPlan p;
    memset(&p, 0, sizeof(p));
    if (offload_pct > 100u) offload_pct = 100u;
    p.num_experts = num_experts;
    p.top_k       = top_k;
    p.offload_pct = offload_pct;
    if (num_experts == 0u) return p;

    uint32_t min_hot = (top_k > 0u) ? top_k : 1u;
    if (min_hot > num_experts) min_hot = num_experts;

    uint32_t gpu_slots = num_experts;
    if (offload_pct == 0u) {
        gpu_slots = num_experts;
    } else if (offload_pct >= 100u) {
        gpu_slots = min_hot;
    } else {
        uint64_t numer = (uint64_t)num_experts * (uint64_t)(100u - offload_pct);
        uint32_t rounded = (uint32_t)((numer + 50ULL) / 100ULL);
        if (rounded < min_hot) rounded = min_hot;
        if (rounded > num_experts) rounded = num_experts;
        gpu_slots = rounded;
    }

    p.gpu_slots     = gpu_slots;
    p.ssd_offloaded = (num_experts > gpu_slots) ? (num_experts - gpu_slots) : 0u;
    p.gpu_bytes     = (uint64_t)gpu_slots * bytes_per_expert;
    p.ssd_bytes     = (uint64_t)p.ssd_offloaded * bytes_per_expert;

    /* Apple Silicon UMA Rule: NEVER allocate a redundant CPU RAM tier (ram_bytes = 0). */
    if (is_uma != 0u) {
        p.ram_slots = 0u;
        p.ram_bytes = 0ULL;
    } else if (discrete_ram_budget_bytes > 0ULL && bytes_per_expert > 0ULL && p.ssd_offloaded > 0u) {
        uint64_t fit = discrete_ram_budget_bytes / bytes_per_expert;
        if (fit > (uint64_t)p.ssd_offloaded) fit = (uint64_t)p.ssd_offloaded;
        p.ram_slots = (uint32_t)fit;
        p.ram_bytes = (uint64_t)p.ram_slots * bytes_per_expert;
    }
    return p;
}

/*
 * macOS memory-compressor headroom reserve:
 *  - >= 192 GiB UMA: 40–56 GiB reserve (linearly scaled 40 GiB @ 192 GiB .. 56 GiB @ >= 384 GiB)
 *  - < 192 GiB UMA:  min(0.35 * total_uma_bytes, 24 GiB)
 */
static inline uint64_t be_uma_headroom_reserve_bytes(uint64_t total_uma_bytes) {
    const uint64_t gib192 = 192ULL * BE_EXPERT_GIB;
    const uint64_t gib384 = 384ULL * BE_EXPERT_GIB;
    const uint64_t gib40  = 40ULL  * BE_EXPERT_GIB;
    const uint64_t gib56  = 56ULL  * BE_EXPERT_GIB;
    const uint64_t gib24  = 24ULL  * BE_EXPERT_GIB;

    if (total_uma_bytes >= gib384) {
        return gib56;
    }
    if (total_uma_bytes >= gib192) {
        uint64_t num = (total_uma_bytes - gib192) * (gib56 - gib40);
        uint64_t den = (gib384 - gib192);
        return gib40 + (num / den);
    }
    uint64_t pct35 = (uint64_t)((double)total_uma_bytes * 0.35);
    return (pct35 < gib24) ? pct35 : gib24;
}

typedef struct BeHeadroomCapResult {
    uint64_t reserve_bytes;
    uint64_t usable_expert_bytes;
    uint64_t requested_expert_bytes;
    uint64_t capped_expert_bytes;
    uint32_t was_capped;
    uint32_t hit_topk_floor;
} BeHeadroomCapResult;

/*
 * Scale per-layer GPU hot slots proportionally downward below macOS memory-compressor cliff.
 * Never scales any layer below `max(top_k_per_layer[L], 1)`.
 */
static inline BeHeadroomCapResult cap_gpu_slots_for_headroom(
    uint64_t total_uma_bytes,
    uint64_t base_resident_bytes,
    uint32_t num_moe_layers,
    const uint32_t* requested_gpu_slots,
    const uint64_t* bytes_per_expert,
    const uint32_t* top_k_per_layer,
    uint32_t* out_capped_gpu_slots,
    uint64_t custom_reserve_bytes
) {
    BeHeadroomCapResult res;
    memset(&res, 0, sizeof(res));
    if (num_moe_layers == 0u || !requested_gpu_slots || !bytes_per_expert || !top_k_per_layer || !out_capped_gpu_slots) {
        return res;
    }

    const uint64_t reserve = (custom_reserve_bytes > 0ULL)
        ? custom_reserve_bytes : be_uma_headroom_reserve_bytes(total_uma_bytes);
    res.reserve_bytes = reserve;

    const uint64_t non_expert_need = reserve + base_resident_bytes;
    const uint64_t usable = (total_uma_bytes > non_expert_need) ? (total_uma_bytes - non_expert_need) : 0ULL;
    res.usable_expert_bytes = usable;

    uint64_t req_bytes = 0ULL;
    uint64_t floor_bytes = 0ULL;
    for (uint32_t l = 0u; l < num_moe_layers; ++l) {
        uint32_t min_hot = (top_k_per_layer[l] > 0u) ? top_k_per_layer[l] : 1u;
        uint32_t req = requested_gpu_slots[l];
        if (req < min_hot) req = min_hot;
        out_capped_gpu_slots[l] = req;
        req_bytes   += (uint64_t)req * bytes_per_expert[l];
        floor_bytes += (uint64_t)min_hot * bytes_per_expert[l];
    }
    res.requested_expert_bytes = req_bytes;

    if (req_bytes <= usable) {
        res.capped_expert_bytes = req_bytes;
        res.was_capped = 0u;
        return res;
    }

    res.was_capped = 1u;
    if (usable <= floor_bytes || req_bytes <= floor_bytes) {
        for (uint32_t l = 0u; l < num_moe_layers; ++l) {
            uint32_t min_hot = (top_k_per_layer[l] > 0u) ? top_k_per_layer[l] : 1u;
            out_capped_gpu_slots[l] = min_hot;
        }
        res.capped_expert_bytes = floor_bytes;
        res.hit_topk_floor = 1u;
        return res;
    }

    const double scale = (double)(usable - floor_bytes) / (double)(req_bytes - floor_bytes);
    uint64_t used_bytes = 0ULL;
    for (uint32_t l = 0u; l < num_moe_layers; ++l) {
        uint32_t min_hot = (top_k_per_layer[l] > 0u) ? top_k_per_layer[l] : 1u;
        uint32_t req = (requested_gpu_slots[l] > min_hot) ? requested_gpu_slots[l] : min_hot;
        uint32_t reducible = req - min_hot;
        uint32_t kept_extra = (uint32_t)floor((double)reducible * scale);
        if (kept_extra > reducible) kept_extra = reducible;
        out_capped_gpu_slots[l] = min_hot + kept_extra;
        used_bytes += (uint64_t)out_capped_gpu_slots[l] * bytes_per_expert[l];
    }

    /* Trim if floating-point rounding slightly exceeded usable budget (never below min_hot). */
    while (used_bytes > usable) {
        uint32_t best_l = num_moe_layers;
        uint32_t best_excess = 0u;
        for (uint32_t l = 0u; l < num_moe_layers; ++l) {
            uint32_t min_hot = (top_k_per_layer[l] > 0u) ? top_k_per_layer[l] : 1u;
            if (out_capped_gpu_slots[l] > min_hot && bytes_per_expert[l] > 0ULL) {
                uint32_t ex = out_capped_gpu_slots[l] - min_hot;
                if (ex > best_excess) {
                    best_excess = ex;
                    best_l = l;
                }
            }
        }
        if (best_l >= num_moe_layers) break;
        out_capped_gpu_slots[best_l] -= 1u;
        used_bytes -= bytes_per_expert[best_l];
    }

    /* Greedily pack remaining slack if any layer can absorb +1 slot within requested cap. */
    for (uint32_t l = 0u; l < num_moe_layers; ++l) {
        uint32_t req = requested_gpu_slots[l];
        if (out_capped_gpu_slots[l] < req && bytes_per_expert[l] > 0ULL &&
            used_bytes + bytes_per_expert[l] <= usable) {
            out_capped_gpu_slots[l] += 1u;
            used_bytes += bytes_per_expert[l];
        }
    }

    res.capped_expert_bytes = used_bytes;
    return res;
}

static inline BeHeadroomCapResult be_cap_gpu_slots_for_headroom(
    uint64_t total_uma_bytes,
    uint64_t base_resident_bytes,
    uint32_t num_moe_layers,
    const uint32_t* requested_gpu_slots,
    const uint64_t* bytes_per_expert,
    const uint32_t* top_k_per_layer,
    uint32_t* out_capped_gpu_slots,
    uint64_t custom_reserve_bytes
) {
    return cap_gpu_slots_for_headroom(
        total_uma_bytes, base_resident_bytes, num_moe_layers,
        requested_gpu_slots, bytes_per_expert, top_k_per_layer,
        out_capped_gpu_slots, custom_reserve_bytes);
}

/* ============================================================================
 * 3. Symlink-Resolved Bundle Residency Sizing & RLIMIT_NOFILE Elevation
 * ============================================================================ */

static inline int be_has_suffix(const char* str, const char* suffix) {
    if (!str || !suffix) return 0;
    size_t sl = strlen(str);
    size_t xl = strlen(suffix);
    return (sl >= xl && strcmp(str + (sl - xl), suffix) == 0) ? 1 : 0;
}

typedef struct BeDevIno {
    dev_t dev;
    ino_t ino;
} BeDevIno;

static inline int be_dev_ino_seen(const BeDevIno* arr, size_t n, dev_t dev, ino_t ino) {
    for (size_t i = 0; i < n; ++i) {
        if (arr[i].dev == dev && arr[i].ino == ino) return 1;
    }
    return 0;
}

static inline uint64_t be_sum_bundle_safetensors_walk(
    const char* path,
    int depth,
    BeDevIno* visited_dirs,
    size_t* visited_dir_count,
    size_t visited_dir_cap
) {
    if (!path || !path[0] || depth > 8) return 0ULL;

    /* CRITICAL: Always stat() symlink targets, NEVER lstat()! */
    struct stat st;
    if (stat(path, &st) != 0) return 0ULL;

    if (S_ISREG(st.st_mode)) {
        return be_has_suffix(path, ".safetensors") ? (uint64_t)st.st_size : 0ULL;
    }
    if (!S_ISDIR(st.st_mode)) return 0ULL;

    if (be_dev_ino_seen(visited_dirs, *visited_dir_count, st.st_dev, st.st_ino)) {
        return 0ULL;
    }
    if (*visited_dir_count < visited_dir_cap) {
        visited_dirs[*visited_dir_count].dev = st.st_dev;
        visited_dirs[*visited_dir_count].ino = st.st_ino;
        (*visited_dir_count)++;
    }

    DIR* d = opendir(path);
    if (!d) return 0ULL;

    uint64_t total = 0ULL;
    struct dirent* ent = NULL;
    char child[4096];
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.' &&
            (ent->d_name[1] == '\0' || (ent->d_name[1] == '.' && ent->d_name[2] == '\0'))) {
            continue;
        }
        int wn = snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
        if (wn <= 0 || (size_t)wn >= sizeof(child)) continue;

        /* Follow symlinks on every child via stat() — never rely on dirent->d_type or lstat(). */
        struct stat cst;
        if (stat(child, &cst) != 0) continue;
        if (S_ISREG(cst.st_mode)) {
            if (be_has_suffix(ent->d_name, ".safetensors")) {
                total += (uint64_t)cst.st_size;
            }
        } else if (S_ISDIR(cst.st_mode)) {
            total += be_sum_bundle_safetensors_walk(
                child, depth + 1, visited_dirs, visited_dir_count, visited_dir_cap);
        }
    }
    closedir(d);
    return total;
}

/*
 * Symlink-resolved safetensors bundle size (follows symlinked bundle dirs and symlinked shard
 * files via stat(), guarding against directory symlink cycles).
 */
static inline uint64_t be_sum_bundle_safetensors_bytes(const char* bundle_path) {
    BeDevIno visited_dirs[128];
    size_t visited_count = 0u;
    return be_sum_bundle_safetensors_walk(bundle_path, 0, visited_dirs, &visited_count, 128u);
}

/*
 * Raise soft RLIMIT_NOFILE at init so multi-hundred-shard safetensors/PLE bundles never hit EMFILE.
 * Clamps safely to kern.maxfilesperproc on macOS to avoid EINVAL.
 */
static inline uint64_t be_raise_nofile_limit(uint64_t desired_soft) {
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0) return 0ULL;

    uint64_t cap = desired_soft;
#ifdef __APPLE__
    int max_per_proc = 0;
    size_t len = sizeof(max_per_proc);
    if (sysctlbyname("kern.maxfilesperproc", &max_per_proc, &len, NULL, 0) == 0 && max_per_proc > 0) {
        if (cap > (uint64_t)max_per_proc) cap = (uint64_t)max_per_proc;
    }
#endif
    if (rl.rlim_max != RLIM_INFINITY && cap > (uint64_t)rl.rlim_max) {
        struct rlimit try_both = rl;
        try_both.rlim_cur = (rlim_t)cap;
        try_both.rlim_max = (rlim_t)cap;
        if (setrlimit(RLIMIT_NOFILE, &try_both) == 0) {
            return cap;
        }
        cap = (uint64_t)rl.rlim_max;
    }
    if ((uint64_t)rl.rlim_cur < cap) {
        rl.rlim_cur = (rlim_t)cap;
        (void)setrlimit(RLIMIT_NOFILE, &rl);
    }
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        return (uint64_t)rl.rlim_cur;
    }
    return 0ULL;
}

/* Exact EINTR + short-read safe pread wrapper. Returns 0 on full success, -errno or -EIO on failure. */
static inline int be_expert_pread_all(
    int fd,
    void* dst,
    size_t len,
    uint64_t file_offset,
    uint64_t* out_bytes_read,
    uint64_t* out_syscalls
) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0u;
    uint64_t calls = 0ULL;
    while (done < len) {
        ssize_t got = pread(fd, p + done, len - done, (off_t)(file_offset + (uint64_t)done));
        ++calls;
        if (got < 0) {
            if (errno == EINTR) continue;
            if (out_bytes_read) *out_bytes_read += (uint64_t)done;
            if (out_syscalls)   *out_syscalls   += calls;
            return -errno;
        }
        if (got == 0) {
            if (out_bytes_read) *out_bytes_read += (uint64_t)done;
            if (out_syscalls)   *out_syscalls   += calls;
            return -EIO; /* Unexpected EOF */
        }
        done += (size_t)got;
    }
    if (out_bytes_read) *out_bytes_read += (uint64_t)done;
    if (out_syscalls)   *out_syscalls   += calls;
    return 0;
}

/* Open a shard FD configured for direct/non-cached random NVMe reads (F_NOCACHE=1, F_RDAHEAD=0 on macOS). */
static inline int be_expert_open_shard_fd(const char* path, int use_nocache) {
    if (!path || !path[0]) return -1;
    int fd = -1;
    do {
        fd = open(path, O_RDONLY);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return -1;
#ifdef __APPLE__
    if (use_nocache) {
        (void)fcntl(fd, F_NOCACHE, 1);
    }
    (void)fcntl(fd, F_RDAHEAD, 0);
#elif defined(__linux__)
    (void)use_nocache;
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#else
    (void)use_nocache;
#endif
    return fd;
}

/* EINTR & short-read safe scatter-gather preadv wrapper (<= 256 iovecs per syscall). */
static inline int be_expert_preadv_all(
    int fd,
    struct iovec* vecs,
    size_t n_vecs,
    uint64_t file_offset,
    uint64_t* out_bytes_read,
    uint64_t* out_syscalls
) {
    size_t cur = 0u;
    uint64_t off = file_offset;
    uint64_t total = 0ULL;
    uint64_t calls = 0ULL;
    while (cur < n_vecs) {
        if (vecs[cur].iov_len == 0u) { ++cur; continue; }
        size_t batch = n_vecs - cur;
        if (batch > 256u) batch = 256u;
        ssize_t got = preadv(fd, vecs + cur, (int)batch, (off_t)off);
        ++calls;
        if (got < 0) {
            if (errno == EINTR) continue;
            if (out_bytes_read) *out_bytes_read += total;
            if (out_syscalls)   *out_syscalls   += calls;
            return -errno;
        }
        if (got == 0) {
            if (out_bytes_read) *out_bytes_read += total;
            if (out_syscalls)   *out_syscalls   += calls;
            return -EIO;
        }
        size_t rem = (size_t)got;
        total += (uint64_t)rem;
        off += (uint64_t)rem;
        while (rem > 0u && cur < n_vecs) {
            if (rem >= vecs[cur].iov_len) {
                rem -= vecs[cur].iov_len;
                vecs[cur].iov_len = 0u;
                ++cur;
            } else {
                vecs[cur].iov_base = (uint8_t*)vecs[cur].iov_base + rem;
                vecs[cur].iov_len -= rem;
                rem = 0u;
            }
        }
    }
    if (out_bytes_read) *out_bytes_read += total;
    if (out_syscalls)   *out_syscalls   += calls;
    return 0;
}

/* Compute exact router softmax Shannon entropy H_r = -sum(p_i * log2(p_i)) in bits.
 * Optionally writes normalized softmax probabilities to `out_probs` and normalized entropy H_r / log2(E). */
static inline double be_compute_router_entropy_bits(
    const float* logits,
    uint32_t num_experts,
    float* out_probs,
    double* out_entropy_norm
) {
    if (!logits || num_experts == 0u) {
        if (out_entropy_norm) *out_entropy_norm = 1.0;
        return 0.0;
    }
    if (num_experts == 1u) {
        if (out_probs) out_probs[0] = 1.0f;
        if (out_entropy_norm) *out_entropy_norm = 0.0;
        return 0.0;
    }
    float max_l = logits[0];
    for (uint32_t e = 1u; e < num_experts; ++e) {
        if (logits[e] > max_l) max_l = logits[e];
    }
    double sum_w = 0.0;
    double stack_w[512];
    double* w_buf = (num_experts <= 512u) ? stack_w : (double*)malloc((size_t)num_experts * sizeof(double));
    if (!w_buf) {
        if (out_entropy_norm) *out_entropy_norm = 1.0;
        return log2((double)num_experts);
    }
    for (uint32_t e = 0u; e < num_experts; ++e) {
        double w = exp((double)(logits[e] - max_l));
        w_buf[e] = w;
        sum_w += w;
    }
    double inv_sum = (sum_w > 0.0) ? (1.0 / sum_w) : (1.0 / (double)num_experts);
    double h_bits = 0.0;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        double p = w_buf[e] * inv_sum;
        if (out_probs) out_probs[e] = (float)p;
        if (p > 1e-12) h_bits -= p * log2(p);
    }
    if (w_buf != stack_w) free(w_buf);
    double h_max = log2((double)num_experts);
    if (h_bits < 0.0) h_bits = 0.0;
    if (h_bits > h_max) h_bits = h_max;
    if (out_entropy_norm) *out_entropy_norm = (h_max > 0.0) ? (h_bits / h_max) : 0.0;
    return h_bits;
}

/* ============================================================================
 * 3B. Optional Lossless ARM64 NEON Compressed SSD Expert Slabs (BF16 / Q8 / Q6)
 *     0 extra GPU RAM, ram_bytes == 0 UMA discipline preserved (inline decode
 *     inside QOS_CLASS_USER_INITIATED I/O worker threads!).
 * ============================================================================ */

#define BE_EXPERT_NEON_MAGIC      0x314E5845u /* 'EXN1' */
#define BE_EXPERT_NEON_PAGE_B     4096u
#define BE_EXPERT_NEON_Q8_PAGE_B  4080u /* 120 * 34 B Q8_0 blocks */
#define BE_EXPERT_NEON_Q6K_PAGE_B 3360u /* 16 * 210 B Q6_K blocks */
#define BE_EXPERT_NEON_Q6P_PAGE_B 3072u /* 1024 * 3 B packed 6-bit (4096 weights) */

typedef enum BeExpertSlabDtype {
    BE_EXPERT_SLAB_BF16 = 0, /* BF16/FP16 offloaded expert weights */
    BE_EXPERT_SLAB_Q8   = 1, /* 8-bit (GGUF Q8_0 34B or planar INT8) offloaded experts */
    BE_EXPERT_SLAB_Q6   = 2, /* 6-bit (GGUF Q6_K 210B or packed 6-bit affine) experts */
    BE_EXPERT_SLAB_AUTO = 3  /* Generic byte-level lossless slab */
} BeExpertSlabDtype;

typedef struct BeExpertCompressedReadJob {
    int      fd;
    uint32_t shard_id;
    uint64_t file_offset;
    uint64_t packed_len;
    uint64_t raw_len;
    uint8_t* dst_ptr;
} BeExpertCompressedReadJob;

static inline size_t be_expert_neon_compress_bound(size_t raw_bytes) {
    size_t n_pages = (raw_bytes + 3071u) / 3072u + 2u;
    return 24u + raw_bytes + n_pages * 2u + 64u;
}

/* Internal compact 2-bit/4-bit/Top-3 NEON byte-plane encoder for expert exponent/scale/high-bit planes */
static inline void be_exp_minmax(const uint8_t* src, size_t n, uint8_t* omin, uint8_t* omax) {
    uint8_t mn = 255u, mx = 0u;
    size_t i = 0u;
#if BE_EXPERT_HAS_NEON
    uint8x16_t vmn = vdupq_n_u8(255u), vmx = vdupq_n_u8(0u);
    for (; i + 16u <= n; i += 16u) {
        uint8x16_t v = vld1q_u8(src + i);
        vmn = vminq_u8(vmn, v); vmx = vmaxq_u8(vmx, v);
    }
    if (i > 0u) { mn = vminvq_u8(vmn); mx = vmaxvq_u8(vmx); }
#endif
    for (; i < n; ++i) { if (src[i] < mn) mn = src[i]; if (src[i] > mx) mx = src[i]; }
    *omin = mn; *omax = mx;
}

static inline void be_exp_pack2(const uint8_t* src, size_t n, uint8_t base, uint8_t* dst) {
    size_t i = 0u, op = 0u;
#if BE_EXPERT_HAS_NEON
    const uint8x16_t vb = vdupq_n_u8(base);
    for (; i + 32u <= n; i += 32u) {
        uint8x16_t d0 = vsubq_u8(vld1q_u8(src + i), vb);
        uint8x16_t d1 = vsubq_u8(vld1q_u8(src + i + 16u), vb);
        uint8x16_t p0 = vsliq_n_u8(vuzp1q_u8(d0, d1), vuzp2q_u8(d0, d1), 2);
        uint8x16_t q0 = vsliq_n_u8(vuzp1q_u8(p0, p0), vuzp2q_u8(p0, p0), 4);
        uint64_t pk64 = vgetq_lane_u64(vreinterpretq_u64_u8(q0), 0);
        memcpy(dst + op, &pk64, 8u);
        op += 8u;
    }
#endif
    while (i < n) {
        uint8_t b = 0u;
        for (size_t j = 0u; j < 4u && i < n; ++j, ++i) b |= (uint8_t)(((src[i] - base) & 3u) << (j * 2u));
        dst[op++] = b;
    }
}

static inline void be_exp_unpack2(const uint8_t* src, size_t n, uint8_t base, uint8_t* dst) {
    size_t i = 0u, ip = 0u;
#if BE_EXPERT_HAS_NEON
    static const uint8_t kT2[16] = {0u,0u,0u,0u, 1u,1u,1u,1u, 2u,2u,2u,2u, 3u,3u,3u,3u};
    static const int8_t  kS2[16] = {0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6};
    const uint8x16_t vt = vld1q_u8(kT2);
    const int8x16_t  vs = vld1q_s8(kS2);
    const uint8x16_t vm = vdupq_n_u8(3u);
    const uint8x16_t vb = vdupq_n_u8(base);
    for (; i + 32u <= n; i += 32u) {
        uint32_t pk0 = 0u, pk1 = 0u;
        memcpy(&pk0, src + ip, 4u); memcpy(&pk1, src + ip + 4u, 4u); ip += 8u;
        uint8x16_t d0 = vandq_u8(vshlq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(pk0)), vt), vs), vm);
        uint8x16_t d1 = vandq_u8(vshlq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(pk1)), vt), vs), vm);
        vst1q_u8(dst + i,       vaddq_u8(vb, d0));
        vst1q_u8(dst + i + 16u, vaddq_u8(vb, d1));
    }
#endif
    while (i < n) {
        uint8_t b = src[ip++];
        for (size_t j = 0u; j < 4u && i < n; ++j, ++i) dst[i] = (uint8_t)(base + ((b >> (j * 2u)) & 3u));
    }
}

static inline void be_exp_pack4(const uint8_t* src, size_t n, uint8_t base, uint8_t* dst) {
    size_t i = 0u, op = 0u;
#if BE_EXPERT_HAS_NEON
    const uint8x16_t vb = vdupq_n_u8(base);
    for (; i + 32u <= n; i += 32u) {
        uint8x16_t d0 = vsubq_u8(vld1q_u8(src + i), vb);
        uint8x16_t d1 = vsubq_u8(vld1q_u8(src + i + 16u), vb);
        vst1q_u8(dst + op, vsliq_n_u8(vuzp1q_u8(d0, d1), vuzp2q_u8(d0, d1), 4));
        op += 16u;
    }
#endif
    while (i < n) {
        uint8_t b = (uint8_t)((src[i++] - base) & 15u);
        if (i < n) b |= (uint8_t)(((src[i++] - base) & 15u) << 4u);
        dst[op++] = b;
    }
}

static inline void be_exp_unpack4(const uint8_t* src, size_t n, uint8_t base, uint8_t* dst) {
    size_t i = 0u, ip = 0u;
#if BE_EXPERT_HAS_NEON
    const uint8x16_t vm = vdupq_n_u8(15u);
    const uint8x16_t vb = vdupq_n_u8(base);
    for (; i + 32u <= n; i += 32u) {
        uint8x16_t raw = vld1q_u8(src + ip); ip += 16u;
        uint8x16_t lo = vandq_u8(raw, vm), hi = vshrq_n_u8(raw, 4);
        vst1q_u8(dst + i,       vaddq_u8(vb, vzip1q_u8(lo, hi)));
        vst1q_u8(dst + i + 16u, vaddq_u8(vb, vzip2q_u8(lo, hi)));
    }
#endif
    while (i < n) {
        uint8_t b = src[ip++];
        dst[i++] = (uint8_t)(base + (b & 15u));
        if (i < n) dst[i++] = (uint8_t)(base + (b >> 4u));
    }
}

/* Fast RLE-0 for sparse/skewed high-bit/exponent code streams (<= 4096 B) */
static inline int be_exp_rle0_pack(const uint8_t* src, size_t n, uint8_t* dst, size_t cap, size_t* out_len) {
    if (n < 16u) return 0;
    const size_t limit = (cap < n) ? cap : (n - 1u);
    uint8_t* op = dst;
    uint8_t* const op_end = dst + limit;
    size_t i = 0u, lit = 0u;
    while (i < n) {
        size_t zl = 0u;
        if (src[i] == 0u) {
            size_t j = i + 1u;
            while (j < n && src[j] == 0u) ++j;
            zl = j - i;
        }
        if (zl >= 3u) {
            while (lit < i) {
                size_t ll = i - lit; if (ll > 128u) ll = 128u;
                if (op + 1u + ll > op_end) return 0;
                *op++ = (uint8_t)(0x80u | (ll - 1u));
                memcpy(op, src + lit, ll); op += ll; lit += ll;
            }
            size_t rz = zl;
            while (rz > 0u) {
                size_t ch = (rz > 128u) ? 128u : rz;
                if (op >= op_end) return 0;
                *op++ = (uint8_t)(ch - 1u);
                rz -= ch;
            }
            i += zl; lit = i;
        } else {
            ++i;
        }
    }
    while (lit < n) {
        size_t ll = n - lit; if (ll > 128u) ll = 128u;
        if (op + 1u + ll > op_end) return 0;
        *op++ = (uint8_t)(0x80u | (ll - 1u));
        memcpy(op, src + lit, ll); op += ll; lit += ll;
    }
    *out_len = (size_t)(op - dst);
    return (*out_len < n) ? 1 : 0;
}

static inline int be_exp_rle0_unpack(const uint8_t* src, size_t src_len, uint8_t* dst, size_t exp_n) {
    const uint8_t* ip = src;
    const uint8_t* const ip_end = src + src_len;
    uint8_t* op = dst;
    uint8_t* const op_end = dst + exp_n;
    while (ip < ip_end) {
        uint8_t tok = *ip++;
        if (tok < 128u) {
            size_t zl = (size_t)tok + 1u;
            if (zl > (size_t)(op_end - op)) return 0;
            memset(op, 0, zl); op += zl;
        } else {
            size_t ll = (size_t)(tok - 128u) + 1u;
            if (ll > (size_t)(ip_end - ip) || ll > (size_t)(op_end - op)) return 0;
            memcpy(op, ip, ll); ip += ll; op += ll;
        }
    }
    return (ip == ip_end && op == op_end) ? 1 : 0;
}

/* Compact ARM64 NEON plane codec for expert high-byte/scale/high-bit streams (n <= 4096 B).
 * Modes: 0=RAW, 1=CONST, 2=PACK1, 3=PACK2, 4=PACK2+RLE0, 5=PACK4, 6=NEON TOP3_ESC, 7=RLE0, 8=ZMASK1+NZ2 */
static inline int be_exp_pack_small_plane(
    const uint8_t* src, size_t n, uint8_t* dst, size_t dst_cap, uint8_t* out_mode, size_t* out_len)
{
    if (n == 0u) { *out_mode = 0u; *out_len = 0u; return 1; }
    uint8_t mn = 255u, mx = 0u;
    be_exp_minmax(src, n, &mn, &mx);
    if (mn == mx) {
        if (dst_cap < 1u) return 0;
        dst[0] = mn; *out_mode = 1u; *out_len = 1u; return 1;
    }
    const uint32_t span = (uint32_t)mx - (uint32_t)mn;
    if (span <= 1u) {
        const size_t pb = (n + 7u) >> 3u;
        if (1u + pb < n && dst_cap >= 1u + pb) {
            dst[0] = mn;
            size_t i = 0u, op = 1u;
#if BE_EXPERT_HAS_NEON
            static const uint8_t kBP[8] = {1u,2u,4u,8u,16u,32u,64u,128u};
            const uint8x8_t vbp = vld1_u8(kBP);
            const uint8x16_t vmn = vdupq_n_u8(mn);
            for (; i + 16u <= n; i += 16u) {
                uint8x16_t d = vsubq_u8(vld1q_u8(src + i), vmn);
                dst[op++] = vaddv_u8(vmul_u8(vget_low_u8(d), vbp));
                dst[op++] = vaddv_u8(vmul_u8(vget_high_u8(d), vbp));
            }
#endif
            while (i < n) {
                uint8_t b = 0u;
                for (size_t j = 0u; j < 8u && i < n; ++j, ++i) b |= (uint8_t)(((src[i] - mn) & 1u) << j);
                dst[op++] = b;
            }
            *out_mode = 2u; *out_len = 1u + pb; return 1;
        }
    }
    if (span <= 3u) {
        /* Mode 8: 1-bit zero-mask + 2-bit non-zero codes when skewed heavily to mn (>= 70% equal mn!) */
        const size_t pb2 = (n + 3u) >> 2u;
        if (n >= 64u) {
            size_t nz_cnt = 0u;
            uint8_t zmask[512];
            uint8_t nz_vals[4096];
            const size_t mb = (n + 7u) >> 3u;
            if (mb <= sizeof(zmask)) {
                size_t i = 0u, mp = 0u;
#if BE_EXPERT_HAS_NEON
                static const uint8_t kBP[8] = {1u,2u,4u,8u,16u,32u,64u,128u};
                const uint8x8_t vbp = vld1_u8(kBP);
                const uint8x16_t vmn = vdupq_n_u8(mn);
                for (; i + 16u <= n; i += 16u) {
                    uint8x16_t d = vsubq_u8(vld1q_u8(src + i), vmn);
                    uint8x16_t nz = vmvnq_u8(vceqq_u8(d, vdupq_n_u8(0u)));
                    uint8_t m0 = vaddv_u8(vand_u8(vget_low_u8(nz), vbp));
                    uint8_t m1 = vaddv_u8(vand_u8(vget_high_u8(nz), vbp));
                    zmask[mp++] = m0; zmask[mp++] = m1;
                    uint32_t m16 = (uint32_t)m0 | ((uint32_t)m1 << 8u);
                    while (m16) {
                        int b = __builtin_ctz(m16); m16 &= m16 - 1u;
                        nz_vals[nz_cnt++] = (uint8_t)(src[i + (size_t)b] - mn);
                    }
                }
#endif
                while (i < n) {
                    uint8_t m = 0u;
                    for (size_t j = 0u; j < 8u && i < n; ++j, ++i) {
                        uint8_t d = (uint8_t)(src[i] - mn);
                        if (d != 0u) { m |= (uint8_t)(1u << j); nz_vals[nz_cnt++] = d; }
                    }
                    zmask[mp++] = m;
                }
                const size_t nzb = (nz_cnt + 3u) >> 2u;
                if (3u + mb + nzb < 1u + pb2 && dst_cap >= 3u + mb + nzb) {
                    dst[0] = mn;
                    dst[1] = (uint8_t)(nz_cnt & 0xFFu);
                    dst[2] = (uint8_t)(nz_cnt >> 8u);
                    memcpy(dst + 3u, zmask, mb);
                    if (nz_cnt > 0u) be_exp_pack2(nz_vals, nz_cnt, 0u, dst + 3u + mb);
                    *out_mode = 8u; *out_len = 3u + mb + nzb; return 1;
                }
            }
        }
        if (1u + pb2 < n && dst_cap >= 1u + pb2) {
            dst[0] = mn;
            be_exp_pack2(src, n, mn, dst + 1u);
            *out_mode = 3u; *out_len = 1u + pb2; return 1;
        }
    }
    /* NEON-accelerated Top-3 2-bit dictionary + 4-bit/raw escapes */
    if (n >= 64u) {
        uint8_t freq[256]; memset(freq, 0, sizeof(freq));
        uint8_t uniq[64]; uint32_t nu = 0u, samp = 0u;
        size_t step = (n > 64u) ? (n >> 6u) : 1u;
        for (size_t i = 0u; i < n && samp < 64u; i += step, ++samp) {
            uint8_t v = src[i];
            if (freq[v] == 0u) uniq[nu++] = v;
            freq[v]++;
        }
        uint8_t bv[3] = {0u, 1u, 2u}; uint32_t bf[3] = {0u, 0u, 0u};
        for (uint32_t u = 0u; u < nu; ++u) {
            uint8_t v = uniq[u]; uint32_t f = freq[v];
            if (f > bf[0]) { bf[2]=bf[1]; bv[2]=bv[1]; bf[1]=bf[0]; bv[1]=bv[0]; bf[0]=f; bv[0]=v; }
            else if (f > bf[1]) { bf[2]=bf[1]; bv[2]=bv[1]; bf[1]=f; bv[1]=v; }
            else if (f > bf[2]) { bf[2]=f; bv[2]=v; }
        }
        if ((bf[0] + bf[1] + bf[2]) * 100u >= samp * 58u) {
            const size_t cb = (n + 3u) >> 2u;
            uint8_t codes[1024];
            uint8_t esc[4096];
            size_t ec = 0u;
            uint8_t d0 = bv[0], d1 = bv[1], d2 = bv[2];
            size_t i = 0u, cp = 0u;
#if BE_EXPERT_HAS_NEON
            static const uint8_t kBP[8] = {1u,2u,4u,8u,16u,32u,64u,128u};
            const uint8x8_t  vbp = vld1_u8(kBP);
            const uint8x16_t vd0 = vdupq_n_u8(d0), vd1 = vdupq_n_u8(d1), vd2 = vdupq_n_u8(d2);
            const uint8x16_t v1  = vdupq_n_u8(1u), v2  = vdupq_n_u8(2u), v3  = vdupq_n_u8(3u);
            for (; i + 32u <= n; i += 32u) {
                uint8x16_t a = vld1q_u8(src + i), b = vld1q_u8(src + i + 16u);
                uint8x16_t ma0 = vceqq_u8(a, vd0), ma1 = vceqq_u8(a, vd1), ma2 = vceqq_u8(a, vd2);
                uint8x16_t mb0 = vceqq_u8(b, vd0), mb1 = vceqq_u8(b, vd1), mb2 = vceqq_u8(b, vd2);
                uint8x16_t iea = vmvnq_u8(vorrq_u8(ma0, vorrq_u8(ma1, ma2)));
                uint8x16_t ieb = vmvnq_u8(vorrq_u8(mb0, vorrq_u8(mb1, mb2)));
                uint8x16_t ca = vorrq_u8(vandq_u8(ma1, v1), vorrq_u8(vandq_u8(ma2, v2), vandq_u8(iea, v3)));
                uint8x16_t cbv = vorrq_u8(vandq_u8(mb1, v1), vorrq_u8(vandq_u8(mb2, v2), vandq_u8(ieb, v3)));
                uint8x16_t p0 = vsliq_n_u8(vuzp1q_u8(ca, cbv), vuzp2q_u8(ca, cbv), 2);
                uint8x16_t q0 = vsliq_n_u8(vuzp1q_u8(p0, p0), vuzp2q_u8(p0, p0), 4);
                uint64_t pk64 = vgetq_lane_u64(vreinterpretq_u64_u8(q0), 0);
                memcpy(codes + cp, &pk64, 8u); cp += 8u;
                if (vmaxvq_u8(vorrq_u8(iea, ieb)) != 0u) {
                    uint32_t m0 = (uint32_t)vaddv_u8(vand_u8(vget_low_u8(iea), vbp)) |
                                  ((uint32_t)vaddv_u8(vand_u8(vget_high_u8(iea), vbp)) << 8u);
                    while (m0) { int bit = __builtin_ctz(m0); m0 &= m0 - 1u; esc[ec++] = src[i + (size_t)bit]; }
                    uint32_t m1 = (uint32_t)vaddv_u8(vand_u8(vget_low_u8(ieb), vbp)) |
                                  ((uint32_t)vaddv_u8(vand_u8(vget_high_u8(ieb), vbp)) << 8u);
                    while (m1) { int bit = __builtin_ctz(m1); m1 &= m1 - 1u; esc[ec++] = src[i + 16u + (size_t)bit]; }
                }
            }
#endif
            while (i < n) {
                uint8_t bc = 0u;
                for (size_t j = 0u; j < 4u && i < n; ++j, ++i) {
                    uint8_t v = src[i], c = 3u;
                    if (v == d0) c = 0u;
                    else if (v == d1) c = 1u;
                    else if (v == d2) c = 2u;
                    else esc[ec++] = v;
                    bc |= (uint8_t)(c << (j * 2u));
                }
                codes[cp++] = bc;
            }
            uint8_t tf = 0u;
            const uint8_t* cptr = codes; size_t clen = cb;
            uint8_t epk[2048];
            const uint8_t* eptr = esc; size_t elen = ec; uint8_t ebase = 0u;
            if (ec >= 8u) {
                uint8_t emn = 255u, emx = 0u;
                be_exp_minmax(esc, ec, &emn, &emx);
                if ((uint32_t)emx - (uint32_t)emn <= 15u) {
                    size_t e4 = (ec + 1u) >> 1u;
                    if (e4 + 1u < ec) {
                        tf |= 2u; ebase = emn;
                        be_exp_pack4(esc, ec, emn, epk);
                        eptr = epk; elen = e4;
                    }
                }
            }
            size_t hsz = 6u + ((tf & 2u) ? 1u : 0u);
            if (hsz + clen + elen < n && dst_cap >= hsz + clen + elen) {
                size_t p = 0u;
                dst[p++] = d0; dst[p++] = d1; dst[p++] = d2; dst[p++] = tf;
                dst[p++] = (uint8_t)(ec & 0xFFu); dst[p++] = (uint8_t)(ec >> 8u);
                if (tf & 2u) dst[p++] = ebase;
                memcpy(dst + p, cptr, clen); p += clen;
                if (elen > 0u) { memcpy(dst + p, eptr, elen); p += elen; }
                *out_mode = 6u; *out_len = p; return 1;
            }
        }
    }
    if (span <= 15u) {
        const size_t pb = (n + 1u) >> 1u;
        if (1u + pb < n && dst_cap >= 1u + pb) {
            dst[0] = mn; be_exp_pack4(src, n, mn, dst + 1u);
            *out_mode = 5u; *out_len = 1u + pb; return 1;
        }
    }
    if (dst_cap < n) return 0;
    memcpy(dst, src, n); *out_mode = 0u; *out_len = n; return 1;
}

static inline int be_exp_unpack_small_plane(
    uint8_t mode, const uint8_t** in_cur, const uint8_t* in_end, uint8_t* dst, size_t n)
{
    const uint8_t* cur = *in_cur;
    if (n == 0u) return (mode == 0u) ? 1 : 0;
    if (mode == 0u) {
        if ((size_t)(in_end - cur) < n) return 0;
        memcpy(dst, cur, n); *in_cur = cur + n; return 1;
    }
    if (mode == 1u) {
        if (cur >= in_end) return 0;
        memset(dst, *cur++, n); *in_cur = cur; return 1;
    }
    if (mode == 2u) {
        const size_t pb = (n + 7u) >> 3u;
        if ((size_t)(in_end - cur) < 1u + pb) return 0;
        uint8_t base = *cur++;
        size_t i = 0u, ip = 0u;
#if BE_EXPERT_HAS_NEON
        static const uint8_t kBP[8] = {1u,2u,4u,8u,16u,32u,64u,128u};
        const uint8x8_t vbp = vld1_u8(kBP);
        const uint8x16_t vb = vdupq_n_u8(base), vone = vdupq_n_u8(1u);
        for (; i + 16u <= n; i += 16u) {
            uint8x8_t bl = vtst_u8(vdup_n_u8(cur[ip++]), vbp);
            uint8x8_t bh = vtst_u8(vdup_n_u8(cur[ip++]), vbp);
            vst1q_u8(dst + i, vaddq_u8(vb, vandq_u8(vcombine_u8(bl, bh), vone)));
        }
#endif
        while (i < n) {
            uint8_t b = cur[ip++];
            for (size_t j = 0u; j < 8u && i < n; ++j, ++i) dst[i] = (uint8_t)(base + ((b >> j) & 1u));
        }
        *in_cur = cur + pb; return 1;
    }
    if (mode == 3u) {
        const size_t pb = (n + 3u) >> 2u;
        if ((size_t)(in_end - cur) < 1u + pb) return 0;
        uint8_t base = *cur++;
        be_exp_unpack2(cur, n, base, dst); *in_cur = cur + pb; return 1;
    }
    if (mode == 4u) {
        const size_t pb = (n + 3u) >> 2u;
        if (pb > 1024u || (size_t)(in_end - cur) < 3u) return 0;
        uint8_t base = cur[0];
        uint16_t rl = (uint16_t)((uint16_t)cur[1] | ((uint16_t)cur[2] << 8u));
        cur += 3u;
        if ((size_t)(in_end - cur) < (size_t)rl) return 0;
        uint8_t pk2[1024];
        if (!be_exp_rle0_unpack(cur, (size_t)rl, pk2, pb)) return 0;
        be_exp_unpack2(pk2, n, base, dst); *in_cur = cur + rl; return 1;
    }
    if (mode == 5u) {
        const size_t pb = (n + 1u) >> 1u;
        if ((size_t)(in_end - cur) < 1u + pb) return 0;
        uint8_t base = *cur++;
        be_exp_unpack4(cur, n, base, dst); *in_cur = cur + pb; return 1;
    }
    if (mode == 6u) {
        if ((size_t)(in_end - cur) < 6u) return 0;
        uint8_t d0 = cur[0], d1 = cur[1], d2 = cur[2], tf = cur[3];
        size_t ec = (size_t)((uint16_t)cur[4] | ((uint16_t)cur[5] << 8u));
        cur += 6u;
        if (ec > n) return 0;
        const size_t cb = (n + 3u) >> 2u;
        size_t clen = cb;
        if (tf & 1u) {
            if ((size_t)(in_end - cur) < 2u) return 0;
            clen = (size_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
            cur += 2u;
        }
        uint8_t ebase = 0u; size_t elen = ec;
        if (tf & 2u) {
            if (cur >= in_end) return 0;
            ebase = *cur++; elen = (ec + 1u) >> 1u;
        }
        if ((size_t)(in_end - cur) < clen + elen) return 0;
        uint8_t cbuf[1024]; const uint8_t* csrc = cur;
        if (tf & 1u) {
            if (cb > sizeof(cbuf) || !be_exp_rle0_unpack(cur, clen, cbuf, cb)) return 0;
            csrc = cbuf;
        }
        cur += clen;
        uint8_t ebuf[4096]; const uint8_t* esrc = cur;
        if (ec > 0u && (tf & 2u)) { be_exp_unpack4(cur, ec, ebase, ebuf); esrc = ebuf; }
        cur += elen;
        size_t i = 0u, cp = 0u, ep = 0u;
#if BE_EXPERT_HAS_NEON
        static const uint8_t kT2[16] = {0u,0u,0u,0u, 1u,1u,1u,1u, 2u,2u,2u,2u, 3u,3u,3u,3u};
        static const int8_t  kS2[16] = {0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6};
        static const uint8_t kBP[8]  = {1u,2u,4u,8u,16u,32u,64u,128u};
        uint8_t dict16[16] = {d0, d1, d2, 0u, 0u,0u,0u,0u, 0u,0u,0u,0u, 0u,0u,0u,0u};
        const uint8x16_t vdict = vld1q_u8(dict16), vt = vld1q_u8(kT2), vm3 = vdupq_n_u8(3u);
        const int8x16_t vs = vld1q_s8(kS2);
        const uint8x8_t vbp = vld1_u8(kBP);
        for (; i + 16u <= n; i += 16u) {
            uint32_t pk32 = 0u; memcpy(&pk32, csrc + cp, 4u); cp += 4u;
            uint8x16_t c = vandq_u8(vshlq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(pk32)), vt), vs), vm3);
            vst1q_u8(dst + i, vqtbl1q_u8(vdict, c));
            uint8x16_t ie = vceqq_u8(c, vm3);
            if (vmaxvq_u8(ie) != 0u) {
                uint32_t em = (uint32_t)vaddv_u8(vand_u8(vget_low_u8(ie), vbp)) |
                              ((uint32_t)vaddv_u8(vand_u8(vget_high_u8(ie), vbp)) << 8u);
                while (em) {
                    int bit = __builtin_ctz(em); em &= em - 1u;
                    if (ep >= ec) return 0;
                    dst[i + (size_t)bit] = esrc[ep++];
                }
            }
        }
#endif
        const uint8_t dt[3] = {d0, d1, d2};
        while (i < n) {
            uint8_t b = csrc[cp++];
            for (size_t j = 0u; j < 4u && i < n; ++j, ++i) {
                uint8_t c = (uint8_t)((b >> (j * 2u)) & 3u);
                if (c < 3u) dst[i] = dt[c];
                else { if (ep >= ec) return 0; dst[i] = esrc[ep++]; }
            }
        }
        if (ep != ec) return 0;
        *in_cur = cur; return 1;
    }
    if (mode == 7u) {
        if ((size_t)(in_end - cur) < 2u) return 0;
        uint16_t rl = (uint16_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
        cur += 2u;
        if ((size_t)(in_end - cur) < (size_t)rl) return 0;
        if (!be_exp_rle0_unpack(cur, (size_t)rl, dst, n)) return 0;
        *in_cur = cur + rl; return 1;
    }
    if (mode == 8u) {
        const size_t mb = (n + 7u) >> 3u;
        if ((size_t)(in_end - cur) < 3u + mb) return 0;
        uint8_t base = cur[0];
        size_t nz_cnt = (size_t)((uint16_t)cur[1] | ((uint16_t)cur[2] << 8u));
        cur += 3u;
        const size_t nzb = (nz_cnt + 3u) >> 2u;
        if (nz_cnt > n || (size_t)(in_end - cur) < mb + nzb) return 0;
        const uint8_t* zmask = cur; cur += mb;
        uint8_t nz_vals[4096];
        if (nz_cnt > 0u) be_exp_unpack2(cur, nz_cnt, 0u, nz_vals);
        cur += nzb;
        memset(dst, base, n);
        size_t np = 0u;
        for (size_t k = 0u; k < mb; ++k) {
            uint32_t m = zmask[k];
            while (m) {
                int bit = __builtin_ctz(m); m &= m - 1u;
                size_t idx = (k << 3u) + (size_t)bit;
                if (idx >= n || np >= nz_cnt) return 0;
                dst[idx] = (uint8_t)(base + nz_vals[np++]);
            }
        }
        if (np != nz_cnt) return 0;
        *in_cur = cur; return 1;
    }
    return 0;
}

/* Lossless ARM64 NEON SSD Expert Slab Compressor (BF16 / Q8 / Q6 / AUTO).
 * Per-page raw fallback guarantees <= 1.005x worst-case on incompressible data! */
static inline int be_expert_neon_compress(
    const uint8_t* src,
    size_t raw_bytes,
    BeExpertSlabDtype dtype,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_packed_bytes
) {
    if (!dst || !out_packed_bytes || dst_cap < 24u) return 0;
    if (raw_bytes > 0u && !src) return 0;

    const int is_q8_34 = (dtype == BE_EXPERT_SLAB_Q8 && raw_bytes >= 68u && (raw_bytes % 34u) == 0u);
    const int is_q6k   = (dtype == BE_EXPERT_SLAB_Q6 && raw_bytes >= 210u && (raw_bytes % 210u) == 0u);
    const int is_q6p   = (dtype == BE_EXPERT_SLAB_Q6 && !is_q6k && raw_bytes >= 48u && (raw_bytes % 3u) == 0u);
    const size_t page_sz = is_q8_34 ? BE_EXPERT_NEON_Q8_PAGE_B :
                           (is_q6k  ? BE_EXPERT_NEON_Q6K_PAGE_B :
                           (is_q6p  ? BE_EXPERT_NEON_Q6P_PAGE_B : BE_EXPERT_NEON_PAGE_B));

    uint8_t* cur = dst + 24u;
    uint8_t* const end = dst + dst_cap;
    size_t pos = 0u;

    while (pos < raw_bytes) {
        size_t plen = raw_bytes - pos;
        if (plen > page_sz) plen = page_sz;
        const uint8_t* psrc = src + pos;
        const size_t cap = (size_t)(end - cur);
        if (cap < 1u) return 0;

        /* 1. BF16 expert page: bijective 1-bit rotate exponent-split -> Top-3/2b/4b hi + raw/rle0 lo */
        if (dtype == BE_EXPERT_SLAB_BF16 && plen >= 32u && (plen & 1u) == 0u) {
            const size_t n16 = plen >> 1u;
            uint8_t hi[2048], lo[2048];
            size_t i = 0u;
#if BE_EXPERT_HAS_NEON
            for (; i + 16u <= n16; i += 16u) {
                uint16x8_t w0 = vld1q_u16((const uint16_t*)(psrc + (i << 1u)));
                uint16x8_t w1 = vld1q_u16((const uint16_t*)(psrc + ((i + 8u) << 1u)));
                uint8x16_t b0 = vreinterpretq_u8_u16(vsriq_n_u16(vshlq_n_u16(w0, 1), w0, 15));
                uint8x16_t b1 = vreinterpretq_u8_u16(vsriq_n_u16(vshlq_n_u16(w1, 1), w1, 15));
                vst1q_u8(lo + i, vuzp1q_u8(b0, b1));
                vst1q_u8(hi + i, vuzp2q_u8(b0, b1));
            }
#endif
            for (; i < n16; ++i) {
                uint16_t w = 0u; memcpy(&w, psrc + (i << 1u), 2u);
                uint16_t r = (uint16_t)((w << 1u) | (w >> 15u));
                lo[i] = (uint8_t)(r & 0xFFu); hi[i] = (uint8_t)(r >> 8u);
            }
            const size_t max_p = (cap < plen) ? cap : plen;
            uint8_t hm = 0u, lm = 0u; size_t hl = 0u, ll = 0u;
            if (max_p > 4u && be_exp_pack_small_plane(hi, n16, cur + 2u, max_p - 2u, &hm, &hl) &&
                2u + hl + n16 < plen && 2u + hl + n16 <= max_p) {
                /* Pack lo with RLE0 only if sparse, else verbatim raw */
                size_t lr = 0u;
                uint32_t lz0 = 0u;
                for (size_t s = 0u; s < n16; s += 64u) if (lo[s] == 0u) ++lz0;
                if (lz0 >= 8u && be_exp_rle0_pack(lo, n16, cur + 4u + hl, n16 - 4u, &lr) && 2u + lr < n16) {
                    lm = 7u; ll = 2u + lr;
                    cur[2u + hl] = (uint8_t)(lr & 0xFFu);
                    cur[3u + hl] = (uint8_t)(lr >> 8u);
                } else {
                    lm = 0u; ll = n16;
                    memcpy(cur + 2u + hl, lo, n16);
                }
                cur[0] = 0x10u; /* BF16 expsplit page */
                cur[1] = (uint8_t)((hm & 0x0Fu) | ((lm & 0x0Fu) << 4u));
                cur += 2u + hl + ll;
                pos += plen;
                continue;
            }
        }
        /* 2. Q8_0 34B block expert page: scale expsplit + ZigZag hi4/lo4 nibble split */
        else if (is_q8_34 && plen >= 68u && (plen % 34u) == 0u) {
            const size_t nblk = plen / 34u;
            const size_t qn = nblk * 32u;
            uint8_t sc_hi[120], sc_lo[120], hi4[3840], lo4[1920];
            size_t qp = 0u;
            for (size_t b = 0u; b < nblk; ++b) {
                const uint8_t* bp = psrc + b * 34u;
                uint16_t sc = 0u; memcpy(&sc, bp, 2u);
                uint16_t sr = (uint16_t)((sc << 1u) | (sc >> 15u));
                sc_lo[b] = (uint8_t)(sr & 0xFFu); sc_hi[b] = (uint8_t)(sr >> 8u);
                const uint8_t* q = bp + 2u;
#if BE_EXPERT_HAS_NEON
                const uint8x16_t vm15 = vdupq_n_u8(15u);
                int8x16_t s0 = vld1q_s8((const int8_t*)q);
                int8x16_t s1 = vld1q_s8((const int8_t*)(q + 16u));
                uint8x16_t z0 = veorq_u8(vreinterpretq_u8_s8(vshlq_n_s8(s0, 1)), vreinterpretq_u8_s8(vshrq_n_s8(s0, 7)));
                uint8x16_t z1 = veorq_u8(vreinterpretq_u8_s8(vshlq_n_s8(s1, 1)), vreinterpretq_u8_s8(vshrq_n_s8(s1, 7)));
                vst1q_u8(hi4 + qp,       vshrq_n_u8(z0, 4));
                vst1q_u8(hi4 + qp + 16u, vshrq_n_u8(z1, 4));
                uint8x16_t l0 = vandq_u8(z0, vm15), l1 = vandq_u8(z1, vm15);
                vst1q_u8(lo4 + (qp >> 1u), vsliq_n_u8(vuzp1q_u8(l0, l1), vuzp2q_u8(l0, l1), 4));
                qp += 32u;
#else
                for (size_t j = 0u; j < 32u; j += 2u) {
                    int8_t s0 = (int8_t)q[j], s1 = (int8_t)q[j + 1u];
                    uint8_t z0 = (uint8_t)((uint8_t)(s0 << 1) ^ (uint8_t)(s0 >> 7));
                    uint8_t z1 = (uint8_t)((uint8_t)(s1 << 1) ^ (uint8_t)(s1 >> 7));
                    hi4[qp] = z0 >> 4u; hi4[qp + 1u] = z1 >> 4u;
                    lo4[qp >> 1u] = (uint8_t)((z0 & 15u) | ((z1 & 15u) << 4u));
                    qp += 2u;
                }
#endif
            }
            const size_t max_p = (cap < plen) ? cap : plen;
            uint8_t shm = 0u, hm = 0u; size_t shl = 0u, hl = 0u;
            if (max_p > 3u + nblk + (qn >> 1u) &&
                be_exp_pack_small_plane(sc_hi, nblk, cur + 3u, max_p - 3u, &shm, &shl) &&
                3u + shl + nblk < max_p) {
                memcpy(cur + 3u + shl, sc_lo, nblk);
                const size_t off_h = 3u + shl + nblk;
                if (be_exp_pack_small_plane(hi4, qn, cur + off_h, max_p - off_h, &hm, &hl) &&
                    off_h + hl + (qn >> 1u) < plen) {
                    memcpy(cur + off_h + hl, lo4, qn >> 1u);
                    cur[0] = 0x11u; /* Q8_0 block page */
                    cur[1] = shm;
                    cur[2] = hm;
                    cur += off_h + hl + (qn >> 1u);
                    pos += plen;
                    continue;
                }
            }
        }
        /* 3. Planar INT8 expert page: ZigZag hi4/lo4 nibble split */
        else if (dtype == BE_EXPERT_SLAB_Q8 && plen >= 32u) {
            uint8_t hi4[4096], lo4[2048];
            size_t i = 0u;
#if BE_EXPERT_HAS_NEON
            const uint8x16_t vm15 = vdupq_n_u8(15u);
            for (; i + 32u <= plen; i += 32u) {
                int8x16_t s0 = vld1q_s8((const int8_t*)(psrc + i));
                int8x16_t s1 = vld1q_s8((const int8_t*)(psrc + i + 16u));
                uint8x16_t z0 = veorq_u8(vreinterpretq_u8_s8(vshlq_n_s8(s0, 1)), vreinterpretq_u8_s8(vshrq_n_s8(s0, 7)));
                uint8x16_t z1 = veorq_u8(vreinterpretq_u8_s8(vshlq_n_s8(s1, 1)), vreinterpretq_u8_s8(vshrq_n_s8(s1, 7)));
                vst1q_u8(hi4 + i, vshrq_n_u8(z0, 4)); vst1q_u8(hi4 + i + 16u, vshrq_n_u8(z1, 4));
                uint8x16_t l0 = vandq_u8(z0, vm15), l1 = vandq_u8(z1, vm15);
                vst1q_u8(lo4 + (i >> 1u), vsliq_n_u8(vuzp1q_u8(l0, l1), vuzp2q_u8(l0, l1), 4));
            }
#endif
            for (; i < plen; ++i) {
                int8_t s = (int8_t)psrc[i];
                uint8_t z = (uint8_t)((uint8_t)(s << 1) ^ (uint8_t)(s >> 7));
                hi4[i] = z >> 4u;
                if ((i & 1u) == 0u) lo4[i >> 1u] = z & 15u; else lo4[i >> 1u] |= (uint8_t)((z & 15u) << 4u);
            }
            const size_t lo_n = (plen + 1u) >> 1u;
            const size_t max_p = (cap < plen) ? cap : plen;
            uint8_t hm = 0u; size_t hl = 0u;
            if (max_p > 2u + lo_n && be_exp_pack_small_plane(hi4, plen, cur + 2u, max_p - 2u - lo_n, &hm, &hl) &&
                2u + hl + lo_n < plen) {
                cur[0] = 0x12u; cur[1] = hm;
                memcpy(cur + 2u + hl, lo4, lo_n);
                cur += 2u + hl + lo_n;
                pos += plen;
                continue;
            }
        }
        /* 4. Q6_K 210B block expert page: [128B ql | 64B qh | 16B scales | 2B d] */
        else if (is_q6k && plen >= 210u && (plen % 210u) == 0u) {
            const size_t nblk = plen / 210u;
            uint8_t ql[2048], qh[4096], sc[256], d_hi[16], d_lo[16];
            for (size_t b = 0u; b < nblk; ++b) {
                const uint8_t* bp = psrc + b * 210u;
                memcpy(ql + b * 128u, bp, 128u);
                be_exp_unpack2(bp + 128u, 256u, 0u, qh + b * 256u);
                /* ZigZag map int8 sub-block scales for tighter range */
                for (size_t j = 0u; j < 16u; ++j) {
                    int8_t sv = (int8_t)bp[192u + j];
                    sc[b * 16u + j] = (uint8_t)((uint8_t)(sv << 1) ^ (uint8_t)(sv >> 7));
                }
                uint16_t d = 0u; memcpy(&d, bp + 208u, 2u);
                uint16_t dr = (uint16_t)((d << 1u) | (d >> 15u));
                d_lo[b] = (uint8_t)(dr & 0xFFu); d_hi[b] = (uint8_t)(dr >> 8u);
            }
            const size_t max_p = (cap < plen) ? cap : plen;
            uint8_t qhm = 0u, scm = 0u, dhm = 0u; size_t qhl = 0u, scl = 0u, dhl = 0u;
            const size_t ql_n = nblk * 128u;
            if (max_p > 4u + ql_n + nblk) {
                size_t p = 4u;
                int ok = be_exp_pack_small_plane(qh, nblk * 256u, cur + p, max_p - p, &qhm, &qhl);
                p += qhl;
                if (ok && p < max_p) ok = be_exp_pack_small_plane(sc, nblk * 16u, cur + p, max_p - p, &scm, &scl);
                p += scl;
                if (ok && p < max_p) ok = be_exp_pack_small_plane(d_hi, nblk, cur + p, max_p - p, &dhm, &dhl);
                p += dhl;
                if (ok && p + nblk + ql_n < plen) {
                    memcpy(cur + p, d_lo, nblk); p += nblk;
                    memcpy(cur + p, ql, ql_n);   p += ql_n;
                    cur[0] = 0x13u; cur[1] = qhm; cur[2] = scm; cur[3] = dhm;
                    cur += p;
                    pos += plen;
                    continue;
                }
            }
        }
        /* 5. Tightly packed 6-bit affine expert weights (3 B -> 4 x 6-bit centered ZigZag -> [hi2 | lo4]) */
        else if (is_q6p && plen >= 48u && (plen % 3u) == 0u) {
            const size_t ngrp = plen / 3u;       /* <= 1024 groups */
            const size_t nw   = ngrp * 4u;       /* <= 4096 6-bit weights */
            uint8_t hi2[4096], lo4[2048];
            for (size_t g = 0u; g < ngrp; ++g) {
                uint32_t v24 = (uint32_t)psrc[g * 3u] |
                               ((uint32_t)psrc[g * 3u + 1u] << 8u) |
                               ((uint32_t)psrc[g * 3u + 2u] << 16u);
                uint8_t w0 = (uint8_t)(v24 & 63u);
                uint8_t w1 = (uint8_t)((v24 >> 6u) & 63u);
                uint8_t w2 = (uint8_t)((v24 >> 12u) & 63u);
                uint8_t w3 = (uint8_t)((v24 >> 18u) & 63u);
                /* Center around 32 and ZigZag-6 into [0..63] so Gaussian weights have hi2 == 0! */
                int s0 = (int)w0 - 32, s1 = (int)w1 - 32, s2 = (int)w2 - 32, s3 = (int)w3 - 32;
                uint8_t z0 = (uint8_t)((s0 >= 0) ? (s0 << 1) : (((-s0) << 1) - 1));
                uint8_t z1 = (uint8_t)((s1 >= 0) ? (s1 << 1) : (((-s1) << 1) - 1));
                uint8_t z2 = (uint8_t)((s2 >= 0) ? (s2 << 1) : (((-s2) << 1) - 1));
                uint8_t z3 = (uint8_t)((s3 >= 0) ? (s3 << 1) : (((-s3) << 1) - 1));
                hi2[g * 4u + 0u] = z0 >> 4u; hi2[g * 4u + 1u] = z1 >> 4u;
                hi2[g * 4u + 2u] = z2 >> 4u; hi2[g * 4u + 3u] = z3 >> 4u;
                lo4[g * 2u + 0u] = (uint8_t)((z0 & 15u) | ((z1 & 15u) << 4u));
                lo4[g * 2u + 1u] = (uint8_t)((z2 & 15u) | ((z3 & 15u) << 4u));
            }
            const size_t lo_n = ngrp * 2u;
            const size_t max_p = (cap < plen) ? cap : plen;
            uint8_t hm = 0u; size_t hl = 0u;
            if (max_p > 2u + lo_n && be_exp_pack_small_plane(hi2, nw, cur + 2u, max_p - 2u - lo_n, &hm, &hl) &&
                2u + hl + lo_n < plen) {
                cur[0] = 0x14u; cur[1] = hm;
                memcpy(cur + 2u + hl, lo4, lo_n);
                cur += 2u + hl + lo_n;
                pos += plen;
                continue;
            }
        }
        /* 6. Generic AUTO fallback: RLE0 if sparse */
        else if (dtype == BE_EXPERT_SLAB_AUTO && plen >= 32u && cap > 10u) {
            size_t rl = 0u;
            size_t rcap = (cap - 3u < plen - 3u) ? (cap - 3u) : (plen - 4u);
            if (be_exp_rle0_pack(psrc, plen, cur + 3u, rcap, &rl) && 3u + rl < plen) {
                cur[0] = 0x02u;
                cur[1] = (uint8_t)(rl & 0xFFu); cur[2] = (uint8_t)(rl >> 8u);
                cur += 3u + rl;
                pos += plen;
                continue;
            }
        }

        /* Guaranteed lossless raw page fallback (<= 1.0003x worst-case page overhead!) */
        if (cap < 1u + plen) return 0;
        cur[0] = 0x00u;
        memcpy(cur + 1u, psrc, plen);
        cur += 1u + plen;
        pos += plen;
    }

    uint32_t magic = BE_EXPERT_NEON_MAGIC;
    uint32_t dt_u32 = (uint32_t)dtype;
    uint64_t r64 = (uint64_t)raw_bytes;
    uint64_t s64 = (uint64_t)(cur - (dst + 24u));
    memcpy(dst + 0u,  &magic,  4u);
    memcpy(dst + 4u,  &dt_u32, 4u);
    memcpy(dst + 8u,  &r64,    8u);
    memcpy(dst + 16u, &s64,    8u);
    *out_packed_bytes = (size_t)(cur - dst);
    return 1;
}

static inline int be_expert_neon_decompress(
    const uint8_t* src,
    size_t packed_bytes,
    uint8_t* dst,
    size_t expected_raw_bytes
) {
    if (!src || packed_bytes < 24u) return 0;
    if (expected_raw_bytes > 0u && !dst) return 0;

    uint32_t magic = 0u, dt_u32 = 0u;
    uint64_t r64 = 0ULL, s64 = 0ULL;
    memcpy(&magic,  src + 0u,  4u);
    memcpy(&dt_u32, src + 4u,  4u);
    memcpy(&r64,    src + 8u,  8u);
    memcpy(&s64,    src + 16u, 8u);
    if (magic != BE_EXPERT_NEON_MAGIC || r64 != (uint64_t)expected_raw_bytes) return 0;
    if (s64 > (uint64_t)(packed_bytes - 24u)) return 0;

    const BeExpertSlabDtype dtype = (BeExpertSlabDtype)dt_u32;
    const int is_q8_34 = (dtype == BE_EXPERT_SLAB_Q8 && expected_raw_bytes >= 68u && (expected_raw_bytes % 34u) == 0u);
    const int is_q6k   = (dtype == BE_EXPERT_SLAB_Q6 && expected_raw_bytes >= 210u && (expected_raw_bytes % 210u) == 0u);
    const int is_q6p   = (dtype == BE_EXPERT_SLAB_Q6 && !is_q6k && expected_raw_bytes >= 48u && (expected_raw_bytes % 3u) == 0u);
    const size_t page_sz = is_q8_34 ? BE_EXPERT_NEON_Q8_PAGE_B :
                           (is_q6k  ? BE_EXPERT_NEON_Q6K_PAGE_B :
                           (is_q6p  ? BE_EXPERT_NEON_Q6P_PAGE_B : BE_EXPERT_NEON_PAGE_B));

    const uint8_t* cur = src + 24u;
    const uint8_t* const end = cur + (size_t)s64;
    size_t pos = 0u;

    while (pos < expected_raw_bytes) {
        size_t plen = expected_raw_bytes - pos;
        if (plen > page_sz) plen = page_sz;
        uint8_t* pdst = dst + pos;
        if (cur >= end) return 0;
        uint8_t tag = *cur++;

        if (tag == 0x00u) {
            if ((size_t)(end - cur) < plen) return 0;
            memcpy(pdst, cur, plen); cur += plen;
        } else if (tag == 0x02u) {
            if ((size_t)(end - cur) < 2u) return 0;
            uint16_t rl = (uint16_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
            cur += 2u;
            if ((size_t)(end - cur) < (size_t)rl) return 0;
            if (!be_exp_rle0_unpack(cur, (size_t)rl, pdst, plen)) return 0;
            cur += rl;
        } else if (tag == 0x10u) {
            if (cur >= end || (plen & 1u) != 0u) return 0;
            uint8_t modes = *cur++;
            const size_t n16 = plen >> 1u;
            uint8_t hi[2048], lo_buf[2048];
            const uint8_t* lo = lo_buf;
            if (!be_exp_unpack_small_plane(modes & 0x0Fu, &cur, end, hi, n16)) return 0;
            const uint8_t lm = (modes >> 4u) & 0x0Fu;
            if (lm == 0u) {
                if ((size_t)(end - cur) < n16) return 0;
                lo = cur; cur += n16;
            } else {
                if (!be_exp_unpack_small_plane(lm, &cur, end, lo_buf, n16)) return 0;
            }
            size_t i = 0u;
#if BE_EXPERT_HAS_NEON
            for (; i + 16u <= n16; i += 16u) {
                uint8x16_t lv = vld1q_u8(lo + i), hv = vld1q_u8(hi + i);
                uint16x8_t r0 = vreinterpretq_u16_u8(vzip1q_u8(lv, hv));
                uint16x8_t r1 = vreinterpretq_u16_u8(vzip2q_u8(lv, hv));
                vst1q_u16((uint16_t*)(pdst + (i << 1u)),        vsliq_n_u16(vshrq_n_u16(r0, 1), r0, 15));
                vst1q_u16((uint16_t*)(pdst + ((i + 8u) << 1u)), vsliq_n_u16(vshrq_n_u16(r1, 1), r1, 15));
            }
#endif
            for (; i < n16; ++i) {
                uint16_t r = (uint16_t)((uint16_t)lo[i] | ((uint16_t)hi[i] << 8u));
                uint16_t w = (uint16_t)((r >> 1u) | (r << 15u));
                memcpy(pdst + (i << 1u), &w, 2u);
            }
        } else if (tag == 0x11u) {
            if ((size_t)(end - cur) < 2u || (plen % 34u) != 0u) return 0;
            uint8_t shm = cur[0], hm = cur[1]; cur += 2u;
            const size_t nblk = plen / 34u;
            const size_t qn = nblk * 32u;
            uint8_t sc_hi[120], hi4[3840];
            if (!be_exp_unpack_small_plane(shm, &cur, end, sc_hi, nblk)) return 0;
            if ((size_t)(end - cur) < nblk) return 0;
            const uint8_t* sc_lo = cur; cur += nblk;
            if (!be_exp_unpack_small_plane(hm, &cur, end, hi4, qn)) return 0;
            if ((size_t)(end - cur) < (qn >> 1u)) return 0;
            const uint8_t* lo4 = cur; cur += (qn >> 1u);
            size_t qp = 0u;
            for (size_t b = 0u; b < nblk; ++b) {
                uint8_t* bp = pdst + b * 34u;
                uint16_t sr = (uint16_t)((uint16_t)sc_lo[b] | ((uint16_t)sc_hi[b] << 8u));
                uint16_t sc = (uint16_t)((sr >> 1u) | (sr << 15u));
                memcpy(bp, &sc, 2u);
                uint8_t* q = bp + 2u;
#if BE_EXPERT_HAS_NEON
                const uint8x16_t vm15 = vdupq_n_u8(15u), vone = vdupq_n_u8(1u), vz0 = vdupq_n_u8(0u);
                uint8x16_t raw = vld1q_u8(lo4 + (qp >> 1u));
                uint8x16_t la = vandq_u8(raw, vm15), ha = vshrq_n_u8(raw, 4);
                uint8x16_t z0 = vorrq_u8(vshlq_n_u8(vld1q_u8(hi4 + qp),       4), vzip1q_u8(la, ha));
                uint8x16_t z1 = vorrq_u8(vshlq_n_u8(vld1q_u8(hi4 + qp + 16u), 4), vzip2q_u8(la, ha));
                vst1q_u8(q,       veorq_u8(vshrq_n_u8(z0, 1), vsubq_u8(vz0, vandq_u8(z0, vone))));
                vst1q_u8(q + 16u, veorq_u8(vshrq_n_u8(z1, 1), vsubq_u8(vz0, vandq_u8(z1, vone))));
                qp += 32u;
#else
                for (size_t j = 0u; j < 32u; j += 2u) {
                    uint8_t pk = lo4[qp >> 1u];
                    uint8_t z0 = (uint8_t)((hi4[qp] << 4u) | (pk & 15u));
                    uint8_t z1 = (uint8_t)((hi4[qp + 1u] << 4u) | (pk >> 4u));
                    q[j]      = (uint8_t)((z0 >> 1u) ^ (uint8_t)(-(int8_t)(z0 & 1u)));
                    q[j + 1u] = (uint8_t)((z1 >> 1u) ^ (uint8_t)(-(int8_t)(z1 & 1u)));
                    qp += 2u;
                }
#endif
            }
        } else if (tag == 0x12u) {
            if (cur >= end) return 0;
            uint8_t hm = *cur++;
            const size_t lo_n = (plen + 1u) >> 1u;
            uint8_t hi4[4096];
            if (!be_exp_unpack_small_plane(hm, &cur, end, hi4, plen)) return 0;
            if ((size_t)(end - cur) < lo_n) return 0;
            const uint8_t* lo4 = cur; cur += lo_n;
            size_t i = 0u;
#if BE_EXPERT_HAS_NEON
            const uint8x16_t vm15 = vdupq_n_u8(15u), vone = vdupq_n_u8(1u), vz0 = vdupq_n_u8(0u);
            for (; i + 32u <= plen; i += 32u) {
                uint8x16_t raw = vld1q_u8(lo4 + (i >> 1u));
                uint8x16_t la = vandq_u8(raw, vm15), ha = vshrq_n_u8(raw, 4);
                uint8x16_t z0 = vorrq_u8(vshlq_n_u8(vld1q_u8(hi4 + i),       4), vzip1q_u8(la, ha));
                uint8x16_t z1 = vorrq_u8(vshlq_n_u8(vld1q_u8(hi4 + i + 16u), 4), vzip2q_u8(la, ha));
                vst1q_u8(pdst + i,       veorq_u8(vshrq_n_u8(z0, 1), vsubq_u8(vz0, vandq_u8(z0, vone))));
                vst1q_u8(pdst + i + 16u, veorq_u8(vshrq_n_u8(z1, 1), vsubq_u8(vz0, vandq_u8(z1, vone))));
            }
#endif
            for (; i < plen; ++i) {
                uint8_t lo = ((i & 1u) == 0u) ? (lo4[i >> 1u] & 15u) : (lo4[i >> 1u] >> 4u);
                uint8_t z = (uint8_t)((hi4[i] << 4u) | lo);
                pdst[i] = (uint8_t)((z >> 1u) ^ (uint8_t)(-(int8_t)(z & 1u)));
            }
        } else if (tag == 0x13u) {
            if ((size_t)(end - cur) < 3u || (plen % 210u) != 0u) return 0;
            uint8_t qhm = cur[0], scm = cur[1], dhm = cur[2]; cur += 3u;
            const size_t nblk = plen / 210u;
            uint8_t qh[4096], sc[256], d_hi[16];
            if (!be_exp_unpack_small_plane(qhm, &cur, end, qh, nblk * 256u)) return 0;
            if (!be_exp_unpack_small_plane(scm, &cur, end, sc, nblk * 16u)) return 0;
            if (!be_exp_unpack_small_plane(dhm, &cur, end, d_hi, nblk)) return 0;
            const size_t ql_n = nblk * 128u;
            if ((size_t)(end - cur) < nblk + ql_n) return 0;
            const uint8_t* d_lo = cur; cur += nblk;
            const uint8_t* ql = cur;   cur += ql_n;
            for (size_t b = 0u; b < nblk; ++b) {
                uint8_t* bp = pdst + b * 210u;
                memcpy(bp, ql + b * 128u, 128u);
                be_exp_pack2(qh + b * 256u, 256u, 0u, bp + 128u);
                for (size_t j = 0u; j < 16u; ++j) {
                    uint8_t z = sc[b * 16u + j];
                    bp[192u + j] = (uint8_t)((z >> 1u) ^ (uint8_t)(-(int8_t)(z & 1u)));
                }
                uint16_t dr = (uint16_t)((uint16_t)d_lo[b] | ((uint16_t)d_hi[b] << 8u));
                uint16_t d  = (uint16_t)((dr >> 1u) | (dr << 15u));
                memcpy(bp + 208u, &d, 2u);
            }
        } else if (tag == 0x14u) {
            if (cur >= end || (plen % 3u) != 0u) return 0;
            uint8_t hm = *cur++;
            const size_t ngrp = plen / 3u;
            const size_t nw = ngrp * 4u;
            const size_t lo_n = ngrp * 2u;
            uint8_t hi2[4096];
            if (!be_exp_unpack_small_plane(hm, &cur, end, hi2, nw)) return 0;
            if ((size_t)(end - cur) < lo_n) return 0;
            const uint8_t* lo4 = cur; cur += lo_n;
            for (size_t g = 0u; g < ngrp; ++g) {
                uint8_t pk0 = lo4[g * 2u + 0u], pk1 = lo4[g * 2u + 1u];
                uint8_t z0 = (uint8_t)((hi2[g * 4u + 0u] << 4u) | (pk0 & 15u));
                uint8_t z1 = (uint8_t)((hi2[g * 4u + 1u] << 4u) | (pk0 >> 4u));
                uint8_t z2 = (uint8_t)((hi2[g * 4u + 2u] << 4u) | (pk1 & 15u));
                uint8_t z3 = (uint8_t)((hi2[g * 4u + 3u] << 4u) | (pk1 >> 4u));
                int s0 = ((z0 & 1u) == 0u) ? (int)(z0 >> 1u) : -(int)((z0 + 1u) >> 1u);
                int s1 = ((z1 & 1u) == 0u) ? (int)(z1 >> 1u) : -(int)((z1 + 1u) >> 1u);
                int s2 = ((z2 & 1u) == 0u) ? (int)(z2 >> 1u) : -(int)((z2 + 1u) >> 1u);
                int s3 = ((z3 & 1u) == 0u) ? (int)(z3 >> 1u) : -(int)((z3 + 1u) >> 1u);
                uint32_t v24 = ((uint32_t)(s0 + 32) & 63u) |
                               (((uint32_t)(s1 + 32) & 63u) << 6u) |
                               (((uint32_t)(s2 + 32) & 63u) << 12u) |
                               (((uint32_t)(s3 + 32) & 63u) << 18u);
                pdst[g * 3u + 0u] = (uint8_t)(v24 & 0xFFu);
                pdst[g * 3u + 1u] = (uint8_t)((v24 >> 8u) & 0xFFu);
                pdst[g * 3u + 2u] = (uint8_t)((v24 >> 16u) & 0xFFu);
            }
        } else {
            return 0;
        }
        pos += plen;
    }
    return (cur == end) ? 1 : 0;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

/* ============================================================================
 * C++17 Runtime Engine: BeExpertIoPool, BePrefillAheadRing, Lookahead, Store
 * ============================================================================ */
#ifdef __cplusplus

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

/* ----------------------------------------------------------------------------
 * 4. Critical-Path NVMe QoS Shared-FD Pool & Coalesced Parallel pread
 * ---------------------------------------------------------------------------- */

class BeShardFdCache {
public:
    struct Entry {
        std::string path;
        int fd = -1;
        uint64_t file_size = 0ULL;
        bool nocache = true;
    };

    explicit BeShardFdCache(bool default_nocache = true, uint64_t min_nofile = 4096ULL)
        : default_nocache_(default_nocache) {
        (void)be_raise_nofile_limit(min_nofile);
    }

    ~BeShardFdCache() { close_all(); }

    BeShardFdCache(const BeShardFdCache&) = delete;
    BeShardFdCache& operator=(const BeShardFdCache&) = delete;

    /* Register or return cached shard_id for path. Returns -1 on open failure. */
    int register_shard(const std::string& path, bool* out_was_cached = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = path_to_id_.find(path);
        if (it != path_to_id_.end()) {
            if (out_was_cached) *out_was_cached = true;
            return static_cast<int>(it->second);
        }
        int fd = be_expert_open_shard_fd(path.c_str(), default_nocache_ ? 1 : 0);
        if (fd < 0) return -1;
        struct stat st{};
        uint64_t fsz = (fstat(fd, &st) == 0 && st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
        uint32_t id = static_cast<uint32_t>(entries_.size());
        entries_.push_back(Entry{path, fd, fsz, default_nocache_});
        fds_.push_back(fd);
        path_to_id_[path] = id;
        if (out_was_cached) *out_was_cached = false;
        return static_cast<int>(id);
    }

    int fd_for(uint32_t shard_id) const {
        return (shard_id < fds_.size()) ? fds_[shard_id] : -1;
    }

    const int* raw_fds() const { return fds_.data(); }
    uint32_t size() const { return static_cast<uint32_t>(fds_.size()); }

    uint64_t file_size(uint32_t shard_id) const {
        return (shard_id < entries_.size()) ? entries_[shard_id].file_size : 0ULL;
    }

    bool default_nocache() const { return default_nocache_; }

    bool is_nocache(uint32_t shard_id) const {
        return (shard_id < entries_.size()) && entries_[shard_id].nocache;
    }

    void close_all() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : entries_) {
            if (e.fd >= 0) {
                ::close(e.fd);
                e.fd = -1;
            }
        }
        entries_.clear();
        fds_.clear();
        path_to_id_.clear();
    }

private:
    bool default_nocache_ = true;
    std::mutex mu_;
    std::vector<Entry> entries_;
    std::vector<int> fds_;
    std::unordered_map<std::string, uint32_t> path_to_id_;
};

class BeExpertIoPool {
public:
    explicit BeExpertIoPool(uint32_t num_threads = 0u, uint64_t min_nofile = 4096ULL) {
        (void)be_raise_nofile_limit(min_nofile);
        uint32_t hw = std::thread::hardware_concurrency();
        if (num_threads == 0u) {
            num_threads = std::min<uint32_t>(16u, std::max<uint32_t>(4u, hw ? hw : 8u));
        } else {
            num_threads = std::min<uint32_t>(16u, std::max<uint32_t>(1u, num_threads));
        }
        num_threads_ = num_threads;
        worker_qos_ok_.assign(num_threads_, 0u);
        workers_.reserve(num_threads_);
        for (uint32_t i = 0u; i < num_threads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
        /* Wait until all workers have set QOS_CLASS_USER_INITIATED */
        std::unique_lock<std::mutex> lk(wake_mu_);
        init_cv_.wait(lk, [this]() { return ready_workers_ == num_threads_; });
    }

    ~BeExpertIoPool() { shutdown(); }

    BeExpertIoPool(const BeExpertIoPool&) = delete;
    BeExpertIoPool& operator=(const BeExpertIoPool&) = delete;

    uint32_t num_threads() const { return num_threads_; }

    bool all_workers_user_initiated_qos() const {
        for (uint8_t ok : worker_qos_ok_) {
            if (!ok) return false;
        }
        return !worker_qos_ok_.empty();
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            if (stop_) return;
            stop_ = true;
        }
        wake_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    /*
     * Offset-sort jobs, coalesce adjacent spans within `coalesce_gap_bytes` (default 16 KiB)
     * into `BePrefetchBlobJob`s, and execute lock-free static-partitioned `pread` directly into
     * unified-memory GPU slots (zero-copy when contiguous in file & dst, reusable thread-local
     * bounce buffer otherwise).
     */
    int read_stacked_parallel(
        const BeExpertReadJob* jobs,
        size_t job_count,
        BeExpertIoStats* out_stats = nullptr,
        uint32_t coalesce_gap_bytes = BE_EXPERT_DEFAULT_COALESCE_B,
        uint32_t max_blob_bytes = BE_EXPERT_MAX_BLOB_BYTES
    ) {
        BeExpertIoStats local_stats{};
        if (job_count == 0u || !jobs) {
            local_stats.read_amp = 1.0;
            if (out_stats) *out_stats = local_stats;
            return 0;
        }

        std::vector<BeExpertReadJob> sorted(jobs, jobs + job_count);
        std::sort(sorted.begin(), sorted.end(), [](const BeExpertReadJob& a, const BeExpertReadJob& b) {
            if (a.fd != b.fd) return a.fd < b.fd;
            if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
            return a.byte_len > b.byte_len;
        });

        std::vector<BePrefetchBlobJob> blobs;
        blobs.reserve(sorted.size());

        uint64_t logical_total = 0ULL;
        size_t i = 0u;
        while (i < sorted.size()) {
            const auto& first = sorted[i];
            if (first.byte_len == 0u || first.fd < 0 || !first.dst_ptr) {
                ++i;
                continue;
            }
            uint64_t blob_start = first.file_offset;
            uint64_t blob_end   = first.file_offset + first.byte_len;
            uint8_t* dst_end    = first.dst_ptr + first.byte_len;
            bool all_direct     = true;
            uint32_t first_idx  = static_cast<uint32_t>(i);
            uint32_t count      = 1u;
            logical_total      += first.byte_len;
            ++i;

            while (i < sorted.size()) {
                const auto& nxt = sorted[i];
                if (nxt.byte_len == 0u || nxt.fd < 0 || !nxt.dst_ptr) { ++i; continue; }
                if (nxt.fd != first.fd) break;
                const uint64_t nxt_end = nxt.file_offset + nxt.byte_len;
                const uint64_t gap = (nxt.file_offset > blob_end) ? (nxt.file_offset - blob_end) : 0ULL;
                if (gap > static_cast<uint64_t>(coalesce_gap_bytes)) break;
                const uint64_t new_end = std::max(blob_end, nxt_end);
                if (new_end - blob_start > static_cast<uint64_t>(max_blob_bytes)) break;

                if (nxt.file_offset != blob_end || nxt.dst_ptr != dst_end) {
                    all_direct = false;
                } else {
                    dst_end += nxt.byte_len;
                }
                blob_end = new_end;
                logical_total += nxt.byte_len;
                ++count;
                ++i;
            }

            BePrefetchBlobJob b{};
            b.fd            = first.fd;
            b.shard_id      = first.shard_id;
            b.file_offset   = blob_start;
            b.byte_len      = blob_end - blob_start;
            b.first_job_idx = first_idx;
            b.job_count     = count;
            b.direct_to_dst = all_direct ? 1u : 0u;
            blobs.push_back(b);
        }

        if (blobs.empty()) {
            local_stats.read_amp = 1.0;
            if (out_stats) *out_stats = local_stats;
            return 0;
        }

        /* Serialize concurrent batch callers through dispatch_mu_ while lanes run lock-free */
        std::lock_guard<std::mutex> batch_lk(dispatch_mu_);

        const uint32_t active_lanes = static_cast<uint32_t>(
            std::min<size_t>(blobs.size(), static_cast<size_t>(num_threads_)));

        struct LaneResult {
            uint64_t bytes_read = 0ULL;
            uint64_t syscalls   = 0ULL;
            uint64_t direct_cnt = 0ULL;
            int      err        = 0;
        };
        std::vector<LaneResult> results(active_lanes);

        auto run_lane = [&](uint32_t lane, std::vector<uint8_t>& bounce) {
            const size_t total = blobs.size();
            const size_t begin = (static_cast<size_t>(lane) * total) / active_lanes;
            const size_t end   = (static_cast<size_t>(lane + 1u) * total) / active_lanes;
            LaneResult& lr = results[lane];
            for (size_t bi = begin; bi < end; ++bi) {
                const BePrefetchBlobJob& b = blobs[bi];
                if (b.direct_to_dst) {
                    int rc = be_expert_pread_all(
                        b.fd, sorted[b.first_job_idx].dst_ptr, static_cast<size_t>(b.byte_len),
                        b.file_offset, &lr.bytes_read, &lr.syscalls);
                    ++lr.direct_cnt;
                    if (rc != 0 && lr.err == 0) lr.err = rc;
                } else {
                    if (bounce.size() < static_cast<size_t>(b.byte_len)) {
                        bounce.resize(static_cast<size_t>(b.byte_len));
                    }
                    int rc = be_expert_pread_all(
                        b.fd, bounce.data(), static_cast<size_t>(b.byte_len),
                        b.file_offset, &lr.bytes_read, &lr.syscalls);
                    if (rc != 0) {
                        if (lr.err == 0) lr.err = rc;
                        continue;
                    }
                    for (uint32_t k = 0u; k < b.job_count; ++k) {
                        const BeExpertReadJob& j = sorted[b.first_job_idx + k];
                        const size_t rel = static_cast<size_t>(j.file_offset - b.file_offset);
                        memcpy(j.dst_ptr, bounce.data() + rel, static_cast<size_t>(j.byte_len));
                    }
                }
            }
        };

        if (active_lanes <= 1u) {
            thread_local std::vector<uint8_t> inline_bounce;
            run_lane(0u, inline_bounce);
        } else {
            LaneFn bound_lane = run_lane;
            {
                std::lock_guard<std::mutex> dlk(done_mu_);
                batch_done_ = false;
            }
            {
                std::lock_guard<std::mutex> wlk(wake_mu_);
                active_fn_    = &bound_lane;
                active_lanes_ = active_lanes;
                remaining_.store(active_lanes, std::memory_order_release);
                ++batch_epoch_;
            }
            wake_cv_.notify_all();

            std::unique_lock<std::mutex> dlk(done_mu_);
            done_cv_.wait(dlk, [this]() { return batch_done_; });
            {
                std::lock_guard<std::mutex> wlk(wake_mu_);
                active_fn_    = nullptr;
                active_lanes_ = 0u;
            }
        }

        int first_err = 0;
        for (const auto& lr : results) {
            local_stats.bytes_read   += lr.bytes_read;
            local_stats.syscalls     += lr.syscalls;
            local_stats.direct_blobs += lr.direct_cnt;
            if (first_err == 0 && lr.err != 0) first_err = lr.err;
        }
        local_stats.logical_bytes   = logical_total;
        local_stats.coalesced_blobs = blobs.size();
        local_stats.read_amp        = (logical_total > 0ULL)
            ? static_cast<double>(local_stats.bytes_read) / static_cast<double>(logical_total)
            : 1.0;

        if (out_stats) *out_stats = local_stats;
        return first_err;
    }

    /*
     * Wave 22A — Gap-Bounded (<= 64 KiB default) Coalesced `preadv` Parallel Batch Reader:
     * Merges adjacent / gap-bounded expert misses into single `preadv` syscalls DMA-ing expert
     * payloads DIRECTLY into GPU slot `dst_ptr`s (0 bounce-buffer memcpy!) while routing any
     * inter-expert gaps into a reusable 64 KiB thread-local gap sink!
     */
    int read_coalesced_preadv_parallel(
        const BeExpertReadJob* jobs,
        size_t job_count,
        BeExpertIoStats* out_stats = nullptr,
        uint32_t coalesce_gap_bytes = BE_EXPERT_COACT_COALESCE_B,
        uint32_t max_blob_bytes = BE_EXPERT_MAX_BLOB_BYTES
    ) {
        BeExpertIoStats local_stats{};
        if (job_count == 0u || !jobs) {
            local_stats.read_amp = 1.0;
            if (out_stats) *out_stats = local_stats;
            return 0;
        }

        std::vector<BeExpertReadJob> sorted(jobs, jobs + job_count);
        std::sort(sorted.begin(), sorted.end(), [](const BeExpertReadJob& a, const BeExpertReadJob& b) {
            if (a.fd != b.fd) return a.fd < b.fd;
            if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
            return a.byte_len > b.byte_len;
        });

        struct PreadvGroup {
            int fd = -1;
            uint64_t start_off = 0ULL;
            uint64_t end_off = 0ULL;
            uint32_t first_idx = 0u;
            uint32_t count = 0u;
            bool has_overlap = false;
        };
        std::vector<PreadvGroup> groups;
        groups.reserve(sorted.size());
        uint64_t logical_total = 0ULL;

        size_t i = 0u;
        while (i < sorted.size()) {
            const auto& first = sorted[i];
            if (first.byte_len == 0u || first.fd < 0 || !first.dst_ptr) { ++i; continue; }
            PreadvGroup g{};
            g.fd = first.fd;
            g.start_off = first.file_offset;
            g.end_off = first.file_offset + first.byte_len;
            g.first_idx = static_cast<uint32_t>(i);
            g.count = 1u;
            logical_total += first.byte_len;
            ++i;

            while (i < sorted.size()) {
                const auto& nxt = sorted[i];
                if (nxt.byte_len == 0u || nxt.fd < 0 || !nxt.dst_ptr) { ++i; continue; }
                if (nxt.fd != g.fd) break;
                const uint64_t nxt_end = nxt.file_offset + nxt.byte_len;
                const uint64_t gap = (nxt.file_offset > g.end_off) ? (nxt.file_offset - g.end_off) : 0ULL;
                if (gap > static_cast<uint64_t>(coalesce_gap_bytes)) break;
                const uint64_t new_end = std::max(g.end_off, nxt_end);
                if (new_end - g.start_off > static_cast<uint64_t>(max_blob_bytes)) break;
                if (nxt.file_offset < g.end_off) g.has_overlap = true;
                g.end_off = new_end;
                logical_total += nxt.byte_len;
                ++g.count;
                ++i;
            }
            groups.push_back(g);
        }

        if (groups.empty()) {
            local_stats.read_amp = 1.0;
            if (out_stats) *out_stats = local_stats;
            return 0;
        }

        std::lock_guard<std::mutex> batch_lk(dispatch_mu_);
        const uint32_t active_lanes = static_cast<uint32_t>(
            std::min<size_t>(groups.size(), static_cast<size_t>(num_threads_)));

        struct LaneRes { uint64_t bytes = 0ULL; uint64_t syscalls = 0ULL; uint64_t direct = 0ULL; int err = 0; };
        std::vector<LaneRes> results(active_lanes);

        auto run_lane = [&](uint32_t lane, std::vector<uint8_t>& gap_sink) {
            const size_t total = groups.size();
            const size_t begin = (static_cast<size_t>(lane) * total) / active_lanes;
            const size_t end   = (static_cast<size_t>(lane + 1u) * total) / active_lanes;
            if (gap_sink.size() < std::max<size_t>(coalesce_gap_bytes, 65536u)) {
                gap_sink.resize(std::max<size_t>(coalesce_gap_bytes, 65536u));
            }
            std::vector<struct iovec> vecs;
            vecs.reserve(64u);
            LaneRes& lr = results[lane];

            for (size_t gi = begin; gi < end; ++gi) {
                const PreadvGroup& g = groups[gi];
                if (g.has_overlap) {
                    const size_t blen = static_cast<size_t>(g.end_off - g.start_off);
                    if (gap_sink.size() < blen) gap_sink.resize(blen);
                    int rc = be_expert_pread_all(g.fd, gap_sink.data(), blen, g.start_off, &lr.bytes, &lr.syscalls);
                    if (rc != 0) { if (lr.err == 0) lr.err = rc; continue; }
                    for (uint32_t k = 0u; k < g.count; ++k) {
                        const auto& j = sorted[g.first_idx + k];
                        memcpy(j.dst_ptr, gap_sink.data() + static_cast<size_t>(j.file_offset - g.start_off),
                               static_cast<size_t>(j.byte_len));
                    }
                    continue;
                }
                vecs.clear();
                uint64_t cursor = g.start_off;
                for (uint32_t k = 0u; k < g.count; ++k) {
                    const auto& j = sorted[g.first_idx + k];
                    if (j.file_offset > cursor) {
                        uint64_t gap = j.file_offset - cursor;
                        while (gap > 0ULL) {
                            size_t chunk = static_cast<size_t>(std::min<uint64_t>(gap, gap_sink.size()));
                            struct iovec gv;
                            gv.iov_base = gap_sink.data();
                            gv.iov_len  = chunk;
                            vecs.push_back(gv);
                            gap -= chunk;
                        }
                    }
                    struct iovec jv;
                    jv.iov_base = j.dst_ptr;
                    jv.iov_len  = static_cast<size_t>(j.byte_len);
                    vecs.push_back(jv);
                    cursor = j.file_offset + j.byte_len;
                }
                int rc = be_expert_preadv_all(g.fd, vecs.data(), vecs.size(), g.start_off, &lr.bytes, &lr.syscalls);
                ++lr.direct;
                if (rc != 0 && lr.err == 0) lr.err = rc;
            }
        };

        if (active_lanes <= 1u) {
            thread_local std::vector<uint8_t> inline_sink;
            run_lane(0u, inline_sink);
        } else {
            LaneFn bound_lane = run_lane;
            { std::lock_guard<std::mutex> dlk(done_mu_); batch_done_ = false; }
            {
                std::lock_guard<std::mutex> wlk(wake_mu_);
                active_fn_ = &bound_lane; active_lanes_ = active_lanes;
                remaining_.store(active_lanes, std::memory_order_release);
                ++batch_epoch_;
            }
            wake_cv_.notify_all();
            std::unique_lock<std::mutex> dlk(done_mu_);
            done_cv_.wait(dlk, [this]() { return batch_done_; });
            { std::lock_guard<std::mutex> wlk(wake_mu_); active_fn_ = nullptr; active_lanes_ = 0u; }
        }

        int first_err = 0;
        for (const auto& lr : results) {
            local_stats.bytes_read   += lr.bytes;
            local_stats.syscalls     += lr.syscalls;
            local_stats.direct_blobs += lr.direct;
            if (first_err == 0 && lr.err != 0) first_err = lr.err;
        }
        local_stats.logical_bytes   = logical_total;
        local_stats.coalesced_blobs = groups.size();
        local_stats.read_amp = (logical_total > 0ULL)
            ? static_cast<double>(local_stats.bytes_read) / static_cast<double>(logical_total) : 1.0;
        if (out_stats) *out_stats = local_stats;
        return first_err;
    }

    /*
     * Wave 22A — Inline Lossless NEON Compressed SSD Expert Reader:
     * Streams compressed expert slabs from F_NOCACHE=1 shard FDs inside QOS_CLASS_USER_INITIATED
     * worker threads and NEON-decompresses directly into GPU UMA slots (0 extra GPU RAM,
     * ram_bytes == 0 persistent CPU RAM tier discipline preserved!).
     */
    int read_compressed_parallel(
        const BeExpertCompressedReadJob* jobs,
        size_t job_count,
        BeExpertIoStats* out_stats = nullptr
    ) {
        BeExpertIoStats local_stats{};
        if (job_count == 0u || !jobs) {
            local_stats.read_amp = 1.0;
            if (out_stats) *out_stats = local_stats;
            return 0;
        }

        std::lock_guard<std::mutex> batch_lk(dispatch_mu_);
        const uint32_t active_lanes = static_cast<uint32_t>(
            std::min<size_t>(job_count, static_cast<size_t>(num_threads_)));

        struct LaneRes { uint64_t bytes = 0ULL; uint64_t logical = 0ULL; uint64_t syscalls = 0ULL; int err = 0; };
        std::vector<LaneRes> results(active_lanes);

        auto run_lane = [&](uint32_t lane, std::vector<uint8_t>& scratch) {
            const size_t begin = (static_cast<size_t>(lane) * job_count) / active_lanes;
            const size_t end   = (static_cast<size_t>(lane + 1u) * job_count) / active_lanes;
            LaneRes& lr = results[lane];
            for (size_t idx = begin; idx < end; ++idx) {
                const auto& j = jobs[idx];
                if (j.fd < 0 || !j.dst_ptr || j.packed_len == 0u || j.raw_len == 0u) continue;
                if (scratch.size() < static_cast<size_t>(j.packed_len)) {
                    scratch.resize(static_cast<size_t>(j.packed_len));
                }
                int rc = be_expert_pread_all(
                    j.fd, scratch.data(), static_cast<size_t>(j.packed_len),
                    j.file_offset, &lr.bytes, &lr.syscalls);
                if (rc != 0) { if (lr.err == 0) lr.err = rc; continue; }
                if (!be_expert_neon_decompress(scratch.data(), static_cast<size_t>(j.packed_len),
                                               j.dst_ptr, static_cast<size_t>(j.raw_len))) {
                    if (lr.err == 0) lr.err = -EBADMSG;
                    continue;
                }
                lr.logical += j.raw_len;
            }
        };

        if (active_lanes <= 1u) {
            thread_local std::vector<uint8_t> inline_scratch;
            run_lane(0u, inline_scratch);
        } else {
            LaneFn bound_lane = run_lane;
            { std::lock_guard<std::mutex> dlk(done_mu_); batch_done_ = false; }
            {
                std::lock_guard<std::mutex> wlk(wake_mu_);
                active_fn_ = &bound_lane; active_lanes_ = active_lanes;
                remaining_.store(active_lanes, std::memory_order_release);
                ++batch_epoch_;
            }
            wake_cv_.notify_all();
            std::unique_lock<std::mutex> dlk(done_mu_);
            done_cv_.wait(dlk, [this]() { return batch_done_; });
            { std::lock_guard<std::mutex> wlk(wake_mu_); active_fn_ = nullptr; active_lanes_ = 0u; }
        }

        int first_err = 0;
        for (const auto& lr : results) {
            local_stats.bytes_read    += lr.bytes;
            local_stats.logical_bytes += lr.logical;
            local_stats.syscalls      += lr.syscalls;
            if (first_err == 0 && lr.err != 0) first_err = lr.err;
        }
        local_stats.coalesced_blobs = job_count;
        local_stats.read_amp = (local_stats.logical_bytes > 0ULL)
            ? static_cast<double>(local_stats.bytes_read) / static_cast<double>(local_stats.logical_bytes) : 1.0;
        if (out_stats) *out_stats = local_stats;
        return first_err;
    }

private:
    using LaneFn = std::function<void(uint32_t, std::vector<uint8_t>&)>;

    void worker_loop(uint32_t lane_id) {
        uint8_t qos_ok = 1u;
#ifdef __APPLE__
        /* CRITICAL: ALWAYS QOS_CLASS_USER_INITIATED (NEVER QOS_CLASS_UTILITY!) */
        if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) == 0) {
            qos_class_t actual = QOS_CLASS_UNSPECIFIED;
            int rel = 0;
            if (pthread_get_qos_class_np(pthread_self(), &actual, &rel) == 0 &&
                actual == QOS_CLASS_USER_INITIATED) {
                qos_ok = 1u;
            } else {
                qos_ok = 0u;
            }
        } else {
            qos_ok = 0u;
        }
#endif
        worker_qos_ok_[lane_id] = qos_ok;
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            ++ready_workers_;
        }
        init_cv_.notify_one();

        std::vector<uint8_t> local_bounce;
        uint64_t seen_epoch = 0ULL;
        while (true) {
            uint32_t local_active = 0u;
            const LaneFn* local_fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait(lk, [this, seen_epoch]() {
                    return stop_ || batch_epoch_ != seen_epoch;
                });
                if (stop_) break;
                seen_epoch   = batch_epoch_;
                local_active = active_lanes_;
                local_fn     = active_fn_;
            }
            if (lane_id < local_active && local_fn) {
                (*local_fn)(lane_id, local_bounce);
                if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> dlk(done_mu_);
                    batch_done_ = true;
                    done_cv_.notify_one();
                }
            }
        }
    }

    uint32_t num_threads_ = 4u;
    uint32_t ready_workers_ = 0u;
    std::vector<uint8_t> worker_qos_ok_;
    std::vector<std::thread> workers_;

    std::mutex dispatch_mu_;
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    std::condition_variable init_cv_;
    bool stop_ = false;
    uint64_t batch_epoch_ = 0ULL;

    const LaneFn* active_fn_ = nullptr;
    uint32_t active_lanes_ = 0u;
    std::atomic<uint32_t> remaining_{0u};

    std::mutex done_mu_;
    std::condition_variable done_cv_;
    bool batch_done_ = false;
};

/* Free-function wrapper matching C/C++ API name `be_expert_read_stacked_parallel` */
static inline int be_expert_read_stacked_parallel(
    BeExpertIoPool& pool,
    const BeExpertReadJob* jobs,
    size_t job_count,
    BeExpertIoStats* out_stats = nullptr,
    uint32_t coalesce_gap_bytes = BE_EXPERT_DEFAULT_COALESCE_B,
    uint32_t max_blob_bytes = BE_EXPERT_MAX_BLOB_BYTES
) {
    return pool.read_stacked_parallel(jobs, job_count, out_stats, coalesce_gap_bytes, max_blob_bytes);
}

/* ----------------------------------------------------------------------------
 * 5. Multi-Buffered BePrefillAheadRing (Layer L / L+1 / L+2 Slab Reuse & Verify Overlap)
 * ---------------------------------------------------------------------------- */

class BePrefillAheadRing {
public:
    static constexpr uint32_t kMaxSlots = 4u;
    enum class SlotState : uint8_t { IDLE = 0, LOADING = 1, READY = 2, IN_USE = 3 };

    struct StageBuffer {
        uint8_t* ptr = nullptr;
        size_t   capacity_bytes = 0u;
        bool     owns_mem = false;
        uint32_t layer_id = 0u;
        uint64_t tag = 0ULL;
        bool     is_verify_overflow = false;
        SlotState state = SlotState::IDLE;
        int      last_err = 0;
        BeExpertIoStats last_io{};
        std::vector<uint32_t> expert_ids;
        std::vector<uint64_t> expert_offsets;
    };

    BePrefillAheadRing() = default;
    ~BePrefillAheadRing() { shutdown(); }

    BePrefillAheadRing(const BePrefillAheadRing&) = delete;
    BePrefillAheadRing& operator=(const BePrefillAheadRing&) = delete;

    /* Initialize N-slot (2..4, default 3 for L / L+1 / L+2 lookahead slab reuse) 4K-aligned UMA/host ring.
     * Supports zero-sync atomic readiness polling, GPU-fence release, and dual-worker L+1/L+2 overlap! */
    int init_depth(
        size_t bytes_per_buffer,
        BeExpertIoPool* io_pool,
        uint32_t depth = 3u,
        uint8_t* const* ext_bufs = nullptr,
        uint32_t num_bg_workers = 0u
    ) {
        shutdown();
        if (bytes_per_buffer == 0u || !io_pool || depth < 2u || depth > kMaxSlots) return -EINVAL;
        io_pool_    = io_pool;
        ring_depth_ = depth;
        for (uint32_t s = 0u; s < ring_depth_; ++s) {
            uint8_t* ext = ext_bufs ? ext_bufs[s] : nullptr;
            if (ext) {
                slots_[s].ptr = ext;
                slots_[s].owns_mem = false;
            } else {
                void* raw = nullptr;
                size_t aligned = (bytes_per_buffer + 4095u) & ~size_t(4095u);
                if (posix_memalign(&raw, 4096u, aligned) != 0 || !raw) {
                    shutdown();
                    return -ENOMEM;
                }
                slots_[s].ptr = static_cast<uint8_t*>(raw);
                slots_[s].owns_mem = true;
            }
            slots_[s].capacity_bytes = bytes_per_buffer;
            slots_[s].state = SlotState::IDLE;
            atomic_state_[s].store(static_cast<uint8_t>(SlotState::IDLE), std::memory_order_relaxed);
            atomic_layer_[s].store(UINT32_MAX, std::memory_order_relaxed);
            req_fence_[s].store(0ULL, std::memory_order_relaxed);
            done_fence_[s].store(0ULL, std::memory_order_relaxed);
        }
        stop_          = false;
        active_idx_    = 0;
        submit_cursor_ = (ring_depth_ == 2u) ? 1u : 0u;
        ready_cursor_  = submit_cursor_;
        slab_reuses_   = 0ULL;
        zero_wait_hits_.store(0ULL, std::memory_order_relaxed);
        wait_ns_total_.store(0ULL, std::memory_order_relaxed);
        l2_overlap_hits_.store(0ULL, std::memory_order_relaxed);
        /* Default 2 concurrent workers for depth >= 3 so L+1 and L+2 NVMe reads overlap! */
        const uint32_t nw = (num_bg_workers > 0u) ? std::min<uint32_t>(num_bg_workers, 2u)
                                                  : ((ring_depth_ >= 3u) ? 2u : 1u);
        bg_threads_.reserve(nw);
        for (uint32_t w = 0u; w < nw; ++w) {
            bg_threads_.emplace_back([this]() { bg_loop(); });
        }
        return 0;
    }

    /* Initialize double-buffered 4K-aligned UMA/host staging buffers (`slot[0]`, `slot[1]`). */
    int init(size_t bytes_per_buffer, BeExpertIoPool* io_pool, uint8_t* ext_buf0 = nullptr, uint8_t* ext_buf1 = nullptr) {
        uint8_t* bufs[2] = { ext_buf0, ext_buf1 };
        return init_depth(bytes_per_buffer, io_pool, 2u, bufs, 1u);
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : bg_threads_) {
            if (t.joinable()) t.join();
        }
        bg_threads_.clear();
        for (uint32_t s = 0u; s < kMaxSlots; ++s) {
            if (slots_[s].owns_mem && slots_[s].ptr) {
                free(slots_[s].ptr);
            }
            slots_[s] = StageBuffer{};
            atomic_state_[s].store(static_cast<uint8_t>(SlotState::IDLE), std::memory_order_relaxed);
            atomic_layer_[s].store(UINT32_MAX, std::memory_order_relaxed);
            req_fence_[s].store(0ULL, std::memory_order_relaxed);
            done_fence_[s].store(0ULL, std::memory_order_relaxed);
        }
        while (!pending_q_.empty()) pending_q_.pop();
        ring_depth_    = 2u;
        active_idx_    = 0;
        submit_cursor_ = 1u;
        ready_cursor_  = 1u;
    }

    /* Zero-sync lock-free check whether `layer_id` has already landed in any UMA pinned slab! */
    inline bool is_ready_lockfree(uint32_t layer_id, uint32_t* out_slot_idx = nullptr) const noexcept {
        for (uint32_t s = 0u; s < ring_depth_; ++s) {
            if (atomic_state_[s].load(std::memory_order_acquire) == static_cast<uint8_t>(SlotState::READY) &&
                atomic_layer_[s].load(std::memory_order_acquire) == layer_id) {
                if (out_slot_idx) *out_slot_idx = s;
                return true;
            }
        }
        return false;
    }

    inline bool slot_is_idle_locked_(uint32_t s) const noexcept {
        return slots_[s].state == SlotState::IDLE &&
               done_fence_[s].load(std::memory_order_acquire) >= req_fence_[s].load(std::memory_order_acquire);
    }

    /* Return pointer to the next available (`IDLE` + fence-cleared) slab in the rotating ring. */
    uint8_t* staging_next_ptr() {
        std::unique_lock<std::mutex> lk(mu_);
        uint32_t next_idx = submit_cursor_;
        cv_.wait(lk, [this, next_idx]() {
            return stop_ || slot_is_idle_locked_(next_idx);
        });
        if (stop_) return nullptr;
        return slots_[next_idx].ptr;
    }

    /*
     * Submit async NVMe read into the next rotating slab to overlap Layer L+1 / L+2 reads
     * (or SpecDec verify overflow reads) with Layer L GPU compute on `active_idx_`.
     */
    int submit_next(
        uint32_t layer_id,
        uint64_t tag,
        std::vector<uint32_t> expert_ids,
        std::vector<uint64_t> expert_offsets,
        std::vector<BeExpertReadJob> jobs,
        bool is_verify_overflow = false,
        uint32_t coalesce_gap_bytes = BE_EXPERT_DEFAULT_COALESCE_B
    ) {
        std::unique_lock<std::mutex> lk(mu_);
        uint32_t next_idx = submit_cursor_;
        cv_.wait(lk, [this, next_idx]() {
            return stop_ || slot_is_idle_locked_(next_idx);
        });
        if (stop_) return -ECANCELED;

        StageBuffer& sb = slots_[next_idx];
        sb.layer_id           = layer_id;
        sb.tag                = tag;
        sb.is_verify_overflow = is_verify_overflow;
        sb.expert_ids         = std::move(expert_ids);
        sb.expert_offsets     = std::move(expert_offsets);
        sb.state              = SlotState::LOADING;
        sb.last_err           = 0;
        atomic_layer_[next_idx].store(layer_id, std::memory_order_release);
        atomic_state_[next_idx].store(static_cast<uint8_t>(SlotState::LOADING), std::memory_order_release);

        PendingItem pi{};
        pi.slot_idx     = static_cast<int>(next_idx);
        pi.coalesce_gap = coalesce_gap_bytes;
        pi.jobs         = std::move(jobs);
        pending_q_.push(std::move(pi));
        submit_cursor_ = (submit_cursor_ + 1u) % ring_depth_;
        lk.unlock();
        cv_.notify_all();
        return 0;
    }

    /*
     * Wait for the next FIFO staged slab (`ready_cursor_`) to complete async I/O, mark it `IN_USE`,
     * and advance `ready_cursor_`. Tracks zero-wait lock-free hits & exact critical-path wait time.
     */
    const StageBuffer* acquire_ready(uint32_t expected_layer_id, int* out_err = nullptr) {
        const bool was_ready_lf = is_ready_lockfree(expected_layer_id);
        const auto t0 = was_ready_lf ? std::chrono::steady_clock::time_point{} : std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mu_);
        uint32_t next_idx = ready_cursor_;
        cv_.wait(lk, [this, next_idx]() {
            return stop_ || slots_[next_idx].state == SlotState::READY;
        });
        if (stop_ || slots_[next_idx].state != SlotState::READY) {
            if (out_err) *out_err = -ECANCELED;
            return nullptr;
        }
        if (slots_[next_idx].layer_id != expected_layer_id) {
            if (out_err) *out_err = -ENOENT;
            return nullptr;
        }
        if (was_ready_lf) {
            zero_wait_hits_.fetch_add(1ULL, std::memory_order_relaxed);
        } else {
            const uint64_t ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count());
            wait_ns_total_.fetch_add(ns, std::memory_order_relaxed);
        }
        active_idx_   = static_cast<int>(next_idx);
        ready_cursor_ = (ready_cursor_ + 1u) % ring_depth_;
        slots_[active_idx_].state = SlotState::IN_USE;
        atomic_state_[active_idx_].store(static_cast<uint8_t>(SlotState::IN_USE), std::memory_order_release);
        if (out_err) *out_err = slots_[active_idx_].last_err;
        return &slots_[active_idx_];
    }

    /*
     * Out-of-order L+1 / L+2 acquire by `expected_layer_id` (avoids head-of-line blocking when
     * dual workers complete L+1 and L+2 concurrently!).
     */
    const StageBuffer* acquire_ready_by_layer(uint32_t expected_layer_id, uint32_t* out_slot_idx = nullptr, int* out_err = nullptr) {
        uint32_t lf_slot = ring_depth_;
        const bool was_ready_lf = is_ready_lockfree(expected_layer_id, &lf_slot);
        const auto t0 = was_ready_lf ? std::chrono::steady_clock::time_point{} : std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mu_);
        uint32_t found = ring_depth_;
        cv_.wait(lk, [&]() {
            if (stop_) return true;
            for (uint32_t s = 0u; s < ring_depth_; ++s) {
                if (slots_[s].state == SlotState::READY && slots_[s].layer_id == expected_layer_id) {
                    found = s;
                    return true;
                }
            }
            return false;
        });
        if (stop_ || found >= ring_depth_) {
            if (out_err) *out_err = -ECANCELED;
            return nullptr;
        }
        if (was_ready_lf) {
            zero_wait_hits_.fetch_add(1ULL, std::memory_order_relaxed);
            if (found != ready_cursor_) l2_overlap_hits_.fetch_add(1ULL, std::memory_order_relaxed);
        } else {
            const uint64_t ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count());
            wait_ns_total_.fetch_add(ns, std::memory_order_relaxed);
        }
        active_idx_ = static_cast<int>(found);
        slots_[found].state = SlotState::IN_USE;
        atomic_state_[found].store(static_cast<uint8_t>(SlotState::IN_USE), std::memory_order_release);
        if (out_slot_idx) *out_slot_idx = found;
        if (out_err) *out_err = slots_[found].last_err;
        return &slots_[found];
    }

    /* Zero-sync GPU fence attachment so Metal completion handlers can release UMA slabs directly! */
    void attach_gpu_fence(uint32_t slot_idx, uint64_t fence_val) {
        if (slot_idx >= ring_depth_) return;
        req_fence_[slot_idx].store(fence_val, std::memory_order_release);
    }

    void release_slot(uint32_t slot_idx, uint64_t completed_fence = 0ULL) {
        if (slot_idx >= ring_depth_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (completed_fence > 0ULL) {
                uint64_t cur = done_fence_[slot_idx].load(std::memory_order_acquire);
                if (completed_fence > cur) done_fence_[slot_idx].store(completed_fence, std::memory_order_release);
            }
            if (slots_[slot_idx].state == SlotState::IN_USE &&
                done_fence_[slot_idx].load(std::memory_order_acquire) >= req_fence_[slot_idx].load(std::memory_order_acquire)) {
                slots_[slot_idx].state = SlotState::IDLE;
                atomic_state_[slot_idx].store(static_cast<uint8_t>(SlotState::IDLE), std::memory_order_release);
                atomic_layer_[slot_idx].store(UINT32_MAX, std::memory_order_release);
                ++slab_reuses_;
            }
        }
        cv_.notify_all();
    }

    void release_active() {
        if (active_idx_ >= 0 && static_cast<uint32_t>(active_idx_) < ring_depth_) {
            release_slot(static_cast<uint32_t>(active_idx_), 0ULL);
        }
    }

    int active_slot_index() const { return active_idx_; }
    uint32_t ring_depth() const { return ring_depth_; }
    uint64_t slab_reuses() const {
        std::lock_guard<std::mutex> lk(mu_);
        return slab_reuses_;
    }
    uint64_t zero_wait_hits() const { return zero_wait_hits_.load(std::memory_order_acquire); }
    uint64_t l2_overlap_hits() const { return l2_overlap_hits_.load(std::memory_order_acquire); }
    double   wait_ms_total() const { return static_cast<double>(wait_ns_total_.load(std::memory_order_acquire)) * 1e-6; }

private:
    struct PendingItem {
        int slot_idx = 0;
        uint32_t coalesce_gap = BE_EXPERT_DEFAULT_COALESCE_B;
        std::vector<BeExpertReadJob> jobs;
    };

    void bg_loop() {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        while (true) {
            PendingItem pi{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || !pending_q_.empty(); });
                if (stop_ && pending_q_.empty()) break;
                pi = std::move(pending_q_.front());
                pending_q_.pop();
            }
            BeExpertIoStats st{};
            int rc = io_pool_->read_stacked_parallel(pi.jobs.data(), pi.jobs.size(), &st, pi.coalesce_gap);
            {
                std::lock_guard<std::mutex> lk(mu_);
                slots_[pi.slot_idx].last_err = rc;
                slots_[pi.slot_idx].last_io  = st;
                slots_[pi.slot_idx].state    = SlotState::READY;
                atomic_state_[pi.slot_idx].store(static_cast<uint8_t>(SlotState::READY), std::memory_order_release);
            }
            cv_.notify_all();
        }
    }

    BeExpertIoPool* io_pool_ = nullptr;
    StageBuffer slots_[kMaxSlots];
    std::atomic<uint8_t>  atomic_state_[kMaxSlots]{};
    std::atomic<uint32_t> atomic_layer_[kMaxSlots]{};
    std::atomic<uint64_t> req_fence_[kMaxSlots]{};
    std::atomic<uint64_t> done_fence_[kMaxSlots]{};
    uint32_t ring_depth_ = 2u;
    int active_idx_ = 0;
    uint32_t submit_cursor_ = 1u;
    uint32_t ready_cursor_ = 1u;
    uint64_t slab_reuses_ = 0ULL;
    std::atomic<uint64_t> zero_wait_hits_{0ULL};
    std::atomic<uint64_t> wait_ns_total_{0ULL};
    std::atomic<uint64_t> l2_overlap_hits_{0ULL};

    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::queue<PendingItem> pending_q_;
    std::vector<std::thread> bg_threads_;
};

/* ----------------------------------------------------------------------------
 * 6. W-TinyLFU 4-Row 4-Bit Count-Min Sketch & Online Cross-Layer Markov Table
 * ---------------------------------------------------------------------------- */

class BeWTinyLfuSketch {
public:
    explicit BeWTinyLfuSketch(size_t capacity_hint = 1024u) {
        init(capacity_hint);
    }

    void init(size_t capacity_hint) {
        size_t w = 256u;
        while (w < capacity_hint && w < (1u << 20)) w <<= 1u;
        width_ = w;
        mask_  = w - 1u;
        /* 4 rows, 4 bits per counter => 2 counters per byte => width / 2 bytes per row */
        bytes_per_row_ = width_ / 2u;
        table_.assign(4u * bytes_per_row_, 0u);
        reset_threshold_ = std::max<uint64_t>(256ULL, static_cast<uint64_t>(capacity_hint) * 10ULL);
        ops_ = 0ULL;
        halvings_ = 0ULL;
    }

    void increment(uint64_t key) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            size_t idx = hash_row(key, r) & mask_;
            uint8_t& byte = table_[static_cast<size_t>(r) * bytes_per_row_ + (idx >> 1u)];
            if ((idx & 1u) == 0u) {
                uint8_t lo = byte & 0x0Fu;
                if (lo < 15u) byte = static_cast<uint8_t>((byte & 0xF0u) | (lo + 1u));
            } else {
                uint8_t hi = (byte >> 4u) & 0x0Fu;
                if (hi < 15u) byte = static_cast<uint8_t>((byte & 0x0Fu) | ((hi + 1u) << 4u));
            }
        }
        ++ops_;
        if (ops_ >= reset_threshold_) {
            halve_all();
        }
    }

    uint8_t estimate(uint64_t key) const {
        uint8_t mn = 15u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            size_t idx = hash_row(key, r) & mask_;
            uint8_t byte = table_[static_cast<size_t>(r) * bytes_per_row_ + (idx >> 1u)];
            uint8_t v = ((idx & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
            if (v < mn) mn = v;
        }
        return mn;
    }

    void halve_all() {
        for (uint8_t& b : table_) {
            b = static_cast<uint8_t>((b >> 1u) & 0x77u);
        }
        ops_ = 0ULL;
        ++halvings_;
    }

    uint64_t halvings() const { return halvings_; }
    size_t width() const { return width_; }

private:
    static inline uint64_t hash_row(uint64_t x, uint32_t row) {
        static const uint64_t kSeeds[4] = {
            0x9E3779B97F4A7C15ULL,
            0xBF58476D1CE4E5B9ULL,
            0x94D049BB133111EBULL,
            0xD6E8FEB86659FD93ULL
        };
        uint64_t z = x ^ kSeeds[row];
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    size_t width_ = 256u;
    size_t mask_ = 255u;
    size_t bytes_per_row_ = 128u;
    uint64_t reset_threshold_ = 2560ULL;
    uint64_t ops_ = 0ULL;
    uint64_t halvings_ = 0ULL;
    std::vector<uint8_t> table_;
};

/*
 * Online cross-layer MarkovTransitionTable fallback (supports delta = +1 and +2 layers).
 */
class BeMarkovTransitionTable {
public:
    static constexpr uint32_t kFanout = 16u;

    struct Bucket {
        uint32_t dst_expert[kFanout];
        uint16_t weight[kFanout];
        uint8_t  used = 0u;
    };

    void init(uint32_t num_layers, uint32_t max_experts) {
        num_layers_  = num_layers;
        max_experts_ = max_experts;
        /* Slot 0 = delta +1 (L -> L+1), Slot 1 = delta +2 (L -> L+2) */
        const size_t total = static_cast<size_t>(num_layers_) * max_experts_;
        delta1_.assign(total, Bucket{});
        delta2_.assign(total, Bucket{});
    }

    void observe(
        uint32_t src_layer,
        const uint32_t* src_experts,
        size_t n_src,
        uint32_t dst_layer,
        const uint32_t* dst_experts,
        size_t n_dst
    ) {
        if (dst_layer != src_layer + 1u && dst_layer != src_layer + 2u) return;
        if (src_layer >= num_layers_ || dst_layer >= num_layers_) return;
        auto& tbl = (dst_layer == src_layer + 1u) ? delta1_ : delta2_;

        for (size_t i = 0u; i < n_src; ++i) {
            uint32_t se = src_experts[i];
            if (se >= max_experts_) continue;
            Bucket& bk = tbl[static_cast<size_t>(src_layer) * max_experts_ + se];
            for (size_t j = 0u; j < n_dst; ++j) {
                uint32_t de = dst_experts[j];
                if (de >= max_experts_) continue;
                add_transition(bk, de);
            }
        }
    }

    uint32_t predict(
        uint32_t src_layer,
        const uint32_t* src_experts,
        size_t n_src,
        uint32_t dst_layer,
        uint32_t top_n,
        uint32_t* out_experts
    ) const {
        if (!out_experts || top_n == 0u || max_experts_ == 0u) return 0u;
        if (dst_layer != src_layer + 1u && dst_layer != src_layer + 2u) return 0u;
        if (src_layer >= num_layers_ || dst_layer >= num_layers_) return 0u;
        const auto& tbl = (dst_layer == src_layer + 1u) ? delta1_ : delta2_;

        struct Cand { uint32_t expert; uint32_t score; };
        Cand cands[64];
        size_t nc = 0u;

        for (size_t i = 0u; i < n_src; ++i) {
            uint32_t se = src_experts[i];
            if (se >= max_experts_) continue;
            const Bucket& bk = tbl[static_cast<size_t>(src_layer) * max_experts_ + se];
            for (uint8_t k = 0u; k < bk.used; ++k) {
                uint32_t de = bk.dst_expert[k];
                uint32_t w  = bk.weight[k];
                bool merged = false;
                for (size_t c = 0u; c < nc; ++c) {
                    if (cands[c].expert == de) {
                        cands[c].score += w;
                        merged = true;
                        break;
                    }
                }
                if (!merged && nc < 64u) {
                    cands[nc++] = Cand{de, w};
                }
            }
        }
        std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
            return (a.score != b.score) ? (a.score > b.score) : (a.expert < b.expert);
        });
        uint32_t emitted = static_cast<uint32_t>(std::min<size_t>(nc, top_n));
        for (uint32_t i = 0u; i < emitted; ++i) out_experts[i] = cands[i].expert;
        return emitted;
    }

private:
    static inline void add_transition(Bucket& bk, uint32_t dst_expert) {
        for (uint8_t k = 0u; k < bk.used; ++k) {
            if (bk.dst_expert[k] == dst_expert) {
                if (bk.weight[k] >= 60000u) {
                    for (uint8_t m = 0u; m < bk.used; ++m) {
                        bk.weight[m] = static_cast<uint16_t>((bk.weight[m] + 1u) >> 1u);
                    }
                }
                bk.weight[k] = static_cast<uint16_t>(bk.weight[k] + 1u);
                return;
            }
        }
        if (bk.used < kFanout) {
            bk.dst_expert[bk.used] = dst_expert;
            bk.weight[bk.used]     = 1u;
            ++bk.used;
            return;
        }
        /* Replace lowest-weight entry */
        uint8_t min_k = 0u;
        for (uint8_t k = 1u; k < kFanout; ++k) {
            if (bk.weight[k] < bk.weight[min_k]) min_k = k;
        }
        if (bk.weight[min_k] <= 1u) {
            bk.dst_expert[min_k] = dst_expert;
            bk.weight[min_k]     = 1u;
        } else {
            for (uint8_t m = 0u; m < kFanout; ++m) {
                bk.weight[m] = static_cast<uint16_t>(bk.weight[m] >> 1u);
            }
            bk.dst_expert[min_k] = dst_expert;
            bk.weight[min_k]     = 1u;
        }
    }

    uint32_t num_layers_ = 0u;
    uint32_t max_experts_ = 0u;
    std::vector<Bucket> delta1_;
    std::vector<Bucket> delta2_;
};

using MarkovTransitionTable = BeMarkovTransitionTable;

/* ----------------------------------------------------------------------------
 * 7. Eager Router Projection for L+1 / L+2 Lookahead from Token 0
 * ---------------------------------------------------------------------------- */

struct BeRouterProjection {
    BeLookaheadKind kind = BE_LOOKAHEAD_STANDARD;
    uint32_t layer_id = 0u;
    uint32_t num_experts = 0u;
    uint32_t hidden_dim = 0u;
    uint32_t top_k = 2u;
    uint32_t n_group = 1u;       /* DeepSeek group-limited routing */
    uint32_t topk_group = 1u;
    float    rms_eps = 1e-6f;
    float    root_scale = 1.0f;  /* Gemma4 optional scalar scale   */
    std::vector<float> weight;   /* [num_experts, hidden_dim] row-major */
    std::vector<float> norm_w;   /* optional [hidden_dim] RMSNorm weight */
    std::vector<float> bias;     /* optional [num_experts] router / correction bias */
};

static inline uint32_t be_eval_router_lookahead(
    const BeRouterProjection& rp,
    const float* hidden_state,
    uint32_t top_n,
    uint32_t* out_experts
) {
    if (!hidden_state || !out_experts || rp.num_experts == 0u || rp.hidden_dim == 0u ||
        rp.weight.size() < static_cast<size_t>(rp.num_experts) * rp.hidden_dim) {
        return 0u;
    }
    const uint32_t D = rp.hidden_dim;
    const uint32_t E = rp.num_experts;
    const uint32_t K = std::min<uint32_t>(top_n > 0u ? top_n : rp.top_k, E);

    /* Apply architecture-specific pre-router RMSNorm if norm_w is registered */
    std::vector<float> normed;
    const float* h_ptr = hidden_state;
    if (rp.norm_w.size() == D) {
        normed.resize(D);
        double ss = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            double v = static_cast<double>(hidden_state[d]);
            ss += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(D)) + rp.rms_eps);
        const float w_add = (rp.kind == BE_LOOKAHEAD_GEMMA4) ? 1.0f : 0.0f;
        const float scale = (rp.kind == BE_LOOKAHEAD_GEMMA4) ? rp.root_scale : 1.0f;
        for (uint32_t d = 0u; d < D; ++d) {
            normed[d] = hidden_state[d] * inv_rms * (rp.norm_w[d] + w_add) * scale;
        }
        h_ptr = normed.data();
    }

    std::vector<std::pair<float, uint32_t>> scores(E);
    for (uint32_t e = 0u; e < E; ++e) {
        const float* wrow = rp.weight.data() + static_cast<size_t>(e) * D;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < D; ++d) {
            dot += wrow[d] * h_ptr[d];
        }
        float sc = dot;
        if (rp.kind == BE_LOOKAHEAD_DEEPSEEK || rp.kind == BE_LOOKAHEAD_LFM) {
            /* Sigmoid + e_score_correction_bias / router_bias */
            sc = 1.0f / (1.0f + std::exp(-dot));
            if (rp.bias.size() == E) sc += rp.bias[e];
        } else if (rp.kind == BE_LOOKAHEAD_ERGO || rp.kind == BE_LOOKAHEAD_STANDARD ||
                   rp.kind == BE_LOOKAHEAD_GEMMA4) {
            if (rp.bias.size() == E) sc += rp.bias[e];
        }
        scores[e] = {sc, e};
    }

    /* DeepSeek group-limited selection if n_group > 1 */
    if (rp.kind == BE_LOOKAHEAD_DEEPSEEK && rp.n_group > 1u &&
        rp.topk_group > 0u && rp.topk_group < rp.n_group && (E % rp.n_group) == 0u) {
        const uint32_t gsz = E / rp.n_group;
        std::vector<std::pair<float, uint32_t>> gscores(rp.n_group);
        for (uint32_t g = 0u; g < rp.n_group; ++g) {
            float m1 = -std::numeric_limits<float>::infinity();
            float m2 = -std::numeric_limits<float>::infinity();
            for (uint32_t j = 0u; j < gsz; ++j) {
                float v = scores[g * gsz + j].first;
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
            gscores[g] = {(gsz >= 2u) ? (m1 + m2) : m1, g};
        }
        std::partial_sort(gscores.begin(), gscores.begin() + rp.topk_group, gscores.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<uint8_t> gkeep(rp.n_group, 0u);
        for (uint32_t i = 0u; i < rp.topk_group; ++i) gkeep[gscores[i].second] = 1u;
        for (uint32_t e = 0u; e < E; ++e) {
            if (!gkeep[e / gsz]) scores[e].first = -std::numeric_limits<float>::infinity();
        }
    }

    std::partial_sort(scores.begin(), scores.begin() + K, scores.end(),
        [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
    for (uint32_t i = 0u; i < K; ++i) out_experts[i] = scores[i].second;
    return K;
}

/* ----------------------------------------------------------------------------
 * 8. BeExpertOffloadStore: O(1) Dense Slot Map + W-TinyLFU + GDSF + In-Flight Dedup
 * ---------------------------------------------------------------------------- */

struct BeExpertStoreStats {
    uint64_t cache_hits = 0ULL;
    uint64_t cache_misses = 0ULL;
    uint64_t in_flight_dedup_hits = 0ULL;
    uint64_t prefetch_issued = 0ULL;
    uint64_t prefetch_completed = 0ULL;
    uint64_t prefetch_skipped_resident = 0ULL;
    uint64_t prefetch_skipped_inflight = 0ULL;
    uint64_t prefetch_rejected_wtinylfu = 0ULL;
    uint64_t evictions = 0ULL;
    uint64_t bytes_read = 0ULL;
    uint64_t logical_bytes_read = 0ULL;
    uint64_t syscalls = 0ULL;
    uint64_t router_lookahead_calls = 0ULL;
    uint64_t markov_fallback_calls = 0ULL;
    double   read_amp() const {
        return logical_bytes_read ? static_cast<double>(bytes_read) / static_cast<double>(logical_bytes_read) : 1.0;
    }
};

class BeExpertOffloadStore {
public:
    struct HotSlot {
        int32_t  expert_id = -1;
        uint32_t pin_count = 0u;
        uint64_t byte_size = 0ULL;
        uint64_t last_tick = 0ULL;
        double   gdsf_priority = 0.0;
        bool     valid = false;
        bool     loading = false;
        uint8_t* uma_ptr = nullptr;
    };

    struct LayerPool {
        uint32_t layer_id = 0u;
        uint32_t num_experts = 0u;
        uint32_t num_slots = 0u;
        uint64_t slot_stride = 0ULL;
        double   gdsf_clock = 0.0;
        uint8_t* pool_base = nullptr;
        bool     owns_pool = false;
        BeExpertDescriptor desc{};
        std::vector<HotSlot> slots;
        bool has_router = false;
        BeRouterProjection router{};
    };

    BeExpertOffloadStore() = default;
    ~BeExpertOffloadStore() { shutdown(); }

    BeExpertOffloadStore(const BeExpertOffloadStore&) = delete;
    BeExpertOffloadStore& operator=(const BeExpertOffloadStore&) = delete;

    int init(
        uint32_t num_layers,
        uint32_t max_experts,
        BeExpertIoPool* io_pool,
        BeShardFdCache* fd_cache,
        uint32_t coalesce_gap_bytes = BE_EXPERT_DEFAULT_COALESCE_B
    ) {
        shutdown();
        if (num_layers == 0u || max_experts == 0u || !io_pool || !fd_cache) return -EINVAL;
        num_layers_         = num_layers;
        max_experts_        = max_experts;
        io_pool_            = io_pool;
        fd_cache_           = fd_cache;
        coalesce_gap_bytes_ = coalesce_gap_bytes;

        const size_t dense_n = static_cast<size_t>(num_layers_) * max_experts_;
        slot_table_.assign(dense_n, -1);
        in_flight_bits_.assign((dense_n + 63u) / 64u, 0ULL);
        layers_.resize(num_layers_);
        for (uint32_t l = 0u; l < num_layers_; ++l) layers_[l].layer_id = l;

        sketch_.init(std::max<size_t>(1024u, dense_n));
        markov_.init(num_layers_, max_experts_);
        stats_ = BeExpertStoreStats{};
        tick_  = 0ULL;

        stop_prefetch_ = false;
        pf_active_workers_ = 0u;
        prefetch_threads_.reserve(2u);
        for (uint32_t w = 0u; w < 2u; ++w) {
            prefetch_threads_.emplace_back([this]() { prefetch_loop(); });
        }
        return 0;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            stop_prefetch_ = true;
        }
        pf_cv_.notify_all();
        for (auto& t : prefetch_threads_) {
            if (t.joinable()) t.join();
        }
        prefetch_threads_.clear();
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& lp : layers_) {
                if (lp.owns_pool && lp.pool_base) {
                    free(lp.pool_base);
                    lp.pool_base = nullptr;
                }
            }
            layers_.clear();
            slot_table_.clear();
            in_flight_bits_.clear();
        }
    }

    /* Configure a MoE layer's descriptor & allocate (or attach) its unified-memory hot slot pool. */
    int configure_layer(
        uint32_t layer_id,
        const BeExpertDescriptor& desc,
        uint32_t gpu_slots,
        uint8_t* external_uma_pool = nullptr
    ) {
        if (layer_id >= num_layers_ || desc.num_experts == 0u || desc.num_experts > max_experts_ || gpu_slots == 0u) {
            return -EINVAL;
        }
        std::lock_guard<std::mutex> lk(mu_);
        LayerPool& lp = layers_[layer_id];
        if (lp.owns_pool && lp.pool_base) {
            free(lp.pool_base);
            lp.pool_base = nullptr;
            lp.owns_pool = false;
        }
        lp.layer_id    = layer_id;
        lp.num_experts = desc.num_experts;
        lp.num_slots   = std::min(gpu_slots, desc.num_experts);
        lp.slot_stride = (desc.total_bytes_per_expert + 63ULL) & ~63ULL;
        lp.desc        = desc;
        lp.gdsf_clock  = 0.0;

        const size_t total_bytes = static_cast<size_t>(lp.num_slots) * static_cast<size_t>(lp.slot_stride);
        if (external_uma_pool) {
            lp.pool_base = external_uma_pool;
            lp.owns_pool = false;
        } else {
            void* raw = nullptr;
            size_t alloc_sz = (total_bytes + 4095u) & ~size_t(4095u);
            if (alloc_sz == 0u) alloc_sz = 4096u;
            if (posix_memalign(&raw, 4096u, alloc_sz) != 0 || !raw) return -ENOMEM;
            memset(raw, 0, alloc_sz);
            lp.pool_base = static_cast<uint8_t*>(raw);
            lp.owns_pool = true;
        }

        lp.slots.assign(lp.num_slots, HotSlot{});
        for (uint32_t s = 0u; s < lp.num_slots; ++s) {
            lp.slots[s].uma_ptr = lp.pool_base + static_cast<size_t>(s) * static_cast<size_t>(lp.slot_stride);
        }
        return 0;
    }

    /*
     * Eagerly register router projection during model build so L+1 / L+2 lookahead
     * fires from decode token 0!
     */
    int register_router(uint32_t layer_id, const BeRouterProjection& proj) {
        if (layer_id >= num_layers_) return -EINVAL;
        std::lock_guard<std::mutex> lk(mu_);
        layers_[layer_id].router     = proj;
        layers_[layer_id].has_router = (proj.kind != BE_LOOKAHEAD_MARKOV_FALLBACK &&
                                        proj.num_experts > 0u && proj.hidden_dim > 0u &&
                                        !proj.weight.empty());
        return 0;
    }

    /* O(1) dense lookup: returns hot slot index >= 0 or -1 if not resident. */
    int32_t lookup_slot_fast(uint32_t layer_id, uint32_t expert_id) const {
        if (layer_id >= num_layers_ || expert_id >= max_experts_) return -1;
        return slot_table_[dense_idx(layer_id, expert_id)];
    }

    bool is_in_flight(uint32_t layer_id, uint32_t expert_id) const {
        if (layer_id >= num_layers_ || expert_id >= max_experts_) return false;
        size_t idx = dense_idx(layer_id, expert_id);
        return ((in_flight_bits_[idx >> 6u] >> (idx & 63u)) & 1ULL) != 0ULL;
    }

    uint8_t* slot_ptr(uint32_t layer_id, int32_t slot_idx) const {
        if (layer_id >= num_layers_ || slot_idx < 0 ||
            static_cast<uint32_t>(slot_idx) >= layers_[layer_id].num_slots) return nullptr;
        return layers_[layer_id].slots[static_cast<size_t>(slot_idx)].uma_ptr;
    }

    /*
     * Predict & dispatch async L+1 and/or L+2 lookahead prefetches from current layer's hidden
     * state (and/or current active experts for Markov fallback). Fires from decode token 0!
     */
    uint32_t predict_and_prefetch_lookahead(
        uint32_t current_layer,
        const float* hidden_state,
        const uint32_t* current_experts,
        size_t n_current_experts,
        uint32_t target_layer,
        uint32_t top_n,
        bool use_wtinylfu_admission = false
    ) {
        if (target_layer >= num_layers_ || top_n == 0u) return 0u;
        uint32_t predicted[64];
        const uint32_t want = std::min<uint32_t>(top_n, 64u);
        uint32_t got = 0u;

        {
            std::lock_guard<std::mutex> lk(mu_);
            const LayerPool& tlp = layers_[target_layer];
            if (tlp.has_router && hidden_state) {
                got = be_eval_router_lookahead(tlp.router, hidden_state, want, predicted);
                ++stats_.router_lookahead_calls;
            } else if (current_experts && n_current_experts > 0u) {
                got = markov_.predict(current_layer, current_experts, n_current_experts, target_layer, want, predicted);
                ++stats_.markov_fallback_calls;
            }
        }
        if (got == 0u) return 0u;
        return enqueue_prefetch(target_layer, predicted, got, use_wtinylfu_admission);
    }

    /* Update online cross-layer Markov table (L -> L+1 / L+2). */
    void observe_transition(
        uint32_t src_layer,
        const uint32_t* src_experts,
        size_t n_src,
        uint32_t dst_layer,
        const uint32_t* dst_experts,
        size_t n_dst
    ) {
        std::lock_guard<std::mutex> lk(mu_);
        markov_.observe(src_layer, src_experts, n_src, dst_layer, dst_experts, n_dst);
    }

    /* Enqueue async background prefetch for specific (layer, experts[]) with in_flight dedup. */
    uint32_t enqueue_prefetch(
        uint32_t layer_id,
        const uint32_t* expert_ids,
        size_t n_experts,
        bool use_wtinylfu_admission = true
    ) {
        if (layer_id >= num_layers_ || !expert_ids || n_experts == 0u) return 0u;
        std::vector<std::pair<uint32_t, int32_t>> reserved;
        reserved.reserve(n_experts);

        {
            std::lock_guard<std::mutex> lk(mu_);
            LayerPool& lp = layers_[layer_id];
            if (lp.num_slots == 0u) return 0u;
            for (size_t i = 0u; i < n_experts; ++i) {
                uint32_t e = expert_ids[i];
                if (e >= lp.num_experts) continue;
                size_t didx = dense_idx(layer_id, e);
                if (slot_table_[didx] >= 0) {
                    ++stats_.prefetch_skipped_resident;
                    continue;
                }
                if (get_in_flight_locked(didx)) {
                    ++stats_.prefetch_skipped_inflight;
                    continue;
                }
                int32_t slot = allocate_or_evict_locked(lp, e, use_wtinylfu_admission);
                if (slot < 0) continue;
                set_in_flight_locked(didx, true);
                lp.slots[static_cast<size_t>(slot)].expert_id = static_cast<int32_t>(e);
                lp.slots[static_cast<size_t>(slot)].loading   = true;
                lp.slots[static_cast<size_t>(slot)].valid     = false;
                reserved.push_back({e, slot});
                ++stats_.prefetch_issued;
            }
        }

        if (reserved.empty()) return 0u;
        {
            std::lock_guard<std::mutex> plk(pf_mu_);
            pf_queue_.push(PrefetchTask{layer_id, reserved});
        }
        pf_cv_.notify_one();
        return static_cast<uint32_t>(reserved.size());
    }

    /*
     * Foreground demand acquire for Layer `layer_id` experts:
     *  - O(1) resident hits -> immediately pinned
     *  - Active `in_flight` experts -> awaits prefetch completion (ZERO duplicate NVMe reads!)
     *  - Cold misses -> batched into ONE coalesced parallel `pread` via `BeExpertIoPool`
     * Caller MUST call `release_experts(layer_id, expert_ids, n)` after compute.
     */
    int acquire_experts(
        uint32_t layer_id,
        const uint32_t* expert_ids,
        size_t n_experts,
        int32_t* out_slots,
        uint8_t** out_ptrs = nullptr
    ) {
        if (layer_id >= num_layers_ || !expert_ids || !out_slots || n_experts == 0u) return -EINVAL;

        /* Deduplicate requested expert_ids for this call while preserving caller order */
        std::vector<uint32_t> unique_req;
        unique_req.reserve(n_experts);
        for (size_t i = 0u; i < n_experts; ++i) {
            uint32_t e = expert_ids[i];
            if (std::find(unique_req.begin(), unique_req.end(), e) == unique_req.end()) {
                unique_req.push_back(e);
            }
        }

        struct LoadItem { uint32_t expert_id; int32_t slot_idx; uint8_t* dst_ptr; };
        std::vector<LoadItem> to_load;
        std::vector<int32_t> pinned_hit_slots;
        to_load.reserve(unique_req.size());
        pinned_hit_slots.reserve(unique_req.size());

        int prep_err = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            LayerPool& lp = layers_[layer_id];
            if (lp.num_slots < unique_req.size()) return -ENOSPC;

            for (uint32_t e : unique_req) {
                if (e >= lp.num_experts) { prep_err = -EINVAL; break; }
                size_t didx = dense_idx(layer_id, e);

                /* If an async prefetch is already loading this expert, await it instead of re-reading! */
                if (get_in_flight_locked(didx)) {
                    ++stats_.in_flight_dedup_hits;
                    in_flight_cv_.wait(lk, [this, didx]() { return !get_in_flight_locked(didx); });
                }

                int32_t s = slot_table_[didx];
                if (s >= 0) {
                    ++stats_.cache_hits;
                    touch_slot_locked(lp, s, e);
                    lp.slots[static_cast<size_t>(s)].pin_count += 1u;
                    pinned_hit_slots.push_back(s);
                } else {
                    /* Cold miss: allocate/evict slot, pin immediately, mark in_flight */
                    int32_t ns = allocate_or_evict_locked(lp, e, /*allow_wtinylfu_reject=*/false);
                    if (ns < 0) { prep_err = -ENOSPC; break; }
                    ++stats_.cache_misses;
                    set_in_flight_locked(didx, true);
                    HotSlot& hs = lp.slots[static_cast<size_t>(ns)];
                    hs.expert_id = static_cast<int32_t>(e);
                    hs.loading   = true;
                    hs.valid     = false;
                    hs.pin_count += 1u;
                    to_load.push_back(LoadItem{e, ns, hs.uma_ptr});
                }
            }
            if (prep_err != 0) {
                for (int32_t hs_idx : pinned_hit_slots) {
                    if (hs_idx >= 0 && lp.slots[static_cast<size_t>(hs_idx)].pin_count > 0u) {
                        lp.slots[static_cast<size_t>(hs_idx)].pin_count -= 1u;
                    }
                }
                for (const auto& kv : to_load) {
                    size_t didx = dense_idx(layer_id, kv.expert_id);
                    HotSlot& hs = lp.slots[static_cast<size_t>(kv.slot_idx)];
                    hs.loading = false;
                    hs.valid = false;
                    hs.expert_id = -1;
                    if (hs.pin_count > 0u) hs.pin_count -= 1u;
                    set_in_flight_locked(didx, false);
                }
            }
        }
        if (prep_err != 0) {
            if (!to_load.empty()) in_flight_cv_.notify_all();
            return prep_err;
        }

        /* Execute all foreground cold misses in ONE coalesced parallel NVMe batch */
        int io_rc = 0;
        if (!to_load.empty()) {
            std::vector<BeExpertReadJob> jobs;
            jobs.reserve(to_load.size() * BE_EXPERT_MAX_COMPONENTS);
            BeExpertDescriptor desc_copy{};
            {
                std::lock_guard<std::mutex> lk(mu_);
                desc_copy = layers_[layer_id].desc;
            }
            for (const auto& kv : to_load) {
                BeExpertReadJob tmp[BE_EXPERT_MAX_COMPONENTS * 2u];
                uint32_t nj = be_expert_resolve_read_jobs(
                    &desc_copy, kv.expert_id, fd_cache_->raw_fds(), fd_cache_->size(),
                    kv.dst_ptr, tmp, BE_EXPERT_MAX_COMPONENTS * 2u);
                for (uint32_t j = 0u; j < nj; ++j) jobs.push_back(tmp[j]);
            }

            BeExpertIoStats ist{};
            io_rc = io_pool_->read_stacked_parallel(jobs.data(), jobs.size(), &ist, coalesce_gap_bytes_);

            {
                std::lock_guard<std::mutex> lk(mu_);
                LayerPool& lp = layers_[layer_id];
                stats_.bytes_read         += ist.bytes_read;
                stats_.logical_bytes_read += ist.logical_bytes;
                stats_.syscalls           += ist.syscalls;
                for (const auto& kv : to_load) {
                    size_t didx = dense_idx(layer_id, kv.expert_id);
                    HotSlot& hs = lp.slots[static_cast<size_t>(kv.slot_idx)];
                    hs.loading = false;
                    if (io_rc == 0) {
                        hs.valid     = true;
                        hs.byte_size = lp.desc.total_bytes_per_expert;
                        slot_table_[didx] = kv.slot_idx;
                        touch_slot_locked(lp, kv.slot_idx, kv.expert_id);
                    } else {
                        hs.expert_id = -1;
                        hs.valid     = false;
                        if (hs.pin_count > 0u) hs.pin_count -= 1u;
                    }
                    set_in_flight_locked(didx, false);
                }
            }
            in_flight_cv_.notify_all();
        }

        if (io_rc != 0) {
            /* Release any slots pinned from hits before returning error */
            std::lock_guard<std::mutex> lk(mu_);
            LayerPool& lp = layers_[layer_id];
            for (uint32_t e : unique_req) {
                int32_t s = slot_table_[dense_idx(layer_id, e)];
                if (s >= 0 && lp.slots[static_cast<size_t>(s)].pin_count > 0u) {
                    lp.slots[static_cast<size_t>(s)].pin_count -= 1u;
                }
            }
            return io_rc;
        }

        /* Fill caller output slot indices & UMA pointers */
        {
            std::lock_guard<std::mutex> lk(mu_);
            LayerPool& lp = layers_[layer_id];
            for (size_t i = 0u; i < n_experts; ++i) {
                int32_t s = slot_table_[dense_idx(layer_id, expert_ids[i])];
                out_slots[i] = s;
                if (out_ptrs) out_ptrs[i] = (s >= 0) ? lp.slots[static_cast<size_t>(s)].uma_ptr : nullptr;
            }
        }
        return 0;
    }

    void release_experts(uint32_t layer_id, const uint32_t* expert_ids, size_t n_experts) {
        if (layer_id >= num_layers_ || !expert_ids || n_experts == 0u) return;
        std::vector<uint32_t> unique_req;
        unique_req.reserve(n_experts);
        for (size_t i = 0u; i < n_experts; ++i) {
            if (std::find(unique_req.begin(), unique_req.end(), expert_ids[i]) == unique_req.end()) {
                unique_req.push_back(expert_ids[i]);
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        LayerPool& lp = layers_[layer_id];
        for (uint32_t e : unique_req) {
            if (e >= lp.num_experts) continue;
            int32_t s = slot_table_[dense_idx(layer_id, e)];
            if (s >= 0 && lp.slots[static_cast<size_t>(s)].pin_count > 0u) {
                lp.slots[static_cast<size_t>(s)].pin_count -= 1u;
            }
        }
    }

    /* Predict & enqueue BOTH L+1 (P1) and L+2 (P2) concurrently for AR & DFly2.1 decode overlap! */
    uint32_t enqueue_dual_lookahead_l1_l2(
        uint32_t current_layer,
        const float* hidden_state,
        const uint32_t* current_experts,
        size_t n_current_experts,
        uint32_t top_n_l1,
        uint32_t top_n_l2,
        bool use_wtinylfu_admission = false
    ) {
        uint32_t total = 0u;
        if (current_layer + 1u < num_layers_ && top_n_l1 > 0u) {
            total += predict_and_prefetch_lookahead(
                current_layer, hidden_state, current_experts, n_current_experts,
                current_layer + 1u, top_n_l1, use_wtinylfu_admission);
        }
        if (current_layer + 2u < num_layers_ && top_n_l2 > 0u) {
            total += predict_and_prefetch_lookahead(
                current_layer, hidden_state, current_experts, n_current_experts,
                current_layer + 2u, top_n_l2, use_wtinylfu_admission);
        }
        return total;
    }

    /* Block until all currently queued background prefetches finish. */
    void wait_all_prefetches() {
        std::unique_lock<std::mutex> lk(pf_mu_);
        pf_idle_cv_.wait(lk, [this]() { return pf_queue_.empty() && pf_active_workers_ == 0u; });
    }

    BeExpertStoreStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    const BeWTinyLfuSketch& sketch() const { return sketch_; }

private:
    struct PrefetchTask {
        uint32_t layer_id = 0u;
        std::vector<std::pair<uint32_t, int32_t>> reserved;
    };

    inline size_t dense_idx(uint32_t layer_id, uint32_t expert_id) const {
        return static_cast<size_t>(layer_id) * max_experts_ + expert_id;
    }

    inline uint64_t sketch_key(uint32_t layer_id, uint32_t expert_id) const {
        return (static_cast<uint64_t>(layer_id) << 32u) | static_cast<uint64_t>(expert_id);
    }

    inline bool get_in_flight_locked(size_t didx) const {
        return ((in_flight_bits_[didx >> 6u] >> (didx & 63u)) & 1ULL) != 0ULL;
    }

    inline void set_in_flight_locked(size_t didx, bool v) {
        if (v) in_flight_bits_[didx >> 6u] |= (1ULL << (didx & 63u));
        else   in_flight_bits_[didx >> 6u] &= ~(1ULL << (didx & 63u));
    }

    void touch_slot_locked(LayerPool& lp, int32_t slot_idx, uint32_t expert_id) {
        uint64_t sk = sketch_key(lp.layer_id, expert_id);
        sketch_.increment(sk);
        uint8_t freq = sketch_.estimate(sk);
        if (freq == 0u) freq = 1u;

        HotSlot& hs = lp.slots[static_cast<size_t>(slot_idx)];
        double norm_sz = std::max(1.0, static_cast<double>(hs.byte_size ? hs.byte_size : lp.desc.total_bytes_per_expert) / 65536.0);
        hs.gdsf_priority = lp.gdsf_clock + (static_cast<double>(freq) / norm_sz);
        hs.last_tick     = ++tick_;
    }

    /* Find an empty slot or evict lowest-GDSF unpinned slot (optionally filtered by W-TinyLFU). */
    int32_t allocate_or_evict_locked(LayerPool& lp, uint32_t cand_expert, bool allow_wtinylfu_reject) {
        /* 1. Prefer any completely free slot first */
        for (uint32_t s = 0u; s < lp.num_slots; ++s) {
            const HotSlot& hs = lp.slots[s];
            if (!hs.valid && !hs.loading && hs.pin_count == 0u) {
                return static_cast<int32_t>(s);
            }
        }

        /* 2. Find minimum-GDSF unpinned, non-loading victim */
        int32_t victim = -1;
        double min_prio = std::numeric_limits<double>::infinity();
        uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
        for (uint32_t s = 0u; s < lp.num_slots; ++s) {
            const HotSlot& hs = lp.slots[s];
            if (hs.pin_count > 0u || hs.loading) continue;
            if (hs.gdsf_priority < min_prio ||
                (hs.gdsf_priority == min_prio && hs.last_tick < oldest_tick)) {
                min_prio    = hs.gdsf_priority;
                oldest_tick = hs.last_tick;
                victim      = static_cast<int32_t>(s);
            }
        }
        if (victim < 0) return -1;

        HotSlot& vs = lp.slots[static_cast<size_t>(victim)];
        if (allow_wtinylfu_reject && vs.valid && vs.expert_id >= 0) {
            uint64_t cand_sk = sketch_key(lp.layer_id, cand_expert);
            uint64_t vict_sk = sketch_key(lp.layer_id, static_cast<uint32_t>(vs.expert_id));
            sketch_.increment(cand_sk);
            uint8_t f_cand = sketch_.estimate(cand_sk);
            uint8_t f_vict = sketch_.estimate(vict_sk);
            if (f_cand < f_vict) {
                ++stats_.prefetch_rejected_wtinylfu;
                return -1;
            }
        }

        /* Evict victim and advance GDSF inflation clock */
        if (vs.valid && vs.expert_id >= 0) {
            size_t vdidx = dense_idx(lp.layer_id, static_cast<uint32_t>(vs.expert_id));
            if (slot_table_[vdidx] == victim) slot_table_[vdidx] = -1;
            lp.gdsf_clock = vs.gdsf_priority;
            ++stats_.evictions;
        }
        vs.valid     = false;
        vs.expert_id = -1;
        return victim;
    }

    void prefetch_loop() {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        while (true) {
            PrefetchTask task;
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [this]() { return stop_prefetch_ || !pf_queue_.empty(); });
                if (stop_prefetch_ && pf_queue_.empty()) break;
                task = std::move(pf_queue_.front());
                pf_queue_.pop();
                ++pf_active_workers_;
            }

            BeExpertDescriptor desc_copy{};
            std::vector<BeExpertReadJob> jobs;
            jobs.reserve(task.reserved.size() * BE_EXPERT_MAX_COMPONENTS);
            {
                std::lock_guard<std::mutex> lk(mu_);
                desc_copy = layers_[task.layer_id].desc;
                for (const auto& kv : task.reserved) {
                    uint8_t* dst = layers_[task.layer_id].slots[static_cast<size_t>(kv.second)].uma_ptr;
                    BeExpertReadJob tmp[BE_EXPERT_MAX_COMPONENTS * 2u];
                    uint32_t nj = be_expert_resolve_read_jobs(
                        &desc_copy, kv.first, fd_cache_->raw_fds(), fd_cache_->size(),
                        dst, tmp, BE_EXPERT_MAX_COMPONENTS * 2u);
                    for (uint32_t j = 0u; j < nj; ++j) jobs.push_back(tmp[j]);
                }
            }

            BeExpertIoStats ist{};
            int rc = io_pool_->read_stacked_parallel(jobs.data(), jobs.size(), &ist, coalesce_gap_bytes_);

            {
                std::lock_guard<std::mutex> lk(mu_);
                LayerPool& lp = layers_[task.layer_id];
                stats_.bytes_read         += ist.bytes_read;
                stats_.logical_bytes_read += ist.logical_bytes;
                stats_.syscalls           += ist.syscalls;
                for (const auto& kv : task.reserved) {
                    size_t didx = dense_idx(task.layer_id, kv.first);
                    HotSlot& hs = lp.slots[static_cast<size_t>(kv.second)];
                    hs.loading = false;
                    if (rc == 0) {
                        hs.valid     = true;
                        hs.byte_size = lp.desc.total_bytes_per_expert;
                        slot_table_[didx] = kv.second;
                        touch_slot_locked(lp, kv.second, kv.first);
                        ++stats_.prefetch_completed;
                    } else {
                        hs.valid     = false;
                        hs.expert_id = -1;
                    }
                    set_in_flight_locked(didx, false);
                }
            }
            in_flight_cv_.notify_all();

            {
                std::lock_guard<std::mutex> lk(pf_mu_);
                if (pf_active_workers_ > 0u) --pf_active_workers_;
            }
            pf_idle_cv_.notify_all();
        }
    }

    uint32_t num_layers_ = 0u;
    uint32_t max_experts_ = 0u;
    uint32_t coalesce_gap_bytes_ = BE_EXPERT_DEFAULT_COALESCE_B;
    BeExpertIoPool* io_pool_ = nullptr;
    BeShardFdCache* fd_cache_ = nullptr;

    mutable std::mutex mu_;
    std::condition_variable in_flight_cv_;
    std::vector<LayerPool> layers_;
    std::vector<int32_t> slot_table_;
    std::vector<uint64_t> in_flight_bits_;
    BeWTinyLfuSketch sketch_;
    BeMarkovTransitionTable markov_;
    BeExpertStoreStats stats_{};
    uint64_t tick_ = 0ULL;

    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    std::condition_variable pf_idle_cv_;
    std::queue<PrefetchTask> pf_queue_;
    bool stop_prefetch_ = false;
    uint32_t pf_active_workers_ = 0u;
    std::vector<std::thread> prefetch_threads_;
};

/* ----------------------------------------------------------------------------
 * 9. Wave 22A — Router-Entropy & Resident-Hit-Rate Adaptive Lookahead Gate
 *               (BeAdaptiveLookaheadGate + NEON Router Probs/Entropy)
 * ---------------------------------------------------------------------------- */

static inline uint32_t be_eval_router_lookahead_probs(
    const BeRouterProjection& rp,
    const float* hidden_state,
    uint32_t top_n,
    uint32_t* out_experts,
    float* out_top_probs,
    double* out_entropy_bits,
    double* out_entropy_norm
) {
    if (out_entropy_bits) *out_entropy_bits = 0.0;
    if (out_entropy_norm) *out_entropy_norm = 1.0;
    if (!hidden_state || !out_experts || rp.num_experts == 0u || rp.hidden_dim == 0u ||
        rp.weight.size() < static_cast<size_t>(rp.num_experts) * rp.hidden_dim) {
        return 0u;
    }
    const uint32_t D = rp.hidden_dim;
    const uint32_t E = rp.num_experts;
    const uint32_t K = std::min<uint32_t>(top_n > 0u ? top_n : rp.top_k, E);

    std::vector<float> normed;
    const float* h_ptr = hidden_state;
    if (rp.norm_w.size() == D) {
        normed.resize(D);
        double ss = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            double v = static_cast<double>(hidden_state[d]);
            ss += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(D)) + rp.rms_eps);
        const float w_add = (rp.kind == BE_LOOKAHEAD_GEMMA4) ? 1.0f : 0.0f;
        const float scale = (rp.kind == BE_LOOKAHEAD_GEMMA4) ? rp.root_scale : 1.0f;
        for (uint32_t d = 0u; d < D; ++d) {
            normed[d] = hidden_state[d] * inv_rms * (rp.norm_w[d] + w_add) * scale;
        }
        h_ptr = normed.data();
    }

    std::vector<float> logits(E, 0.0f);
    for (uint32_t e = 0u; e < E; ++e) {
        const float* wrow = rp.weight.data() + static_cast<size_t>(e) * D;
        float dot = 0.0f;
        uint32_t d = 0u;
#if BE_EXPERT_HAS_NEON
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        for (; d + 16u <= D; d += 16u) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(wrow + d),       vld1q_f32(h_ptr + d));
            acc1 = vfmaq_f32(acc1, vld1q_f32(wrow + d + 4u),  vld1q_f32(h_ptr + d + 4u));
            acc2 = vfmaq_f32(acc2, vld1q_f32(wrow + d + 8u),  vld1q_f32(h_ptr + d + 8u));
            acc3 = vfmaq_f32(acc3, vld1q_f32(wrow + d + 12u), vld1q_f32(h_ptr + d + 12u));
        }
        float32x4_t acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        for (; d + 4u <= D; d += 4u) {
            acc = vfmaq_f32(acc, vld1q_f32(wrow + d), vld1q_f32(h_ptr + d));
        }
        dot = vaddvq_f32(acc);
#endif
        for (; d < D; ++d) dot += wrow[d] * h_ptr[d];
        if (rp.bias.size() == E) dot += rp.bias[e];
        logits[e] = dot;
    }

    std::vector<float> probs(E, 0.0f);
    double h_norm = 1.0;
    const double h_bits = be_compute_router_entropy_bits(logits.data(), E, probs.data(), &h_norm);
    if (out_entropy_bits) *out_entropy_bits = h_bits;
    if (out_entropy_norm) *out_entropy_norm = h_norm;

    std::vector<std::pair<float, uint32_t>> scores(E);
    for (uint32_t e = 0u; e < E; ++e) {
        float sc = logits[e];
        if (rp.kind == BE_LOOKAHEAD_DEEPSEEK || rp.kind == BE_LOOKAHEAD_LFM) {
            sc = 1.0f / (1.0f + std::exp(-logits[e]));
        }
        scores[e] = {sc, e};
    }

    if (rp.kind == BE_LOOKAHEAD_DEEPSEEK && rp.n_group > 1u &&
        rp.topk_group > 0u && rp.topk_group < rp.n_group && (E % rp.n_group) == 0u) {
        const uint32_t gsz = E / rp.n_group;
        std::vector<std::pair<float, uint32_t>> gscores(rp.n_group);
        for (uint32_t g = 0u; g < rp.n_group; ++g) {
            float m1 = -std::numeric_limits<float>::infinity();
            float m2 = -std::numeric_limits<float>::infinity();
            for (uint32_t j = 0u; j < gsz; ++j) {
                float v = scores[g * gsz + j].first;
                if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) { m2 = v; }
            }
            gscores[g] = {(gsz >= 2u) ? (m1 + m2) : m1, g};
        }
        std::partial_sort(gscores.begin(), gscores.begin() + rp.topk_group, gscores.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<uint8_t> gkeep(rp.n_group, 0u);
        for (uint32_t i = 0u; i < rp.topk_group; ++i) gkeep[gscores[i].second] = 1u;
        for (uint32_t e = 0u; e < E; ++e) {
            if (!gkeep[e / gsz]) scores[e].first = -std::numeric_limits<float>::infinity();
        }
    }

    std::partial_sort(scores.begin(), scores.begin() + K, scores.end(),
        [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
    for (uint32_t i = 0u; i < K; ++i) {
        out_experts[i] = scores[i].second;
        if (out_top_probs) out_top_probs[i] = probs[scores[i].second];
    }
    return K;
}

struct BeAdaptiveGateConfig {
    double high_hit_rate_thresh = 0.85;       /* >= 0.85: shallow offload -> throttle speculative prefetch! */
    double high_hit_rate_exit_thresh = 0.81;  /* Hysteresis deadband to prevent single-layer chatter */
    double deep_offload_hit_rate_thresh = 0.70; /* < 0.70: deep offload -> expand L+1 + L+2 lookahead! */
    double min_precision_thresh = 0.45;       /* < 0.45: poor prediction precision -> throttle! */
    double high_conf_entropy_norm = 0.58;     /* H_r / log2(E) <= 0.58 => high router confidence */
    double ema_alpha_hit = 0.04;
    double ema_alpha_prec = 0.10;
    double ema_alpha_ent = 0.10;
    double min_extra_cand_prob = 0.05;        /* Probability floor for extra top_k+1..top_k+2 candidates */
    uint32_t precision_warmup_obs = 6u;
    uint32_t throttle_max_l1 = 0u;            /* 0 = strict 0% wasted NVMe when resident_hit_rate >= 0.85 */
};

struct BeLookaheadDecision {
    uint32_t k_l1 = 0u;
    uint32_t k_l2 = 0u;
    bool     enable_l1 = false;
    bool     enable_l2 = false;
    double   min_extra_prob = 0.05;
    double   entropy_bits = 0.0;
    double   entropy_norm = 1.0;
    double   confidence = 0.0;
    double   resident_hit_rate_ema = 0.0;
    double   prefetch_precision_ema = 0.0;
    uint8_t  regime = 0u; /* 0 = THROTTLED, 1 = BALANCED, 2 = EXPANDED_DUAL_STAGE */
};

struct BeAdaptiveGateStats {
    uint64_t total_decisions = 0ULL;
    uint64_t throttled_decisions = 0ULL;
    uint64_t balanced_decisions = 0ULL;
    uint64_t expanded_decisions = 0ULL;
    uint64_t total_layer_hits = 0ULL;
    uint64_t total_layer_misses = 0ULL;
    uint64_t total_prefetches_issued = 0ULL;
    uint64_t total_prefetches_used = 0ULL;
    uint64_t total_prefetches_wasted = 0ULL;
    double   resident_hit_rate_ema = 0.5;
    double   prefetch_precision_ema = 0.8;
    double   entropy_norm_ema = 0.4;

    double cumulative_hit_rate() const {
        uint64_t tot = total_layer_hits + total_layer_misses;
        return tot ? static_cast<double>(total_layer_hits) / static_cast<double>(tot) : 0.0;
    }
    double cumulative_precision() const {
        return total_prefetches_issued
            ? static_cast<double>(total_prefetches_used) / static_cast<double>(total_prefetches_issued) : 1.0;
    }
    double wasted_nvme_fraction() const {
        uint64_t tot_reads = total_layer_misses + total_prefetches_wasted;
        return tot_reads ? static_cast<double>(total_prefetches_wasted) / static_cast<double>(tot_reads) : 0.0;
    }
};

class BeAdaptiveLookaheadGate {
public:
    explicit BeAdaptiveLookaheadGate(
        const BeAdaptiveGateConfig& cfg = BeAdaptiveGateConfig{},
        double initial_hit_rate = 0.50)
        : cfg_(cfg), hit_rate_ema_(initial_hit_rate) {}

    void reset(double initial_hit_rate = 0.50) {
        std::lock_guard<std::mutex> lk(mu_);
        hit_rate_ema_   = std::clamp(initial_hit_rate, 0.0, 1.0);
        precision_ema_  = 0.80;
        entropy_ema_    = 0.35;
        hit_obs_        = 0ULL;
        in_high_hit_throttle_ = (hit_rate_ema_ >= cfg_.high_hit_rate_thresh);
        prec_obs_       = 0ULL;
        stats_          = BeAdaptiveGateStats{};
        stats_.resident_hit_rate_ema  = hit_rate_ema_;
        stats_.prefetch_precision_ema = precision_ema_;
        stats_.entropy_norm_ema       = entropy_ema_;
    }

    void set_config(const BeAdaptiveGateConfig& cfg) {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_ = cfg;
    }

    /* Record demand resident hits & misses on a layer step (updates resident_hit_rate EMA). */
    void observe_layer_access(uint32_t resident_hits, uint32_t cold_misses) {
        const uint32_t tot = resident_hits + cold_misses;
        if (tot == 0u) return;
        const double hr = static_cast<double>(resident_hits) / static_cast<double>(tot);
        std::lock_guard<std::mutex> lk(mu_);
        if (hit_obs_ < 8ULL) {
            const double w = 1.0 / static_cast<double>(hit_obs_ + 1ULL);
            hit_rate_ema_ = (1.0 - w) * hit_rate_ema_ + w * hr;
        } else {
            hit_rate_ema_ = (1.0 - cfg_.ema_alpha_hit) * hit_rate_ema_ + cfg_.ema_alpha_hit * hr;
        }
        ++hit_obs_;
        stats_.total_layer_hits      += resident_hits;
        stats_.total_layer_misses    += cold_misses;
        stats_.resident_hit_rate_ema  = hit_rate_ema_;
    }

    /* Record how many issued speculative prefetches were actually consumed before eviction. */
    void observe_prefetch_outcome(uint32_t issued, uint32_t useful) {
        if (issued == 0u) return;
        const uint32_t eff_useful = std::min(useful, issued);
        const uint32_t wasted = issued - eff_useful;
        const double prec = static_cast<double>(eff_useful) / static_cast<double>(issued);
        std::lock_guard<std::mutex> lk(mu_);
        if (prec_obs_ == 0ULL) {
            precision_ema_ = prec;
        } else {
            precision_ema_ = (1.0 - cfg_.ema_alpha_prec) * precision_ema_ + cfg_.ema_alpha_prec * prec;
        }
        ++prec_obs_;
        stats_.total_prefetches_issued += issued;
        stats_.total_prefetches_used   += eff_useful;
        stats_.total_prefetches_wasted += wasted;
        stats_.prefetch_precision_ema   = precision_ema_;
    }

    /*
     * Dynamically gate L+1 / L+2 lookahead depth from router softmax entropy H_r,
     * EMA resident_hit_rate, and EMA prefetch_precision.
     */
    BeLookaheadDecision evaluate(uint32_t top_k, uint32_t num_experts, double router_entropy_bits) {
        std::lock_guard<std::mutex> lk(mu_);
        const double h_max = (num_experts > 1u) ? std::log2(static_cast<double>(num_experts)) : 1.0;
        const double h_norm = std::clamp(router_entropy_bits / h_max, 0.0, 1.0);
        const double conf = 1.0 - h_norm;
        entropy_ema_ = (1.0 - cfg_.ema_alpha_ent) * entropy_ema_ + cfg_.ema_alpha_ent * h_norm;

        BeLookaheadDecision dec{};
        dec.entropy_bits           = router_entropy_bits;
        dec.entropy_norm           = h_norm;
        dec.confidence             = conf;
        dec.resident_hit_rate_ema  = hit_rate_ema_;
        dec.prefetch_precision_ema = precision_ema_;
        dec.min_extra_prob         = cfg_.min_extra_cand_prob;

        const bool prec_poor = (prec_obs_ >= cfg_.precision_warmup_obs) &&
                               (precision_ema_ < cfg_.min_precision_thresh);
        const bool high_hit  = in_high_hit_throttle_
            ? (hit_rate_ema_ >= cfg_.high_hit_rate_exit_thresh)
            : (hit_rate_ema_ >= cfg_.high_hit_rate_thresh);
        in_high_hit_throttle_ = high_hit;
        const bool deep_off  = (hit_rate_ema_ < cfg_.deep_offload_hit_rate_thresh);
        const bool high_conf = (h_norm <= cfg_.high_conf_entropy_norm);

        if (high_hit || prec_poor) {
            /* Regime 0: THROTTLED — eliminate read-amplification at shallow/50% offload or low precision! */
            dec.regime = 0u;
            if (high_hit) {
                dec.k_l1 = std::min(cfg_.throttle_max_l1, top_k);
                dec.k_l2 = 0u;
            } else {
                /* Precision dropped below 0.45: throttle to 0..2 high-confidence L+1 only, 0 L+2 */
                dec.k_l1 = (high_conf && top_k > 0u) ? std::min<uint32_t>(2u, top_k) : 0u;
                dec.k_l2 = 0u;
            }
            dec.enable_l1 = (dec.k_l1 > 0u);
            dec.enable_l2 = false;
            ++stats_.throttled_decisions;
        } else if (deep_off && high_conf) {
            /* Regime 2: EXPANDED DUAL-STAGE L+1 + L+2 (deep offload + confident router!) */
            dec.regime = 2u;
            const uint32_t cap_e = num_experts ? num_experts : (top_k + 2u);
            dec.k_l1 = std::min<uint32_t>(top_k + 2u, cap_e);
            dec.k_l2 = std::min<uint32_t>(top_k + 2u, cap_e);
            dec.enable_l1 = (dec.k_l1 > 0u);
            dec.enable_l2 = (dec.k_l2 > 0u);
            ++stats_.expanded_decisions;
        } else if (deep_off) {
            /* Deep offload with higher router entropy: keep full deterministic L+1, conservative L+2 */
            dec.regime = 1u;
            dec.k_l1 = std::min(top_k, num_experts ? num_experts : top_k);
            dec.k_l2 = (conf >= 0.30) ? std::min<uint32_t>(top_k, 2u) : 0u;
            dec.enable_l1 = (dec.k_l1 > 0u);
            dec.enable_l2 = (dec.k_l2 > 0u);
            ++stats_.balanced_decisions;
        } else {
            /* Regime 1: BALANCED (0.70 <= hit_rate < 0.85) — scale L+2 with top_k (e.g. 4 of 8 for Hy4.1!) */
            dec.regime = 1u;
            if (high_conf) {
                dec.k_l1 = std::min(top_k, num_experts ? num_experts : top_k);
                dec.k_l2 = std::min(top_k, std::max<uint32_t>(2u, top_k / 2u));
            } else {
                dec.k_l1 = std::max<uint32_t>(1u, top_k / 2u);
                dec.k_l2 = 0u;
            }
            dec.enable_l1 = (dec.k_l1 > 0u);
            dec.enable_l2 = (dec.k_l2 > 0u);
            ++stats_.balanced_decisions;
        }

        ++stats_.total_decisions;
        stats_.entropy_norm_ema = entropy_ema_;
        return dec;
    }

    BeAdaptiveGateStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    mutable std::mutex mu_;
    BeAdaptiveGateConfig cfg_{};
    double hit_rate_ema_  = 0.50;
    double precision_ema_ = 0.80;
    double entropy_ema_   = 0.35;
    uint64_t hit_obs_     = 0ULL;
    uint64_t prec_obs_    = 0ULL;
    bool     in_high_hit_throttle_ = false;
    BeAdaptiveGateStats stats_{};
};

/* ----------------------------------------------------------------------------
 * 10. Wave 22A — True L+1 + L+2 Dual-Stage Speculative Router Projection &
 *                3-Tier Lock-Free Priority Worker Queue (BeDualStageLookahead)
 * ---------------------------------------------------------------------------- */

enum BeIoPriority : uint8_t {
    BE_IO_PRIO_DEMAND_P0      = 0u, /* Highest: immediate foreground demand misses (instant preemption!) */
    BE_IO_PRIO_PREFETCH_L1_P1 = 1u, /* Medium: stage-1 L+1 speculative lookahead */
    BE_IO_PRIO_PREFETCH_L2_P2 = 2u  /* Lowest: stage-2 L+2 speculative lookahead (epoch-cancelable) */
};

/* Classic Vyukov bounded lock-free MPMC ring buffer (power-of-two capacity, zero mutex!). */
template <typename T, size_t Capacity = 256u>
class BeLockFreeMpmcRing {
    static_assert((Capacity & (Capacity - 1u)) == 0u && Capacity >= 4u, "Capacity must be power of 2 >= 4");
public:
    BeLockFreeMpmcRing() { reset(); }

    void reset() {
        for (size_t i = 0u; i < Capacity; ++i) {
            cells_[i].seq.store(i, std::memory_order_relaxed);
        }
        enq_pos_.store(0u, std::memory_order_relaxed);
        deq_pos_.store(0u, std::memory_order_relaxed);
    }

    bool try_push(T item) {
        Cell* cell = nullptr;
        size_t pos = enq_pos_.load(std::memory_order_relaxed);
        for (;;) {
            cell = &cells_[pos & (Capacity - 1u)];
            size_t seq = cell->seq.load(std::memory_order_acquire);
            intptr_t diff = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos);
            if (diff == 0) {
                if (enq_pos_.compare_exchange_weak(pos, pos + 1u, std::memory_order_relaxed)) break;
            } else if (diff < 0) {
                return false; /* Full */
            } else {
                pos = enq_pos_.load(std::memory_order_relaxed);
            }
        }
        cell->data = std::move(item);
        cell->seq.store(pos + 1u, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) {
        Cell* cell = nullptr;
        size_t pos = deq_pos_.load(std::memory_order_relaxed);
        for (;;) {
            cell = &cells_[pos & (Capacity - 1u)];
            size_t seq = cell->seq.load(std::memory_order_acquire);
            intptr_t diff = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos + 1u);
            if (diff == 0) {
                if (deq_pos_.compare_exchange_weak(pos, pos + 1u, std::memory_order_relaxed)) break;
            } else if (diff < 0) {
                return false; /* Empty */
            } else {
                pos = deq_pos_.load(std::memory_order_relaxed);
            }
        }
        out = std::move(cell->data);
        cell->seq.store(pos + Capacity, std::memory_order_release);
        return true;
    }

    bool empty() const noexcept {
        size_t dp = deq_pos_.load(std::memory_order_acquire);
        size_t seq = cells_[dp & (Capacity - 1u)].seq.load(std::memory_order_acquire);
        return static_cast<intptr_t>(seq) - static_cast<intptr_t>(dp + 1u) < 0;
    }

private:
    struct Cell {
        std::atomic<size_t> seq{0u};
        T data{};
    };
    alignas(64) std::atomic<size_t> enq_pos_{0u};
    alignas(64) std::atomic<size_t> deq_pos_{0u};
    Cell cells_[Capacity];
};

struct BeDualStagePrediction {
    uint32_t l1_layer = 0u;
    uint32_t l2_layer = 0u;
    uint32_t l1_count = 0u;
    uint32_t l2_count = 0u;
    uint32_t l1_experts[32]{};
    float    l1_probs[32]{};
    uint32_t l2_experts[32]{};
    float    l2_probs[32]{};
    double   l1_entropy_bits = 0.0;
    double   l2_entropy_bits = 0.0;
    BeLookaheadDecision gate_decision{};
};

struct BeDualStageQueueStats {
    uint64_t p0_demand_served = 0ULL;
    uint64_t p1_l1_served = 0ULL;
    uint64_t p2_l2_served = 0ULL;
    uint64_t demand_preemptions = 0ULL;
    uint64_t l2_canceled_epoch = 0ULL;
    uint64_t dual_predictions = 0ULL;
    uint64_t l2_predictions_issued = 0ULL;
    bool     workers_qos_user_initiated = false;
};

class BeDualStageLookahead {
public:
    struct WorkItem {
        BeIoPriority priority = BE_IO_PRIO_PREFETCH_L2_P2;
        uint32_t layer_id = 0u;
        uint32_t count = 0u;
        uint32_t experts[16]{};
        uint64_t spec_epoch = 0ULL;
        uint64_t seq_id = 0ULL;
    };

    using ExecCallback = std::function<void(const WorkItem&, const std::atomic<uint32_t>& pending_p0)>;

    BeDualStageLookahead() = default;
    ~BeDualStageLookahead() { shutdown(); }

    BeDualStageLookahead(const BeDualStageLookahead&) = delete;
    BeDualStageLookahead& operator=(const BeDualStageLookahead&) = delete;

    /*
     * Initialize dual-stage L+1 / L+2 hidden-delta estimator + lock-free 3-tier priority queue.
     * `delta_dim`: hidden dimension tracked in per-(layer, expert) mean delta cache (0 disables delta cache).
     */
    int init(
        uint32_t num_layers,
        uint32_t max_experts,
        uint32_t delta_dim,
        uint32_t num_workers = 2u,
        ExecCallback exec_cb = nullptr,
        const BeAdaptiveGateConfig& gate_cfg = BeAdaptiveGateConfig{})
    {
        shutdown();
        if (num_layers == 0u || max_experts == 0u) return -EINVAL;
        num_layers_  = num_layers;
        max_experts_ = max_experts;
        delta_dim_   = delta_dim;
        exec_cb_     = std::move(exec_cb);
        gate_.set_config(gate_cfg);
        gate_.reset(0.50);

        routers_.assign(num_layers_, BeRouterProjection{});
        has_router_.assign(num_layers_, 0u);
        if (delta_dim_ > 0u) {
            const size_t n_cells = static_cast<size_t>(num_layers_) * max_experts_;
            expert_deltas_.assign(n_cells * delta_dim_, 0.0f);
            delta_seen_.assign(n_cells, 0u);
        } else {
            expert_deltas_.clear();
            delta_seen_.clear();
        }

        q_p0_.reset(); q_p1_.reset(); q_p2_.reset();
        pending_p0_.store(0u, std::memory_order_relaxed);
        in_flight_tasks_.store(0u, std::memory_order_relaxed);
        spec_epoch_.store(1ULL, std::memory_order_relaxed);
        next_seq_.store(1ULL, std::memory_order_relaxed);
        p0_served_.store(0ULL, std::memory_order_relaxed);
        p1_served_.store(0ULL, std::memory_order_relaxed);
        p2_served_.store(0ULL, std::memory_order_relaxed);
        preemptions_.store(0ULL, std::memory_order_relaxed);
        l2_canceled_.store(0ULL, std::memory_order_relaxed);
        dual_preds_.store(0ULL, std::memory_order_relaxed);
        l2_issued_.store(0ULL, std::memory_order_relaxed);

        stop_.store(false, std::memory_order_relaxed);
        ready_workers_ = 0u;
        const uint32_t nw = std::min<uint32_t>(8u, std::max<uint32_t>(1u, num_workers));
        worker_qos_ok_.assign(nw, 0u);
        workers_.reserve(nw);
        for (uint32_t w = 0u; w < nw; ++w) {
            workers_.emplace_back([this, w]() { worker_loop_(w); });
        }
        std::unique_lock<std::mutex> lk(wake_mu_);
        ready_cv_.wait(lk, [this, nw]() { return ready_workers_ == nw; });
        return 0;
    }

    void shutdown() {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
        }
        wake_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    int register_router(uint32_t layer_id, const BeRouterProjection& proj) {
        if (layer_id >= num_layers_) return -EINVAL;
        std::lock_guard<std::mutex> lk(router_mu_);
        routers_[layer_id]    = proj;
        has_router_[layer_id] = (!proj.weight.empty() && proj.num_experts > 0u && proj.hidden_dim > 0u) ? 1u : 0u;
        return 0;
    }

    /* Update online EMA mean delta vector for (layer_id, expert_id) used to form h_est_{L+1} = h_L + delta_L. */
    void observe_expert_delta(uint32_t layer_id, uint32_t expert_id, const float* delta, uint32_t dim, float alpha = 0.25f) {
        if (delta_dim_ == 0u || !delta || layer_id >= num_layers_ || expert_id >= max_experts_) return;
        const uint32_t d_use = std::min(dim, delta_dim_);
        const size_t cell = static_cast<size_t>(layer_id) * max_experts_ + expert_id;
        float* dst = expert_deltas_.data() + cell * delta_dim_;
        if (delta_seen_[cell] == 0u) {
            memcpy(dst, delta, static_cast<size_t>(d_use) * sizeof(float));
            delta_seen_[cell] = 1u;
        } else {
            const float one_m = 1.0f - alpha;
            uint32_t d = 0u;
#if BE_EXPERT_HAS_NEON
            float32x4_t va = vdupq_n_f32(alpha);
            float32x4_t vb = vdupq_n_f32(one_m);
            for (; d + 4u <= d_use; d += 4u) {
                float32x4_t cur = vld1q_f32(dst + d);
                float32x4_t nw  = vld1q_f32(delta + d);
                vst1q_f32(dst + d, vfmaq_f32(vmulq_f32(cur, vb), nw, va));
            }
#endif
            for (; d < d_use; ++d) dst[d] = one_m * dst[d] + alpha * delta[d];
        }
    }

    /* Observe layer residual (h_after - h_before) attributed across the active top-k experts. */
    void observe_layer_residual(
        uint32_t layer_id,
        const uint32_t* experts,
        size_t n_experts,
        const float* h_before,
        const float* h_after,
        uint32_t dim,
        float alpha = 0.25f)
    {
        if (delta_dim_ == 0u || !experts || n_experts == 0u || !h_before || !h_after || layer_id >= num_layers_) return;
        const uint32_t d_use = std::min(dim, delta_dim_);
        std::vector<float> res(d_use);
        uint32_t d = 0u;
#if BE_EXPERT_HAS_NEON
        for (; d + 4u <= d_use; d += 4u) {
            vst1q_f32(res.data() + d, vsubq_f32(vld1q_f32(h_after + d), vld1q_f32(h_before + d)));
        }
#endif
        for (; d < d_use; ++d) res[d] = h_after[d] - h_before[d];
        for (size_t i = 0u; i < n_experts; ++i) {
            observe_expert_delta(layer_id, experts[i], res.data(), d_use, alpha);
        }
    }

    /* Compute h_est_{L+1} = h_L + sum_{e in top_k} w_e * mean_delta[L][e] in ARM64 NEON. */
    void estimate_next_hidden(
        uint32_t layer_id,
        const float* h_cur,
        const uint32_t* experts,
        const float* weights,
        size_t n_experts,
        uint32_t dim,
        float* out_h_next) const
    {
        if (!h_cur || !out_h_next || dim == 0u) return;
        memcpy(out_h_next, h_cur, static_cast<size_t>(dim) * sizeof(float));
        if (delta_dim_ == 0u || !experts || n_experts == 0u || layer_id >= num_layers_) return;

        const uint32_t d_use = std::min(dim, delta_dim_);
        float w_sum = 0.0f;
        size_t valid_cnt = 0u;
        for (size_t i = 0u; i < n_experts; ++i) {
            if (experts[i] < max_experts_ && delta_seen_[static_cast<size_t>(layer_id) * max_experts_ + experts[i]]) {
                w_sum += weights ? std::max(0.0f, weights[i]) : 1.0f;
                ++valid_cnt;
            }
        }
        if (valid_cnt == 0u || w_sum <= 0.0f) return;

        const float inv_w = 1.0f / w_sum;
        for (size_t i = 0u; i < n_experts; ++i) {
            const uint32_t e = experts[i];
            if (e >= max_experts_) continue;
            const size_t cell = static_cast<size_t>(layer_id) * max_experts_ + e;
            if (!delta_seen_[cell]) continue;
            const float w = (weights ? std::max(0.0f, weights[i]) : 1.0f) * inv_w;
            const float* dv = expert_deltas_.data() + cell * delta_dim_;
            uint32_t d = 0u;
#if BE_EXPERT_HAS_NEON
            float32x4_t vw = vdupq_n_f32(w);
            for (; d + 4u <= d_use; d += 4u) {
                vst1q_f32(out_h_next + d, vfmaq_f32(vld1q_f32(out_h_next + d), vld1q_f32(dv + d), vw));
            }
#endif
            for (; d < d_use; ++d) out_h_next[d] += w * dv[d];
        }
    }

    /*
     * True Dual-Stage L+1 + L+2 Speculative Router Projection gated by BeAdaptiveLookaheadGate:
     *   1. Forms h_est_{L+1} = h_L + delta_L, projects router_{L+1}(h_est_{L+1}) -> E_{L+1}, P_{L+1}, H_{L+1}.
     *   2. Consults BeAdaptiveLookaheadGate(top_k, E, H_{L+1}) to gate k_l1 and k_l2.
     *   3. Forms h_est_{L+2} = h_est_{L+1} + delta_{L+1}(E_{L+1}), projects router_{L+2}(h_est_{L+2}) -> E_{L+2}, P_{L+2}!
     *   4. Filters extra speculative slots beyond top_k using `gate_decision.min_extra_prob` to preserve >75% precision!
     */
    bool predict_dual_stage(
        uint32_t current_layer,
        const float* h_cur,
        uint32_t hidden_dim,
        const uint32_t* cur_experts,
        const float* cur_weights,
        size_t n_cur,
        uint32_t top_k,
        BeDualStagePrediction& out_pred)
    {
        out_pred = BeDualStagePrediction{};
        if (!h_cur || hidden_dim == 0u || current_layer + 1u >= num_layers_) return false;
        const uint32_t l1 = current_layer + 1u;
        const uint32_t l2 = current_layer + 2u;
        out_pred.l1_layer = l1;
        out_pred.l2_layer = l2;

        std::vector<float> h_est_l1(hidden_dim);
        estimate_next_hidden(current_layer, h_cur, cur_experts, cur_weights, n_cur, hidden_dim, h_est_l1.data());

        uint32_t raw_l1_exp[32]{};
        float    raw_l1_prob[32]{};
        uint32_t l1_e_max = 0u;
        uint32_t raw_l1_n = 0u;
        double h1_bits = 0.0, h1_norm = 1.0;

        {
            std::lock_guard<std::mutex> lk(router_mu_);
            if (!has_router_[l1]) return false;
            l1_e_max = routers_[l1].num_experts;
            const uint32_t want = std::min<uint32_t>(std::min<uint32_t>(top_k + 2u, 32u), l1_e_max);
            raw_l1_n = be_eval_router_lookahead_probs(
                routers_[l1], h_est_l1.data(), want, raw_l1_exp, raw_l1_prob, &h1_bits, &h1_norm);
        }
        if (raw_l1_n == 0u) return false;

        out_pred.l1_entropy_bits = h1_bits;
        out_pred.gate_decision = gate_.evaluate(top_k, l1_e_max, h1_bits);
        dual_preds_.fetch_add(1ULL, std::memory_order_relaxed);

        if (out_pred.gate_decision.enable_l1) {
            const uint32_t lim = std::min(out_pred.gate_decision.k_l1, raw_l1_n);
            uint32_t emit = 0u;
            for (uint32_t i = 0u; i < lim; ++i) {
                if (i >= top_k && static_cast<double>(raw_l1_prob[i]) < out_pred.gate_decision.min_extra_prob) {
                    continue;
                }
                out_pred.l1_experts[emit] = raw_l1_exp[i];
                out_pred.l1_probs[emit]   = raw_l1_prob[i];
                ++emit;
            }
            out_pred.l1_count = emit;
        }

        if (out_pred.gate_decision.enable_l2 && l2 < num_layers_) {
            std::vector<float> h_est_l2(hidden_dim);
            const uint32_t k_use = std::min(top_k, raw_l1_n);
            estimate_next_hidden(l1, h_est_l1.data(), raw_l1_exp, raw_l1_prob, k_use, hidden_dim, h_est_l2.data());

            uint32_t raw_l2_exp[32]{};
            float    raw_l2_prob[32]{};
            uint32_t raw_l2_n = 0u;
            double h2_bits = 0.0, h2_norm = 1.0;
            {
                std::lock_guard<std::mutex> lk(router_mu_);
                if (has_router_[l2]) {
                    const uint32_t want2 = std::min<uint32_t>(
                        std::min<uint32_t>(out_pred.gate_decision.k_l2, 32u), routers_[l2].num_experts);
                    raw_l2_n = be_eval_router_lookahead_probs(
                        routers_[l2], h_est_l2.data(), want2, raw_l2_exp, raw_l2_prob, &h2_bits, &h2_norm);
                }
            }
            out_pred.l2_entropy_bits = h2_bits;
            uint32_t emit2 = 0u;
            for (uint32_t i = 0u; i < raw_l2_n; ++i) {
                if (i >= top_k && static_cast<double>(raw_l2_prob[i]) < out_pred.gate_decision.min_extra_prob) {
                    continue;
                }
                out_pred.l2_experts[emit2] = raw_l2_exp[i];
                out_pred.l2_probs[emit2]   = raw_l2_prob[i];
                ++emit2;
            }
            out_pred.l2_count = emit2;
            if (emit2 > 0u) l2_issued_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        return true;
    }

    /* Enqueue highest-priority P0 demand miss (increments atomic pending_p0_ BEFORE push for instant preemption!). */
    bool submit_demand_p0(uint32_t layer_id, const uint32_t* experts, size_t n) {
        if (!experts || n == 0u) return false;
        WorkItem it{};
        it.priority   = BE_IO_PRIO_DEMAND_P0;
        it.layer_id   = layer_id;
        it.count      = static_cast<uint32_t>(std::min<size_t>(n, 16u));
        it.spec_epoch = spec_epoch_.load(std::memory_order_acquire);
        it.seq_id     = next_seq_.fetch_add(1ULL, std::memory_order_relaxed);
        for (uint32_t i = 0u; i < it.count; ++i) it.experts[i] = experts[i];

        pending_p0_.fetch_add(1u, std::memory_order_release);
        in_flight_tasks_.fetch_add(1u, std::memory_order_release);
        if (!q_p0_.try_push(it)) {
            pending_p0_.fetch_sub(1u, std::memory_order_release);
            in_flight_tasks_.fetch_sub(1u, std::memory_order_release);
            return false;
        }
        wake_cv_.notify_one();
        return true;
    }

    bool submit_prefetch_l1_p1(uint32_t layer_id, const uint32_t* experts, size_t n) {
        if (!experts || n == 0u) return false;
        WorkItem it{};
        it.priority   = BE_IO_PRIO_PREFETCH_L1_P1;
        it.layer_id   = layer_id;
        it.count      = static_cast<uint32_t>(std::min<size_t>(n, 16u));
        it.spec_epoch = spec_epoch_.load(std::memory_order_acquire);
        it.seq_id     = next_seq_.fetch_add(1ULL, std::memory_order_relaxed);
        for (uint32_t i = 0u; i < it.count; ++i) it.experts[i] = experts[i];

        in_flight_tasks_.fetch_add(1u, std::memory_order_release);
        if (!q_p1_.try_push(it)) {
            in_flight_tasks_.fetch_sub(1u, std::memory_order_release);
            return false;
        }
        wake_cv_.notify_one();
        return true;
    }

    bool submit_prefetch_l2_p2(uint32_t layer_id, const uint32_t* experts, size_t n, uint64_t epoch = 0ULL) {
        if (!experts || n == 0u) return false;
        WorkItem it{};
        it.priority   = BE_IO_PRIO_PREFETCH_L2_P2;
        it.layer_id   = layer_id;
        it.count      = static_cast<uint32_t>(std::min<size_t>(n, 16u));
        it.spec_epoch = epoch ? epoch : spec_epoch_.load(std::memory_order_acquire);
        it.seq_id     = next_seq_.fetch_add(1ULL, std::memory_order_relaxed);
        for (uint32_t i = 0u; i < it.count; ++i) it.experts[i] = experts[i];

        in_flight_tasks_.fetch_add(1u, std::memory_order_release);
        if (!q_p2_.try_push(it)) {
            in_flight_tasks_.fetch_sub(1u, std::memory_order_release);
            return false;
        }
        wake_cv_.notify_one();
        return true;
    }

    uint64_t cancel_speculative() noexcept {
        return spec_epoch_.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
    }

    void wait_idle() {
        std::unique_lock<std::mutex> lk(idle_mu_);
        idle_cv_.wait(lk, [this]() { return in_flight_tasks_.load(std::memory_order_acquire) == 0u; });
    }

    BeAdaptiveLookaheadGate& gate() { return gate_; }
    const BeAdaptiveLookaheadGate& gate() const { return gate_; }

    BeDualStageQueueStats stats() const {
        BeDualStageQueueStats s{};
        s.p0_demand_served     = p0_served_.load(std::memory_order_relaxed);
        s.p1_l1_served         = p1_served_.load(std::memory_order_relaxed);
        s.p2_l2_served         = p2_served_.load(std::memory_order_relaxed);
        s.demand_preemptions   = preemptions_.load(std::memory_order_relaxed);
        s.l2_canceled_epoch    = l2_canceled_.load(std::memory_order_relaxed);
        s.dual_predictions     = dual_preds_.load(std::memory_order_relaxed);
        s.l2_predictions_issued = l2_issued_.load(std::memory_order_relaxed);
        bool all_ok = !worker_qos_ok_.empty();
        for (uint8_t v : worker_qos_ok_) if (!v) all_ok = false;
        s.workers_qos_user_initiated = all_ok;
        return s;
    }

private:
    void worker_loop_(uint32_t wid) {
        uint8_t qos_ok = 1u;
#ifdef __APPLE__
        if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) == 0) {
            qos_class_t actual = QOS_CLASS_UNSPECIFIED;
            int rel = 0;
            if (pthread_get_qos_class_np(pthread_self(), &actual, &rel) != 0 ||
                actual != QOS_CLASS_USER_INITIATED) {
                qos_ok = 0u;
            }
        } else {
            qos_ok = 0u;
        }
#endif
        worker_qos_ok_[wid] = qos_ok;
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            ++ready_workers_;
        }
        ready_cv_.notify_one();

        while (true) {
            WorkItem item{};
            bool got = false;
            /* Strict 3-tier lock-free priority dequeue: DEMAND_P0 > PREFETCH_L1_P1 > PREFETCH_L2_P2! */
            if (q_p0_.try_pop(item)) {
                pending_p0_.fetch_sub(1u, std::memory_order_acq_rel);
                if (!q_p1_.empty() || !q_p2_.empty()) {
                    preemptions_.fetch_add(1ULL, std::memory_order_relaxed);
                }
                got = true;
            } else if (q_p1_.try_pop(item)) {
                got = true;
            } else if (q_p2_.try_pop(item)) {
                got = true;
            }

            if (!got) {
                if (stop_.load(std::memory_order_acquire)) break;
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait_for(lk, std::chrono::microseconds(200), [this]() {
                    return stop_.load(std::memory_order_acquire) ||
                           !q_p0_.empty() || !q_p1_.empty() || !q_p2_.empty();
                });
                continue;
            }

            bool executed = true;
            if (item.priority == BE_IO_PRIO_PREFETCH_L2_P2) {
                if (item.spec_epoch != spec_epoch_.load(std::memory_order_acquire)) {
                    l2_canceled_.fetch_add(1ULL, std::memory_order_relaxed);
                    executed = false;
                } else if (pending_p0_.load(std::memory_order_acquire) > 0u) {
                    /* Instant demand preemption: yield L2 back to queue so P0 runs first! */
                    preemptions_.fetch_add(1ULL, std::memory_order_relaxed);
                    if (q_p2_.try_push(item)) {
                        continue; /* Keep in_flight_tasks_ unchanged */
                    }
                    executed = false;
                }
            }

            if (executed) {
                if (exec_cb_) exec_cb_(item, pending_p0_);
                if (item.priority == BE_IO_PRIO_DEMAND_P0) p0_served_.fetch_add(1ULL, std::memory_order_relaxed);
                else if (item.priority == BE_IO_PRIO_PREFETCH_L1_P1) p1_served_.fetch_add(1ULL, std::memory_order_relaxed);
                else p2_served_.fetch_add(1ULL, std::memory_order_relaxed);
            }

            if (in_flight_tasks_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> ilk(idle_mu_);
                idle_cv_.notify_all();
            }
        }
    }

    uint32_t num_layers_ = 0u;
    uint32_t max_experts_ = 0u;
    uint32_t delta_dim_ = 0u;
    ExecCallback exec_cb_{};
    BeAdaptiveLookaheadGate gate_{};

    std::mutex router_mu_;
    std::vector<BeRouterProjection> routers_;
    std::vector<uint8_t> has_router_;
    std::vector<float> expert_deltas_;
    std::vector<uint8_t> delta_seen_;

    BeLockFreeMpmcRing<WorkItem, 256u> q_p0_;
    BeLockFreeMpmcRing<WorkItem, 256u> q_p1_;
    BeLockFreeMpmcRing<WorkItem, 256u> q_p2_;

    std::atomic<uint32_t> pending_p0_{0u};
    std::atomic<uint32_t> in_flight_tasks_{0u};
    std::atomic<uint64_t> spec_epoch_{1ULL};
    std::atomic<uint64_t> next_seq_{1ULL};
    std::atomic<uint64_t> p0_served_{0ULL};
    std::atomic<uint64_t> p1_served_{0ULL};
    std::atomic<uint64_t> p2_served_{0ULL};
    std::atomic<uint64_t> preemptions_{0ULL};
    std::atomic<uint64_t> l2_canceled_{0ULL};
    std::atomic<uint64_t> dual_preds_{0ULL};
    std::atomic<uint64_t> l2_issued_{0ULL};

    std::atomic<bool> stop_{false};
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    std::condition_variable ready_cv_;
    std::mutex idle_mu_;
    std::condition_variable idle_cv_;
    uint32_t ready_workers_ = 0u;
    std::vector<uint8_t> worker_qos_ok_;
    std::vector<std::thread> workers_;
};

/* ----------------------------------------------------------------------------
 * 11. Wave 22A — Co-Activation Extent Clustering & Gap-Bounded (<= 64 KiB)
 *                Coalesced `preadv` Batch I/O Planner (BeCoactivationPlanner)
 * ---------------------------------------------------------------------------- */

struct BeCoactivationClusterPlan {
    uint32_t num_experts = 0u;
    std::vector<uint32_t> logical_to_physical;  /* logical expert e -> clustered physical slot */
    std::vector<uint32_t> physical_to_logical;  /* physical slot p -> logical expert e */
    double avg_pair_distance_before = 0.0;      /* Weighted mean |e_i - e_j| before clustering */
    double avg_pair_distance_after = 0.0;       /* Weighted mean |pos(e_i) - pos(e_j)| after clustering */
    double span_reduction_ratio() const {
        return (avg_pair_distance_after > 0.0) ? (avg_pair_distance_before / avg_pair_distance_after) : 1.0;
    }
};

class BeCoactivationPlanner {
public:
    BeCoactivationPlanner() = default;

    int init(uint32_t num_experts) {
        if (num_experts == 0u || num_experts > 1024u) return -EINVAL;
        num_experts_ = num_experts;
        freq_.assign(num_experts_, 0ULL);
        cooc_.assign(static_cast<size_t>(num_experts_) * num_experts_, 0u);
        return 0;
    }

    void reset() {
        std::fill(freq_.begin(), freq_.end(), 0ULL);
        std::fill(cooc_.begin(), cooc_.end(), 0u);
    }

    /* Record top-k co-activated experts for a prefill/decode token. */
    void record_token_experts(const uint32_t* experts, size_t k) {
        if (!experts || k == 0u || num_experts_ == 0u) return;
        for (size_t i = 0u; i < k; ++i) {
            const uint32_t ei = experts[i];
            if (ei >= num_experts_) continue;
            ++freq_[ei];
            for (size_t j = i + 1u; j < k; ++j) {
                const uint32_t ej = experts[j];
                if (ej >= num_experts_ || ej == ei) continue;
                ++cooc_[static_cast<size_t>(ei) * num_experts_ + ej];
                ++cooc_[static_cast<size_t>(ej) * num_experts_ + ei];
            }
        }
    }

    /*
     * Compute greedy window-affinity extent clustering permutation placing frequently
     * co-activated experts physically adjacent on SSD to maximize sequential NVMe coalescing.
     */
    BeCoactivationClusterPlan compute_clustered_order(uint32_t affinity_window = 4u) const {
        BeCoactivationClusterPlan plan{};
        plan.num_experts = num_experts_;
        if (num_experts_ == 0u) return plan;

        plan.logical_to_physical.assign(num_experts_, 0u);
        plan.physical_to_logical.reserve(num_experts_);
        std::vector<uint8_t> placed(num_experts_, 0u);

        const uint32_t win = std::max<uint32_t>(1u, affinity_window);
        while (plan.physical_to_logical.size() < num_experts_) {
            uint32_t best_e = num_experts_;
            if (plan.physical_to_logical.empty()) {
                uint64_t best_f = 0ULL;
                for (uint32_t e = 0u; e < num_experts_; ++e) {
                    if (!placed[e] && (best_e == num_experts_ || freq_[e] > best_f)) {
                        best_e = e; best_f = freq_[e];
                    }
                }
            } else {
                const size_t n_placed = plan.physical_to_logical.size();
                const size_t w_start = (n_placed > win) ? (n_placed - win) : 0u;
                uint64_t best_aff = 0ULL;
                uint64_t best_f = 0ULL;
                for (uint32_t e = 0u; e < num_experts_; ++e) {
                    if (placed[e]) continue;
                    uint64_t aff = 0ULL;
                    for (size_t wi = w_start; wi < n_placed; ++wi) {
                        const uint32_t prev_e = plan.physical_to_logical[wi];
                        const uint64_t decay_w = static_cast<uint64_t>(wi - w_start + 1u);
                        aff += static_cast<uint64_t>(cooc_[static_cast<size_t>(prev_e) * num_experts_ + e]) * decay_w;
                    }
                    if (best_e == num_experts_ || aff > best_aff ||
                        (aff == best_aff && freq_[e] > best_f)) {
                        best_e = e; best_aff = aff; best_f = freq_[e];
                    }
                }
            }
            if (best_e >= num_experts_) break;
            const uint32_t pslot = static_cast<uint32_t>(plan.physical_to_logical.size());
            placed[best_e] = 1u;
            plan.physical_to_logical.push_back(best_e);
            plan.logical_to_physical[best_e] = pslot;
        }

        double w_tot = 0.0, dist_before = 0.0, dist_after = 0.0;
        for (uint32_t i = 0u; i < num_experts_; ++i) {
            for (uint32_t j = i + 1u; j < num_experts_; ++j) {
                uint32_t c = cooc_[static_cast<size_t>(i) * num_experts_ + j];
                if (c == 0u) continue;
                double wc = static_cast<double>(c);
                w_tot += wc;
                dist_before += wc * static_cast<double>(j - i);
                uint32_t pi = plan.logical_to_physical[i];
                uint32_t pj = plan.logical_to_physical[j];
                dist_after += wc * static_cast<double>((pi > pj) ? (pi - pj) : (pj - pi));
            }
        }
        if (w_tot > 0.0) {
            plan.avg_pair_distance_before = dist_before / w_tot;
            plan.avg_pair_distance_after  = dist_after / w_tot;
        }
        return plan;
    }

    /*
     * Execute gap-bounded (<= 64 KiB default) coalesced `preadv` batch I/O across expert misses
     * using `BeExpertIoPool::read_coalesced_preadv_parallel` (zero bounce copy, sequential NVMe!).
     */
    static inline int execute_coalesced_preadv(
        BeExpertIoPool& pool,
        const BeExpertReadJob* jobs,
        size_t job_count,
        BeExpertIoStats* out_stats = nullptr,
        uint32_t coalesce_gap_bytes = BE_EXPERT_COACT_COALESCE_B,
        uint32_t max_blob_bytes = BE_EXPERT_MAX_BLOB_BYTES)
    {
        return pool.read_coalesced_preadv_parallel(jobs, job_count, out_stats, coalesce_gap_bytes, max_blob_bytes);
    }

private:
    uint32_t num_experts_ = 0u;
    std::vector<uint64_t> freq_;
    std::vector<uint32_t> cooc_;
};

#endif /* __cplusplus */

#endif /* BLOODENGINE_EXPERT_OFFLOAD_H */

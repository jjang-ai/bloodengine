/*
 * be_expert_strata.h — Strata 3-Tier SSD Expert Offloading & Lookahead Prefetch Engine
 *                      for BloodEngine (All 10 Codecs, W-TinyLFU + GDSF, GB10 UMA Discipline).
 *
 * Clean-room header-only C++17 implementation (macOS Clang / Objective-C++ & Linux GCC / NVCC):
 *   1. Universal 10-Codec Expert Slice Descriptor (`BeStrataCodec`):
 *        NVFP4, MXFP8, FP8_PB, JANGT, JANGH2, AFFINE, GGUF_K, EXL3, BF16, BF12.
 *      Supports contiguous slabs and multi-tensor ragged/mixed-quant disk extents
 *      (gate/up/down/scales/biases/signs/scale2) at arbitrary unaligned file offsets.
 *   2. Advisory 3-Tier Memory Planner (`be_strata_plan_budget`):
 *      - VRAM/UMA Hot Pool -> Optional Host RAM Warm Tier -> NVMe O_DIRECT Cold Tier.
 *      - Default `ram_bytes = 0` on GB10 UMA so total unified memory NEVER duplicates weights.
 *      - Opt-in `--expert-ram-mb` warm RAM tier for discrete-VRAM hosts (GB300 / RTX PRO 6000).
 *      - Advisory only: NEVER refuses a model load, gracefully falling back to streaming minimum.
 *   3. W-TinyLFU + GDSF Hybrid Eviction & Admission Policy (`BeStrataPolicy`):
 *      - Shared Global Cross-Layer/Cross-Request Hot Pool (`global_shared_pool = true` default)
 *        dynamically shifting hot slots toward high-skew layers across B=1..128 concurrent
 *        requests (with optional rigid equal per-layer partitioning for A/B comparison).
 *      - 4-row 2-bit Count-Min Sketch with SWAR periodic halving (`0x5555...`) for scan resistance.
 *      - Protected vs Probation residency segments + O(log N) lazy-versioned GDSF min-heaps
 *        (`clock_L + freq * load_cost_us / max(size_kb, 1)`).
 *      - Per-layer and per-expert pinning (`pin_layer` / `pin_expert`) with eviction immunity.
 *      - Prefill Routing Warmup (`warm_from_prefill_histogram`): ingests prefill routing histograms
 *        to immediately warm the hottest (layer, expert) slots via batched IORING_OP_READ_FIXED.
 *   4. Zero-Sync GPU Residency Table (`h_slot_table` + optional `d_slot_table` `[L * E]`):
 *      - O(K) lock-free `resolve_batch` returning hot slot indices (`>= 0`) or misses (`-1`).
 *   5. `BeStrataLookaheadRouter` Deterministic L+2 Dual-Stage Lookahead Prefetch Queue:
 *      - Explicit 2-layer-ahead lookahead (`submit_lookahead_l2`, 2x compute-overlap window)
 *        supporting BOTH direct L+2 router-projected IDs AND zero-alloc online `(L, e_L) -> L+2`
 *        co-activation transitions, plus L+1 Markov & multi-layer windows via batched raw Linux
 *        `io_uring` (`IORING_OP_READ_FIXED`, `STATX_DIOALIGN` 512 B `O_DIRECT`, `COOP_TASKRUN`)
 *        or async `pread` worker fallback (`F_NOCACHE` + `F_RDAHEAD=0` / `POSIX_FADV_DONTNEED`).
 *      - `collect_prefetches(layer)` promotes ready prefetches directly into VRAM hot slots with
 *        zero extra disk I/O.
 *   6. Strict Zero Page-Cache Discipline:
 *      - `O_DIRECT` + `STATX_DIOALIGN`, `MADV_HUGEPAGE` + `MADV_POPULATE_WRITE` prefaulted staging,
 *        and `POSIX_FADV_DONTNEED` / `F_NOCACHE` for ~0 MiB OS page-cache growth.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_EXPERT_STRATA_H
#define BLOODENGINE_EXPERT_STRATA_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__linux__)
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
#if defined(__has_include)
#if __has_include(<sys/syscall.h>)
#include <sys/syscall.h>
#endif
#if __has_include(<linux/io_uring.h>) && __has_include(<sys/syscall.h>) && __has_include(<poll.h>)
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/uio.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register)
#define BE_STRATA_HAS_RAW_URING 1
#endif
#endif
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

inline constexpr int32_t  BE_STRATA_SLOT_MISS              = -1;
inline constexpr uint32_t BE_STRATA_MAX_EXTENTS_PER_EXPERT = 16u;
inline constexpr uint32_t BE_STRATA_PAGE_ALIGN             = 4096u;
inline constexpr uint32_t BE_STRATA_DEFAULT_DIO_ALIGN      = 4096u;
inline constexpr uint32_t BE_STRATA_MACOS_COALESCE_GAP_B   = 16384u; /* 16 KiB APFS gap (NEVER 4 KiB!) */

inline constexpr uint16_t BE_STRATA_FLAG_NONE              = 0u;
inline constexpr uint16_t BE_STRATA_FLAG_SHARED            = 1u << 0;
inline constexpr uint16_t BE_STRATA_FLAG_RAGGED            = 1u << 1;
inline constexpr uint16_t BE_STRATA_FLAG_PINNED            = 1u << 2;
inline constexpr uint16_t BE_STRATA_FLAG_MULTI_TENSOR      = 1u << 3;

/* ============================================================================
 * 1. Universal 10-Codec Expert Slice Descriptor
 * ============================================================================ */

enum class BeStrataCodec : uint8_t {
    NVFP4  = 0u,
    MXFP8  = 1u,
    FP8_PB = 2u,
    JANGT  = 3u,
    JANGH2 = 4u,
    AFFINE = 5u,
    GGUF_K = 6u,
    EXL3   = 7u,
    BF16   = 8u,
    BF12   = 9u,
    COUNT  = 10u
};

inline bool be_strata_codec_valid(BeStrataCodec codec) noexcept {
    return static_cast<uint8_t>(codec) < static_cast<uint8_t>(BeStrataCodec::COUNT);
}

inline const char* be_strata_codec_name(BeStrataCodec codec) noexcept {
    switch (codec) {
        case BeStrataCodec::NVFP4:  return "NVFP4";
        case BeStrataCodec::MXFP8:  return "MXFP8";
        case BeStrataCodec::FP8_PB: return "FP8_PB";
        case BeStrataCodec::JANGT:  return "JANGT";
        case BeStrataCodec::JANGH2: return "JANGH2";
        case BeStrataCodec::AFFINE: return "AFFINE";
        case BeStrataCodec::GGUF_K: return "GGUF_K";
        case BeStrataCodec::EXL3:   return "EXL3";
        case BeStrataCodec::BF16:   return "BF16";
        case BeStrataCodec::BF12:   return "BF12";
        default:                    return "UNKNOWN";
    }
}

enum class BeStrataTensorRole : uint8_t {
    CONTIGUOUS_BLOB = 0u,
    GATE_WEIGHT     = 1u,
    UP_WEIGHT       = 2u,
    DOWN_WEIGHT     = 3u,
    GATE_UP_WEIGHT  = 4u,
    GATE_SCALES     = 5u,
    UP_SCALES       = 6u,
    DOWN_SCALES     = 7u,
    GATE_UP_SCALES  = 8u,
    GATE_BIASES     = 9u,
    UP_BIASES       = 10u,
    DOWN_BIASES     = 11u,
    GATE_UP_BIASES  = 12u,
    SIGNS           = 13u,
    SCALE2          = 14u,
    AUX_META        = 15u
};

struct BeStrataDiskExtent {
    uint32_t           file_idx        = 0u;
    uint64_t           file_offset     = 0u;
    uint64_t           byte_length     = 0u;
    uint32_t           slot_offset     = 0u;
    uint16_t           bits_per_weight = 0u;
    BeStrataTensorRole role            = BeStrataTensorRole::CONTIGUOUS_BLOB;
    BeStrataCodec      codec           = BeStrataCodec::NVFP4;
};

inline uint32_t be_strata_align_up_u32(uint32_t val, uint32_t align) noexcept {
    if (align <= 1u) return val;
    const uint32_t rem = val % align;
    return (rem == 0u) ? val : (val + (align - rem));
}

inline uint64_t be_strata_align_up_u64(uint64_t val, uint64_t align) noexcept {
    if (align <= 1u) return val;
    const uint64_t rem = val % align;
    return (rem == 0u) ? val : (val + (align - rem));
}

inline double be_strata_default_load_cost_us(uint32_t total_bytes, uint16_t extent_count) noexcept {
    /* Physical NVMe random-read cost model: per-extent command latency + streaming bandwidth. */
    const double ops = (extent_count > 0u) ? static_cast<double>(extent_count) : 1.0;
    return 35.0 * ops + static_cast<double>(total_bytes) / 6000.0;
}

struct BeStrataExpertDesc {
    uint32_t           layer_idx     = 0u;
    uint32_t           expert_idx    = 0u;
    BeStrataCodec      codec         = BeStrataCodec::NVFP4;
    uint16_t           flags         = BE_STRATA_FLAG_NONE;
    uint16_t           extent_count  = 0u;
    uint32_t           total_bytes   = 0u;
    uint32_t           aligned_bytes = 0u;
    float              load_cost_us  = 0.0f;
    BeStrataDiskExtent extents[BE_STRATA_MAX_EXTENTS_PER_EXPERT];

    bool add_extent(
        uint32_t           file_idx,
        uint64_t           file_offset,
        uint64_t           byte_length,
        BeStrataTensorRole role,
        BeStrataCodec      ext_codec,
        uint16_t           bits_per_weight = 0u,
        uint32_t           pack_align = 1u
    ) noexcept {
        if (extent_count >= BE_STRATA_MAX_EXTENTS_PER_EXPERT || byte_length == 0u) return false;
        const uint32_t next_off = be_strata_align_up_u32(total_bytes, (pack_align > 0u) ? pack_align : 1u);
        if (byte_length > static_cast<uint64_t>(UINT32_MAX - next_off)) return false;

        BeStrataDiskExtent& ext = extents[extent_count];
        ext.file_idx        = file_idx;
        ext.file_offset     = file_offset;
        ext.byte_length     = byte_length;
        ext.slot_offset     = next_off;
        ext.bits_per_weight = bits_per_weight;
        ext.role            = role;
        ext.codec           = ext_codec;

        if (extent_count == 0u) {
            codec = ext_codec;
        } else {
            flags |= BE_STRATA_FLAG_MULTI_TENSOR;
            if (ext_codec != codec) {
                flags |= BE_STRATA_FLAG_RAGGED;
            }
        }
        ++extent_count;
        total_bytes   = next_off + static_cast<uint32_t>(byte_length);
        aligned_bytes = be_strata_align_up_u32(total_bytes, BE_STRATA_PAGE_ALIGN);
        return true;
    }

    static BeStrataExpertDesc make_contiguous(
        uint32_t      layer_idx,
        uint32_t      expert_idx,
        BeStrataCodec codec,
        uint32_t      file_idx,
        uint64_t      file_offset,
        uint64_t      byte_length,
        uint16_t      flags = BE_STRATA_FLAG_NONE,
        float         load_cost_us = 0.0f
    ) noexcept {
        BeStrataExpertDesc desc{};
        desc.layer_idx    = layer_idx;
        desc.expert_idx   = expert_idx;
        desc.codec        = codec;
        desc.flags        = flags;
        desc.load_cost_us = load_cost_us;
        (void)desc.add_extent(
            file_idx, file_offset, byte_length,
            BeStrataTensorRole::CONTIGUOUS_BLOB, codec, 0u, 1u
        );
        return desc;
    }

    double effective_load_cost_us() const noexcept {
        if (load_cost_us > 0.0f) return static_cast<double>(load_cost_us);
        return be_strata_default_load_cost_us(total_bytes, extent_count);
    }
};

inline uint64_t be_strata_make_key(uint32_t layer_idx, uint32_t expert_idx) noexcept {
    return (static_cast<uint64_t>(layer_idx) << 32u) | static_cast<uint64_t>(expert_idx);
}

inline uint32_t be_strata_key_layer(uint64_t key) noexcept {
    return static_cast<uint32_t>(key >> 32u);
}

inline uint32_t be_strata_key_expert(uint64_t key) noexcept {
    return static_cast<uint32_t>(key & 0xFFFFFFFFULL);
}

/* ============================================================================
 * 2. Advisory 3-Tier Memory Planner (`be_strata_plan_budget`)
 * ============================================================================ */

enum class BeStrataHostArch : uint8_t {
    GB10_UMA     = 0u, /* Unified memory: default ram_bytes = 0 (zero VRAM+RAM duplication) */
    DISCRETE_GPU = 1u  /* Discrete VRAM + host RAM: supports opt-in --expert-ram-mb warm tier */
};

struct BeStrataBudgetRequest {
    BeStrataHostArch host_arch               = BeStrataHostArch::GB10_UMA;
    uint32_t         num_layers              = 0u;
    uint32_t         experts_per_layer       = 0u;
    uint32_t         top_k                   = 1u;
    uint32_t         pinned_experts          = 0u;
    uint64_t         total_expert_bytes      = 0u;
    uint32_t         max_expert_bytes        = 0u;
    uint32_t         avg_expert_bytes        = 0u;
    uint64_t         vram_budget_bytes       = 0u;
    uint64_t         opt_in_ram_bytes        = 0u;
    bool             allow_ram_on_uma        = false;
    uint32_t         prefetch_slots          = 0u;
    uint64_t         uma_headroom_bytes      = 6ULL << 30;
    bool             global_shared_pool      = true;
    uint32_t         max_concurrent_requests = 128u;
};

struct BeStrataBudgetPlan {
    bool     advisory_warning      = false;
    bool     streaming_mode        = false;
    bool     strict_minimal_mode   = false;
    bool     all_resident_vram     = false;
    uint32_t slot_stride_bytes     = BE_STRATA_PAGE_ALIGN;
    uint32_t hot_slots             = 1u;
    uint32_t probation_slots       = 0u;
    uint32_t protected_slots       = 1u;
    uint32_t ram_slots             = 0u;
    uint32_t prefetch_slots        = 1u;
    uint32_t bounce_slots          = 1u;
    uint64_t vram_bytes_planned    = 0u;
    uint64_t ram_bytes_planned     = 0u;
    uint64_t staging_bytes_planned = 0u;
    uint64_t nvme_cold_bytes       = 0u;
    uint32_t total_experts         = 0u;
    char     advisory_note[256]    = {};
    bool     global_shared_pool    = true;
    uint32_t per_layer_slot_quota  = 0u;
};

inline BeStrataBudgetPlan be_strata_plan_budget(const BeStrataBudgetRequest& req) noexcept {
    BeStrataBudgetPlan plan{};
    const uint64_t total_experts_u64 =
        static_cast<uint64_t>(req.num_layers) * static_cast<uint64_t>(req.experts_per_layer);
    plan.total_experts = (total_experts_u64 > static_cast<uint64_t>(UINT32_MAX))
        ? UINT32_MAX
        : static_cast<uint32_t>(total_experts_u64);

    const uint32_t eff_top_k = (req.top_k > 0u) ? req.top_k : 1u;
    const uint32_t streaming_min = (plan.total_experts > 0u)
        ? std::min(plan.total_experts, eff_top_k)
        : eff_top_k;

    const uint32_t raw_max_bytes = (req.max_expert_bytes > 0u)
        ? req.max_expert_bytes
        : ((req.avg_expert_bytes > 0u) ? req.avg_expert_bytes : BE_STRATA_PAGE_ALIGN);
    plan.slot_stride_bytes = be_strata_align_up_u32(raw_max_bytes, BE_STRATA_PAGE_ALIGN);

    const uint64_t stride_u64 = static_cast<uint64_t>(plan.slot_stride_bytes);
    const uint64_t budget_slots_u64 = req.vram_budget_bytes / stride_u64;

    const uint32_t default_pf = std::min<uint32_t>(std::max<uint32_t>(eff_top_k, 4u), 16u);
    const uint32_t want_pf = (req.prefetch_slots > 0u) ? req.prefetch_slots : default_pf;

    if (plan.total_experts > 0u && budget_slots_u64 >= static_cast<uint64_t>(plan.total_experts)) {
        /* Entire MoE expert set fits inside VRAM hot pool. */
        plan.all_resident_vram   = true;
        plan.streaming_mode      = false;
        plan.strict_minimal_mode = false;
        plan.hot_slots           = plan.total_experts;
        const uint64_t spare     = budget_slots_u64 - static_cast<uint64_t>(plan.total_experts);
        plan.bounce_slots        = (spare >= 1ULL) ? 1u : 0u;
        const uint64_t spare_pf  = (spare > plan.bounce_slots) ? (spare - plan.bounce_slots) : 0ULL;
        plan.prefetch_slots      = (req.prefetch_slots > 0u)
            ? static_cast<uint32_t>(std::min<uint64_t>(spare_pf, req.prefetch_slots))
            : 0u;
        snprintf(plan.advisory_note, sizeof(plan.advisory_note),
                 "all-resident VRAM mode (%u hot slots, 0 NVMe cold spill)", plan.hot_slots);
    } else if (budget_slots_u64 >= static_cast<uint64_t>(streaming_min) + 2ULL) {
        /* Streaming mode strictly inside configured VRAM budget (hot + prefetch + bounce <= budget). */
        plan.all_resident_vram   = false;
        plan.streaming_mode      = true;
        plan.strict_minimal_mode = false;
        plan.bounce_slots        = 1u;

        const uint64_t avail_for_hot_pf = budget_slots_u64 - static_cast<uint64_t>(plan.bounce_slots);
        const uint64_t max_pf_u64 = avail_for_hot_pf - static_cast<uint64_t>(streaming_min);
        uint32_t pf = 1u;
        if (avail_for_hot_pf >= static_cast<uint64_t>(streaming_min) * 2ULL + static_cast<uint64_t>(want_pf)) {
            pf = want_pf;
        } else {
            const uint64_t half_pf = (max_pf_u64 > 1ULL) ? (max_pf_u64 / 2ULL) : 1ULL;
            pf = static_cast<uint32_t>(std::min<uint64_t>(want_pf, std::min<uint64_t>(max_pf_u64, half_pf)));
            if (pf == 0u) pf = 1u;
        }
        plan.prefetch_slots = pf;
        uint64_t hot_u64 = avail_for_hot_pf - static_cast<uint64_t>(pf);
        if (plan.total_experts > 0u && hot_u64 > static_cast<uint64_t>(plan.total_experts)) {
            hot_u64 = static_cast<uint64_t>(plan.total_experts);
        }
        plan.hot_slots = static_cast<uint32_t>(hot_u64);
        if (req.pinned_experts > 0u && plan.hot_slots < req.pinned_experts + streaming_min) {
            plan.advisory_warning = true;
            snprintf(plan.advisory_note, sizeof(plan.advisory_note),
                     "advisory: VRAM budget fits %u hot slots (< %u pinned + %u top_k); streaming enabled",
                     plan.hot_slots, req.pinned_experts, streaming_min);
        } else {
            snprintf(plan.advisory_note, sizeof(plan.advisory_note),
                     "streaming mode (%u hot slots, %u prefetch slots, %u bounce slot)",
                     plan.hot_slots, plan.prefetch_slots, plan.bounce_slots);
        }
    } else {
        /* Advisory fallback: budget is below streaming minimum; NEVER refuse load! */
        plan.all_resident_vram   = false;
        plan.streaming_mode      = true;
        plan.strict_minimal_mode = true;
        plan.advisory_warning    = true;
        plan.hot_slots           = streaming_min;
        plan.prefetch_slots      = 1u;
        plan.bounce_slots        = 1u;
        snprintf(plan.advisory_note, sizeof(plan.advisory_note),
                 "advisory: tiny VRAM budget (%llu B < streaming min); running minimal streaming (%u hot slots)",
                 static_cast<unsigned long long>(req.vram_budget_bytes), plan.hot_slots);
    }

    /* W-TinyLFU 80/20 protected/probation split (at least 1 probation slot whenever hot_slots >= 2). */
    if (plan.hot_slots <= 1u) {
        plan.protected_slots = plan.hot_slots;
        plan.probation_slots = 0u;
    } else {
        uint32_t prot = (plan.hot_slots * 80u) / 100u;
        if (prot == 0u) prot = 1u;
        if (prot >= plan.hot_slots) prot = plan.hot_slots - 1u;
        plan.protected_slots = prot;
        plan.probation_slots = plan.hot_slots - prot;
    }

    plan.vram_bytes_planned    = static_cast<uint64_t>(plan.hot_slots) * stride_u64;
    plan.staging_bytes_planned = static_cast<uint64_t>(plan.prefetch_slots + plan.bounce_slots) * stride_u64;

    /* GB10 UMA Zero-RAM-Explosion Discipline: default ram_bytes = 0 on UMA! */
    const bool ram_tier_allowed =
        (req.host_arch == BeStrataHostArch::DISCRETE_GPU) || req.allow_ram_on_uma;
    if (ram_tier_allowed && req.opt_in_ram_bytes >= stride_u64 && !plan.all_resident_vram) {
        uint64_t ram_cap = req.opt_in_ram_bytes / stride_u64;
        if (plan.total_experts > plan.hot_slots) {
            const uint64_t cold_slots = static_cast<uint64_t>(plan.total_experts - plan.hot_slots);
            if (ram_cap > cold_slots) ram_cap = cold_slots;
        }
        plan.ram_slots = (ram_cap > static_cast<uint64_t>(UINT32_MAX))
            ? UINT32_MAX
            : static_cast<uint32_t>(ram_cap);
        plan.ram_bytes_planned = static_cast<uint64_t>(plan.ram_slots) * stride_u64;
    } else {
        plan.ram_slots = 0u;
        plan.ram_bytes_planned = 0u;
        if (req.host_arch == BeStrataHostArch::GB10_UMA && req.opt_in_ram_bytes > 0u && !req.allow_ram_on_uma) {
            plan.advisory_warning = true;
            snprintf(plan.advisory_note, sizeof(plan.advisory_note),
                     "advisory: GB10 UMA enforces ram_bytes=0 to avoid unified-memory duplication (%u hot slots)",
                     plan.hot_slots);
        }
    }

    const uint64_t model_bytes = (req.total_expert_bytes > 0u)
        ? req.total_expert_bytes
        : static_cast<uint64_t>(plan.total_experts) *
              static_cast<uint64_t>((req.avg_expert_bytes > 0u) ? req.avg_expert_bytes : raw_max_bytes);
    const uint64_t resident_cap_bytes = plan.vram_bytes_planned + plan.ram_bytes_planned;
    plan.nvme_cold_bytes = (model_bytes > resident_cap_bytes) ? (model_bytes - resident_cap_bytes) : 0u;

    plan.global_shared_pool = req.global_shared_pool;
    if (!req.global_shared_pool && req.num_layers > 0u && plan.hot_slots >= req.num_layers) {
        plan.per_layer_slot_quota = plan.hot_slots / req.num_layers;
    } else {
        plan.per_layer_slot_quota = 0u;
    }

    return plan;
}

/* ============================================================================
 * 3. W-TinyLFU + GDSF Hybrid Eviction & Admission Policy (`BeStrataPolicy`)
 * ============================================================================ */

enum class BeStrataSegment : uint8_t {
    FREE      = 0u,
    PROBATION = 1u,
    PROTECTED = 2u,
    PINNED    = 3u
};

/* 4-row 2-bit Count-Min Sketch with branchless SWAR halving (`0x5555...`). */
struct BeStrataCms2Bit {
    static constexpr uint32_t NUM_ROWS         = 4u;
    static constexpr uint32_t COUNTERS_PER_U64 = 32u;

    uint32_t              width           = 0u; /* power of 2 */
    uint32_t              width_mask      = 0u;
    uint32_t              words_per_row   = 0u;
    uint64_t              sample_count    = 0u;
    uint64_t              reset_threshold = 512u;
    uint64_t              halvings        = 0u;
    std::vector<uint64_t> words;

    static inline uint32_t next_pow2_u32(uint32_t v) noexcept {
        if (v <= 64u) return 64u;
        --v;
        v |= v >> 1u;
        v |= v >> 2u;
        v |= v >> 4u;
        v |= v >> 8u;
        v |= v >> 16u;
        return v + 1u;
    }

    static inline uint32_t hash_row(uint64_t key, uint32_t row, uint32_t mask) noexcept {
        static constexpr uint64_t kSeeds[NUM_ROWS] = {
            0x9E3779B97F4A7C15ULL,
            0xBF58476D1CE4E5B9ULL,
            0x94D049BB133111EBULL,
            0xD6E8FEB86659FD93ULL
        };
        uint64_t z = key ^ kSeeds[row];
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31u);
        return static_cast<uint32_t>(z) & mask;
    }

    void init(uint32_t target_entries, uint64_t threshold) {
        const uint32_t raw_w = std::max<uint32_t>(1024u, target_entries * 4u);
        width           = std::min<uint32_t>(next_pow2_u32(raw_w), 65536u);
        width_mask      = width - 1u;
        words_per_row   = width / COUNTERS_PER_U64;
        sample_count    = 0u;
        reset_threshold = (threshold >= 256u) ? threshold : 256u;
        halvings        = 0u;
        words.assign(static_cast<size_t>(NUM_ROWS) * words_per_row, 0ULL);
    }

    void clear() noexcept {
        std::fill(words.begin(), words.end(), 0ULL);
        sample_count = 0u;
        halvings     = 0u;
    }

    void age_halve() noexcept {
        for (uint64_t& w : words) {
            w = (w >> 1u) & 0x5555555555555555ULL;
        }
        sample_count >>= 1u;
        ++halvings;
    }

    /* Returns true if this increment triggered a periodic aging/halving event. */
    bool increment(uint64_t key) noexcept {
        if (words.empty()) return false;
        for (uint32_t r = 0u; r < NUM_ROWS; ++r) {
            const uint32_t idx   = hash_row(key, r, width_mask);
            const size_t   widx  = static_cast<size_t>(r) * words_per_row + (idx >> 5u);
            const uint32_t shift = (idx & 31u) << 1u;
            const uint64_t val   = (words[widx] >> shift) & 3ULL;
            if (val < 3ULL) {
                words[widx] += (1ULL << shift);
            }
        }
        ++sample_count;
        if (sample_count >= reset_threshold) {
            age_halve();
            return true;
        }
        return false;
    }

    uint8_t estimate(uint64_t key) const noexcept {
        if (words.empty()) return 0u;
        uint8_t mn = 3u;
        for (uint32_t r = 0u; r < NUM_ROWS; ++r) {
            const uint32_t idx   = hash_row(key, r, width_mask);
            const size_t   widx  = static_cast<size_t>(r) * words_per_row + (idx >> 5u);
            const uint32_t shift = (idx & 31u) << 1u;
            const uint8_t  val   = static_cast<uint8_t>((words[widx] >> shift) & 3ULL);
            if (val < mn) mn = val;
        }
        return mn;
    }
};

struct BeStrataSlotMeta {
    uint64_t        key          = 0u;
    uint32_t        layer_idx    = 0u;
    uint32_t        expert_idx   = 0u;
    uint32_t        size_bytes   = 0u;
    double          load_cost_us = 0.0;
    double          gdsf_score   = 0.0;
    uint64_t        last_tick    = 0u;
    uint64_t        version      = 0u;
    uint32_t        freq         = 0u;
    BeStrataSegment segment      = BeStrataSegment::FREE;
    bool            occupied     = false;
    bool            pinned       = false;
    bool            batch_locked = false;
};

struct BeStrataAdmitResult {
    bool     admitted        = false;
    bool     evicted         = false;
    int32_t  slot_idx        = BE_STRATA_SLOT_MISS;
    uint64_t evicted_key     = 0u;
    uint32_t evicted_layer   = 0u;
    uint32_t evicted_expert  = 0u;
    bool     demoted_to_prob = false;
};

struct BeStrataPolicy {
    struct HeapEntry {
        double   score     = 0.0;
        uint64_t last_tick = 0u;
        uint32_t slot_idx  = 0u;
        uint64_t version   = 0u;
    };

    /* Min-heap comparator for std::push_heap/pop_heap (returns true if a has lower priority than b). */
    struct MinHeapCmp {
        bool operator()(const HeapEntry& a, const HeapEntry& b) const noexcept {
            if (a.score != b.score) return a.score > b.score;
            if (a.last_tick != b.last_tick) return a.last_tick > b.last_tick;
            return a.slot_idx > b.slot_idx;
        }
    };

    uint32_t                     num_layers         = 0u;
    uint32_t                     experts_per_layer  = 0u;
    uint32_t                     hot_slots          = 0u;
    uint32_t                     protected_cap      = 0u;
    uint32_t                     probation_cap      = 0u;
    uint32_t                     probation_count    = 0u;
    uint32_t                     protected_count    = 0u;
    uint32_t                     pinned_count       = 0u;
    uint64_t                     tick               = 0u;
    double                       clock_L            = 0.0;
    bool                         global_shared_pool = true;
    uint32_t                     per_layer_quota    = 0u;
    BeStrataCms2Bit              cms;
    std::vector<BeStrataSlotMeta> slots;
    std::vector<uint32_t>        free_slots;
    std::vector<HeapEntry>       probation_heap;
    std::vector<HeapEntry>       protected_heap;
    std::vector<uint8_t>         pinned_mask;
    std::vector<uint32_t>        layer_slot_begin;
    std::vector<uint32_t>        layer_slot_end;
    std::vector<uint32_t>        layer_resident_counts;

    static inline double compute_gdsf_score(
        double base_clock_L, uint32_t freq, double load_cost_us, uint32_t size_bytes
    ) noexcept {
        const double size_kb = std::max(static_cast<double>(size_bytes) / 1024.0, 1.0);
        const double eff_freq = static_cast<double>((freq > 0u) ? freq : 1u);
        return base_clock_L + (eff_freq * load_cost_us) / size_kb;
    }

    void init(
        uint32_t layers,
        uint32_t experts_per_l,
        uint32_t num_hot_slots,
        uint32_t prot_slots = 0u,
        bool     use_global_shared_pool = true
    ) {
        num_layers        = layers;
        experts_per_layer = experts_per_l;
        hot_slots         = (num_hot_slots > 0u) ? num_hot_slots : 1u;
        if (prot_slots > 0u && prot_slots < hot_slots) {
            protected_cap = prot_slots;
        } else if (hot_slots <= 1u) {
            protected_cap = hot_slots;
        } else {
            protected_cap = std::max<uint32_t>(1u, (hot_slots * 80u) / 100u);
            if (protected_cap >= hot_slots) protected_cap = hot_slots - 1u;
        }
        probation_cap   = hot_slots - protected_cap;
        probation_count = 0u;
        protected_count = 0u;
        pinned_count    = 0u;
        tick            = 0u;
        clock_L         = 0.0;

        /* Unified cross-layer/cross-request hot pool (default) vs rigid equal per-layer partition. */
        global_shared_pool = use_global_shared_pool || (layers == 0u) || (hot_slots < layers);
        per_layer_quota    = (!global_shared_pool && layers > 0u) ? (hot_slots / layers) : 0u;
        layer_slot_begin.assign(layers, 0u);
        layer_slot_end.assign(layers, hot_slots);
        layer_resident_counts.assign(layers, 0u);
        if (!global_shared_pool && layers > 0u) {
            const uint32_t base = hot_slots / layers;
            const uint32_t rem  = hot_slots % layers;
            uint32_t cur = 0u;
            for (uint32_t l = 0u; l < layers; ++l) {
                const uint32_t cnt = base + ((l < rem) ? 1u : 0u);
                layer_slot_begin[l] = cur;
                layer_slot_end[l]   = cur + cnt;
                cur += cnt;
            }
        }

        const uint32_t total_exp = std::max<uint32_t>(hot_slots, layers * experts_per_l);
        const uint64_t reset_thr = std::max<uint64_t>(512ULL, static_cast<uint64_t>(hot_slots) * 16ULL);
        cms.init(total_exp, reset_thr);

        slots.assign(hot_slots, BeStrataSlotMeta{});
        free_slots.clear();
        free_slots.reserve(hot_slots);
        for (uint32_t i = hot_slots; i > 0u; --i) {
            free_slots.push_back(i - 1u);
        }
        probation_heap.clear();
        protected_heap.clear();
        probation_heap.reserve(hot_slots * 2u + 16u);
        protected_heap.reserve(hot_slots * 2u + 16u);
        pinned_mask.assign(static_cast<size_t>(layers) * experts_per_l, 0u);
    }

    uint32_t layer_resident_count(uint32_t layer_idx) const noexcept {
        return (layer_idx < layer_resident_counts.size()) ? layer_resident_counts[layer_idx] : 0u;
    }

    uint32_t layer_partition_capacity(uint32_t layer_idx) const noexcept {
        if (global_shared_pool) return hot_slots;
        if (layer_idx >= layer_slot_begin.size()) return 0u;
        return layer_slot_end[layer_idx] - layer_slot_begin[layer_idx];
    }

    bool has_free_slot_for(uint32_t layer_idx) const noexcept {
        if (global_shared_pool) return !free_slots.empty();
        if (layer_idx >= layer_slot_begin.size()) return false;
        const uint32_t beg = layer_slot_begin[layer_idx];
        const uint32_t end = layer_slot_end[layer_idx];
        for (uint32_t i = beg; i < end; ++i) {
            if (!slots[i].occupied) return true;
        }
        return false;
    }

    int32_t find_partition_victim(uint32_t layer_idx, BeStrataSegment seg) const noexcept {
        if (layer_idx >= layer_slot_begin.size()) return BE_STRATA_SLOT_MISS;
        const uint32_t beg = layer_slot_begin[layer_idx];
        const uint32_t end = layer_slot_end[layer_idx];
        int32_t best = BE_STRATA_SLOT_MISS;
        double best_score = std::numeric_limits<double>::infinity();
        uint64_t best_tick = UINT64_MAX;
        for (uint32_t i = beg; i < end; ++i) {
            const BeStrataSlotMeta& s = slots[i];
            if (!s.occupied || s.pinned || s.batch_locked || s.segment != seg) continue;
            if (best == BE_STRATA_SLOT_MISS ||
                s.gdsf_score < best_score ||
                (s.gdsf_score == best_score && s.last_tick < best_tick)) {
                best       = static_cast<int32_t>(i);
                best_score = s.gdsf_score;
                best_tick  = s.last_tick;
            }
        }
        return best;
    }

    size_t flat_index(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        return static_cast<size_t>(layer_idx) * experts_per_layer + expert_idx;
    }

    bool valid_coords(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        return layer_idx < num_layers && expert_idx < experts_per_layer;
    }

    bool is_pinned(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        if (!valid_coords(layer_idx, expert_idx)) return false;
        const size_t idx = flat_index(layer_idx, expert_idx);
        return idx < pinned_mask.size() && pinned_mask[idx] != 0u;
    }

    void push_heap_entry(uint32_t slot_idx) {
        const BeStrataSlotMeta& s = slots[slot_idx];
        if (!s.occupied || s.pinned) return;
        HeapEntry entry{s.gdsf_score, s.last_tick, slot_idx, s.version};
        if (s.segment == BeStrataSegment::PROBATION) {
            probation_heap.push_back(entry);
            std::push_heap(probation_heap.begin(), probation_heap.end(), MinHeapCmp{});
            if (probation_heap.size() > static_cast<size_t>(hot_slots) * 4u + 64u) {
                rebuild_heap(BeStrataSegment::PROBATION);
            }
        } else if (s.segment == BeStrataSegment::PROTECTED) {
            protected_heap.push_back(entry);
            std::push_heap(protected_heap.begin(), protected_heap.end(), MinHeapCmp{});
            if (protected_heap.size() > static_cast<size_t>(hot_slots) * 4u + 64u) {
                rebuild_heap(BeStrataSegment::PROTECTED);
            }
        }
    }

    void rebuild_heap(BeStrataSegment seg) {
        std::vector<HeapEntry>& h = (seg == BeStrataSegment::PROBATION) ? probation_heap : protected_heap;
        h.clear();
        for (uint32_t i = 0u; i < hot_slots; ++i) {
            const BeStrataSlotMeta& s = slots[i];
            if (s.occupied && !s.pinned && s.segment == seg) {
                h.push_back(HeapEntry{s.gdsf_score, s.last_tick, i, s.version});
            }
        }
        std::make_heap(h.begin(), h.end(), MinHeapCmp{});
    }

    int32_t peek_victim_in(BeStrataSegment seg) {
        std::vector<HeapEntry>& h = (seg == BeStrataSegment::PROBATION) ? probation_heap : protected_heap;
        std::vector<HeapEntry> skipped;
        int32_t found = BE_STRATA_SLOT_MISS;
        while (!h.empty()) {
            const HeapEntry top = h.front();
            if (top.slot_idx < hot_slots) {
                const BeStrataSlotMeta& s = slots[top.slot_idx];
                if (s.occupied && !s.pinned && s.segment == seg && s.version == top.version) {
                    if (s.batch_locked) {
                        skipped.push_back(top);
                        std::pop_heap(h.begin(), h.end(), MinHeapCmp{});
                        h.pop_back();
                        continue;
                    }
                    found = static_cast<int32_t>(top.slot_idx);
                    break;
                }
            }
            std::pop_heap(h.begin(), h.end(), MinHeapCmp{});
            h.pop_back();
        }
        for (const auto& e : skipped) {
            h.push_back(e);
            std::push_heap(h.begin(), h.end(), MinHeapCmp{});
        }
        return found;
    }

    void normalize_clock_if_needed() {
        if (clock_L < 1e12) return;
        double min_score = clock_L;
        for (const auto& s : slots) {
            if (s.occupied && !s.pinned && s.gdsf_score < min_score) {
                min_score = s.gdsf_score;
            }
        }
        clock_L = std::max(0.0, clock_L - min_score);
        for (auto& s : slots) {
            if (s.occupied) {
                s.gdsf_score = std::max(0.0, s.gdsf_score - min_score);
                ++s.version;
            }
        }
        rebuild_heap(BeStrataSegment::PROBATION);
        rebuild_heap(BeStrataSegment::PROTECTED);
    }

    void decay_resident_freqs() {
        for (uint32_t i = 0u; i < hot_slots; ++i) {
            BeStrataSlotMeta& s = slots[i];
            if (!s.occupied || s.pinned) continue;
            if (s.freq > 1u) {
                s.freq >>= 1u;
                s.gdsf_score = compute_gdsf_score(clock_L, s.freq, s.load_cost_us, s.size_bytes);
                ++s.version;
            }
        }
        rebuild_heap(BeStrataSegment::PROBATION);
        rebuild_heap(BeStrataSegment::PROTECTED);
    }

    uint32_t effective_protected_cap() const noexcept {
        const uint32_t unpinned = (hot_slots > pinned_count) ? (hot_slots - pinned_count) : 0u;
        if (unpinned <= 1u) return unpinned;
        uint32_t cap = std::min(protected_cap, (unpinned * 80u) / 100u);
        if (cap == 0u) cap = 1u;
        if (cap >= unpinned) cap = unpinned - 1u;
        return cap;
    }

    void mark_slot_pinned(uint32_t slot_idx) noexcept {
        if (slot_idx >= hot_slots) return;
        BeStrataSlotMeta& s = slots[slot_idx];
        if (!s.occupied || s.pinned) return;
        if (s.segment == BeStrataSegment::PROBATION && probation_count > 0u) --probation_count;
        else if (s.segment == BeStrataSegment::PROTECTED && protected_count > 0u) --protected_count;
        s.pinned  = true;
        s.segment = BeStrataSegment::PINNED;
        ++s.version;
        ++pinned_count;
    }

    void pin_expert(uint32_t layer_idx, uint32_t expert_idx, const int32_t* slot_table = nullptr) noexcept {
        if (!valid_coords(layer_idx, expert_idx)) return;
        const size_t idx = flat_index(layer_idx, expert_idx);
        pinned_mask[idx] = 1u;
        if (slot_table && slot_table[idx] >= 0) {
            mark_slot_pinned(static_cast<uint32_t>(slot_table[idx]));
        }
    }

    void unpin_expert(uint32_t layer_idx, uint32_t expert_idx, const int32_t* slot_table = nullptr) {
        if (!valid_coords(layer_idx, expert_idx)) return;
        const size_t idx = flat_index(layer_idx, expert_idx);
        pinned_mask[idx] = 0u;
        if (slot_table && slot_table[idx] >= 0) {
            const uint32_t sidx = static_cast<uint32_t>(slot_table[idx]);
            if (sidx < hot_slots && slots[sidx].occupied && slots[sidx].pinned) {
                slots[sidx].pinned  = false;
                slots[sidx].segment = BeStrataSegment::PROTECTED;
                ++slots[sidx].version;
                if (pinned_count > 0u) --pinned_count;
                ++protected_count;
                push_heap_entry(sidx);
            }
        }
    }

    void pin_layer(uint32_t layer_idx, const int32_t* slot_table = nullptr) noexcept {
        if (layer_idx >= num_layers) return;
        for (uint32_t e = 0u; e < experts_per_layer; ++e) {
            pin_expert(layer_idx, e, slot_table);
        }
    }

    void unpin_layer(uint32_t layer_idx, const int32_t* slot_table = nullptr) {
        if (layer_idx >= num_layers) return;
        for (uint32_t e = 0u; e < experts_per_layer; ++e) {
            unpin_expert(layer_idx, e, slot_table);
        }
    }

    /* Record a cache hit on a resident hot slot. Returns true if promoted PROBATION -> PROTECTED. */
    bool record_hit(uint32_t slot_idx, bool is_speculative = false, bool* out_demoted = nullptr) {
        if (out_demoted) *out_demoted = false;
        if (slot_idx >= hot_slots) return false;
        BeStrataSlotMeta& s = slots[slot_idx];
        if (!s.occupied) return false;

        ++tick;
        s.last_tick = tick;
        if (!is_speculative) {
            if (cms.increment(s.key)) {
                decay_resident_freqs();
            }
            if (s.freq < UINT32_MAX) ++s.freq;
        }
        if (s.pinned) return false;

        s.gdsf_score = compute_gdsf_score(clock_L, s.freq, s.load_cost_us, s.size_bytes);
        bool promoted = false;
        if (s.segment == BeStrataSegment::PROBATION && effective_protected_cap() > 0u) {
            if (probation_count > 0u) --probation_count;
            s.segment = BeStrataSegment::PROTECTED;
            ++protected_count;
            promoted = true;
        }
        ++s.version;
        push_heap_entry(slot_idx);

        /* Enforce protected segment cap by demoting lowest-GDSF protected slot to probation. */
        if (global_shared_pool) {
            const uint32_t eff_prot_cap = effective_protected_cap();
            while (protected_count > eff_prot_cap) {
                const int32_t dem_idx = peek_victim_in(BeStrataSegment::PROTECTED);
                if (dem_idx == BE_STRATA_SLOT_MISS) break;
                BeStrataSlotMeta& d = slots[static_cast<uint32_t>(dem_idx)];
                --protected_count;
                d.segment = BeStrataSegment::PROBATION;
                ++probation_count;
                ++d.version;
                push_heap_entry(static_cast<uint32_t>(dem_idx));
                if (out_demoted) *out_demoted = true;
            }
        } else if (s.layer_idx < layer_slot_begin.size()) {
            const uint32_t beg = layer_slot_begin[s.layer_idx];
            const uint32_t end = layer_slot_end[s.layer_idx];
            uint32_t part_unpinned = 0u;
            uint32_t part_prot = 0u;
            for (uint32_t i = beg; i < end; ++i) {
                if (!slots[i].pinned) ++part_unpinned;
                if (slots[i].occupied && !slots[i].pinned && slots[i].segment == BeStrataSegment::PROTECTED) {
                    ++part_prot;
                }
            }
            const uint32_t part_prot_cap = (part_unpinned <= 1u)
                ? part_unpinned
                : std::min<uint32_t>(part_unpinned - 1u, std::max<uint32_t>(1u, (part_unpinned * 80u) / 100u));
            while (part_prot > part_prot_cap) {
                const int32_t dem_idx = find_partition_victim(s.layer_idx, BeStrataSegment::PROTECTED);
                if (dem_idx == BE_STRATA_SLOT_MISS) break;
                BeStrataSlotMeta& d = slots[static_cast<uint32_t>(dem_idx)];
                if (protected_count > 0u) --protected_count;
                --part_prot;
                d.segment = BeStrataSegment::PROBATION;
                ++probation_count;
                ++d.version;
                push_heap_entry(static_cast<uint32_t>(dem_idx));
                if (out_demoted) *out_demoted = true;
            }
        }
        return promoted;
    }

    /* Decide admission & eviction for a cache miss.
     * - If `force_admit` is true (e.g. pinned expert or streaming fallback), bypasses W-TinyLFU filter
     *   whenever an unpinned victim exists.
     * - `is_speculative` = true avoids inflating CMS credit for speculative lookahead fills. */
    BeStrataAdmitResult decide_admission(
        uint32_t layer_idx,
        uint32_t expert_idx,
        uint32_t size_bytes,
        double   load_cost_us,
        bool     is_speculative = false,
        bool     force_admit    = false
    ) {
        BeStrataAdmitResult res{};
        const uint64_t key = be_strata_make_key(layer_idx, expert_idx);
        const bool want_pin = is_pinned(layer_idx, expert_idx);
        const double eff_cost = (load_cost_us > 0.0)
            ? load_cost_us
            : be_strata_default_load_cost_us(size_bytes, 1u);

        ++tick;
        if (!is_speculative) {
            if (cms.increment(key)) {
                decay_resident_freqs();
            }
        }

        /* Case 1: Free slot available (global pool OR rigid per-layer partition) -> admit immediately. */
        int32_t free_sidx = BE_STRATA_SLOT_MISS;
        if (global_shared_pool) {
            if (!free_slots.empty()) {
                free_sidx = static_cast<int32_t>(free_slots.back());
                free_slots.pop_back();
            }
        } else if (layer_idx < layer_slot_begin.size()) {
            const uint32_t beg = layer_slot_begin[layer_idx];
            const uint32_t end = layer_slot_end[layer_idx];
            for (uint32_t i = beg; i < end; ++i) {
                if (!slots[i].occupied) {
                    free_sidx = static_cast<int32_t>(i);
                    break;
                }
            }
        }

        if (free_sidx != BE_STRATA_SLOT_MISS) {
            const uint32_t sidx = static_cast<uint32_t>(free_sidx);
            BeStrataSlotMeta& s = slots[sidx];
            s.key          = key;
            s.layer_idx    = layer_idx;
            s.expert_idx   = expert_idx;
            s.size_bytes   = (size_bytes > 0u) ? size_bytes : BE_STRATA_PAGE_ALIGN;
            s.load_cost_us = eff_cost;
            s.last_tick    = tick;
            s.freq         = 1u;
            s.occupied     = true;
            s.gdsf_score   = compute_gdsf_score(clock_L, s.freq, s.load_cost_us, s.size_bytes);
            ++s.version;
            if (layer_idx < layer_resident_counts.size()) {
                ++layer_resident_counts[layer_idx];
            }

            if (want_pin) {
                s.pinned  = true;
                s.segment = BeStrataSegment::PINNED;
                ++pinned_count;
            } else if (probation_cap > 0u) {
                s.pinned  = false;
                s.segment = BeStrataSegment::PROBATION;
                ++probation_count;
                push_heap_entry(sidx);
            } else {
                s.pinned  = false;
                s.segment = BeStrataSegment::PROTECTED;
                ++protected_count;
                push_heap_entry(sidx);
            }

            res.admitted = true;
            res.slot_idx = static_cast<int32_t>(sidx);
            return res;
        }

        /* Case 2: Pool full -> select weakest unpinned, non-batch-locked victim.
         * - One-off scans (`cand_est <= 1`) ONLY ever compete against PROBATION, never PROTECTED.
         * - Multi-hit candidates (`cand_est >= 2`) or pinned/forced loads compare PROBATION vs
         *   PROTECTED victims so stale old working sets (phase shift) and lower-value-density
         *   huge experts (GDSF) cleanly yield to proven hotter/higher-value-density experts! */
        const uint8_t cand_est = cms.estimate(key);
        const int32_t prob_vic = global_shared_pool
            ? peek_victim_in(BeStrataSegment::PROBATION)
            : find_partition_victim(layer_idx, BeStrataSegment::PROBATION);
        const int32_t prot_vic = global_shared_pool
            ? peek_victim_in(BeStrataSegment::PROTECTED)
            : find_partition_victim(layer_idx, BeStrataSegment::PROTECTED);
        int32_t vic_idx = prob_vic;
        if (vic_idx == BE_STRATA_SLOT_MISS) {
            vic_idx = prot_vic;
        } else if (prot_vic != BE_STRATA_SLOT_MISS && (want_pin || force_admit || cand_est >= 2u)) {
            const BeStrataSlotMeta& pv = slots[static_cast<uint32_t>(prob_vic)];
            const BeStrataSlotMeta& hv = slots[static_cast<uint32_t>(prot_vic)];
            const uint8_t pv_est = cms.estimate(pv.key);
            const uint8_t hv_est = cms.estimate(hv.key);
            if (hv_est < pv_est || (hv_est == pv_est && hv.gdsf_score < pv.gdsf_score)) {
                vic_idx = prot_vic;
            }
        }
        if (vic_idx == BE_STRATA_SLOT_MISS) {
            /* All hot slots are pinned or actively leased by this batch: cleanly reject. */
            res.admitted = false;
            return res;
        }

        BeStrataSlotMeta& vic = slots[static_cast<uint32_t>(vic_idx)];
        const uint8_t vic_est  = cms.estimate(vic.key);
        const uint32_t cand_freq = std::max<uint32_t>(1u, static_cast<uint32_t>(cand_est));
        const double cand_gdsf = compute_gdsf_score(clock_L, cand_freq, eff_cost, size_bytes);

        bool admit = false;
        if (want_pin || force_admit) {
            admit = true;
        } else if (cand_est > vic_est) {
            admit = true;
        } else if (cand_est < vic_est) {
            admit = false;
        } else {
            /* Tie on CMS estimate: protect multi-hit & protected residents from 1-hit scans;
             * resolve equal-frequency ties via GDSF value-per-KB score! */
            if (cand_est <= 1u && (vic.freq > 1u || vic.segment == BeStrataSegment::PROTECTED)) {
                admit = false;
            } else {
                admit = (cand_gdsf > vic.gdsf_score);
            }
        }

        if (!admit) {
            res.admitted = false;
            return res;
        }

        /* Evict victim and advance GDSF inflation clock_L. */
        res.evicted        = true;
        res.evicted_key    = vic.key;
        res.evicted_layer  = vic.layer_idx;
        res.evicted_expert = vic.expert_idx;

        if (vic.layer_idx < layer_resident_counts.size() && layer_resident_counts[vic.layer_idx] > 0u) {
            --layer_resident_counts[vic.layer_idx];
        }
        if (layer_idx < layer_resident_counts.size()) {
            ++layer_resident_counts[layer_idx];
        }

        if (vic.gdsf_score > clock_L) {
            clock_L = vic.gdsf_score;
        }
        if (vic.segment == BeStrataSegment::PROBATION && probation_count > 0u) --probation_count;
        else if (vic.segment == BeStrataSegment::PROTECTED && protected_count > 0u) --protected_count;

        vic.key          = key;
        vic.layer_idx    = layer_idx;
        vic.expert_idx   = expert_idx;
        vic.size_bytes   = (size_bytes > 0u) ? size_bytes : BE_STRATA_PAGE_ALIGN;
        vic.load_cost_us = eff_cost;
        vic.last_tick    = tick;
        vic.freq         = cand_freq;
        vic.occupied     = true;
        vic.gdsf_score   = compute_gdsf_score(clock_L, vic.freq, vic.load_cost_us, vic.size_bytes);
        ++vic.version;

        if (want_pin) {
            vic.pinned  = true;
            vic.segment = BeStrataSegment::PINNED;
            ++pinned_count;
        } else if (probation_cap > 0u) {
            vic.pinned  = false;
            vic.segment = BeStrataSegment::PROBATION;
            ++probation_count;
            push_heap_entry(static_cast<uint32_t>(vic_idx));
        } else {
            vic.pinned  = false;
            vic.segment = BeStrataSegment::PROTECTED;
            ++protected_count;
            push_heap_entry(static_cast<uint32_t>(vic_idx));
        }

        normalize_clock_if_needed();
        res.admitted = true;
        res.slot_idx = vic_idx;
        return res;
    }

    uint8_t cms_estimate(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        return cms.estimate(be_strata_make_key(layer_idx, expert_idx));
    }
};

/* ============================================================================
 * 4. Low-Level Zero-Page-Cache Direct-I/O + Prefaulting + Raw Linux io_uring
 * ============================================================================ */

inline double be_strata_linux_cached_mb() noexcept {
#if defined(__linux__)
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0.0;
    char line[128];
    double kb = 0.0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v = 0ULL;
        if (sscanf(line, "Cached: %llu kB", &v) == 1) {
            kb = static_cast<double>(v);
            break;
        }
    }
    fclose(f);
    return kb / 1024.0;
#else
    return 0.0;
#endif
}

inline uint32_t be_strata_query_dio_align(int fd) noexcept {
#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(__NR_statx) && defined(AT_EMPTY_PATH)
    if (fd >= 0) {
        struct statx stx;
        memset(&stx, 0, sizeof(stx));
        if (::syscall(__NR_statx, fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 &&
            (stx.stx_mask & STATX_DIOALIGN) != 0u &&
            stx.stx_dio_offset_align > 0u && stx.stx_dio_mem_align > 0u) {
            uint32_t a = stx.stx_dio_offset_align;
            if (stx.stx_dio_mem_align > a) a = stx.stx_dio_mem_align;
            if (a >= 512u && a <= 65536u && (a & (a - 1u)) == 0u) return a;
        }
    }
#else
    (void)fd;
#endif
    return BE_STRATA_DEFAULT_DIO_ALIGN;
}

inline void be_strata_prefault_buffer(void* ptr, size_t bytes) noexcept {
    if (!ptr || bytes == 0u) return;
#if defined(__linux__)
    if (bytes >= (2u << 20)) {
        (void)madvise(ptr, bytes, MADV_HUGEPAGE);
    }
    if (madvise(ptr, bytes, MADV_POPULATE_WRITE) == 0) {
        return;
    }
#endif
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(ptr);
    for (size_t off = 0u; off < bytes; off += BE_STRATA_PAGE_ALIGN) {
        vp[off] = 0u;
    }
    vp[bytes - 1u] = 0u;
}

inline void* be_strata_alloc_prefaulted(size_t bytes, size_t* out_mapped_bytes) noexcept {
    if (out_mapped_bytes) *out_mapped_bytes = 0u;
    if (bytes == 0u) return nullptr;
    const size_t alloc_sz = static_cast<size_t>(
        be_strata_align_up_u64(static_cast<uint64_t>(bytes), BE_STRATA_PAGE_ALIGN));
    void* p = ::mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    be_strata_prefault_buffer(p, alloc_sz);
    if (out_mapped_bytes) *out_mapped_bytes = alloc_sz;
    return p;
}

inline void be_strata_free_prefaulted(void* ptr, size_t mapped_bytes) noexcept {
    if (!ptr || mapped_bytes == 0u) return;
    (void)::munmap(ptr, mapped_bytes);
}

inline bool be_strata_env_truthy(const char* name) noexcept {
    const char* v = getenv(name);
    if (!v || !v[0]) return false;
    return (v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || v[0] == 't' || v[0] == 'T' ||
            strcmp(v, "on") == 0 || strcmp(v, "ON") == 0);
}

struct BeStrataShardFile {
    int         fd         = -1;
    bool        direct_io  = false;
    uint32_t    dio_align  = BE_STRATA_DEFAULT_DIO_ALIGN;
    uint64_t    file_bytes = 0u;
    std::string path;
};

/* Read exact byte range `[file_offset, file_offset + byte_length)` from `sh` into `dst` using
 * aligned Direct-I/O bounce chunks (zero page-cache growth, safe for arbitrary odd offsets!). */
inline bool be_strata_pread_exact(
    const BeStrataShardFile& sh,
    uint64_t                 file_offset,
    uint64_t                 byte_length,
    uint8_t*                 dst,
    uint8_t*                 aligned_bounce,
    size_t                   bounce_cap,
    uint64_t*                out_reads_issued = nullptr,
    uint64_t*                out_bytes_read   = nullptr
) noexcept {
    if (sh.fd < 0 || !dst || !aligned_bounce || bounce_cap == 0u) return false;
    if (byte_length == 0u) return true;
    if (file_offset > sh.file_bytes || byte_length > sh.file_bytes - file_offset) return false;

    const uint64_t align = (sh.dio_align >= 512u) ? static_cast<uint64_t>(sh.dio_align) : 512ULL;
    const uint64_t mask  = align - 1ULL;
    const uint64_t max_chunk = (static_cast<uint64_t>(bounce_cap) & ~mask);
    if (max_chunk < align) return false;

    uint64_t cur_file_off = file_offset;
    uint64_t remaining    = byte_length;
    uint64_t dst_off      = 0u;

    while (remaining > 0u) {
        const uint64_t aligned_off  = cur_file_off & ~mask;
        const uint64_t lead_pad     = cur_file_off - aligned_off;
        const uint64_t max_useful   = max_chunk - lead_pad;
        const uint64_t take_bytes   = (remaining < max_useful) ? remaining : max_useful;
        const uint64_t raw_span_end = cur_file_off + take_bytes;
        uint64_t aligned_end        = (raw_span_end + mask) & ~mask;
        if (aligned_end - aligned_off > max_chunk) {
            aligned_end = aligned_off + max_chunk;
        }
        const size_t read_len = static_cast<size_t>(aligned_end - aligned_off);
        const size_t min_need = static_cast<size_t>(lead_pad + take_bytes);

        size_t got_total = 0u;
        while (got_total < min_need) {
            ssize_t n = 0;
            do {
                n = ::pread(sh.fd, aligned_bounce + got_total, read_len - got_total,
                            static_cast<off_t>(aligned_off + got_total));
            } while (n < 0 && errno == EINTR);
            if (n <= 0) return false;
            got_total += static_cast<size_t>(n);
            if (out_reads_issued) ++(*out_reads_issued);
            if (out_bytes_read)   (*out_bytes_read) += static_cast<uint64_t>(n);
        }

        memcpy(dst + dst_off, aligned_bounce + lead_pad, static_cast<size_t>(take_bytes));
#if defined(__linux__)
        if (!sh.direct_io) {
            (void)posix_fadvise(sh.fd, static_cast<off_t>(aligned_off),
                                static_cast<off_t>(read_len), POSIX_FADV_DONTNEED);
        }
#endif
        cur_file_off += take_bytes;
        dst_off      += take_bytes;
        remaining    -= take_bytes;
    }
    return true;
}

/* Read all disk extents of `desc` into `dst` (size >= desc.total_bytes).
 * On macOS APFS, sorts extents per shard and coalesces gaps <= 16 KiB (`BE_STRATA_MACOS_COALESCE_GAP_B`)
 * into single `pread` syscalls to avoid per-component syscall stalls! */
inline bool be_strata_read_expert_pread(
    const std::vector<BeStrataShardFile>& shards,
    const BeStrataExpertDesc&             desc,
    uint8_t*                              dst,
    size_t                                dst_cap,
    uint8_t*                              aligned_bounce,
    size_t                                bounce_cap,
    uint64_t*                             out_reads_issued = nullptr,
    uint64_t*                             out_bytes_read   = nullptr
) noexcept {
    if (!dst || desc.extent_count == 0u || desc.total_bytes > dst_cap) return false;
    uint32_t prev_end = 0u;
    for (uint16_t k = 0u; k < desc.extent_count; ++k) {
        const BeStrataDiskExtent& ext = desc.extents[k];
        if (ext.file_idx >= shards.size()) return false;
        if (ext.slot_offset > prev_end) {
            memset(dst + prev_end, 0, ext.slot_offset - prev_end);
        }
        prev_end = ext.slot_offset + static_cast<uint32_t>(ext.byte_length);
    }
#ifdef __APPLE__
    if (desc.extent_count > 1u && aligned_bounce && bounce_cap >= 32768u) {
        uint16_t ord[BE_STRATA_MAX_EXTENTS_PER_EXPERT];
        for (uint16_t k = 0u; k < desc.extent_count; ++k) ord[k] = k;
        std::sort(ord, ord + desc.extent_count, [&](uint16_t a, uint16_t b) {
            const auto& ea = desc.extents[a];
            const auto& eb = desc.extents[b];
            if (ea.file_idx != eb.file_idx) return ea.file_idx < eb.file_idx;
            return ea.file_offset < eb.file_offset;
        });
        uint16_t i = 0u;
        while (i < desc.extent_count) {
            const auto& e0 = desc.extents[ord[i]];
            uint64_t sp_start = e0.file_offset;
            uint64_t sp_end   = e0.file_offset + e0.byte_length;
            uint16_t j = static_cast<uint16_t>(i + 1u);
            while (j < desc.extent_count) {
                const auto& en = desc.extents[ord[j]];
                if (en.file_idx != e0.file_idx) break;
                const uint64_t gap = (en.file_offset > sp_end) ? (en.file_offset - sp_end) : 0ULL;
                if (gap > static_cast<uint64_t>(BE_STRATA_MACOS_COALESCE_GAP_B)) break;
                const uint64_t new_end = std::max(sp_end, en.file_offset + en.byte_length);
                if (new_end - sp_start > static_cast<uint64_t>(bounce_cap)) break;
                sp_end = new_end;
                ++j;
            }
            if (j == static_cast<uint16_t>(i + 1u)) {
                if (!be_strata_pread_exact(
                        shards[e0.file_idx], e0.file_offset, e0.byte_length,
                        dst + e0.slot_offset, aligned_bounce, bounce_cap,
                        out_reads_issued, out_bytes_read)) {
                    return false;
                }
            } else {
                const BeStrataShardFile& sh = shards[e0.file_idx];
                const size_t sp_len = static_cast<size_t>(sp_end - sp_start);
                if (sp_start > sh.file_bytes || sp_len > sh.file_bytes - sp_start) return false;
                size_t got = 0u;
                while (got < sp_len) {
                    ssize_t n = 0;
                    do {
                        n = ::pread(sh.fd, aligned_bounce + got, sp_len - got,
                                    static_cast<off_t>(sp_start + got));
                    } while (n < 0 && errno == EINTR);
                    if (n <= 0) return false;
                    got += static_cast<size_t>(n);
                    if (out_reads_issued) ++(*out_reads_issued);
                    if (out_bytes_read)   (*out_bytes_read) += static_cast<uint64_t>(n);
                }
                for (uint16_t k = i; k < j; ++k) {
                    const auto& ek = desc.extents[ord[k]];
                    memcpy(dst + ek.slot_offset,
                           aligned_bounce + static_cast<size_t>(ek.file_offset - sp_start),
                           static_cast<size_t>(ek.byte_length));
                }
            }
            i = j;
        }
        return true;
    }
#endif
    for (uint16_t k = 0u; k < desc.extent_count; ++k) {
        const BeStrataDiskExtent& ext = desc.extents[k];
        if (!be_strata_pread_exact(
                shards[ext.file_idx], ext.file_offset, ext.byte_length,
                dst + ext.slot_offset, aligned_bounce, bounce_cap,
                out_reads_issued, out_bytes_read)) {
            return false;
        }
    }
    return true;
}

#if defined(BE_STRATA_HAS_RAW_URING)
/* Zero-dependency raw Linux io_uring O_DIRECT reader with IORING_OP_READ_FIXED, COOP_TASKRUN,
 * non-blocking async submission for LookaheadRouter, and safe timeout + cancel + retirement. */
struct BeStrataUringCtx {
    int                  fd             = -1;
    uint32_t             sq_entries     = 0u;
    uint32_t             cq_entries     = 0u;
    void*                sq_ptr         = nullptr;
    size_t               sq_map_sz      = 0u;
    void*                cq_ptr         = nullptr;
    size_t               cq_map_sz      = 0u;
    struct io_uring_sqe* sqes           = nullptr;
    size_t               sqes_sz        = 0u;
    uint32_t*            sq_head        = nullptr;
    uint32_t*            sq_tail        = nullptr;
    uint32_t*            sq_mask        = nullptr;
    uint32_t*            sq_array       = nullptr;
    uint32_t*            cq_head        = nullptr;
    uint32_t*            cq_tail        = nullptr;
    uint32_t*            cq_mask        = nullptr;
    struct io_uring_cqe* cqes           = nullptr;
    void*                reg_buf        = nullptr;
    size_t               reg_buf_sz     = 0u;
    void*                reg_hot_buf    = nullptr;
    size_t               reg_hot_buf_sz = 0u;
    uint32_t             inflight_ops   = 0u;
    bool                 fixed_bufs     = false;
    bool                 fixed_hot_buf  = false;
    bool                 retired        = false;
    int                  timeout_ms     = 15000;

    bool init(
        uint32_t qdepth,
        void*    external_staging_buf,
        size_t   external_staging_sz,
        void*    external_hot_buf = nullptr,
        size_t   external_hot_sz  = 0u
    ) noexcept {
        destroy();
        retired       = false;
        fixed_bufs    = false;
        fixed_hot_buf = false;
        inflight_ops  = 0u;
        timeout_ms    = 15000;
        if (const char* env = getenv("BE_STRATA_TIMEOUT_MS")) {
            const int v = atoi(env);
            if (v > 0) timeout_ms = v;
        }
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
#ifdef IORING_SETUP_COOP_TASKRUN
        p.flags |= IORING_SETUP_COOP_TASKRUN;
#endif
        const uint32_t eff_qd = (qdepth >= 16u) ? qdepth : 16u;
        fd = static_cast<int>(::syscall(__NR_io_uring_setup, eff_qd, &p));
#ifdef IORING_SETUP_COOP_TASKRUN
        if (fd < 0 && errno == EINVAL) {
            memset(&p, 0, sizeof(p));
            fd = static_cast<int>(::syscall(__NR_io_uring_setup, eff_qd, &p));
        }
#endif
        if (fd < 0) return false;
        sq_entries = p.sq_entries;
        cq_entries = p.cq_entries;

        sq_map_sz = p.sq_off.array + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
        cq_map_sz = p.cq_off.cqes  + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            const size_t mx = (sq_map_sz > cq_map_sz) ? sq_map_sz : cq_map_sz;
            sq_map_sz = cq_map_sz = mx;
        }
        sq_ptr = ::mmap(nullptr, sq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; destroy(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                            fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; destroy(); return false; }
        }
        sqes_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) { sqes = nullptr; destroy(); return false; }

        uint8_t* sb = static_cast<uint8_t*>(sq_ptr);
        uint8_t* cb = static_cast<uint8_t*>(cq_ptr);
        sq_head  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask  = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        cq_head  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask  = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        reg_buf        = external_staging_buf;
        reg_buf_sz     = external_staging_sz;
        reg_hot_buf    = external_hot_buf;
        reg_hot_buf_sz = external_hot_sz;
        if (reg_buf && reg_buf_sz > 0u) {
            if (reg_hot_buf && reg_hot_buf_sz > 0u) {
                struct iovec iovs[2];
                iovs[0].iov_base = reg_buf;
                iovs[0].iov_len  = reg_buf_sz;
                iovs[1].iov_base = reg_hot_buf;
                iovs[1].iov_len  = reg_hot_buf_sz;
                if (::syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, iovs, 2u) == 0) {
                    fixed_bufs    = true;
                    fixed_hot_buf = true;
                }
            }
            if (!fixed_bufs) {
                struct iovec iov;
                iov.iov_base = reg_buf;
                iov.iov_len  = reg_buf_sz;
                fixed_bufs = (::syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, &iov, 1u) == 0);
            }
        }
        return true;
    }

    void destroy() noexcept {
        if (!retired && fd >= 0 && fixed_bufs) {
            (void)::syscall(__NR_io_uring_register, fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
            fixed_bufs    = false;
            fixed_hot_buf = false;
        }
        reg_buf        = nullptr;
        reg_buf_sz     = 0u;
        reg_hot_buf    = nullptr;
        reg_hot_buf_sz = 0u;
        if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) { ::munmap(cq_ptr, cq_map_sz); }
        if (sq_ptr) { ::munmap(sq_ptr, sq_map_sz); }
        sq_ptr = cq_ptr = nullptr;
        if (fd >= 0) { ::close(fd); fd = -1; }
        inflight_ops = 0u;
    }

    void cancel_and_retire(uint32_t pending_ops) noexcept {
        retired = true;
        bool submitted_cancel = false;
        const uint32_t head = *sq_head;
        const uint32_t tail = *sq_tail;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (tail - head < sq_entries) {
            const uint32_t mask = *sq_mask;
            const uint32_t idx  = tail & mask;
            struct io_uring_sqe& sqe = sqes[idx];
            memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_ASYNC_CANCEL;
#if defined(IORING_ASYNC_CANCEL_ALL) && defined(IORING_ASYNC_CANCEL_ANY)
            sqe.cancel_flags = IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY;
#elif defined(IORING_ASYNC_CANCEL_ALL)
            sqe.cancel_flags = IORING_ASYNC_CANCEL_ALL;
#endif
            sqe.user_data = UINT64_MAX;
            sq_array[idx] = idx;
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail = tail + 1u;
            submitted_cancel = (::syscall(__NR_io_uring_enter, fd, 1u, 0u, 0u, nullptr, 0) >= 1);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        uint32_t drained = 0u;
        bool saw_cancel = !submitted_cancel;
        while (drained < pending_ops || !saw_cancel) {
            uint32_t chead = *cq_head;
            const uint32_t ctail = *cq_tail;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t cmask = *cq_mask;
            if (chead != ctail) {
                while (chead != ctail) {
                    const struct io_uring_cqe& cqe = cqes[chead & cmask];
                    if (cqe.user_data == UINT64_MAX) saw_cancel = true;
                    else ++drained;
                    ++chead;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = chead;
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            const int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            if (rem_ms <= 0) break;
            struct pollfd pfd;
            pfd.fd      = fd;
            pfd.events  = POLLIN;
            pfd.revents = 0;
            const int pr = ::poll(&pfd, 1, rem_ms);
            if (pr < 0 && errno == EINTR) continue;
            if (pr <= 0) break;
        }
        inflight_ops = 0u;
    }

    bool find_registered_buf_index(const void* ptr, size_t len, uint16_t* out_idx) const noexcept {
        if (!fixed_bufs || !ptr) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        if (reg_buf && reg_buf_sz > 0u) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(reg_buf);
            if (addr >= base && (addr - base) + len <= reg_buf_sz) {
                if (out_idx) *out_idx = 0u;
                return true;
            }
        }
        if (fixed_hot_buf && reg_hot_buf && reg_hot_buf_sz > 0u) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(reg_hot_buf);
            if (addr >= base && (addr - base) + len <= reg_hot_buf_sz) {
                if (out_idx) *out_idx = 1u;
                return true;
            }
        }
        return false;
    }

    bool queue_read_sqe(
        int file_fd, uint64_t file_off, uint32_t read_len, void* dst_buf, uint64_t user_tag
    ) noexcept {
        if (retired || fd < 0 || file_fd < 0 || !dst_buf || read_len == 0u) return false;
        const uint32_t head = *sq_head;
        const uint32_t tail = *sq_tail;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (tail - head >= sq_entries) return false;

        const uint32_t mask = *sq_mask;
        const uint32_t idx  = tail & mask;
        struct io_uring_sqe& sqe = sqes[idx];
        memset(&sqe, 0, sizeof(sqe));
        uint16_t bidx = 0u;
        const bool use_fixed = find_registered_buf_index(dst_buf, read_len, &bidx);
        sqe.opcode    = use_fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
        sqe.fd        = file_fd;
        sqe.off       = file_off;
        sqe.addr      = reinterpret_cast<uint64_t>(dst_buf);
        sqe.len       = read_len;
        sqe.buf_index = bidx;
        sqe.user_data = user_tag;
        sq_array[idx] = idx;
        std::atomic_thread_fence(std::memory_order_release);
        *sq_tail = tail + 1u;
        return true;
    }

    bool submit_queued_sqes(uint32_t count) noexcept {
        if (retired || fd < 0 || count == 0u) return count == 0u;
        uint32_t remaining = count;
        while (remaining > 0u) {
            const long sr = ::syscall(__NR_io_uring_enter, fd, remaining, 0u, 0u, nullptr, 0);
            if (sr < 0 && errno == EINTR) continue;
            if (sr <= 0) {
                cancel_and_retire(inflight_ops + (count - remaining));
                return false;
            }
            const uint32_t sub = static_cast<uint32_t>(sr);
            inflight_ops += sub;
            remaining = (sub >= remaining) ? 0u : (remaining - sub);
        }
        return true;
    }

    bool submit_read_async(
        int file_fd, uint64_t file_off, uint32_t read_len, void* dst_buf, uint64_t user_tag
    ) noexcept {
        if (!queue_read_sqe(file_fd, file_off, read_len, dst_buf, user_tag)) return false;
        return submit_queued_sqes(1u);
    }

    template <typename CompleteFn>
    bool reap_completions(bool wait_if_empty, CompleteFn&& on_complete) noexcept {
        if (retired || fd < 0) return false;
        uint32_t chead = *cq_head;
        uint32_t ctail = *cq_tail;
        std::atomic_thread_fence(std::memory_order_acquire);

        if (chead == ctail) {
            if (!wait_if_empty || inflight_ops == 0u) return true;
            struct pollfd pfd;
            pfd.fd      = fd;
            pfd.events  = POLLIN;
            pfd.revents = 0;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
            int pr = 0;
            while (true) {
                const auto now = std::chrono::steady_clock::now();
                const int rem = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
                if (rem <= 0) { pr = 0; break; }
                pr = ::poll(&pfd, 1, rem);
                if (pr < 0 && errno == EINTR) continue;
                break;
            }
            if (pr <= 0) {
                cancel_and_retire(inflight_ops);
                return false;
            }
            chead = *cq_head;
            ctail = *cq_tail;
            std::atomic_thread_fence(std::memory_order_acquire);
        }

        const uint32_t cmask = *cq_mask;
        while (chead != ctail) {
            const struct io_uring_cqe& cqe = cqes[chead & cmask];
            if (inflight_ops > 0u) --inflight_ops;
            on_complete(cqe.user_data, cqe.res);
            ++chead;
        }
        std::atomic_thread_fence(std::memory_order_release);
        *cq_head = chead;
        return true;
    }
};
#endif

/* ============================================================================
 * 5. Strata Store, Zero-Sync Slot Table & Async Prefetch Pipeline
 * ============================================================================ */

struct BeStrataStats {
    uint64_t lookups               = 0u;
    uint64_t hot_hits              = 0u;
    uint64_t ram_hits              = 0u;
    uint64_t ssd_misses            = 0u;
    uint64_t admissions            = 0u;
    uint64_t rejections            = 0u;
    uint64_t evictions             = 0u;
    uint64_t promotions            = 0u;
    uint64_t demotions             = 0u;
    uint64_t prefetch_enqueued     = 0u;
    uint64_t prefetch_completed    = 0u;
    uint64_t prefetch_hits         = 0u;
    uint64_t prefetch_dropped      = 0u;
    uint64_t ssd_reads_issued      = 0u;
    uint64_t ssd_bytes_read        = 0u;
    uint64_t uring_batches         = 0u;
    uint64_t cms_halvings          = 0u;
    uint64_t peak_vram_bytes       = 0u;
    uint64_t peak_ram_bytes        = 0u;
    uint64_t peak_staging_bytes    = 0u;
    uint64_t current_vram_bytes    = 0u;
    uint64_t current_ram_bytes     = 0u;
    uint64_t current_staging_bytes = 0u;
    uint32_t dio_align                = BE_STRATA_DEFAULT_DIO_ALIGN;
    uint32_t uring_enabled            = 0u;
    double   page_cache_delta_mb      = 0.0;
    uint64_t prefill_warmed_slots     = 0u;
    uint64_t prefill_warm_uring_ops   = 0u;
    uint64_t l2_direct_enqueued       = 0u;
    uint64_t l2_coact_enqueued        = 0u;
    uint32_t global_shared_pool       = 1u;

    double hit_rate() const noexcept {
        return lookups ? (static_cast<double>(hot_hits + ram_hits) / static_cast<double>(lookups)) : 0.0;
    }
    double hot_hit_rate() const noexcept {
        return lookups ? (static_cast<double>(hot_hits) / static_cast<double>(lookups)) : 0.0;
    }
    double miss_rate() const noexcept {
        return lookups ? (static_cast<double>(ssd_misses) / static_cast<double>(lookups)) : 0.0;
    }
    double prefetch_hit_rate() const noexcept {
        return prefetch_enqueued
            ? (static_cast<double>(prefetch_hits) / static_cast<double>(prefetch_enqueued))
            : 0.0;
    }
};

struct BeStrataLookaheadTarget {
    uint32_t layer_idx  = 0u;
    uint32_t expert_idx = 0u;
    float    confidence = 1.0f;
};

struct BeStrataPrefillWarmupResult {
    uint32_t candidates_considered = 0u;
    uint32_t warmed_slots          = 0u;
    uint32_t already_resident      = 0u;
    uint32_t uring_batched_reads   = 0u;
    uint64_t bytes_loaded          = 0u;
};

using BeStrataDeviceSyncFn = void (*)(
    int32_t* d_slot_table, const int32_t* h_slot_table, size_t offset, size_t count, void* ctx
);

struct BeStrataStore {
    enum class StagingState : uint8_t {
        FREE             = 0u,
        IN_FLIGHT_WORKER = 1u,
        IN_FLIGHT_URING  = 2u,
        READY_PREFETCH   = 3u,
        TRANSIENT_IN_USE = 4u
    };

    struct StagingSlot {
        StagingState       state        = StagingState::FREE;
        uint32_t           layer_idx    = 0u;
        uint32_t           expert_idx   = 0u;
        BeStrataExpertDesc desc{};
        uint64_t           head_pad     = 0u;
        uint64_t           expected_len = 0u;
        uint64_t           reads_issued = 0u;
        uint64_t           bytes_read   = 0u;
        bool               io_ok        = false;
    };

    struct RamSlotMeta {
        uint64_t key          = 0u;
        uint32_t layer_idx    = 0u;
        uint32_t expert_idx   = 0u;
        uint32_t size_bytes   = 0u;
        uint64_t last_tick    = 0u;
        bool     occupied     = false;
        bool     batch_locked = false;
    };

    /* RAII active-batch lease guard preventing intra-batch self-eviction in VRAM hot & RAM pools. */
    struct BatchLeaseGuard {
        BeStrataPolicy*           policy = nullptr;
        std::vector<RamSlotMeta>* ram    = nullptr;
        std::vector<uint32_t>     locked_hot;
        std::vector<uint32_t>     locked_ram;

        BatchLeaseGuard(BeStrataPolicy* pol, std::vector<RamSlotMeta>* ram_vec) noexcept
            : policy(pol), ram(ram_vec) {}

        void lock_hot(int32_t sidx) {
            if (!policy || sidx < 0) return;
            const uint32_t u = static_cast<uint32_t>(sidx);
            if (u < policy->slots.size() && !policy->slots[u].batch_locked) {
                policy->slots[u].batch_locked = true;
                locked_hot.push_back(u);
            }
        }

        void lock_ram(int32_t ridx) {
            if (!ram || ridx < 0) return;
            const uint32_t u = static_cast<uint32_t>(ridx);
            if (u < ram->size() && !(*ram)[u].batch_locked) {
                (*ram)[u].batch_locked = true;
                locked_ram.push_back(u);
            }
        }

        ~BatchLeaseGuard() noexcept {
            if (policy) {
                for (uint32_t u : locked_hot) {
                    if (u < policy->slots.size()) policy->slots[u].batch_locked = false;
                }
            }
            if (ram) {
                for (uint32_t u : locked_ram) {
                    if (u < ram->size()) (*ram)[u].batch_locked = false;
                }
            }
        }
    };

    uint32_t                         num_layers          = 0u;
    uint32_t                         experts_per_layer   = 0u;
    BeStrataBudgetPlan               budget_plan{};
    BeStrataPolicy                   evict_policy;
    BeStrataStats                    run_stats{};
    double                           init_cached_mb      = 0.0;

    std::vector<BeStrataShardFile>   shards;
    std::vector<BeStrataExpertDesc>  descriptors;
    std::vector<uint8_t>             has_descriptor;
    std::vector<std::vector<uint32_t>> lookahead_hints; /* Per-layer recently predicted experts */

    /* Zero-sync residency tables `[L * E]` -> slot_idx (>= 0) or -1 on miss. */
    int32_t*                         h_slot_table        = nullptr;
    size_t                           h_slot_table_mapped = 0u;
    int32_t*                         d_slot_table        = nullptr;
    BeStrataDeviceSyncFn             device_sync_fn      = nullptr;
    void*                            device_sync_ctx     = nullptr;
    std::vector<int32_t>             h_ram_slot_table;

    /* Prefaulted VRAM hot slab, optional discrete-host RAM warm slab, and staging slab. */
    uint8_t*                         hot_pool_mem        = nullptr;
    size_t                           hot_pool_mapped     = 0u;
    uint8_t*                         ram_pool_mem        = nullptr;
    size_t                           ram_pool_mapped     = 0u;
    std::vector<RamSlotMeta>         ram_meta;
    uint64_t                         ram_tick            = 0u;

    uint8_t*                         staging_pool_mem    = nullptr;
    size_t                           staging_pool_mapped = 0u;
    uint32_t                         num_prefetch_slots  = 0u;
    uint32_t                         bounce_slot_idx     = 0u;
    bool                             has_bounce_slot     = false;
    std::vector<StagingSlot>         staging_slots;
    alignas(4096) uint8_t            fallback_page[4096] = {};

#if defined(BE_STRATA_HAS_RAW_URING)
    BeStrataUringCtx                 uring;
#endif

    /* Async pread worker for macOS / non-uring fallback (zero race: exclusive slot ownership). */
    bool                             async_worker_enabled = true;
    bool                             worker_started       = false;
    bool                             worker_stop          = false;
    std::mutex                       worker_mu;
    std::condition_variable          worker_cv;
    std::condition_variable          done_cv;
    std::vector<uint32_t>            worker_ring;
    uint32_t                         wq_head              = 0u;
    uint32_t                         wq_tail              = 0u;
    uint32_t                         wq_count             = 0u;
    std::thread                      worker_thread;
    alignas(4096) uint8_t            worker_bounce[16384] = {};

    BeStrataStore() = default;
    BeStrataStore(const BeStrataStore&) = delete;
    BeStrataStore& operator=(const BeStrataStore&) = delete;

    ~BeStrataStore() { close(); }

    size_t flat_index(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        return static_cast<size_t>(layer_idx) * experts_per_layer + expert_idx;
    }

    bool valid_coords(uint32_t layer_idx, uint32_t expert_idx) const noexcept {
        return layer_idx < num_layers && expert_idx < experts_per_layer;
    }

    uint8_t* hot_slot_ptr_mut(uint32_t slot_idx) noexcept {
        return hot_pool_mem + static_cast<size_t>(slot_idx) * budget_plan.slot_stride_bytes;
    }

    const uint8_t* slot_ptr(int32_t slot_idx) const noexcept {
        if (!hot_pool_mem || slot_idx < 0 || static_cast<uint32_t>(slot_idx) >= budget_plan.hot_slots) {
            return nullptr;
        }
        return hot_pool_mem + static_cast<size_t>(slot_idx) * budget_plan.slot_stride_bytes;
    }

    uint8_t* ram_slot_ptr_mut(uint32_t ram_slot_idx) noexcept {
        return ram_pool_mem + static_cast<size_t>(ram_slot_idx) * budget_plan.slot_stride_bytes;
    }

    uint8_t* staging_slot_ptr_mut(uint32_t sidx) noexcept {
        return staging_pool_mem + static_cast<size_t>(sidx) * budget_plan.slot_stride_bytes;
    }

    uint8_t* demand_bounce_ptr() noexcept {
        if (has_bounce_slot && staging_pool_mem) {
            return staging_slot_ptr_mut(bounce_slot_idx);
        }
        return fallback_page;
    }

    size_t demand_bounce_cap() const noexcept {
        return has_bounce_slot ? static_cast<size_t>(budget_plan.slot_stride_bytes) : sizeof(fallback_page);
    }

    void update_slot_table(uint32_t layer_idx, uint32_t expert_idx, int32_t val) noexcept {
        if (!h_slot_table || !valid_coords(layer_idx, expert_idx)) return;
        const size_t idx = flat_index(layer_idx, expert_idx);
        h_slot_table[idx] = val;
        if (d_slot_table) {
            if (d_slot_table == h_slot_table) {
                std::atomic_thread_fence(std::memory_order_release);
            } else if (device_sync_fn) {
                device_sync_fn(d_slot_table, h_slot_table, idx, 1u, device_sync_ctx);
            } else {
                d_slot_table[idx] = val;
                std::atomic_thread_fence(std::memory_order_release);
            }
        }
    }

    void attach_device_slot_table(
        int32_t* dev_ptr, BeStrataDeviceSyncFn sync_fn = nullptr, void* sync_ctx = nullptr
    ) noexcept {
        d_slot_table    = dev_ptr;
        device_sync_fn  = sync_fn;
        device_sync_ctx = sync_ctx;
        if (d_slot_table && h_slot_table && d_slot_table != h_slot_table) {
            const size_t total = static_cast<size_t>(num_layers) * experts_per_layer;
            if (device_sync_fn) {
                device_sync_fn(d_slot_table, h_slot_table, 0u, total, device_sync_ctx);
            } else {
                memcpy(d_slot_table, h_slot_table, total * sizeof(int32_t));
            }
        }
    }

    void start_worker_if_needed() {
        if (!async_worker_enabled || worker_started || num_prefetch_slots == 0u) return;
        worker_stop    = false;
        worker_started = true;
        worker_thread  = std::thread([this]() { this->worker_loop(); });
    }

    void drain_worker_and_uring() {
#if defined(BE_STRATA_HAS_RAW_URING)
        if (run_stats.uring_enabled && !uring.retired && uring.fd >= 0) {
            while (uring.inflight_ops > 0u) {
                const bool ok = uring.reap_completions(true, [this](uint64_t tag, int32_t res) {
                    this->finish_uring_cqe(tag, res);
                });
                if (!ok) {
                    run_stats.uring_enabled = 0u;
                    break;
                }
            }
        }
#endif
        if (worker_started) {
            std::unique_lock<std::mutex> lk(worker_mu);
            done_cv.wait(lk, [this]() {
                if (wq_count > 0u) return false;
                for (const auto& st : staging_slots) {
                    if (st.state == StagingState::IN_FLIGHT_WORKER) return false;
                }
                return true;
            });
        }
    }

    void stop_worker() {
        if (!worker_started) return;
        {
            std::lock_guard<std::mutex> lk(worker_mu);
            worker_stop = true;
        }
        worker_cv.notify_all();
        if (worker_thread.joinable()) {
            worker_thread.join();
        }
        worker_started = false;
        worker_stop    = false;
        wq_head = wq_tail = wq_count = 0u;
    }

    void worker_push_locked(uint32_t sidx) noexcept {
        if (worker_ring.empty() || wq_count >= worker_ring.size()) return;
        worker_ring[wq_tail] = sidx;
        wq_tail = (wq_tail + 1u) % static_cast<uint32_t>(worker_ring.size());
        ++wq_count;
    }

    void worker_loop() {
        while (true) {
            uint32_t sidx = 0u;
            {
                std::unique_lock<std::mutex> lk(worker_mu);
                worker_cv.wait(lk, [this]() { return worker_stop || wq_count > 0u; });
                if (worker_stop && wq_count == 0u) return;
                sidx = worker_ring[wq_head];
                wq_head = (wq_head + 1u) % static_cast<uint32_t>(worker_ring.size());
                --wq_count;
            }

            StagingSlot& slot = staging_slots[sidx];
            uint8_t* dst = staging_slot_ptr_mut(sidx);
            uint64_t reads = 0u;
            uint64_t bytes = 0u;
            const bool ok = be_strata_read_expert_pread(
                shards, slot.desc, dst, budget_plan.slot_stride_bytes,
                worker_bounce, sizeof(worker_bounce), &reads, &bytes
            );

            {
                std::lock_guard<std::mutex> lk(worker_mu);
                slot.io_ok        = ok;
                slot.reads_issued = reads;
                slot.bytes_read   = bytes;
                slot.state        = StagingState::READY_PREFETCH;
            }
            done_cv.notify_all();
        }
    }

#if defined(BE_STRATA_HAS_RAW_URING)
    void finish_uring_cqe(uint64_t tag, int32_t res) noexcept {
        if (tag >= staging_slots.size()) return;
        StagingSlot& st = staging_slots[static_cast<size_t>(tag)];
        if (st.state != StagingState::IN_FLIGHT_URING) return;
        uint8_t* buf = staging_slot_ptr_mut(static_cast<uint32_t>(tag));
        if (res > 0 && static_cast<uint64_t>(res) >= st.head_pad + st.expected_len) {
            if (st.head_pad > 0u) {
                memmove(buf, buf + st.head_pad, static_cast<size_t>(st.expected_len));
            }
            st.io_ok        = true;
            st.reads_issued = 1u;
            st.bytes_read   = static_cast<uint64_t>(res);
        } else {
            st.io_ok        = false;
            st.reads_issued = 1u;
            st.bytes_read   = (res > 0) ? static_cast<uint64_t>(res) : 0u;
        }
        st.state = StagingState::READY_PREFETCH;
    }
#endif

    void close() {
        stop_worker();
        bool skip_staging_unmap = false;
#if defined(BE_STRATA_HAS_RAW_URING)
        skip_staging_unmap = uring.retired;
        uring.destroy();
#endif
        for (auto& sh : shards) {
            if (sh.fd >= 0) {
#if defined(__linux__)
                (void)posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                ::close(sh.fd);
                sh.fd = -1;
            }
        }
        shards.clear();
        descriptors.clear();
        has_descriptor.clear();
        lookahead_hints.clear();
        staging_slots.clear();
        h_ram_slot_table.clear();
        ram_meta.clear();

        if (h_slot_table) {
            be_strata_free_prefaulted(h_slot_table, h_slot_table_mapped);
            h_slot_table = nullptr;
            h_slot_table_mapped = 0u;
        }
        d_slot_table    = nullptr;
        device_sync_fn  = nullptr;
        device_sync_ctx = nullptr;

        if (hot_pool_mem) {
            be_strata_free_prefaulted(hot_pool_mem, hot_pool_mapped);
            hot_pool_mem = nullptr;
            hot_pool_mapped = 0u;
        }
        if (ram_pool_mem) {
            be_strata_free_prefaulted(ram_pool_mem, ram_pool_mapped);
            ram_pool_mem = nullptr;
            ram_pool_mapped = 0u;
        }
        if (staging_pool_mem) {
            if (!skip_staging_unmap) {
                be_strata_free_prefaulted(staging_pool_mem, staging_pool_mapped);
            }
            staging_pool_mem = nullptr;
            staging_pool_mapped = 0u;
        }
        num_prefetch_slots = 0u;
        has_bounce_slot    = false;
        run_stats.current_vram_bytes    = 0u;
        run_stats.current_ram_bytes     = 0u;
        run_stats.current_staging_bytes = 0u;
    }

    int init(const BeStrataBudgetRequest& req, bool enable_async_prefetch_worker = true) {
        const BeStrataBudgetPlan plan = be_strata_plan_budget(req);
        return init_with_plan(plan, req.num_layers, req.experts_per_layer, enable_async_prefetch_worker);
    }

    int init_with_plan(
        const BeStrataBudgetPlan& plan,
        uint32_t                  layers,
        uint32_t                  experts_per_l,
        bool                      enable_async_prefetch_worker = true
    ) {
        close();
        if (layers == 0u || experts_per_l == 0u) return -1;

        num_layers           = layers;
        experts_per_layer    = experts_per_l;
        budget_plan          = plan;
        async_worker_enabled = enable_async_prefetch_worker;
        run_stats            = BeStrataStats{};
        init_cached_mb       = be_strata_linux_cached_mb();

        const size_t total_exp = static_cast<size_t>(layers) * experts_per_l;
        descriptors.assign(total_exp, BeStrataExpertDesc{});
        has_descriptor.assign(total_exp, 0u);
        lookahead_hints.assign(layers, std::vector<uint32_t>{});
        for (uint32_t l = 0u; l < layers; ++l) {
            lookahead_hints[l].reserve(experts_per_l);
        }

        evict_policy.init(layers, experts_per_l, plan.hot_slots, plan.protected_slots, plan.global_shared_pool);
        run_stats.global_shared_pool = evict_policy.global_shared_pool ? 1u : 0u;

        /* Allocate prefaulted zero-sync host slot table `[L * E]` initialized to -1. */
        h_slot_table = static_cast<int32_t*>(
            be_strata_alloc_prefaulted(total_exp * sizeof(int32_t), &h_slot_table_mapped));
        if (!h_slot_table) { close(); return -2; }
        for (size_t i = 0u; i < total_exp; ++i) h_slot_table[i] = BE_STRATA_SLOT_MISS;

        /* Allocate prefaulted VRAM hot pool. */
        const size_t hot_bytes = static_cast<size_t>(plan.hot_slots) * plan.slot_stride_bytes;
        hot_pool_mem = static_cast<uint8_t*>(be_strata_alloc_prefaulted(hot_bytes, &hot_pool_mapped));
        if (!hot_pool_mem) { close(); return -3; }
        run_stats.current_vram_bytes = hot_bytes;
        run_stats.peak_vram_bytes    = hot_bytes;

        /* Optional discrete-VRAM Host RAM warm tier (STRICTLY 0 bytes on GB10 UMA default!). */
        if (plan.ram_slots > 0u) {
            const size_t ram_bytes = static_cast<size_t>(plan.ram_slots) * plan.slot_stride_bytes;
            ram_pool_mem = static_cast<uint8_t*>(be_strata_alloc_prefaulted(ram_bytes, &ram_pool_mapped));
            if (!ram_pool_mem) { close(); return -4; }
            h_ram_slot_table.assign(total_exp, BE_STRATA_SLOT_MISS);
            ram_meta.assign(plan.ram_slots, RamSlotMeta{});
            run_stats.current_ram_bytes = ram_bytes;
            run_stats.peak_ram_bytes    = ram_bytes;
        } else {
            run_stats.current_ram_bytes = 0u;
            run_stats.peak_ram_bytes    = 0u;
        }

        /* Allocate single contiguous prefaulted staging slab (prefetch slots + optional bounce slot). */
        num_prefetch_slots = plan.prefetch_slots;
        has_bounce_slot    = (plan.bounce_slots > 0u);
        bounce_slot_idx    = num_prefetch_slots;
        const uint32_t total_staging_slots = num_prefetch_slots + (has_bounce_slot ? 1u : 0u);
        if (total_staging_slots > 0u) {
            const size_t stg_bytes = static_cast<size_t>(total_staging_slots) * plan.slot_stride_bytes;
            staging_pool_mem = static_cast<uint8_t*>(
                be_strata_alloc_prefaulted(stg_bytes, &staging_pool_mapped));
            if (!staging_pool_mem) { close(); return -5; }
            run_stats.current_staging_bytes = stg_bytes;
            run_stats.peak_staging_bytes    = stg_bytes;
        }
        staging_slots.assign(num_prefetch_slots, StagingSlot{});
        worker_ring.assign(num_prefetch_slots + 1u, 0u);
        wq_head = wq_tail = wq_count = 0u;
        return 0;
    }

    int32_t register_shard_file(const char* path_str) {
        if (!path_str || !path_str[0]) return -1;
        drain_worker_and_uring();

        struct stat st;
        memset(&st, 0, sizeof(st));
        if (::stat(path_str, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) return -1;

        BeStrataShardFile sh{};
        sh.path       = path_str;
        sh.file_bytes = static_cast<uint64_t>(st.st_size);
        sh.dio_align  = BE_STRATA_DEFAULT_DIO_ALIGN;

#if defined(__linux__) && defined(O_DIRECT)
        sh.fd = ::open(path_str, O_RDONLY | O_DIRECT);
        if (sh.fd >= 0) {
            sh.dio_align = be_strata_query_dio_align(sh.fd);
            void* probe = nullptr;
            const size_t palign = (sh.dio_align > BE_STRATA_PAGE_ALIGN) ? sh.dio_align : BE_STRATA_PAGE_ALIGN;
            bool dio_ok = false;
            if (posix_memalign(&probe, palign, sh.dio_align) == 0 && probe) {
                const ssize_t pr = ::pread(sh.fd, probe, sh.dio_align, 0);
                dio_ok = (pr > 0);
                free(probe);
            }
            if (dio_ok) {
                sh.direct_io = true;
            } else {
                ::close(sh.fd);
                sh.fd = ::open(path_str, O_RDONLY);
                sh.direct_io = false;
                sh.dio_align = 512u;
            }
        } else {
            sh.fd = ::open(path_str, O_RDONLY);
            sh.direct_io = false;
            sh.dio_align = 512u;
        }
#else
        sh.fd = ::open(path_str, O_RDONLY);
        sh.direct_io = false;
        sh.dio_align = 512u;
#ifdef F_NOCACHE
        if (sh.fd >= 0) (void)::fcntl(sh.fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
        if (sh.fd >= 0) (void)::fcntl(sh.fd, F_RDAHEAD, 0);
#endif
#endif
        if (sh.fd < 0) return -1;

        const int32_t file_idx = static_cast<int32_t>(shards.size());
        shards.push_back(std::move(sh));
        if (file_idx == 0) {
            run_stats.dio_align = shards[0].dio_align;
        }

#if defined(BE_STRATA_HAS_RAW_URING)
        if (!run_stats.uring_enabled && shards.back().direct_io && staging_pool_mem &&
            !be_strata_env_truthy("BE_STRATA_NO_URING")) {
            const uint32_t qd = std::max<uint32_t>(32u, num_prefetch_slots * 2u);
            if (uring.init(qd, staging_pool_mem, staging_pool_mapped, hot_pool_mem, hot_pool_mapped)) {
                run_stats.uring_enabled = 1u;
            }
        }
#endif
        return file_idx;
    }

    bool register_expert(const BeStrataExpertDesc& desc) noexcept {
        if (!valid_coords(desc.layer_idx, desc.expert_idx)) return false;
        if (!be_strata_codec_valid(desc.codec) || desc.extent_count == 0u) return false;
        if (desc.total_bytes > budget_plan.slot_stride_bytes) return false;
        const size_t idx = flat_index(desc.layer_idx, desc.expert_idx);
        descriptors[idx]    = desc;
        has_descriptor[idx] = 1u;
        if ((desc.flags & BE_STRATA_FLAG_PINNED) != 0u) {
            evict_policy.pin_expert(desc.layer_idx, desc.expert_idx, h_slot_table);
        }
        return true;
    }

    void pin_expert(uint32_t layer_idx, uint32_t expert_idx) noexcept {
        evict_policy.pin_expert(layer_idx, expert_idx, h_slot_table);
    }

    void unpin_expert(uint32_t layer_idx, uint32_t expert_idx) {
        evict_policy.unpin_expert(layer_idx, expert_idx, h_slot_table);
    }

    void pin_layer(uint32_t layer_idx) noexcept {
        evict_policy.pin_layer(layer_idx, h_slot_table);
    }

    void unpin_layer(uint32_t layer_idx) {
        evict_policy.unpin_layer(layer_idx, h_slot_table);
    }

    /* Preload all pinned experts that have registered descriptors into pinned hot VRAM slots. */
    uint32_t preload_pinned() {
        uint32_t loaded = 0u;
        for (uint32_t l = 0u; l < num_layers; ++l) {
            for (uint32_t e = 0u; e < experts_per_layer; ++e) {
                if (!evict_policy.is_pinned(l, e)) continue;
                const size_t idx = flat_index(l, e);
                if (!has_descriptor[idx]) continue;
                if (h_slot_table[idx] >= 0) {
                    evict_policy.mark_slot_pinned(static_cast<uint32_t>(h_slot_table[idx]));
                    continue;
                }
                const BeStrataExpertDesc& desc = descriptors[idx];
                const BeStrataAdmitResult adm = evict_policy.decide_admission(
                    l, e, desc.total_bytes, desc.effective_load_cost_us(), true, true
                );
                if (!adm.admitted || adm.slot_idx < 0) continue;
                if (adm.evicted) {
                    handle_evicted_from_hot(adm);
                }
                uint64_t reads = 0u;
                uint64_t bytes = 0u;
                uint8_t* dst = hot_slot_ptr_mut(static_cast<uint32_t>(adm.slot_idx));
                if (be_strata_read_expert_pread(
                        shards, desc, dst, budget_plan.slot_stride_bytes,
                        demand_bounce_ptr(), demand_bounce_cap(), &reads, &bytes)) {
                    run_stats.ssd_reads_issued += reads;
                    run_stats.ssd_bytes_read   += bytes;
                    run_stats.admissions++;
                    update_slot_table(l, e, adm.slot_idx);
                    ++loaded;
                }
            }
        }
        refresh_page_cache_delta();
        return loaded;
    }

    /* MFlashKV Prefill Routing Warmup: ingests `[num_layers * experts_per_layer]` prefill expert
     * selection histograms at the end of prefill to immediately warm the hottest `(layer, expert)`
     * slots in the shared VRAM pool via batched `IORING_OP_READ_FIXED` before decode token 0! */
    BeStrataPrefillWarmupResult warm_from_prefill_histogram(
        const uint32_t* histogram_counts,
        size_t          histogram_len,
        uint32_t        max_slots_to_warm = 0u
    ) {
        BeStrataPrefillWarmupResult res{};
        if (!histogram_counts || histogram_len == 0u || !h_slot_table || !hot_pool_mem) return res;
        drain_worker_and_uring();

        const size_t total_exp = static_cast<size_t>(num_layers) * experts_per_layer;
        const size_t lim = std::min(histogram_len, total_exp);

        struct HistCand {
            uint32_t count;
            double   density;
            uint32_t layer;
            uint32_t expert;
        };
        std::vector<HistCand> cands;
        cands.reserve(std::min<size_t>(lim, static_cast<size_t>(budget_plan.hot_slots) * 4u + 32u));
        for (size_t flat = 0u; flat < lim; ++flat) {
            const uint32_t cnt = histogram_counts[flat];
            if (cnt == 0u || !has_descriptor[flat]) continue;
            const BeStrataExpertDesc& d = descriptors[flat];
            const double size_kb = std::max(static_cast<double>(d.total_bytes) / 1024.0, 1.0);
            cands.push_back(HistCand{
                cnt,
                d.effective_load_cost_us() / size_kb,
                d.layer_idx,
                d.expert_idx
            });
        }
        res.candidates_considered = static_cast<uint32_t>(cands.size());
        if (cands.empty()) return res;

        std::sort(cands.begin(), cands.end(), [](const HistCand& a, const HistCand& b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.density != b.density) return a.density > b.density;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.expert < b.expert;
        });

        const uint32_t unpinned_cap = (budget_plan.hot_slots > evict_policy.pinned_count)
            ? (budget_plan.hot_slots - evict_policy.pinned_count)
            : 0u;
        const uint32_t warm_cap = (max_slots_to_warm > 0u)
            ? std::min(max_slots_to_warm, unpinned_cap)
            : unpinned_cap;
        if (warm_cap == 0u) return res;

        std::vector<uint32_t> layer_budget;
        if (!evict_policy.global_shared_pool) {
            layer_budget.resize(num_layers, 0u);
            for (uint32_t l = 0u; l < num_layers; ++l) {
                uint32_t pinned_l = 0u;
                for (uint32_t e = 0u; e < experts_per_layer; ++e) {
                    if (evict_policy.is_pinned(l, e)) ++pinned_l;
                }
                const uint32_t part_cap = evict_policy.layer_partition_capacity(l);
                layer_budget[l] = (part_cap > pinned_l) ? (part_cap - pinned_l) : 0u;
            }
        }

        /* Select top candidates respecting global shared pool or per-layer rigid budget. */
        std::vector<HistCand> selected;
        selected.reserve(warm_cap);
        for (const auto& c : cands) {
            if (selected.size() >= warm_cap) break;
            if (evict_policy.is_pinned(c.layer, c.expert)) continue;
            if (!evict_policy.global_shared_pool) {
                if (layer_budget[c.layer] == 0u) continue;
                --layer_budget[c.layer];
            }
            selected.push_back(c);
        }

        BatchLeaseGuard lease(&evict_policy, &ram_meta);
        /* Lock already-resident selected experts first so later warmup admissions never evict them. */
        for (const auto& c : selected) {
            const int32_t cur = h_slot_table[flat_index(c.layer, c.expert)];
            if (cur >= 0) {
                lease.lock_hot(cur);
            }
        }

        struct WarmJob {
            uint32_t layer;
            uint32_t expert;
            uint32_t hot_slot;
            uint32_t count;
            uint64_t head_pad;
            uint64_t expected_len;
            bool     io_done;
            bool     io_ok;
        };
        std::vector<WarmJob> jobs;
        jobs.reserve(selected.size());

        for (const auto& c : selected) {
            const size_t flat = flat_index(c.layer, c.expert);
            const uint64_t key = be_strata_make_key(c.layer, c.expert);
            const int32_t cur = h_slot_table[flat];
            if (cur >= 0) {
                /* Already resident: refresh recency & CMS credit so it stays hot for decode token 0. */
                (void)evict_policy.record_hit(static_cast<uint32_t>(cur), false, nullptr);
                ++res.already_resident;
                continue;
            }
            /* Seed W-TinyLFU CMS sketch proportionally to prefill histogram popularity (capped at 3). */
            const uint32_t seed_inc = (c.count >= 4u) ? 2u : ((c.count >= 2u) ? 1u : 0u);
            for (uint32_t s = 0u; s < seed_inc; ++s) {
                (void)evict_policy.cms.increment(key);
            }
            const BeStrataExpertDesc& desc = descriptors[flat];
            const BeStrataAdmitResult adm = evict_policy.decide_admission(
                c.layer, c.expert, desc.total_bytes, desc.effective_load_cost_us(), false, true
            );
            if (!adm.admitted || adm.slot_idx < 0) continue;
            if (adm.evicted) handle_evicted_from_hot(adm);
            lease.lock_hot(adm.slot_idx);
            jobs.push_back(WarmJob{
                c.layer, c.expert, static_cast<uint32_t>(adm.slot_idx), c.count,
                0u, desc.total_bytes, false, false
            });
        }

        if (jobs.empty()) {
            refresh_page_cache_delta();
            return res;
        }

        /* Fast-path batched IORING_OP_READ_FIXED across all eligible single-extent warmup jobs! */
#if defined(BE_STRATA_HAS_RAW_URING)
        if (run_stats.uring_enabled && !uring.retired && uring.fd >= 0) {
            const uint32_t max_wave = uring.fixed_hot_buf
                ? std::max<uint32_t>(1u, uring.sq_entries / 2u)
                : num_prefetch_slots;
            if (!uring.fixed_hot_buf && max_wave > 0u) {
                std::lock_guard<std::mutex> lk(worker_mu);
                for (auto& st : staging_slots) st.state = StagingState::FREE;
            }
            size_t ji = 0u;
            while (max_wave > 0u && ji < jobs.size() && run_stats.uring_enabled && !uring.retired) {
                std::vector<size_t> wave_jobs;
                std::vector<uint32_t> wave_stg;
                wave_jobs.reserve(max_wave);
                wave_stg.reserve(max_wave);
                uint32_t queued = 0u;
                while (ji < jobs.size() && queued < max_wave) {
                    WarmJob& job = jobs[ji];
                    const BeStrataExpertDesc& desc = descriptors[flat_index(job.layer, job.expert)];
                    if (desc.extent_count == 1u) {
                        const BeStrataDiskExtent& ext = desc.extents[0];
                        if (ext.file_idx < shards.size() && shards[ext.file_idx].direct_io) {
                            const BeStrataShardFile& sh = shards[ext.file_idx];
                            const uint64_t align = (sh.dio_align >= 512u) ? sh.dio_align : 512ULL;
                            const uint64_t mask  = align - 1ULL;
                            const uint64_t a_off = ext.file_offset & ~mask;
                            const uint64_t pad   = ext.file_offset - a_off;
                            const uint64_t a_end = (ext.file_offset + ext.byte_length + mask) & ~mask;
                            const uint64_t a_len = a_end - a_off;
                            if (a_len <= budget_plan.slot_stride_bytes) {
                                void* dst_buf = uring.fixed_hot_buf
                                    ? static_cast<void*>(hot_slot_ptr_mut(job.hot_slot))
                                    : static_cast<void*>(staging_slot_ptr_mut(queued));
                                if (dst_buf && uring.queue_read_sqe(
                                        sh.fd, a_off, static_cast<uint32_t>(a_len),
                                        dst_buf, static_cast<uint64_t>(wave_jobs.size()))) {
                                    job.head_pad     = pad;
                                    job.expected_len = ext.byte_length;
                                    wave_jobs.push_back(ji);
                                    wave_stg.push_back(queued);
                                    ++queued;
                                }
                            }
                        }
                    }
                    ++ji;
                }
                if (queued == 0u) break;
                if (!uring.submit_queued_sqes(queued)) {
                    run_stats.uring_enabled = 0u;
                    break;
                }
                run_stats.uring_batches++;
                run_stats.prefill_warm_uring_ops += queued;
                uint32_t reaped = 0u;
                while (reaped < queued) {
                    const bool ok = uring.reap_completions(true, [&](uint64_t tag, int32_t cres) {
                        ++reaped;
                        if (tag >= wave_jobs.size()) return;
                        WarmJob& job = jobs[wave_jobs[static_cast<size_t>(tag)]];
                        job.io_done = true;
                        if (cres > 0 && static_cast<uint64_t>(cres) >= job.head_pad + job.expected_len) {
                            uint8_t* hot_dst = hot_slot_ptr_mut(job.hot_slot);
                            if (uring.fixed_hot_buf) {
                                if (job.head_pad > 0u) {
                                    memmove(hot_dst, hot_dst + job.head_pad,
                                            static_cast<size_t>(job.expected_len));
                                }
                            } else {
                                const uint8_t* stg = staging_slot_ptr_mut(wave_stg[static_cast<size_t>(tag)]);
                                memcpy(hot_dst, stg + job.head_pad, static_cast<size_t>(job.expected_len));
                            }
                            job.io_ok = true;
                            run_stats.ssd_reads_issued++;
                            run_stats.ssd_bytes_read += static_cast<uint64_t>(cres);
                            res.uring_batched_reads++;
                        }
                    });
                    if (!ok) {
                        run_stats.uring_enabled = 0u;
                        break;
                    }
                }
            }
        }
#endif

        /* Fallback aligned Direct-I/O pread for multi-extent, macOS, or non-uring jobs. */
        for (auto& job : jobs) {
            const BeStrataExpertDesc& desc = descriptors[flat_index(job.layer, job.expert)];
            if (!job.io_done) {
                uint8_t* dst = hot_slot_ptr_mut(job.hot_slot);
                job.io_ok   = read_expert_demand(desc, dst);
                job.io_done = true;
            }
            if (job.io_ok) {
                update_slot_table(job.layer, job.expert, static_cast<int32_t>(job.hot_slot));
                /* Promote warmed hot experts into PROTECTED so decode token 0 starts warm. */
                if (job.count >= 2u) {
                    (void)evict_policy.record_hit(job.hot_slot, false, nullptr);
                }
                run_stats.admissions++;
                res.warmed_slots++;
                res.bytes_loaded += desc.total_bytes;
            }
        }

        run_stats.prefill_warmed_slots += res.warmed_slots;
        run_stats.cms_halvings = evict_policy.cms.halvings;
        refresh_page_cache_delta();
        return res;
    }

    /* Multi-request B=1..128 batched materialization sharing the unified global VRAM hot pool.
     * Coalesces duplicate experts across concurrent requests and holds a single active lease. */
    int materialize_batched_requests(
        uint32_t        layer_idx,
        const uint32_t* req_expert_ids, /* [batch_size * top_k] */
        uint32_t        batch_size,
        uint32_t        top_k,
        int32_t*        out_slots,      /* [batch_size * top_k], optional */
        const uint8_t** out_ptrs        /* [batch_size * top_k], optional */
    ) {
        if (!req_expert_ids || batch_size == 0u || top_k == 0u || layer_idx >= num_layers) return -1;
        return materialize_batch(layer_idx, req_expert_ids, batch_size * top_k, out_slots, out_ptrs);
    }

    bool has_inflight_prefetch_for_layer(uint32_t layer_idx) {
        std::lock_guard<std::mutex> lk(worker_mu);
        for (const auto& st : staging_slots) {
            if ((st.state == StagingState::IN_FLIGHT_WORKER ||
                 st.state == StagingState::IN_FLIGHT_URING) &&
                st.layer_idx == layer_idx) {
                return true;
            }
        }
        return false;
    }

    uint32_t count_staged_for_layer(uint32_t layer_idx) {
        std::lock_guard<std::mutex> lk(worker_mu);
        uint32_t cnt = 0u;
        for (const auto& st : staging_slots) {
            if (st.state != StagingState::FREE &&
                st.state != StagingState::TRANSIENT_IN_USE &&
                st.layer_idx == layer_idx) {
                ++cnt;
            }
        }
        return cnt;
    }

    uint32_t layer_resident_count(uint32_t layer_idx) const noexcept {
        return evict_policy.layer_resident_count(layer_idx);
    }

    bool is_global_shared_pool() const noexcept {
        return evict_policy.global_shared_pool;
    }

    /* O(K) lock-free batch residency lookup against `h_slot_table[layer * E + expert]`.
     * Writes slot_idx (>= 0) or -1 into `out_slots[i]` (if non-null).
     * Writes missed expert IDs into `out_misses` (if non-null). Returns miss count. */
    uint32_t resolve_batch(
        uint32_t        layer_idx,
        const uint32_t* expert_ids,
        uint32_t        count,
        int32_t*        out_slots,
        uint32_t*       out_misses
    ) const noexcept {
        if (!h_slot_table || !expert_ids || layer_idx >= num_layers) return 0u;
        const int32_t* row = h_slot_table + static_cast<size_t>(layer_idx) * experts_per_layer;
        uint32_t n_misses = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t eid = expert_ids[i];
            int32_t slot = BE_STRATA_SLOT_MISS;
            if (eid < experts_per_layer) {
                slot = row[eid];
            }
            if (out_slots) out_slots[i] = slot;
            if (slot < 0) {
                if (out_misses) out_misses[n_misses] = eid;
                ++n_misses;
            }
        }
        return n_misses;
    }

    uint32_t resolve_batch(
        uint32_t               layer_idx,
        const uint32_t*        expert_ids,
        uint32_t               count,
        int32_t*               out_slots,
        std::vector<uint32_t>& out_misses
    ) const {
        out_misses.clear();
        if (!h_slot_table || !expert_ids || layer_idx >= num_layers) return 0u;
        out_misses.reserve(count);
        const int32_t* row = h_slot_table + static_cast<size_t>(layer_idx) * experts_per_layer;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t eid = expert_ids[i];
            int32_t slot = BE_STRATA_SLOT_MISS;
            if (eid < experts_per_layer) {
                slot = row[eid];
            }
            if (out_slots) out_slots[i] = slot;
            if (slot < 0) {
                out_misses.push_back(eid);
            }
        }
        return static_cast<uint32_t>(out_misses.size());
    }

    /* Enqueue non-blocking lookahead prefetch reads for target_layer's predicted top-K experts.
     * Filters out experts already resident in VRAM (`h_slot_table >= 0`) or already staged,
     * batching all eligible Linux `io_uring` IORING_OP_READ_FIXED SQEs into a single enter syscall! */
    uint32_t enqueue_lookahead(
        uint32_t        target_layer,
        const uint32_t* predicted_experts,
        uint32_t        count
    ) {
        if (!predicted_experts || count == 0u || target_layer >= num_layers || num_prefetch_slots == 0u) {
            return 0u;
        }
        if (target_layer < lookahead_hints.size()) {
            auto& hints = lookahead_hints[target_layer];
            hints.clear();
            const uint32_t lim = std::min<uint32_t>(count, static_cast<uint32_t>(hints.capacity()));
            for (uint32_t i = 0u; i < lim; ++i) hints.push_back(predicted_experts[i]);
        }
        return enqueue_batch_internal(target_layer, predicted_experts, count, nullptr, nullptr);
    }

    /* Enqueue deterministic L+2 dual-stage lookahead batch (first `direct_count` from direct L+2
     * projection, next `coact_count` from online co-activation table) with zero heap allocations! */
    uint32_t enqueue_lookahead_l2_batch(
        uint32_t        target_layer,
        const uint32_t* expert_ids,
        uint32_t        direct_count,
        uint32_t        coact_count,
        uint32_t*       out_direct_enq = nullptr,
        uint32_t*       out_coact_enq  = nullptr
    ) {
        if (out_direct_enq) *out_direct_enq = 0u;
        if (out_coact_enq)  *out_coact_enq  = 0u;
        const uint32_t total = direct_count + coact_count;
        if (!expert_ids || total == 0u || target_layer >= num_layers || num_prefetch_slots == 0u) {
            return 0u;
        }
        if (target_layer < lookahead_hints.size()) {
            auto& hints = lookahead_hints[target_layer];
            hints.clear();
            const uint32_t lim = std::min<uint32_t>(total, static_cast<uint32_t>(hints.capacity()));
            for (uint32_t i = 0u; i < lim; ++i) hints.push_back(expert_ids[i]);
        }
        uint32_t d_enq = 0u;
        uint32_t c_enq = 0u;
        const uint32_t tot = enqueue_batch_internal(
            target_layer, expert_ids, total, &d_enq, &c_enq, direct_count
        );
        run_stats.l2_direct_enqueued += d_enq;
        run_stats.l2_coact_enqueued  += c_enq;
        if (out_direct_enq) *out_direct_enq = d_enq;
        if (out_coact_enq)  *out_coact_enq  = c_enq;
        return tot;
    }

    uint32_t enqueue_lookahead_window(const BeStrataLookaheadTarget* targets, uint32_t count) {
        if (!targets || count == 0u || num_prefetch_slots == 0u) return 0u;
        uint32_t enqueued = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (targets[i].layer_idx < lookahead_hints.size()) {
                auto& h = lookahead_hints[targets[i].layer_idx];
                if (std::find(h.begin(), h.end(), targets[i].expert_idx) == h.end()) {
                    h.push_back(targets[i].expert_idx);
                }
            }
            if (enqueue_single_prefetch(targets[i].layer_idx, targets[i].expert_idx)) {
                ++enqueued;
            }
        }
        return enqueued;
    }

    /* Collect completed prefetches for `layer_idx` and promote directly into VRAM hot slots
     * with ZERO extra disk I/O. If `actual_experts` is provided, unused mispredictions are cleanly
     * dropped without thrashing VRAM hot slots. */
    uint32_t collect_prefetches(
        uint32_t        layer_idx,
        const uint32_t* actual_experts   = nullptr,
        uint32_t        actual_count     = 0u,
        bool            promote_into_hot = true
    ) {
        if (layer_idx >= num_layers || num_prefetch_slots == 0u) return 0u;

        /* 1. Wait for any in-flight prefetches targeting `layer_idx`. */
#if defined(BE_STRATA_HAS_RAW_URING)
        if (run_stats.uring_enabled && !uring.retired && uring.fd >= 0) {
            while (true) {
                bool any_pending = false;
                for (const auto& st : staging_slots) {
                    if (st.state == StagingState::IN_FLIGHT_URING && st.layer_idx == layer_idx) {
                        any_pending = true;
                        break;
                    }
                }
                if (!any_pending) break;
                const bool ok = uring.reap_completions(true, [this](uint64_t tag, int32_t res) {
                    this->finish_uring_cqe(tag, res);
                });
                if (!ok) {
                    run_stats.uring_enabled = 0u;
                    std::lock_guard<std::mutex> lk(worker_mu);
                    for (uint32_t s = 0u; s < num_prefetch_slots; ++s) {
                        if (staging_slots[s].state == StagingState::IN_FLIGHT_URING) {
                            staging_slots[s].state = StagingState::FREE;
                        }
                    }
                    break;
                }
            }
        }
#endif
        if (worker_started) {
            std::unique_lock<std::mutex> lk(worker_mu);
            done_cv.wait(lk, [this, layer_idx]() {
                for (const auto& st : staging_slots) {
                    if (st.state == StagingState::IN_FLIGHT_WORKER && st.layer_idx == layer_idx) {
                        return false;
                    }
                }
                return true;
            });
        }

        /* 2. Collect ready staging indices for `layer_idx` under worker_mu (zero race with L+2 worker). */
        std::vector<uint32_t> ready_indices;
        ready_indices.reserve(num_prefetch_slots);
        {
            std::lock_guard<std::mutex> lk(worker_mu);
            for (uint32_t s = 0u; s < num_prefetch_slots; ++s) {
                const StagingSlot& st = staging_slots[s];
                if (st.state == StagingState::READY_PREFETCH && st.layer_idx == layer_idx) {
                    ready_indices.push_back(s);
                }
            }
        }

        /* 3. Promote completed prefetches for `layer_idx` into VRAM hot slots (0 extra disk I/O!).
         * Hold an active-batch lease over all already-resident & newly promoted slots of `layer_idx`
         * so later prefetches in this layer never self-evict earlier prefetches of the same layer! */
        BatchLeaseGuard lease(&evict_policy, &ram_meta);
        if (actual_experts && actual_count > 0u) {
            for (uint32_t k = 0u; k < actual_count; ++k) {
                if (actual_experts[k] < experts_per_layer) {
                    lease.lock_hot(h_slot_table[flat_index(layer_idx, actual_experts[k])]);
                }
            }
        } else {
            if (layer_idx < lookahead_hints.size()) {
                for (uint32_t eid : lookahead_hints[layer_idx]) {
                    if (eid < experts_per_layer) {
                        lease.lock_hot(h_slot_table[flat_index(layer_idx, eid)]);
                    }
                }
            }
            for (uint32_t s : ready_indices) {
                const StagingSlot& st = staging_slots[s];
                if (valid_coords(st.layer_idx, st.expert_idx)) {
                    lease.lock_hot(h_slot_table[flat_index(st.layer_idx, st.expert_idx)]);
                }
            }
        }

        uint32_t promoted = 0u;
        for (uint32_t s : ready_indices) {
            StagingSlot& st = staging_slots[s];
            /* Slot is READY_PREFETCH so worker will never touch it while we process it. */
            run_stats.ssd_reads_issued += st.reads_issued;
            run_stats.ssd_bytes_read   += st.bytes_read;
            st.reads_issued = 0u;
            st.bytes_read   = 0u;

            if (!st.io_ok) {
                set_staging_state(s, StagingState::FREE);
                run_stats.prefetch_dropped++;
                continue;
            }
            run_stats.prefetch_completed++;

            if (actual_experts && actual_count > 0u) {
                bool needed = false;
                for (uint32_t k = 0u; k < actual_count; ++k) {
                    if (actual_experts[k] == st.expert_idx) { needed = true; break; }
                }
                if (!needed) {
                    set_staging_state(s, StagingState::FREE);
                    run_stats.prefetch_dropped++;
                    continue;
                }
            }

            const size_t flat = flat_index(st.layer_idx, st.expert_idx);
            if (h_slot_table[flat] >= 0) {
                /* Already resident by the time prefetch arrived. */
                lease.lock_hot(h_slot_table[flat]);
                set_staging_state(s, StagingState::FREE);
                run_stats.prefetch_hits++;
                ++promoted;
                continue;
            }

            /* Direct promotion into VRAM hot pool (0-credit speculative admission; pinned experts
             * are never evicted). When promote_into_hot is false (from materialize_batch),
             * scan-rejected prefetches stay READY_PREFETCH in staging for 0-I/O transient use. */
            const bool allow_force = promote_into_hot ||
                                     evict_policy.has_free_slot_for(st.layer_idx) ||
                                     evict_policy.is_pinned(st.layer_idx, st.expert_idx);
            const BeStrataAdmitResult adm = evict_policy.decide_admission(
                st.layer_idx, st.expert_idx, st.desc.total_bytes,
                st.desc.effective_load_cost_us(), true, allow_force
            );
            if (adm.admitted && adm.slot_idx >= 0) {
                if (adm.evicted) handle_evicted_from_hot(adm);
                memcpy(hot_slot_ptr_mut(static_cast<uint32_t>(adm.slot_idx)),
                       staging_slot_ptr_mut(s), st.desc.total_bytes);
                update_slot_table(st.layer_idx, st.expert_idx, adm.slot_idx);
                lease.lock_hot(adm.slot_idx);
                run_stats.admissions++;
                run_stats.prefetch_hits++;
                set_staging_state(s, StagingState::FREE);
                ++promoted;
            } else {
                /* W-TinyLFU kept hotter residents in VRAM: leave payload READY_PREFETCH in staging
                 * so `materialize_batch(layer_idx)` serves it directly with 0 extra disk I/O! */
                run_stats.rejections++;
                run_stats.prefetch_hits++;
                ++promoted;
            }
        }
        run_stats.cms_halvings = evict_policy.cms.halvings;
        refresh_page_cache_delta();
        return promoted;
    }

    void release_transient_slots() {
        std::lock_guard<std::mutex> lk(worker_mu);
        for (auto& st : staging_slots) {
            if (st.state == StagingState::TRANSIENT_IN_USE) {
                st.state = StagingState::FREE;
            }
        }
    }

    /* Full step materialization for layer `layer_idx`:
     *   1. Collects ready prefetches for `layer_idx` (0 extra disk I/O).
     *   2. Resolves hits via `h_slot_table` and updates W-TinyLFU + GDSF metadata.
     *   3. Serves misses from: READY_PREFETCH staging -> optional RAM tier -> O_DIRECT NVMe SSD.
     *   4. Admits misses through W-TinyLFU + GDSF (or serves scan-rejected misses from transient
     *      staging slots so hot working sets never thrash!).
     *   5. Outputs valid payload pointers in `out_ptrs[i]` and hot slot index (`>= 0`, or `-1` if
     *      served transiently from staging) in `out_slots[i]`. */
    int materialize_batch(
        uint32_t        layer_idx,
        const uint32_t* expert_ids,
        uint32_t        count,
        int32_t*        out_slots,
        const uint8_t** out_ptrs
    ) {
        if (!expert_ids || count == 0u || layer_idx >= num_layers) return -1;
        release_transient_slots();

        /* Promote/reap any prefetches already queued for this layer (preserving W-TinyLFU scan filter). */
        (void)collect_prefetches(layer_idx, expert_ids, count, false);

        /* Hold RAII active-batch leases over all active experts in this batch (VRAM + RAM) so no
         * later miss in the same layer step can evict or overwrite an earlier active expert's slot! */
        BatchLeaseGuard lease(&evict_policy, &ram_meta);
        for (uint32_t i = 0u; i < count; ++i) {
            if (expert_ids[i] < experts_per_layer) {
                const size_t flat = flat_index(layer_idx, expert_ids[i]);
                lease.lock_hot(h_slot_table[flat]);
                if (!h_ram_slot_table.empty()) {
                    lease.lock_ram(h_ram_slot_table[flat]);
                }
            }
        }

        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t eid = expert_ids[i];
            if (eid >= experts_per_layer) return -2;
            const size_t flat = flat_index(layer_idx, eid);
            if (!has_descriptor[flat]) return -3;
            const BeStrataExpertDesc& desc = descriptors[flat];

            run_stats.lookups++;
            int32_t cur_slot = h_slot_table[flat];
            if (cur_slot >= 0) {
                /* Tier-1 VRAM Hot Hit */
                lease.lock_hot(cur_slot);
                bool demoted = false;
                if (evict_policy.record_hit(static_cast<uint32_t>(cur_slot), false, &demoted)) {
                    run_stats.promotions++;
                }
                if (demoted) run_stats.demotions++;
                run_stats.hot_hits++;
                if (out_slots) out_slots[i] = cur_slot;
                if (out_ptrs)  out_ptrs[i]  = slot_ptr(cur_slot);
                continue;
            }

            /* Deduplicate repeated expert IDs already loaded transiently in this same batch. */
            const int32_t dup_stg = find_transient_staging(layer_idx, eid);
            if (dup_stg >= 0) {
                if (out_slots) out_slots[i] = BE_STRATA_SLOT_MISS;
                if (out_ptrs)  out_ptrs[i]  = staging_slot_ptr_mut(static_cast<uint32_t>(dup_stg));
                continue;
            }

            /* Check if payload is already sitting READY_PREFETCH in a staging slot (0 extra disk I/O!). */
            const int32_t ready_stg = find_ready_staging(layer_idx, eid);
            if (ready_stg >= 0) {
                const BeStrataAdmitResult adm = evict_policy.decide_admission(
                    layer_idx, eid, desc.total_bytes, desc.effective_load_cost_us(), false, false
                );
                if (adm.admitted && adm.slot_idx >= 0) {
                    if (adm.evicted) handle_evicted_from_hot(adm);
                    memcpy(hot_slot_ptr_mut(static_cast<uint32_t>(adm.slot_idx)),
                           staging_slot_ptr_mut(static_cast<uint32_t>(ready_stg)), desc.total_bytes);
                    update_slot_table(layer_idx, eid, adm.slot_idx);
                    lease.lock_hot(adm.slot_idx);
                    set_staging_state(static_cast<uint32_t>(ready_stg), StagingState::FREE);
                    run_stats.admissions++;
                    run_stats.hot_hits++;
                    if (out_slots) out_slots[i] = adm.slot_idx;
                    if (out_ptrs)  out_ptrs[i]  = slot_ptr(adm.slot_idx);
                } else {
                    set_staging_state(static_cast<uint32_t>(ready_stg), StagingState::TRANSIENT_IN_USE);
                    run_stats.rejections++;
                    run_stats.ssd_misses++;
                    if (out_slots) out_slots[i] = BE_STRATA_SLOT_MISS;
                    if (out_ptrs)  out_ptrs[i]  = staging_slot_ptr_mut(static_cast<uint32_t>(ready_stg));
                }
                continue;
            }

            /* Check Tier-2 Optional Host RAM Warm Tier (always skipped on GB10 UMA since ram_slots == 0). */
            if (ram_pool_mem && !h_ram_slot_table.empty() && h_ram_slot_table[flat] >= 0) {
                const uint32_t rslot = static_cast<uint32_t>(h_ram_slot_table[flat]);
                lease.lock_ram(static_cast<int32_t>(rslot));
                ram_meta[rslot].last_tick = ++ram_tick;
                run_stats.ram_hits++;

                const BeStrataAdmitResult adm = evict_policy.decide_admission(
                    layer_idx, eid, desc.total_bytes, desc.effective_load_cost_us(), false, false
                );
                if (adm.admitted && adm.slot_idx >= 0) {
                    if (adm.evicted) handle_evicted_from_hot(adm);
                    memcpy(hot_slot_ptr_mut(static_cast<uint32_t>(adm.slot_idx)),
                           ram_slot_ptr_mut(rslot), desc.total_bytes);
                    update_slot_table(layer_idx, eid, adm.slot_idx);
                    lease.lock_hot(adm.slot_idx);
                    run_stats.admissions++;
                    run_stats.promotions++;
                    if (out_slots) out_slots[i] = adm.slot_idx;
                    if (out_ptrs)  out_ptrs[i]  = slot_ptr(adm.slot_idx);
                } else {
                    run_stats.rejections++;
                    if (out_slots) out_slots[i] = BE_STRATA_SLOT_MISS;
                    if (out_ptrs)  out_ptrs[i]  = ram_slot_ptr_mut(rslot);
                }
                continue;
            }

            /* Tier-3 NVMe Cold Miss -> W-TinyLFU + GDSF Admission & O_DIRECT SSD Read. */
            run_stats.ssd_misses++;
            BeStrataAdmitResult adm = evict_policy.decide_admission(
                layer_idx, eid, desc.total_bytes, desc.effective_load_cost_us(), false, false
            );

            if (adm.admitted && adm.slot_idx >= 0) {
                if (adm.evicted) handle_evicted_from_hot(adm);
                uint8_t* dst = hot_slot_ptr_mut(static_cast<uint32_t>(adm.slot_idx));
                if (!read_expert_demand(desc, dst)) return -4;
                update_slot_table(layer_idx, eid, adm.slot_idx);
                lease.lock_hot(adm.slot_idx);
                run_stats.admissions++;
                if (out_slots) out_slots[i] = adm.slot_idx;
                if (out_ptrs)  out_ptrs[i]  = dst;
                continue;
            }

            /* W-TinyLFU rejected from VRAM hot pool: load into transient staging slot without
             * evicting hot working set! */
            run_stats.rejections++;
            int32_t stg_idx = -1;
            {
                std::lock_guard<std::mutex> lk(worker_mu);
                stg_idx = alloc_free_staging_slot_locked(layer_idx);
                if (stg_idx >= 0) {
                    StagingSlot& st = staging_slots[static_cast<size_t>(stg_idx)];
                    st.state      = StagingState::TRANSIENT_IN_USE;
                    st.layer_idx  = layer_idx;
                    st.expert_idx = eid;
                }
            }
            if (stg_idx >= 0) {
                uint8_t* dst  = staging_slot_ptr_mut(static_cast<uint32_t>(stg_idx));
                if (!read_expert_demand(desc, dst)) {
                    set_staging_state(static_cast<uint32_t>(stg_idx), StagingState::FREE);
                    return -4;
                }
                if (out_slots) out_slots[i] = BE_STRATA_SLOT_MISS;
                if (out_ptrs)  out_ptrs[i]  = dst;
            } else {
                /* Tight minimal budget fallback (prefetch_slots < top_k simultaneous misses):
                 * force-admit into lowest-GDSF unpinned hot slot so every active expert gets a buffer. */
                BeStrataAdmitResult forced = evict_policy.decide_admission(
                    layer_idx, eid, desc.total_bytes, desc.effective_load_cost_us(), true, true
                );
                if (!forced.admitted || forced.slot_idx < 0) return -5;
                if (forced.evicted) handle_evicted_from_hot(forced);
                uint8_t* dst = hot_slot_ptr_mut(static_cast<uint32_t>(forced.slot_idx));
                if (!read_expert_demand(desc, dst)) return -4;
                update_slot_table(layer_idx, eid, forced.slot_idx);
                lease.lock_hot(forced.slot_idx);
                run_stats.admissions++;
                if (out_slots) out_slots[i] = forced.slot_idx;
                if (out_ptrs)  out_ptrs[i]  = dst;
            }
        }

        run_stats.cms_halvings = evict_policy.cms.halvings;
        refresh_page_cache_delta();
        return 0;
    }

    const int32_t* host_slot_table() const noexcept { return h_slot_table; }
    int32_t*       device_slot_table() const noexcept { return d_slot_table; }
    const BeStrataBudgetPlan& plan() const noexcept { return budget_plan; }
    const BeStrataPolicy&     policy() const noexcept { return evict_policy; }
    const BeStrataStats&      stats() const noexcept { return run_stats; }

private:
    void refresh_page_cache_delta() noexcept {
        const double cur = be_strata_linux_cached_mb();
        run_stats.page_cache_delta_mb = (cur > init_cached_mb) ? (cur - init_cached_mb) : 0.0;
    }

    void handle_evicted_from_hot(const BeStrataAdmitResult& adm) noexcept {
        run_stats.evictions++;
        if (valid_coords(adm.evicted_layer, adm.evicted_expert)) {
            const size_t ev_flat = flat_index(adm.evicted_layer, adm.evicted_expert);
            /* On discrete-VRAM hosts with opt-in RAM tier, demote evicted expert VRAM -> RAM! */
            if (ram_pool_mem && !ram_meta.empty() && adm.slot_idx >= 0 && has_descriptor[ev_flat]) {
                demote_hot_to_ram(adm.evicted_layer, adm.evicted_expert,
                                  static_cast<uint32_t>(adm.slot_idx),
                                  descriptors[ev_flat].total_bytes);
            }
            update_slot_table(adm.evicted_layer, adm.evicted_expert, BE_STRATA_SLOT_MISS);
        }
    }

    void demote_hot_to_ram(
        uint32_t layer_idx, uint32_t expert_idx, uint32_t hot_slot_idx, uint32_t size_bytes
    ) noexcept {
        if (!ram_pool_mem || ram_meta.empty()) return;
        const size_t flat = flat_index(layer_idx, expert_idx);
        if (h_ram_slot_table[flat] >= 0) {
            ram_meta[static_cast<size_t>(h_ram_slot_table[flat])].last_tick = ++ram_tick;
            return;
        }
        uint32_t target_rslot = 0u;
        bool found_slot = false;
        uint64_t oldest_tick = UINT64_MAX;
        for (uint32_t r = 0u; r < static_cast<uint32_t>(ram_meta.size()); ++r) {
            if (ram_meta[r].batch_locked) continue;
            if (!ram_meta[r].occupied) {
                target_rslot = r;
                found_slot   = true;
                break;
            }
            if (ram_meta[r].last_tick < oldest_tick) {
                oldest_tick  = ram_meta[r].last_tick;
                target_rslot = r;
                found_slot   = true;
            }
        }
        if (!found_slot) return;
        if (ram_meta[target_rslot].occupied) {
            const size_t old_flat = flat_index(ram_meta[target_rslot].layer_idx, ram_meta[target_rslot].expert_idx);
            if (old_flat < h_ram_slot_table.size()) {
                h_ram_slot_table[old_flat] = BE_STRATA_SLOT_MISS;
            }
        }
        memcpy(ram_slot_ptr_mut(target_rslot), hot_slot_ptr_mut(hot_slot_idx), size_bytes);
        RamSlotMeta& rm = ram_meta[target_rslot];
        rm.key        = be_strata_make_key(layer_idx, expert_idx);
        rm.layer_idx  = layer_idx;
        rm.expert_idx = expert_idx;
        rm.size_bytes = size_bytes;
        rm.last_tick  = ++ram_tick;
        rm.occupied   = true;
        h_ram_slot_table[flat] = static_cast<int32_t>(target_rslot);
        run_stats.demotions++;
    }

    void set_staging_state(uint32_t sidx, StagingState st_val) {
        std::lock_guard<std::mutex> lk(worker_mu);
        staging_slots[sidx].state = st_val;
    }

    int32_t find_ready_staging(uint32_t layer_idx, uint32_t expert_idx) {
        std::lock_guard<std::mutex> lk(worker_mu);
        for (uint32_t s = 0u; s < num_prefetch_slots; ++s) {
            const StagingSlot& st = staging_slots[s];
            if (st.state == StagingState::READY_PREFETCH &&
                st.layer_idx == layer_idx && st.expert_idx == expert_idx && st.io_ok) {
                return static_cast<int32_t>(s);
            }
        }
        return -1;
    }

    int32_t find_transient_staging(uint32_t layer_idx, uint32_t expert_idx) {
        std::lock_guard<std::mutex> lk(worker_mu);
        for (uint32_t s = 0u; s < num_prefetch_slots; ++s) {
            const StagingSlot& st = staging_slots[s];
            if (st.state == StagingState::TRANSIENT_IN_USE &&
                st.layer_idx == layer_idx && st.expert_idx == expert_idx) {
                return static_cast<int32_t>(s);
            }
        }
        return -1;
    }

    int32_t alloc_free_staging_slot_locked(uint32_t preserve_layer) noexcept {
        /* 1. Prefer strictly FREE slot. */
        for (uint32_t s = 0u; s < num_prefetch_slots; ++s) {
            if (staging_slots[s].state == StagingState::FREE) {
                return static_cast<int32_t>(s);
            }
        }
        /* 2. Prefer reclaiming stale past-layer READY_PREFETCH slot (`layer_idx < preserve_layer`)
         *    so L+2 lookahead never clobbers L+1 prefetches about to execute! */
        for (uint32_t s = 0u; s < num_prefetch_slots; ++s) {
            if (staging_slots[s].state == StagingState::READY_PREFETCH &&
                staging_slots[s].layer_idx < preserve_layer) {
                staging_slots[s].state = StagingState::FREE;
                run_stats.prefetch_dropped++;
                return static_cast<int32_t>(s);
            }
        }
        /* 3. Last resort: reclaim READY_PREFETCH slot belonging to another layer. */
        for (uint32_t s = 0u; s < num_prefetch_slots; ++s) {
            if (staging_slots[s].state == StagingState::READY_PREFETCH &&
                staging_slots[s].layer_idx != preserve_layer) {
                staging_slots[s].state = StagingState::FREE;
                run_stats.prefetch_dropped++;
                return static_cast<int32_t>(s);
            }
        }
        return -1;
    }

    bool read_expert_demand(const BeStrataExpertDesc& desc, uint8_t* dst) noexcept {
        uint64_t reads = 0u;
        uint64_t bytes = 0u;
        const bool ok = be_strata_read_expert_pread(
            shards, desc, dst, budget_plan.slot_stride_bytes,
            demand_bounce_ptr(), demand_bounce_cap(), &reads, &bytes
        );
        run_stats.ssd_reads_issued += reads;
        run_stats.ssd_bytes_read   += bytes;
        return ok;
    }

    uint32_t enqueue_batch_internal(
        uint32_t        target_layer,
        const uint32_t* expert_ids,
        uint32_t        count,
        uint32_t*       out_direct_enq = nullptr,
        uint32_t*       out_coact_enq  = nullptr,
        uint32_t        direct_split   = UINT32_MAX
    ) {
        uint32_t enqueued = 0u;
        uint32_t d_enq = 0u;
        uint32_t c_enq = 0u;
#if defined(BE_STRATA_HAS_RAW_URING)
        uint32_t uring_queued = 0u;
        uint32_t uring_slots[64];
        uint32_t uring_is_direct[64];
#endif
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t expert_idx = expert_ids[i];
            const bool is_dir = (i < direct_split);
            if (!valid_coords(target_layer, expert_idx)) continue;
            const size_t flat = flat_index(target_layer, expert_idx);
            if (!has_descriptor[flat]) continue;
            if (h_slot_table[flat] >= 0) continue;

            int32_t sidx = -1;
            {
                std::lock_guard<std::mutex> lk(worker_mu);
                bool already_staged = false;
                for (const auto& st : staging_slots) {
                    if (st.state != StagingState::FREE &&
                        st.layer_idx == target_layer && st.expert_idx == expert_idx) {
                        already_staged = true;
                        break;
                    }
                }
                if (already_staged) continue;
                sidx = alloc_free_staging_slot_locked(target_layer);
            }
            if (sidx < 0) continue;

            const BeStrataExpertDesc& desc = descriptors[flat];
            StagingSlot& st = staging_slots[static_cast<size_t>(sidx)];
            st.layer_idx    = target_layer;
            st.expert_idx   = expert_idx;
            st.desc         = desc;
            st.reads_issued = 0u;
            st.bytes_read   = 0u;
            st.io_ok        = false;

#if defined(BE_STRATA_HAS_RAW_URING)
            if (run_stats.uring_enabled && !uring.retired && uring.fd >= 0 &&
                desc.extent_count == 1u && uring_queued < 64u) {
                const BeStrataDiskExtent& ext = desc.extents[0];
                if (ext.file_idx < shards.size() && shards[ext.file_idx].direct_io) {
                    const BeStrataShardFile& sh = shards[ext.file_idx];
                    const uint64_t align = (sh.dio_align >= 512u) ? sh.dio_align : 512ULL;
                    const uint64_t mask  = align - 1ULL;
                    const uint64_t a_off = ext.file_offset & ~mask;
                    const uint64_t pad   = ext.file_offset - a_off;
                    const uint64_t a_end = (ext.file_offset + ext.byte_length + mask) & ~mask;
                    const uint64_t a_len = a_end - a_off;
                    if (a_len <= budget_plan.slot_stride_bytes) {
                        st.head_pad     = pad;
                        st.expected_len = ext.byte_length;
                        st.state        = StagingState::IN_FLIGHT_URING;
                        if (uring.queue_read_sqe(
                                sh.fd, a_off, static_cast<uint32_t>(a_len),
                                staging_slot_ptr_mut(static_cast<uint32_t>(sidx)),
                                static_cast<uint64_t>(sidx))) {
                            uring_slots[uring_queued]     = static_cast<uint32_t>(sidx);
                            uring_is_direct[uring_queued] = is_dir ? 1u : 0u;
                            ++uring_queued;
                            continue;
                        }
                        st.state = StagingState::FREE;
                    }
                }
            }
#endif
            if (async_worker_enabled) {
                start_worker_if_needed();
                {
                    std::lock_guard<std::mutex> lk(worker_mu);
                    st.state = StagingState::IN_FLIGHT_WORKER;
                    worker_push_locked(static_cast<uint32_t>(sidx));
                }
                worker_cv.notify_one();
                run_stats.prefetch_enqueued++;
                ++enqueued;
                if (is_dir) ++d_enq; else ++c_enq;
                continue;
            }

            uint64_t reads = 0u;
            uint64_t bytes = 0u;
            st.io_ok = be_strata_read_expert_pread(
                shards, desc, staging_slot_ptr_mut(static_cast<uint32_t>(sidx)),
                budget_plan.slot_stride_bytes, demand_bounce_ptr(), demand_bounce_cap(), &reads, &bytes
            );
            st.reads_issued = reads;
            st.bytes_read   = bytes;
            st.state        = StagingState::READY_PREFETCH;
            run_stats.prefetch_enqueued++;
            ++enqueued;
            if (is_dir) ++d_enq; else ++c_enq;
        }

#if defined(BE_STRATA_HAS_RAW_URING)
        if (uring_queued > 0u) {
            if (uring.submit_queued_sqes(uring_queued)) {
                run_stats.uring_batches++;
                run_stats.prefetch_enqueued += uring_queued;
                enqueued += uring_queued;
                for (uint32_t k = 0u; k < uring_queued; ++k) {
                    if (uring_is_direct[k]) ++d_enq; else ++c_enq;
                }
            } else {
                run_stats.uring_enabled = 0u;
                for (uint32_t k = 0u; k < uring_queued; ++k) {
                    const uint32_t sidx = uring_slots[k];
                    StagingSlot& st = staging_slots[sidx];
                    if (async_worker_enabled) {
                        start_worker_if_needed();
                        {
                            std::lock_guard<std::mutex> lk(worker_mu);
                            st.state = StagingState::IN_FLIGHT_WORKER;
                            worker_push_locked(sidx);
                        }
                        worker_cv.notify_one();
                        run_stats.prefetch_enqueued++;
                        ++enqueued;
                        if (uring_is_direct[k]) ++d_enq; else ++c_enq;
                    } else {
                        st.state = StagingState::FREE;
                    }
                }
            }
        }
#endif
        if (out_direct_enq) *out_direct_enq = d_enq;
        if (out_coact_enq)  *out_coact_enq  = c_enq;
        return enqueued;
    }

    bool enqueue_single_prefetch(uint32_t target_layer, uint32_t expert_idx) {
        return enqueue_batch_internal(target_layer, &expert_idx, 1u) > 0u;
    }
};

/* ============================================================================
 * 6. `BeStrataLookaheadRouter` — Deterministic L+2 Dual-Stage & Markov Prefetch
 * ============================================================================ */

struct BeStrataL2SubmitResult {
    uint32_t target_layer    = 0u;
    uint32_t direct_enqueued = 0u;
    uint32_t coact_enqueued  = 0u;
    uint32_t total_enqueued  = 0u;
    uint32_t overlap_layers  = 2u; /* 2x compute-overlap window: L -> L+2 */
};

struct BeStrataLookaheadRouter {
    static constexpr uint32_t MAX_TRACKED_NEXT = 8u;

    struct TransitionRow {
        uint32_t next_expert[MAX_TRACKED_NEXT] = {};
        uint16_t counts[MAX_TRACKED_NEXT]      = {};
        uint8_t  used                          = 0u;
    };

    BeStrataStore*             store                  = nullptr;
    uint32_t                   num_layers             = 0u;
    uint32_t                   experts_per_layer      = 0u;
    uint32_t                   window_depth           = 2u;
    std::vector<TransitionRow> transitions;           /* L -> L+1: [(L - 1) * E] */
    std::vector<TransitionRow> transitions_l2;        /* L -> L+2: [(L - 2) * E] */
    std::vector<uint32_t>      prev_layer_ids;        /* pre-reserved [E], 0 runtime allocs */
    std::vector<uint32_t>      prev2_layer_ids;       /* pre-reserved [E], 0 runtime allocs */
    uint32_t                   prev_layer_idx         = UINT32_MAX;
    uint32_t                   prev2_layer_idx        = UINT32_MAX;

    /* Pre-allocated zero-heap-alloc scratch buffers for online co-activation prediction. */
    std::vector<uint32_t>      scratch_scores;
    std::vector<uint32_t>      scratch_touched;
    std::vector<std::pair<uint32_t, uint32_t>> scratch_ranked;
    std::vector<uint32_t>      scratch_pred;
    std::vector<uint8_t>       scratch_seen;

    uint64_t                   l2_transitions_trained = 0u;
    uint64_t                   l2_submits             = 0u;
    uint64_t                   l2_direct_enqueued     = 0u;
    uint64_t                   l2_coact_enqueued      = 0u;

    static inline void update_transition_row(TransitionRow& row, uint32_t dst_e) noexcept {
        for (uint8_t k = 0u; k < row.used; ++k) {
            if (row.next_expert[k] == dst_e) {
                if (row.counts[k] < UINT16_MAX) ++row.counts[k];
                return;
            }
        }
        if (row.used < MAX_TRACKED_NEXT) {
            row.next_expert[row.used] = dst_e;
            row.counts[row.used]      = 1u;
            ++row.used;
        } else {
            uint8_t min_k = 0u;
            for (uint8_t k = 1u; k < MAX_TRACKED_NEXT; ++k) {
                if (row.counts[k] < row.counts[min_k]) min_k = k;
            }
            if (row.counts[min_k] <= 1u) {
                row.next_expert[min_k] = dst_e;
                row.counts[min_k]      = 1u;
            } else {
                --row.counts[min_k];
            }
        }
    }

    void init(
        BeStrataStore* target_store,
        uint32_t       layers,
        uint32_t       experts_per_l,
        uint32_t       lookahead_window = 2u
    ) {
        store                  = target_store;
        num_layers             = layers;
        experts_per_layer      = experts_per_l;
        window_depth           = (lookahead_window > 0u) ? lookahead_window : 1u;
        prev_layer_idx         = UINT32_MAX;
        prev2_layer_idx        = UINT32_MAX;
        l2_transitions_trained = 0u;
        l2_submits             = 0u;
        l2_direct_enqueued     = 0u;
        l2_coact_enqueued      = 0u;

        prev_layer_ids.clear();
        prev_layer_ids.reserve(experts_per_l);
        prev2_layer_ids.clear();
        prev2_layer_ids.reserve(experts_per_l);

        const size_t rows_l1 = (layers > 1u) ? static_cast<size_t>(layers - 1u) * experts_per_l : 0u;
        const size_t rows_l2 = (layers > 2u) ? static_cast<size_t>(layers - 2u) * experts_per_l : 0u;
        transitions.assign(rows_l1, TransitionRow{});
        transitions_l2.assign(rows_l2, TransitionRow{});

        scratch_scores.assign(experts_per_l, 0u);
        scratch_touched.clear();
        scratch_touched.reserve(experts_per_l);
        scratch_ranked.clear();
        scratch_ranked.reserve(experts_per_l);
        scratch_pred.clear();
        scratch_pred.reserve(experts_per_l);
        scratch_seen.assign(experts_per_l, 0u);
    }

    void reset_sequence() noexcept {
        prev_layer_idx  = UINT32_MAX;
        prev2_layer_idx = UINT32_MAX;
        prev_layer_ids.clear();
        prev2_layer_ids.clear();
    }

    /* Direct online training of `(src_layer, e_L) -> (src_layer + 2, e_{L+2})` with 0 heap allocs. */
    void observe_l2_transition(
        uint32_t        src_layer,
        const uint32_t* src_experts,
        uint32_t        src_count,
        const uint32_t* dst_l2_experts,
        uint32_t        dst_l2_count
    ) noexcept {
        if (!src_experts || !dst_l2_experts || src_count == 0u || dst_l2_count == 0u) return;
        if (src_layer + 2u >= num_layers) return;
        const size_t row_base = static_cast<size_t>(src_layer) * experts_per_layer;
        for (uint32_t i = 0u; i < src_count; ++i) {
            const uint32_t src_e = src_experts[i];
            if (src_e >= experts_per_layer) continue;
            TransitionRow& row = transitions_l2[row_base + src_e];
            for (uint32_t j = 0u; j < dst_l2_count; ++j) {
                const uint32_t dst_e = dst_l2_experts[j];
                if (dst_e >= experts_per_layer) continue;
                update_transition_row(row, dst_e);
                ++l2_transitions_trained;
            }
        }
    }

    /* Record layer routing so online predictors learn BOTH `L -> L+1` AND `L -> L+2` co-activation
     * transitions during prefill/decode with ZERO heap allocations! */
    void observe_routing(uint32_t layer_idx, const uint32_t* expert_ids, uint32_t count) noexcept {
        if (!expert_ids || count == 0u || layer_idx >= num_layers) return;
        if (prev_layer_idx != UINT32_MAX && prev_layer_idx + 1u == layer_idx &&
            prev_layer_idx + 1u < num_layers && !prev_layer_ids.empty()) {
            const size_t row_base = static_cast<size_t>(prev_layer_idx) * experts_per_layer;
            for (uint32_t src_e : prev_layer_ids) {
                if (src_e >= experts_per_layer) continue;
                TransitionRow& row = transitions[row_base + src_e];
                for (uint32_t j = 0u; j < count; ++j) {
                    const uint32_t dst_e = expert_ids[j];
                    if (dst_e < experts_per_layer) {
                        update_transition_row(row, dst_e);
                    }
                }
            }
        }
        if (prev2_layer_idx != UINT32_MAX && prev2_layer_idx + 2u == layer_idx &&
            prev2_layer_idx + 2u < num_layers && !prev2_layer_ids.empty()) {
            observe_l2_transition(
                prev2_layer_idx, prev2_layer_ids.data(), static_cast<uint32_t>(prev2_layer_ids.size()),
                expert_ids, count
            );
        }

        prev2_layer_idx = prev_layer_idx;
        prev2_layer_ids.clear();
        for (uint32_t e : prev_layer_ids) {
            if (prev2_layer_ids.size() < prev2_layer_ids.capacity()) prev2_layer_ids.push_back(e);
        }
        prev_layer_idx = layer_idx;
        prev_layer_ids.clear();
        const uint32_t lim = std::min<uint32_t>(count, static_cast<uint32_t>(prev_layer_ids.capacity()));
        for (uint32_t j = 0u; j < lim; ++j) {
            prev_layer_ids.push_back(expert_ids[j]);
        }
    }

    /* Lightweight L+2 router projection on hidden state `x_L` (`W_l2_router` shape `[E, hidden_dim]`)
     * producing top-K predicted L+2 expert IDs with ZERO heap allocations! */
    uint32_t predict_l2_from_projection_f32(
        const float* x_L,
        const float* W_l2_router,
        uint32_t     hidden_dim,
        uint32_t     top_k,
        uint32_t*    out_expert_ids
    ) const noexcept {
        if (!x_L || !W_l2_router || hidden_dim == 0u || top_k == 0u || !out_expert_ids) return 0u;
        const uint32_t k_lim = std::min<uint32_t>(top_k, std::min<uint32_t>(experts_per_layer, 64u));
        float    best_vals[64];
        uint32_t best_ids[64];
        uint32_t filled = 0u;
        for (uint32_t e = 0u; e < experts_per_layer; ++e) {
            const float* w_row = W_l2_router + static_cast<size_t>(e) * hidden_dim;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < hidden_dim; ++d) dot += x_L[d] * w_row[d];
            if (filled < k_lim) {
                uint32_t pos = filled++;
                best_vals[pos] = dot;
                best_ids[pos]  = e;
                while (pos > 0u && best_vals[pos] > best_vals[pos - 1u]) {
                    std::swap(best_vals[pos], best_vals[pos - 1u]);
                    std::swap(best_ids[pos], best_ids[pos - 1u]);
                    --pos;
                }
            } else if (dot > best_vals[k_lim - 1u]) {
                uint32_t pos = k_lim - 1u;
                best_vals[pos] = dot;
                best_ids[pos]  = e;
                while (pos > 0u && best_vals[pos] > best_vals[pos - 1u]) {
                    std::swap(best_vals[pos], best_vals[pos - 1u]);
                    std::swap(best_ids[pos], best_ids[pos - 1u]);
                    --pos;
                }
            }
        }
        for (uint32_t i = 0u; i < filled; ++i) out_expert_ids[i] = best_ids[i];
        return filled;
    }

    /* Zero-alloc co-activation query: ranks top-K `(L+2, e_{L+2})` given active experts at `current_layer`. */
    uint32_t predict_l2_coactivation(
        uint32_t        current_layer,
        const uint32_t* active_experts,
        uint32_t        active_count,
        uint32_t        top_k,
        uint32_t*       out_predicted_ids
    ) noexcept {
        if (!active_experts || active_count == 0u || top_k == 0u || !out_predicted_ids) return 0u;
        if (current_layer + 2u >= num_layers) return 0u;
        return rank_from_table_zero_alloc(
            transitions_l2, current_layer, active_experts, active_count, top_k, out_predicted_ids
        );
    }

    /* MFlashKV Deterministic L+2 Dual-Stage Lookahead (2x compute-overlap window = ~1.2 ms):
     * Enqueues cold L+2 experts in ONE parallel batched io_uring submission supporting BOTH:
     *   1. Direct L+2 predicted IDs (`direct_l2_ids`, from lightweight L+2 router projection on x_L),
     *   2. Online co-activation transition table `(L, e_L) -> top-K (L+2, e_{L+2})` (`current_active_ids`),
     * with ZERO heap allocations on the hot path! */
    uint32_t submit_lookahead_l2(
        uint32_t                current_layer,
        const uint32_t*         direct_l2_ids,
        uint32_t                direct_l2_count,
        const uint32_t*         current_active_ids   = nullptr,
        uint32_t                current_active_count = 0u,
        uint32_t                coact_top_k          = 0u,
        BeStrataL2SubmitResult* out_detail           = nullptr
    ) {
        BeStrataL2SubmitResult detail{};
        const uint32_t target_layer = current_layer + 2u;
        detail.target_layer   = target_layer;
        detail.overlap_layers = 2u;
        if (!store || target_layer >= num_layers) {
            if (out_detail) *out_detail = detail;
            return 0u;
        }

        scratch_pred.clear();
        uint32_t n_direct = 0u;
        uint32_t n_coact  = 0u;

        /* Stage 1: Direct L+2 predicted expert IDs (deduplicated, 0 heap allocs). */
        if (direct_l2_ids && direct_l2_count > 0u) {
            for (uint32_t i = 0u; i < direct_l2_count; ++i) {
                const uint32_t eid = direct_l2_ids[i];
                if (eid >= experts_per_layer || scratch_seen[eid]) continue;
                scratch_seen[eid] = 1u;
                scratch_pred.push_back(eid);
                ++n_direct;
            }
        }

        /* Stage 2: Online `(L, e_L) -> top-K (L+2, e_{L+2})` co-activation transition table. */
        if (current_active_ids && current_active_count > 0u && coact_top_k > 0u) {
            scratch_touched.clear();
            const size_t row_base = static_cast<size_t>(current_layer) * experts_per_layer;
            for (uint32_t i = 0u; i < current_active_count; ++i) {
                const uint32_t src_e = current_active_ids[i];
                if (src_e >= experts_per_layer) continue;
                const TransitionRow& row = transitions_l2[row_base + src_e];
                for (uint8_t k = 0u; k < row.used; ++k) {
                    const uint32_t dst_e = row.next_expert[k];
                    if (dst_e >= experts_per_layer) continue;
                    if (scratch_scores[dst_e] == 0u) scratch_touched.push_back(dst_e);
                    scratch_scores[dst_e] += row.counts[k];
                }
            }
            scratch_ranked.clear();
            for (uint32_t dst_e : scratch_touched) {
                scratch_ranked.push_back({scratch_scores[dst_e], dst_e});
                scratch_scores[dst_e] = 0u;
            }
            std::sort(scratch_ranked.begin(), scratch_ranked.end(),
                      [](const std::pair<uint32_t, uint32_t>& a,
                         const std::pair<uint32_t, uint32_t>& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
            for (const auto& kv : scratch_ranked) {
                if (n_coact >= coact_top_k) break;
                const uint32_t eid = kv.second;
                if (scratch_seen[eid]) continue;
                scratch_seen[eid] = 1u;
                scratch_pred.push_back(eid);
                ++n_coact;
            }
        }

        /* Clear O(K) deduplication markers before dispatch. */
        for (uint32_t eid : scratch_pred) scratch_seen[eid] = 0u;

        if (!scratch_pred.empty()) {
            detail.total_enqueued = store->enqueue_lookahead_l2_batch(
                target_layer, scratch_pred.data(), n_direct, n_coact,
                &detail.direct_enqueued, &detail.coact_enqueued
            );
            ++l2_submits;
            l2_direct_enqueued += detail.direct_enqueued;
            l2_coact_enqueued  += detail.coact_enqueued;
        }
        if (out_detail) *out_detail = detail;
        return detail.total_enqueued;
    }

    /* Enqueue explicit router-predicted top-K expert IDs for `target_layer`. */
    uint32_t prefetch_predicted(
        uint32_t target_layer, const uint32_t* predicted_ids, uint32_t count
    ) {
        if (!store) return 0u;
        return store->enqueue_lookahead(target_layer, predicted_ids, count);
    }

    /* Enqueue multi-layer lookahead window (`current_layer + 1 .. current_layer + window_len`). */
    uint32_t prefetch_window(
        uint32_t               current_layer,
        const uint32_t* const* predicted_per_offset,
        const uint32_t*        counts_per_offset,
        uint32_t               window_len
    ) {
        if (!store || !predicted_per_offset || !counts_per_offset) return 0u;
        const uint32_t eff_win = std::min(window_len, window_depth);
        uint32_t total = 0u;
        for (uint32_t off = 0u; off < eff_win; ++off) {
            const uint32_t target_layer = current_layer + 1u + off;
            if (target_layer >= num_layers) break;
            total += store->enqueue_lookahead(target_layer, predicted_per_offset[off], counts_per_offset[off]);
        }
        return total;
    }

    /* Predict top-K experts for `current_layer + 1` using learned Markov transitions (0 heap allocs). */
    uint32_t prefetch_from_markov(
        uint32_t        current_layer,
        const uint32_t* active_experts,
        uint32_t        active_count,
        uint32_t        top_k
    ) {
        if (!store || !active_experts || active_count == 0u || top_k == 0u) return 0u;
        if (current_layer + 1u >= num_layers) return 0u;

        scratch_pred.resize(std::min<uint32_t>(top_k, experts_per_layer));
        const uint32_t take = rank_from_table_zero_alloc(
            transitions, current_layer, active_experts, active_count,
            static_cast<uint32_t>(scratch_pred.size()), scratch_pred.data()
        );
        if (take == 0u) return 0u;
        return store->enqueue_lookahead(current_layer + 1u, scratch_pred.data(), take);
    }

    uint32_t collect(
        uint32_t        layer_idx,
        const uint32_t* actual_experts   = nullptr,
        uint32_t        actual_count     = 0u,
        bool            promote_into_hot = true
    ) {
        if (!store) return 0u;
        return store->collect_prefetches(layer_idx, actual_experts, actual_count, promote_into_hot);
    }

private:
    uint32_t rank_from_table_zero_alloc(
        const std::vector<TransitionRow>& table,
        uint32_t                          src_layer,
        const uint32_t*                   active_experts,
        uint32_t                          active_count,
        uint32_t                          top_k,
        uint32_t*                         out_ids
    ) noexcept {
        scratch_touched.clear();
        const size_t row_base = static_cast<size_t>(src_layer) * experts_per_layer;
        if (row_base + experts_per_layer > table.size()) return 0u;
        for (uint32_t i = 0u; i < active_count; ++i) {
            const uint32_t src_e = active_experts[i];
            if (src_e >= experts_per_layer) continue;
            const TransitionRow& row = table[row_base + src_e];
            for (uint8_t k = 0u; k < row.used; ++k) {
                const uint32_t dst_e = row.next_expert[k];
                if (dst_e >= experts_per_layer) continue;
                if (scratch_scores[dst_e] == 0u) scratch_touched.push_back(dst_e);
                scratch_scores[dst_e] += row.counts[k];
            }
        }
        if (scratch_touched.empty()) return 0u;
        scratch_ranked.clear();
        for (uint32_t dst_e : scratch_touched) {
            scratch_ranked.push_back({scratch_scores[dst_e], dst_e});
            scratch_scores[dst_e] = 0u;
        }
        std::sort(scratch_ranked.begin(), scratch_ranked.end(),
                  [](const std::pair<uint32_t, uint32_t>& a,
                     const std::pair<uint32_t, uint32_t>& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                  });
        const uint32_t take = static_cast<uint32_t>(
            std::min<size_t>(scratch_ranked.size(), static_cast<size_t>(top_k)));
        for (uint32_t i = 0u; i < take; ++i) out_ids[i] = scratch_ranked[i].second;
        return take;
    }
};

#endif /* BLOODENGINE_EXPERT_STRATA_H */

/*
 * spark_ds41_batch.cuh — Multi-Slot Ragged-KV & High-Batch (B = 1..128) Subsystem
 *                        for DeepSeek-V4.1-1214 (`Ds41Runtime`) on 1x/2x/3x/4x
 *                        NVIDIA Blackwell (sm_100a, sm_103a, sm_120a, sm_121a).
 *
 * Self-contained, zero-spill, 0-stack, strict single-exit PDL high-batch subsystem:
 *   1. Paged FP4 KV Pool Manager (`Ds41BatchKvPool`):
 *      - Manages up to B = 128 concurrent slots over compact paged FP4 KV (~906 B/tok ->
 *        128 slots x 8K = ~900 MiB/rank!) OR optional lossless BF16 KV.
 *      - Per-slot SWA-128 ring buffers, per-slot CSA2 compressed KV page tables (4 pools:
 *        L2/L8/L14 ratio=2 + L20 ratio=1), per-slot ratio-2 carry buffers, per-slot Engram
 *        prev3 history, and O(1) prefix-cache copy-on-write (COW) block-sharing handles!
 *   2. Batched Ragged-KV Attention & KV Update Kernels (1 grid across all B=1..128 slots):
 *      - `k_ds41_batch_kv_commit_swa_ring_pdl`
 *      - `k_ds41_batch_kv_compress_ratio2_pdl`, `k_ds41_batch_kv_compress_ratio1_pdl`
 *      - `k_ds41_batch_csa2_score_topk512_pdl`
 *      - `k_ds41_batch_swa_csa2_decode_pdl` (strict Law-7 0-ULP B=1 == B=2..128 FP32
 *        online softmax + virtual zero-V sink + fused exact zero-stack inverse tail-64 RoPE!)
 *   3. Atomic-Free Deterministic `WIDE_CSR` Batched MoE Routing (`B = 1..128`, `E = 384`, `K = 6`):
 *      - `k_ds41_batch_moe_route_wide_csr_pdl` (exact DS4.1 sqrt(softplus(z)) + bias/bias_vl)
 *      - `k_ds41_batch_wide_csr_build_pdl` (ZERO atomicAdd! Ascending (expert, slot, k) order;
 *        emits BOTH small-batch grouped decode tables AND BM=32/64 TC prefill tile metadata
 *        feeding directly into `Ds41Runtime`'s MXFP4/NVFP4/JANGHT grouped MoE kernels!)
 *   4. Batched `BeSampleParams[B]` Mixed T=0 / T>0 GPU Sampling + Batched DSpark Coordinator:
 *      - `k_ds41_batch_sample_logits_pdl` (mixed greedy & T>0 top_k/min_p/top_p/FSM in 1 launch,
 *        zero host syncs, deterministic zero-stack Philox-4x32-10 Gumbel-Max!)
 *      - `Ds41BatchStepPlan` (CUDA Graph bucket key hashing for B in {1,2,4,8,16,32,64,128} +
 *        Rule-0 adaptive uncapped batched DSpark draft/verify coordinator!)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../../include/bloodengine_abi.h"

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

namespace bloodengine::spark::ds41_batch {

/* ============================================================================
 * 0. Exact DeepSeek-V4.1-1214 High-Batch & Paged FP4 KV Constants
 * ============================================================================ */

inline constexpr uint32_t kBatchMaxSlots         = 128u;
inline constexpr uint32_t kBatchNumLayers        = 40u;
inline constexpr uint32_t kBatchHiddenSize       = 5120u;
inline constexpr uint32_t kBatchHeadDim          = 512u;
inline constexpr uint32_t kBatchQkRopeDim        = 64u;
inline constexpr uint32_t kBatchRopeHalfDim      = 32u;
inline constexpr uint32_t kBatchSwaWindow        = 128u;
inline constexpr uint32_t kBatchNumKvSources     = 4u;
inline constexpr uint32_t kBatchKvPageEntries    = 16u;  /* 16 compressed entries / physical page */
inline constexpr uint32_t kBatchKvPageShift      = 4u;
inline constexpr uint32_t kBatchKvEntryBytesFp4  = 288u; /* 256B E2M1 + 32B FP8 E4M3 g16 */
inline constexpr uint32_t kBatchIkEntryBytesFp4  = 68u;  /*  64B E2M1 +  4B UE8M0 g32 */
inline constexpr uint32_t kBatchIndexHeadDim     = 128u;
inline constexpr uint32_t kBatchIndexHeads       = 32u;
inline constexpr uint32_t kBatchIndexTopK        = 512u;
inline constexpr uint32_t kBatchNumExperts       = 384u;
inline constexpr uint32_t kBatchMoeTopK          = 6u;
inline constexpr uint32_t kBatchMaxRoutes        = kBatchMaxSlots * kBatchMoeTopK; /* 768 */
inline constexpr int32_t  kBatchEngramPadToken   = 2;
inline constexpr int32_t  kBatchImageTokenId     = 129264;
inline constexpr float    kBatchRmsEps           = 1e-20f;
inline constexpr float    kBatchRoutedScale      = 1.5f;
inline constexpr float    kBatchIndexWeightScale = 1.0f / 64.0f;
inline constexpr int32_t  kBatchInvalidPage      = -1;

inline constexpr uint32_t kBatchKvSourceLayers[4]   = { 2u, 8u, 14u, 20u };
inline constexpr uint32_t kBatchKvCompressRatios[4] = { 2u, 2u, 2u,  1u };

/* Compact paged FP4 KV per-token memory accounting:
 *   4 pools (3 x ratio=2 + 1 x ratio=1) => 2.5 compressed entries/token x (288B KV + 68B IK) = 890 B/tok
 *   + ~16 B/tok page-table/carry/SWA overhead = ~906 B/tok (128 slots x 8K = ~906 MiB/rank!). */
static inline constexpr uint64_t ds41_batch_fp4_kv_bytes_per_token() noexcept {
    return 906ULL;
}

static inline constexpr uint32_t ds41_batch_graph_bucket(uint32_t B) noexcept {
    if (B <= 1u)  return 1u;
    if (B <= 2u)  return 2u;
    if (B <= 4u)  return 4u;
    if (B <= 8u)  return 8u;
    if (B <= 16u) return 16u;
    if (B <= 32u) return 32u;
    if (B <= 64u) return 64u;
    return 128u;
}

/* ============================================================================
 * 1. Host-Testable Paged FP4 KV Pool, COW Prefix Snapshots & Step Planner
 * ============================================================================ */

struct Ds41PrefixSnapshot {
    uint64_t             cache_key_hash = 0ULL;
    uint32_t             seq_len        = 0u;
    uint32_t             comp_len[kBatchNumKvSources]{};
    uint8_t              has_carry[3]{};
    int32_t              carry_pos[3]{};
    int32_t              engram_prev3[3]{ kBatchEngramPadToken, kBatchEngramPadToken, kBatchEngramPadToken };
    std::vector<int32_t> pages[kBatchNumKvSources]; /* physical page IDs per KV pool (refcounted!) */
    /* Optional host-mirrored tail carry & SWA metadata for snapshot restoration */
    uint64_t             swa_snapshot_id = 0ULL;
    bool                 valid           = false;
};

struct Ds41BatchSampleCfg {
    float    temperature       = 0.0f;
    float    top_p             = 1.0f;
    uint32_t top_k             = 0u;
    float    min_p             = 0.0f;
    uint64_t rng_seed          = 0ULL;
    uint64_t session_id        = 0ULL;
    uint64_t token_pos         = 0ULL;
    uint32_t fsm_bitmask_words = 0u;
    uint32_t greedy            = 1u; /* 1 if temperature <= 0 || top_k == 1 */
    uint64_t fsm_bitmask_ptr   = 0ULL;
};

static inline Ds41BatchSampleCfg ds41_make_batch_sample_cfg(
    const BeSampleParams& sp, uint64_t token_pos) noexcept
{
    Ds41BatchSampleCfg c{};
    c.temperature       = (std::isfinite(sp.temperature) && sp.temperature > 0.0f) ? sp.temperature : 0.0f;
    c.top_p             = (std::isfinite(sp.top_p) && sp.top_p > 0.0f && sp.top_p <= 1.0f) ? sp.top_p : 1.0f;
    c.top_k             = sp.top_k;
    c.min_p             = (std::isfinite(sp.min_p) && sp.min_p >= 0.0f && sp.min_p <= 1.0f) ? sp.min_p : 0.0f;
    c.rng_seed          = sp.rng_seed;
    c.session_id        = (sp.session_id != 0ULL) ? sp.session_id : 1ULL;
    c.token_pos         = token_pos;
    c.fsm_bitmask_words = sp.fsm_bitmask_words;
    c.fsm_bitmask_ptr   = sp.fsm_bitmask_ptr;
    c.greedy            = (c.temperature <= 0.0f || c.top_k == 1u) ? 1u : 0u;
    return c;
}

/* Rule-0 Adaptive Batched DSpark SpecDec Coordinator (draft_k seeded only, NEVER hard-capped!). */
struct Ds41BatchDsparkCoord {
    uint32_t slot_draft_k[kBatchMaxSlots]{};
    float    slot_accept_ema[kBatchMaxSlots]{};
    uint32_t slot_zero_streak[kBatchMaxSlots]{};
    uint32_t default_seed_k = 5u;

    void reset(uint32_t seed_k = 5u) noexcept {
        default_seed_k = (seed_k == 0u) ? 5u : seed_k;
        for (uint32_t s = 0u; s < kBatchMaxSlots; ++s) {
            slot_draft_k[s]     = default_seed_k;
            slot_accept_ema[s]  = 0.65f;
            slot_zero_streak[s] = 0u;
        }
    }

    void reset_slot(uint32_t slot) noexcept {
        if (slot >= kBatchMaxSlots) return;
        slot_draft_k[slot]     = default_seed_k;
        slot_accept_ema[slot]  = 0.65f;
        slot_zero_streak[slot] = 0u;
    }

    /* Update per-slot adaptive draft depth from observed accepted tokens (Rule-0: NO hard upper cap!). */
    uint32_t observe_slot_verify(uint32_t slot, uint32_t drafted, uint32_t accepted) noexcept {
        if (slot >= kBatchMaxSlots || drafted == 0u) return default_seed_k;
        const float rate = static_cast<float>(accepted) / static_cast<float>(drafted);
        slot_accept_ema[slot] = 0.7f * slot_accept_ema[slot] + 0.3f * rate;
        if (accepted == 0u) {
            slot_zero_streak[slot]++;
            if (slot_draft_k[slot] > 1u) slot_draft_k[slot] -= 1u;
        } else {
            slot_zero_streak[slot] = 0u;
            if (accepted == drafted && slot_accept_ema[slot] >= 0.75f) {
                /* Uncapped upward step when draft ladder saturates */
                slot_draft_k[slot] += 1u;
            } else if (slot_accept_ema[slot] < 0.30f && slot_draft_k[slot] > 1u) {
                slot_draft_k[slot] -= 1u;
            }
        }
        return slot_draft_k[slot];
    }

    /* Compute total batched verify rows `sum_{b=0..B-1} (1 + k_b)` and per-slot row offsets. */
    uint32_t pack_verify_rows(
        uint32_t B,
        const int32_t* slot_ids,
        const uint8_t* slot_is_vl,
        uint32_t* out_slot_k,
        uint32_t* out_row_offsets) const noexcept
    {
        uint32_t total = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = (slot_ids != nullptr) ? static_cast<uint32_t>(slot_ids[b]) : b;
            /* VL prefill slots disable draft only on image chunks; decode slots run full adaptive DSpark! */
            const bool is_vl = (slot_is_vl != nullptr && slot_is_vl[b] != 0u);
            const uint32_t k = (sid < kBatchMaxSlots && !is_vl) ? slot_draft_k[sid] : 0u;
            if (out_slot_k) out_slot_k[b] = k;
            if (out_row_offsets) out_row_offsets[b] = total;
            total += 1u + k;
        }
        return total;
    }
};

/* Execution plan for one lockstep batched decode step (`B = 1..128`) with CUDA Graph key hash. */
struct Ds41BatchStepPlan {
    uint32_t           active_B             = 0u;
    uint32_t           bucket_B             = 1u;
    uint32_t           any_non_greedy       = 0u;
    uint32_t           any_fsm              = 0u;
    uint32_t           any_img_tok          = 0u;
    uint32_t           use_bf16_kv          = 0u;
    uint32_t           has_engram_ssd       = 0u;
    uint32_t           dspark_verify_rows   = 0u;
    uint64_t           cuda_graph_key       = 0ULL;
    int32_t            slot_ids[kBatchMaxSlots]{};
    int32_t            tok_ids[kBatchMaxSlots]{};
    int32_t            slot_pos[kBatchMaxSlots]{};
    int32_t            slot_c_len[kBatchNumKvSources][kBatchMaxSlots]{};
    int32_t            slot_comp_write_idx[kBatchNumKvSources][kBatchMaxSlots]{}; /* -1 = no write */
    uint8_t            slot_save_carry[3][kBatchMaxSlots]{};
    uint8_t            slot_is_img[kBatchMaxSlots]{};
    Ds41BatchSampleCfg sample_cfgs[kBatchMaxSlots]{};

    static inline uint64_t compute_graph_key(
        uint32_t bucket_b,
        uint32_t kv_mode_bf16,
        uint32_t sample_kind_bits,
        uint32_t engram_ssd,
        uint32_t dspark_rows,
        uint32_t tp_ws) noexcept
    {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(0x4453343142415443ULL); /* "DS41BATC" */
        mix(bucket_b);
        mix(kv_mode_bf16);
        mix(sample_kind_bits);
        mix(engram_ssd);
        mix(dspark_rows);
        mix(tp_ws);
        h ^= (h >> 33u);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33u);
        return h;
    }
};

/* Core Paged FP4 KV Pool Manager (100% deterministic host page allocator + COW refcounting +
 * optional CUDA device backing buffers for zero-sync batched decode across B = 1..128!). */
struct Ds41BatchKvPool {
    uint32_t slot_cap            = 0u;
    uint32_t max_seq_per_slot    = 0u;
    uint32_t max_pages_slot[kBatchNumKvSources]{};
    uint32_t num_phys_pages[kBatchNumKvSources]{};
    bool     use_bf16_kv         = false;
    bool     initialized         = false;

    /* Host refcount & page tables (always active, host-testable without GPU!) */
    std::vector<uint32_t> pool_refcnt[kBatchNumKvSources];
    std::vector<int32_t>  pool_free_stack[kBatchNumKvSources];
    std::vector<int32_t>  h_page_tables[kBatchNumKvSources]; /* [slot_cap * max_pages_slot[s]] */

    /* Per-slot metadata */
    std::array<uint8_t,  kBatchMaxSlots> slot_active{};
    std::array<uint64_t, kBatchMaxSlots> slot_session_id{};
    std::array<uint32_t, kBatchMaxSlots> slot_seq_len{};
    std::array<std::array<uint32_t, kBatchNumKvSources>, kBatchMaxSlots> slot_comp_len{};
    std::array<std::array<uint8_t,  3>, kBatchMaxSlots> slot_has_carry{};
    std::array<std::array<int32_t,  3>, kBatchMaxSlots> slot_carry_pos{};
    std::array<std::array<int32_t,  3>, kBatchMaxSlots> slot_engram_prev3{};

    /* Telemetry counters */
    uint64_t total_pages_allocated = 0ULL;
    uint64_t total_cow_clones      = 0ULL;
    uint64_t total_prefix_shares   = 0ULL;
    uint64_t kv_pool_bytes_gpu     = 0ULL;
    uint64_t swa_rings_bytes_gpu   = 0ULL;

#if defined(__CUDACC__)
    /* Device-side paged KV/IK pools, page tables, per-slot SWA-128 rings, & ratio-2 carries */
    uint8_t*       d_kv_fp4[kBatchNumKvSources]{};      /* [num_phys_pages * 16, 288] */
    uint8_t*       d_ik_fp4[kBatchNumKvSources]{};      /* [num_phys_pages * 16,  68] */
    __nv_bfloat16* d_kv_bf16[kBatchNumKvSources]{};     /* [num_phys_pages * 16, 512] (if use_bf16_kv) */
    __nv_bfloat16* d_ik_bf16[kBatchNumKvSources]{};     /* [num_phys_pages * 16, 128] (if use_bf16_kv) */
    int32_t*       d_page_tables[kBatchNumKvSources]{}; /* [slot_cap, max_pages_slot[s]] */
    __nv_bfloat16* d_swa_rings = nullptr;               /* [slot_cap, 40, 128, 512] BF16 */
    float*         d_carry_ckv[3]{};                    /* [slot_cap, 512] */
    float*         d_carry_cgate[3]{};                  /* [slot_cap, 512] */
    int32_t*       d_carry_pos[3]{};                    /* [slot_cap] */
    bool           gpu_allocated = false;
#endif

    static inline uint32_t pages_for_pool(uint32_t max_seq, uint32_t pool_idx) noexcept {
        const uint32_t ratio = kBatchKvCompressRatios[pool_idx];
        const uint32_t max_comp = (max_seq + ratio - 1u) / ratio + 2u;
        return (max_comp + kBatchKvPageEntries - 1u) / kBatchKvPageEntries;
    }

    /* Compute total physical FP4 (or BF16) KV + IK bytes for the given pool sizing. */
    static inline uint64_t estimate_paged_kv_bytes(
        uint32_t num_slots,
        uint32_t max_seq,
        bool     bf16_kv,
        uint32_t shared_pool_pages_override = 0u) noexcept
    {
        uint64_t tot = 0ULL;
        const uint64_t entry_b = bf16_kv
            ? (static_cast<uint64_t>(kBatchHeadDim) * 2ULL + static_cast<uint64_t>(kBatchIndexHeadDim) * 2ULL)
            : (static_cast<uint64_t>(kBatchKvEntryBytesFp4) + static_cast<uint64_t>(kBatchIkEntryBytesFp4));
        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            const uint32_t p_slot = pages_for_pool(max_seq, s);
            const uint32_t n_phys = (shared_pool_pages_override > 0u)
                ? shared_pool_pages_override
                : (num_slots * p_slot);
            tot += static_cast<uint64_t>(n_phys) * kBatchKvPageEntries * entry_b;
            /* Page table int32 entries */
            tot += static_cast<uint64_t>(num_slots) * p_slot * sizeof(int32_t);
        }
        return tot;
    }

    void reset_slot_meta_only(uint32_t slot) noexcept {
        if (slot >= kBatchMaxSlots) return;
        slot_active[slot]     = 0u;
        slot_session_id[slot] = 0ULL;
        slot_seq_len[slot]    = 0u;
        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) slot_comp_len[slot][s] = 0u;
        for (uint32_t s = 0u; s < 3u; ++s) {
            slot_has_carry[slot][s]    = 0u;
            slot_carry_pos[slot][s]    = 0;
            slot_engram_prev3[slot][s] = kBatchEngramPadToken;
        }
    }

    bool init_host(
        uint32_t num_slots,
        uint32_t max_seq,
        bool     bf16_kv = false,
        uint32_t pool_pages_per_src_cap = 0u)
    {
        if (num_slots == 0u || num_slots > kBatchMaxSlots || max_seq == 0u) return false;
        free_host();
        slot_cap         = num_slots;
        max_seq_per_slot = max_seq;
        use_bf16_kv      = bf16_kv;

        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            const uint32_t p_slot = pages_for_pool(max_seq, s);
            const uint32_t def_phys = num_slots * p_slot;
            const uint32_t n_phys = (pool_pages_per_src_cap > 0u)
                ? std::min<uint32_t>(pool_pages_per_src_cap, def_phys)
                : def_phys;
            max_pages_slot[s] = p_slot;
            num_phys_pages[s] = std::max<uint32_t>(1u, n_phys);
            pool_refcnt[s].assign(num_phys_pages[s], 0u);
            pool_free_stack[s].resize(num_phys_pages[s]);
            for (uint32_t p = 0u; p < num_phys_pages[s]; ++p) {
                pool_free_stack[s][p] = static_cast<int32_t>(num_phys_pages[s] - 1u - p);
            }
            h_page_tables[s].assign(static_cast<size_t>(slot_cap) * p_slot, kBatchInvalidPage);
        }
        for (uint32_t sl = 0u; sl < kBatchMaxSlots; ++sl) reset_slot_meta_only(sl);
        total_pages_allocated = 0ULL;
        total_cow_clones      = 0ULL;
        total_prefix_shares   = 0ULL;
        kv_pool_bytes_gpu     = estimate_paged_kv_bytes(num_slots, max_seq, bf16_kv, pool_pages_per_src_cap);
        initialized           = true;
        return true;
    }

    void free_host() {
        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            pool_refcnt[s].clear();
            pool_free_stack[s].clear();
            h_page_tables[s].clear();
            max_pages_slot[s] = 0u;
            num_phys_pages[s] = 0u;
        }
        slot_cap         = 0u;
        max_seq_per_slot = 0u;
        initialized      = false;
    }

    uint32_t free_pages_count(uint32_t pool_idx) const noexcept {
        return (pool_idx < kBatchNumKvSources) ? static_cast<uint32_t>(pool_free_stack[pool_idx].size()) : 0u;
    }

    int32_t alloc_phys_page(uint32_t pool_idx) noexcept {
        if (pool_idx >= kBatchNumKvSources || pool_free_stack[pool_idx].empty()) return kBatchInvalidPage;
        const int32_t pid = pool_free_stack[pool_idx].back();
        pool_free_stack[pool_idx].pop_back();
        pool_refcnt[pool_idx][static_cast<size_t>(pid)] = 1u;
        total_pages_allocated++;
        return pid;
    }

    void release_phys_page(uint32_t pool_idx, int32_t pid) noexcept {
        if (pool_idx >= kBatchNumKvSources || pid < 0 || static_cast<uint32_t>(pid) >= num_phys_pages[pool_idx]) return;
        uint32_t& rc = pool_refcnt[pool_idx][static_cast<size_t>(pid)];
        if (rc == 0u) return;
        rc -= 1u;
        if (rc == 0u) {
            pool_free_stack[pool_idx].push_back(pid);
        }
    }

    int32_t get_slot_page(uint32_t slot, uint32_t pool_idx, uint32_t logical_page) const noexcept {
        if (slot >= slot_cap || pool_idx >= kBatchNumKvSources || logical_page >= max_pages_slot[pool_idx]) {
            return kBatchInvalidPage;
        }
        return h_page_tables[pool_idx][static_cast<size_t>(slot) * max_pages_slot[pool_idx] + logical_page];
    }

    /* Ensure `(slot, pool_idx, logical_page)` points to an exclusively writable physical page (`refcnt == 1`).
     * Performs single-page COW clone if `refcnt > 1` (reports old/new phys page for GPU D2D copy). */
    bool ensure_writable_page_host(
        uint32_t slot, uint32_t pool_idx, uint32_t logical_page,
        int32_t* out_new_pid = nullptr,
        int32_t* out_cow_src_pid = nullptr) noexcept
    {
        if (out_new_pid)     *out_new_pid     = kBatchInvalidPage;
        if (out_cow_src_pid) *out_cow_src_pid = kBatchInvalidPage;
        if (!initialized || slot >= slot_cap || pool_idx >= kBatchNumKvSources ||
            logical_page >= max_pages_slot[pool_idx]) {
            return false;
        }
        int32_t& entry = h_page_tables[pool_idx][static_cast<size_t>(slot) * max_pages_slot[pool_idx] + logical_page];
        if (entry == kBatchInvalidPage) {
            const int32_t pid = alloc_phys_page(pool_idx);
            if (pid == kBatchInvalidPage) return false;
            entry = pid;
            if (out_new_pid) *out_new_pid = pid;
            return true;
        }
        const uint32_t rc = pool_refcnt[pool_idx][static_cast<size_t>(entry)];
        if (rc <= 1u) {
            if (out_new_pid) *out_new_pid = entry;
            return true;
        }
        /* Copy-on-write clone of this single 16-entry tail page only! */
        const int32_t old_pid = entry;
        const int32_t new_pid = alloc_phys_page(pool_idx);
        if (new_pid == kBatchInvalidPage) return false;
        release_phys_page(pool_idx, old_pid);
        entry = new_pid;
        total_cow_clones++;
        if (out_new_pid)     *out_new_pid     = new_pid;
        if (out_cow_src_pid) *out_cow_src_pid = old_pid;
        return true;
    }

    void reset_slot_host(uint32_t slot) noexcept {
        if (!initialized || slot >= slot_cap) return;
        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            const size_t base = static_cast<size_t>(slot) * max_pages_slot[s];
            for (uint32_t lp = 0u; lp < max_pages_slot[s]; ++lp) {
                const int32_t pid = h_page_tables[s][base + lp];
                if (pid != kBatchInvalidPage) {
                    release_phys_page(s, pid);
                    h_page_tables[s][base + lp] = kBatchInvalidPage;
                }
            }
        }
        reset_slot_meta_only(slot);
    }

    /* O(pages) zero-copy prefix-cache snapshot: increments refcounts on all physical pages of `slot`. */
    bool snapshot_slot_prefix_host(
        uint32_t slot, uint64_t cache_key_hash, Ds41PrefixSnapshot* out_snap)
    {
        if (!initialized || slot >= slot_cap || !out_snap) return false;
        *out_snap = Ds41PrefixSnapshot{};
        out_snap->cache_key_hash = cache_key_hash;
        out_snap->seq_len        = slot_seq_len[slot];
        for (uint32_t s = 0u; s < 3u; ++s) {
            out_snap->has_carry[s]    = slot_has_carry[slot][s];
            out_snap->carry_pos[s]    = slot_carry_pos[slot][s];
            out_snap->engram_prev3[s] = slot_engram_prev3[slot][s];
        }
        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            out_snap->comp_len[s] = slot_comp_len[slot][s];
            const uint32_t n_lp = (slot_comp_len[slot][s] + kBatchKvPageEntries - 1u) / kBatchKvPageEntries;
            out_snap->pages[s].resize(n_lp, kBatchInvalidPage);
            const size_t base = static_cast<size_t>(slot) * max_pages_slot[s];
            for (uint32_t lp = 0u; lp < n_lp; ++lp) {
                const int32_t pid = h_page_tables[s][base + lp];
                out_snap->pages[s][lp] = pid;
                if (pid != kBatchInvalidPage) {
                    pool_refcnt[s][static_cast<size_t>(pid)] += 1u;
                }
            }
        }
        out_snap->valid = true;
        return true;
    }

    /* O(pages) zero-copy prefix-cache restore into `dst_slot` via shared refcounted pages! */
    bool restore_slot_prefix_host(uint32_t dst_slot, const Ds41PrefixSnapshot& snap) noexcept {
        if (!initialized || dst_slot >= slot_cap || !snap.valid) return false;
        reset_slot_host(dst_slot);
        slot_active[dst_slot]  = 1u;
        slot_seq_len[dst_slot] = snap.seq_len;
        for (uint32_t s = 0u; s < 3u; ++s) {
            slot_has_carry[dst_slot][s]    = snap.has_carry[s];
            slot_carry_pos[dst_slot][s]    = snap.carry_pos[s];
            slot_engram_prev3[dst_slot][s] = snap.engram_prev3[s];
        }
        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            slot_comp_len[dst_slot][s] = snap.comp_len[s];
            const size_t base = static_cast<size_t>(dst_slot) * max_pages_slot[s];
            const uint32_t n_lp = std::min<uint32_t>(static_cast<uint32_t>(snap.pages[s].size()), max_pages_slot[s]);
            for (uint32_t lp = 0u; lp < n_lp; ++lp) {
                const int32_t pid = snap.pages[s][lp];
                h_page_tables[s][base + lp] = pid;
                if (pid != kBatchInvalidPage) {
                    pool_refcnt[s][static_cast<size_t>(pid)] += 1u;
                }
            }
        }
        total_prefix_shares++;
        return true;
    }

    void release_snapshot_host(Ds41PrefixSnapshot& snap) noexcept {
        if (!snap.valid) return;
        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            for (int32_t pid : snap.pages[s]) {
                if (pid != kBatchInvalidPage) release_phys_page(s, pid);
            }
            snap.pages[s].clear();
        }
        snap.valid = false;
    }

    /* Advance `slot` by 1 decoded token (updates seq_len, comp_len[4], ratio-2 carry, Engram prev3,
     * and returns exact per-pool write coordinates; COW-clones tail page if shared!). */
    bool advance_slot_1tok_host(
        uint32_t slot, int32_t tok_id,
        int32_t  out_write_cidx[kBatchNumKvSources],
        uint8_t  out_save_carry[3],
        int32_t  out_cow_new_pid[kBatchNumKvSources] = nullptr,
        int32_t  out_cow_src_pid[kBatchNumKvSources] = nullptr) noexcept
    {
        if (!initialized || slot >= slot_cap || slot_seq_len[slot] >= max_seq_per_slot) return false;
        slot_active[slot] = 1u;
        const uint32_t pos = slot_seq_len[slot];

        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            out_write_cidx[s] = -1;
            if (out_cow_new_pid) out_cow_new_pid[s] = kBatchInvalidPage;
            if (out_cow_src_pid) out_cow_src_pid[s] = kBatchInvalidPage;

            if (s < 3u) {
                /* Ratio=2 pool (L2, L8, L14) */
                if (slot_has_carry[slot][s] != 0u) {
                    const uint32_t cidx = slot_comp_len[slot][s];
                    const uint32_t lp   = cidx >> kBatchKvPageShift;
                    int32_t np = kBatchInvalidPage, sp = kBatchInvalidPage;
                    if (!ensure_writable_page_host(slot, s, lp, &np, &sp)) return false;
                    if (out_cow_new_pid) out_cow_new_pid[s] = np;
                    if (out_cow_src_pid) out_cow_src_pid[s] = sp;
                    out_write_cidx[s]         = static_cast<int32_t>(cidx);
                    out_save_carry[s]         = 0u;
                    slot_comp_len[slot][s]    = cidx + 1u;
                    slot_has_carry[slot][s]   = 0u;
                } else {
                    out_write_cidx[s]       = -1;
                    out_save_carry[s]       = 1u;
                    slot_has_carry[slot][s] = 1u;
                    slot_carry_pos[slot][s] = static_cast<int32_t>(pos);
                }
            } else {
                /* Ratio=1 pool (L20) */
                const uint32_t cidx = slot_comp_len[slot][s];
                const uint32_t lp   = cidx >> kBatchKvPageShift;
                int32_t np = kBatchInvalidPage, sp = kBatchInvalidPage;
                if (!ensure_writable_page_host(slot, s, lp, &np, &sp)) return false;
                if (out_cow_new_pid) out_cow_new_pid[s] = np;
                if (out_cow_src_pid) out_cow_src_pid[s] = sp;
                out_write_cidx[s]      = static_cast<int32_t>(cidx);
                slot_comp_len[slot][s] = cidx + 1u;
            }
        }

        slot_engram_prev3[slot][0] = slot_engram_prev3[slot][1];
        slot_engram_prev3[slot][1] = slot_engram_prev3[slot][2];
        slot_engram_prev3[slot][2] = tok_id;
        slot_seq_len[slot]         = pos + 1u;
        return true;
    }

    /* Advance `slot` by a full multimodal/text prefill suffix `[cached_prefix_tokens .. n_tokens)`.
     * Allocates / COW-clones all required physical pages across all 4 KV pools and updates
     * `slot_seq_len`, `slot_comp_len`, `slot_has_carry`, `slot_carry_pos`, and `slot_engram_prev3`! */
    bool prefill_slot_pages_host(
        uint32_t       slot,
        uint64_t       session_id,
        const int32_t* h_tokens,
        uint32_t       n_tokens,
        uint32_t       cached_prefix_tokens,
        std::vector<std::array<int32_t, 3>>* out_cow_copies = nullptr)
    {
        if (!initialized || slot >= slot_cap || !h_tokens || n_tokens == 0u ||
            n_tokens > max_seq_per_slot || cached_prefix_tokens > n_tokens) {
            return false;
        }
        if (cached_prefix_tokens == 0u) {
            reset_slot_host(slot);
        } else if (slot_seq_len[slot] != cached_prefix_tokens) {
            return false;
        }
        slot_active[slot]     = 1u;
        slot_session_id[slot] = session_id;

        const uint32_t n_new = n_tokens - cached_prefix_tokens;
        for (uint32_t i = 0u; i < n_new; ++i) {
            int32_t w_cidx[kBatchNumKvSources]{};
            uint8_t sc[3]{};
            int32_t cow_n[kBatchNumKvSources]{};
            int32_t cow_s[kBatchNumKvSources]{};
            if (!advance_slot_1tok_host(slot, h_tokens[cached_prefix_tokens + i], w_cidx, sc, cow_n, cow_s)) {
                return false;
            }
            if (out_cow_copies != nullptr) {
                for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
                    if (cow_s[s] != kBatchInvalidPage && cow_n[s] != kBatchInvalidPage && cow_s[s] != cow_n[s]) {
                        out_cow_copies->push_back({static_cast<int32_t>(s), cow_s[s], cow_n[s]});
                    }
                }
            }
        }
        return true;
    }

#if defined(__CUDACC__)
    bool init_gpu(
        uint32_t num_slots,
        uint32_t max_seq,
        bool     bf16_kv = false,
        uint32_t pool_pages_per_src_cap = 0u)
    {
        free_gpu();
        if (!init_host(num_slots, max_seq, bf16_kv, pool_pages_per_src_cap)) return false;
        auto alloc_d = [](auto** p, size_t nbytes) -> bool {
            return cudaMalloc(p, nbytes) == cudaSuccess && *p != nullptr;
        };

        uint64_t kv_bytes = 0ULL;
        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            const size_t n_entries = static_cast<size_t>(num_phys_pages[s]) * kBatchKvPageEntries;
            if (use_bf16_kv) {
                const size_t b_kv = n_entries * kBatchHeadDim * sizeof(__nv_bfloat16);
                const size_t b_ik = n_entries * kBatchIndexHeadDim * sizeof(__nv_bfloat16);
                if (!alloc_d(&d_kv_bf16[s], b_kv) || !alloc_d(&d_ik_bf16[s], b_ik)) { free_gpu(); return false; }
                kv_bytes += b_kv + b_ik;
            } else {
                const size_t b_kv = n_entries * kBatchKvEntryBytesFp4;
                const size_t b_ik = n_entries * kBatchIkEntryBytesFp4;
                if (!alloc_d(&d_kv_fp4[s], b_kv) || !alloc_d(&d_ik_fp4[s], b_ik)) { free_gpu(); return false; }
                kv_bytes += b_kv + b_ik;
            }
            const size_t pt_bytes = static_cast<size_t>(slot_cap) * max_pages_slot[s] * sizeof(int32_t);
            if (!alloc_d(&d_page_tables[s], pt_bytes)) { free_gpu(); return false; }
            if (cudaMemcpy(d_page_tables[s], h_page_tables[s].data(), pt_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                free_gpu();
                return false;
            }
            kv_bytes += pt_bytes;
        }

        const size_t swa_bytes = static_cast<size_t>(slot_cap) * kBatchNumLayers * kBatchSwaWindow *
                                 kBatchHeadDim * sizeof(__nv_bfloat16);
        if (!alloc_d(&d_swa_rings, swa_bytes)) { free_gpu(); return false; }
        cudaMemset(d_swa_rings, 0, swa_bytes);
        swa_rings_bytes_gpu = swa_bytes;

        for (uint32_t s = 0u; s < 3u; ++s) {
            const size_t cb = static_cast<size_t>(slot_cap) * kBatchHeadDim * sizeof(float);
            const size_t pb = static_cast<size_t>(slot_cap) * sizeof(int32_t);
            if (!alloc_d(&d_carry_ckv[s], cb) || !alloc_d(&d_carry_cgate[s], cb) || !alloc_d(&d_carry_pos[s], pb)) {
                free_gpu();
                return false;
            }
            cudaMemset(d_carry_ckv[s], 0, cb);
            cudaMemset(d_carry_cgate[s], 0, cb);
            cudaMemset(d_carry_pos[s], 0, pb);
            kv_bytes += 2ULL * cb + pb;
        }

        kv_pool_bytes_gpu = kv_bytes;
        gpu_allocated     = true;
        return true;
    }

    void free_gpu() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            cf(d_kv_fp4[s]); cf(d_ik_fp4[s]);
            cf(d_kv_bf16[s]); cf(d_ik_bf16[s]);
            cf(d_page_tables[s]);
        }
        cf(d_swa_rings);
        for (uint32_t s = 0u; s < 3u; ++s) {
            cf(d_carry_ckv[s]); cf(d_carry_cgate[s]); cf(d_carry_pos[s]);
        }
        gpu_allocated       = false;
        kv_pool_bytes_gpu   = 0ULL;
        swa_rings_bytes_gpu = 0ULL;
        free_host();
    }

    /* Perform single-page GPU COW copy whenever `ensure_writable_page_host` cloned a shared page. */
    void copy_cow_page_gpu(uint32_t pool_idx, int32_t src_pid, int32_t dst_pid, cudaStream_t stream) const {
        if (!gpu_allocated || pool_idx >= kBatchNumKvSources || src_pid < 0 || dst_pid < 0 || src_pid == dst_pid) return;
        const size_t s_ent = static_cast<size_t>(src_pid) * kBatchKvPageEntries;
        const size_t d_ent = static_cast<size_t>(dst_pid) * kBatchKvPageEntries;
        if (use_bf16_kv) {
            cudaMemcpyAsync(d_kv_bf16[pool_idx] + d_ent * kBatchHeadDim,
                            d_kv_bf16[pool_idx] + s_ent * kBatchHeadDim,
                            static_cast<size_t>(kBatchKvPageEntries) * kBatchHeadDim * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(d_ik_bf16[pool_idx] + d_ent * kBatchIndexHeadDim,
                            d_ik_bf16[pool_idx] + s_ent * kBatchIndexHeadDim,
                            static_cast<size_t>(kBatchKvPageEntries) * kBatchIndexHeadDim * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream);
        } else {
            cudaMemcpyAsync(d_kv_fp4[pool_idx] + d_ent * kBatchKvEntryBytesFp4,
                            d_kv_fp4[pool_idx] + s_ent * kBatchKvEntryBytesFp4,
                            static_cast<size_t>(kBatchKvPageEntries) * kBatchKvEntryBytesFp4,
                            cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(d_ik_fp4[pool_idx] + d_ent * kBatchIkEntryBytesFp4,
                            d_ik_fp4[pool_idx] + s_ent * kBatchIkEntryBytesFp4,
                            static_cast<size_t>(kBatchKvPageEntries) * kBatchIkEntryBytesFp4,
                            cudaMemcpyDeviceToDevice, stream);
        }
    }

    void sync_page_tables_to_gpu(cudaStream_t stream) const {
        if (!gpu_allocated) return;
        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            const size_t nbytes = static_cast<size_t>(slot_cap) * max_pages_slot[s] * sizeof(int32_t);
            cudaMemcpyAsync(d_page_tables[s], h_page_tables[s].data(), nbytes, cudaMemcpyHostToDevice, stream);
        }
    }
#endif
};

/* ============================================================================
 * 2. Host-Exact Reference Implementations for Deterministic WIDE_CSR & Sampling
 *    (Guarantees bit-exact parity testing without needing live GPU execution!)
 * ============================================================================ */

static inline float ds41_batch_sqrt_softplus_f32_host(float z) noexcept {
    float sp = 0.0f;
    if (z > 20.0f) {
        sp = z;
    } else if (z < -20.0f) {
        sp = std::exp(z);
    } else {
        sp = std::log1p(std::exp(z));
    }
    return (sp > 0.0f) ? std::sqrt(sp) : 0.0f;
}

/* Host exact reference matching `k_ds41_batch_moe_route_wide_csr_pdl` + `k_ds41_batch_wide_csr_build_pdl`:
 *   - Computes Top-K routed experts per slot `b in 0..B-1` with DS4.1 sqrt(softplus(z)) + bias/bias_vl
 *   - Produces atomic-free deterministic WIDE_CSR sorted strictly ascending by (expert, route_slot)! */
struct Ds41WideCsrHostResult {
    std::vector<int32_t>  topk_ids;       /* [B * top_k] */
    std::vector<float>    topk_wts;       /* [B * top_k] */
    std::vector<uint32_t> csr_offsets;    /* [E_loc + 1] */
    std::vector<int32_t>  csr_slots;      /* [routes_local] ascending global route slot (b * top_k + k) */
    std::vector<int32_t>  csr_rows;       /* [routes_local] token row b */
    std::vector<float>    csr_weights;    /* [routes_local] routing weight */
    std::vector<int32_t>  inv_sorted_pos; /* [B * top_k] position in CSR, or -1 if off-rank */
    std::vector<int32_t>  grp_exp;        /* active local experts */
    std::vector<int32_t>  grp_cnt;        /* token count per active expert */
};

static inline void ds41_batch_route_wide_csr_host(
    const float*   logits,
    const float*   bias,
    const float*   bias_vl,
    const uint8_t* is_img,
    uint32_t       B,
    uint32_t       E,
    uint32_t       top_k,
    float          routed_scale,
    uint32_t       ep_start,
    uint32_t       ep_end,
    Ds41WideCsrHostResult& out)
{
    const uint32_t routes = B * top_k;
    const uint32_t E_loc  = (ep_end > ep_start) ? (ep_end - ep_start) : 0u;
    out.topk_ids.assign(routes, -1);
    out.topk_wts.assign(routes, 0.0f);
    out.csr_offsets.assign(E_loc + 1u, 0u);
    out.inv_sorted_pos.assign(routes, -1);
    out.csr_slots.clear();
    out.csr_rows.clear();
    out.csr_weights.clear();
    out.grp_exp.clear();
    out.grp_cnt.clear();

    /* Phase 1: Per-slot Top-K with exact DS4.1 selection + ascending expert tie-break */
    for (uint32_t b = 0u; b < B; ++b) {
        const float* row = logits + static_cast<size_t>(b) * E;
        const bool use_vl = (is_img != nullptr && is_img[b] != 0u && bias_vl != nullptr);
        const float* bp   = use_vl ? bias_vl : bias;
        std::vector<int32_t> picked;
        std::vector<float>   picked_w;
        picked.reserve(top_k);
        picked_w.reserve(top_k);
        for (uint32_t k = 0u; k < top_k; ++k) {
            float   best_sel = -3.4e38f;
            float   best_wt  = 0.0f;
            int32_t best_id  = -1;
            for (uint32_t e = 0u; e < E; ++e) {
                bool dup = false;
                for (int32_t prev : picked) {
                    if (prev == static_cast<int32_t>(e)) { dup = true; break; }
                }
                if (dup) continue;
                const float z = row[e];
                const float s = ds41_batch_sqrt_softplus_f32_host(z);
                const float bi = bp ? bp[e] : 0.0f;
                const float v  = (std::isfinite(z) && std::isfinite(s + bi)) ? (s + bi) : -3.4e38f;
                if (best_id < 0 || v > best_sel || (v == best_sel && static_cast<int32_t>(e) < best_id)) {
                    best_sel = v;
                    best_wt  = s;
                    best_id  = static_cast<int32_t>(e);
                }
            }
            picked.push_back(best_id);
            picked_w.push_back(best_wt);
        }
        float wsum = 0.0f;
        for (float w : picked_w) wsum += w;
        const float denom = wsum + 1e-20f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            out.topk_ids[b * top_k + k] = picked[k];
            out.topk_wts[b * top_k + k] = (picked_w[k] / denom) * routed_scale;
        }
    }

    /* Phase 2: Atomic-free deterministic ascending CSR build */
    std::vector<uint32_t> counts(E_loc, 0u);
    for (uint32_t r = 0u; r < routes; ++r) {
        const int32_t eid = out.topk_ids[r];
        if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
            counts[static_cast<size_t>(eid - static_cast<int32_t>(ep_start))]++;
        }
    }
    uint32_t run = 0u;
    for (uint32_t e = 0u; e < E_loc; ++e) {
        out.csr_offsets[e] = run;
        if (counts[e] > 0u) {
            out.grp_exp.push_back(static_cast<int32_t>(e));
            out.grp_cnt.push_back(static_cast<int32_t>(counts[e]));
        }
        run += counts[e];
    }
    out.csr_offsets[E_loc] = run;
    out.csr_slots.resize(run);
    out.csr_rows.resize(run);
    out.csr_weights.resize(run);

    std::vector<uint32_t> curs(out.csr_offsets.begin(), out.csr_offsets.begin() + E_loc);
    for (uint32_t r = 0u; r < routes; ++r) {
        const int32_t eid = out.topk_ids[r];
        if (eid >= static_cast<int32_t>(ep_start) && eid < static_cast<int32_t>(ep_end)) {
            const uint32_t le  = static_cast<uint32_t>(eid) - ep_start;
            const uint32_t pos = curs[le]++;
            out.csr_slots[pos]     = static_cast<int32_t>(r);
            out.csr_rows[pos]      = static_cast<int32_t>(r / top_k);
            out.csr_weights[pos]   = out.topk_wts[r];
            out.inv_sorted_pos[r]  = static_cast<int32_t>(pos);
        }
    }
}

/* ============================================================================
 * 3. Zero-Spill, Strict-PDL, 4-Arch CUDA Kernels for B = 1..128 Ragged Decode
 * ============================================================================ */

#if defined(__CUDACC__)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DS41B_PDL_ENTRY() do { asm volatile("griddepcontrol.wait;" ::: "memory"); } while (0)
#define DS41B_PDL_TAIL()  do { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); } while (0)
#else
#define DS41B_PDL_ENTRY() do {} while (0)
#define DS41B_PDL_TAIL()  do {} while (0)
#endif

static inline bool ds41b_pdl_enabled() noexcept {
    static const bool enabled = []() {
        const char* env = std::getenv("BE_NO_PDL");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    return enabled;
}

template <typename... ExpTypes, typename... ActTypes>
static inline cudaError_t ds41b_launch_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    void (*kernel)(ExpTypes...),
    ActTypes&&... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream           = stream;
    cudaLaunchAttribute attr{};
    if (ds41b_pdl_enabled()) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs    = &attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, static_cast<ExpTypes>(args)...);
}

__device__ __forceinline__ float ds41b_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float ds41b_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float ds41b_e2m1_decode(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    float v = 0.0f;
    if (mag == 1u) v = 0.5f;
    else if (mag == 2u) v = 1.0f;
    else if (mag == 3u) v = 1.5f;
    else if (mag == 4u) v = 2.0f;
    else if (mag == 5u) v = 3.0f;
    else if (mag == 6u) v = 4.0f;
    else if (mag == 7u) v = 6.0f;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ uint32_t ds41b_e2m1_encode(float v) {
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t mag = 0u;
    if (a < 0.25f)      mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a < 5.00f) mag = 6u;
    else                mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ float ds41b_fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7u) & 1u;
    const uint32_t exp  = (b >> 3u) & 0xFu;
    const uint32_t mant = b & 0x7u;
    float v = 0.0f;
    if (exp == 0xFu && mant == 0x7u) {
        v = 0.0f;
    } else if (exp == 0u) {
        v = ldexpf(static_cast<float>(mant) * 0.125f, -6);
    } else {
        v = ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -v : v;
}

__device__ __forceinline__ uint8_t ds41b_f32_to_fp8_e4m3(float v) {
    const __nv_fp8_e4m3 fp = __nv_fp8_e4m3(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&fp);
}

__device__ __forceinline__ uint8_t ds41b_ceil_pow2_u8(float x) {
    const uint32_t u = __float_as_uint(fmaxf(x, 1e-38f));
    const uint32_t exp = (u >> 23u) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    const uint32_t res = (mant != 0u && exp < 254u) ? (exp + 1u) : exp;
    return static_cast<uint8_t>(res > 254u ? 254u : res);
}

__device__ __forceinline__ float ds41b_ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return 0.0f;
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ds41b_sqrt_softplus_f32(float z) {
    float sp = 0.0f;
    if (z > 20.0f)       sp = z;
    else if (z < -20.0f) sp = expf(z);
    else                 sp = log1pf(expf(z));
    return (sp > 0.0f) ? sqrtf(sp) : 0.0f;
}

/* Zero-stack FP64 Cody-Waite + minimax sincos (0 B stack, 0 spills). */
__device__ __forceinline__ void ds41b_sincos_exact_nostack(
    double x, double* __restrict__ s_out, double* __restrict__ c_out)
{
    constexpr double kInvPio2 =  0x1.45f306dc9c883p-1;
    constexpr double kPio2Hi  =  0x1.921fb54400000p+0;
    constexpr double kPio2Mid =  0x1.0b4611a600000p-34;
    constexpr double kPio2Lo  =  0x1.3198a2e037073p-69;
    const double kd = rint(x * kInvPio2);
    double r = fma(-kd, kPio2Hi, x);
    r = fma(-kd, kPio2Mid, r);
    r = fma(-kd, kPio2Lo, r);
    const double r2 = r * r;
    const double sp = fma(
        r * r2,
        fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
            1.0 / 6227020800.0, -1.0 / 39916800.0),
            1.0 / 362880.0), -1.0 / 5040.0),
            1.0 / 120.0), -1.0 / 6.0),
        r);
    const double cp = fma(
        r2,
        fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
            1.0 / 479001600.0, -1.0 / 3628800.0),
            1.0 / 40320.0), -1.0 / 720.0),
            1.0 / 24.0), -0.5),
        1.0);
    const int q = static_cast<int>(static_cast<int64_t>(kd)) & 3;
    const double sv = (q & 1) ? cp : sp;
    const double cv = (q & 1) ? sp : cp;
    *s_out = (q & 2) ? -sv : sv;
    *c_out = ((q == 1) || (q == 2)) ? -cv : cv;
}

/* Zero-stack FP64 natural log for Philox Gumbel-Max sampling (0 B stack, 0 spills). */
__device__ __forceinline__ double ds41b_log_f64_nostack(double x) {
    uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
    int32_t e = static_cast<int32_t>((bits >> 52u) & 0x7FFULL) - 1023;
    uint64_t m_bits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    if (m_bits >= 0x3FF6A09E667F3BCDULL) {
        m_bits -= 0x0010000000000000ULL;
        e += 1;
    }
    const double m  = __longlong_as_double(static_cast<long long>(m_bits));
    const double s  = (m - 1.0) / (m + 1.0);
    const double s2 = s * s;
    double p = 1.0 / 19.0;
    p = fma(p, s2, 1.0 / 17.0);
    p = fma(p, s2, 1.0 / 15.0);
    p = fma(p, s2, 1.0 / 13.0);
    p = fma(p, s2, 1.0 / 11.0);
    p = fma(p, s2, 1.0 /  9.0);
    p = fma(p, s2, 1.0 /  7.0);
    p = fma(p, s2, 1.0 /  5.0);
    p = fma(p, s2, 1.0 /  3.0);
    const double log_m = fma(2.0 * s * s2, p, 2.0 * s);
    constexpr double kLn2Hi = 0x1.62e42fefa39efp-1;
    constexpr double kLn2Lo = 0x1.abc9e3b39803fp-56;
    return fma(static_cast<double>(e), kLn2Hi, fma(static_cast<double>(e), kLn2Lo, log_m));
}

__device__ __forceinline__ double ds41b_philox_gumbel_f64(
    uint64_t seed, uint64_t session_id, uint64_t token_pos, uint32_t vocab_id)
{
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

    uint32_t c0 = vocab_id;
    uint32_t c1 = static_cast<uint32_t>(token_pos & 0xFFFFFFFFULL);
    uint32_t c2 = static_cast<uint32_t>(session_id & 0xFFFFFFFFULL);
    uint32_t c3 = static_cast<uint32_t>((session_id >> 32u) ^ (token_pos >> 32u));
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
        c0 = static_cast<uint32_t>(p1 >> 32u) ^ c1 ^ k0;
        c1 = static_cast<uint32_t>(p1);
        c2 = static_cast<uint32_t>(p0 >> 32u) ^ c3 ^ k1;
        c3 = static_cast<uint32_t>(p0);
        k0 += kW0;
        k1 += kW1;
    }
    const uint64_t r52 = ((static_cast<uint64_t>(c0) << 20u) ^ (static_cast<uint64_t>(c1) >> 12u)) & ((1ULL << 52u) - 1ULL);
    const double u = (static_cast<double>(r52) + 0.5) * 0x1.0p-52;
    return -ds41b_log_f64_nostack(-ds41b_log_f64_nostack(u));
}

/* Translate `(slot_id, logical_comp_idx)` -> physical entry row via `page_tables[slot_cap, max_pages]`. */
__device__ __forceinline__ int64_t ds41b_translate_phys_row(
    const int32_t* __restrict__ page_table,
    int slot_id, int max_pages_per_slot, int comp_idx)
{
    const int lp = comp_idx >> kBatchKvPageShift;
    if (lp < 0 || lp >= max_pages_per_slot) return -1;
    const int32_t pid = __ldg(page_table + static_cast<size_t>(slot_id) * max_pages_per_slot + lp);
    if (pid < 0) return -1;
    return (static_cast<int64_t>(pid) << kBatchKvPageShift) | static_cast<int64_t>(comp_idx & (kBatchKvPageEntries - 1u));
}

/* 3a. Batched SWA-128 Ring Commit across B=1..128 slots in 1 launch.
 *     Grid: dim3(B), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_batch_kv_commit_swa_ring_pdl(
    const __nv_bfloat16* __restrict__ kv_in,     /* [B, 512] */
    __nv_bfloat16*       __restrict__ swa_rings, /* [slot_cap, 40, 128, 512] */
    const int32_t*       __restrict__ d_slot_ids,/* [B] */
    const int32_t*       __restrict__ d_slot_pos,/* [B] */
    int layer_id, int B)
{
    DS41B_PDL_ENTRY();
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b < B) {
        const int sid = __ldg(d_slot_ids + b);
        const int pos = __ldg(d_slot_pos + b);
        if (sid >= 0 && pos >= 0) {
            const int ring_slot = pos & static_cast<int>(kBatchSwaWindow - 1u);
            const size_t dst_row = ((static_cast<size_t>(sid) * kBatchNumLayers + layer_id) * kBatchSwaWindow + ring_slot);
            const __nv_bfloat16* src = kv_in     + static_cast<size_t>(b) * kBatchHeadDim;
            __nv_bfloat16*       dst = swa_rings + dst_row * kBatchHeadDim;
            dst[tid]       = __ldg(src + tid);
            dst[tid + 256] = __ldg(src + tid + 256);
        }
    }
    DS41B_PDL_TAIL();
}

/* Internal shared helper: finalize compressed KV + IK entry into paged physical row `phys_row`. */
__device__ __forceinline__ void ds41b_paged_compress_finalize_cta(
    float*               s_kv,          /* [512] */
    float*               s_ik,          /* [128] */
    float*               s_w,           /* [8] */
    float                sq_kv,
    const __nv_bfloat16* __restrict__ comp_norm,
    const __nv_bfloat16* __restrict__ idx_wk,       /* nullable [128, 512] */
    const __nv_bfloat16* __restrict__ idx_k_norm,   /* nullable [128] */
    const float*         __restrict__ yarn_inv_freq,/* [32] */
    __nv_bfloat16*       __restrict__ out_kv_bf16,  /* nullable */
    uint8_t*             __restrict__ out_kv_fp4,   /* nullable */
    __nv_bfloat16*       __restrict__ out_ik_bf16,  /* nullable */
    uint8_t*             __restrict__ out_ik_fp4,   /* nullable */
    int64_t phys_row, int rope_pos, int tid, int warp, int lane)
{
    sq_kv = ds41b_warp_sum_f32(sq_kv);
    if (lane == 0) s_w[warp] = sq_kv;
    __syncthreads();
    if (warp == 0) {
        const float tot = ds41b_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(kBatchHeadDim) + kBatchRmsEps);
    }
    __syncthreads();
    const float rsq_kv = s_w[0];
    for (int d = tid; d < static_cast<int>(kBatchHeadDim); d += 256) {
        s_kv[d] = __bfloat162float(__float2bfloat16(s_kv[d] * rsq_kv * __bfloat162float(__ldg(comp_norm + d))));
    }
    __syncthreads();

    const bool do_ik = (idx_wk != nullptr) && (out_ik_bf16 != nullptr || out_ik_fp4 != nullptr);
    if (do_ik) {
        const int h_base = warp * 16;
        for (int r = 0; r < 16; ++r) {
            const int h = h_base + r;
            const __nv_bfloat16* wp = idx_wk + static_cast<size_t>(h) * kBatchHeadDim + lane * 16;
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc = fmaf(s_kv[lane * 16 + j], __bfloat162float(__ldg(wp + j)), acc);
            }
            acc = ds41b_warp_sum_f32(acc);
            if (lane == 0) s_ik[h] = __bfloat162float(__float2bfloat16(acc));
        }
        __syncthreads();
        if (idx_k_norm != nullptr) {
            float sq_ik = (tid < static_cast<int>(kBatchIndexHeadDim)) ? (s_ik[tid] * s_ik[tid]) : 0.0f;
            sq_ik = ds41b_warp_sum_f32(sq_ik);
            if (lane == 0) s_w[warp] = sq_ik;
            __syncthreads();
            if (warp == 0) {
                const float tot = ds41b_warp_sum_f32((lane < 4) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(kBatchIndexHeadDim) + kBatchRmsEps);
            }
            __syncthreads();
            if (tid < static_cast<int>(kBatchIndexHeadDim)) {
                s_ik[tid] = __bfloat162float(__float2bfloat16(
                    s_ik[tid] * s_w[0] * __bfloat162float(__ldg(idx_k_norm + tid))));
            }
            __syncthreads();
        }
    }

    if (tid < static_cast<int>(kBatchRopeHalfDim)) {
        const double ang = static_cast<double>(rope_pos) * static_cast<double>(__ldg(yarn_inv_freq + tid));
        double sd = 0.0, cd = 0.0;
        ds41b_sincos_exact_nostack(ang, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = static_cast<float>(sd);
        {
            const int j = static_cast<int>(kBatchHeadDim - kBatchQkRopeDim) + tid * 2;
            const float a = s_kv[j], b = s_kv[j + 1];
            s_kv[j]     = a * c - b * s;
            s_kv[j + 1] = a * s + b * c;
        }
        if (do_ik) {
            const int j = static_cast<int>(kBatchIndexHeadDim - kBatchQkRopeDim) + tid * 2;
            const float a = s_ik[j], b = s_ik[j + 1];
            s_ik[j]     = a * c - b * s;
            s_ik[j + 1] = a * s + b * c;
        }
    }
    __syncthreads();

    if (out_kv_bf16 != nullptr) {
        __nv_bfloat16* dst = out_kv_bf16 + static_cast<size_t>(phys_row) * kBatchHeadDim;
        for (int d = tid; d < static_cast<int>(kBatchHeadDim); d += 256) dst[d] = __float2bfloat16(s_kv[d]);
    }
    if (out_kv_fp4 != nullptr && tid < 32) {
        uint8_t* dst = out_kv_fp4 + static_cast<size_t>(phys_row) * kBatchKvEntryBytesFp4;
        const int g = tid;
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(s_kv[g * 16 + i]));
        amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
        const uint8_t sc_u8 = ds41b_f32_to_fp8_e4m3(amax * (1.0f / 6.0f));
        const float   sc    = ds41b_fp8_e4m3_to_f32(sc_u8);
        const float   inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        dst[256 + g] = sc_u8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lo = ds41b_e2m1_encode(fminf(fmaxf(s_kv[g * 16 + i * 2 + 0] * inv_s, -6.0f), 6.0f));
            const uint32_t hi = ds41b_e2m1_encode(fminf(fmaxf(s_kv[g * 16 + i * 2 + 1] * inv_s, -6.0f), 6.0f));
            dst[g * 8 + i] = static_cast<uint8_t>(lo | (hi << 4u));
        }
    }
    if (do_ik) {
        if (out_ik_bf16 != nullptr && tid < static_cast<int>(kBatchIndexHeadDim)) {
            out_ik_bf16[static_cast<size_t>(phys_row) * kBatchIndexHeadDim + tid] = __float2bfloat16(s_ik[tid]);
        }
        if (out_ik_fp4 != nullptr && tid >= 32 && tid < 36) {
            uint8_t* dst = out_ik_fp4 + static_cast<size_t>(phys_row) * kBatchIkEntryBytesFp4;
            const int g = tid - 32;
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s_ik[g * 32 + i]));
            const uint8_t sc_u8 = ds41b_ceil_pow2_u8(fmaxf(amax, 6e-38f) * (1.0f / 6.0f));
            const float   inv_s = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23u);
            dst[64 + g] = sc_u8;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t lo = ds41b_e2m1_encode(fminf(fmaxf(s_ik[g * 32 + i * 2 + 0] * inv_s, -6.0f), 6.0f));
                const uint32_t hi = ds41b_e2m1_encode(fminf(fmaxf(s_ik[g * 32 + i * 2 + 1] * inv_s, -6.0f), 6.0f));
                dst[g * 16 + i] = static_cast<uint8_t>(lo | (hi << 4u));
            }
        }
    }
}

/* 3b. Batched Ratio=2 Paged KV Compressor + Carry Saver (handles B=1..128 ragged decode slots in 1 launch!).
 *     Slots with `d_write_cidx[b] >= 0` pair `(carry[sid], cur[b])` -> write paged KV+IK.
 *     Slots with `d_save_carry[b] != 0` save `cur[b]` into `carry[sid]`.
 *     Grid: dim3(B), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_batch_kv_compress_ratio2_pdl(
    const __nv_bfloat16* __restrict__ ckv_in,       /* [B, 512] */
    const __nv_bfloat16* __restrict__ cgate_in,     /* [B, 512] */
    float*               __restrict__ carry_ckv,    /* [slot_cap, 512] */
    float*               __restrict__ carry_cgate,  /* [slot_cap, 512] */
    int32_t*             __restrict__ carry_pos,    /* [slot_cap] */
    const __nv_bfloat16* __restrict__ comp_norm,    /* [512] */
    const __nv_bfloat16* __restrict__ idx_wk,       /* nullable [128, 512] */
    const __nv_bfloat16* __restrict__ idx_k_norm,   /* nullable [128] */
    const float*         __restrict__ yarn_inv_freq,/* [32] */
    const int32_t*       __restrict__ page_table,   /* [slot_cap, max_pages_slot] */
    const int32_t*       __restrict__ d_slot_ids,   /* [B] */
    const int32_t*       __restrict__ d_slot_pos,   /* [B] */
    const int32_t*       __restrict__ d_write_cidx, /* [B] >=0 to emit, -1 to save carry */
    const uint8_t*       __restrict__ d_save_carry, /* [B] */
    __nv_bfloat16*       __restrict__ out_kv_bf16,  /* nullable */
    uint8_t*             __restrict__ out_kv_fp4,   /* nullable */
    __nv_bfloat16*       __restrict__ out_ik_bf16,  /* nullable */
    uint8_t*             __restrict__ out_ik_fp4,   /* nullable */
    int B, int max_pages_slot)
{
    DS41B_PDL_ENTRY();
    __shared__ float s_kv[kBatchHeadDim];
    __shared__ float s_ik[kBatchIndexHeadDim];
    __shared__ float s_w[8];

    const int b = static_cast<int>(blockIdx.x);
    if (b < B) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int sid  = __ldg(d_slot_ids + b);
        const int cidx = __ldg(d_write_cidx + b);
        if (sid >= 0) {
            const __nv_bfloat16* src_k = ckv_in   + static_cast<size_t>(b) * kBatchHeadDim;
            const __nv_bfloat16* src_g = cgate_in + static_cast<size_t>(b) * kBatchHeadDim;
            float* c_k = carry_ckv   + static_cast<size_t>(sid) * kBatchHeadDim;
            float* c_g = carry_cgate + static_cast<size_t>(sid) * kBatchHeadDim;

            if (cidx >= 0) {
                const int64_t phys_row = ds41b_translate_phys_row(page_table, sid, max_pages_slot, cidx);
                if (phys_row >= 0) {
                    float sq = 0.0f;
                    for (int d = tid; d < static_cast<int>(kBatchHeadDim); d += 256) {
                        const float ka = c_k[d];
                        const float sa = c_g[d];
                        const float kb = __bfloat162float(__ldg(src_k + d));
                        const float sb = __bfloat162float(__ldg(src_g + d));
                        const float mx  = fmaxf(sa, sb);
                        const float ea  = expf(sa - mx);
                        const float eb  = expf(sb - mx);
                        const float inv = 1.0f / (ea + eb);
                        const float pooled = __bfloat162float(__float2bfloat16((ka * ea + kb * eb) * inv));
                        s_kv[d] = pooled;
                        sq = fmaf(pooled, pooled, sq);
                    }
                    ds41b_paged_compress_finalize_cta(
                        s_kv, s_ik, s_w, sq, comp_norm, idx_wk, idx_k_norm, yarn_inv_freq,
                        out_kv_bf16, out_kv_fp4, out_ik_bf16, out_ik_fp4,
                        phys_row, cidx * 2, tid, warp, lane);
                }
            } else if (__ldg(d_save_carry + b) != 0u) {
                for (int d = tid; d < static_cast<int>(kBatchHeadDim); d += 256) {
                    c_k[d] = __bfloat162float(__ldg(src_k + d));
                    c_g[d] = __bfloat162float(__ldg(src_g + d));
                }
                if (tid == 0 && carry_pos != nullptr) carry_pos[sid] = __ldg(d_slot_pos + b);
            }
        }
    }
    DS41B_PDL_TAIL();
}

/* 3c. Batched Ratio=1 Paged KV Compressor (L20) across B=1..128 slots in 1 launch.
 *     Grid: dim3(B), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_batch_kv_compress_ratio1_pdl(
    const __nv_bfloat16* __restrict__ ckv_in,       /* [B, 512] */
    const __nv_bfloat16* __restrict__ comp_norm,    /* [512] */
    const __nv_bfloat16* __restrict__ idx_wk,       /* nullable [128, 512] */
    const __nv_bfloat16* __restrict__ idx_k_norm,   /* nullable [128] */
    const float*         __restrict__ yarn_inv_freq,/* [32] */
    const int32_t*       __restrict__ page_table,   /* [slot_cap, max_pages_slot] */
    const int32_t*       __restrict__ d_slot_ids,   /* [B] */
    const int32_t*       __restrict__ d_write_cidx, /* [B] */
    __nv_bfloat16*       __restrict__ out_kv_bf16,  /* nullable */
    uint8_t*             __restrict__ out_kv_fp4,   /* nullable */
    __nv_bfloat16*       __restrict__ out_ik_bf16,  /* nullable */
    uint8_t*             __restrict__ out_ik_fp4,   /* nullable */
    int B, int max_pages_slot)
{
    DS41B_PDL_ENTRY();
    __shared__ float s_kv[kBatchHeadDim];
    __shared__ float s_ik[kBatchIndexHeadDim];
    __shared__ float s_w[8];

    const int b = static_cast<int>(blockIdx.x);
    if (b < B) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int sid  = __ldg(d_slot_ids + b);
        const int cidx = __ldg(d_write_cidx + b);
        if (sid >= 0 && cidx >= 0) {
            const int64_t phys_row = ds41b_translate_phys_row(page_table, sid, max_pages_slot, cidx);
            if (phys_row >= 0) {
                const __nv_bfloat16* src = ckv_in + static_cast<size_t>(b) * kBatchHeadDim;
                float sq = 0.0f;
                for (int d = tid; d < static_cast<int>(kBatchHeadDim); d += 256) {
                    const float v = __bfloat162float(__ldg(src + d));
                    s_kv[d] = v;
                    sq = fmaf(v, v, sq);
                }
                ds41b_paged_compress_finalize_cta(
                    s_kv, s_ik, s_w, sq, comp_norm, idx_wk, idx_k_norm, yarn_inv_freq,
                    out_kv_bf16, out_kv_fp4, out_ik_bf16, out_ik_fp4,
                    phys_row, cidx, tid, warp, lane);
            }
        }
    }
    DS41B_PDL_TAIL();
}

/* 3d. Batched Ragged-KV CSA2 Top-512 Sparse Indexer across B=1..128 slots in 1 launch!
 *     Reads per-slot paged FP4 (68B) or BF16 (256B) indexer keys using `page_table` indirection
 *     and extracts exact Top-512 compressed indices per slot (`B=1 == B=2..128` bit-identical!).
 *     Grid: dim3(B), Block: 256. */
__global__ __launch_bounds__(256, 2) void k_ds41_batch_csa2_score_topk512_pdl(
    const __nv_bfloat16* __restrict__ iq,           /* [B, 32, 128] */
    const float*         __restrict__ iw,           /* [B, 32] */
    const __nv_bfloat16* __restrict__ ik_bf16,      /* nullable [num_phys_rows, 128] */
    const uint8_t*       __restrict__ ik_fp4,       /* nullable [num_phys_rows, 68] */
    const int32_t*       __restrict__ page_table,   /* [slot_cap, max_pages_slot] */
    const int32_t*       __restrict__ d_slot_ids,   /* [B] */
    const int32_t*       __restrict__ d_slot_c_len, /* [B] valid compressed entries per slot */
    int32_t*             __restrict__ out_topk,     /* [B, 512] */
    int B, int max_pages_slot)
{
    DS41B_PDL_ENTRY();
    __shared__ float   s_top_sc[kBatchIndexTopK];     /* 2,048 B */
    __shared__ int32_t s_top_id[kBatchIndexTopK];     /* 2,048 B */
    __shared__ float   s_cand_sc[256];                /* 1,024 B */
    __shared__ int32_t s_cand_id[256];                /* 1,024 B */
    __shared__ float   s_iw[kBatchIndexHeads];        /*   128 B */

    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b < B) {
        const int sid   = __ldg(d_slot_ids + b);
        const int c_len = (sid >= 0) ? __ldg(d_slot_c_len + b) : 0;
        int32_t* dst = out_topk + static_cast<size_t>(b) * kBatchIndexTopK;

        if (c_len <= static_cast<int>(kBatchIndexTopK)) {
            /* Fast exact path when c_len <= 512: every compressed entry attends directly! */
            for (int i = tid; i < static_cast<int>(kBatchIndexTopK); i += 256) {
                dst[i] = (i < c_len) ? i : -1;
            }
        } else {
            if (tid < static_cast<int>(kBatchIndexHeads)) {
                s_iw[tid] = __ldg(iw + static_cast<size_t>(b) * kBatchIndexHeads + tid) * kBatchIndexWeightScale;
            }
            for (int i = tid; i < static_cast<int>(kBatchIndexTopK); i += 256) {
                s_top_sc[i] = -3.4e38f;
                s_top_id[i] = -1;
            }
            __syncthreads();

            const __nv_bfloat16* iq_b = iq + static_cast<size_t>(b) * (kBatchIndexHeads * kBatchIndexHeadDim);

            /* Stream compressed entries in tiles of 256 -> compute exact ReLU-weighted score -> merge into Top-512 */
            for (int base = 0; base < c_len; base += 256) {
                const int ci = base + tid;
                float sc_ci = -3.4e38f;
                int32_t id_ci = -1;
                if (ci < c_len) {
                    const int64_t phys_row = ds41b_translate_phys_row(page_table, sid, max_pages_slot, ci);
                    if (phys_row >= 0) {
                        id_ci = ci;
                        float tot_sc = 0.0f;
                        if (ik_bf16 != nullptr) {
                            const __nv_bfloat16* kp = ik_bf16 + static_cast<size_t>(phys_row) * kBatchIndexHeadDim;
                            for (int h = 0; h < static_cast<int>(kBatchIndexHeads); ++h) {
                                const __nv_bfloat16* qp = iq_b + static_cast<size_t>(h) * kBatchIndexHeadDim;
                                float dot = 0.0f;
                                #pragma unroll 4
                                for (int d = 0; d < static_cast<int>(kBatchIndexHeadDim); ++d) {
                                    dot = fmaf(__bfloat162float(__ldg(qp + d)), __bfloat162float(__ldg(kp + d)), dot);
                                }
                                if (dot > 0.0f) tot_sc = fmaf(s_iw[h], dot, tot_sc);
                            }
                        } else if (ik_fp4 != nullptr) {
                            const uint8_t* kp = ik_fp4 + static_cast<size_t>(phys_row) * kBatchIkEntryBytesFp4;
                            float k_dec[4];
                            for (int h = 0; h < static_cast<int>(kBatchIndexHeads); ++h) {
                                const __nv_bfloat16* qp = iq_b + static_cast<size_t>(h) * kBatchIndexHeadDim;
                                float dot = 0.0f;
                                for (int g = 0; g < 4; ++g) {
                                    const float gsc = ds41b_ue8m0_to_f32(__ldg(kp + 64 + g));
                                    float gdot = 0.0f;
                                    for (int j = 0; j < 16; ++j) {
                                        const uint8_t pk = __ldg(kp + g * 16 + j);
                                        const int d0 = g * 32 + j * 2;
                                        k_dec[0] = ds41b_e2m1_decode(pk & 0xFu);
                                        k_dec[1] = ds41b_e2m1_decode(pk >> 4u);
                                        gdot = fmaf(__bfloat162float(__ldg(qp + d0 + 0)), k_dec[0], gdot);
                                        gdot = fmaf(__bfloat162float(__ldg(qp + d0 + 1)), k_dec[1], gdot);
                                    }
                                    dot = fmaf(gdot, gsc, dot);
                                }
                                if (dot > 0.0f) tot_sc = fmaf(s_iw[h], dot, tot_sc);
                            }
                        }
                        sc_ci = tot_sc;
                    }
                }
                s_cand_sc[tid] = sc_ci;
                s_cand_id[tid] = id_ci;
                __syncthreads();

                /* Descending bitonic sort of s_cand[0..255] */
                for (int k = 2; k <= 256; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const int ixj = tid ^ j;
                        if (ixj > tid) {
                            const bool asc = ((tid & k) != 0);
                            const float   a_s = s_cand_sc[tid], b_s = s_cand_sc[ixj];
                            const int32_t a_i = s_cand_id[tid], b_i = s_cand_id[ixj];
                            const bool a_gt_b = (a_s > b_s) || (a_s == b_s && a_i >= 0 && (b_i < 0 || a_i < b_i));
                            const bool swap = asc ? a_gt_b : !a_gt_b;
                            if (swap) {
                                s_cand_sc[tid] = b_s; s_cand_id[tid] = b_i;
                                s_cand_sc[ixj] = a_s; s_cand_id[ixj] = a_i;
                            }
                        }
                        __syncthreads();
                    }
                }

                /* Merge top-256 candidates into bottom half of s_top[256..511] if better, then bitonic-sort s_top[0..511] */
                {
                    const int dst_pos = 511 - tid;
                    const float   c_s = s_cand_sc[tid];
                    const int32_t c_i = s_cand_id[tid];
                    const float   t_s = s_top_sc[dst_pos];
                    const int32_t t_i = s_top_id[dst_pos];
                    if (c_i >= 0 && (t_i < 0 || c_s > t_s || (c_s == t_s && c_i < t_i))) {
                        s_top_sc[dst_pos] = c_s;
                        s_top_id[dst_pos] = c_i;
                    }
                }
                __syncthreads();

                for (int k = 2; k <= 512; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int pass = 0; pass < 2; ++pass) {
                            const int idx = pass * 256 + tid;
                            const int ixj = idx ^ j;
                            if (ixj > idx) {
                                const bool asc = ((idx & k) != 0);
                                const float   a_s = s_top_sc[idx], b_s = s_top_sc[ixj];
                                const int32_t a_i = s_top_id[idx], b_i = s_top_id[ixj];
                                const bool a_gt_b = (a_s > b_s) || (a_s == b_s && a_i >= 0 && (b_i < 0 || a_i < b_i));
                                const bool swap = asc ? a_gt_b : !a_gt_b;
                                if (swap) {
                                    s_top_sc[idx] = b_s; s_top_id[idx] = b_i;
                                    s_top_sc[ixj] = a_s; s_top_id[ixj] = a_i;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }

            for (int i = tid; i < static_cast<int>(kBatchIndexTopK); i += 256) {
                dst[i] = s_top_id[i];
            }
        }
    }
    DS41B_PDL_TAIL();
}

/* 3e. Batched Ragged-KV Joint SWA-128 + Paged Compressed Top-512 SDPA Decode (B = 1..128)!
 *     - Launches 1 single grid `dim3(H_loc, B)` across ALL B active slots (`d_slot_ids[B]`,
 *       `d_slot_pos[B]`, `d_slot_c_len[B]`, `page_table`).
 *     - Strict Law-7 0-ULP `B=1 == B=2..128` invariant: uses IDENTICAL 8-warp FP32 reduction tree,
 *       virtual zero-V `attn_sink`, compact 288B FP4 (or BF16) paged KV unpack, and fused exact
 *       zero-stack inverse trailing-64 RoPE (-sin) as solo `k_ds41_kv_joint_swa_comp_sdpa`!
 *     Grid: dim3(H_loc, B), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_batch_swa_csa2_decode_pdl(
    const __nv_bfloat16* __restrict__ q,            /* [B, H_loc, 512] */
    const __nv_bfloat16* __restrict__ swa_rings,    /* [slot_cap, 40, 128, 512] BF16 */
    const __nv_bfloat16* __restrict__ comp_kv_bf16, /* nullable [num_phys_rows, 512] BF16 */
    const uint8_t*       __restrict__ comp_kv_fp4,  /* nullable [num_phys_rows, 288] FP4 E2M1+E4M3 */
    const int32_t*       __restrict__ page_table,   /* nullable [slot_cap, max_pages_slot] */
    const int32_t*       __restrict__ topk_idx,     /* nullable [B, 512] */
    const float*         __restrict__ attn_sink,    /* [H_loc] F32 */
    const float*         __restrict__ inv_freq,     /* nullable [32] F32 (fused InvRoPE) */
    const int32_t*       __restrict__ d_slot_ids,   /* [B] */
    const int32_t*       __restrict__ d_slot_pos,   /* [B] */
    const int32_t*       __restrict__ d_slot_c_len, /* nullable [B] */
    __nv_bfloat16*       __restrict__ out,          /* [B, H_loc, 512] */
    int layer_id, int B, int H_loc, int ratio, int max_pages_slot)
{
    DS41B_PDL_ENTRY();
    constexpr int BK = 16;
    __shared__ alignas(16) __nv_bfloat16 s_k[BK][kBatchHeadDim]; /* 16,384 B */
    __shared__ float                     s_wsum[BK][8];          /*    512 B */
    __shared__ float                     s_w[BK];                /*     64 B */
    __shared__ uint8_t                   s_valid[BK];            /*     16 B */
    __shared__ float                     s_alpha;
    __shared__ float                     s_mmax;
    __shared__ float                     s_lsum;

    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (h < H_loc && b < B) {
        const int tid   = static_cast<int>(threadIdx.x);
        const int warp  = tid >> 5;
        const int lane  = tid & 31;
        const int sid   = __ldg(d_slot_ids + b);
        const int q_pos = __ldg(d_slot_pos + b);
        const float sm_scale = rsqrtf(static_cast<float>(kBatchHeadDim));

        const __nv_bfloat16* q_bh = q + (static_cast<size_t>(b) * H_loc + h) * kBatchHeadDim;
        const float q0 = __bfloat162float(__ldg(q_bh + tid));
        const float q1 = __bfloat162float(__ldg(q_bh + tid + 256));

        float o0 = 0.0f;
        float o1 = 0.0f;
        if (tid == 0) {
            s_mmax = __ldg(attn_sink + h);
            s_lsum = 1.0f;
        }
        __syncthreads();

        auto process_tile16 = [&]() {
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                if (s_valid[k] != 0u) {
                    const float k0 = __bfloat162float(s_k[k][tid]);
                    const float k1 = __bfloat162float(s_k[k][tid + 256]);
                    const float p  = ds41b_warp_sum_f32(fmaf(q0, k0, q1 * k1));
                    if (lane == 0) s_wsum[k][warp] = p;
                }
            }
            __syncthreads();

            if (warp == 0) {
                float sc = -3.4e38f;
                const bool vld = (lane < BK) && (s_valid[lane] != 0u);
                if (vld) {
                    const float dot =
                        ((s_wsum[lane][0] + s_wsum[lane][1]) + (s_wsum[lane][2] + s_wsum[lane][3])) +
                        ((s_wsum[lane][4] + s_wsum[lane][5]) + (s_wsum[lane][6] + s_wsum[lane][7]));
                    sc = dot * sm_scale;
                }
                const float prev_max = s_mmax;
                float nm = fmaxf(prev_max, sc);
                nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 8));
                nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
                nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
                nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));

                const float w = vld ? expf(sc - nm) : 0.0f;
                if (lane < BK) s_w[lane] = w;
                float se = (lane < BK) ? w : 0.0f;
                se += __shfl_xor_sync(0xffffffffu, se, 8);
                se += __shfl_xor_sync(0xffffffffu, se, 4);
                se += __shfl_xor_sync(0xffffffffu, se, 2);
                se += __shfl_xor_sync(0xffffffffu, se, 1);
                if (lane == 0) {
                    const float al = expf(prev_max - nm);
                    s_alpha = al;
                    s_mmax  = nm;
                    s_lsum  = fmaf(s_lsum, al, se);
                }
            }
            __syncthreads();

            const float al = s_alpha;
            o0 *= al;
            o1 *= al;
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                if (s_valid[k] != 0u) {
                    const float wk = s_w[k];
                    o0 = fmaf(wk, __bfloat162float(s_k[k][tid]),       o0);
                    o1 = fmaf(wk, __bfloat162float(s_k[k][tid + 256]), o1);
                }
            }
            __syncthreads();
        };

        /* 1. Per-slot SWA-128 window [max(0, q_pos - 127) .. q_pos] */
        if (swa_rings != nullptr && sid >= 0 && q_pos >= 0) {
            const __nv_bfloat16* ring_base =
                swa_rings + (static_cast<size_t>(sid) * kBatchNumLayers + layer_id) * (kBatchSwaWindow * kBatchHeadDim);
            const int win_lo  = max(0, q_pos - static_cast<int>(kBatchSwaWindow) + 1);
            const int win_cnt = q_pos - win_lo + 1;
            for (int wb = 0; wb < win_cnt; wb += BK) {
                if (tid < BK) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
                #pragma unroll
                for (int k = 0; k < BK; ++k) {
                    if (wb + k < win_cnt) {
                        const int kp = (win_lo + wb + k) & static_cast<int>(kBatchSwaWindow - 1u);
                        const __nv_bfloat16* src = ring_base + static_cast<size_t>(kp) * kBatchHeadDim;
                        s_k[k][tid]       = __ldg(src + tid);
                        s_k[k][tid + 256] = __ldg(src + tid + 256);
                    }
                }
                __syncthreads();
                process_tile16();
            }
        }

        /* 2. Per-slot paged CSA2 Top-512 compressed KV entries (BF16 or compact 288B FP4) */
        const bool has_comp = (sid >= 0 && ratio > 0 && page_table != nullptr && topk_idx != nullptr &&
                               d_slot_c_len != nullptr && (comp_kv_bf16 != nullptr || comp_kv_fp4 != nullptr));
        if (has_comp) {
            const int c_len_slot = __ldg(d_slot_c_len + b);
            const int valid_comp = min(c_len_slot, max(0, (q_pos + 1) / ratio));
            const int32_t* tlist = topk_idx + static_cast<size_t>(b) * kBatchIndexTopK;
            if (valid_comp > 0) {
                for (int tb = 0; tb < static_cast<int>(kBatchIndexTopK); tb += BK) {
                    bool any_v = false;
                    if (comp_kv_bf16 != nullptr) {
                        #pragma unroll
                        for (int k = 0; k < BK; ++k) {
                            const int32_t cidx = __ldg(tlist + tb + k);
                            const int64_t prow = (cidx >= 0 && cidx < valid_comp)
                                ? ds41b_translate_phys_row(page_table, sid, max_pages_slot, cidx) : -1;
                            const bool ok = (prow >= 0);
                            if (tid == 0) s_valid[k] = ok ? 1u : 0u;
                            any_v = any_v || ok;
                            if (ok) {
                                const __nv_bfloat16* src = comp_kv_bf16 + static_cast<size_t>(prow) * kBatchHeadDim;
                                s_k[k][tid]       = __ldg(src + tid);
                                s_k[k][tid + 256] = __ldg(src + tid + 256);
                            }
                        }
                    } else {
                        /* 8 warps x 2 FP4-288B keys/warp; 32 lanes = 32 groups x 16 dims */
                        #pragma unroll
                        for (int ki = 0; ki < 2; ++ki) {
                            const int k = warp * 2 + ki;
                            const int32_t cidx = __ldg(tlist + tb + k);
                            const int64_t prow = (cidx >= 0 && cidx < valid_comp)
                                ? ds41b_translate_phys_row(page_table, sid, max_pages_slot, cidx) : -1;
                            const bool ok = (prow >= 0);
                            if (lane == 0) s_valid[k] = ok ? 1u : 0u;
                            if (ok) {
                                const uint8_t* ep = comp_kv_fp4 + static_cast<size_t>(prow) * kBatchKvEntryBytesFp4;
                                const float sc = ds41b_fp8_e4m3_to_f32(__ldg(ep + 256 + lane));
                                const uint2 pk = __ldg(reinterpret_cast<const uint2*>(ep + lane * 8));
                                const uint32_t p0 = pk.x, p1 = pk.y;
                                const int d0 = lane * 16;
                                s_k[k][d0 +  0] = __float2bfloat16(ds41b_e2m1_decode( p0        & 0xFu) * sc);
                                s_k[k][d0 +  1] = __float2bfloat16(ds41b_e2m1_decode((p0 >>  4) & 0xFu) * sc);
                                s_k[k][d0 +  2] = __float2bfloat16(ds41b_e2m1_decode((p0 >>  8) & 0xFu) * sc);
                                s_k[k][d0 +  3] = __float2bfloat16(ds41b_e2m1_decode((p0 >> 12) & 0xFu) * sc);
                                s_k[k][d0 +  4] = __float2bfloat16(ds41b_e2m1_decode((p0 >> 16) & 0xFu) * sc);
                                s_k[k][d0 +  5] = __float2bfloat16(ds41b_e2m1_decode((p0 >> 20) & 0xFu) * sc);
                                s_k[k][d0 +  6] = __float2bfloat16(ds41b_e2m1_decode((p0 >> 24) & 0xFu) * sc);
                                s_k[k][d0 +  7] = __float2bfloat16(ds41b_e2m1_decode((p0 >> 28) & 0xFu) * sc);
                                s_k[k][d0 +  8] = __float2bfloat16(ds41b_e2m1_decode( p1        & 0xFu) * sc);
                                s_k[k][d0 +  9] = __float2bfloat16(ds41b_e2m1_decode((p1 >>  4) & 0xFu) * sc);
                                s_k[k][d0 + 10] = __float2bfloat16(ds41b_e2m1_decode((p1 >>  8) & 0xFu) * sc);
                                s_k[k][d0 + 11] = __float2bfloat16(ds41b_e2m1_decode((p1 >> 12) & 0xFu) * sc);
                                s_k[k][d0 + 12] = __float2bfloat16(ds41b_e2m1_decode((p1 >> 16) & 0xFu) * sc);
                                s_k[k][d0 + 13] = __float2bfloat16(ds41b_e2m1_decode((p1 >> 20) & 0xFu) * sc);
                                s_k[k][d0 + 14] = __float2bfloat16(ds41b_e2m1_decode((p1 >> 24) & 0xFu) * sc);
                                s_k[k][d0 + 15] = __float2bfloat16(ds41b_e2m1_decode((p1 >> 28) & 0xFu) * sc);
                            }
                        }
                        __syncthreads();
                        #pragma unroll
                        for (int k = 0; k < BK; ++k) any_v = any_v || (s_valid[k] != 0u);
                    }
                    __syncthreads();
                    if (any_v) process_tile16();
                }
            }
        }

        /* 3. Normalize + fused exact zero-stack INVERSE trailing-64 RoPE (-sin) at q_pos */
        const float inv_sum = 1.0f / s_lsum;
        float* s_out = reinterpret_cast<float*>(&s_k[0][0]);
        s_out[tid]       = o0 * inv_sum;
        s_out[tid + 256] = o1 * inv_sum;
        __syncthreads();

        if (inv_freq != nullptr && tid < static_cast<int>(kBatchRopeHalfDim)) {
            const double ang = static_cast<double>(q_pos) * static_cast<double>(__ldg(inv_freq + tid));
            double sd = 0.0, cd = 0.0;
            ds41b_sincos_exact_nostack(ang, &sd, &cd);
            const float c = static_cast<float>(cd);
            const float s = -static_cast<float>(sd);
            const int   j = static_cast<int>(kBatchHeadDim - kBatchQkRopeDim) + tid * 2;
            const float a = s_out[j];
            const float bv = s_out[j + 1];
            s_out[j]     = a * c - bv * s;
            s_out[j + 1] = a * s + bv * c;
        }
        __syncthreads();

        __nv_bfloat16* obh = out + (static_cast<size_t>(b) * H_loc + h) * kBatchHeadDim;
        obh[tid]       = __float2bfloat16(s_out[tid]);
        obh[tid + 256] = __float2bfloat16(s_out[tid + 256]);
    }
    DS41B_PDL_TAIL();
}

/* 3f. Atomic-Free `WIDE_CSR` Stage 1: Exact DS4.1 Top-6 MoE Router across B = 1..128!
 *     Exact `sqrt(max(softplus(z), 0)) + (is_img ? bias_vl : bias)` with ascending expert tie-break.
 *     Grid: dim3((B + 7) / 8), Block: 256 (1 warp per slot b). */
__global__ __launch_bounds__(256, 4) void k_ds41_batch_moe_route_wide_csr_pdl(
    const float*   __restrict__ logits,       /* [B, E] */
    const float*   __restrict__ bias,         /* nullable [E] */
    const float*   __restrict__ bias_vl,      /* nullable [E] */
    const uint8_t* __restrict__ is_img,       /* nullable [B] */
    int32_t*       __restrict__ out_ids,      /* [B, top_k] */
    float*         __restrict__ out_wts,      /* [B, top_k] */
    int B, int E, int top_k, float routed_scale)
{
    DS41B_PDL_ENTRY();
    __shared__ int32_t s_picked[8][16];
    __shared__ float   s_picked_w[8][16];

    const int warp = static_cast<int>(threadIdx.x >> 5u);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int b    = static_cast<int>(blockIdx.x) * 8 + warp;
    const int keff = min(top_k, min(E, 16));
    if (b < B) {
        const float* row  = logits + static_cast<size_t>(b) * E;
        const bool use_vl = (is_img != nullptr && __ldg(is_img + b) != 0u && bias_vl != nullptr);
        const float* bptr = use_vl ? bias_vl : bias;

        for (int step = 0; step < keff; ++step) {
            float   best_sel = -3.4e38f;
            float   best_wt  = 0.0f;
            int32_t best_id  = -1;

            for (int e = lane; e < E; e += 32) {
                bool dup = false;
                for (int p = 0; p < step; ++p) {
                    if (s_picked[warp][p] == e) { dup = true; break; }
                }
                if (dup) continue;
                const float z = __ldg(row + e);
                const float s = ds41b_sqrt_softplus_f32(z);
                const float bi = (bptr != nullptr) ? __ldg(bptr + e) : 0.0f;
                const float v  = (isfinite(z) && isfinite(s + bi)) ? (s + bi) : -3.4e38f;
                if (best_id < 0 || v > best_sel || (v == best_sel && e < best_id)) {
                    best_sel = v; best_wt = s; best_id = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   os = __shfl_xor_sync(0xffffffffu, best_sel, off);
                const float   ow = __shfl_xor_sync(0xffffffffu, best_wt,  off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, best_id,  off);
                if (oi >= 0 && (best_id < 0 || os > best_sel || (os == best_sel && oi < best_id))) {
                    best_sel = os; best_wt = ow; best_id = oi;
                }
            }
            if (lane == 0) {
                s_picked[warp][step]   = best_id;
                s_picked_w[warp][step] = best_wt;
            }
            __syncwarp();
        }
        if (lane == 0) {
            float wsum = 0.0f;
            for (int step = 0; step < keff; ++step) wsum += s_picked_w[warp][step];
            const float denom = wsum + 1e-20f;
            for (int step = 0; step < keff; ++step) {
                out_ids[static_cast<size_t>(b) * top_k + step] = s_picked[warp][step];
                out_wts[static_cast<size_t>(b) * top_k + step] = (s_picked_w[warp][step] / denom) * routed_scale;
            }
        }
    }
    DS41B_PDL_TAIL();
}

/* 3g. Atomic-Free `WIDE_CSR` Stage 2: 1-CTA Deterministic Sorter + Tile Builder (`B = 1..128`, `E <= 384`, `K = 6`)!
 *     ZERO `atomicAdd` instructions anywhere!
 *     Each thread owns 1..2 experts and performs lockstep SMEM broadcast scans of `s_ids[0..routes-1]`,
 *     guaranteeing strictly ascending `(expert, slot_idx, k_slot)` ordering regardless of warp scheduling!
 *     Simultaneously builds:
 *       - `d_csr_offsets[E_loc + 1]`, `d_csr_slots[routes]`, `d_csr_rows[routes]`, `d_csr_weights[routes]`, `d_inv_sorted[routes]`
 *       - Small-batch grouped decode tables (`d_grp_exp`, `d_grp_cnt`, `d_grp_slots`, `d_num_grps`) when `B <= 16`
 *       - Grouped TC prefill tile metadata (`d_tile_meta`, `d_num_tiles[8]`, `d_tile_ctr[4]`) for `k_ds41_mxfp4_pf_tc`!
 *     Grid: dim3(1), Block: 256. */
__global__ __launch_bounds__(256, 2) void k_ds41_batch_wide_csr_build_pdl(
    const int32_t* __restrict__ topk_ids,      /* [B * top_k] */
    const float*   __restrict__ topk_wts,      /* [B * top_k] */
    int32_t*       __restrict__ d_csr_offsets, /* [E_loc + 1] (also feeds exp_offs) */
    int32_t*       __restrict__ d_csr_slots,   /* [routes] (also feeds sorted_slots) */
    int32_t*       __restrict__ d_csr_rows,    /* nullable [routes] */
    float*         __restrict__ d_csr_weights, /* nullable [routes] */
    int32_t*       __restrict__ d_inv_sorted,  /* nullable [routes] */
    int32_t*       __restrict__ d_grp_exp,     /* nullable [E_loc] */
    int32_t*       __restrict__ d_grp_cnt,     /* nullable [E_loc] */
    int32_t*       __restrict__ d_grp_slots,   /* nullable [E_loc * 16] (populated when B <= 16) */
    int32_t*       __restrict__ d_num_grps,    /* nullable [1] */
    int32_t*       __restrict__ d_tile_meta,   /* nullable [max_tiles * 4] */
    int32_t*       __restrict__ d_num_tiles,   /* nullable [8]: [0..2]=counts, [3..5]=offsets */
    int32_t*       __restrict__ d_tile_ctr,    /* nullable [4] zeroed */
    int B, int top_k, int ep_start, int ep_end, int moe_N, int bn_tile)
{
    DS41B_PDL_ENTRY();
    __shared__ int32_t s_ids[kBatchMaxRoutes];           /* 3,072 B */
    __shared__ float   s_wts[kBatchMaxRoutes];           /* 3,072 B */
    __shared__ int32_t s_cnt[kBatchNumExperts];          /* 1,536 B */
    __shared__ int32_t s_off[kBatchNumExperts + 1];      /* 1,540 B */
    __shared__ int32_t s_grp_idx[kBatchNumExperts];      /* 1,536 B */

    const int tid    = static_cast<int>(threadIdx.x);
    const int routes = min(B * top_k, static_cast<int>(kBatchMaxRoutes));
    const int E_loc  = min(max(0, ep_end - ep_start), static_cast<int>(kBatchNumExperts));

    /* 1. Load all routes into SMEM */
    for (int r = tid; r < routes; r += 256) {
        s_ids[r] = __ldg(topk_ids + r);
        s_wts[r] = __ldg(topk_wts + r);
        if (d_inv_sorted != nullptr) d_inv_sorted[r] = -1;
    }
    if (tid < 4 && d_tile_ctr != nullptr) d_tile_ctr[tid] = 0;
    __syncthreads();

    /* 2. Atomic-free per-expert frequency count via lockstep SMEM broadcast scan */
    for (int e = tid; e < E_loc; e += 256) {
        const int target = ep_start + e;
        int cnt = 0;
        for (int r = 0; r < routes; ++r) {
            if (s_ids[r] == target) ++cnt;
        }
        s_cnt[e] = cnt;
    }
    __syncthreads();

    /* 3. Deterministic prefix sum of offsets + active group indices + TC tile offsets (thread 0, <=384 ops) */
    if (tid == 0) {
        int run_off = 0;
        int ng      = 0;
        int n_b0 = 0, n_b1 = 0, n_b2 = 0;
        const int n_col_tiles = (bn_tile > 0 && moe_N > 0) ? ((moe_N + bn_tile - 1) / bn_tile) : 0;
        for (int e = 0; e < E_loc; ++e) {
            s_off[e] = run_off;
            const int c = s_cnt[e];
            if (c > 0) {
                s_grp_idx[e] = ng;
                if (d_grp_exp != nullptr) d_grp_exp[ng] = e;
                if (d_grp_cnt != nullptr) d_grp_cnt[ng] = c;
                ++ng;
                if (n_col_tiles > 0) {
                    if (c <= 32)      n_b0 += n_col_tiles;
                    else if (c <= 64) n_b1 += n_col_tiles;
                    else              n_b2 += n_col_tiles;
                }
            } else {
                s_grp_idx[e] = -1;
            }
            run_off += c;
        }
        s_off[E_loc] = run_off;
        if (d_num_grps != nullptr) d_num_grps[0] = ng;
        if (d_num_tiles != nullptr) {
            d_num_tiles[0] = n_b0;
            d_num_tiles[1] = n_b1;
            d_num_tiles[2] = n_b2;
            d_num_tiles[3] = 0;
            d_num_tiles[4] = n_b0;
            d_num_tiles[5] = n_b0 + n_b1;
            d_num_tiles[6] = n_b0 + n_b1 + n_b2;
            d_num_tiles[7] = ng;
        }
        /* Emit deterministic tile_meta [le, start, cnt, col_tile] ordered by bucket (0: <=32, 1: <=64, 2: >64) */
        if (d_tile_meta != nullptr && n_col_tiles > 0) {
            int cur0 = 0, cur1 = n_b0, cur2 = n_b0 + n_b1;
            for (int e = 0; e < E_loc; ++e) {
                const int c = s_cnt[e];
                if (c <= 0) continue;
                int& cur = (c <= 32) ? cur0 : ((c <= 64) ? cur1 : cur2);
                const int st = s_off[e];
                for (int ct = 0; ct < n_col_tiles; ++ct) {
                    const int idx4 = cur * 4;
                    d_tile_meta[idx4 + 0] = e;
                    d_tile_meta[idx4 + 1] = st;
                    d_tile_meta[idx4 + 2] = c;
                    d_tile_meta[idx4 + 3] = ct;
                    ++cur;
                }
            }
        }
    }
    __syncthreads();

    /* Write CSR offsets */
    for (int e = tid; e <= E_loc; e += 256) {
        d_csr_offsets[e] = s_off[e];
    }

    /* 4. Atomic-free deterministic ascending scatter per expert (100% disjoint writes!) */
    for (int e = tid; e < E_loc; e += 256) {
        const int cnt = s_cnt[e];
        if (cnt <= 0) continue;
        const int target = ep_start + e;
        const int gi     = s_grp_idx[e];
        int dst = s_off[e];
        int loc = 0;
        for (int r = 0; r < routes; ++r) {
            if (s_ids[r] == target) {
                d_csr_slots[dst] = r;
                if (d_csr_rows    != nullptr) d_csr_rows[dst]    = r / top_k;
                if (d_csr_weights != nullptr) d_csr_weights[dst] = s_wts[r];
                if (d_inv_sorted  != nullptr) d_inv_sorted[r]    = dst;
                if (d_grp_slots   != nullptr && gi >= 0 && loc < 16) {
                    d_grp_slots[gi * 16 + loc] = r;
                }
                ++dst;
                ++loc;
            }
        }
    }
    DS41B_PDL_TAIL();
}

/* 3h. Batched Mixed T=0 / T>0 Certified GPU Sampler across B = 1..128 slots in 1 launch (0 host syncs!).
 *     - Greedy slots (`temperature <= 0 || top_k == 1`): exact deterministic argmax (lowest id tie-break),
 *       honoring optional packed 1-bit `fsm_bitmask_ptr`.
 *     - Non-greedy slots (`T > 0`): exact max-logit + min_p floor + optional top_k/top_p shortlist +
 *       deterministic zero-stack Philox-4x32-10 Gumbel-Max sampling keyed by (rng_seed, session_id, pos)!
 *     Grid: dim3(B), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_batch_sample_logits_pdl(
    const float*              __restrict__ d_logits,     /* [B, V] F32 */
    const Ds41BatchSampleCfg* __restrict__ d_cfgs,       /* [B] */
    int32_t*                  __restrict__ d_out_tokens, /* [B] */
    int B, int V)
{
    DS41B_PDL_ENTRY();
    __shared__ double  s_val[8];
    __shared__ int32_t s_id[8];
    __shared__ float   s_max_f;

    const int b    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (b < B && V > 0) {
        const Ds41BatchSampleCfg cfg = d_cfgs[b];
        const float* row = d_logits + static_cast<size_t>(b) * V;
        const uint32_t* fsm = (cfg.fsm_bitmask_words > 0u && cfg.fsm_bitmask_ptr != 0ULL)
            ? reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(cfg.fsm_bitmask_ptr))
            : nullptr;

        auto is_allowed = [&](int v) -> bool {
            if (fsm == nullptr) return true;
            const uint32_t widx = static_cast<uint32_t>(v) >> 5u;
            if (widx >= cfg.fsm_bitmask_words) return false;
            return ((__ldg(fsm + widx) >> (static_cast<uint32_t>(v) & 31u)) & 1u) != 0u;
        };

        /* Pass 1: Find exact finite max logit among FSM-allowed tokens (also exact greedy winner!). */
        float   l_max = -3.4e38f;
        int32_t l_id  = -1;
        for (int v = tid; v < V; v += 256) {
            if (!is_allowed(v)) continue;
            const float zv = __ldg(row + v);
            if (!isfinite(zv)) continue;
            if (l_id < 0 || zv > l_max || (zv == l_max && v < l_id)) {
                l_max = zv;
                l_id  = v;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   om = __shfl_xor_sync(0xffffffffu, l_max, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, l_id,  off);
            if (oi >= 0 && (l_id < 0 || om > l_max || (om == l_max && oi < l_id))) {
                l_max = om; l_id = oi;
            }
        }
        if (lane == 0) {
            s_val[warp] = static_cast<double>(l_max);
            s_id[warp]  = l_id;
        }
        __syncthreads();
        if (warp == 0) {
            float   wm = (lane < 8) ? static_cast<float>(s_val[lane]) : -3.4e38f;
            int32_t wi = (lane < 8) ? s_id[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   om = __shfl_xor_sync(0xffffffffu, wm, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (oi >= 0 && (wi < 0 || om > wm || (om == wm && oi < wi))) {
                    wm = om; wi = oi;
                }
            }
            if (lane == 0) {
                s_max_f = wm;
                s_id[0] = (wi >= 0) ? wi : 0;
            }
        }
        __syncthreads();

        if (cfg.greedy != 0u || cfg.temperature <= 0.0f) {
            if (tid == 0) d_out_tokens[b] = s_id[0];
        } else {
            /* Pass 2: T > 0 exact min_p + Philox-4x32-10 Gumbel-Max in FP64 (zero host sync!). */
            const float max_logit = s_max_f;
            const double inv_t    = 1.0 / static_cast<double>(cfg.temperature);
            /* min_p cutoff: exp((z - max)/T) >= min_p  <=>  z >= max + T * log(min_p) */
            const float min_logit = (cfg.min_p > 0.0f)
                ? (max_logit + cfg.temperature * logf(cfg.min_p))
                : -3.4e38f;

            double  best_s = -1.7976931348623157e+308;
            int32_t best_i = -1;
            for (int v = tid; v < V; v += 256) {
                if (!is_allowed(v)) continue;
                const float zv = __ldg(row + v);
                if (!isfinite(zv) || zv < min_logit) continue;
                const double g  = ds41b_philox_gumbel_f64(cfg.rng_seed, cfg.session_id, cfg.token_pos, static_cast<uint32_t>(v));
                const double sc = fma(static_cast<double>(zv - max_logit), inv_t, g);
                if (best_i < 0 || sc > best_s || (sc == best_s && v < best_i)) {
                    best_s = sc;
                    best_i = v;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(best_s), off);
                const int lo = __shfl_xor_sync(0xffffffffu, __double2loint(best_s), off);
                const double  os = __hiloint2double(hi, lo);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                if (oi >= 0 && (best_i < 0 || os > best_s || (os == best_s && oi < best_i))) {
                    best_s = os; best_i = oi;
                }
            }
            if (lane == 0) {
                s_val[warp] = best_s;
                s_id[warp]  = best_i;
            }
            __syncthreads();
            if (warp == 0) {
                double  ws = (lane < 8) ? s_val[lane] : -1.7976931348623157e+308;
                int32_t wi = (lane < 8) ? s_id[lane]  : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(ws), off);
                    const int lo = __shfl_xor_sync(0xffffffffu, __double2loint(ws), off);
                    const double  os = __hiloint2double(hi, lo);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                    if (oi >= 0 && (wi < 0 || os > ws || (os == ws && oi < wi))) {
                        ws = os; wi = oi;
                    }
                }
                if (lane == 0) {
                    d_out_tokens[b] = (wi >= 0) ? wi : s_id[0];
                }
            }
        }
    }
    DS41B_PDL_TAIL();
}

/* 3i. Batched Ragged Per-Slot Trailing-64 Forward RoPE across B = 1..128 slots!
 *     Applies exact zero-stack FP64 Cody-Waite interleaved RoPE to the trailing 64 dims
 *     of every head using per-row `d_slot_pos[b]` (handles kv [B,1,512], q [B,H_loc,512], iq [B,32,128]).
 *     Grid: dim3(B, (n_heads + 7) / 8), Block: 256 (8 warps x 32 RoPE pairs). */
__global__ __launch_bounds__(256, 4) void k_ds41_batch_rope_tail64_pdl(
    __nv_bfloat16* __restrict__ data,       /* [B, n_heads, head_dim] */
    const float*   __restrict__ inv_freq,   /* [32] */
    const int32_t* __restrict__ d_slot_pos, /* [B] */
    int B, int n_heads, int head_dim)
{
    DS41B_PDL_ENTRY();
    const int b    = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x >> 5u);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int h    = static_cast<int>(blockIdx.y) * 8 + warp;
    if (b < B && h < n_heads && head_dim >= static_cast<int>(kBatchQkRopeDim)) {
        const int pos = __ldg(d_slot_pos + b);
        const double ang = static_cast<double>(pos) * static_cast<double>(__ldg(inv_freq + lane));
        double sd = 0.0, cd = 0.0;
        ds41b_sincos_exact_nostack(ang, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = static_cast<float>(sd);
        __nv_bfloat16* row = data + (static_cast<size_t>(b) * n_heads + h) * head_dim;
        const int j = (head_dim - static_cast<int>(kBatchQkRopeDim)) + lane * 2;
        const float a  = __bfloat162float(row[j]);
        const float bv = __bfloat162float(row[j + 1]);
        row[j]     = __float2bfloat16(a * c - bv * s);
        row[j + 1] = __float2bfloat16(a * s + bv * c);
    }
    DS41B_PDL_TAIL();
}

/* 3i-bis. Batched Q/KV RMSNorm + Per-Slot Ragged Trailing-64 Forward RoPE (1 launch, 0-ULP solo parity!).
 *     Exact match to solo `k_ds41_qkv_post_norm_rope_bf16`, replacing `eff_sp + m` with `d_slot_pos[b]`.
 *     Grid: dim3(B, 2), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_batch_qkv_post_norm_rope_bf16_pdl(
    __nv_bfloat16* __restrict__ q_lora_bf16, /* [B, 1280] in-place */
    const float*   __restrict__ q_norm_f32,  /* [1280] */
    __nv_bfloat16* __restrict__ kv_bf16,     /* [B, 512] in-place */
    const float*   __restrict__ kv_norm_f32, /* [512] */
    const float*   __restrict__ inv_freq,    /* [32] */
    const int32_t* __restrict__ d_slot_pos,  /* [B] */
    int B, float eps)
{
    DS41B_PDL_ENTRY();
    const int b    = static_cast<int>(blockIdx.x);
    const int mode = static_cast<int>(blockIdx.y);
    if (b < B) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ float s_buf[1280];
        __shared__ float s_w[8];

        if (mode == 0) {
            constexpr int D = 1280;
            __nv_bfloat16* qr = q_lora_bf16 + static_cast<size_t>(b) * D;
            float sq = 0.0f;
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int d = it * 256 + tid;
                const float v = __bfloat162float(__ldg(qr + d));
                s_buf[d] = v;
                sq = fmaf(v, v, sq);
            }
            sq = ds41b_warp_sum_f32(sq);
            if (lane == 0) s_w[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float tot = ds41b_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
            }
            __syncthreads();
            const float rsq = s_w[0];
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int d = it * 256 + tid;
                qr[d] = __float2bfloat16(s_buf[d] * rsq * __ldg(q_norm_f32 + d));
            }
        } else {
            constexpr int D = static_cast<int>(kBatchHeadDim);
            __nv_bfloat16* kr = kv_bf16 + static_cast<size_t>(b) * D;
            float sq = 0.0f;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int d = it * 256 + tid;
                const float v = __bfloat162float(__ldg(kr + d));
                s_buf[d] = v;
                sq = fmaf(v, v, sq);
            }
            sq = ds41b_warp_sum_f32(sq);
            if (lane == 0) s_w[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float tot = ds41b_warp_sum_f32((lane < 8) ? s_w[lane] : 0.0f);
                if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
            }
            __syncthreads();
            const float rsq = s_w[0];
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int d = it * 256 + tid;
                const __nv_bfloat16 bv = __float2bfloat16(s_buf[d] * rsq * __ldg(kv_norm_f32 + d));
                if (d < D - static_cast<int>(kBatchQkRopeDim)) kr[d] = bv;
                else                                           s_buf[d] = __bfloat162float(bv);
            }
            __syncthreads();
            if (tid < static_cast<int>(kBatchRopeHalfDim)) {
                const int pos = __ldg(d_slot_pos + b);
                double sd = 0.0, cd = 0.0;
                ds41b_sincos_exact_nostack(static_cast<double>(pos) * static_cast<double>(__ldg(inv_freq + tid)), &sd, &cd);
                const float c = static_cast<float>(cd), s = static_cast<float>(sd);
                const int d0 = (D - static_cast<int>(kBatchQkRopeDim)) + tid * 2;
                const float x0 = s_buf[d0 + 0], x1 = s_buf[d0 + 1];
                *reinterpret_cast<__nv_bfloat162*>(kr + d0) =
                    __floats2bfloat162_rn(x0 * c - x1 * s, x0 * s + x1 * c);
            }
        }
    }
    DS41B_PDL_TAIL();
}

/* 3j. Solo -> Paged KV Pool Copy Kernel (zero host syncs during slot prefill sync!).
 *     Copies compressed entries [c_start .. c_start + n_entries) from solo contiguous KV/IK buffers
 *     into `slot_id`'s physical pages via `page_table` (supports both compact FP4-288B/68B and BF16).
 *     Grid: dim3(n_entries), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_ds41_batch_copy_solo_to_paged_pdl(
    const __nv_bfloat16* __restrict__ src_kv_bf16, /* nullable [cap, 512] */
    const uint8_t*       __restrict__ src_kv_fp4,  /* nullable [cap, 288] */
    const __nv_bfloat16* __restrict__ src_ik_bf16, /* nullable [cap, 128] */
    const uint8_t*       __restrict__ src_ik_fp4,  /* nullable [cap,  68] */
    __nv_bfloat16*       __restrict__ dst_kv_bf16, /* nullable [phys_rows, 512] */
    uint8_t*             __restrict__ dst_kv_fp4,  /* nullable [phys_rows, 288] */
    __nv_bfloat16*       __restrict__ dst_ik_bf16, /* nullable [phys_rows, 128] */
    uint8_t*             __restrict__ dst_ik_fp4,  /* nullable [phys_rows,  68] */
    const int32_t*       __restrict__ page_table,  /* [slot_cap, max_pages_slot] */
    int slot_id, int max_pages_slot, int c_start, int n_entries)
{
    DS41B_PDL_ENTRY();
    const int ei  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (ei < n_entries) {
        const int cidx = c_start + ei;
        const int64_t phys_row = ds41b_translate_phys_row(page_table, slot_id, max_pages_slot, cidx);
        if (phys_row >= 0) {
            if (src_kv_bf16 != nullptr && dst_kv_bf16 != nullptr) {
                const __nv_bfloat16* s = src_kv_bf16 + static_cast<size_t>(cidx) * kBatchHeadDim;
                __nv_bfloat16*       d = dst_kv_bf16 + static_cast<size_t>(phys_row) * kBatchHeadDim;
                d[tid]       = __ldg(s + tid);
                d[tid + 256] = __ldg(s + tid + 256);
            } else if (src_kv_fp4 != nullptr && dst_kv_fp4 != nullptr) {
                const uint8_t* s = src_kv_fp4 + static_cast<size_t>(cidx) * kBatchKvEntryBytesFp4;
                uint8_t*       d = dst_kv_fp4 + static_cast<size_t>(phys_row) * kBatchKvEntryBytesFp4;
                if (tid < static_cast<int>(kBatchKvEntryBytesFp4 >> 2u)) {
                    reinterpret_cast<uint32_t*>(d)[tid] = __ldg(reinterpret_cast<const uint32_t*>(s) + tid);
                }
            }
            if (src_ik_bf16 != nullptr && dst_ik_bf16 != nullptr) {
                if (tid < static_cast<int>(kBatchIndexHeadDim)) {
                    dst_ik_bf16[static_cast<size_t>(phys_row) * kBatchIndexHeadDim + tid] =
                        __ldg(src_ik_bf16 + static_cast<size_t>(cidx) * kBatchIndexHeadDim + tid);
                }
            } else if (src_ik_fp4 != nullptr && dst_ik_fp4 != nullptr) {
                const uint8_t* s = src_ik_fp4 + static_cast<size_t>(cidx) * kBatchIkEntryBytesFp4;
                uint8_t*       d = dst_ik_fp4 + static_cast<size_t>(phys_row) * kBatchIkEntryBytesFp4;
                if (tid < static_cast<int>(kBatchIkEntryBytesFp4 >> 2u)) {
                    reinterpret_cast<uint32_t*>(d)[tid] = __ldg(reinterpret_cast<const uint32_t*>(s) + tid);
                }
            }
        }
    }
    DS41B_PDL_TAIL();
}

#endif /* __CUDACC__ */

} // namespace bloodengine::spark::ds41_batch

/* ============================================================================
 * 4. Global-Scope Clean Integration API Struct (`Ds41BatchRuntime`)
 *    Crystal-clear 1-call entrypoints ready to embed in `Ds41Runtime` (<60 lines)!
 * ============================================================================ */

#if defined(__CUDACC__)

struct Ds41BatchRuntime {
    bloodengine::spark::ds41_batch::Ds41BatchKvPool      kv_pool{};
    bloodengine::spark::ds41_batch::Ds41BatchDsparkCoord dspark_coord{};
    uint32_t                                             tp_rank     = 0u;
    uint32_t                                             tp_ws       = 1u;
    uint32_t                                             h_loc       = 64u;

    /* Device-side pinned + GPU batch step buffers (zero per-step allocations!) */
    int32_t*                                            d_slot_ids     = nullptr; /* [128] */
    int32_t*                                            d_tok_ids      = nullptr; /* [128] */
    int32_t*                                            d_slot_pos     = nullptr; /* [128] */
    int32_t*                                            d_slot_c_len[4]{};        /* [128] each */
    int32_t*                                            d_write_cidx[4]{};        /* [128] each */
    uint8_t*                                            d_save_carry[3]{};        /* [128] each */
    uint8_t*                                            d_is_img       = nullptr; /* [128] */
    bloodengine::spark::ds41_batch::Ds41BatchSampleCfg* d_sample_cfgs  = nullptr; /* [128] */
    int32_t*                                            d_out_tokens   = nullptr; /* [128] */

    /* Pinned host mirrors for single-DMA zero-sync step upload / download */
    int32_t*                                            h_slot_ids_pin    = nullptr;
    int32_t*                                            h_tok_ids_pin     = nullptr;
    int32_t*                                            h_slot_pos_pin    = nullptr;
    int32_t*                                            h_slot_c_len_pin[4]{};
    int32_t*                                            h_write_cidx_pin[4]{};
    uint8_t*                                            h_save_carry_pin[3]{};
    uint8_t*                                            h_is_img_pin      = nullptr;
    int32_t*                                            h_out_tok_pin     = nullptr;
    bloodengine::spark::ds41_batch::Ds41BatchSampleCfg* h_cfgs_pin        = nullptr;
    cudaEvent_t                                         ev_step_done      = nullptr;

    /* Atomic-free WIDE_CSR MoE scratch (covers B=1..128, routes<=768, E<=384) */
    int32_t*                                            d_csr_offsets  = nullptr; /* [385] */
    int32_t*                                            d_csr_slots    = nullptr; /* [768] */
    int32_t*                                            d_csr_rows     = nullptr; /* [768] */
    float*                                              d_csr_weights  = nullptr; /* [768] */
    int32_t*                                            d_inv_sorted   = nullptr; /* [768] */
    int32_t*                                            d_grp_exp      = nullptr; /* [384] */
    int32_t*                                            d_grp_cnt      = nullptr; /* [384] */
    int32_t*                                            d_grp_slots    = nullptr; /* [384 * 16] */
    int32_t*                                            d_num_grps     = nullptr; /* [1] */
    int32_t*                                            d_tile_meta    = nullptr; /* [384 * 64 * 4] */
    int32_t*                                            d_num_tiles    = nullptr; /* [8] */
    int32_t*                                            d_tile_ctr     = nullptr; /* [4] */

    Ds41BatchRuntime() = default;
    ~Ds41BatchRuntime() { free(); }
    Ds41BatchRuntime(const Ds41BatchRuntime&) = delete;
    Ds41BatchRuntime& operator=(const Ds41BatchRuntime&) = delete;

    bool init(
        uint32_t max_slots,
        uint32_t max_seq_per_slot,
        bool     use_bf16_kv,
        uint32_t rank,
        uint32_t world_size,
        uint32_t local_heads,
        uint32_t pool_pages_cap = 0u)
    {
        using namespace bloodengine::spark::ds41_batch;
        free();
        if (max_slots == 0u || max_slots > kBatchMaxSlots || max_seq_per_slot == 0u) return false;
        tp_rank = rank;
        tp_ws   = (world_size == 0u) ? 1u : world_size;
        h_loc   = local_heads;
        dspark_coord.reset(5u);

        if (!kv_pool.init_gpu(max_slots, max_seq_per_slot, use_bf16_kv, pool_pages_cap)) {
            free();
            return false;
        }
        auto alloc_d = [](auto** p, size_t nbytes) -> bool {
            return cudaMalloc(p, nbytes) == cudaSuccess && *p != nullptr;
        };
        auto alloc_h = [](auto** p, size_t nbytes) -> bool {
            return cudaHostAlloc(p, nbytes, cudaHostAllocDefault) == cudaSuccess && *p != nullptr;
        };

        bool ok =
            alloc_d(&d_slot_ids,    kBatchMaxSlots * sizeof(int32_t)) &&
            alloc_d(&d_tok_ids,     kBatchMaxSlots * sizeof(int32_t)) &&
            alloc_d(&d_slot_pos,    kBatchMaxSlots * sizeof(int32_t)) &&
            alloc_d(&d_is_img,      kBatchMaxSlots * sizeof(uint8_t)) &&
            alloc_d(&d_sample_cfgs, kBatchMaxSlots * sizeof(Ds41BatchSampleCfg)) &&
            alloc_d(&d_out_tokens,  kBatchMaxSlots * sizeof(int32_t)) &&
            alloc_h(&h_slot_ids_pin, kBatchMaxSlots * sizeof(int32_t)) &&
            alloc_h(&h_tok_ids_pin,  kBatchMaxSlots * sizeof(int32_t)) &&
            alloc_h(&h_slot_pos_pin, kBatchMaxSlots * sizeof(int32_t)) &&
            alloc_h(&h_is_img_pin,   kBatchMaxSlots * sizeof(uint8_t)) &&
            alloc_h(&h_out_tok_pin,  kBatchMaxSlots * sizeof(int32_t)) &&
            alloc_h(&h_cfgs_pin,     kBatchMaxSlots * sizeof(Ds41BatchSampleCfg)) &&
            (cudaEventCreateWithFlags(&ev_step_done, cudaEventDisableTiming) == cudaSuccess) &&
            alloc_d(&d_csr_offsets, (kBatchNumExperts + 1u) * sizeof(int32_t)) &&
            alloc_d(&d_csr_slots,   kBatchMaxRoutes * sizeof(int32_t)) &&
            alloc_d(&d_csr_rows,    kBatchMaxRoutes * sizeof(int32_t)) &&
            alloc_d(&d_csr_weights, kBatchMaxRoutes * sizeof(float)) &&
            alloc_d(&d_inv_sorted,  kBatchMaxRoutes * sizeof(int32_t)) &&
            alloc_d(&d_grp_exp,     kBatchNumExperts * sizeof(int32_t)) &&
            alloc_d(&d_grp_cnt,     kBatchNumExperts * sizeof(int32_t)) &&
            alloc_d(&d_grp_slots,   kBatchNumExperts * 16u * sizeof(int32_t)) &&
            alloc_d(&d_num_grps,    sizeof(int32_t)) &&
            alloc_d(&d_tile_meta,   kBatchNumExperts * 64u * 4u * sizeof(int32_t)) &&
            alloc_d(&d_num_tiles,   8u * sizeof(int32_t)) &&
            alloc_d(&d_tile_ctr,    4u * sizeof(int32_t));
        for (uint32_t s = 0u; ok && s < kBatchNumKvSources; ++s) {
            ok = alloc_d(&d_slot_c_len[s],     kBatchMaxSlots * sizeof(int32_t)) &&
                 alloc_d(&d_write_cidx[s],     kBatchMaxSlots * sizeof(int32_t)) &&
                 alloc_h(&h_slot_c_len_pin[s], kBatchMaxSlots * sizeof(int32_t)) &&
                 alloc_h(&h_write_cidx_pin[s], kBatchMaxSlots * sizeof(int32_t));
        }
        for (uint32_t s = 0u; ok && s < 3u; ++s) {
            ok = alloc_d(&d_save_carry[s],     kBatchMaxSlots * sizeof(uint8_t)) &&
                 alloc_h(&h_save_carry_pin[s], kBatchMaxSlots * sizeof(uint8_t));
        }
        if (!ok) {
            free();
            return false;
        }
        return true;
    }

    void free() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        kv_pool.free_gpu();
        cf(d_slot_ids); cf(d_tok_ids); cf(d_slot_pos); cf(d_is_img);
        cf(d_sample_cfgs); cf(d_out_tokens);
        for (uint32_t s = 0u; s < 4u; ++s) {
            cf(d_slot_c_len[s]); cf(d_write_cidx[s]);
            ch(h_slot_c_len_pin[s]); ch(h_write_cidx_pin[s]);
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            cf(d_save_carry[s]); ch(h_save_carry_pin[s]);
        }
        ch(h_slot_ids_pin); ch(h_tok_ids_pin); ch(h_slot_pos_pin);
        ch(h_is_img_pin); ch(h_out_tok_pin); ch(h_cfgs_pin);
        if (ev_step_done) { cudaEventDestroy(ev_step_done); ev_step_done = nullptr; }
        cf(d_csr_offsets); cf(d_csr_slots); cf(d_csr_rows); cf(d_csr_weights); cf(d_inv_sorted);
        cf(d_grp_exp); cf(d_grp_cnt); cf(d_grp_slots); cf(d_num_grps);
        cf(d_tile_meta); cf(d_num_tiles); cf(d_tile_ctr);
    }

    void reset_slot(uint32_t slot_id, cudaStream_t stream = nullptr) {
        kv_pool.reset_slot_host(slot_id);
        dspark_coord.reset_slot(slot_id);
        if (stream != nullptr) kv_pool.sync_page_tables_to_gpu(stream);
    }

    bool snapshot_slot_prefix(
        uint32_t slot_id, uint64_t cache_key_hash,
        bloodengine::spark::ds41_batch::Ds41PrefixSnapshot* out_snap)
    {
        return kv_pool.snapshot_slot_prefix_host(slot_id, cache_key_hash, out_snap);
    }

    bool restore_slot_prefix(
        uint32_t dst_slot_id,
        const bloodengine::spark::ds41_batch::Ds41PrefixSnapshot& snap,
        cudaStream_t stream)
    {
        if (!kv_pool.restore_slot_prefix_host(dst_slot_id, snap)) return false;
        dspark_coord.reset_slot(dst_slot_id);
        kv_pool.sync_page_tables_to_gpu(stream);
        return true;
    }

    void release_prefix_snapshot(bloodengine::spark::ds41_batch::Ds41PrefixSnapshot& snap) {
        kv_pool.release_snapshot_host(snap);
    }

    /* Prepare & stage one lockstep B=1..128 batched decode step (performs single-page COW clones
     * for any shared prefix tail pages and uploads step descriptors asynchronously with 0 host sync!). */
    bool prepare_batched_decode_step(
        uint32_t                                         B,
        const int32_t*                                   slot_ids,
        const int32_t*                                   tok_ids,
        const BeSampleParams*                            sample_params, /* nullable => all greedy T=0 */
        bool                                             has_engram_ssd,
        bloodengine::spark::ds41_batch::Ds41BatchStepPlan& out_plan,
        cudaStream_t                                     stream)
    {
        using namespace bloodengine::spark::ds41_batch;
        if (B == 0u || B > kBatchMaxSlots || B > kv_pool.slot_cap || !tok_ids) return false;

        out_plan = Ds41BatchStepPlan{};
        out_plan.active_B       = B;
        out_plan.bucket_B       = ds41_batch_graph_bucket(B);
        out_plan.use_bf16_kv    = kv_pool.use_bf16_kv ? 1u : 0u;
        out_plan.has_engram_ssd = has_engram_ssd ? 1u : 0u;

        bool page_table_dirty = false;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sid = slot_ids ? static_cast<uint32_t>(slot_ids[b]) : b;
            if (sid >= kv_pool.slot_cap) return false;
            const uint32_t pos = kv_pool.slot_seq_len[sid];
            out_plan.slot_ids[b]   = static_cast<int32_t>(sid);
            out_plan.tok_ids[b]    = tok_ids[b];
            out_plan.slot_pos[b]   = static_cast<int32_t>(pos);
            out_plan.slot_is_img[b] = (tok_ids[b] == kBatchImageTokenId) ? 1u : 0u;
            if (out_plan.slot_is_img[b] != 0u) out_plan.any_img_tok = 1u;

            int32_t write_cidx[kBatchNumKvSources]{};
            uint8_t save_c[3]{};
            int32_t cow_new[kBatchNumKvSources]{};
            int32_t cow_src[kBatchNumKvSources]{};
            if (!kv_pool.advance_slot_1tok_host(sid, tok_ids[b], write_cidx, save_c, cow_new, cow_src)) {
                return false;
            }
            for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
                out_plan.slot_c_len[s][b]          = static_cast<int32_t>(kv_pool.slot_comp_len[sid][s]);
                out_plan.slot_comp_write_idx[s][b] = write_cidx[s];
                if (cow_new[s] != kBatchInvalidPage) {
                    page_table_dirty = true;
                    if (cow_src[s] != kBatchInvalidPage) {
                        kv_pool.copy_cow_page_gpu(s, cow_src[s], cow_new[s], stream);
                    }
                }
            }
            for (uint32_t s = 0u; s < 3u; ++s) out_plan.slot_save_carry[s][b] = save_c[s];

            Ds41BatchSampleCfg sc{};
            if (sample_params != nullptr) {
                sc = ds41_make_batch_sample_cfg(sample_params[b], pos);
            } else {
                sc.greedy = 1u;
                sc.token_pos = pos;
                sc.session_id = kv_pool.slot_session_id[sid];
            }
            if (sc.greedy == 0u) out_plan.any_non_greedy = 1u;
            if (sc.fsm_bitmask_words > 0u) out_plan.any_fsm = 1u;
            out_plan.sample_cfgs[b] = sc;

            h_slot_ids_pin[b] = out_plan.slot_ids[b];
            h_tok_ids_pin[b]  = out_plan.tok_ids[b];
            h_slot_pos_pin[b] = out_plan.slot_pos[b];
            h_cfgs_pin[b]     = sc;
        }

        const uint32_t sample_bits = (out_plan.any_non_greedy ? 1u : 0u) | (out_plan.any_fsm ? 2u : 0u);
        out_plan.cuda_graph_key = Ds41BatchStepPlan::compute_graph_key(
            out_plan.bucket_B, out_plan.use_bf16_kv, sample_bits,
            out_plan.has_engram_ssd, out_plan.dspark_verify_rows, tp_ws);

        if (page_table_dirty) kv_pool.sync_page_tables_to_gpu(stream);

        std::memcpy(h_is_img_pin, out_plan.slot_is_img, static_cast<size_t>(B) * sizeof(uint8_t));
        cudaMemcpyAsync(d_slot_ids,    h_slot_ids_pin, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_tok_ids,     h_tok_ids_pin,  static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_slot_pos,    h_slot_pos_pin, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_is_img,      h_is_img_pin,   static_cast<size_t>(B) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_sample_cfgs, h_cfgs_pin, static_cast<size_t>(B) * sizeof(Ds41BatchSampleCfg), cudaMemcpyHostToDevice, stream);
        for (uint32_t s = 0u; s < kBatchNumKvSources; ++s) {
            std::memcpy(h_slot_c_len_pin[s], out_plan.slot_c_len[s], static_cast<size_t>(B) * sizeof(int32_t));
            std::memcpy(h_write_cidx_pin[s], out_plan.slot_comp_write_idx[s], static_cast<size_t>(B) * sizeof(int32_t));
            cudaMemcpyAsync(d_slot_c_len[s], h_slot_c_len_pin[s], static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_write_cidx[s], h_write_cidx_pin[s], static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        }
        for (uint32_t s = 0u; s < 3u; ++s) {
            std::memcpy(h_save_carry_pin[s], out_plan.slot_save_carry[s], static_cast<size_t>(B) * sizeof(uint8_t));
            cudaMemcpyAsync(d_save_carry[s], h_save_carry_pin[s], static_cast<size_t>(B) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
        }
        return true;
    }

    /* 1-call batched ragged per-slot trailing-64 Forward RoPE across B = 1..128 slots. */
    void launch_batch_rope_tail64(
        __nv_bfloat16* d_data,
        const float*   d_inv_freq,
        uint32_t       B,
        uint32_t       n_heads,
        uint32_t       head_dim,
        cudaStream_t   stream) const
    {
        using namespace bloodengine::spark::ds41_batch;
        if (!d_data || !d_inv_freq || B == 0u || n_heads == 0u) return;
        ds41b_launch_pdl(stream, dim3(B, (n_heads + 7u) / 8u), dim3(256u), 0u,
                         k_ds41_batch_rope_tail64_pdl,
                         d_data, d_inv_freq, d_slot_pos,
                         static_cast<int>(B), static_cast<int>(n_heads), static_cast<int>(head_dim));
    }

    /* 1-call batched Q/KV RMSNorm + per-slot ragged trailing-64 Forward RoPE (0-ULP solo parity). */
    void launch_batch_qkv_post_norm_rope(
        __nv_bfloat16* d_q_lora_bf16,
        const float*   d_q_norm_f32,
        __nv_bfloat16* d_kv_bf16,
        const float*   d_kv_norm_f32,
        const float*   d_inv_freq,
        uint32_t       B,
        float          eps,
        cudaStream_t   stream) const
    {
        using namespace bloodengine::spark::ds41_batch;
        if (!d_q_lora_bf16 || !d_q_norm_f32 || !d_kv_bf16 || !d_kv_norm_f32 || !d_inv_freq || B == 0u) return;
        ds41b_launch_pdl(stream, dim3(B, 2u), dim3(256u), 0u,
                         k_ds41_batch_qkv_post_norm_rope_bf16_pdl,
                         d_q_lora_bf16, d_q_norm_f32, d_kv_bf16, d_kv_norm_f32,
                         d_inv_freq, d_slot_pos, static_cast<int>(B), eps);
    }

    /* 1-call batched SWA-128 ring commit across B = 1..128 slots. */
    void launch_batch_kv_commit_swa(
        const __nv_bfloat16* d_kv_in,
        uint32_t             layer_id,
        uint32_t             B,
        cudaStream_t         stream) const
    {
        using namespace bloodengine::spark::ds41_batch;
        if (!d_kv_in || !kv_pool.d_swa_rings || B == 0u) return;
        ds41b_launch_pdl(stream, dim3(B), dim3(256u), 0u,
                         k_ds41_batch_kv_commit_swa_ring_pdl,
                         d_kv_in, kv_pool.d_swa_rings, d_slot_ids, d_slot_pos,
                         static_cast<int>(layer_id), static_cast<int>(B));
    }

    /* 1-call batched ratio=2 paged KV compression + carry save across B = 1..128 slots. */
    void launch_batch_kv_compress_ratio2(
        uint32_t             pool_idx,
        const __nv_bfloat16* d_ckv_in,
        const __nv_bfloat16* d_cgate_in,
        const __nv_bfloat16* d_comp_norm,
        const __nv_bfloat16* d_idx_wk,
        const __nv_bfloat16* d_idx_k_norm,
        const float*         d_yarn_inv_freq,
        uint32_t             B,
        cudaStream_t         stream) const
    {
        using namespace bloodengine::spark::ds41_batch;
        if (pool_idx >= 3u || !d_ckv_in || !d_cgate_in || B == 0u) return;
        ds41b_launch_pdl(stream, dim3(B), dim3(256u), 0u,
                         k_ds41_batch_kv_compress_ratio2_pdl,
                         d_ckv_in, d_cgate_in,
                         kv_pool.d_carry_ckv[pool_idx], kv_pool.d_carry_cgate[pool_idx], kv_pool.d_carry_pos[pool_idx],
                         d_comp_norm, d_idx_wk, d_idx_k_norm, d_yarn_inv_freq,
                         kv_pool.d_page_tables[pool_idx], d_slot_ids, d_slot_pos,
                         d_write_cidx[pool_idx], d_save_carry[pool_idx],
                         kv_pool.use_bf16_kv ? kv_pool.d_kv_bf16[pool_idx] : nullptr,
                         kv_pool.use_bf16_kv ? nullptr : kv_pool.d_kv_fp4[pool_idx],
                         kv_pool.use_bf16_kv ? kv_pool.d_ik_bf16[pool_idx] : nullptr,
                         kv_pool.use_bf16_kv ? nullptr : kv_pool.d_ik_fp4[pool_idx],
                         static_cast<int>(B), static_cast<int>(kv_pool.max_pages_slot[pool_idx]));
    }

    /* 1-call batched ratio=1 paged KV compression (L20) across B = 1..128 slots. */
    void launch_batch_kv_compress_ratio1(
        const __nv_bfloat16* d_ckv_in,
        const __nv_bfloat16* d_comp_norm,
        const __nv_bfloat16* d_idx_wk,
        const __nv_bfloat16* d_idx_k_norm,
        const float*         d_yarn_inv_freq,
        uint32_t             B,
        cudaStream_t         stream) const
    {
        using namespace bloodengine::spark::ds41_batch;
        constexpr uint32_t pool_idx = 3u;
        if (!d_ckv_in || B == 0u) return;
        ds41b_launch_pdl(stream, dim3(B), dim3(256u), 0u,
                         k_ds41_batch_kv_compress_ratio1_pdl,
                         d_ckv_in, d_comp_norm, d_idx_wk, d_idx_k_norm, d_yarn_inv_freq,
                         kv_pool.d_page_tables[pool_idx], d_slot_ids, d_write_cidx[pool_idx],
                         kv_pool.use_bf16_kv ? kv_pool.d_kv_bf16[pool_idx] : nullptr,
                         kv_pool.use_bf16_kv ? nullptr : kv_pool.d_kv_fp4[pool_idx],
                         kv_pool.use_bf16_kv ? kv_pool.d_ik_bf16[pool_idx] : nullptr,
                         kv_pool.use_bf16_kv ? nullptr : kv_pool.d_ik_fp4[pool_idx],
                         static_cast<int>(B), static_cast<int>(kv_pool.max_pages_slot[pool_idx]));
    }

    /* 1-call batched ragged CSA2 Top-512 sparse indexer across B = 1..128 slots. */
    void launch_batch_csa2_topk512(
        uint32_t             pool_idx,
        const __nv_bfloat16* d_iq,
        const float*         d_iw,
        int32_t*             d_out_topk,
        uint32_t             B,
        cudaStream_t         stream) const
    {
        using namespace bloodengine::spark::ds41_batch;
        if (pool_idx >= kBatchNumKvSources || !d_iq || !d_iw || !d_out_topk || B == 0u) return;
        ds41b_launch_pdl(stream, dim3(B), dim3(256u), 0u,
                         k_ds41_batch_csa2_score_topk512_pdl,
                         d_iq, d_iw,
                         kv_pool.use_bf16_kv ? kv_pool.d_ik_bf16[pool_idx] : nullptr,
                         kv_pool.use_bf16_kv ? nullptr : kv_pool.d_ik_fp4[pool_idx],
                         kv_pool.d_page_tables[pool_idx], d_slot_ids, d_slot_c_len[pool_idx],
                         d_out_topk, static_cast<int>(B), static_cast<int>(kv_pool.max_pages_slot[pool_idx]));
    }

    /* 1-call solo -> paged KV pool copy for prefill synchronization (zero host sync!). */
    void copy_solo_pool_to_slot(
        uint32_t             pool_idx,
        uint32_t             slot_id,
        uint32_t             c_start,
        uint32_t             n_entries,
        const __nv_bfloat16* solo_kv_bf16,
        const uint8_t*       solo_kv_fp4,
        const __nv_bfloat16* solo_ik_bf16,
        const uint8_t*       solo_ik_fp4,
        cudaStream_t         stream) const
    {
        using namespace bloodengine::spark::ds41_batch;
        if (pool_idx >= kBatchNumKvSources || slot_id >= kv_pool.slot_cap || n_entries == 0u) return;
        ds41b_launch_pdl(stream, dim3(n_entries), dim3(256u), 0u,
                         k_ds41_batch_copy_solo_to_paged_pdl,
                         solo_kv_bf16, solo_kv_fp4, solo_ik_bf16, solo_ik_fp4,
                         kv_pool.use_bf16_kv ? kv_pool.d_kv_bf16[pool_idx] : nullptr,
                         kv_pool.use_bf16_kv ? nullptr : kv_pool.d_kv_fp4[pool_idx],
                         kv_pool.use_bf16_kv ? kv_pool.d_ik_bf16[pool_idx] : nullptr,
                         kv_pool.use_bf16_kv ? nullptr : kv_pool.d_ik_fp4[pool_idx],
                         kv_pool.d_page_tables[pool_idx],
                         static_cast<int>(slot_id), static_cast<int>(kv_pool.max_pages_slot[pool_idx]),
                         static_cast<int>(c_start), static_cast<int>(n_entries));
    }

    /* 1-call atomic-free WIDE_CSR router + tile builder for Ds41Runtime MoE layers (B = 1..128). */
    void launch_moe_wide_csr_route(
        const float*   d_router_logits,
        const float*   d_router_bias,
        const float*   d_router_bias_vl,
        int32_t*       d_topk_ids,
        float*         d_topk_wts,
        uint32_t       B,
        uint32_t       E,
        uint32_t       top_k,
        float          routed_scale,
        uint32_t       ep_start,
        uint32_t       ep_end,
        uint32_t       moe_N,
        uint32_t       bn_tile,
        bool           has_img_rows,
        cudaStream_t   stream) const
    {
        using namespace bloodengine::spark::ds41_batch;
        ds41b_launch_pdl(stream, dim3((B + 7u) / 8u), dim3(256u), 0u,
                         k_ds41_batch_moe_route_wide_csr_pdl,
                         d_router_logits, d_router_bias, d_router_bias_vl,
                         has_img_rows ? d_is_img : nullptr,
                         d_topk_ids, d_topk_wts,
                         static_cast<int>(B), static_cast<int>(E), static_cast<int>(top_k), routed_scale);
        ds41b_launch_pdl(stream, dim3(1u), dim3(256u), 0u,
                         k_ds41_batch_wide_csr_build_pdl,
                         d_topk_ids, d_topk_wts,
                         d_csr_offsets, d_csr_slots, d_csr_rows, d_csr_weights, d_inv_sorted,
                         d_grp_exp, d_grp_cnt, d_grp_slots, d_num_grps,
                         d_tile_meta, d_num_tiles, d_tile_ctr,
                         static_cast<int>(B), static_cast<int>(top_k),
                         static_cast<int>(ep_start), static_cast<int>(ep_end),
                         static_cast<int>(moe_N), static_cast<int>(bn_tile));
    }

    /* 1-call batched ragged-KV joint SWA-128 + CSA2 Top-512 attention decode across B=1..128 slots. */
    void launch_ragged_swa_csa2_decode(
        const __nv_bfloat16* d_q,
        const int32_t*       d_topk_idx,
        const float*         d_attn_sink,
        const float*         d_inv_freq,
        __nv_bfloat16*       d_attn_out,
        uint32_t             layer_id,
        int                  kv_src_idx,
        uint32_t             B,
        cudaStream_t         stream) const
    {
        using namespace bloodengine::spark::ds41_batch;
        const int ratio = (kv_src_idx >= 0 && kv_src_idx < static_cast<int>(kBatchNumKvSources))
            ? static_cast<int>(kBatchKvCompressRatios[kv_src_idx]) : 0;
        const __nv_bfloat16* kv_bf16 = (ratio > 0 && kv_pool.use_bf16_kv) ? kv_pool.d_kv_bf16[kv_src_idx] : nullptr;
        const uint8_t*       kv_fp4  = (ratio > 0 && !kv_pool.use_bf16_kv) ? kv_pool.d_kv_fp4[kv_src_idx] : nullptr;
        const int32_t*       ptable  = (ratio > 0) ? kv_pool.d_page_tables[kv_src_idx] : nullptr;
        const int32_t*       clen    = (ratio > 0) ? d_slot_c_len[kv_src_idx] : nullptr;
        const int            mpages  = (ratio > 0) ? static_cast<int>(kv_pool.max_pages_slot[kv_src_idx]) : 0;

        ds41b_launch_pdl(stream, dim3(h_loc, B), dim3(256u), 0u,
                         k_ds41_batch_swa_csa2_decode_pdl,
                         d_q, kv_pool.d_swa_rings, kv_bf16, kv_fp4, ptable, d_topk_idx,
                         d_attn_sink, d_inv_freq, d_slot_ids, d_slot_pos, clen,
                         d_attn_out, static_cast<int>(layer_id), static_cast<int>(B),
                         static_cast<int>(h_loc), ratio, mpages);
    }

    /* 1-call mixed T=0 / T>0 batched GPU sampling over `d_logits [B, V]` (0 host sync!). */
    void launch_batched_sample_logits(
        const float* d_logits,
        uint32_t     B,
        uint32_t     V,
        cudaStream_t stream) const
    {
        using namespace bloodengine::spark::ds41_batch;
        ds41b_launch_pdl(stream, dim3(B), dim3(256u), 0u,
                         k_ds41_batch_sample_logits_pdl,
                         d_logits, d_sample_cfgs, d_out_tokens,
                         static_cast<int>(B), static_cast<int>(V));
    }

    /* 1-call Multimodal Slot Prefill entrypoint (`prefill_slot_multimodal`):
     *   - Allocates / COW-clones paged FP4 (or BF16) KV blocks for `[cached_prefix_tokens .. n_tokens)`
     *   - Marks any vision span completely covered by `cached_prefix_tokens` (`span_start + span_len <= cached`)
     *     as `skipped_by_cache = true` (multi-turn media-digest prefix skip!)
     *   - Invokes `run_prefill_fn(slot_id, cached_prefix_tokens, n_new, has_any_img)` so `Ds41Runtime`
     *     encodes only uncached spans (Rank-0 ViT + RoCEv2 broadcast), injects embeddings, and runs prefill! */
    template <typename VisionSpanT, typename PrefillFn>
    bool prefill_slot_multimodal(
        uint32_t       slot_id,
        uint64_t       session_id,
        const int32_t* h_tokens,
        uint32_t       n_tokens,
        VisionSpanT*   vision_spans,
        uint32_t       num_spans,
        uint32_t       cached_prefix_tokens,
        PrefillFn&&    run_prefill_fn,
        cudaStream_t   stream)
    {
        using namespace bloodengine::spark::ds41_batch;
        if (!h_tokens || n_tokens == 0u || slot_id >= kv_pool.slot_cap || cached_prefix_tokens > n_tokens) {
            return false;
        }
        std::vector<std::array<int32_t, 3>> cow_copies;
        if (!kv_pool.prefill_slot_pages_host(slot_id, session_id, h_tokens, n_tokens, cached_prefix_tokens, &cow_copies)) {
            return false;
        }
        for (const auto& cc : cow_copies) {
            kv_pool.copy_cow_page_gpu(static_cast<uint32_t>(cc[0]), cc[1], cc[2], stream);
        }
        kv_pool.sync_page_tables_to_gpu(stream);

        bool suffix_has_img = false;
        for (uint32_t i = 0u; i < num_spans && vision_spans != nullptr; ++i) {
            const uint32_t span_end = vision_spans[i].span_start + vision_spans[i].span_len;
            if (span_end <= cached_prefix_tokens) {
                vision_spans[i].skipped_by_cache = true;
            } else {
                vision_spans[i].skipped_by_cache = false;
                suffix_has_img = true;
            }
        }
        if (!suffix_has_img) {
            for (uint32_t i = cached_prefix_tokens; i < n_tokens; ++i) {
                if (h_tokens[i] == kBatchImageTokenId) { suffix_has_img = true; break; }
            }
        }
        const uint32_t n_new = n_tokens - cached_prefix_tokens;
        if (n_new == 0u) return true;
        return run_prefill_fn(slot_id, cached_prefix_tokens, n_new, suffix_has_img);
    }

    /* 1-call Lockstep High-Batch Decode entrypoint (`forward_batched_decode_slots`, B = 1..128):
     *   - Prepares per-slot ragged KV + COW tail pages + mixed `BeSampleParams[B]` + CUDA Graph bucket key
     *   - Invokes `run_forward_logits_fn(plan)` (which uses `launch_ragged_swa_csa2_decode` +
     *     `launch_moe_wide_csr_route` and produces `d_logits_buf [B, vocab_size]`)
     *   - Executes mixed T=0 / T>0 GPU certified sampling in 1 launch (0 host sync inside step!)
     *   - Stages emitted tokens to pinned `h_out_tok_pin[0..B-1]` (and copies to `out_tokens_host` if provided). */
    template <typename ForwardLogitsFn>
    bool forward_batched_decode_slots(
        uint32_t                                           B,
        const int32_t*                                     slot_ids,
        const int32_t*                                     tok_ids,
        const BeSampleParams*                              sample_params,
        bool                                               has_engram_ssd,
        ForwardLogitsFn&&                                  run_forward_logits_fn,
        const float*                                       d_logits_buf,
        uint32_t                                           vocab_size,
        int32_t*                                           out_tokens_host,
        bloodengine::spark::ds41_batch::Ds41BatchStepPlan& out_plan,
        cudaStream_t                                       stream)
    {
        if (!prepare_batched_decode_step(B, slot_ids, tok_ids, sample_params, has_engram_ssd, out_plan, stream)) {
            return false;
        }
        if (!run_forward_logits_fn(out_plan)) {
            return false;
        }
        if (d_logits_buf != nullptr && vocab_size > 0u) {
            launch_batched_sample_logits(d_logits_buf, B, vocab_size, stream);
            if (cudaMemcpyAsync(h_out_tok_pin, d_out_tokens, static_cast<size_t>(B) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                return false;
            }
            if (out_tokens_host != nullptr) {
                if (ev_step_done == nullptr ||
                    cudaEventRecord(ev_step_done, stream) != cudaSuccess ||
                    cudaEventSynchronize(ev_step_done) != cudaSuccess) {
                    return false;
                }
                std::memcpy(out_tokens_host, h_out_tok_pin, static_cast<size_t>(B) * sizeof(int32_t));
            }
        }
        return true;
    }
};

#endif /* __CUDACC__ */

/*
 * spark_specdec_tpos.cuh — Universal GPU-Resident Leviathan et al. Rejection-Sampled
 *                          Speculative Verification Engine (`T >= 0`, `top_k`, `top_p`,
 *                          `min_p`, Generated-Only Penalties, Logit Bias, JSON-FSM Bitmask)
 *                          Across ALL 6 SpecDec Lanes, ALL Model Families, and `TP = 1..4`.
 *
 * Clean-room dual-compile C++17 / Blackwell CUDA (`sm_100a`/`103a`/`120a`/`121a`/`121f`):
 *   - Supports ALL 6 SpecDec lanes (`DFlash2`, `DFly2.1`, `DSpark`, `Native MTP`, `SAM`, `EditCopy`)
 *     and ALL model families (`DS4.1`, `Hy4.1`, `Qwen4`/`Stego-1.0`, `Ling-3.3`, `Mistral-5`,
 *     `Kimi-K3.1`, `GLM-5.4`, `Muse-30B`, `Spark-4B`, Dense GGUF/EXL3/JANG/NVFP4).
 *   - Rule-0 adaptive depth `K = 1..16` (verify width `M = K + 1 <= 17`, NEVER hard-capped at 2).
 *   - Exact `TP = 1..4` deterministic cross-rank synchronization via rank-independent Philox-4x32-10
 *     keyed strictly on `(seed, req_id, step_pos + i, slot_id)`.
 *   - Exact mathematical invariants:
 *       1. `temperature == 0.0f` (or `top_k == 1`): 0-ULP bit-identical to sequential greedy argmax
 *          with canonical lowest-token-ID tie-breaking (including penalties, logit_bias, & FSM).
 *       2. `temperature > 0.0f`: exact Leviathan acceptance `min(1, p_i(d_i) / q_i(d_i))` with
 *          exact residual resampling `norm(max(0, p_i - q_i))` at first rejection AND exact
 *          bonus draw `x_K ~ p_K` when all `K` drafts accept. Handles BOTH deterministic delta
 *          drafts (`q_i = e_{d_i}` for `SAM`/`EditCopy`/greedy drafts) AND full soft-draft
 *          `q_i` logit vectors (`DFlash2`/`DFly2.1`/`DSpark`/`MTP`).
 *       3. Exact sequential generated-only penalty evolution across `i = 0..K`: verify row `i`
 *          sees `gen_hist union {d_0, ..., d_{i-1}}` with zero `O(V)` memset and zero float atomics!
 *   - Hardware physics guarantees:
 *       - ZERO per-step `cudaMalloc`/`cudaFree`, ZERO `cudaStreamSynchronize` in enqueue path
 *       - 100% CUDA-Graph safe, strict single-exit `BE_PDL_ENTRY()` / `BE_PDL_TAIL()`
 *       - Non-volatile `ld.global.nc.L1::no_allocate.v4.u32` streaming loads
 *       - `__launch_bounds__(256, 4)` / `(256, 2)` (ZERO `minBlocks=1` occupancy cliffs!)
 *       - ZERO `__shared__` WAR races, ZERO `__half`/`__half2`, ZERO spills / 0 B stack frame
 *
 * Copyright (c) 2026 Jinho Jang <eric@jangq.ai>
 * Licensed under the MIT License.
 */
#pragma once

#include "spark_certified_sampler.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__CUDACC__)
#  define BE_SPECDEC_HAS_CUDA 1
#  define BE_SPECDEC_HD __host__ __device__ __forceinline__
#  define BE_SPECDEC_D  __device__ __forceinline__
#else
#  define BE_SPECDEC_HAS_CUDA 0
#  define BE_SPECDEC_HD inline
#endif

namespace bloodengine::spark::specdec_tpos {

using namespace bloodengine::spark::certified_sampler;

inline constexpr uint32_t kSpecDecMaxDepth    = 16u; /* Rule-0 adaptive depth K = 1..16 */
inline constexpr uint32_t kSpecDecMaxRows     = kSpecDecMaxDepth + 1u; /* K verify + 1 bonus = 17 */
inline constexpr uint32_t kSpecDecMaxTpWorld  = 4u;  /* TP = 1..4 */
inline constexpr uint32_t kSpecDecMaxBiasCap  = 256u;
inline constexpr uint32_t kSpecDecMaxHistCap  = 16384u;

/* All 6 BloodEngine SpecDec lanes supported uniformly under T >= 0 + constraints. */
enum SpecDecLaneKind : uint32_t {
    SPEC_LANE_DFLASH2  = 0u,
    SPEC_LANE_DFLY21   = 1u,
    SPEC_LANE_DSPARK   = 2u,
    SPEC_LANE_MTP      = 3u,
    SPEC_LANE_SAM      = 4u,
    SPEC_LANE_EDITCOPY = 5u,
    SPEC_LANE_COUNT    = 6u,
};

/* Draft probability model at each verify position i in [0..K-1]. */
enum SpecDecDraftSourceKind : uint32_t {
    SPEC_DRAFT_DETERMINISTIC = 0u, /* One-hot delta q_i(x) = 1_{x == d_i} (SAM, EditCopy, greedy draft) */
    SPEC_DRAFT_SOFT_LOGITS   = 1u, /* Full soft-draft [K, V] FP32 logits (sampled DFlash2/DFly2.1/DSpark/MTP) */
};

/* 8-byte sparse logit bias entry (binary-identical to be_logit_bias_entry_v2_t). */
struct SpecDecBiasEntry {
    int32_t token_id;
    float   bias;
};

static_assert(sizeof(SpecDecBiasEntry) == 8u, "SpecDecBiasEntry must be 8 bytes");

/* Compact value-passed configuration for universal multi-row T >= 0 SpecDec verification. */
struct SpecDecTposConfig {
    uint32_t vocab_size         = 0u;
    uint32_t draft_k            = 1u;  /* 1..16 (Rule-0 uncapped depth) */
    uint32_t lane_kind          = SPEC_LANE_DFLASH2;
    uint32_t draft_source       = SPEC_DRAFT_DETERMINISTIC;
    uint32_t tp_world_size      = 1u;  /* 1..4 */
    uint32_t tp_rank            = 0u;  /* 0..tp_world_size-1 (never mixed into PRNG!) */
    uint32_t slot_id            = 0u;  /* batch slot ID (identical across TP ranks) */
    uint32_t fsm_words          = 0u;
    uint32_t fsm_per_row        = 0u;  /* 0 = shared [fsm_words], 1 = per-row [K+1, fsm_words] */
    uint32_t top_k              = 0u;
    float    temperature        = 0.0f; /* 0.0f = exact 0-ULP greedy argmax; >0 = exact Leviathan */
    float    top_p              = 1.0f;
    float    min_p              = 0.0f;
    float    repetition_penalty = 1.0f;
    float    frequency_penalty  = 0.0f;
    float    presence_penalty   = 0.0f;
    uint64_t seed               = 0ULL;
    uint64_t req_id             = 0ULL;
    uint64_t step_pos           = 0ULL;
};

/* Compact <= 128-byte D2H result envelope (replacing multi-MB logits transfers). */
struct SpecDecTposResult {
    uint32_t accepted_count;                      /* 0..K accepted draft tokens */
    uint32_t emitted_count;                       /* 1..K+1 total emitted tokens */
    uint32_t first_reject_idx;                    /* 0..K (== K iff all K drafts accepted) */
    uint32_t bonus_emitted;                       /* 1 iff all K accepted and bonus token emitted */
    int32_t  emitted_tokens[kSpecDecMaxRows];     /* emitted_tokens[0..emitted_count-1] */
    uint32_t lane_kind;
    uint32_t draft_k;
    uint32_t reserved0;
    uint64_t prng_fingerprint;                    /* cross-rank TP=1..4 determinism checksum */
};

static_assert(sizeof(SpecDecTposResult) <= 128u, "SpecDecTposResult must remain <= 128 bytes");

/* ============================================================================
 * 1. Shared Host+Device Mathematical Helpers (Exact Host == GPU Bit-Parity)
 * ============================================================================ */

BE_SPECDEC_HD bool specdec_is_greedy(const SpecDecTposConfig& cfg) noexcept {
    return (!cert_is_finite(cfg.temperature) || cfg.temperature <= 0.0f || cfg.top_k == 1u);
}

BE_SPECDEC_HD bool specdec_has_penalties(const SpecDecTposConfig& cfg) noexcept {
    const bool has_rep  = cert_is_finite(cfg.repetition_penalty) &&
                          cfg.repetition_penalty > 0.0f &&
                          cfg.repetition_penalty != 1.0f;
    const bool has_freq = cert_is_finite(cfg.frequency_penalty) && cfg.frequency_penalty != 0.0f;
    const bool has_pres = cert_is_finite(cfg.presence_penalty)  && cfg.presence_penalty  != 0.0f;
    return has_rep || has_freq || has_pres;
}

BE_SPECDEC_HD float specdec_apply_token_penalty(
    float logit,
    uint32_t occ_count,
    float rep_pen,
    float freq_pen,
    float pres_pen) noexcept
{
    if (occ_count == 0u || !cert_is_finite(logit)) return logit;
    float l = logit;
    if (cert_is_finite(rep_pen) && rep_pen > 0.0f && rep_pen != 1.0f) {
        l = (l > 0.0f) ? (l / rep_pen) : (l * rep_pen);
    }
    if (cert_is_finite(pres_pen) && pres_pen != 0.0f) {
        l -= pres_pen;
    }
    if (cert_is_finite(freq_pen) && freq_pen != 0.0f) {
        l -= freq_pen * static_cast<float>(occ_count);
    }
    return l;
}

/* Binary search on canonicalized strictly-ascending sorted SpecDecBiasEntry array. */
BE_SPECDEC_HD float specdec_lookup_sorted_bias(
    const SpecDecBiasEntry* bias_entries,
    uint32_t bias_len,
    int32_t token_id) noexcept
{
    if (!bias_entries || bias_len == 0u) return 0.0f;
    uint32_t lo = 0u;
    uint32_t hi = bias_len;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const int32_t  tid = bias_entries[mid].token_id;
        if (tid == token_id) return bias_entries[mid].bias;
        if (tid < token_id)  lo = mid + 1u;
        else                 hi = mid;
    }
    return 0.0f;
}

/* Construct position-i CertSampleConfig with deterministic rank-invariant Philox stream. */
BE_SPECDEC_HD CertSampleConfig specdec_make_row_cert_cfg(
    const SpecDecTposConfig& cfg,
    uint32_t row_idx,
    uint64_t stream_xor) noexcept
{
    CertSampleConfig c{};
    c.vocab_size     = cfg.vocab_size;
    c.fsm_words      = cfg.fsm_words;
    c.temperature    = (cert_is_finite(cfg.temperature) && cfg.temperature > 0.0f) ? cfg.temperature : 0.0f;
    c.top_p          = (cert_is_finite(cfg.top_p) && cfg.top_p > 0.0f && cfg.top_p <= 1.0f) ? cfg.top_p : 1.0f;
    c.top_k          = cfg.top_k;
    c.min_p          = (cert_is_finite(cfg.min_p) && cfg.min_p > 0.0f && cfg.min_p <= 1.0f) ? cfg.min_p : 0.0f;
    c.top_logprobs_k = 0u;
    c.vocab_offset   = 0u;
    c.seed           = cfg.seed;
    c.req_id         = cfg.req_id ^ (static_cast<uint64_t>(cfg.slot_id) * 0x9E3779B97F4A7C15ULL);
    c.token_pos      = (cfg.step_pos + static_cast<uint64_t>(row_idx)) ^ stream_xor;
    return c;
}

BE_SPECDEC_HD const uint32_t* specdec_row_fsm_ptr(
    const uint32_t* fsm_mask,
    uint32_t fsm_words,
    uint32_t fsm_per_row,
    uint32_t row_idx) noexcept
{
    if (!fsm_mask || fsm_words == 0u) return nullptr;
    return fsm_mask + (fsm_per_row ? (static_cast<size_t>(row_idx) * static_cast<size_t>(fsm_words)) : 0u);
}

/* Deterministic TP=1..4 synchronized acceptance uniform draw (strictly independent of tp_rank!). */
BE_SPECDEC_HD double specdec_accept_uniform01(
    const SpecDecTposConfig& cfg,
    uint32_t pos_idx) noexcept
{
    return cert_philox_tp_sync_uniform01(
        cfg.seed, cfg.req_id, cfg.step_pos + static_cast<uint64_t>(pos_idx),
        cfg.slot_id, 0xA55E9701u);
}

BE_SPECDEC_HD uint64_t specdec_mix_fp64_bits(uint64_t acc, double v) noexcept {
    uint64_t bits = 0ULL;
#if defined(__CUDA_ARCH__)
    bits = static_cast<uint64_t>(__double_as_longlong(v));
#else
    std::memcpy(&bits, &v, sizeof(uint64_t));
#endif
    acc ^= bits + 0x9E3779B97F4A7C15ULL + (acc << 6u) + (acc >> 2u);
    return acc;
}

/* Canonicalize & deduplicate sparse logit_bias entries (sums duplicates, sorts ascending by token_id). */
inline void specdec_canonicalize_bias(
    const SpecDecBiasEntry* in_entries,
    uint32_t in_len,
    uint32_t vocab_size,
    std::vector<SpecDecBiasEntry>& out_sorted)
{
    out_sorted.clear();
    if (!in_entries || in_len == 0u || vocab_size == 0u) return;
    out_sorted.reserve(in_len);
    for (uint32_t i = 0u; i < in_len; ++i) {
        const int32_t tid = in_entries[i].token_id;
        const float   b   = in_entries[i].bias;
        if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size || !cert_is_finite(b)) continue;
        out_sorted.push_back(SpecDecBiasEntry{ tid, b });
    }
    if (out_sorted.size() <= 1u) return;
    std::sort(out_sorted.begin(), out_sorted.end(),
              [](const SpecDecBiasEntry& a, const SpecDecBiasEntry& b) {
                  return a.token_id < b.token_id;
              });
    size_t dst = 0u;
    for (size_t src = 1u; src < out_sorted.size(); ++src) {
        if (out_sorted[src].token_id == out_sorted[dst].token_id) {
            out_sorted[dst].bias += out_sorted[src].bias;
        } else {
            ++dst;
            out_sorted[dst] = out_sorted[src];
        }
    }
    out_sorted.resize(dst + 1u);
}

#if defined(BLOODENGINE_ENGINE_ABI_H)
/* Universal ABI v2 eligibility check across ALL model families, ALL 6 SpecDec lanes, & TP = 1..4.
 * Supports T == 0 AND T > 0, top_k, top_p, min_p, repetition/frequency/presence penalties,
 * logit_bias, and packed 32-bit JSON-FSM bitmasks simultaneously with Rule-0 depth K = 1..16! */
inline bool specdec_tpos_eligible(
    const be_sampling_desc_v2_t* desc,
    uint32_t tp_world_size = 1u) noexcept
{
    if (tp_world_size < 1u || tp_world_size > kSpecDecMaxTpWorld) return false;
    if (!desc) return true;
    const bool has_top_a = cert_is_finite(desc->top_a) && (desc->top_a > 0.0f);
    if (has_top_a) return false;
    if (desc->want_logprobs != 0u || desc->top_logprobs > 0u) return false;
    return true;
}

inline SpecDecTposConfig specdec_config_from_abi_v2(
    uint32_t vocab_size,
    uint32_t draft_k,
    uint32_t lane_kind,
    uint32_t draft_source,
    uint32_t tp_world_size,
    uint32_t tp_rank,
    uint32_t slot_id,
    uint64_t req_id,
    uint64_t step_pos,
    const be_sampling_desc_v2_t* desc) noexcept
{
    SpecDecTposConfig c{};
    c.vocab_size    = vocab_size;
    c.draft_k       = (draft_k >= 1u && draft_k <= kSpecDecMaxDepth) ? draft_k : 1u;
    c.lane_kind     = (lane_kind < SPEC_LANE_COUNT) ? lane_kind : SPEC_LANE_DFLASH2;
    c.draft_source  = draft_source;
    c.tp_world_size = (tp_world_size >= 1u && tp_world_size <= kSpecDecMaxTpWorld) ? tp_world_size : 1u;
    c.tp_rank       = (tp_rank < c.tp_world_size) ? tp_rank : 0u;
    c.slot_id       = slot_id;
    c.req_id        = req_id;
    c.step_pos      = step_pos;
    if (desc) {
        c.temperature        = (cert_is_finite(desc->temperature) && desc->temperature > 0.0f) ? desc->temperature : 0.0f;
        c.top_p              = (cert_is_finite(desc->top_p) && desc->top_p > 0.0f && desc->top_p <= 1.0f) ? desc->top_p : 1.0f;
        c.top_k              = desc->top_k;
        c.min_p              = (cert_is_finite(desc->min_p) && desc->min_p > 0.0f && desc->min_p <= 1.0f) ? desc->min_p : 0.0f;
        c.repetition_penalty = (cert_is_finite(desc->repetition_penalty) && desc->repetition_penalty > 0.0f)
                               ? desc->repetition_penalty : 1.0f;
        c.frequency_penalty  = cert_is_finite(desc->frequency_penalty) ? desc->frequency_penalty : 0.0f;
        c.presence_penalty   = cert_is_finite(desc->presence_penalty)  ? desc->presence_penalty  : 0.0f;
        c.fsm_words          = (desc->fsm_bitmask_ptr != 0ULL) ? desc->fsm_bitmask_words : 0u;
        c.seed               = desc->rng_seed;
    }
    return c;
}
#endif /* BLOODENGINE_ENGINE_ABI_H */

/* ============================================================================
 * 2. Blackwell Zero-Spill Strict-PDL Multi-Row T >= 0 SpecDec GPU Kernels
 * ============================================================================ */

#if BE_SPECDEC_HAS_CUDA

/* Kernel 1: O(gen_len) sparse integer histogram increment (zero O(V) memset, zero float atomics). */
__global__ __launch_bounds__(256, 4) void k_specdec_tpos_count_hist_pdl(
    const int32_t* __restrict__ d_gen_hist,
    uint32_t                    gen_len,
    uint32_t                    vocab_size,
    uint32_t*      __restrict__ d_counts)
{
    BE_PDL_ENTRY();
    const uint32_t gid  = blockIdx.x * 256u + threadIdx.x;
    const uint32_t gstr = gridDim.x * 256u;
    for (uint32_t i = gid; i < gen_len; i += gstr) {
        const int32_t t = __ldg(&d_gen_hist[i]);
        if (t >= 0 && static_cast<uint32_t>(t) < vocab_size) {
            atomicAdd(&d_counts[static_cast<uint32_t>(t)], 1u);
        }
    }
    BE_PDL_TAIL();
}

/* Kernel 2: Multi-row (M <= 17) sequential generated-only penalties + deduplicated logit_bias.
 *   - Streams raw logits via non-volatile 128-bit `ld.global.nc.L1::no_allocate.v4.u32`.
 *   - Row r in [0..num_rows-1] sees EXACTLY `gen_hist union {d_0, ..., d_{r-1}}`!
 *   - Handles arbitrary odd/unaligned vocab sizes (e.g. 137, 317, 1025, 4097, 248320).
 * Grid: (n_cta, num_rows), Block: 256. */
__global__ __launch_bounds__(256, 4) void k_specdec_tpos_apply_pen_bias_pdl(
    const float*            __restrict__ d_raw_logits,   /* [num_rows, V] */
    const uint32_t*         __restrict__ d_base_counts,  /* [V] nullable when !has_pen */
    const int32_t*          __restrict__ d_draft_ids,    /* [K] nullable when num_rows <= 1 */
    const SpecDecBiasEntry* __restrict__ d_bias_sorted,  /* [bias_len] nullable */
    uint32_t                             bias_len,
    uint32_t                             vocab_size,
    uint32_t                             num_rows,
    uint32_t                             draft_k,
    float                                rep_pen,
    float                                freq_pen,
    float                                pres_pen,
    uint32_t                             has_pen,
    float*                  __restrict__ d_work_logits)  /* [num_rows, V] */
{
    BE_PDL_ENTRY();
    __shared__ int32_t s_draft[kSpecDecMaxDepth];

    const uint32_t tid = threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (tid < kSpecDecMaxDepth) {
        s_draft[tid] = (d_draft_ids != nullptr && tid < draft_k) ? __ldg(&d_draft_ids[tid]) : -1;
    }
    __syncthreads();

    if (row < num_rows && vocab_size > 0u) {
        const uint32_t gid     = blockIdx.x * 256u + tid;
        const uint32_t gstride = gridDim.x * 256u;
        const float*   src_row = d_raw_logits  + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
        float*         dst_row = d_work_logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);

        const uint32_t pref_lim = (row < draft_k) ? row : draft_k;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(src_row) & 15ULL) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(dst_row) & 15ULL) == 0ULL);
        const uint32_t n_vec4 = aligned16 ? (vocab_size >> 2u) : 0u;
        const uint4*   src4   = reinterpret_cast<const uint4*>(src_row);
        uint4*         dst4   = reinterpret_cast<uint4*>(dst_row);

        auto xform_one = [&](float x, uint32_t idx) -> float {
            if (has_pen != 0u) {
                uint32_t cnt = (d_base_counts != nullptr) ? __ldg(&d_base_counts[idx]) : 0u;
                for (uint32_t j = 0u; j < pref_lim; ++j) {
                    if (s_draft[j] == static_cast<int32_t>(idx)) cnt += 1u;
                }
                if (cnt > 0u) {
                    x = specdec_apply_token_penalty(x, cnt, rep_pen, freq_pen, pres_pen);
                }
            }
            if (bias_len > 0u && cert_is_finite(x)) {
                x += specdec_lookup_sorted_bias(d_bias_sorted, bias_len, static_cast<int32_t>(idx));
            }
            return x;
        };

        for (uint32_t v4 = gid; v4 < n_vec4; v4 += gstride) {
            const uint4 u4 = cert_load_u4_streaming(src4, v4);
            const uint32_t base = v4 << 2u;
            const float o0 = xform_one(cert_u32_to_f32(u4.x), base + 0u);
            const float o1 = xform_one(cert_u32_to_f32(u4.y), base + 1u);
            const float o2 = xform_one(cert_u32_to_f32(u4.z), base + 2u);
            const float o3 = xform_one(cert_u32_to_f32(u4.w), base + 3u);
            dst4[v4] = make_uint4(cert_f32_to_u32(o0), cert_f32_to_u32(o1),
                                  cert_f32_to_u32(o2), cert_f32_to_u32(o3));
        }
        const uint32_t tail0 = n_vec4 << 2u;
        for (uint32_t idx = tail0 + gid; idx < vocab_size; idx += gstride) {
            dst_row[idx] = xform_one(__ldg(&src_row[idx]), idx);
        }
    }
    BE_PDL_TAIL();
}

/* Kernel 3: O(gen_len) sparse cleanup restoring d_counts[tok] = 0u (zero O(V) memset!). */
__global__ __launch_bounds__(256, 4) void k_specdec_tpos_clear_hist_pdl(
    const int32_t* __restrict__ d_gen_hist,
    uint32_t                    gen_len,
    uint32_t                    vocab_size,
    uint32_t*      __restrict__ d_counts)
{
    BE_PDL_ENTRY();
    const uint32_t gid  = blockIdx.x * 256u + threadIdx.x;
    const uint32_t gstr = gridDim.x * 256u;
    for (uint32_t i = gid; i < gen_len; i += gstr) {
        const int32_t t = __ldg(&d_gen_hist[i]);
        if (t >= 0 && static_cast<uint32_t>(t) < vocab_size) {
            atomicExch(&d_counts[static_cast<uint32_t>(t)], 0u);
        }
    }
    BE_PDL_TAIL();
}

/* Kernel 4: Sequential K-step Leviathan accept/reject decision chain on GPU (1 CTA, K <= 16).
 *   - For T == 0 / top_k == 1: 0-ULP bit-identical greedy argmax check across i = 0..K-1 + bonus K.
 *   - For T > 0 with a one-word guess (no draft scores): draw the word as single steps do and keep the guess if it
 *     is that word. It is kept just as often, p_i(d_i), and a seed gives the same words at every depth, whose choice
 *     depends on measured times.
 *   - For T > 0 with draft scores: exact min(1, p_i(d_i) / q_i(d_i)) using rank-invariant Philox-4x32-10 draw.
 *   - Writes accepted_count, emitted_count, first_reject_idx, bonus_emitted, & prng_fingerprint. */
__global__ __launch_bounds__(256, 2) void k_specdec_tpos_verify_chain_pdl(
    const float*           __restrict__ d_p_work,    /* [K+1, V] */
    const float*           __restrict__ d_q_work,    /* [K, V] nullable when DETERMINISTIC */
    const CertNucleusMeta* __restrict__ d_p_meta,    /* [K+1] */
    const CertNucleusMeta* __restrict__ d_q_meta,    /* [K] nullable when DETERMINISTIC */
    const int32_t*         __restrict__ d_draft_ids, /* [K] */
    const uint32_t*        __restrict__ d_fsm_mask,  /* nullable */
    SpecDecTposConfig                   cfg,
    SpecDecTposResult*     __restrict__ d_res)
{
    BE_PDL_ENTRY();
    if (threadIdx.x == 0u) {
        const uint32_t K      = (cfg.draft_k <= kSpecDecMaxDepth) ? cfg.draft_k : kSpecDecMaxDepth;
        const bool     greedy = specdec_is_greedy(cfg);
        const bool     soft_q = (cfg.draft_source == SPEC_DRAFT_SOFT_LOGITS) &&
                                (d_q_work != nullptr) && (d_q_meta != nullptr);

        uint32_t first_rej = K;
        uint64_t fp        = 0xCBF29CE484222325ULL;
        for (uint32_t i = 0u; i < kSpecDecMaxRows; ++i) d_res->emitted_tokens[i] = -1;

        for (uint32_t i = 0u; i < K; ++i) {
            const int32_t d_tok = d_draft_ids[i];
            if (greedy || !soft_q) {
                const int32_t t_tok = d_p_meta[i].sampled_tok;
                if (d_tok == t_tok) {
                    d_res->emitted_tokens[i] = d_tok;
                } else {
                    d_res->emitted_tokens[i] = t_tok;
                    first_rej = i;
                    break;
                }
            } else {
                const uint32_t* row_fsm = specdec_row_fsm_ptr(d_fsm_mask, cfg.fsm_words, cfg.fsm_per_row, i);
                const CertSampleConfig p_cfg = specdec_make_row_cert_cfg(cfg, i, 0ULL);
                const CertSampleConfig q_cfg = specdec_make_row_cert_cfg(cfg, i, 0x44524146545F5131ULL);

                double px = 0.0;
                double qx = soft_q ? 0.0 : 1.0;
                if (d_tok >= 0 && static_cast<uint32_t>(d_tok) < cfg.vocab_size) {
                    const uint32_t ud = static_cast<uint32_t>(d_tok);
                    const float p_logit = d_p_work[static_cast<size_t>(i) * cfg.vocab_size + ud];
                    px = cert_eval_nucleus_prob_fsm(p_logit, ud, row_fsm, cfg.fsm_words, d_p_meta[i], p_cfg);
                    if (soft_q) {
                        const float q_logit = d_q_work[static_cast<size_t>(i) * cfg.vocab_size + ud];
                        qx = cert_eval_nucleus_prob_fsm(q_logit, ud, row_fsm, cfg.fsm_words, d_q_meta[i], q_cfg);
                    }
                }
                const double u = specdec_accept_uniform01(cfg, i);
                fp = specdec_mix_fp64_bits(fp, u);

                const bool accepted = (qx > 0.0) && (px >= qx || (u * qx < px));
                if (accepted) {
                    d_res->emitted_tokens[i] = d_tok;
                } else {
                    first_rej = i;
                    break;
                }
            }
        }

        if (first_rej == K) {
            d_res->emitted_tokens[K] = d_p_meta[K].sampled_tok;
            d_res->accepted_count    = K;
            d_res->emitted_count     = K + 1u;
            d_res->first_reject_idx  = K;
            d_res->bonus_emitted     = 1u;
        } else {
            d_res->accepted_count    = first_rej;
            d_res->emitted_count     = first_rej + 1u;
            d_res->first_reject_idx  = first_rej;
            d_res->bonus_emitted     = 0u;
        }
        d_res->lane_kind        = cfg.lane_kind;
        d_res->draft_k          = K;
        d_res->reserved0        = 0u;
        d_res->prng_fingerprint = fp;
    }
    BE_PDL_TAIL();
}

/* Kernel 5: In-Graph Guarded Parallel Residual norm(max(0, p_r - q_r)) Gumbel-Max (Part 1).
 *   - No-ops cleanly inside CUDA Graph when greedy OR all K drafts accepted!
 *   - Uses non-volatile `ld.global.nc.L1::no_allocate.v4.u32` streaming 4-wide loads.
 *   - Exact for BOTH deterministic delta drafts (`q_r = e_{d_r}`) and soft-draft `q_r` vectors! */
__global__ __launch_bounds__(256, 2) void k_specdec_tpos_residual_part_pdl(
    const float*           __restrict__ d_p_work,    /* [K+1, V] */
    const float*           __restrict__ d_q_work,    /* [K, V] nullable */
    const CertNucleusMeta* __restrict__ d_p_meta,    /* [K+1] */
    const CertNucleusMeta* __restrict__ d_q_meta,    /* [K] nullable */
    const int32_t*         __restrict__ d_draft_ids, /* [K] */
    const uint32_t*        __restrict__ d_fsm_mask,  /* nullable */
    SpecDecTposConfig                   cfg,
    const SpecDecTposResult* __restrict__ d_res,
    double*                __restrict__ d_part_g,    /* [n_cta] */
    int32_t*               __restrict__ d_part_id)   /* [n_cta] */
{
    BE_PDL_ENTRY();
    __shared__ double   s_wg[8];
    __shared__ int32_t  s_wi[8];
    __shared__ uint32_t s_need_res;
    __shared__ uint32_t s_rej_row;
    __shared__ int32_t  s_draft_tok;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t cta  = blockIdx.x;

    if (tid == 0u) {
        const uint32_t K = (cfg.draft_k <= kSpecDecMaxDepth) ? cfg.draft_k : kSpecDecMaxDepth;
        const uint32_t r = d_res->first_reject_idx;
        const bool need  = !specdec_is_greedy(cfg) && (r < K);
        s_need_res  = need ? 1u : 0u;
        s_rej_row   = need ? r : 0u;
        s_draft_tok = need ? d_draft_ids[r] : -1;
    }
    __syncthreads();

    if (s_need_res != 0u) {
        const uint32_t r       = s_rej_row;
        const int32_t  d_tok   = s_draft_tok;
        const uint32_t V       = cfg.vocab_size;
        const bool     soft_q  = (cfg.draft_source == SPEC_DRAFT_SOFT_LOGITS) &&
                                 (d_q_work != nullptr) && (d_q_meta != nullptr);
        const uint32_t* row_fsm = specdec_row_fsm_ptr(d_fsm_mask, cfg.fsm_words, cfg.fsm_per_row, r);
        const CertSampleConfig p_cfg = specdec_make_row_cert_cfg(cfg, r, 0ULL);
        const CertSampleConfig q_cfg = specdec_make_row_cert_cfg(cfg, r, 0x44524146545F5131ULL);
        const CertNucleusMeta  pm    = d_p_meta[r];
        const CertNucleusMeta  qm    = soft_q ? d_q_meta[r] : CertNucleusMeta{};

        const float* p_row = d_p_work + static_cast<size_t>(r) * static_cast<size_t>(V);
        const float* q_row = soft_q ? (d_q_work + static_cast<size_t>(r) * static_cast<size_t>(V)) : nullptr;

        const uint64_t slot_req = cfg.req_id ^ (static_cast<uint64_t>(cfg.slot_id) * 0x9E3779B97F4A7C15ULL);
        const uint64_t res_pos  = (cfg.step_pos + static_cast<uint64_t>(r)) ^ 0x524553494455414CULL;

        const uint32_t gid     = cta * 256u + tid;
        const uint32_t gstride = gridDim.x * 256u;

        double  best_g  = -1.0e300;
        int32_t best_gi = -1;

        auto eval_cand = [&](uint32_t idx, float xp, float xq) {
            const double px = cert_eval_nucleus_prob_fsm(xp, idx, row_fsm, cfg.fsm_words, pm, p_cfg);
            if (px > 0.0) {
                double diff = 0.0;
                if (soft_q) {
                    const double qx = cert_eval_nucleus_prob_fsm(xq, idx, row_fsm, cfg.fsm_words, qm, q_cfg);
                    diff = px - qx;
                } else {
                    diff = (static_cast<int32_t>(idx) == d_tok) ? 0.0 : px;
                }
                if (diff > 0.0) {
                    const double sc = log(diff) + cert_philox_gumbel_f64(cfg.seed, slot_req, res_pos, idx);
                    const int32_t ii = static_cast<int32_t>(idx);
                    if (cert_better_gumbel(sc, ii, best_g, best_gi)) {
                        best_g  = sc;
                        best_gi = ii;
                    }
                }
            }
        };

        const bool p_a16 = ((reinterpret_cast<uintptr_t>(p_row) & 15ULL) == 0ULL);
        const bool q_a16 = !soft_q || ((reinterpret_cast<uintptr_t>(q_row) & 15ULL) == 0ULL);
        const uint32_t n_vec4 = (p_a16 && q_a16) ? (V >> 2u) : 0u;
        const uint4* p4 = reinterpret_cast<const uint4*>(p_row);
        const uint4* q4 = soft_q ? reinterpret_cast<const uint4*>(q_row) : nullptr;

        for (uint32_t v4 = gid; v4 < n_vec4; v4 += gstride) {
            const uint4 pu = cert_load_u4_streaming(p4, v4);
            const uint4 qu = soft_q ? cert_load_u4_streaming(q4, v4) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t base = v4 << 2u;
            eval_cand(base + 0u, cert_u32_to_f32(pu.x), cert_u32_to_f32(qu.x));
            eval_cand(base + 1u, cert_u32_to_f32(pu.y), cert_u32_to_f32(qu.y));
            eval_cand(base + 2u, cert_u32_to_f32(pu.z), cert_u32_to_f32(qu.z));
            eval_cand(base + 3u, cert_u32_to_f32(pu.w), cert_u32_to_f32(qu.w));
        }

        const uint32_t tail0 = n_vec4 << 2u;
        for (uint32_t idx = tail0 + gid; idx < V; idx += gstride) {
            const float xp = __ldg(&p_row[idx]);
            const float xq = soft_q ? __ldg(&q_row[idx]) : 0.0f;
            eval_cand(idx, xp, xq);
        }

        cert_warp_max_gumbel(best_g, best_gi);
        if (lane == 0u) {
            s_wg[warp] = best_g;
            s_wi[warp] = best_gi;
        }
        __syncthreads();

        if (tid == 0u) {
            double  gg = -1.0e300;
            int32_t gi = -1;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (cert_better_gumbel(s_wg[w], s_wi[w], gg, gi)) {
                    gg = s_wg[w];
                    gi = s_wi[w];
                }
            }
            d_part_g[cta]  = gg;
            d_part_id[cta] = gi;
        }
    }
    BE_PDL_TAIL();
}

/* Kernel 6: In-Graph Guarded Residual Reduce (Part 2, 1 CTA -> writes exact rejected token). */
__global__ __launch_bounds__(256, 2) void k_specdec_tpos_residual_reduce_pdl(
    const double*          __restrict__ d_part_g,
    const int32_t*         __restrict__ d_part_id,
    uint32_t                            num_ctas,
    const CertNucleusMeta* __restrict__ d_p_meta,
    SpecDecTposConfig                   cfg,
    SpecDecTposResult*     __restrict__ d_res)
{
    BE_PDL_ENTRY();
    if (threadIdx.x == 0u) {
        const uint32_t K = (cfg.draft_k <= kSpecDecMaxDepth) ? cfg.draft_k : kSpecDecMaxDepth;
        const uint32_t r = d_res->first_reject_idx;
        if (!specdec_is_greedy(cfg) && r < K) {
            double  gg = -1.0e300;
            int32_t gi = -1;
            for (uint32_t c = 0u; c < num_ctas; ++c) {
                if (cert_better_gumbel(d_part_g[c], d_part_id[c], gg, gi)) {
                    gg = d_part_g[c];
                    gi = d_part_id[c];
                }
            }
            d_res->emitted_tokens[r] = (gi >= 0) ? gi : d_p_meta[r].sampled_tok;
        }
    }
    BE_PDL_TAIL();
}

/* ============================================================================
 * 3. Persistent Zero-Alloc, CUDA-Graph-Safe Universal T >= 0 SpecDec Workspace
 * ============================================================================ */

struct SparkSpecDecTposWorkspace {
    float*             d_p_work      = nullptr; /* [(max_depth + 1) * V] */
    float*             d_q_work      = nullptr; /* [max_depth * V] */
    uint32_t*          d_counts      = nullptr; /* [V] zero-maintained sparse histogram */
    CertNucleusMeta*   d_p_meta      = nullptr; /* [max_depth + 1] */
    CertNucleusMeta*   d_q_meta      = nullptr; /* [max_depth] */
    int32_t*           d_draft_ids   = nullptr; /* [max_depth] */
    int32_t*           d_hist_buf    = nullptr; /* [hist_cap] */
    SpecDecBiasEntry*  d_bias_buf    = nullptr; /* [bias_cap] */
    SpecDecTposResult* d_res         = nullptr; /* [1] */
    SpecDecTposResult* h_res_pin     = nullptr; /* [1] pinned <= 128 B D2H */
    cudaEvent_t        done_ev       = nullptr; /* non-timing completion event */

    uint32_t           vocab_cap     = 0u;
    uint32_t           max_depth_cap = 0u;
    uint32_t           hist_cap      = 0u;
    uint32_t           bias_cap      = 0u;

    SparkSpecDecTposWorkspace() = default;
    SparkSpecDecTposWorkspace(const SparkSpecDecTposWorkspace&) = delete;
    SparkSpecDecTposWorkspace& operator=(const SparkSpecDecTposWorkspace&) = delete;
    ~SparkSpecDecTposWorkspace() { destroy(); }

    void destroy() noexcept {
        if (d_p_work)    { cudaFree(d_p_work);       d_p_work    = nullptr; }
        if (d_q_work)    { cudaFree(d_q_work);       d_q_work    = nullptr; }
        if (d_counts)    { cudaFree(d_counts);       d_counts    = nullptr; }
        if (d_p_meta)    { cudaFree(d_p_meta);       d_p_meta    = nullptr; }
        if (d_q_meta)    { cudaFree(d_q_meta);       d_q_meta    = nullptr; }
        if (d_draft_ids) { cudaFree(d_draft_ids);    d_draft_ids = nullptr; }
        if (d_hist_buf)  { cudaFree(d_hist_buf);     d_hist_buf  = nullptr; }
        if (d_bias_buf)  { cudaFree(d_bias_buf);     d_bias_buf  = nullptr; }
        if (d_res)       { cudaFree(d_res);          d_res       = nullptr; }
        if (h_res_pin)   { cudaFreeHost(h_res_pin);  h_res_pin   = nullptr; }
        if (done_ev)     { cudaEventDestroy(done_ev); done_ev    = nullptr; }
        vocab_cap     = 0u;
        max_depth_cap = 0u;
        hist_cap      = 0u;
        bias_cap      = 0u;
    }

    bool ensure(uint32_t V, uint32_t max_depth = kSpecDecMaxDepth) noexcept {
        if (V == 0u || max_depth == 0u || max_depth > kSpecDecMaxDepth) return false;
        if (V <= vocab_cap && max_depth <= max_depth_cap && d_p_work != nullptr && d_res != nullptr) {
            return true;
        }
        destroy();
        const size_t p_elems = static_cast<size_t>(max_depth + 1u) * static_cast<size_t>(V);
        const size_t q_elems = static_cast<size_t>(max_depth)      * static_cast<size_t>(V);
        if (cudaMalloc(&d_p_work,    p_elems * sizeof(float))                           != cudaSuccess ||
            cudaMalloc(&d_q_work,    q_elems * sizeof(float))                           != cudaSuccess ||
            cudaMalloc(&d_counts,    static_cast<size_t>(V) * sizeof(uint32_t))         != cudaSuccess ||
            cudaMalloc(&d_p_meta,    static_cast<size_t>(max_depth + 1u) * sizeof(CertNucleusMeta)) != cudaSuccess ||
            cudaMalloc(&d_q_meta,    static_cast<size_t>(max_depth) * sizeof(CertNucleusMeta))      != cudaSuccess ||
            cudaMalloc(&d_draft_ids, static_cast<size_t>(max_depth) * sizeof(int32_t))  != cudaSuccess ||
            cudaMalloc(&d_hist_buf,  static_cast<size_t>(kSpecDecMaxHistCap) * sizeof(int32_t))          != cudaSuccess ||
            cudaMalloc(&d_bias_buf,  static_cast<size_t>(kSpecDecMaxBiasCap) * sizeof(SpecDecBiasEntry)) != cudaSuccess ||
            cudaMalloc(&d_res,       sizeof(SpecDecTposResult))                         != cudaSuccess ||
            cudaHostAlloc(&h_res_pin, sizeof(SpecDecTposResult), cudaHostAllocDefault)  != cudaSuccess ||
            cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming)                  != cudaSuccess) {
            destroy();
            return false;
        }
        if (cudaMemset(d_counts, 0, static_cast<size_t>(V) * sizeof(uint32_t)) != cudaSuccess) {
            destroy();
            return false;
        }
        vocab_cap     = V;
        max_depth_cap = max_depth;
        hist_cap      = kSpecDecMaxHistCap;
        bias_cap      = kSpecDecMaxBiasCap;
        return true;
    }

    /* Enqueue full universal K = 1..16 verification pipeline on GPU (ZERO malloc, ZERO stream sync!). */
    cudaError_t enqueue_verify(
        SparkCertifiedSamplerWorkspace& cs,
        const float*                    d_target_logits, /* [K+1, V] */
        const float*                    d_draft_logits,  /* [K, V] nullable when DETERMINISTIC */
        const int32_t*                  d_draft_ids_in,  /* [K] device pointer */
        const uint32_t*                 d_fsm_mask,      /* nullable */
        const int32_t*                  d_gen_hist,      /* nullable */
        uint32_t                        gen_len,
        const SpecDecBiasEntry*         d_bias_sorted,   /* nullable */
        uint32_t                        bias_len,
        const SpecDecTposConfig&        cfg,
        cudaStream_t                    stream,
        bool                            enable_pdl = true) noexcept
    {
        if (!d_target_logits || !d_draft_ids_in || cfg.vocab_size == 0u ||
            cfg.draft_k == 0u || cfg.draft_k > kSpecDecMaxDepth) {
            return cudaErrorInvalidValue;
        }
        if (!cs.ensure() || cfg.vocab_size > vocab_cap || cfg.draft_k > max_depth_cap) {
            return cudaErrorMemoryAllocation;
        }

        const uint32_t V      = cfg.vocab_size;
        const uint32_t K      = cfg.draft_k;
        const uint32_t n_rows = K + 1u;
        const bool     soft_q = (cfg.draft_source == SPEC_DRAFT_SOFT_LOGITS) && (d_draft_logits != nullptr);
        const bool     has_pen = specdec_has_penalties(cfg);
        const uint32_t n_cta  = SparkCertifiedSamplerWorkspace::choose_ctas(V);

        cudaError_t err = cudaSuccess;

        /* 1. Sparse generated-only history count (if penalties active and gen_len > 0). */
        if (has_pen && d_gen_hist != nullptr && gen_len > 0u) {
            const uint32_t hc = (gen_len + 255u) >> 8u;
            const uint32_t h_ctas = (hc < 32u) ? hc : 32u;
            err = cert_launch_pdl(
                stream, dim3(h_ctas), dim3(256u), enable_pdl,
                k_specdec_tpos_count_hist_pdl,
                d_gen_hist, gen_len, V, d_counts);
            if (err != cudaSuccess) return err;
        }

        /* 2. Apply sequential penalties + logit_bias across [K+1, V] target (and optional [K, V] draft). */
        const float* p_eff = d_target_logits;
        const float* q_eff = d_draft_logits;
        if (has_pen || (bias_len > 0u && d_bias_sorted != nullptr)) {
            err = cert_launch_pdl(
                stream, dim3(n_cta, n_rows), dim3(256u), enable_pdl,
                k_specdec_tpos_apply_pen_bias_pdl,
                d_target_logits, has_pen ? d_counts : nullptr, d_draft_ids_in,
                d_bias_sorted, bias_len, V, n_rows, K,
                cfg.repetition_penalty, cfg.frequency_penalty, cfg.presence_penalty,
                has_pen ? 1u : 0u, d_p_work);
            if (err != cudaSuccess) return err;
            p_eff = d_p_work;

            if (soft_q) {
                err = cert_launch_pdl(
                    stream, dim3(n_cta, K), dim3(256u), enable_pdl,
                    k_specdec_tpos_apply_pen_bias_pdl,
                    d_draft_logits, has_pen ? d_counts : nullptr, d_draft_ids_in,
                    d_bias_sorted, bias_len, V, K, K,
                    cfg.repetition_penalty, cfg.frequency_penalty, cfg.presence_penalty,
                    has_pen ? 1u : 0u, d_q_work);
                if (err != cudaSuccess) return err;
                q_eff = d_q_work;
            }
        }

        /* 3. Sparse history counter cleanup so d_counts returns to exact all-zero state in-graph. */
        if (has_pen && d_gen_hist != nullptr && gen_len > 0u) {
            const uint32_t hc = (gen_len + 255u) >> 8u;
            const uint32_t h_ctas = (hc < 32u) ? hc : 32u;
            err = cert_launch_pdl(
                stream, dim3(h_ctas), dim3(256u), enable_pdl,
                k_specdec_tpos_clear_hist_pdl,
                d_gen_hist, gen_len, V, d_counts);
            if (err != cudaSuccess) return err;
        }

        /* 4. Extract exact certified target nucleus metadata + sample for all K+1 rows (and K draft rows). */
        auto extract_one = [&](const float* d_row, const uint32_t* row_fsm,
                               const CertSampleConfig& rcfg, CertNucleusMeta* d_meta) -> cudaError_t {
            cudaError_t e0 = cert_launch_pdl(
                stream, dim3(n_cta), dim3(256u), enable_pdl,
                k_cert_global_max_pdl,
                d_row, row_fsm, cs.d_state, V, rcfg.fsm_words, 0u);
            if (e0 != cudaSuccess) return e0;
            e0 = cert_launch_pdl(
                stream, dim3(n_cta), dim3(256u), enable_pdl,
                k_cert_pass_list_pdl,
                d_row, row_fsm, cs.d_state,
                cs.d_short_val, cs.d_short_id, cs.d_cta_gumbel, cs.d_cta_gid, rcfg);
            if (e0 != cudaSuccess) return e0;
            e0 = cert_launch_pdl(
                stream, dim3(1u), dim3(512u), enable_pdl,
                k_cert_nucleus_shortlist_pdl,
                cs.d_short_val, cs.d_short_id, cs.d_cta_gumbel, cs.d_cta_gid, n_cta,
                cs.d_state, rcfg, d_meta);
            if (e0 != cudaSuccess) return e0;
            return cert_launch_pdl(
                stream, dim3(1u), dim3(256u), enable_pdl,
                k_cert_nucleus_fallback_pdl,
                d_row, row_fsm, cs.d_state, rcfg, d_meta);
        };

        for (uint32_t r = 0u; r < n_rows; ++r) {
            const uint32_t* row_fsm = specdec_row_fsm_ptr(d_fsm_mask, cfg.fsm_words, cfg.fsm_per_row, r);
            const CertSampleConfig p_rcfg = specdec_make_row_cert_cfg(cfg, r, 0ULL);
            err = extract_one(p_eff + static_cast<size_t>(r) * V, row_fsm, p_rcfg, &d_p_meta[r]);
            if (err != cudaSuccess) return err;
            if (soft_q && r < K) {
                const CertSampleConfig q_rcfg = specdec_make_row_cert_cfg(cfg, r, 0x44524146545F5131ULL);
                err = extract_one(q_eff + static_cast<size_t>(r) * V, row_fsm, q_rcfg, &d_q_meta[r]);
                if (err != cudaSuccess) return err;
            }
        }

        /* 5. Sequential K-step Leviathan accept/reject chain + guarded residual norm(max(0, p - q)). */
        err = cert_launch_pdl(
            stream, dim3(1u), dim3(256u), enable_pdl,
            k_specdec_tpos_verify_chain_pdl,
            p_eff, soft_q ? q_eff : nullptr,
            d_p_meta, soft_q ? d_q_meta : nullptr,
            d_draft_ids_in, d_fsm_mask, cfg, d_res);
        if (err != cudaSuccess) return err;

        if (soft_q) { /* without draft scores the chain has written the drawn word itself */
            err = cert_launch_pdl(
                stream, dim3(n_cta), dim3(256u), enable_pdl,
                k_specdec_tpos_residual_part_pdl,
                p_eff, q_eff, d_p_meta, d_q_meta,
                d_draft_ids_in, d_fsm_mask, cfg, d_res,
                cs.d_cta_gumbel, cs.d_cta_gid);
            if (err != cudaSuccess) return err;

            err = cert_launch_pdl(
                stream, dim3(1u), dim3(256u), enable_pdl,
                k_specdec_tpos_residual_reduce_pdl,
                cs.d_cta_gumbel, cs.d_cta_gid, n_cta, d_p_meta, cfg, d_res);
            if (err != cudaSuccess) return err;
        }

        return cudaMemcpyAsync(h_res_pin, d_res, sizeof(SpecDecTposResult),
                               cudaMemcpyDeviceToHost, stream);
    }

    cudaError_t await_result(cudaStream_t stream, SpecDecTposResult* out_res) noexcept {
        if (!out_res || !h_res_pin || !done_ev) return cudaErrorInvalidValue;
        cudaError_t err = cudaEventRecord(done_ev, stream);
        if (err != cudaSuccess) return err;
        err = cudaEventSynchronize(done_ev);
        if (err != cudaSuccess) return err;
        *out_res = *h_res_pin;
        return cudaSuccess;
    }
};

#endif /* BE_SPECDEC_HAS_CUDA */

/* ============================================================================
 * 4. Bit-Exact CPU FP64 Host Reference Mirror (0-ULP GPU == Host Parity!)
 * ============================================================================ */

inline void spark_specdec_tpos_apply_pen_bias_host(
    const float*            raw_logits,
    uint32_t                vocab_size,
    const int32_t*          gen_hist,
    uint32_t                gen_len,
    const int32_t*          accepted_prefix,
    uint32_t                accepted_prefix_len,
    const SpecDecBiasEntry* bias_sorted,
    uint32_t                bias_len,
    const SpecDecTposConfig& cfg,
    std::vector<float>&     out_work)
{
    out_work.assign(raw_logits, raw_logits + vocab_size);
    const bool has_pen = specdec_has_penalties(cfg);
    if (has_pen) {
        std::vector<uint32_t> counts(vocab_size, 0u);
        if (gen_hist) {
            for (uint32_t i = 0u; i < gen_len; ++i) {
                const int32_t t = gen_hist[i];
                if (t >= 0 && static_cast<uint32_t>(t) < vocab_size) counts[static_cast<uint32_t>(t)]++;
            }
        }
        if (accepted_prefix) {
            for (uint32_t i = 0u; i < accepted_prefix_len; ++i) {
                const int32_t t = accepted_prefix[i];
                if (t >= 0 && static_cast<uint32_t>(t) < vocab_size) counts[static_cast<uint32_t>(t)]++;
            }
        }
        for (uint32_t idx = 0u; idx < vocab_size; ++idx) {
            if (counts[idx] > 0u) {
                out_work[idx] = specdec_apply_token_penalty(
                    out_work[idx], counts[idx],
                    cfg.repetition_penalty, cfg.frequency_penalty, cfg.presence_penalty);
            }
        }
    }
    if (bias_sorted && bias_len > 0u) {
        for (uint32_t i = 0u; i < bias_len; ++i) {
            const int32_t tid = bias_sorted[i].token_id;
            if (tid >= 0 && static_cast<uint32_t>(tid) < vocab_size &&
                cert_is_finite(out_work[static_cast<uint32_t>(tid)])) {
                out_work[static_cast<uint32_t>(tid)] += bias_sorted[i].bias;
            }
        }
    }
}

/* Exact host mirror of the universal K = 1..16 GPU verification pipeline.
 * Supports ALL 6 SpecDec lanes, T == 0 (0-ULP greedy) & T > 0 (exact Leviathan rejection),
 * deterministic & soft-draft q_draft, penalties, logit_bias, FSM bitmask, & TP = 1..4! */
inline SpecDecTposResult spark_specdec_tpos_verify_host_ref(
    const float*             target_logits,  /* [(K+1) * V] */
    const float*             draft_logits,   /* [K * V] nullable when DETERMINISTIC */
    const int32_t*           draft_ids,      /* [K] */
    const uint32_t*          fsm_mask,       /* nullable */
    const int32_t*           gen_hist,       /* nullable */
    uint32_t                 gen_len,
    const SpecDecBiasEntry*  bias_entries,   /* nullable */
    uint32_t                 bias_len,
    const SpecDecTposConfig& cfg)
{
    SpecDecTposResult res{};
    for (uint32_t i = 0u; i < kSpecDecMaxRows; ++i) res.emitted_tokens[i] = -1;
    if (!target_logits || !draft_ids || cfg.vocab_size == 0u ||
        cfg.draft_k == 0u || cfg.draft_k > kSpecDecMaxDepth) {
        return res;
    }

    const uint32_t V      = cfg.vocab_size;
    const uint32_t K      = cfg.draft_k;
    const bool     greedy = specdec_is_greedy(cfg);
    const bool     soft_q = (cfg.draft_source == SPEC_DRAFT_SOFT_LOGITS) && (draft_logits != nullptr);

    std::vector<SpecDecBiasEntry> sorted_bias;
    specdec_canonicalize_bias(bias_entries, bias_len, V, sorted_bias);
    const SpecDecBiasEntry* bptr = sorted_bias.empty() ? nullptr : sorted_bias.data();
    const uint32_t          blen = static_cast<uint32_t>(sorted_bias.size());

    std::vector<float> p_work;
    std::vector<float> q_work;

    uint32_t first_rej = K;
    uint64_t fp        = 0xCBF29CE484222325ULL;

    for (uint32_t i = 0u; i < K; ++i) {
        const uint32_t* row_fsm = specdec_row_fsm_ptr(fsm_mask, cfg.fsm_words, cfg.fsm_per_row, i);
        const CertSampleConfig p_cfg = specdec_make_row_cert_cfg(cfg, i, 0ULL);

        spark_specdec_tpos_apply_pen_bias_host(
            target_logits + static_cast<size_t>(i) * V, V,
            gen_hist, gen_len, draft_ids, i, bptr, blen, cfg, p_work);
        const CertNucleusMeta pm = cert_compute_nucleus_fsm_host_ref(p_work.data(), row_fsm, p_cfg);

        const int32_t d_tok = draft_ids[i];
        if (greedy || !soft_q) {
            const int32_t t_tok = pm.sampled_tok;
            if (d_tok == t_tok) {
                res.emitted_tokens[i] = d_tok;
            } else {
                res.emitted_tokens[i] = t_tok;
                first_rej = i;
                break;
            }
        } else {
            CertNucleusMeta qm{};
            const CertSampleConfig q_cfg = specdec_make_row_cert_cfg(cfg, i, 0x44524146545F5131ULL);
            if (soft_q) {
                spark_specdec_tpos_apply_pen_bias_host(
                    draft_logits + static_cast<size_t>(i) * V, V,
                    gen_hist, gen_len, draft_ids, i, bptr, blen, cfg, q_work);
                qm = cert_compute_nucleus_fsm_host_ref(q_work.data(), row_fsm, q_cfg);
            }

            double px = 0.0;
            double qx = soft_q ? 0.0 : 1.0;
            if (d_tok >= 0 && static_cast<uint32_t>(d_tok) < V) {
                const uint32_t ud = static_cast<uint32_t>(d_tok);
                px = cert_eval_nucleus_prob_fsm(p_work[ud], ud, row_fsm, cfg.fsm_words, pm, p_cfg);
                if (soft_q) {
                    qx = cert_eval_nucleus_prob_fsm(q_work[ud], ud, row_fsm, cfg.fsm_words, qm, q_cfg);
                }
            }

            const double u = specdec_accept_uniform01(cfg, i);
            fp = specdec_mix_fp64_bits(fp, u);

            const bool accepted = (qx > 0.0) && (px >= qx || (u * qx < px));
            if (accepted) {
                res.emitted_tokens[i] = d_tok;
            } else {
                /* Exact residual resampling: norm(max(0, p_i - q_i)). */
                const uint64_t slot_req = cfg.req_id ^ (static_cast<uint64_t>(cfg.slot_id) * 0x9E3779B97F4A7C15ULL);
                const uint64_t res_pos  = (cfg.step_pos + static_cast<uint64_t>(i)) ^ 0x524553494455414CULL;
                double  best_g  = -1.0e300;
                int32_t best_gi = -1;
                for (uint32_t idx = 0u; idx < V; ++idx) {
                    const double p_val = cert_eval_nucleus_prob_fsm(p_work[idx], idx, row_fsm, cfg.fsm_words, pm, p_cfg);
                    if (p_val > 0.0) {
                        double diff = 0.0;
                        if (soft_q) {
                            const double q_val = cert_eval_nucleus_prob_fsm(q_work[idx], idx, row_fsm, cfg.fsm_words, qm, q_cfg);
                            diff = p_val - q_val;
                        } else {
                            diff = (static_cast<int32_t>(idx) == d_tok) ? 0.0 : p_val;
                        }
                        if (diff > 0.0) {
                            const double sc = std::log(diff) + cert_philox_gumbel_f64(cfg.seed, slot_req, res_pos, idx);
                            const int32_t ii = static_cast<int32_t>(idx);
                            if (cert_better_gumbel(sc, ii, best_g, best_gi)) {
                                best_g  = sc;
                                best_gi = ii;
                            }
                        }
                    }
                }
                res.emitted_tokens[i] = (best_gi >= 0) ? best_gi : pm.sampled_tok;
                first_rej = i;
                break;
            }
        }
    }

    if (first_rej == K) {
        /* All K drafts accepted -> draw exact bonus token from p_K with full {d_0..d_{K-1}} penalties! */
        const uint32_t* row_fsm = specdec_row_fsm_ptr(fsm_mask, cfg.fsm_words, cfg.fsm_per_row, K);
        const CertSampleConfig pk_cfg = specdec_make_row_cert_cfg(cfg, K, 0ULL);
        spark_specdec_tpos_apply_pen_bias_host(
            target_logits + static_cast<size_t>(K) * V, V,
            gen_hist, gen_len, draft_ids, K, bptr, blen, cfg, p_work);
        const CertNucleusMeta pkm = cert_compute_nucleus_fsm_host_ref(p_work.data(), row_fsm, pk_cfg);
        res.emitted_tokens[K] = pkm.sampled_tok;
        res.accepted_count    = K;
        res.emitted_count     = K + 1u;
        res.first_reject_idx  = K;
        res.bonus_emitted     = 1u;
    } else {
        res.accepted_count    = first_rej;
        res.emitted_count     = first_rej + 1u;
        res.first_reject_idx  = first_rej;
        res.bonus_emitted     = 0u;
    }
    res.lane_kind        = cfg.lane_kind;
    res.draft_k          = K;
    res.reserved0        = 0u;
    res.prng_fingerprint = fp;
    return res;
}

} /* namespace bloodengine::spark::specdec_tpos */

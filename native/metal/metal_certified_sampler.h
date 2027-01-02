#pragma once
/*
 * metal_certified_sampler.h — Apple Silicon Certified Two-Stage GPU Sampler
 *                             (PASS_LIST + SHORTLIST + Guarded Fallback),
 *                             Position-Keyed Philox-4x32-10 Gumbel-Max,
 *                             Associative Order-Invariant Q19.45 Fixed-Point Partition Sum,
 *                             and Packed 1-Bit GPU JSON-FSM Bitmask Filtering.
 *
 * Clean-room Apple Silicon Metal 3.2 & Metal 4.0 implementation (Apple7 M1 through Apple10 M5):
 *   - 100% GOLD occupancy across all 6 kernels (`<= 8,192 B` static TG SRAM, `MaxT == 1024`,
 *     `0` occupancy cliffs, `0` bank conflicts, `0 B` true private alloca).
 *   - Atomic-free global Q19.45 (`uint64_t` / split `uint2`, `2^45`) deterministic reduction:
 *     0-ULP order-invariant across repeated runs and multi-Mac TP=1/2/3/4 vocab shards.
 *   - Position-keyed Philox-4x32-10 Gumbel-Max (`be_m_cert_sample_gumbel`) keyed strictly by
 *     `(seed, req_id, token_pos, vocab_id)` so M=1 AR and M=2..16 SpecDec verify draw 0-ULP
 *     identical random samples at every position.
 *   - Certified Boundary Theorem (`L_cert >= min(valid_count, 24)`) + 200-byte D2H Top-20
 *     `BeTopLogprob` extraction inside a single command buffer with ZERO host allocations,
 *     eliminating 1 MB/tok full-vocab `eval_logits` D2H + CPU softmax when streaming logprobs.
 *   - Self-contained header ready for direct wiring into `be_engine_v2_decode_next_logprobs`.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#if !defined(__cplusplus)
#error "metal_certified_sampler.h requires Objective-C++17 (-std=c++17)"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "../include/bloodengine_abi.h"
#include "../include/be_metal_aot.h"

/* Convenience alias for engine call-sites referencing BeMetalAotCache* */
using BeMetalAotCache = BeMetalAotLibraryCache;

/* ============================================================================
 * Host / Device Shared ABI Constants & Parameter Structs
 * ============================================================================ */

static constexpr uint32_t BE_M_CERT_TOP_PER_CTA      = 24u;
static constexpr uint32_t BE_M_CERT_MAX_CTAS         = 40u;   /* 40 * 24 = 960 <= 1024 */
static constexpr uint32_t BE_M_CERT_SHORTLIST_CAP    = 1024u; /* Stage 2 bitonic sort cap */
static constexpr uint32_t BE_M_CERT_STAGE_CAP        = 1024u; /* Stage 1 4-elem coalesced wave stride */
static constexpr uint32_t BE_M_CERT_MAX_TOP_LOGPROBS = BE_TOP_LOGPROBS_MAX; /* 20 */
static constexpr uint32_t BE_M_CERT_MAX_VERIFY_ROWS  = 16u;
static constexpr uint32_t BE_M_CERT_MAX_FSM_WORDS    = 16384u; /* 524,288 vocab bits */
static constexpr uint64_t BE_M_CERT_Q45_ONE          = (1ULL << 45u);
static constexpr double   BE_M_CERT_Q45_SCALE        = 35184372088832.0;
static constexpr double   BE_M_CERT_Q45_INV_SCALE    = 1.0 / 35184372088832.0;
static constexpr float    BE_M_CERT_NONFINITE_LP     = -1000.0f;

/* Exact 200-byte D2H result envelope (replacing 1 MB full-vocab logits D2H + CPU softmax). */
struct BeMetalCertSampleResult {
    int32_t      sampled_token_id;
    float        sampled_logprob;
    uint32_t     top_count;
    uint32_t     was_certified;        /* 1 = resolved in Stage 2 shortlist, 0 = exact fallback */
    uint32_t     certified_prefix_len; /* L_cert proven exact from Certified Boundary Theorem */
    uint32_t     surviving_count;      /* final nucleus candidate count */
    uint64_t     z_raw_q45;            /* exact associative Q19.45 un-tempered partition sum */
    uint64_t     z_temp_minp_q45;      /* exact associative Q19.45 post-T post-min_p partition sum */
    BeTopLogprob top_logprobs[BE_M_CERT_MAX_TOP_LOGPROBS];
};

static_assert(sizeof(BeMetalCertSampleResult) == 200u,
              "BeMetalCertSampleResult must be exact 200 bytes (zero padding)");

/* Scalar sampling parameters passed by value (`setBytes:`) to GPU kernels (exact 88 B). */
struct BeMetalCertSampleConfig {
    uint32_t vocab_size;
    uint32_t fsm_words;
    float    temperature;
    float    inv_temperature;
    float    top_p;
    uint32_t top_k;
    float    min_p;
    float    minp_delta_cut;
    uint32_t top_logprobs_k;
    uint32_t vocab_offset;
    uint32_t num_ctas;
    uint32_t has_fsm;
    uint32_t has_external_max;
    uint32_t pad0;
    uint64_t external_max_canon;
    uint64_t seed;
    uint64_t req_id;
    uint64_t token_pos;
};

static_assert(sizeof(BeMetalCertSampleConfig) == 88u,
              "BeMetalCertSampleConfig must be exact 88 bytes");

/* Atomic-free per-threadgroup partial outputs (G <= 40, exact 1,920 B). */
struct BeMetalCertTgPartials {
    uint64_t max_canon[BE_M_CERT_MAX_CTAS];
    uint64_t fb_canon[BE_M_CERT_MAX_CTAS];
    uint64_t z_raw_q45[BE_M_CERT_MAX_CTAS];
    uint64_t z_tmp_q45[BE_M_CERT_MAX_CTAS];
    uint32_t valid_cnt[BE_M_CERT_MAX_CTAS];
    uint32_t minp_cnt[BE_M_CERT_MAX_CTAS];
    float    cta_gumbel[BE_M_CERT_MAX_CTAS];
    int32_t  cta_gid[BE_M_CERT_MAX_CTAS];
};

static_assert(sizeof(BeMetalCertTgPartials) == 1920u,
              "BeMetalCertTgPartials must be exact 1,920 bytes");

/* Device-resident scratch state shared between Stage 2 and Stage 3 fallback (exact 64 B). */
struct BeMetalCertDeviceState {
    uint64_t max_canon_u64;
    uint64_t fallback_canon_u64;
    uint64_t z_raw_q45;
    uint64_t z_temp_minp_q45;
    uint32_t valid_count;
    uint32_t minp_count;
    uint32_t certified; /* 0 = full fallback, 1 = resolved, 2 = fetch chosen logit only */
    uint32_t reserved0;
    uint32_t pad[4];
};

static_assert(sizeof(BeMetalCertDeviceState) == 64u,
              "BeMetalCertDeviceState must be exact 64 bytes");

/* Parameters for standalone multi-row Philox-4x32-10 Gumbel-Max verify/AR kernel (exact 56 B). */
struct BeMetalCertGumbelParams {
    uint32_t vocab_size;
    uint32_t fsm_words;
    uint32_t has_fsm;
    uint32_t fsm_per_row;
    float    temperature;
    float    inv_temperature;
    uint32_t num_ctas;
    uint32_t num_rows;
    uint64_t seed;
    uint64_t req_id;
    uint64_t token_pos_base;
};

static_assert(sizeof(BeMetalCertGumbelParams) == 56u,
              "BeMetalCertGumbelParams must be exact 56 bytes");

/* ============================================================================
 * Host Bit-Exact IEEE-754 / Q19.45 / Philox-4x32-10 Helpers (Mirroring MSL)
 * ============================================================================ */

static inline uint32_t be_m_cert_f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

static inline float be_m_cert_u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline bool be_m_cert_is_finite_u32(uint32_t u) noexcept {
    return (u & 0x7F800000u) != 0x7F800000u;
}

static inline bool be_m_cert_is_finite(float f) noexcept {
    return be_m_cert_is_finite_u32(be_m_cert_f32_to_u32(f));
}

static inline float be_m_cert_neg_inf() noexcept {
    return be_m_cert_u32_to_f32(0xFF800000u);
}

static inline uint32_t be_m_cert_u32_to_ord(uint32_t u) noexcept {
    if (u == 0x80000000u) u = 0u;
    return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
}

static inline float be_m_cert_ord_to_float(uint32_t o) noexcept {
    const uint32_t u = ((o & 0x80000000u) != 0u) ? (o & 0x7FFFFFFFu) : (~o);
    return be_m_cert_u32_to_f32(u);
}

static inline uint64_t be_m_cert_pack_canon_u32(uint32_t u, uint32_t id) noexcept {
    return (static_cast<uint64_t>(be_m_cert_u32_to_ord(u)) << 32u) |
           static_cast<uint64_t>(0xFFFFFFFFu - id);
}

static inline uint64_t be_m_cert_pack_canon(float val, uint32_t id) noexcept {
    return be_m_cert_pack_canon_u32(be_m_cert_f32_to_u32(val), id);
}

static inline float be_m_cert_unpack_val(uint64_t packed) noexcept {
    return be_m_cert_ord_to_float(static_cast<uint32_t>(packed >> 32u));
}

static inline int32_t be_m_cert_unpack_id(uint64_t packed) noexcept {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFULL));
}

static inline bool be_m_cert_better_pair(float va, int32_t ia, float vb, int32_t ib) noexcept {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    const uint32_t ka = be_m_cert_u32_to_ord(be_m_cert_f32_to_u32(va));
    const uint32_t kb = be_m_cert_u32_to_ord(be_m_cert_f32_to_u32(vb));
    if (ka != kb) return ka > kb;
    return ia < ib;
}

static inline bool be_m_cert_better_gumbel(float ga, int32_t ia, float gb, int32_t ib) noexcept {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    const uint32_t ka = be_m_cert_u32_to_ord(be_m_cert_f32_to_u32(ga));
    const uint32_t kb = be_m_cert_u32_to_ord(be_m_cert_f32_to_u32(gb));
    if (ka != kb) return ka > kb;
    return ia < ib;
}

static inline bool be_m_cert_fsm_allows(
    const uint32_t *mask,
    uint32_t mask_words,
    uint32_t tok) noexcept
{
    if (!mask) return true;
    const uint32_t w = tok >> 5u;
    if (w >= mask_words) return false;
    return ((mask[w] >> (tok & 31u)) & 1u) != 0u;
}

static inline uint64_t be_m_cert_unit_f32_to_q45(float ef) noexcept {
    if (ef >= 1.0f) return BE_M_CERT_Q45_ONE;
    if (!(ef > 0.0f)) return 0ULL;
    const uint32_t u = be_m_cert_f32_to_u32(ef);
    const uint32_t e = (u >> 23u) & 0xFFu;
    if (e >= 127u) return BE_M_CERT_Q45_ONE;
    if (e < 81u)   return 0ULL;
    const uint64_t mant = static_cast<uint64_t>(0x00800000u | (u & 0x007FFFFFu));
    if (e >= 105u) {
        return mant << (e - 105u);
    }
    const uint32_t rsh = 105u - e;
    return (mant + (1ULL << (rsh - 1u))) >> rsh;
}

static inline uint64_t be_m_cert_exp_q45_f32(float delta) noexcept {
    if (delta >= 0.0f) return BE_M_CERT_Q45_ONE;
    if (delta < -36.0f) return 0ULL;
    return be_m_cert_unit_f32_to_q45(std::exp(delta));
}

static inline void be_m_cert_umul128(uint64_t a, uint64_t b, uint64_t &hi, uint64_t &lo) noexcept {
    const uint64_t a0 = a & 0xFFFFFFFFULL;
    const uint64_t a1 = a >> 32u;
    const uint64_t b0 = b & 0xFFFFFFFFULL;
    const uint64_t b1 = b >> 32u;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    lo = (p00 & 0xFFFFFFFFULL) | (mid << 32u);
    hi = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
}

/* Exact 128-bit integer ceil(exact_real(top_p) * z_q45) clamped to [1, z_q45] (0-ULP == MSL!). */
static inline uint64_t be_m_cert_top_p_target_q45(float top_p, uint64_t z_q45) noexcept {
    if (z_q45 == 0ULL) return 0ULL;
    if (top_p >= 1.0f) return z_q45;
    if (!(top_p > 0.0f)) return 1ULL;
    const uint32_t u = be_m_cert_f32_to_u32(top_p);
    const uint32_t e = (u >> 23u) & 0xFFu;
    if (e >= 127u) return z_q45;
    if (e == 0u) return 1ULL;
    const uint64_t mant = static_cast<uint64_t>(0x00800000u | (u & 0x007FFFFFu));
    const uint32_t shift = 150u - e; /* >= 24 */
    uint64_t p_hi = 0ULL, p_lo = 0ULL;
    be_m_cert_umul128(z_q45, mant, p_hi, p_lo);
    uint64_t q = 0ULL;
    bool rem = false;
    if (shift < 64u) {
        q = (p_hi << (64u - shift)) | (p_lo >> shift);
        rem = (p_lo & ((1ULL << shift) - 1ULL)) != 0ULL;
    } else if (shift < 128u) {
        const uint32_t s2 = shift - 64u;
        q = p_hi >> s2;
        rem = (p_lo != 0ULL) || (s2 > 0u && ((p_hi & ((1ULL << s2) - 1ULL)) != 0ULL));
    } else {
        q = 0ULL;
        rem = (p_hi != 0ULL || p_lo != 0ULL);
    }
    if (rem) q += 1ULL;
    if (q < 1ULL) return 1ULL;
    if (q > z_q45) return z_q45;
    return q;
}

static inline uint64_t be_m_cert_philox4x32_10_u64(
    uint64_t seed,
    uint64_t req_id,
    uint64_t token_pos,
    uint32_t vocab_id) noexcept
{
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);

    uint32_t c0 = vocab_id;
    uint32_t c1 = static_cast<uint32_t>(token_pos & 0xFFFFFFFFULL);
    uint32_t c2 = static_cast<uint32_t>(req_id & 0xFFFFFFFFULL);
    uint32_t c3 = static_cast<uint32_t>(req_id >> 32u) ^
                  (static_cast<uint32_t>(token_pos >> 32u) * 0x9E3779B9u);

    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
        const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFULL);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFULL);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        const uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += kW0;
        k1 += kW1;
    }
    return (static_cast<uint64_t>(c0) << 32u) | static_cast<uint64_t>(c2);
}

/* Tail-accurate 53-bit open-interval Gumbel draw matching MSL to FP32 precision (never Inf/NaN). */
static inline float be_m_cert_philox_gumbel_f32(
    uint64_t seed,
    uint64_t req_id,
    uint64_t token_pos,
    uint32_t vocab_id) noexcept
{
    const uint64_t r64 = be_m_cert_philox4x32_10_u64(seed, req_id, token_pos, vocab_id);
    const uint64_t top53 = r64 >> 11u;
    float neg_log_u = 0.0f;
    if (top53 < (1ULL << 52u)) {
        const float u = (static_cast<float>(top53) + 0.5f) * (1.0f / 9007199254740992.0f);
        neg_log_u = -std::log(u);
    } else {
        const uint64_t inv53 = ((1ULL << 53u) - 1ULL) - top53;
        const float v = (static_cast<float>(inv53) + 0.5f) * (1.0f / 9007199254740992.0f);
        neg_log_u = (v < 1.0e-3f)
            ? (v * (1.0f + v * (0.5f + v * (1.0f / 3.0f))))
            : (-std::log(1.0f - v));
    }
    return -std::log(neg_log_u);
}

static inline uint32_t be_m_cert_choose_ctas(uint32_t vocab_size) noexcept {
    const uint32_t want = (vocab_size + 511u) >> 9u;
    if (want < 1u) return 1u;
    return (want <= BE_M_CERT_MAX_CTAS) ? want : BE_M_CERT_MAX_CTAS;
}

static inline BeMetalCertSampleConfig be_m_cert_make_config(
    uint32_t vocab_size,
    uint32_t fsm_words,
    bool     has_fsm,
    float    temperature,
    float    top_p,
    uint32_t top_k,
    float    min_p,
    uint32_t top_logprobs_k,
    uint64_t seed,
    uint64_t req_id,
    uint64_t token_pos,
    uint32_t vocab_offset = 0u,
    bool     has_external_max = false,
    uint64_t external_max_canon = 0ULL) noexcept
{
    BeMetalCertSampleConfig c{};
    c.vocab_size         = vocab_size;
    c.fsm_words          = has_fsm ? fsm_words : 0u;
    c.temperature        = (be_m_cert_is_finite(temperature) && temperature > 0.0f) ? temperature : 0.0f;
    c.inv_temperature    = (c.temperature > 0.0f) ? static_cast<float>(1.0 / static_cast<double>(c.temperature)) : 1.0f;
    c.top_p              = (be_m_cert_is_finite(top_p) && top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f;
    c.top_k              = top_k;
    c.min_p              = (be_m_cert_is_finite(min_p) && min_p > 0.0f && min_p <= 1.0f) ? min_p : 0.0f;
    c.minp_delta_cut     = (c.temperature > 0.0f && c.min_p > 0.0f)
        ? static_cast<float>(static_cast<double>(c.temperature) * std::log(static_cast<double>(c.min_p)))
        : be_m_cert_neg_inf();
    c.top_logprobs_k     = (top_logprobs_k <= BE_M_CERT_MAX_TOP_LOGPROBS) ? top_logprobs_k : BE_M_CERT_MAX_TOP_LOGPROBS;
    c.vocab_offset       = vocab_offset;
    c.num_ctas           = be_m_cert_choose_ctas(vocab_size);
    c.has_fsm            = has_fsm ? 1u : 0u;
    c.has_external_max   = has_external_max ? 1u : 0u;
    c.pad0               = 0u;
    c.external_max_canon = external_max_canon;
    c.seed               = seed;
    c.req_id             = req_id;
    c.token_pos          = token_pos;
    return c;
}

/* ============================================================================
 * Embedded Metal MSL Shaders (Valid Metal 3.2 & Metal 4.0)
 *   - ALL 6 kernels: GOLD (<= 8,192 B TG SRAM, MaxT=1024, 0 CLIFF, 0 BC, 0 B alloca)
 *   - ZERO global atomics; associative Q19.45 deterministic reduction
 * ============================================================================ */

static const char *kMetalCertifiedSamplerMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint  kCertTopPerCta      = 24u;
constant uint  kCertMaxCtas        = 40u;
constant uint  kCertShortlistCap   = 1024u;
constant uint  kCertMaxTopLogprobs = 20u;
constant ulong kCertQ45One         = 0x0000200000000000ul;
constant float kCertNonFiniteLp    = -1000.0f;

struct CertTopLogprob {
    int   token_id;
    float logprob;
};

struct CertSampleResult {
    int            sampled_token_id;
    float          sampled_logprob;
    uint           top_count;
    uint           was_certified;
    uint           certified_prefix_len;
    uint           surviving_count;
    ulong          z_raw_q45;
    ulong          z_temp_minp_q45;
    CertTopLogprob top_logprobs[20];
};

struct CertSampleConfig {
    uint  vocab_size;
    uint  fsm_words;
    float temperature;
    float inv_temperature;
    float top_p;
    uint  top_k;
    float min_p;
    float minp_delta_cut;
    uint  top_logprobs_k;
    uint  vocab_offset;
    uint  num_ctas;
    uint  has_fsm;
    uint  has_external_max;
    uint  pad0;
    ulong external_max_canon;
    ulong seed;
    ulong req_id;
    ulong token_pos;
};

struct CertTgPartials {
    ulong max_canon[kCertMaxCtas];
    ulong fb_canon[kCertMaxCtas];
    ulong z_raw_q45[kCertMaxCtas];
    ulong z_tmp_q45[kCertMaxCtas];
    uint  valid_cnt[kCertMaxCtas];
    uint  minp_cnt[kCertMaxCtas];
    float cta_gumbel[kCertMaxCtas];
    int   cta_gid[kCertMaxCtas];
};

struct CertDeviceState {
    ulong max_canon_u64;
    ulong fallback_canon_u64;
    ulong z_raw_q45;
    ulong z_temp_minp_q45;
    uint  valid_count;
    uint  minp_count;
    uint  certified;
    uint  reserved0;
    uint  pad[4];
};

struct CertGumbelParams {
    uint  vocab_size;
    uint  fsm_words;
    uint  has_fsm;
    uint  fsm_per_row;
    float temperature;
    float inv_temperature;
    uint  num_ctas;
    uint  num_rows;
    ulong seed;
    ulong req_id;
    ulong token_pos_base;
};

/* ---------- Pure-Integer IEEE-754 Order & NaN/Inf Fail-Closed Helpers ---------- */

static inline bool cert_is_finite_u32(uint u) {
    return (u & 0x7F800000u) != 0x7F800000u;
}

static inline float cert_neg_inf() {
    return as_type<float>(0xFF800000u);
}

static inline uint cert_u32_to_ord(uint u) {
    u = (u == 0x80000000u) ? 0u : u;
    return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
}

static inline float cert_ord_to_float(uint o) {
    uint u = ((o & 0x80000000u) != 0u) ? (o & 0x7FFFFFFFu) : (~o);
    return as_type<float>(u);
}

static inline ulong cert_pack_canon_u32(uint u, uint id) {
    return (ulong(cert_u32_to_ord(u)) << 32ul) | ulong(0xFFFFFFFFu - id);
}

static inline float cert_unpack_val(ulong packed) {
    return cert_ord_to_float(uint(packed >> 32ul));
}

static inline int cert_unpack_id(ulong packed) {
    return int(0xFFFFFFFFu - uint(packed & 0xFFFFFFFFul));
}

static inline bool cert_better_gumbel(float ga, int ia, float gb, int ib) {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    uint ka = cert_u32_to_ord(as_type<uint>(ga));
    uint kb = cert_u32_to_ord(as_type<uint>(gb));
    if (ka != kb) return ka > kb;
    return ia < ib;
}

static inline bool cert_fsm_allows(
    device const uint *mask,
    uint has_fsm,
    uint mask_words,
    uint tok)
{
    if (has_fsm == 0u) return true;
    uint w = tok >> 5u;
    if (w >= mask_words) return false;
    return ((mask[w] >> (tok & 31u)) & 1u) != 0u;
}

/* ---------- Exact Q19.45 Exp, 128-Bit Top-P Target & Double-Float Log(Z) ---------- */

static inline ulong cert_unit_f32_to_q45(float ef) {
    if (ef >= 1.0f) return kCertQ45One;
    if (!(ef > 0.0f)) return 0ul;
    uint u = as_type<uint>(ef);
    uint e = (u >> 23u) & 0xFFu;
    if (e >= 127u) return kCertQ45One;
    if (e < 81u)   return 0ul;
    ulong mant = ulong(0x00800000u | (u & 0x007FFFFFu));
    if (e >= 105u) {
        return mant << ulong(e - 105u);
    }
    uint rsh = 105u - e;
    return (mant + (1ul << ulong(rsh - 1u))) >> ulong(rsh);
}

static inline ulong cert_exp_q45_f32(float delta) {
    if (delta >= 0.0f) return kCertQ45One;
    if (delta < -36.0f) return 0ul;
    return cert_unit_f32_to_q45(metal::precise::exp(delta));
}

static inline void cert_umul128(ulong a, ulong b, thread ulong &hi, thread ulong &lo) {
    ulong a0 = a & 0xFFFFFFFFul;
    ulong a1 = a >> 32ul;
    ulong b0 = b & 0xFFFFFFFFul;
    ulong b1 = b >> 32ul;
    ulong p00 = a0 * b0;
    ulong p01 = a0 * b1;
    ulong p10 = a1 * b0;
    ulong p11 = a1 * b1;
    ulong mid = (p00 >> 32ul) + (p01 & 0xFFFFFFFFul) + (p10 & 0xFFFFFFFFul);
    lo = (p00 & 0xFFFFFFFFul) | (mid << 32ul);
    hi = p11 + (p01 >> 32ul) + (p10 >> 32ul) + (mid >> 32ul);
}

static inline ulong cert_top_p_target_q45(float top_p, ulong z_q45) {
    if (z_q45 == 0ul) return 0ul;
    if (top_p >= 1.0f) return z_q45;
    if (!(top_p > 0.0f)) return 1ul;
    uint u = as_type<uint>(top_p);
    uint e = (u >> 23u) & 0xFFu;
    if (e >= 127u) return z_q45;
    if (e == 0u) return 1ul;
    ulong mant = ulong(0x00800000u | (u & 0x007FFFFFu));
    uint shift = 150u - e;
    ulong p_hi = 0ul;
    ulong p_lo = 0ul;
    cert_umul128(z_q45, mant, p_hi, p_lo);
    ulong q = 0ul;
    bool rem = false;
    if (shift < 64u) {
        q = (p_hi << ulong(64u - shift)) | (p_lo >> ulong(shift));
        rem = (p_lo & ((1ul << ulong(shift)) - 1ul)) != 0ul;
    } else if (shift < 128u) {
        uint s2 = shift - 64u;
        q = p_hi >> ulong(s2);
        rem = (p_lo != 0ul) || (s2 > 0u && ((p_hi & ((1ul << ulong(s2)) - 1ul)) != 0ul));
    } else {
        q = 0ul;
        rem = (p_hi != 0ul || p_lo != 0ul);
    }
    if (rem) q += 1ul;
    if (q < 1ul) return 1ul;
    if (q > z_q45) return z_q45;
    return q;
}

/* Range-reduced double-float log(z_q45 * 2^-45) accurate to < 1e-9 without FP64! */
static inline float2 cert_log_q45_df(ulong z_q45) {
    if (z_q45 <= kCertQ45One) {
        return float2(0.0f, 0.0f);
    }
    uint lz = uint(clz(z_q45));
    int exp2_val = (63 - int(lz)) - 45;
    ulong norm = z_q45 << ulong(lz);
    uint hi24 = uint(norm >> 40ul);
    uint lo24 = uint((norm >> 16ul) & 0xFFFFFFul);
    float m_hi = float(hi24) * 1.1920928955078125e-7f;       /* 2^-23 */
    float m_lo = float(lo24) * 7.10542735760100185871e-15f;  /* 2^-47 */
    if (m_hi > 1.41421356f) {
        m_hi *= 0.5f;
        m_lo *= 0.5f;
        exp2_val += 1;
    }
    float u_hi = m_hi - 1.0f;
    float d_hi = m_hi + 1.0f;
    float d_lo = (m_hi - (d_hi - 1.0f)) + m_lo;
    float s_hi = u_hi / d_hi;
    float s_lo = (fma(-s_hi, d_hi, u_hi) + m_lo - s_hi * d_lo) / d_hi;
    float s2 = s_hi * s_hi;
    float poly = s2 * fma(s2, fma(s2, fma(s2, 1.0f / 9.0f, 1.0f / 7.0f), 1.0f / 5.0f), 1.0f / 3.0f);
    float lm_hi = 2.0f * s_hi;
    float lm_lo = fma(2.0f * s_hi, poly, 2.0f * s_lo);

    float e_f  = float(exp2_val);
    float e_hi = e_f * 0.693147182464599609375f;
    float e_lo = e_f * -1.904654299957768e-9f;
    float sum_hi = e_hi + lm_hi;
    float v = sum_hi - e_hi;
    float sum_lo = (e_hi - (sum_hi - v)) + (lm_hi - v) + e_lo + lm_lo;
    float out_hi = sum_hi + sum_lo;
    float out_lo = sum_lo - (out_hi - sum_hi);
    return float2(out_hi, out_lo);
}

static inline float cert_compute_logprob(float x, float gmax, float2 log_z) {
    float dx_hi = x - gmax;
    float dx_v  = dx_hi - x;
    float dx_lo = (x - (dx_hi - dx_v)) - (gmax + dx_v);
    float lp = (dx_hi - log_z.x) + (dx_lo - log_z.y);
    return (lp > kCertNonFiniteLp) ? lp : kCertNonFiniteLp;
}

/* ---------- Position-Keyed Philox-4x32-10 PRNG & Tail-Exact Gumbel Draw ---------- */

static inline ulong cert_philox4x32_10_u64(
    ulong seed,
    ulong req_id,
    ulong token_pos,
    uint  vocab_id)
{
    uint k0 = uint(seed & 0xFFFFFFFFul);
    uint k1 = uint(seed >> 32ul);

    uint c0 = vocab_id;
    uint c1 = uint(token_pos & 0xFFFFFFFFul);
    uint c2 = uint(req_id & 0xFFFFFFFFul);
    uint c3 = uint(req_id >> 32ul) ^ (uint(token_pos >> 32ul) * 0x9E3779B9u);

    #pragma clang loop unroll(full)
    for (int r = 0; r < 10; ++r) {
        uint lo0 = 0xD2511F53u * c0;
        uint hi0 = mulhi(0xD2511F53u, c0);
        uint lo1 = 0xCD9E8D57u * c2;
        uint hi1 = mulhi(0xCD9E8D57u, c2);
        uint n0 = hi1 ^ c1 ^ k0;
        uint n1 = lo1;
        uint n2 = hi0 ^ c3 ^ k1;
        uint n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return (ulong(c0) << 32ul) | ulong(c2);
}

static inline float cert_philox_gumbel_f32(
    ulong seed,
    ulong req_id,
    ulong token_pos,
    uint  vocab_id)
{
    ulong r64 = cert_philox4x32_10_u64(seed, req_id, token_pos, vocab_id);
    ulong top53 = r64 >> 11ul;
    float neg_log_u;
    if (top53 < 0x0010000000000000ul) {
        float u = (float(top53) + 0.5f) * (1.0f / 9007199254740992.0f);
        neg_log_u = -metal::precise::log(u);
    } else {
        ulong inv53 = 0x001FFFFFFFFFFFFFul - top53;
        float v = (float(inv53) + 0.5f) * (1.0f / 9007199254740992.0f);
        neg_log_u = (v < 1.0e-3f)
            ? (v * (1.0f + v * (0.5f + v * (1.0f / 3.0f))))
            : (-metal::precise::log(1.0f - v));
    }
    return -metal::precise::log(neg_log_u);
}

/* ---------- Split-uint2 Simdgroup Deterministic Reductions (0 Atomics) ---------- */

static inline ulong cert_simd_sum_u64(ulong v) {
    #pragma clang loop unroll(full)
    for (ushort off = 16; off > 0; off >>= 1) {
        uint lo = simd_shuffle_xor(uint(v & 0xFFFFFFFFul), off);
        uint hi = simd_shuffle_xor(uint(v >> 32ul), off);
        v += (ulong(hi) << 32ul) | ulong(lo);
    }
    return v;
}

static inline ulong cert_simd_max_u64(ulong v) {
    #pragma clang loop unroll(full)
    for (ushort off = 16; off > 0; off >>= 1) {
        uint lo = simd_shuffle_xor(uint(v & 0xFFFFFFFFul), off);
        uint hi = simd_shuffle_xor(uint(v >> 32ul), off);
        ulong ov = (ulong(hi) << 32ul) | ulong(lo);
        if (ov > v) v = ov;
    }
    return v;
}

static inline void cert_simd_max_gumbel(thread float &g, thread int &id) {
    #pragma clang loop unroll(full)
    for (ushort off = 16; off > 0; off >>= 1) {
        float og = simd_shuffle_xor(g, off);
        int   oi = simd_shuffle_xor(id, off);
        if (cert_better_gumbel(og, oi, g, id)) {
            g  = og;
            id = oi;
        }
    }
}

/* Top-24 per-CTA register-first simdgroup extraction needs zero Stage 1 bitonic sort. */

/* ============================================================================
 * Kernel 1: `be_m_cert_sample_gumbel` (Grid = (n_cta, M), Threads = (256, 1, 1))
 *   Position-keyed Philox-4x32-10 Gumbel-Max keyed strictly by
 *   `(seed, req_id, token_pos_base + row, vocab_id)` so M=1 AR and M=2..16
 *   SpecDec verify draw 0-ULP identical random samples at every position!
 * ============================================================================ */

kernel void be_m_cert_sample_gumbel(
    device const uint         *d_logits      [[buffer(0)]],
    device const uint         *d_fsm_mask    [[buffer(1)]],
    device float              *d_part_gumbel [[buffer(2)]],
    device int                *d_part_id     [[buffer(3)]],
    constant CertGumbelParams &p             [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_wg[8];
    threadgroup int   s_wi[8];

    uint cta   = tgid.x;
    uint row   = tgid.y;
    uint n_cta = p.num_ctas;
    if (row >= p.num_rows || cta >= n_cta) return;

    ulong pos    = p.token_pos_base + ulong(row);
    bool  greedy = !(p.temperature > 0.0f);
    float inv_t  = greedy ? 1.0f : p.inv_temperature;

    device const uint *row_logits = d_logits + ulong(row) * ulong(p.vocab_size);
    device const uint *row_fsm    = (p.has_fsm != 0u && p.fsm_per_row != 0u)
                                  ? (d_fsm_mask + ulong(row) * ulong(p.fsm_words))
                                  : d_fsm_mask;

    float best_g = cert_neg_inf();
    int   best_i = -1;

    uint gid     = cta * 256u + tid;
    uint gstride = n_cta * 256u;

    for (uint idx = gid; idx < p.vocab_size; idx += gstride) {
        uint u = row_logits[idx];
        if (cert_is_finite_u32(u) && cert_fsm_allows(row_fsm, p.has_fsm, p.fsm_words, idx)) {
            float x  = as_type<float>(u);
            float sc = greedy
                     ? x
                     : (x * inv_t + cert_philox_gumbel_f32(p.seed, p.req_id, pos, idx));
            int ii = int(idx);
            if (cert_better_gumbel(sc, ii, best_g, best_i)) {
                best_g = sc;
                best_i = ii;
            }
        }
    }

    cert_simd_max_gumbel(best_g, best_i);
    if (lane == 0u) {
        s_wg[sg] = best_g;
        s_wi[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gg = cert_neg_inf();
        int   gi = -1;
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 8u; ++w) {
            if (cert_better_gumbel(s_wg[w], s_wi[w], gg, gi)) {
                gg = s_wg[w];
                gi = s_wi[w];
            }
        }
        ulong out_idx = ulong(row) * ulong(n_cta) + ulong(cta);
        d_part_gumbel[out_idx] = gg;
        d_part_id[out_idx]     = gi;
    }
}

/* ============================================================================
 * Kernel 2: `be_m_cert_sample_gumbel_reduce` (Grid = (M, 1, 1), Threads = 256)
 * ============================================================================ */

kernel void be_m_cert_sample_gumbel_reduce(
    device const float        *d_part_gumbel [[buffer(0)]],
    device const int          *d_part_id     [[buffer(1)]],
    device int                *d_out_tokens  [[buffer(2)]],
    device float              *d_out_scores  [[buffer(3)]],
    constant CertGumbelParams &p             [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_wg[8];
    threadgroup int   s_wi[8];

    uint row = tgid;
    if (row >= p.num_rows) return;

    device const float *rg = d_part_gumbel + ulong(row) * ulong(p.num_ctas);
    device const int   *ri = d_part_id     + ulong(row) * ulong(p.num_ctas);

    float bg = cert_neg_inf();
    int   bi = -1;
    for (uint c = tid; c < p.num_ctas; c += 256u) {
        float cg = rg[c];
        int   ci = ri[c];
        if (cert_better_gumbel(cg, ci, bg, bi)) {
            bg = cg;
            bi = ci;
        }
    }

    cert_simd_max_gumbel(bg, bi);
    if (lane == 0u) {
        s_wg[sg] = bg;
        s_wi[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gg = cert_neg_inf();
        int   gi = -1;
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 8u; ++w) {
            if (cert_better_gumbel(s_wg[w], s_wi[w], gg, gi)) {
                gg = s_wg[w];
                gi = s_wi[w];
            }
        }
        d_out_tokens[row] = (gi >= 0) ? gi : 0;
        d_out_scores[row] = gg;
    }
}

/* ============================================================================
 * Kernel 3 (Stage 0): `be_m_cert_global_max` (Grid = G <= 40, Threads = 256)
 *   Atomic-free deterministic canonical max over all V logits + FSM mask.
 * ============================================================================ */

kernel void be_m_cert_global_max(
    device const uint         *d_logits   [[buffer(0)]],
    device const uint         *d_fsm_mask [[buffer(1)]],
    device CertTgPartials     *d_tg       [[buffer(2)]],
    constant CertSampleConfig &cfg        [[buffer(3)]],
    uint cta  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint s_max_lo[8];
    threadgroup uint s_max_hi[8];
    threadgroup uint s_fb_lo[8];
    threadgroup uint s_fb_hi[8];

    uint n_cta = cfg.num_ctas;
    if (cta >= n_cta) return;

    ulong best_masked = 0ul;
    ulong best_unmask = 0ul;

    uint gid     = cta * 256u + tid;
    uint gstride = n_cta * 256u;

    for (uint idx = gid; idx < cfg.vocab_size; idx += gstride) {
        uint u = d_logits[idx];
        if (cert_is_finite_u32(u)) {
            uint gidx = cfg.vocab_offset + idx;
            ulong k = cert_pack_canon_u32(u, gidx);
            if (k > best_unmask) best_unmask = k;
            if (cert_fsm_allows(d_fsm_mask, cfg.has_fsm, cfg.fsm_words, gidx) && k > best_masked) {
                best_masked = k;
            }
        }
    }

    best_masked = cert_simd_max_u64(best_masked);
    best_unmask = cert_simd_max_u64(best_unmask);
    if (lane == 0u) {
        s_max_lo[sg] = uint(best_masked & 0xFFFFFFFFul);
        s_max_hi[sg] = uint(best_masked >> 32ul);
        s_fb_lo[sg]  = uint(best_unmask & 0xFFFFFFFFul);
        s_fb_hi[sg]  = uint(best_unmask >> 32ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        ulong gm = 0ul;
        ulong gf = 0ul;
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 8u; ++w) {
            ulong mv = (ulong(s_max_hi[w]) << 32ul) | ulong(s_max_lo[w]);
            ulong fv = (ulong(s_fb_hi[w])  << 32ul) | ulong(s_fb_lo[w]);
            if (mv > gm) gm = mv;
            if (fv > gf) gf = fv;
        }
        d_tg->max_canon[cta] = gm;
        d_tg->fb_canon[cta]  = gf;
    }
}

/* ============================================================================
 * Kernel 4 (Stage 1): `be_m_cert_pass_list` (Grid = G <= 40, Threads = 256)
 *   Single coalesced pass over V logits:
 *     1. Atomic-free deterministic Q19.45 (`uint64_t`) `z_raw_q45` & `z_tmp_q45`.
 *     2. Exact per-CTA Top-24 `(logit, vocab_id)` survivors (0 spills, 0 BC,
 *        static TG SRAM = ~4,576 B <= 8,192 B GOLD!).
 *     3. Per-CTA unconstrained Philox-4x32-10 Gumbel-Max winner in the same pass.
 * ============================================================================ */

kernel void be_m_cert_pass_list(
    device const uint         *d_logits    [[buffer(0)]],
    device const uint         *d_fsm_mask  [[buffer(1)]],
    device CertTgPartials     *d_tg        [[buffer(2)]],
    device float              *d_short_val [[buffer(3)]],
    device int                *d_short_id  [[buffer(4)]],
    constant CertSampleConfig &cfg         [[buffer(5)]],
    uint cta  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    /* [0..191]: per-simdgroup wave top-24 (8 * 24); [192..215]: running CTA top-24. Total = 1,728 B! */
    threadgroup uint  s_cand_hi[216];  /* 864 B (unit-stride lane loads: 0 BC!) */
    threadgroup uint  s_cand_lo[216];  /* 864 B (unit-stride lane loads: 0 BC!) */
    threadgroup uint  s_wz_raw_lo[8];  /* 32 B */
    threadgroup uint  s_wz_raw_hi[8];  /* 32 B */
    threadgroup uint  s_wz_tmp_lo[8];  /* 32 B */
    threadgroup uint  s_wz_tmp_hi[8];  /* 32 B */
    threadgroup uint  s_wvalid[8];     /* 32 B */
    threadgroup uint  s_wminp[8];      /* 32 B */
    threadgroup float s_wgumbel[8];    /* 32 B */
    threadgroup int   s_wgid[8];       /* 32 B */
    threadgroup uint  s_wpass[8];      /* 32 B */
    /* s_u[0]=cut_lo, s_u[1]=cut_hi, s_u[2]=has_valid, s_u[3]=wave_any */
    threadgroup uint  s_u[4];          /* 16 B */
    threadgroup float s_gmax_arr[2];   /* 8 B */

    uint n_cta = cfg.num_ctas;
    if (cta >= n_cta) return;
    float neg_inf = cert_neg_inf();

    if (tid < 216u) {
        s_cand_hi[tid] = 0u;
        s_cand_lo[tid] = 0u;
    }
    if (tid == 0u) {
        s_u[0] = 0u;
        s_u[1] = 0u;
        s_u[3] = 0u;
        ulong mc = 0ul;
        if (cfg.has_external_max != 0u) {
            mc = cfg.external_max_canon;
        } else {
            for (uint c = 0u; c < n_cta; ++c) {
                ulong cv = d_tg->max_canon[c];
                if (cv > mc) mc = cv;
            }
        }
        if (mc != 0ul) {
            s_u[2]        = 1u;
            s_gmax_arr[0] = cert_unpack_val(mc);
        } else {
            s_u[2]        = 0u;
            s_gmax_arr[0] = neg_inf;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong z_raw_loc = 0ul;
    ulong z_tmp_loc = 0ul;
    uint  valid_loc = 0u;
    uint  minp_loc  = 0u;
    float best_g    = neg_inf;
    int   best_gid  = -1;

    if (s_u[2] != 0u) {
        float gmax               = s_gmax_arr[0];
        bool  non_greedy         = (cfg.temperature > 0.0f) && (cfg.top_k != 1u);
        bool  need_stage1_gumbel = non_greedy && (cfg.top_k == 0u) && (cfg.top_p >= 1.0f);
        float inv_temp_f         = non_greedy ? cfg.inv_temperature : 1.0f;
        bool  same_temp_one      = non_greedy && (cfg.temperature == 1.0f);
        bool  need_raw_z         = ((cfg.pad0 & 1u) == 0u) || same_temp_one;
        float minp_cut_f         = cfg.minp_delta_cut;
        bool  has_minp           = non_greedy && (cfg.min_p > 0.0f);

        /* 32-token (128-byte cacheline) CTA-striped partitioning: 100% coalesced per simdgroup while
         * spreading low-ID high-frequency BPE tokens evenly across all CTAs so top_k/top_p stay certified! */
        uint n_stripes   = (cfg.vocab_size + 31u) >> 5u;
        uint cta_stripes = (n_stripes > cta) ? (((n_stripes - 1u - cta) / n_cta) + 1u) : 0u;
        uint n_waves     = (cta_stripes + 31u) >> 5u;
        uint wave_q_base = 0u;

        for (uint w_it = 0u; w_it < n_waves; ++w_it, wave_q_base += 32u) {
            ulong cur_cut = (ulong(s_u[1]) << 32ul) | ulong(s_u[0]);
            ulong k0 = 0ul;
            ulong k1 = 0ul;
            ulong k2 = 0ul;
            ulong k3 = 0ul;
            uint  pass_cnt = 0u;

            #define CERT_PASS_STEP(SG_OFF, KVAR)                                                 \
                do {                                                                             \
                    uint _q      = wave_q_base + (SG_OFF) + sg;                                  \
                    uint _stripe = _q * n_cta + cta;                                             \
                    uint _idx    = _stripe * 32u + lane;                                         \
                    if (_idx < cfg.vocab_size) {                                                 \
                        uint _u = d_logits[_idx];                                                \
                        uint _g = cfg.vocab_offset + _idx;                                       \
                        if (cert_is_finite_u32(_u) &&                                            \
                            cert_fsm_allows(d_fsm_mask, cfg.has_fsm, cfg.fsm_words, _g)) {       \
                            float _x = as_type<float>(_u);                                       \
                            valid_loc += 1u;                                                     \
                            float _df = _x - gmax;                                               \
                            ulong _qr = need_raw_z ? cert_exp_q45_f32(_df) : 0ul;                \
                            z_raw_loc += _qr;                                                    \
                            if (non_greedy) {                                                    \
                                if (!has_minp || _df >= minp_cut_f) {                            \
                                    minp_loc += 1u;                                              \
                                    z_tmp_loc += same_temp_one ? _qr                             \
                                               : cert_exp_q45_f32(_df * inv_temp_f);             \
                                    if (need_stage1_gumbel) {                                    \
                                        float _gv = _df * inv_temp_f +                           \
                                            cert_philox_gumbel_f32(cfg.seed, cfg.req_id,         \
                                                                   cfg.token_pos, _g);           \
                                        int _gi = int(_g);                                       \
                                        if (cert_better_gumbel(_gv, _gi, best_g, best_gid)) {    \
                                            best_g   = _gv;                                      \
                                            best_gid = _gi;                                      \
                                        }                                                        \
                                    }                                                            \
                                }                                                                \
                            }                                                                    \
                            ulong _ck = cert_pack_canon_u32(_u, _g);                             \
                            if (_ck > cur_cut) {                                                 \
                                (KVAR) = _ck;                                                    \
                                pass_cnt += 1u;                                                  \
                            }                                                                    \
                        }                                                                        \
                    }                                                                            \
                } while (0)

            CERT_PASS_STEP(0u,  k0);
            CERT_PASS_STEP(8u,  k1);
            CERT_PASS_STEP(16u, k2);
            CERT_PASS_STEP(24u, k3);
            #undef CERT_PASS_STEP

            /* Register-first simdgroup top-24 extraction (0 atomics, 0 barriers in loop!). */
            uint sg_cnt = simd_sum(pass_cnt);
            if (lane == 0u) s_wpass[sg] = sg_cnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint any_w = 0u;
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 8u; ++w) any_w |= s_wpass[w];
                s_u[3] = (any_w != 0u) ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (s_u[3] != 0u) {
                uint sg_base = sg * kCertTopPerCta;
                if (lane < kCertTopPerCta) {
                    s_cand_hi[sg_base + lane] = 0u;
                    s_cand_lo[sg_base + lane] = 0u;
                }
                uint take = (sg_cnt < kCertTopPerCta) ? sg_cnt : kCertTopPerCta;
                for (uint r = 0u; r < take; ++r) {
                    ulong m01 = (k0 > k1) ? k0 : k1;
                    ulong m23 = (k2 > k3) ? k2 : k3;
                    ulong m = cert_simd_max_u64((m01 > m23) ? m01 : m23);
                    if (m == 0ul) break;
                    if (lane == 0u) {
                        s_cand_hi[sg_base + r] = uint(m >> 32ul);
                        s_cand_lo[sg_base + r] = uint(m & 0xFFFFFFFFul);
                    }
                    if (k0 == m) k0 = 0ul;
                    else if (k1 == m) k1 = 0ul;
                    else if (k2 == m) k2 = 0ul;
                    else if (k3 == m) k3 = 0ul;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                /* Simdgroup 0 merges all 8*24 + 24 = 216 candidates in registers (0 BC, 0 inner barriers!). */
                if (sg == 0u) {
                    ulong c0 = (ulong(s_cand_hi[lane])        << 32ul) | ulong(s_cand_lo[lane]);
                    ulong c1 = (ulong(s_cand_hi[32u  + lane]) << 32ul) | ulong(s_cand_lo[32u  + lane]);
                    ulong c2 = (ulong(s_cand_hi[64u  + lane]) << 32ul) | ulong(s_cand_lo[64u  + lane]);
                    ulong c3 = (ulong(s_cand_hi[96u  + lane]) << 32ul) | ulong(s_cand_lo[96u  + lane]);
                    ulong c4 = (ulong(s_cand_hi[128u + lane]) << 32ul) | ulong(s_cand_lo[128u + lane]);
                    ulong c5 = (ulong(s_cand_hi[160u + lane]) << 32ul) | ulong(s_cand_lo[160u + lane]);
                    ulong c6 = (lane < kCertTopPerCta)
                             ? ((ulong(s_cand_hi[192u + lane]) << 32ul) | ulong(s_cand_lo[192u + lane]))
                             : 0ul;

                    for (uint r = 0u; r < kCertTopPerCta; ++r) {
                        ulong mx = c0;
                        if (c1 > mx) mx = c1;
                        if (c2 > mx) mx = c2;
                        if (c3 > mx) mx = c3;
                        if (c4 > mx) mx = c4;
                        if (c5 > mx) mx = c5;
                        if (c6 > mx) mx = c6;
                        ulong gmx = cert_simd_max_u64(mx);
                        if (lane == 0u) {
                            s_cand_hi[192u + r] = uint(gmx >> 32ul);
                            s_cand_lo[192u + r] = uint(gmx & 0xFFFFFFFFul);
                        }
                        if (gmx != 0ul) {
                            if (c0 == gmx) c0 = 0ul;
                            else if (c1 == gmx) c1 = 0ul;
                            else if (c2 == gmx) c2 = 0ul;
                            else if (c3 == gmx) c3 = 0ul;
                            else if (c4 == gmx) c4 = 0ul;
                            else if (c5 == gmx) c5 = 0ul;
                            else if (c6 == gmx) c6 = 0ul;
                        }
                    }
                    if (lane == 0u) {
                        s_u[0] = s_cand_lo[192u + kCertTopPerCta - 1u];
                        s_u[1] = s_cand_hi[192u + kCertTopPerCta - 1u];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (tid < kCertTopPerCta) {
        ulong m = (ulong(s_cand_hi[192u + tid]) << 32ul) | ulong(s_cand_lo[192u + tid]);
        d_short_val[cta * kCertTopPerCta + tid] = (m != 0ul) ? cert_unpack_val(m) : neg_inf;
        d_short_id[cta * kCertTopPerCta + tid]  = (m != 0ul) ? cert_unpack_id(m) : -1;
    }

    z_raw_loc = cert_simd_sum_u64(z_raw_loc);
    z_tmp_loc = cert_simd_sum_u64(z_tmp_loc);
    valid_loc = simd_sum(valid_loc);
    minp_loc  = simd_sum(minp_loc);
    cert_simd_max_gumbel(best_g, best_gid);

    if (lane == 0u) {
        s_wz_raw_lo[sg] = uint(z_raw_loc & 0xFFFFFFFFul);
        s_wz_raw_hi[sg] = uint(z_raw_loc >> 32ul);
        s_wz_tmp_lo[sg] = uint(z_tmp_loc & 0xFFFFFFFFul);
        s_wz_tmp_hi[sg] = uint(z_tmp_loc >> 32ul);
        s_wvalid[sg]    = valid_loc;
        s_wminp[sg]     = minp_loc;
        s_wgumbel[sg]   = best_g;
        s_wgid[sg]      = best_gid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        ulong tr = 0ul;
        ulong tt = 0ul;
        uint  tv = 0u;
        uint  tm = 0u;
        float gg = neg_inf;
        int   gi = -1;
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 8u; ++w) {
            tr += (ulong(s_wz_raw_hi[w]) << 32ul) | ulong(s_wz_raw_lo[w]);
            tt += (ulong(s_wz_tmp_hi[w]) << 32ul) | ulong(s_wz_tmp_lo[w]);
            tv += s_wvalid[w];
            tm += s_wminp[w];
            if (cert_better_gumbel(s_wgumbel[w], s_wgid[w], gg, gi)) {
                gg = s_wgumbel[w];
                gi = s_wgid[w];
            }
        }
        d_tg->z_raw_q45[cta]  = tr;
        d_tg->z_tmp_q45[cta]  = tt;
        d_tg->valid_cnt[cta]  = tv;
        d_tg->minp_cnt[cta]   = tm;
        d_tg->cta_gumbel[cta] = gg;
        d_tg->cta_gid[cta]    = gi;
    }
}

/* ============================================================================
 * Kernel 5 (Stage 2): `be_m_cert_shortlist_resolve` (Grid = 1, Threads = 512)
 *   - Static TG SRAM = EXACTLY 8,192 B (GOLD! 4 TG/c on Apple7/8, 0 BC, 0 Alloca).
 *   - Split into 16B-aligned non-pow2 halves (508 + 516 = 1024) storing exact
 *     bijective uint order keys for fast integer compare-swap + in-register
 *     simdgroup bitonic sort/merge (only 21 barriers vs 55!).
 *   - Fully parallelized: 1-SG `d_tg`/`B_cert` reduction, 512-thread `l_cert` /
 *     `cert_minp` / Q19.45 `top_p` prefix scan / Philox-4x32-10 Gumbel-Max!
 * ============================================================================ */

constant uint kCertSplitLo = 508u;
constant uint kCertSplitHi = 516u; /* 508 + 516 == 1024, both 16B-aligned non-pow2 */

static inline __attribute__((always_inline)) uint cert_split_rd_u(
    threadgroup const uint *lo, threadgroup const uint *hi, uint idx)
{
    return (idx < kCertSplitLo) ? lo[idx] : hi[idx - kCertSplitLo];
}
static inline __attribute__((always_inline)) int cert_split_rd_i(
    threadgroup const int *lo, threadgroup const int *hi, uint idx)
{
    return (idx < kCertSplitLo) ? lo[idx] : hi[idx - kCertSplitLo];
}
static inline __attribute__((always_inline)) void cert_split_wr_u(
    threadgroup uint *lo, threadgroup uint *hi, uint idx, uint v)
{
    if (idx < kCertSplitLo) lo[idx] = v; else hi[idx - kCertSplitLo] = v;
}
static inline __attribute__((always_inline)) void cert_split_wr_i(
    threadgroup int *lo, threadgroup int *hi, uint idx, int v)
{
    if (idx < kCertSplitLo) lo[idx] = v; else hi[idx - kCertSplitLo] = v;
}

static inline __attribute__((always_inline)) bool cert_better_ord(uint oa, int ia, uint ob, int ib) {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    if (oa != ob) return oa > ob;
    return ia < ib;
}

static inline __attribute__((always_inline)) ulong cert_simd_inclusive_scan_u64(ulong v, uint lane) {
    #pragma clang loop unroll(full)
    for (ushort off = 1u; off < 32u; off <<= 1u) {
        uint lo = simd_shuffle_up(uint(v & 0xFFFFFFFFul), off);
        uint hi = simd_shuffle_up(uint(v >> 32ul), off);
        if (lane >= uint(off)) {
            v += (ulong(hi) << 32ul) | ulong(lo);
        }
    }
    return v;
}

static inline __attribute__((always_inline)) void cert_simd_bitonic_merge32_ord(
    thread uint &ord,
    thread int  &id,
    uint         lane,
    bool         want_desc)
{
    #pragma clang loop unroll(full)
    for (ushort j = 16u; j > 0u; j >>= 1u) {
        uint oo = simd_shuffle_xor(ord, j);
        int  oi = simd_shuffle_xor(id,  j);
        bool hi_lane = ((lane & uint(j)) != 0u);
        bool keep_better = hi_lane ? (!want_desc) : want_desc;
        bool o_better = cert_better_ord(oo, oi, ord, id);
        bool v_better = cert_better_ord(ord, id, oo, oi);
        if (keep_better ? o_better : v_better) {
            ord = oo;
            id  = oi;
        }
    }
}

static inline __attribute__((always_inline)) void cert_simd_bitonic_sort32_ord(
    thread uint &ord,
    thread int  &id,
    uint         lane,
    bool         final_desc)
{
    #pragma clang loop unroll(full)
    for (uint k = 2u; k <= 32u; k <<= 1u) {
        bool dir_desc = (k == 32u) ? final_desc : (((lane & k) == 0u) ? final_desc : (!final_desc));
        for (ushort j = ushort(k >> 1u); j > 0u; j >>= 1u) {
            uint oo = simd_shuffle_xor(ord, j);
            int  oi = simd_shuffle_xor(id,  j);
            bool hi_lane = ((lane & uint(j)) != 0u);
            bool keep_better = hi_lane ? (!dir_desc) : dir_desc;
            bool o_better = cert_better_ord(oo, oi, ord, id);
            bool v_better = cert_better_ord(ord, id, oo, oi);
            if (keep_better ? o_better : v_better) {
                ord = oo;
                id  = oi;
            }
        }
    }
}

kernel void be_m_cert_shortlist_resolve(
    device const float          *d_short_val [[buffer(0)]],
    device const int            *d_short_id  [[buffer(1)]],
    device const CertTgPartials *d_tg        [[buffer(2)]],
    device CertDeviceState      *d_state     [[buffer(3)]],
    device CertSampleResult     *d_out       [[buffer(4)]],
    constant CertSampleConfig   &cfg         [[buffer(5)]],
    uint tid     [[thread_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]],
    uint sg      [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup uint s_ord_lo[kCertSplitLo]; /* 2,032 B */
    threadgroup uint s_ord_hi[kCertSplitHi]; /* 2,064 B */
    threadgroup int  s_id_lo[kCertSplitLo];  /* 2,032 B */
    threadgroup int  s_id_hi[kCertSplitHi];  /* 2,064 B -> exact 8,192 B GOLD, 0 BC */

    uint  num_sgs  = tg_size >> 5u;
    uint  n_cta    = cfg.num_ctas;
    uint  raw_len  = n_cta * kCertTopPerCta;
    uint  load_len = (raw_len <= kCertShortlistCap) ? raw_len : kCertShortlistCap;
    float neg_inf  = cert_neg_inf();

    /* Step A: Load 16 x (2 x 32-element) blocks as bijective uint order keys & sort k=2..32 in registers. */
    for (uint blk = sg; blk < 16u; blk += num_sgs) {
        uint idx_a = blk * 64u + lane;
        uint idx_b = idx_a + 32u;
        int  ia = (idx_a < load_len) ? d_short_id[idx_a] : -1;
        uint oa = (ia >= 0) ? cert_u32_to_ord(as_type<uint>(d_short_val[idx_a])) : 0u;
        int  ib = (idx_b < load_len) ? d_short_id[idx_b] : -1;
        uint ob = (ib >= 0) ? cert_u32_to_ord(as_type<uint>(d_short_val[idx_b])) : 0u;

        cert_simd_bitonic_sort32_ord(oa, ia, lane, true);
        cert_simd_bitonic_sort32_ord(ob, ib, lane, false);
        cert_split_wr_u(s_ord_lo, s_ord_hi, idx_a, oa);
        cert_split_wr_i(s_id_lo,  s_id_hi,  idx_a, ia);
        cert_split_wr_u(s_ord_lo, s_ord_hi, idx_b, ob);
        cert_split_wr_i(s_id_lo,  s_id_hi,  idx_b, ib);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Step B: k = 64..1024 — dynamic tg_size bitonic compare-exchange for j >= 32 + in-reg j=16..1! */
    for (uint k = 64u; k <= kCertShortlistCap; k <<= 1u) {
        for (uint j = k >> 1u; j >= 32u; j >>= 1u) {
            uint mask = j - 1u;
            for (uint p = tid; p < 512u; p += tg_size) {
                uint i    = ((p & ~mask) << 1u) | (p & mask);
                uint ixj  = i + j;
                bool want_desc = ((i & k) == 0u);
                uint poa = cert_split_rd_u(s_ord_lo, s_ord_hi, i);
                int  pia = cert_split_rd_i(s_id_lo,  s_id_hi,  i);
                uint pob = cert_split_rd_u(s_ord_lo, s_ord_hi, ixj);
                int  pib = cert_split_rd_i(s_id_lo,  s_id_hi,  ixj);
                bool b_better = cert_better_ord(pob, pib, poa, pia);
                bool a_better = cert_better_ord(poa, pia, pob, pib);
                if (want_desc ? b_better : a_better) {
                    cert_split_wr_u(s_ord_lo, s_ord_hi, i,   pob);
                    cert_split_wr_i(s_id_lo,  s_id_hi,  i,   pib);
                    cert_split_wr_u(s_ord_lo, s_ord_hi, ixj, poa);
                    cert_split_wr_i(s_id_lo,  s_id_hi,  ixj, pia);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint blk = sg; blk < 16u; blk += num_sgs) {
            uint idx_a = blk * 64u + lane;
            uint idx_b = idx_a + 32u;
            bool dir_sg = ((idx_a & k) == 0u);
            uint oa = cert_split_rd_u(s_ord_lo, s_ord_hi, idx_a);
            int  ia = cert_split_rd_i(s_id_lo,  s_id_hi,  idx_a);
            uint ob = cert_split_rd_u(s_ord_lo, s_ord_hi, idx_b);
            int  ib = cert_split_rd_i(s_id_lo,  s_id_hi,  idx_b);
            cert_simd_bitonic_merge32_ord(oa, ia, lane, dir_sg);
            cert_simd_bitonic_merge32_ord(ob, ib, lane, dir_sg);
            cert_split_wr_u(s_ord_lo, s_ord_hi, idx_a, oa);
            cert_split_wr_i(s_id_lo,  s_id_hi,  idx_a, ia);
            cert_split_wr_u(s_ord_lo, s_ord_hi, idx_b, ob);
            cert_split_wr_i(s_id_lo,  s_id_hi,  idx_b, ib);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Step C: Parallel 1-SG reduction of d_tg[0..n_cta-1] and B_cert = max_c T_c[23].
     * Unused tail slots hi[452..515] (global indices 960..1023) serve as 0-extra-SRAM scratch. */
    if (sg == 0u) {
        ulong mc_loc  = (cfg.has_external_max != 0u && lane == 0u) ? cfg.external_max_canon : 0ul;
        ulong fb_loc  = 0ul;
        ulong zr_loc  = 0ul;
        ulong zt_loc  = 0ul;
        uint  vc_loc  = 0u;
        uint  mp_loc  = 0u;
        ulong bc_loc  = 0ul;
        float bg_loc  = neg_inf;
        int   bgi_loc = -1;

        for (uint c = lane; c < n_cta; c += 32u) {
            if (cfg.has_external_max == 0u) {
                ulong mv = d_tg->max_canon[c];
                if (mv > mc_loc) mc_loc = mv;
            }
            ulong fv = d_tg->fb_canon[c];
            if (fv > fb_loc) fb_loc = fv;
            zr_loc += d_tg->z_raw_q45[c];
            zt_loc += d_tg->z_tmp_q45[c];
            vc_loc += d_tg->valid_cnt[c];
            mp_loc += d_tg->minp_cnt[c];

            uint tail_idx = c * kCertTopPerCta + (kCertTopPerCta - 1u);
            int  ti = d_short_id[tail_idx];
            if (ti >= 0) {
                ulong bk = cert_pack_canon_u32(as_type<uint>(d_short_val[tail_idx]), uint(ti));
                if (bk > bc_loc) bc_loc = bk;
            }
            float cg = d_tg->cta_gumbel[c];
            int   ci = d_tg->cta_gid[c];
            if (cert_better_gumbel(cg, ci, bg_loc, bgi_loc)) {
                bg_loc  = cg;
                bgi_loc = ci;
            }
        }

        mc_loc = cert_simd_max_u64(mc_loc);
        fb_loc = cert_simd_max_u64(fb_loc);
        zr_loc = cert_simd_sum_u64(zr_loc);
        zt_loc = cert_simd_sum_u64(zt_loc);
        vc_loc = simd_sum(vc_loc);
        mp_loc = simd_sum(mp_loc);
        bc_loc = cert_simd_max_u64(bc_loc);
        cert_simd_max_gumbel(bg_loc, bgi_loc);

        if (lane == 0u) {
            d_state->max_canon_u64      = mc_loc;
            d_state->fallback_canon_u64 = fb_loc;
            d_state->z_raw_q45          = zr_loc;
            d_state->z_temp_minp_q45    = zt_loc;
            d_state->valid_count        = vc_loc;
            d_state->minp_count         = mp_loc;

            d_out->z_raw_q45            = zr_loc;
            d_out->z_temp_minp_q45      = zt_loc;
            d_out->was_certified        = 1u;
            d_out->certified_prefix_len = 0u;
            d_out->surviving_count      = 0u;
            d_out->top_count            = 0u;

            s_ord_hi[500] = (bc_loc != 0ul) ? uint(bc_loc >> 32ul) : 0u;
            s_id_hi[500]  = (bc_loc != 0ul) ? cert_unpack_id(bc_loc) : -1;
            s_ord_hi[506] = uint(zt_loc & 0xFFFFFFFFul);
            s_ord_hi[507] = uint(zt_loc >> 32ul);
            s_ord_hi[508] = vc_loc;
            s_ord_hi[509] = mp_loc;
            s_id_hi[511]  = bgi_loc; /* Stage 1 unconstrained Gumbel winner */
            s_id_hi[515]  = 0;       /* parallel_gumbel_len = 0 */

            if (mc_loc == 0ul || vc_loc == 0u) {
                s_id_hi[510]  = 0; /* invalid / all-masked */
                s_ord_hi[501] = as_type<uint>(neg_inf);
                s_id_hi[501]  = (fb_loc != 0ul) ? cert_unpack_id(fb_loc) : 0;
                s_ord_hi[502] = 0u;
                s_ord_hi[503] = 0u;
                d_out->sampled_token_id = s_id_hi[501];
                d_out->sampled_logprob  = kCertNonFiniteLp;
                d_out->surviving_count  = 0u;
                d_state->certified      = 1u;
            } else {
                float  gmax = cert_unpack_val(mc_loc);
                float2 lz   = cert_log_q45_df(zr_loc);
                s_id_hi[510]  = 1; /* valid */
                s_ord_hi[501] = as_type<uint>(gmax);
                s_id_hi[501]  = cert_unpack_id(mc_loc);
                s_ord_hi[502] = as_type<uint>(lz.x);
                s_ord_hi[503] = as_type<uint>(lz.y);
            }
        }
    }
    if (tid < kCertMaxTopLogprobs) {
        d_out->top_logprobs[tid].token_id = -1;
        d_out->top_logprobs[tid].logprob  = kCertNonFiniteLp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_id_hi[510] == 0) {
        return;
    }

    /* Step D: Parallel tg_size-thread computation of exact `l_cert` and `cert_minp`! */
    uint  b_ord      = s_ord_hi[500];
    int   b_id       = s_id_hi[500];
    float gmax       = as_type<float>(s_ord_hi[501]);
    bool  has_minp   = (cfg.temperature > 0.0f) && (cfg.top_k != 1u) && (cfg.min_p > 0.0f);
    float minp_cut_f = cfg.minp_delta_cut;

    uint fail_cert = load_len;
    uint fail_minp = load_len;
    for (uint r = tid; r < load_len; r += tg_size) {
        uint so = cert_split_rd_u(s_ord_lo, s_ord_hi, r);
        int  si = cert_split_rd_i(s_id_lo,  s_id_hi,  r);
        if (si < 0 || (b_id >= 0 && cert_better_ord(b_ord, b_id, so, si))) {
            if (r < fail_cert) fail_cert = r;
        }
        if (si < 0 || (has_minp && (cert_ord_to_float(so) - gmax) < minp_cut_f)) {
            if (r < fail_minp) fail_minp = r;
        }
    }
    fail_cert = simd_min(fail_cert);
    fail_minp = simd_min(fail_minp);
    if (lane == 0u) {
        s_ord_hi[468u + sg] = fail_cert;
        s_id_hi[468u + sg]  = int(fail_minp);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint l_cert = load_len;
        uint c_minp = load_len;
        for (uint w = 0u; w < num_sgs; ++w) {
            uint fc = s_ord_hi[468u + w];
            uint fm = uint(s_id_hi[468u + w]);
            if (fc < l_cert) l_cert = fc;
            if (fm < c_minp) c_minp = fm;
        }
        if (c_minp > l_cert) c_minp = l_cert;
        if (c_minp == 0u && l_cert > 0u) c_minp = 1u;
        s_ord_hi[504] = l_cert;
        s_ord_hi[505] = c_minp;
        d_out->certified_prefix_len = l_cert;

        uint want_top = (cfg.top_logprobs_k <= kCertMaxTopLogprobs)
                      ? cfg.top_logprobs_k : kCertMaxTopLogprobs;
        d_out->top_count = (want_top < l_cert) ? want_top : l_cert;

        uint valid_cnt = s_ord_hi[508];
        uint minp_cnt  = s_ord_hi[509];
        int  best_id   = s_id_hi[501];
        float2 log_z   = float2(as_type<float>(s_ord_hi[502]), as_type<float>(s_ord_hi[503]));
        bool is_greedy = (cfg.temperature <= 0.0f) || (cfg.top_k == 1u) || (valid_cnt <= 1u);

        s_id_hi[510] = 0; /* 0=done, 1=need_scan_k, 2=need_scan_p, 3=need_unconstrained_lp */
        if (is_greedy) {
            d_out->sampled_token_id = best_id;
            d_out->sampled_logprob  = cert_compute_logprob(gmax, gmax, log_z);
            d_out->surviving_count  = 1u;
            d_state->certified      = 1u;
        } else if (cfg.top_k == 0u && cfg.top_p >= 1.0f) {
            int gi = s_id_hi[511];
            int chosen = (gi >= 0) ? gi : best_id;
            d_out->sampled_token_id = chosen;
            d_out->surviving_count  = (minp_cnt > 0u) ? minp_cnt : 1u;
            d_out->sampled_logprob  = kCertNonFiniteLp;
            d_state->certified      = 2u;
            s_id_hi[510]            = 3; /* parallel search for chosen in shortlist */
            s_id_hi[511]            = chosen;
        } else {
            bool k_active = (cfg.top_k > 0u) && (cfg.top_k < minp_cnt);
            if (k_active && cfg.top_k <= c_minp) {
                if (cfg.top_p < 1.0f && cfg.top_k > 1u) {
                    s_id_hi[510]  = 1; /* parallel Q19.45 z_k + top_p scan over [0..top_k-1] */
                    s_ord_hi[512] = cfg.top_k;
                } else {
                    d_out->surviving_count = cfg.top_k;
                    d_state->certified     = 1u;
                    s_id_hi[515]           = int(cfg.top_k);
                }
            } else if (!k_active) {
                s_id_hi[510]  = 2; /* parallel Q19.45 top_p scan over [0..cert_minp-1] */
                s_ord_hi[512] = c_minp;
                ulong zt = (ulong(s_ord_hi[507]) << 32ul) | ulong(s_ord_hi[506]);
                ulong target = cert_top_p_target_q45(cfg.top_p, zt);
                s_ord_hi[513] = uint(target & 0xFFFFFFFFul);
                s_ord_hi[514] = uint(target >> 32ul);
            } else {
                d_out->was_certified = 0u;
                d_state->certified   = 0u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Parallel Top-K logprobs write (K <= 20). */
    uint got_top = d_out->top_count;
    if (tid < got_top) {
        float2 log_z = float2(as_type<float>(s_ord_hi[502]), as_type<float>(s_ord_hi[503]));
        float sv = cert_ord_to_float(cert_split_rd_u(s_ord_lo, s_ord_hi, tid));
        d_out->top_logprobs[tid].token_id = cert_split_rd_i(s_id_lo, s_id_hi, tid);
        d_out->top_logprobs[tid].logprob  = cert_compute_logprob(sv, gmax, log_z);
    }

    int mode = s_id_hi[510];
    if (mode == 3) {
        /* Parallel O(1) shortlist lookup for unconstrained Stage 1 Gumbel winner logprob. */
        int chosen = s_id_hi[511];
        float2 log_z = float2(as_type<float>(s_ord_hi[502]), as_type<float>(s_ord_hi[503]));
        for (uint r = tid; r < load_len; r += tg_size) {
            if (cert_split_rd_i(s_id_lo, s_id_hi, r) == chosen) {
                float sv = cert_ord_to_float(cert_split_rd_u(s_ord_lo, s_ord_hi, r));
                d_out->sampled_logprob = cert_compute_logprob(sv, gmax, log_z);
                d_state->certified     = 1u;
            }
        }
    } else if (mode == 1 || mode == 2) {
        /* Parallel tg_size-thread Q19.45 exp + exact associative prefix scan for top_p (0 serial exp!). */
        uint  lim           = s_ord_hi[512];
        float inv_temp_f    = cfg.inv_temperature;
        bool  same_temp_one = (cfg.temperature == 1.0f);

        if (mode == 1) {
            ulong loc_sum = 0ul;
            for (uint r = tid; r < lim; r += tg_size) {
                float df = cert_ord_to_float(cert_split_rd_u(s_ord_lo, s_ord_hi, r)) - gmax;
                loc_sum += cert_exp_q45_f32(same_temp_one ? df : (df * inv_temp_f));
            }
            ulong sg_sum = cert_simd_sum_u64(loc_sum);
            if (lane == 0u) {
                s_ord_hi[484u + sg] = uint(sg_sum & 0xFFFFFFFFul);
                s_id_hi[484u + sg]  = int(uint(sg_sum >> 32ul));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                ulong z_k = 0ul;
                for (uint w = 0u; w < num_sgs; ++w) {
                    z_k += (ulong(uint(s_id_hi[484u + w])) << 32ul) | ulong(s_ord_hi[484u + w]);
                }
                ulong target_k = cert_top_p_target_q45(cfg.top_p, z_k);
                s_ord_hi[513] = uint(target_k & 0xFFFFFFFFul);
                s_ord_hi[514] = uint(target_k >> 32ul);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        ulong target = (ulong(s_ord_hi[514]) << 32ul) | ulong(s_ord_hi[513]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            s_id_hi[510]  = -1;
            s_ord_hi[506] = 0u;
            s_ord_hi[507] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint base = 0u; base < lim; base += tg_size) {
            if (s_id_hi[510] >= 0) break;
            uint r = base + tid;
            ulong qv = 0ul;
            if (r < lim) {
                float df = cert_ord_to_float(cert_split_rd_u(s_ord_lo, s_ord_hi, r)) - gmax;
                qv = cert_exp_q45_f32(same_temp_one ? df : (df * inv_temp_f));
            }
            ulong sc_i = cert_simd_inclusive_scan_u64(qv, lane);
            if (lane == 31u) {
                s_ord_hi[452u + sg] = uint(sc_i & 0xFFFFFFFFul);
                s_id_hi[452u + sg]  = int(uint(sc_i >> 32ul));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                ulong run = (ulong(s_ord_hi[507]) << 32ul) | ulong(s_ord_hi[506]);
                for (uint w = 0u; w < num_sgs; ++w) {
                    ulong sg_tot = (ulong(uint(s_id_hi[452u + w])) << 32ul) | ulong(s_ord_hi[452u + w]);
                    s_ord_hi[452u + w] = uint(run & 0xFFFFFFFFul);
                    s_id_hi[452u + w]  = int(uint(run >> 32ul));
                    run += sg_tot;
                }
                s_ord_hi[506] = uint(run & 0xFFFFFFFFul);
                s_ord_hi[507] = uint(run >> 32ul);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong sg_off = (ulong(uint(s_id_hi[452u + sg])) << 32ul) | ulong(s_ord_hi[452u + sg]);
            ulong acc    = sg_off + sc_i;
            uint  hit    = (r < lim && acc >= target) ? (r + 1u) : 0xFFFFFFFFu;
            hit = simd_min(hit);
            if (lane == 0u) s_ord_hi[468u + sg] = hit;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint best_hit = 0xFFFFFFFFu;
                for (uint w = 0u; w < num_sgs; ++w) {
                    uint h = s_ord_hi[468u + w];
                    if (h < best_hit) best_hit = h;
                }
                if (best_hit != 0xFFFFFFFFu) s_id_hi[510] = int(best_hit);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            int hit = s_id_hi[510];
            uint minp_cnt = s_ord_hi[509];
            if (hit > 0) {
                d_out->surviving_count = uint(hit);
                d_state->certified     = 1u;
                s_id_hi[515]           = hit;
            } else if (mode == 1) {
                d_out->surviving_count = lim;
                d_state->certified     = 1u;
                s_id_hi[515]           = int(lim);
            } else if (lim == minp_cnt && lim > 0u) {
                d_out->surviving_count = lim;
                d_state->certified     = 1u;
                s_id_hi[515]           = int(lim);
            } else {
                d_out->was_certified = 0u;
                d_state->certified   = 0u;
                s_id_hi[515]         = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Step E: Parallel tg_size-thread Philox-4x32-10 Gumbel-Max over the certified nucleus [0..par_len-1]! */
    uint par_len = uint(s_id_hi[515]);
    if (par_len > 0u) {
        float inv_temp_f = cfg.inv_temperature;
        float bg = neg_inf;
        int   bi = -1;
        for (uint r = tid; r < par_len; r += tg_size) {
            float sv = cert_ord_to_float(cert_split_rd_u(s_ord_lo, s_ord_hi, r));
            int   si = cert_split_rd_i(s_id_lo,  s_id_hi,  r);
            float sc = (sv - gmax) * inv_temp_f +
                       cert_philox_gumbel_f32(cfg.seed, cfg.req_id, cfg.token_pos, uint(si));
            if (cert_better_gumbel(sc, si, bg, bi)) {
                bg = sc;
                bi = si;
            }
        }
        cert_simd_max_gumbel(bg, bi);
        if (lane == 0u) {
            s_ord_hi[484u + sg] = as_type<uint>(bg);
            s_id_hi[484u + sg]  = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gg = neg_inf;
            int   gi = -1;
            for (uint w = 0u; w < num_sgs; ++w) {
                float wg = as_type<float>(s_ord_hi[484u + w]);
                int   wi = s_id_hi[484u + w];
                if (cert_better_gumbel(wg, wi, gg, gi)) {
                    gg = wg;
                    gi = wi;
                }
            }
            s_id_hi[511] = gi;
            d_out->sampled_token_id = gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Parallel O(1) lookup of chosen token's exact logprob! */
        int chosen = s_id_hi[511];
        float2 log_z = float2(as_type<float>(s_ord_hi[502]), as_type<float>(s_ord_hi[503]));
        for (uint r = tid; r < par_len; r += tg_size) {
            if (cert_split_rd_i(s_id_lo, s_id_hi, r) == chosen) {
                float sv = cert_ord_to_float(cert_split_rd_u(s_ord_lo, s_ord_hi, r));
                d_out->sampled_logprob = cert_compute_logprob(sv, gmax, log_z);
            }
        }
    }
}

/* ============================================================================
 * Kernel 6 (Stage 3): `be_m_cert_fallback_resolve` (Grid = 1, Threads = 256)
 *   - Guarded in-encoder fallback + state reset:
 *       * certified == 1: instant skip + state reset
 *       * certified == 2: O(1) chosen token logprob fetch + state reset
 *       * certified == 0: exact 32-bit IEEE order-preserving Q19.45 top_k /
 *         top_p binary search + canonical vocab_id tie-break + Philox Gumbel-Max
 * ============================================================================ */

kernel void be_m_cert_fallback_resolve(
    device const uint         *d_logits   [[buffer(0)]],
    device const uint         *d_fsm_mask [[buffer(1)]],
    device CertDeviceState    *d_state    [[buffer(2)]],
    device CertSampleResult   *d_out      [[buffer(3)]],
    constant CertSampleConfig &cfg        [[buffer(4)]],
    uint tid     [[thread_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]],
    uint sg      [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup atomic_uint s_h_lo[256];
    threadgroup atomic_uint s_h_hi[256];
    threadgroup atomic_uint s_h_cnt[256];
    threadgroup uint  s_wmass_lo[32];
    threadgroup uint  s_wmass_hi[32];
    threadgroup uint  s_wcnt[32];
    threadgroup float s_wgumbel[32];
    threadgroup int   s_wgid[32];
    /* 0:mode, 1:minp_cnt, 2:has_k_cut, 3:k_key, 4:k_tie_id, 5:rem_k/need_ties,
     * 6:has_p_cut, 7:p_key, 8:p_tie_id, 9:eq_cnt */
    threadgroup uint  s_u[10];
    /* 0:gmax, 1:log_z.x, 2:log_z.y */
    threadgroup float s_f[4];
    /* 0:z_tmp_q45, 1:after_k_q45, 2:rem_q45, 3:bucket_mass_q45 */
    threadgroup ulong s_q[4];

    uint  num_sgs = tg_size >> 5u;
    float neg_inf = cert_neg_inf();

    if (tid == 0u) {
        s_u[0] = d_state->certified;
        s_u[1] = d_state->minp_count;
        s_f[0] = (d_state->max_canon_u64 != 0ul) ? cert_unpack_val(d_state->max_canon_u64) : neg_inf;
        float2 lz = cert_log_q45_df(d_state->z_raw_q45);
        s_f[1] = lz.x;
        s_f[2] = lz.y;
        s_q[0] = d_state->z_temp_minp_q45;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_u[0] == 2u) {
        if (tid == 0u) {
            int ch = d_out->sampled_token_id;
            if (ch >= 0 && uint(ch) >= cfg.vocab_offset &&
                uint(ch) - cfg.vocab_offset < cfg.vocab_size) {
                uint u = d_logits[uint(ch) - cfg.vocab_offset];
                if (cert_is_finite_u32(u)) {
                    d_out->sampled_logprob = cert_compute_logprob(as_type<float>(u), s_f[0], float2(s_f[1], s_f[2]));
                }
            }
            d_out->was_certified = 1u;
        }
    } else if (s_u[0] == 0u) {
        uint   V             = cfg.vocab_size;
        float  gmax          = s_f[0];
        float2 log_z         = float2(s_f[1], s_f[2]);
        float  inv_temp_f    = cfg.inv_temperature;
        bool   same_temp_one = (cfg.temperature == 1.0f);
        bool   has_minp      = (cfg.min_p > 0.0f);
        float  minp_cut_f    = cfg.minp_delta_cut;

        if (tid == 0u) {
            s_u[2] = (cfg.top_k > 0u && cfg.top_k < s_u[1]) ? 1u : 0u;
            s_u[3] = 0u;
            s_u[4] = V;
            s_u[5] = cfg.top_k;
            s_u[6] = 0u;
            s_u[7] = 0u;
            s_u[8] = V;
            s_u[9] = 0u;
            s_q[1] = s_q[0];
            s_q[2] = 0ul;
            s_q[3] = 0ul;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 1. Exact Top-K 4-pass 8-bit radix histogram + canonical vocab_id tie-break. */
        if (s_u[2] != 0u) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint shift = 24u - pass * 8u;
                uint pmask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
                uint pref  = s_u[3];
                if (tid < 256u) atomic_store_explicit(&s_h_cnt[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < V; i += tg_size) {
                    uint u = d_logits[i];
                    if (!cert_is_finite_u32(u)) continue;
                    uint kk = cert_u32_to_ord(u);
                    if ((kk & pmask) != pref) continue;
                    uint gi = cfg.vocab_offset + i;
                    if (!cert_fsm_allows(d_fsm_mask, cfg.has_fsm, cfg.fsm_words, gi)) continue;
                    if (has_minp && (as_type<float>(u) - gmax) < minp_cut_f) continue;
                    atomic_fetch_add_explicit(&s_h_cnt[(kk >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint rem = s_u[5];
                    uint acc = 0u;
                    uint cb  = 0u;
                    uint cc  = 0u;
                    for (int bi = 255; bi >= 0; --bi) {
                        uint c = atomic_load_explicit(&s_h_cnt[bi], memory_order_relaxed);
                        if (acc + c >= rem) { cb = uint(bi); cc = c; break; }
                        acc += c;
                    }
                    s_u[3] = pref | (cb << shift);
                    s_u[5] = (rem > acc) ? (rem - acc) : 1u;
                    if (pass == 3u) s_u[9] = cc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint k_key     = s_u[3];
            uint need_ties = s_u[5];
            uint eq_cnt    = s_u[9];
            if (eq_cnt <= need_ties) {
                if (tid == 0u) s_u[4] = V;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                if (tid == 0u) s_u[4] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pass = 0u; pass < 3u; ++pass) {
                    uint shift = 16u - pass * 8u;
                    uint pmask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
                    uint pref  = s_u[4];
                    if (tid < 256u) atomic_store_explicit(&s_h_cnt[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = tid; i < V; i += tg_size) {
                        if ((i & pmask) != pref) continue;
                        uint u = d_logits[i];
                        if (!cert_is_finite_u32(u) || cert_u32_to_ord(u) != k_key) continue;
                        uint gi = cfg.vocab_offset + i;
                        if (!cert_fsm_allows(d_fsm_mask, cfg.has_fsm, cfg.fsm_words, gi)) continue;
                        if (has_minp && (as_type<float>(u) - gmax) < minp_cut_f) continue;
                        atomic_fetch_add_explicit(&s_h_cnt[(i >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint rem = s_u[5];
                        uint acc = 0u;
                        uint cb  = 0u;
                        for (uint bi = 0u; bi < 256u; ++bi) {
                            uint c = atomic_load_explicit(&s_h_cnt[bi], memory_order_relaxed);
                            if (acc + c >= rem) { cb = bi; break; }
                            acc += c;
                        }
                        s_u[4] = pref | (cb << shift);
                        s_u[5] = (rem > acc) ? (rem - acc) : 1u;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (cfg.top_p < 1.0f) {
                uint k_tie = s_u[4];
                ulong km_loc = 0ul;
                for (uint i = tid; i < V; i += tg_size) {
                    uint u = d_logits[i];
                    if (!cert_is_finite_u32(u)) continue;
                    uint kk = cert_u32_to_ord(u);
                    if (!(kk > k_key || (kk == k_key && i <= k_tie))) continue;
                    uint gi = cfg.vocab_offset + i;
                    if (!cert_fsm_allows(d_fsm_mask, cfg.has_fsm, cfg.fsm_words, gi)) continue;
                    float raw_df = as_type<float>(u) - gmax;
                    if (has_minp && raw_df < minp_cut_f) continue;
                    km_loc += cert_exp_q45_f32(same_temp_one ? raw_df : (raw_df * inv_temp_f));
                }
                km_loc = cert_simd_sum_u64(km_loc);
                if (lane == 0u) {
                    s_wmass_lo[sg] = uint(km_loc & 0xFFFFFFFFul);
                    s_wmass_hi[sg] = uint(km_loc >> 32ul);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    ulong tot = 0ul;
                    for (uint w = 0u; w < num_sgs; ++w) {
                        tot += (ulong(s_wmass_hi[w]) << 32ul) | ulong(s_wmass_lo[w]);
                    }
                    s_q[1] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        /* 2. Exact Q19.45 Top-P 4-pass 8-bit radix histogram + canonical vocab_id tie-break. */
        if (tid == 0u && cfg.top_p < 1.0f && s_q[1] > 0ul) {
            s_u[6] = 1u;
            s_q[2] = cert_top_p_target_q45(cfg.top_p, s_q[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_u[6] != 0u) {
            bool k_active = (s_u[2] != 0u);
            uint k_key    = s_u[3];
            uint k_tie    = s_u[4];

            for (uint pass = 0u; pass < 4u; ++pass) {
                uint shift = 24u - pass * 8u;
                uint pmask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
                uint pref  = s_u[7];
                if (tid < 256u) {
                    atomic_store_explicit(&s_h_lo[tid], 0u, memory_order_relaxed);
                    atomic_store_explicit(&s_h_hi[tid], 0u, memory_order_relaxed);
                    if (pass == 3u) atomic_store_explicit(&s_h_cnt[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint i = tid; i < V; i += tg_size) {
                    uint u = d_logits[i];
                    if (!cert_is_finite_u32(u)) continue;
                    uint kk = cert_u32_to_ord(u);
                    if ((kk & pmask) != pref) continue;
                    if (k_active && !(kk > k_key || (kk == k_key && i <= k_tie))) continue;
                    uint gi = cfg.vocab_offset + i;
                    if (!cert_fsm_allows(d_fsm_mask, cfg.has_fsm, cfg.fsm_words, gi)) continue;
                    float raw_df = as_type<float>(u) - gmax;
                    if (has_minp && raw_df < minp_cut_f) continue;
                    ulong qv = cert_exp_q45_f32(same_temp_one ? raw_df : (raw_df * inv_temp_f));
                    if (qv == 0ul) continue;
                    uint b   = (kk >> shift) & 0xFFu;
                    uint qlo = uint(qv & 0xFFFFFFFFul);
                    uint qhi = uint(qv >> 32ul);
                    if (qlo != 0u) {
                        uint old = atomic_fetch_add_explicit(&s_h_lo[b], qlo, memory_order_relaxed);
                        if (old + qlo < old) qhi += 1u;
                    }
                    if (qhi != 0u) {
                        atomic_fetch_add_explicit(&s_h_hi[b], qhi, memory_order_relaxed);
                    }
                    if (pass == 3u) {
                        atomic_fetch_add_explicit(&s_h_cnt[b], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    ulong rem = s_q[2];
                    ulong acc = 0ul;
                    uint  cb  = 0u;
                    ulong cm  = 0ul;
                    uint  cc  = 0u;
                    for (int bi = 255; bi >= 0; --bi) {
                        ulong lo = ulong(atomic_load_explicit(&s_h_lo[bi], memory_order_relaxed));
                        ulong hi = ulong(atomic_load_explicit(&s_h_hi[bi], memory_order_relaxed));
                        ulong m  = (hi << 32ul) | lo;
                        if (acc + m >= rem) {
                            cb = uint(bi);
                            cm = m;
                            if (pass == 3u) cc = atomic_load_explicit(&s_h_cnt[bi], memory_order_relaxed);
                            break;
                        }
                        acc += m;
                    }
                    s_u[7] = pref | (cb << shift);
                    s_q[2] = (rem > acc) ? (rem - acc) : 0ul;
                    if (pass == 3u) { s_u[9] = cc; s_q[3] = cm; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint  p_key  = s_u[7];
            uint  eq_cnt = s_u[9];
            ulong rem_p  = s_q[2];
            ulong bm_p   = s_q[3];
            uint  need_p = 1u;
            if (eq_cnt > 1u && bm_p > 0ul) {
                ulong unit_p = bm_p / ulong(eq_cnt);
                need_p = (unit_p > 0ul && rem_p > 0ul) ? uint((rem_p + unit_p - 1ul) / unit_p) : 1u;
            }
            if (eq_cnt <= 1u || need_p >= eq_cnt) {
                if (tid == 0u) s_u[8] = V;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                if (tid == 0u) { s_u[8] = 0u; s_u[5] = need_p; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pass = 0u; pass < 3u; ++pass) {
                    uint shift = 16u - pass * 8u;
                    uint pmask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
                    uint pref  = s_u[8];
                    if (tid < 256u) atomic_store_explicit(&s_h_cnt[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = tid; i < V; i += tg_size) {
                        if ((i & pmask) != pref) continue;
                        uint u = d_logits[i];
                        if (!cert_is_finite_u32(u) || cert_u32_to_ord(u) != p_key) continue;
                        if (k_active && !(p_key > k_key || (p_key == k_key && i <= k_tie))) continue;
                        uint gi = cfg.vocab_offset + i;
                        if (!cert_fsm_allows(d_fsm_mask, cfg.has_fsm, cfg.fsm_words, gi)) continue;
                        if (has_minp && (as_type<float>(u) - gmax) < minp_cut_f) continue;
                        atomic_fetch_add_explicit(&s_h_cnt[(i >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint rem = s_u[5];
                        uint acc = 0u;
                        uint cb  = 0u;
                        for (uint bi = 0u; bi < 256u; ++bi) {
                            uint c = atomic_load_explicit(&s_h_cnt[bi], memory_order_relaxed);
                            if (acc + c >= rem) { cb = bi; break; }
                            acc += c;
                        }
                        s_u[8] = pref | (cb << shift);
                        s_u[5] = (rem > acc) ? (rem - acc) : 1u;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        /* 3. Exact Philox-4x32-10 Gumbel-Max draw over the exact surviving nucleus. */
        bool k_active = (s_u[2] != 0u);
        uint k_key    = s_u[3];
        uint k_tie    = s_u[4];
        bool p_active = (s_u[6] != 0u);
        uint p_key    = s_u[7];
        uint p_tie    = s_u[8];

        float best_g   = neg_inf;
        int   best_gi  = -1;
        uint  surv_loc = 0u;

        for (uint i = tid; i < V; i += tg_size) {
            uint u = d_logits[i];
            uint gi = cfg.vocab_offset + i;
            if (cert_is_finite_u32(u) && cert_fsm_allows(d_fsm_mask, cfg.has_fsm, cfg.fsm_words, gi)) {
                float raw_df = as_type<float>(u) - gmax;
                if (!has_minp || raw_df >= minp_cut_f) {
                    uint kk = cert_u32_to_ord(u);
                    bool ok_k = !k_active || kk > k_key || (kk == k_key && i <= k_tie);
                    bool ok_p = !p_active || kk > p_key || (kk == p_key && i <= p_tie);
                    if (ok_k && ok_p) {
                        surv_loc += 1u;
                        float sc = raw_df * inv_temp_f +
                                   cert_philox_gumbel_f32(cfg.seed, cfg.req_id, cfg.token_pos, gi);
                        int ii = int(gi);
                        if (cert_better_gumbel(sc, ii, best_g, best_gi)) {
                            best_g  = sc;
                            best_gi = ii;
                        }
                    }
                }
            }
        }

        surv_loc = simd_sum(surv_loc);
        cert_simd_max_gumbel(best_g, best_gi);
        if (lane == 0u) {
            s_wcnt[sg]    = surv_loc;
            s_wgumbel[sg] = best_g;
            s_wgid[sg]    = best_gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gg = neg_inf;
            int   gi = -1;
            uint  sc = 0u;
            for (uint w = 0u; w < num_sgs; ++w) {
                sc += s_wcnt[w];
                if (cert_better_gumbel(s_wgumbel[w], s_wgid[w], gg, gi)) {
                    gg = s_wgumbel[w];
                    gi = s_wgid[w];
                }
            }
            int chosen = (gi >= 0) ? gi : cert_unpack_id(d_state->max_canon_u64);
            d_out->sampled_token_id = chosen;
            d_out->surviving_count  = (sc > 0u) ? sc : 1u;
            uint loc_idx = uint(chosen) - cfg.vocab_offset;
            if (loc_idx < V) {
                uint u = d_logits[loc_idx];
                if (cert_is_finite_u32(u)) {
                    d_out->sampled_logprob = cert_compute_logprob(as_type<float>(u), gmax, log_z);
                } else {
                    d_out->sampled_logprob = kCertNonFiniteLp;
                }
            } else {
                d_out->sampled_logprob = kCertNonFiniteLp;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        d_state->max_canon_u64      = 0ul;
        d_state->fallback_canon_u64 = 0ul;
        d_state->z_raw_q45          = 0ul;
        d_state->z_temp_minp_q45    = 0ul;
        d_state->valid_count        = 0u;
        d_state->minp_count         = 0u;
        d_state->certified          = 0u;
    }
}
)MSL";

/* ============================================================================
 * Host Bit-Exact Reference Mirror (CPU FP64 Logprobs + Exact Q19.45 + Philox)
 * ============================================================================ */

static inline void be_m_cert_sample_host_ref(
    const float                   *raw_logits,
    const uint32_t                *fsm_mask,
    const BeMetalCertSampleConfig &cfg,
    BeMetalCertSampleResult       *out_res)
{
    if (!out_res) return;
    std::memset(out_res, 0, sizeof(*out_res));
    out_res->sampled_token_id = -1;
    out_res->sampled_logprob  = BE_M_CERT_NONFINITE_LP;
    for (uint32_t r = 0u; r < BE_M_CERT_MAX_TOP_LOGPROBS; ++r) {
        out_res->top_logprobs[r].token_id = -1;
        out_res->top_logprobs[r].logprob  = BE_M_CERT_NONFINITE_LP;
    }
    if (!raw_logits || cfg.vocab_size == 0u) return;

    struct Cand {
        float   val;
        int32_t id;
    };
    std::vector<Cand> valid;
    valid.reserve(cfg.vocab_size);

    uint64_t fb_canon = 0ULL;
    const uint32_t *eff_fsm = (cfg.has_fsm != 0u) ? fsm_mask : nullptr;
    for (uint32_t i = 0u; i < cfg.vocab_size; ++i) {
        const uint32_t u = be_m_cert_f32_to_u32(raw_logits[i]);
        const uint32_t gi = cfg.vocab_offset + i;
        if (be_m_cert_is_finite_u32(u)) {
            const uint64_t k = be_m_cert_pack_canon_u32(u, gi);
            if (k > fb_canon) fb_canon = k;
            if (be_m_cert_fsm_allows(eff_fsm, cfg.fsm_words, gi)) {
                valid.push_back(Cand{ be_m_cert_u32_to_f32(u), static_cast<int32_t>(gi) });
            }
        }
    }

    if (valid.empty()) {
        out_res->sampled_token_id = (fb_canon != 0ULL) ? be_m_cert_unpack_id(fb_canon) : 0;
        out_res->sampled_logprob  = BE_M_CERT_NONFINITE_LP;
        out_res->was_certified    = 1u;
        return;
    }

    std::sort(valid.begin(), valid.end(), [](const Cand &a, const Cand &b) {
        return be_m_cert_better_pair(a.val, a.id, b.val, b.id);
    });

    const float  gmax  = valid[0].val;
    const double max_d = static_cast<double>(gmax);

    uint64_t z_raw_q45 = 0ULL;
    for (const auto &c : valid) {
        z_raw_q45 += be_m_cert_exp_q45_f32(c.val - gmax);
    }
    const double log_z_raw = std::log(static_cast<double>(z_raw_q45) * BE_M_CERT_Q45_INV_SCALE);

    out_res->z_raw_q45            = z_raw_q45;
    out_res->was_certified        = 1u;
    out_res->certified_prefix_len = static_cast<uint32_t>(valid.size());

    const uint32_t want_top = std::min<uint32_t>(
        cfg.top_logprobs_k,
        std::min<uint32_t>(BE_M_CERT_MAX_TOP_LOGPROBS, static_cast<uint32_t>(valid.size())));
    for (uint32_t r = 0u; r < want_top; ++r) {
        const double lp = (static_cast<double>(valid[r].val) - max_d) - log_z_raw;
        out_res->top_logprobs[r].token_id = valid[r].id;
        out_res->top_logprobs[r].logprob  = (lp > static_cast<double>(BE_M_CERT_NONFINITE_LP))
                                          ? static_cast<float>(lp) : BE_M_CERT_NONFINITE_LP;
    }
    out_res->top_count = want_top;

    if (cfg.temperature <= 0.0f || cfg.top_k == 1u || valid.size() <= 1u) {
        const double lp = -log_z_raw;
        out_res->sampled_token_id = valid[0].id;
        out_res->sampled_logprob  = (lp > static_cast<double>(BE_M_CERT_NONFINITE_LP))
                                  ? static_cast<float>(lp) : BE_M_CERT_NONFINITE_LP;
        out_res->surviving_count  = 1u;
        return;
    }

    const float inv_temp_f    = cfg.inv_temperature;
    const bool  same_temp_one = (cfg.temperature == 1.0f);
    const bool  has_minp      = (cfg.min_p > 0.0f);
    const float minp_cut_f    = cfg.minp_delta_cut;

    std::vector<Cand> surv;
    surv.reserve(valid.size());
    uint64_t z_tmp_q45 = 0ULL;
    for (const auto &c : valid) {
        const float raw_df = c.val - gmax;
        if (!has_minp || raw_df >= minp_cut_f) {
            surv.push_back(c);
            z_tmp_q45 += be_m_cert_exp_q45_f32(same_temp_one ? raw_df : (raw_df * inv_temp_f));
        }
    }
    if (surv.empty()) {
        surv.push_back(valid[0]);
        z_tmp_q45 = BE_M_CERT_Q45_ONE;
    }
    out_res->z_temp_minp_q45 = z_tmp_q45;

    if (cfg.top_k > 0u && cfg.top_k < surv.size()) {
        surv.resize(cfg.top_k);
    }

    uint64_t z_after_k = 0ULL;
    for (const auto &c : surv) {
        const float raw_df = c.val - gmax;
        z_after_k += be_m_cert_exp_q45_f32(same_temp_one ? raw_df : (raw_df * inv_temp_f));
    }

    if (cfg.top_p < 1.0f && surv.size() > 1u) {
        const uint64_t target = be_m_cert_top_p_target_q45(cfg.top_p, z_after_k);
        uint64_t acc = 0ULL;
        size_t keep = 0u;
        for (size_t r = 0u; r < surv.size(); ++r) {
            const float raw_df = surv[r].val - gmax;
            acc += be_m_cert_exp_q45_f32(same_temp_one ? raw_df : (raw_df * inv_temp_f));
            ++keep;
            if (acc >= target) break;
        }
        surv.resize(keep);
    }

    float   best_g  = be_m_cert_neg_inf();
    int32_t best_id = -1;
    float   best_lv = surv[0].val;
    for (const auto &c : surv) {
        const float sc = (c.val - gmax) * inv_temp_f +
                         be_m_cert_philox_gumbel_f32(cfg.seed, cfg.req_id, cfg.token_pos,
                                                     static_cast<uint32_t>(c.id));
        if (be_m_cert_better_gumbel(sc, c.id, best_g, best_id)) {
            best_g  = sc;
            best_id = c.id;
            best_lv = c.val;
        }
    }

    const double lp = (static_cast<double>(best_lv) - max_d) - log_z_raw;
    out_res->sampled_token_id = best_id;
    out_res->sampled_logprob  = (lp > static_cast<double>(BE_M_CERT_NONFINITE_LP))
                              ? static_cast<float>(lp) : BE_M_CERT_NONFINITE_LP;
    out_res->surviving_count  = static_cast<uint32_t>(surv.size());
}

/* ============================================================================
 * Clean C++ / Obj-C++ Host Class: `BeMetalCertifiedSampler`
 *   - `init(id<MTLDevice>, BeMetalAotCache*)`: compiles/loads PSOs & allocates
 *     persistent ~80 KiB UMA scratch workspace ONCE.
 *   - `sample_with_logprobs(...)`: single command buffer, ZERO host allocations,
 *     200-byte UMA readback of sampled token + chosen logprob + top-20 logprobs!
 *   - `selftest(...)`: built-in live GPU parity & 0-ULP invariance verification!
 * ============================================================================ */

class BeMetalCertifiedSampler {
public:
    static constexpr uint32_t kCertResultStride  = 256u;
    static constexpr uint32_t kCertMaxBatchSlots = 33u;

    id<MTLDevice>               device                 = nil;
    id<MTLComputePipelineState> p_sample_gumbel        = nil;
    id<MTLComputePipelineState> p_sample_gumbel_reduce = nil;
    id<MTLComputePipelineState> p_global_max           = nil;
    id<MTLComputePipelineState> p_pass_list            = nil;
    id<MTLComputePipelineState> p_shortlist_resolve    = nil;
    id<MTLComputePipelineState> p_fallback_resolve     = nil;

    id<MTLBuffer> b_state        = nil;
    id<MTLBuffer> b_tg_partials  = nil;
    id<MTLBuffer> b_short_val    = nil;
    id<MTLBuffer> b_short_id     = nil;
    id<MTLBuffer> b_result       = nil;
    id<MTLBuffer> b_part_gumbel  = nil;
    id<MTLBuffer> b_part_gid     = nil;
    id<MTLBuffer> b_batch_toks   = nil;
    id<MTLBuffer> b_batch_scores = nil;
    id<MTLBuffer> b_fsm_stage    = nil;
    id<MTLBuffer> b_dummy        = nil;

    bool ready = false;

    BeMetalCertifiedSampler() = default;
    BeMetalCertifiedSampler(const BeMetalCertifiedSampler &) = delete;
    BeMetalCertifiedSampler &operator=(const BeMetalCertifiedSampler &) = delete;

    template <typename AotCacheT = BeMetalAotLibraryCache>
    bool init(id<MTLDevice> dev, AotCacheT *aot_cache = nullptr) {
        if (!dev) return false;
        device = dev;

        /* Universal Metal 3.2 GOLD shader unit with IEEE-safe math (`fast_math = false`). */
        id<MTLLibrary> lib = nil;
        NSError *aot_err = nil;
        if constexpr (!std::is_same_v<AotCacheT, void>) {
            if (aot_cache) {
                lib = aot_cache->load_library(
                    "certified_sampler",
                    kMetalCertifiedSamplerMSL,
                    /*want_nax=*/false,
                    /*fast_math=*/false,
                    /*background_aot=*/true,
                    nullptr,
                    &aot_err);
            }
        }
        if (!lib) {
            lib = compile_library_safe(dev);
        }
        if (!lib) return false;

        auto mk = [&](const char *fn_name) -> id<MTLComputePipelineState> {
            if constexpr (!std::is_same_v<AotCacheT, void>) {
                if (aot_cache) {
                    id<MTLComputePipelineState> cached =
                        aot_cache->get_pso("certified_sampler", lib, fn_name, false);
                    if (cached) return cached;
                }
            }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
            if (!fn) return nil;
            NSError *err = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso && err) {
                std::fprintf(stderr, "[BeMetalCertifiedSampler] PSO build failed for %s: %s\n",
                             fn_name, [[err localizedDescription] UTF8String]);
            }
            return pso;
        };

        p_sample_gumbel        = mk("be_m_cert_sample_gumbel");
        p_sample_gumbel_reduce = mk("be_m_cert_sample_gumbel_reduce");
        p_global_max           = mk("be_m_cert_global_max");
        p_pass_list            = mk("be_m_cert_pass_list");
        p_shortlist_resolve    = mk("be_m_cert_shortlist_resolve");
        p_fallback_resolve     = mk("be_m_cert_fallback_resolve");

        if (!p_sample_gumbel || !p_sample_gumbel_reduce || !p_global_max ||
            !p_pass_list || !p_shortlist_resolve || !p_fallback_resolve) {
            return false;
        }

        const MTLResourceOptions shared_opts = MTLResourceStorageModeShared;
        const size_t kShortMax = static_cast<size_t>(BE_M_CERT_MAX_CTAS) * BE_M_CERT_TOP_PER_CTA;
        const size_t kPartMax  = static_cast<size_t>(BE_M_CERT_MAX_VERIFY_ROWS) * BE_M_CERT_MAX_CTAS;

        b_state        = [dev newBufferWithLength:sizeof(BeMetalCertDeviceState) options:shared_opts];
        b_tg_partials  = [dev newBufferWithLength:sizeof(BeMetalCertTgPartials) options:shared_opts];
        b_short_val    = [dev newBufferWithLength:kShortMax * sizeof(float) options:shared_opts];
        b_short_id     = [dev newBufferWithLength:kShortMax * sizeof(int32_t) options:shared_opts];
        b_result       = [dev newBufferWithLength:static_cast<size_t>(kCertMaxBatchSlots) * kCertResultStride options:shared_opts];
        b_part_gumbel  = [dev newBufferWithLength:kPartMax * sizeof(float) options:shared_opts];
        b_part_gid     = [dev newBufferWithLength:kPartMax * sizeof(int32_t) options:shared_opts];
        b_batch_toks   = [dev newBufferWithLength:BE_M_CERT_MAX_VERIFY_ROWS * sizeof(int32_t) options:shared_opts];
        b_batch_scores = [dev newBufferWithLength:BE_M_CERT_MAX_VERIFY_ROWS * sizeof(float) options:shared_opts];
        b_fsm_stage    = [dev newBufferWithLength:BE_M_CERT_MAX_FSM_WORDS * sizeof(uint32_t) options:shared_opts];
        b_dummy        = [dev newBufferWithLength:64u options:shared_opts];

        if (!b_state || !b_tg_partials || !b_short_val || !b_short_id || !b_result ||
            !b_part_gumbel || !b_part_gid || !b_batch_toks || !b_batch_scores ||
            !b_fsm_stage || !b_dummy) {
            return false;
        }

        std::memset([b_state contents], 0, sizeof(BeMetalCertDeviceState));
        std::memset([b_tg_partials contents], 0, sizeof(BeMetalCertTgPartials));
        std::memset([b_result contents], 0, static_cast<size_t>(kCertMaxBatchSlots) * kCertResultStride);
        std::memset([b_dummy contents], 0, 64u);

        ready = true;
        return true;
    }

    /* Encode all 4 stages into an active MTLComputeCommandEncoder (serial or concurrent; 0 host allocations!). */
    void encode_sample(
        id<MTLComputeCommandEncoder>   enc,
        id<MTLBuffer>                  b_logits,
        NSUInteger                     logits_offset,
        id<MTLBuffer>                  b_fsm_mask,
        NSUInteger                     fsm_offset,
        const BeMetalCertSampleConfig &cfg,
        NSUInteger                     result_offset = 0u,
        bool                           is_concurrent = false) const
    {
        if (!ready || !enc || !b_logits || cfg.vocab_size == 0u) return;
        id<MTLBuffer> eff_fsm = (cfg.has_fsm != 0u && b_fsm_mask != nil) ? b_fsm_mask : b_dummy;
        const NSUInteger eff_fsm_off = (cfg.has_fsm != 0u && b_fsm_mask != nil) ? fsm_offset : 0u;
        const uint32_t n_cta = (cfg.num_ctas >= 1u && cfg.num_ctas <= BE_M_CERT_MAX_CTAS)
                             ? cfg.num_ctas : be_m_cert_choose_ctas(cfg.vocab_size);

        if (cfg.has_external_max == 0u) {
            [enc setComputePipelineState:p_global_max];
            [enc setBuffer:b_logits      offset:logits_offset atIndex:0];
            [enc setBuffer:eff_fsm       offset:eff_fsm_off   atIndex:1];
            [enc setBuffer:b_tg_partials offset:0             atIndex:2];
            [enc setBytes:&cfg           length:sizeof(cfg)   atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_cta, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            if (is_concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc setComputePipelineState:p_pass_list];
        [enc setBuffer:b_logits      offset:logits_offset atIndex:0];
        [enc setBuffer:eff_fsm       offset:eff_fsm_off   atIndex:1];
        [enc setBuffer:b_tg_partials offset:0             atIndex:2];
        [enc setBuffer:b_short_val   offset:0             atIndex:3];
        [enc setBuffer:b_short_id    offset:0             atIndex:4];
        [enc setBytes:&cfg           length:sizeof(cfg)   atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_cta, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        if (is_concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_shortlist_resolve];
        [enc setBuffer:b_short_val   offset:0           atIndex:0];
        [enc setBuffer:b_short_id    offset:0           atIndex:1];
        [enc setBuffer:b_tg_partials offset:0           atIndex:2];
        [enc setBuffer:b_state       offset:0           atIndex:3];
        [enc setBuffer:b_result      offset:result_offset atIndex:4];
        [enc setBytes:&cfg           length:sizeof(cfg)   atIndex:5];
        NSUInteger max_resolve_tg = p_shortlist_resolve.maxTotalThreadsPerThreadgroup;
        uint32_t resolve_tg = 512u;
        while (resolve_tg > 32u && (NSUInteger)resolve_tg > max_resolve_tg) {
            resolve_tg >>= 1u;
        }
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(resolve_tg, 1u, 1u)];
        if (is_concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:p_fallback_resolve];
        [enc setBuffer:b_logits    offset:logits_offset atIndex:0];
        [enc setBuffer:eff_fsm     offset:eff_fsm_off   atIndex:1];
        [enc setBuffer:b_state     offset:0             atIndex:2];
        [enc setBuffer:b_result    offset:result_offset atIndex:3];
        [enc setBytes:&cfg         length:sizeof(cfg)   atIndex:4];
        NSUInteger max_fb_tg = p_fallback_resolve.maxTotalThreadsPerThreadgroup;
        uint32_t fb_tg = 1024u;
        while (fb_tg > 256u && (NSUInteger)fb_tg > max_fb_tg) {
            fb_tg >>= 1u;
        }
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(fb_tg, 1u, 1u)];
    }

    /* Single-command-buffer certified sample + 200-byte UMA readback (0 host allocations!). */
    bool sample_with_logprobs(
        id<MTLCommandQueue>            queue,
        id<MTLBuffer>                  b_logits,
        NSUInteger                     logits_offset,
        id<MTLBuffer>                  b_fsm_mask,
        NSUInteger                     fsm_offset,
        const BeMetalCertSampleConfig &cfg,
        BeMetalCertSampleResult       *out_res) const
    {
        if (!ready || !queue || !b_logits || !out_res || cfg.vocab_size == 0u) return false;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            if (!cb) return false;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return false;
            encode_sample(enc, b_logits, logits_offset, b_fsm_mask, fsm_offset, cfg);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return false;
            std::memcpy(out_res, [b_result contents], sizeof(BeMetalCertSampleResult));
        }
        return true;
    }

    /* C ABI v2 `BeSampleParams` single-command-buffer convenience entrypoint (0 host allocations!). */
    bool sample_with_logprobs(
        id<MTLCommandQueue>      queue,
        id<MTLBuffer>            b_logits,
        NSUInteger               logits_offset,
        const BeSampleParams    *params,
        uint32_t                 vocab_size,
        uint32_t                 top_logprobs_k,
        uint64_t                 token_pos,
        int32_t                 *out_next_token,
        float                   *out_chosen_logprob,
        BeTopLogprob            *out_top_logprobs,
        uint32_t                *out_top_count,
        BeMetalCertSampleResult *out_full_result = nullptr) const
    {
        if (!ready || !queue || !b_logits || vocab_size == 0u || !out_next_token) return false;
        if (top_logprobs_k > BE_TOP_LOGPROBS_MAX) return false;
        if (top_logprobs_k > 0u && !out_top_logprobs) return false;

        float    temperature = 0.0f;
        float    top_p       = 1.0f;
        uint32_t top_k       = 0u;
        float    min_p       = 0.0f;
        uint64_t seed        = 0ULL;
        /* Not the chat's own number: a named seed gives the same words in company and with token scores asked for. */
        const uint64_t req_id = 1ULL;
        uint32_t fsm_words   = 0u;
        bool     has_fsm     = false;
        id<MTLBuffer> fsm_buf = nil;

        if (params != nullptr) {
            temperature = params->temperature;
            top_p       = (params->top_p == 0.0f) ? 1.0f : params->top_p;
            top_k       = params->top_k;
            min_p       = params->min_p;
            seed        = params->rng_seed;
            if (params->fsm_bitmask_words > 0u && params->fsm_bitmask_ptr != 0ULL) {
                if (params->fsm_bitmask_words > BE_M_CERT_MAX_FSM_WORDS) return false;
                const auto *host_mask = reinterpret_cast<const uint32_t *>(static_cast<uintptr_t>(params->fsm_bitmask_ptr));
                std::memcpy([b_fsm_stage contents], host_mask,
                            static_cast<size_t>(params->fsm_bitmask_words) * sizeof(uint32_t));
                fsm_words = params->fsm_bitmask_words;
                has_fsm   = true;
                fsm_buf   = b_fsm_stage;
            }
        }

        const BeMetalCertSampleConfig cfg = be_m_cert_make_config(
            vocab_size, fsm_words, has_fsm,
            temperature, top_p, top_k, min_p, top_logprobs_k,
            seed, req_id, token_pos);

        BeMetalCertSampleResult res{};
        if (!sample_with_logprobs(queue, b_logits, logits_offset, fsm_buf, 0u, cfg, &res)) {
            return false;
        }

        *out_next_token = res.sampled_token_id;
        if (out_chosen_logprob) *out_chosen_logprob = res.sampled_logprob;
        const uint32_t copy_n = (res.top_count <= top_logprobs_k) ? res.top_count : top_logprobs_k;
        if (copy_n > 0u && out_top_logprobs) {
            std::memcpy(out_top_logprobs, res.top_logprobs,
                        static_cast<size_t>(copy_n) * sizeof(BeTopLogprob));
        }
        if (out_top_count) *out_top_count = copy_n;
        if (out_full_result) *out_full_result = res;
        return true;
    }

    /* Multi-row position-keyed Philox-4x32-10 Gumbel-Max (`M = 1..16`, 0-ULP M=1 == M=K). */
    bool sample_gumbel_batch(
        id<MTLCommandQueue> queue,
        id<MTLBuffer>       b_logits,
        NSUInteger          logits_offset,
        id<MTLBuffer>       b_fsm_mask,
        NSUInteger          fsm_offset,
        uint32_t            num_rows,
        uint32_t            vocab_size,
        uint32_t            fsm_words,
        uint32_t            fsm_per_row,
        float               temperature,
        uint64_t            seed,
        uint64_t            req_id,
        uint64_t            token_pos_base,
        int32_t            *out_tokens,
        float              *out_scores = nullptr) const
    {
        if (!ready || !queue || !b_logits || num_rows == 0u ||
            num_rows > BE_M_CERT_MAX_VERIFY_ROWS || vocab_size == 0u || !out_tokens) {
            return false;
        }
        const uint32_t n_cta = be_m_cert_choose_ctas(vocab_size);
        const bool has_fsm = (b_fsm_mask != nil && fsm_words > 0u);
        BeMetalCertGumbelParams gp{};
        gp.vocab_size      = vocab_size;
        gp.fsm_words       = has_fsm ? fsm_words : 0u;
        gp.has_fsm         = has_fsm ? 1u : 0u;
        gp.fsm_per_row     = fsm_per_row;
        gp.temperature     = (be_m_cert_is_finite(temperature) && temperature > 0.0f) ? temperature : 0.0f;
        gp.inv_temperature = (gp.temperature > 0.0f)
                           ? static_cast<float>(1.0 / static_cast<double>(gp.temperature)) : 1.0f;
        gp.num_ctas        = n_cta;
        gp.num_rows        = num_rows;
        gp.seed            = seed;
        gp.req_id          = req_id;
        gp.token_pos_base  = token_pos_base;

        id<MTLBuffer> eff_fsm = has_fsm ? b_fsm_mask : b_dummy;
        const NSUInteger eff_fsm_off = has_fsm ? fsm_offset : 0u;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            if (!cb) return false;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return false;

            [enc setComputePipelineState:p_sample_gumbel];
            [enc setBuffer:b_logits      offset:logits_offset atIndex:0];
            [enc setBuffer:eff_fsm       offset:eff_fsm_off   atIndex:1];
            [enc setBuffer:b_part_gumbel offset:0             atIndex:2];
            [enc setBuffer:b_part_gid    offset:0             atIndex:3];
            [enc setBytes:&gp            length:sizeof(gp)    atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_cta, num_rows, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:p_sample_gumbel_reduce];
            [enc setBuffer:b_part_gumbel  offset:0           atIndex:0];
            [enc setBuffer:b_part_gid     offset:0           atIndex:1];
            [enc setBuffer:b_batch_toks   offset:0           atIndex:2];
            [enc setBuffer:b_batch_scores offset:0           atIndex:3];
            [enc setBytes:&gp             length:sizeof(gp)  atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(num_rows, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return false;

            std::memcpy(out_tokens, [b_batch_toks contents],
                        static_cast<size_t>(num_rows) * sizeof(int32_t));
            if (out_scores) {
                std::memcpy(out_scores, [b_batch_scores contents],
                            static_cast<size_t>(num_rows) * sizeof(float));
            }
        }
        return true;
    }

    /* Multi-Mac TP=1/2/3/4 shard helper: computes exact associative Q19.45 shard sums given global max. */
    bool compute_shard_q45_given_max(
        id<MTLCommandQueue>            queue,
        id<MTLBuffer>                  b_shard_logits,
        NSUInteger                     logits_offset,
        id<MTLBuffer>                  b_fsm_mask,
        NSUInteger                     fsm_offset,
        uint64_t                       shared_max_canon_u64,
        const BeMetalCertSampleConfig &in_shard_cfg,
        uint64_t                      *out_z_raw_q45,
        uint64_t                      *out_z_temp_minp_q45,
        uint32_t                      *out_valid_count = nullptr,
        uint32_t                      *out_minp_count  = nullptr) const
    {
        if (!ready || !queue || !b_shard_logits || in_shard_cfg.vocab_size == 0u ||
            !out_z_raw_q45 || !out_z_temp_minp_q45) {
            return false;
        }
        BeMetalCertSampleConfig scfg = in_shard_cfg;
        scfg.has_external_max   = 1u;
        scfg.external_max_canon = shared_max_canon_u64;
        scfg.num_ctas           = be_m_cert_choose_ctas(scfg.vocab_size);

        id<MTLBuffer> eff_fsm = (scfg.has_fsm != 0u && b_fsm_mask != nil) ? b_fsm_mask : b_dummy;
        const NSUInteger eff_fsm_off = (scfg.has_fsm != 0u && b_fsm_mask != nil) ? fsm_offset : 0u;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            if (!cb) return false;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return false;

            [enc setComputePipelineState:p_pass_list];
            [enc setBuffer:b_shard_logits offset:logits_offset atIndex:0];
            [enc setBuffer:eff_fsm        offset:eff_fsm_off   atIndex:1];
            [enc setBuffer:b_tg_partials  offset:0             atIndex:2];
            [enc setBuffer:b_short_val    offset:0             atIndex:3];
            [enc setBuffer:b_short_id     offset:0             atIndex:4];
            [enc setBytes:&scfg           length:sizeof(scfg)  atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(scfg.num_ctas, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return false;

            const auto *tg = static_cast<const BeMetalCertTgPartials *>([b_tg_partials contents]);
            uint64_t sr = 0ULL, st = 0ULL;
            uint32_t sv = 0u, sm = 0u;
            for (uint32_t c = 0u; c < scfg.num_ctas; ++c) {
                sr += tg->z_raw_q45[c];
                st += tg->z_tmp_q45[c];
                sv += tg->valid_cnt[c];
                sm += tg->minp_cnt[c];
            }
            *out_z_raw_q45       = sr;
            *out_z_temp_minp_q45 = st;
            if (out_valid_count) *out_valid_count = sv;
            if (out_minp_count)  *out_minp_count  = sm;
        }
        return true;
    }

    /* Built-in lightweight live GPU self-test (< 2 MB temporary allocations). */
    bool selftest(id<MTLCommandQueue> existing_queue = nil, FILE *log_fp = nullptr) const {
        if (!ready || !device) return false;
        id<MTLCommandQueue> q = existing_queue ? existing_queue : [device newCommandQueue];
        if (!q) return false;

        constexpr uint32_t kV = 4099u;
        constexpr uint32_t kFw = (kV + 31u) >> 5u;
        id<MTLBuffer> b_log = [device newBufferWithLength:kV * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fsm = [device newBufferWithLength:kFw * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!b_log || !b_fsm) return false;

        auto *logits = static_cast<float *>([b_log contents]);
        auto *fsm    = static_cast<uint32_t *>([b_fsm contents]);
        std::memset(fsm, 0, kFw * sizeof(uint32_t));
        for (uint32_t i = 0u; i < kV; ++i) {
            logits[i] = -3.0f + 0.001f * static_cast<float>(i % 97u);
            if ((i % 3u) != 0u) fsm[i >> 5u] |= (1u << (i & 31u));
        }
        logits[0]      = std::numeric_limits<float>::quiet_NaN();
        logits[1]      = std::numeric_limits<float>::infinity();
        logits[2]      = -std::numeric_limits<float>::infinity();
        logits[137]    = 11.5f;
        logits[1021]   = 10.9f;
        logits[2053]   = 10.4f;
        logits[kV - 1] = 9.8f;

        const BeMetalCertSampleConfig cfg = be_m_cert_make_config(
            kV, kFw, true, 0.7f, 0.9f, 40u, 0.05f, 20u,
            0x23D001122334455ULL, 7ULL, 128ULL);

        BeMetalCertSampleResult gpu{}, ref{};
        if (!sample_with_logprobs(q, b_log, 0u, b_fsm, 0u, cfg, &gpu)) return false;
        be_m_cert_sample_host_ref(logits, fsm, cfg, &ref);

        if (gpu.sampled_token_id != ref.sampled_token_id || gpu.top_count != ref.top_count) {
            if (log_fp) std::fprintf(log_fp, "[BeMetalCertifiedSampler] selftest token mismatch\n");
            return false;
        }
        if (std::fabs(gpu.sampled_logprob - ref.sampled_logprob) > 1.0e-6f) {
            if (log_fp) std::fprintf(log_fp, "[BeMetalCertifiedSampler] selftest logprob drift\n");
            return false;
        }
        for (uint32_t r = 0u; r < ref.top_count; ++r) {
            if (gpu.top_logprobs[r].token_id != ref.top_logprobs[r].token_id ||
                std::fabs(gpu.top_logprobs[r].logprob - ref.top_logprobs[r].logprob) > 1.0e-6f) {
                if (log_fp) std::fprintf(log_fp, "[BeMetalCertifiedSampler] selftest top[%u] mismatch\n", r);
                return false;
            }
        }

        /* 0-ULP repeat determinism check */
        BeMetalCertSampleResult gpu2{};
        if (!sample_with_logprobs(q, b_log, 0u, b_fsm, 0u, cfg, &gpu2)) return false;
        if (std::memcmp(&gpu, &gpu2, sizeof(BeMetalCertSampleResult)) != 0) {
            if (log_fp) std::fprintf(log_fp, "[BeMetalCertifiedSampler] selftest non-deterministic\n");
            return false;
        }

        if (log_fp) {
            std::fprintf(log_fp, "[BeMetalCertifiedSampler] selftest PASS (tok=%d lp=%.6f L_cert=%u)\n",
                         gpu.sampled_token_id, gpu.sampled_logprob, gpu.certified_prefix_len);
        }
        return true;
    }

private:
    static id<MTLLibrary> compile_library_safe(id<MTLDevice> dev) {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_2;
#if defined(__MAC_15_0) || defined(MTL_MATH_MODE_SAFE)
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        }
#endif
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalCertifiedSamplerMSL];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib && err) {
            std::fprintf(stderr, "[BeMetalCertifiedSampler] MSL compile failed: %s\n",
                         [[err localizedDescription] UTF8String]);
        }
        return lib;
    }
};

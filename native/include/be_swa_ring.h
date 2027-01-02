#pragma once
/*
 * be_swa_ring.h — Sliding-Window Attention (SWA) Power-of-2 Ring-Buffer KV Helpers.
 *
 * Maps logical token positions `pos in [0 .. max_seq)` onto a power-of-2 ring of
 * length `kv_ring_len >= window + max(max_m, 64)` using a single 1-cycle bitwise
 * `& kv_ring_mask` instruction (`kv_ring_mask = kv_ring_len - 1u`, or `0xFFFFFFFFu`
 * when linear so `pos & 0xFFFFFFFFu == pos` with zero branch and zero overhead on
 * full-attention layers).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include <algorithm>
#include <cstdint>

namespace be_swa {

static constexpr uint32_t kLinearRingMask = 0xFFFFFFFFu;
static constexpr uint32_t kPrefixTailPad  = 64u;

/* Compute power-of-2 SWA ring length for a layer with sliding window `window`.
 * Returns 0 when linear allocation (`max_seq`) should be used (full attention,
 * kill-switch active, or power-of-2 ring >= max_seq).
 *
 * Invariant: whenever ring_len > 0:
 *   - ring_len is a power of 2
 *   - ring_len < max_seq
 *   - ring_len >= window + max(max_m_upper, 64)
 * Therefore during any chunk [start_pos .. start_pos + M) with M <= max_m_upper:
 *   - Oldest live key needed by query `start_pos`: t_min = max(0, start_pos + 1 - window)
 *   - Newest key written by chunk:                 t_max = start_pos + M - 1
 *   - Distinct live span: t_max - t_min + 1 <= window + M - 1 < ring_len
 *   => Zero overwrite of any live window token, and all live keys map to unique ring slots! */
static inline uint32_t compute_ring_len(
    uint32_t window,
    uint32_t max_seq,
    uint32_t max_m_upper,
    bool disable_ring)
{
    if (disable_ring || window == 0u || max_seq == 0u) return 0u;
    const uint64_t need = (uint64_t)window + (uint64_t)std::max<uint32_t>(max_m_upper, kPrefixTailPad);
    if (need >= (uint64_t)max_seq) return 0u;
    uint32_t p2 = 1u;
    while ((uint64_t)p2 < need && p2 < (1u << 30)) p2 <<= 1u;
    if (p2 >= max_seq) return 0u;
    return p2;
}

static inline uint32_t compute_ring_mask(uint32_t ring_len) {
    return (ring_len > 0u) ? (ring_len - 1u) : kLinearRingMask;
}

static inline uint32_t effective_seq_cap(uint32_t ring_len, uint32_t max_seq) {
    return (ring_len > 0u) ? ring_len : max_seq;
}

static inline uint32_t ring_slot(uint32_t pos, uint32_t ring_mask) {
    return pos & ring_mask;
}

/* Split a logical contiguous token range `[t_lo .. t_lo + t_cnt)` into 1 or 2
 * contiguous ring-buffer extents in exact logical token order. Concatenating
 * extent 0 and extent 1 produces the EXACT same byte sequence as linear storage. */
struct RingExtents {
    uint32_t off0 = 0u;
    uint32_t len0 = 0u;
    uint32_t off1 = 0u;
    uint32_t len1 = 0u;
};

static inline RingExtents split_ring_extents(
    uint32_t t_lo,
    uint32_t t_cnt,
    uint32_t ring_len,
    uint32_t ring_mask)
{
    RingExtents r{};
    if (t_cnt == 0u) return r;
    if (ring_len == 0u) {
        r.off0 = t_lo;
        r.len0 = t_cnt;
        return r;
    }
    const uint32_t s0 = t_lo & ring_mask;
    const uint32_t n0 = std::min<uint32_t>(t_cnt, ring_len - s0);
    r.off0 = s0;
    r.len0 = n0;
    r.off1 = 0u;
    r.len1 = t_cnt - n0;
    return r;
}

} // namespace be_swa

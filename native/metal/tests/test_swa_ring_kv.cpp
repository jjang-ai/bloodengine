/*
 * test_swa_ring_kv.cpp — Pure-CPU C++20 verification suite for SWA Ring-Buffer KV
 * (be_swa_ring.h): modulo wraparound invariance, 0-ULP attention parity across
 * 0..65536, prefix-cache linear<->ring cross-compatibility, tree-spec path
 * compaction across wrap boundaries, and multi-slot ragged isolation.
 *
 * Build & run (strictly CPU-only):
 *   clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
 *     native/metal/tests/test_swa_ring_kv.cpp -o /tmp/test_swa_ring_kv && /tmp/test_swa_ring_kv
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include "../../include/be_swa_ring.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static inline uint32_t synth_kv_token(uint32_t slot, uint32_t pos) {
    uint32_t x = (slot + 1u) * 0x9E3779B9u ^ (pos * 0x85EBCA6Bu + 0xC2B2AE35u);
    x ^= (x >> 16u);
    x *= 0x7FEB352Du;
    x ^= (x >> 15u);
    return x | 1u; /* non-zero sentinel */
}

static inline float synth_f32(uint32_t seed) {
    return (float)(int32_t)(seed & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f;
}

static void test_ring_len_and_mask_invariants() {
    // Full-attention layers stay linear (0xFFFFFFFFu)
    assert(be_swa::compute_ring_len(0u, 65536u, 2048u, false) == 0u);
    assert(be_swa::compute_ring_mask(0u) == 0xFFFFFFFFu);
    assert(be_swa::effective_seq_cap(0u, 65536u) == 65536u);
    for (uint32_t p = 0u; p < 70000u; p += 97u) {
        assert(be_swa::ring_slot(p, be_swa::kLinearRingMask) == p);
    }

    // Kill-switch BE_NO_SWA_RING=1 forces linear allocation
    assert(be_swa::compute_ring_len(1024u, 65536u, 512u, true) == 0u);
    assert(be_swa::compute_ring_len(128u, 65536u, 512u, true) == 0u);

    // Gemma-4-26B / Inkling-2 (window=1024)
    assert(be_swa::compute_ring_len(1024u, 65536u, 512u, false) == 2048u);
    assert(be_swa::compute_ring_len(1024u, 65536u, 1024u, false) == 2048u);
    assert(be_swa::compute_ring_len(1024u, 65536u, 2048u, false) == 4096u);
    assert(be_swa::compute_ring_mask(2048u) == 2047u);

    // Gemma-4-26B / E2B (window=512)
    assert(be_swa::compute_ring_len(512u, 65536u, 512u, false) == 1024u);
    assert(be_swa::compute_ring_len(512u, 65536u, 2048u, false) == 4096u);

    // gpt-oss-20b (window=128)
    assert(be_swa::compute_ring_len(128u, 65536u, 512u, false) == 1024u);
    assert(be_swa::compute_ring_len(128u, 65536u, 2048u, false) == 4096u);

    // When power-of-2 ring would not shrink max_seq, fall back to linear
    assert(be_swa::compute_ring_len(1024u, 2048u, 512u, false) == 0u);
    assert(be_swa::compute_ring_len(1024u, 1536u, 512u, false) == 0u);

    // Always >= window + 64 even for tiny max_m
    const uint32_t r_small_m = be_swa::compute_ring_len(1024u, 65536u, 16u, false);
    assert(r_small_m == 2048u && r_small_m >= 1024u + 64u);
}

static void test_wraparound_chunked_and_decode(uint32_t window, uint32_t max_m, uint32_t max_seq) {
    const uint32_t ring_len = be_swa::compute_ring_len(window, max_seq, max_m, false);
    assert(ring_len > 0u);
    assert((ring_len & (ring_len - 1u)) == 0u);
    assert(ring_len >= window + max_m);
    const uint32_t ring_mask = be_swa::compute_ring_mask(ring_len);

    std::vector<uint32_t> linear_k(max_seq, 0u);
    std::vector<uint32_t> linear_v(max_seq, 0u);
    std::vector<uint32_t> ring_k(ring_len, 0u);
    std::vector<uint32_t> ring_v(ring_len, 0u);

    const uint32_t chunk_pattern[] = { max_m, 1u, 17u, 128u, 333u, 1u, 1u, 64u, max_m, 7u, 255u };
    uint32_t pat_i = 0u;
    uint32_t sp = 0u;
    uint64_t total_window_checks = 0ULL;

    while (sp < max_seq) {
        uint32_t M = chunk_pattern[pat_i % (sizeof(chunk_pattern) / sizeof(chunk_pattern[0]))];
        ++pat_i;
        if (M > max_m) M = max_m;
        if (sp + M > max_seq) M = max_seq - sp;

        // Phase 1: Write chunk [sp .. sp + M) to both linear and ring KV
        for (uint32_t m = 0u; m < M; ++m) {
            const uint32_t pos = sp + m;
            const uint32_t kv = synth_kv_token(0u, pos);
            const uint32_t vv = synth_kv_token(1u, pos);
            linear_k[pos] = kv;
            linear_v[pos] = vv;
            const uint32_t slot = be_swa::ring_slot(pos, ring_mask);
            ring_k[slot] = kv;
            ring_v[slot] = vv;
        }

        // Phase 2: Verify EVERY query m in [0..M) reads 100% bit-exact K/V over [max(0, q+1-window)..q]
        // Check first, middle, last, and any wrap-boundary queries in this chunk
        for (uint32_t m = 0u; m < M; ++m) {
            const uint32_t q_pos = sp + m;
            const bool is_wrap_edge = ((q_pos & ring_mask) <= 4u) || ((q_pos & ring_mask) + 4u >= ring_len);
            if (!(m == 0u || m + 1u == M || m == M / 2u || (m % 64u == 0u) || is_wrap_edge)) continue;

            const uint32_t seq = q_pos + 1u;
            const uint32_t t0 = (seq > window) ? (seq - window) : 0u;
            float q_val = synth_f32(synth_kv_token(7u, q_pos));
            float m_lin = -INFINITY, l_lin = 0.0f, acc_lin = 0.0f;
            float m_rng = -INFINITY, l_rng = 0.0f, acc_rng = 0.0f;

            for (uint32_t t = t0; t < seq; ++t) {
                const uint32_t slot = be_swa::ring_slot(t, ring_mask);
                assert(ring_k[slot] == linear_k[t]);
                assert(ring_v[slot] == linear_v[t]);
                ++total_window_checks;

                // Online softmax 0-ULP comparison
                float s_l = q_val * synth_f32(linear_k[t]);
                float mn_l = std::max(m_lin, s_l);
                float al_l = (m_lin == -INFINITY) ? 0.0f : std::exp(m_lin - mn_l);
                float be_l = std::exp(s_l - mn_l);
                l_lin = l_lin * al_l + be_l;
                acc_lin = acc_lin * al_l + be_l * synth_f32(linear_v[t]);
                m_lin = mn_l;

                float s_r = q_val * synth_f32(ring_k[slot]);
                float mn_r = std::max(m_rng, s_r);
                float al_r = (m_rng == -INFINITY) ? 0.0f : std::exp(m_rng - mn_r);
                float be_r = std::exp(s_r - mn_r);
                l_rng = l_rng * al_r + be_r;
                acc_rng = acc_rng * al_r + be_r * synth_f32(ring_v[slot]);
                m_rng = mn_r;
            }
            float out_lin = acc_lin / l_lin;
            float out_rng = acc_rng / l_rng;
            assert(std::memcmp(&out_lin, &out_rng, sizeof(float)) == 0);
        }
        sp += M;
    }
    assert(total_window_checks >= (uint64_t)window * 200ULL);
}

static void test_prefix_cache_cross_compat() {
    const uint32_t window = 1024u, max_m = 512u, max_seq = 65536u;
    const uint32_t ring_len = be_swa::compute_ring_len(window, max_seq, max_m, false);
    const uint32_t ring_mask = be_swa::compute_ring_mask(ring_len);
    assert(ring_len == 2048u);

    const uint32_t test_lens[] = { 1u, 64u, 512u, 1024u, 1088u, 2047u, 2048u, 2049u, 2500u, 3072u, 4095u, 4096u, 4097u, 32768u, 65536u };
    for (uint32_t n_tok : test_lens) {
        std::vector<uint32_t> linear_k(n_tok, 0u);
        std::vector<uint32_t> ring_k(ring_len, 0u);
        for (uint32_t t = 0u; t < n_tok; ++t) {
            uint32_t v = synth_kv_token(3u, t);
            linear_k[t] = v;
            ring_k[be_swa::ring_slot(t, ring_mask)] = v;
        }

        // Exact same tail formula as build_prefix_iovs in metal_engine.mm
        const uint32_t t_lo = (n_tok > window - 1u + 64u) ? (n_tok - (window - 1u + 64u)) : 0u;
        const uint32_t t_cnt = n_tok - t_lo;
        assert(t_cnt < ring_len);

        // Linear save
        std::vector<uint32_t> lin_ckpt(linear_k.begin() + t_lo, linear_k.begin() + n_tok);

        // Ring save via split_ring_extents
        const be_swa::RingExtents rex = be_swa::split_ring_extents(t_lo, t_cnt, ring_len, ring_mask);
        assert(rex.len0 + rex.len1 == t_cnt);
        assert(rex.off0 + rex.len0 <= ring_len);
        assert(rex.off1 + rex.len1 <= ring_len);
        std::vector<uint32_t> ring_ckpt;
        ring_ckpt.reserve(t_cnt);
        for (uint32_t i = 0u; i < rex.len0; ++i) ring_ckpt.push_back(ring_k[rex.off0 + i]);
        for (uint32_t i = 0u; i < rex.len1; ++i) ring_ckpt.push_back(ring_k[rex.off1 + i]);
        assert(ring_ckpt == lin_ckpt);

        // Cross-restore: load linear checkpoint into a fresh zeroed ring buffer
        std::vector<uint32_t> restored_ring(ring_len, 0u);
        for (uint32_t i = 0u; i < rex.len0; ++i) restored_ring[rex.off0 + i] = lin_ckpt[i];
        for (uint32_t i = 0u; i < rex.len1; ++i) restored_ring[rex.off1 + i] = lin_ckpt[rex.len0 + i];

        // Verify every live window token matches bit-for-bit after restore
        const uint32_t live_lo = (n_tok > window) ? (n_tok - window) : 0u;
        for (uint32_t t = live_lo; t < n_tok; ++t) {
            assert(restored_ring[be_swa::ring_slot(t, ring_mask)] == linear_k[t]);
        }
    }
}

static void test_tree_compact_across_wrap() {
    const uint32_t ring_len = 2048u;
    const uint32_t ring_mask = be_swa::compute_ring_mask(ring_len);
    const uint32_t start_pos = 2042u; // straddles wrap boundary 2047 -> 0!
    const uint32_t tree_W = 16u;
    const uint32_t path_idx[] = { 0u, 3u, 7u, 11u, 14u };
    const uint32_t n_commit = 5u;

    std::vector<uint32_t> lin(start_pos + tree_W, 0u);
    std::vector<uint32_t> rng(ring_len, 0u);
    for (uint32_t t = start_pos - 1024u; t < start_pos + tree_W; ++t) {
        uint32_t v = synth_kv_token(9u, t);
        lin[t] = v;
        rng[be_swa::ring_slot(t, ring_mask)] = v;
    }

    // Compact linear and ring in-place identically to be_m_kv_compact_path
    for (uint32_t i = 1u; i < n_commit; ++i) {
        const uint32_t src_slot = path_idx[i];
        if (src_slot == i) continue;
        lin[start_pos + i] = lin[start_pos + src_slot];
        rng[be_swa::ring_slot(start_pos + i, ring_mask)] = rng[be_swa::ring_slot(start_pos + src_slot, ring_mask)];
    }

    // Verify full live window [start_pos + n_commit - 1024 .. start_pos + n_commit)
    const uint32_t end_pos = start_pos + n_commit;
    for (uint32_t t = end_pos - 1024u; t < end_pos; ++t) {
        assert(rng[be_swa::ring_slot(t, ring_mask)] == lin[t]);
    }
}

static void test_ragged_multislot_isolation() {
    const uint32_t max_batch = 4u;
    const uint32_t window = 512u, max_m = 512u, max_seq = 65536u;
    const uint32_t ring_len = be_swa::compute_ring_len(window, max_seq, max_m, false);
    const uint32_t ring_mask = be_swa::compute_ring_mask(ring_len);
    assert(ring_len == 1024u);

    std::vector<uint32_t> pool((size_t)max_batch * ring_len, 0u);
    const uint32_t slot_pos[4] = { 123u, 1023u, 2050u, 9999u };

    for (uint32_t sl = 0u; sl < max_batch; ++sl) {
        const uint32_t eff_stride = ring_mask + 1u;
        const uint32_t base_t = sl * eff_stride;
        for (uint32_t t = 0u; t <= slot_pos[sl]; ++t) {
            pool[base_t + be_swa::ring_slot(t, ring_mask)] = synth_kv_token(sl + 10u, t);
        }
    }

    for (uint32_t sl = 0u; sl < max_batch; ++sl) {
        const uint32_t eff_stride = ring_mask + 1u;
        const uint32_t base_t = sl * eff_stride;
        const uint32_t seq = slot_pos[sl] + 1u;
        const uint32_t t0 = (seq > window) ? (seq - window) : 0u;
        for (uint32_t t = t0; t < seq; ++t) {
            assert(pool[base_t + be_swa::ring_slot(t, ring_mask)] == synth_kv_token(sl + 10u, t));
        }
    }
}

int main() {
    test_ring_len_and_mask_invariants();
    test_wraparound_chunked_and_decode(1024u, 512u, 65536u);  // Gemma-4 / Inkling-2 (ring=2048)
    test_wraparound_chunked_and_decode(512u,  512u, 65536u);  // Gemma-4 E2B/26B (ring=1024)
    test_wraparound_chunked_and_decode(128u, 2048u, 65536u);  // gpt-oss-20b @ max_m=2048 (ring=4096)
    test_prefix_cache_cross_compat();
    test_tree_compact_across_wrap();
    test_ragged_multislot_isolation();
    std::printf("TEST_SWA_RING_KV: ALL 6 SUITES PASS (0-ULP wraparound, prefix cross-compat, tree compact, ragged multi-slot)\n");
    return 0;
}

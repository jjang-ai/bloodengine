/*
 * Mistral-5 paging-only MoE scratch, derived from the existing M5MoeScratch
 * allocation scheme. See upstream LICENSE and NOTICE.md.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include <cstring>

namespace bloodengine::spark::mistral5 {

/* The router sees all M rows; the slot-indirect kernels process and reuse
 * one sequential wave at a time. Keep this limit shared with the dispatcher. */
inline constexpr uint32_t kM5StrataWaveTokens = 16u;

/* Strict opt-in parsing. Unset/invalid values preserve stock behavior. */
inline uint32_t m5_strata_experiment_wave(const char* value) {
    if (!value) return 0u;
    if (std::strcmp(value, "16") == 0) return 16u;
    if (std::strcmp(value, "32") == 0) return 32u;
    if (std::strcmp(value, "64") == 0) return 64u;
    return 0u;
}

/* Full-local discrete experimental route: maximal consecutive whole-token
 * prefix whose union of routed expert IDs fits in the available pool.
 * No change to token/order/top-k weights; failed single-row fit stays an error. */
inline uint32_t m5_strata_fit_wave(
    const int32_t* ids, uint32_t rows, uint32_t top_k,
    uint32_t experts, uint32_t slots, std::vector<uint8_t>& seen) {
    if (!ids || !rows || !top_k || !experts || !slots) return 0u;
    seen.assign(experts, 0u);
    uint32_t unique = 0u;
    for (uint32_t m = 0u; m < rows; ++m) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t id = ids[static_cast<size_t>(m) * top_k + k];
            if (id < 0 || static_cast<uint32_t>(id) >= experts) return 0u;
            if (!seen[static_cast<uint32_t>(id)]) {
                seen[static_cast<uint32_t>(id)] = 1u;
                if (++unique > slots) return m;
            }
        }
    }
    return rows;
}

template<class Allocator>
struct M5StrataMoeScratch {
    int32_t* d_top_ids = nullptr;
    float* d_top_w = nullptr;
    float* d_act = nullptr;
    float* d_down_slots = nullptr;

    size_t cap_ids = 0u;
    size_t cap_weights = 0u;
    size_t cap_act = 0u;
    size_t cap_down = 0u;

    bool ensure(uint32_t M, uint32_t top_k, uint32_t I_loc, uint32_t L_out, uint32_t wave_tokens = kM5StrataWaveTokens) {
        size_t route = 0u, wave = 0u, act = 0u, down = 0u;
        if (!M || !top_k || !I_loc || !L_out || !wave_tokens ||
            !mul(M, top_k, route) ||
            !mul(M < wave_tokens ? M : wave_tokens, top_k, wave) ||
            !mul(wave, I_loc, act) || !mul(wave, L_out, down) ||
            !grow(d_top_ids, cap_ids, route) ||
            !grow(d_top_w, cap_weights, route) ||
            !grow(d_act, cap_act, act) ||
            !grow(d_down_slots, cap_down, down)) {
            free_all();
            return false;
        }
        return true;
    }

    void free_all() {
        clear(d_top_ids, cap_ids);
        clear(d_top_w, cap_weights);
        clear(d_act, cap_act);
        clear(d_down_slots, cap_down);
    }

private:
    static bool mul(size_t a, size_t b, size_t& out) {
        if (b && a > std::numeric_limits<size_t>::max() / b) return false;
        out = a * b;
        return true;
    }

    template<class T>
    static void clear(T*& ptr, size_t& cap) {
        if (ptr) Allocator::release(ptr);
        ptr = nullptr;
        cap = 0u;
    }

    template<class T>
    static bool grow(T*& ptr, size_t& cap, size_t count) {
        if (ptr && count <= cap) return true;
        size_t bytes = 0u;
        if (!mul(count, sizeof(T), bytes)) return false;
        clear(ptr, cap);
        void* next = nullptr;
        if (!Allocator::allocate(&next, bytes) || !next) return false;
        ptr = static_cast<T*>(next);
        cap = count;
        return true;
    }
};
} // namespace bloodengine::spark::mistral5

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

namespace bloodengine::spark::mistral5 {

/* The router sees all M rows; the slot-indirect kernels process and reuse
 * one sequential wave at a time. Keep this limit shared with the dispatcher. */
inline constexpr uint32_t kM5StrataWaveTokens = 16u;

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

    bool ensure(uint32_t M, uint32_t top_k, uint32_t I_loc, uint32_t L_out) {
        size_t route = 0u, wave = 0u, act = 0u, down = 0u;
        if (!M || !top_k || !I_loc || !L_out ||
            !mul(M, top_k, route) ||
            !mul(M < kM5StrataWaveTokens ? M : kM5StrataWaveTokens, top_k, wave) ||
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

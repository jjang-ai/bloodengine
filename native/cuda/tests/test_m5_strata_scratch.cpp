/*
 * Host-only regression for Mistral-5 paging scratch sizing and lifetime.
 * Based on BloodEngine; see upstream LICENSE and NOTICE.md.
 */
#include <cassert>
#include <cstdlib>
#include <cstdint>
#include <unordered_map>
#include "spark_m5_strata_scratch.h"

struct HostAllocator {
    static inline unsigned calls = 0;
    static inline unsigned fail = 0;
    static inline std::unordered_map<void*, size_t> live;
    static bool allocate(void** ptr, size_t bytes) {
        if (++calls == fail) return false;
        *ptr = std::malloc(bytes);
        assert(*ptr);
        live.emplace(*ptr, bytes);
        return true;
    }
    static void release(void* ptr) {
        assert(live.erase(ptr) == 1u);
        std::free(ptr);
    }
    static size_t bytes(void* ptr) { return live.at(ptr); }
};

using Scratch = bloodengine::spark::mistral5::M5StrataMoeScratch<HostAllocator>;
constexpr auto wave = bloodengine::spark::mistral5::kM5StrataWaveTokens;
static_assert(wave == 16u);

static void check(Scratch& sc, uint32_t m, uint32_t k, uint32_t i, uint32_t l) {
    assert(sc.ensure(m, k, i, l));
    const size_t w = m < wave ? m : wave;
    assert(HostAllocator::bytes(sc.d_top_ids) == static_cast<size_t>(m) * k * sizeof(int32_t));
    assert(HostAllocator::bytes(sc.d_top_w) == static_cast<size_t>(m) * k * sizeof(float));
    assert(HostAllocator::bytes(sc.d_act) == w * k * i * sizeof(float));
    assert(HostAllocator::bytes(sc.d_down_slots) == w * k * l * sizeof(float));
    // The final router row must remain available for later paging waves.
    sc.d_top_ids[static_cast<size_t>(m) * k - 1u] = 17;
    sc.d_top_w[static_cast<size_t>(m) * k - 1u] = 0.5f;
    // The final slot of one wave may be written; a second wave reuses it.
    sc.d_act[w * k * i - 1u] = 1.0f;
    sc.d_down_slots[w * k * l - 1u] = 2.0f;
    assert(sc.d_top_ids[static_cast<size_t>(m) * k - 1u] == 17);
    assert(sc.d_act[w * k * i - 1u] == 1.0f);
}

static void empty(const Scratch& sc) {
    assert(HostAllocator::live.empty());
    assert(!sc.d_top_ids && !sc.d_top_w && !sc.d_act && !sc.d_down_slots);
    assert(!sc.cap_ids && !sc.cap_weights && !sc.cap_act && !sc.cap_down);
}

int main() {
    for (uint32_t m : {1u, 15u, 16u, 17u, 256u, 4096u}) {
        Scratch sc;
        check(sc, m, 10u, 4096u, 768u);
        const unsigned calls = HostAllocator::calls;
        assert(sc.ensure(m, 10u, 4096u, 768u));
        assert(HostAllocator::calls == calls);
        sc.free_all();
        empty(sc);
    }

    Scratch sc;
    check(sc, 16, 10, 4096, 768);
    auto* a = sc.d_act;
    auto* d = sc.d_down_slots;
    check(sc, 4096, 10, 4096, 768);
    assert(sc.d_act == a && sc.d_down_slots == d);
    const unsigned calls = HostAllocator::calls;
    assert(sc.ensure(1, 10, 4096, 768));
    assert(HostAllocator::calls == calls);
    // A different MoE layer shape can require a larger wave allocation;
    // the router high-water mark must be preserved independently.
    assert(sc.ensure(16, 10, 7168, 1536));
    assert(sc.cap_ids == 40960u);
    assert(sc.cap_act == 16u * 10u * 7168u);
    assert(sc.cap_down == 16u * 10u * 1536u);
    sc.free_all();
    empty(sc);

    for (unsigned i = 1; i <= 4; ++i) {
        HostAllocator::fail = HostAllocator::calls + i;
        assert(!sc.ensure(17, 10, 4096, 768));
        empty(sc);
    }
    HostAllocator::fail = 0;
    check(sc, 33, 10, 4096, 768);
    // Growth failure from an already live scratch releases both old and new buffers.
    HostAllocator::fail = HostAllocator::calls + 2;
    assert(!sc.ensure(4096, 10, 4096, 768));
    empty(sc);
    HostAllocator::fail = 0;
    assert(!sc.ensure(0, 10, 4096, 768));
    empty(sc);
    // This route byte size overflows size_t on both 32- and 64-bit hosts.
    assert(!sc.ensure(UINT32_MAX, UINT32_MAX, 4096, 768));
    empty(sc);
}

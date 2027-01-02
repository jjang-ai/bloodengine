/*
 * Mistral-5 expert-major tile planning for the paged MXFP4 experiment.
 * Based on BloodEngine; see upstream LICENSE and NOTICE.md.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace bloodengine::spark::mistral5 {

inline constexpr uint32_t kM5ExpertMajorTileRefs = 4u;

struct M5ExpertMajorTile {
    uint32_t ptr_idx = 0u; /* index within current resolved unique-expert wave */
    uint32_t count = 0u;   /* 1..4 references to the same expert */
    uint32_t slots[kM5ExpertMajorTileRefs]{}; /* original route slots */
};
static_assert(std::is_standard_layout_v<M5ExpertMajorTile> && std::is_trivially_copyable_v<M5ExpertMajorTile> && sizeof(M5ExpertMajorTile) == 6u * sizeof(uint32_t));
/* Retain the original named tile4 type (including CUDA symbol mangling);
 * alternatives have their own compact layout. */
template<uint32_t R>
struct M5ExpertMajorTileWide {
    static_assert(R == 1u || R == 2u || R == 8u);
    uint32_t ptr_idx = 0u;
    uint32_t count = 0u;
    uint32_t slots[R]{};
};
template<uint32_t R>
using M5ExpertMajorTileT = std::conditional_t<R == 4u, M5ExpertMajorTile, M5ExpertMajorTileWide<R>>;
struct M5ExpertMajorWave {
    uint32_t first_expert = 0u;
    uint32_t expert_count = 0u;
    uint32_t first_tile = 0u;
    uint32_t tile_count = 0u;
};
template<uint32_t R>
struct M5ExpertMajorPlanT {
    std::vector<uint32_t> experts;
    std::vector<M5ExpertMajorTileT<R>> tiles;
    std::vector<M5ExpertMajorWave> waves;
    void clear() { experts.clear(); tiles.clear(); waves.clear(); }
};

using M5ExpertMajorPlan = M5ExpertMajorPlanT<kM5ExpertMajorTileRefs>;

/* Stable order within each expert bucket. Every original token/top-k slot
 * appears exactly once even when two slots of a token route to the same expert. */
template<uint32_t R>
inline bool m5_build_expert_major_plan(
    const int32_t* ids, uint32_t M, uint32_t top_k,
    uint32_t experts, uint32_t max_unique, M5ExpertMajorPlanT<R>& out)
{
    out.clear();
    const uint64_t count64 = static_cast<uint64_t>(M) * top_k;
    if (!ids || !M || !top_k || !experts || !max_unique ||
        count64 > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(experts) + 1u > std::numeric_limits<size_t>::max()) {
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(count64);
    std::vector<uint32_t> counts(experts, 0u);
    for (uint32_t sl = 0u; sl < n; ++sl) {
        const int32_t id = ids[sl];
        if (id < 0 || static_cast<uint32_t>(id) >= experts) return false;
        ++counts[static_cast<uint32_t>(id)];
    }
    std::vector<uint32_t> offsets(static_cast<size_t>(experts) + 1u, 0u);
    for (uint32_t eid = 0u; eid < experts; ++eid) {
        offsets[static_cast<size_t>(eid) + 1u] = offsets[eid] + counts[eid];
        if (counts[eid]) out.experts.push_back(eid);
    }
    std::vector<uint32_t> cursor(offsets.begin(), offsets.end() - 1);
    std::vector<uint32_t> slots(n);
    for (uint32_t sl = 0u; sl < n; ++sl) {
        const uint32_t eid = static_cast<uint32_t>(ids[sl]);
        slots[cursor[eid]++] = sl;
    }
    const uint32_t unique = static_cast<uint32_t>(out.experts.size());
    uint32_t first = 0u;
    while (first < unique) {
        M5ExpertMajorWave wave{};
        wave.first_expert = first;
        wave.expert_count = std::min(max_unique, unique - first);
        wave.first_tile = static_cast<uint32_t>(out.tiles.size());
        for (uint32_t j = 0u; j < wave.expert_count; ++j) {
            const uint32_t eid = out.experts[first + j];
            const uint32_t end = offsets[static_cast<size_t>(eid) + 1u];
            uint32_t pos = offsets[eid];
            while (pos < end) {
                M5ExpertMajorTileT<R> tile{};
                tile.ptr_idx = j;
                tile.count = std::min(R, end - pos);
                // Pad inactive lanes with a valid original slot: no sentinel addresses.
                for (uint32_t k = 0u; k < R; ++k)
                    tile.slots[k] = slots[pos + (k < tile.count ? k : 0u)];
                out.tiles.push_back(tile);
                pos += tile.count;
            }
        }
        wave.tile_count = static_cast<uint32_t>(out.tiles.size()) - wave.first_tile;
        out.waves.push_back(wave);
        first += wave.expert_count;
    }
    return !out.tiles.empty();
}
} // namespace bloodengine::spark::mistral5

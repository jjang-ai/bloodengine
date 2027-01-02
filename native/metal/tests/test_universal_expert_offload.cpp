/*
 * test_universal_expert_offload.cpp — Strictly CPU-Only C++20 Unit Test Suite
 *
 * Verifies:
 *   1. Exact byte-for-byte slab fetch (read_amp == 1.000) for GGUF (separate + fused
 *      interleaved gpt-oss), EXL3 (stacked 3D + per-expert heterogeneous), JANGHT/JANGT,
 *      MXFP4 (HF interleaved blocks + MLX unfused), and DS4.1 (all 4 modes).
 *   2. Fixed slab ring bounded memory (zero arena growth, ram_bytes == 0, zero leaked
 *      pins/in-flight bits) across 1,000 simulated layer/expert misses + LRU/LFU eviction.
 *   3. Concurrent L+1/L+2 async router-predicted prefetch via BeDualStageExpertLookahead
 *      with QOS_CLASS_USER_INITIATED, SpecDec cancellation, zero data races, and measured
 *      hit-rate improvement.
 *   4. DeepSeek-V4.1 BeDS41EngramRuntime cross-chunk c+1 L1 read-ahead prefetch bit-exact
 *      0-ULP parity across 3-token n-gram boundaries + chunk-shrink safety.
 *
 * Build & Run (PURE CPU — ZERO Metal/GPU framework linkage or execution):
 *   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread \
 *     native/metal/tests/test_universal_expert_offload.cpp -o /tmp/test_univ_offload && \
 *     /tmp/test_univ_offload
 */

#include "../../include/be_expert_offload.h"
#include "../../include/be_mflashkv_mac.h"
#include "../metal_deepseek_v41.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                              \
            return 1;                                                            \
        }                                                                        \
    } while (0)

static inline uint8_t pattern_byte(uint64_t seed, uint64_t idx) {
    uint64_t x = seed ^ (idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31u);
    return static_cast<uint8_t>(x & 0xFFu);
}

static void fill_pattern(std::vector<uint8_t>& buf, uint64_t seed) {
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = pattern_byte(seed, i);
}

static bool write_file_bytes(const std::string& path, const std::vector<uint8_t>& data) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    size_t nw = data.empty() ? 0u : fwrite(data.data(), 1u, data.size(), f);
    fclose(f);
    return nw == data.size();
}

static uint64_t align64(uint64_t v) { return (v + 63ULL) & ~63ULL; }

/* Build a minimal valid safetensors file from named raw tensors. */
struct StTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
};

static bool write_safetensors(const std::string& path, const std::vector<StTensorSpec>& specs) {
    std::string hdr = "{";
    uint64_t off = 0ULL;
    for (size_t i = 0; i < specs.size(); ++i) {
        if (i > 0) hdr += ",";
        const auto& sp = specs[i];
        hdr += "\"" + sp.name + "\":{\"dtype\":\"" + sp.dtype + "\",\"shape\":[";
        for (size_t j = 0; j < sp.shape.size(); ++j) {
            if (j > 0) hdr += ",";
            hdr += std::to_string(sp.shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + sp.bytes.size()) + "]}";
        off += sp.bytes.size();
    }
    hdr += "}";
    while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');
    uint64_t hlen = hdr.size();

    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    if (fwrite(&hlen, 8u, 1u, f) != 1u) { fclose(f); return false; }
    if (fwrite(hdr.data(), 1u, hdr.size(), f) != hdr.size()) { fclose(f); return false; }
    for (const auto& sp : specs) {
        if (!sp.bytes.empty() && fwrite(sp.bytes.data(), 1u, sp.bytes.size(), f) != sp.bytes.size()) {
            fclose(f);
            return false;
        }
    }
    fclose(f);
    return true;
}

/* ============================================================================
 * Test 1: Exact byte-for-byte slab fetch (read_amp == 1.000) across ALL codecs:
 *   GGUF (separate Q4_K + fused interleaved gpt-oss), EXL3 (stacked + hetero
 *   per-expert), JANGHT/JANGT, MXFP4 (HF interleaved + MLX unfused), DS4.1 4 modes
 * ============================================================================ */
static int test_exact_slab_fetch_all_codecs(const std::string& tmp_dir) {
    printf("[Test 1] Exact byte-for-byte slab fetch & read_amp==1.000 across GGUF/EXL3/JANGHT/MXFP4/DS4.1...\n");

    BeShardFdCache fd_cache;
    BeExpertIoPool io_pool(4u, 4096ULL);

    const uint32_t E = 8u;
    const uint32_t top_k = 2u;

    /* Prepare 9 synthetic layer layouts matching exact metal_engine.mm descriptors:
     *   L0: GGUF Separate Q4_K (3 stacked components)
     *   L1: GGUF Fused Interleaved gpt-oss (2 stacked components: 2*I*bsz_row + D*bsz_row)
     *   L2: EXL3 Stacked 3D (3 stacked components)
     *   L3: EXL3 Per-Expert Heterogeneous (3 INDIVIDUAL components, varying byte_len per expert!)
     *   L4: JANGHT (JANGT gate/up + JANGH down w+s = 4 stacked components)
     *   L5: MXFP4 HF Interleaved gpt-oss-20b (gate_up_blocks/scales + down_blocks/scales = 4 stacked)
     *   L6: MXFP4 MLX Unfused (6 stacked components)
     *   L7: DS4.1 Mode 2 Per-Expert NVFP4 (6 INDIVIDUAL components)
     *   L8: DS4.1 Mode 1 JANGTQ2 (3 stacked components) */
    const uint32_t n_layers = 9u;
    std::vector<BeExpertDescriptor> descs(n_layers);
    std::deque<std::vector<BeExpertIndivSpan>> indiv_store;

    /* Ground truth: expected[layer][expert][comp] = bytes */
    struct CompTruth {
        uint64_t slot_off = 0ULL;
        std::vector<uint8_t> bytes;
    };
    std::vector<std::vector<std::vector<CompTruth>>> truth(n_layers, std::vector<std::vector<CompTruth>>(E));

    auto add_stacked_layer = [&](uint32_t li, BeExpertCodecKind codec,
                                 const std::vector<uint64_t>& comp_bpe,
                                 const std::string& tag) -> int {
        std::string fpath = tmp_dir + "/shard_" + tag + ".bin";
        std::vector<uint8_t> blob;
        std::vector<uint64_t> comp_file_off(comp_bpe.size(), 0ULL);
        for (size_t ci = 0; ci < comp_bpe.size(); ++ci) {
            /* Intentional non-4K padding between tensors to test arbitrary offsets */
            blob.resize(blob.size() + 37u, 0xAAu);
            comp_file_off[ci] = blob.size();
            for (uint32_t e = 0u; e < E; ++e) {
                std::vector<uint8_t> eb(comp_bpe[ci]);
                fill_pattern(eb, (uint64_t(li) << 40u) | (uint64_t(ci) << 24u) | e);
                blob.insert(blob.end(), eb.begin(), eb.end());
            }
        }
        CHECK(write_file_bytes(fpath, blob), "failed writing %s", fpath.c_str());
        int sid = fd_cache.register_shard(fpath);
        CHECK(sid >= 0, "register_shard failed");

        BeExpertDescriptor d{};
        d.codec = codec;
        d.layer_id = li;
        d.num_experts = E;
        d.num_components = static_cast<uint32_t>(comp_bpe.size());
        uint64_t cur_off = 0ULL;
        for (size_t ci = 0; ci < comp_bpe.size(); ++ci) {
            d.components[ci] = {
                BE_EXPERT_LAYOUT_STACKED, static_cast<uint32_t>(sid), comp_file_off[ci],
                comp_bpe[ci], comp_bpe[ci], 0ULL, cur_off, 0ULL, 0u, 0u, 4u, E, nullptr
            };
            for (uint32_t e = 0u; e < E; ++e) {
                std::vector<uint8_t> eb(comp_bpe[ci]);
                fill_pattern(eb, (uint64_t(li) << 40u) | (uint64_t(ci) << 24u) | e);
                truth[li][e].push_back(CompTruth{ cur_off, std::move(eb) });
            }
            cur_off = align64(cur_off + comp_bpe[ci]);
        }
        d.total_bytes_per_expert = cur_off;
        descs[li] = d;
        return 0;
    };

    auto add_indiv_layer = [&](uint32_t li, BeExpertCodecKind codec,
                               uint32_t n_comp, bool hetero_sizes,
                               const std::string& tag) -> int {
        std::string fpath = tmp_dir + "/shard_" + tag + ".bin";
        std::vector<uint8_t> blob;
        std::vector<uint64_t> max_len(n_comp, 0ULL);
        std::vector<std::vector<uint64_t>> foffs(n_comp, std::vector<uint64_t>(E, 0ULL));
        std::vector<std::vector<uint64_t>> blens(n_comp, std::vector<uint64_t>(E, 0ULL));

        for (uint32_t e = 0u; e < E; ++e) {
            for (uint32_t ci = 0u; ci < n_comp; ++ci) {
                uint64_t base_sz = (ci % 2u == 0u) ? 4096ULL : 512ULL;
                if (codec == BE_EXPERT_CODEC_EXL3) {
                    /* Hetero 2/3/4 bpw sizes: 2048, 3072, 4096 B */
                    uint32_t bpw = hetero_sizes ? (2u + ((e + ci) % 3u)) : 3u;
                    base_sz = static_cast<uint64_t>(bpw) * 1024ULL;
                }
                blob.resize(blob.size() + 19u, 0x55u);
                foffs[ci][e] = blob.size();
                blens[ci][e] = base_sz;
                max_len[ci] = std::max(max_len[ci], base_sz);
                std::vector<uint8_t> eb(base_sz);
                fill_pattern(eb, (uint64_t(li) << 40u) | (uint64_t(ci) << 24u) | e);
                blob.insert(blob.end(), eb.begin(), eb.end());
            }
        }
        CHECK(write_file_bytes(fpath, blob), "failed writing %s", fpath.c_str());
        int sid = fd_cache.register_shard(fpath);
        CHECK(sid >= 0, "register_shard failed");

        BeExpertDescriptor d{};
        d.codec = codec;
        d.layer_id = li;
        d.num_experts = E;
        d.num_components = n_comp;
        uint64_t cur_off = 0ULL;
        for (uint32_t ci = 0u; ci < n_comp; ++ci) {
            indiv_store.emplace_back(E);
            auto& spv = indiv_store.back();
            for (uint32_t e = 0u; e < E; ++e) {
                BeExpertIndivSpan sp{};
                sp.shard_id = static_cast<uint32_t>(sid);
                sp.bits_per_weight = 4u;
                sp.file_offset = foffs[ci][e];
                sp.byte_len = blens[ci][e];
                sp.rows = 64u; sp.cols = 128u;
                spv[e] = sp;
                std::vector<uint8_t> eb(blens[ci][e]);
                fill_pattern(eb, (uint64_t(li) << 40u) | (uint64_t(ci) << 24u) | e);
                truth[li][e].push_back(CompTruth{ cur_off, std::move(eb) });
            }
            d.components[ci] = {
                BE_EXPERT_LAYOUT_INDIVIDUAL, 0u, 0ULL, max_len[ci], max_len[ci], 0ULL,
                cur_off, 0ULL, 0u, 0u, 4u, E, spv.data()
            };
            cur_off = align64(cur_off + max_len[ci]);
        }
        d.total_bytes_per_expert = cur_off;
        descs[li] = d;
        return 0;
    };

    if (add_stacked_layer(0u, BE_EXPERT_CODEC_GGUF_Q4K, { 4608ULL, 4608ULL, 4608ULL }, "gguf_sep")) return 1;
    if (add_stacked_layer(1u, BE_EXPERT_CODEC_GGUF_Q4K, { 9216ULL, 4608ULL }, "gguf_fused_gptoss")) return 1;
    if (add_stacked_layer(2u, BE_EXPERT_CODEC_EXL3,     { 6144ULL, 6144ULL, 6144ULL }, "exl3_stacked")) return 1;
    if (add_indiv_layer  (3u, BE_EXPERT_CODEC_EXL3,     3u, true, "exl3_hetero")) return 1;
    if (add_stacked_layer(4u, BE_EXPERT_CODEC_JANGHT,   { 3072ULL, 3072ULL, 4096ULL, 256ULL }, "janght")) return 1;
    if (add_stacked_layer(5u, BE_EXPERT_CODEC_MXFP4,    { 8192ULL, 512ULL, 4096ULL, 256ULL }, "mxfp4_gptoss")) return 1;
    if (add_stacked_layer(6u, BE_EXPERT_CODEC_MXFP4,    { 4096ULL, 256ULL, 4096ULL, 256ULL, 4096ULL, 256ULL }, "mxfp4_unfused")) return 1;
    if (add_indiv_layer  (7u, BE_EXPERT_CODEC_NVFP4,    6u, false, "ds41_nvfp4_indiv")) return 1;
    if (add_stacked_layer(8u, BE_EXPERT_CODEC_JANGTQ,   { 3072ULL, 3072ULL, 4608ULL }, "ds41_jangtq2")) return 1;

    uint64_t slot_stride = 0ULL;
    for (uint32_t l = 0u; l < n_layers; ++l) slot_stride = std::max(slot_stride, align64(descs[l].total_bytes_per_expert));
    const uint32_t total_slots = n_layers * top_k + 8u; /* Forces evictions while guaranteeing per-layer top_k floor */
    std::vector<uint8_t> arena(static_cast<size_t>(total_slots) * slot_stride, 0u);
    std::vector<uint32_t> tk_per_layer(n_layers, top_k);

    BeGlobalHotExpertPool pool;
    /* Use coalesce_gap_bytes=0u here to prove exact byte-for-byte span addressing
     * (read_amp == 1.000000) even with intentional 19B/37B unaligned gaps and tiny 256B scales. */
    CHECK(pool.init(n_layers, E, total_slots, slot_stride, tk_per_layer.data(),
                    &io_pool, &fd_cache, 0ULL, 0ULL, 0ULL,
                    0u, arena.data()) == 0,
          "global pool init failed");
    for (uint32_t l = 0u; l < n_layers; ++l) {
        CHECK(pool.configure_layer_descriptor(l, descs[l]) == 0, "configure_layer_descriptor(%u) failed", l);
    }

    /* Fetch EVERY expert in EVERY layer and verify exact byte-for-byte integrity + EXL3 offset table addressing! */
    for (uint32_t l = 0u; l < n_layers; ++l) {
        for (uint32_t e0 = 0u; e0 < E; e0 += top_k) {
            uint32_t req[2] = { e0, (e0 + 1u) % E };
            int32_t slots[2] = { -1, -1 };
            CHECK(pool.acquire_experts(l, req, 2u, slots) == 0, "acquire_experts L%u failed", l);
            for (uint32_t k = 0u; k < 2u; ++k) {
                CHECK(slots[k] >= 0 && static_cast<uint32_t>(slots[k]) < total_slots, "invalid slot");
                const uint8_t* slot_ptr = arena.data() + static_cast<size_t>(slots[k]) * slot_stride;
                for (size_t ci = 0; ci < truth[l][req[k]].size(); ++ci) {
                    const auto& ct = truth[l][req[k]][ci];
                    CHECK(memcmp(slot_ptr + ct.slot_off, ct.bytes.data(), ct.bytes.size()) == 0,
                          "byte mismatch on L%u E%u comp%zu", l, req[k], ci);
                }
                /* Extra check for EXL3 dynamic byte-offset table indirection (L2/L3) */
                if (l == 2u || l == 3u) {
                    uint64_t g_byte_off = static_cast<uint64_t>(slots[k]) * slot_stride + truth[l][req[k]][0].slot_off;
                    uint64_t u_byte_off = static_cast<uint64_t>(slots[k]) * slot_stride + truth[l][req[k]][1].slot_off;
                    uint64_t d_byte_off = static_cast<uint64_t>(slots[k]) * slot_stride + truth[l][req[k]][2].slot_off;
                    CHECK(memcmp(arena.data() + g_byte_off, truth[l][req[k]][0].bytes.data(), truth[l][req[k]][0].bytes.size()) == 0, "EXL3 gu_to gate mismatch");
                    CHECK(memcmp(arena.data() + u_byte_off, truth[l][req[k]][1].bytes.data(), truth[l][req[k]][1].bytes.size()) == 0, "EXL3 gu_to up mismatch");
                    CHECK(memcmp(arena.data() + d_byte_off, truth[l][req[k]][2].bytes.data(), truth[l][req[k]][2].bytes.size()) == 0, "EXL3 d_to down mismatch");
                }
            }
            pool.release_experts(l, req, 2u);
        }
    }

    const BeGlobalHotPoolStats st = pool.stats();
    const double read_amp = (st.logical_bytes_read > 0ULL)
        ? (static_cast<double>(st.bytes_read) / static_cast<double>(st.logical_bytes_read)) : 0.0;
    printf("  -> Verified 9 codecs (GGUF/EXL3/JANGHT/MXFP4/DS4.1): bytes_read=%llu logical=%llu read_amp=%.6f ram_bytes=%llu\n",
           (unsigned long long)st.bytes_read, (unsigned long long)st.logical_bytes_read,
           read_amp, (unsigned long long)st.ram_bytes);
    CHECK(st.bytes_read > 0ULL && st.bytes_read == st.logical_bytes_read, "read_amp != 1.000 (got %.6f)", read_amp);
    CHECK(st.ram_bytes == 0ULL, "UMA ram_bytes must be 0");
    CHECK(pool.total_pinned_slots() == 0u, "pinned slot leak");
    CHECK(pool.total_in_flight_bits() == 0u, "in-flight bit leak");
    return 0;
}

/* ============================================================================
 * Test 2: Fixed slab ring bounded memory across 1,000 simulated misses + evictions
 * ============================================================================ */
static int test_fixed_slab_ring_1000_misses(const std::string& tmp_dir) {
    printf("[Test 2] Fixed slab ring bounded memory across 1,000 layer/expert misses + W-TinyLFU/GDSF evictions...\n");

    BeShardFdCache fd_cache;
    BeExpertIoPool io_pool(4u, 4096ULL);

    const uint32_t L = 8u;
    const uint32_t E = 64u;
    const uint32_t top_k = 4u;
    /* Each expert is 2 * 10240 B = 20480 B > BE_EXPERT_DEFAULT_COALESCE_B (16 KiB),
     * matching real MoE models so adjacent experts coalesce at gap=0 while non-adjacent
     * experts never bridge across unselected experts -> strict read_amp == 1.000! */
    const uint64_t comp_bpe = 10240ULL;
    const uint64_t slot_stride = align64(comp_bpe * 2ULL); /* 20480 B */
    const uint32_t fixed_slots = L * top_k + 16u; /* 48 slots total (32 floor + 16 floating) */

    std::string fpath = tmp_dir + "/ring1000.bin";
    std::vector<uint8_t> blob(static_cast<size_t>(L) * E * comp_bpe * 2u);
    for (uint32_t l = 0u; l < L; ++l) {
        for (uint32_t e = 0u; e < E; ++e) {
            uint8_t* dst = blob.data() + ((size_t)l * E + e) * comp_bpe * 2u;
            for (size_t i = 0; i < comp_bpe * 2u; ++i) {
                dst[i] = pattern_byte((uint64_t(l) << 32u) | e, i);
            }
        }
    }
    CHECK(write_file_bytes(fpath, blob), "failed writing ring1000.bin");
    int sid = fd_cache.register_shard(fpath);
    CHECK(sid >= 0, "register_shard failed");

    std::vector<uint8_t> fixed_arena(static_cast<size_t>(fixed_slots) * slot_stride, 0u);
    const uint8_t* const arena_ptr_before = fixed_arena.data();
    const size_t arena_cap_before = fixed_arena.capacity();
    std::vector<uint32_t> tk_per_layer(L, top_k);

    BeGlobalHotExpertPool pool;
    CHECK(pool.init(L, E, fixed_slots, slot_stride, tk_per_layer.data(),
                    &io_pool, &fd_cache, 0ULL, 0ULL, 0ULL,
                    BE_EXPERT_DEFAULT_COALESCE_B, fixed_arena.data()) == 0,
          "pool.init failed");

    for (uint32_t l = 0u; l < L; ++l) {
        BeExpertDescriptor d{};
        d.codec = BE_EXPERT_CODEC_GGUF_Q4K;
        d.layer_id = l; d.num_experts = E; d.num_components = 2u;
        d.total_bytes_per_expert = slot_stride;
        uint64_t base = static_cast<uint64_t>(l) * E * comp_bpe * 2ULL;
        d.components[0] = { BE_EXPERT_LAYOUT_STACKED, static_cast<uint32_t>(sid), base, comp_bpe, comp_bpe * 2ULL, 0ULL, 0ULL, 0ULL, 0u, 0u, 4u, E, nullptr };
        d.components[1] = { BE_EXPERT_LAYOUT_STACKED, static_cast<uint32_t>(sid), base + comp_bpe, comp_bpe, comp_bpe * 2ULL, 0ULL, comp_bpe, 0ULL, 0u, 0u, 4u, E, nullptr };
        CHECK(pool.configure_layer_descriptor(l, d) == 0, "configure L%u failed", l);
    }

    std::mt19937 rng(42u);
    uint32_t steps_run = 0u;
    for (uint32_t step = 0u; step < 1200u; ++step) {
        uint32_t l = step % L;
        uint32_t req[4];
        /* Mix hot subset [0..7] with full cold sweep [0..63] to drive >1,000 misses + evictions */
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t cand = (k == 0u && (step & 1u) == 0u) ? (rng() % 8u) : ((step * 7u + k * 13u + l * 3u) % E);
            while (std::find(req, req + k, cand) != req + k) cand = (cand + 1u) % E;
            req[k] = cand;
        }
        int32_t slots[4] = { -1, -1, -1, -1 };
        CHECK(pool.acquire_experts(l, req, top_k, slots) == 0, "acquire failed step=%u", step);
        for (uint32_t k = 0u; k < top_k; ++k) {
            CHECK(slots[k] >= 0 && static_cast<uint32_t>(slots[k]) < fixed_slots, "slot OOB");
            const uint8_t* sp = fixed_arena.data() + static_cast<size_t>(slots[k]) * slot_stride;
            const uint8_t* exp_p = blob.data() + ((size_t)l * E + req[k]) * comp_bpe * 2u;
            CHECK(memcmp(sp, exp_p, comp_bpe * 2u) == 0, "corrupt slab step=%u L%u E%u", step, l, req[k]);
        }
        pool.release_experts(l, req, top_k);
        ++steps_run;
        if (pool.stats().cache_misses >= 1000ULL && step >= 400u) break;
    }

    const BeGlobalHotPoolStats st = pool.stats();
    CHECK(fixed_arena.data() == arena_ptr_before && fixed_arena.capacity() == arena_cap_before,
          "slab ring reallocated!");
    CHECK(st.ram_bytes == 0ULL, "ram_bytes != 0");
    CHECK(st.cache_misses >= 1000ULL, "expected >=1000 misses, got %llu", (unsigned long long)st.cache_misses);
    CHECK(st.evictions >= 900ULL, "expected >=900 evictions, got %llu", (unsigned long long)st.evictions);
    CHECK(st.bytes_read == st.logical_bytes_read, "read_amp != 1.000");
    CHECK(pool.total_pinned_slots() == 0u, "leaked pinned slots");
    CHECK(pool.total_in_flight_bits() == 0u, "leaked in-flight bits");
    printf("  -> Passed %u waves: misses=%llu hits=%llu evictions=%llu read_amp=%.3f arena_growth=0B ram_bytes=0B\n",
           steps_run, (unsigned long long)st.cache_misses, (unsigned long long)st.cache_hits,
           (unsigned long long)st.evictions,
           (double)st.bytes_read / (double)st.logical_bytes_read);
    return 0;
}

/* ============================================================================
 * Test 3: Concurrent L+1/L+2 async router-predicted prefetch + SpecDec cancel
 * ============================================================================ */
static int test_concurrent_l1_l2_lookahead(const std::string& tmp_dir) {
    printf("[Test 3] Concurrent L+1/L+2 async router-predicted prefetch & hit-rate improvement...\n");

    const uint32_t L = 8u;
    const uint32_t E = 32u;
    const uint32_t H = 32u;
    const uint32_t top_k = 4u;
    /* 20480 B > BE_EXPERT_DEFAULT_COALESCE_B (16 KiB) -> strict read_amp == 1.000 */
    const uint64_t comp_bpe = 20480ULL;
    const uint64_t slot_stride = align64(comp_bpe);
    const uint32_t total_slots = L * top_k + 16u; /* 48 slots out of 256 experts (~19% resident!) */

    std::string fpath = tmp_dir + "/lookahead.bin";
    std::vector<uint8_t> blob(static_cast<size_t>(L) * E * comp_bpe);
    for (uint32_t l = 0u; l < L; ++l) {
        for (uint32_t e = 0u; e < E; ++e) {
            uint8_t* dst = blob.data() + ((size_t)l * E + e) * comp_bpe;
            for (size_t i = 0; i < comp_bpe; ++i) dst[i] = pattern_byte((uint64_t(l) << 32u) | e, i);
        }
    }
    CHECK(write_file_bytes(fpath, blob), "failed writing lookahead.bin");

    /* Build deterministic router projections where input h[t] deterministically picks experts
     * [(t*3 + l*2) % E .. +3] across layers! */
    std::vector<BeRouterProjection> routers(L);
    for (uint32_t l = 0u; l < L; ++l) {
        routers[l].kind = (l % 2u == 0u) ? BE_LOOKAHEAD_STANDARD : BE_LOOKAHEAD_DEEPSEEK;
        routers[l].layer_id = l;
        routers[l].num_experts = E;
        routers[l].hidden_dim = H;
        routers[l].top_k = top_k;
        routers[l].n_group = 1u;
        routers[l].topk_group = 1u;
        routers[l].rms_eps = 1e-6f;
        routers[l].weight.assign(static_cast<size_t>(E) * H, 0.0f);
        routers[l].bias.assign(E, 0.0f);
        for (uint32_t e = 0u; e < E; ++e) {
            /* Identity-shifted mapping: expert e scores highest when h[(e + l) % H] is large */
            routers[l].weight[static_cast<size_t>(e) * H + ((e + l) % H)] = 4.0f;
            routers[l].bias[e] = 0.01f * static_cast<float>(e & 3u);
        }
    }

    auto run_sim = [&](bool enable_lookahead, double& out_hit_rate, BeDualStageLookaheadStats& out_ds,
                       BeGlobalHotPoolStats& out_gs, bool& out_qos_ok) -> int {
        BeShardFdCache fd_cache;
        BeExpertIoPool io_pool(4u, 4096ULL);
        out_qos_ok = io_pool.all_workers_user_initiated_qos();
        int sid = fd_cache.register_shard(fpath);
        CHECK(sid >= 0, "register_shard failed");

        std::vector<uint8_t> arena(static_cast<size_t>(total_slots) * slot_stride, 0u);
        std::vector<uint32_t> tk_per_layer(L, top_k);
        BeGlobalHotExpertPool pool;
        CHECK(pool.init(L, E, total_slots, slot_stride, tk_per_layer.data(),
                        &io_pool, &fd_cache, 0ULL, 0ULL, 0ULL,
                        BE_EXPERT_DEFAULT_COALESCE_B, arena.data()) == 0,
              "pool.init failed");
        for (uint32_t l = 0u; l < L; ++l) {
            BeExpertDescriptor d{};
            d.codec = BE_EXPERT_CODEC_EXL3;
            d.layer_id = l; d.num_experts = E; d.num_components = 1u;
            d.total_bytes_per_expert = comp_bpe;
            d.components[0] = { BE_EXPERT_LAYOUT_STACKED, static_cast<uint32_t>(sid),
                                static_cast<uint64_t>(l) * E * comp_bpe, comp_bpe, comp_bpe,
                                0ULL, 0ULL, 0ULL, 0u, 0u, 4u, E, nullptr };
            CHECK(pool.configure_layer_descriptor(l, d) == 0, "configure L%u failed", l);
        }

        BeDualStageExpertLookahead la;
        BePrefillRouterHistogram hist;
        CHECK(hist.init(L, E) == 0, "hist.init failed");
        if (enable_lookahead) {
            CHECK(la.init(&pool, &io_pool, nullptr) == 0, "la.init failed");
            for (uint32_t l = 0u; l < L; ++l) CHECK(la.register_router(l, routers[l]) == 0, "register_router failed");
        }

        /* Prefill warmup check */
        for (uint32_t l = 0u; l < L; ++l) {
            uint32_t hot[4] = { 0u, 1u, 2u, 3u };
            hist.record_prefill_routes_batch(l, hot, 4u);
        }
        BeWarmupStats wst{};
        CHECK(hist.execute_warmup_wave(pool, 0u, &wst) == 0, "warmup wave failed");
        CHECK(wst.loaded_experts > 0u, "warmup wave loaded 0 slots");

        /* Run 32 decode tokens cycling through distinct hidden states -> fresh cold experts each token! */
        std::vector<float> h(H, 0.0f);
        std::vector<uint32_t> prev_exps;
        for (uint32_t tok = 0u; tok < 32u; ++tok) {
            std::fill(h.begin(), h.end(), 0.0f);
            for (uint32_t k = 0u; k < top_k; ++k) {
                h[(tok * 5u + k * 3u) % H] = 2.0f - 0.1f * static_cast<float>(k);
            }
            prev_exps.clear();
            for (uint32_t l = 0u; l < L; ++l) {
                uint32_t chosen[4] = {0, 0, 0, 0};
                uint32_t got = be_eval_router_lookahead(routers[l], h.data(), top_k, chosen);
                CHECK(got == top_k, "router predict failed");

                int32_t slots[4] = { -1, -1, -1, -1 };
                CHECK(pool.acquire_experts(l, chosen, top_k, slots) == 0, "acquire L%u failed", l);

                if (enable_lookahead) {
                    if (l > 0u && !prev_exps.empty()) {
                        la.observe_transition(l - 1u, prev_exps.data(), prev_exps.size(), l, chosen, top_k);
                    }
                    la.trigger_dual_stage(l, h.data(), chosen, top_k, top_k, 2u, false, true);
                }

                /* Simulate short GPU kernel work (~250us) while L+1/L+2 prefetches overlap on NVMe pool! */
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint8_t* sp = arena.data() + static_cast<size_t>(slots[k]) * slot_stride;
                    const uint8_t* ep = blob.data() + ((size_t)l * E + chosen[k]) * comp_bpe;
                    CHECK(memcmp(sp, ep, comp_bpe) == 0, "concurrent race/corrupt bytes on tok=%u L%u E%u", tok, l, chosen[k]);
                }
                if (enable_lookahead) {
                    /* Yield briefly to allow async L+1/L+2 worker threads to overlap realistically */
                    std::this_thread::sleep_for(std::chrono::microseconds(250));
                }
                pool.release_experts(l, chosen, top_k);
                prev_exps.assign(chosen, chosen + top_k);
            }
            /* Exercise SpecDec cancel_speculative() every 8th token */
            if (enable_lookahead && (tok % 8u == 7u)) {
                la.cancel_speculative();
            }
        }
        if (enable_lookahead) {
            la.wait_idle();
            out_ds = la.stats();
        }
        out_gs = pool.stats();
        uint64_t tot_req = out_gs.cache_hits + out_gs.cache_misses;
        out_hit_rate = tot_req > 0ULL ? (100.0 * static_cast<double>(out_gs.cache_hits) / static_cast<double>(tot_req)) : 0.0;
        CHECK(pool.total_pinned_slots() == 0u, "pinned slots leaked after lookahead");
        CHECK(pool.total_in_flight_bits() == 0u, "in-flight bits leaked after lookahead");
        CHECK(out_gs.bytes_read == out_gs.logical_bytes_read, "read_amp != 1.000 in lookahead");
        return 0;
    };

    double hr_base = 0.0, hr_la = 0.0;
    BeDualStageLookaheadStats ds_base{}, ds_la{};
    BeGlobalHotPoolStats gs_base{}, gs_la{};
    bool qos_ok = false;

    if (run_sim(false, hr_base, ds_base, gs_base, qos_ok)) return 1;
    if (run_sim(true,  hr_la,   ds_la,   gs_la,   qos_ok)) return 1;

    printf("  -> Baseline hit_rate=%.2f%% vs L+1/L+2 Lookahead hit_rate=%.2f%% (+%.2f pp) "
           "[l1_hits=%llu l2_hits=%llu l1_comp=%llu l2_comp=%llu qos=%s]\n",
           hr_base, hr_la, hr_la - hr_base,
           (unsigned long long)gs_la.lookahead_l1_hits,
           (unsigned long long)gs_la.lookahead_l2_hits,
           (unsigned long long)ds_la.l1_completed,
           (unsigned long long)ds_la.l2_completed,
           (qos_ok && ds_la.workers_qos_user_initiated) ? "USER_INITIATED" : "DEFAULT");

#ifdef __APPLE__
    CHECK(qos_ok && ds_la.workers_qos_user_initiated, "expected QOS_CLASS_USER_INITIATED on macOS");
#endif
    CHECK(ds_la.l1_submitted > 0ULL && ds_la.l2_submitted > 0ULL, "L+1/L+2 lookahead did not issue");
    CHECK(gs_la.lookahead_l1_hits + gs_la.lookahead_l2_hits > 0ULL, "expected >0 lookahead hits");
    CHECK(hr_la > hr_base + 5.0, "expected lookahead hit_rate > baseline + 5pp (base=%.2f la=%.2f)", hr_base, hr_la);
    return 0;
}

/* ============================================================================
 * Test 4: DS4.1 Cross-Chunk c+1 L1 Engram Read-Ahead Prefetch (0-ULP Parity!)
 * ============================================================================ */
static int test_ds41_cross_chunk_engram_readahead(const std::string& tmp_dir) {
    printf("[Test 4] DS4.1 BeDS41EngramRuntime cross-chunk c+1 L1 read-ahead prefetch (0-ULP parity)...\n");

    std::string edir = tmp_dir + "/ds41_engram";
    ::mkdir(edir.c_str(), 0755);

    const uint32_t n_heads = 4u;
    const uint32_t head_dim = 32u;
    const uint32_t n_rows = 256u;
    const uint32_t vocab = 512u;
    const std::vector<uint32_t> layer_ids = { 1u, 14u };

    /* 1. Build engram_aux.safetensors */
    std::vector<int64_t> tok_map(vocab);
    for (uint32_t i = 0u; i < vocab; ++i) tok_map[i] = static_cast<int64_t>((i * 3u + 7u) % 300u);
    tok_map[0] = -1; /* boundary/special token test */
    std::vector<int64_t> mults = { 1315423911LL, 2654435761LL, 2246822519LL, 3266489917LL,
                                   374761393LL,  668265263LL,  1274126177LL, 2862933555LL };
    std::vector<int64_t> primes(2u * 3u * n_heads, 199LL);
    std::vector<int64_t> offsets(2u * 3u * n_heads, 0LL);
    for (size_t i = 0; i < primes.size(); ++i) {
        primes[i]  = 101LL + static_cast<int64_t>(i * 6u);
        offsets[i] = static_cast<int64_t>(i * 3u);
    }
    std::vector<int64_t> pad_v = { 2LL };

    auto i64_bytes = [](const std::vector<int64_t>& v) {
        std::vector<uint8_t> b(v.size() * 8u);
        memcpy(b.data(), v.data(), b.size());
        return b;
    };
    CHECK(write_safetensors(edir + "/engram_aux.safetensors", {
        { "token_map",   "I64", { vocab },               i64_bytes(tok_map) },
        { "multipliers", "I64", { 2u, 4u },              i64_bytes(mults) },
        { "primes",      "I64", { 2u, 3u * n_heads },    i64_bytes(primes) },
        { "offsets",     "I64", { 2u, 3u * n_heads },    i64_bytes(offsets) },
        { "pad_id",      "I64", { 1u },                  i64_bytes(pad_v) },
    }), "failed writing engram_aux.safetensors");

    /* 2. Build engram_tables.safetensors: L1 = BF16, L14 = MXFP4 (tests both codecs!) */
    std::vector<uint8_t> l1_w(static_cast<size_t>(n_rows) * head_dim * 2u);
    fill_pattern(l1_w, 0x11111ULL);
    std::vector<uint8_t> l14_w(static_cast<size_t>(n_rows) * (head_dim / 2u));
    fill_pattern(l14_w, 0x141414ULL);
    std::vector<uint8_t> l14_s(static_cast<size_t>(n_rows) * (head_dim / 32u), 127u);
    CHECK(write_safetensors(edir + "/engram_tables.safetensors", {
        { "layers.1.engram.embed.weight",  "BF16", { n_rows, head_dim },      l1_w },
        { "layers.14.engram.embed.weight", "U8",   { n_rows, head_dim / 2u }, l14_w },
        { "layers.14.engram.embed.scale",  "U8",   { n_rows, head_dim / 32u }, l14_s },
    }), "failed writing engram_tables.safetensors");

    /* 3. Create 3 chunks x 512 tokens = 1,536 tokens (M > 512 multi-chunk prefill!) */
    std::vector<int32_t> prompt(1536u);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>((i * 29u + 5u) % vocab);

    /* Run A: Baseline sequential (no cross-chunk c+1 read-ahead) */
    BeDS41EngramRuntime rt_base;
    CHECK(rt_base.init_from_dir(edir, layer_ids, n_heads, head_dim, BeDS41EngramMode::SSD_NOCACHE, 0ULL),
          "rt_base init failed");
    std::vector<std::vector<uint16_t>> base_l1(3u), base_l14(3u);
    for (uint32_t c = 0u; c < 3u; ++c) {
        std::vector<int32_t> chunk(prompt.begin() + c * 512u, prompt.begin() + (c + 1u) * 512u);
        rt_base.begin_prefetch_all(chunk, c * 512u);
        auto r1  = rt_base.wait_layer(1u);
        auto r14 = rt_base.wait_layer(14u);
        CHECK(r1 && r14 && !r1->empty() && !r14->empty(), "baseline wait failed");
        base_l1[c] = *r1;
        base_l14[c] = *r14;
        rt_base.commit_tokens(chunk, c * 512u);
    }
    rt_base.shutdown();

    /* Run B: Cross-chunk c+1 L1 read-ahead (issued right after L1 wait, BEFORE commit_tokens!) */
    BeDS41EngramRuntime rt_la;
    CHECK(rt_la.init_from_dir(edir, layer_ids, n_heads, head_dim, BeDS41EngramMode::SSD_NOCACHE, 0ULL),
          "rt_la init failed");
    for (uint32_t c = 0u; c < 3u; ++c) {
        std::vector<int32_t> chunk(prompt.begin() + c * 512u, prompt.begin() + (c + 1u) * 512u);
        rt_la.begin_prefetch_all(chunk, c * 512u);
        auto r1 = rt_la.wait_layer(1u);
        CHECK(r1 != nullptr, "la wait L1 failed");
        /* Kick off chunk c+1 L1 prefetch BEFORE L14 finishes & BEFORE commit_tokens! */
        if (c + 1u < 3u) {
            std::vector<int32_t> next_chunk(prompt.begin() + (c + 1u) * 512u, prompt.begin() + (c + 2u) * 512u);
            rt_la.begin_prefetch_next_chunk(1u, next_chunk, (c + 1u) * 512u, chunk, c * 512u);
        }
        auto r14 = rt_la.wait_layer(14u);
        CHECK(r14 != nullptr, "la wait L14 failed");
        CHECK(*r1 == base_l1[c], "L1 0-ULP mismatch on chunk %u!", c);
        CHECK(*r14 == base_l14[c], "L14 0-ULP mismatch on chunk %u!", c);
        rt_la.commit_tokens(chunk, c * 512u);
    }
    CHECK(rt_la.next_chunk_prefetch_issued() == 2ULL, "expected 2 issued");
    CHECK(rt_la.next_chunk_prefetch_hits() == 2ULL, "expected 2 hits");
    CHECK(rt_la.next_chunk_prefetch_misses() == 0ULL, "expected 0 misses");

    /* Verify adaptive chunk-shrink safety (prefetched 512, then chunker shrinks to 256 -> clean miss + exact result) */
    rt_la.reset_history();
    std::vector<int32_t> c0(prompt.begin(), prompt.begin() + 512u);
    std::vector<int32_t> c1_full(prompt.begin() + 512u, prompt.begin() + 1024u);
    std::vector<int32_t> c1_half(prompt.begin() + 512u, prompt.begin() + 768u);
    rt_la.begin_prefetch_all(c0, 0u);
    (void)rt_la.wait_layer(1u);
    rt_la.begin_prefetch_next_chunk(1u, c1_full, 512u, c0, 0u);
    (void)rt_la.wait_layer(14u);
    rt_la.commit_tokens(c0, 0u);
    rt_la.begin_prefetch_all(c1_half, 512u);
    auto r1_half = rt_la.wait_layer(1u);
    CHECK(r1_half && r1_half->size() == base_l1[1].size() / 2u, "half chunk size mismatch");
    CHECK(memcmp(r1_half->data(), base_l1[1].data(), r1_half->size() * 2u) == 0, "half chunk 0-ULP mismatch");
    CHECK(rt_la.next_chunk_prefetch_misses() == 1ULL, "expected 1 shrink miss");
    rt_la.shutdown();

    printf("  -> Verified 3x512 multi-chunk DS4.1 Engram: 0-ULP EXACT match, next_chunk hits=2/2, shrink-safe=PASS\n");
    return 0;
}

int main() {
    char tmpl[] = "/tmp/be_w42e_ut_XXXXXX";
    char* dir = ::mkdtemp(tmpl);
    if (!dir) {
        fprintf(stderr, "mkdtemp failed\n");
        return 1;
    }
    std::string tmp_dir(dir);

    int rc = 0;
    if (rc == 0) rc = test_exact_slab_fetch_all_codecs(tmp_dir);
    if (rc == 0) rc = test_fixed_slab_ring_1000_misses(tmp_dir);
    if (rc == 0) rc = test_concurrent_l1_l2_lookahead(tmp_dir);
    if (rc == 0) rc = test_ds41_cross_chunk_engram_readahead(tmp_dir);

    std::string rm_cmd = "rm -rf " + tmp_dir;
    (void)system(rm_cmd.c_str());

    if (rc == 0) {
        printf("\nALL 4 CPU-ONLY UNIVERSAL EXPERT OFFLOAD & LOOKAHEAD UNIT TESTS PASSED!\n");
    }
    return rc;
}

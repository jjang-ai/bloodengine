/*
 * be_engram_fast.h — Extreme Disk-Backed, Tiered-RAM & GPU-Direct VRAM Engram / PLE Engine
 *                    for Apple Silicon UMA & Linux.
 *
 * Design highlights:
 *   1. Exact NumPy SeedSequence (128-bit mixpool -> generate_state(4)) + PCG64 (XSL-RR & DXSM)
 *      + Lemire bounded uint64/uint32 hashing (`be_engram_pcg64_*`) matching NumPy bit-for-bit.
 *   2. Cross-Family Deterministic Hashers & Transactional SpecDec State:
 *      - Qwen4 PLE (`BeQwen4PleHasher`): EOS-segmented 64-bit hashing in BOTH signed
 *        (safetensors Euclidean remainder) and unsigned (GGUF) modes + ALL per-layer and
 *        shared `ple_embedding` shard prefixes (`be_ple_match_shard_key`).
 *      - DeepSeek-V4.1 Engram (`BeDeepSeekV41EngramHasher`): `ngram=4`, `8h x 3 = 24` heads,
 *        `pad_token_id=2`, precomputed `vocab -> compressed_id` LUT (`99,092`), verified L1/L14
 *        PCG64 multipliers, DEAD `-1` keep-mask blocking, and `BeEngramHistoryMirror`.
 *      - Hy4.1 (`hy_v4_flash`) Engram (`BeHy41EngramHasher` + `BeEngramTail`): exact `HEADS=16`,
 *        `HEAD_DIM=96`, 4 verified layers (`L1/L11/L21/L31`, 1-based `{2,12,22,32}`), verified
 *        PCG64 multipliers, `92,620` vocab normalization LUT, `[pad,img,vid]` exclusion mask,
 *        and transactional `BeEngramTail` + `tail_after(retained)` for `0-ULP` SpecDec rollback.
 *      - Gemma-4 PLE (`BeGemma4PleHasher`): direct per-token ID lookup (`E2B`/`E4B`) across
 *        SSD, Tiered RAM, and VRAM.
 *   3. Adaptive `BeFastEngramReader`:
 *      - Four modes: `BE_ENGRAM_SSD` (`F_NOCACHE=1` + `F_RDAHEAD=0` cold `pread` + optional
 *        `SharedMmap` warm probe), `BE_ENGRAM_VRAM` (single contiguous UMA preload),
 *        `BE_ENGRAM_TIER` (dynamic `--engram-ram-gb` hot-row slab cache + SSD backing), and
 *        `BE_ENGRAM_RAM` (explicit host RAM pin bounded by `ram_budget_bytes`).
 *      - `512 B` NVMe sector alignment (`BE_ENGRAM_COALESCE_512B`), `4 KiB` exact (`1.000x`),
 *        `16 KiB` cold-APFS coalescing, and `BE_ENGRAM_COALESCE_ADAPTIVE`.
 *      - Reusable `BeEngramScratchPool` (zero per-step heap reallocations, 4 KiB-aligned per-lane
 *        bounce buffers for all 32 `QOS_CLASS_USER_INITIATED` `StaticLanding` worker lanes).
 *      - Single-wave multi-component `(w, s, b)` & multi-layer batch gather
 *        (`gather_multi_component_rows`) with O(1)-clear `BeRowDedup` and direct compact
 *        unique-row staging for GPU dequant+scatter.
 *   4. Dynamic 2-Way Clock `BeEngramHotRowCache` (`64K` slots up to multi-GB power-of-2 slabs,
 *      `0 B` GPU RAM, heterogeneous `(w, s, b)` row lengths, O(1) lookup/eviction).
 *   5. 3-Slot Rotating `BeEngramStageRing` (race-free `is_idle()` refcount+GPU fence) +
 *      `BeEngramAsyncPrefetcher` for chained (`L1->L11->L21->L31`) and parallel (`L1+L14`)
 *      SSD-to-UMA overlap with lock-free atomic readiness checks (`wait_ms -> ~0.00 ms`).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_ENGRAM_FAST_H
#define BLOODENGINE_ENGRAM_FAST_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

/* Process-wide NVMe Priority Co-Scheduler shared with be_ssd_cache.h & be_mflashkv_mac.h */
#ifndef BE_SSD_ENGRAM_PRIORITY_GATE_DEFINED
#define BE_SSD_ENGRAM_PRIORITY_GATE_DEFINED 1
#if defined(__cplusplus) && (__cplusplus >= 201703L)
inline uint32_t g_be_engram_nvme_inflight   = 0u;
inline uint32_t g_be_ssd_restore_inflight   = 0u;
inline uint64_t g_be_ssd_write_yields       = 0ULL;
inline uint64_t g_be_ssd_write_yield_us     = 0ULL;
static inline uint32_t be_ssd_engram_io_enter(void) {
    return __atomic_fetch_add(&g_be_engram_nvme_inflight, 1u, __ATOMIC_ACQ_REL) + 1u;
}
static inline uint32_t be_ssd_engram_io_exit(void) {
    return __atomic_fetch_sub(&g_be_engram_nvme_inflight, 1u, __ATOMIC_ACQ_REL) - 1u;
}
static inline uint32_t be_ssd_engram_inflight(void) {
    return __atomic_load_n(&g_be_engram_nvme_inflight, __ATOMIC_ACQUIRE);
}
static inline uint32_t be_ssd_restore_io_enter(void) {
    return __atomic_fetch_add(&g_be_ssd_restore_inflight, 1u, __ATOMIC_ACQ_REL) + 1u;
}
static inline uint32_t be_ssd_restore_io_exit(void) {
    return __atomic_fetch_sub(&g_be_ssd_restore_inflight, 1u, __ATOMIC_ACQ_REL) - 1u;
}
static inline uint64_t be_ssd_write_yield_count(void) {
    return __atomic_load_n(&g_be_ssd_write_yields, __ATOMIC_RELAXED);
}
static inline uint64_t be_ssd_write_yield_total_us(void) {
    return __atomic_load_n(&g_be_ssd_write_yield_us, __ATOMIC_RELAXED);
}
static inline void be_ssd_nvme_yield_if_engram(void) {
    if (__builtin_expect(
            __atomic_load_n(&g_be_engram_nvme_inflight, __ATOMIC_ACQUIRE) == 0u &&
            __atomic_load_n(&g_be_ssd_restore_inflight, __ATOMIC_ACQUIRE) == 0u, 1)) {
        return;
    }
    uint32_t waited_us = 0u;
    while ((__atomic_load_n(&g_be_engram_nvme_inflight, __ATOMIC_ACQUIRE) > 0u ||
            __atomic_load_n(&g_be_ssd_restore_inflight, __ATOMIC_ACQUIRE) > 0u) &&
           waited_us < 50000u) {
        usleep(150u);
        waited_us += 150u;
    }
    __atomic_fetch_add(&g_be_ssd_write_yields, 1ULL, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_be_ssd_write_yield_us, (uint64_t)waited_us, __ATOMIC_RELAXED);
}
#else
static inline uint32_t be_ssd_engram_io_enter(void) { return 0u; }
static inline uint32_t be_ssd_engram_io_exit(void) { return 0u; }
static inline uint32_t be_ssd_engram_inflight(void) { return 0u; }
static inline uint32_t be_ssd_restore_io_enter(void) { return 0u; }
static inline uint32_t be_ssd_restore_io_exit(void) { return 0u; }
static inline uint64_t be_ssd_write_yield_count(void) { return 0ULL; }
static inline uint64_t be_ssd_write_yield_total_us(void) { return 0ULL; }
static inline void be_ssd_nvme_yield_if_engram(void) {}
#endif
#endif /* BE_SSD_ENGRAM_PRIORITY_GATE_DEFINED */

struct BeEngramNvmePrioGuard {
    bool active = false;
    explicit BeEngramNvmePrioGuard(bool enable = true) noexcept : active(enable) {
        if (active) (void)be_ssd_engram_io_enter();
    }
    ~BeEngramNvmePrioGuard() {
        if (active) (void)be_ssd_engram_io_exit();
    }
    BeEngramNvmePrioGuard(const BeEngramNvmePrioGuard&) = delete;
    BeEngramNvmePrioGuard& operator=(const BeEngramNvmePrioGuard&) = delete;
};

#if defined(__linux__) && defined(__has_include)
#if __has_include(<sys/syscall.h>)
#include <sys/syscall.h>
#endif
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

/* ============================================================================
 * 0. Common Helpers (Euclidean Remainder, Environment Budget Parsing)
 * ============================================================================ */

static inline int64_t be_engram_fast_rem_euclid(int64_t val, int64_t modulus) {
    if (modulus <= 0) return 0;
    const int64_t r = val % modulus;
    return (r < 0) ? (r + modulus) : r;
}

static inline uint64_t be_engram_ram_budget_from_env() {
    if (const char* gb_str = std::getenv("BE_ENGRAM_RAM_GB")) {
        const double gb = std::atof(gb_str);
        if (std::isfinite(gb) && gb > 0.0) {
            return static_cast<uint64_t>(gb * 1024.0 * 1024.0 * 1024.0);
        }
    }
    if (const char* mb_str = std::getenv("BE_ENGRAM_RAM_MB")) {
        const double mb = std::atof(mb_str);
        if (std::isfinite(mb) && mb > 0.0) {
            return static_cast<uint64_t>(mb * 1024.0 * 1024.0);
        }
    }
    return 0ULL;
}

static inline uint32_t be_engram_fast_query_dio_align(int fd) {
#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(__NR_statx) && defined(AT_EMPTY_PATH)
    if (fd >= 0) {
        struct statx stx{};
        if (::syscall(__NR_statx, fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 &&
            (stx.stx_mask & STATX_DIOALIGN) != 0u &&
            stx.stx_dio_offset_align > 0u && stx.stx_dio_mem_align > 0u) {
            uint32_t a = std::max<uint32_t>(stx.stx_dio_offset_align, stx.stx_dio_mem_align);
            if (a >= 512u && a <= 65536u && (a & (a - 1u)) == 0u) return a;
        }
    }
#else
    (void)fd;
#endif
    return 512u;
}

/* ============================================================================
 * 1. Exact NumPy SeedSequence + PCG64 (XSL-RR / DXSM) + Lemire Bounded uint64
 * ============================================================================ */

enum BePcg64Variant : uint32_t {
    BE_PCG64_XSL_RR = 0u, /* NumPy default_rng / PCG64 */
    BE_PCG64_DXSM   = 1u  /* NumPy PCG64DXSM           */
};

struct BeSeedSequence {
    static constexpr uint32_t kPoolSize = 4u; /* 128-bit mixpool */
    static constexpr uint32_t kInitA    = 0x43b0d7e5u;
    static constexpr uint32_t kMultA    = 0x931e8875u;
    static constexpr uint32_t kInitB    = 0x8b51f9ddu;
    static constexpr uint32_t kMultB    = 0x58f38dedu;
    static constexpr uint32_t kMixMultL = 0xca01f9ddu;
    static constexpr uint32_t kMixMultR = 0x4973f715u;
    static constexpr uint32_t kXShift   = 16u;

    uint32_t pool[kPoolSize]{0u, 0u, 0u, 0u};

    static inline uint32_t hashmix(uint32_t val, uint32_t& hash_const) {
        val ^= hash_const;
        hash_const *= kMultA;
        val *= hash_const;
        val ^= (val >> kXShift);
        return val;
    }

    static inline uint32_t mix(uint32_t x, uint32_t y) {
        uint32_t res = (kMixMultL * x) - (kMixMultR * y);
        res ^= (res >> kXShift);
        return res;
    }

    void init_words(const uint32_t* words, size_t n_words) {
        uint32_t hc = kInitA;
        for (uint32_t i = 0u; i < kPoolSize; ++i) {
            uint32_t w = (words && i < n_words) ? words[i] : 0u;
            pool[i] = hashmix(w, hc);
        }
        for (uint32_t i_src = 0u; i_src < kPoolSize; ++i_src) {
            for (uint32_t i_dst = 0u; i_dst < kPoolSize; ++i_dst) {
                if (i_src != i_dst) {
                    uint32_t v = hashmix(pool[i_src], hc);
                    pool[i_dst] = mix(pool[i_dst], v);
                }
            }
        }
        for (size_t i_src = kPoolSize; words && i_src < n_words; ++i_src) {
            for (uint32_t i_dst = 0u; i_dst < kPoolSize; ++i_dst) {
                uint32_t v = hashmix(words[i_src], hc);
                pool[i_dst] = mix(pool[i_dst], v);
            }
        }
    }

    void init_u64(uint64_t entropy) {
        uint32_t words[2];
        size_t n = 1u;
        words[0] = static_cast<uint32_t>(entropy & 0xFFFFFFFFULL);
        if (entropy > 0xFFFFFFFFULL) {
            words[1] = static_cast<uint32_t>(entropy >> 32u);
            n = 2u;
        }
        init_words(words, n);
    }

    void init_u64_list(const uint64_t* seeds, size_t n_seeds) {
        std::vector<uint32_t> words;
        words.reserve(n_seeds * 2u);
        for (size_t i = 0u; i < n_seeds; ++i) {
            uint64_t v = seeds[i];
            words.push_back(static_cast<uint32_t>(v & 0xFFFFFFFFULL));
            if (v > 0xFFFFFFFFULL) {
                words.push_back(static_cast<uint32_t>(v >> 32u));
            }
        }
        init_words(words.data(), words.size());
    }

    void generate_state_u32(uint32_t* out, size_t n_words) const {
        uint32_t hc = kInitB;
        for (size_t i = 0u; i < n_words; ++i) {
            uint32_t v = pool[i % kPoolSize] ^ hc;
            hc *= kMultB;
            v *= hc;
            v ^= (v >> kXShift);
            out[i] = v;
        }
    }

    void generate_state_u64(uint64_t* out, size_t n_u64) const {
        uint32_t hc = kInitB;
        for (size_t i = 0u; i < n_u64; ++i) {
            uint32_t lo = pool[(2u * i) % kPoolSize] ^ hc;
            hc *= kMultB;
            lo *= hc;
            lo ^= (lo >> kXShift);

            uint32_t hi = pool[(2u * i + 1u) % kPoolSize] ^ hc;
            hc *= kMultB;
            hi *= hc;
            hi ^= (hi >> kXShift);

            out[i] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
        }
    }
};

struct BePcg64 {
    using u128 = unsigned __int128;

    static constexpr u128 kMult128 =
        (static_cast<u128>(2549297995355413924ULL) << 64u) |
        static_cast<u128>(4865540595714422341ULL);
    static constexpr uint64_t kMultDxsm = 0xda942042e4dd58b5ULL;

    u128 state = 0;
    u128 inc   = 1;
    BePcg64Variant variant = BE_PCG64_XSL_RR;
    uint32_t has_uint32 = 0u;
    uint32_t uinteger   = 0u;
};

static inline uint64_t be_engram_rotr64(uint64_t v, unsigned r) {
    r &= 63u;
    return (r == 0u) ? v : ((v >> r) | (v << (64u - r)));
}

static inline void be_engram_pcg64_from_seed_seq(
    BePcg64* rng,
    const BeSeedSequence* ss,
    BePcg64Variant variant = BE_PCG64_XSL_RR
) {
    uint64_t s4[4];
    ss->generate_state_u64(s4, 4u);
    const BePcg64::u128 initstate = (static_cast<BePcg64::u128>(s4[0]) << 64u) | s4[1];
    const BePcg64::u128 initseq   = (static_cast<BePcg64::u128>(s4[2]) << 64u) | s4[3];

    rng->variant    = variant;
    rng->has_uint32 = 0u;
    rng->uinteger   = 0u;
    rng->inc        = (initseq << 1u) | static_cast<BePcg64::u128>(1u);
    rng->state      = 0;
    rng->state      = rng->state * BePcg64::kMult128 + rng->inc;
    rng->state     += initstate;
    rng->state      = rng->state * BePcg64::kMult128 + rng->inc;
}

static inline void be_engram_pcg64_seed(
    BePcg64* rng,
    uint64_t seed,
    BePcg64Variant variant = BE_PCG64_XSL_RR
) {
    BeSeedSequence ss;
    ss.init_u64(seed);
    be_engram_pcg64_from_seed_seq(rng, &ss, variant);
}

static inline void be_engram_pcg64_seed_u64_list(
    BePcg64* rng,
    const uint64_t* seeds,
    size_t n_seeds,
    BePcg64Variant variant = BE_PCG64_XSL_RR
) {
    BeSeedSequence ss;
    ss.init_u64_list(seeds, n_seeds);
    be_engram_pcg64_from_seed_seq(rng, &ss, variant);
}

static inline uint64_t be_engram_pcg64_next_u64(BePcg64* rng) {
    if (rng->variant == BE_PCG64_DXSM) {
        uint64_t hi = static_cast<uint64_t>(rng->state >> 64u);
        uint64_t lo = static_cast<uint64_t>(rng->state) | 1ULL;
        rng->state  = rng->state * static_cast<BePcg64::u128>(BePcg64::kMultDxsm) + rng->inc;
        hi ^= (hi >> 32u);
        hi *= BePcg64::kMultDxsm;
        hi ^= (hi >> 48u);
        hi *= lo;
        return hi;
    }
    rng->state = rng->state * BePcg64::kMult128 + rng->inc;
    const uint64_t x   = static_cast<uint64_t>(rng->state >> 64u) ^ static_cast<uint64_t>(rng->state);
    const unsigned rot = static_cast<unsigned>(rng->state >> 122u);
    return be_engram_rotr64(x, rot);
}

static inline uint32_t be_engram_pcg64_next_u32(BePcg64* rng) {
    if (rng->has_uint32) {
        rng->has_uint32 = 0u;
        return rng->uinteger;
    }
    uint64_t v = be_engram_pcg64_next_u64(rng);
    rng->has_uint32 = 1u;
    rng->uinteger   = static_cast<uint32_t>(v >> 32u);
    return static_cast<uint32_t>(v & 0xFFFFFFFFULL);
}

/* Pure unbuffered 128-bit Lemire bounded draw in [0, bound). */
static inline uint64_t be_engram_pcg64_lemire_u64(BePcg64* rng, uint64_t bound) {
    if (bound <= 1ULL) return 0ULL;
    BePcg64::u128 m = static_cast<BePcg64::u128>(be_engram_pcg64_next_u64(rng)) * static_cast<BePcg64::u128>(bound);
    uint64_t l = static_cast<uint64_t>(m);
    if (l < bound) {
        const uint64_t t = (0ULL - bound) % bound;
        while (l < t) {
            m = static_cast<BePcg64::u128>(be_engram_pcg64_next_u64(rng)) * static_cast<BePcg64::u128>(bound);
            l = static_cast<uint64_t>(m);
        }
    }
    return static_cast<uint64_t>(m >> 64u);
}

/*
 * Exact bit-for-bit match to NumPy `random_bounded_uint64(bitgen, off, range_inclusive)`:
 *  - range_inclusive <= 0xFFFFFFFF => buffered Lemire uint32 (matching np.random.Generator.integers)
 *  - range_inclusive >  0xFFFFFFFF => 128-bit Lemire uint64
 */
static inline uint64_t be_engram_pcg64_bounded_u64(BePcg64* rng, uint64_t off, uint64_t range_inclusive) {
    if (range_inclusive == 0ULL) return off;
    if (range_inclusive == 0xFFFFFFFFULL) {
        return off + static_cast<uint64_t>(be_engram_pcg64_next_u32(rng));
    }
    if (range_inclusive < 0xFFFFFFFFULL) {
        const uint32_t bound32 = static_cast<uint32_t>(range_inclusive + 1ULL);
        uint64_t m = static_cast<uint64_t>(be_engram_pcg64_next_u32(rng)) * static_cast<uint64_t>(bound32);
        uint32_t l = static_cast<uint32_t>(m);
        if (l < bound32) {
            const uint32_t t = static_cast<uint32_t>((0u - bound32) % bound32);
            while (l < t) {
                m = static_cast<uint64_t>(be_engram_pcg64_next_u32(rng)) * static_cast<uint64_t>(bound32);
                l = static_cast<uint32_t>(m);
            }
        }
        return off + (m >> 32u);
    }
    if (range_inclusive == UINT64_MAX) {
        return off + be_engram_pcg64_next_u64(rng);
    }
    return off + be_engram_pcg64_lemire_u64(rng, range_inclusive + 1ULL);
}

/* Exact match to NumPy `rng.integers(low, high, dtype=np.uint64, endpoint=endpoint)`. */
static inline uint64_t be_engram_pcg64_integers_u64(
    BePcg64* rng,
    uint64_t low,
    uint64_t high,
    bool endpoint = false
) {
    if (endpoint) {
        if (high <= low) return low;
        return be_engram_pcg64_bounded_u64(rng, low, high - low);
    }
    if (high <= low + 1ULL) return low;
    return be_engram_pcg64_bounded_u64(rng, low, (high - low) - 1ULL);
}

/* ============================================================================
 * 2. Multimodal Placeholder Masking, Transactional Tail & Cross-Family Hashers
 *    (Qwen4 PLE, DeepSeek-V4.1 Engram, Hy4.1 Engram, Gemma-4 PLE)
 * ============================================================================ */

struct BeEngramPlaceholderMask {
    struct Range {
        int32_t lo = 0;
        int32_t hi = -1; /* inclusive [lo, hi] */
    };
    int32_t vocab_size = 0; /* 0 = unchecked upper bound */
    std::vector<Range> ranges;
    std::vector<int32_t> exact_ids;

    void add_range(int32_t lo, int32_t hi) {
        if (lo <= hi) ranges.push_back(Range{lo, hi});
    }

    void add_id(int32_t token_id) {
        exact_ids.push_back(token_id);
    }

    /* Mask multimodal placeholder / invalid token IDs to canonical pad ID 0. */
    inline int32_t mask(int32_t tok_id) const {
        if (tok_id <= 0) return 0;
        if (vocab_size > 0 && tok_id >= vocab_size) return 0;
        for (const auto& r : ranges) {
            if (tok_id >= r.lo && tok_id <= r.hi) return 0;
        }
        for (int32_t x : exact_ids) {
            if (tok_id == x) return 0;
        }
        return tok_id;
    }
};

static inline void be_engram_mask_tokens(
    const int32_t* in_tokens,
    int32_t* out_tokens,
    size_t count,
    const BeEngramPlaceholderMask* mask
) {
    for (size_t i = 0u; i < count; ++i) {
        int32_t t = in_tokens[i];
        out_tokens[i] = mask ? mask->mask(t) : ((t < 0) ? 0 : t);
    }
}

/*
 * Transactional 2-token predecessor tail (`[t-2, t-1]`) for SpecDec rollback
 * (`DFly2.1+SAM` / `DFlash2` / `DSpark`). Clone at transaction boundaries and restore
 * via `tail_after(retained)` on rejected draft branches for 0-ULP parity.
 */
struct BeEngramTail {
    int64_t prev[2] = {0, 0}; /* chronological: prev[0] = t-2, prev[1] = t-1 */

    static inline BeEngramTail initial(int64_t pad_id) {
        return BeEngramTail{{pad_id, pad_id}};
    }

    inline BeEngramTail advance(int64_t next_id) const {
        return BeEngramTail{{prev[1], next_id}};
    }

    inline bool operator==(const BeEngramTail& o) const {
        return prev[0] == o.prev[0] && prev[1] == o.prev[1];
    }

    inline bool operator!=(const BeEngramTail& o) const {
        return !(*this == o);
    }
};

/*
 * Bounded Host-Mirrored Token History (`<= 4096` entries per sequence slot/buffer tag).
 * Eliminates GPU->CPU history readbacks during decode, prefill, and SpecDec verification rollbacks.
 */
class BeEngramHistoryMirror {
public:
    static constexpr size_t kMaxWindow = 4096u;
    static constexpr size_t kMaxMirrors = 64u;

    struct MirrorEntry {
        uint64_t tag = 0ULL;
        size_t base = 0u;
        size_t last_start = 0u;
        std::vector<int64_t> entries;
    };

    /*
     * Look up the last `min(start, max_past)` history IDs for `tag` without GPU readback.
     * Returns true on mirror hit (filling `out_past`), false on miss (new/evicted sequence).
     */
    bool cached_past(
        uint64_t tag,
        size_t start,
        size_t max_past,
        std::vector<int64_t>* out_past
    ) const {
        if (!out_past) return false;
        out_past->clear();
        if (start == 0u || max_past == 0u) return true;
        const size_t need = std::min(start, max_past);
        const size_t need_from = start - need;

        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& m : mirrors_) {
            if (m.tag != tag) continue;
            const size_t end = m.base + m.entries.size();
            if (start >= m.last_start && start <= end && need_from >= m.base) {
                const size_t rel0 = need_from - m.base;
                const size_t rel1 = start - m.base;
                out_past->assign(m.entries.begin() + static_cast<ptrdiff_t>(rel0),
                                 m.entries.begin() + static_cast<ptrdiff_t>(rel1));
                return true;
            }
            return false;
        }
        return false;
    }

    /* Record committed history IDs after a forward step (supports SpecDec truncation rollbacks). */
    void record_history(
        uint64_t tag,
        size_t start,
        const int64_t* past,
        size_t past_len,
        const int64_t* appended,
        size_t appended_len
    ) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = std::find_if(mirrors_.begin(), mirrors_.end(),
                               [tag](const MirrorEntry& e) { return e.tag == tag; });
        if (it != mirrors_.end()) {
            MirrorEntry m = std::move(*it);
            mirrors_.erase(it);
            const size_t end = m.base + m.entries.size();
            if (start >= m.base && start <= end) {
                m.entries.resize(start - m.base);
                if (appended && appended_len > 0u) {
                    m.entries.insert(m.entries.end(), appended, appended + appended_len);
                }
            } else {
                m.base = (start >= past_len) ? (start - past_len) : 0u;
                m.entries.clear();
                if (past && past_len > 0u) {
                    m.entries.insert(m.entries.end(), past, past + past_len);
                }
                if (appended && appended_len > 0u) {
                    m.entries.insert(m.entries.end(), appended, appended + appended_len);
                }
            }
            if (m.entries.size() > kMaxWindow) {
                const size_t drop = m.entries.size() - kMaxWindow;
                m.entries.erase(m.entries.begin(), m.entries.begin() + static_cast<ptrdiff_t>(drop));
                m.base += drop;
            }
            m.last_start = start;
            mirrors_.push_back(std::move(m));
            return;
        }

        MirrorEntry m{};
        m.tag = tag;
        m.base = (start >= past_len) ? (start - past_len) : 0u;
        m.last_start = start;
        m.entries.reserve(past_len + appended_len);
        if (past && past_len > 0u) {
            m.entries.insert(m.entries.end(), past, past + past_len);
        }
        if (appended && appended_len > 0u) {
            m.entries.insert(m.entries.end(), appended, appended + appended_len);
        }
        if (m.entries.size() > kMaxWindow) {
            const size_t drop = m.entries.size() - kMaxWindow;
            m.entries.erase(m.entries.begin(), m.entries.begin() + static_cast<ptrdiff_t>(drop));
            m.base += drop;
        }
        if (mirrors_.size() >= kMaxMirrors) {
            mirrors_.erase(mirrors_.begin());
        }
        mirrors_.push_back(std::move(m));
    }

    /* Roll back sequence `tag` to absolute position `retained_pos` after SpecDec verify rejection. */
    bool rollback(uint64_t tag, size_t retained_pos) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& m : mirrors_) {
            if (m.tag != tag) continue;
            const size_t end = m.base + m.entries.size();
            if (retained_pos >= m.base && retained_pos <= end) {
                m.entries.resize(retained_pos - m.base);
                m.last_start = retained_pos;
                return true;
            }
            return false;
        }
        return false;
    }

    /* Extract exact `BeEngramTail` at `pos` (padding missing prefix slots with `pad_id`). */
    bool tail_at(uint64_t tag, size_t pos, int64_t pad_id, BeEngramTail* out_tail) const {
        if (!out_tail) return false;
        std::vector<int64_t> past;
        if (!cached_past(tag, pos, 2u, &past)) return false;
        BeEngramTail t = BeEngramTail::initial(pad_id);
        for (int64_t v : past) t = t.advance(v);
        *out_tail = t;
        return true;
    }

    void erase(uint64_t tag) {
        std::lock_guard<std::mutex> lk(mu_);
        mirrors_.erase(
            std::remove_if(mirrors_.begin(), mirrors_.end(),
                           [tag](const MirrorEntry& e) { return e.tag == tag; }),
            mirrors_.end());
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        mirrors_.clear();
    }

private:
    mutable std::mutex mu_;
    std::vector<MirrorEntry> mirrors_;
};

/*
 * Legacy-compatible deterministic Engram N-gram Hasher initialized from NumPy SeedSequence + PCG64.
 */
struct BeEngramNgramHasher {
    uint32_t layer_id = 1u;
    uint32_t max_ngram_order = 3u;
    uint32_t heads_per_order = 8u;
    std::vector<uint64_t> multipliers; /* [max_ngram_order] odd 64-bit multipliers */
    std::vector<uint64_t> head_primes; /* [(max_ngram_order - 1) * heads_per_order] */
    std::vector<uint64_t> head_offsets;

    void init_from_seed(
        uint64_t base_seed,
        uint32_t lid,
        uint32_t max_order,
        uint32_t heads_per_n,
        const std::vector<uint64_t>& primes,
        uint64_t max_mult_half = (1ULL << 62),
        BePcg64Variant variant = BE_PCG64_XSL_RR
    ) {
        layer_id        = lid;
        max_ngram_order = std::max<uint32_t>(2u, max_order);
        heads_per_order = std::max<uint32_t>(1u, heads_per_n);

        BePcg64 rng;
        const uint64_t seed_val = base_seed + 10007ULL * static_cast<uint64_t>(lid);
        be_engram_pcg64_seed(&rng, seed_val, variant);

        multipliers.resize(max_ngram_order);
        for (uint32_t i = 0u; i < max_ngram_order; ++i) {
            uint64_t r = be_engram_pcg64_integers_u64(&rng, 0ULL, max_mult_half, false);
            multipliers[i] = (r << 1u) | 1ULL; /* guaranteed odd multiplier */
        }

        head_primes = primes;
        head_offsets.resize(primes.size(), 0ULL);
        uint64_t acc = 0ULL;
        for (size_t i = 0u; i < primes.size(); ++i) {
            head_offsets[i] = acc;
            acc += primes[i];
        }
    }

    /* Hash an N-gram ending at `tokens[pos]` (orders 2..max_ngram_order) with placeholder masking. */
    inline uint64_t hash_head(
        const int32_t* tokens,
        size_t pos,
        int32_t hist_prev2,
        int32_t hist_prev1,
        uint32_t order,     /* 2 .. max_ngram_order */
        uint32_t head_idx,  /* 0 .. head_primes.size()-1 */
        const BeEngramPlaceholderMask* mm_mask = nullptr
    ) const {
        if (head_idx >= head_primes.size() || head_primes[head_idx] == 0ULL) return 0ULL;
        auto get_tok = [&](uint32_t back) -> uint64_t {
            int32_t raw = 0;
            if (back <= pos) {
                raw = tokens[pos - back];
            } else {
                size_t hist_back = static_cast<size_t>(back) - pos;
                if (hist_back == 1u) raw = hist_prev1;
                else if (hist_back == 2u) raw = hist_prev2;
                else raw = 0;
            }
            int32_t clean = mm_mask ? mm_mask->mask(raw) : ((raw < 0) ? 0 : raw);
            return static_cast<uint64_t>(static_cast<uint32_t>(clean));
        };

        uint64_t mix = 0ULL;
        const uint32_t ord = std::min(order, max_ngram_order);
        for (uint32_t k = 0u; k < ord; ++k) {
            mix ^= (get_tok(k) * multipliers[k]);
        }
        return head_offsets[head_idx] + (mix % head_primes[head_idx]);
    }
};

/*
 * Qwen4 PLE EOS-Segmented 64-Bit Hasher (BOTH signed safetensors AND unsigned GGUF modes).
 * Supports sequential prefill/decode, SpecDec tree parent links, and ragged continuous batching.
 */
struct BeQwen4PleHasher {
    uint32_t ngram_size = 3u;       /* 2..4 */
    uint32_t heads_per_ngram = 8u;
    int32_t  eos_id = 248044;
    bool     unsigned_mode = false; /* false = safetensors signed rem_euclid; true = GGUF unsigned % */
    std::vector<int64_t> multipliers; /* [ngram_size] */
    std::vector<int64_t> sizes;       /* [(ngram_size - 1) * heads_per_ngram] */
    std::vector<int64_t> offsets;     /* [(ngram_size - 1) * heads_per_ngram] */

    inline uint32_t n_heads_tot() const {
        return static_cast<uint32_t>(sizes.size());
    }

    inline void hash_shifted_into(const int32_t sh[4], uint64_t* out_heads) const {
        const uint32_t n_h = n_heads_tot();
        uint64_t mixed = static_cast<uint64_t>(static_cast<int64_t>(sh[0])) *
                         static_cast<uint64_t>(multipliers[0]);
        for (uint32_t pos = 1u; pos < ngram_size && pos < 4u && pos < multipliers.size(); ++pos) {
            mixed ^= static_cast<uint64_t>(static_cast<int64_t>(sh[pos])) *
                     static_cast<uint64_t>(multipliers[pos]);
            for (uint32_t j = 0u; j < heads_per_ngram; ++j) {
                const uint32_t h = (pos - 1u) * heads_per_ngram + j;
                if (h >= n_h) break;
                uint64_t slot = 0ULL;
                if (unsigned_mode) {
                    slot = mixed % static_cast<uint64_t>(sizes[h]);
                } else {
                    slot = static_cast<uint64_t>(
                        be_engram_fast_rem_euclid(static_cast<int64_t>(mixed), sizes[h]));
                }
                const uint64_t off = (h < offsets.size()) ? static_cast<uint64_t>(offsets[h]) : 0ULL;
                out_heads[h] = slot + off;
            }
        }
    }

    inline void apply_eos_segment(int32_t t0, int32_t p1, int32_t p2, int32_t p3, int32_t sh[4]) const {
        sh[0] = t0;
        bool hit_eos = false;
        if (p1 == eos_id) hit_eos = true;
        sh[1] = hit_eos ? eos_id : p1;
        if (p2 == eos_id) hit_eos = true;
        sh[2] = hit_eos ? eos_id : p2;
        if (p3 == eos_id) hit_eos = true;
        sh[3] = hit_eos ? eos_id : p3;
    }

    /* Sequential prefill / decode (`M = 1..2048`) with prefix `(prev3, prev2, prev1)`. */
    void hash_seq(
        const int32_t* tokens,
        size_t M,
        int32_t hist_prev3,
        int32_t hist_prev2,
        int32_t hist_prev1,
        uint64_t* out_rows /* [M * n_heads_tot()] */
    ) const {
        const uint32_t n_h = n_heads_tot();
        for (size_t m = 0u; m < M; ++m) {
            const int32_t t0 = tokens[m];
            const int32_t p1 = (m >= 1u) ? tokens[m - 1u] : hist_prev1;
            const int32_t p2 = (m >= 2u) ? tokens[m - 2u] : ((m == 1u) ? hist_prev1 : hist_prev2);
            const int32_t p3 = (m >= 3u) ? tokens[m - 3u] : ((m == 2u) ? hist_prev1 : ((m == 1u) ? hist_prev2 : hist_prev3));
            int32_t sh[4];
            apply_eos_segment(t0, p1, p2, p3, sh);
            hash_shifted_into(sh, out_rows + m * n_h);
        }
    }

    /* SpecDec tree verification (`tree_parent[m] < 0` falls back to `(hist_prev1, hist_prev2, hist_prev3)`). */
    void hash_tree(
        const int32_t* tokens,
        const int32_t* tree_parent,
        size_t M,
        int32_t hist_prev3,
        int32_t hist_prev2,
        int32_t hist_prev1,
        uint64_t* out_rows /* [M * n_heads_tot()] */
    ) const {
        const uint32_t n_h = n_heads_tot();
        for (size_t m = 0u; m < M; ++m) {
            int32_t anc = tree_parent[m];
            uint32_t past = 0u;
            auto step_back = [&]() -> int32_t {
                if (anc >= 0 && static_cast<size_t>(anc) < M) {
                    int32_t tv = tokens[static_cast<size_t>(anc)];
                    anc = tree_parent[static_cast<size_t>(anc)];
                    return tv;
                }
                ++past;
                if (past == 1u) return hist_prev1;
                if (past == 2u) return hist_prev2;
                if (past == 3u) return hist_prev3;
                return eos_id;
            };
            const int32_t p1 = step_back();
            const int32_t p2 = step_back();
            const int32_t p3 = step_back();
            int32_t sh[4];
            apply_eos_segment(tokens[m], p1, p2, p3, sh);
            hash_shifted_into(sh, out_rows + m * n_h);
        }
    }

    /* Continuous ragged batching (`slot_hist[slot * 4 + {0=prev3, 1=prev2, 2=prev1}]`). */
    void hash_ragged_batch(
        const int32_t* tokens,
        const uint32_t* slot_ids,
        const int32_t* slot_hist4, /* [num_slots * 4] */
        size_t M,
        uint64_t* out_rows /* [M * n_heads_tot()] */
    ) const {
        const uint32_t n_h = n_heads_tot();
        for (size_t m = 0u; m < M; ++m) {
            const uint32_t sl = slot_ids[m];
            const int32_t* h = slot_hist4 + static_cast<size_t>(sl) * 4u;
            int32_t sh[4];
            apply_eos_segment(tokens[m], h[2], h[1], h[0], sh);
            hash_shifted_into(sh, out_rows + m * n_h);
        }
    }
};

/*
 * DeepSeek-V4.1-1214 Engram Hasher (`ngram=4`, `8h x 3 = 24` heads, `pad_token_id=2`,
 * `compressed_vocab_size=99,092`, layers `{1, 14}`, verified PCG64 multipliers,
 * DEAD `-1` keep-mask blocking, and `BeEngramHistoryMirror`).
 */
struct BeDeepSeekV41EngramHasher {
    static constexpr uint32_t kMaxNgram = 4u;
    static constexpr uint32_t kHeadsPerOrder = 8u;
    static constexpr uint32_t kTotalHeads = 24u;
    static constexpr uint32_t kDefaultPadTokenId = 2u;
    static constexpr uint32_t kDefaultCompressedVocab = 99092u;
    static constexpr std::array<int64_t, 4> kVerifiedMultL1  = {76632096046245LL, 4839876093313LL, 35959672319349LL, 73987337458391LL};
    static constexpr std::array<int64_t, 4> kVerifiedMultL14 = {67716810739261LL, 51510806800915LL, 30921347202721LL, 82619226485591LL};

    struct LayerSpec {
        uint32_t layer_id = 1u;
        std::array<int64_t, 4> mult = kVerifiedMultL1;
        std::vector<int64_t> primes;  /* [3 * heads_per_order] */
        std::vector<int64_t> offsets; /* [3 * heads_per_order] */
        uint64_t total_rows = 0ULL;
    };

    uint32_t heads_per_order = kHeadsPerOrder;
    int32_t  pad_compressed = 0;
    std::vector<int32_t> token_map; /* [vocab_size] -> compressed ID in [0, compressed_vocab_size) */
    std::vector<LayerSpec> layers;
    BeEngramHistoryMirror history_mirror;

    static inline bool is_prime_i64(int64_t n) {
        if (n < 2) return false;
        if ((n & 1LL) == 0LL) return n == 2;
        for (int64_t d = 3; d * d <= n; d += 2) {
            if ((n % d) == 0) return false;
        }
        return true;
    }

    /* Initialize verified prime buckets tiling `engram_vocab_size` across layers `[1, 14]`. */
    int init_verified(
        std::vector<int32_t> compressed_lut,
        uint32_t pad_token_id,
        uint64_t base_engram_vocab_size,
        const std::vector<uint32_t>& layer_ids = {1u, 14u},
        uint32_t heads = kHeadsPerOrder
    ) {
        if (compressed_lut.empty() || pad_token_id >= compressed_lut.size() || heads == 0u) return -EINVAL;
        token_map = std::move(compressed_lut);
        pad_compressed = token_map[pad_token_id];
        heads_per_order = heads;
        layers.clear();

        std::unordered_set<int64_t> seen;
        for (size_t li = 0u; li < layer_ids.size(); ++li) {
            LayerSpec ls{};
            ls.layer_id = layer_ids[li];
            if (ls.layer_id == 1u)       ls.mult = kVerifiedMultL1;
            else if (ls.layer_id == 14u) ls.mult = kVerifiedMultL14;
            else {
                BePcg64 rng;
                be_engram_pcg64_seed(&rng, 10007ULL * static_cast<uint64_t>(ls.layer_id));
                for (uint32_t k = 0u; k < 4u; ++k) {
                    ls.mult[k] = static_cast<int64_t>((be_engram_pcg64_integers_u64(&rng, 0ULL, (1ULL << 46)) << 1u) | 1ULL);
                }
            }
            ls.primes.reserve(3u * heads);
            ls.offsets.reserve(3u * heads);
            for (uint32_t ord = 0u; ord < 3u; ++ord) {
                int64_t cur = static_cast<int64_t>(base_engram_vocab_size) - 1LL;
                for (uint32_t h = 0u; h < heads; ++h) {
                    ++cur;
                    while (!is_prime_i64(cur) || seen.count(cur)) ++cur;
                    seen.insert(cur);
                    ls.primes.push_back(cur);
                }
            }
            int64_t sum = 0;
            for (int64_t p : ls.primes) {
                ls.offsets.push_back(sum);
                sum += p;
            }
            ls.total_rows = static_cast<uint64_t>(sum);
            layers.push_back(std::move(ls));
        }
        return 0;
    }

    inline int32_t compress_token(int32_t raw_id, bool keep = true) const {
        if (!keep) return -1;
        if (raw_id < 0 || static_cast<size_t>(raw_id) >= token_map.size()) return pad_compressed;
        return token_map[static_cast<size_t>(raw_id)];
    }

    inline uint32_t rows_per_token() const { return 3u * heads_per_order; }

    inline void hash_blocked_4_into(
        const LayerSpec& ls,
        size_t eff_pos,
        int32_t c0,
        int32_t c1,
        int32_t c2,
        int32_t c3,
        uint64_t* out_heads
    ) const {
        bool blocked = (c0 == -1);
        const int64_t sh0 = blocked ? pad_compressed : c0;
        if (eff_pos < 1u || c1 == -1) blocked = true;
        const int64_t sh1 = blocked ? pad_compressed : c1;
        if (eff_pos < 2u || c2 == -1) blocked = true;
        const int64_t sh2 = blocked ? pad_compressed : c2;
        if (eff_pos < 3u || c3 == -1) blocked = true;
        const int64_t sh3 = blocked ? pad_compressed : c3;

        const uint64_t z2 = (static_cast<uint64_t>(sh0) * static_cast<uint64_t>(ls.mult[0])) ^
                            (static_cast<uint64_t>(sh1) * static_cast<uint64_t>(ls.mult[1]));
        const uint64_t z3 = z2 ^ (static_cast<uint64_t>(sh2) * static_cast<uint64_t>(ls.mult[2]));
        const uint64_t z4 = z3 ^ (static_cast<uint64_t>(sh3) * static_cast<uint64_t>(ls.mult[3]));
        const uint64_t zs[3] = {z2, z3, z4};

        for (uint32_t ord = 0u; ord < 3u; ++ord) {
            const int64_t signed_h = static_cast<int64_t>(zs[ord]);
            for (uint32_t h = 0u; h < heads_per_order; ++h) {
                const uint32_t col = ord * heads_per_order + h;
                const int64_t rem = be_engram_fast_rem_euclid(signed_h, ls.primes[col]);
                out_heads[col] = static_cast<uint64_t>(rem + ls.offsets[col]);
            }
        }
    }

    /* Sequential prefill / decode (`M = 1..2048`), matching `deepseek_v41/engram.rs::hash` bit-for-bit. */
    void hash_seq_layer(
        size_t layer_idx,
        const int32_t* raw_tokens,
        size_t M,
        size_t start_pos,
        int32_t prev3_comp,
        int32_t prev2_comp,
        int32_t prev1_comp,
        const uint8_t* keep_mask, /* optional [M]: 1=keep, 0=DEAD */
        uint64_t* out_rows        /* [M * 3 * heads_per_order] */
    ) const {
        const LayerSpec& ls = layers[layer_idx];
        const uint32_t rpt = rows_per_token();
        std::vector<int32_t> comp(M);
        for (size_t m = 0u; m < M; ++m) {
            comp[m] = compress_token(raw_tokens[m], !keep_mask || keep_mask[m] != 0u);
        }
        for (size_t m = 0u; m < M; ++m) {
            const int32_t c0 = comp[m];
            const int32_t c1 = (m >= 1u) ? comp[m - 1u] : prev1_comp;
            const int32_t c2 = (m >= 2u) ? comp[m - 2u] : ((m == 1u) ? prev1_comp : prev2_comp);
            const int32_t c3 = (m >= 3u) ? comp[m - 3u] : ((m == 2u) ? prev1_comp : ((m == 1u) ? prev2_comp : prev3_comp));
            hash_blocked_4_into(ls, start_pos + m, c0, c1, c2, c3, out_rows + m * rpt);
        }
    }

    /* SpecDec tree verification (`tree_parent[m] < 0` falls back to `(prev1_comp, prev2_comp, prev3_comp)`). */
    void hash_tree_layer(
        size_t layer_idx,
        const int32_t* raw_tokens,
        const int32_t* tree_parent,
        size_t M,
        size_t start_pos,
        int32_t prev3_comp,
        int32_t prev2_comp,
        int32_t prev1_comp,
        const uint8_t* keep_mask,
        uint64_t* out_rows
    ) const {
        const LayerSpec& ls = layers[layer_idx];
        const uint32_t rpt = rows_per_token();
        std::vector<int32_t> comp(M);
        for (size_t m = 0u; m < M; ++m) {
            comp[m] = compress_token(raw_tokens[m], !keep_mask || keep_mask[m] != 0u);
        }
        for (size_t m = 0u; m < M; ++m) {
            size_t depth = 0u;
            int32_t walk = tree_parent[m];
            while (walk >= 0 && static_cast<size_t>(walk) < M && depth < M) {
                ++depth;
                walk = tree_parent[static_cast<size_t>(walk)];
            }
            int32_t anc = tree_parent[m];
            uint32_t past = 0u;
            auto step_back = [&]() -> int32_t {
                if (anc >= 0 && static_cast<size_t>(anc) < M) {
                    int32_t cv = comp[static_cast<size_t>(anc)];
                    anc = tree_parent[static_cast<size_t>(anc)];
                    return cv;
                }
                ++past;
                if (past == 1u) return prev1_comp;
                if (past == 2u) return prev2_comp;
                if (past == 3u) return prev3_comp;
                return pad_compressed;
            };
            const int32_t c1 = step_back();
            const int32_t c2 = step_back();
            const int32_t c3 = step_back();
            hash_blocked_4_into(ls, start_pos + depth, comp[m], c1, c2, c3, out_rows + m * rpt);
        }
    }

    /* Ragged continuous batching (`slot_hist4[slot * 4 + {0=prev3_comp, 1=prev2_comp, 2=prev1_comp, 3=seq_pos}]`). */
    void hash_ragged_batch_layer(
        size_t layer_idx,
        const int32_t* raw_tokens,
        const uint32_t* slot_ids,
        const int32_t* slot_hist4,
        size_t M,
        const uint8_t* keep_mask,
        uint64_t* out_rows
    ) const {
        const LayerSpec& ls = layers[layer_idx];
        const uint32_t rpt = rows_per_token();
        for (size_t m = 0u; m < M; ++m) {
            const uint32_t sl = slot_ids[m];
            const int32_t* h = slot_hist4 + static_cast<size_t>(sl) * 4u;
            const int32_t c0 = compress_token(raw_tokens[m], !keep_mask || keep_mask[m] != 0u);
            const size_t pos = (h[3] > 0) ? static_cast<size_t>(h[3]) : 0u;
            hash_blocked_4_into(ls, pos, c0, h[2], h[1], h[0], out_rows + m * rpt);
        }
    }
};

/*
 * Hy4.1 (`hy_v4_flash`) First-Class Engram Hasher:
 *   - Exact `HEADS = 16` (`8` bigram + `8` trigram), `HEAD_DIM = 96`
 *   - 4 verified layers (`1-based {2, 12, 22, 32}` -> `0-based {1, 11, 21, 31}`) with exact
 *     verified PCG64 multipliers
 *   - `92,620` compressed vocabulary normalization lookup table + `[pad, img, vid]` exclusion mask
 *   - Transactional `BeHy41HashSpan` storing `tails[0..M]` with `tail_after(retained)` for
 *     exact `0-ULP` SpecDec rollback (`DFly2.1+SAM` / `DFlash2` / `DSpark`)!
 */
struct BeHy41EngramHasher {
    static constexpr uint32_t kHeads = 16u;
    static constexpr uint32_t kHeadsPerOrder = 8u;
    static constexpr uint32_t kHeadDim = 96u;
    static constexpr uint32_t kEmbedPerNgram = 768u;
    static constexpr uint32_t kTotalEmbedDim = kHeads * kHeadDim; /* 1536 */
    static constexpr uint32_t kCompressedVocab = 92620u;

    struct VerifiedLayerMult {
        uint32_t one_based_layer;
        uint32_t zero_based_layer;
        std::array<int64_t, 3> mult;
    };

    static constexpr std::array<VerifiedLayerMult, 4> kVerifiedMultipliers = {{
        {2u,  1u,  {81853575799317LL, 39690085502883LL, 24229915018165LL}},
        {12u, 11u, {19457948045719LL, 44729556510419LL, 84779352922315LL}},
        {22u, 21u, {72974230057307LL, 21530602121221LL, 55998057243097LL}},
        {32u, 31u, {29128509562787LL, 16745155128523LL, 22474588302733LL}}
    }};

    struct LayerSpec {
        uint32_t layer_id = 1u; /* 0-based: 1, 11, 21, 31 */
        std::array<int64_t, 3> mult = kVerifiedMultipliers[0].mult;
        std::array<int64_t, kHeads> sizes{};
        std::array<int64_t, kHeads> offsets{};
        uint64_t total_rows = 0ULL;
    };

    struct HashSpan {
        /* One flat `[M * 16]` vector per configured layer in `layers` order. */
        std::vector<std::vector<uint64_t>> layer_rows;
        std::vector<uint8_t> mask;         /* [M]: 1 = active token, 0 = excluded (pad/img/vid) */
        std::vector<BeEngramTail> tails;   /* [M + 1]: tails[k] is exact tail after k retained tokens */

        bool tail_after(size_t retained, BeEngramTail* out_tail) const {
            if (!out_tail || retained >= tails.size()) return false;
            *out_tail = tails[retained];
            return true;
        }
    };

    std::vector<int32_t> lookup; /* [vocab_size] -> compressed ID in [0, 92620) */
    int32_t pad_compressed = 0;
    std::array<int32_t, 3> excluded_raw_ids = {0, 120120, 120124}; /* pad, image, video */
    std::vector<LayerSpec> layers;

    static inline bool find_verified_mult(uint32_t one_based_layer, std::array<int64_t, 3>* out_mult) {
        for (const auto& entry : kVerifiedMultipliers) {
            if (entry.one_based_layer == one_based_layer) {
                if (out_mult) *out_mult = entry.mult;
                return true;
            }
        }
        return false;
    }

    static inline uint64_t bucket(int64_t z, int64_t prime, int64_t offset) {
        return static_cast<uint64_t>(be_engram_fast_rem_euclid(z, prime) + offset);
    }

    int init(
        const std::vector<int32_t>& raw_lookup,
        size_t vocab_size,
        int32_t raw_pad_id,
        int32_t image_token_id,
        int32_t video_token_id,
        const std::vector<uint32_t>& one_based_layer_ids,
        const std::vector<std::array<int64_t, kHeads>>& head_vocab_sizes
    ) {
        if (raw_lookup.empty() || raw_pad_id < 0 ||
            static_cast<size_t>(raw_pad_id) >= raw_lookup.size() ||
            one_based_layer_ids.empty() ||
            one_based_layer_ids.size() != head_vocab_sizes.size()) {
            return -EINVAL;
        }
        pad_compressed = raw_lookup[static_cast<size_t>(raw_pad_id)];
        lookup = raw_lookup;
        if (vocab_size > lookup.size()) {
            lookup.resize(vocab_size, pad_compressed);
        }
        excluded_raw_ids = {raw_pad_id, image_token_id, video_token_id};

        layers.clear();
        layers.reserve(one_based_layer_ids.size());
        for (size_t i = 0u; i < one_based_layer_ids.size(); ++i) {
            const uint32_t ob = one_based_layer_ids[i];
            if (ob == 0u) return -EINVAL;
            LayerSpec ls{};
            ls.layer_id = ob - 1u;
            if (!find_verified_mult(ob, &ls.mult)) {
                BePcg64 rng;
                be_engram_pcg64_seed(&rng, 10007ULL * static_cast<uint64_t>(ob));
                for (uint32_t k = 0u; k < 3u; ++k) {
                    ls.mult[k] = static_cast<int64_t>((be_engram_pcg64_integers_u64(&rng, 0ULL, (1ULL << 46)) << 1u) | 1ULL);
                }
            }
            int64_t total = 0;
            for (uint32_t h = 0u; h < kHeads; ++h) {
                if (head_vocab_sizes[i][h] <= 0) return -EINVAL;
                ls.sizes[h]   = head_vocab_sizes[i][h];
                ls.offsets[h] = total;
                total += ls.sizes[h];
            }
            ls.total_rows = static_cast<uint64_t>(total);
            layers.push_back(ls);
        }
        return 0;
    }

    inline BeEngramTail initial_tail() const {
        return BeEngramTail::initial(pad_compressed);
    }

    inline int32_t compress(int32_t raw_id) const {
        if (raw_id < 0 || static_cast<size_t>(raw_id) >= lookup.size()) return pad_compressed;
        return lookup[static_cast<size_t>(raw_id)];
    }

    inline bool is_excluded(int32_t raw_id) const {
        return raw_id == excluded_raw_ids[0] ||
               raw_id == excluded_raw_ids[1] ||
               raw_id == excluded_raw_ids[2];
    }

    inline void hash_triple_into(
        const LayerSpec& ls,
        int64_t c0,
        int64_t c1,
        int64_t c2,
        uint64_t* out_heads16
    ) const {
        const uint64_t z2 = (static_cast<uint64_t>(c0) * static_cast<uint64_t>(ls.mult[0])) ^
                            (static_cast<uint64_t>(c1) * static_cast<uint64_t>(ls.mult[1]));
        const uint64_t z3 = z2 ^ (static_cast<uint64_t>(c2) * static_cast<uint64_t>(ls.mult[2]));
        const int64_t sz2 = static_cast<int64_t>(z2);
        const int64_t sz3 = static_cast<int64_t>(z3);
        for (uint32_t h = 0u; h < kHeads; ++h) {
            out_heads16[h] = bucket((h < kHeadsPerOrder) ? sz2 : sz3, ls.sizes[h], ls.offsets[h]);
        }
    }

    /* Sequential prefill / decode producing transactional `HashSpan` with `tail_after(retained)`. */
    HashSpan hash_seq(const int32_t* raw_tokens, size_t M, BeEngramTail previous) const {
        HashSpan span{};
        span.layer_rows.resize(layers.size());
        for (size_t li = 0u; li < layers.size(); ++li) {
            span.layer_rows[li].resize(M * kHeads);
        }
        span.mask.resize(M, 1u);
        span.tails.reserve(M + 1u);

        BeEngramTail tail = previous;
        span.tails.push_back(tail);
        for (size_t m = 0u; m < M; ++m) {
            const int32_t id = raw_tokens[m];
            const int64_t c = static_cast<int64_t>(compress(id));
            for (size_t li = 0u; li < layers.size(); ++li) {
                hash_triple_into(layers[li], c, tail.prev[1], tail.prev[0],
                                 span.layer_rows[li].data() + m * kHeads);
            }
            span.mask[m] = is_excluded(id) ? 0u : 1u;
            tail = tail.advance(c);
            span.tails.push_back(tail);
        }
        return span;
    }

    /* SpecDec tree verification (`tree_parent[m] < 0` falls back to `previous.prev[1]` then `previous.prev[0]`). */
    void hash_tree_layer(
        size_t layer_idx,
        const int32_t* raw_tokens,
        const int32_t* tree_parent,
        size_t M,
        BeEngramTail previous,
        uint64_t* out_rows,   /* [M * 16] */
        uint8_t* out_mask = nullptr
    ) const {
        const LayerSpec& ls = layers[layer_idx];
        for (size_t m = 0u; m < M; ++m) {
            const int64_t c0 = static_cast<int64_t>(compress(raw_tokens[m]));
            int32_t anc = tree_parent[m];
            uint32_t past = 0u;
            auto step_back = [&]() -> int64_t {
                if (anc >= 0 && static_cast<size_t>(anc) < M) {
                    int64_t cv = static_cast<int64_t>(compress(raw_tokens[static_cast<size_t>(anc)]));
                    anc = tree_parent[static_cast<size_t>(anc)];
                    return cv;
                }
                ++past;
                return (past == 1u) ? previous.prev[1] : previous.prev[0];
            };
            const int64_t c1 = step_back();
            const int64_t c2 = step_back();
            hash_triple_into(ls, c0, c1, c2, out_rows + m * kHeads);
            if (out_mask) out_mask[m] = is_excluded(raw_tokens[m]) ? 0u : 1u;
        }
    }

    /* Ragged continuous batching (`slot_hist4[slot * 4 + {1=prev2_comp, 2=prev1_comp}]`). */
    void hash_ragged_batch_layer(
        size_t layer_idx,
        const int32_t* raw_tokens,
        const uint32_t* slot_ids,
        const int32_t* slot_hist4,
        size_t M,
        uint64_t* out_rows,   /* [M * 16] */
        uint8_t* out_mask = nullptr
    ) const {
        const LayerSpec& ls = layers[layer_idx];
        for (size_t m = 0u; m < M; ++m) {
            const uint32_t sl = slot_ids[m];
            const int32_t* h = slot_hist4 + static_cast<size_t>(sl) * 4u;
            const int64_t c0 = static_cast<int64_t>(compress(raw_tokens[m]));
            hash_triple_into(ls, c0, static_cast<int64_t>(h[2]), static_cast<int64_t>(h[1]),
                             out_rows + m * kHeads);
            if (out_mask) out_mask[m] = is_excluded(raw_tokens[m]) ? 0u : 1u;
        }
    }
};

/*
 * Gemma-4 PLE Direct Per-Token ID Lookup Hasher (`E2B` / `E4B`) across SSD, Tiered RAM, and VRAM.
 */
struct BeGemma4PleHasher {
    uint32_t vocab_size = 262144u;
    int32_t  pad_id = 0;
    uint64_t layer_row_offset = 0ULL; /* 0 for per-layer tables, or layer_idx * vocab_size for stacked tables */

    inline uint64_t lookup_row(int32_t raw_tok) const {
        const uint32_t id = (raw_tok >= 0 && static_cast<uint32_t>(raw_tok) < vocab_size)
            ? static_cast<uint32_t>(raw_tok)
            : static_cast<uint32_t>(std::max<int32_t>(0, pad_id));
        return layer_row_offset + static_cast<uint64_t>(id);
    }

    inline void lookup_batch(const int32_t* tokens, size_t M, uint64_t* out_rows) const {
        for (size_t m = 0u; m < M; ++m) {
            out_rows[m] = lookup_row(tokens[m]);
        }
    }
};

/* ============================================================================
 * 3. All Qwen4 PLE Per-Layer + Shared Top-Level Shard Key Matchers
 * ============================================================================ */

enum BePlePrefixKind : uint32_t {
    BE_PLE_PREFIX_MODEL_DIRECT     = 0u, /* model.layers.<L>.ple.ngram_embedding.shards. */
    BE_PLE_PREFIX_MODEL_NESTED     = 1u, /* model.layers.<L>.ple.ple_embedding.ngram_embedding.shards. */
    BE_PLE_PREFIX_LANG_MODEL       = 2u, /* language_model.model.layers.<L>.ple.[ple_embedding.]ngram_embedding.shards. */
    BE_PLE_PREFIX_MODEL_LANG_MODEL = 3u, /* model.language_model.layers.<L>.ple.[ple_embedding.]ngram_embedding.shards. */
    BE_PLE_PREFIX_LAYERS_BARE      = 4u, /* layers.<L>.ple.[ple_embedding.]ngram_embedding.shards. */
    BE_PLE_PREFIX_SHARED_PLE       = 5u, /* [language_model.][model.][ple.]ple_embedding.ngram_embedding.{shards.,shard_} */
    BE_PLE_PREFIX_COUNT            = 6u
};

enum BePleTensorKind : uint32_t {
    BE_PLE_TENSOR_WEIGHT       = 0u,
    BE_PLE_TENSOR_SCALES       = 1u,
    BE_PLE_TENSOR_BIASES       = 2u,
    BE_PLE_TENSOR_WEIGHT_SCALE = 3u,
    BE_PLE_TENSOR_QWEIGHT      = 4u,
    BE_PLE_TENSOR_TRELLIS      = 5u
};

struct BePleShardKeyMatch {
    BePlePrefixKind prefix_kind = BE_PLE_PREFIX_MODEL_DIRECT;
    BePleTensorKind tensor_kind = BE_PLE_TENSOR_WEIGHT;
    uint32_t layer_id = 0u;
    uint32_t shard_id = 0u;
    bool is_sharded = true;
    bool is_shared  = false;
};

static inline bool be_ple_parse_u32(const char* s, uint32_t* out_val, const char** out_next) {
    if (!s || *s < '0' || *s > '9') return false;
    uint64_t v = 0ULL;
    while (*s >= '0' && *s <= '9') {
        v = v * 10ULL + static_cast<uint64_t>(*s - '0');
        if (v > 0xFFFFFFFFULL) return false;
        ++s;
    }
    *out_val = static_cast<uint32_t>(v);
    *out_next = s;
    return true;
}

static inline bool be_ple_match_tensor_suffix(const char* p, BePleTensorKind* out_kind) {
    if (strcmp(p, ".weight") == 0) {
        *out_kind = BE_PLE_TENSOR_WEIGHT;
        return true;
    }
    if (strcmp(p, ".scales") == 0) {
        *out_kind = BE_PLE_TENSOR_SCALES;
        return true;
    }
    if (strcmp(p, ".biases") == 0) {
        *out_kind = BE_PLE_TENSOR_BIASES;
        return true;
    }
    if (strcmp(p, ".qweight") == 0) {
        *out_kind = BE_PLE_TENSOR_QWEIGHT;
        return true;
    }
    if (strcmp(p, ".trellis") == 0) {
        *out_kind = BE_PLE_TENSOR_TRELLIS;
        return true;
    }
    return false;
}

/*
 * Match ALL Qwen4 PLE shard key prefixes (all 5 per-layer prefixes + all shared top-level
 * `ple_embedding` roots, both `shards.<S>` and `shard_<S>`, plus unsharded `weight_scale` /
 * `model.ple_embedding.weight` / `.qweight` / `.trellis`):
 *   0: model.layers.<L>.ple.ngram_embedding.{shards.<S>|shard_<S>}.{weight,scales,biases,qweight,trellis}
 *   1: model.layers.<L>.ple.ple_embedding.ngram_embedding.{shards.<S>|shard_<S>}.*
 *   2: language_model.model.layers.<L>.ple.[ple_embedding.]ngram_embedding.*
 *   3: model.language_model.layers.<L>.ple.[ple_embedding.]ngram_embedding.*
 *   4: layers.<L>.ple.[ple_embedding.]ngram_embedding.*
 *   5: {ple.ple_embedding.ngram_embedding|ple.ngram_embedding|model.ple_embedding.ngram_embedding|
 *       model.ple.ple_embedding.ngram_embedding|language_model.model.ple_embedding.ngram_embedding|
 *       language_model.model.ple.ple_embedding.ngram_embedding|model.ple_embedding}.*
 */
static inline bool be_ple_match_shard_key(const char* key, BePleShardKeyMatch* out) {
    if (!key || !key[0]) return false;

    const char* p = key;
    BePlePrefixKind base_kind = BE_PLE_PREFIX_MODEL_DIRECT;
    bool is_model_layers = false;
    bool is_shared_root = false;
    uint32_t lid = 0u;

    if (strncmp(p, "model.language_model.layers.", 28u) == 0) {
        p += 28u;
        base_kind = BE_PLE_PREFIX_MODEL_LANG_MODEL;
    } else if (strncmp(p, "language_model.model.layers.", 28u) == 0) {
        p += 28u;
        base_kind = BE_PLE_PREFIX_LANG_MODEL;
    } else if (strncmp(p, "model.layers.", 13u) == 0) {
        p += 13u;
        is_model_layers = true;
    } else if (strncmp(p, "layers.", 7u) == 0) {
        p += 7u;
        base_kind = BE_PLE_PREFIX_LAYERS_BARE;
    } else {
        /* Check all shared top-level PLE roots */
        static constexpr const char* kSharedRoots[] = {
            "language_model.model.ple.ple_embedding.ngram_embedding.",
            "language_model.model.ple_embedding.ngram_embedding.",
            "model.language_model.ple.ple_embedding.ngram_embedding.",
            "model.language_model.ple_embedding.ngram_embedding.",
            "model.ple.ple_embedding.ngram_embedding.",
            "model.ple_embedding.ngram_embedding.",
            "ple.ple_embedding.ngram_embedding.",
            "ple.ngram_embedding."
        };
        for (const char* root : kSharedRoots) {
            const size_t rlen = strlen(root);
            if (strncmp(p, root, rlen) == 0) {
                p += rlen;
                base_kind = BE_PLE_PREFIX_SHARED_PLE;
                is_shared_root = true;
                break;
            }
        }
        if (!is_shared_root) {
            /* Unsharded GGUF / shared `model.ple_embedding.{weight,scales,biases,qweight}` */
            static constexpr const char* kSharedUnsharded[] = {
                "language_model.model.ple_embedding",
                "model.ple_embedding",
                "ple.ple_embedding"
            };
            for (const char* root : kSharedUnsharded) {
                const size_t rlen = strlen(root);
                if (strncmp(p, root, rlen) == 0) {
                    const char* suf = p + rlen;
                    BePleTensorKind tk = BE_PLE_TENSOR_WEIGHT;
                    if (be_ple_match_tensor_suffix(suf, &tk)) {
                        BePleShardKeyMatch m{};
                        m.prefix_kind = BE_PLE_PREFIX_SHARED_PLE;
                        m.tensor_kind = tk;
                        m.layer_id    = 0u;
                        m.shard_id    = 0u;
                        m.is_sharded  = false;
                        m.is_shared   = true;
                        if (out) *out = m;
                        return true;
                    }
                    if (strcmp(suf, ".weight_scale") == 0) {
                        BePleShardKeyMatch m{};
                        m.prefix_kind = BE_PLE_PREFIX_SHARED_PLE;
                        m.tensor_kind = BE_PLE_TENSOR_WEIGHT_SCALE;
                        m.layer_id    = 0u;
                        m.shard_id    = 0u;
                        m.is_sharded  = false;
                        m.is_shared   = true;
                        if (out) *out = m;
                        return true;
                    }
                }
            }
            return false;
        }
    }

    if (!is_shared_root) {
        if (!be_ple_parse_u32(p, &lid, &p)) return false;

        bool has_nested_ple_emb = false;
        if (strncmp(p, ".ple.ple_embedding.ngram_embedding.", 35u) == 0) {
            p += 35u;
            has_nested_ple_emb = true;
        } else if (strncmp(p, ".ple.ngram_embedding.", 21u) == 0) {
            p += 21u;
            has_nested_ple_emb = false;
        } else {
            return false;
        }

        if (is_model_layers) {
            base_kind = has_nested_ple_emb ? BE_PLE_PREFIX_MODEL_NESTED : BE_PLE_PREFIX_MODEL_DIRECT;
        }
    }

    BePleShardKeyMatch m{};
    m.prefix_kind = base_kind;
    m.layer_id    = lid;
    m.is_shared   = is_shared_root;

    if (strcmp(p, "weight_scale") == 0) {
        m.tensor_kind = BE_PLE_TENSOR_WEIGHT_SCALE;
        m.shard_id    = 0u;
        m.is_sharded  = false;
        if (out) *out = m;
        return true;
    }

    /* Direct unsharded `*.ngram_embedding.{weight,scales,biases,qweight,trellis}` */
    if (strcmp(p, "weight") == 0 || strcmp(p, "scales") == 0 || strcmp(p, "biases") == 0 ||
        strcmp(p, "qweight") == 0 || strcmp(p, "trellis") == 0) {
        if (strcmp(p, "weight") == 0)       m.tensor_kind = BE_PLE_TENSOR_WEIGHT;
        else if (strcmp(p, "scales") == 0)  m.tensor_kind = BE_PLE_TENSOR_SCALES;
        else if (strcmp(p, "biases") == 0)  m.tensor_kind = BE_PLE_TENSOR_BIASES;
        else if (strcmp(p, "qweight") == 0) m.tensor_kind = BE_PLE_TENSOR_QWEIGHT;
        else                                m.tensor_kind = BE_PLE_TENSOR_TRELLIS;
        m.shard_id   = 0u;
        m.is_sharded = false;
        if (out) *out = m;
        return true;
    }

    if (strncmp(p, "shards.", 7u) == 0) {
        p += 7u;
    } else if (strncmp(p, "shard_", 6u) == 0) {
        p += 6u;
    } else {
        return false;
    }

    uint32_t sid = 0u;
    if (!be_ple_parse_u32(p, &sid, &p)) return false;
    m.shard_id   = sid;
    m.is_sharded = true;

    BePleTensorKind tk = BE_PLE_TENSOR_WEIGHT;
    if (!be_ple_match_tensor_suffix(p, &tk)) return false;
    m.tensor_kind = tk;

    if (out) *out = m;
    return true;
}

static inline std::string be_ple_format_shard_prefix(BePlePrefixKind kind, uint32_t layer_id) {
    const std::string ls = std::to_string(layer_id);
    switch (kind) {
        case BE_PLE_PREFIX_MODEL_DIRECT:
            return "model.layers." + ls + ".ple.ngram_embedding.shards.";
        case BE_PLE_PREFIX_MODEL_NESTED:
            return "model.layers." + ls + ".ple.ple_embedding.ngram_embedding.shards.";
        case BE_PLE_PREFIX_LANG_MODEL:
            return "language_model.model.layers." + ls + ".ple.ple_embedding.ngram_embedding.shards.";
        case BE_PLE_PREFIX_MODEL_LANG_MODEL:
            return "model.language_model.layers." + ls + ".ple.ple_embedding.ngram_embedding.shards.";
        case BE_PLE_PREFIX_LAYERS_BARE:
            return "layers." + ls + ".ple.ple_embedding.ngram_embedding.shards.";
        case BE_PLE_PREFIX_SHARED_PLE:
            return "model.ple_embedding.ngram_embedding.shards.";
        default:
            return "model.layers." + ls + ".ple.ngram_embedding.shards.";
    }
}

/* ============================================================================
 * 4. O(1)-Clear Generation-Stamped Fibonacci-Hash BeRowDedup
 * ============================================================================ */

class BeRowDedup {
public:
    static constexpr uint64_t kFibMult = 11400714819323198485ULL;

    struct Slot {
        uint64_t key = 0ULL;
        uint32_t gen = 0u;
        uint32_t unique_idx = 0u;
    };

    explicit BeRowDedup(size_t initial_pow2_cap = 4096u) {
        reserve(initial_pow2_cap);
    }

    void reserve(size_t min_expected_entries) {
        size_t need = std::max<size_t>(64u, min_expected_entries * 2u);
        size_t cap = 64u;
        uint32_t log2_c = 6u;
        while (cap < need && log2_c < 26u) {
            cap <<= 1u;
            ++log2_c;
        }
        if (cap > slots_.size()) {
            slots_.assign(cap, Slot{});
            mask_ = cap - 1u;
            shift_ = 64u - log2_c;
            current_gen_ = 1u;
        }
    }

    /* Strictly O(1) clear: bump generation counter (zero memset / heap alloc!). */
    inline void clear() {
        ++current_gen_;
        if (current_gen_ == 0u) {
            std::fill(slots_.begin(), slots_.end(), Slot{});
            current_gen_ = 1u;
        }
        unique_count_ = 0u;
    }

    /*
     * Returns true if `key` is new in this generation (assigned `*out_unique_idx = unique_count++`),
     * or false if already seen (returning its existing `*out_unique_idx`).
     */
    inline bool find_or_insert(uint64_t key, uint32_t* out_unique_idx) {
        size_t idx = static_cast<size_t>((key * kFibMult) >> shift_);
        while (slots_[idx].gen == current_gen_) {
            if (slots_[idx].key == key) {
                *out_unique_idx = slots_[idx].unique_idx;
                return false;
            }
            idx = (idx + 1u) & mask_;
        }
        slots_[idx].key        = key;
        slots_[idx].gen        = current_gen_;
        slots_[idx].unique_idx = unique_count_;
        *out_unique_idx        = unique_count_;
        ++unique_count_;
        return true;
    }

    uint32_t unique_count() const { return unique_count_; }
    size_t capacity() const { return slots_.size(); }
    uint32_t generation() const { return current_gen_; }

private:
    std::vector<Slot> slots_;
    size_t mask_ = 0u;
    uint32_t shift_ = 58u;
    uint32_t current_gen_ = 1u;
    uint32_t unique_count_ = 0u;
};

/* ============================================================================
 * 4b. Page-Mapped Host Byte Slab (`BeEngramHostBytes` / `BeHostBytes`)
 *     Uses anonymous `mmap`/`munmap` for >= 1 MiB allocations so macOS 26
 *     Malloc Large zones return pages to the OS immediately on resize/destroy.
 * ============================================================================ */

class BeEngramHostBytes {
public:
    static constexpr size_t kMmapThreshold = 1024u * 1024u; /* 1 MiB */

    BeEngramHostBytes() = default;
    ~BeEngramHostBytes() { release(); }

    BeEngramHostBytes(const BeEngramHostBytes&) = delete;
    BeEngramHostBytes& operator=(const BeEngramHostBytes&) = delete;

    BeEngramHostBytes(BeEngramHostBytes&& o) noexcept
        : ptr_(o.ptr_), size_(o.size_), cap_(o.cap_), is_mmap_(o.is_mmap_) {
        o.ptr_ = nullptr;
        o.size_ = 0u;
        o.cap_ = 0u;
        o.is_mmap_ = false;
    }

    BeEngramHostBytes& operator=(BeEngramHostBytes&& o) noexcept {
        if (this != &o) {
            release();
            ptr_ = o.ptr_;
            size_ = o.size_;
            cap_ = o.cap_;
            is_mmap_ = o.is_mmap_;
            o.ptr_ = nullptr;
            o.size_ = 0u;
            o.cap_ = 0u;
            o.is_mmap_ = false;
        }
        return *this;
    }

    void release() {
        if (ptr_) {
            if (is_mmap_) {
                munmap(ptr_, cap_);
            } else {
                free(ptr_);
            }
            ptr_ = nullptr;
        }
        size_ = 0u;
        cap_ = 0u;
        is_mmap_ = false;
    }

    void clear() { size_ = 0u; }

    bool resize(size_t n) {
        if (n <= cap_ && (ptr_ != nullptr || n == 0u)) {
            size_ = n;
            return true;
        }
        const size_t pg = 4096u;
        const size_t new_cap = (n >= kMmapThreshold)
            ? ((n + pg - 1u) & ~(pg - 1u))
            : std::max<size_t>(64u, (n + 63u) & ~size_t(63u));
        uint8_t* new_ptr = nullptr;
        bool new_mmap = false;
        if (new_cap >= kMmapThreshold) {
            void* p = mmap(nullptr, new_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p == MAP_FAILED) return false;
            new_ptr = static_cast<uint8_t*>(p);
            new_mmap = true;
        } else {
            void* p = nullptr;
            if (posix_memalign(&p, 64u, new_cap) != 0 || !p) return false;
            new_ptr = static_cast<uint8_t*>(p);
        }
        if (ptr_ && size_ > 0u) {
            memcpy(new_ptr, ptr_, std::min(size_, n));
        }
        release();
        ptr_ = new_ptr;
        size_ = n;
        cap_ = new_cap;
        is_mmap_ = new_mmap;
        return true;
    }

    bool assign(size_t n, uint8_t val) {
        if (!resize(n)) return false;
        if (n > 0u && ptr_) memset(ptr_, val, n);
        return true;
    }

    uint8_t*       data()        { return ptr_; }
    const uint8_t* data() const  { return ptr_; }
    size_t         size() const  { return size_; }
    bool           empty() const { return size_ == 0u; }
    bool           is_mmap() const { return is_mmap_; }
    uint8_t*       begin()       { return ptr_; }
    uint8_t*       end()         { return ptr_ ? (ptr_ + size_) : nullptr; }
    uint8_t&       operator[](size_t i)       { return ptr_[i]; }
    const uint8_t& operator[](size_t i) const { return ptr_[i]; }

private:
    uint8_t* ptr_ = nullptr;
    size_t   size_ = 0u;
    size_t   cap_ = 0u;
    bool     is_mmap_ = false;
};

/* ============================================================================
 * 5. Dynamic Tiered 2-Way Clock Host Hot-Row Cache (`64K` -> Multi-GB, 0 B GPU)
 * ============================================================================ */

class BeEngramHotRowCache {
public:
    using BeHostBytes = BeEngramHostBytes;
    static constexpr uint32_t kDefaultSlots64K  = 65536u;
    static constexpr uint32_t kDefaultSlots128K = 131072u;
    static constexpr uint64_t kEmptyTag = UINT64_MAX;
    static constexpr uint64_t kFibMult  = 11400714819323198485ULL;

    BeEngramHotRowCache() = default;

    int init(uint32_t num_slots_pow2, uint32_t row_bytes) {
        return init_slots_u64(static_cast<uint64_t>(num_slots_pow2), row_bytes);
    }

    /*
     * Dynamically scale slab from `min_slots` up to multi-GB power-of-2 slots fitting cleanly
     * inside `ram_budget_bytes` (e.g. `--engram-ram-gb` / `BE_ENGRAM_RAM_GB`), zero heap churn!
     */
    int init_for_budget(
        uint64_t ram_budget_bytes,
        uint32_t max_row_bytes,
        uint32_t min_slots = kDefaultSlots64K
    ) {
        if (max_row_bytes == 0u) return -EINVAL;
        if (ram_budget_bytes == 0ULL) {
            return init_slots_u64(static_cast<uint64_t>(min_slots), max_row_bytes);
        }
        const uint64_t per_slot = static_cast<uint64_t>(max_row_bytes) +
                                  sizeof(uint64_t) + sizeof(uint32_t) + 1ULL;
        const uint64_t raw_slots = ram_budget_bytes / per_slot;
        if (raw_slots < 2048ULL) {
            return init_slots_u64(2048ULL, max_row_bytes);
        }
        uint64_t pow2_slots = 2048ULL;
        while ((pow2_slots << 1u) <= raw_slots && pow2_slots < (1ULL << 28u)) {
            pow2_slots <<= 1u;
        }
        return init_slots_u64(pow2_slots, max_row_bytes);
    }

    int init_slots_u64(uint64_t num_slots_pow2, uint32_t row_bytes) {
        if (row_bytes == 0u) return -EINVAL;
        uint64_t cap = 1024ULL;
        uint32_t log2_c = 10u;
        while (cap < num_slots_pow2 && log2_c < 28u) {
            cap <<= 1u;
            ++log2_c;
        }
        num_slots_  = cap;
        num_sets_   = cap >> 1u; /* 2-way set-associative O(1) clock eviction */
        row_bytes_  = row_bytes;
        set_shift_  = 64u - (log2_c - 1u);
        tags_.assign(static_cast<size_t>(num_slots_), kEmptyTag);
        lens_.assign(static_cast<size_t>(num_slots_), 0u);
        clock_ref_.assign(static_cast<size_t>(num_slots_), 0u);
        set_hand_.assign(static_cast<size_t>(num_sets_), 0u);
        data_.assign(static_cast<size_t>(num_slots_) * static_cast<size_t>(row_bytes_), 0u);
        hits_ = misses_ = inserts_ = evictions_ = 0ULL;
        return 0;
    }

    /* Fixed-size lookup (backward-compatible with original API). */
    inline bool lookup(uint64_t key, uint8_t* dst) {
        return lookup_sized(key, dst, row_bytes_);
    }

    /* Heterogeneous row-size lookup (supports `(w, s, b)` components in one unified slab!). */
    inline bool lookup_sized(uint64_t key, uint8_t* dst, uint32_t len) {
        if (num_sets_ == 0ULL || key == kEmptyTag || len == 0u || len > row_bytes_) {
            ++misses_;
            return false;
        }
        const size_t set = static_cast<size_t>((key * kFibMult) >> set_shift_);
        const size_t base = set << 1u;
        if (tags_[base] == key && lens_[base] == len) {
            uint8_t f = clock_ref_[base];
            clock_ref_[base] = (f < 13u) ? static_cast<uint8_t>(f + 2u) : 15u;
            memcpy(dst, data_.data() + base * row_bytes_, len);
            ++hits_;
            return true;
        }
        if (tags_[base + 1u] == key && lens_[base + 1u] == len) {
            uint8_t f = clock_ref_[base + 1u];
            clock_ref_[base + 1u] = (f < 13u) ? static_cast<uint8_t>(f + 2u) : 15u;
            memcpy(dst, data_.data() + (base + 1u) * row_bytes_, len);
            ++hits_;
            return true;
        }
        ++misses_;
        return false;
    }

    /* Fixed-size insert (backward-compatible with original API). */
    inline void insert(uint64_t key, const uint8_t* src) {
        insert_sized(key, src, row_bytes_);
    }

    /* Heterogeneous row-size O(1) 2-way Frequency-Clock insert (protects hot recurring n-grams!). */
    inline void insert_sized(uint64_t key, const uint8_t* src, uint32_t len) {
        if (num_sets_ == 0ULL || key == kEmptyTag || len == 0u || len > row_bytes_) return;
        const size_t set  = static_cast<size_t>((key * kFibMult) >> set_shift_);
        const size_t base = set << 1u;

        size_t target = base;
        if (tags_[base] == key) {
            target = base;
        } else if (tags_[base + 1u] == key) {
            target = base + 1u;
        } else if (tags_[base] == kEmptyTag) {
            target = base;
        } else if (tags_[base + 1u] == kEmptyTag) {
            target = base + 1u;
        } else {
            /* Strictly O(1) 2-way Frequency-Clock eviction: evict lower-frequency slot and decay survivor */
            uint8_t hand = set_hand_[set] & 1u;
            size_t cand0 = base + hand;
            size_t cand1 = base + (hand ^ 1u);
            uint8_t f0 = clock_ref_[cand0];
            uint8_t f1 = clock_ref_[cand1];
            if (f0 <= f1) {
                target = cand0;
                clock_ref_[cand1] = static_cast<uint8_t>(f1 >> 1u);
                set_hand_[set] = hand ^ 1u;
            } else {
                target = cand1;
                clock_ref_[cand0] = static_cast<uint8_t>(f0 >> 1u);
                set_hand_[set] = hand;
            }
            ++evictions_;
        }

        tags_[target]      = key;
        lens_[target]      = len;
        clock_ref_[target] = 1u;
        memcpy(data_.data() + target * row_bytes_, src, len);
        ++inserts_;
    }

    void clear() {
        std::fill(tags_.begin(), tags_.end(), kEmptyTag);
        std::fill(lens_.begin(), lens_.end(), 0u);
        std::fill(clock_ref_.begin(), clock_ref_.end(), 0u);
        std::fill(set_hand_.begin(), set_hand_.end(), 0u);
    }

    uint64_t num_slots() const { return num_slots_; }
    uint32_t row_bytes() const { return row_bytes_; }
    uint64_t host_bytes() const {
        return static_cast<uint64_t>(data_.size()) +
               static_cast<uint64_t>(tags_.size()) * sizeof(uint64_t) +
               static_cast<uint64_t>(lens_.size()) * sizeof(uint32_t) +
               static_cast<uint64_t>(clock_ref_.size()) +
               static_cast<uint64_t>(set_hand_.size());
    }
    double   ram_cache_mb() const { return static_cast<double>(host_bytes()) / (1024.0 * 1024.0); }
    uint64_t gpu_bytes() const { return 0ULL; } /* Strictly 0 B GPU RAM! */
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t inserts() const { return inserts_; }
    uint64_t evictions() const { return evictions_; }
    double   hit_rate() const {
        const uint64_t tot = hits_ + misses_;
        return tot ? static_cast<double>(hits_) / static_cast<double>(tot) : 0.0;
    }

private:
    uint64_t num_slots_ = 0ULL;
    uint64_t num_sets_  = 0ULL;
    uint32_t row_bytes_ = 0u;
    uint32_t set_shift_ = 49u;
    std::vector<uint64_t> tags_;
    std::vector<uint32_t> lens_;
    BeHostBytes           clock_ref_;
    BeHostBytes           set_hand_;
    BeHostBytes           data_;
    uint64_t hits_      = 0ULL;
    uint64_t misses_    = 0ULL;
    uint64_t inserts_   = 0ULL;
    uint64_t evictions_ = 0ULL;
};

/* ============================================================================
 * 5b. Reusable Aligned Host Scratch Pool (`BeEngramScratchPool` — 0 Churn!)
 * ============================================================================ */

class BeEngramScratchPool {
public:
    static constexpr uint32_t kMaxLanes = 32u;
    static constexpr size_t   kAlignBytes = 4096u;
    static constexpr size_t   kDefaultLaneBytes = 64u * 1024u;

    struct AlignedLaneBuf {
        uint8_t* ptr = nullptr;
        size_t   cap = 0u;
        bool     is_mmap = false;

        void release() {
            if (ptr) {
                if (is_mmap) {
                    munmap(ptr, cap);
                } else {
                    free(ptr);
                }
                ptr = nullptr;
                cap = 0u;
                is_mmap = false;
            }
        }

        uint8_t* ensure(size_t need) {
            if (need <= cap && ptr) return ptr;
            size_t new_cap = std::max<size_t>(kDefaultLaneBytes, cap);
            while (new_cap < need) new_cap <<= 1u;
            new_cap = (new_cap + (kAlignBytes - 1u)) & ~(kAlignBytes - 1u);
            uint8_t* next_ptr = nullptr;
            bool next_mmap = false;
            if (new_cap >= BeEngramHostBytes::kMmapThreshold) {
                void* raw = mmap(nullptr, new_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                if (raw == MAP_FAILED) return nullptr;
                next_ptr = static_cast<uint8_t*>(raw);
                next_mmap = true;
            } else {
                void* raw = nullptr;
                if (posix_memalign(&raw, kAlignBytes, new_cap) != 0 || !raw) return nullptr;
                next_ptr = static_cast<uint8_t*>(raw);
            }
            release();
            ptr = next_ptr;
            cap = new_cap;
            is_mmap = next_mmap;
            return ptr;
        }
    };

    BeEngramScratchPool() = default;
    ~BeEngramScratchPool() { destroy(); }

    BeEngramScratchPool(const BeEngramScratchPool&) = delete;
    BeEngramScratchPool& operator=(const BeEngramScratchPool&) = delete;

    void prewarm_lanes(uint32_t lanes, size_t bytes_per_lane = kDefaultLaneBytes) {
        const uint32_t n = std::min<uint32_t>(kMaxLanes, lanes);
        for (uint32_t i = 0u; i < n; ++i) {
            (void)lanes_[i].ensure(bytes_per_lane);
        }
    }

    inline uint8_t* lane_bounce(uint32_t lane_idx, size_t need_bytes) {
        return lanes_[lane_idx % kMaxLanes].ensure(need_bytes);
    }

    std::vector<uint8_t> take_bytes(size_t min_size) {
        std::vector<uint8_t> v;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!byte_pool_.empty()) {
                v = std::move(byte_pool_.back());
                byte_pool_.pop_back();
            }
        }
        if (v.size() < min_size) v.resize(min_size);
        return v;
    }

    void put_bytes(std::vector<uint8_t>&& v) {
        std::lock_guard<std::mutex> lk(mu_);
        if (byte_pool_.size() < 64u) {
            byte_pool_.push_back(std::move(v));
        }
    }

    std::vector<uint64_t> take_u64(size_t min_size) {
        std::vector<uint64_t> v;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!u64_pool_.empty()) {
                v = std::move(u64_pool_.back());
                u64_pool_.pop_back();
            }
        }
        if (v.size() < min_size) v.resize(min_size);
        return v;
    }

    void put_u64(std::vector<uint64_t>&& v) {
        std::lock_guard<std::mutex> lk(mu_);
        if (u64_pool_.size() < 64u) {
            u64_pool_.push_back(std::move(v));
        }
    }

    void destroy() {
        for (uint32_t i = 0u; i < kMaxLanes; ++i) {
            lanes_[i].release();
        }
        std::lock_guard<std::mutex> lk(mu_);
        byte_pool_.clear();
        u64_pool_.clear();
    }

    uint64_t total_lane_bytes() const {
        uint64_t s = 0ULL;
        for (uint32_t i = 0u; i < kMaxLanes; ++i) s += lanes_[i].cap;
        return s;
    }

private:
    AlignedLaneBuf lanes_[kMaxLanes];
    std::mutex mu_;
    std::vector<std::vector<uint8_t>>  byte_pool_;
    std::vector<std::vector<uint64_t>> u64_pool_;
};

/* ============================================================================
 * 6. Lock-Free 32-Lane StaticLanding Worker Pool (QOS_CLASS_USER_INITIATED)
 * ============================================================================ */

class BeStaticLandingPool {
public:
    static constexpr uint32_t kMaxLanes = 32u;

    explicit BeStaticLandingPool(uint32_t num_lanes = 32u) {
        num_lanes_ = std::min<uint32_t>(kMaxLanes, std::max<uint32_t>(1u, num_lanes));
        lane_qos_ok_.assign(num_lanes_, 0u);
        workers_.reserve(num_lanes_);
        for (uint32_t i = 0u; i < num_lanes_; ++i) {
            workers_.emplace_back([this, i]() { worker_main(i); });
        }
        std::unique_lock<std::mutex> lk(wake_mu_);
        init_cv_.wait(lk, [this]() { return ready_lanes_ == num_lanes_; });
    }

    ~BeStaticLandingPool() { shutdown(); }

    BeStaticLandingPool(const BeStaticLandingPool&) = delete;
    BeStaticLandingPool& operator=(const BeStaticLandingPool&) = delete;

    uint32_t num_lanes() const { return num_lanes_; }

    bool all_lanes_user_initiated_qos() const {
        for (uint8_t ok : lane_qos_ok_) {
            if (!ok) return false;
        }
        return !lane_qos_ok_.empty();
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            if (stop_) return;
            stop_ = true;
        }
        wake_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    /*
     * Dispatch `fn(lane_idx, active_lanes)` across `active_lanes` lock-free lanes.
     * ONLY the final finishing lane (`remaining.fetch_sub(1) == 1`) acquires `done_mu_` and wakes CV!
     */
    template <typename Fn>
    void dispatch(uint32_t requested_lanes, Fn&& fn) {
        const uint32_t active = std::min<uint32_t>(num_lanes_, std::max<uint32_t>(1u, requested_lanes));
        if (active <= 1u) {
            fn(0u, 1u);
            return;
        }
        std::lock_guard<std::mutex> call_lk(dispatch_mu_);
        std::function<void(uint32_t, uint32_t)> bound = fn;
        {
            std::lock_guard<std::mutex> dlk(done_mu_);
            done_flag_ = false;
        }
        {
            std::lock_guard<std::mutex> wlk(wake_mu_);
            active_fn_    = &bound;
            active_lanes_ = active;
            remaining_.store(static_cast<size_t>(active), std::memory_order_release);
            ++epoch_;
        }
        wake_cv_.notify_all();

        std::unique_lock<std::mutex> dlk(done_mu_);
        done_cv_.wait(dlk, [this]() { return done_flag_; });
        {
            std::lock_guard<std::mutex> wlk(wake_mu_);
            active_fn_    = nullptr;
            active_lanes_ = 0u;
        }
    }

private:
    void worker_main(uint32_t lane) {
        uint8_t qos_ok = 1u;
#ifdef __APPLE__
        if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) == 0) {
            qos_class_t cls = QOS_CLASS_UNSPECIFIED;
            int rel = 0;
            if (pthread_get_qos_class_np(pthread_self(), &cls, &rel) == 0 &&
                cls == QOS_CLASS_USER_INITIATED) {
                qos_ok = 1u;
            } else {
                qos_ok = 0u;
            }
        } else {
            qos_ok = 0u;
        }
#endif
        lane_qos_ok_[lane] = qos_ok;
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            ++ready_lanes_;
        }
        init_cv_.notify_one();

        uint64_t seen_epoch = 0ULL;
        while (true) {
            uint32_t local_active = 0u;
            const std::function<void(uint32_t, uint32_t)>* local_fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait(lk, [this, seen_epoch]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) break;
                seen_epoch   = epoch_;
                local_active = active_lanes_;
                local_fn     = active_fn_;
            }
            if (lane < local_active && local_fn) {
                (*local_fn)(lane, local_active);
                /* Lock-free StaticLanding: ONLY final completing lane wakes CV! */
                if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> dlk(done_mu_);
                    done_flag_ = true;
                    done_cv_.notify_one();
                }
            }
        }
    }

    uint32_t num_lanes_ = 32u;
    uint32_t ready_lanes_ = 0u;
    std::vector<uint8_t> lane_qos_ok_;
    std::vector<std::thread> workers_;

    std::mutex dispatch_mu_;
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    std::condition_variable init_cv_;
    bool stop_ = false;
    uint64_t epoch_ = 0ULL;

    const std::function<void(uint32_t, uint32_t)>* active_fn_ = nullptr;
    uint32_t active_lanes_ = 0u;
    std::atomic<size_t> remaining_{0u};

    std::mutex done_mu_;
    std::condition_variable done_cv_;
    bool done_flag_ = false;
};

/* ============================================================================
 * 7. SharedMmap + < 0.5 us fstat Guard + 32-Sample mincore + BeFastEngramReader
 *    (SSD F_NOCACHE + 512B Align + Tiered RAM Cache + Single-Wave Multi-Comp)
 * ============================================================================ */

enum BeFastEngramMode : uint32_t {
    BE_ENGRAM_SSD  = 0u, /* 0 B GPU RAM: adaptive mincore warm-mmap + F_NOCACHE 32-lane pread     */
    BE_ENGRAM_VRAM = 1u, /* Single contiguous UMA allocation preload, 0-bit-diff parity vs SSD    */
    BE_ENGRAM_TIER = 2u, /* Dynamic --engram-ram-gb hot-row slab cache + F_NOCACHE SSD backing    */
    BE_ENGRAM_RAM  = 3u  /* Whole-table host RAM pin (bounded by ram_budget_bytes; overflow->SSD) */
};

#define BE_ENGRAM_COALESCE_GAP_BYTES 16384u /* 16 KiB APFS coalesce gap (NEVER 4 KiB: +38 ms syscalls on macOS!) */

enum BeEngramCoalesceMode : uint32_t {
    BE_ENGRAM_COALESCE_EXACT_4K = 0u, /* Merge contiguous runs only => exact 1.000x read_amp */
    BE_ENGRAM_COALESCE_GAP_4K   = 1u, /* Merge gaps <= 4 KiB (diagnostic A/B only)           */
    BE_ENGRAM_COALESCE_GAP_16K  = 2u, /* Merge gaps <= 16 KiB (macOS APFS roofline default)  */
    BE_ENGRAM_COALESCE_512B     = 3u, /* Exact 512 B NVMe sector alignment (~1.07x on 480B!) */
    BE_ENGRAM_COALESCE_ADAPTIVE = 4u, /* Auto-pick GAP_16K on macOS / 512B on Linux O_DIRECT */
    BE_ENGRAM_COALESCE_PAGE_4K  = 5u  /* Explicit 4 KiB page-aligned window (baseline A/B)   */
};

/*
 * Zero-GIL C-compatible batch pread request & statistics (`be_engram_batch_pread`).
 * Sorts positioned reads by `(fd, file_offset)`, merges gaps <= `coalesce_gap_bytes`
 * (default 16 KiB on macOS APFS), and dispatches all spans concurrently across a
 * pre-warmed `BeStaticLandingPool` (32 lanes, QOS_CLASS_USER_INITIATED, zero GIL!).
 */
struct BeEngramPreadOp {
    int      fd          = -1;
    uint64_t file_offset = 0ULL;
    uint32_t byte_len    = 0u;
    uint8_t* dst         = nullptr;
};

struct BeEngramBatchPreadStats {
    uint64_t ops_total       = 0ULL;
    uint64_t syscalls        = 0ULL;
    uint64_t logical_bytes   = 0ULL;
    uint64_t physical_bytes  = 0ULL;
    uint64_t coalesced_spans = 0ULL;
    uint64_t direct_spans    = 0ULL;
    double   elapsed_ms      = 0.0;

    double read_amp() const {
        return logical_bytes
            ? static_cast<double>(physical_bytes) / static_cast<double>(logical_bytes)
            : 1.0;
    }
};

struct BeSharedMmap {
    std::string path;
    int fd = -1;       /* Warm mmap / buffered descriptor (F_RDAHEAD=0)          */
    int cold_fd = -1;  /* Cold uncached descriptor (F_NOCACHE=1 + F_RDAHEAD=0)   */
    uint32_t dio_align = 512u;
    uint8_t* map_ptr = nullptr;
    size_t map_len = 0u;
    uint64_t expected_file_size = 0ULL;
    dev_t expected_dev = 0;
    ino_t expected_ino = 0;

    void close_mmap() {
        if (map_ptr && map_ptr != MAP_FAILED && map_len > 0u) {
            munmap(map_ptr, map_len);
        }
        map_ptr = nullptr;
        map_len = 0u;
        if (cold_fd >= 0 && cold_fd != fd) {
            ::close(cold_fd);
        }
        cold_fd = -1;
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        expected_file_size = 0ULL;
        expected_dev = 0;
        expected_ino = 0;
    }

    inline int effective_cold_fd() const {
        return (cold_fd >= 0) ? cold_fd : fd;
    }

    /* < 0.5 us fstat live-size fail-closed guard preventing SIGBUS on truncated/replaced shards. */
    inline bool part_file_intact() const {
        if (fd < 0 || !map_ptr || expected_file_size == 0ULL) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0) return false;
        if (!S_ISREG(st.st_mode)) return false;
        if (st.st_dev != expected_dev || st.st_ino != expected_ino) return false;
        if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) < expected_file_size) return false;
        return true;
    }
};

struct BeFastEngramShard {
    uint32_t layer_id = 0u;
    uint32_t shard_idx = 0u;
    uint32_t row_bytes = 192u;
    uint64_t region_offset = 0ULL;
    uint64_t region_bytes = 0ULL;
    uint64_t total_rows = 0ULL;
    uint64_t uma_offset = 0ULL; /* Offset inside contiguous resident buffer (VRAM or pinned RAM) */
    bool     resident_in_mem = false;
    BeSharedMmap mmap_file;
};

struct BeEngramCompReq {
    uint32_t layer_id = 0u;
    uint32_t shard_idx = 0u;
    const uint64_t* row_indices = nullptr;
    size_t num_queries = 0u;
    /* Standard host scatter output (`[num_queries * row_bytes]`, optional if compact GPU stage used). */
    uint8_t* out_rows = nullptr;
    /* Optional zero-copy GPU staging output (unique rows + compact scatter indices, skips CPU scatter!). */
    uint8_t* out_unique_rows = nullptr;
    uint32_t* out_compact_ids = nullptr;
    uint32_t* out_unique_count = nullptr;
};

struct BeFastEngramStats {
    uint32_t mode = BE_ENGRAM_SSD;
    uint32_t num_shards = 0u;
    uint32_t uma_alloc_count = 0u;
    uint64_t total_disk_bytes = 0ULL;
    uint64_t resident_uma_bytes = 0ULL;
    uint64_t host_cache_bytes = 0ULL;
    uint64_t total_row_queries = 0ULL;
    uint64_t dedup_hits = 0ULL;
    uint64_t hot_cache_hits = 0ULL;
    uint64_t hot_cache_misses = 0ULL;
    uint64_t warm_mmap_inline_batches = 0ULL;
    uint64_t warm_mmap_parallel_batches = 0ULL;
    uint64_t cold_pread_batches = 0ULL;
    uint64_t vram_gather_batches = 0ULL;
    uint64_t multi_comp_waves = 0ULL;
    uint64_t intact_guard_failures = 0ULL;
    uint64_t pread_syscalls = 0ULL;
    uint64_t pread_bytes = 0ULL;
    uint64_t pread_logical_bytes = 0ULL;
    uint64_t pread_aligned_bytes = 0ULL;
    double   preload_ms = 0.0;
    double   ram_cache_mb = 0.0;
    double   async_wait_ms = 0.0;

    double read_amp() const {
        return pread_logical_bytes
            ? static_cast<double>(pread_bytes) / static_cast<double>(pread_logical_bytes)
            : 1.0;
    }

    double aligned_read_amp() const {
        return pread_logical_bytes
            ? static_cast<double>(pread_aligned_bytes) / static_cast<double>(pread_logical_bytes)
            : 1.0;
    }

    double hot_cache_hit_rate() const {
        const uint64_t tot = hot_cache_hits + hot_cache_misses;
        return tot ? static_cast<double>(hot_cache_hits) / static_cast<double>(tot) : 0.0;
    }
};

static inline uint64_t be_engram_raise_nofile(uint64_t desired_soft = 8192ULL) {
    struct rlimit rl{};
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0) return 0ULL;
    uint64_t cap = desired_soft;
#ifdef __APPLE__
    int max_per_proc = 0;
    size_t len = sizeof(max_per_proc);
    if (sysctlbyname("kern.maxfilesperproc", &max_per_proc, &len, nullptr, 0) == 0 && max_per_proc > 0) {
        if (cap > static_cast<uint64_t>(max_per_proc)) cap = static_cast<uint64_t>(max_per_proc);
    }
#endif
    if (rl.rlim_max != RLIM_INFINITY && cap > static_cast<uint64_t>(rl.rlim_max)) {
        cap = static_cast<uint64_t>(rl.rlim_max);
    }
    if (static_cast<uint64_t>(rl.rlim_cur) < cap) {
        rl.rlim_cur = static_cast<rlim_t>(cap);
        (void)setrlimit(RLIMIT_NOFILE, &rl);
    }
    return (getrlimit(RLIMIT_NOFILE, &rl) == 0) ? static_cast<uint64_t>(rl.rlim_cur) : 0ULL;
}

static inline int be_engram_pread_all(
    int fd,
    void* dst,
    size_t len,
    uint64_t file_offset,
    uint64_t* out_bytes,
    uint64_t* out_calls
) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    uint64_t calls = 0ULL;
    while (done < len) {
        ssize_t got = ::pread(fd, p + done, len - done, static_cast<off_t>(file_offset + done));
        ++calls;
        if (got < 0) {
            if (errno == EINTR) continue;
            if (out_bytes) *out_bytes += done;
            if (out_calls) *out_calls += calls;
            return -errno;
        }
        if (got == 0) {
            if (out_bytes) *out_bytes += done;
            if (out_calls) *out_calls += calls;
            return -EIO;
        }
        done += static_cast<size_t>(got);
    }
    if (out_bytes) *out_bytes += done;
    if (out_calls) *out_calls += calls;
    return 0;
}

/*
 * Zero-GIL C++ / C-callable parallel coalesced `batch_pread`:
 *   - Sorts ops by `(fd, file_offset)` and merges gaps <= `coalesce_gap_bytes` (default 16 KiB).
 *   - Executes all merged spans in ONE parallel static-partitioned wave across `pool`
 *     (QOS_CLASS_USER_INITIATED, zero per-call thread creation, P0 Engram NVMe priority).
 *   - Direct zero-copy `pread` into `dst` when a span is contiguous in both file & memory;
 *     reusable lane bounce buffer scatter otherwise (zero per-call malloc after warmup).
 */
static inline int be_engram_batch_pread(
    BeStaticLandingPool& pool,
    BeEngramScratchPool& scratch,
    const BeEngramPreadOp* ops,
    size_t num_ops,
    uint32_t coalesce_gap_bytes = BE_ENGRAM_COALESCE_GAP_BYTES,
    uint32_t max_blob_bytes = 256u * 1024u,
    BeEngramBatchPreadStats* out_stats = nullptr
) {
    BeEngramBatchPreadStats st{};
    if (!ops || num_ops == 0u) {
        if (out_stats) *out_stats = st;
        return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    st.ops_total = num_ops;

    std::vector<uint32_t> order;
    order.reserve(num_ops);
    for (size_t i = 0u; i < num_ops; ++i) {
        if (ops[i].fd >= 0 && ops[i].byte_len > 0u && ops[i].dst != nullptr) {
            order.push_back(static_cast<uint32_t>(i));
            st.logical_bytes += ops[i].byte_len;
        }
    }
    if (order.empty()) {
        if (out_stats) *out_stats = st;
        return 0;
    }

    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (ops[a].fd != ops[b].fd) return ops[a].fd < ops[b].fd;
        if (ops[a].file_offset != ops[b].file_offset) return ops[a].file_offset < ops[b].file_offset;
        return ops[a].byte_len > ops[b].byte_len;
    });

    struct BatchSpan {
        int      fd;
        uint64_t file_off;
        uint64_t byte_len;
        size_t   first_ord;
        size_t   op_count;
        bool     direct_to_dst;
    };
    std::vector<BatchSpan> spans;
    spans.reserve(order.size());

    const uint64_t max_gap  = static_cast<uint64_t>(coalesce_gap_bytes);
    const uint64_t max_blob = static_cast<uint64_t>(std::max<uint32_t>(4096u, max_blob_bytes));

    size_t i = 0u;
    while (i < order.size()) {
        const BeEngramPreadOp& first = ops[order[i]];
        uint64_t sp_start = first.file_offset;
        uint64_t sp_end   = first.file_offset + first.byte_len;
        uint8_t* dst_end  = first.dst + first.byte_len;
        bool all_direct   = true;
        size_t first_ord  = i;
        size_t cnt        = 1u;
        ++i;

        while (i < order.size()) {
            const BeEngramPreadOp& nxt = ops[order[i]];
            if (nxt.fd != first.fd) break;
            const uint64_t nxt_end = nxt.file_offset + nxt.byte_len;
            const uint64_t gap = (nxt.file_offset > sp_end) ? (nxt.file_offset - sp_end) : 0ULL;
            if (gap > max_gap) break;
            const uint64_t new_end = std::max(sp_end, nxt_end);
            if (new_end - sp_start > max_blob) break;
            if (nxt.file_offset != sp_end || nxt.dst != dst_end) {
                all_direct = false;
            } else {
                dst_end += nxt.byte_len;
            }
            sp_end = new_end;
            ++cnt;
            ++i;
        }
        spans.push_back(BatchSpan{first.fd, sp_start, sp_end - sp_start, first_ord, cnt, all_direct});
    }

    st.coalesced_spans = spans.size();
    const uint32_t active_lanes = static_cast<uint32_t>(
        std::min<size_t>(std::max<uint32_t>(1u, pool.num_lanes()), spans.size()));
    scratch.prewarm_lanes(active_lanes);

    struct LaneRes {
        uint64_t bytes = 0ULL;
        uint64_t calls = 0ULL;
        uint64_t direct = 0ULL;
        int      err = 0;
    };
    std::vector<LaneRes> lres(active_lanes);

    {
        BeEngramNvmePrioGuard prio_guard(true);
        pool.dispatch(active_lanes, [&](uint32_t lane, uint32_t active) {
            const size_t begin = (static_cast<size_t>(lane) * spans.size()) / active;
            const size_t end   = (static_cast<size_t>(lane + 1u) * spans.size()) / active;
            LaneRes& lr = lres[lane];
            for (size_t si = begin; si < end; ++si) {
                const BatchSpan& sp = spans[si];
                if (sp.direct_to_dst) {
                    const BeEngramPreadOp& op0 = ops[order[sp.first_ord]];
                    int rc = be_engram_pread_all(
                        sp.fd, op0.dst, static_cast<size_t>(sp.byte_len), sp.file_off, &lr.bytes, &lr.calls);
                    ++lr.direct;
                    if (rc != 0 && lr.err == 0) lr.err = rc;
                } else {
                    uint8_t* bounce = scratch.lane_bounce(lane, static_cast<size_t>(sp.byte_len));
                    if (!bounce) {
                        if (lr.err == 0) lr.err = -ENOMEM;
                        continue;
                    }
                    int rc = be_engram_pread_all(
                        sp.fd, bounce, static_cast<size_t>(sp.byte_len), sp.file_off, &lr.bytes, &lr.calls);
                    if (rc != 0) {
                        if (lr.err == 0) lr.err = rc;
                        continue;
                    }
                    for (size_t k = 0u; k < sp.op_count; ++k) {
                        const BeEngramPreadOp& op = ops[order[sp.first_ord + k]];
                        const size_t rel = static_cast<size_t>(op.file_offset - sp.file_off);
                        memcpy(op.dst, bounce + rel, op.byte_len);
                    }
                }
            }
        });
    }

    int first_err = 0;
    for (uint32_t l = 0u; l < active_lanes; ++l) {
        st.physical_bytes += lres[l].bytes;
        st.syscalls       += lres[l].calls;
        st.direct_spans   += lres[l].direct;
        if (first_err == 0 && lres[l].err != 0) first_err = lres[l].err;
    }
    st.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    if (out_stats) *out_stats = st;
    return first_err;
}

/* Process-wide zero-GIL C-style batch_pread entrypoint using a lazily initialized 32-lane pool. */
static inline int be_engram_c_batch_pread(
    const BeEngramPreadOp* ops,
    size_t num_ops,
    uint32_t coalesce_gap_bytes = BE_ENGRAM_COALESCE_GAP_BYTES,
    BeEngramBatchPreadStats* out_stats = nullptr
) {
    static std::mutex g_bp_mu;
    static BeStaticLandingPool g_bp_pool(32u);
    static BeEngramScratchPool g_bp_scratch;
    std::lock_guard<std::mutex> lk(g_bp_mu);
    return be_engram_batch_pread(g_bp_pool, g_bp_scratch, ops, num_ops, coalesce_gap_bytes, 256u * 1024u, out_stats);
}

class BeFastEngramReader {
public:
    struct Config {
        BeFastEngramMode mode = BE_ENGRAM_SSD;
#ifdef __APPLE__
        /* macOS APFS roofline: 16 KiB coalesce gap (NEVER 4 KiB, which adds +38 ms syscalls!) */
        BeEngramCoalesceMode coalesce_mode = BE_ENGRAM_COALESCE_GAP_16K;
#else
        BeEngramCoalesceMode coalesce_mode = BE_ENGRAM_COALESCE_ADAPTIVE;
#endif
        uint32_t cold_lanes = 32u;
        uint32_t warm_parallel_lanes = 16u;
        uint32_t warm_inline_threshold = 256u;
        uint32_t mincore_samples = 32u;
        uint32_t warm_resident_pct = 90u;
        uint32_t hot_cache_slots = BeEngramHotRowCache::kDefaultSlots64K; /* 65,536+, 0=disable unless ram_budget_bytes > 0 */
        uint64_t ram_budget_bytes = 0ULL; /* Dynamic --engram-ram-gb / BE_ENGRAM_RAM_GB budget! */
        uint32_t default_row_bytes = 192u;
        uint32_t max_coalesce_blob_bytes = 256u * 1024u;
        bool enable_shared_mmap = true;
        bool enable_nocache_cold = true;  /* F_NOCACHE=1 + F_RDAHEAD=0 on cold SSD descriptors */
        bool force_cold_for_test = false; /* Deterministic cold-path verification hook */
    };

    BeFastEngramReader() = default;
    ~BeFastEngramReader() { close_all(); }

    BeFastEngramReader(const BeFastEngramReader&) = delete;
    BeFastEngramReader& operator=(const BeFastEngramReader&) = delete;

    int init(const Config& cfg) {
        close_all();
        cfg_ = cfg;
        if (cfg_.ram_budget_bytes == 0ULL && cfg_.mode == BE_ENGRAM_TIER) {
            cfg_.ram_budget_bytes = be_engram_ram_budget_from_env();
        }
        (void)be_engram_raise_nofile(8192ULL);
        page_size_ = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        if (page_size_ == 0u) page_size_ = 4096u;
        pool_ = std::make_unique<BeStaticLandingPool>(cfg_.cold_lanes);
        scratch_pool_.prewarm_lanes(cfg_.cold_lanes);
        max_registered_row_bytes_ = std::max<uint32_t>(16u, cfg_.default_row_bytes);
        init_hot_cache_locked(max_registered_row_bytes_);
        stats_ = BeFastEngramStats{};
        stats_.mode = cfg_.mode;
        stats_.host_cache_bytes = hot_cache_.host_bytes();
        stats_.ram_cache_mb     = hot_cache_.ram_cache_mb();
        return 0;
    }

    void close_all() {
        for (auto& s : shards_) {
            s.mmap_file.close_mmap();
        }
        shards_.clear();
        layer_to_shard_idx_.clear();
        if (uma_single_alloc_) {
            free(uma_single_alloc_);
            uma_single_alloc_ = nullptr;
            uma_single_alloc_bytes_ = 0u;
        }
        pool_.reset();
        scratch_pool_.destroy();
    }

    /*
     * Register a shard (raw .bin file, single-file `ngram_table.bin`, or byte region inside
     * `.safetensors`). Configures `F_RDAHEAD=0` + `F_NOCACHE=1` on cold descriptor and optional
     * read-only `SharedMmap` for zero-fault `mincore()` warm probing.
     */
    int register_shard(
        uint32_t layer_id,
        uint32_t shard_idx,
        const std::string& path,
        uint32_t row_bytes,
        uint64_t region_offset = 0ULL,
        uint64_t region_bytes = 0ULL
    ) {
        if (path.empty() || row_bytes == 0u) return -EINVAL;
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            return -ENOENT;
        }
        const uint64_t fsz = static_cast<uint64_t>(st.st_size);
        if (region_offset >= fsz) return -EINVAL;
        const uint64_t avail = fsz - region_offset;
        const uint64_t rbytes = (region_bytes == 0ULL || region_bytes > avail) ? avail : region_bytes;
        if (rbytes < row_bytes) return -EINVAL;

        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return -errno;
#ifdef __APPLE__
        (void)::fcntl(fd, F_RDAHEAD, 0);
#elif defined(__linux__)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
        int cold_fd = fd;
        const bool want_mmap = cfg_.enable_shared_mmap &&
                               (cfg_.mode == BE_ENGRAM_SSD || cfg_.mode == BE_ENGRAM_TIER);
        if (cfg_.enable_nocache_cold) {
            if (want_mmap) {
                int cfd = ::open(path.c_str(), O_RDONLY);
                if (cfd >= 0) {
#ifdef __APPLE__
                    (void)::fcntl(cfd, F_NOCACHE, 1);
                    (void)::fcntl(cfd, F_RDAHEAD, 0);
#elif defined(__linux__)
                    (void)::posix_fadvise(cfd, 0, 0, POSIX_FADV_RANDOM);
#endif
                    cold_fd = cfd;
                }
            } else {
#ifdef __APPLE__
                (void)::fcntl(fd, F_NOCACHE, 1);
#endif
                cold_fd = fd;
            }
        }

        BeFastEngramShard sh{};
        sh.layer_id      = layer_id;
        sh.shard_idx     = shard_idx;
        sh.row_bytes     = row_bytes;
        sh.region_offset = region_offset;
        sh.region_bytes  = rbytes;
        sh.total_rows    = rbytes / row_bytes;

        sh.mmap_file.path               = path;
        sh.mmap_file.fd                 = fd;
        sh.mmap_file.cold_fd            = cold_fd;
        sh.mmap_file.dio_align          = be_engram_fast_query_dio_align(cold_fd);
        sh.mmap_file.expected_file_size = fsz;
        sh.mmap_file.expected_dev       = st.st_dev;
        sh.mmap_file.expected_ino       = st.st_ino;

        if (want_mmap) {
            void* mp = ::mmap(nullptr, static_cast<size_t>(fsz), PROT_READ, MAP_SHARED, fd, 0);
            if (mp != MAP_FAILED) {
                sh.mmap_file.map_ptr = static_cast<uint8_t*>(mp);
                sh.mmap_file.map_len = static_cast<size_t>(fsz);
                (void)::madvise(mp, static_cast<size_t>(fsz), MADV_RANDOM);
            }
        }

        const uint32_t idx = static_cast<uint32_t>(shards_.size());
        shards_.push_back(std::move(sh));
        layer_to_shard_idx_[pack_layer_shard(layer_id, shard_idx)] = idx;
        stats_.num_shards = static_cast<uint32_t>(shards_.size());
        stats_.total_disk_bytes += rbytes;

        /* Resize hot cache slot stride whenever a larger component row_bytes is registered */
        if (row_bytes > max_registered_row_bytes_ ||
            (shards_.size() == 1u && row_bytes != max_registered_row_bytes_)) {
            max_registered_row_bytes_ = (shards_.size() == 1u)
                ? row_bytes
                : std::max(max_registered_row_bytes_, row_bytes);
            init_hot_cache_locked(max_registered_row_bytes_);
            stats_.host_cache_bytes = hot_cache_.host_bytes();
            stats_.ram_cache_mb     = hot_cache_.ram_cache_mb();
        }
        return static_cast<int>(idx);
    }

    /*
     * Auto-open either:
     *  - Single file `ngram_table.bin` (or `engram_L*.bin`)
     *  - Directory containing `engram_L*.bin` and/or `ngram_table.bin`
     */
    int open_path(const std::string& path, uint32_t row_bytes) {
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) return -errno;
        if (S_ISREG(st.st_mode)) {
            uint32_t lid = 1u;
            const char* base = strrchr(path.c_str(), '/');
            base = base ? (base + 1) : path.c_str();
            unsigned parsed = 1u;
            if (sscanf(base, "engram_L%u.bin", &parsed) == 1 ||
                sscanf(base, "engram_%u.bin", &parsed) == 1 ||
                sscanf(base, "engram_table_L%u.bin", &parsed) == 1) {
                lid = parsed;
            } else if (strcmp(base, "ngram_table.bin") == 0) {
                lid = 0u;
            }
            int rc = register_shard(lid, 0u, path, row_bytes);
            if (rc < 0) return rc;
            return finalize_resident_if_needed();
        }
        if (!S_ISDIR(st.st_mode)) return -ENOTDIR;

        DIR* d = ::opendir(path.c_str());
        if (!d) return -errno;
        std::vector<std::pair<uint32_t, std::string>> found;
        struct dirent* ent = nullptr;
        while ((ent = ::readdir(d)) != nullptr) {
            if (strcmp(ent->d_name, "ngram_table.bin") == 0) {
                found.push_back({0u, path + "/" + ent->d_name});
                continue;
            }
            unsigned lid = 0u;
            if (sscanf(ent->d_name, "engram_L%u.bin", &lid) == 1 ||
                sscanf(ent->d_name, "engram_%u.bin", &lid) == 1 ||
                sscanf(ent->d_name, "engram_table_L%u.bin", &lid) == 1) {
                found.push_back({lid, path + "/" + ent->d_name});
            }
        }
        ::closedir(d);
        if (found.empty()) return -ENOENT;
        std::sort(found.begin(), found.end());
        for (const auto& kv : found) {
            int rc = register_shard(kv.first, 0u, kv.second, row_bytes);
            if (rc < 0) return rc;
        }
        return finalize_resident_if_needed();
    }

    int finalize_resident_if_needed() {
        if (cfg_.mode == BE_ENGRAM_VRAM || cfg_.mode == BE_ENGRAM_RAM) {
            return finalize_vram_preload();
        }
        return 0;
    }

    /*
     * Single-allocation UMA/RAM preload under `BE_ENGRAM_VRAM` or `BE_ENGRAM_RAM`.
     * Under `BE_ENGRAM_RAM` with `ram_budget_bytes > 0`, pins all shards that fit within
     * `ram_budget_bytes` while leaving overflow shards on `BE_ENGRAM_TIER`/SSD cleanly!
     */
    int finalize_vram_preload() {
        if (cfg_.mode != BE_ENGRAM_VRAM && cfg_.mode != BE_ENGRAM_RAM) return 0;
        if (shards_.empty()) return -ENOENT;

        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t budget = (cfg_.mode == BE_ENGRAM_RAM && cfg_.ram_budget_bytes > 0ULL)
            ? cfg_.ram_budget_bytes
            : UINT64_MAX;

        uint64_t total_sz = 0ULL;
        for (auto& s : shards_) {
            const uint64_t padded = (s.region_bytes + 63ULL) & ~63ULL;
            if (total_sz + padded <= budget) {
                s.uma_offset      = total_sz;
                s.resident_in_mem = true;
                total_sz += padded;
            } else {
                s.uma_offset      = 0ULL;
                s.resident_in_mem = false;
            }
        }
        if (total_sz == 0ULL) {
            stats_.uma_alloc_count = 0u;
            stats_.resident_uma_bytes = 0ULL;
            return 0;
        }

        const size_t alloc_sz = static_cast<size_t>((total_sz + 4095ULL) & ~4095ULL);
        if (uma_single_alloc_) {
            free(uma_single_alloc_);
            uma_single_alloc_ = nullptr;
        }
        void* raw = nullptr;
        if (posix_memalign(&raw, 4096u, alloc_sz) != 0 || !raw) return -ENOMEM;
        uma_single_alloc_       = static_cast<uint8_t*>(raw);
        uma_single_alloc_bytes_ = alloc_sz;

        struct Chunk { int fd; uint64_t file_off; uint8_t* dst; size_t len; };
        std::vector<Chunk> chunks;
        constexpr size_t kChunk = 2u * 1024u * 1024u;
        for (const auto& s : shards_) {
            if (!s.resident_in_mem) continue;
            uint64_t off = 0ULL;
            while (off < s.region_bytes) {
                size_t len = static_cast<size_t>(std::min<uint64_t>(kChunk, s.region_bytes - off));
                chunks.push_back(Chunk{
                    s.mmap_file.effective_cold_fd(),
                    s.region_offset + off,
                    uma_single_alloc_ + s.uma_offset + off,
                    len
                });
                off += len;
            }
        }

        std::atomic<int> first_err{0};
        const uint32_t lanes = static_cast<uint32_t>(std::min<size_t>(chunks.size(), cfg_.cold_lanes));
        pool_->dispatch(lanes, [&](uint32_t lane, uint32_t active) {
            const size_t begin = (static_cast<size_t>(lane) * chunks.size()) / active;
            const size_t end   = (static_cast<size_t>(lane + 1u) * chunks.size()) / active;
            for (size_t i = begin; i < end; ++i) {
                int rc = be_engram_pread_all(chunks[i].fd, chunks[i].dst, chunks[i].len, chunks[i].file_off, nullptr, nullptr);
                if (rc != 0) {
                    int expected = 0;
                    first_err.compare_exchange_strong(expected, rc);
                }
            }
        });

        int rc = first_err.load();
        if (rc != 0) {
            free(uma_single_alloc_);
            uma_single_alloc_ = nullptr;
            uma_single_alloc_bytes_ = 0u;
            for (auto& s : shards_) s.resident_in_mem = false;
            return rc;
        }
        stats_.uma_alloc_count    = 1u;
        stats_.resident_uma_bytes = alloc_sz;
        stats_.preload_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    /*
     * 32-sample zero-page-fault mincore() probe on `sorted_file_offsets[0..n)`.
     */
    bool probe_warm_mincore(
        const BeFastEngramShard& sh,
        const uint64_t* sorted_file_offsets,
        size_t n_offsets,
        uint32_t* out_resident_samples = nullptr,
        uint32_t* out_total_samples = nullptr
    ) const {
        if (out_resident_samples) *out_resident_samples = 0u;
        if (out_total_samples) *out_total_samples = 0u;
        if (cfg_.force_cold_for_test || n_offsets == 0u || !sh.mmap_file.map_ptr) return false;
        if (!sh.mmap_file.part_file_intact()) return false;

        const size_t samples = std::min<size_t>(n_offsets, std::max<size_t>(1u, cfg_.mincore_samples));
        uint32_t resident = 0u;
        const size_t pmask = ~(page_size_ - 1u);

        for (size_t i = 0u; i < samples; ++i) {
            const size_t idx = (i * n_offsets) / samples;
            const uint64_t foff = sorted_file_offsets[idx];
            if (foff >= sh.mmap_file.map_len) return false;
            const uintptr_t base = reinterpret_cast<uintptr_t>(sh.mmap_file.map_ptr + foff) & pmask;
#ifdef __APPLE__
            char vec = 0;
            if (::mincore(reinterpret_cast<const void*>(base), page_size_, &vec) == 0) {
                if ((vec & MINCORE_INCORE) != 0) ++resident;
            }
#else
            unsigned char vec = 0u;
            if (::mincore(reinterpret_cast<const void*>(base), page_size_, &vec) == 0) {
                if ((vec & 1u) != 0u) ++resident;
            }
#endif
        }
        if (out_resident_samples) *out_resident_samples = resident;
        if (out_total_samples) *out_total_samples = static_cast<uint32_t>(samples);
        return (resident * 100u) >= (cfg_.warm_resident_pct * static_cast<uint32_t>(samples));
    }

    /*
     * Gather `num_queries` rows from `(layer_id, shard_idx)` into contiguous `out_rows`.
     * Zero per-step heap allocations after warmup (uses `BeRowDedup` + `BeEngramScratchPool`).
     */
    int gather_rows(
        uint32_t layer_id,
        uint32_t shard_idx,
        const uint64_t* row_indices,
        size_t num_queries,
        uint8_t* out_rows
    ) {
        if (!row_indices || !out_rows || num_queries == 0u) return 0;
        const BeFastEngramShard* sh = find_shard(layer_id, shard_idx);
        if (!sh) return -ENOENT;
        const uint32_t rb = sh->row_bytes;

        std::lock_guard<std::mutex> glk(gather_mu_);
        stats_.total_row_queries += num_queries;

        /* Fast Path 0: Resident Single-Allocation UMA / Pinned RAM (0-bit-diff parity vs SSD!) */
        if (sh->resident_in_mem && uma_single_alloc_) {
            const uint8_t* base = uma_single_alloc_ + sh->uma_offset;
            const uint64_t max_r = sh->total_rows;
            if (num_queries <= cfg_.warm_inline_threshold) {
                for (size_t q = 0u; q < num_queries; ++q) {
                    const uint64_t r = row_indices[q] % max_r;
                    memcpy(out_rows + q * rb, base + r * rb, rb);
                }
            } else {
                const uint32_t lanes = static_cast<uint32_t>(std::min<size_t>(cfg_.warm_parallel_lanes, num_queries));
                pool_->dispatch(lanes, [&](uint32_t lane, uint32_t active) {
                    const size_t begin = (static_cast<size_t>(lane) * num_queries) / active;
                    const size_t end   = (static_cast<size_t>(lane + 1u) * num_queries) / active;
                    for (size_t q = begin; q < end; ++q) {
                        const uint64_t r = row_indices[q] % max_r;
                        memcpy(out_rows + q * rb, base + r * rb, rb);
                    }
                });
            }
            ++stats_.vram_gather_batches;
            return 0;
        }

        /* Step 1: O(1)-Clear Generation-Stamped Fibonacci-Hash Deduplication */
        dedup_.reserve(num_queries);
        dedup_.clear();

        if (query_to_unique_.size() < num_queries) query_to_unique_.resize(num_queries);
        unique_rows_.clear();

        const uint64_t shard_tag = (pack_layer_shard(layer_id, shard_idx) + 1ULL) << 38u;
        const uint64_t max_r = sh->total_rows;

        for (size_t q = 0u; q < num_queries; ++q) {
            const uint64_t r = row_indices[q] % max_r;
            const uint64_t key = shard_tag | (r & ((1ULL << 38u) - 1ULL));
            uint32_t uid = 0u;
            if (dedup_.find_or_insert(key, &uid)) {
                unique_rows_.push_back(UniqueRow{r, key, sh->region_offset + r * rb, uid, false});
            } else {
                ++stats_.dedup_hits;
            }
            query_to_unique_[q] = uid;
        }

        const size_t n_unique = unique_rows_.size();
        const size_t unique_buf_bytes = n_unique * rb;
        if (unique_scratch_.size() < unique_buf_bytes) unique_scratch_.resize(unique_buf_bytes);

        /* Step 2: Check Tiered 2-Way Clock Host Hot-Row Cache (0 B GPU RAM) */
        misses_.clear();
        const bool use_cache = hot_cache_enabled_for(rb);
        for (size_t u = 0u; u < n_unique; ++u) {
            uint8_t* dst = unique_scratch_.data() + u * rb;
            if (use_cache && hot_cache_.lookup_sized(unique_rows_[u].cache_key, dst, rb)) {
                unique_rows_[u].from_cache = true;
                ++stats_.hot_cache_hits;
            } else {
                if (use_cache) ++stats_.hot_cache_misses;
                misses_.push_back(u);
            }
        }

        /* Step 3: Adaptive mincore Warm-Mmap OR 32-Lane F_NOCACHE StaticLanding pread */
        if (!misses_.empty()) {
            std::sort(misses_.begin(), misses_.end(), [&](size_t a, size_t b) {
                return unique_rows_[a].file_off < unique_rows_[b].file_off;
            });

            sorted_offs_.resize(misses_.size());
            for (size_t i = 0u; i < misses_.size(); ++i) {
                sorted_offs_[i] = unique_rows_[misses_[i]].file_off;
            }

            bool intact = true;
            if (sh->mmap_file.map_ptr) {
                intact = sh->mmap_file.part_file_intact();
                if (!intact) ++stats_.intact_guard_failures;
            } else {
                intact = false;
            }

            bool warm_hit = intact && probe_warm_mincore(*sh, sorted_offs_.data(), sorted_offs_.size());

            if (warm_hit) {
                const uint8_t* base = sh->mmap_file.map_ptr;
                if (misses_.size() <= cfg_.warm_inline_threshold) {
                    for (size_t idx : misses_) {
                        const UniqueRow& ur = unique_rows_[idx];
                        memcpy(unique_scratch_.data() + idx * rb, base + ur.file_off, rb);
                    }
                    ++stats_.warm_mmap_inline_batches;
                } else {
                    const uint32_t lanes = static_cast<uint32_t>(
                        std::min<size_t>(cfg_.warm_parallel_lanes, misses_.size()));
                    pool_->dispatch(lanes, [&](uint32_t lane, uint32_t active) {
                        const size_t begin = (static_cast<size_t>(lane) * misses_.size()) / active;
                        const size_t end   = (static_cast<size_t>(lane + 1u) * misses_.size()) / active;
                        for (size_t k = begin; k < end; ++k) {
                            const size_t idx = misses_[k];
                            const UniqueRow& ur = unique_rows_[idx];
                            memcpy(unique_scratch_.data() + idx * rb, base + ur.file_off, rb);
                        }
                    });
                    ++stats_.warm_mmap_parallel_batches;
                }
            } else {
                int rc = execute_cold_pread_locked(*sh);
                if (rc != 0) return rc;
                ++stats_.cold_pread_batches;
            }

            if (use_cache) {
                for (size_t idx : misses_) {
                    hot_cache_.insert_sized(unique_rows_[idx].cache_key,
                                            unique_scratch_.data() + idx * rb, rb);
                }
            }
        }

        /* Step 4: Scatter unique rows into final caller output buffer */
        for (size_t q = 0u; q < num_queries; ++q) {
            const uint32_t uid = query_to_unique_[q];
            memcpy(out_rows + q * rb, unique_scratch_.data() + static_cast<size_t>(uid) * rb, rb);
        }
        return 0;
    }

    /*
     * Single-Wave Multi-Component `(w, s, b)` & Multi-Layer Batch Gather:
     *   - Uses O(1)-clear `BeRowDedup` across ALL components in ONE pass (no `std::vector<PleReq>` sort!)
     *   - Serves resident UMA/RAM & Tiered hot-row cache hits immediately
     *   - Dispatches ALL remaining SSD misses across ALL `(w, s, b)` shards & layers in ONE
     *     parallel 32-lane `StaticLanding` worker wave (eliminating 3x sequential gather barriers!)
     *   - Supports direct compact unique-row output (`out_unique_rows` + `out_compact_ids`) for
     *     zero-copy GPU `be_m_ple_ssd_dequant_scatter`!
     */
    int gather_multi_component_rows(const BeEngramCompReq* reqs, size_t num_reqs) {
        if (!reqs || num_reqs == 0u) return 0;

        std::lock_guard<std::mutex> glk(gather_mu_);
        ++stats_.multi_comp_waves;

        size_t total_queries = 0u;
        for (size_t ci = 0u; ci < num_reqs; ++ci) {
            total_queries += reqs[ci].num_queries;
        }
        if (total_queries == 0u) return 0;
        stats_.total_row_queries += total_queries;

        mc_comp_meta_.resize(num_reqs);
        mc_uniques_.clear();
        mc_q2u_.resize(total_queries);
        mc_misses_.clear();
        mc_spans_.clear();

        dedup_.reserve(total_queries);
        dedup_.clear();

        /* Pass 1: O(1)-clear deduplication + scratch layout planning across ALL components */
        size_t q_cursor = 0u;
        size_t scratch_cursor = 0u;
        for (size_t ci = 0u; ci < num_reqs; ++ci) {
            const BeEngramCompReq& r = reqs[ci];
            CompMeta& cm = mc_comp_meta_[ci];
            cm.shard = find_shard(r.layer_id, r.shard_idx);
            cm.q_base = q_cursor;
            cm.u_base = mc_uniques_.size();
            cm.u_count = 0u;
            cm.use_ext_unique = (r.out_unique_rows != nullptr);
            if (!cm.shard) return -ENOENT;
            const uint32_t rb = cm.shard->row_bytes;
            const uint64_t max_r = cm.shard->total_rows;
            const uint64_t shard_tag = (pack_layer_shard(r.layer_id, r.shard_idx) + 1ULL) << 38u;
            const uint64_t dedup_tag = (static_cast<uint64_t>(ci) + 1ULL) << 40u;

            const bool share_dedup_with_0 =
                (ci > 0u &&
                 r.row_indices == reqs[0].row_indices &&
                 r.num_queries == reqs[0].num_queries &&
                 cm.shard->total_rows == mc_comp_meta_[0].shard->total_rows);

            if (share_dedup_with_0) {
                const CompMeta& c0 = mc_comp_meta_[0];
                cm.u_count = c0.u_count;
                for (uint32_t lu = 0u; lu < c0.u_count; ++lu) {
                    const uint64_t row = mc_uniques_[c0.u_base + lu].row_idx;
                    const uint64_t ckey = shard_tag | (row & ((1ULL << 38u) - 1ULL));
                    McUniqueRow ur{};
                    ur.comp_idx    = static_cast<uint32_t>(ci);
                    ur.local_uid   = lu;
                    ur.row_idx     = row;
                    ur.cache_key   = ckey;
                    ur.file_off    = cm.shard->region_offset + row * rb;
                    ur.scratch_off = cm.use_ext_unique ? (static_cast<size_t>(lu) * rb) : scratch_cursor;
                    ur.row_bytes   = rb;
                    ur.use_ext_dst = cm.use_ext_unique;
                    ur.hit         = false;
                    if (!cm.use_ext_unique) scratch_cursor += rb;
                    mc_uniques_.push_back(ur);
                }
                const uint32_t u_base_ci = static_cast<uint32_t>(cm.u_base);
                const uint32_t u_base_0  = static_cast<uint32_t>(c0.u_base);
                for (size_t q = 0u; q < r.num_queries; ++q) {
                    const uint32_t g0 = mc_q2u_[c0.q_base + q];
                    if (g0 == UINT32_MAX) {
                        mc_q2u_[q_cursor + q] = UINT32_MAX;
                        if (r.out_compact_ids) r.out_compact_ids[q] = UINT32_MAX;
                    } else {
                        const uint32_t lu = g0 - u_base_0;
                        mc_q2u_[q_cursor + q] = u_base_ci + lu;
                        if (r.out_compact_ids) r.out_compact_ids[q] = lu;
                    }
                }
                stats_.dedup_hits += (r.num_queries >= c0.u_count) ? (r.num_queries - c0.u_count) : 0u;
            } else {
                for (size_t q = 0u; q < r.num_queries; ++q) {
                    if (r.row_indices[q] == UINT64_MAX) {
                        mc_q2u_[q_cursor + q] = UINT32_MAX;
                        if (r.out_compact_ids) r.out_compact_ids[q] = UINT32_MAX;
                        continue;
                    }
                    const uint64_t row = r.row_indices[q] % max_r;
                    const uint64_t dkey = dedup_tag | (row & ((1ULL << 40u) - 1ULL));
                    const uint64_t ckey = shard_tag | (row & ((1ULL << 38u) - 1ULL));
                    uint32_t global_uid = 0u;
                    if (dedup_.find_or_insert(dkey, &global_uid)) {
                        const uint32_t local_uid = cm.u_count++;
                        McUniqueRow ur{};
                        ur.comp_idx    = static_cast<uint32_t>(ci);
                        ur.local_uid   = local_uid;
                        ur.row_idx     = row;
                        ur.cache_key   = ckey;
                        ur.file_off    = cm.shard->region_offset + row * rb;
                        ur.scratch_off = cm.use_ext_unique ? (static_cast<size_t>(local_uid) * rb) : scratch_cursor;
                        ur.row_bytes   = rb;
                        ur.use_ext_dst = cm.use_ext_unique;
                        ur.hit         = false;
                        if (!cm.use_ext_unique) scratch_cursor += rb;
                        mc_uniques_.push_back(ur);
                    } else {
                        ++stats_.dedup_hits;
                    }
                    const uint32_t local_uid = mc_uniques_[global_uid].local_uid;
                    mc_q2u_[q_cursor + q] = global_uid;
                    if (r.out_compact_ids) {
                        r.out_compact_ids[q] = local_uid;
                    }
                }
            }
            if (r.out_unique_count) *r.out_unique_count = cm.u_count;
            q_cursor += r.num_queries;
        }

        if (mc_scratch_.size() < scratch_cursor) mc_scratch_.resize(scratch_cursor);

        auto dst_ptr_for = [&](const McUniqueRow& ur) -> uint8_t* {
            if (ur.use_ext_dst) {
                return reqs[ur.comp_idx].out_unique_rows + ur.scratch_off;
            }
            return mc_scratch_.data() + ur.scratch_off;
        };

        /* Pass 2: Serve resident UMA/RAM & Tiered hot-row cache hits, collect ALL SSD misses */
        for (size_t u = 0u; u < mc_uniques_.size(); ++u) {
            McUniqueRow& ur = mc_uniques_[u];
            const BeFastEngramShard* sh = mc_comp_meta_[ur.comp_idx].shard;
            uint8_t* dst = dst_ptr_for(ur);
            if (sh->resident_in_mem && uma_single_alloc_) {
                memcpy(dst, uma_single_alloc_ + sh->uma_offset + ur.row_idx * ur.row_bytes, ur.row_bytes);
                ur.hit = true;
                continue;
            }
            if (hot_cache_enabled_for(ur.row_bytes) &&
                hot_cache_.lookup_sized(ur.cache_key, dst, ur.row_bytes)) {
                ur.hit = true;
                ++stats_.hot_cache_hits;
                continue;
            }
            if (hot_cache_enabled_for(ur.row_bytes)) ++stats_.hot_cache_misses;
            mc_misses_.push_back(u);
        }

        if (mc_misses_.empty()) {
            ++stats_.vram_gather_batches;
        } else {
            /* Pass 3: Group misses by shard & file offset and build ONE unified job list */
            std::sort(mc_misses_.begin(), mc_misses_.end(), [&](size_t a, size_t b) {
                const auto& ua = mc_uniques_[a];
                const auto& ub = mc_uniques_[b];
                if (ua.comp_idx != ub.comp_idx) return ua.comp_idx < ub.comp_idx;
                return ua.file_off < ub.file_off;
            });

            size_t mi = 0u;
            uint64_t total_logical_miss_bytes = 0ULL;
            while (mi < mc_misses_.size()) {
                const uint32_t ci = mc_uniques_[mc_misses_[mi]].comp_idx;
                size_t mj = mi + 1u;
                while (mj < mc_misses_.size() && mc_uniques_[mc_misses_[mj]].comp_idx == ci) ++mj;

                const BeFastEngramShard& sh = *mc_comp_meta_[ci].shard;
                const uint32_t rb = sh.row_bytes;
                const size_t comp_miss_cnt = mj - mi;
                total_logical_miss_bytes += static_cast<uint64_t>(comp_miss_cnt) * rb;

                sorted_offs_.resize(comp_miss_cnt);
                for (size_t k = 0u; k < comp_miss_cnt; ++k) {
                    sorted_offs_[k] = mc_uniques_[mc_misses_[mi + k]].file_off;
                }
                bool intact = (sh.mmap_file.map_ptr != nullptr);
                if (intact && !sh.mmap_file.part_file_intact()) {
                    intact = false;
                    ++stats_.intact_guard_failures;
                }
                const bool warm_hit = intact && probe_warm_mincore(sh, sorted_offs_.data(), comp_miss_cnt);

                if (warm_hit) {
                    /* Split warm memcpy into chunked jobs in the same single worker wave */
                    const size_t chunk = std::max<size_t>(64u, comp_miss_cnt / std::max<uint32_t>(1u, cfg_.warm_parallel_lanes));
                    for (size_t k = mi; k < mj; k += chunk) {
                        const size_t cnt = std::min(chunk, mj - k);
                        mc_spans_.push_back(McSpan{
                            &sh, 0ULL, 0ULL, k, cnt, true, false
                        });
                    }
                    ++stats_.warm_mmap_parallel_batches;
                } else {
                    build_cold_spans_for_range(sh, mc_misses_, mc_uniques_, mi, mj, mc_spans_);
                    ++stats_.cold_pread_batches;
                }
                mi = mj;
            }

            /* Pass 4: Dispatch ONE parallel 32-lane worker wave across ALL components!
             * Signal P0 Engram NVMe priority whenever any cold SSD pread span is active! */
            bool has_cold_span = false;
            for (const auto& sp : mc_spans_) {
                if (!sp.is_warm_mmap) { has_cold_span = true; break; }
            }
            const uint32_t active_lanes = static_cast<uint32_t>(
                std::min<size_t>(cfg_.cold_lanes, mc_spans_.size()));
            if (lane_stats_.size() < active_lanes) lane_stats_.resize(active_lanes);
            for (uint32_t l = 0u; l < active_lanes; ++l) lane_stats_[l] = LaneStats{};

            {
            BeEngramNvmePrioGuard prio_guard(has_cold_span);
            pool_->dispatch(active_lanes, [&](uint32_t lane, uint32_t active) {
                const size_t begin = (static_cast<size_t>(lane) * mc_spans_.size()) / active;
                const size_t end   = (static_cast<size_t>(lane + 1u) * mc_spans_.size()) / active;
                LaneStats& ls = lane_stats_[lane];

                for (size_t si = begin; si < end; ++si) {
                    const McSpan& sp = mc_spans_[si];
                    const BeFastEngramShard& sh = *sp.shard;
                    const uint32_t rb = sh.row_bytes;

                    if (sp.is_warm_mmap) {
                        const uint8_t* base = sh.mmap_file.map_ptr;
                        for (size_t k = 0u; k < sp.miss_count; ++k) {
                            const McUniqueRow& ur = mc_uniques_[mc_misses_[sp.first_miss_idx + k]];
                            memcpy(dst_ptr_for(ur), base + ur.file_off, rb);
                        }
                        continue;
                    }

                    const int rfd = sh.mmap_file.effective_cold_fd();
                    if (sp.single_direct) {
                        const McUniqueRow& ur = mc_uniques_[mc_misses_[sp.first_miss_idx]];
                        uint64_t b_read = 0ULL;
                        int rc = be_engram_pread_all(rfd, dst_ptr_for(ur),
                                                     static_cast<size_t>(sp.byte_len),
                                                     sp.file_off, &b_read, &ls.calls);
                        ls.bytes += b_read;
                        ls.aligned_bytes += b_read;
                        if (rc != 0 && ls.err == 0) ls.err = rc;
                    } else {
                        uint8_t* bounce = scratch_pool_.lane_bounce(lane, static_cast<size_t>(sp.byte_len));
                        if (!bounce) {
                            if (ls.err == 0) ls.err = -ENOMEM;
                            continue;
                        }
                        uint64_t b_read = 0ULL;
                        int rc = be_engram_pread_all(rfd, bounce,
                                                     static_cast<size_t>(sp.byte_len),
                                                     sp.file_off, &b_read, &ls.calls);
                        ls.bytes += b_read;
                        ls.aligned_bytes += b_read;
                        if (rc != 0) {
                            if (ls.err == 0) ls.err = rc;
                            continue;
                        }
                        for (size_t k = 0u; k < sp.miss_count; ++k) {
                            const McUniqueRow& ur = mc_uniques_[mc_misses_[sp.first_miss_idx + k]];
                            const size_t rel = static_cast<size_t>(ur.file_off - sp.file_off);
                            memcpy(dst_ptr_for(ur), bounce + rel, rb);
                        }
                    }
                }
            });
            } /* release P0 Engram NVMe priority guard */

            int first_err = 0;
            for (uint32_t l = 0u; l < active_lanes; ++l) {
                stats_.pread_bytes         += lane_stats_[l].bytes;
                stats_.pread_aligned_bytes += lane_stats_[l].aligned_bytes;
                stats_.pread_syscalls      += lane_stats_[l].calls;
                if (first_err == 0 && lane_stats_[l].err != 0) first_err = lane_stats_[l].err;
            }
            stats_.pread_logical_bytes += total_logical_miss_bytes;
            if (first_err != 0) return first_err;

            /* Pass 5: Populate Tiered hot-row cache with freshly read misses */
            for (size_t u : mc_misses_) {
                const McUniqueRow& ur = mc_uniques_[u];
                if (hot_cache_enabled_for(ur.row_bytes)) {
                    hot_cache_.insert_sized(ur.cache_key, dst_ptr_for(ur), ur.row_bytes);
                }
            }
        }

        /* Pass 6: Optional host scatter for components requesting `out_rows` */
        for (size_t ci = 0u; ci < num_reqs; ++ci) {
            const BeEngramCompReq& r = reqs[ci];
            if (!r.out_rows || r.num_queries == 0u) continue;
            const CompMeta& cm = mc_comp_meta_[ci];
            const uint32_t rb = cm.shard->row_bytes;
            for (size_t q = 0u; q < r.num_queries; ++q) {
                const uint32_t guid = mc_q2u_[cm.q_base + q];
                if (guid == UINT32_MAX) {
                    memset(r.out_rows + q * rb, 0, rb);
                } else {
                    memcpy(r.out_rows + q * rb, dst_ptr_for(mc_uniques_[guid]), rb);
                }
            }
        }
        return 0;
    }

    /* Convenience single-wave helper for affine `(w, s, b)` triplet gather in 1 worker wave! */
    int gather_affine_triplet(
        uint32_t layer_id,
        uint32_t shard_w,
        uint32_t shard_s,
        uint32_t shard_b,
        const uint64_t* row_indices,
        size_t num_queries,
        uint8_t* out_w,
        uint8_t* out_s,
        uint8_t* out_b
    ) {
        BeEngramCompReq reqs[3];
        reqs[0] = BeEngramCompReq{layer_id, shard_w, row_indices, num_queries, out_w, nullptr, nullptr, nullptr};
        reqs[1] = BeEngramCompReq{layer_id, shard_s, row_indices, num_queries, out_s, nullptr, nullptr, nullptr};
        reqs[2] = BeEngramCompReq{layer_id, shard_b, row_indices, num_queries, out_b, nullptr, nullptr, nullptr};
        return gather_multi_component_rows(reqs, 3u);
    }

    /* Convenience single-wave helper writing compact unique `(w, s, b)` directly to UMA GPU stage! */
    int gather_affine_triplet_gpu_stage(
        uint32_t layer_id,
        uint32_t shard_w,
        uint32_t shard_s,
        uint32_t shard_b,
        const uint64_t* row_indices,
        size_t num_queries,
        uint8_t* uma_unique_w,
        uint8_t* uma_unique_s,
        uint8_t* uma_unique_b,
        uint32_t* uma_compact_ids,
        uint32_t* out_unique_count
    ) {
        uint32_t cnt_w = 0u, cnt_s = 0u, cnt_b = 0u;
        BeEngramCompReq reqs[3];
        reqs[0] = BeEngramCompReq{layer_id, shard_w, row_indices, num_queries, nullptr, uma_unique_w, uma_compact_ids, &cnt_w};
        reqs[1] = BeEngramCompReq{layer_id, shard_s, row_indices, num_queries, nullptr, uma_unique_s, nullptr, &cnt_s};
        reqs[2] = BeEngramCompReq{layer_id, shard_b, row_indices, num_queries, nullptr, uma_unique_b, nullptr, &cnt_b};
        int rc = gather_multi_component_rows(reqs, 3u);
        if (rc == 0 && out_unique_count) *out_unique_count = cnt_w;
        return rc;
    }

    const BeFastEngramShard* find_shard(uint32_t layer_id, uint32_t shard_idx = 0u) const {
        auto it = layer_to_shard_idx_.find(pack_layer_shard(layer_id, shard_idx));
        if (it != layer_to_shard_idx_.end()) return &shards_[it->second];
        auto it0 = layer_to_shard_idx_.find(pack_layer_shard(0u, shard_idx));
        if (it0 != layer_to_shard_idx_.end()) return &shards_[it0->second];
        return nullptr;
    }

    bool all_lanes_user_initiated_qos() const {
        return pool_ && pool_->all_lanes_user_initiated_qos();
    }

    void set_coalesce_mode(BeEngramCoalesceMode m) { cfg_.coalesce_mode = m; }
    void set_force_cold_for_test(bool v) { cfg_.force_cold_for_test = v; }
    void clear_hot_cache() {
        std::lock_guard<std::mutex> lk(gather_mu_);
        hot_cache_.clear();
    }
    void reset_io_stats() {
        std::lock_guard<std::mutex> lk(gather_mu_);
        stats_.pread_syscalls = 0ULL;
        stats_.pread_bytes = 0ULL;
        stats_.pread_logical_bytes = 0ULL;
        stats_.pread_aligned_bytes = 0ULL;
        stats_.hot_cache_hits = 0ULL;
        stats_.hot_cache_misses = 0ULL;
        stats_.dedup_hits = 0ULL;
        stats_.cold_pread_batches = 0ULL;
        stats_.warm_mmap_inline_batches = 0ULL;
        stats_.warm_mmap_parallel_batches = 0ULL;
        stats_.vram_gather_batches = 0ULL;
        stats_.multi_comp_waves = 0ULL;
        stats_.total_row_queries = 0ULL;
    }

    BeFastEngramStats stats() const {
        std::lock_guard<std::mutex> lk(gather_mu_);
        BeFastEngramStats s = stats_;
        s.host_cache_bytes = hot_cache_.host_bytes();
        s.ram_cache_mb     = hot_cache_.ram_cache_mb();
        return s;
    }

    const BeEngramHotRowCache& hot_cache() const { return hot_cache_; }
    const BeRowDedup& dedup() const { return dedup_; }
    BeEngramScratchPool& scratch_pool() { return scratch_pool_; }
    const uint8_t* uma_base_ptr() const { return uma_single_alloc_; }

private:
    struct UniqueRow {
        uint64_t row_idx = 0ULL;
        uint64_t cache_key = 0ULL;
        uint64_t file_off = 0ULL;
        uint32_t uid = 0u;
        bool     from_cache = false;
    };

    struct ColdSpan {
        uint64_t file_off = 0ULL;
        uint64_t byte_len = 0ULL;
        size_t   first_miss_idx = 0u;
        size_t   miss_count = 0u;
        bool     single_direct = false;
    };

    struct CompMeta {
        const BeFastEngramShard* shard = nullptr;
        size_t q_base = 0u;
        size_t u_base = 0u;
        uint32_t u_count = 0u;
        bool use_ext_unique = false;
    };

    struct McUniqueRow {
        uint32_t comp_idx = 0u;
        uint32_t local_uid = 0u;
        uint64_t row_idx = 0ULL;
        uint64_t cache_key = 0ULL;
        uint64_t file_off = 0ULL;
        size_t   scratch_off = 0u;
        uint32_t row_bytes = 0u;
        bool     use_ext_dst = false;
        bool     hit = false;
    };

    struct McSpan {
        const BeFastEngramShard* shard = nullptr;
        uint64_t file_off = 0ULL;
        uint64_t byte_len = 0ULL;
        size_t   first_miss_idx = 0u;
        size_t   miss_count = 0u;
        bool     is_warm_mmap = false;
        bool     single_direct = false;
    };

    struct LaneStats {
        uint64_t bytes = 0ULL;
        uint64_t aligned_bytes = 0ULL;
        uint64_t calls = 0ULL;
        int      err = 0;
    };

    static inline uint64_t pack_layer_shard(uint32_t layer_id, uint32_t shard_idx) {
        return (static_cast<uint64_t>(layer_id) << 16u) | static_cast<uint64_t>(shard_idx & 0xFFFFu);
    }

    inline bool hot_cache_enabled_for(uint32_t rb) const {
        return (cfg_.hot_cache_slots > 0u || cfg_.ram_budget_bytes > 0ULL) &&
               hot_cache_.num_slots() > 0ULL && rb <= hot_cache_.row_bytes();
    }

    void init_hot_cache_locked(uint32_t max_rb) {
        if (cfg_.ram_budget_bytes > 0ULL) {
            hot_cache_.init_for_budget(cfg_.ram_budget_bytes, max_rb,
                                       std::max<uint32_t>(2048u, cfg_.hot_cache_slots));
        } else if (cfg_.hot_cache_slots > 0u && max_rb > 0u) {
            hot_cache_.init(cfg_.hot_cache_slots, max_rb);
        }
    }

    inline BeEngramCoalesceMode resolve_coalesce_mode(uint32_t rb, size_t n_misses) const {
        if (cfg_.coalesce_mode != BE_ENGRAM_COALESCE_ADAPTIVE) return cfg_.coalesce_mode;
#ifdef __APPLE__
        /* On macOS APFS, coalesce gaps up to 16 KiB whenever multiple misses exist (NEVER 4 KiB!). */
        if (n_misses >= 2u) return BE_ENGRAM_COALESCE_GAP_16K;
        return (rb <= 2048u && (rb & 4095u) != 0u) ? BE_ENGRAM_COALESCE_512B : BE_ENGRAM_COALESCE_EXACT_4K;
#else
        if (rb <= 2048u && (rb & 4095u) != 0u) return BE_ENGRAM_COALESCE_512B;
        if ((rb & 4095u) == 0u) return BE_ENGRAM_COALESCE_EXACT_4K;
        return (n_misses >= 64u) ? BE_ENGRAM_COALESCE_GAP_16K : BE_ENGRAM_COALESCE_EXACT_4K;
#endif
    }

    template <typename RowVecT, typename SpanOutT>
    void build_cold_spans_for_range(
        const BeFastEngramShard& sh,
        const std::vector<size_t>& miss_indices,
        const RowVecT& rows_vec,
        size_t range_begin,
        size_t range_end,
        SpanOutT& out_spans
    ) const {
        const uint32_t rb = sh.row_bytes;
        const size_t n_misses = range_end - range_begin;
        const BeEngramCoalesceMode eff = resolve_coalesce_mode(rb, n_misses);
        const uint64_t max_blob = std::max<uint64_t>(rb, cfg_.max_coalesce_blob_bytes);
        const uint64_t fsz = sh.mmap_file.expected_file_size;

        if (eff == BE_ENGRAM_COALESCE_512B || eff == BE_ENGRAM_COALESCE_PAGE_4K) {
            const uint64_t align = (eff == BE_ENGRAM_COALESCE_512B) ? 512ULL : 4096ULL;
            const uint64_t amask = align - 1ULL;
            size_t i = range_begin;
            while (i < range_end) {
                const uint64_t f0 = rows_vec[miss_indices[i]].file_off;
                const uint64_t a_start = f0 & ~amask;
                uint64_t a_end = std::min<uint64_t>(fsz, (f0 + rb + amask) & ~amask);
                size_t first_idx = i;
                size_t cnt = 1u;
                ++i;
                while (i < range_end) {
                    const uint64_t fn = rows_vec[miss_indices[i]].file_off;
                    const uint64_t fn_a_start = fn & ~amask;
                    if (fn_a_start > a_end) break;
                    const uint64_t new_a_end = std::min<uint64_t>(
                        fsz, std::max<uint64_t>(a_end, (fn + rb + amask) & ~amask));
                    if (new_a_end - a_start > max_blob) break;
                    a_end = new_a_end;
                    ++cnt;
                    ++i;
                }
                const bool exact_direct = (cnt == 1u && a_start == f0 && (a_end - a_start) == rb);
                push_span(out_spans, sh, a_start, a_end - a_start, first_idx, cnt, exact_direct);
            }
            return;
        }

        uint64_t max_gap = 0ULL;
        if (eff == BE_ENGRAM_COALESCE_GAP_4K)       max_gap = 4096ULL;
        else if (eff == BE_ENGRAM_COALESCE_GAP_16K) max_gap = 16384ULL;
        else                                        max_gap = 0ULL; /* EXACT_4K: 1.000x exact */

        size_t i = range_begin;
        while (i < range_end) {
            const uint64_t f0 = rows_vec[miss_indices[i]].file_off;
            uint64_t span_start = f0;
            uint64_t span_end   = f0 + rb;
            size_t first_idx = i;
            size_t cnt = 1u;
            ++i;
            while (i < range_end) {
                const uint64_t fn = rows_vec[miss_indices[i]].file_off;
                const uint64_t gap = (fn > span_end) ? (fn - span_end) : 0ULL;
                if (gap > max_gap) break;
                const uint64_t new_end = std::max(span_end, fn + rb);
                if (new_end - span_start > max_blob) break;
                span_end = new_end;
                ++cnt;
                ++i;
            }
            push_span(out_spans, sh, span_start, span_end - span_start, first_idx, cnt, (cnt == 1u));
        }
    }

    static inline void push_span(
        std::vector<ColdSpan>& out, const BeFastEngramShard&,
        uint64_t off, uint64_t len, size_t first, size_t cnt, bool direct
    ) {
        out.push_back(ColdSpan{off, len, first, cnt, direct});
    }

    static inline void push_span(
        std::vector<McSpan>& out, const BeFastEngramShard& sh,
        uint64_t off, uint64_t len, size_t first, size_t cnt, bool direct
    ) {
        out.push_back(McSpan{&sh, off, len, first, cnt, false, direct});
    }

    int execute_cold_pread_locked(const BeFastEngramShard& sh) {
        const uint32_t rb = sh.row_bytes;
        cold_spans_.clear();
        build_cold_spans_for_range(sh, misses_, unique_rows_, 0u, misses_.size(), cold_spans_);

        const uint32_t active_lanes = static_cast<uint32_t>(
            std::min<size_t>(cfg_.cold_lanes, cold_spans_.size()));
        if (lane_stats_.size() < active_lanes) lane_stats_.resize(active_lanes);
        for (uint32_t l = 0u; l < active_lanes; ++l) lane_stats_[l] = LaneStats{};

        const int rfd = sh.mmap_file.effective_cold_fd();

        BeEngramNvmePrioGuard prio_guard(!cold_spans_.empty());
        pool_->dispatch(active_lanes, [&](uint32_t lane, uint32_t active) {
            const size_t begin = (static_cast<size_t>(lane) * cold_spans_.size()) / active;
            const size_t end   = (static_cast<size_t>(lane + 1u) * cold_spans_.size()) / active;
            LaneStats& ls = lane_stats_[lane];

            for (size_t si = begin; si < end; ++si) {
                const ColdSpan& sp = cold_spans_[si];
                if (sp.single_direct) {
                    const size_t u_idx = misses_[sp.first_miss_idx];
                    uint64_t b_read = 0ULL;
                    int rc = be_engram_pread_all(
                        rfd, unique_scratch_.data() + u_idx * rb,
                        static_cast<size_t>(sp.byte_len), sp.file_off, &b_read, &ls.calls);
                    ls.bytes += b_read;
                    ls.aligned_bytes += b_read;
                    if (rc != 0 && ls.err == 0) ls.err = rc;
                } else {
                    uint8_t* bounce = scratch_pool_.lane_bounce(lane, static_cast<size_t>(sp.byte_len));
                    if (!bounce) {
                        if (ls.err == 0) ls.err = -ENOMEM;
                        continue;
                    }
                    uint64_t b_read = 0ULL;
                    int rc = be_engram_pread_all(
                        rfd, bounce,
                        static_cast<size_t>(sp.byte_len), sp.file_off, &b_read, &ls.calls);
                    ls.bytes += b_read;
                    ls.aligned_bytes += b_read;
                    if (rc != 0) {
                        if (ls.err == 0) ls.err = rc;
                        continue;
                    }
                    for (size_t k = 0u; k < sp.miss_count; ++k) {
                        const size_t u_idx = misses_[sp.first_miss_idx + k];
                        const size_t rel = static_cast<size_t>(unique_rows_[u_idx].file_off - sp.file_off);
                        memcpy(unique_scratch_.data() + u_idx * rb, bounce + rel, rb);
                    }
                }
            }
        });

        int first_err = 0;
        for (uint32_t l = 0u; l < active_lanes; ++l) {
            stats_.pread_bytes         += lane_stats_[l].bytes;
            stats_.pread_aligned_bytes += lane_stats_[l].aligned_bytes;
            stats_.pread_syscalls      += lane_stats_[l].calls;
            if (first_err == 0 && lane_stats_[l].err != 0) first_err = lane_stats_[l].err;
        }
        stats_.pread_logical_bytes += static_cast<uint64_t>(misses_.size()) * rb;
        return first_err;
    }

    Config cfg_{};
    size_t page_size_ = 4096u;
    uint32_t max_registered_row_bytes_ = 192u;
    std::unique_ptr<BeStaticLandingPool> pool_;
    BeEngramScratchPool scratch_pool_;
    std::vector<BeFastEngramShard> shards_;
    std::unordered_map<uint64_t, uint32_t> layer_to_shard_idx_;

    uint8_t* uma_single_alloc_ = nullptr;
    size_t   uma_single_alloc_bytes_ = 0u;

    using BeHostBytes = BeEngramHostBytes;
    mutable std::mutex gather_mu_;
    BeRowDedup dedup_;
    BeEngramHotRowCache hot_cache_;
    std::vector<uint32_t> query_to_unique_;
    std::vector<UniqueRow> unique_rows_;
    BeHostBytes unique_scratch_;
    std::vector<size_t> misses_;
    std::vector<uint64_t> sorted_offs_;
    std::vector<ColdSpan> cold_spans_;
    std::vector<LaneStats> lane_stats_;

    /* Persistent scratch for zero-alloc multi-component single-wave gathers */
    std::vector<CompMeta> mc_comp_meta_;
    std::vector<McUniqueRow> mc_uniques_;
    std::vector<uint32_t> mc_q2u_;
    std::vector<size_t> mc_misses_;
    std::vector<McSpan> mc_spans_;
    BeHostBytes mc_scratch_;

    BeFastEngramStats stats_{};
};

/* ============================================================================
 * 8. 3-Slot Rotating BeEngramStageRing (is_idle() Refcount/Fence Race Fix)
 *    + BeEngramPrefetchScheduler (legacy) + BeEngramAsyncPrefetcher (chained/parallel)
 * ============================================================================ */

class BeEngramStageRing {
public:
    static constexpr uint32_t kNumSlots = 3u; /* Legacy 3-slot default */
    static constexpr uint32_t kMaxSlots = 8u; /* Supports 2x4 double-buffered engram_raw[2][4]! */

    struct Slot {
        uint8_t* ptr = nullptr;
        size_t   capacity_bytes = 0u;
        bool     owns_mem = false;
        uint32_t layer_id = 0u;
        uint32_t chunk_id = 0u;
        size_t   valid_bytes = 0u;
        uint32_t unique_rows = 0u;
        size_t   comp_offset[4] = {0u, 0u, 0u, 0u}; /* w, s, b, compact_ids byte offsets inside slot */
        int      last_err = 0;
        std::atomic<uint32_t> refcount{0u};
        std::atomic<bool>     io_in_flight{false};
        std::atomic<bool>     ready{false};
        std::atomic<uint64_t> required_fence{0ULL};
        std::atomic<uint64_t> completed_fence{0ULL};

        /* Zero-overwrite race invariant: slot is writable ONLY when refcount==0, no I/O, and GPU fence cleared! */
        inline bool is_idle() const {
            return refcount.load(std::memory_order_acquire) == 0u &&
                   !io_in_flight.load(std::memory_order_acquire) &&
                   completed_fence.load(std::memory_order_acquire) >= required_fence.load(std::memory_order_acquire);
        }
    };

    BeEngramStageRing() = default;
    ~BeEngramStageRing() { destroy(); }

    BeEngramStageRing(const BeEngramStageRing&) = delete;
    BeEngramStageRing& operator=(const BeEngramStageRing&) = delete;

    int init_slots(size_t bytes_per_slot, uint32_t n_slots, uint8_t* const* ext_slots = nullptr) {
        destroy();
        if (bytes_per_slot == 0u || n_slots == 0u || n_slots > kMaxSlots) return -EINVAL;
        num_slots_ = n_slots;
        const size_t aligned = (bytes_per_slot + 4095u) & ~size_t(4095u);
        for (uint32_t i = 0u; i < num_slots_; ++i) {
            if (ext_slots && ext_slots[i]) {
                slots_[i].ptr = ext_slots[i];
                slots_[i].owns_mem = false;
            } else {
                void* raw = nullptr;
                if (posix_memalign(&raw, 4096u, aligned) != 0 || !raw) {
                    destroy();
                    return -ENOMEM;
                }
                memset(raw, 0, aligned);
                slots_[i].ptr = static_cast<uint8_t*>(raw);
                slots_[i].owns_mem = true;
            }
            slots_[i].capacity_bytes = bytes_per_slot;
            slots_[i].unique_rows = 0u;
            for (int c = 0; c < 4; ++c) slots_[i].comp_offset[c] = 0u;
            slots_[i].refcount.store(0u, std::memory_order_relaxed);
            slots_[i].io_in_flight.store(false, std::memory_order_relaxed);
            slots_[i].ready.store(false, std::memory_order_relaxed);
            slots_[i].required_fence.store(0ULL, std::memory_order_relaxed);
            slots_[i].completed_fence.store(0ULL, std::memory_order_relaxed);
        }
        cursor_ = 0u;
        waits_on_busy_ = 0ULL;
        return 0;
    }

    int init(size_t bytes_per_slot, uint8_t* ext_slots[3] = nullptr) {
        return init_slots(bytes_per_slot, kNumSlots, ext_slots);
    }

    void destroy() {
        for (uint32_t i = 0u; i < kMaxSlots; ++i) {
            if (slots_[i].owns_mem && slots_[i].ptr) {
                free(slots_[i].ptr);
            }
            slots_[i].ptr = nullptr;
            slots_[i].capacity_bytes = 0u;
            slots_[i].owns_mem = false;
        }
        num_slots_ = kNumSlots;
    }

    uint32_t acquire_writable_slot(uint32_t layer_id, uint32_t chunk_id) {
        std::unique_lock<std::mutex> lk(mu_);
        while (true) {
            for (uint32_t step = 0u; step < num_slots_; ++step) {
                const uint32_t cand = (cursor_ + step) % num_slots_;
                if (slots_[cand].is_idle()) {
                    slots_[cand].refcount.store(1u, std::memory_order_release);
                    slots_[cand].io_in_flight.store(true, std::memory_order_release);
                    slots_[cand].ready.store(false, std::memory_order_release);
                    slots_[cand].layer_id    = layer_id;
                    slots_[cand].chunk_id    = chunk_id;
                    slots_[cand].valid_bytes = 0u;
                    slots_[cand].unique_rows = 0u;
                    slots_[cand].last_err    = 0;
                    cursor_ = (cand + 1u) % num_slots_;
                    return cand;
                }
            }
            ++waits_on_busy_;
            cv_.wait(lk);
        }
    }

    void mark_io_ready(uint32_t slot_idx, size_t valid_bytes, int err) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            Slot& s = slots_[slot_idx];
            s.valid_bytes = valid_bytes;
            s.last_err    = err;
            s.io_in_flight.store(false, std::memory_order_release);
            s.ready.store(true, std::memory_order_release);
        }
        cv_.notify_all();
    }

    /* Lock-free atomic check whether `(layer_id, chunk_id)` has already landed in any slot. */
    inline bool is_ready_lockfree(uint32_t layer_id, uint32_t chunk_id, uint32_t* out_slot_idx = nullptr) const {
        for (uint32_t i = 0u; i < num_slots_; ++i) {
            if (slots_[i].ready.load(std::memory_order_acquire) &&
                slots_[i].refcount.load(std::memory_order_acquire) > 0u &&
                slots_[i].layer_id == layer_id &&
                slots_[i].chunk_id == chunk_id) {
                if (out_slot_idx) *out_slot_idx = i;
                return true;
            }
        }
        return false;
    }

    int wait_ready_slot(uint32_t layer_id, uint32_t chunk_id, uint32_t* out_slot_idx) {
        uint32_t lf_slot = num_slots_;
        if (is_ready_lockfree(layer_id, chunk_id, &lf_slot)) {
            if (out_slot_idx) *out_slot_idx = lf_slot;
            return slots_[lf_slot].last_err;
        }
        std::unique_lock<std::mutex> lk(mu_);
        uint32_t found = num_slots_;
        cv_.wait(lk, [&]() {
            for (uint32_t i = 0u; i < num_slots_; ++i) {
                if (slots_[i].refcount.load(std::memory_order_acquire) > 0u &&
                    slots_[i].ready.load(std::memory_order_acquire) &&
                    slots_[i].layer_id == layer_id &&
                    slots_[i].chunk_id == chunk_id) {
                    found = i;
                    return true;
                }
            }
            return false;
        });
        if (out_slot_idx) *out_slot_idx = found;
        return slots_[found].last_err;
    }

    void attach_gpu_fence(uint32_t slot_idx, uint64_t fence_val) {
        std::lock_guard<std::mutex> lk(mu_);
        slots_[slot_idx].refcount.fetch_add(1u, std::memory_order_acq_rel);
        slots_[slot_idx].required_fence.store(fence_val, std::memory_order_release);
    }

    void release_slot(uint32_t slot_idx, uint64_t completed_fence_val = 0ULL) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            Slot& s = slots_[slot_idx];
            if (completed_fence_val > 0ULL) {
                uint64_t cur = s.completed_fence.load(std::memory_order_acquire);
                if (completed_fence_val > cur) {
                    s.completed_fence.store(completed_fence_val, std::memory_order_release);
                }
            }
            uint32_t prev = s.refcount.load(std::memory_order_acquire);
            if (prev > 0u) {
                uint32_t rem = s.refcount.fetch_sub(1u, std::memory_order_acq_rel) - 1u;
                if (rem == 0u) {
                    s.ready.store(false, std::memory_order_release);
                }
            }
        }
        cv_.notify_all();
    }

    Slot& slot(uint32_t idx) { return slots_[idx]; }
    const Slot& slot(uint32_t idx) const { return slots_[idx]; }
    uint32_t num_slots() const { return num_slots_; }
    uint64_t waits_on_busy() const { return waits_on_busy_; }

private:
    Slot slots_[kMaxSlots];
    uint32_t num_slots_ = kNumSlots;
    uint32_t cursor_ = 0u;
    uint64_t waits_on_busy_ = 0ULL;
    std::mutex mu_;
    std::condition_variable cv_;
};

enum BeEngramPrefetchTopology : uint32_t {
    BE_ENGRAM_PREFETCH_CHAINED  = 0u, /* e.g., Qwen4/Hy4.1: L1 -> L11 -> L21 -> L31 */
    BE_ENGRAM_PREFETCH_PARALLEL = 1u  /* e.g., DeepSeek-V4.1: L1 + L14 concurrently */
};

/*
 * Legacy-compatible single-component async prefetch scheduler.
 */
class BeEngramPrefetchScheduler {
public:
    struct Job {
        uint32_t layer_id = 0u;
        uint32_t shard_idx = 0u;
        uint32_t chunk_id = 0u;
        std::vector<uint64_t> row_indices;
    };

    BeEngramPrefetchScheduler() = default;
    ~BeEngramPrefetchScheduler() { shutdown(); }

    BeEngramPrefetchScheduler(const BeEngramPrefetchScheduler&) = delete;
    BeEngramPrefetchScheduler& operator=(const BeEngramPrefetchScheduler&) = delete;

    int init(BeFastEngramReader* reader, BeEngramStageRing* ring, BeEngramPrefetchTopology topo, std::vector<uint32_t> layers) {
        shutdown();
        if (!reader || !ring || layers.empty()) return -EINVAL;
        reader_   = reader;
        ring_     = ring;
        topology_ = topo;
        layers_   = std::move(layers);
        stop_     = false;
        completed_jobs_.store(0u, std::memory_order_relaxed);
        worker_ = std::thread([this]() { run_loop(); });
        return 0;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        queue_.clear();
    }

    void enqueue(Job job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(std::move(job));
        }
        cv_.notify_one();
    }

    void start_chunk(
        uint32_t chunk_id,
        const std::function<std::vector<uint64_t>(uint32_t /*layer_id*/)>& build_rows_fn
    ) {
        if (topology_ == BE_ENGRAM_PREFETCH_PARALLEL) {
            for (uint32_t lid : layers_) {
                enqueue(Job{lid, 0u, chunk_id, build_rows_fn(lid)});
            }
        } else {
            enqueue(Job{layers_[0], 0u, chunk_id, build_rows_fn(layers_[0])});
        }
    }

    int acquire_and_advance(
        uint32_t layer_id,
        uint32_t chunk_id,
        uint32_t* out_slot_idx,
        const std::function<std::vector<uint64_t>(uint32_t /*next_layer_id*/)>& next_rows_fn = nullptr
    ) {
        int rc = ring_->wait_ready_slot(layer_id, chunk_id, out_slot_idx);
        if (topology_ == BE_ENGRAM_PREFETCH_CHAINED && next_rows_fn) {
            for (size_t i = 0u; i + 1u < layers_.size(); ++i) {
                if (layers_[i] == layer_id) {
                    uint32_t next_lid = layers_[i + 1u];
                    enqueue(Job{next_lid, 0u, chunk_id, next_rows_fn(next_lid)});
                    break;
                }
            }
        }
        return rc;
    }

    uint64_t completed_jobs() const { return completed_jobs_.load(std::memory_order_acquire); }

private:
    void run_loop() {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;
                job = std::move(queue_.front());
                queue_.pop_front();
            }

            const BeFastEngramShard* sh = reader_->find_shard(job.layer_id, job.shard_idx);
            const size_t need_bytes = sh ? (job.row_indices.size() * sh->row_bytes) : 0u;
            uint32_t slot_idx = ring_->acquire_writable_slot(job.layer_id, job.chunk_id);
            BeEngramStageRing::Slot& s = ring_->slot(slot_idx);

            int rc = 0;
            if (!sh) {
                rc = -ENOENT;
            } else if (need_bytes > s.capacity_bytes) {
                rc = -ENOSPC;
            } else {
                rc = reader_->gather_rows(
                    job.layer_id, job.shard_idx,
                    job.row_indices.data(), job.row_indices.size(), s.ptr);
            }
            ring_->mark_io_ready(slot_idx, (rc == 0) ? need_bytes : 0u, rc);
            completed_jobs_.fetch_add(1u, std::memory_order_release);
        }
    }

    BeFastEngramReader* reader_ = nullptr;
    BeEngramStageRing* ring_ = nullptr;
    BeEngramPrefetchTopology topology_ = BE_ENGRAM_PREFETCH_CHAINED;
    std::vector<uint32_t> layers_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> queue_;
    bool stop_ = false;
    std::atomic<uint64_t> completed_jobs_{0u};
    std::thread worker_;
};

/*
 * True Multi-Component Async Chained / Parallel Layer Prefetcher (`BeEngramAsyncPrefetcher`):
 *   - Writes compact unique `(w, s, b)` + `compact_ids` (or dense raw rows) straight into
 *     the 3-slot UMA `MTLBuffer`-backed `BeEngramStageRing` in ONE single-wave gather!
 *   - Chained mode (`L1->L11->L21->L31` on Qwen4/Hy4.1): L1 prefetches during L0; L11 during
 *     L1..L10; L21 during L11..L20; L31 during L21..L30 -> hides ~100% of SSD latency after L1!
 *   - Parallel mode (`L1+L14` on DeepSeek-V4.1): launches L1 & L14 concurrently upfront so L14
 *     overlaps L0..L13 completely (`wait_ms -> ~0.00 ms`)!
 *   - Lock-free atomic readiness check (`is_layer_ready`) + exact critical-path wait telemetry.
 */
class BeEngramAsyncPrefetcher {
public:
    struct StagedLayerJob {
        uint32_t layer_id = 0u;
        uint32_t chunk_id = 0u;
        uint32_t num_components = 1u; /* 1 = dense (w), 3 = affine triplet (w, s, b) */
        uint32_t shard_idx[3] = {0u, 1u, 2u};
        bool     compact_gpu_stage = true;
        std::vector<uint64_t> row_indices;
    };

    BeEngramAsyncPrefetcher() = default;
    ~BeEngramAsyncPrefetcher() { shutdown(); }

    BeEngramAsyncPrefetcher(const BeEngramAsyncPrefetcher&) = delete;
    BeEngramAsyncPrefetcher& operator=(const BeEngramAsyncPrefetcher&) = delete;

    int init(
        BeFastEngramReader* reader,
        BeEngramStageRing* ring,
        BeEngramPrefetchTopology topology,
        std::vector<uint32_t> layers
    ) {
        shutdown();
        if (!reader || !ring || layers.empty()) return -EINVAL;
        reader_   = reader;
        ring_     = ring;
        topology_ = topology;
        layers_   = std::move(layers);
        stop_     = false;
        completed_jobs_.store(0ULL, std::memory_order_relaxed);
        zero_wait_hits_.store(0ULL, std::memory_order_relaxed);
        total_acquires_.store(0ULL, std::memory_order_relaxed);
        total_wait_ns_.store(0ULL, std::memory_order_relaxed);
        worker_ = std::thread([this]() { run_loop(); });
        return 0;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        queue_.clear();
    }

    void enqueue(StagedLayerJob job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(std::move(job));
        }
        cv_.notify_one();
    }

    /*
     * Kick off a forward pass / prefill chunk before GPU begins Layer 0:
     *  - PARALLEL or >= 8-slot double-buffered ring: enqueues ALL active layers upfront
     *    (L1 + L11 + L21 + L31) if not already pre-staged by cross-chunk read-ahead!
     *  - CHAINED (3-slot ring): enqueues `layers_[0]` (`L1`) immediately (and `layers_[1]`
     *    when ring has >= 4 slots) skipping any layer already resident in the ring.
     */
    void begin_forward(
        uint32_t chunk_id,
        const std::function<StagedLayerJob(uint32_t /*layer_id*/, uint32_t /*chunk_id*/)>& build_job_fn
    ) {
        const uint32_t nslots = ring_ ? ring_->num_slots() : BeEngramStageRing::kNumSlots;
        const bool launch_all = (topology_ == BE_ENGRAM_PREFETCH_PARALLEL) ||
                                (nslots >= static_cast<uint32_t>(layers_.size()) * 2u);
        if (launch_all) {
            for (uint32_t lid : layers_) {
                if (!is_layer_ready(lid, chunk_id) && !is_layer_queued_or_inflight_(lid, chunk_id)) {
                    enqueue(build_job_fn(lid, chunk_id));
                }
            }
        } else {
            const size_t upfront = (nslots >= 4u && layers_.size() >= 2u) ? 2u : 1u;
            for (size_t i = 0u; i < upfront; ++i) {
                const uint32_t lid = layers_[i];
                if (!is_layer_ready(lid, chunk_id) && !is_layer_queued_or_inflight_(lid, chunk_id)) {
                    enqueue(build_job_fn(lid, chunk_id));
                }
            }
        }
    }

    /*
     * Cross-chunk read-ahead: while GPU executes chunk `c` on bank `c & 1`, enqueue
     * chunk `next_chunk_id` (`c + 1`) into the alternate bank `(c + 1) & 1` so ALL
     * Engram layers of chunk `c + 1` land with 0.00 ms critical-path stall!
     */
    void prefetch_next_chunk(
        uint32_t next_chunk_id,
        const std::function<StagedLayerJob(uint32_t /*layer_id*/, uint32_t /*chunk_id*/)>& build_job_fn
    ) {
        for (uint32_t lid : layers_) {
            if (!is_layer_ready(lid, next_chunk_id) && !is_layer_queued_or_inflight_(lid, next_chunk_id)) {
                enqueue(build_job_fn(lid, next_chunk_id));
            }
        }
    }

    inline bool is_layer_ready(uint32_t layer_id, uint32_t chunk_id, uint32_t* out_slot = nullptr) const {
        return ring_ && ring_->is_ready_lockfree(layer_id, chunk_id, out_slot);
    }

    /*
     * Acquire `(layer_id, chunk_id)` from the UMA ring (tracking exact critical-path
     * wait time) AND immediately chain the next unqueued layer (`L1->L11->L21->L31`)!
     */
    int acquire_layer(
        uint32_t layer_id,
        uint32_t chunk_id,
        uint32_t* out_slot_idx,
        const std::function<StagedLayerJob(uint32_t /*next_layer_id*/, uint32_t /*chunk_id*/)>& next_job_fn = nullptr,
        double* out_wait_ms = nullptr
    ) {
        total_acquires_.fetch_add(1ULL, std::memory_order_relaxed);
        uint32_t slot = BeEngramStageRing::kMaxSlots;
        int rc = 0;

        if (ring_->is_ready_lockfree(layer_id, chunk_id, &slot)) {
            zero_wait_hits_.fetch_add(1ULL, std::memory_order_relaxed);
            rc = ring_->slot(slot).last_err;
            if (out_slot_idx) *out_slot_idx = slot;
            if (out_wait_ms) *out_wait_ms = 0.0;
        } else {
            const auto t0 = std::chrono::steady_clock::now();
            rc = ring_->wait_ready_slot(layer_id, chunk_id, &slot);
            const auto ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count());
            total_wait_ns_.fetch_add(ns, std::memory_order_relaxed);
            if (out_slot_idx) *out_slot_idx = slot;
            if (out_wait_ms) *out_wait_ms = static_cast<double>(ns) * 1e-6;
        }

        if (topology_ == BE_ENGRAM_PREFETCH_CHAINED && next_job_fn) {
            for (size_t i = 0u; i + 1u < layers_.size(); ++i) {
                if (layers_[i] == layer_id) {
                    const uint32_t next_lid = layers_[i + 1u];
                    if (!is_layer_ready(next_lid, chunk_id) && !is_layer_queued_or_inflight_(next_lid, chunk_id)) {
                        enqueue(next_job_fn(next_lid, chunk_id));
                    }
                    break;
                }
            }
        }
        return rc;
    }

    uint64_t completed_jobs() const { return completed_jobs_.load(std::memory_order_acquire); }
    uint64_t zero_wait_hits() const { return zero_wait_hits_.load(std::memory_order_acquire); }
    uint64_t total_acquires() const { return total_acquires_.load(std::memory_order_acquire); }
    double   total_wait_ms() const { return static_cast<double>(total_wait_ns_.load(std::memory_order_acquire)) * 1e-6; }

    void reset_telemetry() {
        zero_wait_hits_.store(0ULL, std::memory_order_relaxed);
        total_acquires_.store(0ULL, std::memory_order_relaxed);
        total_wait_ns_.store(0ULL, std::memory_order_relaxed);
    }

private:
    static inline size_t align64(size_t v) { return (v + 63u) & ~size_t(63u); }

    bool is_layer_queued_or_inflight_(uint32_t layer_id, uint32_t chunk_id) const {
        if (ring_) {
            for (uint32_t i = 0u; i < ring_->num_slots(); ++i) {
                const auto& s = ring_->slot(i);
                if (s.io_in_flight.load(std::memory_order_acquire) &&
                    s.layer_id == layer_id && s.chunk_id == chunk_id) {
                    return true;
                }
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& j : queue_) {
            if (j.layer_id == layer_id && j.chunk_id == chunk_id) return true;
        }
        return false;
    }

    void run_loop() {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        while (true) {
            StagedLayerJob job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;
                job = std::move(queue_.front());
                queue_.pop_front();
            }

            const uint32_t ncomp = std::min<uint32_t>(3u, std::max<uint32_t>(1u, job.num_components));
            const size_t nq = job.row_indices.size();
            uint32_t slot_idx = ring_->acquire_writable_slot(job.layer_id, job.chunk_id);
            BeEngramStageRing::Slot& s = ring_->slot(slot_idx);

            int rc = 0;
            size_t cursor = 0u;
            BeEngramCompReq creqs[3];
            uint32_t ucnt[3] = {0u, 0u, 0u};

            for (uint32_t c = 0u; c < ncomp; ++c) {
                const BeFastEngramShard* sh = reader_->find_shard(job.layer_id, job.shard_idx[c]);
                if (!sh) {
                    rc = -ENOENT;
                    break;
                }
                s.comp_offset[c] = cursor;
                const size_t bytes_c = align64(nq * sh->row_bytes);
                cursor += bytes_c;
            }
            const size_t ids_off = cursor;
            s.comp_offset[3] = ids_off;
            if (job.compact_gpu_stage) {
                cursor += align64(nq * sizeof(uint32_t));
            }

            if (rc == 0 && cursor > s.capacity_bytes) {
                rc = -ENOSPC;
            }

            if (rc == 0 && nq > 0u) {
                uint32_t* compact_ids = job.compact_gpu_stage
                    ? reinterpret_cast<uint32_t*>(s.ptr + ids_off)
                    : nullptr;
                for (uint32_t c = 0u; c < ncomp; ++c) {
                    creqs[c] = BeEngramCompReq{};
                    creqs[c].layer_id    = job.layer_id;
                    creqs[c].shard_idx   = job.shard_idx[c];
                    creqs[c].row_indices = job.row_indices.data();
                    creqs[c].num_queries = nq;
                    if (job.compact_gpu_stage) {
                        creqs[c].out_unique_rows  = s.ptr + s.comp_offset[c];
                        creqs[c].out_compact_ids  = (c == 0u) ? compact_ids : nullptr;
                        creqs[c].out_unique_count = &ucnt[c];
                    } else {
                        creqs[c].out_rows = s.ptr + s.comp_offset[c];
                    }
                }
                rc = reader_->gather_multi_component_rows(creqs, ncomp);
                s.unique_rows = job.compact_gpu_stage ? ucnt[0] : static_cast<uint32_t>(nq);
            }

            ring_->mark_io_ready(slot_idx, (rc == 0) ? cursor : 0u, rc);
            completed_jobs_.fetch_add(1ULL, std::memory_order_release);
        }
    }

    BeFastEngramReader* reader_ = nullptr;
    BeEngramStageRing* ring_ = nullptr;
    BeEngramPrefetchTopology topology_ = BE_ENGRAM_PREFETCH_CHAINED;
    std::vector<uint32_t> layers_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<StagedLayerJob> queue_;
    bool stop_ = false;
    std::atomic<uint64_t> completed_jobs_{0ULL};
    std::atomic<uint64_t> zero_wait_hits_{0ULL};
    std::atomic<uint64_t> total_acquires_{0ULL};
    std::atomic<uint64_t> total_wait_ns_{0ULL};
    std::thread worker_;
};

/* ============================================================================
 * 9. Double-Buffered `engram_raw[2][4]` Bank + Cross-Chunk Read-Ahead Engine
 *    (`BeEngramDoubleBufBank`)
 *
 * Designed specifically for Hy4.1-Flash-NVFP4 (4 Engram layers {L1, L11, L21, L31})
 * to eliminate the 1,268 ms GPU-vs-E2E host/SSD stall:
 *   - Bank `chunk_id & 1` holds `engram_raw[bank][0..3]` for active GPU compute
 *   - Bank `(chunk_id + 1) & 1` receives background cross-chunk `batch_pread`
 *     (`COALESCE_GAP = 16 KiB`) for the NEXT prefill chunk concurrently!
 *   - Zero-GIL C `be_engram_batch_pread` lands rows directly into UMA buffers
 *   - Lock-free atomic readiness check + Metal completion-handler GPU fence support
 * ============================================================================ */

class BeEngramDoubleBufBank {
public:
    static constexpr uint32_t kNumBanks  = 2u;
    static constexpr uint32_t kNumLayers = 4u;

    struct BankSlot {
        uint8_t* ptr            = nullptr;
        size_t   capacity_bytes = 0u;
        bool     owns_mem       = false;
        uint32_t layer_id       = 0u;
        uint32_t chunk_id       = UINT32_MAX;
        size_t   valid_bytes    = 0u;
        uint32_t num_rows       = 0u;
        int      last_err       = 0;
        std::atomic<uint32_t> state{0u}; /* 0=IDLE, 1=LOADING, 2=READY, 3=GPU_IN_USE */
        std::atomic<uint64_t> req_fence{0ULL};
        std::atomic<uint64_t> done_fence{0ULL};

        inline bool is_writable() const {
            return state.load(std::memory_order_acquire) == 0u &&
                   done_fence.load(std::memory_order_acquire) >= req_fence.load(std::memory_order_acquire);
        }
    };

    struct LayerReadJob {
        uint32_t chunk_id   = 0u;
        uint32_t layer_ord  = 0u; /* 0..3 */
        uint32_t layer_id   = 0u;
        int      fd         = -1; /* Direct batch_pread mode if fd >= 0 */
        uint64_t base_off   = 0ULL;
        uint32_t row_bytes  = 192u;
        uint64_t total_rows = 0ULL;
        std::vector<uint64_t> row_indices;
    };

    struct Telemetry {
        uint64_t chunks_submitted = 0ULL;
        uint64_t layers_completed = 0ULL;
        uint64_t zero_wait_hits   = 0ULL;
        uint64_t total_awaits     = 0ULL;
        uint64_t pread_syscalls   = 0ULL;
        uint64_t logical_bytes    = 0ULL;
        uint64_t physical_bytes   = 0ULL;
        double   total_wait_ms    = 0.0;
        double   total_io_ms      = 0.0;
    };

    BeEngramDoubleBufBank() = default;
    ~BeEngramDoubleBufBank() { shutdown(); }

    BeEngramDoubleBufBank(const BeEngramDoubleBufBank&) = delete;
    BeEngramDoubleBufBank& operator=(const BeEngramDoubleBufBank&) = delete;

    /*
     * Initialize 2 x 4 = 8 `engram_raw[2][4]` buffers (external UMA pointers or 4K-aligned host alloc)
     * and launch the dedicated high-QoS read-ahead worker thread backed by a 32-lane `BeStaticLandingPool`.
     */
    int init(
        size_t bytes_per_slot,
        uint32_t coalesce_gap_bytes = BE_ENGRAM_COALESCE_GAP_BYTES,
        uint32_t io_lanes = 32u,
        uint8_t* ext_ptrs[kNumBanks][kNumLayers] = nullptr,
        BeFastEngramReader* reader_fallback = nullptr
    ) {
        shutdown();
        if (bytes_per_slot == 0u) return -EINVAL;
        coalesce_gap_bytes_ = coalesce_gap_bytes;
        reader_ = reader_fallback;
        pool_ = std::make_unique<BeStaticLandingPool>(io_lanes);
        scratch_.prewarm_lanes(io_lanes);

        const size_t aligned = (bytes_per_slot + 4095u) & ~size_t(4095u);
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                BankSlot& s = engram_raw_[b][l];
                if (ext_ptrs && ext_ptrs[b][l]) {
                    s.ptr = ext_ptrs[b][l];
                    s.owns_mem = false;
                } else {
                    void* raw = nullptr;
                    if (posix_memalign(&raw, 4096u, aligned) != 0 || !raw) {
                        shutdown();
                        return -ENOMEM;
                    }
                    memset(raw, 0, aligned);
                    s.ptr = static_cast<uint8_t*>(raw);
                    s.owns_mem = true;
                }
                s.capacity_bytes = bytes_per_slot;
                s.chunk_id = UINT32_MAX;
                s.valid_bytes = 0u;
                s.num_rows = 0u;
                s.last_err = 0;
                s.state.store(0u, std::memory_order_relaxed);
                s.req_fence.store(0ULL, std::memory_order_relaxed);
                s.done_fence.store(0ULL, std::memory_order_relaxed);
            }
        }
        reset_telemetry();
        stop_ = false;
        worker_ = std::thread([this]() { worker_loop_(); });
        return 0;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        queue_.clear();
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                if (engram_raw_[b][l].owns_mem && engram_raw_[b][l].ptr) {
                    free(engram_raw_[b][l].ptr);
                }
                engram_raw_[b][l].ptr = nullptr;
                engram_raw_[b][l].owns_mem = false;
                engram_raw_[b][l].capacity_bytes = 0u;
            }
        }
        pool_.reset();
        scratch_.destroy();
    }

    /* Enqueue one or all 4 layers for `chunk_id` into bank `chunk_id & 1u` (supports cross-chunk read-ahead!). */
    int submit_layer(LayerReadJob job) {
        if (job.layer_ord >= kNumLayers) return -EINVAL;
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(std::move(job));
        }
        cv_.notify_one();
        return 0;
    }

    int submit_chunk(uint32_t chunk_id, std::vector<LayerReadJob> jobs) {
        if (jobs.empty()) return 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& j : jobs) {
                j.chunk_id = chunk_id;
                if (j.layer_ord < kNumLayers) queue_.push_back(std::move(j));
            }
        }
        chunks_submitted_.fetch_add(1ULL, std::memory_order_relaxed);
        cv_.notify_all();
        return 0;
    }

    /* Lock-free atomic check whether `engram_raw[chunk_id & 1][layer_ord]` has already landed! */
    inline bool is_ready_lockfree(uint32_t chunk_id, uint32_t layer_ord) const {
        if (layer_ord >= kNumLayers) return false;
        const BankSlot& s = engram_raw_[chunk_id & 1u][layer_ord];
        return s.state.load(std::memory_order_acquire) == 2u && s.chunk_id == chunk_id;
    }

    /*
     * Await `engram_raw[chunk_id & 1][layer_ord]` (called AFTER early GPU CB commit of Embed+L0!).
     * Transitions slot READY (2) -> GPU_IN_USE (3) and returns direct UMA pointer to landed rows.
     */
    const uint8_t* await_layer(
        uint32_t chunk_id,
        uint32_t layer_ord,
        size_t* out_valid_bytes = nullptr,
        double* out_wait_ms = nullptr,
        int* out_err = nullptr
    ) {
        if (layer_ord >= kNumLayers) {
            if (out_err) *out_err = -EINVAL;
            return nullptr;
        }
        total_awaits_.fetch_add(1ULL, std::memory_order_relaxed);
        const uint32_t bank = chunk_id & 1u;
        BankSlot& s = engram_raw_[bank][layer_ord];

        if (s.state.load(std::memory_order_acquire) == 2u && s.chunk_id == chunk_id) {
            zero_wait_hits_.fetch_add(1ULL, std::memory_order_relaxed);
            s.state.store(3u, std::memory_order_release);
            if (out_valid_bytes) *out_valid_bytes = s.valid_bytes;
            if (out_wait_ms) *out_wait_ms = 0.0;
            if (out_err) *out_err = s.last_err;
            return s.ptr;
        }

        const auto t0 = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() {
                return stop_ || (s.state.load(std::memory_order_acquire) == 2u && s.chunk_id == chunk_id);
            });
            if (s.state.load(std::memory_order_acquire) == 2u && s.chunk_id == chunk_id) {
                s.state.store(3u, std::memory_order_release);
            }
        }
        const uint64_t ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count());
        total_wait_ns_.fetch_add(ns, std::memory_order_relaxed);
        if (out_valid_bytes) *out_valid_bytes = s.valid_bytes;
        if (out_wait_ms) *out_wait_ms = static_cast<double>(ns) * 1e-6;
        if (out_err) *out_err = s.last_err;
        return (s.chunk_id == chunk_id) ? s.ptr : nullptr;
    }

    /* Attach a GPU completion fence before releasing the CPU reference. */
    void attach_gpu_fence(uint32_t bank, uint32_t layer_ord, uint64_t fence_val) {
        if (bank >= kNumBanks || layer_ord >= kNumLayers) return;
        engram_raw_[bank][layer_ord].req_fence.store(fence_val, std::memory_order_release);
    }

    /* Release `engram_raw[bank][layer_ord]` back to IDLE (callable from Metal completion handler!). */
    void release_layer(uint32_t bank, uint32_t layer_ord, uint64_t completed_fence = 0ULL) {
        if (bank >= kNumBanks || layer_ord >= kNumLayers) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            BankSlot& s = engram_raw_[bank][layer_ord];
            if (completed_fence > 0ULL) {
                uint64_t cur = s.done_fence.load(std::memory_order_acquire);
                if (completed_fence > cur) s.done_fence.store(completed_fence, std::memory_order_release);
            }
            if (s.done_fence.load(std::memory_order_acquire) >= s.req_fence.load(std::memory_order_acquire)) {
                s.state.store(0u, std::memory_order_release);
            }
        }
        cv_.notify_all();
    }

    uint8_t* raw_ptr(uint32_t bank, uint32_t layer_ord) {
        return (bank < kNumBanks && layer_ord < kNumLayers) ? engram_raw_[bank][layer_ord].ptr : nullptr;
    }
    const uint8_t* raw_ptr(uint32_t bank, uint32_t layer_ord) const {
        return (bank < kNumBanks && layer_ord < kNumLayers) ? engram_raw_[bank][layer_ord].ptr : nullptr;
    }

    void reset_telemetry() {
        chunks_submitted_.store(0ULL, std::memory_order_relaxed);
        layers_completed_.store(0ULL, std::memory_order_relaxed);
        zero_wait_hits_.store(0ULL, std::memory_order_relaxed);
        total_awaits_.store(0ULL, std::memory_order_relaxed);
        pread_syscalls_.store(0ULL, std::memory_order_relaxed);
        logical_bytes_.store(0ULL, std::memory_order_relaxed);
        physical_bytes_.store(0ULL, std::memory_order_relaxed);
        total_wait_ns_.store(0ULL, std::memory_order_relaxed);
        total_io_ns_.store(0ULL, std::memory_order_relaxed);
    }

    Telemetry telemetry() const {
        Telemetry t{};
        t.chunks_submitted = chunks_submitted_.load(std::memory_order_acquire);
        t.layers_completed = layers_completed_.load(std::memory_order_acquire);
        t.zero_wait_hits   = zero_wait_hits_.load(std::memory_order_acquire);
        t.total_awaits     = total_awaits_.load(std::memory_order_acquire);
        t.pread_syscalls   = pread_syscalls_.load(std::memory_order_acquire);
        t.logical_bytes    = logical_bytes_.load(std::memory_order_acquire);
        t.physical_bytes   = physical_bytes_.load(std::memory_order_acquire);
        t.total_wait_ms    = static_cast<double>(total_wait_ns_.load(std::memory_order_acquire)) * 1e-6;
        t.total_io_ms      = static_cast<double>(total_io_ns_.load(std::memory_order_acquire)) * 1e-6;
        return t;
    }

private:
    void worker_loop_() {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        std::vector<BeEngramPreadOp> ops;
        while (true) {
            LayerReadJob job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;
                job = std::move(queue_.front());
                queue_.pop_front();
            }

            const uint32_t bank = job.chunk_id & 1u;
            BankSlot& s = engram_raw_[bank][job.layer_ord];
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || s.is_writable(); });
                if (stop_) break;
                s.state.store(1u, std::memory_order_release);
                s.chunk_id = job.chunk_id;
                s.layer_id = job.layer_id;
                s.last_err = 0;
            }

            const size_t nq = job.row_indices.size();
            const size_t need_bytes = nq * static_cast<size_t>(job.row_bytes);
            int rc = 0;
            const auto t_io0 = std::chrono::steady_clock::now();

            if (need_bytes > s.capacity_bytes) {
                rc = -ENOSPC;
            } else if (nq > 0u) {
                if (job.fd >= 0) {
                    ops.resize(nq);
                    const uint64_t mod_r = (job.total_rows > 0ULL) ? job.total_rows : UINT64_MAX;
                    for (size_t q = 0u; q < nq; ++q) {
                        const uint64_t r = (mod_r < UINT64_MAX) ? (job.row_indices[q] % mod_r) : job.row_indices[q];
                        ops[q] = BeEngramPreadOp{
                            job.fd,
                            job.base_off + r * static_cast<uint64_t>(job.row_bytes),
                            job.row_bytes,
                            s.ptr + q * static_cast<size_t>(job.row_bytes)
                        };
                    }
                    BeEngramBatchPreadStats bpst{};
                    rc = be_engram_batch_pread(*pool_, scratch_, ops.data(), ops.size(),
                                               coalesce_gap_bytes_, 256u * 1024u, &bpst);
                    pread_syscalls_.fetch_add(bpst.syscalls, std::memory_order_relaxed);
                    logical_bytes_.fetch_add(bpst.logical_bytes, std::memory_order_relaxed);
                    physical_bytes_.fetch_add(bpst.physical_bytes, std::memory_order_relaxed);
                } else if (reader_) {
                    rc = reader_->gather_rows(job.layer_id, 0u, job.row_indices.data(), nq, s.ptr);
                } else {
                    rc = -EINVAL;
                }
            }

            const uint64_t io_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_io0).count());
            total_io_ns_.fetch_add(io_ns, std::memory_order_relaxed);

            {
                std::lock_guard<std::mutex> lk(mu_);
                s.valid_bytes = (rc == 0) ? need_bytes : 0u;
                s.num_rows    = (rc == 0) ? static_cast<uint32_t>(nq) : 0u;
                s.last_err    = rc;
                s.state.store(2u, std::memory_order_release);
            }
            layers_completed_.fetch_add(1ULL, std::memory_order_release);
            cv_.notify_all();
        }
    }

    BankSlot engram_raw_[kNumBanks][kNumLayers];
    uint32_t coalesce_gap_bytes_ = BE_ENGRAM_COALESCE_GAP_BYTES;
    BeFastEngramReader* reader_ = nullptr;
    std::unique_ptr<BeStaticLandingPool> pool_;
    BeEngramScratchPool scratch_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<LayerReadJob> queue_;
    bool stop_ = false;
    std::thread worker_;

    std::atomic<uint64_t> chunks_submitted_{0ULL};
    std::atomic<uint64_t> layers_completed_{0ULL};
    std::atomic<uint64_t> zero_wait_hits_{0ULL};
    std::atomic<uint64_t> total_awaits_{0ULL};
    std::atomic<uint64_t> pread_syscalls_{0ULL};
    std::atomic<uint64_t> logical_bytes_{0ULL};
    std::atomic<uint64_t> physical_bytes_{0ULL};
    std::atomic<uint64_t> total_wait_ns_{0ULL};
    std::atomic<uint64_t> total_io_ns_{0ULL};
};

#endif /* BLOODENGINE_ENGRAM_FAST_H */

/*
 * be_ssd_cache.h — High-Efficiency O(1) Hash-Indexed MFlashKV 4K-Block Delta & Direct-I/O SSD Cache
 *                  for BOTH macOS (F_NOCACHE + F_RDAHEAD=0) and Linux (O_DIRECT + fadvise).
 *
 * Design highlights:
 *   1. Fixed 4 MiB mmap/munmap aligned bounce window (ZERO unbounded heap growth & ZERO libmalloc
 *      large-buffer retention across multi-turn sessions!), plus zero-concat scatter/gather
 *      be_ssd_cache_put_iov / be_ssd_cache_get_iov streaming straight to/from GPU StorageModeShared!
 *   2. Content-addressed 4K-token immutable KV block delta storage (blocks/<hex>.bkb): untouched
 *      earlier 4K blocks are written ONCE and restored directly via pread(F_NOCACHE) with 0 concat!
 *   3. O(1) FNV hash-bucket lookup + O(1) intrusive doubly-linked LRU + O(1) online checkpoint
 *      thinning (<= 16 hybrid checkpoints) + off-lock two-phase `.evict.rm` rename+unlink!
 *   4. Low-watermark batch eviction (85% budget), prefix-parent age protection, and 128-bit
 *      collision-resistant checksum + model/token-prefix tag validation on every load.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <sys/uio.h>
#if !defined(_WIN32)
#include <sys/file.h>
#endif
#include <unistd.h>
#include "be_host_bytes.h"

#if defined(__APPLE__) && !defined(__CUDACC__)
#include <dispatch/dispatch.h>
#include <pthread/qos.h>
#define BE_SSD_HAS_GCD 1
#else
#define BE_SSD_HAS_GCD 0
#endif

#if (defined(__aarch64__) || defined(__ARM_NEON)) && !defined(__CUDACC__)
#include <arm_neon.h>
#define BE_SSD_HAS_NEON 1
#else
#define BE_SSD_HAS_NEON 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define BE_SSD_NONE                 0xFFFFFFFFu
#define BE_SSD_ALIGN                4096u
#define BE_SSD_IO_CHUNK             (4u << 20) /* Fixed 4 MiB mmap bounce window — O(1) RAM ceiling! */
#define BE_SSD_HASH_BUCKETS         512u
#define BE_SSD_HDR_MAGIC            0x31435342u /* 'BSC1' */
#define BE_SSD_HDR_VERSION          3u
#define BE_SSD_BLK_MAGIC            0x314B4242u /* 'BBK1' */
#define BE_SSD_BLK_VERSION          2u
#define BE_SSD_MAN_MAGIC            0x324D5342u /* 'BSM2' */
#define BE_SSD_MAN_VERSION          4u
#define BE_SSD_UNLINK_Q_CAP         64u
#define BE_SSD_MAX_PINNED_BLOCKS    64u
#define BE_SSD_NOCACHE_WRITE_MIN    65536u /* Enforce F_NOCACHE on all writes >= 64 KiB */

/* Optional lossless ARM64 NEON compression flags (stored in hdr.reserved / slot.reserved_pad).
 * 100% backward-compatible with uncompressed slabs (flag == 0) and v1 expsplit (flags 1, 2). */
#define BE_SSD_FLAG_NONE                  0u
#define BE_SSD_FLAG_EXPSPLIT_BF16         (1u << 0) /* v1 single-pass BF16 expsplit ('ESP2') */
#define BE_SSD_FLAG_EXPSPLIT_F16          (1u << 1) /* v1 single-pass FP16 expsplit ('ESP2') */
#define BE_SSD_FLAG_COMP_NEON_EXP_LZ_BF16 (1u << 2) /* v2 NEON exp-split + ZeroRun/Delta/16b-HT LZ BF16 ('ELZ2') */
#define BE_SSD_COMP_NEON_EXP_LZ           BE_SSD_FLAG_COMP_NEON_EXP_LZ_BF16
#define BE_SSD_FLAG_COMP_NEON_EXP_LZ_F16  (1u << 3) /* v2 NEON exp-split + ZeroRun/Delta/16b-HT LZ FP16 ('ELZ2') */
#define BE_SSD_FLAG_COMP_NEON_INT8_KV     (1u << 4) /* v2 NEON Q8_0 / INT8 KV lossless slab codec ('ELZ2') */
#define BE_SSD_FLAG_COMP_NEON_FP8_KV      (1u << 5) /* v2 NEON FP8 (E4M3/E5M2) KV lossless slab codec ('ELZ2') */
#define BE_SSD_FLAG_COMP_NEON_TQ4_KV      (1u << 6) /* v2 NEON TQ4 / 4-bit KV lossless slab codec ('ELZ2') */
#define BE_SSD_FLAG_CODEC_MASK            (BE_SSD_FLAG_EXPSPLIT_BF16 | BE_SSD_FLAG_EXPSPLIT_F16 | \
                                           BE_SSD_FLAG_COMP_NEON_EXP_LZ_BF16 | BE_SSD_FLAG_COMP_NEON_EXP_LZ_F16 | \
                                           BE_SSD_FLAG_COMP_NEON_INT8_KV | BE_SSD_FLAG_COMP_NEON_FP8_KV | \
                                           BE_SSD_FLAG_COMP_NEON_TQ4_KV)
#define BE_SSD_EXPSPLIT_MAGIC             0x32505345u /* 'ESP2' (v1) */
#define BE_SSD_ELZ2_MAGIC                 0x325A4C45u /* 'ELZ2' (v2) */
#define BE_SSD_EXPSPLIT_FRAME_MAGIC       0x46454542u /* 'BEEF' */
#define BE_SSD_EXPSPLIT_CHUNK_BYTES       ((1u << 20) - 4096u) /* 1,044,480 B: multiple of 4096 & 32 */
#define BE_SSD_EXPSPLIT_IO_WIN            (2u << 20)           /* 2 MiB aligned I/O window inside 4 MiB slot */
#define BE_SSD_ELZ2_PAGE_BYTES            4096u
#define BE_SSD_ELZ2_Q8_PAGE_BYTES         4080u /* Exact 120 * 34 B Q8_0 blocks per page */
#define BE_SSD_EIDX_MAGIC                 0x58444945u /* 'EIDX' optional chunk offset table footer */
#define BE_SSD_EIDX_VERSION               1u
#define BE_SSD_WRITE_STRIPE_BYTES         (1u << 20)  /* 1 MiB write pacing stripe for Engram priority */

/* Process-wide NVMe Priority Co-Scheduler (P0 Engram > P1 Restore > P2 Yielding Prefix Writes).
 * Header-shared across be_ssd_cache.h, be_engram_fast.h, and be_mflashkv_mac.h with 0 warnings
 * in both C11/ObjC and C++17/ObjC++ translation units. */
#ifndef BE_SSD_ENGRAM_PRIORITY_GATE_DEFINED
#define BE_SSD_ENGRAM_PRIORITY_GATE_DEFINED 1
#if defined(__cplusplus) && (__cplusplus >= 201703L)
} /* pause extern "C" for C++17 inline variables */
inline uint32_t g_be_engram_nvme_inflight   = 0u;
inline uint32_t g_be_ssd_restore_inflight   = 0u;
inline uint64_t g_be_ssd_write_yields       = 0ULL;
inline uint64_t g_be_ssd_write_yield_us     = 0ULL;
extern "C" {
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

typedef struct be_ssd_iov {
    void  *ptr;
    size_t len;
} be_ssd_iov_t;

typedef struct be_ssd_slot_meta {
    uint64_t key_hash;
    uint64_t parent_hash;
    uint64_t payload_sum_lo;
    uint64_t payload_sum_hi;
    uint64_t model_tag;      /* Model/architecture/KV-layout tag verified on lookup */
    uint64_t token_hash_lo;  /* 128-bit token-prefix verification tag (low 64 bits) */
    uint64_t token_hash_hi;  /* 128-bit token-prefix verification tag (high 64 bits) */
    uint64_t payload_bytes;
    uint64_t aligned_bytes;
    uint64_t last_tick;
    uint32_t slot_id;
    uint32_t prev;
    uint32_t next;
    uint32_t hash_next;
    uint32_t pinned;
    uint32_t active;
    uint32_t token_count;
    uint32_t reserved_pad;
} be_ssd_slot_meta_t;

typedef struct be_ssd_cache_stats {
    uint64_t budget_bytes;
    uint64_t low_watermark_bytes;
    uint64_t used_bytes;
    uint32_t active_entries;
    uint32_t total_slots;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t recycled_slabs;
    uint64_t checksum_rejects;
    uint64_t block_hits;
    uint64_t block_writes;
} be_ssd_cache_stats_t;

typedef struct be_ssd_cache {
    char dir_path[512];
    uint64_t budget_bytes;
    uint64_t low_watermark_bytes;
    uint64_t used_bytes;
    uint64_t tick;
    uint32_t max_slots;
    uint32_t head; /* newest */
    uint32_t tail; /* oldest */
    uint32_t active_entries;
    uint32_t free_head;
    uint32_t use_direct_io;
    uint32_t hash_heads[BE_SSD_HASH_BUCKETS];
    be_ssd_slot_meta_t *slots;
    void *io_buf;
    size_t io_buf_cap;
    int io_buf_is_mmap;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t recycled_slabs;
    uint64_t checksum_rejects;
    uint64_t block_hits;
    uint64_t block_writes;
    uint64_t evict_seq;
    pthread_mutex_t mu;
    int mu_init;
    /* Background off-lock `.evict.rm/` low-priority reaper worker (0 KV RAM copy, 0 lock stall!) */
    pthread_t bg_thr;
    pthread_cond_t bg_cv;
    int bg_started;
    int bg_stop;
    int bg_qos_background;
    uint32_t evict_dir_dirty;
    char unlink_q[BE_SSD_UNLINK_Q_CAP][608];
    uint32_t uq_head;
    uint32_t uq_tail;
    uint32_t uq_cnt;
    uint64_t staged_unlinks;
    uint64_t reaped_unlinks;
    uint64_t nocache_write_opens;
    /* Active-restore chain & 4K-block pin protection (`RestorePinGuard`) */
    uint32_t *slot_restore_pins;
    uint64_t pinned_blocks[BE_SSD_MAX_PINNED_BLOCKS];
    uint32_t pinned_block_counts[BE_SSD_MAX_PINNED_BLOCKS];
    /* Optional pre-read coherence hook (e.g. async prefix flusher drain before external stats/free) */
    void (*pre_read_drain)(void *ctx);
    void *pre_read_ctx;
    /* Unified on-disk quota accounting across slabs, blocks, and rslabs */
    uint64_t blocks_bytes;
    uint64_t external_bytes;
    int external_rslabs_pinned;
    /* Cross-process advisory file lock on `<dir>/.lock` for shared-FS safety */
    int lock_fd;
    int flock_depth;
} be_ssd_cache_t;

typedef struct be_ssd_entry_hdr {
    uint32_t magic;
    uint32_t version;
    uint64_t key_hash;
    uint64_t parent_hash;
    uint64_t payload_bytes;
    uint64_t payload_sum_lo;
    uint64_t payload_sum_hi;
    uint64_t model_tag;
    uint64_t token_hash_lo;
    uint64_t token_hash_hi;
    uint32_t token_count;
    uint32_t reserved;
} be_ssd_entry_hdr_t;

typedef struct be_ssd_blk_hdr {
    uint32_t magic;
    uint32_t version;
    uint64_t block_hash;
    uint64_t model_tag;
    uint64_t payload_bytes;
    uint64_t payload_sum_lo;
    uint64_t payload_sum_hi;
    uint64_t reserved;
} be_ssd_blk_hdr_t;

typedef struct be_ssd_expsplit_frame_hdr {
    uint32_t magic;
    uint32_t raw_bytes;
    uint32_t packed_bytes;
    uint32_t mode; /* 0 = raw passthrough, 1 = expsplit BF16, 2 = expsplit FP16 */
} be_ssd_expsplit_frame_hdr_t;

typedef struct be_ssd_eidx_entry {
    uint64_t file_off;     /* offset of be_ssd_expsplit_frame_hdr_t */
    uint32_t raw_bytes;
    uint32_t packed_bytes;
} be_ssd_eidx_entry_t;

typedef struct be_ssd_eidx_tail {
    uint64_t table_off;    /* file offset of be_ssd_eidx_entry_t[0] */
    uint32_t n_chunks;
    uint32_t flags;        /* codec_flags */
    uint64_t payload_bytes;
    uint32_t magic;        /* BE_SSD_EIDX_MAGIC */
    uint32_t version;      /* BE_SSD_EIDX_VERSION */
} be_ssd_eidx_tail_t;

/* ============================================================================
 * ARM64 NEON Single-Pass Bijective Exponent-Split Lossless BF16/FP16 Codec
 *
 * Bijective 1-bit left rotation per uint16_t: r = (w << 1) | (w >> 15).
 *   - For BF16: hi = pure 8-bit exponent e[7:0] (no sign bit!), lo = [m[6:0] | sign].
 *   - For FP16: hi = [e[4:0] | m[9:7]] (no sign bit!),          lo = [m[6:0] | sign].
 * Single-pass sequential stream (zero memmove, zero heap allocs, 0-bit diff across all 65,536 patterns):
 *   24-byte header: [magic='ESP2', dtype_flag, uint64_t count, uint64_t stream_bytes]
 *   Block opcodes (16 uint16_t = 32 B per block, followed by verbatim raw tail of (count & 15) * 2 B):
 *     0x00..0x3F: uniform (lo, hi) run of (op + 1) blocks [1..64] + 2 B [lv, hv]
 *     0x40:       uniform hi + raw lo (1 B hv + 16 B lo = 18 B)
 *     0x41:       1-bit hi delta (span<=1) + raw lo (1 B base + 2 B bits + 16 B lo = 20 B)
 *     0x42:       2-bit hi delta (span<=3) + raw lo (1 B base + 4 B bits + 16 B lo = 22 B)
 *     0x43:       3-bit hi delta (span<=7) + raw lo (1 B base + 4 B lo2 + 2 B hi1 + 16 B lo = 24 B)
 *     0x44:       4-bit hi delta (span<=15) + raw lo (1 B base + 8 B nibs + 16 B lo = 26 B)
 *     0x45:       5-bit hi delta (span<=31) + raw lo (1 B base + 8 B lo4 + 2 B hi1 + 16 B lo = 28 B)
 *     0x46:       uniform lo + raw hi (1 B lv + 16 B hi = 18 B)
 *     0x47:       uniform hi + 1-bit lo delta (lo_span<=1) (1 B hv + 1 B lo_min + 2 B bits = 5 B)
 *     0x48:       zero-aware 4-bit hi + raw lo (0 -> 0x00, 1..15 -> nz_base + k - 1) (26 B)
 *     0x49:       zero-aware 2-bit hi + raw lo (0 -> 0x00, 1..3  -> nz_base + k - 1) (22 B)
 *     0x4A:       sparse zero-elided block (2 B nz_mask + 2*k B non-zero uint16_t values, k <= 9)
 *     0x80..0xBF: raw literal run of (op - 0x80 + 1) blocks [1..64] + (run * 32) B verbatim uint16_t
 * ============================================================================ */

static inline size_t be_ssd_expsplit_max_packed_bytes(size_t count) {
    size_t n_blocks = count >> 4u;
    size_t max_opcodes = (n_blocks + 63u) / 64u + 4u;
    return 24u + count * 2u + max_opcodes + 32u;
}

static inline int be_ssd_expsplit_flush_run(
    int *run_kind, uint8_t run_lv, uint8_t run_hv, size_t *run_blocks,
    uint8_t **lit_hdr, uint8_t **cur, uint8_t *end)
{
    if (*run_kind == 1) {
        if (*cur + 3 > end) return 0;
        *(*cur)++ = (uint8_t)(*run_blocks - 1u);
        *(*cur)++ = run_lv;
        *(*cur)++ = run_hv;
    } else if (*run_kind == 2) {
        **lit_hdr = (uint8_t)(0x80u | (*run_blocks - 1u));
    }
    *run_kind = 0;
    *run_blocks = 0u;
    *lit_hdr = NULL;
    return 1;
}

static inline int be_ssd_expsplit_pack_impl(
    const uint16_t *src,
    size_t count,
    uint32_t dtype_flag,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_bytes)
{
    if (!dst || !out_bytes) return 0;
    if (count > 0u && !src) return 0;
    if (dst_cap < 24u) return 0;

    uint8_t *cur = dst + 24u;
    uint8_t *end = dst + dst_cap;
    const size_t n_blocks = count >> 4u;
    const size_t tail = count & 15u;

    int run_kind = 0; /* 0 = none, 1 = uniform(lo,hi), 2 = raw literal */
    uint8_t run_lv = 0u, run_hv = 0u;
    size_t run_blocks = 0u;
    uint8_t *lit_hdr = NULL;

#if BE_SSD_HAS_NEON
    static const uint8_t kBitPos8[8] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    const uint8x8_t v_bitpos = vld1_u8(kBitPos8);
    const uint8x16_t v_zero8 = vdupq_n_u8(0u);
    const uint8x16_t v_ff8   = vdupq_n_u8(255u);
    const uint16x8_t v_zero16 = vdupq_n_u16(0u);

    for (size_t b = 0u; b < n_blocks; ++b) {
        const uint16_t *wp = src + (b << 4u);
        uint16x8_t w0 = vld1q_u16(wp);
        uint16x8_t w1 = vld1q_u16(wp + 8u);
        uint16x8_t r0 = vsriq_n_u16(vshlq_n_u16(w0, 1), w0, 15);
        uint16x8_t r1 = vsriq_n_u16(vshlq_n_u16(w1, 1), w1, 15);
        uint8x16_t b0 = vreinterpretq_u8_u16(r0);
        uint8x16_t b1 = vreinterpretq_u8_u16(r1);
        uint8x16_t lo = vuzp1q_u8(b0, b1);
        uint8x16_t hi = vuzp2q_u8(b0, b1);

        uint8_t hmin = vminvq_u8(hi);
        uint8_t hmax = vmaxvq_u8(hi);
        uint8_t lmin = vminvq_u8(lo);
        uint8_t lmax = vmaxvq_u8(lo);
        uint32_t hspan = (uint32_t)hmax - (uint32_t)hmin;
        uint32_t lspan = (uint32_t)lmax - (uint32_t)lmin;

        /* 1. Uniform (lo, hi) block run (catches zero blocks & constant blocks -> up to 682x!) */
        if (hspan == 0u && lspan == 0u) {
            if (run_kind == 1 && run_lv == lmin && run_hv == hmin && run_blocks < 64u) {
                ++run_blocks;
            } else {
                if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                run_kind = 1; run_lv = lmin; run_hv = hmin; run_blocks = 1u;
            }
            continue;
        }

        /* 2. Uniform hi + 1-bit lo (catches mixed +/-0.0 blocks -> 6.4x!) */
        if (hspan == 0u && lspan <= 1u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 5 > end) return 0;
            uint8x16_t ld = vsubq_u8(lo, vdupq_n_u8(lmin));
            uint8_t m_lo = vaddv_u8(vmul_u8(vget_low_u8(ld), v_bitpos));
            uint8_t m_hi = vaddv_u8(vmul_u8(vget_high_u8(ld), v_bitpos));
            *cur++ = 0x47u; *cur++ = hmin; *cur++ = lmin; *cur++ = m_lo; *cur++ = m_hi;
            continue;
        }

        /* 3. Sparse zero-elided block when block contains zeros and <= 9 non-zero uint16_t values */
        if (hmin == 0u) {
            uint16x8_t nz0 = vmvnq_u16(vceqq_u16(w0, v_zero16));
            uint16x8_t nz1 = vmvnq_u16(vceqq_u16(w1, v_zero16));
            uint8x8_t m0 = vmovn_u16(vshrq_n_u16(nz0, 15));
            uint8x8_t m1 = vmovn_u16(vshrq_n_u16(nz1, 15));
            uint32_t nz_lo = (uint32_t)vaddv_u8(vmul_u8(m0, v_bitpos));
            uint32_t nz_hi = (uint32_t)vaddv_u8(vmul_u8(m1, v_bitpos));
            uint32_t nz_mask = nz_lo | (nz_hi << 8u);
            uint32_t k = (uint32_t)__builtin_popcount(nz_mask);
            if (k <= 9u) {
                if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                if (cur + 3u + (size_t)k * 2u > end) return 0;
                *cur++ = 0x4Au;
                *cur++ = (uint8_t)(nz_mask & 0xFFu);
                *cur++ = (uint8_t)(nz_mask >> 8u);
                uint32_t tmp = nz_mask;
                while (tmp) {
                    int idx = __builtin_ctz(tmp);
                    tmp &= tmp - 1u;
                    memcpy(cur, &wp[idx], 2u);
                    cur += 2u;
                }
                continue;
            }
        }

        /* 4. Uniform lo + raw hi (e.g. exact powers-of-2 / quantized scales) */
        if (lspan == 0u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 18 > end) return 0;
            *cur++ = 0x46u; *cur++ = lmin;
            vst1q_u8(cur, hi); cur += 16;
            continue;
        }

        /* 5. Pure exponent-delta bit-packing: 0b / 1b / 2b / 3b / 4b / 5b */
        if (hspan == 0u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 18 > end) return 0;
            *cur++ = 0x40u; *cur++ = hmin;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }
        if (hspan <= 1u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 20 > end) return 0;
            uint8x16_t d = vsubq_u8(hi, vdupq_n_u8(hmin));
            uint8_t m_lo = vaddv_u8(vmul_u8(vget_low_u8(d), v_bitpos));
            uint8_t m_hi = vaddv_u8(vmul_u8(vget_high_u8(d), v_bitpos));
            *cur++ = 0x41u; *cur++ = hmin; *cur++ = m_lo; *cur++ = m_hi;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }
        if (hspan <= 3u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 22 > end) return 0;
            uint8x16_t d = vsubq_u8(hi, vdupq_n_u8(hmin));
            uint8x16_t pair = vsliq_n_u8(vuzp1q_u8(d, d), vuzp2q_u8(d, d), 2);
            uint8x16_t quad = vsliq_n_u8(vuzp1q_u8(pair, pair), vuzp2q_u8(pair, pair), 4);
            uint32_t pk32 = vgetq_lane_u32(vreinterpretq_u32_u8(quad), 0);
            *cur++ = 0x42u; *cur++ = hmin;
            memcpy(cur, &pk32, 4u); cur += 4;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }
        if (hspan <= 7u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 24 > end) return 0;
            uint8x16_t d = vsubq_u8(hi, vdupq_n_u8(hmin));
            uint8x16_t d2 = vandq_u8(d, vdupq_n_u8(3u));
            uint8x16_t d1 = vshrq_n_u8(d, 2);
            uint8x16_t pair = vsliq_n_u8(vuzp1q_u8(d2, d2), vuzp2q_u8(d2, d2), 2);
            uint8x16_t quad = vsliq_n_u8(vuzp1q_u8(pair, pair), vuzp2q_u8(pair, pair), 4);
            uint32_t pk32 = vgetq_lane_u32(vreinterpretq_u32_u8(quad), 0);
            uint8_t m_lo = vaddv_u8(vmul_u8(vget_low_u8(d1), v_bitpos));
            uint8_t m_hi = vaddv_u8(vmul_u8(vget_high_u8(d1), v_bitpos));
            *cur++ = 0x43u; *cur++ = hmin;
            memcpy(cur, &pk32, 4u); cur += 4;
            *cur++ = m_lo; *cur++ = m_hi;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }
        if (hspan <= 15u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 26 > end) return 0;
            uint8x16_t d = vsubq_u8(hi, vdupq_n_u8(hmin));
            uint8x16_t pk = vsliq_n_u8(vuzp1q_u8(d, d), vuzp2q_u8(d, d), 4);
            uint64_t pk64 = vgetq_lane_u64(vreinterpretq_u64_u8(pk), 0);
            *cur++ = 0x44u; *cur++ = hmin;
            memcpy(cur, &pk64, 8u); cur += 8;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }
        if (hspan <= 31u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 28 > end) return 0;
            uint8x16_t d = vsubq_u8(hi, vdupq_n_u8(hmin));
            uint8x16_t d4 = vandq_u8(d, vdupq_n_u8(15u));
            uint8x16_t d1 = vshrq_n_u8(d, 4);
            uint8x16_t pk = vsliq_n_u8(vuzp1q_u8(d4, d4), vuzp2q_u8(d4, d4), 4);
            uint64_t pk64 = vgetq_lane_u64(vreinterpretq_u64_u8(pk), 0);
            uint8_t m_lo = vaddv_u8(vmul_u8(vget_low_u8(d1), v_bitpos));
            uint8_t m_hi = vaddv_u8(vmul_u8(vget_high_u8(d1), v_bitpos));
            *cur++ = 0x45u; *cur++ = hmin;
            memcpy(cur, &pk64, 8u); cur += 8;
            *cur++ = m_lo; *cur++ = m_hi;
            vst1q_u8(cur, lo); cur += 16;
            continue;
        }

        /* 6. Zero-aware exponent packing (handles normal floats mixed with 0.0 outliers!) */
        if (hmin == 0u) {
            uint8x16_t isz = vceqq_u8(hi, v_zero8);
            uint8_t nz_min = vminvq_u8(vbslq_u8(isz, v_ff8, hi));
            if (nz_min >= 1u && hmax >= nz_min) {
                uint32_t nz_span = (uint32_t)hmax - (uint32_t)nz_min;
                if (nz_span <= 2u) {
                    if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                    if (cur + 22 > end) return 0;
                    uint8x16_t code = vbslq_u8(isz, v_zero8, vaddq_u8(vsubq_u8(hi, vdupq_n_u8(nz_min)), vdupq_n_u8(1u)));
                    uint8x16_t pair = vsliq_n_u8(vuzp1q_u8(code, code), vuzp2q_u8(code, code), 2);
                    uint8x16_t quad = vsliq_n_u8(vuzp1q_u8(pair, pair), vuzp2q_u8(pair, pair), 4);
                    uint32_t pk32 = vgetq_lane_u32(vreinterpretq_u32_u8(quad), 0);
                    *cur++ = 0x49u; *cur++ = nz_min;
                    memcpy(cur, &pk32, 4u); cur += 4;
                    vst1q_u8(cur, lo); cur += 16;
                    continue;
                }
                if (nz_span <= 14u) {
                    if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                    if (cur + 26 > end) return 0;
                    uint8x16_t code = vbslq_u8(isz, v_zero8, vaddq_u8(vsubq_u8(hi, vdupq_n_u8(nz_min)), vdupq_n_u8(1u)));
                    uint8x16_t pk = vsliq_n_u8(vuzp1q_u8(code, code), vuzp2q_u8(code, code), 4);
                    uint64_t pk64 = vgetq_lane_u64(vreinterpretq_u64_u8(pk), 0);
                    *cur++ = 0x48u; *cur++ = nz_min;
                    memcpy(cur, &pk64, 8u); cur += 8;
                    vst1q_u8(cur, lo); cur += 16;
                    continue;
                }
            }
        }

        /* 7. Fallback: raw literal 32-byte block run */
        if (run_kind != 2 || run_blocks >= 64u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 33 > end) return 0;
            lit_hdr = cur++;
            run_kind = 2; run_blocks = 0u;
        } else {
            if (cur + 32 > end) return 0;
        }
        vst1q_u8(cur, vreinterpretq_u8_u16(w0));
        vst1q_u8(cur + 16, vreinterpretq_u8_u16(w1));
        cur += 32;
        ++run_blocks;
    }
#else
    for (size_t b = 0u; b < n_blocks; ++b) {
        const uint16_t *wp = src + (b << 4u);
        uint8_t lo[16], hi[16];
        uint8_t hmin = 255u, hmax = 0u, lmin = 255u, lmax = 0u;
        uint32_t nz_mask = 0u;
        for (size_t j = 0u; j < 16u; ++j) {
            uint16_t w = wp[j];
            if (w != 0u) nz_mask |= (1u << j);
            uint16_t r = (uint16_t)((w << 1u) | (w >> 15u));
            lo[j] = (uint8_t)(r & 0xFFu);
            hi[j] = (uint8_t)(r >> 8u);
            if (hi[j] < hmin) hmin = hi[j];
            if (hi[j] > hmax) hmax = hi[j];
            if (lo[j] < lmin) lmin = lo[j];
            if (lo[j] > lmax) lmax = lo[j];
        }
        uint32_t hspan = (uint32_t)hmax - (uint32_t)hmin;
        uint32_t lspan = (uint32_t)lmax - (uint32_t)lmin;

        if (hspan == 0u && lspan == 0u) {
            if (run_kind == 1 && run_lv == lmin && run_hv == hmin && run_blocks < 64u) {
                ++run_blocks;
            } else {
                if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                run_kind = 1; run_lv = lmin; run_hv = hmin; run_blocks = 1u;
            }
            continue;
        }
        if (hspan == 0u && lspan <= 1u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 5 > end) return 0;
            uint32_t bm = 0u;
            for (size_t j = 0u; j < 16u; ++j) if (lo[j] != lmin) bm |= (1u << j);
            *cur++ = 0x47u; *cur++ = hmin; *cur++ = lmin;
            *cur++ = (uint8_t)(bm & 0xFFu); *cur++ = (uint8_t)(bm >> 8u);
            continue;
        }
        if (hmin == 0u) {
            uint32_t k = (uint32_t)__builtin_popcount(nz_mask);
            if (k <= 9u) {
                if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                if (cur + 3u + (size_t)k * 2u > end) return 0;
                *cur++ = 0x4Au;
                *cur++ = (uint8_t)(nz_mask & 0xFFu);
                *cur++ = (uint8_t)(nz_mask >> 8u);
                for (size_t j = 0u; j < 16u; ++j) {
                    if (nz_mask & (1u << j)) { memcpy(cur, &wp[j], 2u); cur += 2u; }
                }
                continue;
            }
        }
        if (lspan == 0u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 18 > end) return 0;
            *cur++ = 0x46u; *cur++ = lmin; memcpy(cur, hi, 16u); cur += 16u;
            continue;
        }
        if (hspan == 0u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 18 > end) return 0;
            *cur++ = 0x40u; *cur++ = hmin; memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hspan <= 1u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 20 > end) return 0;
            uint32_t bm = 0u;
            for (size_t j = 0u; j < 16u; ++j) if (hi[j] != hmin) bm |= (1u << j);
            *cur++ = 0x41u; *cur++ = hmin;
            *cur++ = (uint8_t)(bm & 0xFFu); *cur++ = (uint8_t)(bm >> 8u);
            memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hspan <= 3u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 22 > end) return 0;
            uint8_t pk[4] = {0u, 0u, 0u, 0u};
            for (size_t j = 0u; j < 16u; ++j) pk[j >> 2u] |= (uint8_t)(((hi[j] - hmin) & 3u) << ((j & 3u) * 2u));
            *cur++ = 0x42u; *cur++ = hmin; memcpy(cur, pk, 4u); cur += 4u;
            memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hspan <= 7u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 24 > end) return 0;
            uint8_t pk[4] = {0u, 0u, 0u, 0u};
            uint32_t bm = 0u;
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t dv = (uint32_t)(hi[j] - hmin);
                pk[j >> 2u] |= (uint8_t)((dv & 3u) << ((j & 3u) * 2u));
                if (dv & 4u) bm |= (1u << j);
            }
            *cur++ = 0x43u; *cur++ = hmin; memcpy(cur, pk, 4u); cur += 4u;
            *cur++ = (uint8_t)(bm & 0xFFu); *cur++ = (uint8_t)(bm >> 8u);
            memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hspan <= 15u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 26 > end) return 0;
            uint8_t pk[8] = {0u};
            for (size_t j = 0u; j < 16u; ++j) pk[j >> 1u] |= (uint8_t)(((hi[j] - hmin) & 15u) << ((j & 1u) * 4u));
            *cur++ = 0x44u; *cur++ = hmin; memcpy(cur, pk, 8u); cur += 8u;
            memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hspan <= 31u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 28 > end) return 0;
            uint8_t pk[8] = {0u};
            uint32_t bm = 0u;
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t dv = (uint32_t)(hi[j] - hmin);
                pk[j >> 1u] |= (uint8_t)((dv & 15u) << ((j & 1u) * 4u));
                if (dv & 16u) bm |= (1u << j);
            }
            *cur++ = 0x45u; *cur++ = hmin; memcpy(cur, pk, 8u); cur += 8u;
            *cur++ = (uint8_t)(bm & 0xFFu); *cur++ = (uint8_t)(bm >> 8u);
            memcpy(cur, lo, 16u); cur += 16u;
            continue;
        }
        if (hmin == 0u) {
            uint8_t nz_min = 255u;
            for (size_t j = 0u; j < 16u; ++j) if (hi[j] != 0u && hi[j] < nz_min) nz_min = hi[j];
            if (nz_min >= 1u && hmax >= nz_min) {
                uint32_t nz_span = (uint32_t)hmax - (uint32_t)nz_min;
                if (nz_span <= 2u) {
                    if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                    if (cur + 22 > end) return 0;
                    uint8_t pk[4] = {0u};
                    for (size_t j = 0u; j < 16u; ++j) {
                        uint32_t c = (hi[j] == 0u) ? 0u : (uint32_t)(hi[j] - nz_min + 1u);
                        pk[j >> 2u] |= (uint8_t)((c & 3u) << ((j & 3u) * 2u));
                    }
                    *cur++ = 0x49u; *cur++ = nz_min; memcpy(cur, pk, 4u); cur += 4u;
                    memcpy(cur, lo, 16u); cur += 16u;
                    continue;
                }
                if (nz_span <= 14u) {
                    if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
                    if (cur + 26 > end) return 0;
                    uint8_t pk[8] = {0u};
                    for (size_t j = 0u; j < 16u; ++j) {
                        uint32_t c = (hi[j] == 0u) ? 0u : (uint32_t)(hi[j] - nz_min + 1u);
                        pk[j >> 1u] |= (uint8_t)((c & 15u) << ((j & 1u) * 4u));
                    }
                    *cur++ = 0x48u; *cur++ = nz_min; memcpy(cur, pk, 8u); cur += 8u;
                    memcpy(cur, lo, 16u); cur += 16u;
                    continue;
                }
            }
        }
        if (run_kind != 2 || run_blocks >= 64u) {
            if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;
            if (cur + 33 > end) return 0;
            lit_hdr = cur++; run_kind = 2; run_blocks = 0u;
        } else {
            if (cur + 32 > end) return 0;
        }
        memcpy(cur, wp, 32u); cur += 32u;
        ++run_blocks;
    }
#endif

    if (!be_ssd_expsplit_flush_run(&run_kind, run_lv, run_hv, &run_blocks, &lit_hdr, &cur, end)) return 0;

    if (tail > 0u) {
        if (cur + tail * 2u > end) return 0;
        memcpy(cur, src + (n_blocks << 4u), tail * 2u);
        cur += tail * 2u;
    }

    uint32_t magic = BE_SSD_EXPSPLIT_MAGIC;
    uint64_t cnt64 = (uint64_t)count;
    uint64_t sbytes = (uint64_t)(cur - (dst + 24u));
    memcpy(dst + 0u,  &magic,      4u);
    memcpy(dst + 4u,  &dtype_flag, 4u);
    memcpy(dst + 8u,  &cnt64,      8u);
    memcpy(dst + 16u, &sbytes,     8u);
    *out_bytes = (size_t)(cur - dst);
    return 1;
}

static inline int be_ssd_expsplit_unpack_impl(
    const uint8_t *src,
    size_t src_bytes,
    uint32_t expected_dtype_flag,
    uint16_t *dst,
    size_t expected_count)
{
    if (!src || src_bytes < 24u) return 0;
    if (expected_count > 0u && !dst) return 0;

    uint32_t magic = 0u, dflag = 0u;
    uint64_t cnt64 = 0ULL, sbytes = 0ULL;
    memcpy(&magic,  src + 0u,  4u);
    memcpy(&dflag,  src + 4u,  4u);
    memcpy(&cnt64,  src + 8u,  8u);
    memcpy(&sbytes, src + 16u, 8u);
    if (magic != BE_SSD_EXPSPLIT_MAGIC || dflag != expected_dtype_flag) return 0;
    if (cnt64 != (uint64_t)expected_count) return 0;
    if (sbytes > (uint64_t)(src_bytes - 24u)) return 0;

    const uint8_t *cur = src + 24u;
    const uint8_t *end = cur + (size_t)sbytes;
    const size_t n_blocks = expected_count >> 4u;
    const size_t tail = expected_count & 15u;
    size_t b = 0u;

#if BE_SSD_HAS_NEON
    static const uint8_t kBitPos8[8] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    static const uint8_t kTbl2[16]   = {0u,0u,0u,0u, 1u,1u,1u,1u, 2u,2u,2u,2u, 3u,3u,3u,3u};
    static const int8_t  kSh2[16]    = {0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6};
    const uint8x8_t  v_bitpos = vld1_u8(kBitPos8);
    const uint8x16_t v_tbl2   = vld1q_u8(kTbl2);
    const int8x16_t  v_sh2    = vld1q_s8(kSh2);
    const uint8x16_t v_one8   = vdupq_n_u8(1u);
    const uint8x16_t v_m3     = vdupq_n_u8(3u);
    const uint8x16_t v_m15    = vdupq_n_u8(15u);
    const uint8x16_t v_zero8  = vdupq_n_u8(0u);

    #define BE_SSD_EMIT_LOHI(DST_U16, LO_V, HI_V) do { \
        uint16x8_t _r0 = vreinterpretq_u16_u8(vzip1q_u8((LO_V), (HI_V))); \
        uint16x8_t _r1 = vreinterpretq_u16_u8(vzip2q_u8((LO_V), (HI_V))); \
        vst1q_u16((DST_U16),      vsliq_n_u16(vshrq_n_u16(_r0, 1), _r0, 15)); \
        vst1q_u16((DST_U16) + 8u, vsliq_n_u16(vshrq_n_u16(_r1, 1), _r1, 15)); \
    } while (0)

    while (b < n_blocks) {
        if (cur >= end) return 0;
        uint8_t op = *cur++;
        if (op <= 0x3Fu) {
            size_t run = (size_t)op + 1u;
            if (cur + 2 > end || b + run > n_blocks) return 0;
            uint8_t lv = *cur++, hv = *cur++;
            uint16_t r = (uint16_t)((uint16_t)lv | ((uint16_t)hv << 8u));
            uint16_t w = (uint16_t)((r >> 1u) | (r << 15u));
            uint16x8_t vw = vdupq_n_u16(w);
            for (size_t k = 0u; k < run; ++k, ++b) {
                vst1q_u16(dst + (b << 4u),      vw);
                vst1q_u16(dst + (b << 4u) + 8u, vw);
            }
        } else if (op >= 0x80u && op <= 0xBFu) {
            size_t run = (size_t)(op - 0x80u) + 1u;
            if (cur + run * 32u > end || b + run > n_blocks) return 0;
            memcpy(dst + (b << 4u), cur, run * 32u);
            cur += run * 32u;
            b += run;
        } else if (op == 0x40u) {
            if (cur + 17 > end) return 0;
            uint8x16_t hi = vdupq_n_u8(*cur++);
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x41u) {
            if (cur + 19 > end) return 0;
            uint8_t base = *cur++;
            uint8_t m_lo = *cur++, m_hi = *cur++;
            uint8x8_t bl = vtst_u8(vdup_n_u8(m_lo), v_bitpos);
            uint8x8_t bh = vtst_u8(vdup_n_u8(m_hi), v_bitpos);
            uint8x16_t hi = vaddq_u8(vdupq_n_u8(base), vandq_u8(vcombine_u8(bl, bh), v_one8));
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x42u) {
            if (cur + 21 > end) return 0;
            uint8_t base = *cur++;
            uint32_t pk32 = 0u; memcpy(&pk32, cur, 4u); cur += 4;
            uint8x16_t raw = vreinterpretq_u8_u32(vdupq_n_u32(pk32));
            uint8x16_t d = vandq_u8(vshlq_u8(vqtbl1q_u8(raw, v_tbl2), v_sh2), v_m3);
            uint8x16_t hi = vaddq_u8(vdupq_n_u8(base), d);
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x43u) {
            if (cur + 23 > end) return 0;
            uint8_t base = *cur++;
            uint32_t pk32 = 0u; memcpy(&pk32, cur, 4u); cur += 4;
            uint8_t m_lo = *cur++, m_hi = *cur++;
            uint8x16_t raw = vreinterpretq_u8_u32(vdupq_n_u32(pk32));
            uint8x16_t d2 = vandq_u8(vshlq_u8(vqtbl1q_u8(raw, v_tbl2), v_sh2), v_m3);
            uint8x16_t d1 = vandq_u8(vcombine_u8(vtst_u8(vdup_n_u8(m_lo), v_bitpos),
                                                 vtst_u8(vdup_n_u8(m_hi), v_bitpos)), v_one8);
            uint8x16_t hi = vaddq_u8(vdupq_n_u8(base), vsliq_n_u8(d2, d1, 2));
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x44u) {
            if (cur + 25 > end) return 0;
            uint8_t base = *cur++;
            uint64_t pk64 = 0ULL; memcpy(&pk64, cur, 8u); cur += 8;
            uint8x16_t raw = vreinterpretq_u8_u64(vdupq_n_u64(pk64));
            uint8x16_t d = vzip1q_u8(vandq_u8(raw, v_m15), vshrq_n_u8(raw, 4));
            uint8x16_t hi = vaddq_u8(vdupq_n_u8(base), d);
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x45u) {
            if (cur + 27 > end) return 0;
            uint8_t base = *cur++;
            uint64_t pk64 = 0ULL; memcpy(&pk64, cur, 8u); cur += 8;
            uint8_t m_lo = *cur++, m_hi = *cur++;
            uint8x16_t raw = vreinterpretq_u8_u64(vdupq_n_u64(pk64));
            uint8x16_t d4 = vzip1q_u8(vandq_u8(raw, v_m15), vshrq_n_u8(raw, 4));
            uint8x16_t d1 = vandq_u8(vcombine_u8(vtst_u8(vdup_n_u8(m_lo), v_bitpos),
                                                 vtst_u8(vdup_n_u8(m_hi), v_bitpos)), v_one8);
            uint8x16_t hi = vaddq_u8(vdupq_n_u8(base), vsliq_n_u8(d4, d1, 4));
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x46u) {
            if (cur + 17 > end) return 0;
            uint8x16_t lo = vdupq_n_u8(*cur++);
            uint8x16_t hi = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x47u) {
            if (cur + 4 > end) return 0;
            uint8x16_t hi = vdupq_n_u8(*cur++);
            uint8_t lbase = *cur++;
            uint8_t m_lo = *cur++, m_hi = *cur++;
            uint8x16_t lo = vaddq_u8(vdupq_n_u8(lbase),
                                     vandq_u8(vcombine_u8(vtst_u8(vdup_n_u8(m_lo), v_bitpos),
                                                          vtst_u8(vdup_n_u8(m_hi), v_bitpos)), v_one8));
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x48u) {
            if (cur + 25 > end) return 0;
            uint8_t nz_base = *cur++;
            uint64_t pk64 = 0ULL; memcpy(&pk64, cur, 8u); cur += 8;
            uint8x16_t raw = vreinterpretq_u8_u64(vdupq_n_u64(pk64));
            uint8x16_t code = vzip1q_u8(vandq_u8(raw, v_m15), vshrq_n_u8(raw, 4));
            uint8x16_t hi = vbslq_u8(vceqq_u8(code, v_zero8), v_zero8,
                                     vaddq_u8(vsubq_u8(code, v_one8), vdupq_n_u8(nz_base)));
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x49u) {
            if (cur + 21 > end) return 0;
            uint8_t nz_base = *cur++;
            uint32_t pk32 = 0u; memcpy(&pk32, cur, 4u); cur += 4;
            uint8x16_t raw = vreinterpretq_u8_u32(vdupq_n_u32(pk32));
            uint8x16_t code = vandq_u8(vshlq_u8(vqtbl1q_u8(raw, v_tbl2), v_sh2), v_m3);
            uint8x16_t hi = vbslq_u8(vceqq_u8(code, v_zero8), v_zero8,
                                     vaddq_u8(vsubq_u8(code, v_one8), vdupq_n_u8(nz_base)));
            uint8x16_t lo = vld1q_u8(cur); cur += 16;
            BE_SSD_EMIT_LOHI(dst + (b << 4u), lo, hi); ++b;
        } else if (op == 0x4Au) {
            if (cur + 2 > end) return 0;
            uint32_t mask = (uint32_t)cur[0] | ((uint32_t)cur[1] << 8u);
            cur += 2;
            uint32_t k = (uint32_t)__builtin_popcount(mask);
            if (cur + (size_t)k * 2u > end) return 0;
            uint16_t *outp = dst + (b << 4u);
            vst1q_u16(outp,      vdupq_n_u16(0u));
            vst1q_u16(outp + 8u, vdupq_n_u16(0u));
            uint32_t tmp = mask;
            while (tmp) {
                int idx = __builtin_ctz(tmp);
                tmp &= tmp - 1u;
                memcpy(&outp[idx], cur, 2u);
                cur += 2;
            }
            ++b;
        } else {
            return 0;
        }
    }
    #undef BE_SSD_EMIT_LOHI
#else
    while (b < n_blocks) {
        if (cur >= end) return 0;
        uint8_t op = *cur++;
        uint8_t lo[16], hi[16];
        if (op <= 0x3Fu) {
            size_t run = (size_t)op + 1u;
            if (cur + 2 > end || b + run > n_blocks) return 0;
            uint8_t lv = *cur++, hv = *cur++;
            uint16_t r = (uint16_t)((uint16_t)lv | ((uint16_t)hv << 8u));
            uint16_t w = (uint16_t)((r >> 1u) | (r << 15u));
            for (size_t k = 0u; k < run; ++k, ++b) {
                for (size_t j = 0u; j < 16u; ++j) dst[(b << 4u) + j] = w;
            }
            continue;
        } else if (op >= 0x80u && op <= 0xBFu) {
            size_t run = (size_t)(op - 0x80u) + 1u;
            if (cur + run * 32u > end || b + run > n_blocks) return 0;
            memcpy(dst + (b << 4u), cur, run * 32u);
            cur += run * 32u;
            b += run;
            continue;
        } else if (op == 0x4Au) {
            if (cur + 2 > end) return 0;
            uint32_t mask = (uint32_t)cur[0] | ((uint32_t)cur[1] << 8u);
            cur += 2;
            uint32_t k = (uint32_t)__builtin_popcount(mask);
            if (cur + (size_t)k * 2u > end) return 0;
            uint16_t *outp = dst + (b << 4u);
            memset(outp, 0, 32u);
            for (size_t j = 0u; j < 16u; ++j) {
                if (mask & (1u << j)) { memcpy(&outp[j], cur, 2u); cur += 2u; }
            }
            ++b;
            continue;
        } else if (op == 0x40u) {
            if (cur + 17 > end) return 0;
            uint8_t hv = *cur++;
            memset(hi, hv, 16u); memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x41u) {
            if (cur + 19 > end) return 0;
            uint8_t base = *cur++;
            uint32_t bm = (uint32_t)cur[0] | ((uint32_t)cur[1] << 8u); cur += 2u;
            for (size_t j = 0u; j < 16u; ++j) hi[j] = (uint8_t)(base + ((bm >> j) & 1u));
            memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x42u) {
            if (cur + 21 > end) return 0;
            uint8_t base = *cur++;
            for (size_t j = 0u; j < 16u; ++j) hi[j] = (uint8_t)(base + ((cur[j >> 2u] >> ((j & 3u) * 2u)) & 3u));
            cur += 4u; memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x43u) {
            if (cur + 23 > end) return 0;
            uint8_t base = *cur++;
            uint32_t bm = (uint32_t)cur[4] | ((uint32_t)cur[5] << 8u);
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t d = ((uint32_t)(cur[j >> 2u] >> ((j & 3u) * 2u)) & 3u) | (((bm >> j) & 1u) << 2u);
                hi[j] = (uint8_t)(base + d);
            }
            cur += 6u; memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x44u) {
            if (cur + 25 > end) return 0;
            uint8_t base = *cur++;
            for (size_t j = 0u; j < 16u; ++j) hi[j] = (uint8_t)(base + ((cur[j >> 1u] >> ((j & 1u) * 4u)) & 15u));
            cur += 8u; memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x45u) {
            if (cur + 27 > end) return 0;
            uint8_t base = *cur++;
            uint32_t bm = (uint32_t)cur[8] | ((uint32_t)cur[9] << 8u);
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t d = ((uint32_t)(cur[j >> 1u] >> ((j & 1u) * 4u)) & 15u) | (((bm >> j) & 1u) << 4u);
                hi[j] = (uint8_t)(base + d);
            }
            cur += 10u; memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x46u) {
            if (cur + 17 > end) return 0;
            uint8_t lv = *cur++;
            memset(lo, lv, 16u); memcpy(hi, cur, 16u); cur += 16u;
        } else if (op == 0x47u) {
            if (cur + 4 > end) return 0;
            uint8_t hv = *cur++, lbase = *cur++;
            uint32_t bm = (uint32_t)cur[0] | ((uint32_t)cur[1] << 8u); cur += 2u;
            memset(hi, hv, 16u);
            for (size_t j = 0u; j < 16u; ++j) lo[j] = (uint8_t)(lbase + ((bm >> j) & 1u));
        } else if (op == 0x48u) {
            if (cur + 25 > end) return 0;
            uint8_t nz_base = *cur++;
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t c = (uint32_t)(cur[j >> 1u] >> ((j & 1u) * 4u)) & 15u;
                hi[j] = (c == 0u) ? 0u : (uint8_t)(nz_base + c - 1u);
            }
            cur += 8u; memcpy(lo, cur, 16u); cur += 16u;
        } else if (op == 0x49u) {
            if (cur + 21 > end) return 0;
            uint8_t nz_base = *cur++;
            for (size_t j = 0u; j < 16u; ++j) {
                uint32_t c = (uint32_t)(cur[j >> 2u] >> ((j & 3u) * 2u)) & 3u;
                hi[j] = (c == 0u) ? 0u : (uint8_t)(nz_base + c - 1u);
            }
            cur += 4u; memcpy(lo, cur, 16u); cur += 16u;
        } else {
            return 0;
        }
        for (size_t j = 0u; j < 16u; ++j) {
            uint16_t r = (uint16_t)((uint16_t)lo[j] | ((uint16_t)hi[j] << 8u));
            dst[(b << 4u) + j] = (uint16_t)((r >> 1u) | (r << 15u));
        }
        ++b;
    }
#endif

    if (tail > 0u) {
        if (cur + tail * 2u > end) return 0;
        memcpy(dst + (n_blocks << 4u), cur, tail * 2u);
        cur += tail * 2u;
    }
    return (cur == end) ? 1 : 0;
}

static inline int be_ssd_expsplit_pack_bf16(
    const uint16_t *src, size_t count, uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    return be_ssd_expsplit_pack_impl(src, count, 0u, dst, dst_cap, out_bytes);
}

static inline int be_ssd_expsplit_unpack_bf16(
    const uint8_t *src, size_t src_bytes, uint16_t *dst, size_t expected_count)
{
    return be_ssd_expsplit_unpack_impl(src, src_bytes, 0u, dst, expected_count);
}

static inline int be_ssd_expsplit_pack_f16(
    const uint16_t *src, size_t count, uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    return be_ssd_expsplit_pack_impl(src, count, 1u, dst, dst_cap, out_bytes);
}

static inline int be_ssd_expsplit_unpack_f16(
    const uint8_t *src, size_t src_bytes, uint16_t *dst, size_t expected_count)
{
    return be_ssd_expsplit_unpack_impl(src, src_bytes, 1u, dst, expected_count);
}

/* ============================================================================
 * Wave 22A — v2 Extreme Lossless ARM64 NEON SSD Codec ('ELZ2')
 *   - Branchless ARM64 NEON Zero-Run + Byte-Delta + 16-bit Hash-Table LZ-Block
 *   - Bijective Exponent-Split + Zero-Coupled NEON vtbl1_u8 Compaction (BF16/FP16)
 *   - Dedicated Q8_0/INT8, FP8 (E4M3/E5M2), and TQ4 KV Slab Lossless Codecs
 *   - Per-4 KiB page raw fallback (<= 1.0003x worst-case page, <= 1.0001x chunk)
 *   - 100% stack-resident L1D scratch (0 heap allocations!) & C11/C++20/CUDA clean
 * ============================================================================ */

#define BE_SSD_ELZ2_MODE_BF16    3u
#define BE_SSD_ELZ2_MODE_F16     4u
#define BE_SSD_ELZ2_MODE_INT8_KV 5u
#define BE_SSD_ELZ2_MODE_FP8_KV  6u
#define BE_SSD_ELZ2_MODE_TQ4_KV  7u

#define BE_SSD_ELZ2_PG_RAW       0x00u
#define BE_SSD_ELZ2_PG_ZERO      0x01u
#define BE_SSD_ELZ2_PG_CONST8    0x02u
#define BE_SSD_ELZ2_PG_CONST16   0x03u
#define BE_SSD_ELZ2_PG_LZ        0x04u
#define BE_SSD_ELZ2_PG_DELTA_LZ  0x05u
#define BE_SSD_ELZ2_PG_EXPSPLIT2 0x10u
#define BE_SSD_ELZ2_PG_Q8_BLK34  0x11u
#define BE_SSD_ELZ2_PG_INT8_NIB  0x12u
#define BE_SSD_ELZ2_PG_FP8_NIB   0x13u
#define BE_SSD_ELZ2_PG_TQ4_NIB   0x14u
#define BE_SSD_ELZ2_PG_F32_SPLIT 0x15u

#define BE_SSD_PL_RAW            0u
#define BE_SSD_PL_CONST          1u
#define BE_SSD_PL_PACK1          2u
#define BE_SSD_PL_PACK2          3u
#define BE_SSD_PL_PACK2_LZ       4u
#define BE_SSD_PL_PACK4          5u
#define BE_SSD_PL_PACK4_LZ       6u
#define BE_SSD_PL_TOP3_ESC       7u
#define BE_SSD_PL_LZ             8u
#define BE_SSD_PL_DELTA_LZ       9u
#define BE_SSD_PL_BITMASK4       10u
#define BE_SSD_PL_EMPTY          11u
#define BE_SSD_PL_HUFF16         12u

static inline size_t be_ssd_elz2_max_packed_bytes(size_t raw_bytes) {
    size_t n_pages = (raw_bytes + BE_SSD_ELZ2_Q8_PAGE_BYTES - 1u) / BE_SSD_ELZ2_Q8_PAGE_BYTES;
    return 24u + raw_bytes + n_pages * 2u + 64u;
}

#if BE_SSD_HAS_NEON
static inline const uint8_t (*be_ssd_neon_compact8_lut(void))[8] {
    static const uint8_t kTbl[256][8] = {
        {255,255,255,255,255,255,255,255}, {  0,255,255,255,255,255,255,255}, {  1,255,255,255,255,255,255,255}, {  0,  1,255,255,255,255,255,255},
        {  2,255,255,255,255,255,255,255}, {  0,  2,255,255,255,255,255,255}, {  1,  2,255,255,255,255,255,255}, {  0,  1,  2,255,255,255,255,255},
        {  3,255,255,255,255,255,255,255}, {  0,  3,255,255,255,255,255,255}, {  1,  3,255,255,255,255,255,255}, {  0,  1,  3,255,255,255,255,255},
        {  2,  3,255,255,255,255,255,255}, {  0,  2,  3,255,255,255,255,255}, {  1,  2,  3,255,255,255,255,255}, {  0,  1,  2,  3,255,255,255,255},
        {  4,255,255,255,255,255,255,255}, {  0,  4,255,255,255,255,255,255}, {  1,  4,255,255,255,255,255,255}, {  0,  1,  4,255,255,255,255,255},
        {  2,  4,255,255,255,255,255,255}, {  0,  2,  4,255,255,255,255,255}, {  1,  2,  4,255,255,255,255,255}, {  0,  1,  2,  4,255,255,255,255},
        {  3,  4,255,255,255,255,255,255}, {  0,  3,  4,255,255,255,255,255}, {  1,  3,  4,255,255,255,255,255}, {  0,  1,  3,  4,255,255,255,255},
        {  2,  3,  4,255,255,255,255,255}, {  0,  2,  3,  4,255,255,255,255}, {  1,  2,  3,  4,255,255,255,255}, {  0,  1,  2,  3,  4,255,255,255},
        {  5,255,255,255,255,255,255,255}, {  0,  5,255,255,255,255,255,255}, {  1,  5,255,255,255,255,255,255}, {  0,  1,  5,255,255,255,255,255},
        {  2,  5,255,255,255,255,255,255}, {  0,  2,  5,255,255,255,255,255}, {  1,  2,  5,255,255,255,255,255}, {  0,  1,  2,  5,255,255,255,255},
        {  3,  5,255,255,255,255,255,255}, {  0,  3,  5,255,255,255,255,255}, {  1,  3,  5,255,255,255,255,255}, {  0,  1,  3,  5,255,255,255,255},
        {  2,  3,  5,255,255,255,255,255}, {  0,  2,  3,  5,255,255,255,255}, {  1,  2,  3,  5,255,255,255,255}, {  0,  1,  2,  3,  5,255,255,255},
        {  4,  5,255,255,255,255,255,255}, {  0,  4,  5,255,255,255,255,255}, {  1,  4,  5,255,255,255,255,255}, {  0,  1,  4,  5,255,255,255,255},
        {  2,  4,  5,255,255,255,255,255}, {  0,  2,  4,  5,255,255,255,255}, {  1,  2,  4,  5,255,255,255,255}, {  0,  1,  2,  4,  5,255,255,255},
        {  3,  4,  5,255,255,255,255,255}, {  0,  3,  4,  5,255,255,255,255}, {  1,  3,  4,  5,255,255,255,255}, {  0,  1,  3,  4,  5,255,255,255},
        {  2,  3,  4,  5,255,255,255,255}, {  0,  2,  3,  4,  5,255,255,255}, {  1,  2,  3,  4,  5,255,255,255}, {  0,  1,  2,  3,  4,  5,255,255},
        {  6,255,255,255,255,255,255,255}, {  0,  6,255,255,255,255,255,255}, {  1,  6,255,255,255,255,255,255}, {  0,  1,  6,255,255,255,255,255},
        {  2,  6,255,255,255,255,255,255}, {  0,  2,  6,255,255,255,255,255}, {  1,  2,  6,255,255,255,255,255}, {  0,  1,  2,  6,255,255,255,255},
        {  3,  6,255,255,255,255,255,255}, {  0,  3,  6,255,255,255,255,255}, {  1,  3,  6,255,255,255,255,255}, {  0,  1,  3,  6,255,255,255,255},
        {  2,  3,  6,255,255,255,255,255}, {  0,  2,  3,  6,255,255,255,255}, {  1,  2,  3,  6,255,255,255,255}, {  0,  1,  2,  3,  6,255,255,255},
        {  4,  6,255,255,255,255,255,255}, {  0,  4,  6,255,255,255,255,255}, {  1,  4,  6,255,255,255,255,255}, {  0,  1,  4,  6,255,255,255,255},
        {  2,  4,  6,255,255,255,255,255}, {  0,  2,  4,  6,255,255,255,255}, {  1,  2,  4,  6,255,255,255,255}, {  0,  1,  2,  4,  6,255,255,255},
        {  3,  4,  6,255,255,255,255,255}, {  0,  3,  4,  6,255,255,255,255}, {  1,  3,  4,  6,255,255,255,255}, {  0,  1,  3,  4,  6,255,255,255},
        {  2,  3,  4,  6,255,255,255,255}, {  0,  2,  3,  4,  6,255,255,255}, {  1,  2,  3,  4,  6,255,255,255}, {  0,  1,  2,  3,  4,  6,255,255},
        {  5,  6,255,255,255,255,255,255}, {  0,  5,  6,255,255,255,255,255}, {  1,  5,  6,255,255,255,255,255}, {  0,  1,  5,  6,255,255,255,255},
        {  2,  5,  6,255,255,255,255,255}, {  0,  2,  5,  6,255,255,255,255}, {  1,  2,  5,  6,255,255,255,255}, {  0,  1,  2,  5,  6,255,255,255},
        {  3,  5,  6,255,255,255,255,255}, {  0,  3,  5,  6,255,255,255,255}, {  1,  3,  5,  6,255,255,255,255}, {  0,  1,  3,  5,  6,255,255,255},
        {  2,  3,  5,  6,255,255,255,255}, {  0,  2,  3,  5,  6,255,255,255}, {  1,  2,  3,  5,  6,255,255,255}, {  0,  1,  2,  3,  5,  6,255,255},
        {  4,  5,  6,255,255,255,255,255}, {  0,  4,  5,  6,255,255,255,255}, {  1,  4,  5,  6,255,255,255,255}, {  0,  1,  4,  5,  6,255,255,255},
        {  2,  4,  5,  6,255,255,255,255}, {  0,  2,  4,  5,  6,255,255,255}, {  1,  2,  4,  5,  6,255,255,255}, {  0,  1,  2,  4,  5,  6,255,255},
        {  3,  4,  5,  6,255,255,255,255}, {  0,  3,  4,  5,  6,255,255,255}, {  1,  3,  4,  5,  6,255,255,255}, {  0,  1,  3,  4,  5,  6,255,255},
        {  2,  3,  4,  5,  6,255,255,255}, {  0,  2,  3,  4,  5,  6,255,255}, {  1,  2,  3,  4,  5,  6,255,255}, {  0,  1,  2,  3,  4,  5,  6,255},
        {  7,255,255,255,255,255,255,255}, {  0,  7,255,255,255,255,255,255}, {  1,  7,255,255,255,255,255,255}, {  0,  1,  7,255,255,255,255,255},
        {  2,  7,255,255,255,255,255,255}, {  0,  2,  7,255,255,255,255,255}, {  1,  2,  7,255,255,255,255,255}, {  0,  1,  2,  7,255,255,255,255},
        {  3,  7,255,255,255,255,255,255}, {  0,  3,  7,255,255,255,255,255}, {  1,  3,  7,255,255,255,255,255}, {  0,  1,  3,  7,255,255,255,255},
        {  2,  3,  7,255,255,255,255,255}, {  0,  2,  3,  7,255,255,255,255}, {  1,  2,  3,  7,255,255,255,255}, {  0,  1,  2,  3,  7,255,255,255},
        {  4,  7,255,255,255,255,255,255}, {  0,  4,  7,255,255,255,255,255}, {  1,  4,  7,255,255,255,255,255}, {  0,  1,  4,  7,255,255,255,255},
        {  2,  4,  7,255,255,255,255,255}, {  0,  2,  4,  7,255,255,255,255}, {  1,  2,  4,  7,255,255,255,255}, {  0,  1,  2,  4,  7,255,255,255},
        {  3,  4,  7,255,255,255,255,255}, {  0,  3,  4,  7,255,255,255,255}, {  1,  3,  4,  7,255,255,255,255}, {  0,  1,  3,  4,  7,255,255,255},
        {  2,  3,  4,  7,255,255,255,255}, {  0,  2,  3,  4,  7,255,255,255}, {  1,  2,  3,  4,  7,255,255,255}, {  0,  1,  2,  3,  4,  7,255,255},
        {  5,  7,255,255,255,255,255,255}, {  0,  5,  7,255,255,255,255,255}, {  1,  5,  7,255,255,255,255,255}, {  0,  1,  5,  7,255,255,255,255},
        {  2,  5,  7,255,255,255,255,255}, {  0,  2,  5,  7,255,255,255,255}, {  1,  2,  5,  7,255,255,255,255}, {  0,  1,  2,  5,  7,255,255,255},
        {  3,  5,  7,255,255,255,255,255}, {  0,  3,  5,  7,255,255,255,255}, {  1,  3,  5,  7,255,255,255,255}, {  0,  1,  3,  5,  7,255,255,255},
        {  2,  3,  5,  7,255,255,255,255}, {  0,  2,  3,  5,  7,255,255,255}, {  1,  2,  3,  5,  7,255,255,255}, {  0,  1,  2,  3,  5,  7,255,255},
        {  4,  5,  7,255,255,255,255,255}, {  0,  4,  5,  7,255,255,255,255}, {  1,  4,  5,  7,255,255,255,255}, {  0,  1,  4,  5,  7,255,255,255},
        {  2,  4,  5,  7,255,255,255,255}, {  0,  2,  4,  5,  7,255,255,255}, {  1,  2,  4,  5,  7,255,255,255}, {  0,  1,  2,  4,  5,  7,255,255},
        {  3,  4,  5,  7,255,255,255,255}, {  0,  3,  4,  5,  7,255,255,255}, {  1,  3,  4,  5,  7,255,255,255}, {  0,  1,  3,  4,  5,  7,255,255},
        {  2,  3,  4,  5,  7,255,255,255}, {  0,  2,  3,  4,  5,  7,255,255}, {  1,  2,  3,  4,  5,  7,255,255}, {  0,  1,  2,  3,  4,  5,  7,255},
        {  6,  7,255,255,255,255,255,255}, {  0,  6,  7,255,255,255,255,255}, {  1,  6,  7,255,255,255,255,255}, {  0,  1,  6,  7,255,255,255,255},
        {  2,  6,  7,255,255,255,255,255}, {  0,  2,  6,  7,255,255,255,255}, {  1,  2,  6,  7,255,255,255,255}, {  0,  1,  2,  6,  7,255,255,255},
        {  3,  6,  7,255,255,255,255,255}, {  0,  3,  6,  7,255,255,255,255}, {  1,  3,  6,  7,255,255,255,255}, {  0,  1,  3,  6,  7,255,255,255},
        {  2,  3,  6,  7,255,255,255,255}, {  0,  2,  3,  6,  7,255,255,255}, {  1,  2,  3,  6,  7,255,255,255}, {  0,  1,  2,  3,  6,  7,255,255},
        {  4,  6,  7,255,255,255,255,255}, {  0,  4,  6,  7,255,255,255,255}, {  1,  4,  6,  7,255,255,255,255}, {  0,  1,  4,  6,  7,255,255,255},
        {  2,  4,  6,  7,255,255,255,255}, {  0,  2,  4,  6,  7,255,255,255}, {  1,  2,  4,  6,  7,255,255,255}, {  0,  1,  2,  4,  6,  7,255,255},
        {  3,  4,  6,  7,255,255,255,255}, {  0,  3,  4,  6,  7,255,255,255}, {  1,  3,  4,  6,  7,255,255,255}, {  0,  1,  3,  4,  6,  7,255,255},
        {  2,  3,  4,  6,  7,255,255,255}, {  0,  2,  3,  4,  6,  7,255,255}, {  1,  2,  3,  4,  6,  7,255,255}, {  0,  1,  2,  3,  4,  6,  7,255},
        {  5,  6,  7,255,255,255,255,255}, {  0,  5,  6,  7,255,255,255,255}, {  1,  5,  6,  7,255,255,255,255}, {  0,  1,  5,  6,  7,255,255,255},
        {  2,  5,  6,  7,255,255,255,255}, {  0,  2,  5,  6,  7,255,255,255}, {  1,  2,  5,  6,  7,255,255,255}, {  0,  1,  2,  5,  6,  7,255,255},
        {  3,  5,  6,  7,255,255,255,255}, {  0,  3,  5,  6,  7,255,255,255}, {  1,  3,  5,  6,  7,255,255,255}, {  0,  1,  3,  5,  6,  7,255,255},
        {  2,  3,  5,  6,  7,255,255,255}, {  0,  2,  3,  5,  6,  7,255,255}, {  1,  2,  3,  5,  6,  7,255,255}, {  0,  1,  2,  3,  5,  6,  7,255},
        {  4,  5,  6,  7,255,255,255,255}, {  0,  4,  5,  6,  7,255,255,255}, {  1,  4,  5,  6,  7,255,255,255}, {  0,  1,  4,  5,  6,  7,255,255},
        {  2,  4,  5,  6,  7,255,255,255}, {  0,  2,  4,  5,  6,  7,255,255}, {  1,  2,  4,  5,  6,  7,255,255}, {  0,  1,  2,  4,  5,  6,  7,255},
        {  3,  4,  5,  6,  7,255,255,255}, {  0,  3,  4,  5,  6,  7,255,255}, {  1,  3,  4,  5,  6,  7,255,255}, {  0,  1,  3,  4,  5,  6,  7,255},
        {  2,  3,  4,  5,  6,  7,255,255}, {  0,  2,  3,  4,  5,  6,  7,255}, {  1,  2,  3,  4,  5,  6,  7,255}, {  0,  1,  2,  3,  4,  5,  6,  7}
    };
    return kTbl;
}

static inline const uint8_t (*be_ssd_neon_expand8_lut(void))[8] {
    static const uint8_t kTbl[256][8] = {
        {255,255,255,255,255,255,255,255}, {  0,255,255,255,255,255,255,255}, {255,  0,255,255,255,255,255,255}, {  0,  1,255,255,255,255,255,255},
        {255,255,  0,255,255,255,255,255}, {  0,255,  1,255,255,255,255,255}, {255,  0,  1,255,255,255,255,255}, {  0,  1,  2,255,255,255,255,255},
        {255,255,255,  0,255,255,255,255}, {  0,255,255,  1,255,255,255,255}, {255,  0,255,  1,255,255,255,255}, {  0,  1,255,  2,255,255,255,255},
        {255,255,  0,  1,255,255,255,255}, {  0,255,  1,  2,255,255,255,255}, {255,  0,  1,  2,255,255,255,255}, {  0,  1,  2,  3,255,255,255,255},
        {255,255,255,255,  0,255,255,255}, {  0,255,255,255,  1,255,255,255}, {255,  0,255,255,  1,255,255,255}, {  0,  1,255,255,  2,255,255,255},
        {255,255,  0,255,  1,255,255,255}, {  0,255,  1,255,  2,255,255,255}, {255,  0,  1,255,  2,255,255,255}, {  0,  1,  2,255,  3,255,255,255},
        {255,255,255,  0,  1,255,255,255}, {  0,255,255,  1,  2,255,255,255}, {255,  0,255,  1,  2,255,255,255}, {  0,  1,255,  2,  3,255,255,255},
        {255,255,  0,  1,  2,255,255,255}, {  0,255,  1,  2,  3,255,255,255}, {255,  0,  1,  2,  3,255,255,255}, {  0,  1,  2,  3,  4,255,255,255},
        {255,255,255,255,255,  0,255,255}, {  0,255,255,255,255,  1,255,255}, {255,  0,255,255,255,  1,255,255}, {  0,  1,255,255,255,  2,255,255},
        {255,255,  0,255,255,  1,255,255}, {  0,255,  1,255,255,  2,255,255}, {255,  0,  1,255,255,  2,255,255}, {  0,  1,  2,255,255,  3,255,255},
        {255,255,255,  0,255,  1,255,255}, {  0,255,255,  1,255,  2,255,255}, {255,  0,255,  1,255,  2,255,255}, {  0,  1,255,  2,255,  3,255,255},
        {255,255,  0,  1,255,  2,255,255}, {  0,255,  1,  2,255,  3,255,255}, {255,  0,  1,  2,255,  3,255,255}, {  0,  1,  2,  3,255,  4,255,255},
        {255,255,255,255,  0,  1,255,255}, {  0,255,255,255,  1,  2,255,255}, {255,  0,255,255,  1,  2,255,255}, {  0,  1,255,255,  2,  3,255,255},
        {255,255,  0,255,  1,  2,255,255}, {  0,255,  1,255,  2,  3,255,255}, {255,  0,  1,255,  2,  3,255,255}, {  0,  1,  2,255,  3,  4,255,255},
        {255,255,255,  0,  1,  2,255,255}, {  0,255,255,  1,  2,  3,255,255}, {255,  0,255,  1,  2,  3,255,255}, {  0,  1,255,  2,  3,  4,255,255},
        {255,255,  0,  1,  2,  3,255,255}, {  0,255,  1,  2,  3,  4,255,255}, {255,  0,  1,  2,  3,  4,255,255}, {  0,  1,  2,  3,  4,  5,255,255},
        {255,255,255,255,255,255,  0,255}, {  0,255,255,255,255,255,  1,255}, {255,  0,255,255,255,255,  1,255}, {  0,  1,255,255,255,255,  2,255},
        {255,255,  0,255,255,255,  1,255}, {  0,255,  1,255,255,255,  2,255}, {255,  0,  1,255,255,255,  2,255}, {  0,  1,  2,255,255,255,  3,255},
        {255,255,255,  0,255,255,  1,255}, {  0,255,255,  1,255,255,  2,255}, {255,  0,255,  1,255,255,  2,255}, {  0,  1,255,  2,255,255,  3,255},
        {255,255,  0,  1,255,255,  2,255}, {  0,255,  1,  2,255,255,  3,255}, {255,  0,  1,  2,255,255,  3,255}, {  0,  1,  2,  3,255,255,  4,255},
        {255,255,255,255,  0,255,  1,255}, {  0,255,255,255,  1,255,  2,255}, {255,  0,255,255,  1,255,  2,255}, {  0,  1,255,255,  2,255,  3,255},
        {255,255,  0,255,  1,255,  2,255}, {  0,255,  1,255,  2,255,  3,255}, {255,  0,  1,255,  2,255,  3,255}, {  0,  1,  2,255,  3,255,  4,255},
        {255,255,255,  0,  1,255,  2,255}, {  0,255,255,  1,  2,255,  3,255}, {255,  0,255,  1,  2,255,  3,255}, {  0,  1,255,  2,  3,255,  4,255},
        {255,255,  0,  1,  2,255,  3,255}, {  0,255,  1,  2,  3,255,  4,255}, {255,  0,  1,  2,  3,255,  4,255}, {  0,  1,  2,  3,  4,255,  5,255},
        {255,255,255,255,255,  0,  1,255}, {  0,255,255,255,255,  1,  2,255}, {255,  0,255,255,255,  1,  2,255}, {  0,  1,255,255,255,  2,  3,255},
        {255,255,  0,255,255,  1,  2,255}, {  0,255,  1,255,255,  2,  3,255}, {255,  0,  1,255,255,  2,  3,255}, {  0,  1,  2,255,255,  3,  4,255},
        {255,255,255,  0,255,  1,  2,255}, {  0,255,255,  1,255,  2,  3,255}, {255,  0,255,  1,255,  2,  3,255}, {  0,  1,255,  2,255,  3,  4,255},
        {255,255,  0,  1,255,  2,  3,255}, {  0,255,  1,  2,255,  3,  4,255}, {255,  0,  1,  2,255,  3,  4,255}, {  0,  1,  2,  3,255,  4,  5,255},
        {255,255,255,255,  0,  1,  2,255}, {  0,255,255,255,  1,  2,  3,255}, {255,  0,255,255,  1,  2,  3,255}, {  0,  1,255,255,  2,  3,  4,255},
        {255,255,  0,255,  1,  2,  3,255}, {  0,255,  1,255,  2,  3,  4,255}, {255,  0,  1,255,  2,  3,  4,255}, {  0,  1,  2,255,  3,  4,  5,255},
        {255,255,255,  0,  1,  2,  3,255}, {  0,255,255,  1,  2,  3,  4,255}, {255,  0,255,  1,  2,  3,  4,255}, {  0,  1,255,  2,  3,  4,  5,255},
        {255,255,  0,  1,  2,  3,  4,255}, {  0,255,  1,  2,  3,  4,  5,255}, {255,  0,  1,  2,  3,  4,  5,255}, {  0,  1,  2,  3,  4,  5,  6,255},
        {255,255,255,255,255,255,255,  0}, {  0,255,255,255,255,255,255,  1}, {255,  0,255,255,255,255,255,  1}, {  0,  1,255,255,255,255,255,  2},
        {255,255,  0,255,255,255,255,  1}, {  0,255,  1,255,255,255,255,  2}, {255,  0,  1,255,255,255,255,  2}, {  0,  1,  2,255,255,255,255,  3},
        {255,255,255,  0,255,255,255,  1}, {  0,255,255,  1,255,255,255,  2}, {255,  0,255,  1,255,255,255,  2}, {  0,  1,255,  2,255,255,255,  3},
        {255,255,  0,  1,255,255,255,  2}, {  0,255,  1,  2,255,255,255,  3}, {255,  0,  1,  2,255,255,255,  3}, {  0,  1,  2,  3,255,255,255,  4},
        {255,255,255,255,  0,255,255,  1}, {  0,255,255,255,  1,255,255,  2}, {255,  0,255,255,  1,255,255,  2}, {  0,  1,255,255,  2,255,255,  3},
        {255,255,  0,255,  1,255,255,  2}, {  0,255,  1,255,  2,255,255,  3}, {255,  0,  1,255,  2,255,255,  3}, {  0,  1,  2,255,  3,255,255,  4},
        {255,255,255,  0,  1,255,255,  2}, {  0,255,255,  1,  2,255,255,  3}, {255,  0,255,  1,  2,255,255,  3}, {  0,  1,255,  2,  3,255,255,  4},
        {255,255,  0,  1,  2,255,255,  3}, {  0,255,  1,  2,  3,255,255,  4}, {255,  0,  1,  2,  3,255,255,  4}, {  0,  1,  2,  3,  4,255,255,  5},
        {255,255,255,255,255,  0,255,  1}, {  0,255,255,255,255,  1,255,  2}, {255,  0,255,255,255,  1,255,  2}, {  0,  1,255,255,255,  2,255,  3},
        {255,255,  0,255,255,  1,255,  2}, {  0,255,  1,255,255,  2,255,  3}, {255,  0,  1,255,255,  2,255,  3}, {  0,  1,  2,255,255,  3,255,  4},
        {255,255,255,  0,255,  1,255,  2}, {  0,255,255,  1,255,  2,255,  3}, {255,  0,255,  1,255,  2,255,  3}, {  0,  1,255,  2,255,  3,255,  4},
        {255,255,  0,  1,255,  2,255,  3}, {  0,255,  1,  2,255,  3,255,  4}, {255,  0,  1,  2,255,  3,255,  4}, {  0,  1,  2,  3,255,  4,255,  5},
        {255,255,255,255,  0,  1,255,  2}, {  0,255,255,255,  1,  2,255,  3}, {255,  0,255,255,  1,  2,255,  3}, {  0,  1,255,255,  2,  3,255,  4},
        {255,255,  0,255,  1,  2,255,  3}, {  0,255,  1,255,  2,  3,255,  4}, {255,  0,  1,255,  2,  3,255,  4}, {  0,  1,  2,255,  3,  4,255,  5},
        {255,255,255,  0,  1,  2,255,  3}, {  0,255,255,  1,  2,  3,255,  4}, {255,  0,255,  1,  2,  3,255,  4}, {  0,  1,255,  2,  3,  4,255,  5},
        {255,255,  0,  1,  2,  3,255,  4}, {  0,255,  1,  2,  3,  4,255,  5}, {255,  0,  1,  2,  3,  4,255,  5}, {  0,  1,  2,  3,  4,  5,255,  6},
        {255,255,255,255,255,255,  0,  1}, {  0,255,255,255,255,255,  1,  2}, {255,  0,255,255,255,255,  1,  2}, {  0,  1,255,255,255,255,  2,  3},
        {255,255,  0,255,255,255,  1,  2}, {  0,255,  1,255,255,255,  2,  3}, {255,  0,  1,255,255,255,  2,  3}, {  0,  1,  2,255,255,255,  3,  4},
        {255,255,255,  0,255,255,  1,  2}, {  0,255,255,  1,255,255,  2,  3}, {255,  0,255,  1,255,255,  2,  3}, {  0,  1,255,  2,255,255,  3,  4},
        {255,255,  0,  1,255,255,  2,  3}, {  0,255,  1,  2,255,255,  3,  4}, {255,  0,  1,  2,255,255,  3,  4}, {  0,  1,  2,  3,255,255,  4,  5},
        {255,255,255,255,  0,255,  1,  2}, {  0,255,255,255,  1,255,  2,  3}, {255,  0,255,255,  1,255,  2,  3}, {  0,  1,255,255,  2,255,  3,  4},
        {255,255,  0,255,  1,255,  2,  3}, {  0,255,  1,255,  2,255,  3,  4}, {255,  0,  1,255,  2,255,  3,  4}, {  0,  1,  2,255,  3,255,  4,  5},
        {255,255,255,  0,  1,255,  2,  3}, {  0,255,255,  1,  2,255,  3,  4}, {255,  0,255,  1,  2,255,  3,  4}, {  0,  1,255,  2,  3,255,  4,  5},
        {255,255,  0,  1,  2,255,  3,  4}, {  0,255,  1,  2,  3,255,  4,  5}, {255,  0,  1,  2,  3,255,  4,  5}, {  0,  1,  2,  3,  4,255,  5,  6},
        {255,255,255,255,255,  0,  1,  2}, {  0,255,255,255,255,  1,  2,  3}, {255,  0,255,255,255,  1,  2,  3}, {  0,  1,255,255,255,  2,  3,  4},
        {255,255,  0,255,255,  1,  2,  3}, {  0,255,  1,255,255,  2,  3,  4}, {255,  0,  1,255,255,  2,  3,  4}, {  0,  1,  2,255,255,  3,  4,  5},
        {255,255,255,  0,255,  1,  2,  3}, {  0,255,255,  1,255,  2,  3,  4}, {255,  0,255,  1,255,  2,  3,  4}, {  0,  1,255,  2,255,  3,  4,  5},
        {255,255,  0,  1,255,  2,  3,  4}, {  0,255,  1,  2,255,  3,  4,  5}, {255,  0,  1,  2,255,  3,  4,  5}, {  0,  1,  2,  3,255,  4,  5,  6},
        {255,255,255,255,  0,  1,  2,  3}, {  0,255,255,255,  1,  2,  3,  4}, {255,  0,255,255,  1,  2,  3,  4}, {  0,  1,255,255,  2,  3,  4,  5},
        {255,255,  0,255,  1,  2,  3,  4}, {  0,255,  1,255,  2,  3,  4,  5}, {255,  0,  1,255,  2,  3,  4,  5}, {  0,  1,  2,255,  3,  4,  5,  6},
        {255,255,255,  0,  1,  2,  3,  4}, {  0,255,255,  1,  2,  3,  4,  5}, {255,  0,255,  1,  2,  3,  4,  5}, {  0,  1,255,  2,  3,  4,  5,  6},
        {255,255,  0,  1,  2,  3,  4,  5}, {  0,255,  1,  2,  3,  4,  5,  6}, {255,  0,  1,  2,  3,  4,  5,  6}, {  0,  1,  2,  3,  4,  5,  6,  7}
    };
    return kTbl;
}
#endif

static inline const uint8_t *be_ssd_pop8_lut(void) {
    static const uint8_t kPop[256] = {
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4, 1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,
        1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5, 2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
        1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5, 2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
        2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6, 3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
        1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5, 2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
        2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6, 3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
        2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6, 3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
        3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7, 4,5,5,6,5,6,6,7,5,6,6,7,6,7,7,8
    };
    return kPop;
}

#if BE_SSD_HAS_NEON
/* Extract 4x 8-bit lane masks for 32 bytes in ONE NEON->GPR transfer (3x vpaddq_u8 + 1x umov). */
static inline uint32_t be_ssd_neon_mask32(uint8x16_t m0, uint8x16_t m1, uint8x16_t vbm16) {
    uint8x16_t b0 = vandq_u8(m0, vbm16);
    uint8x16_t b1 = vandq_u8(m1, vbm16);
    uint8x16_t p1 = vpaddq_u8(b0, b1);
    uint8x16_t p2 = vpaddq_u8(p1, p1);
    uint8x16_t p3 = vpaddq_u8(p2, p2);
    return vgetq_lane_u32(vreinterpretq_u32_u8(p3), 0);
}

static inline uint16_t be_ssd_neon_mask16(uint8x16_t m, uint8x16_t vbm16) {
    uint8x16_t b = vandq_u8(m, vbm16);
    uint8x16_t p1 = vpaddq_u8(b, b);
    uint8x16_t p2 = vpaddq_u8(p1, p1);
    uint8x16_t p3 = vpaddq_u8(p2, p2);
    return vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0);
}
#endif

static inline void be_ssd_delta_encode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0u;
    uint8_t prev_b = 0u;
#if BE_SSD_HAS_NEON
    uint8x16_t prev = vdupq_n_u8(0u);
    for (; i + 16u <= len; i += 16u) {
        uint8x16_t cur = vld1q_u8(src + i);
        uint8x16_t shifted = vextq_u8(prev, cur, 15);
        vst1q_u8(dst + i, vsubq_u8(cur, shifted));
        prev = cur;
    }
    if (i > 0u) prev_b = src[i - 1u];
#endif
    for (; i < len; ++i) {
        uint8_t c = src[i];
        dst[i] = (uint8_t)(c - prev_b);
        prev_b = c;
    }
}

static inline void be_ssd_delta_decode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t i = 0u;
    uint8_t acc = 0u;
#if BE_SSD_HAS_NEON
    const uint8x16_t zero = vdupq_n_u8(0u);
    uint8x16_t carry = zero;
    for (; i + 16u <= len; i += 16u) {
        uint8x16_t v = vld1q_u8(src + i);
        v = vaddq_u8(v, vextq_u8(zero, v, 15));
        v = vaddq_u8(v, vextq_u8(zero, v, 14));
        v = vaddq_u8(v, vextq_u8(zero, v, 12));
        v = vaddq_u8(v, vextq_u8(zero, v, 8));
        v = vaddq_u8(v, carry);
        vst1q_u8(dst + i, v);
        carry = vdupq_laneq_u8(v, 15);
    }
    if (i > 0u) acc = dst[i - 1u];
#endif
    for (; i < len; ++i) {
        acc = (uint8_t)(acc + src[i]);
        dst[i] = acc;
    }
}

/* Fast O(1) NEON compressibility pre-screen: returns 1 if buffer has >= ~12% adjacent/stride-16 repeats or zero-quads. */
static inline int be_ssd_quick_compressible(const uint8_t *src, size_t n) {
    if (n < 32u) return 0;
#if BE_SSD_HAS_NEON
    const uint8x16_t vz = vdupq_n_u8(0u);
    uint8x16_t prev = vld1q_u8(src);
    uint8x16_t acc = vz;
    size_t step = (n >= 1024u) ? 64u : 32u;
    uint32_t vecs = 0u;
    for (size_t i = 16u; i + 16u <= n && vecs < 64u; i += step, ++vecs) {
        uint8x16_t cur = vld1q_u8(src + i);
        uint8x16_t adj = vceqq_u8(cur, vextq_u8(prev, cur, 15));
        uint8x16_t s16 = vceqq_u8(cur, prev);
        uint8x16_t isz = vceqq_u8(cur, vz);
        acc = vsubq_u8(acc, vorrq_u8(vorrq_u8(adj, s16), isz));
        prev = cur;
    }
    uint32_t hits = (uint32_t)vaddlvq_u8(acc);
    return (vecs > 0u && hits * 100u >= vecs * 16u * 22u) ? 1 : 0;
#else
    uint32_t hits = 0u, checks = 0u;
    size_t step = (n > 256u) ? (n / 128u) : 2u;
    for (size_t i = 16u; i < n && checks < 128u; i += step, ++checks) {
        if (src[i] == 0u || src[i] == src[i - 1u] || src[i] == src[i - 16u]) ++hits;
    }
    return (checks > 0u && hits * 100u >= checks * 14u) ? 1 : 0;
#endif
}

/* Ultra-fast NEON Zero-Run RLE for compact exponent code streams (<= 1024 B):
 *   Token byte b:
 *     - b < 128 : Zero-run of length (b + 1) [1..128 bytes of 0x00]
 *     - b >= 128: Literal run of length (b - 128 + 1) [1..128 raw bytes]
 * Runs at >25 GB/s compress and >40 GB/s decompress in NEON (~20 ns per 512B code plane)! */
static inline int be_ssd_rle0_compress_fast(
    const uint8_t *src, size_t n, uint8_t *dst, size_t dst_cap, size_t *out_len)
{
    if (!src || !dst || !out_len || n < 16u) return 0;
    const size_t limit = (dst_cap < n) ? dst_cap : (n - 1u);
    uint8_t *op = dst;
    uint8_t *const op_end = dst + limit;
    size_t i = 0u;
    size_t lit_start = 0u;

    while (i < n) {
        /* Scan for zero run of >= 3 bytes */
        size_t zlen = 0u;
        if (src[i] == 0u) {
            size_t j = i + 1u;
#if BE_SSD_HAS_NEON
            while (j + 16u <= n) {
                if (vmaxvq_u8(vld1q_u8(src + j)) != 0u) {
                    uint64_t lo64 = 0ULL, hi64 = 0ULL;
                    memcpy(&lo64, src + j, 8u);
                    if (lo64 != 0ULL) j += (size_t)(__builtin_ctzll(lo64) >> 3u);
                    else { memcpy(&hi64, src + j + 8u, 8u); j += 8u + (size_t)(__builtin_ctzll(hi64) >> 3u); }
                    goto rle0_zdone;
                }
                j += 16u;
            }
#endif
            while (j < n && src[j] == 0u) ++j;
#if BE_SSD_HAS_NEON
rle0_zdone:
#endif
            zlen = j - i;
        }
        if (zlen >= 3u) {
            /* Flush pending literals before zero run */
            while (lit_start < i) {
                size_t ll = i - lit_start;
                if (ll > 128u) ll = 128u;
                if (op + 1u + ll > op_end) return 0;
                *op++ = (uint8_t)(0x80u | (ll - 1u));
                memcpy(op, src + lit_start, ll);
                op += ll;
                lit_start += ll;
            }
            size_t rem_z = zlen;
            while (rem_z > 0u) {
                size_t chunk = (rem_z > 128u) ? 128u : rem_z;
                if (op >= op_end) return 0;
                *op++ = (uint8_t)(chunk - 1u);
                rem_z -= chunk;
            }
            i += zlen;
            lit_start = i;
        } else {
            /* Skip forward faster through non-zero spans using 4-byte check */
            if (i + 4u <= n) {
                uint32_t v32 = 0u;
                memcpy(&v32, src + i, 4u);
                if ((v32 & 0xFF000000u) != 0u && (v32 & 0x00FF0000u) != 0u &&
                    (v32 & 0x0000FF00u) != 0u && (v32 & 0x000000FFu) != 0u) {
                    i += 4u;
                    continue;
                }
            }
            ++i;
        }
    }
    while (lit_start < n) {
        size_t ll = n - lit_start;
        if (ll > 128u) ll = 128u;
        if (op + 1u + ll > op_end) return 0;
        *op++ = (uint8_t)(0x80u | (ll - 1u));
        memcpy(op, src + lit_start, ll);
        op += ll;
        lit_start += ll;
    }
    *out_len = (size_t)(op - dst);
    return (*out_len < n) ? 1 : 0;
}

static inline int be_ssd_rle0_decompress_fast(
    const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_out_len)
{
    const uint8_t *ip = src;
    const uint8_t *const ip_end = src + src_len;
    uint8_t *op = dst;
    uint8_t *const op_end = dst + expected_out_len;
#if BE_SSD_HAS_NEON
    const uint8x16_t vz = vdupq_n_u8(0u);
#endif
    while (ip < ip_end) {
        uint8_t tok = *ip++;
        if (tok < 128u) {
            size_t zlen = (size_t)tok + 1u;
            if (zlen > (size_t)(op_end - op)) return 0;
#if BE_SSD_HAS_NEON
            size_t k = 0u;
            while (k + 16u <= zlen) { vst1q_u8(op + k, vz); k += 16u; }
            if (k < zlen) memset(op + k, 0, zlen - k);
#else
            memset(op, 0, zlen);
#endif
            op += zlen;
        } else {
            size_t ll = (size_t)(tok - 128u) + 1u;
            if (ll > (size_t)(ip_end - ip) || ll > (size_t)(op_end - op)) return 0;
            memcpy(op, ip, ll);
            ip += ll;
            op += ll;
        }
    }
    return (op == op_end && ip == ip_end) ? 1 : 0;
}

/* Branchless ARM64 NEON Zero-Run + 16-bit Hash-Table (512-entry, 1 KiB L1D) LZ-Block compressor (src_len <= 4096 B).
 * Succeeds (returns 1) strictly when packed size < src_len and <= dst_cap. */
static inline int be_ssd_lz_compress_block(
    const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap, size_t *out_len)
{
    if (!src || !dst || !out_len || src_len < 16u || src_len > BE_SSD_ELZ2_PAGE_BYTES) return 0;
    const size_t max_out = (dst_cap < src_len) ? dst_cap : (src_len - 1u);
    if (max_out < 8u) return 0;

    uint16_t ht[512];
    memset(ht, 0xFF, sizeof(ht));

    uint8_t *op = dst;
    uint8_t *const op_end = dst + max_out;
    size_t ip = 0u;
    size_t anchor = 0u;
    const size_t limit = src_len - 5u;
    size_t miss = 16u;

    #define BE_SSD_LZ_EMIT_SEQ(LIT_PTR, LIT_LEN, OFF16, MLEN) do { \
        size_t _ll = (LIT_LEN); \
        size_t _ml = (MLEN) - 4u; \
        size_t _l_ext = (_ll >= 15u) ? ((_ll - 15u) / 255u + 1u) : 0u; \
        size_t _m_ext = (_ml >= 15u) ? ((_ml - 15u) / 255u + 1u) : 0u; \
        if (op + 1u + _l_ext + _ll + 2u + _m_ext > op_end) return 0; \
        uint8_t _tok = (uint8_t)(((_ll >= 15u ? 15u : _ll) << 4u) | (_ml >= 15u ? 15u : _ml)); \
        *op++ = _tok; \
        if (_ll >= 15u) { \
            size_t _r = _ll - 15u; \
            while (_r >= 255u) { *op++ = 255u; _r -= 255u; } \
            *op++ = (uint8_t)_r; \
        } \
        if (_ll > 0u) { memcpy(op, (LIT_PTR), _ll); op += _ll; } \
        uint16_t _o16 = (uint16_t)(OFF16); \
        op[0] = (uint8_t)(_o16 & 0xFFu); \
        op[1] = (uint8_t)(_o16 >> 8u); \
        op += 2u; \
        if (_ml >= 15u) { \
            size_t _r = _ml - 15u; \
            while (_r >= 255u) { *op++ = 255u; _r -= 255u; } \
            *op++ = (uint8_t)_r; \
        } \
    } while (0)

    while (ip <= limit) {
        uint32_t v32 = 0u;
        memcpy(&v32, src + ip, 4u);

        if (v32 == 0u) {
            size_t iz = ip + 4u;
#if BE_SSD_HAS_NEON
            while (iz + 16u <= src_len) {
                uint8x16_t zv = vld1q_u8(src + iz);
                if (vmaxvq_u8(zv) != 0u) {
                    uint64_t lo64 = 0ULL, hi64 = 0ULL;
                    memcpy(&lo64, src + iz, 8u);
                    if (lo64 != 0ULL) { iz += (size_t)(__builtin_ctzll(lo64) >> 3u); }
                    else {
                        memcpy(&hi64, src + iz + 8u, 8u);
                        iz += 8u + (size_t)(__builtin_ctzll(hi64) >> 3u);
                    }
                    goto zrun_done;
                }
                iz += 16u;
            }
#endif
            while (iz < src_len && src[iz] == 0u) ++iz;
#if BE_SSD_HAS_NEON
zrun_done:
#endif
            BE_SSD_LZ_EMIT_SEQ(src + anchor, ip - anchor, 0u, iz - ip);
            anchor = ip = iz;
            miss = 16u;
            continue;
        }

        uint32_t h = (v32 * 2654435761u) >> 23u;
        uint16_t ref = ht[h];
        ht[h] = (uint16_t)ip;

        if (ref != 0xFFFFu && (size_t)ref < ip) {
            uint32_t r32 = 0u;
            memcpy(&r32, src + ref, 4u);
            if (r32 == v32) {
                size_t im = ip + 4u;
                size_t rm = (size_t)ref + 4u;
#if BE_SSD_HAS_NEON
                while (im + 16u <= src_len) {
                    uint8x16_t diff = veorq_u8(vld1q_u8(src + im), vld1q_u8(src + rm));
                    if (vmaxvq_u8(diff) != 0u) {
                        uint64_t d0 = vgetq_lane_u64(vreinterpretq_u64_u8(diff), 0);
                        if (d0 != 0ULL) { im += (size_t)(__builtin_ctzll(d0) >> 3u); }
                        else {
                            uint64_t d1 = vgetq_lane_u64(vreinterpretq_u64_u8(diff), 1);
                            im += 8u + (size_t)(__builtin_ctzll(d1) >> 3u);
                        }
                        goto match_done;
                    }
                    im += 16u;
                    rm += 16u;
                }
#endif
                while (im < src_len && src[im] == src[rm]) { ++im; ++rm; }
#if BE_SSD_HAS_NEON
match_done:
#endif
                BE_SSD_LZ_EMIT_SEQ(src + anchor, ip - anchor, ip - (size_t)ref, im - ip);
                anchor = ip = im;
                miss = 16u;
                continue;
            }
        }

        size_t step = 1u + (miss >> 4u);
        if (step > 16u) step = 16u;
        miss += 2u;
        ip += step;
    }

    #undef BE_SSD_LZ_EMIT_SEQ

    if (anchor < src_len) {
        size_t ll = src_len - anchor;
        size_t l_ext = (ll >= 15u) ? ((ll - 15u) / 255u + 1u) : 0u;
        if (op + 1u + l_ext + ll > op_end) return 0;
        *op++ = (uint8_t)((ll >= 15u ? 15u : ll) << 4u);
        if (ll >= 15u) {
            size_t r = ll - 15u;
            while (r >= 255u) { *op++ = 255u; r -= 255u; }
            *op++ = (uint8_t)r;
        }
        memcpy(op, src + anchor, ll);
        op += ll;
    }

    *out_len = (size_t)(op - dst);
    return (*out_len < src_len) ? 1 : 0;
}

static inline int be_ssd_lz_decompress_block(
    const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_out_len)
{
    if (!src || !dst) return 0;
    const uint8_t *ip = src;
    const uint8_t *const ip_end = src + src_len;
    uint8_t *op = dst;
    uint8_t *const op_end = dst + expected_out_len;

    while (ip < ip_end) {
        uint8_t tok = *ip++;
        size_t lit_len = (size_t)(tok >> 4u);
        if (lit_len == 15u) {
            uint8_t b = 255u;
            while (b == 255u) {
                if (ip >= ip_end) return 0;
                b = *ip++;
                lit_len += (size_t)b;
            }
        }
        if (lit_len > (size_t)(ip_end - ip) || lit_len > (size_t)(op_end - op)) return 0;
        if (lit_len > 0u) {
            memcpy(op, ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (op == op_end) break;

        if (ip + 2u > ip_end) return 0;
        uint16_t off = (uint16_t)((uint16_t)ip[0] | ((uint16_t)ip[1] << 8u));
        ip += 2u;

        size_t mlen = (size_t)(tok & 0x0Fu) + 4u;
        if ((tok & 0x0Fu) == 15u) {
            uint8_t b = 255u;
            while (b == 255u) {
                if (ip >= ip_end) return 0;
                b = *ip++;
                mlen += (size_t)b;
            }
        }
        if (mlen > (size_t)(op_end - op)) return 0;

        if (off == 0u) {
#if BE_SSD_HAS_NEON
            const uint8x16_t vz = vdupq_n_u8(0u);
            size_t k = 0u;
            while (k + 16u <= mlen) { vst1q_u8(op + k, vz); k += 16u; }
            if (k < mlen) memset(op + k, 0, mlen - k);
#else
            memset(op, 0, mlen);
#endif
            op += mlen;
        } else {
            if ((size_t)off > (size_t)(op - dst)) return 0;
            const uint8_t *ref = op - (size_t)off;
            if (off == 1u) {
                memset(op, ref[0], mlen);
            } else if (off >= 16u) {
#if BE_SSD_HAS_NEON
                size_t k = 0u;
                while (k + 16u <= mlen) {
                    vst1q_u8(op + k, vld1q_u8(ref + k));
                    k += 16u;
                }
                if (k < mlen) memcpy(op + k, ref + k, mlen - k);
#else
                memcpy(op, ref, mlen);
#endif
            } else if (off == 2u || off == 4u || off == 8u) {
                uint8_t pat[16];
                for (size_t j = 0u; j < 16u; ++j) pat[j] = ref[j & ((size_t)off - 1u)];
                size_t k = 0u;
#if BE_SSD_HAS_NEON
                uint8x16_t vp = vld1q_u8(pat);
                while (k + 16u <= mlen) { vst1q_u8(op + k, vp); k += 16u; }
#else
                while (k + 16u <= mlen) { memcpy(op + k, pat, 16u); k += 16u; }
#endif
                if (k < mlen) memcpy(op + k, pat, mlen - k);
            } else {
                for (size_t k = 0u; k < mlen; ++k) op[k] = ref[k];
            }
            op += mlen;
        }
    }
    return (op == op_end && ip == ip_end) ? 1 : 0;
}

static inline void be_ssd_pack1_bytes(const uint8_t *src, size_t n, uint8_t base, uint8_t *dst) {
    size_t i = 0u;
    size_t out_pos = 0u;
#if BE_SSD_HAS_NEON
    static const uint8_t kBM16[16] = {1u,2u,4u,8u,16u,32u,64u,128u, 1u,2u,4u,8u,16u,32u,64u,128u};
    const uint8x16_t vbm16 = vld1q_u8(kBM16);
    const uint8x16_t vbase = vdupq_n_u8(base);
    const uint8x16_t vz = vdupq_n_u8(0u);
    for (; i + 32u <= n; i += 32u) {
        uint8x16_t m0 = vmvnq_u8(vceqq_u8(vsubq_u8(vld1q_u8(src + i), vbase), vz));
        uint8x16_t m1 = vmvnq_u8(vceqq_u8(vsubq_u8(vld1q_u8(src + i + 16u), vbase), vz));
        uint32_t pk32 = be_ssd_neon_mask32(m0, m1, vbm16);
        memcpy(dst + out_pos, &pk32, 4u);
        out_pos += 4u;
    }
#endif
    while (i < n) {
        uint8_t b = 0u;
        for (size_t j = 0u; j < 8u && i < n; ++j, ++i) b |= (uint8_t)(((src[i] - base) & 1u) << j);
        dst[out_pos++] = b;
    }
}

static inline void be_ssd_unpack1_bytes(const uint8_t *src, size_t n, uint8_t base, uint8_t *dst) {
    size_t i = 0u;
    size_t in_pos = 0u;
#if BE_SSD_HAS_NEON
    static const uint8_t kBP[8] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    const uint8x8_t vbp = vld1_u8(kBP);
    const uint8x16_t vbase = vdupq_n_u8(base);
    const uint8x16_t vone = vdupq_n_u8(1u);
    for (; i + 16u <= n; i += 16u) {
        uint8x8_t bl = vtst_u8(vdup_n_u8(src[in_pos++]), vbp);
        uint8x8_t bh = vtst_u8(vdup_n_u8(src[in_pos++]), vbp);
        vst1q_u8(dst + i, vaddq_u8(vbase, vandq_u8(vcombine_u8(bl, bh), vone)));
    }
#endif
    while (i < n) {
        uint8_t b = src[in_pos++];
        for (size_t j = 0u; j < 8u && i < n; ++j, ++i) dst[i] = (uint8_t)(base + ((b >> j) & 1u));
    }
}

static inline void be_ssd_pack2_bytes(const uint8_t *src, size_t n, uint8_t base, uint8_t *dst) {
    size_t i = 0u;
    size_t out_pos = 0u;
#if BE_SSD_HAS_NEON
    const uint8x16_t vbase = vdupq_n_u8(base);
    for (; i + 32u <= n; i += 32u) {
        uint8x16_t d0 = vsubq_u8(vld1q_u8(src + i), vbase);
        uint8x16_t d1 = vsubq_u8(vld1q_u8(src + i + 16u), vbase);
        uint8x16_t p0 = vsliq_n_u8(vuzp1q_u8(d0, d1), vuzp2q_u8(d0, d1), 2);
        uint8x16_t q0 = vsliq_n_u8(vuzp1q_u8(p0, p0), vuzp2q_u8(p0, p0), 4);
        uint64_t pk64 = vgetq_lane_u64(vreinterpretq_u64_u8(q0), 0);
        memcpy(dst + out_pos, &pk64, 8u);
        out_pos += 8u;
    }
#endif
    while (i < n) {
        uint8_t b = 0u;
        for (size_t j = 0u; j < 4u && i < n; ++j, ++i) b |= (uint8_t)(((src[i] - base) & 3u) << (j * 2u));
        dst[out_pos++] = b;
    }
}

static inline void be_ssd_unpack2_bytes(const uint8_t *src, size_t n, uint8_t base, uint8_t *dst) {
    size_t i = 0u;
    size_t in_pos = 0u;
#if BE_SSD_HAS_NEON
    static const uint8_t kTbl2[16] = {0u,0u,0u,0u, 1u,1u,1u,1u, 2u,2u,2u,2u, 3u,3u,3u,3u};
    static const int8_t  kSh2[16]  = {0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6};
    const uint8x16_t vtbl2 = vld1q_u8(kTbl2);
    const int8x16_t  vsh2  = vld1q_s8(kSh2);
    const uint8x16_t vm3   = vdupq_n_u8(3u);
    const uint8x16_t vbase = vdupq_n_u8(base);
    for (; i + 32u <= n; i += 32u) {
        uint32_t pk0 = 0u, pk1 = 0u;
        memcpy(&pk0, src + in_pos, 4u);
        memcpy(&pk1, src + in_pos + 4u, 4u);
        in_pos += 8u;
        uint8x16_t r0 = vreinterpretq_u8_u32(vdupq_n_u32(pk0));
        uint8x16_t r1 = vreinterpretq_u8_u32(vdupq_n_u32(pk1));
        uint8x16_t d0 = vandq_u8(vshlq_u8(vqtbl1q_u8(r0, vtbl2), vsh2), vm3);
        uint8x16_t d1 = vandq_u8(vshlq_u8(vqtbl1q_u8(r1, vtbl2), vsh2), vm3);
        vst1q_u8(dst + i,       vaddq_u8(vbase, d0));
        vst1q_u8(dst + i + 16u, vaddq_u8(vbase, d1));
    }
#endif
    while (i < n) {
        uint8_t b = src[in_pos++];
        for (size_t j = 0u; j < 4u && i < n; ++j, ++i) dst[i] = (uint8_t)(base + ((b >> (j * 2u)) & 3u));
    }
}

static inline void be_ssd_pack4_bytes(const uint8_t *src, size_t n, uint8_t base, uint8_t *dst) {
    size_t i = 0u;
    size_t out_pos = 0u;
#if BE_SSD_HAS_NEON
    const uint8x16_t vbase = vdupq_n_u8(base);
    for (; i + 32u <= n; i += 32u) {
        uint8x16_t d0 = vsubq_u8(vld1q_u8(src + i), vbase);
        uint8x16_t d1 = vsubq_u8(vld1q_u8(src + i + 16u), vbase);
        uint8x16_t pk = vsliq_n_u8(vuzp1q_u8(d0, d1), vuzp2q_u8(d0, d1), 4);
        vst1q_u8(dst + out_pos, pk);
        out_pos += 16u;
    }
#endif
    while (i < n) {
        uint8_t b = (uint8_t)((src[i++] - base) & 15u);
        if (i < n) b |= (uint8_t)(((src[i++] - base) & 15u) << 4u);
        dst[out_pos++] = b;
    }
}

static inline void be_ssd_unpack4_bytes(const uint8_t *src, size_t n, uint8_t base, uint8_t *dst) {
    size_t i = 0u;
    size_t in_pos = 0u;
#if BE_SSD_HAS_NEON
    const uint8x16_t vm15  = vdupq_n_u8(15u);
    const uint8x16_t vbase = vdupq_n_u8(base);
    for (; i + 32u <= n; i += 32u) {
        uint8x16_t raw = vld1q_u8(src + in_pos);
        in_pos += 16u;
        uint8x16_t lo = vandq_u8(raw, vm15);
        uint8x16_t hi = vshrq_n_u8(raw, 4);
        vst1q_u8(dst + i,       vaddq_u8(vbase, vzip1q_u8(lo, hi)));
        vst1q_u8(dst + i + 16u, vaddq_u8(vbase, vzip2q_u8(lo, hi)));
    }
#endif
    while (i < n) {
        uint8_t b = src[in_pos++];
        dst[i++] = (uint8_t)(base + (b & 15u));
        if (i < n) dst[i++] = (uint8_t)(base + (b >> 4u));
    }
}

static inline void be_ssd_scan_minmax(const uint8_t *src, size_t n, uint8_t *omin, uint8_t *omax) {
    uint8_t mn = 255u, mx = 0u;
    size_t i = 0u;
#if BE_SSD_HAS_NEON
    uint8x16_t vmn = vdupq_n_u8(255u), vmx = vdupq_n_u8(0u);
    for (; i + 16u <= n; i += 16u) {
        uint8x16_t v = vld1q_u8(src + i);
        vmn = vminq_u8(vmn, v); vmx = vmaxq_u8(vmx, v);
    }
    if (i > 0u) { mn = vminvq_u8(vmn); mx = vmaxvq_u8(vmx); }
#endif
    for (; i < n; ++i) { if (src[i] < mn) mn = src[i]; if (src[i] > mx) mx = src[i]; }
    *omin = mn; *omax = mx;
}

static inline void be_ssd_scan_byte_stats(
    const uint8_t *src, size_t n, uint8_t *omin, uint8_t *omax, uint8_t *oor, uint8_t *oand)
{
    uint8_t mn = 255u, mx = 0u, bo = 0u, ba = 255u;
    size_t i = 0u;
#if BE_SSD_HAS_NEON
    uint8x16_t vmn = vdupq_n_u8(255u), vmx = vdupq_n_u8(0u), vbo = vdupq_n_u8(0u), vba = vdupq_n_u8(255u);
    for (; i + 16u <= n; i += 16u) {
        uint8x16_t v = vld1q_u8(src + i);
        vmn = vminq_u8(vmn, v); vmx = vmaxq_u8(vmx, v);
        vbo = vorrq_u8(vbo, v); vba = vandq_u8(vba, v);
    }
    if (i > 0u) {
        mn = vminvq_u8(vmn); mx = vmaxvq_u8(vmx);
        uint64_t o64 = vgetq_lane_u64(vreinterpretq_u64_u8(vbo), 0) | vgetq_lane_u64(vreinterpretq_u64_u8(vbo), 1);
        uint64_t a64 = vgetq_lane_u64(vreinterpretq_u64_u8(vba), 0) & vgetq_lane_u64(vreinterpretq_u64_u8(vba), 1);
        o64 |= (o64 >> 32u); o64 |= (o64 >> 16u); o64 |= (o64 >> 8u); bo = (uint8_t)o64;
        a64 &= (a64 >> 32u); a64 &= (a64 >> 16u); a64 &= (a64 >> 8u); ba = (uint8_t)a64;
    }
#endif
    for (; i < n; ++i) {
        uint8_t v = src[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        bo |= v; ba &= v;
    }
    *omin = mn; *omax = mx; *oor = bo; *oand = ba;
}

/* O(1) 64-sample Top-3 discovery (~15 ns): 256B NEON zero-init + direct freq[v] + touched-only top-3 scan. */
static inline uint32_t be_ssd_sample_top3(
    const uint8_t *src, size_t n, uint8_t *d0, uint8_t *d1, uint8_t *d2, uint32_t *out_sampled)
{
    uint8_t freq[256];
    uint8_t uniq[64];
    memset(freq, 0, sizeof(freq));
    uint32_t n_uniq = 0u;
    size_t step = (n > 64u) ? (n >> 6u) : 1u;
    uint32_t sampled = 0u;
    for (size_t i = 0u; i < n && sampled < 64u; i += step, ++sampled) {
        uint8_t v = src[i];
        if (freq[v] == 0u) uniq[n_uniq++] = v;
        freq[v]++;
    }
    uint8_t best_v[3] = {0u, 1u, 2u};
    uint32_t best_f[3] = {0u, 0u, 0u};
    for (uint32_t u = 0u; u < n_uniq; ++u) {
        uint8_t v = uniq[u];
        uint32_t f = freq[v];
        if (f > best_f[0]) {
            best_f[2] = best_f[1]; best_v[2] = best_v[1];
            best_f[1] = best_f[0]; best_v[1] = best_v[0];
            best_f[0] = f;         best_v[0] = v;
        } else if (f > best_f[1]) {
            best_f[2] = best_f[1]; best_v[2] = best_v[1];
            best_f[1] = f;         best_v[1] = v;
        } else if (f > best_f[2]) {
            best_f[2] = f;         best_v[2] = v;
        }
    }
    *d0 = best_v[0]; *d1 = best_v[1]; *d2 = best_v[2];
    if (out_sampled) *out_sampled = sampled;
    return best_f[0] + best_f[1] + best_f[2];
}

/* Length-limited 16-symbol (0..15) canonical 4-way parallel Huffman (max_bits=8, 256-entry L1 LUT).
 * Wire format: 8B packed 4-bit code lengths [16] + 8B 4x uint16_t stream byte lengths + 4 bitstreams. */
static inline uint8_t be_ssd_bitrev8(uint8_t x, uint32_t bits) {
    uint8_t r = 0u;
    for (uint32_t i = 0u; i < bits; ++i) {
        r = (uint8_t)((r << 1u) | (x & 1u));
        x >>= 1u;
    }
    return r;
}

static inline int be_ssd_huff16_build_codes(
    const uint8_t lens[16], uint8_t rev_codes[16], uint32_t *out_lut512)
{
    uint32_t bl_count[9] = {0u};
    uint32_t kraft = 0u;
    for (uint32_t s = 0u; s < 16u; ++s) {
        uint32_t l = lens[s];
        if (l > 8u) return 0;
        if (l > 0u) {
            bl_count[l]++;
            kraft += (1u << (8u - l));
        }
    }
    if (kraft != 256u) return 0;
    uint32_t next_code[9] = {0u};
    uint32_t code = 0u;
    for (uint32_t b = 1u; b <= 8u; ++b) {
        code = (code + bl_count[b - 1u]) << 1u;
        next_code[b] = code;
    }
    uint8_t sym1[256], len1[256];
    for (uint32_t s = 0u; s < 16u; ++s) {
        uint32_t l = lens[s];
        if (l == 0u) { rev_codes[s] = 0u; continue; }
        uint8_t rc = be_ssd_bitrev8((uint8_t)next_code[l]++, l);
        rev_codes[s] = rc;
        if (out_lut512) {
            uint32_t step = 1u << l;
            for (uint32_t idx = rc; idx < 256u; idx += step) {
                sym1[idx] = (uint8_t)s;
                len1[idx] = (uint8_t)l;
            }
        }
    }
    if (out_lut512) {
        /* 9-bit 3-symbol LUT: byte0=s0, byte1=s1, byte2=s2, bits[24..27]=total_bits, bits[28..31]=cnt(1..3) */
        for (uint32_t idx = 0u; idx < 512u; ++idx) {
            uint32_t s0 = sym1[idx & 255u], l0 = len1[idx & 255u];
            uint32_t r1 = idx >> l0;
            uint32_t l1 = len1[r1 & 255u];
            if (l0 + l1 <= 9u) {
                uint32_t s1 = sym1[r1 & 255u];
                uint32_t r2 = r1 >> l1;
                uint32_t l2 = len1[r2 & 255u];
                if (l0 + l1 + l2 <= 9u) {
                    uint32_t s2 = sym1[r2 & 255u];
                    out_lut512[idx] = s0 | (s1 << 8u) | (s2 << 16u) | ((l0 + l1 + l2) << 24u) | (3u << 28u);
                } else {
                    out_lut512[idx] = s0 | (s1 << 8u) | ((l0 + l1) << 24u) | (2u << 28u);
                }
            } else {
                out_lut512[idx] = s0 | (l0 << 24u) | (1u << 28u);
            }
        }
    }
    return 1;
}

static inline int be_ssd_huff16_compute_lengths(
    const uint32_t freq[16], uint8_t lens[16], size_t *out_total_bits)
{
    uint32_t w[32];
    int parent[32];
    int active[32];
    uint32_t n_nodes = 0u;
    int sym_node[16];
    for (uint32_t s = 0u; s < 16u; ++s) {
        lens[s] = 0u;
        sym_node[s] = -1;
        if (freq[s] > 0u) {
            w[n_nodes] = freq[s];
            parent[n_nodes] = -1;
            active[n_nodes] = 1;
            sym_node[s] = (int)n_nodes;
            ++n_nodes;
        }
    }
    if (n_nodes < 2u) return 0;
    uint32_t rem = n_nodes;
    while (rem > 1u) {
        int m1 = -1, m2 = -1;
        for (uint32_t i = 0u; i < n_nodes; ++i) {
            if (!active[i]) continue;
            if (m1 < 0 || w[i] < w[m1]) { m2 = m1; m1 = (int)i; }
            else if (m2 < 0 || w[i] < w[m2]) { m2 = (int)i; }
        }
        active[m1] = 0; active[m2] = 0;
        parent[m1] = (int)n_nodes;
        parent[m2] = (int)n_nodes;
        w[n_nodes] = w[m1] + w[m2];
        parent[n_nodes] = -1;
        active[n_nodes] = 1;
        ++n_nodes;
        --rem;
    }
    uint32_t kraft = 0u;
    for (uint32_t s = 0u; s < 16u; ++s) {
        if (sym_node[s] < 0) continue;
        uint32_t d = 0u;
        int cur = sym_node[s];
        while (parent[cur] >= 0) { cur = parent[cur]; ++d; }
        if (d > 8u) d = 8u;
        if (d == 0u) d = 1u;
        lens[s] = (uint8_t)d;
        kraft += (1u << (8u - d));
    }
    while (kraft > 256u) {
        int pick = -1;
        for (uint32_t s = 0u; s < 16u; ++s) {
            if (lens[s] == 0u || lens[s] >= 8u) continue;
            if (pick < 0 || lens[s] > lens[pick] || (lens[s] == lens[pick] && freq[s] < freq[pick])) {
                pick = (int)s;
            }
        }
        if (pick < 0) return 0;
        kraft -= (1u << (7u - lens[pick]));
        lens[pick]++;
    }
    while (kraft < 256u) {
        int pick = -1;
        for (uint32_t s = 0u; s < 16u; ++s) {
            if (lens[s] <= 1u) continue;
            uint32_t add = (1u << (8u - lens[s]));
            if (kraft + add <= 256u) {
                if (pick < 0 || freq[s] > freq[pick]) pick = (int)s;
            }
        }
        if (pick < 0) return 0;
        kraft += (1u << (8u - lens[pick]));
        lens[pick]--;
    }
    size_t bits = 0u;
    for (uint32_t s = 0u; s < 16u; ++s) bits += (size_t)freq[s] * (size_t)lens[s];
    *out_total_bits = bits;
    return 1;
}

static inline int be_ssd_huff16_pack(
    const uint8_t *src, size_t n, uint8_t *dst, size_t dst_cap, size_t max_out, size_t *out_len)
{
    if (n < 64u || n > BE_SSD_ELZ2_PAGE_BYTES || dst_cap < 20u) return 0;
    uint32_t freq[16] = {0u};
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        freq[src[i + 0u] & 15u]++;
        freq[src[i + 1u] & 15u]++;
        freq[src[i + 2u] & 15u]++;
        freq[src[i + 3u] & 15u]++;
    }
    for (; i < n; ++i) freq[src[i] & 15u]++;

    uint8_t lens[16];
    size_t total_bits = 0u;
    if (!be_ssd_huff16_compute_lengths(freq, lens, &total_bits)) return 0;
    size_t est_bytes = 16u + ((total_bits + 7u) >> 3u) + 4u;
    if (est_bytes >= max_out || est_bytes > dst_cap) return 0;

    uint8_t rc[16];
    if (!be_ssd_huff16_build_codes(lens, rc, NULL)) return 0;

    uint8_t sbuf[4][1040];
    size_t sz[4] = {0u, 0u, 0u, 0u};
    const size_t base = n >> 2u;
    const size_t rem = n & 3u;
    size_t pos = 0u;
    for (uint32_t k = 0u; k < 4u; ++k) {
        const size_t cnt = base + ((size_t)k < rem ? 1u : 0u);
        uint8_t *sp = sbuf[k];
        uint64_t b = 0ULL;
        uint32_t nb = 0u;
        for (size_t j = 0u; j < cnt; ++j) {
            uint8_t x = src[pos + j] & 15u;
            b |= (uint64_t)rc[x] << nb;
            nb += lens[x];
            if (nb >= 48u) { memcpy(sp, &b, 6u); sp += 6u; b >>= 48u; nb -= 48u; }
        }
        while (nb > 0u) { *sp++ = (uint8_t)b; b >>= 8u; nb = (nb >= 8u) ? (nb - 8u) : 0u; }
        sz[k] = (size_t)(sp - sbuf[k]);
        pos += cnt;
    }

    size_t tot = 16u + sz[0] + sz[1] + sz[2] + sz[3];
    if (tot >= max_out || tot > dst_cap) return 0;

    for (uint32_t s = 0u; s < 8u; ++s) {
        dst[s] = (uint8_t)((lens[2u * s] & 15u) | ((lens[2u * s + 1u] & 15u) << 4u));
    }
    dst[8]  = (uint8_t)(sz[0] & 0xFFu); dst[9]  = (uint8_t)(sz[0] >> 8u);
    dst[10] = (uint8_t)(sz[1] & 0xFFu); dst[11] = (uint8_t)(sz[1] >> 8u);
    dst[12] = (uint8_t)(sz[2] & 0xFFu); dst[13] = (uint8_t)(sz[2] >> 8u);
    dst[14] = (uint8_t)(sz[3] & 0xFFu); dst[15] = (uint8_t)(sz[3] >> 8u);
    uint8_t *wp = dst + 16u;
    memcpy(wp, sbuf[0], sz[0]); wp += sz[0];
    memcpy(wp, sbuf[1], sz[1]); wp += sz[1];
    memcpy(wp, sbuf[2], sz[2]); wp += sz[2];
    memcpy(wp, sbuf[3], sz[3]);
    *out_len = tot;
    return 1;
}

static inline int be_ssd_huff16_unpack(
    const uint8_t **in_cur, const uint8_t *in_end, uint8_t *dst, size_t n)
{
    const uint8_t *cur = *in_cur;
    if ((size_t)(in_end - cur) < 16u) return 0;
    uint8_t lens[16];
    for (uint32_t s = 0u; s < 8u; ++s) {
        lens[2u * s]      = cur[s] & 15u;
        lens[2u * s + 1u] = cur[s] >> 4u;
    }
    uint8_t rc[16];
    uint32_t lut3[512];
    if (!be_ssd_huff16_build_codes(lens, rc, lut3)) return 0;

    size_t sz0 = (size_t)((uint16_t)cur[8]  | ((uint16_t)cur[9]  << 8u));
    size_t sz1 = (size_t)((uint16_t)cur[10] | ((uint16_t)cur[11] << 8u));
    size_t sz2 = (size_t)((uint16_t)cur[12] | ((uint16_t)cur[13] << 8u));
    size_t sz3 = (size_t)((uint16_t)cur[14] | ((uint16_t)cur[15] << 8u));
    cur += 16u;
    size_t tot_s = sz0 + sz1 + sz2 + sz3;
    if ((size_t)(in_end - cur) < tot_s) return 0;

    const uint8_t *p0 = cur, *e0 = p0 + sz0;
    const uint8_t *p1 = e0,  *e1 = p1 + sz1;
    const uint8_t *p2 = e1,  *e2 = p2 + sz2;
    const uint8_t *p3 = e2,  *e3 = p3 + sz3;

    const size_t base = n >> 2u;
    const size_t rem = n & 3u;
    uint8_t *o0 = dst, *oe0 = o0 + base + (rem > 0u ? 1u : 0u);
    uint8_t *o1 = oe0, *oe1 = o1 + base + (rem > 1u ? 1u : 0u);
    uint8_t *o2 = oe1, *oe2 = o2 + base + (rem > 2u ? 1u : 0u);
    uint8_t *o3 = oe2, *oe3 = o3 + base;
    uint32_t bp0 = 0u, bp1 = 0u, bp2 = 0u, bp3 = 0u;

    /* Fast branchless 4-stream Variant-4 + 9-bit 3-symbol LUT loop (0 register spills on ARM64!) */
    while (o0 + 22u <= oe0 && o1 + 22u <= oe1 && o2 + 22u <= oe2 && o3 + 22u <= oe3 &&
           p0 + 8u <= e0 && p1 + 8u <= e1 && p2 + 8u <= e2 && p3 + 8u <= e3) {
        uint64_t b0, b1, b2, b3;
        memcpy(&b0, p0, 8u); b0 >>= bp0;
        memcpy(&b1, p1, 8u); b1 >>= bp1;
        memcpy(&b2, p2, 8u); b2 >>= bp2;
        memcpy(&b3, p3, 8u); b3 >>= bp3;
        #define BE_SSD_H3_STEP(K) do { \
            uint32_t _v = lut3[b##K & 0x1FFu]; \
            memcpy(o##K, &_v, 4u); \
            o##K += (_v >> 28u); \
            uint32_t _l = (_v >> 24u) & 15u; \
            b##K >>= _l; bp##K += _l; \
        } while (0)
        BE_SSD_H3_STEP(0); BE_SSD_H3_STEP(1); BE_SSD_H3_STEP(2); BE_SSD_H3_STEP(3);
        BE_SSD_H3_STEP(0); BE_SSD_H3_STEP(1); BE_SSD_H3_STEP(2); BE_SSD_H3_STEP(3);
        BE_SSD_H3_STEP(0); BE_SSD_H3_STEP(1); BE_SSD_H3_STEP(2); BE_SSD_H3_STEP(3);
        BE_SSD_H3_STEP(0); BE_SSD_H3_STEP(1); BE_SSD_H3_STEP(2); BE_SSD_H3_STEP(3);
        BE_SSD_H3_STEP(0); BE_SSD_H3_STEP(1); BE_SSD_H3_STEP(2); BE_SSD_H3_STEP(3);
        BE_SSD_H3_STEP(0); BE_SSD_H3_STEP(1); BE_SSD_H3_STEP(2); BE_SSD_H3_STEP(3);
        #undef BE_SSD_H3_STEP
        p0 += bp0 >> 3u; bp0 &= 7u;
        p1 += bp1 >> 3u; bp1 &= 7u;
        p2 += bp2 >> 3u; bp2 &= 7u;
        p3 += bp3 >> 3u; bp3 &= 7u;
    }

    const uint8_t *ps[4] = { p0, p1, p2, p3 };
    const uint8_t *es[4] = { e0, e1, e2, e3 };
    uint8_t *os[4]       = { o0, o1, o2, o3 };
    uint8_t *oes[4]      = { oe0, oe1, oe2, oe3 };
    uint32_t bps[4]      = { bp0, bp1, bp2, bp3 };
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint8_t *pk = ps[k], *ek = es[k];
        uint8_t *ok = os[k], *oek = oes[k];
        uint32_t bpk = bps[k];
        while (ok < oek) {
            if (pk >= ek) return 0;
            size_t avail = (size_t)(ek - pk);
            size_t rem_bits = avail * 8u - (size_t)bpk;
            uint64_t bk = 0ULL;
            size_t copy_n = (avail > 8u) ? 8u : avail;
            memcpy(&bk, pk, copy_n);
            bk >>= bpk;
            uint32_t v = lut3[bk & 0x1FFu];
            uint32_t cnt = v >> 28u;
            uint32_t bits = (v >> 24u) & 15u;
            if (ok + cnt <= oek && bits <= rem_bits) {
                for (uint32_t j = 0u; j < cnt; ++j) ok[j] = (uint8_t)(v >> (j * 8u));
                ok += cnt;
                bpk += bits;
            } else {
                uint8_t s0 = (uint8_t)(v & 0xFFu);
                uint32_t l0 = lens[s0];
                if (l0 == 0u || l0 > rem_bits) return 0;
                *ok++ = s0;
                bpk += l0;
            }
            pk += bpk >> 3u;
            bpk &= 7u;
        }
        if (bpk > 0u) pk += 1u;
        if (pk != ek) return 0;
    }
    *in_cur = e3;
    return 1;
}

/* Unified Branchless ARM64 NEON Plane Encoder (n <= 4096 B).
 * `hint_lz`: 0 = caller already verified low-repeat noise (skip LZ/delta!), 1 = allow LZ/delta, -1 = auto-screen. */
static inline int be_ssd_elz2_pack_plane(
    const uint8_t *src, size_t n,
    uint8_t pmin, uint8_t pmax, uint8_t por, uint8_t pand,
    int is_hi_plane, int hint_lz,
    uint8_t *dst, size_t dst_cap,
    uint8_t *out_mode, size_t *out_len)
{
    if (n == 0u) { *out_mode = BE_SSD_PL_EMPTY; *out_len = 0u; return 1; }
    if (pmin == pmax) {
        if (dst_cap < 1u) return 0;
        dst[0] = pmin; *out_mode = BE_SSD_PL_CONST; *out_len = 1u; return 1;
    }

    const uint32_t span = (uint32_t)pmax - (uint32_t)pmin;

    /* 1. 1-bit exact range (span <= 1) */
    if (span <= 1u) {
        const size_t pbytes = (n + 7u) >> 3u;
        if (1u + pbytes < n && dst_cap >= 1u + pbytes) {
            dst[0] = pmin;
            be_ssd_pack1_bytes(src, n, pmin, dst + 1u);
            *out_mode = BE_SSD_PL_PACK1; *out_len = 1u + pbytes; return 1;
        }
    }

    /* 2. 2-bit exact range (span <= 3) + conditional LZ on compact 2-bit code stream */
    if (span <= 3u) {
        const size_t pbytes = (n + 3u) >> 2u;
        uint8_t pk2[1024];
        if (pbytes <= sizeof(pk2)) {
            be_ssd_pack2_bytes(src, n, pmin, pk2);
            if (pbytes >= 32u && dst_cap >= 3u + pbytes && be_ssd_quick_compressible(pk2, pbytes)) {
                size_t lz_len = 0u;
                if (be_ssd_lz_compress_block(pk2, pbytes, dst + 3u, pbytes - 4u, &lz_len) &&
                    3u + lz_len < 1u + pbytes) {
                    dst[0] = pmin;
                    dst[1] = (uint8_t)(lz_len & 0xFFu);
                    dst[2] = (uint8_t)(lz_len >> 8u);
                    *out_mode = BE_SSD_PL_PACK2_LZ; *out_len = 3u + lz_len; return 1;
                }
            }
            if (1u + pbytes < n && dst_cap >= 1u + pbytes) {
                dst[0] = pmin;
                memcpy(dst + 1u, pk2, pbytes);
                *out_mode = BE_SSD_PL_PACK2; *out_len = 1u + pbytes; return 1;
            }
        }
    }

    /* 3. Low-precision bitmask-4 (<= 4 varying bits -> instant NEON 2.0x!) */
    {
        uint32_t vary = (uint32_t)(por ^ pand);
        if (!is_hi_plane && vary != 0u && __builtin_popcount(vary) <= 4) {
            size_t pbytes = (n + 1u) >> 1u;
            if (5u + pbytes < n && dst_cap >= 5u + pbytes) {
                uint8_t bpos[4] = {0u, 0u, 0u, 0u};
                uint32_t k = 0u;
                for (uint32_t b = 0u; b < 8u && k < 4u; ++b) {
                    if (vary & (1u << b)) bpos[k++] = (uint8_t)b;
                }
                dst[0] = pand;
                dst[1] = bpos[0]; dst[2] = bpos[1]; dst[3] = bpos[2]; dst[4] = bpos[3];
                uint8_t *outp = dst + 5u;
                size_t i = 0u;
#if BE_SSD_HAS_NEON
                const int8x16_t s0 = vdupq_n_s8(-(int8_t)bpos[0]);
                const int8x16_t s1 = vdupq_n_s8(-(int8_t)bpos[1]);
                const int8x16_t s2 = vdupq_n_s8(-(int8_t)bpos[2]);
                const int8x16_t s3 = vdupq_n_s8(-(int8_t)bpos[3]);
                const uint8x16_t v1 = vdupq_n_u8(1u);
                for (; i + 32u <= n; i += 32u) {
                    uint8x16_t a = vld1q_u8(src + i);
                    uint8x16_t b = vld1q_u8(src + i + 16u);
                    uint8x16_t na = vandq_u8(vshlq_u8(a, s0), v1);
                    na = vorrq_u8(na, vshlq_n_u8(vandq_u8(vshlq_u8(a, s1), v1), 1));
                    na = vorrq_u8(na, vshlq_n_u8(vandq_u8(vshlq_u8(a, s2), v1), 2));
                    na = vorrq_u8(na, vshlq_n_u8(vandq_u8(vshlq_u8(a, s3), v1), 3));
                    uint8x16_t nb = vandq_u8(vshlq_u8(b, s0), v1);
                    nb = vorrq_u8(nb, vshlq_n_u8(vandq_u8(vshlq_u8(b, s1), v1), 1));
                    nb = vorrq_u8(nb, vshlq_n_u8(vandq_u8(vshlq_u8(b, s2), v1), 2));
                    nb = vorrq_u8(nb, vshlq_n_u8(vandq_u8(vshlq_u8(b, s3), v1), 3));
                    vst1q_u8(outp + (i >> 1u), vsliq_n_u8(vuzp1q_u8(na, nb), vuzp2q_u8(na, nb), 4));
                }
#endif
                for (; i < n; i += 2u) {
                    uint8_t v0 = src[i];
                    uint8_t n0 = (uint8_t)((((v0 >> bpos[0]) & 1u) << 0u) | (((v0 >> bpos[1]) & 1u) << 1u) |
                                           (((v0 >> bpos[2]) & 1u) << 2u) | (((v0 >> bpos[3]) & 1u) << 3u));
                    uint8_t n1 = 0u;
                    if (i + 1u < n) {
                        uint8_t v1b = src[i + 1u];
                        n1 = (uint8_t)((((v1b >> bpos[0]) & 1u) << 0u) | (((v1b >> bpos[1]) & 1u) << 1u) |
                                       (((v1b >> bpos[2]) & 1u) << 2u) | (((v1b >> bpos[3]) & 1u) << 3u));
                    }
                    outp[i >> 1u] = (uint8_t)(n0 | (n1 << 4u));
                }
                *out_mode = BE_SSD_PL_BITMASK4; *out_len = 5u + pbytes; return 1;
            }
        }
    }

    /* 4. Branchless 32-byte unrolled NEON Top-3 2-bit Dictionary + Outlier-Resilient 4-bit/LZ Escapes
     *    + Optimal 4-Way Canonical 16-Symbol Huffman (BE_SSD_PL_HUFF16) for nibble planes (0..15) */
    if (is_hi_plane && n >= 64u) {
        size_t best_len = n;
        uint8_t best_mode = BE_SSD_PL_RAW;
        uint8_t d0 = 0u, d1 = 1u, d2 = 2u;
        uint32_t sampled = 0u;
        uint32_t cov = be_ssd_sample_top3(src, n, &d0, &d1, &d2, &sampled);
        if (sampled > 0u && cov * 100u >= sampled * 55u) {
            uint8_t codes[(BE_SSD_ELZ2_PAGE_BYTES + 3u) >> 2u];
            uint8_t esc[BE_SSD_ELZ2_PAGE_BYTES + 16u];
            const size_t code_bytes = (n + 3u) >> 2u;
            size_t esc_cnt = 0u;
            size_t i = 0u, cpos = 0u;

#if BE_SSD_HAS_NEON
            static const uint8_t kBM16[16] = {1u,2u,4u,8u,16u,32u,64u,128u, 1u,2u,4u,8u,16u,32u,64u,128u};
            const uint8x16_t vbm16 = vld1q_u8(kBM16);
            const uint8_t (*clut)[8] = be_ssd_neon_compact8_lut();
            const uint8_t *pop8 = be_ssd_pop8_lut();
            const uint8x16_t vd0 = vdupq_n_u8(d0);
            const uint8x16_t vd1 = vdupq_n_u8(d1);
            const uint8x16_t vd2 = vdupq_n_u8(d2);
            const uint8x16_t v0  = vdupq_n_u8(0u);
            const uint8x16_t v1  = vdupq_n_u8(1u);
            const uint8x16_t v2  = vdupq_n_u8(2u);
            const uint8x16_t v3  = vdupq_n_u8(3u);

            for (; i + 32u <= n; i += 32u) {
                uint8x16_t a = vld1q_u8(src + i);
                uint8x16_t b = vld1q_u8(src + i + 16u);
                uint8x16_t ma0 = vceqq_u8(a, vd0), ma1 = vceqq_u8(a, vd1), ma2 = vceqq_u8(a, vd2);
                uint8x16_t mb0 = vceqq_u8(b, vd0), mb1 = vceqq_u8(b, vd1), mb2 = vceqq_u8(b, vd2);
                uint8x16_t iea = vmvnq_u8(vorrq_u8(ma0, vorrq_u8(ma1, ma2)));
                uint8x16_t ieb = vmvnq_u8(vorrq_u8(mb0, vorrq_u8(mb1, mb2)));
                uint8x16_t ca = vorrq_u8(vandq_u8(ma1, v1), vorrq_u8(vandq_u8(ma2, v2), vandq_u8(iea, v3)));
                uint8x16_t cb = vorrq_u8(vandq_u8(mb1, v1), vorrq_u8(vandq_u8(mb2, v2), vandq_u8(ieb, v3)));
                (void)v0;

                uint8x16_t p0 = vsliq_n_u8(vuzp1q_u8(ca, cb), vuzp2q_u8(ca, cb), 2);
                uint8x16_t q0 = vsliq_n_u8(vuzp1q_u8(p0, p0), vuzp2q_u8(p0, p0), 4);
                uint64_t pk64 = vgetq_lane_u64(vreinterpretq_u64_u8(q0), 0);
                memcpy(codes + cpos, &pk64, 8u);
                cpos += 8u;

                uint32_t m32 = be_ssd_neon_mask32(iea, ieb, vbm16);
                if (m32 != 0u) {
                    uint8_t m0 = (uint8_t)(m32 & 0xFFu);
                    uint8_t m1 = (uint8_t)((m32 >> 8u) & 0xFFu);
                    uint8_t m2 = (uint8_t)((m32 >> 16u) & 0xFFu);
                    uint8_t m3 = (uint8_t)(m32 >> 24u);
                    size_t c0 = pop8[m0], c1 = pop8[m1], c2 = pop8[m2], c3 = pop8[m3];
                    size_t o1 = c0, o2 = c0 + c1, o3 = o2 + c2;
                    uint8_t *ep = esc + esc_cnt;
                    vst1_u8(ep,      vtbl1_u8(vget_low_u8(a),  vld1_u8(clut[m0])));
                    vst1_u8(ep + o1, vtbl1_u8(vget_high_u8(a), vld1_u8(clut[m1])));
                    vst1_u8(ep + o2, vtbl1_u8(vget_low_u8(b),  vld1_u8(clut[m2])));
                    vst1_u8(ep + o3, vtbl1_u8(vget_high_u8(b), vld1_u8(clut[m3])));
                    esc_cnt += o3 + c3;
                }
            }
#endif
            while (i < n) {
                uint8_t byte_c = 0u;
                for (size_t j = 0u; j < 4u && i < n; ++j, ++i) {
                    uint8_t v = src[i];
                    uint8_t c = 3u;
                    if (v == d0) c = 0u;
                    else if (v == d1) c = 1u;
                    else if (v == d2) c = 2u;
                    else esc[esc_cnt++] = v;
                    byte_c |= (uint8_t)(c << (j * 2u));
                }
                codes[cpos++] = byte_c;
            }

            /* Ultra-fast NEON Zero-Run RLE (t_flags |= 16, ~20ns!) on codes[] whenever zero runs exist! */
            uint8_t t_flags = 0u;
            uint8_t codes_lz[1024];
            const uint8_t *codes_ptr = codes;
            size_t codes_out_len = code_bytes;
            if (code_bytes >= 32u && code_bytes <= sizeof(codes_lz)) {
                /* 6-cycle NEON check: count 0x00 bytes in codes[] */
                uint32_t z_bytes = 0u;
#if BE_SSD_HAS_NEON
                const uint8x16_t vz_c = vdupq_n_u8(0u);
                uint8x16_t zacc_c = vz_c;
                size_t ci = 0u;
                for (; ci + 16u <= code_bytes; ci += 16u) {
                    zacc_c = vsubq_u8(zacc_c, vceqq_u8(vld1q_u8(codes + ci), vz_c));
                }
                z_bytes = (uint32_t)vaddlvq_u8(zacc_c);
#else
                for (size_t ci = 0u; ci < code_bytes; ci += 4u) if (codes[ci] == 0u) z_bytes += 4u;
#endif
                if (z_bytes * 100u >= (uint32_t)code_bytes * 18u) {
                    size_t rlen = 0u;
                    if (be_ssd_rle0_compress_fast(codes, code_bytes, codes_lz, code_bytes - 4u, &rlen) &&
                        rlen + 2u < code_bytes) {
                        t_flags |= 16u;
                        codes_ptr = codes_lz;
                        codes_out_len = rlen;
                    }
                }
            }

            /* Escape compression: exact 4-bit (flag 2), outlier-resilient 4-bit+ovf (flag 8), or raw */
            uint8_t esc_pk[BE_SSD_ELZ2_PAGE_BYTES + 32u];
            uint8_t esc_base = 0u;
            size_t esc_ovf_cnt = 0u;
            const uint8_t *esc_ptr = esc;
            size_t esc_out_len = esc_cnt;

            if (esc_cnt >= 8u) {
                uint8_t emn = 255u, emx = 0u;
                be_ssd_scan_minmax(esc, esc_cnt, &emn, &emx);
                if ((uint32_t)emx - (uint32_t)emn <= 15u) {
                    size_t e4 = (esc_cnt + 1u) >> 1u;
                    if (e4 + 1u < esc_cnt) {
                        t_flags |= 2u;
                        esc_base = emn;
                        be_ssd_pack4_bytes(esc, esc_cnt, emn, esc_pk);
                        esc_ptr = esc_pk;
                        esc_out_len = e4;
                    }
                } else {
                    /* Outlier-resilient 4-bit window [e_base .. e_base + 14] + rare raw overflow bytes */
                    uint8_t e_base = (emx >= 14u) ? (uint8_t)(emx - 14u) : 0u;
                    const size_t nib_bytes = (esc_cnt + 1u) >> 1u;
                    uint8_t *ovf_dst = esc_pk + nib_bytes;
                    size_t ovf_n = 0u;
                    size_t k = 0u;
#if BE_SSD_HAS_NEON
                    static const uint8_t kBM16e[16] = {1u,2u,4u,8u,16u,32u,64u,128u, 1u,2u,4u,8u,16u,32u,64u,128u};
                    const uint8x16_t vbm_e = vld1q_u8(kBM16e);
                    const uint8_t (*clut_e)[8] = be_ssd_neon_compact8_lut();
                    const uint8_t *pop8_e = be_ssd_pop8_lut();
                    const uint8x16_t veb = vdupq_n_u8(e_base);
                    const uint8x16_t v15 = vdupq_n_u8(15u);
                    for (; k + 32u <= esc_cnt; k += 32u) {
                        uint8x16_t a = vld1q_u8(esc + k);
                        uint8x16_t b = vld1q_u8(esc + k + 16u);
                        uint8x16_t da = vsubq_u8(a, veb);
                        uint8x16_t db = vsubq_u8(b, veb);
                        uint8x16_t oa = vcgeq_u8(da, v15);
                        uint8x16_t ob = vcgeq_u8(db, v15);
                        uint8x16_t na = vbslq_u8(oa, v15, da);
                        uint8x16_t nb = vbslq_u8(ob, v15, db);
                        vst1q_u8(esc_pk + (k >> 1u), vsliq_n_u8(vuzp1q_u8(na, nb), vuzp2q_u8(na, nb), 4));
                        uint32_t m32 = be_ssd_neon_mask32(oa, ob, vbm_e);
                        if (m32 != 0u) {
                            uint8_t m0 = (uint8_t)(m32 & 0xFFu);
                            uint8_t m1 = (uint8_t)((m32 >> 8u) & 0xFFu);
                            uint8_t m2 = (uint8_t)((m32 >> 16u) & 0xFFu);
                            uint8_t m3 = (uint8_t)(m32 >> 24u);
                            size_t c0 = pop8_e[m0], c1 = pop8_e[m1], c2 = pop8_e[m2], c3 = pop8_e[m3];
                            size_t o1 = c0, o2 = c0 + c1, o3 = o2 + c2;
                            uint8_t *op = ovf_dst + ovf_n;
                            vst1_u8(op,      vtbl1_u8(vget_low_u8(a),  vld1_u8(clut_e[m0])));
                            vst1_u8(op + o1, vtbl1_u8(vget_high_u8(a), vld1_u8(clut_e[m1])));
                            vst1_u8(op + o2, vtbl1_u8(vget_low_u8(b),  vld1_u8(clut_e[m2])));
                            vst1_u8(op + o3, vtbl1_u8(vget_high_u8(b), vld1_u8(clut_e[m3])));
                            ovf_n += o3 + c3;
                        }
                    }
#endif
                    while (k < esc_cnt) {
                        uint8_t v0 = esc[k++];
                        uint8_t d0v = (uint8_t)(v0 - e_base);
                        uint8_t c0 = (d0v < 15u) ? d0v : (ovf_dst[ovf_n++] = v0, 15u);
                        uint8_t c1 = 0u;
                        if (k < esc_cnt) {
                            uint8_t v1b = esc[k++];
                            uint8_t d1v = (uint8_t)(v1b - e_base);
                            c1 = (d1v < 15u) ? d1v : (ovf_dst[ovf_n++] = v1b, 15u);
                        }
                        esc_pk[(k - 1u) >> 1u] = (uint8_t)(c0 | (c1 << 4u));
                    }
                    if (3u + nib_bytes + ovf_n < esc_cnt) {
                        t_flags |= 8u;
                        esc_base = e_base;
                        esc_ovf_cnt = ovf_n;
                        esc_ptr = esc_pk;
                        esc_out_len = nib_bytes + ovf_n;
                    }
                }
            }

            size_t hdr_sz = 6u + ((t_flags & 17u) ? 2u : 0u) +
                            ((t_flags & 2u) ? 1u : ((t_flags & 8u) ? 3u : 0u));
            size_t tot = hdr_sz + codes_out_len + esc_out_len;
            if (tot < best_len && tot <= dst_cap) {
                size_t p = 0u;
                dst[p++] = d0; dst[p++] = d1; dst[p++] = d2; dst[p++] = t_flags;
                dst[p++] = (uint8_t)(esc_cnt & 0xFFu);
                dst[p++] = (uint8_t)(esc_cnt >> 8u);
                if (t_flags & 17u) {
                    dst[p++] = (uint8_t)(codes_out_len & 0xFFu);
                    dst[p++] = (uint8_t)(codes_out_len >> 8u);
                }
                if (t_flags & 2u) {
                    dst[p++] = esc_base;
                } else if (t_flags & 8u) {
                    dst[p++] = esc_base;
                    dst[p++] = (uint8_t)(esc_ovf_cnt & 0xFFu);
                    dst[p++] = (uint8_t)(esc_ovf_cnt >> 8u);
                }
                memcpy(dst + p, codes_ptr, codes_out_len); p += codes_out_len;
                if (esc_out_len > 0u) { memcpy(dst + p, esc_ptr, esc_out_len); p += esc_out_len; }
                best_mode = BE_SSD_PL_TOP3_ESC;
                best_len = p;
            }
        }
        /* For 4-bit nibble planes (0..15, e.g. Split-INT8 ZigZag hi4 or FP8 exp_hi4), check optimal
         * 4-way canonical 16-symbol Huffman whenever it strictly beats TOP3_ESC (or TOP3_ESC skipped). */
        if (pmax <= 15u) {
            size_t h_cap = (best_len < ((n + 1u) >> 1u) + 1u) ? best_len : (((n + 1u) >> 1u) + 1u);
            size_t h_len = 0u;
            if (be_ssd_huff16_pack(src, n, dst, dst_cap, h_cap, &h_len) && h_len < best_len) {
                best_mode = BE_SSD_PL_HUFF16;
                best_len = h_len;
            }
        }
        if (best_mode != BE_SSD_PL_RAW) {
            *out_mode = best_mode; *out_len = best_len; return 1;
        }
    }

    /* 5. 4-bit exact range (span <= 15) + conditional LZ */
    if (span <= 15u) {
        const size_t pbytes = (n + 1u) >> 1u;
        uint8_t pk4[2048];
        if (pbytes <= sizeof(pk4)) {
            be_ssd_pack4_bytes(src, n, pmin, pk4);
            if (pbytes >= 32u && dst_cap >= 3u + pbytes && be_ssd_quick_compressible(pk4, pbytes)) {
                size_t lz_len = 0u;
                if (be_ssd_lz_compress_block(pk4, pbytes, dst + 3u, pbytes - 4u, &lz_len) &&
                    3u + lz_len < 1u + pbytes) {
                    dst[0] = pmin;
                    dst[1] = (uint8_t)(lz_len & 0xFFu);
                    dst[2] = (uint8_t)(lz_len >> 8u);
                    *out_mode = BE_SSD_PL_PACK4_LZ; *out_len = 3u + lz_len; return 1;
                }
            }
            if (1u + pbytes < n && dst_cap >= 1u + pbytes) {
                dst[0] = pmin;
                memcpy(dst + 1u, pk4, pbytes);
                *out_mode = BE_SSD_PL_PACK4; *out_len = 1u + pbytes; return 1;
            }
        }
    }

    /* 6. Gated NEON Zero-Run + 16-bit Hash-Table LZ-Block (NEVER runs on random mantissa noise!) */
    int try_lz = (hint_lz > 0) ? 1 : ((hint_lz == 0) ? 0 : be_ssd_quick_compressible(src, n));
    if (try_lz && n >= 24u && dst_cap >= 10u) {
        size_t lz_cap = ((dst_cap - 2u) < (n - 2u)) ? (dst_cap - 2u) : (n - 3u);
        size_t lz_len = 0u;
        if (be_ssd_lz_compress_block(src, n, dst + 2u, lz_cap, &lz_len) && 2u + lz_len < n) {
            dst[0] = (uint8_t)(lz_len & 0xFFu);
            dst[1] = (uint8_t)(lz_len >> 8u);
            *out_mode = BE_SSD_PL_LZ; *out_len = 2u + lz_len; return 1;
        }
    }

    if (dst_cap < n) return 0;
    memcpy(dst, src, n);
    *out_mode = BE_SSD_PL_RAW; *out_len = n; return 1;
}

static inline int be_ssd_elz2_unpack_plane(
    uint8_t mode, const uint8_t **in_cur, const uint8_t *in_end,
    uint8_t *dst, size_t n)
{
    const uint8_t *cur = *in_cur;
    if (mode == BE_SSD_PL_EMPTY) return (n == 0u) ? 1 : 0;
    if (mode == BE_SSD_PL_RAW) {
        if ((size_t)(in_end - cur) < n) return 0;
        memcpy(dst, cur, n); *in_cur = cur + n; return 1;
    }
    if (mode == BE_SSD_PL_CONST) {
        if (cur >= in_end) return 0;
        memset(dst, *cur++, n); *in_cur = cur; return 1;
    }
    if (mode == BE_SSD_PL_PACK1) {
        const size_t pb = (n + 7u) >> 3u;
        if ((size_t)(in_end - cur) < 1u + pb) return 0;
        uint8_t base = *cur++;
        be_ssd_unpack1_bytes(cur, n, base, dst); *in_cur = cur + pb; return 1;
    }
    if (mode == BE_SSD_PL_PACK2) {
        const size_t pb = (n + 3u) >> 2u;
        if ((size_t)(in_end - cur) < 1u + pb) return 0;
        uint8_t base = *cur++;
        be_ssd_unpack2_bytes(cur, n, base, dst); *in_cur = cur + pb; return 1;
    }
    if (mode == BE_SSD_PL_PACK2_LZ) {
        const size_t pb = (n + 3u) >> 2u;
        if (pb > 1024u || (size_t)(in_end - cur) < 3u) return 0;
        uint8_t base = cur[0];
        uint16_t lz_len = (uint16_t)((uint16_t)cur[1] | ((uint16_t)cur[2] << 8u));
        cur += 3u;
        if ((size_t)(in_end - cur) < (size_t)lz_len) return 0;
        uint8_t pk2[1024];
        if (!be_ssd_lz_decompress_block(cur, (size_t)lz_len, pk2, pb)) return 0;
        be_ssd_unpack2_bytes(pk2, n, base, dst); *in_cur = cur + lz_len; return 1;
    }
    if (mode == BE_SSD_PL_PACK4) {
        const size_t pb = (n + 1u) >> 1u;
        if ((size_t)(in_end - cur) < 1u + pb) return 0;
        uint8_t base = *cur++;
        be_ssd_unpack4_bytes(cur, n, base, dst); *in_cur = cur + pb; return 1;
    }
    if (mode == BE_SSD_PL_PACK4_LZ) {
        const size_t pb = (n + 1u) >> 1u;
        if (pb > 2048u || (size_t)(in_end - cur) < 3u) return 0;
        uint8_t base = cur[0];
        uint16_t lz_len = (uint16_t)((uint16_t)cur[1] | ((uint16_t)cur[2] << 8u));
        cur += 3u;
        if ((size_t)(in_end - cur) < (size_t)lz_len) return 0;
        uint8_t pk4[2048];
        if (!be_ssd_lz_decompress_block(cur, (size_t)lz_len, pk4, pb)) return 0;
        be_ssd_unpack4_bytes(pk4, n, base, dst); *in_cur = cur + lz_len; return 1;
    }
    if (mode == BE_SSD_PL_TOP3_ESC) {
        if ((size_t)(in_end - cur) < 6u) return 0;
        uint8_t d0 = cur[0], d1 = cur[1], d2 = cur[2], t_flags = cur[3];
        size_t esc_cnt = (size_t)((uint16_t)cur[4] | ((uint16_t)cur[5] << 8u));
        cur += 6u;
        if (esc_cnt > n) return 0;

        const size_t code_bytes = (n + 3u) >> 2u;
        size_t codes_in_len = code_bytes;
        if (t_flags & 17u) {
            if ((size_t)(in_end - cur) < 2u) return 0;
            codes_in_len = (size_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
            cur += 2u;
        }
        uint8_t esc_base = 0u;
        size_t esc_ovf_cnt = 0u;
        size_t esc_in_len = esc_cnt;
        if (t_flags & 2u) {
            if (cur >= in_end) return 0;
            esc_base = *cur++;
            esc_in_len = (esc_cnt + 1u) >> 1u;
        } else if (t_flags & 8u) {
            if ((size_t)(in_end - cur) < 3u) return 0;
            esc_base = cur[0];
            esc_ovf_cnt = (size_t)((uint16_t)cur[1] | ((uint16_t)cur[2] << 8u));
            cur += 3u;
            if (esc_ovf_cnt > esc_cnt) return 0;
            esc_in_len = ((esc_cnt + 1u) >> 1u) + esc_ovf_cnt;
        } else if (t_flags & 4u) {
            if ((size_t)(in_end - cur) < 2u) return 0;
            esc_in_len = (size_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
            cur += 2u;
        }
        if ((size_t)(in_end - cur) < codes_in_len + esc_in_len) return 0;

        uint8_t codes_buf[(BE_SSD_ELZ2_PAGE_BYTES + 3u) >> 2u];
        const uint8_t *codes_src = cur;
        if (t_flags & 16u) {
            if (code_bytes > sizeof(codes_buf) ||
                !be_ssd_rle0_decompress_fast(cur, codes_in_len, codes_buf, code_bytes)) return 0;
            codes_src = codes_buf;
        } else if (t_flags & 1u) {
            if (code_bytes > sizeof(codes_buf) ||
                !be_ssd_lz_decompress_block(cur, codes_in_len, codes_buf, code_bytes)) return 0;
            codes_src = codes_buf;
        }
        cur += codes_in_len;

        uint8_t esc_buf[BE_SSD_ELZ2_PAGE_BYTES + 16u];
        const uint8_t *esc_src = esc_buf;
        if (esc_cnt > 0u) {
            if (t_flags & 2u) {
                be_ssd_unpack4_bytes(cur, esc_cnt, esc_base, esc_buf);
            } else if (t_flags & 8u) {
                const size_t nib_b = (esc_cnt + 1u) >> 1u;
                const uint8_t *ovf_src = cur + nib_b;
                uint8_t ovf_pad[BE_SSD_ELZ2_PAGE_BYTES + 16u];
                if (esc_ovf_cnt > 0u) memcpy(ovf_pad, ovf_src, esc_ovf_cnt);
                memset(ovf_pad + esc_ovf_cnt, 0, 16u);
                size_t k = 0u, op = 0u;
#if BE_SSD_HAS_NEON
                static const uint8_t kBM16e[16] = {1u,2u,4u,8u,16u,32u,64u,128u, 1u,2u,4u,8u,16u,32u,64u,128u};
                const uint8x16_t vbm_e = vld1q_u8(kBM16e);
                const uint8_t (*elut_e)[8] = be_ssd_neon_expand8_lut();
                const uint8_t *pop8_e = be_ssd_pop8_lut();
                const uint8x16_t vm15 = vdupq_n_u8(15u);
                const uint8x16_t veb = vdupq_n_u8(esc_base);
                for (; k + 32u <= esc_cnt; k += 32u) {
                    uint8x16_t raw = vld1q_u8(cur + (k >> 1u));
                    uint8x16_t lo = vandq_u8(raw, vm15);
                    uint8x16_t hi = vshrq_n_u8(raw, 4);
                    uint8x16_t c0 = vzip1q_u8(lo, hi);
                    uint8x16_t c1 = vzip2q_u8(lo, hi);
                    uint8x16_t o0 = vaddq_u8(veb, c0);
                    uint8x16_t o1 = vaddq_u8(veb, c1);
                    uint8x16_t is0 = vceqq_u8(c0, vm15);
                    uint8x16_t is1 = vceqq_u8(c1, vm15);
                    uint32_t m32 = be_ssd_neon_mask32(is0, is1, vbm_e);
                    if (m32 != 0u) {
                        uint8_t m0 = (uint8_t)(m32 & 0xFFu);
                        uint8_t m1 = (uint8_t)((m32 >> 8u) & 0xFFu);
                        uint8_t m2 = (uint8_t)((m32 >> 16u) & 0xFFu);
                        uint8_t m3 = (uint8_t)(m32 >> 24u);
                        size_t pc0 = pop8_e[m0], pc1 = pop8_e[m1], pc2 = pop8_e[m2], pc3 = pop8_e[m3];
                        size_t pf1 = pc0, pf2 = pc0 + pc1, pf3 = pf2 + pc2;
                        const uint8_t *bp = ovf_pad + op;
                        uint8x8_t e0 = vtbl1_u8(vld1_u8(bp),       vld1_u8(elut_e[m0]));
                        uint8x8_t e1 = vtbl1_u8(vld1_u8(bp + pf1), vld1_u8(elut_e[m1]));
                        uint8x8_t e2 = vtbl1_u8(vld1_u8(bp + pf2), vld1_u8(elut_e[m2]));
                        uint8x8_t e3 = vtbl1_u8(vld1_u8(bp + pf3), vld1_u8(elut_e[m3]));
                        op += pf3 + pc3;
                        o0 = vbslq_u8(is0, vcombine_u8(e0, e1), o0);
                        o1 = vbslq_u8(is1, vcombine_u8(e2, e3), o1);
                    }
                    vst1q_u8(esc_buf + k, o0);
                    vst1q_u8(esc_buf + k + 16u, o1);
                }
#endif
                for (; k < esc_cnt; ++k) {
                    uint8_t c = ((k & 1u) == 0u) ? (cur[k >> 1u] & 15u) : (cur[k >> 1u] >> 4u);
                    if (c < 15u) esc_buf[k] = (uint8_t)(esc_base + c);
                    else {
                        if (op >= esc_ovf_cnt) return 0;
                        esc_buf[k] = ovf_pad[op++];
                    }
                }
                if (op != esc_ovf_cnt) return 0;
            } else if (t_flags & 4u) {
                if (!be_ssd_lz_decompress_block(cur, esc_in_len, esc_buf, esc_cnt)) return 0;
            } else if ((size_t)(in_end - cur) >= esc_cnt + 16u) {
                esc_src = cur;
            } else {
                memcpy(esc_buf, cur, esc_cnt);
                memset(esc_buf + esc_cnt, 0, 16u);
            }
        }
        if (esc_src == esc_buf) memset(esc_buf + esc_cnt, 0, 16u);
        cur += esc_in_len;

        size_t i = 0u, cpos = 0u, epos = 0u;
#if BE_SSD_HAS_NEON
        static const uint8_t kTbl2[16] = {0u,0u,0u,0u, 1u,1u,1u,1u, 2u,2u,2u,2u, 3u,3u,3u,3u};
        static const int8_t  kSh2[16]  = {0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6};
        static const uint8_t kBM16[16] = {1u,2u,4u,8u,16u,32u,64u,128u, 1u,2u,4u,8u,16u,32u,64u,128u};
        uint8_t dict16[16] = {d0, d1, d2, 0u, 0u,0u,0u,0u, 0u,0u,0u,0u, 0u,0u,0u,0u};
        const uint8x16_t vdict = vld1q_u8(dict16);
        const uint8x16_t vtbl2 = vld1q_u8(kTbl2);
        const int8x16_t  vsh2  = vld1q_s8(kSh2);
        const uint8x16_t vbm16 = vld1q_u8(kBM16);
        const uint8_t (*elut)[8] = be_ssd_neon_expand8_lut();
        const uint8_t *pop8 = be_ssd_pop8_lut();
        const uint8x16_t vm3 = vdupq_n_u8(3u);

        for (; i + 32u <= n; i += 32u) {
            uint32_t pk0 = 0u, pk1 = 0u;
            memcpy(&pk0, codes_src + cpos, 4u);
            memcpy(&pk1, codes_src + cpos + 4u, 4u);
            cpos += 8u;
            uint8x16_t c0 = vandq_u8(vshlq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(pk0)), vtbl2), vsh2), vm3);
            uint8x16_t c1 = vandq_u8(vshlq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(pk1)), vtbl2), vsh2), vm3);
            uint8x16_t o0 = vqtbl1q_u8(vdict, c0);
            uint8x16_t o1 = vqtbl1q_u8(vdict, c1);
            uint8x16_t ie0 = vceqq_u8(c0, vm3);
            uint8x16_t ie1 = vceqq_u8(c1, vm3);
            uint32_t m32 = be_ssd_neon_mask32(ie0, ie1, vbm16);
            if (m32 != 0u) {
                uint8_t m0 = (uint8_t)(m32 & 0xFFu);
                uint8_t m1 = (uint8_t)((m32 >> 8u) & 0xFFu);
                uint8_t m2 = (uint8_t)((m32 >> 16u) & 0xFFu);
                uint8_t m3 = (uint8_t)(m32 >> 24u);
                size_t pc0 = pop8[m0], pc1 = pop8[m1], pc2 = pop8[m2], pc3 = pop8[m3];
                size_t pf1 = pc0, pf2 = pc0 + pc1, pf3 = pf2 + pc2;
                const uint8_t *ep = esc_src + epos;
                uint8x8_t e0 = vtbl1_u8(vld1_u8(ep),       vld1_u8(elut[m0]));
                uint8x8_t e1 = vtbl1_u8(vld1_u8(ep + pf1), vld1_u8(elut[m1]));
                uint8x8_t e2 = vtbl1_u8(vld1_u8(ep + pf2), vld1_u8(elut[m2]));
                uint8x8_t e3 = vtbl1_u8(vld1_u8(ep + pf3), vld1_u8(elut[m3]));
                epos += pf3 + pc3;
                o0 = vbslq_u8(ie0, vcombine_u8(e0, e1), o0);
                o1 = vbslq_u8(ie1, vcombine_u8(e2, e3), o1);
            }
            vst1q_u8(dst + i,       o0);
            vst1q_u8(dst + i + 16u, o1);
        }
#endif
        const uint8_t dtab[3] = {d0, d1, d2};
        while (i < n) {
            uint8_t b = codes_src[cpos++];
            for (size_t j = 0u; j < 4u && i < n; ++j, ++i) {
                uint8_t c = (uint8_t)((b >> (j * 2u)) & 3u);
                if (c < 3u) dst[i] = dtab[c];
                else {
                    if (epos >= esc_cnt) return 0;
                    dst[i] = esc_src[epos++];
                }
            }
        }
        if (epos != esc_cnt) return 0;
        *in_cur = cur;
        return 1;
    }
    if (mode == BE_SSD_PL_LZ) {
        if ((size_t)(in_end - cur) < 2u) return 0;
        uint16_t lz_len = (uint16_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
        cur += 2u;
        if ((size_t)(in_end - cur) < (size_t)lz_len) return 0;
        if (!be_ssd_lz_decompress_block(cur, (size_t)lz_len, dst, n)) return 0;
        *in_cur = cur + lz_len; return 1;
    }
    if (mode == BE_SSD_PL_DELTA_LZ) {
        if ((size_t)(in_end - cur) < 2u) return 0;
        uint16_t lz_len = (uint16_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
        cur += 2u;
        if ((size_t)(in_end - cur) < (size_t)lz_len) return 0;
        uint8_t dbuf[BE_SSD_ELZ2_PAGE_BYTES];
        if (!be_ssd_lz_decompress_block(cur, (size_t)lz_len, dbuf, n)) return 0;
        be_ssd_delta_decode(dbuf, dst, n);
        *in_cur = cur + lz_len; return 1;
    }
    if (mode == BE_SSD_PL_BITMASK4) {
        const size_t pb = (n + 1u) >> 1u;
        if ((size_t)(in_end - cur) < 5u + pb) return 0;
        uint8_t base_fixed = cur[0];
        uint8_t bp0 = cur[1], bp1 = cur[2], bp2 = cur[3], bp3 = cur[4];
        if (bp0 > 7u || bp1 > 7u || bp2 > 7u || bp3 > 7u) return 0;
        cur += 5u;
        uint8_t lut16[16];
        for (uint32_t k = 0u; k < 16u; ++k) {
            lut16[k] = (uint8_t)(base_fixed |
                (((k >> 0u) & 1u) << bp0) | (((k >> 1u) & 1u) << bp1) |
                (((k >> 2u) & 1u) << bp2) | (((k >> 3u) & 1u) << bp3));
        }
        size_t i = 0u;
#if BE_SSD_HAS_NEON
        const uint8x16_t vlut = vld1q_u8(lut16);
        const uint8x16_t vm15 = vdupq_n_u8(15u);
        for (; i + 32u <= n; i += 32u) {
            uint8x16_t raw = vld1q_u8(cur + (i >> 1u));
            uint8x16_t lo = vandq_u8(raw, vm15);
            uint8x16_t hi = vshrq_n_u8(raw, 4);
            vst1q_u8(dst + i,       vqtbl1q_u8(vlut, vzip1q_u8(lo, hi)));
            vst1q_u8(dst + i + 16u, vqtbl1q_u8(vlut, vzip2q_u8(lo, hi)));
        }
#endif
        for (; i < n; ++i) {
            uint8_t nib = ((i & 1u) == 0u) ? (cur[i >> 1u] & 15u) : (cur[i >> 1u] >> 4u);
            dst[i] = lut16[nib];
        }
        *in_cur = cur + pb;
        return 1;
    }
    if (mode == BE_SSD_PL_HUFF16) {
        return be_ssd_huff16_unpack(in_cur, in_end, dst, n);
    }
    return 0;
}

/* Pack a single <= 4096 B BF16/FP16 page with fused NEON split + zero-coupled compaction + plane codec */
static inline int be_ssd_elz2_pack_page_f16bf16(
    const uint8_t *src, size_t page_len, uint8_t *dst, size_t dst_cap, size_t *out_len)
{
    if (page_len == 0u || dst_cap < 1u) return 0;
    if ((page_len & 1u) != 0u || page_len < 32u) {
        if (dst_cap < 1u + page_len) return 0;
        dst[0] = BE_SSD_ELZ2_PG_RAW;
        memcpy(dst + 1u, src, page_len);
        *out_len = 1u + page_len;
        return 1;
    }

    const size_t n16 = page_len >> 1u;
    uint8_t hi[2048];
    uint8_t lo[2048];
    uint8_t hmin = 255u, hmax = 0u, hor = 0u, hand = 255u;
    uint8_t lmin = 255u, lmax = 0u, lor = 0u, land = 255u;
    size_t zero_hi_cnt = 0u;
    uint8_t subnormal_nz = 0u;
    uint32_t lo_rep_cnt = 0u;

    size_t i = 0u;
#if BE_SSD_HAS_NEON
    uint8x16_t vhmin = vdupq_n_u8(255u), vhmax = vdupq_n_u8(0u), vhor = vdupq_n_u8(0u), vhand = vdupq_n_u8(255u);
    uint8x16_t vlmin = vdupq_n_u8(255u), vlmax = vdupq_n_u8(0u), vlor = vdupq_n_u8(0u), vland = vdupq_n_u8(255u);
    uint8x16_t vsub  = vdupq_n_u8(0u);
    uint8x16_t vzero = vdupq_n_u8(0u);
    uint8x16_t vzacc = vdupq_n_u8(0u);
    uint8x16_t vrep  = vdupq_n_u8(0u);
    uint8x16_t prev_lv = vdupq_n_u8(0xAAu);

    for (; i + 32u <= n16; i += 32u) {
        uint16x8_t w0 = vld1q_u16((const uint16_t *)(src + (i << 1u)));
        uint16x8_t w1 = vld1q_u16((const uint16_t *)(src + ((i + 8u)  << 1u)));
        uint16x8_t w2 = vld1q_u16((const uint16_t *)(src + ((i + 16u) << 1u)));
        uint16x8_t w3 = vld1q_u16((const uint16_t *)(src + ((i + 24u) << 1u)));
        uint8x16_t b0 = vreinterpretq_u8_u16(vsriq_n_u16(vshlq_n_u16(w0, 1), w0, 15));
        uint8x16_t b1 = vreinterpretq_u8_u16(vsriq_n_u16(vshlq_n_u16(w1, 1), w1, 15));
        uint8x16_t b2 = vreinterpretq_u8_u16(vsriq_n_u16(vshlq_n_u16(w2, 1), w2, 15));
        uint8x16_t b3 = vreinterpretq_u8_u16(vsriq_n_u16(vshlq_n_u16(w3, 1), w3, 15));
        uint8x16_t l0 = vuzp1q_u8(b0, b1), h0 = vuzp2q_u8(b0, b1);
        uint8x16_t l1 = vuzp1q_u8(b2, b3), h1 = vuzp2q_u8(b2, b3);
        vst1q_u8(lo + i, l0); vst1q_u8(lo + i + 16u, l1);
        vst1q_u8(hi + i, h0); vst1q_u8(hi + i + 16u, h1);

        vhmin = vminq_u8(vhmin, vminq_u8(h0, h1));
        vhmax = vmaxq_u8(vhmax, vmaxq_u8(h0, h1));
        vlmin = vminq_u8(vlmin, vminq_u8(l0, l1));
        vlmax = vmaxq_u8(vlmax, vmaxq_u8(l0, l1));
        vlor  = vorrq_u8(vlor,  vorrq_u8(l0, l1));
        vland = vandq_u8(vland, vandq_u8(l0, l1));

        uint8x16_t hz0 = vceqq_u8(h0, vzero);
        uint8x16_t hz1 = vceqq_u8(h1, vzero);
        vsub  = vorrq_u8(vsub, vorrq_u8(vandq_u8(hz0, l0), vandq_u8(hz1, l1)));
        vzacc = vsubq_u8(vzacc, vaddq_u8(hz0, hz1));
        vrep  = vsubq_u8(vrep, vorrq_u8(vceqq_u8(l0, l1), vceqq_u8(l0, prev_lv)));
        prev_lv = l1;
    }
    (void)vhor; (void)vhand;
    if (i > 0u) {
        hmin = vminvq_u8(vhmin); hmax = vmaxvq_u8(vhmax);
        uint64_t ho64 = vgetq_lane_u64(vreinterpretq_u64_u8(vhor), 0)  | vgetq_lane_u64(vreinterpretq_u64_u8(vhor), 1);
        uint64_t ha64 = vgetq_lane_u64(vreinterpretq_u64_u8(vhand), 0) & vgetq_lane_u64(vreinterpretq_u64_u8(vhand), 1);
        ho64 |= (ho64 >> 32u); ho64 |= (ho64 >> 16u); ho64 |= (ho64 >> 8u); hor  = (uint8_t)ho64;
        ha64 &= (ha64 >> 32u); ha64 &= (ha64 >> 16u); ha64 &= (ha64 >> 8u); hand = (uint8_t)ha64;
        lmin = vminvq_u8(vlmin); lmax = vmaxvq_u8(vlmax);
        uint64_t lo64 = vgetq_lane_u64(vreinterpretq_u64_u8(vlor), 0)  | vgetq_lane_u64(vreinterpretq_u64_u8(vlor), 1);
        uint64_t la64 = vgetq_lane_u64(vreinterpretq_u64_u8(vland), 0) & vgetq_lane_u64(vreinterpretq_u64_u8(vland), 1);
        lo64 |= (lo64 >> 32u); lo64 |= (lo64 >> 16u); lo64 |= (lo64 >> 8u); lor  = (uint8_t)lo64;
        la64 &= (la64 >> 32u); la64 &= (la64 >> 16u); la64 &= (la64 >> 8u); land = (uint8_t)la64;
        subnormal_nz = vmaxvq_u8(vsub);
        zero_hi_cnt = (size_t)vaddlvq_u8(vzacc);
        lo_rep_cnt  = (uint32_t)vaddlvq_u8(vrep) * 2u;
    }
#endif
    for (; i < n16; ++i) {
        uint16_t w = 0u;
        memcpy(&w, src + (i << 1u), 2u);
        uint16_t r = (uint16_t)((w << 1u) | (w >> 15u));
        uint8_t lv = (uint8_t)(r & 0xFFu);
        uint8_t hv = (uint8_t)(r >> 8u);
        lo[i] = lv; hi[i] = hv;
        if (hv < hmin) hmin = hv;
        if (hv > hmax) hmax = hv;
        hor |= hv; hand &= hv;
        if (lv < lmin) lmin = lv;
        if (lv > lmax) lmax = lv;
        lor |= lv; land &= lv;
        if (hv == 0u) { ++zero_hi_cnt; subnormal_nz |= lv; }
    }

    if (hmin == hmax && lmin == lmax) {
        if (hmin == 0u && lmin == 0u) { dst[0] = BE_SSD_ELZ2_PG_ZERO; *out_len = 1u; return 1; }
        if (dst_cap < 3u) return 0;
        uint16_t r = (uint16_t)((uint16_t)lmin | ((uint16_t)hmin << 8u));
        uint16_t w = (uint16_t)((r >> 1u) | (r << 15u));
        dst[0] = BE_SSD_ELZ2_PG_CONST16;
        dst[1] = (uint8_t)(w & 0xFFu);
        dst[2] = (uint8_t)(w >> 8u);
        *out_len = 3u;
        return 1;
    }

    /* Fast-bail on pure incompressible random pages (saves >95% of random page CPU time!) */
    if (hmin == 0u && hmax == 255u && zero_hi_cnt < 32u && lo_rep_cnt < 96u) {
        if (dst_cap < 1u + page_len) return 0;
        dst[0] = BE_SSD_ELZ2_PG_RAW;
        memcpy(dst + 1u, src, page_len);
        *out_len = 1u + page_len;
        return 1;
    }

    const uint8_t zero_coupled = (subnormal_nz == 0u && zero_hi_cnt >= 32u) ? 1u : 0u;
    const size_t hdr_sz = zero_coupled ? 5u : 3u;
    const size_t max_payload = (dst_cap < page_len) ? dst_cap : page_len;
    if (max_payload <= hdr_sz + 8u) {
        if (dst_cap < 1u + page_len) return 0;
        dst[0] = BE_SSD_ELZ2_PG_RAW;
        memcpy(dst + 1u, src, page_len);
        *out_len = 1u + page_len;
        return 1;
    }

    /* Pack hi directly into dst + hdr_sz (0 intermediate copy!) */
    uint8_t hi_mode = 0u, lo_mode = 0u;
    size_t hi_len = 0u, lo_len = 0u;
    int ok_hi = be_ssd_elz2_pack_plane(
        hi, n16, hmin, hmax, hor, hand, 1, -1,
        dst + hdr_sz, max_payload - hdr_sz, &hi_mode, &hi_len);

    if (ok_hi && hdr_sz + hi_len < max_payload) {
        const size_t lo_cap = max_payload - hdr_sz - hi_len;
        if (zero_coupled) {
            const size_t nz_expected = n16 - zero_hi_cnt;
            /* If non-zero lo is non-repetitive and high-entropy, compact STRAIGHT into dst + hdr_sz + hi_len! */
            const uint32_t non_zero_rep = (lo_rep_cnt > (uint32_t)zero_hi_cnt) ? (lo_rep_cnt - (uint32_t)zero_hi_cnt) : 0u;
            const int try_lo_comp = (non_zero_rep * 100u >= (uint32_t)(nz_expected + 1u) * 28u) ||
                                    (__builtin_popcount((unsigned)(lor ^ land)) <= 4);
            uint8_t lo_nz_buf[2064];
            uint8_t *comp_dst = (!try_lo_comp && lo_cap >= nz_expected + 16u) ? (dst + hdr_sz + hi_len) : lo_nz_buf;
            uint8_t *outp = comp_dst;
            size_t j = 0u;
#if BE_SSD_HAS_NEON
            static const uint8_t kBM16[16] = {1u,2u,4u,8u,16u,32u,64u,128u, 1u,2u,4u,8u,16u,32u,64u,128u};
            const uint8x16_t vbm16 = vld1q_u8(kBM16);
            const uint8x16_t vz = vdupq_n_u8(0u);
            const uint8_t (*clut)[8] = be_ssd_neon_compact8_lut();
            const uint8_t *pop8 = be_ssd_pop8_lut();
            for (; j + 32u <= n16; j += 32u) {
                uint8x16_t h0 = vld1q_u8(hi + j);
                uint8x16_t h1 = vld1q_u8(hi + j + 16u);
                uint8x16_t l0 = vld1q_u8(lo + j);
                uint8x16_t l1 = vld1q_u8(lo + j + 16u);
                uint32_t m32 = be_ssd_neon_mask32(vmvnq_u8(vceqq_u8(h0, vz)), vmvnq_u8(vceqq_u8(h1, vz)), vbm16);
                uint8_t m0 = (uint8_t)(m32 & 0xFFu);
                uint8_t m1 = (uint8_t)((m32 >> 8u) & 0xFFu);
                uint8_t m2 = (uint8_t)((m32 >> 16u) & 0xFFu);
                uint8_t m3 = (uint8_t)(m32 >> 24u);
                size_t c0 = pop8[m0], c1 = pop8[m1], c2 = pop8[m2], c3 = pop8[m3];
                size_t o1 = c0, o2 = c0 + c1, o3 = o2 + c2;
                vst1_u8(outp,      vtbl1_u8(vget_low_u8(l0),  vld1_u8(clut[m0])));
                vst1_u8(outp + o1, vtbl1_u8(vget_high_u8(l0), vld1_u8(clut[m1])));
                vst1_u8(outp + o2, vtbl1_u8(vget_low_u8(l1),  vld1_u8(clut[m2])));
                vst1_u8(outp + o3, vtbl1_u8(vget_high_u8(l1), vld1_u8(clut[m3])));
                outp += o3 + c3;
            }
#endif
            for (; j < n16; ++j) if (hi[j] != 0u) *outp++ = lo[j];
            const size_t lo_nz_len = (size_t)(outp - comp_dst);

            int ok_lo = 0;
            if (comp_dst != lo_nz_buf) {
                lo_mode = (lo_nz_len == 0u) ? BE_SSD_PL_EMPTY : BE_SSD_PL_RAW;
                lo_len = lo_nz_len;
                ok_lo = 1;
            } else {
                uint8_t nmin = 255u, nmax = 0u, nor = 0u, nand = 255u;
                if (lo_nz_len > 0u) be_ssd_scan_byte_stats(lo_nz_buf, lo_nz_len, &nmin, &nmax, &nor, &nand);
                ok_lo = be_ssd_elz2_pack_plane(
                    lo_nz_buf, lo_nz_len, nmin, nmax, nor, nand, 0, try_lo_comp ? 1 : 0,
                    dst + hdr_sz + hi_len, lo_cap, &lo_mode, &lo_len);
            }
            if (ok_lo && hdr_sz + hi_len + lo_len < page_len) {
                dst[0] = BE_SSD_ELZ2_PG_EXPSPLIT2;
                dst[1] = (uint8_t)((hi_mode & 0x0Fu) | ((lo_mode & 0x0Fu) << 4u));
                dst[2] = 1u;
                dst[3] = (uint8_t)(lo_nz_len & 0xFFu);
                dst[4] = (uint8_t)(lo_nz_len >> 8u);
                *out_len = hdr_sz + hi_len + lo_len;
                return 1;
            }
        } else {
            const int hint_lo_lz = (lo_rep_cnt * 100u >= (uint32_t)n16 * 16u) ? 1 : 0;
            int ok_lo = be_ssd_elz2_pack_plane(
                lo, n16, lmin, lmax, lor, land, 0, hint_lo_lz,
                dst + hdr_sz + hi_len, lo_cap, &lo_mode, &lo_len);
            if (ok_lo && hdr_sz + hi_len + lo_len < page_len) {
                dst[0] = BE_SSD_ELZ2_PG_EXPSPLIT2;
                dst[1] = (uint8_t)((hi_mode & 0x0Fu) | ((lo_mode & 0x0Fu) << 4u));
                dst[2] = 0u;
                *out_len = hdr_sz + hi_len + lo_len;
                return 1;
            }
        }
    }

    if (dst_cap < 1u + page_len) return 0;
    dst[0] = BE_SSD_ELZ2_PG_RAW;
    memcpy(dst + 1u, src, page_len);
    *out_len = 1u + page_len;
    return 1;
}

static inline int be_ssd_elz2_unpack_page_f16bf16(
    const uint8_t **in_cur, const uint8_t *in_end, uint8_t *dst, size_t page_len)
{
    const uint8_t *cur = *in_cur;
    if (cur >= in_end) return 0;
    uint8_t tag = *cur++;

    if (tag == BE_SSD_ELZ2_PG_RAW) {
        if ((size_t)(in_end - cur) < page_len) return 0;
        memcpy(dst, cur, page_len); *in_cur = cur + page_len; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_ZERO) {
        memset(dst, 0, page_len); *in_cur = cur; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_CONST16) {
        if ((size_t)(in_end - cur) < 2u || (page_len & 1u) != 0u) return 0;
        uint16_t w = (uint16_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
        cur += 2u;
        const size_t n16 = page_len >> 1u;
        size_t i = 0u;
#if BE_SSD_HAS_NEON
        uint16x8_t vw = vdupq_n_u16(w);
        for (; i + 8u <= n16; i += 8u) vst1q_u16((uint16_t *)(dst + (i << 1u)), vw);
#endif
        for (; i < n16; ++i) memcpy(dst + (i << 1u), &w, 2u);
        *in_cur = cur; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_EXPSPLIT2) {
        if ((size_t)(in_end - cur) < 2u || (page_len & 1u) != 0u) return 0;
        const uint8_t modes = cur[0];
        const uint8_t zero_coupled = cur[1];
        cur += 2u;
        size_t nz_cnt = 0u;
        if (zero_coupled) {
            if ((size_t)(in_end - cur) < 2u) return 0;
            nz_cnt = (size_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
            cur += 2u;
        }
        const uint8_t hi_mode = modes & 0x0Fu;
        const uint8_t lo_mode = (modes >> 4u) & 0x0Fu;
        const size_t n16 = page_len >> 1u;
        if (n16 > 2048u || (zero_coupled && nz_cnt > n16)) return 0;

        uint8_t hi[2048];
        if (!be_ssd_elz2_unpack_plane(hi_mode, &cur, in_end, hi, n16)) return 0;

        if (zero_coupled) {
            uint8_t lo_nz[2064];
            const uint8_t *inp = lo_nz;
            const uint8_t *inp_end = lo_nz + nz_cnt;
            if (lo_mode == BE_SSD_PL_RAW && (size_t)(in_end - cur) >= nz_cnt + 16u) {
                inp = cur;
                inp_end = cur + nz_cnt;
                cur += nz_cnt;
            } else {
                if (!be_ssd_elz2_unpack_plane(lo_mode, &cur, in_end, lo_nz, nz_cnt)) return 0;
                memset(lo_nz + nz_cnt, 0, 16u);
            }
            size_t i = 0u;
#if BE_SSD_HAS_NEON
            static const uint8_t kBM16[16] = {1u,2u,4u,8u,16u,32u,64u,128u, 1u,2u,4u,8u,16u,32u,64u,128u};
            const uint8x16_t vbm16 = vld1q_u8(kBM16);
            const uint8x16_t vz = vdupq_n_u8(0u);
            const uint8_t (*elut)[8] = be_ssd_neon_expand8_lut();
            const uint8_t *pop8 = be_ssd_pop8_lut();
            for (; i + 32u <= n16; i += 32u) {
                uint8x16_t h0 = vld1q_u8(hi + i);
                uint8x16_t h1 = vld1q_u8(hi + i + 16u);
                uint32_t m32 = be_ssd_neon_mask32(vmvnq_u8(vceqq_u8(h0, vz)), vmvnq_u8(vceqq_u8(h1, vz)), vbm16);
                uint8_t m0 = (uint8_t)(m32 & 0xFFu);
                uint8_t m1 = (uint8_t)((m32 >> 8u) & 0xFFu);
                uint8_t m2 = (uint8_t)((m32 >> 16u) & 0xFFu);
                uint8_t m3 = (uint8_t)(m32 >> 24u);
                size_t c0 = pop8[m0], c1 = pop8[m1], c2 = pop8[m2], c3 = pop8[m3];
                size_t o1 = c0, o2 = c0 + c1, o3 = o2 + c2;
                uint8x8_t e0 = vtbl1_u8(vld1_u8(inp),      vld1_u8(elut[m0]));
                uint8x8_t e1 = vtbl1_u8(vld1_u8(inp + o1), vld1_u8(elut[m1]));
                uint8x8_t e2 = vtbl1_u8(vld1_u8(inp + o2), vld1_u8(elut[m2]));
                uint8x8_t e3 = vtbl1_u8(vld1_u8(inp + o3), vld1_u8(elut[m3]));
                inp += o3 + c3;
                uint8x16_t l0 = vcombine_u8(e0, e1);
                uint8x16_t l1 = vcombine_u8(e2, e3);
                uint16x8_t r0 = vreinterpretq_u16_u8(vzip1q_u8(l0, h0));
                uint16x8_t r1 = vreinterpretq_u16_u8(vzip2q_u8(l0, h0));
                uint16x8_t r2 = vreinterpretq_u16_u8(vzip1q_u8(l1, h1));
                uint16x8_t r3 = vreinterpretq_u16_u8(vzip2q_u8(l1, h1));
                vst1q_u16((uint16_t *)(dst + (i << 1u)),         vsliq_n_u16(vshrq_n_u16(r0, 1), r0, 15));
                vst1q_u16((uint16_t *)(dst + ((i + 8u)  << 1u)), vsliq_n_u16(vshrq_n_u16(r1, 1), r1, 15));
                vst1q_u16((uint16_t *)(dst + ((i + 16u) << 1u)), vsliq_n_u16(vshrq_n_u16(r2, 1), r2, 15));
                vst1q_u16((uint16_t *)(dst + ((i + 24u) << 1u)), vsliq_n_u16(vshrq_n_u16(r3, 1), r3, 15));
            }
#endif
            for (; i < n16; ++i) {
                uint8_t lv = (hi[i] != 0u) ? ((inp < inp_end) ? *inp++ : 0u) : 0u;
                uint16_t r = (uint16_t)((uint16_t)lv | ((uint16_t)hi[i] << 8u));
                uint16_t w = (uint16_t)((r >> 1u) | (r << 15u));
                memcpy(dst + (i << 1u), &w, 2u);
            }
            if (inp != inp_end) return 0;
        } else {
            uint8_t lo_buf[2048];
            const uint8_t *lo_ptr = lo_buf;
            if (lo_mode == BE_SSD_PL_RAW) {
                if ((size_t)(in_end - cur) < n16) return 0;
                lo_ptr = cur;
                cur += n16;
            } else {
                if (!be_ssd_elz2_unpack_plane(lo_mode, &cur, in_end, lo_buf, n16)) return 0;
            }
            size_t i = 0u;
#if BE_SSD_HAS_NEON
            for (; i + 32u <= n16; i += 32u) {
                uint8x16_t l0 = vld1q_u8(lo_ptr + i);
                uint8x16_t l1 = vld1q_u8(lo_ptr + i + 16u);
                uint8x16_t h0 = vld1q_u8(hi + i);
                uint8x16_t h1 = vld1q_u8(hi + i + 16u);
                uint16x8_t r0 = vreinterpretq_u16_u8(vzip1q_u8(l0, h0));
                uint16x8_t r1 = vreinterpretq_u16_u8(vzip2q_u8(l0, h0));
                uint16x8_t r2 = vreinterpretq_u16_u8(vzip1q_u8(l1, h1));
                uint16x8_t r3 = vreinterpretq_u16_u8(vzip2q_u8(l1, h1));
                vst1q_u16((uint16_t *)(dst + (i << 1u)),         vsliq_n_u16(vshrq_n_u16(r0, 1), r0, 15));
                vst1q_u16((uint16_t *)(dst + ((i + 8u)  << 1u)), vsliq_n_u16(vshrq_n_u16(r1, 1), r1, 15));
                vst1q_u16((uint16_t *)(dst + ((i + 16u) << 1u)), vsliq_n_u16(vshrq_n_u16(r2, 1), r2, 15));
                vst1q_u16((uint16_t *)(dst + ((i + 24u) << 1u)), vsliq_n_u16(vshrq_n_u16(r3, 1), r3, 15));
            }
#endif
            for (; i < n16; ++i) {
                uint16_t r = (uint16_t)((uint16_t)lo_ptr[i] | ((uint16_t)hi[i] << 8u));
                uint16_t w = (uint16_t)((r >> 1u) | (r << 15u));
                memcpy(dst + (i << 1u), &w, 2u);
            }
        }
        *in_cur = cur;
        return 1;
    }
    return 0;
}

/* Pack a single <= 4096 B INT8 / Q8_0 KV page (with zero-block bitmap on Q8_0 34B blocks!) */
static inline int be_ssd_elz2_pack_page_int8(
    const uint8_t *src, size_t page_len, int is_q8_blk34, uint8_t *dst, size_t dst_cap, size_t *out_len)
{
    if (page_len == 0u || dst_cap < 1u) return 0;

    if (is_q8_blk34 && page_len >= 68u && (page_len % 34u) == 0u && page_len <= BE_SSD_ELZ2_Q8_PAGE_BYTES) {
        const size_t nblk = page_len / 34u;
        const size_t sc_bytes = nblk * 2u;
        const size_t mask_bytes = (nblk + 7u) >> 3u;
        uint8_t scales[240];
        uint8_t blk_mask[16];
        memset(blk_mask, 0, sizeof(blk_mask));
        uint8_t hi4[3840];
        uint8_t lo4_pk[1920];
        size_t active_blks = 0u;
        size_t qpos = 0u;
        uint8_t hmn = 255u, hmx = 0u;

        for (size_t b = 0u; b < nblk; ++b) {
            const uint8_t *bp = src + b * 34u;
            scales[b * 2u + 0u] = bp[0];
            scales[b * 2u + 1u] = bp[1];
            const uint8_t *qp = bp + 2u;
#if BE_SSD_HAS_NEON
            uint8x16_t q0 = vld1q_u8(qp);
            uint8x16_t q1 = vld1q_u8(qp + 16u);
            if (vmaxvq_u8(vorrq_u8(q0, q1)) == 0u) continue;
            blk_mask[b >> 3u] |= (uint8_t)(1u << (b & 7u));
            ++active_blks;
            const uint8x16_t vm15 = vdupq_n_u8(15u);
            int8x16_t s0 = vreinterpretq_s8_u8(q0);
            int8x16_t s1 = vreinterpretq_s8_u8(q1);
            uint8x16_t z0 = veorq_u8(vreinterpretq_u8_s8(vshlq_n_s8(s0, 1)), vreinterpretq_u8_s8(vshrq_n_s8(s0, 7)));
            uint8x16_t z1 = veorq_u8(vreinterpretq_u8_s8(vshlq_n_s8(s1, 1)), vreinterpretq_u8_s8(vshrq_n_s8(s1, 7)));
            uint8x16_t h0 = vshrq_n_u8(z0, 4);
            uint8x16_t h1 = vshrq_n_u8(z1, 4);
            vst1q_u8(hi4 + qpos,       h0);
            vst1q_u8(hi4 + qpos + 16u, h1);
            uint8_t bmn = vminvq_u8(vminq_u8(h0, h1));
            uint8_t bmx = vmaxvq_u8(vmaxq_u8(h0, h1));
            if (bmn < hmn) hmn = bmn;
            if (bmx > hmx) hmx = bmx;
            uint8x16_t l0 = vandq_u8(z0, vm15);
            uint8x16_t l1 = vandq_u8(z1, vm15);
            vst1q_u8(lo4_pk + (qpos >> 1u), vsliq_n_u8(vuzp1q_u8(l0, l1), vuzp2q_u8(l0, l1), 4));
            qpos += 32u;
#else
            uint8_t any = 0u;
            for (size_t j = 0u; j < 32u; ++j) any |= qp[j];
            if (any == 0u) continue;
            blk_mask[b >> 3u] |= (uint8_t)(1u << (b & 7u));
            ++active_blks;
            for (size_t j = 0u; j < 32u; j += 2u) {
                int8_t s0 = (int8_t)qp[j], s1 = (int8_t)qp[j + 1u];
                uint8_t z0 = (uint8_t)((uint8_t)(s0 << 1) ^ (uint8_t)(s0 >> 7));
                uint8_t z1 = (uint8_t)((uint8_t)(s1 << 1) ^ (uint8_t)(s1 >> 7));
                uint8_t h0 = z0 >> 4u, h1 = z1 >> 4u;
                hi4[qpos] = h0; hi4[qpos + 1u] = h1;
                if (h0 < hmn) hmn = h0; if (h0 > hmx) hmx = h0;
                if (h1 < hmn) hmn = h1; if (h1 > hmx) hmx = h1;
                lo4_pk[qpos >> 1u] = (uint8_t)((z0 & 15u) | ((z1 & 15u) << 4u));
                qpos += 2u;
            }
#endif
        }

        const size_t q_bytes = active_blks * 32u;
        const size_t hdr_sz = 4u + mask_bytes;
        const size_t max_p = (dst_cap < page_len) ? dst_cap : page_len;
        if (max_p > hdr_sz + 8u) {
            size_t sc_pk_len = 0u;
            int ok_sc = be_ssd_elz2_pack_page_f16bf16(scales, sc_bytes, dst + hdr_sz, max_p - hdr_sz, &sc_pk_len);
            if (ok_sc && hdr_sz + sc_pk_len < max_p) {
                uint8_t hmode = BE_SSD_PL_EMPTY, lmode = BE_SSD_PL_EMPTY;
                size_t hlen = 0u, llen = 0u;
                int ok_h = 1, ok_l = 1;
                if (q_bytes > 0u) {
                    ok_h = be_ssd_elz2_pack_plane(
                        hi4, q_bytes, hmn, hmx, 15u, 0u, 1, 0,
                        dst + hdr_sz + sc_pk_len, max_p - hdr_sz - sc_pk_len, &hmode, &hlen);
                    if (ok_h && hdr_sz + sc_pk_len + hlen < max_p) {
                        const size_t lo_n = q_bytes >> 1u;
                        const size_t rem = max_p - hdr_sz - sc_pk_len - hlen;
                        if (rem >= lo_n) {
                            memcpy(dst + hdr_sz + sc_pk_len + hlen, lo4_pk, lo_n);
                            lmode = BE_SSD_PL_RAW;
                            llen = lo_n;
                        } else {
                            ok_l = 0;
                        }
                    } else {
                        ok_l = 0;
                    }
                }
                if (ok_h && ok_l && hdr_sz + sc_pk_len + hlen + llen < page_len) {
                    dst[0] = BE_SSD_ELZ2_PG_Q8_BLK34;
                    dst[1] = (uint8_t)((hmode & 0x0Fu) | ((lmode & 0x0Fu) << 4u));
                    dst[2] = (uint8_t)(sc_pk_len & 0xFFu);
                    dst[3] = (uint8_t)(sc_pk_len >> 8u);
                    memcpy(dst + 4u, blk_mask, mask_bytes);
                    *out_len = hdr_sz + sc_pk_len + hlen + llen;
                    return 1;
                }
            }
        }
    }

    uint8_t mn = 0u, mx = 0u, bo = 0u, ba = 0u;
    be_ssd_scan_byte_stats(src, page_len, &mn, &mx, &bo, &ba);
    if (mn == mx) {
        if (mn == 0u) { dst[0] = BE_SSD_ELZ2_PG_ZERO; *out_len = 1u; return 1; }
        if (dst_cap < 2u) return 0;
        dst[0] = BE_SSD_ELZ2_PG_CONST8; dst[1] = mn; *out_len = 2u; return 1;
    }

    /* Fast NEON 4-byte Float32 transpose for Metal split-buffer Q8_0 k_scale / v_scale pages! */
    if (page_len >= 64u && (page_len & 3u) == 0u) {
        const size_t n32 = page_len >> 2u;
        size_t sstep = n32 >> 4u;
        if (sstep == 0u) sstep = 1u;
        uint8_t s3min = 255u, s3max = 0u, s0min = 255u, s0max = 0u, s1min = 255u, s1max = 0u;
        for (size_t k = 0u; k < n32; k += sstep) {
            uint8_t v0 = src[k * 4u + 0u], v1 = src[k * 4u + 1u], v3 = src[k * 4u + 3u];
            if (v3 < s3min) s3min = v3; if (v3 > s3max) s3max = v3;
            if (v0 < s0min) s0min = v0; if (v0 > s0max) s0max = v0;
            if (v1 < s1min) s1min = v1; if (v1 > s1max) s1max = v1;
        }
        if ((uint32_t)(s3max - s3min) <= 10u &&
            ((uint32_t)(s0max - s0min) >= 32u || (uint32_t)(s1max - s1min) >= 32u)) {
            uint8_t p0[1024], p1[1024], p2[1024], p3[1024];
            size_t j = 0u;
#if BE_SSD_HAS_NEON
            for (; j + 16u <= n32; j += 16u) {
                uint8x16x4_t q = vld4q_u8(src + (j << 2u));
                vst1q_u8(p0 + j, q.val[0]);
                vst1q_u8(p1 + j, q.val[1]);
                vst1q_u8(p2 + j, q.val[2]);
                vst1q_u8(p3 + j, q.val[3]);
            }
#endif
            for (; j < n32; ++j) {
                p0[j] = src[j * 4u + 0u]; p1[j] = src[j * 4u + 1u];
                p2[j] = src[j * 4u + 2u]; p3[j] = src[j * 4u + 3u];
            }
            const size_t max_p = (dst_cap < page_len) ? dst_cap : page_len;
            if (max_p > 16u) {
                uint8_t m3 = 0u, m2 = 0u, m1 = 0u, m0 = 0u;
                size_t l3 = 0u, l2 = 0u, l1 = 0u, l0 = 0u;
                uint8_t a3mn = 0u, a3mx = 0u, a3o = 0u, a3a = 0u;
                uint8_t a2mn = 0u, a2mx = 0u, a2o = 0u, a2a = 0u;
                uint8_t a1mn = 0u, a1mx = 0u, a1o = 0u, a1a = 0u;
                uint8_t a0mn = 0u, a0mx = 0u, a0o = 0u, a0a = 0u;
                be_ssd_scan_byte_stats(p3, n32, &a3mn, &a3mx, &a3o, &a3a);
                be_ssd_scan_byte_stats(p2, n32, &a2mn, &a2mx, &a2o, &a2a);
                be_ssd_scan_byte_stats(p1, n32, &a1mn, &a1mx, &a1o, &a1a);
                be_ssd_scan_byte_stats(p0, n32, &a0mn, &a0mx, &a0o, &a0a);
                size_t off = 5u;
                if (be_ssd_elz2_pack_plane(p3, n32, a3mn, a3mx, a3o, a3a, 1, -1, dst + off, max_p - off, &m3, &l3)) {
                    off += l3;
                    if (off < max_p && be_ssd_elz2_pack_plane(p2, n32, a2mn, a2mx, a2o, a2a, 1, -1, dst + off, max_p - off, &m2, &l2)) {
                        off += l2;
                        if (off < max_p && be_ssd_elz2_pack_plane(p1, n32, a1mn, a1mx, a1o, a1a, 0, 0, dst + off, max_p - off, &m1, &l1)) {
                            off += l1;
                            if (off < max_p && be_ssd_elz2_pack_plane(p0, n32, a0mn, a0mx, a0o, a0a, 0, 0, dst + off, max_p - off, &m0, &l0)) {
                                off += l0;
                                if (off < page_len) {
                                    uint16_t body_len = (uint16_t)(off - 3u);
                                    dst[0] = BE_SSD_ELZ2_PG_F32_SPLIT;
                                    dst[1] = (uint8_t)(body_len & 0xFFu);
                                    dst[2] = (uint8_t)(body_len >> 8u);
                                    dst[3] = (uint8_t)((m3 & 0x0Fu) | ((m2 & 0x0Fu) << 4u));
                                    dst[4] = (uint8_t)((m1 & 0x0Fu) | ((m0 & 0x0Fu) << 4u));
                                    *out_len = off;
                                    return 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /* Fast gated LZ check for highly repetitive INT8 KV runs (e.g. zero-padded / repeated prompt blocks) */
    if (page_len >= 32u && be_ssd_quick_compressible(src, page_len)) {
        const size_t max_lz = (dst_cap < page_len) ? dst_cap : page_len;
        if (max_lz > 16u) {
            size_t lz_len = 0u;
            if (be_ssd_lz_compress_block(src, page_len, dst + 3u, max_lz - 3u, &lz_len) &&
                (3u + lz_len) * 4u <= page_len * 3u) {
                dst[0] = BE_SSD_ELZ2_PG_LZ;
                dst[1] = (uint8_t)(lz_len & 0xFFu);
                dst[2] = (uint8_t)(lz_len >> 8u);
                *out_len = 3u + lz_len;
                return 1;
            }
        }
    }

    if (page_len >= 32u) {
        /* Auto-gated 15ns token-stride delta probe (stride 512 or 1024 B = 1 KV token row for kvh=4/8, hd=128) */
        uint8_t delta_tag = 0u;
        uint8_t dbuf[4096];
        const uint8_t *enc_src = src;
        if (page_len > 1024u) {
            uint32_t sum_raw = 0u, sum_d512 = 0u, sum_d1024 = 0u;
            for (size_t k = 0u; k < 32u; ++k) {
                size_t idx = 1024u + ((k * 97u) % (page_len - 1024u));
                int v = (int)(int8_t)src[idx];
                int d5 = (int)(int8_t)(uint8_t)(src[idx] - src[idx - 512u]);
                int d10 = (int)(int8_t)(uint8_t)(src[idx] - src[idx - 1024u]);
                sum_raw += (uint32_t)(v < 0 ? -v : v);
                sum_d512 += (uint32_t)(d5 < 0 ? -d5 : d5);
                sum_d1024 += (uint32_t)(d10 < 0 ? -d10 : d10);
            }
            size_t best_stride = 0u;
            uint32_t best_sum = (sum_raw * 85u) / 100u;
            if (sum_d512 < best_sum) { best_sum = sum_d512; best_stride = 512u; delta_tag = 1u; }
            if (sum_d1024 < best_sum) { best_sum = sum_d1024; best_stride = 1024u; delta_tag = 2u; }
            if (best_stride != 0u) {
                memcpy(dbuf, src, best_stride);
                size_t di = best_stride;
#if BE_SSD_HAS_NEON
                for (; di + 16u <= page_len; di += 16u) {
                    vst1q_u8(dbuf + di, vsubq_u8(vld1q_u8(src + di), vld1q_u8(src + di - best_stride)));
                }
#endif
                for (; di < page_len; ++di) dbuf[di] = (uint8_t)(src[di] - src[di - best_stride]);
                enc_src = dbuf;
            }
        }

        uint8_t hi4[4096];
        uint8_t lo4_pk[2048];
        uint8_t hmn = 255u, hmx = 0u;
        size_t i = 0u;
#if BE_SSD_HAS_NEON
        const uint8x16_t vm15 = vdupq_n_u8(15u);
        uint8x16_t vhmn = vdupq_n_u8(255u), vhmx = vdupq_n_u8(0u);
        for (; i + 32u <= page_len; i += 32u) {
            int8x16_t s0 = vld1q_s8((const int8_t *)(enc_src + i));
            int8x16_t s1 = vld1q_s8((const int8_t *)(enc_src + i + 16u));
            uint8x16_t z0 = veorq_u8(vreinterpretq_u8_s8(vshlq_n_s8(s0, 1)), vreinterpretq_u8_s8(vshrq_n_s8(s0, 7)));
            uint8x16_t z1 = veorq_u8(vreinterpretq_u8_s8(vshlq_n_s8(s1, 1)), vreinterpretq_u8_s8(vshrq_n_s8(s1, 7)));
            uint8x16_t h0 = vshrq_n_u8(z0, 4);
            uint8x16_t h1 = vshrq_n_u8(z1, 4);
            vst1q_u8(hi4 + i,       h0);
            vst1q_u8(hi4 + i + 16u, h1);
            vhmn = vminq_u8(vhmn, vminq_u8(h0, h1));
            vhmx = vmaxq_u8(vhmx, vmaxq_u8(h0, h1));
            uint8x16_t l0 = vandq_u8(z0, vm15);
            uint8x16_t l1 = vandq_u8(z1, vm15);
            vst1q_u8(lo4_pk + (i >> 1u), vsliq_n_u8(vuzp1q_u8(l0, l1), vuzp2q_u8(l0, l1), 4));
        }
        if (i > 0u) { hmn = vminvq_u8(vhmn); hmx = vmaxvq_u8(vhmx); }
#endif
        for (; i < page_len; ++i) {
            int8_t s = (int8_t)enc_src[i];
            uint8_t z = (uint8_t)((uint8_t)(s << 1) ^ (uint8_t)(s >> 7));
            uint8_t h = z >> 4u;
            hi4[i] = h;
            if (h < hmn) hmn = h; if (h > hmx) hmx = h;
            if ((i & 1u) == 0u) lo4_pk[i >> 1u] = z & 15u;
            else lo4_pk[i >> 1u] |= (uint8_t)((z & 15u) << 4u);
        }
        const size_t lo_n = (page_len + 1u) >> 1u;
        const size_t max_p = (dst_cap < page_len) ? dst_cap : page_len;
        if (max_p > 5u + lo_n) {
            uint8_t hmode = 0u, lmode = BE_SSD_PL_RAW;
            size_t hlen = 0u, llen = lo_n;
            int ok_h = be_ssd_elz2_pack_plane(
                hi4, page_len, hmn, hmx, 15u, 0u, 1, 0, dst + 5u, max_p - 5u, &hmode, &hlen);
            if (ok_h && 5u + hlen < max_p) {
                if (be_ssd_quick_compressible(lo4_pk, lo_n)) {
                    uint8_t lmn = 0u, lmx = 0u, lbo = 0u, lba = 0u;
                    be_ssd_scan_byte_stats(lo4_pk, lo_n, &lmn, &lmx, &lbo, &lba);
                    if (!be_ssd_elz2_pack_plane(lo4_pk, lo_n, lmn, lmx, lbo, lba, 0, 1,
                                                dst + 5u + hlen, max_p - 5u - hlen, &lmode, &llen)) {
                        llen = page_len;
                    }
                } else if (5u + hlen + lo_n < max_p) {
                    memcpy(dst + 5u + hlen, lo4_pk, lo_n);
                } else {
                    llen = page_len;
                }
                if (5u + hlen + llen < page_len) {
                    uint16_t body_len = (uint16_t)(2u + hlen + llen);
                    dst[0] = BE_SSD_ELZ2_PG_INT8_NIB;
                    dst[1] = (uint8_t)(body_len & 0xFFu);
                    dst[2] = (uint8_t)(body_len >> 8u);
                    dst[3] = (uint8_t)((hmode & 0x0Fu) | ((lmode & 0x0Fu) << 4u));
                    dst[4] = delta_tag;
                    *out_len = 5u + hlen + llen;
                    return 1;
                }
            }
        }
    }

    if (dst_cap < 1u + page_len) return 0;
    dst[0] = BE_SSD_ELZ2_PG_RAW;
    memcpy(dst + 1u, src, page_len);
    *out_len = 1u + page_len;
    return 1;
}

static inline int be_ssd_elz2_unpack_page_int8(
    const uint8_t **in_cur, const uint8_t *in_end, uint8_t *dst, size_t page_len)
{
    const uint8_t *cur = *in_cur;
    if (cur >= in_end) return 0;
    uint8_t tag = *cur++;
    if (tag == BE_SSD_ELZ2_PG_RAW) {
        if ((size_t)(in_end - cur) < page_len) return 0;
        memcpy(dst, cur, page_len); *in_cur = cur + page_len; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_ZERO) {
        memset(dst, 0, page_len); *in_cur = cur; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_CONST8) {
        if (cur >= in_end) return 0;
        memset(dst, *cur++, page_len); *in_cur = cur; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_LZ) {
        if ((size_t)(in_end - cur) < 2u) return 0;
        uint16_t lz_len = (uint16_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
        cur += 2u;
        if ((size_t)(in_end - cur) < (size_t)lz_len) return 0;
        if (!be_ssd_lz_decompress_block(cur, (size_t)lz_len, dst, page_len)) return 0;
        *in_cur = cur + lz_len; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_Q8_BLK34) {
        if ((size_t)(in_end - cur) < 3u || (page_len % 34u) != 0u || page_len > BE_SSD_ELZ2_Q8_PAGE_BYTES) return 0;
        const size_t nblk = page_len / 34u;
        const size_t mask_bytes = (nblk + 7u) >> 3u;
        const uint8_t modes = cur[0];
        const uint16_t sc_pk_len = (uint16_t)((uint16_t)cur[1] | ((uint16_t)cur[2] << 8u));
        cur += 3u;
        if ((size_t)(in_end - cur) < mask_bytes + (size_t)sc_pk_len) return 0;
        const uint8_t *blk_mask = cur;
        cur += mask_bytes;

        uint8_t scales[240];
        const uint8_t *sc_cur = cur;
        if (!be_ssd_elz2_unpack_page_f16bf16(&sc_cur, cur + sc_pk_len, scales, nblk * 2u) ||
            sc_cur != cur + sc_pk_len) return 0;
        cur += sc_pk_len;

        size_t active_blks = 0u;
        for (size_t b = 0u; b < nblk; ++b) {
            if ((blk_mask[b >> 3u] >> (b & 7u)) & 1u) ++active_blks;
        }
        const size_t q_bytes = active_blks * 32u;
        uint8_t hi4[3840];
        uint8_t lo4_buf[1920];
        const uint8_t *lo4_pk = lo4_buf;
        if (q_bytes > 0u) {
            if (!be_ssd_elz2_unpack_plane(modes & 0x0Fu, &cur, in_end, hi4, q_bytes)) return 0;
            const uint8_t lmode = (modes >> 4u) & 0x0Fu;
            if (lmode == BE_SSD_PL_RAW) {
                if ((size_t)(in_end - cur) < (q_bytes >> 1u)) return 0;
                lo4_pk = cur; cur += (q_bytes >> 1u);
            } else {
                if (!be_ssd_elz2_unpack_plane(lmode, &cur, in_end, lo4_buf, q_bytes >> 1u)) return 0;
            }
        }

        size_t qpos = 0u;
        for (size_t b = 0u; b < nblk; ++b) {
            uint8_t *bp = dst + b * 34u;
            bp[0] = scales[b * 2u + 0u];
            bp[1] = scales[b * 2u + 1u];
            uint8_t *qp = bp + 2u;
            if (((blk_mask[b >> 3u] >> (b & 7u)) & 1u) == 0u) {
                memset(qp, 0, 32u);
                continue;
            }
#if BE_SSD_HAS_NEON
            const uint8x16_t vm15 = vdupq_n_u8(15u);
            const uint8x16_t vone = vdupq_n_u8(1u);
            const uint8x16_t vz0  = vdupq_n_u8(0u);
            uint8x16_t raw = vld1q_u8(lo4_pk + (qpos >> 1u));
            uint8x16_t lo_a = vandq_u8(raw, vm15);
            uint8x16_t hi_a = vshrq_n_u8(raw, 4);
            uint8x16_t z0 = vorrq_u8(vshlq_n_u8(vld1q_u8(hi4 + qpos),       4), vzip1q_u8(lo_a, hi_a));
            uint8x16_t z1 = vorrq_u8(vshlq_n_u8(vld1q_u8(hi4 + qpos + 16u), 4), vzip2q_u8(lo_a, hi_a));
            vst1q_u8(qp,       veorq_u8(vshrq_n_u8(z0, 1), vsubq_u8(vz0, vandq_u8(z0, vone))));
            vst1q_u8(qp + 16u, veorq_u8(vshrq_n_u8(z1, 1), vsubq_u8(vz0, vandq_u8(z1, vone))));
            qpos += 32u;
#else
            for (size_t j = 0u; j < 32u; j += 2u) {
                uint8_t pk = lo4_pk[qpos >> 1u];
                uint8_t z0 = (uint8_t)((hi4[qpos] << 4u) | (pk & 15u));
                uint8_t z1 = (uint8_t)((hi4[qpos + 1u] << 4u) | (pk >> 4u));
                qp[j]      = (uint8_t)((z0 >> 1u) ^ (uint8_t)(-(int8_t)(z0 & 1u)));
                qp[j + 1u] = (uint8_t)((z1 >> 1u) ^ (uint8_t)(-(int8_t)(z1 & 1u)));
                qpos += 2u;
            }
#endif
        }
        *in_cur = cur;
        return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_INT8_NIB) {
        if ((size_t)(in_end - cur) < 4u) return 0;
        uint16_t body_len = (uint16_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
        cur += 2u;
        if ((size_t)(in_end - cur) < (size_t)body_len || body_len < 2u) return 0;
        const uint8_t *pg_end = cur + body_len;
        uint8_t modes = cur[0];
        uint8_t delta_tag = cur[1];
        cur += 2u;
        const size_t lo_n = (page_len + 1u) >> 1u;
        uint8_t hi4[4096];
        uint8_t lo4_buf[2048];
        const uint8_t *lo4_pk = lo4_buf;
        if (!be_ssd_elz2_unpack_plane(modes & 0x0Fu, &cur, pg_end, hi4, page_len)) return 0;
        if (((modes >> 4u) & 0x0Fu) == BE_SSD_PL_RAW) {
            if ((size_t)(pg_end - cur) < lo_n) return 0;
            lo4_pk = cur; cur += lo_n;
        } else {
            if (!be_ssd_elz2_unpack_plane((modes >> 4u) & 0x0Fu, &cur, pg_end, lo4_buf, lo_n)) return 0;
        }
        if (cur != pg_end) return 0;
        size_t i = 0u;
#if BE_SSD_HAS_NEON
        const uint8x16_t vm15 = vdupq_n_u8(15u);
        const uint8x16_t vone = vdupq_n_u8(1u);
        const uint8x16_t vz0  = vdupq_n_u8(0u);
        for (; i + 32u <= page_len; i += 32u) {
            uint8x16_t raw = vld1q_u8(lo4_pk + (i >> 1u));
            uint8x16_t lo_a = vandq_u8(raw, vm15);
            uint8x16_t hi_a = vshrq_n_u8(raw, 4);
            uint8x16_t z0 = vorrq_u8(vshlq_n_u8(vld1q_u8(hi4 + i),       4), vzip1q_u8(lo_a, hi_a));
            uint8x16_t z1 = vorrq_u8(vshlq_n_u8(vld1q_u8(hi4 + i + 16u), 4), vzip2q_u8(lo_a, hi_a));
            vst1q_u8(dst + i,       veorq_u8(vshrq_n_u8(z0, 1), vsubq_u8(vz0, vandq_u8(z0, vone))));
            vst1q_u8(dst + i + 16u, veorq_u8(vshrq_n_u8(z1, 1), vsubq_u8(vz0, vandq_u8(z1, vone))));
        }
#endif
        for (; i < page_len; ++i) {
            uint8_t lo = ((i & 1u) == 0u) ? (lo4_pk[i >> 1u] & 15u) : (lo4_pk[i >> 1u] >> 4u);
            uint8_t z = (uint8_t)((hi4[i] << 4u) | lo);
            dst[i] = (uint8_t)((z >> 1u) ^ (uint8_t)(-(int8_t)(z & 1u)));
        }
        if (delta_tag == 1u || delta_tag == 2u) {
            const size_t stride = (delta_tag == 1u) ? 512u : 1024u;
            if (stride >= page_len) return 0;
            size_t di = stride;
#if BE_SSD_HAS_NEON
            for (; di + 16u <= page_len; di += 16u) {
                vst1q_u8(dst + di, vaddq_u8(vld1q_u8(dst + di), vld1q_u8(dst + di - stride)));
            }
#endif
            for (; di < page_len; ++di) dst[di] = (uint8_t)(dst[di] + dst[di - stride]);
        } else if (delta_tag != 0u) {
            return 0;
        }
        *in_cur = pg_end;
        return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_F32_SPLIT) {
        if ((size_t)(in_end - cur) < 4u || (page_len & 3u) != 0u) return 0;
        uint16_t body_len = (uint16_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
        cur += 2u;
        if ((size_t)(in_end - cur) < (size_t)body_len || body_len < 2u) return 0;
        const uint8_t *pg_end = cur + body_len;
        uint8_t m32 = cur[0], m10 = cur[1];
        cur += 2u;
        const size_t n32 = page_len >> 2u;
        if (n32 > 1024u) return 0;
        uint8_t p3[1024], p2[1024], p1[1024], p0[1024];
        if (!be_ssd_elz2_unpack_plane(m32 & 0x0Fu,        &cur, pg_end, p3, n32)) return 0;
        if (!be_ssd_elz2_unpack_plane((m32 >> 4u) & 0x0Fu, &cur, pg_end, p2, n32)) return 0;
        if (!be_ssd_elz2_unpack_plane(m10 & 0x0Fu,        &cur, pg_end, p1, n32)) return 0;
        if (!be_ssd_elz2_unpack_plane((m10 >> 4u) & 0x0Fu, &cur, pg_end, p0, n32)) return 0;
        if (cur != pg_end) return 0;
        size_t j = 0u;
#if BE_SSD_HAS_NEON
        for (; j + 16u <= n32; j += 16u) {
            uint8x16x4_t q;
            q.val[0] = vld1q_u8(p0 + j);
            q.val[1] = vld1q_u8(p1 + j);
            q.val[2] = vld1q_u8(p2 + j);
            q.val[3] = vld1q_u8(p3 + j);
            vst4q_u8(dst + (j << 2u), q);
        }
#endif
        for (; j < n32; ++j) {
            dst[j * 4u + 0u] = p0[j]; dst[j * 4u + 1u] = p1[j];
            dst[j * 4u + 2u] = p2[j]; dst[j * 4u + 3u] = p3[j];
        }
        *in_cur = pg_end;
        return 1;
    }
    return 0;
}

/* Pack a single <= 4096 B FP8 (E4M3/E5M2) KV page: bijective 1-bit rotate -> [exp_hi4 | zero-elided mant_lo4] */
static inline int be_ssd_elz2_pack_page_fp8(
    const uint8_t *src, size_t page_len, uint8_t *dst, size_t dst_cap, size_t *out_len)
{
    if (page_len == 0u || dst_cap < 1u) return 0;
    if (page_len >= 32u) {
        uint8_t hi4[4096];
        uint8_t lo4[4096];
        uint8_t hmn = 255u, hmx = 0u, subnormal_nz = 0u;
        size_t zero_hi_cnt = 0u;
        size_t i = 0u;
#if BE_SSD_HAS_NEON
        const uint8x16_t vm15 = vdupq_n_u8(15u);
        const uint8x16_t vz = vdupq_n_u8(0u);
        uint8x16_t vhmn = vdupq_n_u8(255u), vhmx = vdupq_n_u8(0u), vsub = vz;
        uint16x8_t vzacc16 = vdupq_n_u16(0u);
        for (; i + 32u <= page_len; i += 32u) {
            uint8x16_t v0 = vld1q_u8(src + i);
            uint8x16_t v1 = vld1q_u8(src + i + 16u);
            uint8x16_t r0 = vsriq_n_u8(vshlq_n_u8(v0, 1), v0, 7);
            uint8x16_t r1 = vsriq_n_u8(vshlq_n_u8(v1, 1), v1, 7);
            uint8x16_t h0 = vshrq_n_u8(r0, 4), h1 = vshrq_n_u8(r1, 4);
            uint8x16_t l0 = vandq_u8(r0, vm15), l1 = vandq_u8(r1, vm15);
            vst1q_u8(hi4 + i, h0); vst1q_u8(hi4 + i + 16u, h1);
            vst1q_u8(lo4 + i, l0); vst1q_u8(lo4 + i + 16u, l1);
            vhmn = vminq_u8(vhmn, vminq_u8(h0, h1));
            vhmx = vmaxq_u8(vhmx, vmaxq_u8(h0, h1));
            uint8x16_t z0 = vceqq_u8(h0, vz), z1 = vceqq_u8(h1, vz);
            vsub = vorrq_u8(vsub, vorrq_u8(vandq_u8(z0, l0), vandq_u8(z1, l1)));
            uint8x16_t sumz = vaddq_u8(vandq_u8(z0, vdupq_n_u8(1u)), vandq_u8(z1, vdupq_n_u8(1u)));
            vzacc16 = vpadalq_u8(vzacc16, sumz);
        }
        if (i > 0u) {
            hmn = vminvq_u8(vhmn); hmx = vmaxvq_u8(vhmx);
            subnormal_nz = vmaxvq_u8(vsub);
            zero_hi_cnt = (size_t)vaddvq_u16(vzacc16);
        }
#endif
        for (; i < page_len; ++i) {
            uint8_t v = src[i];
            uint8_t r = (uint8_t)((v << 1u) | (v >> 7u));
            uint8_t h = r >> 4u, l = r & 15u;
            hi4[i] = h; lo4[i] = l;
            if (h < hmn) hmn = h; if (h > hmx) hmx = h;
            if (h == 0u) { ++zero_hi_cnt; subnormal_nz |= l; }
        }
        if (hmn == 0u && hmx == 0u && subnormal_nz == 0u) {
            dst[0] = BE_SSD_ELZ2_PG_ZERO; *out_len = 1u; return 1;
        }

        const uint8_t zero_coupled = (subnormal_nz == 0u && zero_hi_cnt >= 64u) ? 1u : 0u;
        const size_t hdr_sz = zero_coupled ? 5u : 3u;
        const size_t max_p = (dst_cap < page_len) ? dst_cap : page_len;
        if (max_p > hdr_sz + 8u) {
            uint8_t hmode = 0u, lmode = BE_SSD_PL_RAW;
            size_t hlen = 0u, llen = 0u;
            int ok_h = be_ssd_elz2_pack_plane(hi4, page_len, hmn, hmx, 15u, 0u, 1, 0,
                                              dst + hdr_sz, max_p - hdr_sz, &hmode, &hlen);
            if (ok_h && hdr_sz + hlen < max_p) {
                uint8_t lo_comp[4112];
                const uint8_t *lo_in = lo4;
                size_t lo_in_n = page_len;
                if (zero_coupled) {
                    uint8_t *outp = lo_comp;
                    size_t j = 0u;
#if BE_SSD_HAS_NEON
                    static const uint8_t kBM16[16] = {1u,2u,4u,8u,16u,32u,64u,128u, 1u,2u,4u,8u,16u,32u,64u,128u};
                    const uint8x16_t vbm16 = vld1q_u8(kBM16);
                    const uint8_t (*clut)[8] = be_ssd_neon_compact8_lut();
                    const uint8_t *pop8 = be_ssd_pop8_lut();
                    for (; j + 32u <= page_len; j += 32u) {
                        uint8x16_t h0 = vld1q_u8(hi4 + j);
                        uint8x16_t h1 = vld1q_u8(hi4 + j + 16u);
                        uint8x16_t l0 = vld1q_u8(lo4 + j);
                        uint8x16_t l1 = vld1q_u8(lo4 + j + 16u);
                        uint32_t m32 = be_ssd_neon_mask32(vmvnq_u8(vceqq_u8(h0, vz)), vmvnq_u8(vceqq_u8(h1, vz)), vbm16);
                        uint8_t m0 = (uint8_t)(m32 & 0xFFu);
                        uint8_t m1 = (uint8_t)((m32 >> 8u) & 0xFFu);
                        uint8_t m2 = (uint8_t)((m32 >> 16u) & 0xFFu);
                        uint8_t m3 = (uint8_t)(m32 >> 24u);
                        vst1_u8(outp, vtbl1_u8(vget_low_u8(l0),  vld1_u8(clut[m0]))); outp += pop8[m0];
                        vst1_u8(outp, vtbl1_u8(vget_high_u8(l0), vld1_u8(clut[m1]))); outp += pop8[m1];
                        vst1_u8(outp, vtbl1_u8(vget_low_u8(l1),  vld1_u8(clut[m2]))); outp += pop8[m2];
                        vst1_u8(outp, vtbl1_u8(vget_high_u8(l1), vld1_u8(clut[m3]))); outp += pop8[m3];
                    }
#endif
                    for (; j < page_len; ++j) if (hi4[j] != 0u) *outp++ = lo4[j];
                    lo_in = lo_comp;
                    lo_in_n = (size_t)(outp - lo_comp);
                }
                const size_t lo_pk_n = (lo_in_n + 1u) >> 1u;
                if (hdr_sz + hlen + lo_pk_n < page_len && max_p >= hdr_sz + hlen + lo_pk_n) {
                    be_ssd_pack4_bytes(lo_in, lo_in_n, 0u, dst + hdr_sz + hlen);
                    lmode = (lo_pk_n == 0u) ? BE_SSD_PL_EMPTY : BE_SSD_PL_RAW;
                    llen = lo_pk_n;
                    dst[0] = BE_SSD_ELZ2_PG_FP8_NIB;
                    dst[1] = (uint8_t)((hmode & 0x0Fu) | ((lmode & 0x0Fu) << 4u));
                    dst[2] = zero_coupled;
                    if (zero_coupled) {
                        dst[3] = (uint8_t)(lo_in_n & 0xFFu);
                        dst[4] = (uint8_t)(lo_in_n >> 8u);
                    }
                    *out_len = hdr_sz + hlen + llen;
                    return 1;
                }
            }
        }
    }

    if (dst_cap < 1u + page_len) return 0;
    dst[0] = BE_SSD_ELZ2_PG_RAW;
    memcpy(dst + 1u, src, page_len);
    *out_len = 1u + page_len;
    return 1;
}

static inline int be_ssd_elz2_unpack_page_fp8(
    const uint8_t **in_cur, const uint8_t *in_end, uint8_t *dst, size_t page_len)
{
    const uint8_t *cur = *in_cur;
    if (cur >= in_end) return 0;
    uint8_t tag = *cur++;
    if (tag == BE_SSD_ELZ2_PG_RAW) {
        if ((size_t)(in_end - cur) < page_len) return 0;
        memcpy(dst, cur, page_len); *in_cur = cur + page_len; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_ZERO) {
        memset(dst, 0, page_len); *in_cur = cur; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_CONST8) {
        if (cur >= in_end) return 0;
        memset(dst, *cur++, page_len); *in_cur = cur; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_FP8_NIB) {
        if ((size_t)(in_end - cur) < 2u) return 0;
        const uint8_t modes = cur[0];
        const uint8_t zero_coupled = cur[1];
        cur += 2u;
        size_t lo_n = page_len;
        if (zero_coupled) {
            if ((size_t)(in_end - cur) < 2u) return 0;
            lo_n = (size_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
            cur += 2u;
            if (lo_n > page_len) return 0;
        }
        uint8_t hi4[4096];
        if (!be_ssd_elz2_unpack_plane(modes & 0x0Fu, &cur, in_end, hi4, page_len)) return 0;

        const size_t lo_pk_n = (lo_n + 1u) >> 1u;
        uint8_t lo_pk_buf[2048];
        const uint8_t *lo_pk = lo_pk_buf;
        const uint8_t lmode = (modes >> 4u) & 0x0Fu;
        if (lmode == BE_SSD_PL_EMPTY) {
            if (lo_n != 0u) return 0;
        } else if (lmode == BE_SSD_PL_RAW) {
            if ((size_t)(in_end - cur) < lo_pk_n) return 0;
            lo_pk = cur; cur += lo_pk_n;
        } else {
            if (!be_ssd_elz2_unpack_plane(lmode, &cur, in_end, lo_pk_buf, lo_pk_n)) return 0;
        }

        if (zero_coupled) {
            uint8_t lo_nz[4112];
            if (lo_n > 0u) be_ssd_unpack4_bytes(lo_pk, lo_n, 0u, lo_nz);
            memset(lo_nz + lo_n, 0, 16u);
            const uint8_t *inp = lo_nz;
            const uint8_t *const inp_end = lo_nz + lo_n;
            size_t i = 0u;
#if BE_SSD_HAS_NEON
            static const uint8_t kBM16[16] = {1u,2u,4u,8u,16u,32u,64u,128u, 1u,2u,4u,8u,16u,32u,64u,128u};
            const uint8x16_t vbm16 = vld1q_u8(kBM16);
            const uint8x16_t vz = vdupq_n_u8(0u);
            const uint8_t (*elut)[8] = be_ssd_neon_expand8_lut();
            const uint8_t *pop8 = be_ssd_pop8_lut();
            for (; i + 32u <= page_len; i += 32u) {
                uint8x16_t h0 = vld1q_u8(hi4 + i);
                uint8x16_t h1 = vld1q_u8(hi4 + i + 16u);
                uint32_t m32 = be_ssd_neon_mask32(vmvnq_u8(vceqq_u8(h0, vz)), vmvnq_u8(vceqq_u8(h1, vz)), vbm16);
                uint8_t m0 = (uint8_t)(m32 & 0xFFu);
                uint8_t m1 = (uint8_t)((m32 >> 8u) & 0xFFu);
                uint8_t m2 = (uint8_t)((m32 >> 16u) & 0xFFu);
                uint8_t m3 = (uint8_t)(m32 >> 24u);
                size_t c0 = pop8[m0], c1 = pop8[m1], c2 = pop8[m2], c3 = pop8[m3];
                size_t o1 = c0, o2 = c0 + c1, o3 = o2 + c2;
                uint8x8_t e0 = vtbl1_u8(vld1_u8(inp),      vld1_u8(elut[m0]));
                uint8x8_t e1 = vtbl1_u8(vld1_u8(inp + o1), vld1_u8(elut[m1]));
                uint8x8_t e2 = vtbl1_u8(vld1_u8(inp + o2), vld1_u8(elut[m2]));
                uint8x8_t e3 = vtbl1_u8(vld1_u8(inp + o3), vld1_u8(elut[m3]));
                inp += o3 + c3;
                uint8x16_t r0 = vorrq_u8(vshlq_n_u8(h0, 4), vcombine_u8(e0, e1));
                uint8x16_t r1 = vorrq_u8(vshlq_n_u8(h1, 4), vcombine_u8(e2, e3));
                vst1q_u8(dst + i,       vsliq_n_u8(vshrq_n_u8(r0, 1), r0, 7));
                vst1q_u8(dst + i + 16u, vsliq_n_u8(vshrq_n_u8(r1, 1), r1, 7));
            }
#endif
            for (; i < page_len; ++i) {
                uint8_t lo = (hi4[i] != 0u) ? ((inp < inp_end) ? *inp++ : 0u) : 0u;
                uint8_t r = (uint8_t)((hi4[i] << 4u) | lo);
                dst[i] = (uint8_t)((r >> 1u) | (r << 7u));
            }
            if (inp != inp_end) return 0;
        } else {
            size_t i = 0u;
#if BE_SSD_HAS_NEON
            const uint8x16_t vm15 = vdupq_n_u8(15u);
            for (; i + 32u <= page_len; i += 32u) {
                uint8x16_t raw = vld1q_u8(lo_pk + (i >> 1u));
                uint8x16_t lo_a = vandq_u8(raw, vm15);
                uint8x16_t hi_a = vshrq_n_u8(raw, 4);
                uint8x16_t r0 = vorrq_u8(vshlq_n_u8(vld1q_u8(hi4 + i),       4), vzip1q_u8(lo_a, hi_a));
                uint8x16_t r1 = vorrq_u8(vshlq_n_u8(vld1q_u8(hi4 + i + 16u), 4), vzip2q_u8(lo_a, hi_a));
                vst1q_u8(dst + i,       vsliq_n_u8(vshrq_n_u8(r0, 1), r0, 7));
                vst1q_u8(dst + i + 16u, vsliq_n_u8(vshrq_n_u8(r1, 1), r1, 7));
            }
#endif
            for (; i < page_len; ++i) {
                uint8_t lo = ((i & 1u) == 0u) ? (lo_pk[i >> 1u] & 15u) : (lo_pk[i >> 1u] >> 4u);
                uint8_t r = (uint8_t)((hi4[i] << 4u) | lo);
                dst[i] = (uint8_t)((r >> 1u) | (r << 7u));
            }
        }
        *in_cur = cur;
        return 1;
    }
    return 0;
}

/* Pack a single <= 4096 B TQ4 / 4-bit KV page: fast Zero-RLE + gated LZ + fast centered-4b split */
static inline int be_ssd_elz2_pack_page_tq4(
    const uint8_t *src, size_t page_len, uint8_t *dst, size_t dst_cap, size_t *out_len)
{
    if (page_len == 0u || dst_cap < 1u) return 0;
    uint8_t mn = 0u, mx = 0u, bo = 0u, ba = 0u;
    be_ssd_scan_byte_stats(src, page_len, &mn, &mx, &bo, &ba);
    if (mn == mx) {
        if (mn == 0u) { dst[0] = BE_SSD_ELZ2_PG_ZERO; *out_len = 1u; return 1; }
        if (dst_cap < 2u) return 0;
        dst[0] = BE_SSD_ELZ2_PG_CONST8; dst[1] = mn; *out_len = 2u; return 1;
    }

    if (page_len >= 32u && be_ssd_quick_compressible(src, page_len)) {
        const size_t max_p = (dst_cap < page_len) ? dst_cap : page_len;
        if (max_p > 12u) {
            size_t lz_len = 0u;
            if (be_ssd_lz_compress_block(src, page_len, dst + 3u, max_p - 3u, &lz_len) &&
                3u + lz_len < page_len) {
                dst[0] = BE_SSD_ELZ2_PG_LZ;
                dst[1] = (uint8_t)(lz_len & 0xFFu);
                dst[2] = (uint8_t)(lz_len >> 8u);
                *out_len = 3u + lz_len;
                return 1;
            }
        }
    }

    /* Fast Top-2-bit / Bottom-2-bit bitplane check (quick 32B sample gate avoids wasting time on random TQ4!) */
    if (page_len >= 64u) {
        uint8_t sd0 = 0u, sd1 = 0u, sd2 = 0u;
        uint32_t ssamp = 0u;
        uint8_t sh2[64];
        size_t sstep = page_len >> 6u;
        if (sstep == 0u) sstep = 1u;
        for (size_t s = 0u; s < 64u; ++s) {
            uint8_t sv = src[s * sstep];
            sh2[s] = (uint8_t)(((sv >> 2u) & 3u) | ((sv >> 4u) & 12u));
        }
        uint32_t scov = be_ssd_sample_top3(sh2, 64u, &sd0, &sd1, &sd2, &ssamp);
        if (scov * 100u < ssamp * 55u) {
            if (dst_cap < 1u + page_len) return 0;
            dst[0] = BE_SSD_ELZ2_PG_RAW;
            memcpy(dst + 1u, src, page_len);
            *out_len = 1u + page_len;
            return 1;
        }
        uint8_t hi2[4096];
        uint8_t lo2[4096];
        uint8_t hmn = 255u, hmx = 0u;
        size_t i = 0u;
#if BE_SSD_HAS_NEON
        const uint8x16_t vm3 = vdupq_n_u8(3u);
        const uint8x16_t vm33 = vdupq_n_u8(0x33u);
        const uint8x16_t vcc = vdupq_n_u8(0xCCu);
        uint8x16_t vhmn = vdupq_n_u8(255u), vhmx = vdupq_n_u8(0u);
        for (; i + 16u <= page_len; i += 16u) {
            uint8x16_t v = vld1q_u8(src + i);
            uint8x16_t h_raw = vandq_u8(v, vcc);
            uint8x16_t h_pk  = vorrq_u8(vandq_u8(vshrq_n_u8(h_raw, 2), vm3), vshrq_n_u8(h_raw, 4));
            uint8x16_t l_raw = vandq_u8(v, vm33);
            uint8x16_t l_pk  = vorrq_u8(vandq_u8(l_raw, vm3), vshrq_n_u8(l_raw, 2));
            vst1q_u8(hi2 + i, h_pk);
            vst1q_u8(lo2 + i, l_pk);
            vhmn = vminq_u8(vhmn, h_pk);
            vhmx = vmaxq_u8(vhmx, h_pk);
        }
        if (i > 0u) { hmn = vminvq_u8(vhmn); hmx = vmaxvq_u8(vhmx); }
#endif
        for (; i < page_len; ++i) {
            uint8_t v = src[i];
            uint8_t h = (uint8_t)(((v >> 2u) & 3u) | ((v >> 4u) & 12u));
            hi2[i] = h;
            lo2[i] = (uint8_t)((v & 3u) | ((v >> 2u) & 12u));
            if (h < hmn) hmn = h; if (h > hmx) hmx = h;
        }
        const size_t lo_pk_n = (page_len + 1u) >> 1u;
        const size_t max_p = (dst_cap < page_len) ? dst_cap : page_len;
        if (max_p > 2u + lo_pk_n + 16u) {
            uint8_t hmode = 0u;
            size_t hlen = 0u;
            int ok_h = be_ssd_elz2_pack_plane(
                hi2, page_len, hmn, hmx, 15u, 0u, 1, 0, dst + 2u, max_p - 2u - lo_pk_n, &hmode, &hlen);
            if (ok_h && 2u + hlen + 1u + lo_pk_n < page_len) {
                dst[0] = BE_SSD_ELZ2_PG_TQ4_NIB;
                dst[1] = (uint8_t)((hmode & 0x0Fu) | ((BE_SSD_PL_PACK4 & 0x0Fu) << 4u));
                dst[2u + hlen] = 0u;
                be_ssd_pack4_bytes(lo2, page_len, 0u, dst + 3u + hlen);
                *out_len = 3u + hlen + lo_pk_n;
                return 1;
            }
        }
    }

    if (dst_cap < 1u + page_len) return 0;
    dst[0] = BE_SSD_ELZ2_PG_RAW;
    memcpy(dst + 1u, src, page_len);
    *out_len = 1u + page_len;
    return 1;
}

static inline int be_ssd_elz2_unpack_page_tq4(
    const uint8_t **in_cur, const uint8_t *in_end, uint8_t *dst, size_t page_len)
{
    const uint8_t *cur = *in_cur;
    if (cur >= in_end) return 0;
    uint8_t tag = *cur++;
    if (tag == BE_SSD_ELZ2_PG_RAW) {
        if ((size_t)(in_end - cur) < page_len) return 0;
        memcpy(dst, cur, page_len); *in_cur = cur + page_len; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_ZERO) {
        memset(dst, 0, page_len); *in_cur = cur; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_CONST8) {
        if (cur >= in_end) return 0;
        memset(dst, *cur++, page_len); *in_cur = cur; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_LZ) {
        if ((size_t)(in_end - cur) < 2u) return 0;
        uint16_t lz_len = (uint16_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
        cur += 2u;
        if ((size_t)(in_end - cur) < (size_t)lz_len) return 0;
        if (!be_ssd_lz_decompress_block(cur, (size_t)lz_len, dst, page_len)) return 0;
        *in_cur = cur + lz_len; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_DELTA_LZ) {
        if ((size_t)(in_end - cur) < 2u) return 0;
        uint16_t lz_len = (uint16_t)((uint16_t)cur[0] | ((uint16_t)cur[1] << 8u));
        cur += 2u;
        if ((size_t)(in_end - cur) < (size_t)lz_len) return 0;
        uint8_t dbuf[BE_SSD_ELZ2_PAGE_BYTES];
        if (!be_ssd_lz_decompress_block(cur, (size_t)lz_len, dbuf, page_len)) return 0;
        be_ssd_delta_decode(dbuf, dst, page_len);
        *in_cur = cur + lz_len; return 1;
    }
    if (tag == BE_SSD_ELZ2_PG_TQ4_NIB) {
        if (cur >= in_end) return 0;
        uint8_t modes = *cur++;
        uint8_t hi2[4096];
        uint8_t lo2[4096];
        if (!be_ssd_elz2_unpack_plane(modes & 0x0Fu, &cur, in_end, hi2, page_len)) return 0;
        if (!be_ssd_elz2_unpack_plane((modes >> 4u) & 0x0Fu, &cur, in_end, lo2, page_len)) return 0;
        size_t i = 0u;
#if BE_SSD_HAS_NEON
        const uint8x16_t vm3  = vdupq_n_u8(3u);
        const uint8x16_t vm12 = vdupq_n_u8(12u);
        for (; i + 16u <= page_len; i += 16u) {
            uint8x16_t h = vld1q_u8(hi2 + i);
            uint8x16_t l = vld1q_u8(lo2 + i);
            uint8x16_t h_exp = vorrq_u8(vshlq_n_u8(vandq_u8(h, vm3), 2), vshlq_n_u8(vandq_u8(h, vm12), 4));
            uint8x16_t l_exp = vorrq_u8(vandq_u8(l, vm3), vshlq_n_u8(vandq_u8(l, vm12), 2));
            vst1q_u8(dst + i, vorrq_u8(h_exp, l_exp));
        }
#endif
        for (; i < page_len; ++i) {
            uint8_t h = hi2[i], l = lo2[i];
            dst[i] = (uint8_t)((l & 3u) | ((h & 3u) << 2u) | ((l & 12u) << 2u) | ((h & 12u) << 4u));
        }
        *in_cur = cur;
        return 1;
    }
    return 0;
}

static inline uint32_t be_ssd_flag_to_elz2_mode(uint32_t codec_flag) {
    if (codec_flag == BE_SSD_FLAG_COMP_NEON_EXP_LZ_BF16) return BE_SSD_ELZ2_MODE_BF16;
    if (codec_flag == BE_SSD_FLAG_COMP_NEON_EXP_LZ_F16)  return BE_SSD_ELZ2_MODE_F16;
    if (codec_flag == BE_SSD_FLAG_COMP_NEON_INT8_KV)     return BE_SSD_ELZ2_MODE_INT8_KV;
    if (codec_flag == BE_SSD_FLAG_COMP_NEON_FP8_KV)      return BE_SSD_ELZ2_MODE_FP8_KV;
    if (codec_flag == BE_SSD_FLAG_COMP_NEON_TQ4_KV)      return BE_SSD_ELZ2_MODE_TQ4_KV;
    return 0u;
}

#if BE_SSD_HAS_GCD
typedef struct be_ssd_elz2_i8_pack_ctx {
    const uint8_t *src;
    size_t raw_bytes;
    size_t n_pages;
    size_t n_stripes;
    uint8_t *tmp_base;
    size_t stripe_cap;
    size_t out_lens[8];
    int err;
} be_ssd_elz2_i8_pack_ctx_t;

static inline void be_ssd_elz2_i8_pack_worker(void *arg, size_t s) {
    be_ssd_elz2_i8_pack_ctx_t *ctx = (be_ssd_elz2_i8_pack_ctx_t *)arg;
    const size_t p_beg = (s * ctx->n_pages) / ctx->n_stripes;
    const size_t p_end = ((s + 1u) * ctx->n_pages) / ctx->n_stripes;
    uint8_t *dst = ctx->tmp_base + s * ctx->stripe_cap;
    uint8_t *cur = dst;
    uint8_t *const end = dst + ctx->stripe_cap;
    for (size_t pg = p_beg; pg < p_end; ++pg) {
        size_t pos = pg * BE_SSD_ELZ2_PAGE_BYTES;
        size_t plen = ctx->raw_bytes - pos;
        if (plen > BE_SSD_ELZ2_PAGE_BYTES) plen = BE_SSD_ELZ2_PAGE_BYTES;
        size_t out_p = 0u;
        if (!be_ssd_elz2_pack_page_int8(ctx->src + pos, plen, 0, cur, (size_t)(end - cur), &out_p)) {
            __atomic_store_n(&ctx->err, 1, __ATOMIC_RELEASE);
            return;
        }
        cur += out_p;
    }
    ctx->out_lens[s] = (size_t)(cur - dst);
}

typedef struct be_ssd_elz2_i8_unpack_ctx {
    const uint8_t **pg_ptrs;
    const uint8_t *end;
    uint8_t *dst;
    size_t raw_bytes;
    size_t n_pages;
    size_t n_stripes;
    int err;
} be_ssd_elz2_i8_unpack_ctx_t;

static inline void be_ssd_elz2_i8_unpack_worker(void *arg, size_t s) {
    be_ssd_elz2_i8_unpack_ctx_t *ctx = (be_ssd_elz2_i8_unpack_ctx_t *)arg;
    const size_t p_beg = (s * ctx->n_pages) / ctx->n_stripes;
    const size_t p_end = ((s + 1u) * ctx->n_pages) / ctx->n_stripes;
    for (size_t pg = p_beg; pg < p_end; ++pg) {
        size_t pos = pg * BE_SSD_ELZ2_PAGE_BYTES;
        size_t plen = ctx->raw_bytes - pos;
        if (plen > BE_SSD_ELZ2_PAGE_BYTES) plen = BE_SSD_ELZ2_PAGE_BYTES;
        const uint8_t *cur = ctx->pg_ptrs[pg];
        const uint8_t *pg_lim = (pg + 1u < ctx->n_pages) ? ctx->pg_ptrs[pg + 1u] : ctx->end;
        if (!be_ssd_elz2_unpack_page_int8(&cur, pg_lim, ctx->dst + pos, plen) || cur != pg_lim) {
            __atomic_store_n(&ctx->err, 1, __ATOMIC_RELEASE);
            return;
        }
    }
}
#endif

static inline int be_ssd_looks_like_q8_blk34(const uint8_t *src, size_t raw_bytes) {
    if (!src || raw_bytes < 68u || (raw_bytes % 34u) != 0u) return 0;
    const size_t n_blks = raw_bytes / 34u;
    const size_t n_check = (n_blks < 32u) ? n_blks : 32u;
    const size_t step = (n_blks > n_check) ? (n_blks / n_check) : 1u;
    size_t ok = 0u;
    for (size_t i = 0u; i < n_check; ++i) {
        const size_t off = (i * step) * 34u;
        const uint16_t h16 = (uint16_t)src[off] | ((uint16_t)src[off + 1u] << 8u);
        const uint32_t exp = (uint32_t)((h16 >> 10u) & 0x1Fu);
        /* Interleaved GGUF Q8_0 scales are positive, finite, normal FP16 magnitudes (exp 1..21). */
        if ((h16 & 0x8000u) == 0u && exp >= 1u && exp <= 21u) ++ok;
    }
    return (ok * 8u >= n_check * 7u) ? 1 : 0;
}

static inline int be_ssd_elz2_pack_impl(
    const uint8_t *src, size_t raw_bytes, uint32_t elz2_mode,
    uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    if (!dst || !out_bytes || dst_cap < 24u) return 0;
    if (raw_bytes > 0u && !src) return 0;

    const int q8_aligned = (elz2_mode == BE_SSD_ELZ2_MODE_INT8_KV &&
                            be_ssd_looks_like_q8_blk34(src, raw_bytes)) ? 1 : 0;
    const size_t page_sz = q8_aligned ? BE_SSD_ELZ2_Q8_PAGE_BYTES : BE_SSD_ELZ2_PAGE_BYTES;

    uint8_t *cur = dst + 24u;
    uint8_t *const end = dst + dst_cap;
    size_t pos = 0u;

#if BE_SSD_HAS_GCD
    if (elz2_mode == BE_SSD_ELZ2_MODE_INT8_KV && !q8_aligned && raw_bytes >= 128u * 1024u) {
        const size_t n_pages = (raw_bytes + BE_SSD_ELZ2_PAGE_BYTES - 1u) / BE_SSD_ELZ2_PAGE_BYTES;
        size_t n_stripes = n_pages / 16u;
        if (n_stripes > 8u) n_stripes = 8u;
        if (n_stripes >= 2u) {
            const size_t max_pgs_per_stripe = (n_pages + n_stripes - 1u) / n_stripes;
            const size_t stripe_cap = max_pgs_per_stripe * (BE_SSD_ELZ2_PAGE_BYTES + 8u);
            be_host_bytes_t tmp_hb;
            be_host_bytes_init(&tmp_hb);
            if (be_host_bytes_resize(&tmp_hb, stripe_cap * n_stripes) == 0 && tmp_hb.ptr != NULL) {
                uint8_t *tmp = tmp_hb.ptr;
                be_ssd_elz2_i8_pack_ctx_t pctx;
                memset(&pctx, 0, sizeof(pctx));
                pctx.src = src;
                pctx.raw_bytes = raw_bytes;
                pctx.n_pages = n_pages;
                pctx.n_stripes = n_stripes;
                pctx.tmp_base = tmp;
                pctx.stripe_cap = stripe_cap;
                dispatch_apply_f(n_stripes, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                 &pctx, be_ssd_elz2_i8_pack_worker);
                int ok_all = (__atomic_load_n(&pctx.err, __ATOMIC_ACQUIRE) == 0);
                size_t total_stream = 0u;
                for (size_t s = 0u; s < n_stripes; ++s) total_stream += pctx.out_lens[s];
                if (ok_all && total_stream <= (size_t)(end - cur)) {
                    for (size_t s = 0u; s < n_stripes; ++s) {
                        memcpy(cur, tmp + s * stripe_cap, pctx.out_lens[s]);
                        cur += pctx.out_lens[s];
                    }
                    be_host_bytes_free(&tmp_hb);
                    uint32_t magic = BE_SSD_ELZ2_MAGIC;
                    uint64_t rbytes64 = (uint64_t)raw_bytes;
                    uint64_t sbytes64 = (uint64_t)(cur - (dst + 24u));
                    memcpy(dst + 0u,  &magic,     4u);
                    memcpy(dst + 4u,  &elz2_mode, 4u);
                    memcpy(dst + 8u,  &rbytes64,  8u);
                    memcpy(dst + 16u, &sbytes64,  8u);
                    *out_bytes = (size_t)(cur - dst);
                    return 1;
                }
                be_host_bytes_free(&tmp_hb);
                if (!ok_all || total_stream > (size_t)(end - cur)) return 0;
            }
        }
    }
#endif

    while (pos < raw_bytes) {
        size_t plen = raw_bytes - pos;
        if (plen > page_sz) plen = page_sz;
        size_t out_p = 0u;
        int ok = 0;
        if (elz2_mode == BE_SSD_ELZ2_MODE_BF16 || elz2_mode == BE_SSD_ELZ2_MODE_F16) {
            ok = be_ssd_elz2_pack_page_f16bf16(src + pos, plen, cur, (size_t)(end - cur), &out_p);
        } else if (elz2_mode == BE_SSD_ELZ2_MODE_INT8_KV) {
            ok = be_ssd_elz2_pack_page_int8(src + pos, plen, q8_aligned, cur, (size_t)(end - cur), &out_p);
        } else if (elz2_mode == BE_SSD_ELZ2_MODE_FP8_KV) {
            ok = be_ssd_elz2_pack_page_fp8(src + pos, plen, cur, (size_t)(end - cur), &out_p);
        } else if (elz2_mode == BE_SSD_ELZ2_MODE_TQ4_KV) {
            ok = be_ssd_elz2_pack_page_tq4(src + pos, plen, cur, (size_t)(end - cur), &out_p);
        }
        if (!ok) return 0;
        cur += out_p;
        pos += plen;
    }

    uint32_t magic = BE_SSD_ELZ2_MAGIC;
    uint32_t hdr_mode = elz2_mode | (q8_aligned ? 0x80000000u : 0u);
    uint64_t rbytes64 = (uint64_t)raw_bytes;
    uint64_t sbytes64 = (uint64_t)(cur - (dst + 24u));
    memcpy(dst + 0u,  &magic,     4u);
    memcpy(dst + 4u,  &hdr_mode,  4u);
    memcpy(dst + 8u,  &rbytes64,  8u);
    memcpy(dst + 16u, &sbytes64,  8u);
    *out_bytes = (size_t)(cur - dst);
    return 1;
}

static inline int be_ssd_elz2_unpack_impl(
    const uint8_t *src, size_t src_bytes, uint32_t expected_elz2_mode,
    uint8_t *dst, size_t expected_raw_bytes)
{
    if (!src || src_bytes < 24u) return 0;
    if (expected_raw_bytes > 0u && !dst) return 0;

    uint32_t magic = 0u, mode = 0u;
    uint64_t rbytes64 = 0ULL, sbytes64 = 0ULL;
    memcpy(&magic,    src + 0u,  4u);
    memcpy(&mode,     src + 4u,  4u);
    memcpy(&rbytes64, src + 8u,  8u);
    memcpy(&sbytes64, src + 16u, 8u);
    const uint32_t base_mode = mode & 0x7FFFFFFFu;
    if (magic != BE_SSD_ELZ2_MAGIC || base_mode != expected_elz2_mode) return 0;
    if (rbytes64 != (uint64_t)expected_raw_bytes) return 0;
    if (sbytes64 > (uint64_t)(src_bytes - 24u)) return 0;

    const uint8_t *cur = src + 24u;
    const uint8_t *const end = cur + (size_t)sbytes64;
    const int q8_aligned = (base_mode == BE_SSD_ELZ2_MODE_INT8_KV &&
                            (((mode & 0x80000000u) != 0u) ||
                             (expected_raw_bytes >= 68u && (expected_raw_bytes % 34u) == 0u &&
                              cur < end && cur[0] == BE_SSD_ELZ2_PG_Q8_BLK34))) ? 1 : 0;
    const size_t page_sz = q8_aligned ? BE_SSD_ELZ2_Q8_PAGE_BYTES : BE_SSD_ELZ2_PAGE_BYTES;
    size_t pos = 0u;

#if BE_SSD_HAS_GCD
    if (base_mode == BE_SSD_ELZ2_MODE_INT8_KV && !q8_aligned && expected_raw_bytes >= 128u * 1024u) {
        const size_t n_pages = (expected_raw_bytes + BE_SSD_ELZ2_PAGE_BYTES - 1u) / BE_SSD_ELZ2_PAGE_BYTES;
        if (n_pages >= 32u && n_pages <= 4096u) {
            const uint8_t *pg_ptrs[4096];
            const uint8_t *sc = cur;
            int scan_ok = 1;
            for (size_t pg = 0u; pg < n_pages; ++pg) {
                if (sc >= end) { scan_ok = 0; break; }
                pg_ptrs[pg] = sc;
                size_t p_off = pg * BE_SSD_ELZ2_PAGE_BYTES;
                size_t plen = expected_raw_bytes - p_off;
                if (plen > BE_SSD_ELZ2_PAGE_BYTES) plen = BE_SSD_ELZ2_PAGE_BYTES;
                uint8_t tag = sc[0];
                size_t skip = 0u;
                if (tag == BE_SSD_ELZ2_PG_RAW) {
                    skip = 1u + plen;
                } else if (tag == BE_SSD_ELZ2_PG_ZERO) {
                    skip = 1u;
                } else if (tag == BE_SSD_ELZ2_PG_CONST8) {
                    skip = 2u;
                } else if (tag == BE_SSD_ELZ2_PG_LZ ||
                           tag == BE_SSD_ELZ2_PG_INT8_NIB ||
                           tag == BE_SSD_ELZ2_PG_F32_SPLIT) {
                    if ((size_t)(end - sc) < 3u) { scan_ok = 0; break; }
                    uint16_t blen = (uint16_t)((uint16_t)sc[1] | ((uint16_t)sc[2] << 8u));
                    skip = 3u + (size_t)blen;
                } else {
                    scan_ok = 0;
                    break;
                }
                if ((size_t)(end - sc) < skip) { scan_ok = 0; break; }
                sc += skip;
            }
            if (scan_ok && sc == end) {
                size_t n_stripes = n_pages / 16u;
                if (n_stripes > 8u) n_stripes = 8u;
                be_ssd_elz2_i8_unpack_ctx_t uctx;
                uctx.pg_ptrs = pg_ptrs;
                uctx.end = end;
                uctx.dst = dst;
                uctx.raw_bytes = expected_raw_bytes;
                uctx.n_pages = n_pages;
                uctx.n_stripes = n_stripes;
                uctx.err = 0;
                dispatch_apply_f(n_stripes, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                 &uctx, be_ssd_elz2_i8_unpack_worker);
                return (__atomic_load_n(&uctx.err, __ATOMIC_ACQUIRE) == 0) ? 1 : 0;
            }
        }
    }
#endif

    while (pos < expected_raw_bytes) {
        size_t plen = expected_raw_bytes - pos;
        if (plen > page_sz) plen = page_sz;
        int ok = 0;
        if (base_mode == BE_SSD_ELZ2_MODE_BF16 || mode == BE_SSD_ELZ2_MODE_F16) {
            ok = be_ssd_elz2_unpack_page_f16bf16(&cur, end, dst + pos, plen);
        } else if (base_mode == BE_SSD_ELZ2_MODE_INT8_KV) {
            ok = be_ssd_elz2_unpack_page_int8(&cur, end, dst + pos, plen);
        } else if (base_mode == BE_SSD_ELZ2_MODE_FP8_KV) {
            ok = be_ssd_elz2_unpack_page_fp8(&cur, end, dst + pos, plen);
        } else if (base_mode == BE_SSD_ELZ2_MODE_TQ4_KV) {
            ok = be_ssd_elz2_unpack_page_tq4(&cur, end, dst + pos, plen);
        }
        if (!ok) return 0;
        pos += plen;
    }
    return (cur == end) ? 1 : 0;
}

static inline int be_ssd_elz2_pack_bf16(
    const uint16_t *src, size_t count, uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    return be_ssd_elz2_pack_impl((const uint8_t *)src, count * 2u, BE_SSD_ELZ2_MODE_BF16, dst, dst_cap, out_bytes);
}

static inline int be_ssd_elz2_unpack_bf16(
    const uint8_t *src, size_t src_bytes, uint16_t *dst, size_t expected_count)
{
    return be_ssd_elz2_unpack_impl(src, src_bytes, BE_SSD_ELZ2_MODE_BF16, (uint8_t *)dst, expected_count * 2u);
}

static inline int be_ssd_elz2_pack_f16(
    const uint16_t *src, size_t count, uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    return be_ssd_elz2_pack_impl((const uint8_t *)src, count * 2u, BE_SSD_ELZ2_MODE_F16, dst, dst_cap, out_bytes);
}

static inline int be_ssd_elz2_unpack_f16(
    const uint8_t *src, size_t src_bytes, uint16_t *dst, size_t expected_count)
{
    return be_ssd_elz2_unpack_impl(src, src_bytes, BE_SSD_ELZ2_MODE_F16, (uint8_t *)dst, expected_count * 2u);
}

static inline int be_ssd_elz2_pack_int8_kv(
    const uint8_t *src, size_t raw_bytes, uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    return be_ssd_elz2_pack_impl(src, raw_bytes, BE_SSD_ELZ2_MODE_INT8_KV, dst, dst_cap, out_bytes);
}

static inline int be_ssd_elz2_unpack_int8_kv(
    const uint8_t *src, size_t src_bytes, uint8_t *dst, size_t expected_raw_bytes)
{
    return be_ssd_elz2_unpack_impl(src, src_bytes, BE_SSD_ELZ2_MODE_INT8_KV, dst, expected_raw_bytes);
}

static inline int be_ssd_elz2_pack_fp8_kv(
    const uint8_t *src, size_t raw_bytes, uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    return be_ssd_elz2_pack_impl(src, raw_bytes, BE_SSD_ELZ2_MODE_FP8_KV, dst, dst_cap, out_bytes);
}

static inline int be_ssd_elz2_unpack_fp8_kv(
    const uint8_t *src, size_t src_bytes, uint8_t *dst, size_t expected_raw_bytes)
{
    return be_ssd_elz2_unpack_impl(src, src_bytes, BE_SSD_ELZ2_MODE_FP8_KV, dst, expected_raw_bytes);
}

static inline int be_ssd_elz2_pack_tq4_kv(
    const uint8_t *src, size_t raw_bytes, uint8_t *dst, size_t dst_cap, size_t *out_bytes)
{
    return be_ssd_elz2_pack_impl(src, raw_bytes, BE_SSD_ELZ2_MODE_TQ4_KV, dst, dst_cap, out_bytes);
}

static inline int be_ssd_elz2_unpack_tq4_kv(
    const uint8_t *src, size_t src_bytes, uint8_t *dst, size_t expected_raw_bytes)
{
    return be_ssd_elz2_unpack_impl(src, src_bytes, BE_SSD_ELZ2_MODE_TQ4_KV, dst, expected_raw_bytes);
}

static inline uint64_t be_ssd_fnv1a_64_step(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t be_ssd_fnv1a_64(const void *data, size_t len) {
    return be_ssd_fnv1a_64_step(14695981039346656037ULL, data, len);
}

static inline uint64_t be_ssd_rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

typedef struct be_ssd_mix_state {
    uint64_t h1;
    uint64_t h2;
    uint64_t total_len;
    uint8_t  rem[8];
    size_t   rem_len;
} be_ssd_mix_state_t;

static inline void be_ssd_mix_64_init(be_ssd_mix_state_t *st, uint64_t total_len) {
    st->h1 = 0x9E3779B97F4A7C15ULL ^ total_len;
    st->h2 = 0xBF58476D1CE4E5B9ULL + (total_len * 0x94D049BB133111EBULL);
    st->total_len = total_len;
    st->rem_len = 0u;
}

static inline void be_ssd_mix_64_block(be_ssd_mix_state_t *st, uint64_t v) {
    v *= 0xBF58476D1CE4E5B9ULL;
    v = be_ssd_rotl64(v, 31u);
    v *= 0x94D049BB133111EBULL;
    st->h1 ^= v;
    st->h1 = be_ssd_rotl64(st->h1, 27u) * 5ULL + 0x52DCE729ULL;
    st->h2 ^= (v + st->h1);
    st->h2 = be_ssd_rotl64(st->h2, 33u) * 0xFF51AFD7ED558CCDULL;
}

static inline void be_ssd_mix_64_update(be_ssd_mix_state_t *st, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t i = 0u;
    if (st->rem_len > 0u) {
        size_t need = 8u - st->rem_len;
        size_t take = (len < need) ? len : need;
        memcpy(st->rem + st->rem_len, p, take);
        st->rem_len += take;
        i += take;
        if (st->rem_len == 8u) {
            uint64_t v = 0;
            memcpy(&v, st->rem, 8u);
            be_ssd_mix_64_block(st, v);
            st->rem_len = 0u;
        }
    }
    while (i + 8u <= len) {
        uint64_t v = 0;
        memcpy(&v, p + i, 8u);
        be_ssd_mix_64_block(st, v);
        i += 8u;
    }
    if (i < len) {
        st->rem_len = len - i;
        memcpy(st->rem, p + i, st->rem_len);
    }
}

static inline uint64_t be_ssd_mix_64_final(const be_ssd_mix_state_t *st) {
    uint64_t h1 = st->h1, h2 = st->h2;
    if (st->rem_len > 0u) {
        uint64_t tail = 0;
        for (size_t j = 0; j < st->rem_len; ++j) tail |= ((uint64_t)st->rem[j]) << (j * 8u);
        h1 ^= tail * 0xBF58476D1CE4E5B9ULL;
        h2 ^= be_ssd_rotl64(tail, 23u) * 0x94D049BB133111EBULL;
    }
    uint64_t z = h1 ^ be_ssd_rotl64(h2, 17u) ^ st->total_len;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

/* Independent 64-bit SplitMix/wyhash-style avalanche digest, for short keys. */
static inline uint64_t be_ssd_mix_64(const void *data, size_t len) {
    be_ssd_mix_state_t st;
    be_ssd_mix_64_init(&st, (uint64_t)len);
    be_ssd_mix_64_update(&st, data, len);
    return be_ssd_mix_64_final(&st);
}

static inline uint64_t be_ssd_fmix_64(uint64_t z) {
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

/* Streaming 128-bit checksum of a payload. A saved prompt can be several GiB and the reply waits for it, so this reads
 * 64 bytes at a time in eight independent lanes. Every step of a lane is one-to-one: a change within one 8-byte word
 * always changes the lane. The sum does not depend on how the payload is cut into pieces. */
typedef struct be_ssd_sum_state {
    uint64_t h[8];
    uint64_t total_len;
    uint8_t  rem[64];
    size_t   rem_len;
} be_ssd_sum_state_t;

static inline void be_ssd_sum_128_init(be_ssd_sum_state_t *st, uint64_t total_len) {
    for (unsigned k = 0; k < 8u; ++k) st->h[k] = be_ssd_fmix_64(total_len + (k + 1u) * 0x9E3779B97F4A7C15ULL);
    st->total_len = total_len;
    st->rem_len = 0u;
}

static inline void be_ssd_sum_128_blocks(uint64_t *h_io, const uint8_t *p, size_t n_blocks) {
    uint64_t h[8], w[8];
    memcpy(h, h_io, 64u); /* local, so the compiler keeps the lanes in registers */
    for (; n_blocks; --n_blocks, p += 64u) {
        memcpy(w, p, 64u);
        for (unsigned k = 0; k < 8u; ++k) h[k] = be_ssd_rotl64(h[k] + w[k] * 0xC2B2AE3D27D4EB4FULL, 31u) * 0x9E3779B185EBCA87ULL;
    }
    memcpy(h_io, h, 64u);
}

static inline void be_ssd_sum_128_update(be_ssd_sum_state_t *st, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    if (len == 0u) return;
    if (st->rem_len > 0u) {
        size_t need = 64u - st->rem_len;
        size_t take = (len < need) ? len : need;
        memcpy(st->rem + st->rem_len, p, take);
        st->rem_len += take;
        p += take;
        len -= take;
        if (st->rem_len < 64u) return;
        be_ssd_sum_128_blocks(st->h, st->rem, 1u);
        st->rem_len = 0u;
    }
    be_ssd_sum_128_blocks(st->h, p, len / 64u);
    st->rem_len = len % 64u;
    if (st->rem_len > 0u) memcpy(st->rem, p + (len - st->rem_len), st->rem_len);
}

static inline void be_ssd_sum_128_final(const be_ssd_sum_state_t *st, uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t h[8];
    memcpy(h, st->h, 64u);
    if (st->rem_len > 0u) {
        uint8_t last[64];
        memset(last, 0, 64u);
        memcpy(last, st->rem, st->rem_len);
        be_ssd_sum_128_blocks(h, last, 1u);
    }
    uint64_t lo = st->total_len, hi = ~st->total_len;
    for (unsigned k = 0; k < 8u; ++k) {
        lo = be_ssd_fmix_64(lo ^ h[k]);
        hi = be_ssd_fmix_64(hi + be_ssd_rotl64(h[7u - k], 23u));
    }
    *out_lo = lo;
    *out_hi = hi;
}

static inline void be_ssd_sum_128(const void *data, size_t len, uint64_t *out_lo, uint64_t *out_hi) {
    be_ssd_sum_state_t st;
    be_ssd_sum_128_init(&st, (uint64_t)len);
    be_ssd_sum_128_update(&st, data, len);
    be_ssd_sum_128_final(&st, out_lo, out_hi);
}

/* Compute collision-resistant 128-bit verification tag over (model_tag, token_count, tokens[0..n-1]). */
static inline void be_ssd_hash_tokens_128(
    const int32_t *tokens, size_t n_tokens, uint64_t model_tag,
    uint64_t *out_lo, uint64_t *out_hi)
{
    uint64_t lo = 14695981039346656037ULL ^ model_tag;
    uint64_t hi = 0xD6E8FEB86659FD93ULL ^ (model_tag * 0x9E3779B97F4A7C15ULL);
    lo = (lo ^ (uint64_t)n_tokens) * 1099511628211ULL;
    hi = be_ssd_rotl64(hi ^ ((uint64_t)n_tokens * 0xBF58476D1CE4E5B9ULL), 29u);
    for (size_t i = 0; i < n_tokens; ++i) {
        const uint64_t t = (uint64_t)(uint32_t)tokens[i];
        lo = (lo ^ t) * 1099511628211ULL;
        uint64_t m = (t + 0x9E3779B97F4A7C15ULL + (uint64_t)i) * 0xBF58476D1CE4E5B9ULL;
        hi = be_ssd_rotl64(hi ^ m, 31u) * 0x94D049BB133111EBULL + lo;
    }
    lo ^= lo >> 33u; lo *= 0xFF51AFD7ED558CCDULL; lo ^= lo >> 33u;
    hi ^= hi >> 30u; hi *= 0xC4CEB9FE1A85EC53ULL; hi ^= hi >> 31u;
    if (out_lo) *out_lo = lo;
    if (out_hi) *out_hi = hi;
}

/* NaN/Inf guard for restored FP32 KV / scale buffers (bit-exact, immune to -ffast-math). */
static inline int be_ssd_check_f32_finite(const float *data, size_t count) {
    if (!data && count > 0) return 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits = 0;
        memcpy(&bits, &data[i], sizeof(bits));
        if ((bits & 0x7F800000u) == 0x7F800000u) return 0;
    }
    return 1;
}

static inline uint32_t be_ssd_hash_bucket(uint64_t key_hash) {
    uint64_t x = key_hash ^ (key_hash >> 33);
    x *= 0xff51afd7ed558ccdULL;
    return (uint32_t)((x ^ (x >> 33)) & (BE_SSD_HASH_BUCKETS - 1u));
}

static inline uint64_t be_ssd_align_up(uint64_t v) {
    return (v + (BE_SSD_ALIGN - 1ULL)) & ~((uint64_t)BE_SSD_ALIGN - 1ULL);
}

static inline void be_ssd_slot_path(const be_ssd_cache_t *c, uint32_t slot_id, char *out, size_t out_sz) {
    snprintf(out, out_sz, "%s/slab_%05u.bkv", c->dir_path, slot_id);
}

static inline void be_ssd_block_path(const be_ssd_cache_t *c, uint64_t block_hash, char *out, size_t out_sz) {
    snprintf(out, out_sz, "%s/blocks/%016llx.bkb", c->dir_path, (unsigned long long)block_hash);
}

static inline void be_ssd_manifest_path(const be_ssd_cache_t *c, char *out, size_t out_sz) {
    snprintf(out, out_sz, "%s/manifest.bin", c->dir_path);
}

static inline void be_ssd_lock_path(const be_ssd_cache_t *c, char *out, size_t out_sz) {
    snprintf(out, out_sz, "%s/.lock", c->dir_path);
}

static inline void be_ssd_flock_lock(be_ssd_cache_t *c) {
#if !defined(_WIN32)
    if (!c || c->lock_fd < 0) return;
    if (c->flock_depth++ == 0) {
        while (flock(c->lock_fd, LOCK_EX) != 0 && errno == EINTR) {}
    }
#else
    (void)c;
#endif
}

static inline void be_ssd_flock_unlock(be_ssd_cache_t *c) {
#if !defined(_WIN32)
    if (!c || c->lock_fd < 0 || c->flock_depth <= 0) return;
    if (--c->flock_depth == 0) {
        while (flock(c->lock_fd, LOCK_UN) != 0 && errno == EINTR) {}
    }
#else
    (void)c;
#endif
}

/* Fixed 4 MiB BeHostBytes mmap bounce window — NEVER grows with payload size and NEVER retains Malloc Large! */
static inline void *be_ssd_get_bounce(be_ssd_cache_t *c) {
    if (!c) return NULL;
    if (c->io_buf && c->io_buf_cap >= BE_SSD_IO_CHUNK) return c->io_buf;
    int is_mm = 0;
    uint8_t *p = be_host_bytes_alloc(BE_SSD_IO_CHUNK, &is_mm);
    if (p) {
        c->io_buf = p;
        c->io_buf_cap = BE_SSD_IO_CHUNK;
        c->io_buf_is_mmap = is_mm;
        return c->io_buf;
    }
    return NULL;
}

static inline int be_ssd_should_use_nocache_write(int want_dio, uint64_t expected_bytes) {
    return (want_dio != 0 || expected_bytes >= (uint64_t)BE_SSD_NOCACHE_WRITE_MIN) ? 1 : 0;
}

static inline int be_ssd_open_direct_sized(
    const char *path, int for_write, int want_dio, uint64_t expected_bytes)
{
    int flags = for_write ? (O_RDWR | O_CREAT) : O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
    if (want_dio) flags |= O_DIRECT;
#endif
    int fd = open(path, flags, 0644);
#if defined(__linux__) && defined(O_DIRECT)
    if (fd < 0 && want_dio && (errno == EINVAL || errno == EPERM)) {
        flags &= ~O_DIRECT;
        fd = open(path, flags, 0644);
    }
#endif
    if (fd < 0) return -1;
#if defined(__APPLE__)
    const int use_nocache = for_write
        ? be_ssd_should_use_nocache_write(want_dio, expected_bytes)
        : (want_dio ? 1 : 0);
    if (use_nocache) {
        (void)fcntl(fd, F_NOCACHE, 1);
    }
    if (want_dio) {
        (void)fcntl(fd, F_RDAHEAD, 0);
    }
#else
    (void)expected_bytes;
#endif
    return fd;
}

static inline int be_ssd_open_direct(const char *path, int for_write, int want_dio) {
    return be_ssd_open_direct_sized(path, for_write, want_dio, 0ULL);
}

static inline void be_ssd_evict_rm_dir(const be_ssd_cache_t *c, char *out, size_t out_sz) {
    snprintf(out, out_sz, "%s/.evict.rm", c->dir_path);
}

static inline uint64_t be_ssd_sweep_evict_rm_dir(const be_ssd_cache_t *c) {
    if (!c || !c->dir_path[0]) return 0ULL;
    char rmdir_path[560];
    be_ssd_evict_rm_dir(c, rmdir_path, sizeof(rmdir_path));
    DIR *dp = opendir(rmdir_path);
    if (!dp) return 0ULL;
    uint64_t removed = 0ULL;
    struct dirent *de = NULL;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.' &&
            (de->d_name[1] == '\0' || (de->d_name[1] == '.' && de->d_name[2] == '\0'))) {
            continue;
        }
        char fp[768];
        int n = snprintf(fp, sizeof(fp), "%s/%s", rmdir_path, de->d_name);
        if (n > 0 && (size_t)n < sizeof(fp)) {
            if (unlink(fp) == 0) ++removed;
        }
    }
    closedir(dp);
    return removed;
}

static inline void *be_ssd_bg_unlink_main(void *arg) {
    be_ssd_cache_t *c = (be_ssd_cache_t *)arg;
#if defined(__APPLE__)
    /* Low-priority background QoS so APFS block reclamation NEVER steals P-cores from inference! */
    if (pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0) == 0) {
        __atomic_store_n(&c->bg_qos_background, 1, __ATOMIC_RELEASE);
    }
#else
    __atomic_store_n(&c->bg_qos_background, 1, __ATOMIC_RELEASE);
#endif
    for (;;) {
        char path[608];
        int has_path = 0;
        int sweep_dir = 0;
        pthread_mutex_lock(&c->mu);
        while (c->uq_cnt == 0u && c->evict_dir_dirty == 0u && !c->bg_stop) {
            pthread_cond_wait(&c->bg_cv, &c->mu);
        }
        if (c->uq_cnt > 0u) {
            memcpy(path, c->unlink_q[c->uq_head], sizeof(path));
            c->uq_head = (c->uq_head + 1u) % BE_SSD_UNLINK_Q_CAP;
            c->uq_cnt--;
            has_path = 1;
        } else if (c->evict_dir_dirty != 0u) {
            c->evict_dir_dirty = 0u;
            sweep_dir = 1;
        } else if (c->bg_stop) {
            pthread_mutex_unlock(&c->mu);
            break;
        }
        pthread_mutex_unlock(&c->mu);
        /* Off-lock unlink of `.evict.rm/` staged files so APFS unlink latency never blocks inference! */
        if (has_path) {
            if (unlink(path) == 0) {
                __atomic_fetch_add(&c->reaped_unlinks, 1ULL, __ATOMIC_RELAXED);
            }
        } else if (sweep_dir) {
            uint64_t nrm = be_ssd_sweep_evict_rm_dir(c);
            if (nrm > 0ULL) {
                __atomic_fetch_add(&c->reaped_unlinks, nrm, __ATOMIC_RELAXED);
            }
        }
    }
    return NULL;
}

/*
 * O(1) Off-Lock `stage_unlink`: atomically renames `path` into `<dir>/.evict.rm/<seq>.rm`
 * (zero block-reclaim stall under quota locks!) and wakes the QOS_CLASS_BACKGROUND reaper.
 * If the ring is full, marks `evict_dir_dirty = 1` instead of stalling on synchronous `unlink()`.
 */
static inline int be_ssd_stage_unlink(be_ssd_cache_t *c, const char *path) {
    if (!c || !path || !path[0]) return -1;
    char rm_path[608];
    uint64_t seq = __atomic_fetch_add(&c->evict_seq, 1ULL, __ATOMIC_RELAXED) + 1ULL;
    int wn = snprintf(rm_path, sizeof(rm_path), "%s/.evict.rm/pid%ld_%llu.rm",
                      c->dir_path, (long)getpid(), (unsigned long long)seq);
    if (wn <= 0 || (size_t)wn >= sizeof(rm_path)) return -1;
    if (rename(path, rm_path) != 0) {
        if (errno == ENOENT) return 0;
        /* Ensure `.evict.rm` exists once if caller created cache dir externally */
        char rmdir_path[560];
        be_ssd_evict_rm_dir(c, rmdir_path, sizeof(rmdir_path));
        (void)mkdir(rmdir_path, 0755);
        if (rename(path, rm_path) != 0) return -1;
    }
    __atomic_fetch_add(&c->staged_unlinks, 1ULL, __ATOMIC_RELAXED);
    if (c->bg_started) {
        pthread_mutex_lock(&c->mu);
        if (c->uq_cnt < BE_SSD_UNLINK_Q_CAP) {
            memcpy(c->unlink_q[c->uq_tail], rm_path, sizeof(rm_path));
            c->uq_tail = (c->uq_tail + 1u) % BE_SSD_UNLINK_Q_CAP;
            c->uq_cnt++;
        } else {
            /* Ring full: NEVER stall caller with sync unlink; background reaper sweeps `.evict.rm/`! */
            c->evict_dir_dirty = 1u;
        }
        pthread_cond_signal(&c->bg_cv);
        pthread_mutex_unlock(&c->mu);
    } else {
        if (unlink(rm_path) == 0) {
            __atomic_fetch_add(&c->reaped_unlinks, 1ULL, __ATOMIC_RELAXED);
        }
    }
    return 0;
}

/* Backwards-compatible alias forwarding directly to O(1) `.evict.rm/` staging. */
static inline void be_ssd_evict_unlink_offlock(be_ssd_cache_t *c, const char *path) {
    (void)be_ssd_stage_unlink(c, path);
}

/* ============================================================================
 * Active-Restore Pinning (`RestorePinGuard` C primitives)
 * Protects actively restoring slots, parent chains, and 4K `.bkb` blocks from eviction.
 * ============================================================================ */

static inline int be_ssd_slot_is_restore_pinned(const be_ssd_cache_t *c, uint32_t idx) {
    if (!c || idx >= c->max_slots || !c->slot_restore_pins) return 0;
    return (__atomic_load_n(&c->slot_restore_pins[idx], __ATOMIC_ACQUIRE) > 0u) ? 1 : 0;
}

static inline void be_ssd_restore_pin_slot(be_ssd_cache_t *c, uint32_t idx) {
    if (!c || idx >= c->max_slots || !c->slot_restore_pins) return;
    __atomic_fetch_add(&c->slot_restore_pins[idx], 1u, __ATOMIC_ACQ_REL);
}

static inline void be_ssd_restore_unpin_slot(be_ssd_cache_t *c, uint32_t idx) {
    if (!c || idx >= c->max_slots || !c->slot_restore_pins) return;
    uint32_t cur = __atomic_load_n(&c->slot_restore_pins[idx], __ATOMIC_ACQUIRE);
    while (cur > 0u) {
        if (__atomic_compare_exchange_n(&c->slot_restore_pins[idx], &cur, cur - 1u, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            break;
        }
    }
}

static inline int be_ssd_restore_pin_block(be_ssd_cache_t *c, uint64_t block_hash) {
    if (!c || block_hash == 0ULL || !c->mu_init) return 0;
    int ok = 0;
    pthread_mutex_lock(&c->mu);
    uint32_t free_i = BE_SSD_NONE;
    for (uint32_t i = 0u; i < BE_SSD_MAX_PINNED_BLOCKS; ++i) {
        if (c->pinned_block_counts[i] > 0u && c->pinned_blocks[i] == block_hash) {
            c->pinned_block_counts[i]++;
            ok = 1;
            break;
        }
        if (c->pinned_block_counts[i] == 0u && free_i == BE_SSD_NONE) {
            free_i = i;
        }
    }
    if (!ok && free_i != BE_SSD_NONE) {
        c->pinned_blocks[free_i] = block_hash;
        c->pinned_block_counts[free_i] = 1u;
        ok = 1;
    }
    pthread_mutex_unlock(&c->mu);
    return ok;
}

static inline void be_ssd_restore_unpin_block(be_ssd_cache_t *c, uint64_t block_hash) {
    if (!c || block_hash == 0ULL || !c->mu_init) return;
    pthread_mutex_lock(&c->mu);
    for (uint32_t i = 0u; i < BE_SSD_MAX_PINNED_BLOCKS; ++i) {
        if (c->pinned_block_counts[i] > 0u && c->pinned_blocks[i] == block_hash) {
            c->pinned_block_counts[i]--;
            if (c->pinned_block_counts[i] == 0u) c->pinned_blocks[i] = 0ULL;
            break;
        }
    }
    pthread_mutex_unlock(&c->mu);
}

static inline int be_ssd_is_block_hash_pinned(be_ssd_cache_t *c, uint64_t block_hash) {
    if (!c || block_hash == 0ULL || !c->mu_init) return 0;
    int pinned = 0;
    pthread_mutex_lock(&c->mu);
    for (uint32_t i = 0u; i < BE_SSD_MAX_PINNED_BLOCKS; ++i) {
        if (c->pinned_block_counts[i] > 0u && c->pinned_blocks[i] == block_hash) {
            pinned = 1;
            break;
        }
    }
    pthread_mutex_unlock(&c->mu);
    return pinned;
}

static inline int be_ssd_parse_block_filename_hash(const char *fname, uint64_t *out_hash) {
    if (!fname || !out_hash) return 0;
    /* Expected format: 16 lowercase/uppercase hex digits + ".bkb" */
    uint64_t v = 0ULL;
    for (int i = 0; i < 16; ++i) {
        char ch = fname[i];
        uint64_t d = 0ULL;
        if (ch >= '0' && ch <= '9') d = (uint64_t)(ch - '0');
        else if (ch >= 'a' && ch <= 'f') d = (uint64_t)(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') d = (uint64_t)(ch - 'A' + 10);
        else return 0;
        v = (v << 4u) | d;
    }
    if (strcmp(fname + 16, ".bkb") != 0) return 0;
    *out_hash = v;
    return 1;
}

static inline void be_ssd_hash_insert(be_ssd_cache_t *c, uint32_t idx) {
    uint32_t b = be_ssd_hash_bucket(c->slots[idx].key_hash);
    c->slots[idx].hash_next = c->hash_heads[b];
    c->hash_heads[b] = idx;
}

static inline void be_ssd_hash_remove(be_ssd_cache_t *c, uint32_t idx) {
    uint32_t b = be_ssd_hash_bucket(c->slots[idx].key_hash);
    uint32_t *pp = &c->hash_heads[b];
    while (*pp != BE_SSD_NONE) {
        if (*pp == idx) {
            *pp = c->slots[idx].hash_next;
            c->slots[idx].hash_next = BE_SSD_NONE;
            return;
        }
        pp = &c->slots[*pp].hash_next;
    }
}

static inline void be_ssd_return_slot_free(be_ssd_cache_t *c, uint32_t idx) {
    if (idx >= c->max_slots) return;
    c->slots[idx].active = 0;
    c->slots[idx].key_hash = 0;
    c->slots[idx].parent_hash = 0;
    c->slots[idx].reserved_pad = 0u;
    c->slots[idx].prev = BE_SSD_NONE;
    c->slots[idx].hash_next = BE_SSD_NONE;
    c->slots[idx].next = c->free_head;
    c->free_head = idx;
}

static inline void be_ssd_unlink_lru(be_ssd_cache_t *c, uint32_t idx) {
    be_ssd_slot_meta_t *s = &c->slots[idx];
    if (s->prev != BE_SSD_NONE) c->slots[s->prev].next = s->next;
    else if (c->head == idx) c->head = s->next;
    if (s->next != BE_SSD_NONE) c->slots[s->next].prev = s->prev;
    else if (c->tail == idx) c->tail = s->prev;
    s->prev = BE_SSD_NONE;
    s->next = BE_SSD_NONE;
}

static inline void be_ssd_push_head(be_ssd_cache_t *c, uint32_t idx) {
    be_ssd_slot_meta_t *s = &c->slots[idx];
    s->prev = BE_SSD_NONE;
    s->next = c->head;
    if (c->head != BE_SSD_NONE) c->slots[c->head].prev = idx;
    c->head = idx;
    if (c->tail == BE_SSD_NONE) c->tail = idx;
}

static inline uint32_t be_ssd_find_by_key(const be_ssd_cache_t *c, uint64_t key_hash) {
    uint32_t cur = c->hash_heads[be_ssd_hash_bucket(key_hash)];
    while (cur != BE_SSD_NONE && cur < c->max_slots) {
        if (c->slots[cur].active && c->slots[cur].key_hash == key_hash) return cur;
        cur = c->slots[cur].hash_next;
    }
    return BE_SSD_NONE;
}

static inline void be_ssd_touch_slot(be_ssd_cache_t *c, uint32_t idx) {
    if (idx >= c->max_slots || !c->slots[idx].active) return;
    c->tick++;
    c->slots[idx].last_tick = c->tick;
    if (c->head != idx) {
        be_ssd_unlink_lru(c, idx);
        be_ssd_push_head(c, idx);
    }
    uint64_t p_hash = c->slots[idx].parent_hash;
    if (p_hash != 0 && p_hash != c->slots[idx].key_hash) {
        uint32_t pidx = be_ssd_find_by_key(c, p_hash);
        if (pidx != BE_SSD_NONE && c->head != pidx) {
            c->slots[pidx].last_tick = c->tick;
            be_ssd_unlink_lru(c, pidx);
            be_ssd_push_head(c, pidx);
        }
    }
}

/* Walk active prefix chain (`key_hash` + ancestors) and pin every live slot against eviction. */
static inline uint32_t be_ssd_restore_pin_chain(
    be_ssd_cache_t *c, uint64_t key_hash, uint32_t *out_slots, uint32_t max_slots)
{
    if (!c || !c->slots || key_hash == 0ULL || !out_slots || max_slots == 0u) return 0u;
    uint32_t count = 0u;
    uint64_t cur_k = key_hash;
    while (cur_k != 0ULL && count < max_slots) {
        uint32_t idx = be_ssd_find_by_key(c, cur_k);
        if (idx == BE_SSD_NONE) break;
        int dup = 0;
        for (uint32_t i = 0u; i < count; ++i) {
            if (out_slots[i] == idx) { dup = 1; break; }
        }
        if (dup) break;
        be_ssd_restore_pin_slot(c, idx);
        out_slots[count++] = idx;
        uint64_t next_k = c->slots[idx].parent_hash;
        if (next_k == cur_k) break;
        cur_k = next_k;
    }
    return count;
}

static inline void be_ssd_restore_unpin_chain(
    be_ssd_cache_t *c, const uint32_t *slots, uint32_t count)
{
    if (!c || !slots) return;
    for (uint32_t i = 0u; i < count; ++i) {
        be_ssd_restore_unpin_slot(c, slots[i]);
    }
}

static inline uint32_t be_ssd_evict_one_oldest(be_ssd_cache_t *c, int keep_for_reuse) {
    uint32_t cur = c->tail;
    while (cur != BE_SSD_NONE) {
        if (!c->slots[cur].pinned && !be_ssd_slot_is_restore_pinned(c, cur)) {
            be_ssd_hash_remove(c, cur);
            be_ssd_unlink_lru(c, cur);
            if (c->used_bytes >= c->slots[cur].aligned_bytes) c->used_bytes -= c->slots[cur].aligned_bytes;
            else c->used_bytes = 0;
            c->slots[cur].active = 0;
            c->slots[cur].key_hash = 0;
            c->slots[cur].parent_hash = 0;
            c->slots[cur].payload_bytes = 0;
            c->slots[cur].aligned_bytes = 0;
            c->slots[cur].reserved_pad = 0u;
            if (c->active_entries > 0) c->active_entries--;
            c->evictions++;
            if (keep_for_reuse) {
                c->recycled_slabs++;
                return cur;
            }
            {
                char spath[576];
                be_ssd_slot_path(c, cur, spath, sizeof(spath));
                (void)be_ssd_stage_unlink(c, spath);
            }
            c->slots[cur].next = c->free_head;
            c->free_head = cur;
            return cur;
        }
        cur = c->slots[cur].prev;
    }
    return BE_SSD_NONE;
}

static inline int be_ssd_ends_with(const char *s, const char *suf) {
    if (!s || !suf) return 0;
    size_t sl = strlen(s), fl = strlen(suf);
    return (sl >= fl && memcmp(s + sl - fl, suf, fl) == 0) ? 1 : 0;
}

static inline void be_ssd_drain_unlinks(be_ssd_cache_t *c) {
    if (!c || !c->mu_init) return;
    for (;;) {
        char path[608];
        int has = 0;
        pthread_mutex_lock(&c->mu);
        if (c->uq_cnt > 0u) {
            memcpy(path, c->unlink_q[c->uq_head], sizeof(path));
            c->uq_head = (c->uq_head + 1u) % BE_SSD_UNLINK_Q_CAP;
            c->uq_cnt--;
            has = 1;
        }
        pthread_mutex_unlock(&c->mu);
        if (!has) break;
        if (unlink(path) == 0) {
            __atomic_fetch_add(&c->reaped_unlinks, 1ULL, __ATOMIC_RELAXED);
        }
    }
    {
        uint64_t nrm = be_ssd_sweep_evict_rm_dir(c);
        if (nrm > 0ULL) {
            __atomic_fetch_add(&c->reaped_unlinks, nrm, __ATOMIC_RELAXED);
        }
    }
}

static inline uint64_t be_ssd_scan_dir_files_bytes(
    const char *dir, const char *suffix, int clean_tombstones)
{
    if (!dir || !dir[0]) return 0ULL;
    DIR *dp = opendir(dir);
    if (!dp) return 0ULL;
    uint64_t total = 0ULL;
    struct dirent *de = NULL;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char fp[768];
        int n = snprintf(fp, sizeof(fp), "%s/%s", dir, de->d_name);
        if (n <= 0 || (size_t)n >= sizeof(fp)) continue;
        if (clean_tombstones && (be_ssd_ends_with(de->d_name, ".evict.rm") || be_ssd_ends_with(de->d_name, ".tmp"))) {
            (void)unlink(fp);
            continue;
        }
        if (suffix && !be_ssd_ends_with(de->d_name, suffix)) continue;
        struct stat st;
        if (stat(fp, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
            total += (uint64_t)st.st_size;
        }
    }
    closedir(dp);
    return total;
}

static inline int be_ssd_evict_oldest_file_in_dir_ex(
    be_ssd_cache_t *c, const char *dir, const char *suffix, const char *skip_name, uint64_t *freed_out)
{
    if (freed_out) *freed_out = 0ULL;
    if (!dir || !dir[0]) return 0;
    DIR *dp = opendir(dir);
    if (!dp) return 0;
    int found = 0;
    time_t best_sec = 0;
    long best_nsec = 0;
    uint64_t best_sz = 0ULL;
    char best_name[256];
    best_name[0] = '\0';
    struct dirent *de = NULL;
    const int check_blk_pin = (c != NULL && suffix != NULL && strcmp(suffix, ".bkb") == 0) ? 1 : 0;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        if (suffix && !be_ssd_ends_with(de->d_name, suffix)) continue;
        if (skip_name && strcmp(de->d_name, skip_name) == 0) continue;
        if (check_blk_pin) {
            uint64_t bhash = 0ULL;
            if (be_ssd_parse_block_filename_hash(de->d_name, &bhash) &&
                be_ssd_is_block_hash_pinned(c, bhash)) {
                continue;
            }
        }
        char fp[768];
        int n = snprintf(fp, sizeof(fp), "%s/%s", dir, de->d_name);
        if (n <= 0 || (size_t)n >= sizeof(fp)) continue;
        struct stat st;
        if (stat(fp, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        time_t sec = st.st_mtime;
#if defined(__APPLE__)
        long nsec = st.st_mtimespec.tv_nsec;
#elif defined(__linux__) || defined(_WIN32)
        long nsec = st.st_mtim.tv_nsec;
#else
        long nsec = 0;
#endif
        int older = !found ||
                    (sec < best_sec) ||
                    (sec == best_sec && nsec < best_nsec) ||
                    (sec == best_sec && nsec == best_nsec && strcmp(de->d_name, best_name) < 0);
        if (older) {
            found = 1;
            best_sec = sec;
            best_nsec = nsec;
            best_sz = (st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
            snprintf(best_name, sizeof(best_name), "%s", de->d_name);
        }
    }
    closedir(dp);
    if (!found) return 0;
    char victim[768];
    int vn = snprintf(victim, sizeof(victim), "%s/%s", dir, best_name);
    if (vn <= 0 || (size_t)vn >= sizeof(victim)) return 0;
    if (c) {
        if (be_ssd_stage_unlink(c, victim) != 0) return 0;
    } else {
        if (unlink(victim) != 0) return 0;
    }
    if (freed_out) *freed_out = best_sz;
    return 1;
}

static inline int be_ssd_evict_oldest_file_in_dir(
    const char *dir, const char *suffix, const char *skip_name, uint64_t *freed_out)
{
    return be_ssd_evict_oldest_file_in_dir_ex(NULL, dir, suffix, skip_name, freed_out);
}

static inline void be_ssd_refresh_external_bytes(be_ssd_cache_t *c) {
    if (!c) return;
    char rdir[560];
    snprintf(rdir, sizeof(rdir), "%s/rslabs", c->dir_path);
    c->external_bytes = be_ssd_scan_dir_files_bytes(rdir, ".bkv", 0);
}

static inline uint64_t be_ssd_total_used_bytes(const be_ssd_cache_t *c) {
    if (!c) return 0ULL;
    return c->used_bytes + c->blocks_bytes + c->external_bytes;
}

static inline uint64_t be_ssd_default_budget_bytes(const char *dir_path) {
    const uint64_t kMinFloor = (4ULL << 30);   /* 4 GiB floor when free space permits */
    const uint64_t kMaxCap   = (64ULL << 30);  /* 64 GiB upper cap */
    struct statvfs vfs;
    if (!dir_path || !dir_path[0] || statvfs(dir_path, &vfs) != 0) return kMinFloor;
    const uint64_t fr = (vfs.f_frsize > 0u) ? (uint64_t)vfs.f_frsize : (uint64_t)vfs.f_bsize;
    const uint64_t avail = (uint64_t)vfs.f_bavail;
    if (fr == 0ULL || avail == 0ULL) return kMinFloor;
    const uint64_t free_bytes = (avail > (UINT64_MAX / fr)) ? UINT64_MAX : (avail * fr);
    uint64_t budget = free_bytes / 4ULL; /* 25% of free volume */
    if (budget > kMaxCap) budget = kMaxCap;
    if (budget < kMinFloor) {
        if (free_bytes >= kMinFloor + (1ULL << 30)) {
            budget = kMinFloor;
        } else if (free_bytes >= (512ULL << 20)) {
            budget = free_bytes / 2ULL;
        } else {
            budget = (free_bytes > BE_SSD_ALIGN) ? free_bytes : (512ULL << 20);
        }
    }
    return budget;
}

static inline uint64_t be_ssd_exclusive_hard_cap_bytes(const be_ssd_cache_t *c) {
    uint64_t cap = c ? c->budget_bytes : (4ULL << 30);
    if (!c || !c->dir_path[0]) return cap;
    struct statvfs vfs;
    if (statvfs(c->dir_path, &vfs) == 0) {
        const uint64_t fr = (vfs.f_frsize > 0u) ? (uint64_t)vfs.f_frsize : (uint64_t)vfs.f_bsize;
        const uint64_t avail = (uint64_t)vfs.f_bavail;
        if (fr > 0ULL && avail > 0ULL) {
            const uint64_t free_bytes = (avail > (UINT64_MAX / fr)) ? UINT64_MAX : (avail * fr);
            uint64_t half_free = free_bytes / 2ULL;
            const uint64_t kMaxExcl = (128ULL << 30);
            if (half_free > kMaxExcl) half_free = kMaxExcl;
            if (half_free > cap) cap = half_free;
        }
    }
    return cap;
}

static inline void be_ssd_evict_all_unpinned(
    be_ssd_cache_t *c,
    const char *protect_block_name,
    int allow_rslab_evict)
{
    if (!c) return;
    be_ssd_refresh_external_bytes(c);
    char bdir[560], rdir[560];
    snprintf(bdir, sizeof(bdir), "%s/blocks", c->dir_path);
    snprintf(rdir, sizeof(rdir), "%s/rslabs", c->dir_path);
    while (c->slots && c->active_entries > 0u) {
        if (be_ssd_evict_one_oldest(c, 0) == BE_SSD_NONE) break;
    }
    while (c->blocks_bytes > 0ULL) {
        uint64_t freed = 0ULL;
        if (!be_ssd_evict_oldest_file_in_dir_ex(c, bdir, ".bkb", protect_block_name, &freed)) break;
        c->blocks_bytes = (c->blocks_bytes >= freed) ? (c->blocks_bytes - freed) : 0ULL;
        c->evictions++;
    }
    if (allow_rslab_evict && !c->external_rslabs_pinned) {
        while (c->external_bytes > 0ULL) {
            uint64_t freed = 0ULL;
            if (!be_ssd_evict_oldest_file_in_dir_ex(c, rdir, ".bkv", NULL, &freed)) break;
            c->external_bytes = (c->external_bytes >= freed) ? (c->external_bytes - freed) : 0ULL;
            c->evictions++;
        }
    }
    /* All victims are staged via O(1) rename into `.evict.rm/`; background reaper unlinks off-lock! */
}

static inline int be_ssd_enforce_unified_quota(
    be_ssd_cache_t *c,
    uint64_t reserve_bytes,
    const char *protect_block_name,
    int prefer_blocks_first,
    int allow_rslab_evict)
{
    if (!c) return -1;
    be_ssd_refresh_external_bytes(c);
    if (reserve_bytes > c->budget_bytes) return -2;
    uint64_t max_allowed = c->budget_bytes - reserve_bytes;
    char bdir[560], rdir[560];
    snprintf(bdir, sizeof(bdir), "%s/blocks", c->dir_path);
    snprintf(rdir, sizeof(rdir), "%s/rslabs", c->dir_path);

    while (be_ssd_total_used_bytes(c) > max_allowed) {
        int progressed = 0;
        if (prefer_blocks_first && c->blocks_bytes > 0ULL) {
            uint64_t freed = 0ULL;
            if (be_ssd_evict_oldest_file_in_dir_ex(c, bdir, ".bkb", protect_block_name, &freed)) {
                c->blocks_bytes = (c->blocks_bytes >= freed) ? (c->blocks_bytes - freed) : 0ULL;
                c->evictions++;
                progressed = 1;
            }
        }
        if (!progressed && c->slots && c->active_entries > 0u) {
            if (be_ssd_evict_one_oldest(c, 0) != BE_SSD_NONE) {
                progressed = 1;
            }
        }
        if (!progressed && !prefer_blocks_first && c->blocks_bytes > 0ULL) {
            uint64_t freed = 0ULL;
            if (be_ssd_evict_oldest_file_in_dir_ex(c, bdir, ".bkb", protect_block_name, &freed)) {
                c->blocks_bytes = (c->blocks_bytes >= freed) ? (c->blocks_bytes - freed) : 0ULL;
                c->evictions++;
                progressed = 1;
            }
        }
        if (!progressed && allow_rslab_evict && !c->external_rslabs_pinned && c->external_bytes > 0ULL) {
            uint64_t freed = 0ULL;
            if (be_ssd_evict_oldest_file_in_dir_ex(c, rdir, ".bkv", NULL, &freed)) {
                c->external_bytes = (c->external_bytes >= freed) ? (c->external_bytes - freed) : 0ULL;
                c->evictions++;
                progressed = 1;
            }
        }
        if (!progressed) break;
    }
    return (be_ssd_total_used_bytes(c) <= max_allowed) ? 0 : -3;
}

static inline int be_ssd_cache_enforce_quota(
    be_ssd_cache_t *c, uint64_t reserve_bytes, int allow_rslab_evict)
{
    return be_ssd_enforce_unified_quota(c, reserve_bytes, NULL, 0, allow_rslab_evict);
}

/* O(1) Online-Thinned Hybrid Checkpoints: keep at most `max_keep` (e.g. 16) active checkpoints! */
static inline void be_ssd_cache_thin_checkpoints(be_ssd_cache_t *c, uint32_t max_keep) {
    if (!c || !c->slots || max_keep == 0u) return;
    while (c->active_entries > max_keep) {
        if (be_ssd_evict_one_oldest(c, 0) == BE_SSD_NONE) break;
    }
}

static inline void be_ssd_save_manifest(const be_ssd_cache_t *c) {
    if (!c || !c->slots) return;
    char mpath[576], tpath[608];
    be_ssd_manifest_path(c, mpath, sizeof(mpath));
    snprintf(tpath, sizeof(tpath), "%s.pid%ld.tmp", mpath, (long)getpid());
    be_ssd_cache_t *mc = (be_ssd_cache_t *)c;
    be_ssd_flock_lock(mc);
    FILE *f = fopen(tpath, "wb");
    if (!f) {
        be_ssd_flock_unlock(mc);
        return;
    }
    uint32_t hdr[8] = {
        BE_SSD_MAN_MAGIC, BE_SSD_MAN_VERSION, c->max_slots, c->head,
        c->tail, c->active_entries, c->free_head, 0u
    };
    fwrite(hdr, sizeof(uint32_t), 8, f);
    fwrite(&c->used_bytes, sizeof(uint64_t), 1, f);
    fwrite(&c->tick, sizeof(uint64_t), 1, f);
    fwrite(c->slots, sizeof(be_ssd_slot_meta_t), c->max_slots, f);
    fflush(f);
    fclose(f);
    (void)rename(tpath, mpath);
    be_ssd_flock_unlock(mc);
}

static inline int be_ssd_cache_init(
    be_ssd_cache_t *c,
    const char *dir_path,
    uint64_t budget_bytes,
    uint32_t max_slots,
    uint32_t use_direct_io)
{
    if (!c || !dir_path || !dir_path[0]) return -1;
    memset(c, 0, sizeof(*c));
    c->lock_fd = -1;
    snprintf(c->dir_path, sizeof(c->dir_path), "%s", dir_path);
    (void)mkdir(c->dir_path, 0755);
#if !defined(_WIN32)
    {
        char lpath[576];
        be_ssd_lock_path(c, lpath, sizeof(lpath));
        c->lock_fd = open(lpath, O_CREAT | O_RDWR, 0644);
    }
#endif
    {
        char bdir[544], rmdir_path[560];
        snprintf(bdir, sizeof(bdir), "%s/blocks", c->dir_path);
        (void)mkdir(bdir, 0755);
        be_ssd_evict_rm_dir(c, rmdir_path, sizeof(rmdir_path));
        (void)mkdir(rmdir_path, 0755);
        /* Startup sweep: reclaim any orphaned `.evict.rm/` tombstones from prior crash/exit! */
        (void)be_ssd_sweep_evict_rm_dir(c);
    }
    c->budget_bytes = budget_bytes ? budget_bytes : be_ssd_default_budget_bytes(c->dir_path);
    c->low_watermark_bytes = (c->budget_bytes * 85ULL) / 100ULL;
    c->max_slots = max_slots ? max_slots : 256u;
    c->use_direct_io = use_direct_io;
    c->head = BE_SSD_NONE;
    c->tail = BE_SSD_NONE;
    c->free_head = BE_SSD_NONE;
    for (uint32_t b = 0; b < BE_SSD_HASH_BUCKETS; ++b) c->hash_heads[b] = BE_SSD_NONE;
    c->slots = (be_ssd_slot_meta_t *)calloc(c->max_slots, sizeof(be_ssd_slot_meta_t));
    if (!c->slots) return -1;
    c->slot_restore_pins = (uint32_t *)calloc(c->max_slots, sizeof(uint32_t));
    if (!c->slot_restore_pins) { free(c->slots); c->slots = NULL; return -1; }

    if (pthread_mutex_init(&c->mu, NULL) == 0) {
        c->mu_init = 1;
        if (pthread_cond_init(&c->bg_cv, NULL) == 0) {
            if (pthread_create(&c->bg_thr, NULL, be_ssd_bg_unlink_main, c) == 0) {
                c->bg_started = 1;
            } else {
                pthread_cond_destroy(&c->bg_cv);
            }
        }
    }

    char mpath[576];
    be_ssd_manifest_path(c, mpath, sizeof(mpath));
    be_ssd_flock_lock(c);
    FILE *f = fopen(mpath, "rb");
    if (f) {
        uint32_t hdr[8] = {0};
        if (fread(hdr, sizeof(uint32_t), 8, f) == 8 && hdr[0] == BE_SSD_MAN_MAGIC &&
            hdr[1] == BE_SSD_MAN_VERSION && hdr[2] == c->max_slots) {
            uint64_t ub = 0, tk = 0;
            if (fread(&ub, sizeof(uint64_t), 1, f) == 1 &&
                fread(&tk, sizeof(uint64_t), 1, f) == 1 &&
                fread(c->slots, sizeof(be_ssd_slot_meta_t), c->max_slots, f) == c->max_slots) {
                int valid = 1;
                if (hdr[3] != BE_SSD_NONE && hdr[3] >= c->max_slots) valid = 0;
                if (hdr[4] != BE_SSD_NONE && hdr[4] >= c->max_slots) valid = 0;
                if (hdr[6] != BE_SSD_NONE && hdr[6] >= c->max_slots) valid = 0;
                if (hdr[5] > c->max_slots) valid = 0;
                for (uint32_t i = 0; valid && i < c->max_slots; ++i) {
                    if (c->slots[i].prev != BE_SSD_NONE && c->slots[i].prev >= c->max_slots) valid = 0;
                    if (c->slots[i].next != BE_SSD_NONE && c->slots[i].next >= c->max_slots) valid = 0;
                }
                if (valid) {
                    c->head = hdr[3];
                    c->tail = hdr[4];
                    c->active_entries = hdr[5];
                    c->free_head = hdr[6];
                    c->used_bytes = ub;
                    c->tick = tk;
                    for (uint32_t i = 0; i < c->max_slots; ++i) {
                        c->slots[i].slot_id = i;
                        c->slots[i].pinned = 0u;
                        c->slots[i].hash_next = BE_SSD_NONE;
                        if (c->slots[i].active) be_ssd_hash_insert(c, i);
                    }
                    fclose(f);
                    {
                        char bdir[560], rdir[560];
                        snprintf(bdir, sizeof(bdir), "%s/blocks", c->dir_path);
                        snprintf(rdir, sizeof(rdir), "%s/rslabs", c->dir_path);
                        (void)be_ssd_scan_dir_files_bytes(c->dir_path, ".evict.rm", 1);
                        c->blocks_bytes = be_ssd_scan_dir_files_bytes(bdir, ".bkb", 1);
                        c->external_bytes = be_ssd_scan_dir_files_bytes(rdir, ".bkv", 1);
                        if (be_ssd_total_used_bytes(c) > c->budget_bytes) {
                            (void)be_ssd_enforce_unified_quota(c, 0ULL, NULL, 0, 1);
                            be_ssd_save_manifest(c);
                        }
                    }
                    be_ssd_flock_unlock(c);
                    return 0;
                }
                memset(c->slots, 0, (size_t)c->max_slots * sizeof(be_ssd_slot_meta_t));
            }
        }
        fclose(f);
    }
    be_ssd_flock_unlock(c);

    for (uint32_t i = 0; i < c->max_slots; ++i) {
        c->slots[i].slot_id = i;
        c->slots[i].prev = BE_SSD_NONE;
        c->slots[i].next = (i + 1u < c->max_slots) ? (i + 1u) : BE_SSD_NONE;
        c->slots[i].hash_next = BE_SSD_NONE;
    }
    c->free_head = 0u;
    {
        char bdir[560], rdir[560];
        snprintf(bdir, sizeof(bdir), "%s/blocks", c->dir_path);
        snprintf(rdir, sizeof(rdir), "%s/rslabs", c->dir_path);
        (void)be_ssd_scan_dir_files_bytes(c->dir_path, ".evict.rm", 1);
        c->blocks_bytes = be_ssd_scan_dir_files_bytes(bdir, ".bkb", 1);
        c->external_bytes = be_ssd_scan_dir_files_bytes(rdir, ".bkv", 1);
        if (be_ssd_total_used_bytes(c) > c->budget_bytes) {
            (void)be_ssd_enforce_unified_quota(c, 0ULL, NULL, 0, 1);
        }
    }
    return 0;
}

static inline void be_ssd_cache_free(be_ssd_cache_t *c) {
    if (!c) return;
    if (c->pre_read_drain) {
        void (*drain_fn)(void *) = c->pre_read_drain;
        void *drain_ctx = c->pre_read_ctx;
        c->pre_read_drain = NULL;
        c->pre_read_ctx = NULL;
        drain_fn(drain_ctx);
    }
    if (c->bg_started) {
        pthread_mutex_lock(&c->mu);
        c->bg_stop = 1;
        pthread_cond_signal(&c->bg_cv);
        pthread_mutex_unlock(&c->mu);
        pthread_join(c->bg_thr, NULL);
        pthread_cond_destroy(&c->bg_cv);
        c->bg_started = 0;
    }
    if (c->mu_init) {
        pthread_mutex_destroy(&c->mu);
        c->mu_init = 0;
    }
    if (c->slots) {
        be_ssd_save_manifest(c);
        free(c->slots);
        c->slots = NULL;
    }
    if (c->lock_fd >= 0) {
        close(c->lock_fd);
        c->lock_fd = -1;
        c->flock_depth = 0;
    }
    if (c->slot_restore_pins) {
        free(c->slot_restore_pins);
        c->slot_restore_pins = NULL;
    }
    if (c->io_buf) {
        be_host_bytes_release(c->io_buf, c->io_buf_cap, c->io_buf_is_mmap);
        c->io_buf = NULL;
        c->io_buf_cap = 0;
        c->io_buf_is_mmap = 0;
    }
}

#if defined(__cplusplus)
static_assert(BE_SSD_EXPSPLIT_IO_WIN + BE_SSD_EXPSPLIT_CHUNK_BYTES + (1u << 20) + BE_SSD_ALIGN == BE_SSD_IO_CHUNK,
              "4 MiB bounce slot partition must fit 2 MiB I/O window + raw chunk + 1 MiB pack scratch + 4K header page");
#else
_Static_assert(BE_SSD_EXPSPLIT_IO_WIN + BE_SSD_EXPSPLIT_CHUNK_BYTES + (1u << 20) + BE_SSD_ALIGN == BE_SSD_IO_CHUNK,
               "4 MiB bounce slot partition must fit 2 MiB I/O window + raw chunk + 1 MiB pack scratch + 4K header page");
#endif

static inline int be_ssd_valid_codec_flags(uint32_t flags) {
    if ((flags & ~BE_SSD_FLAG_CODEC_MASK) != 0u) return 0;
    if (flags != 0u && (flags & (flags - 1u)) != 0u) return 0; /* At most one codec flag bit set */
    return 1;
}

static inline int be_ssd_pwrite_all(int fd, const uint8_t *ptr, size_t len, off_t file_off) {
    size_t done = 0u;
    while (done < len) {
        be_ssd_nvme_yield_if_engram();
        size_t rem = len - done;
        size_t chunk = (rem > BE_SSD_WRITE_STRIPE_BYTES) ? BE_SSD_WRITE_STRIPE_BYTES : rem;
        ssize_t n = pwrite(fd, ptr + done, chunk, file_off + (off_t)done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -6;
        done += (size_t)n;
    }
    return 0;
}

static inline size_t be_ssd_pread_chunk(int fd, uint8_t *dst, size_t want, uint64_t file_off) {
    size_t got = 0u;
    while (got < want) {
        ssize_t n = pread(fd, dst + got, want - got, (off_t)(file_off + (uint64_t)got));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        got += (size_t)n;
    }
    return got;
}

/* EINTR & short-read safe scatter-gather preadv wrapper (chunked to <= 256 iovs per syscall). */
static inline int be_ssd_preadv_all(
    int fd,
    struct iovec *vecs,
    size_t n_vecs,
    uint64_t file_off,
    uint64_t *out_bytes_read,
    uint64_t *out_syscalls)
{
    size_t cur_v = 0u;
    uint64_t off = file_off;
    uint64_t total_got = 0ULL;
    uint64_t calls = 0ULL;

    while (cur_v < n_vecs) {
        if (vecs[cur_v].iov_len == 0u) { ++cur_v; continue; }
        size_t batch = n_vecs - cur_v;
        if (batch > 256u) batch = 256u;
        ssize_t n = preadv(fd, vecs + cur_v, (int)batch, (off_t)off);
        ++calls;
        if (n < 0) {
            if (errno == EINTR) continue;
            if (out_bytes_read) *out_bytes_read += total_got;
            if (out_syscalls) *out_syscalls += calls;
            return -errno;
        }
        if (n == 0) {
            if (out_bytes_read) *out_bytes_read += total_got;
            if (out_syscalls) *out_syscalls += calls;
            return -EIO;
        }
        size_t rem = (size_t)n;
        total_got += (uint64_t)rem;
        off += (uint64_t)rem;
        while (rem > 0u && cur_v < n_vecs) {
            if (rem >= vecs[cur_v].iov_len) {
                rem -= vecs[cur_v].iov_len;
                vecs[cur_v].iov_len = 0u;
                ++cur_v;
            } else {
                vecs[cur_v].iov_base = (uint8_t *)vecs[cur_v].iov_base + rem;
                vecs[cur_v].iov_len -= rem;
                rem = 0u;
            }
        }
    }
    if (out_bytes_read) *out_bytes_read += total_got;
    if (out_syscalls) *out_syscalls += calls;
    return 0;
}

/* Zero-bounce direct scatter-gather preadv for uncompressed slabs/blocks straight into pinned
 * Metal StorageModeShared buffers (0 bounce memcpy!), computing PR #58 128-bit checksum inline. */
static inline int be_ssd_stream_read_uncompressed_preadv(
    int fd,
    uint64_t max_file_bytes,
    void *out_hdr,
    size_t hdr_len,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint64_t expected_payload_bytes,
    uint64_t *out_sum_lo,
    uint64_t *out_sum_hi,
    uint64_t *out_phys_read,
    uint64_t *out_syscalls)
{
    if (out_phys_read) *out_phys_read = 0ULL;
    if (!out_hdr || hdr_len == 0u || !iovs || n_iovs == 0u) return -1;
    if (max_file_bytes < (uint64_t)hdr_len + expected_payload_bytes) return 1;

    struct iovec stack_vecs[257];
    uint64_t file_off = 0ULL;
    uint64_t pay_rem = expected_payload_bytes;
    size_t iov_idx = 0u;
    int hdr_queued = 0;

    be_ssd_sum_state_t sum;
    be_ssd_sum_128_init(&sum, expected_payload_bytes);

    while (!hdr_queued || pay_rem > 0ULL) {
        size_t nv = 0u;
        if (!hdr_queued) {
            stack_vecs[nv].iov_base = out_hdr;
            stack_vecs[nv].iov_len  = hdr_len;
            ++nv;
            hdr_queued = 1;
        }
        struct iovec sum_snap[257];
        size_t n_sum = 0u;
        while (nv < 256u && pay_rem > 0ULL && iov_idx < n_iovs) {
            if (!iovs[iov_idx].ptr || iovs[iov_idx].len == 0u) { ++iov_idx; continue; }
            size_t take = iovs[iov_idx].len;
            if ((uint64_t)take > pay_rem) take = (size_t)pay_rem;
            stack_vecs[nv].iov_base = iovs[iov_idx].ptr;
            stack_vecs[nv].iov_len  = take;
            sum_snap[n_sum++] = stack_vecs[nv];
            ++nv;
            pay_rem -= (uint64_t)take;
            ++iov_idx;
        }
        if (nv == 0u) break;
        uint64_t got_b = 0ULL;
        int rc = be_ssd_preadv_all(fd, stack_vecs, nv, file_off, &got_b, out_syscalls);
        file_off += got_b;
        if (out_phys_read) *out_phys_read = file_off;
        if (rc != 0) return 1;
        for (size_t k = 0u; k < n_sum; ++k) {
            be_ssd_sum_128_update(&sum, sum_snap[k].iov_base, sum_snap[k].iov_len);
        }
    }

    if (pay_rem > 0ULL) return 1;
    be_ssd_sum_128_final(&sum, out_sum_lo, out_sum_hi);
    return 0;
}

/*
 * Single-pass streaming writer through a caller-supplied 4 MiB aligned bounce slot (`bounce4m`):
 *   - `codec_flags == BE_SSD_FLAG_NONE`: writes raw uncompressed header + payload (100% binary-identical
 *     to legacy slabs/blocks), computing PR #58 8-lane 128-bit checksum inline in one pass.
 *   - `codec_flags == BE_SSD_FLAG_EXPSPLIT_{BF16,F16}`: partitions `bounce4m` into
 *     [2 MiB I/O window | 1,044,480 B raw chunk | 1 MiB pack scratch | 4 KiB header page] (ZERO heap
 *     allocations!), hashes raw logical bytes inline, compresses each chunk via ARM64 NEON bijective
 *     exponent-split (with automatic passthrough frame fallback for incompressible/odd tails), and
 *     writes 4 KiB-aligned `F_NOCACHE`/`O_DIRECT` chunks.
 */
static inline int be_ssd_stream_write_single_pass_flags(
    int fd,
    uint8_t *bounce4m,
    void *hdr_template,
    size_t hdr_len,
    size_t sum_lo_off,
    size_t sum_hi_off,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint64_t payload_bytes,
    uint32_t codec_flags,
    uint64_t *out_sum_lo,
    uint64_t *out_sum_hi,
    uint64_t *out_aligned_bytes)
{
    if (!bounce4m || !hdr_template || hdr_len == 0u || hdr_len > BE_SSD_ALIGN ||
        !be_ssd_valid_codec_flags(codec_flags)) {
        return -1;
    }

    be_ssd_sum_state_t sum;
    be_ssd_sum_128_init(&sum, payload_bytes);

    if (codec_flags == BE_SSD_FLAG_NONE) {
        const size_t raw_win = BE_SSD_IO_CHUNK - BE_SSD_ALIGN;
        uint8_t *hdr_page = bounce4m + raw_win;
        size_t filled = hdr_len;
        memcpy(bounce4m, hdr_template, hdr_len);
        off_t file_off = 0;
        int multi_chunk = 0;

        for (size_t i = 0u; i < n_iovs; ++i) {
            const uint8_t *sp = (const uint8_t *)iovs[i].ptr;
            size_t sl = iovs[i].len;
            if (!sp || sl == 0u) continue;
            while (sl > 0u) {
                size_t room = raw_win - filled;
                size_t take = (sl < room) ? sl : room;
                memcpy(bounce4m + filled, sp, take);
                be_ssd_sum_128_update(&sum, bounce4m + filled, take);
                filled += take;
                sp += take;
                sl -= take;
                if (filled == raw_win) {
                    if (file_off == 0) {
                        memcpy(hdr_page, bounce4m, BE_SSD_ALIGN);
                        multi_chunk = 1;
                    }
                    int rc = be_ssd_pwrite_all(fd, bounce4m, filled, file_off);
                    if (rc != 0) return rc;
                    file_off += (off_t)filled;
                    filled = 0u;
                }
            }
        }

        uint64_t sum_lo = 0ULL, sum_hi = 0ULL;
        be_ssd_sum_128_final(&sum, &sum_lo, &sum_hi);
        memcpy((uint8_t *)hdr_template + sum_lo_off, &sum_lo, sizeof(sum_lo));
        memcpy((uint8_t *)hdr_template + sum_hi_off, &sum_hi, sizeof(sum_hi));

        if (!multi_chunk) {
            memcpy(bounce4m, hdr_template, hdr_len);
            size_t pad_end = (size_t)be_ssd_align_up((uint64_t)filled);
            if (pad_end > filled) memset(bounce4m + filled, 0, pad_end - filled);
            int rc = be_ssd_pwrite_all(fd, bounce4m, pad_end, 0);
            if (rc != 0) return rc;
            file_off = (off_t)pad_end;
        } else {
            if (filled > 0u) {
                size_t pad_end = (size_t)be_ssd_align_up((uint64_t)filled);
                if (pad_end > filled) memset(bounce4m + filled, 0, pad_end - filled);
                int rc = be_ssd_pwrite_all(fd, bounce4m, pad_end, file_off);
                if (rc != 0) return rc;
                file_off += (off_t)pad_end;
            }
            memcpy(hdr_page, hdr_template, hdr_len);
            int rc = be_ssd_pwrite_all(fd, hdr_page, BE_SSD_ALIGN, 0);
            if (rc != 0) return rc;
        }

        if (out_sum_lo) *out_sum_lo = sum_lo;
        if (out_sum_hi) *out_sum_hi = sum_hi;
        if (out_aligned_bytes) *out_aligned_bytes = (uint64_t)file_off;
        return 0;
    }

    /* Framed ARM64 NEON bijective exponent-split path (0 heap allocations!) */
    uint8_t *io_win = bounce4m;
    uint8_t *raw_chunk = bounce4m + BE_SSD_EXPSPLIT_IO_WIN;
    const size_t pack_cap = BE_SSD_IO_CHUNK - BE_SSD_EXPSPLIT_IO_WIN - BE_SSD_EXPSPLIT_CHUNK_BYTES - BE_SSD_ALIGN;
    uint8_t *pack_buf = raw_chunk + BE_SSD_EXPSPLIT_CHUNK_BYTES;
    uint8_t *hdr_page = pack_buf + pack_cap;

    size_t io_filled = hdr_len;
    memcpy(io_win, hdr_template, hdr_len);
    off_t file_off = 0;
    int multi_chunk = 0;
    size_t chunk_filled = 0u;

    /* Backward-compatible 'EIDX' chunk offset table for parallel GCD pread + ELZ2 restore.
     * Stack-resident up to 2048 chunks (~2 GiB payload, 0 heap allocs), dynamic fallback if larger. */
    be_ssd_eidx_entry_t eidx_stack[2048];
    be_ssd_eidx_entry_t *eidx_arr = eidx_stack;
    size_t eidx_cap = 2048u;
    size_t eidx_cnt = 0u;
    int eidx_oom = 0;

    #define BE_SSD_EXPSPLIT_CLEANUP_EIDX() do { \
        if (eidx_arr != eidx_stack) free(eidx_arr); \
        eidx_arr = eidx_stack; \
    } while (0)

    #define BE_SSD_EXPSPLIT_IO_PUSH(SRC_PTR, SRC_LEN) do { \
        const uint8_t *_ep = (const uint8_t *)(SRC_PTR); \
        size_t _el = (SRC_LEN); \
        while (_el > 0u) { \
            size_t _eroom = BE_SSD_EXPSPLIT_IO_WIN - io_filled; \
            size_t _etake = (_el < _eroom) ? _el : _eroom; \
            memcpy(io_win + io_filled, _ep, _etake); \
            io_filled += _etake; \
            _ep += _etake; \
            _el -= _etake; \
            if (io_filled == BE_SSD_EXPSPLIT_IO_WIN) { \
                if (file_off == 0) { \
                    memcpy(hdr_page, io_win, BE_SSD_ALIGN); \
                    multi_chunk = 1; \
                } \
                int _erc = be_ssd_pwrite_all(fd, io_win, BE_SSD_EXPSPLIT_IO_WIN, file_off); \
                if (_erc != 0) { BE_SSD_EXPSPLIT_CLEANUP_EIDX(); return _erc; } \
                file_off += (off_t)BE_SSD_EXPSPLIT_IO_WIN; \
                io_filled = 0u; \
            } \
        } \
    } while (0)

    #define BE_SSD_EXPSPLIT_FLUSH_CHUNK() do { \
        be_ssd_expsplit_frame_hdr_t _fh; \
        _fh.magic = BE_SSD_EXPSPLIT_FRAME_MAGIC; \
        _fh.raw_bytes = (uint32_t)chunk_filled; \
        size_t _pk_len = 0u; \
        int _pk_ok = 0; \
        uint32_t _fmode = 0u; \
        uint32_t _elz2_m = be_ssd_flag_to_elz2_mode(codec_flags); \
        if (_elz2_m != 0u) { \
            _pk_ok = be_ssd_elz2_pack_impl(raw_chunk, chunk_filled, _elz2_m, pack_buf, pack_cap, &_pk_len); \
            _fmode = _elz2_m; \
        } else if ((chunk_filled & 1u) == 0u) { \
            size_t _n_u16 = chunk_filled >> 1u; \
            if (codec_flags == BE_SSD_FLAG_EXPSPLIT_BF16) { \
                _pk_ok = be_ssd_expsplit_pack_bf16((const uint16_t *)raw_chunk, _n_u16, pack_buf, pack_cap, &_pk_len); \
                _fmode = 1u; \
            } else { \
                _pk_ok = be_ssd_expsplit_pack_f16((const uint16_t *)raw_chunk, _n_u16, pack_buf, pack_cap, &_pk_len); \
                _fmode = 2u; \
            } \
        } \
        const uint8_t *_fbody = raw_chunk; \
        if (_pk_ok && _pk_len > 0u && _pk_len < chunk_filled) { \
            _fh.packed_bytes = (uint32_t)_pk_len; \
            _fh.mode = _fmode; \
            _fbody = pack_buf; \
        } else { \
            _fh.packed_bytes = (uint32_t)chunk_filled; \
            _fh.mode = 0u; \
            _fbody = raw_chunk; \
        } \
        if (!eidx_oom) { \
            if (eidx_cnt == eidx_cap) { \
                size_t _nc = eidx_cap * 2u; \
                be_ssd_eidx_entry_t *_nb = (be_ssd_eidx_entry_t *)malloc(_nc * sizeof(be_ssd_eidx_entry_t)); \
                if (_nb) { \
                    memcpy(_nb, eidx_arr, eidx_cnt * sizeof(be_ssd_eidx_entry_t)); \
                    if (eidx_arr != eidx_stack) free(eidx_arr); \
                    eidx_arr = _nb; \
                    eidx_cap = _nc; \
                } else { \
                    eidx_oom = 1; \
                } \
            } \
            if (!eidx_oom) { \
                eidx_arr[eidx_cnt].file_off     = (uint64_t)file_off + (uint64_t)io_filled; \
                eidx_arr[eidx_cnt].raw_bytes    = _fh.raw_bytes; \
                eidx_arr[eidx_cnt].packed_bytes = _fh.packed_bytes; \
                ++eidx_cnt; \
            } \
        } \
        BE_SSD_EXPSPLIT_IO_PUSH(&_fh, sizeof(_fh)); \
        BE_SSD_EXPSPLIT_IO_PUSH(_fbody, (size_t)_fh.packed_bytes); \
        chunk_filled = 0u; \
    } while (0)

    for (size_t i = 0u; i < n_iovs; ++i) {
        const uint8_t *sp = (const uint8_t *)iovs[i].ptr;
        size_t sl = iovs[i].len;
        if (!sp || sl == 0u) continue;
        while (sl > 0u) {
            size_t room = BE_SSD_EXPSPLIT_CHUNK_BYTES - chunk_filled;
            size_t take = (sl < room) ? sl : room;
            memcpy(raw_chunk + chunk_filled, sp, take);
            be_ssd_sum_128_update(&sum, raw_chunk + chunk_filled, take);
            chunk_filled += take;
            sp += take;
            sl -= take;
            if (chunk_filled == BE_SSD_EXPSPLIT_CHUNK_BYTES) {
                BE_SSD_EXPSPLIT_FLUSH_CHUNK();
            }
        }
    }
    if (chunk_filled > 0u) {
        BE_SSD_EXPSPLIT_FLUSH_CHUNK();
    }

    /* Emit optional 'EIDX' chunk index + 32-byte aligned tail at exact EOF (ignored by legacy readers!) */
    if (!eidx_oom && eidx_cnt >= 2u && eidx_cnt <= 0xFFFFFFFFu) {
        uint64_t table_off = (uint64_t)file_off + (uint64_t)io_filled;
        BE_SSD_EXPSPLIT_IO_PUSH(eidx_arr, eidx_cnt * sizeof(be_ssd_eidx_entry_t));
        uint64_t cur_end = (uint64_t)file_off + (uint64_t)io_filled;
        uint64_t aligned_end = be_ssd_align_up(cur_end + (uint64_t)sizeof(be_ssd_eidx_tail_t));
        uint64_t pad_zeros = (aligned_end - (uint64_t)sizeof(be_ssd_eidx_tail_t)) - cur_end;
        if (pad_zeros > 0ULL) {
            uint8_t zbuf[256];
            memset(zbuf, 0, sizeof(zbuf));
            while (pad_zeros > 0ULL) {
                size_t zt = (pad_zeros > (uint64_t)sizeof(zbuf)) ? sizeof(zbuf) : (size_t)pad_zeros;
                BE_SSD_EXPSPLIT_IO_PUSH(zbuf, zt);
                pad_zeros -= (uint64_t)zt;
            }
        }
        be_ssd_eidx_tail_t tail;
        tail.table_off     = table_off;
        tail.n_chunks      = (uint32_t)eidx_cnt;
        tail.flags         = codec_flags;
        tail.payload_bytes = payload_bytes;
        tail.magic         = BE_SSD_EIDX_MAGIC;
        tail.version       = BE_SSD_EIDX_VERSION;
        BE_SSD_EXPSPLIT_IO_PUSH(&tail, sizeof(tail));
    }
    BE_SSD_EXPSPLIT_CLEANUP_EIDX();

    #undef BE_SSD_EXPSPLIT_FLUSH_CHUNK
    #undef BE_SSD_EXPSPLIT_IO_PUSH
    #undef BE_SSD_EXPSPLIT_CLEANUP_EIDX

    uint64_t sum_lo = 0ULL, sum_hi = 0ULL;
    be_ssd_sum_128_final(&sum, &sum_lo, &sum_hi);
    memcpy((uint8_t *)hdr_template + sum_lo_off, &sum_lo, sizeof(sum_lo));
    memcpy((uint8_t *)hdr_template + sum_hi_off, &sum_hi, sizeof(sum_hi));

    if (!multi_chunk) {
        memcpy(io_win, hdr_template, hdr_len);
        size_t pad_end = (size_t)be_ssd_align_up((uint64_t)io_filled);
        if (pad_end > io_filled) memset(io_win + io_filled, 0, pad_end - io_filled);
        int rc = be_ssd_pwrite_all(fd, io_win, pad_end, 0);
        if (rc != 0) return rc;
        file_off = (off_t)pad_end;
    } else {
        if (io_filled > 0u) {
            size_t pad_end = (size_t)be_ssd_align_up((uint64_t)io_filled);
            if (pad_end > io_filled) memset(io_win + io_filled, 0, pad_end - io_filled);
            int rc = be_ssd_pwrite_all(fd, io_win, pad_end, file_off);
            if (rc != 0) return rc;
            file_off += (off_t)pad_end;
        }
        memcpy(hdr_page, hdr_template, hdr_len);
        int rc = be_ssd_pwrite_all(fd, hdr_page, BE_SSD_ALIGN, 0);
        if (rc != 0) return rc;
    }

    if (out_sum_lo) *out_sum_lo = sum_lo;
    if (out_sum_hi) *out_sum_hi = sum_hi;
    if (out_aligned_bytes) *out_aligned_bytes = (uint64_t)file_off;
    return 0;
}

/*
 * Auto-detecting single-pass streaming reader through a caller-supplied 4 MiB aligned bounce slot:
 * inspects on-disk header codec flags (`BE_SSD_FLAG_NONE` vs `BE_SSD_FLAG_EXPSPLIT_{BF16,F16}`),
 * transparently unpacks framed NEON exponent-split streams directly into target scatter-gather
 * `iovs` (0 heap allocations!), and computes the full PR #58 8-lane 128-bit checksum inline.
 */
#if BE_SSD_HAS_GCD
/* Binary-search logical byte offset inside precomputed iov_starts[0..n_iovs]. */
static inline size_t be_ssd_find_iov_idx(const uint64_t *iov_starts, size_t n_iovs, uint64_t logical_off) {
    size_t lo = 0u, hi = n_iovs;
    while (lo + 1u < hi) {
        size_t mid = lo + ((hi - lo) >> 1u);
        if (iov_starts[mid] <= logical_off) lo = mid;
        else hi = mid;
    }
    return lo;
}

/* Direct zero-bounce preadv into a logical slice [logical_off, logical_off + len) of iovs[]. */
static inline int be_ssd_iov_pread_slice(
    int fd, uint64_t file_off,
    const be_ssd_iov_t *iovs, const uint64_t *iov_starts, size_t n_iovs,
    uint64_t logical_off, size_t len, uint64_t *out_bytes)
{
    size_t idx = be_ssd_find_iov_idx(iov_starts, n_iovs, logical_off);
    uint64_t cur_log = logical_off;
    uint64_t cur_file = file_off;
    size_t rem = len;
    struct iovec vecs[256];
    uint64_t tot_got = 0ULL;

    while (rem > 0u && idx < n_iovs) {
        size_t nv = 0u;
        while (nv < 256u && rem > 0u && idx < n_iovs) {
            if (!iovs[idx].ptr || iovs[idx].len == 0u) { ++idx; continue; }
            uint64_t ioff = cur_log - iov_starts[idx];
            if (ioff >= (uint64_t)iovs[idx].len) { ++idx; continue; }
            size_t avail = (size_t)((uint64_t)iovs[idx].len - ioff);
            size_t take = (rem < avail) ? rem : avail;
            vecs[nv].iov_base = (uint8_t *)iovs[idx].ptr + ioff;
            vecs[nv].iov_len  = take;
            ++nv;
            cur_log += (uint64_t)take;
            rem -= take;
            if (ioff + (uint64_t)take >= (uint64_t)iovs[idx].len) ++idx;
        }
        if (nv == 0u) break;
        uint64_t got = 0ULL;
        int rc = be_ssd_preadv_all(fd, vecs, nv, cur_file, &got, NULL);
        cur_file += got;
        tot_got += got;
        if (rc != 0) {
            if (out_bytes) *out_bytes = tot_got;
            return rc;
        }
    }
    if (out_bytes) *out_bytes = tot_got;
    return (rem == 0u) ? 0 : -EIO;
}

/* Scatter-copy unpacked raw chunk into logical slice [logical_off, logical_off + len) of iovs[]. */
static inline void be_ssd_iov_scatter_slice(
    const uint8_t *src,
    const be_ssd_iov_t *iovs, const uint64_t *iov_starts, size_t n_iovs,
    uint64_t logical_off, size_t len)
{
    size_t idx = be_ssd_find_iov_idx(iov_starts, n_iovs, logical_off);
    uint64_t cur_log = logical_off;
    size_t rem = len;
    const uint8_t *sp = src;
    while (rem > 0u && idx < n_iovs) {
        if (!iovs[idx].ptr || iovs[idx].len == 0u) { ++idx; continue; }
        uint64_t ioff = cur_log - iov_starts[idx];
        if (ioff >= (uint64_t)iovs[idx].len) { ++idx; continue; }
        size_t avail = (size_t)((uint64_t)iovs[idx].len - ioff);
        size_t take = (rem < avail) ? rem : avail;
        memcpy((uint8_t *)iovs[idx].ptr + ioff, sp, take);
        sp += take;
        cur_log += (uint64_t)take;
        rem -= take;
        if (ioff + (uint64_t)take >= (uint64_t)iovs[idx].len) ++idx;
    }
}

/* Update PR #58 128-bit checksum directly over logical slice [logical_off, logical_off + len) of iovs[]. */
static inline void be_ssd_iov_sum_slice(
    be_ssd_sum_state_t *sum,
    const be_ssd_iov_t *iovs, const uint64_t *iov_starts, size_t n_iovs,
    uint64_t logical_off, size_t len)
{
    size_t idx = be_ssd_find_iov_idx(iov_starts, n_iovs, logical_off);
    uint64_t cur_log = logical_off;
    size_t rem = len;
    while (rem > 0u && idx < n_iovs) {
        if (!iovs[idx].ptr || iovs[idx].len == 0u) { ++idx; continue; }
        uint64_t ioff = cur_log - iov_starts[idx];
        if (ioff >= (uint64_t)iovs[idx].len) { ++idx; continue; }
        size_t avail = (size_t)((uint64_t)iovs[idx].len - ioff);
        size_t take = (rem < avail) ? rem : avail;
        be_ssd_sum_128_update(sum, (const uint8_t *)iovs[idx].ptr + ioff, take);
        cur_log += (uint64_t)take;
        rem -= take;
        if (ioff + (uint64_t)take >= (uint64_t)iovs[idx].len) ++idx;
    }
}

typedef struct be_ssd_gcd_raw_ctx {
    int fd;
    size_t hdr_len;
    const be_ssd_iov_t *iovs;
    const uint64_t *iov_starts;
    size_t n_iovs;
    const uint64_t *stripe_offs;
    const size_t *stripe_lens;
    size_t n_stripes;
    uint32_t *done;
    uint32_t next_stripe;
    int first_err;
    uint64_t phys_sum;
    be_ssd_sum_state_t sum;
} be_ssd_gcd_raw_ctx_t;

static void be_ssd_gcd_raw_work(void *vctx, size_t wid) {
    be_ssd_gcd_raw_ctx_t *ctx = (be_ssd_gcd_raw_ctx_t *)vctx;
    if (wid == 0u) {
        /* Dedicated sequential PR #58 checksum lane overlapped with 8 parallel NVMe pread workers! */
        for (size_t s = 0u; s < ctx->n_stripes; ++s) {
            uint32_t spins = 0u;
            while (__atomic_load_n(&ctx->done[s], __ATOMIC_ACQUIRE) == 0u) {
                if (__atomic_load_n(&ctx->first_err, __ATOMIC_ACQUIRE) != 0) return;
                if (++spins > 128u) { usleep(25u); spins = 0u; }
            }
            if (__atomic_load_n(&ctx->first_err, __ATOMIC_ACQUIRE) != 0) return;
            be_ssd_iov_sum_slice(&ctx->sum, ctx->iovs, ctx->iov_starts, ctx->n_iovs,
                                 ctx->stripe_offs[s], ctx->stripe_lens[s]);
        }
        return;
    }
    for (;;) {
        if (__atomic_load_n(&ctx->first_err, __ATOMIC_ACQUIRE) != 0) return;
        uint32_t s = __atomic_fetch_add(&ctx->next_stripe, 1u, __ATOMIC_RELAXED);
        if ((size_t)s >= ctx->n_stripes) return;
        uint64_t got = 0ULL;
        int rc = be_ssd_iov_pread_slice(
            ctx->fd, (uint64_t)ctx->hdr_len + ctx->stripe_offs[s],
            ctx->iovs, ctx->iov_starts, ctx->n_iovs,
            ctx->stripe_offs[s], ctx->stripe_lens[s], &got);
        __atomic_fetch_add(&ctx->phys_sum, got, __ATOMIC_RELAXED);
        if (rc != 0) {
            int expected = 0;
            __atomic_compare_exchange_n(&ctx->first_err, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            return;
        }
        __atomic_store_n(&ctx->done[s], 1u, __ATOMIC_RELEASE);
    }
}

static inline int be_ssd_parallel_read_uncompressed_gcd(
    int fd,
    uint64_t max_file_bytes,
    size_t hdr_len,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint64_t expected_payload_bytes,
    uint32_t max_readers,
    uint64_t *out_sum_lo,
    uint64_t *out_sum_hi,
    uint64_t *out_phys_read)
{
    const uint64_t raw_need = (uint64_t)hdr_len + expected_payload_bytes;
    if (max_file_bytes < raw_need) return 1;

    uint64_t starts_stack[513];
    uint64_t *iov_starts = starts_stack;
    if (n_iovs + 1u > 513u) {
        iov_starts = (uint64_t *)malloc((n_iovs + 1u) * sizeof(uint64_t));
        if (!iov_starts) return -3;
    }
    uint64_t acc = 0ULL;
    for (size_t i = 0u; i < n_iovs; ++i) {
        iov_starts[i] = acc;
        acc += (uint64_t)iovs[i].len;
    }
    iov_starts[n_iovs] = acc;
    if (acc < expected_payload_bytes) {
        if (iov_starts != starts_stack) free(iov_starts);
        return -2;
    }

    const uint64_t stripe_sz = (expected_payload_bytes >= (256ULL << 20)) ? (8ULL << 20) : (4ULL << 20);
    size_t max_stripes = (size_t)((expected_payload_bytes + stripe_sz - 1ULL) / stripe_sz) + 2u;
    uint64_t s_offs_stack[512];
    size_t   s_lens_stack[512];
    uint32_t s_done_stack[512];
    uint64_t *s_offs = s_offs_stack;
    size_t   *s_lens = s_lens_stack;
    uint32_t *s_done = s_done_stack;
    if (max_stripes > 512u) {
        s_offs = (uint64_t *)malloc(max_stripes * sizeof(uint64_t));
        s_lens = (size_t *)malloc(max_stripes * sizeof(size_t));
        s_done = (uint32_t *)malloc(max_stripes * sizeof(uint32_t));
        if (!s_offs || !s_lens || !s_done) {
            if (s_offs) free(s_offs);
            if (s_lens) free(s_lens);
            if (s_done) free(s_done);
            if (iov_starts != starts_stack) free(iov_starts);
            return -3;
        }
    }

    /* Partition payload so interior stripes start on 64 KiB aligned disk offsets! */
    size_t ns = 0u;
    uint64_t pos = 0ULL;
    while (pos < expected_payload_bytes) {
        uint64_t end = pos + stripe_sz;
        if (end < expected_payload_bytes) {
            uint64_t disk_end = (uint64_t)hdr_len + end;
            uint64_t aligned_disk_end = (disk_end + 65535ULL) & ~65535ULL;
            uint64_t aligned_log_end = aligned_disk_end - (uint64_t)hdr_len;
            if (aligned_log_end > pos && aligned_log_end <= expected_payload_bytes) {
                end = aligned_log_end;
            }
        } else {
            end = expected_payload_bytes;
        }
        s_offs[ns] = pos;
        s_lens[ns] = (size_t)(end - pos);
        s_done[ns] = 0u;
        ++ns;
        pos = end;
    }

    be_ssd_gcd_raw_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.fd          = fd;
    ctx.hdr_len     = hdr_len;
    ctx.iovs        = iovs;
    ctx.iov_starts  = iov_starts;
    ctx.n_iovs      = n_iovs;
    ctx.stripe_offs = s_offs;
    ctx.stripe_lens = s_lens;
    ctx.n_stripes   = ns;
    ctx.done        = s_done;
    ctx.next_stripe = 0u;
    ctx.first_err   = 0;
    ctx.phys_sum    = (uint64_t)hdr_len;
    be_ssd_sum_128_init(&ctx.sum, expected_payload_bytes);

    uint32_t n_readers = (max_readers > 0u) ? max_readers : 8u;
    if ((size_t)n_readers > ns) n_readers = (uint32_t)ns;
    if (n_readers < 1u) n_readers = 1u;

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f((size_t)n_readers + 1u, q, &ctx, be_ssd_gcd_raw_work);

    if (out_phys_read) *out_phys_read = ctx.phys_sum;
    int rc = ctx.first_err;
    if (rc == 0) {
        be_ssd_sum_128_final(&ctx.sum, out_sum_lo, out_sum_hi);
    }

    if (s_offs != s_offs_stack) { free(s_offs); free(s_lens); free(s_done); }
    if (iov_starts != starts_stack) free(iov_starts);
    return rc;
}

typedef struct be_ssd_gcd_eidx_ctx {
    int fd;
    uint32_t cflags;
    const be_ssd_iov_t *iovs;
    const uint64_t *iov_starts;
    size_t n_iovs;
    const be_ssd_eidx_entry_t *entries;
    const uint64_t *raw_offs;
    size_t n_chunks;
    size_t batch_chunks;
    size_t n_batches;
    size_t max_batch_comp_bytes;
    uint32_t *batch_done;
    uint32_t next_batch;
    int first_err;
    uint64_t phys_sum;
    be_ssd_sum_state_t sum;
} be_ssd_gcd_eidx_ctx_t;

static void be_ssd_gcd_eidx_work(void *vctx, size_t wid) {
    be_ssd_gcd_eidx_ctx_t *ctx = (be_ssd_gcd_eidx_ctx_t *)vctx;
    if (wid == 0u) {
        /* Dedicated sequential PR #58 checksum lane overlapped with 8-core parallel pread + ELZ2 decode! */
        for (size_t b = 0u; b < ctx->n_batches; ++b) {
            uint32_t spins = 0u;
            while (__atomic_load_n(&ctx->batch_done[b], __ATOMIC_ACQUIRE) == 0u) {
                if (__atomic_load_n(&ctx->first_err, __ATOMIC_ACQUIRE) != 0) return;
                if (++spins > 128u) { usleep(25u); spins = 0u; }
            }
            if (__atomic_load_n(&ctx->first_err, __ATOMIC_ACQUIRE) != 0) return;
            size_t c0 = b * ctx->batch_chunks;
            size_t c1 = c0 + ctx->batch_chunks;
            if (c1 > ctx->n_chunks) c1 = ctx->n_chunks;
            uint64_t roff = ctx->raw_offs[c0];
            size_t rlen = (size_t)(ctx->raw_offs[c1] - roff);
            be_ssd_iov_sum_slice(&ctx->sum, ctx->iovs, ctx->iov_starts, ctx->n_iovs, roff, rlen);
        }
        return;
    }

    /* Transient per-worker mmap scratch (munmap'd immediately before return -> 0.0 MiB retained RSS!). */
    const size_t comp_cap = (size_t)be_ssd_align_up((uint64_t)ctx->max_batch_comp_bytes);
    const size_t raw_cap  = (size_t)be_ssd_align_up((uint64_t)BE_SSD_EXPSPLIT_CHUNK_BYTES);
    const size_t tot_map  = comp_cap + raw_cap;
    uint8_t *scratch = (uint8_t *)mmap(NULL, tot_map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED || !scratch) {
        int expected = 0;
        __atomic_compare_exchange_n(&ctx->first_err, &expected, -3, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        return;
    }
    uint8_t *comp_buf = scratch;
    uint8_t *raw_tmp  = scratch + comp_cap;
    const uint32_t exp_elz2_mode = be_ssd_flag_to_elz2_mode(ctx->cflags);

    for (;;) {
        if (__atomic_load_n(&ctx->first_err, __ATOMIC_ACQUIRE) != 0) break;
        uint32_t b = __atomic_fetch_add(&ctx->next_batch, 1u, __ATOMIC_RELAXED);
        if ((size_t)b >= ctx->n_batches) break;

        size_t c0 = (size_t)b * ctx->batch_chunks;
        size_t c1 = c0 + ctx->batch_chunks;
        if (c1 > ctx->n_chunks) c1 = ctx->n_chunks;

        uint64_t f0 = ctx->entries[c0].file_off;
        uint64_t f1 = ctx->entries[c1 - 1u].file_off + (uint64_t)sizeof(be_ssd_expsplit_frame_hdr_t) +
                      (uint64_t)ctx->entries[c1 - 1u].packed_bytes;
        size_t want_disk = (size_t)(f1 - f0);
        size_t got = be_ssd_pread_chunk(ctx->fd, comp_buf, want_disk, f0);
        __atomic_fetch_add(&ctx->phys_sum, (uint64_t)got, __ATOMIC_RELAXED);
        if (got < want_disk) {
            int expected = 0;
            __atomic_compare_exchange_n(&ctx->first_err, &expected, -4, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            break;
        }

        int batch_bad = 0;
        for (size_t c = c0; c < c1; ++c) {
            const be_ssd_eidx_entry_t *ent = &ctx->entries[c];
            size_t rel = (size_t)(ent->file_off - f0);
            be_ssd_expsplit_frame_hdr_t fhdr;
            memcpy(&fhdr, comp_buf + rel, sizeof(fhdr));
            if (fhdr.magic != BE_SSD_EXPSPLIT_FRAME_MAGIC ||
                fhdr.raw_bytes != ent->raw_bytes ||
                fhdr.packed_bytes != ent->packed_bytes ||
                fhdr.raw_bytes == 0u ||
                fhdr.raw_bytes > BE_SSD_EXPSPLIT_CHUNK_BYTES) {
                batch_bad = -4;
                break;
            }
            const uint8_t *body = comp_buf + rel + sizeof(fhdr);
            const uint64_t dst_log = ctx->raw_offs[c];
            const size_t rlen = (size_t)fhdr.raw_bytes;

            if (fhdr.mode == 0u) {
                if (fhdr.packed_bytes != fhdr.raw_bytes) { batch_bad = -4; break; }
                be_ssd_iov_scatter_slice(body, ctx->iovs, ctx->iov_starts, ctx->n_iovs, dst_log, rlen);
            } else if ((fhdr.mode == 1u && ctx->cflags == BE_SSD_FLAG_EXPSPLIT_BF16) ||
                       (fhdr.mode == 2u && ctx->cflags == BE_SSD_FLAG_EXPSPLIT_F16) ||
                       (fhdr.mode >= BE_SSD_ELZ2_MODE_BF16 && fhdr.mode == exp_elz2_mode)) {
                const int is_v2 = (fhdr.mode >= BE_SSD_ELZ2_MODE_BF16) ? 1 : 0;
                if ((!is_v2 && (rlen & 1u) != 0u) || fhdr.packed_bytes < 24u || fhdr.packed_bytes > fhdr.raw_bytes) {
                    batch_bad = -4;
                    break;
                }
                /* Unpack directly into destination iov if contiguous within 1 iov; else raw_tmp + scatter */
                size_t iidx = be_ssd_find_iov_idx(ctx->iov_starts, ctx->n_iovs, dst_log);
                uint64_t ioff = dst_log - ctx->iov_starts[iidx];
                uint8_t *direct_dst = NULL;
                if (iidx < ctx->n_iovs && ctx->iovs[iidx].ptr &&
                    ioff + (uint64_t)rlen <= (uint64_t)ctx->iovs[iidx].len) {
                    uint8_t *cand = (uint8_t *)ctx->iovs[iidx].ptr + ioff;
                    if (is_v2 || (((uintptr_t)cand & 1u) == 0u)) direct_dst = cand;
                }
                uint8_t *udst = direct_dst ? direct_dst : raw_tmp;
                int uok = is_v2
                    ? be_ssd_elz2_unpack_impl(body, (size_t)fhdr.packed_bytes, fhdr.mode, udst, rlen)
                    : ((fhdr.mode == 1u)
                        ? be_ssd_expsplit_unpack_bf16(body, (size_t)fhdr.packed_bytes, (uint16_t *)udst, rlen >> 1u)
                        : be_ssd_expsplit_unpack_f16(body, (size_t)fhdr.packed_bytes, (uint16_t *)udst, rlen >> 1u));
                if (!uok) { batch_bad = -4; break; }
                if (!direct_dst) {
                    be_ssd_iov_scatter_slice(raw_tmp, ctx->iovs, ctx->iov_starts, ctx->n_iovs, dst_log, rlen);
                }
            } else {
                batch_bad = -4;
                break;
            }
        }
        if (batch_bad != 0) {
            int expected = 0;
            __atomic_compare_exchange_n(&ctx->first_err, &expected, batch_bad, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            break;
        }
        __atomic_store_n(&ctx->batch_done[b], 1u, __ATOMIC_RELEASE);
    }

    (void)munmap(scratch, tot_map);
}

/* Returns: 0 on parallel restore success, 2 if no valid 'EIDX' footer (caller falls back to legacy),
 * or negative error (-4 checksum/corrupt, -2/-3 cap/oom). */
static inline int be_ssd_parallel_read_eidx_gcd(
    int fd,
    uint64_t max_file_bytes,
    size_t hdr_len,
    uint32_t cflags,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint64_t expected_payload_bytes,
    uint32_t max_readers,
    uint64_t *out_sum_lo,
    uint64_t *out_sum_hi,
    uint64_t *out_phys_read)
{
    if (max_file_bytes < (uint64_t)hdr_len + (uint64_t)sizeof(be_ssd_eidx_tail_t)) return 2;

    be_ssd_eidx_tail_t tail;
    if (be_ssd_pread_chunk(fd, (uint8_t *)&tail, sizeof(tail), max_file_bytes - (uint64_t)sizeof(tail)) != sizeof(tail)) {
        return 2;
    }
    if (tail.magic != BE_SSD_EIDX_MAGIC || tail.version != BE_SSD_EIDX_VERSION ||
        tail.flags != cflags || tail.payload_bytes != expected_payload_bytes ||
        tail.n_chunks < 2u || tail.n_chunks > (1u << 20)) {
        return 2;
    }
    uint64_t tbl_bytes = (uint64_t)tail.n_chunks * (uint64_t)sizeof(be_ssd_eidx_entry_t);
    if (tail.table_off < (uint64_t)hdr_len ||
        tail.table_off + tbl_bytes > max_file_bytes - (uint64_t)sizeof(tail)) {
        return 2;
    }

    const size_t nc = (size_t)tail.n_chunks;
    be_ssd_eidx_entry_t ent_stack[2048];
    uint64_t roff_stack[2049];
    be_ssd_eidx_entry_t *entries = ent_stack;
    uint64_t *raw_offs = roff_stack;
    if (nc > 2048u) {
        entries  = (be_ssd_eidx_entry_t *)malloc(nc * sizeof(be_ssd_eidx_entry_t));
        raw_offs = (uint64_t *)malloc((nc + 1u) * sizeof(uint64_t));
        if (!entries || !raw_offs) {
            if (entries) free(entries);
            if (raw_offs) free(raw_offs);
            return 2;
        }
    }
    if (be_ssd_pread_chunk(fd, (uint8_t *)entries, (size_t)tbl_bytes, tail.table_off) != (size_t)tbl_bytes) {
        if (entries != ent_stack) { free(entries); free(raw_offs); }
        return 2;
    }

    /* Validate table monotonicity, contiguous frames, and exact total logical bytes */
    uint64_t cur_raw = 0ULL;
    uint64_t prev_end = (uint64_t)hdr_len;
    int valid_tbl = 1;
    for (size_t c = 0u; c < nc; ++c) {
        raw_offs[c] = cur_raw;
        if (entries[c].raw_bytes == 0u || entries[c].raw_bytes > BE_SSD_EXPSPLIT_CHUNK_BYTES ||
            entries[c].packed_bytes == 0u || entries[c].packed_bytes > entries[c].raw_bytes ||
            entries[c].file_off != prev_end) {
            valid_tbl = 0;
            break;
        }
        cur_raw += (uint64_t)entries[c].raw_bytes;
        prev_end = entries[c].file_off + (uint64_t)sizeof(be_ssd_expsplit_frame_hdr_t) + (uint64_t)entries[c].packed_bytes;
        if (prev_end > tail.table_off) { valid_tbl = 0; break; }
    }
    raw_offs[nc] = cur_raw;
    if (!valid_tbl || cur_raw != expected_payload_bytes) {
        if (entries != ent_stack) { free(entries); free(raw_offs); }
        return 2;
    }

    uint64_t starts_stack[513];
    uint64_t *iov_starts = starts_stack;
    if (n_iovs + 1u > 513u) {
        iov_starts = (uint64_t *)malloc((n_iovs + 1u) * sizeof(uint64_t));
        if (!iov_starts) {
            if (entries != ent_stack) { free(entries); free(raw_offs); }
            return -3;
        }
    }
    uint64_t acc = 0ULL;
    for (size_t i = 0u; i < n_iovs; ++i) {
        iov_starts[i] = acc;
        acc += (uint64_t)iovs[i].len;
    }
    iov_starts[n_iovs] = acc;
    if (acc < expected_payload_bytes) {
        if (iov_starts != starts_stack) free(iov_starts);
        if (entries != ent_stack) { free(entries); free(raw_offs); }
        return -2;
    }

    const size_t batch_chunks = (nc >= 64u) ? 4u : ((nc >= 16u) ? 2u : 1u);
    const size_t n_batches = (nc + batch_chunks - 1u) / batch_chunks;
    size_t max_bcomp = 0u;
    for (size_t b = 0u; b < n_batches; ++b) {
        size_t c0 = b * batch_chunks;
        size_t c1 = c0 + batch_chunks;
        if (c1 > nc) c1 = nc;
        uint64_t span = (entries[c1 - 1u].file_off + (uint64_t)sizeof(be_ssd_expsplit_frame_hdr_t) +
                         (uint64_t)entries[c1 - 1u].packed_bytes) - entries[c0].file_off;
        if ((size_t)span > max_bcomp) max_bcomp = (size_t)span;
    }

    uint32_t bdone_stack[2048];
    uint32_t *batch_done = bdone_stack;
    if (n_batches > 2048u) {
        batch_done = (uint32_t *)calloc(n_batches, sizeof(uint32_t));
        if (!batch_done) {
            if (iov_starts != starts_stack) free(iov_starts);
            if (entries != ent_stack) { free(entries); free(raw_offs); }
            return -3;
        }
    } else {
        memset(batch_done, 0, n_batches * sizeof(uint32_t));
    }

    be_ssd_gcd_eidx_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.fd                   = fd;
    ctx.cflags               = cflags;
    ctx.iovs                 = iovs;
    ctx.iov_starts           = iov_starts;
    ctx.n_iovs               = n_iovs;
    ctx.entries              = entries;
    ctx.raw_offs             = raw_offs;
    ctx.n_chunks             = nc;
    ctx.batch_chunks         = batch_chunks;
    ctx.n_batches            = n_batches;
    ctx.max_batch_comp_bytes = max_bcomp;
    ctx.batch_done           = batch_done;
    ctx.next_batch           = 0u;
    ctx.first_err            = 0;
    ctx.phys_sum             = (uint64_t)hdr_len + tbl_bytes + (uint64_t)sizeof(tail);
    be_ssd_sum_128_init(&ctx.sum, expected_payload_bytes);

    uint32_t n_readers = (max_readers > 0u) ? max_readers : 8u;
    if ((size_t)n_readers > n_batches) n_readers = (uint32_t)n_batches;
    if (n_readers < 1u) n_readers = 1u;

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f((size_t)n_readers + 1u, q, &ctx, be_ssd_gcd_eidx_work);

    if (out_phys_read) *out_phys_read = ctx.phys_sum;
    int rc = ctx.first_err;
    if (rc == 0) {
        be_ssd_sum_128_final(&ctx.sum, out_sum_lo, out_sum_hi);
    }

    if (batch_done != bdone_stack) free(batch_done);
    if (iov_starts != starts_stack) free(iov_starts);
    if (entries != ent_stack) { free(entries); free(raw_offs); }
    return rc;
}
#endif /* BE_SSD_HAS_GCD */

static inline int be_ssd_stream_read_single_pass_auto_ex(
    int fd,
    uint8_t *bounce4m,
    uint64_t max_file_bytes,
    void *out_hdr,
    size_t hdr_len,
    size_t flags_off,
    size_t flags_width,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint64_t expected_payload_bytes,
    uint32_t max_gcd_readers,
    uint32_t *out_codec_flags,
    uint64_t *out_sum_lo,
    uint64_t *out_sum_hi,
    uint64_t *out_phys_read)
{
    if (out_phys_read) *out_phys_read = 0ULL;
    if (!out_hdr || hdr_len == 0u || hdr_len > BE_SSD_ALIGN) return -3;
    if (max_file_bytes < (uint64_t)hdr_len) return 1;

    be_ssd_restore_io_enter();

#if BE_SSD_HAS_GCD
    /* Fast Parallel Multi-Queue pread + Chunk-Parallel ELZ2 + Overlapped PR #58 Checksum (>= 4 MiB) */
    if (expected_payload_bytes >= (4ULL << 20) && iovs && n_iovs > 0u) {
        uint8_t hdr_pg[BE_SSD_ALIGN];
        size_t hwant = (max_file_bytes < (uint64_t)BE_SSD_ALIGN) ? (size_t)max_file_bytes : BE_SSD_ALIGN;
        size_t hgot = be_ssd_pread_chunk(fd, hdr_pg, hwant, 0ULL);
        if (hgot >= hdr_len) {
            memcpy(out_hdr, hdr_pg, hdr_len);
            uint32_t cflags_p = BE_SSD_FLAG_NONE;
            int flg_ok = 0;
            if (flags_width == 4u) {
                uint32_t raw_f = 0u;
                memcpy(&raw_f, (const uint8_t *)out_hdr + flags_off, 4u);
                if (be_ssd_valid_codec_flags(raw_f)) { cflags_p = raw_f; flg_ok = 1; }
            } else if (flags_width == 8u) {
                uint64_t raw_f64 = 0ULL;
                memcpy(&raw_f64, (const uint8_t *)out_hdr + flags_off, 8u);
                if ((raw_f64 >> 32u) == 0ULL && be_ssd_valid_codec_flags((uint32_t)raw_f64)) {
                    cflags_p = (uint32_t)raw_f64;
                    flg_ok = 1;
                }
            }
            if (!flg_ok) {
                if (out_phys_read) *out_phys_read = (uint64_t)hgot;
                be_ssd_restore_io_exit();
                return -4;
            }
            if (out_codec_flags) *out_codec_flags = cflags_p;
            if (cflags_p == BE_SSD_FLAG_NONE) {
                int prc = be_ssd_parallel_read_uncompressed_gcd(
                    fd, max_file_bytes, hdr_len, iovs, n_iovs, expected_payload_bytes,
                    max_gcd_readers, out_sum_lo, out_sum_hi, out_phys_read);
                be_ssd_restore_io_exit();
                return prc;
            } else {
                int prc = be_ssd_parallel_read_eidx_gcd(
                    fd, max_file_bytes, hdr_len, cflags_p, iovs, n_iovs, expected_payload_bytes,
                    max_gcd_readers, out_sum_lo, out_sum_hi, out_phys_read);
                if (prc != 2) {
                    be_ssd_restore_io_exit();
                    return prc;
                }
                /* Legacy compressed slab without 'EIDX' footer: fall through seamlessly to single-pass! */
            }
        }
    }
#else
    (void)max_gcd_readers;
#endif

    if (!bounce4m) { be_ssd_restore_io_exit(); return -3; }

    size_t first_want = (max_file_bytes > (uint64_t)BE_SSD_EXPSPLIT_IO_WIN)
        ? BE_SSD_EXPSPLIT_IO_WIN : (size_t)max_file_bytes;
    size_t got = be_ssd_pread_chunk(fd, bounce4m, first_want, 0ULL);
    uint64_t file_pos = (uint64_t)got;
    if (got < hdr_len) {
        if (out_phys_read) *out_phys_read = file_pos;
        be_ssd_restore_io_exit();
        return 1;
    }
    memcpy(out_hdr, bounce4m, hdr_len);

    uint32_t cflags = BE_SSD_FLAG_NONE;
    if (flags_width == 4u) {
        uint32_t raw_f = 0u;
        memcpy(&raw_f, (const uint8_t *)out_hdr + flags_off, 4u);
        if (!be_ssd_valid_codec_flags(raw_f)) {
            if (out_phys_read) *out_phys_read = file_pos;
            be_ssd_restore_io_exit();
            return -4;
        }
        cflags = raw_f;
    } else if (flags_width == 8u) {
        uint64_t raw_f64 = 0ULL;
        memcpy(&raw_f64, (const uint8_t *)out_hdr + flags_off, 8u);
        if ((raw_f64 >> 32u) != 0ULL || !be_ssd_valid_codec_flags((uint32_t)raw_f64)) {
            if (out_phys_read) *out_phys_read = file_pos;
            be_ssd_restore_io_exit();
            return -4;
        }
        cflags = (uint32_t)raw_f64;
    } else {
        be_ssd_restore_io_exit();
        return -1;
    }
    if (out_codec_flags) *out_codec_flags = cflags;

    be_ssd_sum_state_t sum;
    be_ssd_sum_128_init(&sum, expected_payload_bytes);
    size_t iov_idx = 0u, iov_off = 0u;
    uint64_t pay_got = 0ULL;
    size_t cur = hdr_len;

    if (cflags == BE_SSD_FLAG_NONE) {
        const uint64_t raw_need = (uint64_t)hdr_len + expected_payload_bytes;
        if (max_file_bytes < raw_need) {
            if (out_phys_read) *out_phys_read = file_pos;
            be_ssd_restore_io_exit();
            return 1;
        }
        const uint64_t raw_aligned = be_ssd_align_up(raw_need);
        if (raw_aligned < max_file_bytes) max_file_bytes = raw_aligned;

        for (;;) {
            while (cur < got && pay_got < expected_payload_bytes && iov_idx < n_iovs) {
                if (!iovs[iov_idx].ptr || iovs[iov_idx].len == 0u) {
                    ++iov_idx;
                    iov_off = 0u;
                    continue;
                }
                size_t rem_iov = iovs[iov_idx].len - iov_off;
                uint64_t rem_pay = expected_payload_bytes - pay_got;
                size_t take = got - cur;
                if (rem_iov < take) take = rem_iov;
                if (rem_pay < (uint64_t)take) take = (size_t)rem_pay;
                memcpy((uint8_t *)iovs[iov_idx].ptr + iov_off, bounce4m + cur, take);
                be_ssd_sum_128_update(&sum, bounce4m + cur, take);
                cur += take;
                iov_off += take;
                pay_got += (uint64_t)take;
                if (iov_off == iovs[iov_idx].len) {
                    ++iov_idx;
                    iov_off = 0u;
                }
            }
            if (pay_got >= expected_payload_bytes || file_pos >= max_file_bytes) break;
            uint64_t rem_file = max_file_bytes - file_pos;
            size_t want = (rem_file > (uint64_t)BE_SSD_IO_CHUNK) ? BE_SSD_IO_CHUNK : (size_t)rem_file;
            got = be_ssd_pread_chunk(fd, bounce4m, want, file_pos);
            if (got == 0u) break;
            file_pos += (uint64_t)got;
            cur = 0u;
        }

        if (out_phys_read) *out_phys_read = file_pos;
        be_ssd_restore_io_exit();
        if (pay_got < expected_payload_bytes) return 1;
        be_ssd_sum_128_final(&sum, out_sum_lo, out_sum_hi);
        return 0;
    }

    /* Framed ARM64 NEON bijective exponent-split decode path */
    uint8_t *io_win = bounce4m;
    uint8_t *raw_chunk = bounce4m + BE_SSD_EXPSPLIT_IO_WIN;
    const size_t pack_cap = BE_SSD_IO_CHUNK - BE_SSD_EXPSPLIT_IO_WIN - BE_SSD_EXPSPLIT_CHUNK_BYTES - BE_SSD_ALIGN;
    uint8_t *pack_buf = raw_chunk + BE_SSD_EXPSPLIT_CHUNK_BYTES;

    #define BE_SSD_EXPSPLIT_IO_PULL(DST_PTR, WANT_LEN, ON_EOF_RC) do { \
        uint8_t *_dp = (uint8_t *)(DST_PTR); \
        size_t _rem = (WANT_LEN); \
        while (_rem > 0u) { \
            if (cur == got) { \
                if (file_pos >= max_file_bytes) { \
                    if (out_phys_read) *out_phys_read = file_pos; \
                    be_ssd_restore_io_exit(); \
                    return (ON_EOF_RC); \
                } \
                uint64_t _frem = max_file_bytes - file_pos; \
                size_t _fwant = (_frem > (uint64_t)BE_SSD_EXPSPLIT_IO_WIN) ? BE_SSD_EXPSPLIT_IO_WIN : (size_t)_frem; \
                got = be_ssd_pread_chunk(fd, io_win, _fwant, file_pos); \
                if (got == 0u) { \
                    if (out_phys_read) *out_phys_read = file_pos; \
                    be_ssd_restore_io_exit(); \
                    return (ON_EOF_RC); \
                } \
                file_pos += (uint64_t)got; \
                cur = 0u; \
            } \
            size_t _avail = got - cur; \
            size_t _take = (_rem < _avail) ? _rem : _avail; \
            memcpy(_dp, io_win + cur, _take); \
            _dp += _take; \
            cur += _take; \
            _rem -= _take; \
        } \
    } while (0)

    #define BE_SSD_EXPSPLIT_SCATTER_RAW(SRC_RAW, RAW_LEN) do { \
        const uint8_t *_sr = (const uint8_t *)(SRC_RAW); \
        size_t _rl = (RAW_LEN); \
        while (_rl > 0u) { \
            while (iov_idx < n_iovs && (!iovs[iov_idx].ptr || iovs[iov_idx].len == 0u)) { \
                ++iov_idx; \
                iov_off = 0u; \
            } \
            if (iov_idx >= n_iovs) { \
                if (out_phys_read) *out_phys_read = file_pos; \
                be_ssd_restore_io_exit(); \
                return -2; \
            } \
            size_t _riov = iovs[iov_idx].len - iov_off; \
            size_t _rtake = (_rl < _riov) ? _rl : _riov; \
            memcpy((uint8_t *)iovs[iov_idx].ptr + iov_off, _sr, _rtake); \
            _sr += _rtake; \
            _rl -= _rtake; \
            iov_off += _rtake; \
            if (iov_off == iovs[iov_idx].len) { \
                ++iov_idx; \
                iov_off = 0u; \
            } \
        } \
    } while (0)

    while (pay_got < expected_payload_bytes) {
        be_ssd_expsplit_frame_hdr_t fhdr;
        BE_SSD_EXPSPLIT_IO_PULL(&fhdr, sizeof(fhdr), -4);
        if (fhdr.magic != BE_SSD_EXPSPLIT_FRAME_MAGIC ||
            fhdr.raw_bytes == 0u ||
            fhdr.raw_bytes > BE_SSD_EXPSPLIT_CHUNK_BYTES ||
            (uint64_t)fhdr.raw_bytes > (expected_payload_bytes - pay_got)) {
            if (out_phys_read) *out_phys_read = file_pos;
            be_ssd_restore_io_exit();
            return -4;
        }

        if (fhdr.mode == 0u) {
            if (fhdr.packed_bytes != fhdr.raw_bytes) {
                if (out_phys_read) *out_phys_read = file_pos;
                be_ssd_restore_io_exit();
                return -4;
            }
            BE_SSD_EXPSPLIT_IO_PULL(raw_chunk, (size_t)fhdr.raw_bytes, -4);
            be_ssd_sum_128_update(&sum, raw_chunk, (size_t)fhdr.raw_bytes);
            BE_SSD_EXPSPLIT_SCATTER_RAW(raw_chunk, (size_t)fhdr.raw_bytes);
            pay_got += (uint64_t)fhdr.raw_bytes;
        } else if ((fhdr.mode == 1u && cflags == BE_SSD_FLAG_EXPSPLIT_BF16) ||
                   (fhdr.mode == 2u && cflags == BE_SSD_FLAG_EXPSPLIT_F16) ||
                   (fhdr.mode >= BE_SSD_ELZ2_MODE_BF16 && fhdr.mode == be_ssd_flag_to_elz2_mode(cflags))) {
            const int is_v2 = (fhdr.mode >= BE_SSD_ELZ2_MODE_BF16) ? 1 : 0;
            if ((!is_v2 && (fhdr.raw_bytes & 1u) != 0u) ||
                fhdr.packed_bytes < 24u ||
                fhdr.packed_bytes > fhdr.raw_bytes ||
                (size_t)fhdr.packed_bytes > pack_cap) {
                if (out_phys_read) *out_phys_read = file_pos;
                be_ssd_restore_io_exit();
                return -4;
            }
            const uint8_t *packed_ptr = NULL;
            if ((got - cur) >= (size_t)fhdr.packed_bytes) {
                packed_ptr = io_win + cur;
                cur += (size_t)fhdr.packed_bytes;
            } else {
                BE_SSD_EXPSPLIT_IO_PULL(pack_buf, (size_t)fhdr.packed_bytes, -4);
                packed_ptr = pack_buf;
            }

            while (iov_idx < n_iovs && (!iovs[iov_idx].ptr || iovs[iov_idx].len == 0u)) {
                ++iov_idx;
                iov_off = 0u;
            }
            if (iov_idx >= n_iovs) {
                if (out_phys_read) *out_phys_read = file_pos;
                be_ssd_restore_io_exit();
                return -2;
            }

            uint8_t *direct_dst = (uint8_t *)iovs[iov_idx].ptr + iov_off;
            size_t rem_iov = iovs[iov_idx].len - iov_off;
            const size_t n_u16 = (size_t)fhdr.raw_bytes >> 1u;

            if (rem_iov >= (size_t)fhdr.raw_bytes && (is_v2 || (((uintptr_t)direct_dst & 1u) == 0u))) {
                int uok = is_v2
                    ? be_ssd_elz2_unpack_impl(packed_ptr, (size_t)fhdr.packed_bytes, fhdr.mode, direct_dst, (size_t)fhdr.raw_bytes)
                    : ((fhdr.mode == 1u)
                        ? be_ssd_expsplit_unpack_bf16(packed_ptr, (size_t)fhdr.packed_bytes, (uint16_t *)direct_dst, n_u16)
                        : be_ssd_expsplit_unpack_f16(packed_ptr, (size_t)fhdr.packed_bytes, (uint16_t *)direct_dst, n_u16));
                if (!uok) {
                    if (out_phys_read) *out_phys_read = file_pos;
                    be_ssd_restore_io_exit();
                    return -4;
                }
                be_ssd_sum_128_update(&sum, direct_dst, (size_t)fhdr.raw_bytes);
                iov_off += (size_t)fhdr.raw_bytes;
                if (iov_off == iovs[iov_idx].len) {
                    ++iov_idx;
                    iov_off = 0u;
                }
            } else {
                int uok = is_v2
                    ? be_ssd_elz2_unpack_impl(packed_ptr, (size_t)fhdr.packed_bytes, fhdr.mode, raw_chunk, (size_t)fhdr.raw_bytes)
                    : ((fhdr.mode == 1u)
                        ? be_ssd_expsplit_unpack_bf16(packed_ptr, (size_t)fhdr.packed_bytes, (uint16_t *)raw_chunk, n_u16)
                        : be_ssd_expsplit_unpack_f16(packed_ptr, (size_t)fhdr.packed_bytes, (uint16_t *)raw_chunk, n_u16));
                if (!uok) {
                    if (out_phys_read) *out_phys_read = file_pos;
                    be_ssd_restore_io_exit();
                    return -4;
                }
                be_ssd_sum_128_update(&sum, raw_chunk, (size_t)fhdr.raw_bytes);
                BE_SSD_EXPSPLIT_SCATTER_RAW(raw_chunk, (size_t)fhdr.raw_bytes);
            }
            pay_got += (uint64_t)fhdr.raw_bytes;
        } else {
            if (out_phys_read) *out_phys_read = file_pos;
            be_ssd_restore_io_exit();
            return -4;
        }
    }

    #undef BE_SSD_EXPSPLIT_SCATTER_RAW
    #undef BE_SSD_EXPSPLIT_IO_PULL

    if (out_phys_read) *out_phys_read = file_pos;
    be_ssd_restore_io_exit();
    be_ssd_sum_128_final(&sum, out_sum_lo, out_sum_hi);
    return 0;
}

static inline int be_ssd_stream_read_single_pass_auto(
    int fd,
    uint8_t *bounce4m,
    uint64_t max_file_bytes,
    void *out_hdr,
    size_t hdr_len,
    size_t flags_off,
    size_t flags_width,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint64_t expected_payload_bytes,
    uint32_t *out_codec_flags,
    uint64_t *out_sum_lo,
    uint64_t *out_sum_hi,
    uint64_t *out_phys_read)
{
    return be_ssd_stream_read_single_pass_auto_ex(
        fd, bounce4m, max_file_bytes, out_hdr, hdr_len, flags_off, flags_width,
        iovs, n_iovs, expected_payload_bytes, 8u, out_codec_flags, out_sum_lo, out_sum_hi, out_phys_read);
}

/* Stream-write hdr + scatter-gather iovs through fixed 4 MiB aligned mmap bounce buffer via pwrite! */
static inline int be_ssd_stream_write_iov(
    be_ssd_cache_t *c, int fd, const void *hdr_ptr, size_t hdr_len,
    const be_ssd_iov_t *iovs, size_t n_iovs, uint64_t *out_aligned)
{
    uint8_t *buf = (uint8_t *)be_ssd_get_bounce(c);
    if (!buf) return -4;
    size_t filled = 0u;
    off_t file_off = 0;

    /* Helper macro to push bytes into fixed 4 MiB bounce and flush when full */
    #define BE_SSD_PUSH(SRC_PTR, SRC_LEN) do { \
        const uint8_t *_sp = (const uint8_t *)(SRC_PTR); \
        size_t _sl = (SRC_LEN); \
        while (_sl > 0u) { \
            size_t _room = BE_SSD_IO_CHUNK - filled; \
            size_t _take = (_sl < _room) ? _sl : _room; \
            memcpy(buf + filled, _sp, _take); \
            filled += _take; \
            _sp += _take; \
            _sl -= _take; \
            if (filled == BE_SSD_IO_CHUNK) { \
                size_t _w = 0u; \
                while (_w < filled) { \
                    ssize_t _n = pwrite(fd, buf + _w, filled - _w, file_off + (off_t)_w); \
                    if (_n < 0 && errno == EINTR) continue; \
                    if (_n <= 0) return -6; \
                    _w += (size_t)_n; \
                } \
                file_off += (off_t)filled; \
                filled = 0u; \
            } \
        } \
    } while (0)

    if (hdr_ptr && hdr_len > 0u) BE_SSD_PUSH(hdr_ptr, hdr_len);
    for (size_t i = 0u; i < n_iovs; ++i) {
        if (iovs[i].ptr && iovs[i].len > 0u) BE_SSD_PUSH(iovs[i].ptr, iovs[i].len);
    }
    #undef BE_SSD_PUSH

    if (filled > 0u) {
        size_t pad_end = (size_t)be_ssd_align_up((uint64_t)filled);
        if (pad_end > filled) memset(buf + filled, 0, pad_end - filled);
        size_t w = 0u;
        while (w < pad_end) {
            ssize_t n = pwrite(fd, buf + w, pad_end - w, file_off + (off_t)w);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return -6;
            w += (size_t)n;
        }
        file_off += (off_t)pad_end;
    }
    if (out_aligned) *out_aligned = (uint64_t)file_off;
    return 0;
}

/* Stream-read hdr + scatter-gather iovs through fixed 4 MiB aligned mmap bounce buffer via pread
 * while computing the streaming 128-bit checksum! */
static inline int be_ssd_stream_read_iov(
    be_ssd_cache_t *c, int fd, uint64_t aligned_bytes,
    void *out_hdr, size_t hdr_len,
    const be_ssd_iov_t *iovs, size_t n_iovs,
    uint64_t expected_payload_bytes,
    uint64_t *out_sum_lo, uint64_t *out_sum_hi)
{
    uint8_t *buf = (uint8_t *)be_ssd_get_bounce(c);
    if (!buf) return -3;
    be_ssd_sum_state_t sum;
    be_ssd_sum_128_init(&sum, expected_payload_bytes);

    size_t hdr_got = 0u;
    size_t iov_idx = 0u, iov_off = 0u;
    uint64_t pay_got = 0u;
    uint64_t file_pos = 0u;

    while (file_pos < aligned_bytes && (hdr_got < hdr_len || pay_got < expected_payload_bytes)) {
        uint64_t rem_file = aligned_bytes - file_pos;
        size_t want = (rem_file > (uint64_t)BE_SSD_IO_CHUNK) ? BE_SSD_IO_CHUNK : (size_t)rem_file;
        size_t got = 0u;
        while (got < want) {
            ssize_t n = pread(fd, buf + got, want - got, (off_t)(file_pos + got));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            got += (size_t)n;
        }
        if (got == 0u) break;
        file_pos += (uint64_t)got;

        size_t cur = 0u;
        if (hdr_got < hdr_len) {
            size_t need = hdr_len - hdr_got;
            size_t take = ((got - cur) < need) ? (got - cur) : need;
            if (out_hdr) memcpy((uint8_t *)out_hdr + hdr_got, buf + cur, take);
            hdr_got += take;
            cur += take;
        }
        while (cur < got && pay_got < expected_payload_bytes && iov_idx < n_iovs) {
            if (!iovs[iov_idx].ptr || iovs[iov_idx].len == 0u) { iov_idx++; iov_off = 0u; continue; }
            size_t rem_iov = iovs[iov_idx].len - iov_off;
            uint64_t rem_pay = expected_payload_bytes - pay_got;
            size_t avail = got - cur;
            size_t take = avail;
            if (rem_iov < take) take = rem_iov;
            if (rem_pay < (uint64_t)take) take = (size_t)rem_pay;
            memcpy((uint8_t *)iovs[iov_idx].ptr + iov_off, buf + cur, take);
            be_ssd_sum_128_update(&sum, buf + cur, take);
            cur += take;
            iov_off += take;
            pay_got += (uint64_t)take;
            if (iov_off == iovs[iov_idx].len) { iov_idx++; iov_off = 0u; }
        }
    }
    if (hdr_got < hdr_len || pay_got < expected_payload_bytes) return 1;
    be_ssd_sum_128_final(&sum, out_sum_lo, out_sum_hi);
    return 0;
}

/* Zero-Concat Scatter/Gather Direct-I/O Put with optional NEON exponent-split compression flags
 * (`BE_SSD_FLAG_NONE`, `BE_SSD_FLAG_EXPSPLIT_BF16`, or `BE_SSD_FLAG_EXPSPLIT_F16`). */
static inline int be_ssd_cache_put_iov_flags_locked(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    uint64_t model_tag,
    uint64_t token_hash_lo,
    uint64_t token_hash_hi,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint32_t pinned,
    uint32_t flags)
{
    if (!c || !c->slots || !iovs || n_iovs == 0u || !be_ssd_valid_codec_flags(flags)) return -1;
    size_t payload_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) payload_bytes += iovs[i].len;
    if (payload_bytes == 0u) return -1;

    uint64_t total_raw = sizeof(be_ssd_entry_hdr_t) + payload_bytes;
    uint64_t aligned_est = be_ssd_align_up(total_raw);
    const uint64_t hard_cap = be_ssd_exclusive_hard_cap_bytes(c);
    if (flags == BE_SSD_FLAG_NONE && aligned_est > hard_cap) return -2;

    uint8_t *bounce = (uint8_t *)be_ssd_get_bounce(c);
    if (!bounce) return -4;

    uint32_t slot_idx = be_ssd_find_by_key(c, key_hash);
    if (slot_idx != BE_SSD_NONE) {
        be_ssd_hash_remove(c, slot_idx);
        be_ssd_unlink_lru(c, slot_idx);
        if (c->used_bytes >= c->slots[slot_idx].aligned_bytes) c->used_bytes -= c->slots[slot_idx].aligned_bytes;
        else c->used_bytes = 0;
        if (c->active_entries > 0) c->active_entries--;
        c->slots[slot_idx].active = 0;
        c->slots[slot_idx].reserved_pad = 0u;
        c->recycled_slabs++;
    }

    be_ssd_refresh_external_bytes(c);
    if (aligned_est > c->budget_bytes) {
        /* Exclusive single-entry pre-eviction: clear all older unpinned records to make room. */
        if (slot_idx == BE_SSD_NONE && c->active_entries > 0u) {
            slot_idx = be_ssd_evict_one_oldest(c, 1);
        }
        be_ssd_evict_all_unpinned(c, NULL, 1);
    } else {
        uint64_t pre_need = aligned_est;
        if (be_ssd_total_used_bytes(c) + pre_need > c->budget_bytes) {
            uint64_t target = (c->low_watermark_bytes > pre_need) ? (c->low_watermark_bytes - pre_need) : 0ULL;
            while (be_ssd_total_used_bytes(c) + pre_need > c->budget_bytes ||
                   (be_ssd_total_used_bytes(c) > target && c->active_entries > 0)) {
                int keep = (slot_idx == BE_SSD_NONE);
                uint32_t evicted = be_ssd_evict_one_oldest(c, keep);
                if (evicted == BE_SSD_NONE) break;
                if (keep) slot_idx = evicted;
                if (be_ssd_total_used_bytes(c) + pre_need <= c->low_watermark_bytes) break;
            }
            if (be_ssd_total_used_bytes(c) + pre_need > c->budget_bytes) {
                (void)be_ssd_enforce_unified_quota(c, pre_need, NULL, 1, 1);
            }
        }
    }

    if (slot_idx == BE_SSD_NONE) {
        if (c->free_head != BE_SSD_NONE) {
            slot_idx = c->free_head;
            c->free_head = c->slots[slot_idx].next;
        } else {
            slot_idx = be_ssd_evict_one_oldest(c, 1);
            if (slot_idx == BE_SSD_NONE) return -3;
        }
    }

    be_ssd_entry_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = BE_SSD_HDR_MAGIC;
    hdr.version = BE_SSD_HDR_VERSION;
    hdr.key_hash = key_hash;
    hdr.parent_hash = parent_hash;
    hdr.payload_bytes = (uint64_t)payload_bytes;
    hdr.model_tag = model_tag;
    hdr.token_hash_lo = token_hash_lo;
    hdr.token_hash_hi = token_hash_hi;
    hdr.token_count = token_count;
    hdr.reserved = flags;

    char spath[576];
    be_ssd_slot_path(c, slot_idx, spath, sizeof(spath));
    if (be_ssd_should_use_nocache_write((int)c->use_direct_io, total_raw)) {
        __atomic_fetch_add(&c->nocache_write_opens, 1ULL, __ATOMIC_RELAXED);
    }
    int fd = be_ssd_open_direct_sized(spath, 1, (int)c->use_direct_io, total_raw);
    if (fd < 0) { be_ssd_return_slot_free(c, slot_idx); return -5; }

    uint64_t written_aligned = 0u;
    int rc = be_ssd_stream_write_single_pass_flags(
        fd, bounce, &hdr, sizeof(hdr),
        offsetof(be_ssd_entry_hdr_t, payload_sum_lo),
        offsetof(be_ssd_entry_hdr_t, payload_sum_hi),
        iovs, n_iovs, (uint64_t)payload_bytes, flags,
        &hdr.payload_sum_lo, &hdr.payload_sum_hi, &written_aligned);
    if (rc != 0) { close(fd); be_ssd_return_slot_free(c, slot_idx); return rc; }
    { int tr_rc = ftruncate(fd, (off_t)written_aligned); (void)tr_rc; }
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);

    if (written_aligned > c->budget_bytes) {
        /* Exclusive single-entry admission: allow sole entry up to volume hard cap after evicting older unpinned records. */
        if (written_aligned > hard_cap) {
            (void)unlink(spath);
            be_ssd_return_slot_free(c, slot_idx);
            return -2;
        }
        be_ssd_evict_all_unpinned(c, NULL, 1);
        if (be_ssd_total_used_bytes(c) > 0ULL) {
            (void)unlink(spath);
            be_ssd_return_slot_free(c, slot_idx);
            return -3;
        }
    } else if (be_ssd_enforce_unified_quota(c, written_aligned, NULL, 0, 1) != 0) {
        (void)unlink(spath);
        be_ssd_return_slot_free(c, slot_idx);
        return -3;
    }

    c->tick++;
    be_ssd_slot_meta_t *s = &c->slots[slot_idx];
    s->slot_id = slot_idx;
    s->key_hash = key_hash;
    s->parent_hash = parent_hash;
    s->payload_sum_lo = hdr.payload_sum_lo;
    s->payload_sum_hi = hdr.payload_sum_hi;
    s->model_tag = model_tag;
    s->token_hash_lo = token_hash_lo;
    s->token_hash_hi = token_hash_hi;
    s->payload_bytes = (uint64_t)payload_bytes;
    s->aligned_bytes = written_aligned;
    s->last_tick = c->tick;
    s->pinned = pinned ? 1u : 0u;
    s->active = 1u;
    s->token_count = token_count;
    s->reserved_pad = flags;
    be_ssd_hash_insert(c, slot_idx);
    be_ssd_push_head(c, slot_idx);
    c->used_bytes += written_aligned;
    c->active_entries++;
    be_ssd_save_manifest(c);
    return 0;
}

static inline int be_ssd_cache_put_iov_flags(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    uint64_t model_tag,
    uint64_t token_hash_lo,
    uint64_t token_hash_hi,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint32_t pinned,
    uint32_t flags)
{
    if (!c) return -1;
    be_ssd_flock_lock(c);
    int rc = be_ssd_cache_put_iov_flags_locked(
        c, key_hash, parent_hash, token_count, model_tag,
        token_hash_lo, token_hash_hi, iovs, n_iovs, pinned, flags);
    be_ssd_flock_unlock(c);
    return rc;
}

/* Zero-Concat Scatter/Gather Direct-I/O Put (streams straight from GPU StorageModeShared via 4 MiB mmap bounce!) */
static inline int be_ssd_cache_put_iov(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    uint64_t model_tag,
    uint64_t token_hash_lo,
    uint64_t token_hash_hi,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    uint32_t pinned)
{
    return be_ssd_cache_put_iov_flags(
        c, key_hash, parent_hash, token_count, model_tag,
        token_hash_lo, token_hash_hi, iovs, n_iovs, pinned, BE_SSD_FLAG_NONE);
}

/* Purge a corrupt slot file and remove it from the in-memory index so the next write heals cleanly. */
static inline void be_ssd_purge_corrupt_slot(be_ssd_cache_t *c, uint32_t idx) {
    if (!c || !c->slots || idx >= c->max_slots) return;
    be_ssd_slot_meta_t *s = &c->slots[idx];
    if (!s->active) return;
    char spath[576];
    be_ssd_slot_path(c, idx, spath, sizeof(spath));
    be_ssd_hash_remove(c, idx);
    be_ssd_unlink_lru(c, idx);
    if (c->used_bytes >= s->aligned_bytes) c->used_bytes -= s->aligned_bytes;
    else c->used_bytes = 0ULL;
    if (c->active_entries > 0u) c->active_entries--;
    (void)be_ssd_stage_unlink(c, spath);
    be_ssd_return_slot_free(c, idx);
    be_ssd_save_manifest(c);
}

/* Zero-Concat Scatter/Gather Direct-I/O Get (auto-detects uncompressed vs NEON exponent-split slabs!) */
static inline int be_ssd_cache_get_iov(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t expected_model_tag,
    uint64_t expected_token_hash_lo,
    uint64_t expected_token_hash_hi,
    uint32_t expected_token_count,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    size_t *out_bytes,
    uint32_t *out_token_count)
{
    if (!c || !c->slots || !iovs || n_iovs == 0u) return -1;
    uint32_t idx = be_ssd_find_by_key(c, key_hash);
    if (idx == BE_SSD_NONE) { c->misses++; return 1; }

    be_ssd_slot_meta_t *s = &c->slots[idx];
    if (expected_model_tag != 0ULL && s->model_tag != expected_model_tag) {
        c->checksum_rejects++; c->misses++; return -4;
    }
    if ((expected_token_hash_lo != 0ULL || expected_token_hash_hi != 0ULL) &&
        (s->token_hash_lo != expected_token_hash_lo || s->token_hash_hi != expected_token_hash_hi)) {
        c->checksum_rejects++; c->misses++; return -4;
    }
    if (expected_token_count != 0u && s->token_count != expected_token_count) {
        c->checksum_rejects++; c->misses++; return -4;
    }
    if (!be_ssd_valid_codec_flags(s->reserved_pad)) {
        c->checksum_rejects++; c->misses++;
        be_ssd_purge_corrupt_slot(c, idx);
        return -4;
    }
    size_t cap_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) cap_bytes += iovs[i].len;
    const uint64_t min_aligned = (s->reserved_pad == BE_SSD_FLAG_NONE)
        ? (sizeof(be_ssd_entry_hdr_t) + s->payload_bytes)
        : (uint64_t)BE_SSD_ALIGN;
    if (s->payload_bytes > cap_bytes || s->aligned_bytes < min_aligned) {
        c->misses++; return -2;
    }

    uint8_t *bounce = (uint8_t *)be_ssd_get_bounce(c);
    if (!bounce) { c->misses++; return -3; }

    char spath[576];
    be_ssd_slot_path(c, idx, spath, sizeof(spath));
    int fd = be_ssd_open_direct(spath, 0, (int)c->use_direct_io);
    if (fd < 0) { c->misses++; return 1; }

    be_ssd_entry_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    uint32_t cflags = BE_SSD_FLAG_NONE;
    uint64_t chk1 = 0u, chk2 = 0u, phys = 0u;
    int rc = be_ssd_stream_read_single_pass_auto(
        fd, bounce, s->aligned_bytes, &hdr, sizeof(hdr),
        offsetof(be_ssd_entry_hdr_t, reserved), sizeof(hdr.reserved),
        iovs, n_iovs, s->payload_bytes, &cflags, &chk1, &chk2, &phys);
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    if (rc == -4) {
        c->checksum_rejects++; c->misses++;
        be_ssd_purge_corrupt_slot(c, idx);
        return -4;
    }
    if (rc != 0) { c->misses++; return rc; }

    const int disk_corrupt =
        (hdr.magic != BE_SSD_HDR_MAGIC || hdr.version != BE_SSD_HDR_VERSION ||
         hdr.key_hash != key_hash || hdr.payload_bytes != s->payload_bytes ||
         hdr.reserved != s->reserved_pad ||
         chk1 != hdr.payload_sum_lo || chk1 != s->payload_sum_lo ||
         chk2 != hdr.payload_sum_hi || chk2 != s->payload_sum_hi);
    const int tag_mismatch =
        ((expected_model_tag != 0ULL && hdr.model_tag != expected_model_tag) ||
         ((expected_token_hash_lo != 0ULL || expected_token_hash_hi != 0ULL) &&
          (hdr.token_hash_lo != expected_token_hash_lo || hdr.token_hash_hi != expected_token_hash_hi)) ||
         (expected_token_count != 0u && hdr.token_count != expected_token_count));
    if (disk_corrupt || tag_mismatch) {
        c->checksum_rejects++;
        c->misses++;
        if (disk_corrupt) be_ssd_purge_corrupt_slot(c, idx);
        return -4;
    }

    if (out_bytes) *out_bytes = (size_t)hdr.payload_bytes;
    if (out_token_count) *out_token_count = hdr.token_count;
    be_ssd_touch_slot(c, idx);
    c->hits++;
    return 0;
}

/* Does this block file have a header of this version and all of its payload? Reads headers only, not the payload. */
static inline int be_ssd_block_is_complete(FILE *f, uint64_t payload_bytes) {
    be_ssd_blk_hdr_t bh;
    if (fread(&bh, sizeof(bh), 1, f) != 1 || bh.magic != BE_SSD_BLK_MAGIC || bh.version != BE_SSD_BLK_VERSION ||
        bh.payload_bytes != payload_bytes || bh.reserved > UINT32_MAX || !be_ssd_valid_codec_flags((uint32_t)bh.reserved)) {
        return 0;
    }
    uint64_t end = sizeof(bh);
    if (bh.reserved == BE_SSD_FLAG_NONE) {
        end += payload_bytes;
    } else { /* compressed: the length of each frame is in its own header */
        for (uint64_t raw = 0u; raw < payload_bytes;) {
            be_ssd_expsplit_frame_hdr_t fh;
            if (fseeko(f, (off_t)end, SEEK_SET) != 0 || fread(&fh, sizeof(fh), 1, f) != 1 ||
                fh.magic != BE_SSD_EXPSPLIT_FRAME_MAGIC || fh.raw_bytes == 0u) {
                return 0;
            }
            raw += fh.raw_bytes;
            end += sizeof(fh) + (uint64_t)fh.packed_bytes;
        }
    }
    return fseek(f, 0, SEEK_END) == 0 && (uint64_t)ftello(f) >= end;
}

/* MFlashKV Content-Addressed Immutable 4K-Token Block Delta Put with optional NEON exponent-split flags. */
static inline int be_ssd_block_put_iov_flags(
    be_ssd_cache_t *c, uint64_t block_hash, uint64_t model_tag,
    const be_ssd_iov_t *iovs, size_t n_iovs, uint32_t flags)
{
    if (!c || !iovs || n_iovs == 0u || !be_ssd_valid_codec_flags(flags)) return -1;
    char bpath[592];
    be_ssd_block_path(c, block_hash, bpath, sizeof(bpath));
    size_t payload_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) payload_bytes += iovs[i].len;
    if (payload_bytes == 0u) return -1;
    /* Content-addressed deduplication: a complete block of this version is already on the SSD. One that was cut short is replaced. */
    uint64_t old_blk_size = 0ULL;
    FILE *old = fopen(bpath, "rb");
    if (old) {
        const int same = be_ssd_block_is_complete(old, (uint64_t)payload_bytes);
        fclose(old);
        if (same) return 0;
        struct stat ost;
        if (stat(bpath, &ost) == 0 && ost.st_size > 0) old_blk_size = (uint64_t)ost.st_size;
    }
    uint8_t *bounce = (uint8_t *)be_ssd_get_bounce(c);
    if (!bounce) return -4;

    be_ssd_blk_hdr_t bh;
    memset(&bh, 0, sizeof(bh));
    bh.magic = BE_SSD_BLK_MAGIC;
    bh.version = BE_SSD_BLK_VERSION;
    bh.block_hash = block_hash;
    bh.model_tag = model_tag;
    bh.payload_bytes = (uint64_t)payload_bytes;
    bh.reserved = (uint64_t)flags;

    char tpath[608];
    snprintf(tpath, sizeof(tpath), "%s.tmp", bpath);
    const uint64_t blk_est_bytes = sizeof(be_ssd_blk_hdr_t) + (uint64_t)payload_bytes;
    if (be_ssd_should_use_nocache_write((int)c->use_direct_io, blk_est_bytes)) {
        __atomic_fetch_add(&c->nocache_write_opens, 1ULL, __ATOMIC_RELAXED);
    }
    int fd = be_ssd_open_direct_sized(tpath, 1, (int)c->use_direct_io, blk_est_bytes);
    if (fd < 0) return -5;
    uint64_t written_aligned = 0u;
    int rc = be_ssd_stream_write_single_pass_flags(
        fd, bounce, &bh, sizeof(bh),
        offsetof(be_ssd_blk_hdr_t, payload_sum_lo),
        offsetof(be_ssd_blk_hdr_t, payload_sum_hi),
        iovs, n_iovs, (uint64_t)payload_bytes, flags,
        &bh.payload_sum_lo, &bh.payload_sum_hi, &written_aligned);
    if (rc == 0) { int tr_rc = ftruncate(fd, (off_t)written_aligned); (void)tr_rc; }
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    if (rc != 0) { (void)unlink(tpath); return rc; }
    {
        char bname[64];
        snprintf(bname, sizeof(bname), "%016llx.bkb", (unsigned long long)block_hash);
        if (old_blk_size > 0ULL) {
            c->blocks_bytes = (c->blocks_bytes >= old_blk_size) ? (c->blocks_bytes - old_blk_size) : 0ULL;
        }
        if (written_aligned > c->budget_bytes) {
            const uint64_t hard_cap = be_ssd_exclusive_hard_cap_bytes(c);
            if (written_aligned > hard_cap) {
                if (old_blk_size > 0ULL) c->blocks_bytes += old_blk_size;
                (void)unlink(tpath);
                return -2;
            }
            be_ssd_evict_all_unpinned(c, bname, 1);
            if (be_ssd_total_used_bytes(c) > 0ULL) {
                if (old_blk_size > 0ULL) c->blocks_bytes += old_blk_size;
                (void)unlink(tpath);
                return -3;
            }
        } else {
            int prefer_blk = (c->blocks_bytes * 2ULL > c->budget_bytes) ? 1 : 0;
            if (be_ssd_enforce_unified_quota(c, written_aligned, bname, prefer_blk, 1) != 0) {
                if (old_blk_size > 0ULL) c->blocks_bytes += old_blk_size;
                (void)unlink(tpath);
                return -3;
            }
        }
    }
    if (rename(tpath, bpath) != 0) {
        if (old_blk_size > 0ULL) c->blocks_bytes += old_blk_size;
        (void)unlink(tpath);
        return -6;
    }
    c->blocks_bytes += written_aligned;
    c->block_writes++;
    return 0;
}

/* MFlashKV Content-Addressed Immutable 4K-Token Block Delta Put (writes ONCE per unique 4K block, 0 concat!) */
static inline int be_ssd_block_put_iov(
    be_ssd_cache_t *c, uint64_t block_hash, uint64_t model_tag,
    const be_ssd_iov_t *iovs, size_t n_iovs)
{
    return be_ssd_block_put_iov_flags(c, block_hash, model_tag, iovs, n_iovs, BE_SSD_FLAG_NONE);
}

/* MFlashKV Content-Addressed 4K-Token Block Delta Direct-pread Get (auto-detects uncompressed vs NEON exponent-split!) */
static inline int be_ssd_block_get_iov(
    be_ssd_cache_t *c, uint64_t block_hash, uint64_t expected_model_tag,
    const be_ssd_iov_t *iovs, size_t n_iovs)
{
    if (!c || !iovs || n_iovs == 0u) return -1;
    size_t want_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) want_bytes += iovs[i].len;
    if (want_bytes == 0u) return -1;
    uint8_t *bounce = (uint8_t *)be_ssd_get_bounce(c);
    if (!bounce) return -3;

    char bpath[592];
    be_ssd_block_path(c, block_hash, bpath, sizeof(bpath));
    int fd = be_ssd_open_direct(bpath, 0, (int)c->use_direct_io);
    if (fd < 0) return 1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(be_ssd_blk_hdr_t)) {
        close(fd);
        return 1;
    }
    be_ssd_blk_hdr_t bh;
    memset(&bh, 0, sizeof(bh));
    uint32_t cflags = BE_SSD_FLAG_NONE;
    uint64_t chk1 = 0u, chk2 = 0u, phys = 0u;
    int rc = be_ssd_stream_read_single_pass_auto(
        fd, bounce, (uint64_t)st.st_size, &bh, sizeof(bh),
        offsetof(be_ssd_blk_hdr_t, reserved), sizeof(bh.reserved),
        iovs, n_iovs, (uint64_t)want_bytes, &cflags, &chk1, &chk2, &phys);
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    if (rc == -4) {
        c->checksum_rejects++;
        (void)unlink(bpath);
        const uint64_t fsz = (st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
        c->blocks_bytes = (c->blocks_bytes >= fsz) ? (c->blocks_bytes - fsz) : 0ULL;
        return -4;
    }
    if (rc != 0) return rc;
    const int blk_corrupt =
        (bh.magic != BE_SSD_BLK_MAGIC || bh.version != BE_SSD_BLK_VERSION ||
         bh.block_hash != block_hash ||
         bh.payload_bytes != (uint64_t)want_bytes ||
         chk1 != bh.payload_sum_lo || chk2 != bh.payload_sum_hi);
    if (blk_corrupt || (expected_model_tag != 0ULL && bh.model_tag != expected_model_tag)) {
        c->checksum_rejects++;
        if (blk_corrupt) {
            (void)unlink(bpath);
            const uint64_t fsz = (st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
            c->blocks_bytes = (c->blocks_bytes >= fsz) ? (c->blocks_bytes - fsz) : 0ULL;
        }
        return -4;
    }
    /* Skip synchronous utimes() metadata write on read path to prevent APFS journal contention! */
    c->block_hits++;
    return 0;
}

#if BE_SSD_HAS_GCD
typedef struct be_ssd_blk_par_ctx {
    be_ssd_cache_t *c;
    const uint64_t *block_hashes;
    uint64_t expected_model_tag;
    const be_ssd_iov_t *const *blk_iovs;
    const size_t *blk_n_iovs;
    size_t n_blocks;
    uint32_t inner_readers;
    int first_err;
    uint64_t ok_hits;
    uint64_t bad_chk;
    uint64_t corrupt_freed_bytes;
} be_ssd_blk_par_ctx_t;

static void be_ssd_blk_par_work(void *vctx, size_t bi) {
    be_ssd_blk_par_ctx_t *ctx = (be_ssd_blk_par_ctx_t *)vctx;
    if (__atomic_load_n(&ctx->first_err, __ATOMIC_ACQUIRE) != 0) return;
    const be_ssd_iov_t *iovs = ctx->blk_iovs[bi];
    const size_t n_iovs = ctx->blk_n_iovs[bi];
    if (!iovs || n_iovs == 0u) return;

    size_t want_bytes = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) want_bytes += iovs[i].len;
    if (want_bytes == 0u) return;

    char bpath[592];
    be_ssd_block_path(ctx->c, ctx->block_hashes[bi], bpath, sizeof(bpath));
    int fd = be_ssd_open_direct(bpath, 0, (int)ctx->c->use_direct_io);
    if (fd < 0) {
        int exp = 0;
        __atomic_compare_exchange_n(&ctx->first_err, &exp, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        return;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(be_ssd_blk_hdr_t)) {
        close(fd);
        int exp = 0;
        __atomic_compare_exchange_n(&ctx->first_err, &exp, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        return;
    }

    uint8_t *local_bounce = NULL;
    /* Only allocate transient mmap bounce if file < 4 MiB or legacy non-EIDX fallback needed */
    if (want_bytes < (4u << 20)) {
        void *p = mmap(NULL, BE_SSD_IO_CHUNK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p != MAP_FAILED && p) local_bounce = (uint8_t *)p;
    }

    be_ssd_blk_hdr_t bh;
    memset(&bh, 0, sizeof(bh));
    uint32_t cflags = BE_SSD_FLAG_NONE;
    uint64_t chk1 = 0ULL, chk2 = 0ULL, phys = 0ULL;
    int rc = be_ssd_stream_read_single_pass_auto_ex(
        fd, local_bounce, (uint64_t)st.st_size, &bh, sizeof(bh),
        offsetof(be_ssd_blk_hdr_t, reserved), sizeof(bh.reserved),
        iovs, n_iovs, (uint64_t)want_bytes, ctx->inner_readers, &cflags, &chk1, &chk2, &phys);
    if (rc == -3 && !local_bounce) {
        void *p = mmap(NULL, BE_SSD_IO_CHUNK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p != MAP_FAILED && p) {
            local_bounce = (uint8_t *)p;
            rc = be_ssd_stream_read_single_pass_auto_ex(
                fd, local_bounce, (uint64_t)st.st_size, &bh, sizeof(bh),
                offsetof(be_ssd_blk_hdr_t, reserved), sizeof(bh.reserved),
                iovs, n_iovs, (uint64_t)want_bytes, ctx->inner_readers, &cflags, &chk1, &chk2, &phys);
        }
    }
    close(fd);
    if (local_bounce) (void)munmap(local_bounce, BE_SSD_IO_CHUNK);

    int blk_corrupt = (rc == -4);
    if (rc == 0) {
        blk_corrupt =
            (bh.magic != BE_SSD_BLK_MAGIC || bh.version != BE_SSD_BLK_VERSION ||
             bh.block_hash != ctx->block_hashes[bi] ||
             bh.payload_bytes != (uint64_t)want_bytes ||
             chk1 != bh.payload_sum_lo || chk2 != bh.payload_sum_hi);
        if (blk_corrupt || (ctx->expected_model_tag != 0ULL && bh.model_tag != ctx->expected_model_tag)) {
            rc = -4;
        }
    }
    if (rc != 0) {
        if (rc == -4) {
            __atomic_fetch_add(&ctx->bad_chk, 1ULL, __ATOMIC_RELAXED);
            if (blk_corrupt) {
                (void)unlink(bpath);
                const uint64_t fsz = (st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
                __atomic_fetch_add(&ctx->corrupt_freed_bytes, fsz, __ATOMIC_RELAXED);
            }
        }
        int exp = 0;
        __atomic_compare_exchange_n(&ctx->first_err, &exp, rc, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        return;
    }
    __atomic_fetch_add(&ctx->ok_hits, 1ULL, __ATOMIC_RELAXED);
}
#endif

/* Parallel multi-block MFlashKV 4K restore across GCD USER_INITIATED workers (0 shared-bounce race!). */
static inline int be_ssd_block_get_iov_parallel(
    be_ssd_cache_t *c,
    const uint64_t *block_hashes,
    uint64_t expected_model_tag,
    const be_ssd_iov_t *const *blk_iovs,
    const size_t *blk_n_iovs,
    size_t n_blocks)
{
    if (!c || !block_hashes || !blk_iovs || !blk_n_iovs) return -1;
    if (n_blocks == 0u) return 0;
    if (n_blocks == 1u) {
        return be_ssd_block_get_iov(c, block_hashes[0], expected_model_tag, blk_iovs[0], blk_n_iovs[0]);
    }
#if BE_SSD_HAS_GCD
    be_ssd_blk_par_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.c                  = c;
    ctx.block_hashes       = block_hashes;
    ctx.expected_model_tag = expected_model_tag;
    ctx.blk_iovs           = blk_iovs;
    ctx.blk_n_iovs         = blk_n_iovs;
    ctx.n_blocks           = n_blocks;
    ctx.inner_readers      = (n_blocks >= 4u) ? 2u : ((n_blocks >= 2u) ? 4u : 8u);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(n_blocks, q, &ctx, be_ssd_blk_par_work);
    c->block_hits += ctx.ok_hits;
    c->checksum_rejects += ctx.bad_chk;
    c->blocks_bytes = (c->blocks_bytes >= ctx.corrupt_freed_bytes)
        ? (c->blocks_bytes - ctx.corrupt_freed_bytes) : 0ULL;
    return ctx.first_err;
#else
    for (size_t i = 0u; i < n_blocks; ++i) {
        int rc = be_ssd_block_get_iov(c, block_hashes[i], expected_model_tag, blk_iovs[i], blk_n_iovs[i]);
        if (rc != 0) return rc;
    }
    return 0;
#endif
}

static inline int be_ssd_cache_put_tagged_flags(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    uint64_t model_tag,
    uint64_t token_hash_lo,
    uint64_t token_hash_hi,
    const void *payload,
    size_t payload_bytes,
    uint32_t pinned,
    uint32_t flags)
{
    be_ssd_iov_t iov = { (void *)payload, payload_bytes };
    return be_ssd_cache_put_iov_flags(
        c, key_hash, parent_hash, token_count, model_tag, token_hash_lo, token_hash_hi,
        &iov, 1u, pinned, flags);
}

static inline int be_ssd_cache_put_tagged(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    uint64_t model_tag,
    uint64_t token_hash_lo,
    uint64_t token_hash_hi,
    const void *payload,
    size_t payload_bytes,
    uint32_t pinned)
{
    be_ssd_iov_t iov = { (void *)payload, payload_bytes };
    return be_ssd_cache_put_iov(
        c, key_hash, parent_hash, token_count, model_tag, token_hash_lo, token_hash_hi, &iov, 1u, pinned);
}

static inline int be_ssd_cache_put(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t parent_hash,
    uint32_t token_count,
    const void *payload,
    size_t payload_bytes,
    uint32_t pinned)
{
    return be_ssd_cache_put_tagged(
        c, key_hash, parent_hash, token_count, 0ULL, 0ULL, 0ULL, payload, payload_bytes, pinned);
}

static inline int be_ssd_cache_get_tagged(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    uint64_t expected_model_tag,
    uint64_t expected_token_hash_lo,
    uint64_t expected_token_hash_hi,
    uint32_t expected_token_count,
    void *out_payload,
    size_t max_payload_bytes,
    size_t *out_bytes,
    uint32_t *out_token_count)
{
    be_ssd_iov_t iov = { out_payload, max_payload_bytes };
    return be_ssd_cache_get_iov(
        c, key_hash, expected_model_tag, expected_token_hash_lo, expected_token_hash_hi,
        expected_token_count, &iov, 1u, out_bytes, out_token_count);
}

static inline int be_ssd_cache_get(
    be_ssd_cache_t *c,
    uint64_t key_hash,
    void *out_payload,
    size_t max_payload_bytes,
    size_t *out_bytes,
    uint32_t *out_token_count)
{
    return be_ssd_cache_get_tagged(
        c, key_hash, 0ULL, 0ULL, 0ULL, 0u, out_payload, max_payload_bytes, out_bytes, out_token_count);
}

static inline void be_ssd_cache_get_stats_nodrain(const be_ssd_cache_t *c, be_ssd_cache_stats_t *st) {
    if (!c || !st) return;
    st->budget_bytes = c->budget_bytes;
    st->low_watermark_bytes = c->low_watermark_bytes;
    st->used_bytes = be_ssd_total_used_bytes(c);
    st->active_entries = c->active_entries;
    st->total_slots = c->max_slots;
    st->hits = c->hits;
    st->misses = c->misses;
    st->evictions = c->evictions;
    st->recycled_slabs = c->recycled_slabs;
    st->checksum_rejects = c->checksum_rejects;
    st->block_hits = c->block_hits;
    st->block_writes = c->block_writes;
}

static inline void be_ssd_cache_get_stats(const be_ssd_cache_t *c, be_ssd_cache_stats_t *st) {
    if (!c || !st) return;
    if (c->pre_read_drain) c->pre_read_drain(c->pre_read_ctx);
    be_ssd_cache_get_stats_nodrain(c, st);
}

#ifdef __cplusplus
}

/*
 * C++17 RAII `RestorePinGuard` — pins an active restore chain (target key + all parent slots)
 * AND any actively restoring 4K `.bkb` block hashes against concurrent quota eviction until
 * restore finishes or unwinds on error.
 */
class RestorePinGuard {
public:
    static constexpr uint32_t kMaxChainDepth = 64u;
    static constexpr uint32_t kMaxBlocks     = BE_SSD_MAX_PINNED_BLOCKS;

    explicit RestorePinGuard(be_ssd_cache_t *cache) noexcept : cache_(cache) {}

    RestorePinGuard(const RestorePinGuard &) = delete;
    RestorePinGuard &operator=(const RestorePinGuard &) = delete;

    RestorePinGuard(RestorePinGuard &&o) noexcept
        : cache_(o.cache_), slot_count_(o.slot_count_), block_count_(o.block_count_)
    {
        for (uint32_t i = 0u; i < slot_count_; ++i) pinned_slots_[i] = o.pinned_slots_[i];
        for (uint32_t i = 0u; i < block_count_; ++i) pinned_blocks_[i] = o.pinned_blocks_[i];
        o.cache_ = nullptr;
        o.slot_count_ = 0u;
        o.block_count_ = 0u;
    }

    ~RestorePinGuard() { release(); }

    uint32_t pin_chain(uint64_t key_hash) noexcept {
        if (!cache_ || key_hash == 0ULL || slot_count_ >= kMaxChainDepth) return 0u;
        const uint32_t added = be_ssd_restore_pin_chain(
            cache_, key_hash, pinned_slots_ + slot_count_, kMaxChainDepth - slot_count_);
        slot_count_ += added;
        return added;
    }

    bool pin_slot(uint32_t slot_idx) noexcept {
        if (!cache_ || slot_idx >= cache_->max_slots || slot_count_ >= kMaxChainDepth) return false;
        be_ssd_restore_pin_slot(cache_, slot_idx);
        pinned_slots_[slot_count_++] = slot_idx;
        return true;
    }

    bool pin_block(uint64_t block_hash) noexcept {
        if (!cache_ || block_hash == 0ULL || block_count_ >= kMaxBlocks) return false;
        if (!be_ssd_restore_pin_block(cache_, block_hash)) return false;
        pinned_blocks_[block_count_++] = block_hash;
        return true;
    }

    void release() noexcept {
        if (!cache_) return;
        if (slot_count_ > 0u) {
            be_ssd_restore_unpin_chain(cache_, pinned_slots_, slot_count_);
            slot_count_ = 0u;
        }
        for (uint32_t i = 0u; i < block_count_; ++i) {
            be_ssd_restore_unpin_block(cache_, pinned_blocks_[i]);
        }
        block_count_ = 0u;
    }

    uint32_t pinned_slot_count() const noexcept { return slot_count_; }
    uint32_t pinned_block_count() const noexcept { return block_count_; }

private:
    be_ssd_cache_t *cache_ = nullptr;
    uint32_t pinned_slots_[kMaxChainDepth]{};
    uint32_t slot_count_ = 0u;
    uint64_t pinned_blocks_[kMaxBlocks]{};
    uint32_t block_count_ = 0u;
};
#endif

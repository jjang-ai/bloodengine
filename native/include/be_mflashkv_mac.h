/*
 * be_mflashkv_mac.h — Apple Silicon UMA + NVMe MFlashKV Paper Co-Design Header
 *
 * Components:
 *   1. BeTb5DisaggKvDesc: Exact 64-byte binary-compatible disaggregated peer cache descriptor
 *      for zero-copy sharing of immutable 4K-token MFlashKV blocks across Thunderbolt-5 /
 *      remote NVMe mounts with PR #58 8-lane 128-bit checksum verification.
 *   2. BeMFlashKvMacAsync: Asynchronous terminal-wait 4K-delta flush engine pinned to
 *      QOS_CLASS_USER_INITIATED (never UTILITY), backed by a fixed prefaulted 1x or 2x 4 MiB
 *      mmap/munmap bounce ring (strict O(1) <= 8 MiB ceiling, 0.0 MiB RAM growth across 50+
 *      turns, immune to libmalloc large-buffer retention), single-pass streaming PR #58 8-lane
 *      64 B/step 128-bit checksum (be_ssd_sum_128_*), F_NOCACHE pwrite + atomic rename(2),
 *      content-addressed 4K-block dedup, and race-free join_key()/drain_all() handoff to
 *      zero-concat scatter-gather be_ssd_cache_get_iov.
 *   3. BeGlobalHotExpertPool: Shared global cross-layer & cross-request fixed-cap GPU expert
 *      slot arena (Apple Silicon UMA ram_bytes=0 + cap_gpu_slots_for_headroom), guaranteeing
 *      per-layer top_k working floors while dynamically floating remaining slots via
 *      W-TinyLFU + GDSF scoring and multi-turn persistence.
 *   4. BeDualStageExpertLookahead: Deterministic L+1 (high-priority) + L+2 (speculative)
 *      2-stage overlapped expert lookahead backed by BeExpertIoPool (QOS_CLASS_USER_INITIATED,
 *      F_NOCACHE=1, F_RDAHEAD=0), strict L+1 preemption over L+2, idle-lane 2x NVMe queue
 *      overlap, and O(1) epoch-stamped SpecDec branch cancellation.
 *   5. BePrefillRouterHistogram: Zero-allocation O(1) flat atomic [num_layers][num_experts]
 *      prefill routing counter (< 5 ns per record) with global frequency ranking and single
 *      coalesced parallel BeExpertIoPool warmup wave before decode token 0.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#ifndef BLOODENGINE_MFLASHKV_MAC_H
#define BLOODENGINE_MFLASHKV_MAC_H

#include "be_ssd_cache.h"
#include "be_expert_offload.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. 64-Byte Disaggregated Thunderbolt-5 / Remote-NVMe Peer Cache Descriptor
 * ============================================================================ */

#define BE_TB5_DISAGG_MAGIC              0x35425442u /* 'BTB5' */
#define BE_TB5_DISAGG_VERSION            1u
#define BE_TB5_DISAGG_FLAG_IMMUTABLE_4K  (1u << 0)
#define BE_TB5_DISAGG_FLAG_ZERO_COPY     (1u << 1)
#define BE_TB5_DISAGG_FLAG_CHECKSUM_128  (1u << 2)
#define BE_TB5_DISAGG_FLAG_NOCACHE_IO    (1u << 3)

typedef struct BeTb5DisaggKvDesc {
    uint32_t magic;          /* BE_TB5_DISAGG_MAGIC ('BTB5')                  [0..3]   */
    uint16_t version;        /* BE_TB5_DISAGG_VERSION (1)                     [4..5]   */
    uint16_t peer_node_id;   /* Originating peer node identifier              [6..7]   */
    uint64_t block_hash;     /* Content-addressed 4K-token MFlashKV hash      [8..15]  */
    uint64_t model_tag;      /* Model/architecture/KV-layout verification tag [16..23] */
    uint64_t payload_bytes;  /* Exact immutable 4K-block payload byte length  [24..31] */
    uint64_t sum_lo;         /* PR #58 8-lane 128-bit checksum (low 64 bits)  [32..39] */
    uint64_t sum_hi;         /* PR #58 8-lane 128-bit checksum (high 64 bits) [40..47] */
    uint32_t flags;          /* BE_TB5_DISAGG_FLAG_* bitmask                  [48..51] */
    uint32_t reserved[3];    /* Explicit zeroed padding to exact 64 bytes     [52..63] */
} BeTb5DisaggKvDesc;

#if defined(__cplusplus) && !defined(__clang__)
static_assert(sizeof(BeTb5DisaggKvDesc) == 64u, "BeTb5DisaggKvDesc must be exactly 64 bytes");
#else
_Static_assert(sizeof(BeTb5DisaggKvDesc) == 64u, "BeTb5DisaggKvDesc must be exactly 64 bytes");
#endif

static inline void be_tb5_disagg_desc_init(
    BeTb5DisaggKvDesc *out,
    uint16_t peer_node_id,
    uint64_t block_hash,
    uint64_t model_tag,
    uint64_t payload_bytes,
    uint64_t sum_lo,
    uint64_t sum_hi,
    uint32_t flags)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->magic         = BE_TB5_DISAGG_MAGIC;
    out->version       = BE_TB5_DISAGG_VERSION;
    out->peer_node_id  = peer_node_id;
    out->block_hash    = block_hash;
    out->model_tag     = model_tag;
    out->payload_bytes = payload_bytes;
    out->sum_lo        = sum_lo;
    out->sum_hi        = sum_hi;
    out->flags         = flags;
}

static inline int be_tb5_disagg_desc_valid(const BeTb5DisaggKvDesc *d) {
    if (!d) return 0;
    return (d->magic == BE_TB5_DISAGG_MAGIC &&
            d->version == BE_TB5_DISAGG_VERSION &&
            d->block_hash != 0ULL &&
            d->payload_bytes > 0ULL) ? 1 : 0;
}

static inline BeTb5DisaggKvDesc be_tb5_disagg_desc_from_blk_hdr(
    const be_ssd_blk_hdr_t *bh,
    uint16_t peer_node_id,
    uint32_t flags)
{
    BeTb5DisaggKvDesc d;
    memset(&d, 0, sizeof(d));
    if (!bh) return d;
    be_tb5_disagg_desc_init(
        &d, peer_node_id, bh->block_hash, bh->model_tag,
        bh->payload_bytes, bh->payload_sum_lo, bh->payload_sum_hi,
        flags | BE_TB5_DISAGG_FLAG_IMMUTABLE_4K | BE_TB5_DISAGG_FLAG_CHECKSUM_128);
    return d;
}

static inline int be_tb5_disagg_desc_matches_blk_hdr(
    const BeTb5DisaggKvDesc *d,
    const be_ssd_blk_hdr_t *bh)
{
    if (!be_tb5_disagg_desc_valid(d) || !bh) return 0;
    if (bh->magic != BE_SSD_BLK_MAGIC || bh->version != BE_SSD_BLK_VERSION) return 0;
    if (bh->block_hash != d->block_hash) return 0;
    if (d->model_tag != 0ULL && bh->model_tag != d->model_tag) return 0;
    if (bh->payload_bytes != d->payload_bytes) return 0;
    if (bh->payload_sum_lo != d->sum_lo || bh->payload_sum_hi != d->sum_hi) return 0;
    return 1;
}

/*
 * Zero-copy direct pread of an immutable 4K MFlashKV block from a mounted peer cache directory
 * (`<peer_cache_dir>/blocks/<block_hash>.bkb`) straight into local GPU StorageModeShared iovs,
 * streaming through a caller-supplied 4 MiB aligned bounce buffer and validating both the
 * on-disk header and full PR #58 8-lane 128-bit checksum against `desc`.
 */
static inline int be_tb5_disagg_fetch_block_iov(
    const char *peer_cache_dir,
    const BeTb5DisaggKvDesc *desc,
    const be_ssd_iov_t *iovs,
    size_t n_iovs,
    void *bounce_buf,
    size_t bounce_cap,
    int use_nocache,
    uint64_t *out_bytes_read)
{
    if (out_bytes_read) *out_bytes_read = 0ULL;
    if (!peer_cache_dir || !peer_cache_dir[0] || !be_tb5_disagg_desc_valid(desc) ||
        !iovs || n_iovs == 0u || !bounce_buf || bounce_cap < BE_SSD_ALIGN) {
        return -EINVAL;
    }

    size_t iov_total = 0u;
    for (size_t i = 0u; i < n_iovs; ++i) iov_total += iovs[i].len;
    if ((uint64_t)iov_total < desc->payload_bytes) return -ENOSPC;

    char bpath[640];
    int wn = snprintf(
        bpath, sizeof(bpath), "%s/blocks/%016llx.bkb",
        peer_cache_dir, (unsigned long long)desc->block_hash);
    if (wn <= 0 || (size_t)wn >= sizeof(bpath)) return -ENAMETOOLONG;

    int fd = be_ssd_open_direct(bpath, 0, use_nocache ? 1 : 0);
    if (fd < 0) return -errno;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(be_ssd_blk_hdr_t)) {
        close(fd);
        return -EIO;
    }
    if (bounce_cap >= BE_SSD_IO_CHUNK) {
        be_ssd_blk_hdr_t bh;
        memset(&bh, 0, sizeof(bh));
        uint32_t cflags = BE_SSD_FLAG_NONE;
        uint64_t chk_lo = 0ULL, chk_hi = 0ULL, phys = 0ULL;
        int rc = be_ssd_stream_read_single_pass_auto(
            fd, (uint8_t *)bounce_buf, (uint64_t)st.st_size, &bh, sizeof(bh),
            offsetof(be_ssd_blk_hdr_t, reserved), sizeof(bh.reserved),
            iovs, n_iovs, desc->payload_bytes, &cflags, &chk_lo, &chk_hi, &phys);
#if defined(__linux__)
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        close(fd);
        if (out_bytes_read) *out_bytes_read = phys;
        if (rc == -4) return -EBADMSG;
        if (rc != 0) return -EIO;
        if (!be_tb5_disagg_desc_matches_blk_hdr(desc, &bh) ||
            chk_lo != desc->sum_lo || chk_hi != desc->sum_hi) {
            return -EBADMSG;
        }
        return 0;
    }

    const uint64_t aligned = be_ssd_align_up(sizeof(be_ssd_blk_hdr_t) + desc->payload_bytes);
    const size_t chunk_cap = (bounce_cap / BE_SSD_ALIGN) * BE_SSD_ALIGN;
    uint8_t *buf = (uint8_t *)bounce_buf;

    be_ssd_blk_hdr_t bh;
    memset(&bh, 0, sizeof(bh));
    be_ssd_sum_state_t sum;
    be_ssd_sum_128_init(&sum, desc->payload_bytes);

    size_t hdr_got = 0u;
    size_t iov_idx = 0u;
    size_t iov_off = 0u;
    uint64_t pay_got = 0ULL;
    uint64_t file_pos = 0ULL;
    uint64_t total_read = 0ULL;

    while (file_pos < aligned && (hdr_got < sizeof(bh) || pay_got < desc->payload_bytes)) {
        uint64_t rem = aligned - file_pos;
        size_t want = (rem > (uint64_t)chunk_cap) ? chunk_cap : (size_t)rem;
        size_t got = 0u;
        while (got < want) {
            ssize_t n = pread(fd, buf + got, want - got, (off_t)(file_pos + (uint64_t)got));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            got += (size_t)n;
        }
        if (got == 0u) break;
        file_pos += (uint64_t)got;
        total_read += (uint64_t)got;

        size_t cur = 0u;
        if (hdr_got < sizeof(bh)) {
            size_t need = sizeof(bh) - hdr_got;
            size_t take = ((got - cur) < need) ? (got - cur) : need;
            memcpy((uint8_t *)&bh + hdr_got, buf + cur, take);
            hdr_got += take;
            cur += take;
        }
        while (cur < got && pay_got < desc->payload_bytes && iov_idx < n_iovs) {
            if (!iovs[iov_idx].ptr || iovs[iov_idx].len == 0u) {
                ++iov_idx;
                iov_off = 0u;
                continue;
            }
            size_t rem_iov = iovs[iov_idx].len - iov_off;
            uint64_t rem_pay = desc->payload_bytes - pay_got;
            size_t take = got - cur;
            if (rem_iov < take) take = rem_iov;
            if (rem_pay < (uint64_t)take) take = (size_t)rem_pay;
            memcpy((uint8_t *)iovs[iov_idx].ptr + iov_off, buf + cur, take);
            be_ssd_sum_128_update(&sum, buf + cur, take);
            cur += take;
            iov_off += take;
            pay_got += (uint64_t)take;
            if (iov_off == iovs[iov_idx].len) {
                ++iov_idx;
                iov_off = 0u;
            }
        }
    }

#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    if (out_bytes_read) *out_bytes_read = total_read;

    if (hdr_got < sizeof(bh) || pay_got < desc->payload_bytes) return -EIO;
    uint64_t chk_lo = 0ULL, chk_hi = 0ULL;
    be_ssd_sum_128_final(&sum, &chk_lo, &chk_hi);
    if (!be_tb5_disagg_desc_matches_blk_hdr(desc, &bh) ||
        (bh.reserved & BE_SSD_FLAG_CODEC_MASK) != 0ULL ||
        chk_lo != desc->sum_lo || chk_hi != desc->sum_hi) {
        return -EBADMSG;
    }
    return 0;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

/* ============================================================================
 * C++17 Apple Silicon MFlashKV Runtime Co-Design
 * ============================================================================ */
#ifdef __cplusplus

#include <array>
#include <chrono>
#include <deque>
#include <memory>

/* ----------------------------------------------------------------------------
 * 2. BeMFlashKvMacAsync — Asynchronous Terminal-Wait 4K-Delta Flush Engine
 * ---------------------------------------------------------------------------- */

struct BeMFlashKvMacStats {
    uint64_t async_enqueued = 0ULL;
    uint64_t async_completed = 0ULL;
    uint64_t async_errors = 0ULL;
    double   client_wait_us = 0.0;        /* Mean client enqueue wait latency (us) */
    double   client_wait_total_us = 0.0;  /* Total client enqueue wait latency (us) */
    double   client_wait_max_us = 0.0;    /* Peak client enqueue wait latency (us) */
    double   join_wait_us = 0.0;          /* Mean join_key()/drain_all() wait latency (us) */
    double   bg_flush_ms = 0.0;           /* Total background flush wall time (ms) */
    double   bg_flush_last_ms = 0.0;      /* Last turn background flush time (ms) */
    uint64_t block_dedup_hits = 0ULL;     /* Skipped already-persisted 4K blocks */
    uint64_t block_writes = 0ULL;         /* Newly persisted 4K blocks */
    uint64_t block_reads = 0ULL;          /* Restored 4K blocks */
    uint64_t tail_writes = 0ULL;          /* Persisted delta tails */
    uint64_t tail_reads = 0ULL;           /* Restored delta tails */
    uint64_t checksum_rejects = 0ULL;     /* Rejected checksum/tag mismatches */
    uint64_t bytes_written = 0ULL;        /* Physical aligned bytes written to NVMe */
    uint64_t bytes_read = 0ULL;           /* Physical aligned bytes read from NVMe */
    double   read_time_ms = 0.0;          /* Total restore NVMe read wall time (ms) */
    double   effective_write_gb_s = 0.0;  /* bytes_written / (bg_flush_ms * 1e6) */
    double   effective_read_gb_s = 0.0;   /* bytes_read / (read_time_ms * 1e6) */
    uint64_t peak_ring_bytes = 0ULL;      /* Fixed mmap bounce ring size (<= 8 MiB) */
    bool     worker_qos_user_initiated = false;
    uint64_t logical_bytes_written = 0ULL; /* Uncompressed logical bytes flushed */
    uint64_t compressed_flushes = 0ULL;    /* Block + tail flushes using NEON expsplit */
    uint64_t nvme_write_yields = 0ULL;     /* Times background prefix writes yielded to Engram/restore */
    uint64_t nvme_write_yield_us = 0ULL;   /* Total microseconds yielded to P0/P1 NVMe traffic */
};

struct BeMFlashBlockSpec {
    uint64_t block_hash = 0ULL;
    const be_ssd_iov_t* iovs = nullptr;
    size_t n_iovs = 0u;
    uint32_t ssd_flags = BE_SSD_FLAG_NONE; /* 0 = inherit req.ssd_flags / uncompressed */
};

struct BeMFlashTurnFlushReq {
    uint64_t key_hash = 0ULL;
    uint64_t parent_hash = 0ULL;
    uint64_t model_tag = 0ULL;
    uint64_t token_hash_lo = 0ULL;
    uint64_t token_hash_hi = 0ULL;
    uint32_t token_count = 0u;
    uint32_t pinned = 0u;
    uint32_t thin_checkpoints_max = 0u; /* 0 = disabled, e.g. 16 for hybrid recurrent caches */
    const BeMFlashBlockSpec* blocks = nullptr;
    size_t n_blocks = 0u;
    const be_ssd_iov_t* tail_iovs = nullptr;
    size_t n_tail_iovs = 0u;
    uint32_t ssd_flags = BE_SSD_FLAG_NONE; /* BE_SSD_FLAG_NONE / BE_SSD_FLAG_EXPSPLIT_{BF16,F16} */
};

/*
 * Fixed prefaulted mmap/munmap bounce ring: 1x or 2x 4 MiB (strict <= 8 MiB ceiling).
 * Never uses malloc/std::vector for large slabs (immune to macOS libmalloc large-slab retention).
 */
class BeMmapBounceRing {
public:
    static constexpr size_t kSlotBytes = BE_SSD_IO_CHUNK; /* 4 MiB */
    static constexpr uint32_t kMaxSlots = 2u;

    BeMmapBounceRing() = default;
    ~BeMmapBounceRing() { release(); }

    BeMmapBounceRing(const BeMmapBounceRing&) = delete;
    BeMmapBounceRing& operator=(const BeMmapBounceRing&) = delete;

    int init(uint32_t num_slots = 2u) {
        release();
        if (num_slots < 1u) num_slots = 1u;
        if (num_slots > kMaxSlots) num_slots = kMaxSlots;
        const size_t total = static_cast<size_t>(num_slots) * kSlotBytes;
        void* p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED || !p) return -ENOMEM;

        /* Prefault every 4 KiB page once at init so async NVMe flushes take zero page faults. */
        volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
        for (size_t off = 0u; off < total; off += BE_SSD_ALIGN) {
            vp[off] = 0u;
        }
        base_       = static_cast<uint8_t*>(p);
        total_bytes_ = total;
        num_slots_  = num_slots;
        return 0;
    }

    void release() {
        if (base_) {
            (void)munmap(base_, total_bytes_);
            base_ = nullptr;
        }
        total_bytes_ = 0u;
        num_slots_   = 0u;
    }

    uint8_t* slot_ptr(uint32_t idx) const {
        if (!base_ || num_slots_ == 0u) return nullptr;
        return base_ + static_cast<size_t>(idx % num_slots_) * kSlotBytes;
    }

    uint32_t num_slots() const { return num_slots_; }
    size_t total_bytes() const { return total_bytes_; }
    bool valid() const { return base_ != nullptr && total_bytes_ > 0u; }

private:
    uint8_t* base_ = nullptr;
    size_t   total_bytes_ = 0u;
    uint32_t num_slots_ = 0u;
};

class BeMFlashKvMacAsync {
public:
    static constexpr uint32_t kQueueCap = 64u;
    static constexpr uint32_t kKnownBlockSlots = 4096u; /* Fixed 64 KiB open-addressed table */

    BeMFlashKvMacAsync() = default;
    ~BeMFlashKvMacAsync() { shutdown(); }

    BeMFlashKvMacAsync(const BeMFlashKvMacAsync&) = delete;
    BeMFlashKvMacAsync& operator=(const BeMFlashKvMacAsync&) = delete;

    /*
     * Attach to an initialized `be_ssd_cache_t` and launch the single persistent background
     * flush worker pinned to QOS_CLASS_USER_INITIATED.
     * `ring_slots`: 1 (strict 4 MiB ceiling) or 2 (strict 8 MiB ceiling: dedicated writer + reader).
     */
    int init(be_ssd_cache_t* cache, uint32_t ring_slots = 2u) {
        shutdown();
        if (!cache || !cache->slots) return -EINVAL;
        int rc = ring_.init(ring_slots);
        if (rc != 0) return rc;

        cache_ = cache;
        slot_read_pins_.assign(cache_->max_slots, 0u);
        slot_user_pinned_.assign(cache_->max_slots, 0u);
        for (uint32_t i = 0u; i < cache_->max_slots; ++i) {
            slot_user_pinned_[i] = cache_->slots[i].pinned ? 1u : 0u;
        }
        known_blocks_.fill(KnownBlockEntry{});
        stats_ = BeMFlashKvMacStats{};
        stats_.peak_ring_bytes = ring_.total_bytes();
        join_count_ = 0ULL;
        join_total_us_ = 0.0;

        q_head_ = 0u;
        q_tail_ = 0u;
        q_count_ = 0u;
        next_seq_ = 1ULL;
        completed_seq_ = 0ULL;
        active_job_present_ = false;
        stop_ = false;
        worker_ready_ = false;
        worker_qos_ok_.store(false, std::memory_order_relaxed);
        default_ssd_flags_.store(BE_SSD_FLAG_NONE, std::memory_order_relaxed);
        tmp_seq_.store(1ULL, std::memory_order_relaxed);

        worker_ = std::thread([this]() { worker_loop(); });
        std::unique_lock<std::mutex> lk(q_mu_);
        ready_cv_.wait(lk, [this]() { return worker_ready_; });
        stats_.worker_qos_user_initiated = worker_qos_ok_.load(std::memory_order_acquire);
        return 0;
    }

    /* Cleanly drain all pending terminal-wait flushes, join worker, and munmap bounce ring. */
    void shutdown() {
        if (worker_.joinable()) {
            drain_all();
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                stop_ = true;
            }
            q_cv_.notify_all();
            worker_.join();
        }
        ring_.release();
        cache_ = nullptr;
        slot_read_pins_.clear();
        slot_user_pinned_.clear();
    }

    /* Optional default codec flags (e.g. BE_SSD_FLAG_EXPSPLIT_BF16 / BE_SSD_FLAG_EXPSPLIT_F16).
     * Defaults to BE_SSD_FLAG_NONE (0 = uncompressed, 100% backward-compatible). */
    int set_default_ssd_flags(uint32_t flags) noexcept {
        if (!be_ssd_valid_codec_flags(flags)) return -EINVAL;
        default_ssd_flags_.store(flags, std::memory_order_release);
        return 0;
    }

    uint32_t default_ssd_flags() const noexcept {
        return default_ssd_flags_.load(std::memory_order_acquire);
    }

    /*
     * Zero-Wait Client Emission: enqueues 4K-block + delta-tail flush to the background
     * QOS_CLASS_USER_INITIATED worker and returns immediately (~few us, 0 ms SSD write wait).
     *
     * Lifetime contract: caller keeps the GPU StorageModeShared buffers referenced by `iovs`
     * immutable during terminal wait until `join_key(req.key_hash)` or `drain_all()` returns.
     * Returns monotonic flush ticket > 0 on success, or 0 on invalid arguments / shutdown.
     */
    uint64_t enqueue_turn_flush(const BeMFlashTurnFlushReq& req) {
        if (!cache_ || !ring_.valid()) return 0ULL;
        if (req.n_blocks == 0u && req.n_tail_iovs == 0u) return 0ULL;
        const uint32_t def_flags = default_ssd_flags_.load(std::memory_order_acquire);
        const uint32_t eff_req_flags = (req.ssd_flags != BE_SSD_FLAG_NONE) ? req.ssd_flags : def_flags;
        if (!be_ssd_valid_codec_flags(eff_req_flags)) return 0ULL;
        if (req.blocks && req.n_blocks > 0u) {
            for (size_t b = 0u; b < req.n_blocks; ++b) {
                if (!be_ssd_valid_codec_flags(req.blocks[b].ssd_flags)) return 0ULL;
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        uint64_t ticket = 0ULL;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            space_cv_.wait(lk, [this]() { return stop_ || q_count_ < kQueueCap; });
            if (stop_) return 0ULL;

            FlushJob& slot = queue_[q_tail_];
            slot.seq                  = next_seq_++;
            slot.key_hash             = req.key_hash;
            slot.parent_hash          = req.parent_hash;
            slot.model_tag            = req.model_tag;
            slot.token_hash_lo        = req.token_hash_lo;
            slot.token_hash_hi        = req.token_hash_hi;
            slot.token_count          = req.token_count;
            slot.pinned               = req.pinned;
            slot.thin_checkpoints_max = req.thin_checkpoints_max;
            slot.ssd_flags            = eff_req_flags;

            slot.blocks.clear();
            slot.block_iov_pool.clear();
            if (req.blocks && req.n_blocks > 0u) {
                slot.blocks.reserve(req.n_blocks);
                for (size_t b = 0u; b < req.n_blocks; ++b) {
                    const size_t start = slot.block_iov_pool.size();
                    if (req.blocks[b].iovs && req.blocks[b].n_iovs > 0u) {
                        slot.block_iov_pool.insert(
                            slot.block_iov_pool.end(),
                            req.blocks[b].iovs,
                            req.blocks[b].iovs + req.blocks[b].n_iovs);
                    }
                    const uint32_t bflags = (req.blocks[b].ssd_flags != BE_SSD_FLAG_NONE)
                        ? req.blocks[b].ssd_flags : eff_req_flags;
                    slot.blocks.push_back(QueuedBlock{
                        req.blocks[b].block_hash,
                        static_cast<uint32_t>(start),
                        static_cast<uint32_t>(req.blocks[b].n_iovs),
                        bflags
                    });
                }
            }

            slot.tail_iovs.clear();
            if (req.tail_iovs && req.n_tail_iovs > 0u) {
                slot.tail_iovs.assign(req.tail_iovs, req.tail_iovs + req.n_tail_iovs);
            }

            ticket   = slot.seq;
            q_tail_  = (q_tail_ + 1u) % kQueueCap;
            ++q_count_;

            const auto t1 = std::chrono::steady_clock::now();
            const double wait_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++stats_.async_enqueued;
                stats_.client_wait_total_us += wait_us;
                if (wait_us > stats_.client_wait_max_us) stats_.client_wait_max_us = wait_us;
                stats_.client_wait_us = stats_.client_wait_total_us / static_cast<double>(stats_.async_enqueued);
            }
        }
        q_cv_.notify_one();
        return ticket;
    }

    /* Check whether `key_hash` is currently queued or actively flushing. */
    bool has_key_in_flight(uint64_t key_hash) {
        std::lock_guard<std::mutex> lk(q_mu_);
        return is_key_in_flight_locked(key_hash);
    }

    /* Check whether `block_hash` is currently queued or actively flushing. */
    bool is_block_in_flight(uint64_t block_hash) {
        std::lock_guard<std::mutex> lk(q_mu_);
        return is_block_in_flight_locked(block_hash);
    }

    /* Fast check whether an immutable 4K block is already committed or queued for write. */
    bool is_block_known_or_inflight(uint64_t block_hash, uint64_t model_tag = 0ULL) {
        if (known_block_contains_(block_hash, model_tag)) return true;
        std::lock_guard<std::mutex> lk(q_mu_);
        return is_block_in_flight_locked(block_hash);
    }

    /* Targeted per-key/per-block hazard synchronization (0 us wait when no conflicting write is in flight!). */
    void join_conflicting_hazards(uint64_t key_hash, const uint64_t* block_hashes, size_t n_blocks) {
        const auto t0 = std::chrono::steady_clock::now();
        bool waited = false;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            auto has_conflict = [&]() -> bool {
                if (key_hash != 0ULL && is_key_in_flight_locked(key_hash)) return true;
                if (block_hashes && n_blocks > 0u) {
                    for (size_t i = 0u; i < n_blocks; ++i) {
                        if (block_hashes[i] != 0ULL && is_block_in_flight_locked(block_hashes[i])) return true;
                    }
                }
                return false;
            };
            if (has_conflict()) {
                waited = true;
                done_cv_.wait(lk, [&]() { return !has_conflict(); });
            }
        }
        if (waited) {
            const auto t1 = std::chrono::steady_clock::now();
            record_join_wait_(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }

    /* Thread-safe slot metadata snapshot under cache_mu_ (safe while background flushes run). */
    bool get_slot_meta_locked(uint64_t key_hash, be_ssd_slot_meta_t* out_meta) {
        if (!cache_ || !cache_->slots) return false;
        std::lock_guard<std::mutex> clk(cache_mu_);
        const uint32_t si = be_ssd_find_by_key(cache_, key_hash);
        if (si == BE_SSD_NONE) return false;
        if (out_meta) *out_meta = cache_->slots[si];
        return true;
    }

    /* Thread-safe synchronous block put under cache_mu_ (joins only conflicting `block_hash`, never drains all!). */
    int put_block_sync_locked(
        uint64_t block_hash,
        uint64_t model_tag,
        const be_ssd_iov_t* iovs,
        size_t n_iovs,
        uint32_t flags)
    {
        if (!cache_ || !iovs || n_iovs == 0u) return -EINVAL;
        if (known_block_contains_(block_hash, model_tag)) return 0;
        if (is_block_in_flight(block_hash)) join_block(block_hash);
        if (known_block_contains_(block_hash, model_tag)) return 0;
        int rc = 0;
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            rc = be_ssd_block_put_iov_flags(cache_, block_hash, model_tag, iovs, n_iovs, flags);
        }
        if (rc == 0) known_block_insert_(block_hash, model_tag, flags);
        return rc;
    }

    /* Thread-safe synchronous tail/slot put under cache_mu_ (joins only conflicting `key_hash`, never drains all!). */
    int put_iov_sync_locked(
        uint64_t key_hash,
        uint64_t parent_hash,
        uint32_t token_count,
        uint64_t model_tag,
        uint64_t token_hash_lo,
        uint64_t token_hash_hi,
        const be_ssd_iov_t* iovs,
        size_t n_iovs,
        uint32_t pinned,
        uint32_t flags)
    {
        if (!cache_ || !iovs || n_iovs == 0u) return -EINVAL;
        if (has_key_in_flight(key_hash)) join_key(key_hash);
        std::lock_guard<std::mutex> clk(cache_mu_);
        return be_ssd_cache_put_iov_flags(
            cache_, key_hash, parent_hash, token_count, model_tag,
            token_hash_lo, token_hash_hi, iovs, n_iovs, pinned, flags);
    }

    void thin_checkpoints_locked(uint32_t max_keep) {
        if (!cache_) return;
        std::lock_guard<std::mutex> clk(cache_mu_);
        be_ssd_cache_thin_checkpoints(cache_, max_keep);
    }

    void enforce_quota_locked(uint64_t extra_bytes = 0ULL, int prefer_blocks = 0) {
        if (!cache_) return;
        std::lock_guard<std::mutex> clk(cache_mu_);
        (void)be_ssd_cache_enforce_quota(cache_, extra_bytes, prefer_blocks);
    }

    uint64_t refresh_external_bytes_locked() {
        if (!cache_) return 0ULL;
        std::lock_guard<std::mutex> clk(cache_mu_);
        be_ssd_refresh_external_bytes(cache_);
        return cache_->external_bytes;
    }

    void collect_unpinned_token_counts_locked(uint64_t model_tag, std::vector<uint64_t>& out_pos) {
        if (!cache_ || !cache_->slots) return;
        std::lock_guard<std::mutex> clk(cache_mu_);
        for (uint32_t si = 0u; si < cache_->max_slots; ++si) {
            if (cache_->slots[si].active && cache_->slots[si].model_tag == model_tag && !cache_->slots[si].pinned) {
                out_pos.push_back(cache_->slots[si].token_count);
            }
        }
    }

    void get_stats_locked(be_ssd_cache_stats_t* out_st) {
        if (!cache_ || !out_st) return;
        std::lock_guard<std::mutex> clk(cache_mu_);
        be_ssd_cache_get_stats_nodrain(cache_, out_st);
    }

    /* Race-free candidate length scan across both committed scache slots and in-flight async flushes. */
    void collect_candidate_lens(
        uint64_t model_tag,
        uint32_t max_ck,
        uint32_t min_eff_ck,
        size_t seq_size,
        std::vector<uint32_t>& out_lens)
    {
        if (cache_ && cache_->slots) {
            std::lock_guard<std::mutex> clk(cache_mu_);
            for (uint32_t si = 0u; si < cache_->max_slots; ++si) {
                const auto& sm = cache_->slots[si];
                if (sm.active && sm.model_tag == model_tag && sm.token_count > 0u && sm.token_count <= max_ck) {
                    const uint32_t eff_ck = (sm.token_count == seq_size) ? (uint32_t)(seq_size - 1u) : sm.token_count;
                    if (eff_ck > min_eff_ck) out_lens.push_back(sm.token_count);
                }
            }
        }
        std::lock_guard<std::mutex> qlk(q_mu_);
        auto check_job = [&](const FlushJob& j) {
            if (j.model_tag == model_tag && j.token_count > 0u && j.token_count <= max_ck) {
                const uint32_t eff_ck = (j.token_count == seq_size) ? (uint32_t)(seq_size - 1u) : j.token_count;
                if (eff_ck > min_eff_ck) out_lens.push_back(j.token_count);
            }
        };
        if (active_job_present_) check_job(active_job_);
        for (uint32_t i = 0u; i < q_count_; ++i) {
            check_job(queue_[(q_head_ + i) % kQueueCap]);
        }
    }

    /* Thread-safe key probe under cache_mu_ (safe while background flushes run). */
    bool contains_key_locked(uint64_t key_hash) {
        if (!cache_) return false;
        std::lock_guard<std::mutex> clk(cache_mu_);
        return be_ssd_find_by_key(cache_, key_hash) != BE_SSD_NONE;
    }

    /* Next-Turn Safe Join: returns immediately (< 0.1 ms) if `key_hash` already finished
     * flushing during terminal wait, or cleanly waits on condition variable if still in flight. */
    void join_key(uint64_t key_hash) {
        const auto t0 = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            done_cv_.wait(lk, [this, key_hash]() {
                return !is_key_in_flight_locked(key_hash);
            });
        }
        const auto t1 = std::chrono::steady_clock::now();
        record_join_wait_(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    /* Wait until a specific 4K block hash is no longer queued or actively being written. */
    void join_block(uint64_t block_hash) {
        const auto t0 = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            done_cv_.wait(lk, [this, block_hash]() {
                return !is_block_in_flight_locked(block_hash);
            });
        }
        const auto t1 = std::chrono::steady_clock::now();
        record_join_wait_(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    /* Wait until a specific enqueue ticket has completed. */
    void join_ticket(uint64_t ticket) {
        if (ticket == 0ULL) return;
        const auto t0 = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            done_cv_.wait(lk, [this, ticket]() {
                return completed_seq_ >= ticket || (stop_ && q_count_ == 0u && !active_job_present_);
            });
        }
        const auto t1 = std::chrono::steady_clock::now();
        record_join_wait_(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    /* Drain all queued and in-flight background flushes. */
    void drain_all() {
        const auto t0 = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            done_cv_.wait(lk, [this]() {
                return q_count_ == 0u && !active_job_present_;
            });
        }
        const auto t1 = std::chrono::steady_clock::now();
        record_join_wait_(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    /*
     * Next-Turn Safe Zero-Concat Scatter-Gather Restore:
     * Joins any in-flight flush for `key_hash` / requested 4K blocks, then streams the delta tail
     * and all 4K shared blocks straight into caller GPU StorageModeShared `iovs` via F_NOCACHE
     * pread through the fixed mmap bounce ring with full PR #58 8-lane 128-bit checksum check.
     *
     * When `use_be_ssd_compat_get` is true, delegates tail restore directly to `be_ssd_cache_get_iov`
     * under `cache_mu_` (proving 100% on-disk wire compatibility with be_ssd_cache.h).
     */
    int restore_turn_iov(
        uint64_t key_hash,
        uint64_t expected_model_tag,
        uint64_t expected_token_hash_lo,
        uint64_t expected_token_hash_hi,
        uint32_t expected_token_count,
        const BeMFlashBlockSpec* blocks,
        size_t n_blocks,
        const be_ssd_iov_t* tail_iovs,
        size_t n_tail_iovs,
        size_t* out_tail_bytes = nullptr,
        uint32_t* out_token_count = nullptr,
        bool use_be_ssd_compat_get = false)
    {
        if (!cache_ || !ring_.valid()) return -EINVAL;

        /* 1. Safe handoff: join any in-flight async flush for this key or any requested block. */
        if (tail_iovs && n_tail_iovs > 0u) join_key(key_hash);
        if (blocks && n_blocks > 0u) {
            for (size_t b = 0u; b < n_blocks; ++b) {
                join_block(blocks[b].block_hash);
            }
        }

        /* 1b. RAII RestorePinGuard: protect active restore chain (parent + child slots + 4K blocks)
         *     from concurrent quota eviction across the entire off-lock NVMe restore window! */
        RestorePinGuard pin_guard(cache_);
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            if (tail_iovs && n_tail_iovs > 0u && key_hash != 0ULL) {
                (void)pin_guard.pin_chain(key_hash);
            }
        }
        if (blocks && n_blocks > 0u) {
            for (size_t b = 0u; b < n_blocks; ++b) {
                (void)pin_guard.pin_block(blocks[b].block_hash);
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        uint64_t total_read_bytes = 0ULL;
        uint64_t blk_reads = 0ULL;
        uint64_t tail_reads = 0ULL;

        /* 2. Restore delta tail via zero-concat scatter-gather F_NOCACHE pread. */
        if (tail_iovs && n_tail_iovs > 0u) {
            int rc = 0;
            if (use_be_ssd_compat_get) {
                std::lock_guard<std::mutex> clk(cache_mu_);
                size_t got_b = 0u;
                uint32_t got_tok = 0u;
                rc = be_ssd_cache_get_iov(
                    cache_, key_hash, expected_model_tag,
                    expected_token_hash_lo, expected_token_hash_hi, expected_token_count,
                    tail_iovs, n_tail_iovs, &got_b, &got_tok);
                if (rc == 0) {
                    if (out_tail_bytes) *out_tail_bytes = got_b;
                    if (out_token_count) *out_token_count = got_tok;
                    uint32_t sidx = be_ssd_find_by_key(cache_, key_hash);
                    total_read_bytes += (sidx != BE_SSD_NONE)
                        ? cache_->slots[sidx].aligned_bytes
                        : be_ssd_align_up(sizeof(be_ssd_entry_hdr_t) + got_b);
                    tail_reads = 1ULL;
                } else if (rc == -4) {
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    ++stats_.checksum_rejects;
                }
            } else {
                uint64_t tail_phys = 0ULL;
                rc = read_tail_iov_locked_offlock_(
                    key_hash, expected_model_tag, expected_token_hash_lo, expected_token_hash_hi,
                    expected_token_count, tail_iovs, n_tail_iovs, out_tail_bytes, out_token_count, &tail_phys);
                if (rc == 0) {
                    total_read_bytes += tail_phys;
                    tail_reads = 1ULL;
                }
            }
            if (rc != 0) return rc;
        }

        /* 3. Restore all immutable 4K-token shared blocks via zero-concat F_NOCACHE pread. */
        if (blocks && n_blocks > 0u) {
            for (size_t b = 0u; b < n_blocks; ++b) {
                if (!blocks[b].iovs || blocks[b].n_iovs == 0u) continue;
                uint64_t blk_phys = 0ULL;
                int brc = read_block_iov_(
                    blocks[b].block_hash, expected_model_tag,
                    blocks[b].iovs, blocks[b].n_iovs, &blk_phys);
                if (brc != 0) return brc;
                total_read_bytes += blk_phys;
                ++blk_reads;
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double rd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            stats_.bytes_read   += total_read_bytes;
            stats_.block_reads  += blk_reads;
            stats_.tail_reads   += tail_reads;
            stats_.read_time_ms += rd_ms;
            if (stats_.read_time_ms > 0.0) {
                stats_.effective_read_gb_s = static_cast<double>(stats_.bytes_read) / (stats_.read_time_ms * 1e6);
            }
        }
        return 0;
    }

    /* Export a 64-byte TB5 disaggregated peer descriptor from an already-persisted 4K block. */
    int export_block_disagg_desc(
        uint64_t block_hash,
        uint16_t peer_node_id,
        BeTb5DisaggKvDesc* out_desc)
    {
        if (!cache_ || !out_desc) return -EINVAL;
        join_block(block_hash);

        char bpath[592];
        be_ssd_block_path(cache_, block_hash, bpath, sizeof(bpath));
        int fd = open(bpath, O_RDONLY);
        if (fd < 0) return -errno;
        be_ssd_blk_hdr_t bh{};
        ssize_t got = pread(fd, &bh, sizeof(bh), 0);
        close(fd);
        if (got != static_cast<ssize_t>(sizeof(bh)) ||
            bh.magic != BE_SSD_BLK_MAGIC || bh.version != BE_SSD_BLK_VERSION ||
            bh.block_hash != block_hash) {
            return -EBADMSG;
        }
        *out_desc = be_tb5_disagg_desc_from_blk_hdr(
            &bh, peer_node_id,
            BE_TB5_DISAGG_FLAG_ZERO_COPY | (cache_->use_direct_io ? BE_TB5_DISAGG_FLAG_NOCACHE_IO : 0u));
        return 0;
    }

    void clear_known_block_index() {
        std::lock_guard<std::mutex> lk(known_mu_);
        known_blocks_.fill(KnownBlockEntry{});
    }

    /*
     * Parallel QOS_CLASS_USER_INITIATED zero-concat scatter-gather preadv restore across all
     * immutable 4K shared blocks AND the single contiguous tail slab simultaneously, saturating
     * Apple Silicon NVMe queue depth under RAII RestorePinGuard with full 128-bit checksum verification!
     */
    int restore_turn_iov_parallel(
        uint64_t key_hash,
        uint64_t expected_model_tag,
        uint64_t expected_token_hash_lo,
        uint64_t expected_token_hash_hi,
        uint32_t expected_token_count,
        const BeMFlashBlockSpec* blocks,
        size_t n_blocks,
        const be_ssd_iov_t* tail_iovs,
        size_t n_tail_iovs,
        uint32_t max_reader_threads = 4u,
        size_t* out_tail_bytes = nullptr,
        uint32_t* out_token_count = nullptr)
    {
        if (!cache_ || !ring_.valid()) return -EINVAL;
        const bool has_tail = (tail_iovs != nullptr && n_tail_iovs > 0u);
        const size_t total_jobs = (has_tail ? 1u : 0u) + ((blocks != nullptr) ? n_blocks : 0u);
        if (total_jobs <= 1u || max_reader_threads <= 1u) {
            return restore_turn_iov(
                key_hash, expected_model_tag, expected_token_hash_lo, expected_token_hash_hi,
                expected_token_count, blocks, n_blocks, tail_iovs, n_tail_iovs,
                out_tail_bytes, out_token_count, false);
        }

        if (has_tail) join_key(key_hash);
        if (blocks && n_blocks > 0u) {
            for (size_t b = 0u; b < n_blocks; ++b) join_block(blocks[b].block_hash);
        }

        /* RAII RestorePinGuard: protect active restore chain + all full 4K blocks across parallel preads! */
        RestorePinGuard pin_guard(cache_);
        if (has_tail && key_hash != 0ULL) {
            std::lock_guard<std::mutex> clk(cache_mu_);
            (void)pin_guard.pin_chain(key_hash);
        }
        if (blocks && n_blocks > 0u) {
            for (size_t b = 0u; b < n_blocks; ++b) {
                (void)pin_guard.pin_block(blocks[b].block_hash);
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t n_thr = static_cast<uint32_t>(std::min<size_t>(
            std::max<size_t>(1u, max_reader_threads), std::min<size_t>(total_jobs, 8u)));
        const uint32_t inner_readers = (total_jobs >= 4u) ? 2u : ((total_jobs >= 2u) ? 4u : 8u);
        std::atomic<size_t> next_job{0u};
        std::atomic<int> first_err{0};
        std::atomic<uint64_t> total_phys_sum{0ULL};
        std::atomic<uint64_t> blk_ok_cnt{0ULL};
        std::atomic<uint64_t> tail_ok_cnt{0ULL};

        auto worker = [&]() {
#ifdef __APPLE__
            (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
            /* Lightweight per-thread mmap bounce ONLY if compressed non-EIDX/small block is encountered */
            uint8_t* local_bounce = nullptr;
            while (true) {
                if (first_err.load(std::memory_order_acquire) != 0) break;
                const size_t j = next_job.fetch_add(1u, std::memory_order_relaxed);
                if (j >= total_jobs) break;

                if (has_tail && j == 0u) {
                    uint64_t tail_phys = 0ULL;
                    int trc = read_tail_iov_locked_offlock_(
                        key_hash, expected_model_tag, expected_token_hash_lo, expected_token_hash_hi,
                        expected_token_count, tail_iovs, n_tail_iovs, out_tail_bytes, out_token_count, &tail_phys);
                    if (trc != 0) {
                        int exp = 0;
                        first_err.compare_exchange_strong(exp, trc);
                        break;
                    }
                    total_phys_sum.fetch_add(tail_phys, std::memory_order_relaxed);
                    tail_ok_cnt.fetch_add(1ULL, std::memory_order_relaxed);
                    continue;
                }

                const size_t b = has_tail ? (j - 1u) : j;
                if (!blocks || b >= n_blocks || !blocks[b].iovs || blocks[b].n_iovs == 0u) continue;

                uint64_t want_bytes = 0ULL;
                for (size_t i = 0u; i < blocks[b].n_iovs; ++i) want_bytes += blocks[b].iovs[i].len;
                if (want_bytes == 0ULL) continue;

                char bpath[592];
                be_ssd_block_path(cache_, blocks[b].block_hash, bpath, sizeof(bpath));
                int fd = be_ssd_open_direct(bpath, 0, static_cast<int>(cache_->use_direct_io));
                if (fd < 0) { int exp = 0; first_err.compare_exchange_strong(exp, 1); break; }

                struct stat st{};
                if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(be_ssd_blk_hdr_t))) {
                    close(fd); int exp = 0; first_err.compare_exchange_strong(exp, 1); break;
                }

                be_ssd_blk_hdr_t bh{};
                uint32_t cflags = BE_SSD_FLAG_NONE;
                uint64_t chk1 = 0ULL, chk2 = 0ULL, phys = 0ULL;
                if (want_bytes < (4u << 20) && !local_bounce) {
                    void* p = mmap(nullptr, BE_SSD_IO_CHUNK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                    if (p != MAP_FAILED && p) local_bounce = static_cast<uint8_t*>(p);
                }
                int brc = be_ssd_stream_read_single_pass_auto_ex(
                    fd, local_bounce, static_cast<uint64_t>(st.st_size),
                    &bh, sizeof(bh), offsetof(be_ssd_blk_hdr_t, reserved), sizeof(bh.reserved),
                    blocks[b].iovs, blocks[b].n_iovs, want_bytes, inner_readers, &cflags, &chk1, &chk2, &phys);
                if (brc == -3 && !local_bounce) {
                    void* p = mmap(nullptr, BE_SSD_IO_CHUNK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                    if (p != MAP_FAILED && p) {
                        local_bounce = static_cast<uint8_t*>(p);
                        brc = be_ssd_stream_read_single_pass_auto_ex(
                            fd, local_bounce, static_cast<uint64_t>(st.st_size),
                            &bh, sizeof(bh), offsetof(be_ssd_blk_hdr_t, reserved), sizeof(bh.reserved),
                            blocks[b].iovs, blocks[b].n_iovs, want_bytes, inner_readers, &cflags, &chk1, &chk2, &phys);
                    }
                }
                close(fd);
                bool blk_corrupt = (brc == -4);
                if (brc == 0) {
                    blk_corrupt =
                        (bh.magic != BE_SSD_BLK_MAGIC || bh.version != BE_SSD_BLK_VERSION ||
                         bh.block_hash != blocks[b].block_hash ||
                         bh.payload_bytes != want_bytes ||
                         chk1 != bh.payload_sum_lo || chk2 != bh.payload_sum_hi);
                    if (blk_corrupt || (expected_model_tag != 0ULL && bh.model_tag != expected_model_tag)) {
                        brc = -4;
                    }
                }
                if (brc != 0) {
                    if (brc == -4) {
                        if (blk_corrupt) {
                            (void)be_ssd_stage_unlink(cache_, bpath);
                            known_block_remove_(blocks[b].block_hash);
                        }
                        {
                            std::lock_guard<std::mutex> clk(cache_mu_);
                            cache_->checksum_rejects++;
                            if (blk_corrupt) {
                                const uint64_t fsz = (st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
                                cache_->blocks_bytes = (cache_->blocks_bytes >= fsz) ? (cache_->blocks_bytes - fsz) : 0ULL;
                            }
                        }
                        std::lock_guard<std::mutex> slk(stats_mu_);
                        ++stats_.checksum_rejects;
                    }
                    int exp = 0; first_err.compare_exchange_strong(exp, brc);
                    break;
                }
                total_phys_sum.fetch_add(phys, std::memory_order_relaxed);
                blk_ok_cnt.fetch_add(1ULL, std::memory_order_relaxed);
            }
            if (local_bounce) (void)munmap(local_bounce, BE_SSD_IO_CHUNK);
        };

        std::vector<std::thread> readers;
        readers.reserve(n_thr);
        for (uint32_t t = 0u; t < n_thr; ++t) readers.emplace_back(worker);
        for (auto& th : readers) th.join();

        int rc = first_err.load(std::memory_order_acquire);
        if (rc != 0) return rc;

        const uint64_t blk_reads = blk_ok_cnt.load(std::memory_order_relaxed);
        const uint64_t tail_reads = tail_ok_cnt.load(std::memory_order_relaxed);
        const uint64_t total_read_bytes = total_phys_sum.load(std::memory_order_relaxed);
        if (blk_reads > 0ULL) {
            std::lock_guard<std::mutex> clk(cache_mu_);
            cache_->block_hits += blk_reads;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double rd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            stats_.bytes_read   += total_read_bytes;
            stats_.block_reads  += blk_reads;
            stats_.tail_reads   += tail_reads;
            stats_.read_time_ms += rd_ms;
            if (stats_.read_time_ms > 0.0) {
                stats_.effective_read_gb_s = static_cast<double>(stats_.bytes_read) / (stats_.read_time_ms * 1e6);
            }
        }
        return 0;
    }

    BeMFlashKvMacStats stats() const {
        std::lock_guard<std::mutex> lk(stats_mu_);
        BeMFlashKvMacStats s = stats_;
        s.nvme_write_yields = be_ssd_write_yield_count();
        s.nvme_write_yield_us = be_ssd_write_yield_total_us();
        return s;
    }

    uint64_t peak_ring_bytes() const { return ring_.total_bytes(); }
    bool worker_qos_user_initiated() const { return worker_qos_ok_.load(std::memory_order_acquire); }

private:
    struct QueuedBlock {
        uint64_t block_hash = 0ULL;
        uint32_t iov_offset = 0u;
        uint32_t iov_count = 0u;
        uint32_t ssd_flags = BE_SSD_FLAG_NONE;
    };

    struct FlushJob {
        uint64_t seq = 0ULL;
        uint64_t key_hash = 0ULL;
        uint64_t parent_hash = 0ULL;
        uint64_t model_tag = 0ULL;
        uint64_t token_hash_lo = 0ULL;
        uint64_t token_hash_hi = 0ULL;
        uint32_t token_count = 0u;
        uint32_t pinned = 0u;
        uint32_t thin_checkpoints_max = 0u;
        uint32_t ssd_flags = BE_SSD_FLAG_NONE;
        std::vector<QueuedBlock> blocks;
        std::vector<be_ssd_iov_t> block_iov_pool;
        std::vector<be_ssd_iov_t> tail_iovs;
    };

    struct KnownBlockEntry {
        uint64_t block_hash = 0ULL;
        uint64_t model_tag = 0ULL;
        uint32_t ssd_flags = BE_SSD_FLAG_NONE;
        uint8_t  occupied = 0u;
    };

    bool is_key_in_flight_locked(uint64_t key_hash) const {
        if (active_job_present_ && active_job_.key_hash == key_hash) return true;
        for (uint32_t i = 0u; i < q_count_; ++i) {
            const uint32_t idx = (q_head_ + i) % kQueueCap;
            if (queue_[idx].key_hash == key_hash) return true;
        }
        return false;
    }

    bool is_block_in_flight_locked(uint64_t block_hash) const {
        if (active_job_present_) {
            for (const auto& qb : active_job_.blocks) {
                if (qb.block_hash == block_hash) return true;
            }
        }
        for (uint32_t i = 0u; i < q_count_; ++i) {
            const uint32_t idx = (q_head_ + i) % kQueueCap;
            for (const auto& qb : queue_[idx].blocks) {
                if (qb.block_hash == block_hash) return true;
            }
        }
        return false;
    }

    void record_join_wait_(double wait_us) {
        std::lock_guard<std::mutex> slk(stats_mu_);
        ++join_count_;
        join_total_us_ += wait_us;
        stats_.join_wait_us = join_total_us_ / static_cast<double>(join_count_);
    }

    bool known_block_contains_(uint64_t block_hash, uint64_t model_tag) const {
        std::lock_guard<std::mutex> lk(known_mu_);
        const uint32_t mask = kKnownBlockSlots - 1u;
        uint32_t idx = static_cast<uint32_t>(be_ssd_fmix_64(block_hash)) & mask;
        for (uint32_t probe = 0u; probe < 16u; ++probe) {
            const auto& e = known_blocks_[(idx + probe) & mask];
            if (!e.occupied) return false;
            if (e.block_hash == block_hash && (model_tag == 0ULL || e.model_tag == model_tag)) {
                return true;
            }
        }
        return false;
    }

    bool known_block_get_flags_(uint64_t block_hash, uint32_t* out_flags) const {
        std::lock_guard<std::mutex> lk(known_mu_);
        const uint32_t mask = kKnownBlockSlots - 1u;
        uint32_t idx = static_cast<uint32_t>(be_ssd_fmix_64(block_hash)) & mask;
        for (uint32_t probe = 0u; probe < 16u; ++probe) {
            const auto& e = known_blocks_[(idx + probe) & mask];
            if (!e.occupied) return false;
            if (e.block_hash == block_hash) {
                if (out_flags) *out_flags = e.ssd_flags;
                return true;
            }
        }
        return false;
    }

    void known_block_remove_(uint64_t block_hash) {
        std::lock_guard<std::mutex> lk(known_mu_);
        const uint32_t mask = kKnownBlockSlots - 1u;
        uint32_t idx = static_cast<uint32_t>(be_ssd_fmix_64(block_hash)) & mask;
        for (uint32_t probe = 0u; probe < 16u; ++probe) {
            auto& e = known_blocks_[(idx + probe) & mask];
            if (e.occupied && e.block_hash == block_hash) {
                e.occupied = 0u;
                e.block_hash = 0ULL;
            }
        }
    }

    void known_block_insert_(uint64_t block_hash, uint64_t model_tag, uint32_t ssd_flags = BE_SSD_FLAG_NONE) {
        std::lock_guard<std::mutex> lk(known_mu_);
        const uint32_t mask = kKnownBlockSlots - 1u;
        uint32_t idx = static_cast<uint32_t>(be_ssd_fmix_64(block_hash)) & mask;
        for (uint32_t probe = 0u; probe < 16u; ++probe) {
            auto& e = known_blocks_[(idx + probe) & mask];
            if (!e.occupied || e.block_hash == block_hash) {
                e.block_hash = block_hash;
                e.model_tag  = model_tag;
                e.ssd_flags  = ssd_flags;
                e.occupied   = 1u;
                return;
            }
        }
        /* Fixed-size bounded table: overwrite primary slot to maintain strict O(1) memory. */
        known_blocks_[idx] = KnownBlockEntry{block_hash, model_tag, ssd_flags, 1u};
    }

    int flush_single_block_(
        uint64_t block_hash,
        uint64_t model_tag,
        const be_ssd_iov_t* iovs,
        size_t n_iovs,
        uint32_t ssd_flags,
        uint64_t* out_dedup_hits,
        uint64_t* out_blk_writes,
        uint64_t* out_bytes_written,
        uint64_t* out_logical_written,
        uint64_t* out_compressed_flushes)
    {
        if (!iovs || n_iovs == 0u) return 0;
        if (!be_ssd_valid_codec_flags(ssd_flags)) return -EINVAL;
        be_ssd_nvme_yield_if_engram();

        /* 1. Fast in-RAM content-addressed dedup check. */
        if (known_block_contains_(block_hash, model_tag)) {
            ++(*out_dedup_hits);
            return 0;
        }

        uint64_t payload_bytes = 0ULL;
        for (size_t i = 0u; i < n_iovs; ++i) payload_bytes += static_cast<uint64_t>(iovs[i].len);
        if (payload_bytes == 0ULL) return 0;

        /* 2. Disk-backed dedup check (exact BE_SSD_BLK_MAGIC / BE_SSD_BLK_VERSION / payload_bytes check). */
        char bpath[592];
        be_ssd_block_path(cache_, block_hash, bpath, sizeof(bpath));
        int old_fd = open(bpath, O_RDONLY);
        if (old_fd >= 0) {
            be_ssd_blk_hdr_t existing{};
            ssize_t got = pread(old_fd, &existing, sizeof(existing), 0);
            close(old_fd);
            if (got == static_cast<ssize_t>(sizeof(existing)) &&
                existing.magic == BE_SSD_BLK_MAGIC &&
                existing.version == BE_SSD_BLK_VERSION &&
                existing.block_hash == block_hash &&
                existing.payload_bytes == payload_bytes &&
                (model_tag == 0ULL || existing.model_tag == model_tag)) {
                known_block_insert_(block_hash, model_tag);
                ++(*out_dedup_hits);
                return 0;
            }
        }

        be_ssd_blk_hdr_t bh{};
        bh.magic         = BE_SSD_BLK_MAGIC;
        bh.version       = BE_SSD_BLK_VERSION;
        bh.block_hash    = block_hash;
        bh.model_tag     = model_tag;
        bh.payload_bytes = payload_bytes;
        bh.reserved      = static_cast<uint64_t>(ssd_flags);

        char tpath[624];
        uint64_t seq = tmp_seq_.fetch_add(1ULL, std::memory_order_relaxed);
        snprintf(tpath, sizeof(tpath), "%s.%llu.tmp", bpath, (unsigned long long)seq);

        const uint64_t blk_est_bytes = sizeof(be_ssd_blk_hdr_t) + payload_bytes;
        if (be_ssd_should_use_nocache_write(static_cast<int>(cache_->use_direct_io), blk_est_bytes)) {
            __atomic_fetch_add(&cache_->nocache_write_opens, 1ULL, __ATOMIC_RELAXED);
        }
        int fd = be_ssd_open_direct_sized(tpath, 1, static_cast<int>(cache_->use_direct_io), blk_est_bytes);
        if (fd < 0) return -5;

        uint64_t sum_lo = 0ULL, sum_hi = 0ULL, written_aligned = 0ULL;
        int rc = 0;
        {
            /* If ring has 1 slot, serialize bounce access against foreground reads; if 2 slots, slot 0 is writer-exclusive! */
            std::unique_lock<std::mutex> rlk(ring_slot0_mu_, std::defer_lock);
            if (ring_.num_slots() == 1u) rlk.lock();
            rc = be_ssd_stream_write_single_pass_flags(
                fd, ring_.slot_ptr(0u), &bh, sizeof(bh),
                offsetof(be_ssd_blk_hdr_t, payload_sum_lo),
                offsetof(be_ssd_blk_hdr_t, payload_sum_hi),
                iovs, n_iovs, payload_bytes, ssd_flags,
                &sum_lo, &sum_hi, &written_aligned);
        }
        if (rc == 0) {
            int tr = ftruncate(fd, static_cast<off_t>(written_aligned));
            (void)tr;
        }
#if defined(__linux__)
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        close(fd);
        if (rc != 0) {
            (void)unlink(tpath);
            return rc;
        }
        if (rename(tpath, bpath) != 0) {
            (void)unlink(tpath);
            return -6;
        }

        known_block_insert_(block_hash, model_tag, ssd_flags);
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            cache_->blocks_bytes += written_aligned;
            cache_->block_writes++;
        }
        ++(*out_blk_writes);
        *out_bytes_written += written_aligned;
        *out_logical_written += payload_bytes;
        if (ssd_flags != BE_SSD_FLAG_NONE) ++(*out_compressed_flushes);
        return 0;
    }

    int flush_tail_(
        const FlushJob& job,
        uint64_t* out_bytes_written,
        uint64_t* out_logical_written,
        uint64_t* out_compressed_flushes)
    {
        if (job.tail_iovs.empty()) return 0;
        if (!be_ssd_valid_codec_flags(job.ssd_flags)) return -EINVAL;
        be_ssd_nvme_yield_if_engram();
        uint64_t payload_bytes = 0ULL;
        for (const auto& iv : job.tail_iovs) payload_bytes += static_cast<uint64_t>(iv.len);
        if (payload_bytes == 0ULL) return 0;

        const uint64_t aligned_est = be_ssd_align_up(sizeof(be_ssd_entry_hdr_t) + payload_bytes);
        uint32_t slot_idx = BE_SSD_NONE;
        char spath[576];
        char tpath[624];

        /* 1. Reserve/allocate a detached cache slot under brief metadata lock. */
        uint64_t hard_cap = 0ULL;
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            hard_cap = be_ssd_exclusive_hard_cap_bytes(cache_);
            if (job.ssd_flags == BE_SSD_FLAG_NONE && aligned_est > hard_cap) return -2;

            slot_idx = be_ssd_find_by_key(cache_, job.key_hash);
            if (slot_idx != BE_SSD_NONE) {
                be_ssd_hash_remove(cache_, slot_idx);
                be_ssd_unlink_lru(cache_, slot_idx);
                if (cache_->used_bytes >= cache_->slots[slot_idx].aligned_bytes) {
                    cache_->used_bytes -= cache_->slots[slot_idx].aligned_bytes;
                } else {
                    cache_->used_bytes = 0ULL;
                }
                if (cache_->active_entries > 0u) cache_->active_entries--;
                cache_->slots[slot_idx].active = 0u;
                cache_->slots[slot_idx].reserved_pad = 0u;
                cache_->recycled_slabs++;
            }

            if (aligned_est > cache_->budget_bytes) {
                /* Exclusive single-entry admission: evict all older unpinned records up front. */
                if (slot_idx == BE_SSD_NONE && cache_->active_entries > 0u) {
                    slot_idx = be_ssd_evict_one_oldest(cache_, 1);
                }
                be_ssd_evict_all_unpinned(cache_, nullptr, 1);
            } else {
                const uint64_t pre_need = aligned_est;
                if (cache_->used_bytes + pre_need > cache_->budget_bytes) {
                    uint64_t target = (cache_->low_watermark_bytes > pre_need)
                        ? (cache_->low_watermark_bytes - pre_need) : 0ULL;
                    while (cache_->used_bytes + pre_need > cache_->budget_bytes ||
                           (cache_->used_bytes > target && cache_->active_entries > 0u)) {
                        int keep = (slot_idx == BE_SSD_NONE) ? 1 : 0;
                        uint32_t evicted = be_ssd_evict_one_oldest(cache_, keep);
                        if (evicted == BE_SSD_NONE) break;
                        if (keep) slot_idx = evicted;
                        if (cache_->used_bytes + pre_need <= cache_->low_watermark_bytes) break;
                    }
                }
            }

            if (slot_idx == BE_SSD_NONE) {
                if (cache_->free_head != BE_SSD_NONE) {
                    slot_idx = cache_->free_head;
                    cache_->free_head = cache_->slots[slot_idx].next;
                } else {
                    slot_idx = be_ssd_evict_one_oldest(cache_, 1);
                    if (slot_idx == BE_SSD_NONE) return -3;
                }
            }

            be_ssd_slot_path(cache_, slot_idx, spath, sizeof(spath));
        }

        /* 2. Off-lock single-pass streaming write + PR #58 8-lane checksum (+ optional NEON expsplit) via fixed 4 MiB bounce. */
        uint64_t seq = tmp_seq_.fetch_add(1ULL, std::memory_order_relaxed);
        snprintf(tpath, sizeof(tpath), "%s.%llu.tmp", spath, (unsigned long long)seq);

        be_ssd_entry_hdr_t hdr{};
        hdr.magic         = BE_SSD_HDR_MAGIC;
        hdr.version       = BE_SSD_HDR_VERSION;
        hdr.key_hash      = job.key_hash;
        hdr.parent_hash   = job.parent_hash;
        hdr.payload_bytes = payload_bytes;
        hdr.model_tag     = job.model_tag;
        hdr.token_hash_lo = job.token_hash_lo;
        hdr.token_hash_hi = job.token_hash_hi;
        hdr.token_count   = job.token_count;
        hdr.reserved      = job.ssd_flags;

        const uint64_t tail_est_bytes = sizeof(be_ssd_entry_hdr_t) + payload_bytes;
        if (be_ssd_should_use_nocache_write(static_cast<int>(cache_->use_direct_io), tail_est_bytes)) {
            __atomic_fetch_add(&cache_->nocache_write_opens, 1ULL, __ATOMIC_RELAXED);
        }
        int fd = be_ssd_open_direct_sized(tpath, 1, static_cast<int>(cache_->use_direct_io), tail_est_bytes);
        if (fd < 0) {
            std::lock_guard<std::mutex> clk(cache_mu_);
            be_ssd_return_slot_free(cache_, slot_idx);
            return -5;
        }

        uint64_t sum_lo = 0ULL, sum_hi = 0ULL, written_aligned = 0ULL;
        int rc = 0;
        {
            std::unique_lock<std::mutex> rlk(ring_slot0_mu_, std::defer_lock);
            if (ring_.num_slots() == 1u) rlk.lock();
            rc = be_ssd_stream_write_single_pass_flags(
                fd, ring_.slot_ptr(0u), &hdr, sizeof(hdr),
                offsetof(be_ssd_entry_hdr_t, payload_sum_lo),
                offsetof(be_ssd_entry_hdr_t, payload_sum_hi),
                job.tail_iovs.data(), job.tail_iovs.size(), payload_bytes,
                job.ssd_flags, &sum_lo, &sum_hi, &written_aligned);
        }
        if (rc == 0) {
            int tr = ftruncate(fd, static_cast<off_t>(written_aligned));
            (void)tr;
        }
#if defined(__linux__)
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        close(fd);
        if (rc != 0) {
            (void)unlink(tpath);
            std::lock_guard<std::mutex> clk(cache_mu_);
            be_ssd_return_slot_free(cache_, slot_idx);
            return rc;
        }

        /* 3. Atomic rename(2) + publish metadata into be_ssd_cache_t under brief cache_mu_. */
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            if (written_aligned > cache_->budget_bytes) {
                if (written_aligned > hard_cap) {
                    (void)unlink(tpath);
                    be_ssd_return_slot_free(cache_, slot_idx);
                    return -2;
                }
                be_ssd_evict_all_unpinned(cache_, nullptr, 1);
                if (be_ssd_total_used_bytes(cache_) > 0ULL) {
                    (void)unlink(tpath);
                    be_ssd_return_slot_free(cache_, slot_idx);
                    return -3;
                }
            } else {
                while (cache_->used_bytes + written_aligned > cache_->budget_bytes) {
                    if (be_ssd_evict_one_oldest(cache_, 0) == BE_SSD_NONE) {
                        (void)unlink(tpath);
                        be_ssd_return_slot_free(cache_, slot_idx);
                        return -3;
                    }
                }
            }
            if (rename(tpath, spath) != 0) {
                (void)unlink(tpath);
                be_ssd_return_slot_free(cache_, slot_idx);
                return -6;
            }
            cache_->tick++;
            be_ssd_slot_meta_t* s = &cache_->slots[slot_idx];
            s->slot_id        = slot_idx;
            s->key_hash       = job.key_hash;
            s->parent_hash    = job.parent_hash;
            s->payload_sum_lo = sum_lo;
            s->payload_sum_hi = sum_hi;
            s->model_tag      = job.model_tag;
            s->token_hash_lo  = job.token_hash_lo;
            s->token_hash_hi  = job.token_hash_hi;
            s->payload_bytes  = payload_bytes;
            s->aligned_bytes  = written_aligned;
            s->last_tick      = cache_->tick;
            s->pinned         = (job.pinned || slot_read_pins_[slot_idx] > 0u) ? 1u : 0u;
            slot_user_pinned_[slot_idx] = job.pinned ? 1u : 0u;
            s->active         = 1u;
            s->token_count    = job.token_count;
            s->reserved_pad   = job.ssd_flags;

            be_ssd_hash_insert(cache_, slot_idx);
            be_ssd_push_head(cache_, slot_idx);
            cache_->used_bytes += written_aligned;
            cache_->active_entries++;
            if (job.thin_checkpoints_max > 0u) {
                be_ssd_cache_thin_checkpoints(cache_, job.thin_checkpoints_max);
            }
            be_ssd_save_manifest(cache_);
        }

        *out_bytes_written += written_aligned;
        *out_logical_written += payload_bytes;
        if (job.ssd_flags != BE_SSD_FLAG_NONE) ++(*out_compressed_flushes);
        return 0;
    }

    int read_tail_iov_locked_offlock_(
        uint64_t key_hash,
        uint64_t expected_model_tag,
        uint64_t expected_token_hash_lo,
        uint64_t expected_token_hash_hi,
        uint32_t expected_token_count,
        const be_ssd_iov_t* iovs,
        size_t n_iovs,
        size_t* out_bytes,
        uint32_t* out_token_count,
        uint64_t* out_phys_read)
    {
        uint32_t slot_idx = BE_SSD_NONE;
        be_ssd_slot_meta_t snap{};
        char spath[576];
        size_t cap_bytes = 0u;
        for (size_t i = 0u; i < n_iovs; ++i) cap_bytes += iovs[i].len;

        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            slot_idx = be_ssd_find_by_key(cache_, key_hash);
            if (slot_idx == BE_SSD_NONE) {
                cache_->misses++;
                return 1;
            }
            snap = cache_->slots[slot_idx];
            if (expected_model_tag != 0ULL && snap.model_tag != expected_model_tag) {
                cache_->checksum_rejects++;
                cache_->misses++;
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++stats_.checksum_rejects;
                return -4;
            }
            if ((expected_token_hash_lo != 0ULL || expected_token_hash_hi != 0ULL) &&
                (snap.token_hash_lo != expected_token_hash_lo || snap.token_hash_hi != expected_token_hash_hi)) {
                cache_->checksum_rejects++;
                cache_->misses++;
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++stats_.checksum_rejects;
                return -4;
            }
            if (expected_token_count != 0u && snap.token_count != expected_token_count) {
                cache_->checksum_rejects++;
                cache_->misses++;
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++stats_.checksum_rejects;
                return -4;
            }
            if (!be_ssd_valid_codec_flags(snap.reserved_pad)) {
                cache_->checksum_rejects++;
                cache_->misses++;
                if (slot_read_pins_[slot_idx] == 0u) {
                    be_ssd_purge_corrupt_slot(cache_, slot_idx);
                }
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++stats_.checksum_rejects;
                return -4;
            }
            const uint64_t min_aligned = (snap.reserved_pad == BE_SSD_FLAG_NONE)
                ? (sizeof(be_ssd_entry_hdr_t) + snap.payload_bytes)
                : static_cast<uint64_t>(BE_SSD_ALIGN);
            if (snap.payload_bytes > cap_bytes || snap.aligned_bytes < min_aligned) {
                cache_->misses++;
                return -2;
            }
            /* Pin slot against eviction while foreground pread runs off-lock. */
            slot_read_pins_[slot_idx]++;
            cache_->slots[slot_idx].pinned = 1u;
            be_ssd_slot_path(cache_, slot_idx, spath, sizeof(spath));
        }

        int fd = be_ssd_open_direct(spath, 0, static_cast<int>(cache_->use_direct_io));
        int rc = 0;
        be_ssd_entry_hdr_t hdr{};
        uint32_t cflags = BE_SSD_FLAG_NONE;
        uint64_t chk1 = 0ULL, chk2 = 0ULL;
        uint64_t phys = 0ULL;

        if (fd < 0) {
            rc = 1;
        } else {
            const uint32_t rslot = (ring_.num_slots() >= 2u) ? 1u : 0u;
            std::mutex& rmu = (rslot == 1u) ? ring_slot1_mu_ : ring_slot0_mu_;
            std::lock_guard<std::mutex> rlk(rmu);
            rc = be_ssd_stream_read_single_pass_auto(
                fd, ring_.slot_ptr(rslot), snap.aligned_bytes,
                &hdr, sizeof(hdr), offsetof(be_ssd_entry_hdr_t, reserved), sizeof(hdr.reserved),
                iovs, n_iovs, snap.payload_bytes, &cflags, &chk1, &chk2, &phys);
#if defined(__linux__)
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            close(fd);
        }

        const bool disk_corrupt = (rc == -4) || (rc == 0 && (
            hdr.magic != BE_SSD_HDR_MAGIC ||
            hdr.version != BE_SSD_HDR_VERSION ||
            hdr.key_hash != key_hash ||
            hdr.payload_bytes != snap.payload_bytes ||
            hdr.reserved != snap.reserved_pad ||
            chk1 != hdr.payload_sum_lo || chk1 != snap.payload_sum_lo ||
            chk2 != hdr.payload_sum_hi || chk2 != snap.payload_sum_hi));
        const bool valid_hdr = (rc == 0) && !disk_corrupt &&
            (expected_model_tag == 0ULL || hdr.model_tag == expected_model_tag) &&
            ((expected_token_hash_lo == 0ULL && expected_token_hash_hi == 0ULL) ||
             (hdr.token_hash_lo == expected_token_hash_lo && hdr.token_hash_hi == expected_token_hash_hi)) &&
            (expected_token_count == 0u || hdr.token_count == expected_token_count);

        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            if (slot_read_pins_[slot_idx] > 0u) slot_read_pins_[slot_idx]--;
            if (slot_read_pins_[slot_idx] == 0u) {
                cache_->slots[slot_idx].pinned = slot_user_pinned_[slot_idx];
            }
            if (rc == -4) {
                cache_->checksum_rejects++;
                cache_->misses++;
            } else if (rc != 0) {
                cache_->misses++;
            } else if (!valid_hdr) {
                cache_->checksum_rejects++;
                cache_->misses++;
                rc = -4;
            } else {
                be_ssd_touch_slot(cache_, slot_idx);
                cache_->hits++;
            }
            if (disk_corrupt && slot_read_pins_[slot_idx] == 0u &&
                cache_->slots[slot_idx].active && cache_->slots[slot_idx].key_hash == key_hash) {
                be_ssd_purge_corrupt_slot(cache_, slot_idx);
            }
        }
        if (rc == -4) {
            std::lock_guard<std::mutex> slk(stats_mu_);
            ++stats_.checksum_rejects;
        }
        if (rc == 0) {
            if (out_bytes) *out_bytes = static_cast<size_t>(hdr.payload_bytes);
            if (out_token_count) *out_token_count = hdr.token_count;
            if (out_phys_read) *out_phys_read = phys;
        }
        return rc;
    }

    int read_block_iov_(
        uint64_t block_hash,
        uint64_t expected_model_tag,
        const be_ssd_iov_t* iovs,
        size_t n_iovs,
        uint64_t* out_phys_read)
    {
        uint64_t want_bytes = 0ULL;
        for (size_t i = 0u; i < n_iovs; ++i) want_bytes += static_cast<uint64_t>(iovs[i].len);
        if (want_bytes == 0ULL) return -1;

        char bpath[592];
        be_ssd_block_path(cache_, block_hash, bpath, sizeof(bpath));
        int fd = be_ssd_open_direct(bpath, 0, static_cast<int>(cache_->use_direct_io));
        if (fd < 0) return 1;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(be_ssd_blk_hdr_t))) {
            close(fd);
            return 1;
        }

        be_ssd_blk_hdr_t bh{};
        uint32_t cflags = BE_SSD_FLAG_NONE;
        uint64_t chk1 = 0ULL, chk2 = 0ULL, phys = 0ULL;
        int rc = 0;
        {
            const uint32_t rslot = (ring_.num_slots() >= 2u) ? 1u : 0u;
            std::mutex& rmu = (rslot == 1u) ? ring_slot1_mu_ : ring_slot0_mu_;
            std::lock_guard<std::mutex> rlk(rmu);
            rc = be_ssd_stream_read_single_pass_auto(
                fd, ring_.slot_ptr(rslot), static_cast<uint64_t>(st.st_size),
                &bh, sizeof(bh), offsetof(be_ssd_blk_hdr_t, reserved), sizeof(bh.reserved),
                iovs, n_iovs, want_bytes, &cflags, &chk1, &chk2, &phys);
        }
#if defined(__linux__)
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        close(fd);
        if (out_phys_read) *out_phys_read = phys;
        if (rc == -4) {
            (void)be_ssd_stage_unlink(cache_, bpath);
            known_block_remove_(block_hash);
            {
                std::lock_guard<std::mutex> clk(cache_mu_);
                cache_->checksum_rejects++;
                const uint64_t fsz = (st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
                cache_->blocks_bytes = (cache_->blocks_bytes >= fsz) ? (cache_->blocks_bytes - fsz) : 0ULL;
            }
            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++stats_.checksum_rejects;
            }
            return -4;
        }
        if (rc != 0) return rc;

        const bool blk_corrupt =
            (bh.magic != BE_SSD_BLK_MAGIC || bh.version != BE_SSD_BLK_VERSION ||
             bh.block_hash != block_hash ||
             bh.payload_bytes != want_bytes ||
             chk1 != bh.payload_sum_lo || chk2 != bh.payload_sum_hi);
        if (blk_corrupt || (expected_model_tag != 0ULL && bh.model_tag != expected_model_tag)) {
            if (blk_corrupt) {
                (void)be_ssd_stage_unlink(cache_, bpath);
                known_block_remove_(block_hash);
            }
            {
                std::lock_guard<std::mutex> clk(cache_mu_);
                cache_->checksum_rejects++;
                if (blk_corrupt) {
                    const uint64_t fsz = (st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
                    cache_->blocks_bytes = (cache_->blocks_bytes >= fsz) ? (cache_->blocks_bytes - fsz) : 0ULL;
                }
            }
            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++stats_.checksum_rejects;
            }
            return -4;
        }
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            cache_->block_hits++;
        }
        return 0;
    }

    void worker_loop() {
#ifdef __APPLE__
        /* Pin to QOS_CLASS_USER_INITIATED (NEVER UTILITY!) to prevent E-core throttling. */
        if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) == 0) {
            qos_class_t actual = QOS_CLASS_UNSPECIFIED;
            int rel = 0;
            if (pthread_get_qos_class_np(pthread_self(), &actual, &rel) == 0 &&
                actual == QOS_CLASS_USER_INITIATED) {
                worker_qos_ok_.store(true, std::memory_order_release);
            }
        }
#else
        worker_qos_ok_.store(true, std::memory_order_release);
#endif
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            worker_ready_ = true;
        }
        ready_cv_.notify_one();

        while (true) {
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [this]() { return stop_ || q_count_ > 0u; });
                if (stop_ && q_count_ == 0u) break;
                active_job_         = std::move(queue_[q_head_]);
                q_head_             = (q_head_ + 1u) % kQueueCap;
                --q_count_;
                active_job_present_ = true;
            }
            space_cv_.notify_one();

            const auto t0 = std::chrono::steady_clock::now();
            uint64_t dedup_hits = 0ULL;
            uint64_t blk_writes = 0ULL;
            uint64_t tail_writes = 0ULL;
            uint64_t written = 0ULL;
            uint64_t logical_written = 0ULL;
            uint64_t comp_flushes = 0ULL;
            int job_err = 0;

            for (const auto& qb : active_job_.blocks) {
                const be_ssd_iov_t* biovs = (qb.iov_count > 0u)
                    ? (active_job_.block_iov_pool.data() + qb.iov_offset) : nullptr;
                int brc = flush_single_block_(
                    qb.block_hash, active_job_.model_tag, biovs, qb.iov_count, qb.ssd_flags,
                    &dedup_hits, &blk_writes, &written, &logical_written, &comp_flushes);
                if (brc != 0 && job_err == 0) job_err = brc;
            }

            if (!active_job_.tail_iovs.empty()) {
                int trc = flush_tail_(active_job_, &written, &logical_written, &comp_flushes);
                if (trc == 0) tail_writes = 1ULL;
                else if (job_err == 0) job_err = trc;
            }

            const auto t1 = std::chrono::steady_clock::now();
            const double flush_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++stats_.async_completed;
                if (job_err != 0) ++stats_.async_errors;
                stats_.bg_flush_ms           += flush_ms;
                stats_.bg_flush_last_ms       = flush_ms;
                stats_.block_dedup_hits      += dedup_hits;
                stats_.block_writes          += blk_writes;
                stats_.tail_writes           += tail_writes;
                stats_.bytes_written         += written;
                stats_.logical_bytes_written += logical_written;
                stats_.compressed_flushes    += comp_flushes;
                if (stats_.bg_flush_ms > 0.0) {
                    stats_.effective_write_gb_s =
                        static_cast<double>(stats_.bytes_written) / (stats_.bg_flush_ms * 1e6);
                }
            }

            {
                std::lock_guard<std::mutex> lk(q_mu_);
                completed_seq_      = active_job_.seq;
                active_job_present_ = false;
            }
            done_cv_.notify_all();
        }
    }

    be_ssd_cache_t* cache_ = nullptr;
    BeMmapBounceRing ring_;
    std::atomic<uint32_t> default_ssd_flags_{BE_SSD_FLAG_NONE};

    std::mutex cache_mu_;
    std::vector<uint32_t> slot_read_pins_;
    std::vector<uint8_t>  slot_user_pinned_;

    std::mutex ring_slot0_mu_;
    std::mutex ring_slot1_mu_;

    mutable std::mutex known_mu_;
    std::array<KnownBlockEntry, kKnownBlockSlots> known_blocks_{};

    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::condition_variable space_cv_;
    std::condition_variable done_cv_;
    std::condition_variable ready_cv_;
    std::array<FlushJob, kQueueCap> queue_{};
    uint32_t q_head_ = 0u;
    uint32_t q_tail_ = 0u;
    uint32_t q_count_ = 0u;
    uint64_t next_seq_ = 1ULL;
    uint64_t completed_seq_ = 0ULL;
    FlushJob active_job_{};
    bool active_job_present_ = false;
    bool stop_ = false;
    bool worker_ready_ = false;
    std::atomic<bool> worker_qos_ok_{false};
    std::atomic<uint64_t> tmp_seq_{1ULL};
    std::thread worker_;

    mutable std::mutex stats_mu_;
    BeMFlashKvMacStats stats_{};
    uint64_t join_count_ = 0ULL;
    double   join_total_us_ = 0.0;
};

/* ----------------------------------------------------------------------------
 * 3. BeGlobalHotExpertPool — Shared Global Cross-Layer / Cross-Request Pool
 * ---------------------------------------------------------------------------- */

struct BeGlobalPoolPlan {
    uint32_t requested_total_slots = 0u;
    uint32_t total_gpu_slots = 0u;
    uint32_t reserved_floor_slots = 0u;
    uint32_t floating_slots = 0u;
    uint64_t slot_stride_bytes = 0ULL;
    uint64_t gpu_arena_bytes = 0ULL;
    uint64_t ram_bytes = 0ULL; /* ALWAYS 0 on Apple Silicon UMA! */
    BeHeadroomCapResult headroom{};
};

struct BeGlobalHotPoolStats {
    uint32_t total_gpu_slots = 0u;
    uint32_t reserved_floor_slots = 0u;
    uint32_t floating_slots = 0u;
    uint64_t gpu_arena_bytes = 0ULL;
    uint64_t ram_bytes = 0ULL; /* Strictly 0 on Apple Silicon UMA */
    uint64_t cache_hits = 0ULL;
    uint64_t cache_misses = 0ULL;
    uint64_t cross_request_hits = 0ULL;
    uint64_t warmup_hits = 0ULL;
    uint64_t lookahead_l1_hits = 0ULL;
    uint64_t lookahead_l2_hits = 0ULL;
    uint64_t in_flight_dedup_hits = 0ULL;
    uint64_t evictions = 0ULL;
    uint64_t cross_layer_migrations = 0ULL;
    uint64_t wtinylfu_rejects = 0ULL;
    uint64_t bytes_read = 0ULL;
    uint64_t logical_bytes_read = 0ULL;
    uint64_t syscalls = 0ULL;
    double   hit_rate() const {
        const uint64_t tot = cache_hits + cache_misses;
        return tot ? static_cast<double>(cache_hits) / static_cast<double>(tot) : 0.0;
    }
    double   read_amp() const {
        return logical_bytes_read ? static_cast<double>(bytes_read) / static_cast<double>(logical_bytes_read) : 1.0;
    }
};

struct BeWarmupPlanEntry {
    uint32_t layer_id = 0u;
    uint32_t expert_id = 0u;
    uint32_t prefill_count = 0u;
    uint8_t  is_floor_guaranteed = 0u;
};

struct BeWarmupStats {
    uint32_t planned_experts = 0u;
    uint32_t loaded_experts = 0u;
    uint32_t already_resident = 0u;
    uint64_t bytes_read = 0ULL;
    uint64_t logical_bytes_read = 0ULL;
    uint64_t syscalls = 0ULL;
    uint64_t coalesced_blobs = 0ULL;
    double   warmup_ms = 0.0;
    double   read_amp = 1.0;
    double   effective_gb_s = 0.0;
};

/*
 * Plan global fixed-cap GPU slot arena subject to Apple Silicon UMA (ram_bytes = 0) and
 * macOS memory-compressor headroom capping (`cap_gpu_slots_for_headroom`).
 */
static inline BeGlobalPoolPlan be_plan_global_expert_pool(
    uint64_t total_uma_bytes,
    uint64_t base_resident_bytes,
    uint32_t num_moe_layers,
    uint32_t requested_total_slots,
    uint64_t bytes_per_expert,
    const uint32_t* top_k_per_layer,
    uint64_t custom_reserve_bytes = 0ULL)
{
    BeGlobalPoolPlan plan{};
    if (num_moe_layers == 0u || bytes_per_expert == 0ULL || !top_k_per_layer) return plan;

    const uint64_t stride = (bytes_per_expert + 63ULL) & ~63ULL;
    plan.slot_stride_bytes     = stride;
    plan.requested_total_slots = requested_total_slots;

    std::vector<uint32_t> req_per_layer(num_moe_layers, 0u);
    std::vector<uint64_t> bpe_per_layer(num_moe_layers, stride);
    std::vector<uint32_t> capped_per_layer(num_moe_layers, 0u);

    uint32_t sum_floor = 0u;
    uint32_t max_top_k = 1u;
    for (uint32_t l = 0u; l < num_moe_layers; ++l) {
        uint32_t tk = top_k_per_layer[l] ? top_k_per_layer[l] : 1u;
        sum_floor += tk;
        if (tk > max_top_k) max_top_k = tk;
    }

    uint32_t eff_req = std::max(requested_total_slots, max_top_k);
    if (eff_req >= sum_floor) {
        const uint32_t extra = eff_req - sum_floor;
        const uint32_t base_extra = extra / num_moe_layers;
        const uint32_t rem_extra  = extra % num_moe_layers;
        for (uint32_t l = 0u; l < num_moe_layers; ++l) {
            uint32_t tk = top_k_per_layer[l] ? top_k_per_layer[l] : 1u;
            req_per_layer[l] = tk + base_extra + ((l < rem_extra) ? 1u : 0u);
        }
    } else {
        for (uint32_t l = 0u; l < num_moe_layers; ++l) {
            req_per_layer[l] = top_k_per_layer[l] ? top_k_per_layer[l] : 1u;
        }
    }

    if (total_uma_bytes > 0ULL) {
        plan.headroom = cap_gpu_slots_for_headroom(
            total_uma_bytes, base_resident_bytes, num_moe_layers,
            req_per_layer.data(), bpe_per_layer.data(), top_k_per_layer,
            capped_per_layer.data(), custom_reserve_bytes);
        uint32_t capped_sum = 0u;
        for (uint32_t l = 0u; l < num_moe_layers; ++l) capped_sum += capped_per_layer[l];
        plan.total_gpu_slots = std::min(eff_req, std::max(capped_sum, max_top_k));
    } else {
        plan.total_gpu_slots = eff_req;
    }

    plan.reserved_floor_slots = (plan.total_gpu_slots >= sum_floor) ? sum_floor : 0u;
    plan.floating_slots       = plan.total_gpu_slots - plan.reserved_floor_slots;
    plan.gpu_arena_bytes      = static_cast<uint64_t>(plan.total_gpu_slots) * stride;
    /* Apple Silicon UMA Rule: strictly ram_bytes = 0 (no duplicate CPU RAM tier). */
    plan.ram_bytes            = be_platform_is_uma() ? 0ULL : 0ULL;
    return plan;
}

class BeGlobalHotExpertPool {
public:
    static constexpr uint8_t kSourceDemand   = 0u;
    static constexpr uint8_t kSourceStageL1  = 1u;
    static constexpr uint8_t kSourceStageL2  = 2u;
    static constexpr uint8_t kSourceWarmup   = 3u;

    struct Reservation {
        uint32_t layer_id = 0u;
        uint32_t expert_id = 0u;
        int32_t  global_slot = -1;
        uint8_t* uma_ptr = nullptr;
    };

    BeGlobalHotExpertPool() = default;
    ~BeGlobalHotExpertPool() { shutdown(); }

    BeGlobalHotExpertPool(const BeGlobalHotExpertPool&) = delete;
    BeGlobalHotExpertPool& operator=(const BeGlobalHotExpertPool&) = delete;

    /*
     * Initialize a single global fixed-cap GPU slot arena shared across all layers & requests.
     * Uses mmap/munmap when internally allocated (0 libmalloc large-slab retention) and enforces
     * Apple Silicon UMA `ram_bytes = 0` + `cap_gpu_slots_for_headroom` when `total_uma_bytes > 0`.
     */
    int init(
        uint32_t num_layers,
        uint32_t max_experts,
        uint32_t requested_total_gpu_slots,
        uint64_t slot_stride_bytes,
        const uint32_t* top_k_per_layer,
        BeExpertIoPool* io_pool,
        BeShardFdCache* fd_cache,
        uint64_t total_uma_bytes = 0ULL,
        uint64_t base_resident_bytes = 0ULL,
        uint64_t custom_reserve_bytes = 0ULL,
        uint32_t coalesce_gap_bytes = BE_EXPERT_DEFAULT_COALESCE_B,
        uint8_t* external_uma_arena = nullptr)
    {
        shutdown();
        if (num_layers == 0u || max_experts == 0u || requested_total_gpu_slots == 0u ||
            slot_stride_bytes == 0ULL || !top_k_per_layer || !io_pool || !fd_cache) {
            return -EINVAL;
        }

        BeGlobalPoolPlan plan = be_plan_global_expert_pool(
            total_uma_bytes, base_resident_bytes, num_layers,
            requested_total_gpu_slots, slot_stride_bytes, top_k_per_layer, custom_reserve_bytes);

        num_layers_         = num_layers;
        max_experts_        = max_experts;
        total_gpu_slots_    = plan.total_gpu_slots;
        slot_stride_bytes_  = plan.slot_stride_bytes;
        coalesce_gap_bytes_ = coalesce_gap_bytes;
        io_pool_            = io_pool;
        fd_cache_           = fd_cache;
        arena_bytes_        = plan.gpu_arena_bytes;

        layer_top_k_.assign(top_k_per_layer, top_k_per_layer + num_layers);
        layer_floor_.assign(num_layers, 0u);
        layer_resident_.assign(num_layers, 0u);
        layer_descs_.assign(num_layers, BeExpertDescriptor{});
        layer_configured_.assign(num_layers, 0u);

        uint32_t sum_floor = 0u;
        for (uint32_t l = 0u; l < num_layers; ++l) {
            uint32_t tk = layer_top_k_[l] ? layer_top_k_[l] : 1u;
            layer_top_k_[l] = tk;
            sum_floor += tk;
        }
        if (total_gpu_slots_ >= sum_floor) {
            for (uint32_t l = 0u; l < num_layers; ++l) layer_floor_[l] = layer_top_k_[l];
            reserved_floor_slots_ = sum_floor;
        } else {
            /* Ultra-tight memory fallback: executing layers remain deadlock-free via pin_count > 0. */
            reserved_floor_slots_ = 0u;
        }

        if (external_uma_arena) {
            arena_base_   = external_uma_arena;
            arena_mmap_   = false;
            arena_malloc_ = false;
        } else {
            const size_t alloc_sz = static_cast<size_t>(
                be_ssd_align_up(arena_bytes_ ? arena_bytes_ : BE_SSD_ALIGN));
            void* p = mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p != MAP_FAILED && p) {
                arena_base_       = static_cast<uint8_t*>(p);
                arena_alloc_size_ = alloc_sz;
                arena_mmap_       = true;
            } else {
                void* raw = nullptr;
                if (posix_memalign(&raw, BE_SSD_ALIGN, alloc_sz) != 0 || !raw) {
                    shutdown();
                    return -ENOMEM;
                }
                memset(raw, 0, alloc_sz);
                arena_base_       = static_cast<uint8_t*>(raw);
                arena_alloc_size_ = alloc_sz;
                arena_malloc_     = true;
            }
        }

        const size_t dense_n = static_cast<size_t>(num_layers_) * max_experts_;
        slot_table_.assign(dense_n, -1);
        in_flight_bits_.assign((dense_n + 63u) / 64u, 0ULL);
        slots_.assign(total_gpu_slots_, GlobalSlot{});
        free_stack_.resize(total_gpu_slots_);
        for (uint32_t s = 0u; s < total_gpu_slots_; ++s) {
            slots_[s].uma_ptr = arena_base_ + static_cast<size_t>(s) * static_cast<size_t>(slot_stride_bytes_);
            free_stack_[s]    = total_gpu_slots_ - 1u - s;
        }

        sketch_.init(std::max<size_t>(1024u, dense_n));
        gdsf_clock_          = 0.0;
        tick_                = 0ULL;
        in_flight_done_epoch_ = 0ULL;
        current_request_id_  = 1ULL;
        stats_               = BeGlobalHotPoolStats{};
        stats_.total_gpu_slots      = total_gpu_slots_;
        stats_.reserved_floor_slots = reserved_floor_slots_;
        stats_.floating_slots       = total_gpu_slots_ - reserved_floor_slots_;
        stats_.gpu_arena_bytes      = arena_bytes_;
        stats_.ram_bytes            = 0ULL; /* Strictly 0 on Apple Silicon UMA */
        return 0;
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(mu_);
        if (arena_base_) {
            if (arena_mmap_) {
                (void)munmap(arena_base_, arena_alloc_size_);
            } else if (arena_malloc_) {
                free(arena_base_);
            }
            arena_base_ = nullptr;
        }
        arena_alloc_size_ = 0u;
        arena_mmap_       = false;
        arena_malloc_     = false;
        slots_.clear();
        free_stack_.clear();
        slot_table_.clear();
        in_flight_bits_.clear();
        layer_top_k_.clear();
        layer_floor_.clear();
        layer_resident_.clear();
        layer_descs_.clear();
        layer_configured_.clear();
    }

    int configure_layer_descriptor(uint32_t layer_id, const BeExpertDescriptor& desc) {
        if (layer_id >= num_layers_ || desc.num_experts == 0u || desc.num_experts > max_experts_ ||
            desc.total_bytes_per_expert > slot_stride_bytes_) {
            return -EINVAL;
        }
        std::lock_guard<std::mutex> lk(mu_);
        layer_descs_[layer_id]      = desc;
        layer_configured_[layer_id] = 1u;
        return 0;
    }

    /*
     * Mark start of a new inference request / tool-call turn.
     * Preserves all resident hot experts across turns for cross-request persistence!
     */
    void begin_request(uint64_t request_id) {
        std::lock_guard<std::mutex> lk(mu_);
        current_request_id_ = (request_id != 0ULL) ? request_id : (current_request_id_ + 1ULL);
    }

    /* Seed W-TinyLFU sketch from prefill routing frequency so freshly warmed experts stay protected. */
    void seed_frequency(uint32_t layer_id, uint32_t expert_id, uint32_t scaled_boost) {
        if (layer_id >= num_layers_ || expert_id >= max_experts_) return;
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t sk = sketch_key_(layer_id, expert_id);
        const uint32_t reps = std::min<uint32_t>(scaled_boost, 12u);
        for (uint32_t i = 0u; i < reps; ++i) sketch_.increment(sk);
    }

    /* O(1) resident lookup. */
    int32_t lookup_slot_fast(uint32_t layer_id, uint32_t expert_id) const {
        if (layer_id >= num_layers_ || expert_id >= max_experts_) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        return slot_table_[dense_idx_(layer_id, expert_id)];
    }

    uint32_t layer_resident_count(uint32_t layer_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        return (layer_id < layer_resident_.size()) ? layer_resident_[layer_id] : 0u;
    }

    uint32_t layer_floor(uint32_t layer_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        return (layer_id < layer_floor_.size()) ? layer_floor_[layer_id] : 0u;
    }

    uint32_t num_layers() const { return num_layers_; }
    uint32_t max_experts() const { return max_experts_; }
    uint32_t total_gpu_slots() const { return total_gpu_slots_; }
    uint32_t reserved_floor_slots() const { return reserved_floor_slots_; }
    uint32_t floating_slots() const { return total_gpu_slots_ - reserved_floor_slots_; }
    uint32_t coalesce_gap_bytes() const { return coalesce_gap_bytes_; }
    BeExpertIoPool* io_pool() const { return io_pool_; }
    BeShardFdCache* fd_cache() const { return fd_cache_; }

    uint32_t total_pinned_slots() const {
        std::lock_guard<std::mutex> lk(mu_);
        uint32_t sum = 0u;
        for (const auto& gs : slots_) sum += gs.pin_count;
        return sum;
    }

    uint32_t total_loading_slots() const {
        std::lock_guard<std::mutex> lk(mu_);
        return count_loading_slots_locked_();
    }

    uint32_t total_in_flight_bits() const {
        std::lock_guard<std::mutex> lk(mu_);
        uint32_t sum = 0u;
        for (uint64_t w : in_flight_bits_) {
            sum += static_cast<uint32_t>(__builtin_popcountll(w));
        }
        return sum;
    }

    uint32_t free_slot_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return static_cast<uint32_t>(free_stack_.size());
    }

    /*
     * Foreground demand acquire for executing layer `layer_id`:
     *  - O(1) hit -> pins slot, tracks cross-request / warmup / lookahead hits.
     *  - In-flight hit -> awaits active lookahead/warmup load (0 duplicate NVMe reads!).
     *  - Cold miss -> allocates/evicts global slot respecting per-layer top_k floors, runs
     *    ONE coalesced parallel pread via BeExpertIoPool.
     *  - P0-22 All-or-Nothing Atomic Reservation: waits on `in_flight_cv_` without holding
     *    partial pins/reservations when `loading` slots exist, and on `-ENOSPC` rolls back
     *    100% of earlier `pin_count`s, `in_flight_bits_`, `loading`, `layer_resident_`, and
     *    `free_stack_` entries cleanly (ZERO leaked pins or in-flight bits!).
     * Caller MUST call `release_experts()` when layer compute completes.
     */
    int acquire_experts(
        uint32_t layer_id,
        const uint32_t* expert_ids,
        size_t n_experts,
        int32_t* out_slots,
        uint8_t** out_ptrs = nullptr,
        uint64_t request_id = 0ULL)
    {
        if (layer_id >= num_layers_ || !expert_ids || !out_slots || n_experts == 0u) return -EINVAL;

        std::vector<uint32_t> unique_req(expert_ids, expert_ids + n_experts);
        std::sort(unique_req.begin(), unique_req.end());
        unique_req.erase(std::unique(unique_req.begin(), unique_req.end()), unique_req.end());

        struct HitPinRecord {
            int32_t slot_idx;
            uint32_t expert_id;
            uint8_t prev_source_tag;
            uint64_t prev_request_id;
        };
        std::vector<HitPinRecord> hit_pins;
        hit_pins.reserve(unique_req.size());
        std::vector<Reservation> to_load;
        to_load.reserve(unique_req.size());
        BeExpertDescriptor desc_copy{};

        {
            std::unique_lock<std::mutex> lk(mu_);
            if (!layer_configured_[layer_id]) return -ENOENT;
            desc_copy = layer_descs_[layer_id];
            if (unique_req.size() > total_gpu_slots_) return -ENOSPC;
            for (uint32_t e : unique_req) {
                if (e >= desc_copy.num_experts) return -EINVAL;
            }

            auto rollback_partial_locked = [&]() {
                for (const auto& hp : hit_pins) {
                    GlobalSlot& hgs = slots_[static_cast<size_t>(hp.slot_idx)];
                    if (hgs.pin_count > 0u) hgs.pin_count -= 1u;
                    hgs.source_tag = hp.prev_source_tag;
                }
                hit_pins.clear();

                if (!to_load.empty()) {
                    for (const auto& r : to_load) {
                        const size_t rdidx = dense_idx_(r.layer_id, r.expert_id);
                        set_in_flight_locked_(rdidx, false);
                        GlobalSlot& rgs = slots_[static_cast<size_t>(r.global_slot)];
                        rgs.loading   = 0u;
                        rgs.valid     = 0u;
                        rgs.layer_id  = -1;
                        rgs.expert_id = -1;
                        if (rgs.pin_count > 0u) rgs.pin_count -= 1u;
                        if (layer_resident_[r.layer_id] > 0u) layer_resident_[r.layer_id]--;
                        free_stack_.push_back(static_cast<uint32_t>(r.global_slot));
                    }
                    to_load.clear();
                    ++in_flight_done_epoch_;
                    in_flight_cv_.notify_all();
                }
            };

            for (;;) {
                /* Wait for any in-flight target expert BEFORE holding any partial pins/slots
                 * (eliminates AB-BA in-flight wait deadlocks across concurrent threads). */
                bool waited_inflight = false;
                for (uint32_t e : unique_req) {
                    const size_t didx = dense_idx_(layer_id, e);
                    if (get_in_flight_locked_(didx)) {
                        ++stats_.in_flight_dedup_hits;
                        in_flight_cv_.wait(lk, [this, didx]() { return !get_in_flight_locked_(didx); });
                        waited_inflight = true;
                        break;
                    }
                }
                if (waited_inflight) continue;

                const uint64_t req_id = (request_id != 0ULL) ? request_id : current_request_id_;
                bool need_retry = false;
                for (uint32_t e : unique_req) {
                    const size_t didx = dense_idx_(layer_id, e);
                    const int32_t s = slot_table_[didx];
                    if (s >= 0) {
                        GlobalSlot& gs = slots_[static_cast<size_t>(s)];
                        hit_pins.push_back(HitPinRecord{s, e, gs.source_tag, gs.last_request_id});
                        gs.source_tag = kSourceDemand;
                        gs.pin_count += 1u;
                    } else {
                        const int32_t ns = allocate_or_evict_locked_(layer_id, e, /*allow_wtinylfu_reject=*/false);
                        if (ns < 0) {
                            rollback_partial_locked();
                            if (count_loading_slots_locked_() > 0u) {
                                const uint64_t seen_ep = in_flight_done_epoch_;
                                in_flight_cv_.wait(lk, [this, seen_ep]() {
                                    return in_flight_done_epoch_ != seen_ep || count_loading_slots_locked_() == 0u;
                                });
                                need_retry = true;
                                break;
                            }
                            return -ENOSPC;
                        }
                        set_in_flight_locked_(didx, true);
                        GlobalSlot& gs = slots_[static_cast<size_t>(ns)];
                        gs.layer_id        = static_cast<int32_t>(layer_id);
                        gs.expert_id       = static_cast<int32_t>(e);
                        gs.loading         = 1u;
                        gs.valid           = 0u;
                        gs.source_tag      = kSourceDemand;
                        gs.last_request_id = req_id;
                        gs.pin_count      += 1u;
                        layer_resident_[layer_id]++;
                        to_load.push_back(Reservation{layer_id, e, ns, gs.uma_ptr});
                    }
                }
                if (need_retry) continue;

                /* All requested experts succeeded atomically: commit hit/miss telemetry & GDSF updates! */
                stats_.cache_hits   += hit_pins.size();
                stats_.cache_misses += to_load.size();
                for (const auto& hp : hit_pins) {
                    if (hp.prev_request_id != 0ULL && hp.prev_request_id != req_id) {
                        ++stats_.cross_request_hits;
                    }
                    if (hp.prev_source_tag == kSourceWarmup) {
                        ++stats_.warmup_hits;
                    } else if (hp.prev_source_tag == kSourceStageL1) {
                        ++stats_.lookahead_l1_hits;
                    } else if (hp.prev_source_tag == kSourceStageL2) {
                        ++stats_.lookahead_l2_hits;
                    }
                    touch_slot_locked_(hp.slot_idx, layer_id, hp.expert_id, req_id,
                                       /*cross_req_boost=*/(hp.prev_request_id != req_id));
                }
                break;
            }
        }

        int io_rc = 0;
        if (!to_load.empty()) {
            std::vector<BeExpertReadJob> jobs;
            jobs.reserve(to_load.size() * BE_EXPERT_MAX_COMPONENTS);
            for (const auto& r : to_load) {
                BeExpertReadJob tmp[BE_EXPERT_MAX_COMPONENTS * 2u];
                uint32_t nj = be_expert_resolve_read_jobs(
                    &desc_copy, r.expert_id, fd_cache_->raw_fds(), fd_cache_->size(),
                    r.uma_ptr, tmp, BE_EXPERT_MAX_COMPONENTS * 2u);
                for (uint32_t j = 0u; j < nj; ++j) jobs.push_back(tmp[j]);
            }

            BeExpertIoStats ist{};
            io_rc = io_pool_->read_stacked_parallel(jobs.data(), jobs.size(), &ist, coalesce_gap_bytes_);

            {
                std::lock_guard<std::mutex> lk(mu_);
                const uint64_t req_id = (request_id != 0ULL) ? request_id : current_request_id_;
                stats_.bytes_read         += ist.bytes_read;
                stats_.logical_bytes_read += ist.logical_bytes;
                stats_.syscalls           += ist.syscalls;
                for (const auto& r : to_load) {
                    const size_t didx = dense_idx_(r.layer_id, r.expert_id);
                    GlobalSlot& gs = slots_[static_cast<size_t>(r.global_slot)];
                    gs.loading = 0u;
                    if (io_rc == 0) {
                        gs.valid     = 1u;
                        gs.byte_size = layer_descs_[r.layer_id].total_bytes_per_expert;
                        slot_table_[didx] = r.global_slot;
                        touch_slot_locked_(r.global_slot, r.layer_id, r.expert_id, req_id, false);
                    } else {
                        if (layer_resident_[r.layer_id] > 0u) layer_resident_[r.layer_id]--;
                        gs.layer_id  = -1;
                        gs.expert_id = -1;
                        gs.valid     = 0u;
                        if (gs.pin_count > 0u) gs.pin_count -= 1u;
                        free_stack_.push_back(static_cast<uint32_t>(r.global_slot));
                    }
                    set_in_flight_locked_(didx, false);
                }
                ++in_flight_done_epoch_;
            }
            in_flight_cv_.notify_all();
        }

        if (io_rc != 0) {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& hp : hit_pins) {
                GlobalSlot& hgs = slots_[static_cast<size_t>(hp.slot_idx)];
                if (hgs.pin_count > 0u) hgs.pin_count -= 1u;
            }
            return io_rc;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 0u; i < n_experts; ++i) {
                int32_t s = slot_table_[dense_idx_(layer_id, expert_ids[i])];
                out_slots[i] = s;
                if (out_ptrs) out_ptrs[i] = (s >= 0) ? slots_[static_cast<size_t>(s)].uma_ptr : nullptr;
            }
        }
        return 0;
    }

    void release_experts(uint32_t layer_id, const uint32_t* expert_ids, size_t n_experts) {
        if (layer_id >= num_layers_ || !expert_ids || n_experts == 0u) return;
        std::vector<uint32_t> unique_req;
        unique_req.reserve(n_experts);
        for (size_t i = 0u; i < n_experts; ++i) {
            if (std::find(unique_req.begin(), unique_req.end(), expert_ids[i]) == unique_req.end()) {
                unique_req.push_back(expert_ids[i]);
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t e : unique_req) {
            if (e >= max_experts_) continue;
            int32_t s = slot_table_[dense_idx_(layer_id, e)];
            if (s >= 0 && slots_[static_cast<size_t>(s)].pin_count > 0u) {
                slots_[static_cast<size_t>(s)].pin_count -= 1u;
            }
        }
    }

    /*
     * Reserve slots for background prefetch (`L+1`, `L+2`, or prefill warmup).
     * Skips already-resident and in-flight experts, respects per-layer top_k floors,
     * and optionally enforces W-TinyLFU admission filtering.
     */
    void reserve_for_prefetch(
        uint32_t layer_id,
        const uint32_t* expert_ids,
        size_t n_experts,
        uint8_t source_tag,
        bool allow_wtinylfu_reject,
        std::vector<Reservation>& out_reserved,
        uint32_t* out_skipped_resident = nullptr,
        uint32_t* out_skipped_inflight = nullptr,
        uint32_t* out_rejected_wtinylfu = nullptr)
    {
        if (layer_id >= num_layers_ || !expert_ids || n_experts == 0u) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (!layer_configured_[layer_id]) return;
        const uint32_t n_exp = layer_descs_[layer_id].num_experts;

        for (size_t i = 0u; i < n_experts; ++i) {
            const uint32_t e = expert_ids[i];
            if (e >= n_exp) continue;
            const size_t didx = dense_idx_(layer_id, e);
            if (slot_table_[didx] >= 0) {
                if (out_skipped_resident) ++(*out_skipped_resident);
                continue;
            }
            if (get_in_flight_locked_(didx)) {
                if (out_skipped_inflight) ++(*out_skipped_inflight);
                continue;
            }
            uint64_t prev_rej = stats_.wtinylfu_rejects;
            int32_t ns = allocate_or_evict_locked_(layer_id, e, allow_wtinylfu_reject);
            if (ns < 0) {
                if (out_rejected_wtinylfu && stats_.wtinylfu_rejects > prev_rej) {
                    ++(*out_rejected_wtinylfu);
                }
                continue;
            }
            set_in_flight_locked_(didx, true);
            GlobalSlot& gs = slots_[static_cast<size_t>(ns)];
            gs.layer_id        = static_cast<int32_t>(layer_id);
            gs.expert_id       = static_cast<int32_t>(e);
            gs.loading         = 1u;
            gs.valid           = 0u;
            gs.source_tag      = source_tag;
            gs.last_request_id = current_request_id_;
            layer_resident_[layer_id]++;
            out_reserved.push_back(Reservation{layer_id, e, ns, gs.uma_ptr});
        }
    }

    /* Build BeExpertReadJobs for a list of reserved slots across arbitrary layers. */
    void resolve_jobs_for_reservations(
        const std::vector<Reservation>& reserved,
        std::vector<BeExpertReadJob>& out_jobs) const
    {
        if (reserved.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& r : reserved) {
            if (r.layer_id >= num_layers_ || !layer_configured_[r.layer_id]) continue;
            BeExpertReadJob tmp[BE_EXPERT_MAX_COMPONENTS * 2u];
            uint32_t nj = be_expert_resolve_read_jobs(
                &layer_descs_[r.layer_id], r.expert_id, fd_cache_->raw_fds(), fd_cache_->size(),
                r.uma_ptr, tmp, BE_EXPERT_MAX_COMPONENTS * 2u);
            for (uint32_t j = 0u; j < nj; ++j) out_jobs.push_back(tmp[j]);
        }
    }

    /* Commit (or discard if `commit == false` / canceled) a batch of prefetch reservations. */
    void finish_prefetch_reservations(
        const std::vector<Reservation>& reserved,
        bool commit,
        const BeExpertIoStats* io_stats = nullptr)
    {
        if (reserved.empty() && !io_stats) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (io_stats) {
                stats_.bytes_read         += io_stats->bytes_read;
                stats_.logical_bytes_read += io_stats->logical_bytes;
                stats_.syscalls           += io_stats->syscalls;
            }
            for (const auto& r : reserved) {
                const size_t didx = dense_idx_(r.layer_id, r.expert_id);
                GlobalSlot& gs = slots_[static_cast<size_t>(r.global_slot)];
                gs.loading = 0u;
                if (commit) {
                    gs.valid     = 1u;
                    gs.byte_size = layer_descs_[r.layer_id].total_bytes_per_expert;
                    slot_table_[didx] = r.global_slot;
                    touch_slot_locked_(r.global_slot, r.layer_id, r.expert_id, current_request_id_, false);
                } else {
                    if (layer_resident_[r.layer_id] > 0u) layer_resident_[r.layer_id]--;
                    gs.layer_id  = -1;
                    gs.expert_id = -1;
                    gs.valid     = 0u;
                    free_stack_.push_back(static_cast<uint32_t>(r.global_slot));
                }
                set_in_flight_locked_(didx, false);
            }
            if (!reserved.empty()) ++in_flight_done_epoch_;
        }
        in_flight_cv_.notify_all();
    }

    /*
     * Single coalesced parallel warmup wave across all layers from a prefill histogram plan!
     * Seeds W-TinyLFU sketch with normalized prefill counts so hot experts survive token 0+.
     */
    int warmup_batch(
        const std::vector<BeWarmupPlanEntry>& plan,
        BeWarmupStats* out_stats = nullptr)
    {
        BeWarmupStats ws{};
        ws.planned_experts = static_cast<uint32_t>(plan.size());
        if (plan.empty()) {
            if (out_stats) *out_stats = ws;
            return 0;
        }

        const auto t0 = std::chrono::steady_clock::now();
        uint32_t max_cnt = 1u;
        for (const auto& e : plan) {
            if (e.prefill_count > max_cnt) max_cnt = e.prefill_count;
        }

        std::vector<Reservation> reserved;
        reserved.reserve(plan.size());
        std::vector<BeExpertReadJob> jobs;
        jobs.reserve(plan.size() * BE_EXPERT_MAX_COMPONENTS);

        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& e : plan) {
                if (e.layer_id >= num_layers_ || !layer_configured_[e.layer_id]) continue;
                if (e.expert_id >= layer_descs_[e.layer_id].num_experts) continue;
                const size_t didx = dense_idx_(e.layer_id, e.expert_id);

                /* Seed W-TinyLFU frequency scaled 1..12 from prefill routing count. */
                const uint32_t scaled = std::max<uint32_t>(
                    1u, static_cast<uint32_t>((static_cast<uint64_t>(e.prefill_count) * 12ULL + max_cnt - 1ULL) / max_cnt));
                const uint64_t sk = sketch_key_(e.layer_id, e.expert_id);
                for (uint32_t r = 0u; r < scaled; ++r) sketch_.increment(sk);

                if (slot_table_[didx] >= 0) {
                    ++ws.already_resident;
                    touch_slot_locked_(slot_table_[didx], e.layer_id, e.expert_id, current_request_id_, false);
                    continue;
                }
                if (get_in_flight_locked_(didx)) continue;

                int32_t ns = allocate_or_evict_locked_(e.layer_id, e.expert_id, /*allow_wtinylfu_reject=*/false);
                if (ns < 0) continue;
                set_in_flight_locked_(didx, true);
                GlobalSlot& gs = slots_[static_cast<size_t>(ns)];
                gs.layer_id        = static_cast<int32_t>(e.layer_id);
                gs.expert_id       = static_cast<int32_t>(e.expert_id);
                gs.loading         = 1u;
                gs.valid           = 0u;
                gs.source_tag      = kSourceWarmup;
                gs.last_request_id = current_request_id_;
                layer_resident_[e.layer_id]++;
                reserved.push_back(Reservation{e.layer_id, e.expert_id, ns, gs.uma_ptr});

                BeExpertReadJob tmp[BE_EXPERT_MAX_COMPONENTS * 2u];
                uint32_t nj = be_expert_resolve_read_jobs(
                    &layer_descs_[e.layer_id], e.expert_id, fd_cache_->raw_fds(), fd_cache_->size(),
                    gs.uma_ptr, tmp, BE_EXPERT_MAX_COMPONENTS * 2u);
                for (uint32_t j = 0u; j < nj; ++j) jobs.push_back(tmp[j]);
            }
        }

        BeExpertIoStats ist{};
        int io_rc = 0;
        if (!jobs.empty()) {
            io_rc = io_pool_->read_stacked_parallel(jobs.data(), jobs.size(), &ist, coalesce_gap_bytes_);
        }
        finish_prefetch_reservations(reserved, io_rc == 0, &ist);

        const auto t1 = std::chrono::steady_clock::now();
        ws.loaded_experts     = (io_rc == 0) ? static_cast<uint32_t>(reserved.size()) : 0u;
        ws.bytes_read         = ist.bytes_read;
        ws.logical_bytes_read = ist.logical_bytes;
        ws.syscalls           = ist.syscalls;
        ws.coalesced_blobs    = ist.coalesced_blobs;
        ws.warmup_ms          = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ws.read_amp           = ist.read_amp;
        ws.effective_gb_s     = (ws.warmup_ms > 0.0)
            ? static_cast<double>(ws.bytes_read) / (ws.warmup_ms * 1e6) : 0.0;
        if (out_stats) *out_stats = ws;
        return io_rc;
    }

    BeGlobalHotPoolStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    /* Reset decode-phase hit/miss telemetry counters without evicting resident hot experts! */
    void reset_hit_miss_counters() {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.cache_hits            = 0ULL;
        stats_.cache_misses          = 0ULL;
        stats_.cross_request_hits    = 0ULL;
        stats_.warmup_hits           = 0ULL;
        stats_.lookahead_l1_hits     = 0ULL;
        stats_.lookahead_l2_hits     = 0ULL;
        stats_.in_flight_dedup_hits  = 0ULL;
        stats_.evictions             = 0ULL;
        stats_.cross_layer_migrations = 0ULL;
        stats_.wtinylfu_rejects      = 0ULL;
        stats_.bytes_read            = 0ULL;
        stats_.logical_bytes_read    = 0ULL;
        stats_.syscalls              = 0ULL;
    }

private:
    struct GlobalSlot {
        int32_t  layer_id = -1;
        int32_t  expert_id = -1;
        uint32_t pin_count = 0u;
        uint64_t byte_size = 0ULL;
        uint64_t last_tick = 0ULL;
        uint64_t last_request_id = 0ULL;
        double   gdsf_priority = 0.0;
        uint8_t  valid = 0u;
        uint8_t  loading = 0u;
        uint8_t  source_tag = kSourceDemand;
        uint8_t* uma_ptr = nullptr;
    };

    inline size_t dense_idx_(uint32_t layer_id, uint32_t expert_id) const {
        return static_cast<size_t>(layer_id) * max_experts_ + expert_id;
    }

    static inline uint64_t sketch_key_(uint32_t layer_id, uint32_t expert_id) {
        return (static_cast<uint64_t>(layer_id) << 32u) | static_cast<uint64_t>(expert_id);
    }

    inline bool get_in_flight_locked_(size_t didx) const {
        return ((in_flight_bits_[didx >> 6u] >> (didx & 63u)) & 1ULL) != 0ULL;
    }

    inline void set_in_flight_locked_(size_t didx, bool v) {
        if (v) in_flight_bits_[didx >> 6u] |= (1ULL << (didx & 63u));
        else   in_flight_bits_[didx >> 6u] &= ~(1ULL << (didx & 63u));
    }

    inline uint32_t count_loading_slots_locked_() const {
        uint32_t cnt = 0u;
        for (const auto& gs : slots_) {
            if (gs.loading != 0u) ++cnt;
        }
        return cnt;
    }

    void touch_slot_locked_(
        int32_t slot_idx,
        uint32_t layer_id,
        uint32_t expert_id,
        uint64_t req_id,
        bool cross_req_boost)
    {
        const uint64_t sk = sketch_key_(layer_id, expert_id);
        sketch_.increment(sk);
        if (cross_req_boost) sketch_.increment(sk); /* Multi-turn coding/reasoning persistence boost */
        uint8_t freq = sketch_.estimate(sk);
        if (freq == 0u) freq = 1u;

        GlobalSlot& gs = slots_[static_cast<size_t>(slot_idx)];
        const uint64_t bsz = gs.byte_size ? gs.byte_size : layer_descs_[layer_id].total_bytes_per_expert;
        const double norm_sz = std::max(1.0, static_cast<double>(bsz) / 65536.0);
        const double mult = cross_req_boost ? 1.25 : 1.0;
        gs.gdsf_priority   = gdsf_clock_ + (static_cast<double>(freq) * mult / norm_sz);
        gs.last_tick       = ++tick_;
        gs.last_request_id = req_id;
    }

    /*
     * Allocate a free global slot or evict lowest-GDSF unpinned slot while strictly respecting
     * per-layer `top_k` working floors:
     *   - A slot owned by layer V with `layer_resident_[V] <= layer_floor_[V]` CANNOT be stolen
     *     by a different layer L != V!
     *   - Remaining floating slots migrate freely to the globally hottest layers via W-TinyLFU + GDSF.
     */
    int32_t allocate_or_evict_locked_(
        uint32_t req_layer,
        uint32_t cand_expert,
        bool allow_wtinylfu_reject)
    {
        if (!free_stack_.empty()) {
            const uint32_t s = free_stack_.back();
            free_stack_.pop_back();
            return static_cast<int32_t>(s);
        }

        int32_t victim = -1;
        double min_prio = std::numeric_limits<double>::infinity();
        uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();

        for (uint32_t s = 0u; s < total_gpu_slots_; ++s) {
            const GlobalSlot& gs = slots_[s];
            if (gs.pin_count > 0u || gs.loading) continue;
            if (gs.valid && gs.layer_id >= 0) {
                const uint32_t v_layer = static_cast<uint32_t>(gs.layer_id);
                if (v_layer != req_layer && layer_resident_[v_layer] <= layer_floor_[v_layer]) {
                    /* Protect layer V's guaranteed top_k floor from cross-layer stealing. */
                    continue;
                }
            }
            if (gs.gdsf_priority < min_prio ||
                (gs.gdsf_priority == min_prio && gs.last_tick < oldest_tick)) {
                min_prio    = gs.gdsf_priority;
                oldest_tick = gs.last_tick;
                victim      = static_cast<int32_t>(s);
            }
        }
        if (victim < 0) return -1;

        GlobalSlot& vs = slots_[static_cast<size_t>(victim)];
        if (allow_wtinylfu_reject && vs.valid && vs.layer_id >= 0 && vs.expert_id >= 0) {
            const uint64_t cand_sk = sketch_key_(req_layer, cand_expert);
            const uint64_t vict_sk = sketch_key_(
                static_cast<uint32_t>(vs.layer_id), static_cast<uint32_t>(vs.expert_id));
            sketch_.increment(cand_sk);
            const uint8_t f_cand = sketch_.estimate(cand_sk);
            const uint8_t f_vict = sketch_.estimate(vict_sk);
            if (f_cand < f_vict) {
                ++stats_.wtinylfu_rejects;
                return -1;
            }
        }

        if (vs.valid && vs.layer_id >= 0 && vs.expert_id >= 0) {
            const uint32_t v_layer = static_cast<uint32_t>(vs.layer_id);
            const uint32_t v_exp   = static_cast<uint32_t>(vs.expert_id);
            const size_t vdidx = dense_idx_(v_layer, v_exp);
            if (slot_table_[vdidx] == victim) slot_table_[vdidx] = -1;
            if (layer_resident_[v_layer] > 0u) layer_resident_[v_layer]--;
            if (v_layer != req_layer) ++stats_.cross_layer_migrations;
            gdsf_clock_ = vs.gdsf_priority;
            ++stats_.evictions;
        }
        vs.valid     = 0u;
        vs.layer_id  = -1;
        vs.expert_id = -1;
        return victim;
    }

    uint32_t num_layers_ = 0u;
    uint32_t max_experts_ = 0u;
    uint32_t total_gpu_slots_ = 0u;
    uint32_t reserved_floor_slots_ = 0u;
    uint64_t slot_stride_bytes_ = 0ULL;
    uint64_t arena_bytes_ = 0ULL;
    uint32_t coalesce_gap_bytes_ = BE_EXPERT_DEFAULT_COALESCE_B;

    BeExpertIoPool* io_pool_ = nullptr;
    BeShardFdCache* fd_cache_ = nullptr;

    uint8_t* arena_base_ = nullptr;
    size_t   arena_alloc_size_ = 0u;
    bool     arena_mmap_ = false;
    bool     arena_malloc_ = false;

    mutable std::mutex mu_;
    std::condition_variable in_flight_cv_;
    std::vector<uint32_t> layer_top_k_;
    std::vector<uint32_t> layer_floor_;
    std::vector<uint32_t> layer_resident_;
    std::vector<BeExpertDescriptor> layer_descs_;
    std::vector<uint8_t>  layer_configured_;
    std::vector<GlobalSlot> slots_;
    std::vector<uint32_t> free_stack_;
    std::vector<int32_t> slot_table_;
    std::vector<uint64_t> in_flight_bits_;
    BeWTinyLfuSketch sketch_;
    double   gdsf_clock_ = 0.0;
    uint64_t tick_ = 0ULL;
    uint64_t in_flight_done_epoch_ = 0ULL;
    uint64_t current_request_id_ = 1ULL;
    BeGlobalHotPoolStats stats_{};
};

/* ----------------------------------------------------------------------------
 * 4. BeDualStageExpertLookahead — Deterministic L+1 / Speculative L+2 Pipeline
 * ---------------------------------------------------------------------------- */

struct BeDualStageLookaheadStats {
    uint64_t l1_submitted = 0ULL;
    uint64_t l1_completed = 0ULL;
    uint64_t l1_preemptions = 0ULL;          /* Times L+1 preempted queued L+2 work */
    uint64_t l2_submitted = 0ULL;
    uint64_t l2_completed = 0ULL;
    uint64_t l2_canceled_epoch = 0ULL;       /* O(1) SpecDec cancellations before I/O */
    uint64_t l2_discarded_inflight = 0ULL;   /* Stale L+2 discarded after epoch bump */
    uint64_t dual_stage_overlapped_waves = 0ULL; /* Waves overlapping L+1 + L+2 on NVMe */
    uint64_t skipped_resident = 0ULL;
    uint64_t skipped_inflight = 0ULL;
    uint64_t rejected_wtinylfu = 0ULL;
    uint64_t spec_epoch_bumps = 0ULL;
    uint64_t router_predictions = 0ULL;
    uint64_t markov_predictions = 0ULL;
    uint64_t bytes_read = 0ULL;
    uint64_t logical_bytes_read = 0ULL;
    bool     workers_qos_user_initiated = false;
    double   read_amp() const {
        return logical_bytes_read ? static_cast<double>(bytes_read) / static_cast<double>(logical_bytes_read) : 1.0;
    }
};

class BeDualStageExpertLookahead {
public:
    BeDualStageExpertLookahead() = default;
    ~BeDualStageExpertLookahead() { shutdown(); }

    BeDualStageExpertLookahead(const BeDualStageExpertLookahead&) = delete;
    BeDualStageExpertLookahead& operator=(const BeDualStageExpertLookahead&) = delete;

    /*
     * Initialize 2-stage overlapped L+1 (high priority) + L+2 (speculative) lookahead engine.
     * - `pool`: shared BeGlobalHotExpertPool target arena.
     * - `l1_io_pool`: primary QOS_CLASS_USER_INITIATED BeExpertIoPool (defaults to pool->io_pool()).
     * - `l2_io_pool`: optional secondary BeExpertIoPool for concurrent Stage-2 NVMe overlap;
     *   when nullptr, L+2 fills idle lanes of `l1_io_pool` in co-dispatched waves!
     */
    int init(
        BeGlobalHotExpertPool* pool,
        BeExpertIoPool* l1_io_pool = nullptr,
        BeExpertIoPool* l2_io_pool = nullptr)
    {
        shutdown();
        if (!pool || pool->num_layers() == 0u) return -EINVAL;
        pool_       = pool;
        l1_io_pool_ = l1_io_pool ? l1_io_pool : pool->io_pool();
        l2_io_pool_ = l2_io_pool;
        if (!l1_io_pool_) return -EINVAL;

        num_layers_  = pool_->num_layers();
        max_experts_ = pool_->max_experts();
        routers_.assign(num_layers_, BeRouterProjection{});
        has_router_.assign(num_layers_, 0u);
        markov_.init(num_layers_, max_experts_);

        spec_epoch_.store(1ULL, std::memory_order_relaxed);
        stats_ = BeDualStageLookaheadStats{};
        stop_  = false;
        active_workers_ = 0u;
        ready_workers_  = 0u;

        const uint32_t n_workers = (l2_io_pool_ != nullptr) ? 2u : 1u;
        worker_qos_ok_.assign(n_workers, 0u);
        workers_.reserve(n_workers);
        for (uint32_t w = 0u; w < n_workers; ++w) {
            workers_.emplace_back([this, w]() { dispatch_loop_(w); });
        }
        std::unique_lock<std::mutex> lk(q_mu_);
        ready_cv_.wait(lk, [this, n_workers]() { return ready_workers_ == n_workers; });
        bool all_qos = !worker_qos_ok_.empty();
        for (uint8_t ok : worker_qos_ok_) {
            if (!ok) all_qos = false;
        }
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            stats_.workers_qos_user_initiated = all_qos;
        }
        return 0;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            stop_ = true;
        }
        q_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();

        /* Cancel any unexecuted pre-reserved L+1 slots cleanly so waiters never hang. */
        std::deque<L1Task> rem_l1;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            rem_l1.swap(l1_queue_);
            l2_queue_.clear();
        }
        if (pool_) {
            for (const auto& t : rem_l1) {
                pool_->finish_prefetch_reservations(t.reserved, false, nullptr);
            }
        }
        pool_       = nullptr;
        l1_io_pool_ = nullptr;
        l2_io_pool_ = nullptr;
    }

    int register_router(uint32_t layer_id, const BeRouterProjection& proj) {
        if (layer_id >= num_layers_) return -EINVAL;
        std::lock_guard<std::mutex> lk(router_mu_);
        routers_[layer_id]    = proj;
        has_router_[layer_id] = (proj.kind != BE_LOOKAHEAD_MARKOV_FALLBACK &&
                                 proj.num_experts > 0u && proj.hidden_dim > 0u &&
                                 !proj.weight.empty()) ? 1u : 0u;
        return 0;
    }

    void observe_transition(
        uint32_t src_layer,
        const uint32_t* src_experts,
        size_t n_src,
        uint32_t dst_layer,
        const uint32_t* dst_experts,
        size_t n_dst)
    {
        std::lock_guard<std::mutex> lk(router_mu_);
        markov_.observe(src_layer, src_experts, n_src, dst_layer, dst_experts, n_dst);
    }

    /*
     * O(1) SpecDec Branch Cancellation: atomically increments spec_epoch_ without stalling GPU
     * compute or acquiring I/O locks! All queued stale L+2 tasks are immediately invalidated.
     */
    uint64_t cancel_speculative() noexcept {
        uint64_t next = spec_epoch_.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            ++stats_.spec_epoch_bumps;
        }
        return next;
    }

    uint64_t current_spec_epoch() const noexcept {
        return spec_epoch_.load(std::memory_order_acquire);
    }

    /* Submit high-priority deterministic L+1 experts (preempts all queued L+2 work). */
    uint32_t submit_l1(
        uint32_t target_layer,
        const uint32_t* expert_ids,
        size_t n_experts,
        bool allow_wtinylfu_reject = false)
    {
        if (!pool_ || target_layer >= num_layers_ || !expert_ids || n_experts == 0u) return 0u;

        std::vector<BeGlobalHotExpertPool::Reservation> reserved;
        reserved.reserve(n_experts);
        uint32_t sk_res = 0u, sk_inf = 0u, rej_w = 0u;
        pool_->reserve_for_prefetch(
            target_layer, expert_ids, n_experts,
            BeGlobalHotExpertPool::kSourceStageL1, allow_wtinylfu_reject,
            reserved, &sk_res, &sk_inf, &rej_w);

        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            stats_.skipped_resident  += sk_res;
            stats_.skipped_inflight  += sk_inf;
            stats_.rejected_wtinylfu += rej_w;
            if (!reserved.empty()) stats_.l1_submitted += reserved.size();
        }
        if (reserved.empty()) return 0u;

        const uint32_t count = static_cast<uint32_t>(reserved.size());
        bool dropped = false;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            if (stop_) {
                dropped = true;
            } else {
                l1_queue_.push_back(L1Task{target_layer, std::move(reserved)});
            }
        }
        if (dropped) {
            pool_->finish_prefetch_reservations(reserved, false, nullptr);
            return 0u;
        }
        q_cv_.notify_one();
        return count;
    }

    /*
     * Submit epoch-stamped speculative L+2 experts (slot reservation deferred until dispatch so
     * O(1) SpecDec cancellation incurs ZERO evictions and ZERO NVMe syscalls!).
     */
    uint32_t submit_l2_speculative(
        uint32_t target_layer,
        const uint32_t* expert_ids,
        size_t n_experts,
        uint64_t epoch = 0ULL,
        bool allow_wtinylfu_reject = true)
    {
        if (!pool_ || target_layer >= num_layers_ || !expert_ids || n_experts == 0u) return 0u;
        const uint64_t stamp = (epoch != 0ULL) ? epoch : spec_epoch_.load(std::memory_order_acquire);

        L2Task task;
        task.target_layer          = target_layer;
        task.spec_epoch            = stamp;
        task.allow_wtinylfu_reject = allow_wtinylfu_reject;
        task.experts.assign(expert_ids, expert_ids + n_experts);

        {
            std::lock_guard<std::mutex> lk(q_mu_);
            if (stop_) return 0u;
            l2_queue_.push_back(std::move(task));
        }
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            stats_.l2_submitted += n_experts;
        }
        q_cv_.notify_one();
        return static_cast<uint32_t>(n_experts);
    }

    /*
     * Combined 2-stage lookahead trigger called from Layer L:
     *   - Stage 1: predicts & submits L+1 (high priority, deterministic router or Markov).
     *   - Stage 2: predicts & submits L+2 (epoch-stamped speculative, fills idle NVMe slots).
     */
    void trigger_dual_stage(
        uint32_t current_layer,
        const float* hidden_state,
        const uint32_t* current_experts,
        size_t n_current_experts,
        uint32_t top_k_l1,
        uint32_t top_k_l2,
        bool allow_l1_wtinylfu = false,
        bool allow_l2_wtinylfu = true)
    {
        const uint64_t epoch = spec_epoch_.load(std::memory_order_acquire);
        if (current_layer + 1u < num_layers_ && top_k_l1 > 0u) {
            uint32_t pred1[64];
            uint32_t n1 = predict_target_(
                current_layer, hidden_state, current_experts, n_current_experts,
                current_layer + 1u, std::min<uint32_t>(top_k_l1, 64u), pred1);
            if (n1 > 0u) (void)submit_l1(current_layer + 1u, pred1, n1, allow_l1_wtinylfu);
        }
        if (current_layer + 2u < num_layers_ && top_k_l2 > 0u) {
            uint32_t pred2[64];
            uint32_t n2 = predict_target_(
                current_layer, hidden_state, current_experts, n_current_experts,
                current_layer + 2u, std::min<uint32_t>(top_k_l2, 64u), pred2);
            if (n2 > 0u) (void)submit_l2_speculative(current_layer + 2u, pred2, n2, epoch, allow_l2_wtinylfu);
        }
    }

    void wait_idle() {
        std::unique_lock<std::mutex> lk(q_mu_);
        idle_cv_.wait(lk, [this]() {
            return l1_queue_.empty() && l2_queue_.empty() && active_workers_ == 0u;
        });
    }

    BeDualStageLookaheadStats stats() const {
        std::lock_guard<std::mutex> lk(stats_mu_);
        return stats_;
    }

private:
    struct L1Task {
        uint32_t target_layer = 0u;
        std::vector<BeGlobalHotExpertPool::Reservation> reserved;
    };

    struct L2Task {
        uint32_t target_layer = 0u;
        uint64_t spec_epoch = 0ULL;
        bool     allow_wtinylfu_reject = true;
        std::vector<uint32_t> experts;
    };

    uint32_t predict_target_(
        uint32_t src_layer,
        const float* hidden_state,
        const uint32_t* src_experts,
        size_t n_src,
        uint32_t dst_layer,
        uint32_t top_n,
        uint32_t* out_experts)
    {
        uint32_t got = 0u;
        bool used_router = false;
        {
            std::lock_guard<std::mutex> lk(router_mu_);
            if (dst_layer < num_layers_ && has_router_[dst_layer] && hidden_state) {
                got = be_eval_router_lookahead(routers_[dst_layer], hidden_state, top_n, out_experts);
                used_router = true;
            } else if (src_experts && n_src > 0u) {
                got = markov_.predict(src_layer, src_experts, n_src, dst_layer, top_n, out_experts);
            }
        }
        if (got > 0u) {
            std::lock_guard<std::mutex> slk(stats_mu_);
            if (used_router) ++stats_.router_predictions;
            else ++stats_.markov_predictions;
        }
        return got;
    }

    void dispatch_loop_(uint32_t worker_id) {
        uint8_t qos_ok = 1u;
#ifdef __APPLE__
        if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) == 0) {
            qos_class_t actual = QOS_CLASS_UNSPECIFIED;
            int rel = 0;
            if (pthread_get_qos_class_np(pthread_self(), &actual, &rel) == 0 &&
                actual == QOS_CLASS_USER_INITIATED) {
                qos_ok = 1u;
            } else {
                qos_ok = 0u;
            }
        } else {
            qos_ok = 0u;
        }
#endif
        worker_qos_ok_[worker_id] = qos_ok;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            ++ready_workers_;
        }
        ready_cv_.notify_one();

        BeExpertIoPool* my_pool = (worker_id == 1u && l2_io_pool_ != nullptr) ? l2_io_pool_ : l1_io_pool_;

        while (true) {
            bool has_l1 = false;
            bool has_l2 = false;
            bool preempted_l2 = false;
            uint64_t canceled_stale_l2 = 0ULL;
            L1Task l1_task{};
            L2Task l2_task{};

            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [this]() {
                    return stop_ || !l1_queue_.empty() || !l2_queue_.empty();
                });
                if (stop_ && l1_queue_.empty() && l2_queue_.empty()) break;

                /* Immediately purge any stale-epoch L+2 entries at the head in O(1) per entry! */
                const uint64_t cur_ep = spec_epoch_.load(std::memory_order_acquire);
                while (!l2_queue_.empty() && l2_queue_.front().spec_epoch != cur_ep) {
                    canceled_stale_l2 += l2_queue_.front().experts.size();
                    l2_queue_.pop_front();
                }

                /* Strict Priority Arbitration: L+1 ALWAYS preempts queued L+2 work! */
                if (!l1_queue_.empty()) {
                    l1_task = std::move(l1_queue_.front());
                    l1_queue_.pop_front();
                    has_l1 = true;
                    if (!l2_queue_.empty()) preempted_l2 = true;

                    /* Single-pool idle-lane co-dispatch: overlap L+2 into idle NVMe lanes! */
                    if (l2_io_pool_ == nullptr && !l2_queue_.empty() &&
                        l1_task.reserved.size() < my_pool->num_threads()) {
                        l2_task = std::move(l2_queue_.front());
                        l2_queue_.pop_front();
                        has_l2 = true;
                    }
                } else if (!l2_queue_.empty()) {
                    l2_task = std::move(l2_queue_.front());
                    l2_queue_.pop_front();
                    has_l2 = true;
                }
                ++active_workers_;
            }

            if (preempted_l2 || canceled_stale_l2 > 0ULL) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                if (preempted_l2) ++stats_.l1_preemptions;
                stats_.l2_canceled_epoch += canceled_stale_l2;
            }

            /* Validate L+2 spec_epoch in O(1) BEFORE reserving any slots or issuing any I/O! */
            std::vector<BeGlobalHotExpertPool::Reservation> l2_reserved;
            if (has_l2) {
                const uint64_t cur_ep = spec_epoch_.load(std::memory_order_acquire);
                if (l2_task.spec_epoch != cur_ep) {
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    stats_.l2_canceled_epoch += l2_task.experts.size();
                    has_l2 = false;
                } else {
                    uint32_t sk_res = 0u, sk_inf = 0u, rej_w = 0u;
                    pool_->reserve_for_prefetch(
                        l2_task.target_layer, l2_task.experts.data(), l2_task.experts.size(),
                        BeGlobalHotExpertPool::kSourceStageL2, l2_task.allow_wtinylfu_reject,
                        l2_reserved, &sk_res, &sk_inf, &rej_w);
                    if (sk_res || sk_inf || rej_w) {
                        std::lock_guard<std::mutex> slk(stats_mu_);
                        stats_.skipped_resident  += sk_res;
                        stats_.skipped_inflight  += sk_inf;
                        stats_.rejected_wtinylfu += rej_w;
                    }
                    if (l2_reserved.empty()) has_l2 = false;
                }
            }

            std::vector<BeExpertReadJob> jobs;
            if (has_l1) pool_->resolve_jobs_for_reservations(l1_task.reserved, jobs);
            if (has_l2) pool_->resolve_jobs_for_reservations(l2_reserved, jobs);

            BeExpertIoStats ist{};
            int io_rc = 0;
            if (!jobs.empty()) {
                io_rc = my_pool->read_stacked_parallel(
                    jobs.data(), jobs.size(), &ist, pool_->coalesce_gap_bytes());
            }

            /* Commit L+1 unconditionally on I/O success (deterministic exact router). */
            if (has_l1) {
                pool_->finish_prefetch_reservations(
                    l1_task.reserved, io_rc == 0, has_l2 ? nullptr : &ist);
            }

            /* Commit L+2 ONLY if spec_epoch did not change during flight! */
            bool l2_still_valid = false;
            if (has_l2) {
                l2_still_valid = (io_rc == 0) &&
                    (l2_task.spec_epoch == spec_epoch_.load(std::memory_order_acquire));
                pool_->finish_prefetch_reservations(l2_reserved, l2_still_valid, &ist);
            }

            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                stats_.bytes_read         += ist.bytes_read;
                stats_.logical_bytes_read += ist.logical_bytes;
                if (has_l1 && io_rc == 0) stats_.l1_completed += l1_task.reserved.size();
                if (has_l2) {
                    if (l2_still_valid) {
                        stats_.l2_completed += l2_reserved.size();
                    } else if (io_rc == 0) {
                        stats_.l2_discarded_inflight += l2_reserved.size();
                    }
                }
                if (has_l1 && has_l2) ++stats_.dual_stage_overlapped_waves;
            }

            {
                std::lock_guard<std::mutex> lk(q_mu_);
                if (active_workers_ > 0u) --active_workers_;
            }
            idle_cv_.notify_all();
        }
    }

    BeGlobalHotExpertPool* pool_ = nullptr;
    BeExpertIoPool* l1_io_pool_ = nullptr;
    BeExpertIoPool* l2_io_pool_ = nullptr;
    uint32_t num_layers_ = 0u;
    uint32_t max_experts_ = 0u;

    std::mutex router_mu_;
    std::vector<BeRouterProjection> routers_;
    std::vector<uint8_t> has_router_;
    BeMarkovTransitionTable markov_;

    std::atomic<uint64_t> spec_epoch_{1ULL};

    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::condition_variable idle_cv_;
    std::condition_variable ready_cv_;
    std::deque<L1Task> l1_queue_;
    std::deque<L2Task> l2_queue_;
    uint32_t active_workers_ = 0u;
    uint32_t ready_workers_ = 0u;
    bool stop_ = false;
    std::vector<uint8_t> worker_qos_ok_;
    std::vector<std::thread> workers_;

    mutable std::mutex stats_mu_;
    BeDualStageLookaheadStats stats_{};
};

/* ----------------------------------------------------------------------------
 * 5. BePrefillRouterHistogram — Zero-Allocation O(1) Prefill Warmup Planner
 * ---------------------------------------------------------------------------- */

class BePrefillRouterHistogram {
public:
    BePrefillRouterHistogram() = default;
    ~BePrefillRouterHistogram() = default;

    BePrefillRouterHistogram(const BePrefillRouterHistogram&) = delete;
    BePrefillRouterHistogram& operator=(const BePrefillRouterHistogram&) = delete;

    /* Allocate flat [num_layers][num_experts] atomic counter array ONCE (e.g. 64L x 256E = 64 KiB). */
    int init(uint32_t num_layers, uint32_t num_experts) {
        if (num_layers == 0u || num_experts == 0u) return -EINVAL;
        num_layers_  = num_layers;
        num_experts_ = num_experts;
        total_cells_ = static_cast<size_t>(num_layers_) * num_experts_;
        counts_.reset(new (std::nothrow) std::atomic<uint32_t>[total_cells_]);
        if (!counts_) return -ENOMEM;
        reset();
        return 0;
    }

    /* Zero-allocation reset between unrelated prompts. */
    void reset() noexcept {
        if (!counts_) return;
        for (size_t i = 0u; i < total_cells_; ++i) {
            counts_[i].store(0u, std::memory_order_relaxed);
        }
    }

    /* Zero-allocation O(1) prefill route counter (< 5 ns overhead, thread-safe relaxed atomic). */
    inline void record_prefill_route(uint32_t layer_id, uint32_t expert_id, uint32_t weight = 1u) noexcept {
        if (layer_id < num_layers_ && expert_id < num_experts_) {
            counts_[static_cast<size_t>(layer_id) * num_experts_ + expert_id]
                .fetch_add(weight, std::memory_order_relaxed);
        }
    }

    inline void record_prefill_routes_batch(
        uint32_t layer_id,
        const uint32_t* expert_ids,
        size_t n_experts) noexcept
    {
        if (layer_id >= num_layers_ || !expert_ids) return;
        const size_t base = static_cast<size_t>(layer_id) * num_experts_;
        for (size_t i = 0u; i < n_experts; ++i) {
            const uint32_t e = expert_ids[i];
            if (e < num_experts_) {
                counts_[base + e].fetch_add(1u, std::memory_order_relaxed);
            }
        }
    }

    uint32_t count(uint32_t layer_id, uint32_t expert_id) const noexcept {
        if (!counts_ || layer_id >= num_layers_ || expert_id >= num_experts_) return 0u;
        return counts_[static_cast<size_t>(layer_id) * num_experts_ + expert_id]
            .load(std::memory_order_relaxed);
    }

    uint32_t num_layers() const noexcept { return num_layers_; }
    uint32_t num_experts() const noexcept { return num_experts_; }

    /*
     * Rank (layer, expert) pairs globally by prefill routing frequency (after guaranteeing
     * per-layer `top_k` floor entries when `per_layer_floor` is provided) to fill up to
     * `max_slots_budget` slots BEFORE decode token 0!
     */
    size_t plan_warmup_top_slots(
        uint32_t max_slots_budget,
        const uint32_t* per_layer_floor,
        uint32_t floor_len,
        std::vector<BeWarmupPlanEntry>& out_plan) const
    {
        out_plan.clear();
        if (!counts_ || max_slots_budget == 0u) return 0u;

        std::vector<BeWarmupPlanEntry> floor_picked;
        std::vector<BeWarmupPlanEntry> floating_cands;
        floor_picked.reserve(max_slots_budget);
        floating_cands.reserve(total_cells_ / 4u);

        std::vector<std::pair<uint32_t, uint32_t>> layer_nz;
        layer_nz.reserve(num_experts_);

        for (uint32_t l = 0u; l < num_layers_; ++l) {
            layer_nz.clear();
            const size_t base = static_cast<size_t>(l) * num_experts_;
            for (uint32_t e = 0u; e < num_experts_; ++e) {
                uint32_t c = counts_[base + e].load(std::memory_order_relaxed);
                if (c > 0u) layer_nz.push_back({c, e});
            }
            if (layer_nz.empty()) continue;

            uint32_t l_floor = (per_layer_floor && l < floor_len) ? per_layer_floor[l] : 0u;
            if (l_floor > layer_nz.size()) l_floor = static_cast<uint32_t>(layer_nz.size());

            if (l_floor > 0u) {
                std::partial_sort(
                    layer_nz.begin(), layer_nz.begin() + l_floor, layer_nz.end(),
                    [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    });
                for (uint32_t i = 0u; i < l_floor; ++i) {
                    floor_picked.push_back(BeWarmupPlanEntry{l, layer_nz[i].second, layer_nz[i].first, 1u});
                }
            }
            for (size_t i = l_floor; i < layer_nz.size(); ++i) {
                floating_cands.push_back(BeWarmupPlanEntry{l, layer_nz[i].second, layer_nz[i].first, 0u});
            }
        }

        auto cmp_desc = [](const BeWarmupPlanEntry& a, const BeWarmupPlanEntry& b) {
            if (a.prefill_count != b.prefill_count) return a.prefill_count > b.prefill_count;
            if (a.layer_id != b.layer_id) return a.layer_id < b.layer_id;
            return a.expert_id < b.expert_id;
        };

        if (floor_picked.size() > max_slots_budget) {
            std::partial_sort(floor_picked.begin(), floor_picked.begin() + max_slots_budget,
                              floor_picked.end(), cmp_desc);
            floor_picked.resize(max_slots_budget);
        }

        out_plan = std::move(floor_picked);
        const size_t rem = (max_slots_budget > out_plan.size()) ? (max_slots_budget - out_plan.size()) : 0u;
        if (rem > 0u && !floating_cands.empty()) {
            const size_t take = std::min(rem, floating_cands.size());
            std::partial_sort(floating_cands.begin(), floating_cands.begin() + take,
                              floating_cands.end(), cmp_desc);
            out_plan.insert(out_plan.end(), floating_cands.begin(), floating_cands.begin() + take);
        }
        return out_plan.size();
    }

    /*
     * Execute a single coalesced parallel BeExpertIoPool warmup wave into BeGlobalHotExpertPool
     * at the end of prompt prefill (BEFORE decode token 0!).
     */
    int execute_warmup_wave(
        BeGlobalHotExpertPool& pool,
        uint32_t max_slots_budget = 0u,
        BeWarmupStats* out_stats = nullptr) const
    {
        const uint32_t budget = (max_slots_budget > 0u && max_slots_budget <= pool.total_gpu_slots())
            ? max_slots_budget : pool.total_gpu_slots();

        std::vector<uint32_t> floors(num_layers_, 0u);
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            floors[l] = pool.layer_floor(l);
        }

        std::vector<BeWarmupPlanEntry> plan;
        (void)plan_warmup_top_slots(budget, floors.data(), num_layers_, plan);
        return pool.warmup_batch(plan, out_stats);
    }

private:
    uint32_t num_layers_ = 0u;
    uint32_t num_experts_ = 0u;
    size_t   total_cells_ = 0u;
    std::unique_ptr<std::atomic<uint32_t>[]> counts_;
};

/* ----------------------------------------------------------------------------
 * 6. BeMFlashSlabRecycler — Pre-Allocated In-Place NVMe 4K-Delta Slab Ring
 *    + Leaf-First Oldest-Cache Eviction + Zero-Bounce Parallel preadv Restore
 * ---------------------------------------------------------------------------- */

struct BeMFlashSlabRecyclerStats {
    uint32_t ring_slabs = 0u;
    uint32_t active_slabs = 0u;
    uint64_t prealloc_slab_bytes = 0ULL;
    uint64_t open_creat_calls = 0ULL;     /* Only during init(); strictly 0 on recycled turns! */
    uint64_t unlink_calls = 0ULL;         /* Strictly 0 across all recycled turns! */
    uint64_t in_place_reuses = 0ULL;      /* Overwrites via pwrite(fd, ..., 0) on existing extents */
    uint64_t leaf_evictions = 0ULL;       /* Coldest leaf (child_count == 0) evictions */
    uint64_t non_leaf_evictions = 0ULL;   /* Fallback parent evictions when no unpinned leaf exists */
    uint64_t writes_completed = 0ULL;
    uint64_t reads_completed = 0ULL;
    uint64_t preadv_direct_reads = 0ULL;  /* Zero-bounce direct-to-Metal-shared preadv reads */
    uint64_t preadv_syscalls = 0ULL;
    uint64_t compressed_reads = 0ULL;
    uint64_t compressed_writes = 0ULL;
    uint64_t checksum_rejects = 0ULL;
    uint64_t bytes_written = 0ULL;
    uint64_t logical_bytes_written = 0ULL;
    uint64_t bytes_read = 0ULL;
    double   tw_save_client_wait_us = 0.0;     /* Mean non-blocking enqueue latency (< 150 us!) */
    double   tw_save_client_wait_max_us = 0.0; /* Peak non-blocking enqueue latency */
    double   mean_read_us = 0.0;
    double   effective_read_gb_s = 0.0;
    double   effective_write_gb_s = 0.0;
    bool     qos_user_initiated = false;
};

struct BeMFlashRecyclerPutReq {
    uint64_t key_hash = 0ULL;
    uint64_t parent_hash = 0ULL;
    uint64_t model_tag = 0ULL;
    uint64_t token_hash_lo = 0ULL;
    uint64_t token_hash_hi = 0ULL;
    uint32_t token_count = 0u;
    uint32_t pinned = 0u;
    uint32_t ssd_flags = BE_SSD_FLAG_NONE; /* BE_SSD_FLAG_NONE / BE_SSD_COMP_NEON_EXP_LZ / INT8/FP8/TQ4 */
    const be_ssd_iov_t* iovs = nullptr;
    size_t n_iovs = 0u;
};

struct BeMFlashRecyclerReadReq {
    uint64_t key_hash = 0ULL;
    uint64_t expected_model_tag = 0ULL;
    uint64_t expected_token_hash_lo = 0ULL;
    uint64_t expected_token_hash_hi = 0ULL;
    uint32_t expected_token_count = 0u;
    const be_ssd_iov_t* iovs = nullptr;
    size_t n_iovs = 0u;
    size_t* out_bytes = nullptr;
    uint32_t* out_token_count = nullptr;
};

class BeMFlashSlabRecycler {
public:
    static constexpr uint32_t kAsyncQueueCap = 64u;

    BeMFlashSlabRecycler() = default;
    ~BeMFlashSlabRecycler() { shutdown(); }

    BeMFlashSlabRecycler(const BeMFlashSlabRecycler&) = delete;
    BeMFlashSlabRecycler& operator=(const BeMFlashSlabRecycler&) = delete;

    /*
     * Initialize a pre-allocated ring of `ring_slabs` persistent `F_NOCACHE=1` file extents.
     * After `init()`, all recycled writes reuse existing FDs in-place via `pwrite(..., 0)`
     * with ZERO `unlink()` and ZERO `open(O_CREAT)` APFS metadata storms!
     */
    int init(
        const char* dir_path,
        uint32_t ring_slabs,
        uint64_t prealloc_slab_bytes,
        bool use_nocache = true,
        uint32_t num_reader_threads = 4u)
    {
        shutdown();
        if (!dir_path || !dir_path[0] || ring_slabs == 0u) return -EINVAL;
        dir_path_ = dir_path;
        (void)mkdir(dir_path_.c_str(), 0755);

        use_nocache_ = use_nocache;
        prealloc_bytes_ = be_ssd_align_up(prealloc_slab_bytes ? prealloc_slab_bytes : BE_SSD_ALIGN);
        ring_slabs_ = ring_slabs;
        num_readers_ = std::min<uint32_t>(8u, std::max<uint32_t>(1u, num_reader_threads));

        if (write_ring_.init(2u) != 0) return -ENOMEM;

        slabs_.assign(ring_slabs_, SlabSlot{});
        key_to_slot_.clear();
        key_to_slot_.reserve(static_cast<size_t>(ring_slabs_) * 2u);
        lru_head_ = BE_SSD_NONE;
        lru_tail_ = BE_SSD_NONE;
        free_stack_.clear();
        free_stack_.reserve(ring_slabs_);

        uint64_t created = 0ULL;
        for (uint32_t i = 0u; i < ring_slabs_; ++i) {
            char spath[640];
            snprintf(spath, sizeof(spath), "%s/rslab_%05u.bkv", dir_path_.c_str(), i);
            int fd = be_ssd_open_direct(spath, 1, use_nocache_ ? 1 : 0);
            if (fd < 0) {
                shutdown();
                return -errno;
            }
            ++created;
            /* Pre-allocate extent once so subsequent in-place pwrite overwrites do zero APFS metadata growth. */
            struct stat st{};
            if (fstat(fd, &st) == 0 && static_cast<uint64_t>(st.st_size) < prealloc_bytes_) {
                int tr = ftruncate(fd, static_cast<off_t>(prealloc_bytes_));
                (void)tr;
            }
            slabs_[i].slot_id = i;
            slabs_[i].fd = fd;
            slabs_[i].extent_bytes = prealloc_bytes_;
            slabs_[i].path = spath;
            free_stack_.push_back(ring_slabs_ - 1u - i);
        }

        stats_ = BeMFlashSlabRecyclerStats{};
        stats_.ring_slabs = ring_slabs_;
        stats_.prealloc_slab_bytes = prealloc_bytes_;
        stats_.open_creat_calls = created;
        stats_.unlink_calls = 0ULL;

        q_head_ = 0u; q_tail_ = 0u; q_count_ = 0u;
        next_seq_ = 1ULL; completed_seq_ = 0ULL;
        active_job_present_ = false;
        stop_ = false;
        worker_ready_ = false;
        qos_ok_.store(false, std::memory_order_relaxed);
        enqueue_total_us_ = 0.0;
        enqueue_cnt_ = 0ULL;
        read_total_us_ = 0.0;
        write_total_ms_ = 0.0;

        writer_thr_ = std::thread([this]() { writer_loop_(); });
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            ready_cv_.wait(lk, [this]() { return worker_ready_; });
        }
        stats_.qos_user_initiated = qos_ok_.load(std::memory_order_acquire);
        return 0;
    }

    void shutdown() {
        if (writer_thr_.joinable()) {
            drain_all();
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                stop_ = true;
            }
            q_cv_.notify_all();
            writer_thr_.join();
        }
        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            for (auto& s : slabs_) {
                if (s.fd >= 0) {
#if defined(__linux__)
                    (void)posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                    ::close(s.fd);
                    s.fd = -1;
                }
            }
            slabs_.clear();
            key_to_slot_.clear();
            free_stack_.clear();
            lru_head_ = BE_SSD_NONE;
            lru_tail_ = BE_SSD_NONE;
        }
        write_ring_.release();
    }

    /* Non-blocking terminal-wait enqueue (< 0.15 ms client wait!). Returns ticket > 0 or 0 on error. */
    uint64_t enqueue_put_slab_iov(const BeMFlashRecyclerPutReq& req) {
        if (slabs_.empty() || !req.iovs || req.n_iovs == 0u || !be_ssd_valid_codec_flags(req.ssd_flags)) {
            return 0ULL;
        }
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t ticket = 0ULL;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            space_cv_.wait(lk, [this]() { return stop_ || q_count_ < kAsyncQueueCap; });
            if (stop_) return 0ULL;

            AsyncPutJob& job = queue_[q_tail_];
            job.seq           = next_seq_++;
            job.key_hash      = req.key_hash;
            job.parent_hash   = req.parent_hash;
            job.model_tag     = req.model_tag;
            job.token_hash_lo = req.token_hash_lo;
            job.token_hash_hi = req.token_hash_hi;
            job.token_count   = req.token_count;
            job.pinned        = req.pinned;
            job.ssd_flags     = req.ssd_flags;
            job.iovs.assign(req.iovs, req.iovs + req.n_iovs);

            ticket = job.seq;
            q_tail_ = (q_tail_ + 1u) % kAsyncQueueCap;
            ++q_count_;
        }
        q_cv_.notify_one();

        const auto t1 = std::chrono::steady_clock::now();
        const double wait_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            ++enqueue_cnt_;
            enqueue_total_us_ += wait_us;
            stats_.tw_save_client_wait_us = enqueue_total_us_ / static_cast<double>(enqueue_cnt_);
            if (wait_us > stats_.tw_save_client_wait_max_us) stats_.tw_save_client_wait_max_us = wait_us;
        }
        return ticket;
    }

    /* Synchronous in-place recycled write (0 unlink, 0 open(O_CREAT), targeted key hazard wait only!). */
    int put_slab_iov(const BeMFlashRecyclerPutReq& req) {
        if (slabs_.empty() || !req.iovs || req.n_iovs == 0u || !be_ssd_valid_codec_flags(req.ssd_flags)) {
            return -EINVAL;
        }
        join_key(req.key_hash);
        AsyncPutJob job{};
        job.key_hash      = req.key_hash;
        job.parent_hash   = req.parent_hash;
        job.model_tag     = req.model_tag;
        job.token_hash_lo = req.token_hash_lo;
        job.token_hash_hi = req.token_hash_hi;
        job.token_count   = req.token_count;
        job.pinned        = req.pinned;
        job.ssd_flags     = req.ssd_flags;
        job.iovs.assign(req.iovs, req.iovs + req.n_iovs);
        return execute_put_job_(job);
    }

    bool has_key_in_flight(uint64_t key_hash) {
        std::lock_guard<std::mutex> lk(q_mu_);
        return is_key_in_flight_locked_(key_hash);
    }

    void join_key(uint64_t key_hash) {
        std::unique_lock<std::mutex> lk(q_mu_);
        done_cv_.wait(lk, [this, key_hash]() { return !is_key_in_flight_locked_(key_hash); });
    }

    void join_ticket(uint64_t ticket) {
        if (ticket == 0ULL) return;
        std::unique_lock<std::mutex> lk(q_mu_);
        done_cv_.wait(lk, [this, ticket]() {
            return completed_seq_ >= ticket || (stop_ && q_count_ == 0u && !active_job_present_);
        });
    }

    void drain_all() {
        std::unique_lock<std::mutex> lk(q_mu_);
        done_cv_.wait(lk, [this]() { return q_count_ == 0u && !active_job_present_; });
    }

    /*
     * Zero-bounce scatter-gather preadv read directly into pinned Metal shared buffers
     * (uncompressed slabs execute 1 direct preadv with 0 bounce memcpy; compressed slabs
     * stream through the fixed mmap bounce slot and NEON-decompress inline into iovs)
     * with full PR #58 8-lane 128-bit checksum verification!
     */
    int read_slab_iov(const BeMFlashRecyclerReadReq& req, uint8_t* thread_bounce = nullptr) {
        if (slabs_.empty() || !req.iovs || req.n_iovs == 0u) return -EINVAL;
        join_key(req.key_hash);

        const auto t0 = std::chrono::steady_clock::now();
        uint32_t slot_idx = BE_SSD_NONE;
        SlabSlot snap{};
        size_t cap_bytes = 0u;
        for (size_t i = 0u; i < req.n_iovs; ++i) cap_bytes += req.iovs[i].len;

        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            auto it = key_to_slot_.find(req.key_hash);
            if (it == key_to_slot_.end()) return 1;
            slot_idx = it->second;
            SlabSlot& s = slabs_[slot_idx];
            if (!s.active || s.key_hash != req.key_hash) return 1;
            if ((req.expected_model_tag != 0ULL && s.model_tag != req.expected_model_tag) ||
                ((req.expected_token_hash_lo != 0ULL || req.expected_token_hash_hi != 0ULL) &&
                 (s.token_hash_lo != req.expected_token_hash_lo || s.token_hash_hi != req.expected_token_hash_hi)) ||
                (req.expected_token_count != 0u && s.token_count != req.expected_token_count)) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                ++stats_.checksum_rejects;
                return -4;
            }
            if (s.payload_bytes > cap_bytes) return -2;
            s.read_pins++;
            snap = s;
        }

        be_ssd_entry_hdr_t hdr{};
        uint32_t cflags = BE_SSD_FLAG_NONE;
        uint64_t chk1 = 0ULL, chk2 = 0ULL, phys = 0ULL, scalls = 0ULL;
        int rc = 0;
        bool used_direct_preadv = false;

        if (snap.codec_flags == BE_SSD_FLAG_NONE) {
            rc = be_ssd_stream_read_uncompressed_preadv(
                snap.fd, snap.aligned_bytes, &hdr, sizeof(hdr),
                req.iovs, req.n_iovs, snap.payload_bytes, &chk1, &chk2, &phys, &scalls);
            cflags = hdr.reserved;
            used_direct_preadv = true;
            if (rc == 0 && cflags != BE_SSD_FLAG_NONE) rc = -4;
        } else {
            if (thread_bounce) {
                rc = be_ssd_stream_read_single_pass_auto(
                    snap.fd, thread_bounce, snap.aligned_bytes, &hdr, sizeof(hdr),
                    offsetof(be_ssd_entry_hdr_t, reserved), sizeof(hdr.reserved),
                    req.iovs, req.n_iovs, snap.payload_bytes, &cflags, &chk1, &chk2, &phys);
            } else {
                std::lock_guard<std::mutex> rlk(read_bounce_mu_);
                rc = be_ssd_stream_read_single_pass_auto(
                    snap.fd, write_ring_.slot_ptr(1u), snap.aligned_bytes, &hdr, sizeof(hdr),
                    offsetof(be_ssd_entry_hdr_t, reserved), sizeof(hdr.reserved),
                    req.iovs, req.n_iovs, snap.payload_bytes, &cflags, &chk1, &chk2, &phys);
            }
            scalls = 1ULL;
        }

        const bool slab_corrupt = (rc == -4) || (rc == 0 && (
            hdr.magic != BE_SSD_HDR_MAGIC ||
            hdr.version != BE_SSD_HDR_VERSION ||
            hdr.key_hash != req.key_hash ||
            hdr.payload_bytes != snap.payload_bytes ||
            hdr.reserved != snap.codec_flags ||
            chk1 != hdr.payload_sum_lo || chk1 != snap.payload_sum_lo ||
            chk2 != hdr.payload_sum_hi || chk2 != snap.payload_sum_hi));
        const bool valid = (rc == 0) && !slab_corrupt &&
            (req.expected_model_tag == 0ULL || hdr.model_tag == req.expected_model_tag) &&
            ((req.expected_token_hash_lo == 0ULL && req.expected_token_hash_hi == 0ULL) ||
             (hdr.token_hash_lo == req.expected_token_hash_lo && hdr.token_hash_hi == req.expected_token_hash_hi)) &&
            (req.expected_token_count == 0u || hdr.token_count == req.expected_token_count);

        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            if (slabs_[slot_idx].read_pins > 0u) slabs_[slot_idx].read_pins--;
            if (valid) {
                touch_slot_locked_(slot_idx);
            } else if (slab_corrupt && slabs_[slot_idx].read_pins == 0u &&
                       slabs_[slot_idx].active && slabs_[slot_idx].key_hash == req.key_hash) {
                detach_slot_meta_locked_(slot_idx);
                free_stack_.push_back(slot_idx);
            }
        }

        if (!valid) {
            std::lock_guard<std::mutex> slk(stats_mu_);
            if (rc == 0 || rc == -4) ++stats_.checksum_rejects;
            return (rc == 0) ? -4 : rc;
        }

        if (req.out_bytes) *req.out_bytes = static_cast<size_t>(hdr.payload_bytes);
        if (req.out_token_count) *req.out_token_count = hdr.token_count;

        const auto t1 = std::chrono::steady_clock::now();
        const double rd_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            ++stats_.reads_completed;
            if (used_direct_preadv) ++stats_.preadv_direct_reads;
            else ++stats_.compressed_reads;
            stats_.preadv_syscalls += scalls;
            stats_.bytes_read += phys;
            read_total_us_ += rd_us;
            stats_.mean_read_us = read_total_us_ / static_cast<double>(stats_.reads_completed);
            if (read_total_us_ > 0.0) {
                stats_.effective_read_gb_s = static_cast<double>(stats_.bytes_read) / (read_total_us_ * 1e3);
            }
        }
        return 0;
    }

    /*
     * Parallel QOS_CLASS_USER_INITIATED scatter-gather preadv batch restore across multiple
     * recycled slabs straight into pinned Metal StorageModeShared buffers!
     */
    int read_slabs_parallel_preadv(const BeMFlashRecyclerReadReq* reqs, size_t n_reqs) {
        if (!reqs || n_reqs == 0u) return 0;
        if (n_reqs == 1u || num_readers_ <= 1u) return read_slab_iov(reqs[0]);

        const uint32_t n_thr = static_cast<uint32_t>(std::min<size_t>(num_readers_, n_reqs));
        std::atomic<size_t> next_idx{0u};
        std::atomic<int> first_err{0};

        auto worker = [&]() {
#ifdef __APPLE__
            (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
            uint8_t* local_bounce = nullptr;
            while (true) {
                if (first_err.load(std::memory_order_acquire) != 0) break;
                size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n_reqs) break;
                /* Check if compressed to lazily mmap 4 MiB bounce only when needed */
                bool need_bounce = false;
                {
                    std::lock_guard<std::mutex> lk(meta_mu_);
                    auto it = key_to_slot_.find(reqs[idx].key_hash);
                    if (it != key_to_slot_.end() && slabs_[it->second].codec_flags != BE_SSD_FLAG_NONE) {
                        need_bounce = true;
                    }
                }
                if (need_bounce && !local_bounce) {
                    void* p = mmap(nullptr, BE_SSD_IO_CHUNK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                    if (p != MAP_FAILED && p) local_bounce = static_cast<uint8_t*>(p);
                }
                int rc = read_slab_iov(reqs[idx], local_bounce);
                if (rc != 0) {
                    int exp = 0;
                    first_err.compare_exchange_strong(exp, rc);
                    break;
                }
            }
            if (local_bounce) (void)munmap(local_bounce, BE_SSD_IO_CHUNK);
        };

        std::vector<std::thread> thr;
        thr.reserve(n_thr);
        for (uint32_t t = 0u; t < n_thr; ++t) thr.emplace_back(worker);
        for (auto& t : thr) t.join();
        return first_err.load(std::memory_order_acquire);
    }

    bool contains(uint64_t key_hash) const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return key_to_slot_.find(key_hash) != key_to_slot_.end();
    }

    BeMFlashSlabRecyclerStats stats() const {
        std::lock_guard<std::mutex> slk(stats_mu_);
        BeMFlashSlabRecyclerStats s = stats_;
        {
            std::lock_guard<std::mutex> mlk(meta_mu_);
            s.active_slabs = static_cast<uint32_t>(key_to_slot_.size());
        }
        return s;
    }

private:
    struct SlabSlot {
        uint32_t slot_id = 0u;
        int      fd = -1;
        uint64_t extent_bytes = 0ULL;
        std::string path;
        uint64_t key_hash = 0ULL;
        uint64_t parent_hash = 0ULL;
        uint64_t model_tag = 0ULL;
        uint64_t token_hash_lo = 0ULL;
        uint64_t token_hash_hi = 0ULL;
        uint64_t payload_sum_lo = 0ULL;
        uint64_t payload_sum_hi = 0ULL;
        uint64_t payload_bytes = 0ULL;
        uint64_t aligned_bytes = 0ULL;
        uint32_t token_count = 0u;
        uint32_t codec_flags = BE_SSD_FLAG_NONE;
        uint32_t child_count = 0u;
        uint32_t read_pins = 0u;
        uint32_t pinned = 0u;
        uint32_t active = 0u;
        uint32_t prev = BE_SSD_NONE;
        uint32_t next = BE_SSD_NONE;
    };

    struct AsyncPutJob {
        uint64_t seq = 0ULL;
        uint64_t key_hash = 0ULL;
        uint64_t parent_hash = 0ULL;
        uint64_t model_tag = 0ULL;
        uint64_t token_hash_lo = 0ULL;
        uint64_t token_hash_hi = 0ULL;
        uint32_t token_count = 0u;
        uint32_t pinned = 0u;
        uint32_t ssd_flags = BE_SSD_FLAG_NONE;
        std::vector<be_ssd_iov_t> iovs;
    };

    bool is_key_in_flight_locked_(uint64_t key_hash) const {
        if (active_job_present_ && active_job_.key_hash == key_hash) return true;
        for (uint32_t i = 0u; i < q_count_; ++i) {
            if (queue_[(q_head_ + i) % kAsyncQueueCap].key_hash == key_hash) return true;
        }
        return false;
    }

    void unlink_lru_locked_(uint32_t idx) {
        SlabSlot& s = slabs_[idx];
        if (s.prev != BE_SSD_NONE) slabs_[s.prev].next = s.next;
        else if (lru_head_ == idx) lru_head_ = s.next;
        if (s.next != BE_SSD_NONE) slabs_[s.next].prev = s.prev;
        else if (lru_tail_ == idx) lru_tail_ = s.prev;
        s.prev = BE_SSD_NONE;
        s.next = BE_SSD_NONE;
    }

    void push_head_locked_(uint32_t idx) {
        SlabSlot& s = slabs_[idx];
        s.prev = BE_SSD_NONE;
        s.next = lru_head_;
        if (lru_head_ != BE_SSD_NONE) slabs_[lru_head_].prev = idx;
        lru_head_ = idx;
        if (lru_tail_ == BE_SSD_NONE) lru_tail_ = idx;
    }

    void touch_slot_locked_(uint32_t idx) {
        if (idx >= slabs_.size() || !slabs_[idx].active) return;
        if (lru_head_ != idx) {
            unlink_lru_locked_(idx);
            push_head_locked_(idx);
        }
        const uint64_t p_hash = slabs_[idx].parent_hash;
        if (p_hash != 0ULL && p_hash != slabs_[idx].key_hash) {
            auto pit = key_to_slot_.find(p_hash);
            if (pit != key_to_slot_.end() && lru_head_ != pit->second) {
                unlink_lru_locked_(pit->second);
                push_head_locked_(pit->second);
            }
        }
    }

    void detach_slot_meta_locked_(uint32_t idx) {
        SlabSlot& s = slabs_[idx];
        if (!s.active) return;
        if (s.parent_hash != 0ULL && s.parent_hash != s.key_hash) {
            auto pit = key_to_slot_.find(s.parent_hash);
            if (pit != key_to_slot_.end() && slabs_[pit->second].child_count > 0u) {
                slabs_[pit->second].child_count--;
            }
        }
        key_to_slot_.erase(s.key_hash);
        unlink_lru_locked_(idx);
        s.active = 0u;
        s.key_hash = 0ULL;
        s.parent_hash = 0ULL;
        s.child_count = 0u;
    }

    /* Leaf-first oldest-cache eviction returning a pre-opened FD slot for in-place pwrite reuse! */
    uint32_t select_victim_leaf_first_locked_(bool* out_was_leaf) {
        if (out_was_leaf) *out_was_leaf = true;
        uint32_t fallback_parent = BE_SSD_NONE;
        uint32_t cur = lru_tail_;
        while (cur != BE_SSD_NONE) {
            const SlabSlot& s = slabs_[cur];
            if (!s.pinned && s.read_pins == 0u) {
                if (s.child_count == 0u) {
                    return cur; /* Oldest unpinned leaf — evict first! */
                }
                if (fallback_parent == BE_SSD_NONE) fallback_parent = cur;
            }
            cur = s.prev;
        }
        if (fallback_parent != BE_SSD_NONE && out_was_leaf) *out_was_leaf = false;
        return fallback_parent;
    }

    int execute_put_job_(const AsyncPutJob& job) {
        uint64_t payload_bytes = 0ULL;
        for (const auto& iv : job.iovs) payload_bytes += static_cast<uint64_t>(iv.len);
        if (payload_bytes == 0ULL) return -EINVAL;

        const auto t0 = std::chrono::steady_clock::now();
        uint32_t slot_idx = BE_SSD_NONE;
        int target_fd = -1;
        bool reused = false;
        bool evicted_leaf = false;
        bool evicted_non_leaf = false;

        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            auto it = key_to_slot_.find(job.key_hash);
            if (it != key_to_slot_.end() && slabs_[it->second].read_pins == 0u) {
                slot_idx = it->second;
                detach_slot_meta_locked_(slot_idx);
                reused = true;
            } else if (!free_stack_.empty()) {
                slot_idx = free_stack_.back();
                free_stack_.pop_back();
            } else {
                bool was_leaf = true;
                slot_idx = select_victim_leaf_first_locked_(&was_leaf);
                if (slot_idx == BE_SSD_NONE) return -ENOSPC;
                detach_slot_meta_locked_(slot_idx);
                reused = true;
                if (was_leaf) evicted_leaf = true;
                else evicted_non_leaf = true;
            }
            /* Prevent concurrent readers from picking this slot while pwrite overwrites in place */
            slabs_[slot_idx].read_pins++;
            target_fd = slabs_[slot_idx].fd;
        }

        be_ssd_entry_hdr_t hdr{};
        hdr.magic         = BE_SSD_HDR_MAGIC;
        hdr.version       = BE_SSD_HDR_VERSION;
        hdr.key_hash      = job.key_hash;
        hdr.parent_hash   = job.parent_hash;
        hdr.payload_bytes = payload_bytes;
        hdr.model_tag     = job.model_tag;
        hdr.token_hash_lo = job.token_hash_lo;
        hdr.token_hash_hi = job.token_hash_hi;
        hdr.token_count   = job.token_count;
        hdr.reserved      = job.ssd_flags;

        uint64_t sum_lo = 0ULL, sum_hi = 0ULL, written_aligned = 0ULL;
        int rc = 0;
        {
            std::lock_guard<std::mutex> wlk(write_bounce_mu_);
            rc = be_ssd_stream_write_single_pass_flags(
                target_fd, write_ring_.slot_ptr(0u), &hdr, sizeof(hdr),
                offsetof(be_ssd_entry_hdr_t, payload_sum_lo),
                offsetof(be_ssd_entry_hdr_t, payload_sum_hi),
                job.iovs.data(), job.iovs.size(), payload_bytes, job.ssd_flags,
                &sum_lo, &sum_hi, &written_aligned);
        }

        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            SlabSlot& s = slabs_[slot_idx];
            if (s.read_pins > 0u) s.read_pins--;
            if (rc != 0) {
                free_stack_.push_back(slot_idx);
                return rc;
            }
            if (written_aligned > s.extent_bytes) s.extent_bytes = written_aligned;
            s.key_hash       = job.key_hash;
            s.parent_hash    = job.parent_hash;
            s.model_tag      = job.model_tag;
            s.token_hash_lo  = job.token_hash_lo;
            s.token_hash_hi  = job.token_hash_hi;
            s.payload_sum_lo = sum_lo;
            s.payload_sum_hi = sum_hi;
            s.payload_bytes  = payload_bytes;
            s.aligned_bytes  = written_aligned;
            s.token_count    = job.token_count;
            s.codec_flags    = job.ssd_flags;
            s.pinned         = job.pinned ? 1u : 0u;
            s.child_count    = 0u;
            s.active         = 1u;

            if (s.parent_hash != 0ULL && s.parent_hash != s.key_hash) {
                auto pit = key_to_slot_.find(s.parent_hash);
                if (pit != key_to_slot_.end()) {
                    slabs_[pit->second].child_count++;
                }
            }
            key_to_slot_[job.key_hash] = slot_idx;
            push_head_locked_(slot_idx);
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double wr_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            ++stats_.writes_completed;
            if (reused) ++stats_.in_place_reuses;
            if (evicted_leaf) ++stats_.leaf_evictions;
            if (evicted_non_leaf) ++stats_.non_leaf_evictions;
            if (job.ssd_flags != BE_SSD_FLAG_NONE) ++stats_.compressed_writes;
            stats_.bytes_written += written_aligned;
            stats_.logical_bytes_written += payload_bytes;
            write_total_ms_ += wr_ms;
            if (write_total_ms_ > 0.0) {
                stats_.effective_write_gb_s = static_cast<double>(stats_.bytes_written) / (write_total_ms_ * 1e6);
            }
        }
        return 0;
    }

    void writer_loop_() {
#ifdef __APPLE__
        if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) == 0) {
            qos_class_t actual = QOS_CLASS_UNSPECIFIED;
            int rel = 0;
            if (pthread_get_qos_class_np(pthread_self(), &actual, &rel) == 0 &&
                actual == QOS_CLASS_USER_INITIATED) {
                qos_ok_.store(true, std::memory_order_release);
            }
        }
#else
        qos_ok_.store(true, std::memory_order_release);
#endif
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            worker_ready_ = true;
        }
        ready_cv_.notify_one();

        while (true) {
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [this]() { return stop_ || q_count_ > 0u; });
                if (stop_ && q_count_ == 0u) break;
                active_job_ = std::move(queue_[q_head_]);
                q_head_ = (q_head_ + 1u) % kAsyncQueueCap;
                --q_count_;
                active_job_present_ = true;
            }
            space_cv_.notify_one();

            (void)execute_put_job_(active_job_);

            {
                std::lock_guard<std::mutex> lk(q_mu_);
                completed_seq_ = active_job_.seq;
                active_job_present_ = false;
            }
            done_cv_.notify_all();
        }
    }

    std::string dir_path_;
    bool use_nocache_ = true;
    uint64_t prealloc_bytes_ = 0ULL;
    uint32_t ring_slabs_ = 0u;
    uint32_t num_readers_ = 4u;

    BeMmapBounceRing write_ring_;
    std::mutex write_bounce_mu_;
    std::mutex read_bounce_mu_;

    mutable std::mutex meta_mu_;
    std::vector<SlabSlot> slabs_;
    std::unordered_map<uint64_t, uint32_t> key_to_slot_;
    std::vector<uint32_t> free_stack_;
    uint32_t lru_head_ = BE_SSD_NONE;
    uint32_t lru_tail_ = BE_SSD_NONE;

    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::condition_variable space_cv_;
    std::condition_variable done_cv_;
    std::condition_variable ready_cv_;
    std::array<AsyncPutJob, kAsyncQueueCap> queue_{};
    uint32_t q_head_ = 0u;
    uint32_t q_tail_ = 0u;
    uint32_t q_count_ = 0u;
    uint64_t next_seq_ = 1ULL;
    uint64_t completed_seq_ = 0ULL;
    AsyncPutJob active_job_{};
    bool active_job_present_ = false;
    bool stop_ = false;
    bool worker_ready_ = false;
    std::atomic<bool> qos_ok_{false};
    std::thread writer_thr_;

    mutable std::mutex stats_mu_;
    BeMFlashSlabRecyclerStats stats_{};
    double enqueue_total_us_ = 0.0;
    uint64_t enqueue_cnt_ = 0ULL;
    double read_total_us_ = 0.0;
    double write_total_ms_ = 0.0;
};

/*
 * Multi-stripe parallel QOS_CLASS_USER_INITIATED v2 ELZ2 pack/unpack wrapper for large slabs
 * (each stripe is an independent valid ELZ2 stream prefixed by a compact stripe table;
 * saturates Apple Silicon NEON multi-core memory bandwidth >25-55 GB/s!).
 */
struct BeMFlashParallelElz2Hdr {
    uint32_t magic;       /* 0x505A4C45u ('ELZP') */
    uint32_t elz2_mode;
    uint32_t num_stripes;
    uint32_t reserved;
    uint64_t total_raw_bytes;
};

static inline size_t be_mflash_elz2_parallel_bound(size_t raw_bytes, uint32_t num_stripes = 4u) {
    if (num_stripes < 1u) num_stripes = 1u;
    if (num_stripes > 8u) num_stripes = 8u;
    return sizeof(BeMFlashParallelElz2Hdr) + static_cast<size_t>(num_stripes) * 16u +
           be_ssd_elz2_max_packed_bytes(raw_bytes) + static_cast<size_t>(num_stripes) * 64u;
}

static inline int be_mflash_elz2_pack_parallel(
    const uint8_t* src,
    size_t raw_bytes,
    uint32_t elz2_mode,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_bytes,
    uint32_t num_stripes = 4u)
{
    if (!src || !dst || !out_bytes) return 0;
    if (num_stripes < 1u) num_stripes = 1u;
    if (num_stripes > 8u) num_stripes = 8u;
    if (raw_bytes < 65536u || num_stripes == 1u) {
        num_stripes = 1u;
    }
    const size_t align_unit = (elz2_mode == BE_SSD_ELZ2_MODE_INT8_KV && be_ssd_looks_like_q8_blk34(src, raw_bytes))
        ? static_cast<size_t>(BE_SSD_ELZ2_Q8_PAGE_BYTES)
        : static_cast<size_t>(BE_SSD_ELZ2_PAGE_BYTES);

    std::array<size_t, 8> s_off{}, s_raw{}, s_cap{}, s_out{};
    std::array<int, 8> s_ok{};
    const size_t base_chunk = ((raw_bytes / num_stripes + align_unit - 1u) / align_unit) * align_unit;
    uint32_t actual_stripes = 0u;
    for (size_t pos = 0u; pos < raw_bytes && actual_stripes < num_stripes; ++actual_stripes) {
        s_off[actual_stripes] = pos;
        size_t len = (actual_stripes + 1u == num_stripes) ? (raw_bytes - pos) : std::min(base_chunk, raw_bytes - pos);
        s_raw[actual_stripes] = len;
        pos += len;
    }
    if (actual_stripes == 0u) return 0;

    /* Wave 29C: use BeHostBytes (`be_host_bytes_t`: mmap/munmap >= 1 MiB) so parallel ELZ2
     * compression stripes never pollute macOS 26 libmalloc `Malloc Large (empty)`! */
    struct BeMFlashStripeGuard {
        be_host_bytes_t bufs[8];
        uint32_t count = 0u;
        BeMFlashStripeGuard() { memset(bufs, 0, sizeof(bufs)); }
        ~BeMFlashStripeGuard() {
            for (uint32_t i = 0u; i < count; ++i) be_host_bytes_free(&bufs[i]);
        }
    } tmp_guard;
    tmp_guard.count = actual_stripes;
    for (uint32_t s = 0u; s < actual_stripes; ++s) {
        s_cap[s] = be_ssd_elz2_max_packed_bytes(s_raw[s]);
        if (be_host_bytes_resize(&tmp_guard.bufs[s], s_cap[s]) != 0) return 0;
    }

    auto run_stripe = [&](uint32_t s) {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        s_ok[s] = be_ssd_elz2_pack_impl(
            src + s_off[s], s_raw[s], elz2_mode, tmp_guard.bufs[s].ptr, s_cap[s], &s_out[s]);
    };

    if (actual_stripes == 1u) {
        run_stripe(0u);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(actual_stripes - 1u);
        for (uint32_t s = 1u; s < actual_stripes; ++s) workers.emplace_back(run_stripe, s);
        run_stripe(0u);
        for (auto& t : workers) t.join();
    }

    size_t hdr_total = sizeof(BeMFlashParallelElz2Hdr) + static_cast<size_t>(actual_stripes) * 16u;
    size_t body_total = 0u;
    for (uint32_t s = 0u; s < actual_stripes; ++s) {
        if (!s_ok[s]) return 0;
        body_total += s_out[s];
    }
    if (hdr_total + body_total > dst_cap) return 0;

    BeMFlashParallelElz2Hdr h{};
    h.magic = 0x505A4C45u;
    h.elz2_mode = elz2_mode;
    h.num_stripes = actual_stripes;
    h.total_raw_bytes = static_cast<uint64_t>(raw_bytes);
    memcpy(dst, &h, sizeof(h));

    uint8_t* meta = dst + sizeof(h);
    uint8_t* outp = dst + hdr_total;
    for (uint32_t s = 0u; s < actual_stripes; ++s) {
        uint64_t rl = static_cast<uint64_t>(s_raw[s]);
        uint64_t pl = static_cast<uint64_t>(s_out[s]);
        memcpy(meta + s * 16u + 0u, &rl, 8u);
        memcpy(meta + s * 16u + 8u, &pl, 8u);
        memcpy(outp, tmp_guard.bufs[s].ptr, s_out[s]);
        outp += s_out[s];
    }
    *out_bytes = hdr_total + body_total;
    return 1;
}

static inline int be_mflash_elz2_unpack_parallel(
    const uint8_t* src,
    size_t src_bytes,
    uint32_t expected_elz2_mode,
    uint8_t* dst,
    size_t expected_raw_bytes)
{
    if (!src || !dst || src_bytes < sizeof(BeMFlashParallelElz2Hdr)) return 0;
    BeMFlashParallelElz2Hdr h{};
    memcpy(&h, src, sizeof(h));
    if (h.magic != 0x505A4C45u || h.elz2_mode != expected_elz2_mode ||
        h.num_stripes == 0u || h.num_stripes > 8u ||
        h.total_raw_bytes != static_cast<uint64_t>(expected_raw_bytes)) {
        return 0;
    }
    const size_t hdr_total = sizeof(h) + static_cast<size_t>(h.num_stripes) * 16u;
    if (src_bytes < hdr_total) return 0;

    std::array<size_t, 8> raw_off{}, raw_len{}, pk_off{}, pk_len{};
    size_t rpos = 0u, ppos = hdr_total;
    const uint8_t* meta = src + sizeof(h);
    for (uint32_t s = 0u; s < h.num_stripes; ++s) {
        uint64_t rl = 0ULL, pl = 0ULL;
        memcpy(&rl, meta + s * 16u + 0u, 8u);
        memcpy(&pl, meta + s * 16u + 8u, 8u);
        raw_off[s] = rpos; raw_len[s] = static_cast<size_t>(rl);
        pk_off[s]  = ppos; pk_len[s]  = static_cast<size_t>(pl);
        rpos += raw_len[s]; ppos += pk_len[s];
    }
    if (rpos != expected_raw_bytes || ppos != src_bytes) return 0;

    std::array<int, 8> ok{};
    auto run_stripe = [&](uint32_t s) {
#ifdef __APPLE__
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        ok[s] = be_ssd_elz2_unpack_impl(
            src + pk_off[s], pk_len[s], expected_elz2_mode, dst + raw_off[s], raw_len[s]);
    };

    if (h.num_stripes == 1u) {
        run_stripe(0u);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(h.num_stripes - 1u);
        for (uint32_t s = 1u; s < h.num_stripes; ++s) workers.emplace_back(run_stripe, s);
        run_stripe(0u);
        for (auto& t : workers) t.join();
    }
    for (uint32_t s = 0u; s < h.num_stripes; ++s) {
        if (!ok[s]) return 0;
    }
    return 1;
}

#endif /* __cplusplus */

#endif /* BLOODENGINE_MFLASHKV_MAC_H */

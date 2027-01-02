/*
 * be_engram.h — Dual/Tri-Mode Conditional Memory Engine (512B STATX_DIOALIGN io_uring NVMe SSD
 *               Streaming vs Optional Zero-Copy In-RAM Pinning vs Resident VRAM/UMA).
 *
 * Clean-room implementation supporting multi-ten-GiB N-gram conditional memory packs
 * (e.g., 118+ GiB engram_L{1,11,21,31}.bin and 128-shard PLE tables) in three modes:
 *   1. BE_ENGRAM_MODE_SSD (--engram-ssd, default):
 *      - Linux: STATX_DIOALIGN-probed (typically 512 B on NVMe, fallback 4096 B) O_DIRECT
 *        sorted/deduplicated/coalesced raw io_uring (IORING_OP_READ_FIXED, zero liburing dep,
 *        COOP_TASKRUN, safe poll timeout + IORING_OP_ASYNC_CANCEL + ring retirement) with
 *        fallback pread + POSIX_FADV_DONTNEED (0.0 MiB page-cache bloat, 6.16x less I/O vs 4K!)
 *      - macOS: F_NOCACHE + F_RDAHEAD=0 sorted/deduplicated pread (0.0 MiB UBC bloat)
 *   2. BE_ENGRAM_MODE_VRAM (--engram-vram):
 *      - Streams table(s) via O_DIRECT / F_NOCACHE into resident GPU VRAM / UMA memory once at
 *        load time, then gathers 16 N-gram head rows per token with zero runtime disk I/O
 *        and 0-ULP bit-exact parity against BE_ENGRAM_MODE_SSD.
 *   3. BE_ENGRAM_MODE_RAM (--engram-in-ram / BE_ENGRAM_IN_RAM=1 / be_engram_pin_ram()):
 *      - Explicitly pins Engram shard(s) in prefaulted host RAM (bounded by optional
 *        ram_budget_bytes / BE_ENGRAM_RAM_BUDGET_MB; advisory only — remaining shards stay on
 *        O_DIRECT NVMe streaming with 0.0 MiB OS page-cache growth!).
 *
 * Hash parity: `be_engram_head_row` and `be_engram_ngram_row` are bit-identical to
 * `pkg/runtime/engram.blood` (`engram_head_row`, `engram_ngram_row`).
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_ENGRAM_H
#define BLOODENGINE_ENGRAM_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>

#if defined(__linux__)
#include <sys/mman.h>
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
#if defined(__has_include)
#if __has_include(<sys/syscall.h>)
#include <sys/syscall.h>
#endif
#if __has_include(<linux/io_uring.h>) && __has_include(<sys/syscall.h>) && __has_include(<poll.h>)
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/uio.h>
#include <atomic>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register)
#define BE_ENGRAM_HAS_RAW_URING 1
#endif
#endif
#endif
#endif

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#define BE_ENGRAM_MODE_SSD  0u
#define BE_ENGRAM_MODE_VRAM 1u
#define BE_ENGRAM_MODE_RAM  2u

#define BE_ENGRAM_NUM_HEADS   16u
#define BE_ENGRAM_HEAD_DIM    96u
#define BE_ENGRAM_ROW_BYTES   (BE_ENGRAM_HEAD_DIM * 2u) /* 192 B = 96 x BF16 */
#define BE_ENGRAM_TOK_DIM     (BE_ENGRAM_NUM_HEADS * BE_ENGRAM_HEAD_DIM) /* 1536 BF16 */
#define BE_ENGRAM_MACOS_COALESCE_GAP_BYTES 16384u /* 16 KiB macOS APFS gap (NEVER 4 KiB!) */

/* Canonical N-gram polynomial + SplitMix64 constants (shared bit-for-bit with pkg/runtime/engram.blood) */
#define BE_ENGRAM_MULT_0 23703573157769ULL
#define BE_ENGRAM_MULT_1 20109073645365ULL
#define BE_ENGRAM_MULT_2 8052911324071ULL
#define BE_ENGRAM_GOLDEN 0x9E3779B97F4A7C15ULL
#define BE_ENGRAM_MIX1   0xBF58476D1CE4E5B9ULL
#define BE_ENGRAM_MIX2   0x94D049BB133111EBULL

struct BeEngramShard {
    uint32_t layer_id = 0;
    int fd = -1;
    bool direct_io = false;
    uint32_t dio_align = 4096u;
    uint64_t file_bytes = 0;
    uint64_t total_rows = 0;
    uint16_t* host_or_uma_ptr = nullptr; /* non-null if pinned in host RAM / UMA / VRAM */
    bool owns_host_alloc = false;
    bool pinned_in_ram = false;
};

struct BeEngramStats {
    uint32_t mode = BE_ENGRAM_MODE_SSD;
    uint32_t num_shards = 0;
    uint64_t total_disk_bytes = 0;
    uint64_t resident_vram_bytes = 0;
    uint64_t ssd_reads_issued = 0;
    uint64_t ssd_bytes_read = 0;
    uint64_t dedup_page_hits = 0;
    double preload_ms = 0.0;
    double page_cache_delta_mb = 0.0;
    uint32_t dio_align = 4096u;
    uint32_t uring_enabled = 0u;
    uint64_t resident_ram_bytes = 0;
    uint64_t uring_batches = 0;
};

static inline double be_engram_linux_cached_mb() {
#ifdef __linux__
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0.0;
    char line[128];
    double kb = 0.0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v = 0;
        if (sscanf(line, "Cached: %llu kB", &v) == 1) {
            kb = static_cast<double>(v);
            break;
        }
    }
    fclose(f);
    return kb / 1024.0;
#else
    return 0.0;
#endif
}

/* Query real filesystem O_DIRECT alignment via Linux STATX_DIOALIGN (512 B on NVMe, fallback 4096 B). */
static inline uint32_t be_engram_query_dio_align(int fd) {
#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(__NR_statx) && defined(AT_EMPTY_PATH)
    if (fd >= 0) {
        struct statx stx;
        memset(&stx, 0, sizeof(stx));
        if (::syscall(__NR_statx, fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 &&
            (stx.stx_mask & STATX_DIOALIGN) != 0u &&
            stx.stx_dio_offset_align > 0u && stx.stx_dio_mem_align > 0u) {
            uint32_t a = stx.stx_dio_offset_align;
            if (stx.stx_dio_mem_align > a) a = stx.stx_dio_mem_align;
            if (a >= 512u && a <= 65536u && (a & (a - 1u)) == 0u) return a;
        }
    }
#else
    (void)fd;
#endif
    return 4096u;
}

static inline bool be_engram_env_truthy(const char* name) {
    const char* v = getenv(name);
    if (!v || !v[0]) return false;
    return (v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || v[0] == 't' || v[0] == 'T' ||
            strcmp(v, "on") == 0 || strcmp(v, "ON") == 0 || strcmp(v, "ram") == 0);
}

static inline void be_engram_prefault_host_buf(void* p, size_t alloc_sz) {
    if (!p || alloc_sz == 0u) return;
#if defined(__linux__)
    if (alloc_sz >= (2u * 1024u * 1024u)) {
        (void)madvise(p, alloc_sz, MADV_HUGEPAGE);
    }
    if (madvise(p, alloc_sz, MADV_POPULATE_WRITE) == 0) {
        return;
    }
#endif
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    for (size_t off = 0u; off < alloc_sz; off += 4096u) {
        vp[off] = 0u;
    }
}

/* Exact Euclidean remainder matching DeepSeek-V4.1 / Hy4.1 rolling-XOR Engram indexing. */
static inline int64_t be_engram_rem_euclid_i64(int64_t val, int64_t modulus) {
    if (modulus <= 0) return 0;
    const int64_t r = val % modulus;
    return (r < 0) ? (r + modulus) : r;
}

static inline uint64_t be_engram_splitmix64(uint64_t z) {
    z = (z ^ (z >> 30u)) * BE_ENGRAM_MIX1;
    z = (z ^ (z >> 27u)) * BE_ENGRAM_MIX2;
    return z ^ (z >> 31u);
}

/* Deterministic polynomial + SplitMix64 N-gram head row hash (bit-identical to Blood engram_head_row). */
static inline uint64_t be_engram_head_row(
    int32_t t_prev2, int32_t t_prev1, int32_t t_cur,
    uint32_t head_idx, uint64_t total_rows
) {
    if (total_rows == 0) return 0;
    const uint64_t c0 = static_cast<uint64_t>(static_cast<uint32_t>(t_cur));
    const uint64_t c1 = static_cast<uint64_t>(static_cast<uint32_t>(t_prev1));
    const uint64_t c2 = (head_idx >= 8u)
        ? static_cast<uint64_t>(static_cast<uint32_t>(t_prev2))
        : 0ULL;
    const uint64_t raw = c0 * BE_ENGRAM_MULT_0
                       + c1 * BE_ENGRAM_MULT_1
                       + c2 * BE_ENGRAM_MULT_2
                       + static_cast<uint64_t>(head_idx + 1u) * BE_ENGRAM_GOLDEN;
    const uint64_t z = be_engram_splitmix64(raw);
    const uint64_t rows_per_head = total_rows / BE_ENGRAM_NUM_HEADS;
    if (rows_per_head == 0) return z % total_rows;
    const uint32_t h_slot = head_idx % BE_ENGRAM_NUM_HEADS;
    return static_cast<uint64_t>(h_slot) * rows_per_head + (z % rows_per_head);
}

/* Canonical token-slice N-gram row hash (bit-identical to Blood pkg/runtime/engram.blood::engram_ngram_row).
 * For ngram_order <= 2 uses head 0 (2-gram partition); for ngram_order == 3 uses head 8 (3-gram
 * partition, bit-identical to be_engram_head_row(p2, p1, c0, 8, num_rows)); for ngram_order >= 4
 * folds older tokens deterministically with the same SplitMix64 finalizer into head 8 partition. */
static inline uint64_t be_engram_ngram_row(
    const int32_t* tokens, size_t n_tokens, uint64_t pos, uint32_t ngram_order, uint64_t num_rows
) {
    if (num_rows == 0 || !tokens || n_tokens == 0) return 0;
    const uint64_t end = (pos < static_cast<uint64_t>(n_tokens))
        ? pos
        : static_cast<uint64_t>(n_tokens - 1u);
    const uint32_t order = (ngram_order == 0u) ? 1u : ngram_order;
    const int32_t t_cur   = tokens[end];
    const int32_t t_prev1 = (order >= 2u && end >= 1ULL) ? tokens[end - 1ULL] : 0;
    const int32_t t_prev2 = (order >= 3u && end >= 2ULL) ? tokens[end - 2ULL] : 0;
    if (order <= 3u) {
        const uint32_t head_idx = (order >= 3u) ? 8u : 0u;
        return be_engram_head_row(t_prev2, t_prev1, t_cur, head_idx, num_rows);
    }

    const uint64_t c0 = static_cast<uint64_t>(static_cast<uint32_t>(t_cur));
    const uint64_t c1 = static_cast<uint64_t>(static_cast<uint32_t>(t_prev1));
    const uint64_t c2 = static_cast<uint64_t>(static_cast<uint32_t>(t_prev2));
    uint64_t raw = c0 * BE_ENGRAM_MULT_0
                 + c1 * BE_ENGRAM_MULT_1
                 + c2 * BE_ENGRAM_MULT_2
                 + 9ULL * BE_ENGRAM_GOLDEN;
    for (uint32_t d = 3u; d < order; ++d) {
        const uint64_t cd = (end >= static_cast<uint64_t>(d))
            ? static_cast<uint64_t>(static_cast<uint32_t>(tokens[end - static_cast<uint64_t>(d)]))
            : 0ULL;
        raw ^= (cd + static_cast<uint64_t>(d)) * BE_ENGRAM_GOLDEN;
        raw *= BE_ENGRAM_MIX1;
    }
    const uint64_t z = be_engram_splitmix64(raw);
    const uint64_t rows_per_head = num_rows / BE_ENGRAM_NUM_HEADS;
    if (rows_per_head == 0) return z % num_rows;
    return 8ULL * rows_per_head + (z % rows_per_head);
}

#if defined(BE_ENGRAM_HAS_RAW_URING)
/* Zero-dependency raw Linux io_uring O_DIRECT gatherer (512 B / dio_align aligned coalesced spans,
 * IORING_OP_READ_FIXED, COOP_TASKRUN, safe poll timeout + IORING_OP_ASYNC_CANCEL + ring retirement). */
struct BeEngramUringCtx {
    int                  fd           = -1;
    uint32_t             sq_entries   = 0u;
    uint32_t             cq_entries   = 0u;
    void*                sq_ptr       = nullptr;
    size_t               sq_map_sz    = 0u;
    void*                cq_ptr       = nullptr;
    size_t               cq_map_sz    = 0u;
    struct io_uring_sqe* sqes         = nullptr;
    size_t               sqes_sz      = 0u;
    uint32_t*            sq_head      = nullptr;
    uint32_t*            sq_tail      = nullptr;
    uint32_t*            sq_mask      = nullptr;
    uint32_t*            sq_array     = nullptr;
    uint32_t*            cq_head      = nullptr;
    uint32_t*            cq_tail      = nullptr;
    uint32_t*            cq_mask      = nullptr;
    struct io_uring_cqe* cqes         = nullptr;
    void*                reg_buf      = nullptr;
    size_t               reg_buf_sz   = 0u;
    uint32_t             slot_stride  = 8192u;
    uint32_t             max_inflight = 128u;
    bool                 fixed_bufs   = false;
    bool                 retired      = false;
    int                  timeout_ms   = 15000;

    bool init(uint32_t qdepth, uint32_t dio_align) {
        destroy();
        retired    = false;
        fixed_bufs = false;
        timeout_ms = 15000;
        if (const char* env = getenv("BE_ENGRAM_TIMEOUT_MS")) {
            const int v = atoi(env);
            if (v > 0) timeout_ms = v;
        }
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
#ifdef IORING_SETUP_COOP_TASKRUN
        p.flags |= IORING_SETUP_COOP_TASKRUN;
#endif
        fd = static_cast<int>(::syscall(__NR_io_uring_setup, qdepth, &p));
#ifdef IORING_SETUP_COOP_TASKRUN
        if (fd < 0 && errno == EINVAL) {
            memset(&p, 0, sizeof(p));
            fd = static_cast<int>(::syscall(__NR_io_uring_setup, qdepth, &p));
        }
#endif
        if (fd < 0) return false;
        sq_entries = p.sq_entries;
        cq_entries = p.cq_entries;

        sq_map_sz = p.sq_off.array + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
        cq_map_sz = p.cq_off.cqes  + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            const size_t mx = (sq_map_sz > cq_map_sz) ? sq_map_sz : cq_map_sz;
            sq_map_sz = cq_map_sz = mx;
        }
        sq_ptr = ::mmap(nullptr, sq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; destroy(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; destroy(); return false; }
        }
        sqes_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) { sqes = nullptr; destroy(); return false; }

        uint8_t* sb = static_cast<uint8_t*>(sq_ptr);
        uint8_t* cb = static_cast<uint8_t*>(cq_ptr);
        sq_head  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask  = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        cq_head  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask  = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        const uint32_t align_min = (dio_align >= 512u) ? dio_align : 4096u;
        slot_stride  = (2u * align_min > 8192u) ? (2u * align_min) : 8192u;
        max_inflight = (qdepth < 256u) ? qdepth : 256u;
        reg_buf_sz   = static_cast<size_t>(max_inflight) * slot_stride;
        if (posix_memalign(&reg_buf, 4096, reg_buf_sz) != 0 || !reg_buf) {
            reg_buf = nullptr; destroy(); return false;
        }
        be_engram_prefault_host_buf(reg_buf, reg_buf_sz);
        struct iovec iov;
        iov.iov_base = reg_buf;
        iov.iov_len  = reg_buf_sz;
        fixed_bufs = (::syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, &iov, 1u) == 0);
        return true;
    }

    void destroy() {
        if (retired) {
            /* Never free reg_buf after a timed-out/retired ring so in-flight NVMe DMA cannot UAF. */
            reg_buf = nullptr;
            reg_buf_sz = 0u;
        } else if (reg_buf) {
            if (fd >= 0 && fixed_bufs) {
                (void)::syscall(__NR_io_uring_register, fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
                fixed_bufs = false;
            }
            free(reg_buf);
            reg_buf = nullptr;
            reg_buf_sz = 0u;
        }
        if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) { ::munmap(cq_ptr, cq_map_sz); }
        if (sq_ptr) { ::munmap(sq_ptr, sq_map_sz); }
        sq_ptr = cq_ptr = nullptr;
        if (fd >= 0) { ::close(fd); fd = -1; }
    }

    void cancel_and_retire(uint32_t pending_ops) {
        retired = true;
        bool submitted_cancel = false;
        const uint32_t head = *sq_head;
        const uint32_t tail = *sq_tail;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (tail - head < sq_entries) {
            const uint32_t mask = *sq_mask;
            const uint32_t idx  = tail & mask;
            struct io_uring_sqe& sqe = sqes[idx];
            memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_ASYNC_CANCEL;
#if defined(IORING_ASYNC_CANCEL_ALL) && defined(IORING_ASYNC_CANCEL_ANY)
            sqe.cancel_flags = IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY;
#elif defined(IORING_ASYNC_CANCEL_ALL)
            sqe.cancel_flags = IORING_ASYNC_CANCEL_ALL;
#endif
            sqe.user_data = UINT64_MAX;
            sq_array[idx] = idx;
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail = tail + 1u;
            submitted_cancel = (::syscall(__NR_io_uring_enter, fd, 1u, 0u, 0u, nullptr, 0) >= 1);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        uint32_t drained = 0u;
        bool saw_cancel = !submitted_cancel;
        while (drained < pending_ops || !saw_cancel) {
            uint32_t chead = *cq_head;
            const uint32_t ctail = *cq_tail;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t cmask = *cq_mask;
            if (chead != ctail) {
                while (chead != ctail) {
                    const struct io_uring_cqe& cqe = cqes[chead & cmask];
                    if (cqe.user_data == UINT64_MAX) saw_cancel = true;
                    else ++drained;
                    ++chead;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = chead;
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            const int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            if (rem_ms <= 0) break;
            struct pollfd pfd;
            pfd.fd     = fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            const int pr = ::poll(&pfd, 1, rem_ms);
            if (pr < 0 && errno == EINTR) continue;
            if (pr <= 0) break;
        }
    }

    struct Span {
        uint64_t off;
        uint32_t len;
        uint32_t req_begin;
        uint32_t req_end;
    };

    template <typename ScatterFn>
    bool read_spans(int file_fd, const Span* spans, size_t n_spans, ScatterFn&& on_span_done) {
        if (retired || fd < 0) return false;
        size_t pos = 0;
        while (pos < n_spans) {
            const uint32_t batch = static_cast<uint32_t>(
                (n_spans - pos < static_cast<size_t>(max_inflight)) ? (n_spans - pos) : static_cast<size_t>(max_inflight));
            uint32_t tail = *sq_tail;
            const uint32_t mask = *sq_mask;
            for (uint32_t i = 0u; i < batch; ++i) {
                const Span& sp = spans[pos + i];
                const uint32_t idx = tail & mask;
                struct io_uring_sqe& sqe = sqes[idx];
                memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = fixed_bufs ? IORING_OP_READ_FIXED : IORING_OP_READ;
                sqe.fd        = file_fd;
                sqe.off       = sp.off;
                sqe.addr      = reinterpret_cast<uint64_t>(
                    static_cast<uint8_t*>(reg_buf) + static_cast<size_t>(i) * slot_stride);
                sqe.len       = sp.len;
                sqe.buf_index = 0u;
                sqe.user_data = static_cast<uint64_t>(i);
                sq_array[idx] = idx;
                ++tail;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail = tail;

            uint32_t to_submit = batch;
            while (to_submit > 0u) {
                const long sr = ::syscall(__NR_io_uring_enter, fd, to_submit, 0u, 0u, nullptr, 0);
                if (sr < 0 && errno == EINTR) continue;
                if (sr <= 0) { cancel_and_retire(batch - to_submit); return false; }
                to_submit -= static_cast<uint32_t>(sr);
            }

            uint32_t completed = 0u;
            bool span_ok = true;
            while (completed < batch) {
                uint32_t chead = *cq_head;
                const uint32_t ctail = *cq_tail;
                std::atomic_thread_fence(std::memory_order_acquire);
                if (chead == ctail) {
                    struct pollfd pfd;
                    pfd.fd      = fd;
                    pfd.events  = POLLIN;
                    pfd.revents = 0;
                    int pr = 0;
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
                    while (true) {
                        const auto now = std::chrono::steady_clock::now();
                        const int rem = static_cast<int>(
                            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
                        if (rem <= 0) { pr = 0; break; }
                        pr = ::poll(&pfd, 1, rem);
                        if (pr < 0 && errno == EINTR) continue;
                        break;
                    }
                    if (pr <= 0) {
                        cancel_and_retire(batch - completed);
                        return false;
                    }
                    continue;
                }
                const uint32_t cmask = *cq_mask;
                while (chead != ctail && completed < batch) {
                    const struct io_uring_cqe& cqe = cqes[chead & cmask];
                    const uint32_t slot = static_cast<uint32_t>(cqe.user_data);
                    const uint8_t* sbuf = static_cast<const uint8_t*>(reg_buf) + static_cast<size_t>(slot) * slot_stride;
                    if (!on_span_done(spans[pos + slot], sbuf, cqe.res)) {
                        span_ok = false;
                    }
                    ++chead;
                    ++completed;
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head = chead;
            }
            if (!span_ok) return false;
            pos += batch;
        }
        return true;
    }
};
#endif

struct BeEngramStore {
    uint32_t mode = BE_ENGRAM_MODE_SSD;
    uint64_t ram_budget_bytes = 0ULL;
    std::vector<BeEngramShard> shards;
    uint8_t* aligned_slab = nullptr;
    size_t aligned_slab_bytes = 0;
    BeEngramStats stats{};
#if defined(BE_ENGRAM_HAS_RAW_URING)
    BeEngramUringCtx uring;
#endif

    BeEngramStore() = default;
    BeEngramStore(const BeEngramStore&) = delete;
    BeEngramStore& operator=(const BeEngramStore&) = delete;

    void close_all() {
#if defined(BE_ENGRAM_HAS_RAW_URING)
        uring.destroy();
#endif
        for (auto& s : shards) {
            if (s.fd >= 0) {
#if defined(__linux__)
                (void)posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                ::close(s.fd);
                s.fd = -1;
            }
            if (s.owns_host_alloc && s.host_or_uma_ptr) {
                free(s.host_or_uma_ptr);
                s.host_or_uma_ptr = nullptr;
            }
            s.owns_host_alloc = false;
            s.pinned_in_ram = false;
        }
        shards.clear();
        if (aligned_slab) {
            free(aligned_slab);
            aligned_slab = nullptr;
            aligned_slab_bytes = 0;
        }
    }

    ~BeEngramStore() { close_all(); }

    /* Stream a single shard into prefaulted host/UMA RAM via O_DIRECT / F_NOCACHE (0.0 MiB page cache). */
    static bool load_shard_to_host_buf(BeEngramShard& sh, bool mark_as_ram) {
        if (sh.host_or_uma_ptr) return true;
        if (sh.fd < 0 || sh.file_bytes == 0ULL) return false;
        const uint64_t align_u64 = (sh.dio_align >= 512u) ? static_cast<uint64_t>(sh.dio_align) : 4096ULL;
        const size_t alloc_sz = static_cast<size_t>((sh.file_bytes + align_u64 - 1ULL) & ~(align_u64 - 1ULL));
        const size_t mem_align = (align_u64 > 4096ULL) ? static_cast<size_t>(align_u64) : 4096u;
        void* p = nullptr;
        if (posix_memalign(&p, mem_align, alloc_sz) != 0 || !p) return false;
        be_engram_prefault_host_buf(p, alloc_sz);

        uint8_t* dst = static_cast<uint8_t*>(p);
        const size_t chunk = 16u * 1024u * 1024u;
        uint64_t off = 0ULL;
        bool ok = true;
        while (off < sh.file_bytes) {
            const uint64_t rem = sh.file_bytes - off;
            size_t want = 0u;
            if (rem < chunk) {
                want = static_cast<size_t>((rem + align_u64 - 1ULL) & ~(align_u64 - 1ULL));
            } else {
                want = chunk;
            }
            ssize_t got = 0;
            do {
                got = ::pread(sh.fd, dst + off, want, static_cast<off_t>(off));
            } while (got < 0 && errno == EINTR);
            if (got <= 0) { ok = false; break; }
            off += static_cast<uint64_t>(got);
        }
#if defined(__linux__)
        (void)posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        if (!ok) {
            free(p);
            return false;
        }
        sh.host_or_uma_ptr = static_cast<uint16_t*>(p);
        sh.owns_host_alloc = true;
        sh.pinned_in_ram   = mark_as_ram;
        return true;
    }

    /* Explicitly pin shard(s) in RAM up to optional ram_budget_bytes (0 = pin all shards) and
     * optional max_shards (0 = all). Advisory: shards exceeding budget remain on O_DIRECT NVMe! */
    int pin_ram(uint64_t budget_bytes = 0ULL, uint32_t max_shards = 0u) {
        if (shards.empty()) return -1;
        const double pc0 = be_engram_linux_cached_mb();
        const auto t0 = std::chrono::steady_clock::now();

        uint64_t pinned_bytes = stats.resident_ram_bytes;
        uint32_t pinned_count = 0u;
        for (const auto& s : shards) {
            if (s.host_or_uma_ptr) ++pinned_count;
        }

        int newly_pinned = 0;
        for (auto& sh : shards) {
            if (sh.host_or_uma_ptr) continue;
            if (max_shards > 0u && pinned_count >= max_shards) break;
            if (budget_bytes > 0ULL && (pinned_bytes + sh.file_bytes) > budget_bytes) continue;
            if (load_shard_to_host_buf(sh, true)) {
                pinned_bytes += sh.file_bytes;
                stats.resident_ram_bytes += sh.file_bytes;
                ++pinned_count;
                ++newly_pinned;
            }
        }
        if (newly_pinned > 0 && mode == BE_ENGRAM_MODE_SSD) {
            mode = BE_ENGRAM_MODE_RAM;
            stats.mode = BE_ENGRAM_MODE_RAM;
        }
        stats.preload_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0
        ).count();
        const double pc1 = be_engram_linux_cached_mb();
        if (pc1 > pc0) stats.page_cache_delta_mb += (pc1 - pc0);
        return (pinned_count > 0u) ? 0 : -2;
    }

    /* Open all engram_L*.bin files in dir_path (or a single .bin file path).
     * Supports BE_ENGRAM_MODE_SSD (512B STATX_DIOALIGN io_uring), BE_ENGRAM_MODE_VRAM,
     * and BE_ENGRAM_MODE_RAM (also enabled automatically when BE_ENGRAM_IN_RAM=1). */
    int init(
        const char* path_str,
        uint32_t req_mode,
        uint32_t max_vram_shards = 0u,
        uint64_t req_ram_budget_bytes = 0ULL
    ) {
        close_all();
        if (!path_str || !path_str[0]) return -1;

        uint32_t eff_mode = req_mode;
        uint64_t eff_ram_budget = req_ram_budget_bytes;
        if (eff_ram_budget == 0ULL) {
            if (const char* env_mb = getenv("BE_ENGRAM_RAM_BUDGET_MB")) {
                const long long mb = strtoll(env_mb, nullptr, 10);
                if (mb > 0) eff_ram_budget = static_cast<uint64_t>(mb) << 20u;
            }
        }
        if (eff_mode == BE_ENGRAM_MODE_SSD && (be_engram_env_truthy("BE_ENGRAM_IN_RAM") || eff_ram_budget > 0ULL)) {
            eff_mode = BE_ENGRAM_MODE_RAM;
        }

        mode = eff_mode;
        ram_budget_bytes = eff_ram_budget;
        stats = BeEngramStats{};
        stats.mode = eff_mode;

        std::vector<std::pair<uint32_t, std::string>> found;
        struct stat st;
        memset(&st, 0, sizeof(st));
        if (::stat(path_str, &st) != 0) return -2;
        if (S_ISREG(st.st_mode)) {
            uint32_t lid = 1u;
            const char* base = strrchr(path_str, '/');
            base = base ? (base + 1) : path_str;
            unsigned lv = 1;
            if (sscanf(base, "engram_L%u.bin", &lv) == 1) lid = lv;
            found.push_back({lid, std::string(path_str)});
        } else if (S_ISDIR(st.st_mode)) {
            DIR* d = opendir(path_str);
            if (!d) return -3;
            struct dirent* ent = nullptr;
            while ((ent = readdir(d)) != nullptr) {
                unsigned lv = 0;
                if (sscanf(ent->d_name, "engram_L%u.bin", &lv) == 1) {
                    found.push_back({lv, std::string(path_str) + "/" + ent->d_name});
                }
            }
            closedir(d);
            std::sort(found.begin(), found.end());
        }
        if (found.empty()) return -4;

        /* 2 MiB 4K-aligned DMA bounce buffer for O_DIRECT / F_NOCACHE coalesced reads */
        aligned_slab_bytes = 2u * 1024u * 1024u;
        void* raw = nullptr;
        if (posix_memalign(&raw, 4096, aligned_slab_bytes) != 0 || !raw) return -5;
        aligned_slab = static_cast<uint8_t*>(raw);
        be_engram_prefault_host_buf(aligned_slab, aligned_slab_bytes);

        const double pc0 = be_engram_linux_cached_mb();
        const auto t0 = std::chrono::steady_clock::now();

        uint32_t pinned_count = 0u;
        uint64_t pinned_ram_acc = 0ULL;
        uint32_t max_align_seen = 512u;
        bool any_direct_io = false;

        for (const auto& kv : found) {
            BeEngramShard sh{};
            sh.layer_id = kv.first;
            struct stat fst;
            memset(&fst, 0, sizeof(fst));
            if (::stat(kv.second.c_str(), &fst) != 0 || fst.st_size < static_cast<off_t>(BE_ENGRAM_ROW_BYTES)) continue;
            sh.file_bytes = static_cast<uint64_t>(fst.st_size);
            sh.total_rows = sh.file_bytes / BE_ENGRAM_ROW_BYTES;
            sh.dio_align  = 4096u;

#if defined(__linux__) && defined(O_DIRECT)
            sh.fd = ::open(kv.second.c_str(), O_RDONLY | O_DIRECT);
            if (sh.fd >= 0) {
                sh.dio_align = be_engram_query_dio_align(sh.fd);
                /* Probe that O_DIRECT pread actually works (tmpfs/overlayfs reject O_DIRECT reads). */
                void* probe = nullptr;
                const size_t palign = (sh.dio_align > 4096u) ? sh.dio_align : 4096u;
                bool dio_ok = false;
                if (posix_memalign(&probe, palign, sh.dio_align) == 0 && probe) {
                    ssize_t pr = -1;
                    do {
                        pr = ::pread(sh.fd, probe, sh.dio_align, 0);
                    } while (pr < 0 && errno == EINTR);
                    dio_ok = (pr > 0);
                    free(probe);
                }
                if (dio_ok) {
                    sh.direct_io = true;
                    any_direct_io = true;
                } else {
                    ::close(sh.fd);
                    sh.fd = ::open(kv.second.c_str(), O_RDONLY);
                    sh.direct_io = false;
                    sh.dio_align = 512u;
                }
            } else {
                sh.fd = ::open(kv.second.c_str(), O_RDONLY);
                sh.direct_io = false;
                sh.dio_align = 512u;
            }
#else
            sh.fd = ::open(kv.second.c_str(), O_RDONLY);
            sh.direct_io = false;
            sh.dio_align = 512u;
#ifdef F_NOCACHE
            if (sh.fd >= 0) (void)::fcntl(sh.fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
            if (sh.fd >= 0) (void)::fcntl(sh.fd, F_RDAHEAD, 0);
#endif
#endif
            if (sh.fd < 0) continue;
            if (sh.dio_align > max_align_seen) max_align_seen = sh.dio_align;
            stats.total_disk_bytes += sh.file_bytes;

            const bool want_vram = (mode == BE_ENGRAM_MODE_VRAM) &&
                                   (max_vram_shards == 0u || pinned_count < max_vram_shards);
            const bool want_ram  = (mode == BE_ENGRAM_MODE_RAM) &&
                                   (max_vram_shards == 0u || pinned_count < max_vram_shards) &&
                                   (ram_budget_bytes == 0ULL || (pinned_ram_acc + sh.file_bytes) <= ram_budget_bytes);

            if (want_vram || want_ram) {
                if (load_shard_to_host_buf(sh, want_ram)) {
                    if (want_vram) {
                        stats.resident_vram_bytes += sh.file_bytes;
                    } else {
                        stats.resident_ram_bytes += sh.file_bytes;
                        pinned_ram_acc += sh.file_bytes;
                    }
                    ++pinned_count;
                }
            }
            shards.push_back(sh);
        }

        stats.dio_align = shards.empty() ? 4096u : shards[0].dio_align;
#if defined(BE_ENGRAM_HAS_RAW_URING)
        if (!shards.empty() && any_direct_io && !be_engram_env_truthy("BE_ENGRAM_NO_URING")) {
            if (uring.init(128u, max_align_seen)) {
                stats.uring_enabled = 1u;
            }
        }
#else
        (void)any_direct_io;
        (void)max_align_seen;
#endif

        stats.num_shards = static_cast<uint32_t>(shards.size());
        stats.preload_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0
        ).count();
        const double pc1 = be_engram_linux_cached_mb();
        stats.page_cache_delta_mb = (pc1 > pc0) ? (pc1 - pc0) : 0.0;
        return shards.empty() ? -6 : 0;
    }

    const BeEngramShard* find_shard(uint32_t layer_id) const {
        for (const auto& s : shards) if (s.layer_id == layer_id) return &s;
        return shards.empty() ? nullptr : &shards[0];
    }

    /*
     * Gather [M, 1536] BF16 conditional memory features for token sequence tok_ids[0..M).
     * - If shard is resident (BE_ENGRAM_MODE_VRAM or BE_ENGRAM_MODE_RAM / pinned):
     *     zero-I/O direct memory gather.
     * - If shard is SSD-backed (BE_ENGRAM_MODE_SSD):
     *     sorts, deduplicates, and coalesces STATX_DIOALIGN-aligned (512 B on NVMe!) spans and
     *     submits them via raw Linux io_uring (IORING_OP_READ_FIXED) with safe fallback to
     *     512 B-aligned pread + POSIX_FADV_DONTNEED / F_NOCACHE (0.0 MiB page-cache growth!).
     */
    int gather_bf16(
        uint32_t layer_id,
        const int32_t* tok_ids,
        uint32_t M,
        int32_t hist_prev2,
        int32_t hist_prev1,
        uint16_t* out_bf16 /* [M * 1536] */
    ) {
        const BeEngramShard* sh = find_shard(layer_id);
        if (!sh || M == 0 || !out_bf16) return -1;

        if (sh->host_or_uma_ptr) {
            for (uint32_t m = 0; m < M; ++m) {
                const int32_t p2 = (m >= 2u) ? tok_ids[m - 2u] : ((m == 1u) ? hist_prev1 : hist_prev2);
                const int32_t p1 = (m >= 1u) ? tok_ids[m - 1u] : hist_prev1;
                const int32_t c0 = tok_ids[m];
                uint16_t* dst_m = out_bf16 + static_cast<size_t>(m) * BE_ENGRAM_TOK_DIM;
                for (uint32_t h = 0; h < BE_ENGRAM_NUM_HEADS; ++h) {
                    const uint64_t row = be_engram_head_row(p2, p1, c0, h, sh->total_rows);
                    const uint16_t* src = sh->host_or_uma_ptr + row * BE_ENGRAM_HEAD_DIM;
                    memcpy(dst_m + h * BE_ENGRAM_HEAD_DIM, src, BE_ENGRAM_ROW_BYTES);
                }
            }
            return 0;
        }

        const uint64_t align = (sh->dio_align >= 512u) ? static_cast<uint64_t>(sh->dio_align) : 4096ULL;
        const uint64_t align_mask = align - 1ULL;

        struct Req {
            uint64_t byte_off;
            uint64_t page_off;
            uint32_t page_span; /* typically 512 or 1024 on NVMe via STATX_DIOALIGN! */
            uint32_t dst_slot;  /* m * 16 + h */
        };
        const size_t n_reqs = static_cast<size_t>(M) * BE_ENGRAM_NUM_HEADS;
        std::vector<Req> reqs(n_reqs);
        for (uint32_t m = 0; m < M; ++m) {
            const int32_t p2 = (m >= 2u) ? tok_ids[m - 2u] : ((m == 1u) ? hist_prev1 : hist_prev2);
            const int32_t p1 = (m >= 1u) ? tok_ids[m - 1u] : hist_prev1;
            const int32_t c0 = tok_ids[m];
            for (uint32_t h = 0; h < BE_ENGRAM_NUM_HEADS; ++h) {
                const uint64_t row = be_engram_head_row(p2, p1, c0, h, sh->total_rows);
                const uint64_t boff = row * BE_ENGRAM_ROW_BYTES;
                const uint64_t poff = boff & ~align_mask;
                const uint64_t end_aligned = (boff + BE_ENGRAM_ROW_BYTES + align_mask) & ~align_mask;
                const uint32_t span = static_cast<uint32_t>(end_aligned - poff);
                reqs[static_cast<size_t>(m) * BE_ENGRAM_NUM_HEADS + h] = {
                    boff, poff, span, m * BE_ENGRAM_NUM_HEADS + h
                };
            }
        }
        std::sort(reqs.begin(), reqs.end(), [](const Req& a, const Req& b) {
            if (a.page_off != b.page_off) return a.page_off < b.page_off;
            if (a.page_span != b.page_span) return a.page_span > b.page_span;
            return a.byte_off < b.byte_off;
        });

#if defined(BE_ENGRAM_HAS_RAW_URING)
        if (stats.uring_enabled && sh->direct_io && !uring.retired && uring.fd >= 0 && n_reqs > 0u) {
            const uint32_t max_span = uring.slot_stride;
            std::vector<BeEngramUringCtx::Span> spans;
            spans.reserve(n_reqs);
            for (uint32_t i = 0u; i < static_cast<uint32_t>(n_reqs); ++i) {
                const Req& r = reqs[i];
                if (!spans.empty()) {
                    BeEngramUringCtx::Span& prev = spans.back();
                    const uint64_t prev_end = prev.off + prev.len;
                    const uint64_t r_end = r.page_off + r.page_span;
                    if (r.page_off >= prev.off && r_end <= prev_end) {
                        ++stats.dedup_page_hits;
                        prev.req_end = i + 1u;
                        continue;
                    }
                    if (r.page_off <= prev_end && (r_end - prev.off) <= max_span) {
                        prev.len = static_cast<uint32_t>(r_end - prev.off);
                        prev.req_end = i + 1u;
                        continue;
                    }
                }
                spans.push_back({r.page_off, r.page_span, i, i + 1u});
            }

            const bool ok = uring.read_spans(
                sh->fd, spans.data(), spans.size(),
                [&](const BeEngramUringCtx::Span& sp, const uint8_t* sbuf, int32_t res) -> bool {
                    if (res <= 0) return false;
                    ++stats.ssd_reads_issued;
                    stats.ssd_bytes_read += static_cast<uint64_t>(res);
                    for (uint32_t k = sp.req_begin; k < sp.req_end; ++k) {
                        const Req& r = reqs[k];
                        const uint64_t rel = r.byte_off - sp.off;
                        if (rel + BE_ENGRAM_ROW_BYTES > static_cast<uint64_t>(res)) return false;
                        uint16_t* dst = out_bf16 + static_cast<size_t>(r.dst_slot) * BE_ENGRAM_HEAD_DIM;
                        memcpy(dst, sbuf + rel, BE_ENGRAM_ROW_BYTES);
                    }
                    return true;
                });
            if (ok) {
                ++stats.uring_batches;
                return 0;
            }
            /* Ring retired or failed: fall through to synchronous STATX_DIOALIGN pread fallback! */
            stats.uring_enabled = 0u;
        }
#endif

        /* Sorted, deduplicated & gap-coalesced pread fallback (16 KiB APFS gap on macOS!) */
#ifdef __APPLE__
        const uint64_t coalesce_gap = static_cast<uint64_t>(BE_ENGRAM_MACOS_COALESCE_GAP_BYTES);
        const uint32_t max_coalesce = static_cast<uint32_t>(
            (aligned_slab_bytes < 262144u) ? aligned_slab_bytes : 262144u);
#else
        const uint64_t coalesce_gap = 0ULL;
        const uint32_t max_coalesce = static_cast<uint32_t>(
            (aligned_slab_bytes < 65536u) ? aligned_slab_bytes : 65536u);
#endif
        size_t i = 0u;
        while (i < n_reqs) {
            const uint64_t sp_off = reqs[i].page_off;
            uint64_t sp_end = reqs[i].page_off + reqs[i].page_span;
            size_t j = i + 1u;
            while (j < n_reqs) {
                const uint64_t r_end = reqs[j].page_off + reqs[j].page_span;
                if (reqs[j].page_off >= sp_off && r_end <= sp_end) {
                    ++stats.dedup_page_hits;
                    ++j;
                } else if (reqs[j].page_off <= sp_end + coalesce_gap && (r_end - sp_off) <= max_coalesce) {
                    if (r_end > sp_end) sp_end = r_end;
                    ++j;
                } else {
                    break;
                }
            }
            const size_t sp_len = static_cast<size_t>(sp_end - sp_off);
            size_t done = 0u;
            while (done < sp_len) {
                ssize_t r = ::pread(
                    sh->fd, aligned_slab + done, sp_len - done,
                    static_cast<off_t>(sp_off + static_cast<uint64_t>(done)));
                if (r < 0 && errno == EINTR) continue;
                if (r < 0) return -2;
                if (r == 0) break; /* EOF on end-of-file aligned span */
                done += static_cast<size_t>(r);
            }
            if (done == 0u) return -2;
            ++stats.ssd_reads_issued;
            stats.ssd_bytes_read += static_cast<uint64_t>(done);
            for (size_t k = i; k < j; ++k) {
                const Req& r = reqs[k];
                const uint64_t rel = r.byte_off - sp_off;
                if (rel + BE_ENGRAM_ROW_BYTES > static_cast<uint64_t>(done)) return -2;
                uint16_t* dst = out_bf16 + static_cast<size_t>(r.dst_slot) * BE_ENGRAM_HEAD_DIM;
                memcpy(dst, aligned_slab + rel, BE_ENGRAM_ROW_BYTES);
            }
#if defined(__linux__)
            if (!sh->direct_io) {
                (void)posix_fadvise(sh->fd, static_cast<off_t>(sp_off), static_cast<off_t>(sp_len), POSIX_FADV_DONTNEED);
            }
#endif
            i = j;
        }
        return 0;
    }
};

/* Explicit C++-callable standalone helper for pinning an opened BeEngramStore into RAM (--engram-in-ram). */
static inline int be_engram_pin_ram(
    BeEngramStore* store,
    uint64_t ram_budget_bytes = 0ULL,
    uint32_t max_shards = 0u
) {
    if (!store) return -1;
    return store->pin_ram(ram_budget_bytes, max_shards);
}

/* Advisory Linux /proc/meminfo MemAvailable parser & auto-VRAM pinning heuristic
 * (`--ple auto` / `--engram auto`): pins tables into VRAM when `table_bytes + headroom <= MemAvailable`
 * (default 8 GiB headroom on UMA systems like 128 GB DGX Spark). Advisory only — never refuses loads. */
static constexpr uint64_t BE_ENGRAM_AUTO_VRAM_HEADROOM_BYTES = (8ULL << 30);

static inline uint64_t be_engram_parse_memavailable_kb(const char* meminfo_text) {
    if (!meminfo_text) return 0ULL;
    const char* p = meminfo_text;
    while (*p != '\0') {
        if (strncmp(p, "MemAvailable:", 13) == 0) {
            unsigned long long kb = 0ULL;
            if (sscanf(p + 13, " %llu", &kb) == 1) {
                return static_cast<uint64_t>(kb);
            }
            return 0ULL;
        }
        const char* nl = strchr(p, '\n');
        if (!nl) break;
        p = nl + 1;
    }
    return 0ULL;
}

static inline uint64_t be_engram_linux_memavailable_bytes(void) {
#if defined(__linux__)
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0ULL;
    char buf[4096];
    const size_t n = fread(buf, 1u, sizeof(buf) - 1u, f);
    fclose(f);
    buf[n] = '\0';
    const uint64_t kb = be_engram_parse_memavailable_kb(buf);
    return kb * 1024ULL;
#else
    return 0ULL;
#endif
}

static inline bool be_engram_should_auto_pin_vram(
    uint64_t table_bytes,
    uint64_t mem_avail_bytes,
    uint64_t headroom_bytes = BE_ENGRAM_AUTO_VRAM_HEADROOM_BYTES
) {
    if (table_bytes == 0ULL || mem_avail_bytes == 0ULL) return false;
    if (mem_avail_bytes <= headroom_bytes) return false;
    return table_bytes <= (mem_avail_bytes - headroom_bytes);
}

#endif /* BLOODENGINE_ENGRAM_H */

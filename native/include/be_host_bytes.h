/*
 * be_host_bytes.h — Zero-Retention Large Host Buffer (`BeHostBytes` / `be_host_bytes_t`).
 *
 * Strategy:
 *   - Allocations < 1 MiB (`BE_HOST_BYTES_MMAP_THRESHOLD`): standard `malloc` / `free` (fast small-bin).
 *   - Allocations >= 1 MiB: anonymous page-mapped `mmap(MAP_PRIVATE | MAP_ANON)` / `munmap`.
 *
 * Why this matters on macOS 26 / Apple Silicon UMA:
 *   Apple `libmalloc` retains freed >= 1 MiB prefix/checkpoint/staging buffers in
 *   `Malloc Large (empty)` dirty/purgable pools (+2.7 GiB/turn growth across multi-turn
 *   pure-SSD sessions!). Direct `mmap` + `munmap` returns 100% of physical pages to XNU
 *   immediately on `reset()` / destruction -> 0.0 MiB `Malloc Large` retention!
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_HOST_BYTES_H
#define BLOODENGINE_HOST_BYTES_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) || defined(__linux__) || defined(__unix__)
#include <sys/mman.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#define BE_HOST_BYTES_HAS_MMAP 1
#else
#define BE_HOST_BYTES_HAS_MMAP 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define BE_HOST_BYTES_MMAP_THRESHOLD ((size_t)(1ULL << 20)) /* 1 MiB */

typedef struct be_host_bytes {
    uint8_t *ptr;
    size_t   len;
    int      is_mmap;
} be_host_bytes_t;

static inline __attribute__((unused)) void be_host_bytes_init(be_host_bytes_t *b) {
    if (!b) return;
    b->ptr = NULL;
    b->len = 0u;
    b->is_mmap = 0;
}

static inline __attribute__((unused)) void be_host_bytes_free(be_host_bytes_t *b) {
    if (!b) return;
    if (b->ptr) {
#if BE_HOST_BYTES_HAS_MMAP
        if (b->is_mmap) {
            (void)munmap(b->ptr, b->len);
        } else {
            free(b->ptr);
        }
#else
        free(b->ptr);
#endif
    }
    b->ptr = NULL;
    b->len = 0u;
    b->is_mmap = 0;
}

static inline __attribute__((unused)) int be_host_bytes_resize(be_host_bytes_t *b, size_t n) {
    if (!b) return -1;
    if (n == b->len && (n == 0u || b->ptr != NULL)) return 0;
    be_host_bytes_free(b);
    if (n == 0u) return 0;
#if BE_HOST_BYTES_HAS_MMAP
    if (n >= BE_HOST_BYTES_MMAP_THRESHOLD) {
        void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED && p != NULL) {
            b->ptr = (uint8_t *)p;
            b->len = n;
            b->is_mmap = 1;
            return 0;
        }
    }
#endif
    uint8_t *p = (uint8_t *)malloc(n);
    if (!p) return -1;
    b->ptr = p;
    b->len = n;
    b->is_mmap = 0;
    return 0;
}

static inline __attribute__((unused)) uint8_t *be_host_bytes_alloc(size_t n, int *out_is_mmap) {
    if (out_is_mmap) *out_is_mmap = 0;
    if (n == 0u) return NULL;
#if BE_HOST_BYTES_HAS_MMAP
    if (n >= BE_HOST_BYTES_MMAP_THRESHOLD) {
        void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED && p != NULL) {
            if (out_is_mmap) *out_is_mmap = 1;
            return (uint8_t *)p;
        }
    }
#endif
    return (uint8_t *)malloc(n);
}

static inline __attribute__((unused)) void be_host_bytes_release(void *ptr, size_t len, int is_mmap) {
    if (!ptr) return;
#if BE_HOST_BYTES_HAS_MMAP
    if (is_mmap) {
        (void)munmap(ptr, len);
        return;
    }
#else
    (void)len;
    (void)is_mmap;
#endif
    free(ptr);
}

#ifdef __cplusplus
} /* extern "C" */

#ifndef BE_HOST_BYTES_NO_CXX_STRUCT
#ifndef BE_HOST_BYTES_CXX_DEFINED
#define BE_HOST_BYTES_CXX_DEFINED 1

/*
 * C++17 RAII zero-retention large host byte buffer:
 *   - `< 1 MiB`: `malloc` / `free`
 *   - `>= 1 MiB`: `mmap` / `munmap` (instant physical page release on reset/destroy!)
 */
struct BeHostBytes {
    uint8_t *ptr = nullptr;
    size_t   len = 0u;
    bool     is_mmap = false;
    static constexpr size_t kMmapThreshold = BE_HOST_BYTES_MMAP_THRESHOLD;

    BeHostBytes() = default;
    explicit BeHostBytes(size_t n) { resize(n); }
    BeHostBytes(const BeHostBytes &) = delete;
    BeHostBytes &operator=(const BeHostBytes &) = delete;

    BeHostBytes(BeHostBytes &&o) noexcept : ptr(o.ptr), len(o.len), is_mmap(o.is_mmap) {
        o.ptr = nullptr;
        o.len = 0u;
        o.is_mmap = false;
    }

    BeHostBytes &operator=(BeHostBytes &&o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            len = o.len;
            is_mmap = o.is_mmap;
            o.ptr = nullptr;
            o.len = 0u;
            o.is_mmap = false;
        }
        return *this;
    }

    ~BeHostBytes() { reset(); }

    void reset() noexcept {
        if (ptr) {
            be_host_bytes_release(ptr, len, is_mmap ? 1 : 0);
        }
        ptr = nullptr;
        len = 0u;
        is_mmap = false;
    }

    void resize(size_t n) noexcept {
        if (n == len && (n == 0u || ptr != nullptr)) return;
        reset();
        if (n == 0u) return;
        int mapped = 0;
        uint8_t *p = be_host_bytes_alloc(n, &mapped);
        if (p) {
            ptr = p;
            len = n;
            is_mmap = (mapped != 0);
        }
    }

    uint8_t       *data() noexcept { return ptr; }
    const uint8_t *data() const noexcept { return ptr; }
    size_t         size() const noexcept { return len; }
    bool           empty() const noexcept { return len == 0u || ptr == nullptr; }
    bool           uses_mmap() const noexcept { return is_mmap; }
};

#endif /* BE_HOST_BYTES_CXX_DEFINED */
#endif /* BE_HOST_BYTES_NO_CXX_STRUCT */
#endif /* __cplusplus */

#endif /* BLOODENGINE_HOST_BYTES_H */

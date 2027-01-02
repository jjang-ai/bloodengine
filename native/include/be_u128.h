/* The two 128-bit operations the engine needs, for compilers with and without __int128 (MSVC has none). */
#ifndef BLOODENGINE_U128_H
#define BLOODENGINE_U128_H

#include <stdint.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

/* High 64 bits of a * b. */
static inline uint64_t be_mulhi_u64(uint64_t a, uint64_t b) {
#if defined(_MSC_VER)
    return __umulh(a, b);
#else
    return (uint64_t)(((unsigned __int128)a * b) >> 64);
#endif
}

/* Low 64 bits of 2^64 / p, for p > 0. */
static inline uint64_t be_div_2p64_u64(uint64_t p) {
#if defined(_MSC_VER)
    const uint64_t q = UINT64_MAX / p;
    return q + (UINT64_MAX % p == p - 1u ? 1u : 0u);
#else
    return (uint64_t)(((unsigned __int128)1 << 64) / p);
#endif
}

#endif /* BLOODENGINE_U128_H */

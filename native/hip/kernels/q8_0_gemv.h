// BloodEngine HIP backend: Q8_0 GEMV (gfx90a wave64) public header.
// Licensed under the MIT License.
//
// Pure C/C++ header: safe to include from CPU-only host code (no HIP runtime needed).
#ifndef BE_HIP_Q8_0_GEMV_H
#define BE_HIP_Q8_0_GEMV_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#if defined(__HIPCC__) || defined(__HIP__)
#define BE_Q8_HD __host__ __device__
#else
#define BE_Q8_HD
#endif

#define BE_Q8_0_BLOCK_ELEMS 32u
#define BE_Q8_0_BLOCK_BYTES 34u

// GGUF Q8_0 block: fp16 scale followed by 32 signed 8-bit weights (34 bytes, no padding).
#pragma pack(push, 1)
typedef struct be_q8_0_block_t {
    uint16_t d_f16;
    int8_t qs[32];
} be_q8_0_block_t;
#pragma pack(pop)

#ifdef __cplusplus
static_assert(sizeof(be_q8_0_block_t) == 34, "be_q8_0_block_t must be exactly 34 bytes");
#else
_Static_assert(sizeof(be_q8_0_block_t) == 34, "be_q8_0_block_t must be exactly 34 bytes");
#endif

static inline uint32_t be_q8_0_nblocks(uint32_t K) { return (K + 31u) / 32u; }

// Exact IEEE-754 binary16 -> binary64 (normals, subnormals, +-0, +-inf, NaN).
static inline double be_f16_to_f64(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t expo = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;
    double v;
    if (expo == 0u) {
        v = ldexp((double)mant, -24);
    } else if (expo == 31u) {
        v = mant ? (double)NAN : (double)INFINITY;
    } else {
        v = ldexp((double)(mant | 0x400u), (int)expo - 25);
    }
    return sign ? -v : v;
}

// Exact binary16 -> binary32 (every half is representable in float).
static inline float be_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t expo = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (expo == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int e = -1;
            do { mant <<= 1; ++e; } while ((mant & 0x400u) == 0u);
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (expo == 31u) {
        bits = sign | 0x7F800000u | (mant << 13) | (mant ? 0x00400000u : 0u);
    } else {
        bits = sign | ((expo + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

// binary32 -> binary16 with round-to-nearest-even; overflow -> inf, NaN preserved (quiet).
static inline uint16_t be_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    const uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    const uint32_t expo = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (expo == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? (0x200u | (mant >> 13)) : 0u));
    }
    const int e = (int)expo - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return sign;  // rounds to zero (|f| < 2^-25)
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - e);
        uint32_t r = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t)(sign | r);
    }
    uint32_t r = ((uint32_t)e << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;  // carry may promote to inf: correct
    return (uint16_t)(sign | r);
}

// Lossless split of packed Q8_0 rows into SoA: out_qs[row*nb*32 + b*32 + i], out_scales[row*nb + b].
// Total footprint equals the packed form (34 B/block).
static inline void be_q8_0_repack_to_soa(const be_q8_0_block_t* packed, int8_t* out_qs,
                                         uint16_t* out_scales, size_t nrows,
                                         size_t nblocks_per_row) {
    for (size_t r = 0; r < nrows; ++r) {
        for (size_t b = 0; b < nblocks_per_row; ++b) {
            const be_q8_0_block_t* blk = packed + r * nblocks_per_row + b;
            memcpy(out_qs + (r * nblocks_per_row + b) * 32u, blk->qs, 32u);
            out_scales[r * nblocks_per_row + b] = blk->d_f16;
        }
    }
}

#ifdef __cplusplus
extern "C" {
#endif

// y[N] = W[N x K] * x[K]; W rows hold (K+31)/32 Q8_0 blocks. Returns 0 on success.
int32_t be_hip_gemv_q8_0_packed_f32(const be_q8_0_block_t* d_w, const float* d_x, float* d_y,
                                    uint32_t N, uint32_t K, void* hip_stream);
int32_t be_hip_gemv_q8_0_soa_f32(const int8_t* d_qs, const uint16_t* d_scales, const float* d_x,
                                 float* d_y, uint32_t N, uint32_t K, void* hip_stream);

#ifdef __cplusplus
}
#endif

#endif  // BE_HIP_Q8_0_GEMV_H

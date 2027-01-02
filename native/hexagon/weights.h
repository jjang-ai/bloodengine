// Puts quantized weights in the order that matmul_format.h describes.
#pragma once
#include "matmul_format.h"
#include <stdlib.h>
#include <string.h>

// One 8-bit weight, as the NPU works it out from a code and its multiplier.
static inline int be_npu_weight(int code, int multiplier, uint32_t bits) { return ((bits == 4 ? 16 * code : code) * multiplier + 64) >> 7; }

// The smallest shift for which a block's sums fit in 16 bits. `total` is the sum of the block's absolute weights.
static inline uint32_t be_npu_shift(uint32_t total) {
    uint32_t shift = 0;
    while ((uint64_t)total * 128 > (uint64_t)32768 << shift) shift++;
    return shift;
}

// Packs 32 outputs. codes[32][columns] and multipliers[32][columns / 32]; `strip` has be_npu_strip_bytes() bytes.
static inline void be_npu_pack_strip(const int8_t *codes, const int8_t *multipliers, uint32_t columns, uint32_t bits, uint8_t *strip) {
    const uint32_t tiles = columns / BE_NPU_TILE, blocks = be_npu_blocks(columns), block = BE_NPU_TILE * BE_NPU_BLOCK_TILES;
    memset(strip, 0, be_npu_strip_bytes(columns, bits));
    uint8_t *by = strip + blocks * BE_NPU_BLOCK_HEADER, *out = by + (tiles + 3) / 4 * 128;
    for (uint32_t o = 0; o < BE_NPU_TILE; o++) {
        for (uint32_t b = 0; b < blocks; b++) {
            int sum = 0;
            uint32_t total = 0;
            for (uint32_t c = b * block; c < columns && c < (b + 1) * block; c++) {
                const int w = be_npu_weight(codes[o * columns + c], multipliers[o * tiles + c / BE_NPU_TILE], bits);
                sum += w;
                total += (uint32_t)abs(w);
            }
            // The start value rounds, takes the inputs' 128 back out, and adds 32768 so that the high byte isn't negative.
            const uint32_t shift = be_npu_shift(total), start = (32768u << shift) + ((1u << shift) >> 1) - (uint32_t)(128 * sum);
            uint32_t *header = (uint32_t *)(strip + b * BE_NPU_BLOCK_HEADER);
            header[o] = (16 - shift) << 10;
            header[64 + o] = (24 - shift) << 10;
            header[32 + o] = header[96 + o] = start;
        }
        for (uint32_t t = 0; t < tiles; t++) by[t / 4 * 128 + o * 4 + t % 4] = (uint8_t)multipliers[o * tiles + t];
        for (uint32_t c = 0; c < columns; c++) {
            const uint32_t group = c / 4, code = (uint8_t)codes[o * columns + c];
            if (bits == 8) out[group * 128 + o * 4 + c % 4] = (uint8_t)code;
            else out[group / 2 * 128 + o * 4 + c % 4] |= (uint8_t)((code & 15) << (group % 2 * 4));
        }
    }
}

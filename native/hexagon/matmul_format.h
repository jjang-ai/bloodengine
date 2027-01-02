// What the phone-side code and the NPU program agree on for a matrix multiplication.
//
// Inputs are bytes with 128 as zero, and only 1..255 are used. Weights are 4-bit or 8-bit codes in groups of 32 columns; each group
// has a multiplier m (-127..127) per output. The NPU turns them into 8-bit weights w:
//     4-bit codes -8..7:    w = (16 * code * m + 64) >> 7
//     8-bit codes:          w = (code * m + 64) >> 7
// Columns are added up in blocks of 256. Each block gives one 16-bit number per row and output:
//     y[block][row][output] = (sum((input - 128) * w) + half) >> shift,  half = 2^shift / 2
// `shift` is per block and output, as small as it can be without y overflowing.
//
// Weights are stored in strips of 32 outputs. One strip is, in this order:
//     per block:           32 words (16 - shift) << 10, 32 words start value, then the same with (24 - shift) << 10
//     per 4 groups:        32 outputs x 4 multipliers
//     per group:           8 x (32 outputs x 4 columns) codes; 4-bit codes put two of those in one, the first in the low half
#pragma once
#include <stdint.h>

enum { BE_NPU_TILE = 32, BE_NPU_BLOCK_TILES = 8, BE_NPU_BLOCK_HEADER = 512, BE_NPU_MAX_COLUMNS = 8192 };

typedef struct {
    uint32_t rows, columns, outputs; // columns and outputs are multiples of 32; pad with input 128 and weight 0
    uint32_t bits;                   // 4 or 8
} BeNpuMatmul;

// Calls to the NPU program. 0 and 1 are FastRPC's own open and close.
enum { BE_NPU_CALL_START = 2, BE_NPU_CALL_MATMUL = 3 };

enum { BE_NPU_OK = 0, BE_NPU_BAD_CALL = 20, BE_NPU_BAD_SHAPE = 21, BE_NPU_NOT_STARTED = 22, BE_NPU_NO_POWER = 23, BE_NPU_BUSY = 24 };

static inline uint32_t be_npu_blocks(uint32_t columns) {
    const uint32_t size = BE_NPU_TILE * BE_NPU_BLOCK_TILES;
    return (columns + size - 1) / size;
}
static inline uint32_t be_npu_strip_bytes(uint32_t columns, uint32_t bits) {
    const uint32_t tiles = columns / BE_NPU_TILE;
    return be_npu_blocks(columns) * BE_NPU_BLOCK_HEADER + (tiles + 3) / 4 * 128 + tiles * 128 * bits;
}

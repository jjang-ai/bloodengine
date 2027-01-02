// The matrix unit's instructions (HMX), as machine codes: released Clang versions don't know them yet.
//
// Names and encodings are in LLVM's public tables, llvm/lib/Target/Hexagon/HexagonDepInstrInfo.td on main. Each code has its registers
// built in, so the operands are pinned to r0..r3.
#pragma once
#include <stdint.h>

#define HMX_ARG(n, value) register uint32_t r##n __asm__("r" #n) = (uint32_t)(value)

// Clears the sums, then multiplies 64 rows of inputs with the weights of 32 outputs.
//   mxclracc
//   { activation.ub = mxmem(r0,r1):deep:cm; weight.b = mxmem(r2,r3) }
static inline void hmx_multiply(const void *inputs, uint32_t input_range, const void *weights, uint32_t weight_range) {
    HMX_ARG(0, inputs);
    HMX_ARG(1, input_range);
    HMX_ARG(2, weights);
    HMX_ARG(3, weight_range);
    __asm__ volatile(".word 0xa6e0c011\n.word 0x920041e1\n.word 0x9202e3e0\n" ::"r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

// The same for 64 outputs: `weight.b = mxmem(r2,r3):deep`. Groups of both halves alternate in memory.
static inline void hmx_multiply_pair(const void *inputs, uint32_t input_range, const void *weights, uint32_t weight_range) {
    HMX_ARG(0, inputs);
    HMX_ARG(1, input_range);
    HMX_ARG(2, weights);
    HMX_ARG(3, weight_range);
    __asm__ volatile(".word 0xa6e0c011\n.word 0x920041e1\n.word 0x9202e3e8\n" ::"r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

// Turns the sums into bytes, by the shifts and start values in `bias`, and stores them.
//   bias = mxmem2(r0)
//   cvt.ub = acc(r1)
//   mxmem(r2,r3):cm = cvt
static inline void hmx_store_bytes(const void *bias, uint32_t step, void *out) {
    HMX_ARG(0, bias);
    HMX_ARG(1, (1u << 15) | step);
    HMX_ARG(2, out);
    HMX_ARG(3, 0x3Fu << 5); // all 64 rows
    __asm__ volatile(".word 0x9200c3fe\n.word 0xa6e1d710\n.word 0xa6e2c319\n" ::"r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

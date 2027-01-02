// Clang calls these for 32-bit division. They normally come from the toolchain's own library, which Termux doesn't have for the NPU.
#include <stdint.h>

static inline uint32_t divide(uint32_t n, uint32_t d, uint32_t *rest) {
    uint32_t q = 0;
    if (d && n >= d)
        for (int i = __builtin_clz(d) - __builtin_clz(n); i >= 0; i--)
            if (n >= d << i) {
                n -= d << i;
                q |= 1u << i;
            }
    *rest = n;
    return q;
}
uint32_t __hexagon_udivsi3(uint32_t n, uint32_t d) {
    uint32_t rest;
    return divide(n, d, &rest);
}
uint32_t __hexagon_umodsi3(uint32_t n, uint32_t d) {
    uint32_t rest;
    divide(n, d, &rest);
    return rest;
}

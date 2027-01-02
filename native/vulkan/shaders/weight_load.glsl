// Shared weight decoding for linear.comp and embed.comp. Define B_W, B_S, B_B (binding numbers) first.
//
// fmt: 0 = BF16, 1 = F16, 2 = F32, 3 = affine (q * scale + bias, `bits` per weight, groups of `gs`).
//      4 = F8_E4M3: one byte per weight, times one scale per row (a per-tensor scale is copied per row).
// Affine rows are packed little-endian from bit 0 and padded to whole 32-bit words, so 3-, 5- and 6-bit
// weights may straddle two words.
#define FMT_BF16 0u
#define FMT_F16 1u
#define FMT_F32 2u
#define FMT_AFFINE 3u
#define FMT_FP8 4u

layout(set = 0, binding = B_W) readonly buffer InW { uint w_raw[]; };
layout(set = 0, binding = B_S) readonly buffer InS { uint s_raw[]; };
layout(set = 0, binding = B_B) readonly buffer InB { uint b_raw[]; };

float from_half_word(uint fmt, uint word, uint odd) {
    if (fmt == FMT_BF16) return uintBitsToFloat(odd == 0u ? (word << 16u) : (word & 0xFFFF0000u));
    vec2 two = unpackHalf2x16(word);
    return odd == 0u ? two.x : two.y;
}

/* OCP F8_E4M3: 1 sign, 4 exponent bits (bias 7), 3 mantissa bits. No infinity; 0x7F and 0xFF are the only NaNs. */
float e4m3_to_float(uint b) {
    const uint e = (b >> 3u) & 15u, m = b & 7u;
    if (e == 15u && m == 7u) return uintBitsToFloat(0x7FC00000u);
    const float v = e == 0u ? ldexp(float(m), -9) : ldexp(float(8u + m), int(e) - 10);
    return (b & 128u) != 0u ? -v : v;
}

float load_w(uint fmt, uint i) {
    if (fmt == FMT_FP8) return e4m3_to_float((w_raw[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu);
    if (fmt == FMT_F32) return uintBitsToFloat(w_raw[i]);
    return from_half_word(fmt, w_raw[i >> 1u], i & 1u);
}

float load_scale(uint fmt, uint i) {
    if (fmt == FMT_F32) return uintBitsToFloat(s_raw[i]);
    return from_half_word(fmt, s_raw[i >> 1u], i & 1u);
}

float load_bias(uint fmt, uint i) {
    if (fmt == FMT_F32) return uintBitsToFloat(b_raw[i]);
    return from_half_word(fmt, b_raw[i >> 1u], i & 1u);
}

float load_q(uint row_word, uint k, uint bits) {
    uint o = k * bits;
    uint wi = row_word + (o >> 5u);
    uint sh = o & 31u;
    uint v = w_raw[wi] >> sh;
    if (sh + bits > 32u) v |= w_raw[wi + 1u] << (32u - sh);
    return float(v & ((1u << bits) - 1u));
}

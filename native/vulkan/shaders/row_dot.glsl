// dot(x[xb ...], W[n]) for every weight format. Include it after weight_load.glsl, x and the push constants p.
float row_dot(uint n, uint xb) {
    float acc = 0.0;
    if (p.fmt == FMT_AFFINE) {
        uint row = n * p.wpr;
        bool whole = (32u % p.bits) == 0u && ((p.gs * p.bits) & 31u) == 0u;
        uint per_word = 32u / p.bits;
        uint mask = (1u << p.bits) - 1u;
        for (uint g = 0u; g < p.gpr; ++g) {
            uint k0 = g * p.gs;
            float sum_xq = 0.0;
            float sum_x = 0.0;
            if (whole) {
                uint w0 = row + ((k0 * p.bits) >> 5u);
                uint words = (p.gs * p.bits) >> 5u;
                uint k = xb + k0;
                for (uint wi = 0u; wi < words; ++wi) {
                    uint word = w_raw[w0 + wi];
                    for (uint j = 0u; j < per_word; ++j) {
                        float v = x[k++];
                        sum_xq = fma(v, float(word & mask), sum_xq);
                        sum_x += v;
                        word >>= p.bits;
                    }
                }
            } else {
                for (uint j = 0u; j < p.gs; ++j) {
                    float v = x[xb + k0 + j];
                    sum_xq = fma(v, load_q(row, k0 + j, p.bits), sum_xq);
                    sum_x += v;
                }
            }
            uint gi = n * p.gpr + g;
            acc = fma(load_scale(p.sb_fmt, gi), sum_xq, acc);
            acc = fma(load_bias(p.sb_fmt, gi), sum_x, acc);
        }
    } else {
        uint wb = n * p.K;
        for (uint k = 0u; k < p.K; ++k) acc = fma(x[xb + k], load_w(p.fmt, wb + k), acc);
        /* FP8: the weight scale belongs to the row, the input stays in FP32. */
        if (p.fmt == FMT_FP8) acc *= load_scale(p.sb_fmt, n);
    }
    return acc;
}

// Portable VK_KHR_cooperative_matrix prefill GEMM (F16 * F16 + F32 -> F32).
// Tile: BM=64, BN=64, BK=32, 128 threads/workgroup, 14.3 KB SLM.
// sB stored non-transposed [BN x (BK+8)] and loaded as ColumnMajor (W^T) -> contiguous SLM writes.
layout(constant_id = 0) const uint CM_M = 8u;
layout(constant_id = 1) const uint CM_N = 8u;
layout(constant_id = 2) const uint CM_K = 16u;
layout(constant_id = 3) const uint SG_SIZE = 16u;
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer InX { vec4 x4[]; };
layout(set = 0, binding = 1) readonly buffer InW { uvec4 w4[]; };
layout(set = 0, binding = 2) readonly buffer InS { uint s_raw[]; };
layout(set = 0, binding = 3) readonly buffer InB { uint b_raw[]; };
layout(set = 0, binding = 4) writeonly buffer OutY { float y[]; };

layout(push_constant) uniform Params {
    uint M;
    uint N;
    uint K;
    uint fmt;
    uint bits;
    uint gs;
    uint wpr;
    uint gpr;
    uint sb_fmt;
    uint y_stride;
    uint row0;
    uint x_row0;
    float y_scale;
} p;

const uint BM = 64u;
const uint BN = 64u;
const uint BK = 32u;
const uint SM_A_STRIDE = 40u; // BK + 8
const uint SM_B_STRIDE = 40u; // BK + 8 (non-transposed W[n, k] -> ColumnMajor B[k, n])

shared float16_t sA[BM * SM_A_STRIDE]; // 5,120 B
shared float16_t sB[BN * SM_B_STRIDE]; // 5,120 B
shared float     sC_tail[32u * 32u];   // 4,096 B (Total: 14,336 B)

float half_word(uint word, uint i) {
    if (p.sb_fmt == 0u) return uintBitsToFloat((i & 1u) == 0u ? word << 16u : word & 0xFFFF0000u);
    if (p.sb_fmt == 1u) { vec2 two = unpackHalf2x16(word); return (i & 1u) == 0u ? two.x : two.y; }
    return uintBitsToFloat(word);
}

void main() {
    uint m0  = gl_WorkGroupID.y * BM;
    uint n0  = gl_WorkGroupID.x * BN;
    uint lid = gl_LocalInvocationID.x;

    const uint NUM_SG  = 128u / SG_SIZE;
    const uint SG_M    = NUM_SG >> 1u;
    const uint SUB_M   = BM / SG_M;
    const uint SUB_N   = BN >> 1u;
    const uint TILES_M = SUB_M / CM_M;
    const uint TILES_N = SUB_N / CM_N;

    uint sg    = gl_SubgroupID;
    uint sg_m  = sg >> 1u;
    uint sg_n  = sg & 1u;
    uint m_sub = sg_m * SUB_M;
    uint n_sub = sg_n * SUB_N;

    coopmat<float, gl_ScopeSubgroup, CM_M, CM_N, gl_MatrixUseAccumulator> acc[TILES_M][TILES_N];
    for (uint im = 0u; im < TILES_M; ++im) {
        for (uint jn = 0u; jn < TILES_N; ++jn) {
            acc[im][jn] = coopmat<float, gl_ScopeSubgroup, CM_M, CM_N, gl_MatrixUseAccumulator>(0.0);
        }
    }

    uint k4 = p.K >> 2u;
    uint w4_stride = p.wpr >> 2u;
    uint bf_stride = p.K >> 3u;

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        // 1. Vectorized load of X tile [64 x 32] -> sA (contiguous)
        uint k0_4 = k0 >> 2u;
        for (uint i = 0u; i < 4u; ++i) {
            uint vidx = lid + i * 128u;
            uint lm = vidx >> 3u;
            uint lk4 = vidx & 7u;
            uint gm = m0 + lm;
            vec4 xv = (gm < p.M) ? x4[(p.x_row0 + gm) * k4 + k0_4 + lk4] : vec4(0.0);
            xv = clamp(xv, vec4(-65504.0), vec4(65504.0));
            uint base = lm * SM_A_STRIDE + (lk4 << 2u);
            sA[base + 0u] = float16_t(xv.x);
            sA[base + 1u] = float16_t(xv.y);
            sA[base + 2u] = float16_t(xv.z);
            sA[base + 3u] = float16_t(xv.w);
        }

        // 2. Vectorized load & dequant of W tile [64 x 32] -> non-transposed sB (contiguous SLM writes!)
        if (p.fmt == 0u) {
            uint k0_8 = k0 >> 3u;
            for (uint i = 0u; i < 2u; ++i) {
                uint vidx = lid + i * 128u;
                uint ln = vidx >> 2u;
                uint lk8 = vidx & 3u;
                uint gn = n0 + ln;
                uint base = ln * SM_B_STRIDE + (lk8 << 3u);
                if (gn < p.N) {
                    uvec4 q = w4[gn * bf_stride + k0_8 + lk8];
                    vec4 lo = clamp(uintBitsToFloat(q << 16u), -65504.0, 65504.0);
                    vec4 hi = clamp(uintBitsToFloat(q & 0xFFFF0000u), -65504.0, 65504.0);
                    sB[base + 0u] = float16_t(lo.x); sB[base + 1u] = float16_t(hi.x);
                    sB[base + 2u] = float16_t(lo.y); sB[base + 3u] = float16_t(hi.y);
                    sB[base + 4u] = float16_t(lo.z); sB[base + 5u] = float16_t(hi.z);
                    sB[base + 6u] = float16_t(lo.w); sB[base + 7u] = float16_t(hi.w);
                } else {
                    for (uint d = 0u; d < 8u; ++d) sB[base + d] = float16_t(0.0);
                }
            }
        } else if (p.fmt == 1u) {
            uint k0_8 = k0 >> 3u;
            for (uint i = 0u; i < 2u; ++i) {
                uint vidx = lid + i * 128u;
                uint ln = vidx >> 2u;
                uint lk8 = vidx & 3u;
                uint gn = n0 + ln;
                uint base = ln * SM_B_STRIDE + (lk8 << 3u);
                if (gn < p.N) {
                    uvec4 q = w4[gn * bf_stride + k0_8 + lk8];
                    vec2 a0 = unpackHalf2x16(q.x), a1 = unpackHalf2x16(q.y);
                    vec2 a2 = unpackHalf2x16(q.z), a3 = unpackHalf2x16(q.w);
                    sB[base + 0u] = float16_t(a0.x); sB[base + 1u] = float16_t(a0.y);
                    sB[base + 2u] = float16_t(a1.x); sB[base + 3u] = float16_t(a1.y);
                    sB[base + 4u] = float16_t(a2.x); sB[base + 5u] = float16_t(a2.y);
                    sB[base + 6u] = float16_t(a3.x); sB[base + 7u] = float16_t(a3.y);
                } else {
                    for (uint d = 0u; d < 8u; ++d) sB[base + d] = float16_t(0.0);
                }
            }
        } else if (p.bits == 4u) {
            // 4-bit affine: 1 thread per row (lid < 64) reads 1 uvec4 ONCE (no duplicate global load!)
            if (lid < 64u) {
                uint ln = lid;
                uint gn = n0 + ln;
                uint base = ln * SM_B_STRIDE;
                if (gn < p.N) {
                    uvec4 q = w4[gn * w4_stride + (k0 >> 5u)];
                    uint gi = gn * p.gpr + (k0 / p.gs);
                    uint wi = p.sb_fmt == 2u ? gi : gi >> 1u;
                    float sc = half_word(s_raw[wi], gi);
                    float bi = half_word(b_raw[wi], gi);
                    for (uint wj = 0u; wj < 4u; ++wj) {
                        uint t = q[wj];
                        uint bo = base + (wj << 3u);
                        for (uint j = 0u; j < 8u; ++j) {
                            sB[bo + j] = float16_t(fma(float((t >> (j * 4u)) & 15u), sc, bi));
                        }
                    }
                } else {
                    for (uint j = 0u; j < 32u; ++j) sB[base + j] = float16_t(0.0);
                }
            }
        } else if (p.bits == 6u) {
            uint ln = lid >> 1u;
            uint half_id = lid & 1u;
            uint gn = n0 + ln;
            uint lk = half_id << 4u;
            uint base = ln * SM_B_STRIDE + lk;
            if (gn < p.N) {
                uint blk64 = k0 >> 6u;
                uint sub32 = (k0 >> 5u) & 1u;
                uint ch = sub32 * 2u + half_id;
                uint base4 = gn * w4_stride + 3u * blk64;
                uint u0, u1, u2;
                if (ch == 0u) {
                    uvec4 a = w4[base4]; u0 = a.x; u1 = a.y; u2 = a.z;
                } else if (ch == 1u) {
                    uvec4 a = w4[base4], b = w4[base4 + 1u]; u0 = a.w; u1 = b.x; u2 = b.y;
                } else if (ch == 2u) {
                    uvec4 b = w4[base4 + 1u], c = w4[base4 + 2u]; u0 = b.z; u1 = b.w; u2 = c.x;
                } else {
                    uvec4 c = w4[base4 + 2u]; u0 = c.y; u1 = c.z; u2 = c.w;
                }
                uint gi = gn * p.gpr + ((k0 + lk) / p.gs);
                uint wi = p.sb_fmt == 2u ? gi : gi >> 1u;
                float sc = half_word(s_raw[wi], gi);
                float bi = half_word(b_raw[wi], gi);
                sB[base +  0u] = float16_t(fma(float(u0 & 63u), sc, bi));
                sB[base +  1u] = float16_t(fma(float((u0 >>  6u) & 63u), sc, bi));
                sB[base +  2u] = float16_t(fma(float((u0 >> 12u) & 63u), sc, bi));
                sB[base +  3u] = float16_t(fma(float((u0 >> 18u) & 63u), sc, bi));
                sB[base +  4u] = float16_t(fma(float((u0 >> 24u) & 63u), sc, bi));
                sB[base +  5u] = float16_t(fma(float(((u0 >> 30u) | (u1 << 2u)) & 63u), sc, bi));
                sB[base +  6u] = float16_t(fma(float((u1 >>  4u) & 63u), sc, bi));
                sB[base +  7u] = float16_t(fma(float((u1 >> 10u) & 63u), sc, bi));
                sB[base +  8u] = float16_t(fma(float((u1 >> 16u) & 63u), sc, bi));
                sB[base +  9u] = float16_t(fma(float((u1 >> 22u) & 63u), sc, bi));
                sB[base + 10u] = float16_t(fma(float(((u1 >> 28u) | (u2 << 4u)) & 63u), sc, bi));
                sB[base + 11u] = float16_t(fma(float((u2 >>  2u) & 63u), sc, bi));
                sB[base + 12u] = float16_t(fma(float((u2 >>  8u) & 63u), sc, bi));
                sB[base + 13u] = float16_t(fma(float((u2 >> 14u) & 63u), sc, bi));
                sB[base + 14u] = float16_t(fma(float((u2 >> 20u) & 63u), sc, bi));
                sB[base + 15u] = float16_t(fma(float((u2 >> 26u) & 63u), sc, bi));
            } else {
                for (uint j = 0u; j < 16u; ++j) sB[base + j] = float16_t(0.0);
            }
        } else {
            uint ln = lid >> 1u;
            uint half_id = lid & 1u;
            uint gn = n0 + ln;
            uint lk = half_id << 4u;
            uint base = ln * SM_B_STRIDE + lk;
            if (gn < p.N) {
                uvec4 q = w4[gn * w4_stride + (k0 >> 4u) + half_id];
                uint gi = gn * p.gpr + ((k0 + lk) / p.gs);
                uint wi = p.sb_fmt == 2u ? gi : gi >> 1u;
                float sc = half_word(s_raw[wi], gi);
                float bi = half_word(b_raw[wi], gi);
                for (uint j = 0u; j < 4u; ++j) {
                    uint t = q[j];
                    sB[base + 4u * j + 0u] = float16_t(fma(float(t & 255u), sc, bi));
                    sB[base + 4u * j + 1u] = float16_t(fma(float((t >> 8u) & 255u), sc, bi));
                    sB[base + 4u * j + 2u] = float16_t(fma(float((t >> 16u) & 255u), sc, bi));
                    sB[base + 4u * j + 3u] = float16_t(fma(float((t >> 24u) & 255u), sc, bi));
                }
            } else {
                for (uint j = 0u; j < 16u; ++j) sB[base + j] = float16_t(0.0);
            }
        }

        barrier();

        // 3. Hardware XMX / Tensor-Core multiply-accumulate (ColumnMajor B = W^T!)
        for (uint kk = 0u; kk < BK; kk += CM_K) {
            coopmat<float16_t, gl_ScopeSubgroup, CM_M, CM_K, gl_MatrixUseA> matA[TILES_M];
            for (uint im = 0u; im < TILES_M; ++im) {
                coopMatLoad(matA[im], sA, (m_sub + im * CM_M) * SM_A_STRIDE + kk, SM_A_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            }
            for (uint jn = 0u; jn < TILES_N; ++jn) {
                coopmat<float16_t, gl_ScopeSubgroup, CM_K, CM_N, gl_MatrixUseB> matB;
                coopMatLoad(matB, sB, (n_sub + jn * CM_N) * SM_B_STRIDE + kk, SM_B_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);
                for (uint im = 0u; im < TILES_M; ++im) {
                    acc[im][jn] = coopMatMulAdd(matA[im], matB, acc[im][jn]);
                }
            }
        }

        barrier();
    }

    if (m0 + BM <= p.M && n0 + BN <= p.N && p.y_scale == 1.0 && (p.y_stride & 3u) == 0u && (p.row0 & 3u) == 0u) {
        for (uint im = 0u; im < TILES_M; ++im) {
            for (uint jn = 0u; jn < TILES_N; ++jn) {
                uint gm = m0 + m_sub + im * CM_M;
                uint gn = n0 + n_sub + jn * CM_N;
                coopMatStore(acc[im][jn], y, gm * p.y_stride + p.row0 + gn, p.y_stride, gl_CooperativeMatrixLayoutRowMajor);
            }
        }
    } else {
        for (uint s = 0u; s < NUM_SG; ++s) {
            if (sg == s) {
                for (uint im = 0u; im < TILES_M; ++im) {
                    for (uint jn = 0u; jn < TILES_N; ++jn) {
                        coopMatStore(acc[im][jn], sC_tail, (im * CM_M) * SUB_N + (jn * CM_N), SUB_N, gl_CooperativeMatrixLayoutRowMajor);
                    }
                }
            }
            barrier();
            uint sm_base = (s >> 1u) * SUB_M;
            uint sn_base = (s & 1u) * SUB_N;
            uint count = SUB_M * SUB_N;
            for (uint idx = lid; idx < count; idx += 128u) {
                uint lm = idx / SUB_N;
                uint ln = idx % SUB_N;
                uint gm = m0 + sm_base + lm;
                uint gn = n0 + sn_base + ln;
                if (gm < p.M && gn < p.N) {
                    y[gm * p.y_stride + p.row0 + gn] = sC_tail[idx] * p.y_scale;
                }
            }
            barrier();
        }
    }
}

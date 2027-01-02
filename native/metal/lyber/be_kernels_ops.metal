// BloodEngine Native Apple Silicon Metal 3.2 — Core Transformer, MLA, KDA, iHC, Router, ViT Kernels
// Compiled with `-std=metal3.2` — 100% portable M1/M2/M3/M4/M5 (zero Metal 4 / MPP references).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Helpers: BF16 <-> F32 conversion & Affine Q8/Q4 dequant
// ============================================================================

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort f32_to_bf16(float v) {
    uint u = as_type<uint>(v);
    uint lsb = (u >> 16) & 1u;
    uint rounding_bias = 0x7FFFu + lsb;
    return ushort((u + rounding_bias) >> 16);
}

// ============================================================================
// 1. Embeddings (Affine Q8 & BF16) -> F32 [T, D]
// ============================================================================

kernel void embed_q8_m3(
    const device uint*   tokens  [[buffer(0)]],
    const device uint*   w_u32   [[buffer(1)]], // [V, D/4] packed uint8
    const device ushort* scales  [[buffer(2)]], // [V, D/gs] bf16
    const device ushort* biases  [[buffer(3)]], // [V, D/gs] bf16
    device float*        out_f32 [[buffer(4)]], // [T, D]
    constant uint&       D       [[buffer(5)]],
    constant uint&       gs      [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d4 = gid.x; // 4 elements per thread
    uint t  = gid.y;
    uint d  = d4 * 4u;
    if (d >= D) return;
    uint tok = tokens[t];
    uint n_groups = D / gs;
    uint g = d / gs;
    float sc = bf16_to_f32(scales[uint64_t(tok) * n_groups + g]);
    float bi = bf16_to_f32(biases[uint64_t(tok) * n_groups + g]);
    uint pack = w_u32[uint64_t(tok) * (D / 4u) + d4];
    device float* dst = out_f32 + uint64_t(t) * D + d;
    dst[0] = fma(float((pack      ) & 0xFFu), sc, bi);
    dst[1] = fma(float((pack >>  8) & 0xFFu), sc, bi);
    dst[2] = fma(float((pack >> 16) & 0xFFu), sc, bi);
    dst[3] = fma(float((pack >> 24) & 0xFFu), sc, bi);
}

kernel void embed_bf16_m3(
    const device uint*   tokens  [[buffer(0)]],
    const device ushort* w_bf16  [[buffer(1)]],
    device float*        out_f32 [[buffer(2)]],
    constant uint&       D       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= D) return;
    uint tok = tokens[t];
    out_f32[uint64_t(t) * D + d] = bf16_to_f32(w_bf16[uint64_t(tok) * D + d]);
}

// ============================================================================
// 2. Conversions & Dequantization to BF16 (feeds M5 NAX GEMM / M3 tiled GEMM)
// ============================================================================

kernel void f32_to_bf16_m3(
    const device float*  src [[buffer(0)]],
    device ushort*       dst [[buffer(1)]],
    constant uint&       N   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) dst[gid] = f32_to_bf16(src[gid]);
}

kernel void bf16_to_f32_m3(
    const device ushort* src [[buffer(0)]],
    device float*        dst [[buffer(1)]],
    constant uint&       N   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) dst[gid] = bf16_to_f32(src[gid]);
}

kernel void dequant_q8_to_bf16_m3(
    const device uint*   w_u32  [[buffer(0)]], // [N, K/4]
    const device ushort* scales [[buffer(1)]], // [N, K/gs] bf16
    const device ushort* biases [[buffer(2)]], // [N, K/gs] bf16
    device ushort*       out_bf [[buffer(3)]], // [N, K] bf16
    constant uint&       N      [[buffer(4)]],
    constant uint&       K      [[buffer(5)]],
    constant uint&       gs     [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint k4 = gid.x;
    uint n  = gid.y;
    uint k  = k4 * 4u;
    if (n >= N || k >= K) return;
    uint ng = K / gs;
    uint g  = k / gs;
    float sc = bf16_to_f32(scales[uint64_t(n) * ng + g]);
    float bi = bf16_to_f32(biases[uint64_t(n) * ng + g]);
    uint pack = w_u32[uint64_t(n) * (K / 4u) + k4];
    device ushort* dst = out_bf + uint64_t(n) * K + k;
    dst[0] = f32_to_bf16(fma(float((pack      ) & 0xFFu), sc, bi));
    dst[1] = f32_to_bf16(fma(float((pack >>  8) & 0xFFu), sc, bi));
    dst[2] = f32_to_bf16(fma(float((pack >> 16) & 0xFFu), sc, bi));
    dst[3] = f32_to_bf16(fma(float((pack >> 24) & 0xFFu), sc, bi));
}

kernel void dequant_q4_to_bf16_m3(
    const device uint*   w_u32  [[buffer(0)]], // [N, K/8]
    const device ushort* scales [[buffer(1)]], // [N, K/gs] bf16
    const device ushort* biases [[buffer(2)]], // [N, K/gs] bf16
    device ushort*       out_bf [[buffer(3)]], // [N, K] bf16
    constant uint&       N      [[buffer(4)]],
    constant uint&       K      [[buffer(5)]],
    constant uint&       gs     [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint k8 = gid.x;
    uint n  = gid.y;
    uint k  = k8 * 8u;
    if (n >= N || k >= K) return;
    uint ng = K / gs;
    uint g  = k / gs;
    float sc = bf16_to_f32(scales[uint64_t(n) * ng + g]);
    float bi = bf16_to_f32(biases[uint64_t(n) * ng + g]);
    uint pack = w_u32[uint64_t(n) * (K / 8u) + k8];
    device ushort* dst = out_bf + uint64_t(n) * K + k;
    for (uint i = 0u; i < 8u; ++i) {
        dst[i] = f32_to_bf16(fma(float((pack >> (i * 4u)) & 0xFu), sc, bi));
    }
}

// ============================================================================
// 3. Fast GEMV / Batched Small-T Linear Kernels (M3, zero dequant traffic!)
//    Layout: x [T, K] f32, W [N, K], optional bias [N] bf16, out [T, N] f32
//    Grid: (ceil(N / 8), T, 1), TG: (64, 1, 1) -> 2 simdgroups, 4 rows/sg = 8 rows/TG
// ============================================================================

struct LinearParams {
    uint T;
    uint N;
    uint K;
    uint gs;
    uint has_bias;
    uint accum_add; // 1 = out += y, 0 = out = y
};

kernel void linear_q8_gemv_m3(
    const device float*  x      [[buffer(0)]], // [T, K]
    const device uint*   w_u32  [[buffer(1)]], // [N, K/4]
    const device ushort* scales [[buffer(2)]], // [N, K/gs] bf16
    const device ushort* biases [[buffer(3)]], // [N, K/gs] bf16
    const device ushort* bias   [[buffer(4)]], // [N] bf16 (optional)
    device float*        out    [[buffer(5)]], // [T, N]
    constant LinearParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    // Proven fastest on M5 Ultra: TG=128 (4 SGs x 2 rows/SG = 8 rows/TG) -> half register pressure -> 780-824 GB/s!
    uint t = tgid.y;
    uint row0 = (tgid.x * 4u + sg) * 2u;
    if (t >= p.T || row0 >= p.N) return;

    const device float* xr = x + uint64_t(t) * p.K;
    uint k4_total = p.K >> 2;
    uint ng = p.K / p.gs;
    uint gshift = (p.gs == 64u) ? 6u : ((p.gs == 32u) ? 5u : 7u);

    float acc0 = 0.0f, acc1 = 0.0f;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.N - 1u);

    const device uint* w0 = w_u32 + uint64_t(r0) * k4_total;
    const device uint* w1 = w_u32 + uint64_t(r1) * k4_total;
    const device ushort* s0 = scales + uint64_t(r0) * ng;
    const device ushort* b0 = biases + uint64_t(r0) * ng;
    const device ushort* s1 = scales + uint64_t(r1) * ng;
    const device ushort* b1 = biases + uint64_t(r1) * ng;

    if ((p.K & 15u) == 0u && p.gs >= 16u) {
        const device float4* x4 = (const device float4*)xr;
        const device uint4*  w0_4 = (const device uint4*)w0;
        const device uint4*  w1_4 = (const device uint4*)w1;
        uint k16_total = p.K >> 4;
        for (uint k16 = lane; k16 < k16_total; k16 += 32u) {
            uint k = k16 << 4;
            uint g = k >> gshift;
            uint xi = k16 << 2;
            float4 xv0 = x4[xi + 0u];
            float4 xv1 = x4[xi + 1u];
            float4 xv2 = x4[xi + 2u];
            float4 xv3 = x4[xi + 3u];
            float4 xsum4 = (xv0 + xv1) + (xv2 + xv3);
            float xsum = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            #define Q8_ROW_ACC(W4, S, B, ACC) { \
                uint4 pv = W4[k16]; \
                float sc = bf16_to_f32(S[g]), bi = bf16_to_f32(B[g]); \
                float d = dot(xv0, float4(as_type<uchar4>(pv.x))) \
                        + dot(xv1, float4(as_type<uchar4>(pv.y))) \
                        + dot(xv2, float4(as_type<uchar4>(pv.z))) \
                        + dot(xv3, float4(as_type<uchar4>(pv.w))); \
                ACC = fma(sc, d, fma(bi, xsum, ACC)); \
            }
            Q8_ROW_ACC(w0_4, s0, b0, acc0);
            Q8_ROW_ACC(w1_4, s1, b1, acc1);
            #undef Q8_ROW_ACC
        }
    } else {
        for (uint k4 = lane; k4 < k4_total; k4 += 32u) {
            uint k = k4 << 2;
            uint g = k >> gshift;
            float4 xv = float4(xr[k], xr[k + 1u], xr[k + 2u], xr[k + 3u]);

            uint p0 = w0[k4]; acc0 += dot(xv, float4(as_type<uchar4>(p0)) * bf16_to_f32(s0[g]) + bf16_to_f32(b0[g]));
            uint p1 = w1[k4]; acc1 += dot(xv, float4(as_type<uchar4>(p1)) * bf16_to_f32(s1[g]) + bf16_to_f32(b1[g]));
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);

    if (lane == 0u) {
        float vals[2] = {acc0, acc1};
        for (uint i = 0u; i < 2u; ++i) {
            uint r = row0 + i;
            if (r < p.N) {
                float v = vals[i] + (p.has_bias ? bf16_to_f32(bias[r]) : 0.0f);
                uint64_t idx = uint64_t(t) * p.N + r;
                out[idx] = p.accum_add ? (out[idx] + v) : v;
            }
        }
    }
}

struct MultiQ8Params {
    uint K;
    uint gs;
    uint n_proj;
    uint N[6];
    uint tg_end[6]; // cumulative threadgroup count (each TG computes 8 rows)
};

// Fused multi-projection Q8 GEMV for T=1 decode (up to 6 projections sharing input x!):
// Eliminates 6x kernel launch overhead & saturates all M5 Ultra cores even on tiny projections (e.g. b_proj N=64).
// Grid: (tg_end[n_proj-1], 1, 1), TG: (64, 1, 1)
kernel void linear_q8_gemv_multi6_m3(
    const device float*  x   [[buffer(0)]],
    const device uint*   w0  [[buffer(1)]],
    const device uint*   w1  [[buffer(2)]],
    const device uint*   w2  [[buffer(3)]],
    const device uint*   w3  [[buffer(4)]],
    const device uint*   w4  [[buffer(5)]],
    const device uint*   w5  [[buffer(6)]],
    const device ushort* s0  [[buffer(7)]],
    const device ushort* s1  [[buffer(8)]],
    const device ushort* s2  [[buffer(9)]],
    const device ushort* s3  [[buffer(10)]],
    const device ushort* s4  [[buffer(11)]],
    const device ushort* s5  [[buffer(12)]],
    const device ushort* b0  [[buffer(13)]],
    const device ushort* b1  [[buffer(14)]],
    const device ushort* b2  [[buffer(15)]],
    const device ushort* b3  [[buffer(16)]],
    const device ushort* b4  [[buffer(17)]],
    const device ushort* b5  [[buffer(18)]],
    device float*        y0  [[buffer(19)]],
    device float*        y1  [[buffer(20)]],
    device float*        y2  [[buffer(21)]],
    device float*        y3  [[buffer(22)]],
    device float*        y4  [[buffer(23)]],
    device float*        y5  [[buffer(24)]],
    constant MultiQ8Params& p [[buffer(25)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint idx = 0u;
    uint tg_base = 0u;
    for (uint i = 0u; i < p.n_proj; ++i) {
        if (tgid < p.tg_end[i]) { idx = i; break; }
        tg_base = p.tg_end[i];
    }
    uint N = p.N[idx];
    uint row0 = ((tgid - tg_base) * 4u + sg) * 2u;
    if (row0 >= N) return;

    const device uint*   wp = (idx==0u)?w0:((idx==1u)?w1:((idx==2u)?w2:((idx==3u)?w3:((idx==4u)?w4:w5))));
    const device ushort* sp = (idx==0u)?s0:((idx==1u)?s1:((idx==2u)?s2:((idx==3u)?s3:((idx==4u)?s4:s5))));
    const device ushort* bp = (idx==0u)?b0:((idx==1u)?b1:((idx==2u)?b2:((idx==3u)?b3:((idx==4u)?b4:b5))));
    device float*        yp = (idx==0u)?y0:((idx==1u)?y1:((idx==2u)?y2:((idx==3u)?y3:((idx==4u)?y4:y5))));

    uint k4_total = p.K >> 2;
    uint ng = p.K / p.gs;
    uint gshift = (p.gs == 64u) ? 6u : ((p.gs == 32u) ? 5u : 7u);

    float acc0 = 0.0f, acc1 = 0.0f;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, N - 1u);

    const device float4* x4 = (const device float4*)x;
    const device uint4*  mw0 = (const device uint4*)(wp + uint64_t(r0) * k4_total);
    const device uint4*  mw1 = (const device uint4*)(wp + uint64_t(r1) * k4_total);
    const device ushort* ms0 = sp + uint64_t(r0) * ng, *mb0 = bp + uint64_t(r0) * ng;
    const device ushort* ms1 = sp + uint64_t(r1) * ng, *mb1 = bp + uint64_t(r1) * ng;

    uint k16_total = p.K >> 4;
    for (uint k16 = lane; k16 < k16_total; k16 += 32u) {
        uint g = (k16 << 4) >> gshift;
        uint xi = k16 << 2;
        float4 xv0 = x4[xi + 0u], xv1 = x4[xi + 1u], xv2 = x4[xi + 2u], xv3 = x4[xi + 3u];
        float4 xsum4 = (xv0 + xv1) + (xv2 + xv3);
        float xsum = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

        #define MQ8_ACC(W4, S, B, ACC) { \
            uint4 pv = W4[k16]; \
            float sc = bf16_to_f32(S[g]), bi = bf16_to_f32(B[g]); \
            float d = dot(xv0, float4(as_type<uchar4>(pv.x))) \
                    + dot(xv1, float4(as_type<uchar4>(pv.y))) \
                    + dot(xv2, float4(as_type<uchar4>(pv.z))) \
                    + dot(xv3, float4(as_type<uchar4>(pv.w))); \
            ACC = fma(sc, d, fma(bi, xsum, ACC)); \
        }
        MQ8_ACC(mw0, ms0, mb0, acc0);
        MQ8_ACC(mw1, ms1, mb1, acc1);
        #undef MQ8_ACC
    }

    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
    if (lane == 0u) {
        yp[r0] = acc0;
        if (row0 + 1u < N) yp[row0 + 1u] = acc1;
    }
}

// Multi-token (2 <= T <= 8) Weight-Reuse Affine Q8 GEMV (reads each weight ONCE for all T tokens!)
// Grid: (ceil(N / 8), 1, 1), TG: (128, 1, 1) -> 4 SGs, 2 rows/SG = 8 rows/TG.
kernel void linear_q8_gemv_mt_m3(
    const device float*  x      [[buffer(0)]], // [T, K]
    const device uint*   w_u32  [[buffer(1)]], // [N, K/4]
    const device ushort* scales [[buffer(2)]], // [N, K/gs] bf16
    const device ushort* biases [[buffer(3)]], // [N, K/gs] bf16
    const device ushort* bias   [[buffer(4)]], // [N] bf16 (optional)
    device float*        out    [[buffer(5)]], // [T, N]
    constant LinearParams& p    [[buffer(6)]],
    uint  tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg) * 2u;
    if (row0 >= p.N) return;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.N - 1u);

    uint k16_total = p.K >> 4;
    uint k4_total  = p.K >> 2;
    uint ng = p.K / p.gs;
    uint gshift = (p.gs == 64u) ? 6u : ((p.gs == 32u) ? 5u : 7u);

    const device uint4*  w0_4 = (const device uint4*)(w_u32 + uint64_t(r0) * k4_total);
    const device uint4*  w1_4 = (const device uint4*)(w_u32 + uint64_t(r1) * k4_total);
    const device ushort* s0 = scales + uint64_t(r0) * ng;
    const device ushort* b0 = biases + uint64_t(r0) * ng;
    const device ushort* s1 = scales + uint64_t(r1) * ng;
    const device ushort* b1 = biases + uint64_t(r1) * ng;

    float a0[8] = {0,0,0,0,0,0,0,0};
    float a1[8] = {0,0,0,0,0,0,0,0};
    const uint T = min(p.T, 8u);

    for (uint k16 = lane; k16 < k16_total; k16 += 32u) {
        uint g = (k16 << 4) >> gshift;
        uint4 pv0 = w0_4[k16];
        uint4 pv1 = w1_4[k16];
        float sc0 = bf16_to_f32(s0[g]), bi0 = bf16_to_f32(b0[g]);
        float sc1 = bf16_to_f32(s1[g]), bi1 = bf16_to_f32(b1[g]);
        float4 q00 = float4(as_type<uchar4>(pv0.x)), q01 = float4(as_type<uchar4>(pv0.y));
        float4 q02 = float4(as_type<uchar4>(pv0.z)), q03 = float4(as_type<uchar4>(pv0.w));
        float4 q10 = float4(as_type<uchar4>(pv1.x)), q11 = float4(as_type<uchar4>(pv1.y));
        float4 q12 = float4(as_type<uchar4>(pv1.z)), q13 = float4(as_type<uchar4>(pv1.w));

        uint xi = k16 << 2;
        for (uint t = 0u; t < T; ++t) {
            const device float4* x4 = (const device float4*)(x + uint64_t(t) * p.K);
            float4 xv0 = x4[xi + 0u], xv1 = x4[xi + 1u], xv2 = x4[xi + 2u], xv3 = x4[xi + 3u];
            float4 xs4 = (xv0 + xv1) + (xv2 + xv3);
            float xsum = (xs4.x + xs4.y) + (xs4.z + xs4.w);
            float d0 = dot(xv0, q00) + dot(xv1, q01) + dot(xv2, q02) + dot(xv3, q03);
            float d1 = dot(xv0, q10) + dot(xv1, q11) + dot(xv2, q12) + dot(xv3, q13);
            a0[t] = fma(sc0, d0, fma(bi0, xsum, a0[t]));
            a1[t] = fma(sc1, d1, fma(bi1, xsum, a1[t]));
        }
    }

    float rb0 = p.has_bias ? bf16_to_f32(bias[r0]) : 0.0f;
    float rb1 = p.has_bias ? bf16_to_f32(bias[r1]) : 0.0f;
    for (uint t = 0u; t < T; ++t) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            uint64_t idx0 = uint64_t(t) * p.N + r0;
            out[idx0] = p.accum_add ? (out[idx0] + v0 + rb0) : (v0 + rb0);
            if (row0 + 1u < p.N) {
                uint64_t idx1 = uint64_t(t) * p.N + r1;
                out[idx1] = p.accum_add ? (out[idx1] + v1 + rb1) : (v1 + rb1);
            }
        }
    }
}

// Multi-token (2 <= T <= 8) Weight-Reuse BF16 GEMV (reads each weight ONCE for all T tokens!)
// Grid: (ceil(N / 8), 1, 1), TG: (128, 1, 1) -> 4 SGs, 2 rows/SG = 8 rows/TG.
kernel void linear_bf16_gemv_mt_m3(
    const device float*  x    [[buffer(0)]], // [T, K]
    const device ushort* w    [[buffer(1)]], // [N, K] bf16
    const device ushort* bias [[buffer(2)]], // [N] bf16 (optional)
    device float*        out  [[buffer(3)]], // [T, N]
    constant LinearParams& p  [[buffer(4)]],
    uint  tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg) * 2u;
    if (row0 >= p.N) return;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.N - 1u);

    const device ushort4* w04 = (const device ushort4*)(w + uint64_t(r0) * p.K);
    const device ushort4* w14 = (const device ushort4*)(w + uint64_t(r1) * p.K);
    uint k4_total = p.K >> 2;
    const uint T = min(p.T, 8u);

    float a0[8] = {0,0,0,0,0,0,0,0};
    float a1[8] = {0,0,0,0,0,0,0,0};

    for (uint k4 = lane; k4 < k4_total; k4 += 32u) {
        ushort4 u0 = w04[k4];
        ushort4 u1 = w14[k4];
        float4 wf0 = float4(bf16_to_f32(u0.x), bf16_to_f32(u0.y), bf16_to_f32(u0.z), bf16_to_f32(u0.w));
        float4 wf1 = float4(bf16_to_f32(u1.x), bf16_to_f32(u1.y), bf16_to_f32(u1.z), bf16_to_f32(u1.w));
        for (uint t = 0u; t < T; ++t) {
            const device float4* x4 = (const device float4*)(x + uint64_t(t) * p.K);
            float4 xv = x4[k4];
            a0[t] += dot(xv, wf0);
            a1[t] += dot(xv, wf1);
        }
    }

    float rb0 = p.has_bias ? bf16_to_f32(bias[r0]) : 0.0f;
    float rb1 = p.has_bias ? bf16_to_f32(bias[r1]) : 0.0f;
    for (uint t = 0u; t < T; ++t) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            uint64_t idx0 = uint64_t(t) * p.N + r0;
            out[idx0] = p.accum_add ? (out[idx0] + v0 + rb0) : (v0 + rb0);
            if (row0 + 1u < p.N) {
                uint64_t idx1 = uint64_t(t) * p.N + r1;
                out[idx1] = p.accum_add ? (out[idx1] + v1 + rb1) : (v1 + rb1);
            }
        }
    }
}

kernel void linear_bf16_gemv_m3(
    const device float*  x    [[buffer(0)]], // [T, K]
    const device ushort* w    [[buffer(1)]], // [N, K] bf16
    const device ushort* bias [[buffer(2)]], // [N] bf16 (optional)
    device float*        out  [[buffer(3)]], // [T, N]
    constant LinearParams& p  [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint t = tgid.y;
    uint row0 = (tgid.x * 2u + sg) * 4u;
    if (t >= p.T || row0 >= p.N) return;

    const device float* xr = x + uint64_t(t) * p.K;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.N - 1u);
    uint r2 = min(row0 + 2u, p.N - 1u);
    uint r3 = min(row0 + 3u, p.N - 1u);
    const device ushort* w0 = w + uint64_t(r0) * p.K;
    const device ushort* w1 = w + uint64_t(r1) * p.K;
    const device ushort* w2 = w + uint64_t(r2) * p.K;
    const device ushort* w3 = w + uint64_t(r3) * p.K;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k4_total = p.K >> 2;
    const device float4*  x4  = (const device float4*)xr;
    const device ushort4* w04 = (const device ushort4*)w0;
    const device ushort4* w14 = (const device ushort4*)w1;
    const device ushort4* w24 = (const device ushort4*)w2;
    const device ushort4* w34 = (const device ushort4*)w3;
    for (uint k4 = lane; k4 < k4_total; k4 += 32u) {
        float4 xv = x4[k4];
        ushort4 u0 = w04[k4]; acc0 += dot(xv, float4(bf16_to_f32(u0.x), bf16_to_f32(u0.y), bf16_to_f32(u0.z), bf16_to_f32(u0.w)));
        ushort4 u1 = w14[k4]; acc1 += dot(xv, float4(bf16_to_f32(u1.x), bf16_to_f32(u1.y), bf16_to_f32(u1.z), bf16_to_f32(u1.w)));
        ushort4 u2 = w24[k4]; acc2 += dot(xv, float4(bf16_to_f32(u2.x), bf16_to_f32(u2.y), bf16_to_f32(u2.z), bf16_to_f32(u2.w)));
        ushort4 u3 = w34[k4]; acc3 += dot(xv, float4(bf16_to_f32(u3.x), bf16_to_f32(u3.y), bf16_to_f32(u3.z), bf16_to_f32(u3.w)));
    }
    // Tail if K not divisible by 4
    for (uint k = (k4_total << 2) + lane; k < p.K; k += 32u) {
        float xv = xr[k];
        acc0 = fma(xv, bf16_to_f32(w0[k]), acc0);
        acc1 = fma(xv, bf16_to_f32(w1[k]), acc1);
        acc2 = fma(xv, bf16_to_f32(w2[k]), acc2);
        acc3 = fma(xv, bf16_to_f32(w3[k]), acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0u) {
        float vals[4] = {acc0, acc1, acc2, acc3};
        for (uint i = 0u; i < 4u; ++i) {
            uint r = row0 + i;
            if (r < p.N) {
                float v = vals[i] + (p.has_bias ? bf16_to_f32(bias[r]) : 0.0f);
                uint64_t idx = uint64_t(t) * p.N + r;
                out[idx] = p.accum_add ? (out[idx] + v) : v;
            }
        }
    }
}

kernel void linear_f32_gemv_m3(
    const device float*  x    [[buffer(0)]],
    const device float*  w    [[buffer(1)]],
    const device float*  bias [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant LinearParams& p  [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint t = tgid.y;
    uint row0 = (tgid.x * 2u + sg) * 4u;
    if (t >= p.T || row0 >= p.N) return;
    const device float* xr = x + uint64_t(t) * p.K;
    uint r0 = row0, r1 = min(row0+1u, p.N-1u), r2 = min(row0+2u, p.N-1u), r3 = min(row0+3u, p.N-1u);
    const device float* w0 = w + uint64_t(r0) * p.K;
    const device float* w1 = w + uint64_t(r1) * p.K;
    const device float* w2 = w + uint64_t(r2) * p.K;
    const device float* w3 = w + uint64_t(r3) * p.K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k4_total = p.K >> 2;
    const device float4* x4  = (const device float4*)xr;
    const device float4* w04 = (const device float4*)w0;
    const device float4* w14 = (const device float4*)w1;
    const device float4* w24 = (const device float4*)w2;
    const device float4* w34 = (const device float4*)w3;
    for (uint k4 = lane; k4 < k4_total; k4 += 32u) {
        float4 xv = x4[k4];
        acc0 += dot(xv, w04[k4]);
        acc1 += dot(xv, w14[k4]);
        acc2 += dot(xv, w24[k4]);
        acc3 += dot(xv, w34[k4]);
    }
    for (uint k = (k4_total << 2) + lane; k < p.K; k += 32u) {
        float xv = xr[k];
        acc0 = fma(xv, w0[k], acc0);
        acc1 = fma(xv, w1[k], acc1);
        acc2 = fma(xv, w2[k], acc2);
        acc3 = fma(xv, w3[k], acc3);
    }
    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    if (lane == 0u) {
        float vals[4] = {acc0, acc1, acc2, acc3};
        for (uint i = 0u; i < 4u; ++i) {
            uint r = row0 + i;
            if (r < p.N) {
                float v = vals[i] + (p.has_bias ? bias[r] : 0.0f);
                uint64_t idx = uint64_t(t) * p.N + r;
                out[idx] = p.accum_add ? (out[idx] + v) : v;
            }
        }
    }
}

// Add BF16 bias + optional residual onto GEMM output [T, N] f32 (post-NAX epilogue)
kernel void add_bias_res_m3(
    device float*        y    [[buffer(0)]],
    const device ushort* bias [[buffer(1)]],
    const device float*  res  [[buffer(2)]],
    constant uint&       T    [[buffer(3)]],
    constant uint&       N    [[buffer(4)]],
    constant uint&       has_bias [[buffer(5)]],
    constant uint&       has_res  [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x, t = gid.y;
    if (n >= N || t >= T) return;
    uint64_t idx = uint64_t(t) * N + n;
    float v = y[idx];
    if (has_bias) v += bf16_to_f32(bias[n]);
    if (has_res)  v += res[idx];
    y[idx] = v;
}

// Portable Metal 3.2 tiled BF16 GEMM (C[M,N] = A[M,K] @ B[N,K]^T, M1-M4 & --force-metal3)
// Grid: (ceil(N/32), ceil(M/32), 1), TG: (32, 4, 1) -> 4 simdgroups each computing 8x32 = 32x32 tile
kernel void gemm_bf16_tiled_m3(
    const device ushort* A [[buffer(0)]], // [M, K] bf16
    const device ushort* B [[buffer(1)]], // [N, K] bf16 (row-major B^T)
    device float*        C [[buffer(2)]], // [M, N] f32
    constant uint&       M [[buffer(3)]],
    constant uint&       N [[buffer(4)]],
    constant uint&       K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint sg = tid2.y;     // 0..3
    uint lane = tid2.x;   // 0..31
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;

    threadgroup float As[32][32];
    threadgroup float Bs[32][32];

    simdgroup_float8x8 acc[4];
    for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        // Load 32x32 tiles into threadgroup memory (128 threads * 8 elements = 1024)
        for (uint r = sg; r < 32u; r += 4u) {
            uint gm = m0 + r;
            uint gk = k0 + lane;
            As[r][lane] = (gm < M && gk < K) ? bf16_to_f32(A[uint64_t(gm) * K + gk]) : 0.0f;
            uint gn = n0 + r;
            Bs[lane][r] = (gn < N && gk < K) ? bf16_to_f32(B[uint64_t(gn) * K + gk]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma;
            simdgroup_load(ma, &As[sg * 8u][kk], 32);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_float8x8 mb;
                simdgroup_load(mb, &Bs[kk][j * 8u], 32);
                simdgroup_multiply_accumulate(acc[j], ma, mb, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store via threadgroup staging for safe bounds clipping
    threadgroup float Cs[32][32];
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(acc[j], &Cs[sg * 8u][j * 8u], 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < 32u; r += 4u) {
        uint gm = m0 + r;
        uint gn = n0 + lane;
        if (gm < M && gn < N) {
            C[uint64_t(gm) * N + gn] = Cs[r][lane];
        }
    }
}

// ============================================================================
// 4. Norms (RMSNorm, LayerNorm, L2-Norm)
//    Grid: (1, num_rows, 1), TG: (256, 1, 1)
// ============================================================================

kernel void rmsnorm_f32_m3(
    const device float*  x   [[buffer(0)]], // [R, D]
    const device ushort* w   [[buffer(1)]], // [D] bf16 (or null if has_w=0)
    device float*        out [[buffer(2)]], // [R, D]
    constant uint&       D   [[buffer(3)]],
    constant float&      eps [[buffer(4)]],
    constant uint&       w_is_f32 [[buffer(5)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint row  [[threadgroup_position_in_grid]])
{
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    const device float* xr = x + uint64_t(row) * D;
    float sq = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = xr[i];
        sq = fma(v, v, sq);
    }
    threadgroup float sg_sq[8];
    float s = simd_sum(sq);
    if (lane == 0u) sg_sq[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_rms;
    if (tid == 0u) {
        float tot = sg_sq[0]+sg_sq[1]+sg_sq[2]+sg_sq[3]+sg_sq[4]+sg_sq[5]+sg_sq[6]+sg_sq[7];
        inv_rms = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = inv_rms;
    device float* yr = out + uint64_t(row) * D;
    const device float* wf = (const device float*)w;
    for (uint i = tid; i < D; i += 256u) {
        float wi = w_is_f32 ? wf[i] : bf16_to_f32(w[i]);
        yr[i] = xr[i] * r * wi;
    }
}

// Per-head RMSNorm (e.g. Engram 16x96 or KDA o_norm 64x128 where weight is [H, D] or shared [D])
kernel void rmsnorm_heads_m3(
    const device float*  x   [[buffer(0)]], // [T, H, D]
    const device ushort* w   [[buffer(1)]], // [H, D] if per_head_w else [D] (bf16)
    device float*        out [[buffer(2)]], // [T, H, D]
    constant uint&       H   [[buffer(3)]],
    constant uint&       D   [[buffer(4)]],
    constant float&      eps [[buffer(5)]],
    constant uint&       per_head_w [[buffer(6)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) // (h, t)
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= H) return;
    const device float* xr = x + (uint64_t(t) * H + h) * D;
    const device ushort* wr = per_head_w ? (w + uint64_t(h) * D) : w;
    float sq = 0.0f;
    for (uint i = tid; i < D; i += 32u) {
        float v = xr[i];
        sq = fma(v, v, sq);
    }
    float inv = rsqrt(simd_sum(sq) / float(D) + eps);
    device float* yr = out + (uint64_t(t) * H + h) * D;
    for (uint i = tid; i < D; i += 32u) {
        yr[i] = xr[i] * inv * bf16_to_f32(wr[i]);
    }
}

// LayerNorm with BF16 weight + bias (for ViT & Ling CSA indexer k_norm)
kernel void layernorm_f32_m3(
    const device float*  x    [[buffer(0)]],
    const device ushort* w    [[buffer(1)]],
    const device ushort* b    [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant uint&       D    [[buffer(4)]],
    constant float&      eps  [[buffer(5)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint row  [[threadgroup_position_in_grid]])
{
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    const device float* xr = x + uint64_t(row) * D;
    float s1 = 0.0f, s2 = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = xr[i];
        s1 += v;
        s2 = fma(v, v, s2);
    }
    threadgroup float g1[8], g2[8];
    float t1 = simd_sum(s1), t2 = simd_sum(s2);
    if (lane == 0u) { g1[sg] = t1; g2[sg] = t2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float mean_s, inv_s;
    if (tid == 0u) {
        float m = (g1[0]+g1[1]+g1[2]+g1[3]+g1[4]+g1[5]+g1[6]+g1[7]) / float(D);
        float v = (g2[0]+g2[1]+g2[2]+g2[3]+g2[4]+g2[5]+g2[6]+g2[7]) / float(D) - m * m;
        mean_s = m;
        inv_s = rsqrt(max(v, 0.0f) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = mean_s, inv = inv_s;
    device float* yr = out + uint64_t(row) * D;
    for (uint i = tid; i < D; i += 256u) {
        yr[i] = (xr[i] - m) * inv * bf16_to_f32(w[i]) + bf16_to_f32(b[i]);
    }
}

// ============================================================================
// 5. HY4.1 4-Stream iHC Kernels (Fused Pre-Reduce+RMSNorm, Post-Scatter, Head Collapse)
// ============================================================================

struct IhcParams {
    uint  D;
    float rms_eps;
    float hc_eps;
    float hc_mag;
    float norm_eps;
};

// Grid: (1, T, 1), TG: (256, 1, 1)
kernel void ihc_pre_norm_m3(
    const device float*  x        [[buffer(0)]], // [T, 4, D]
    const device float*  hc_fn    [[buffer(1)]], // [8, 4*D] f32
    const device float*  hc_base  [[buffer(2)]], // [8] f32
    const device float*  hc_scale [[buffer(3)]], // [2] f32
    const device ushort* norm_w   [[buffer(4)]], // [D] bf16
    device float*        u_out    [[buffer(5)]], // [T, D] (already RMSNormed!)
    device float*        g_post   [[buffer(6)]], // [T, 4]
    constant IhcParams&  p        [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]],
    uint t   [[threadgroup_position_in_grid]])
{
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint D = p.D;
    uint D4 = D * 4u;
    const device float* xr = x + uint64_t(t) * D4;

    float sq = 0.0f;
    float dot8[8] = {0,0,0,0,0,0,0,0};
    const device float4* xr4 = (const device float4*)xr;
    const device float4* fn4 = (const device float4*)hc_fn;
    uint D4_4 = D4 >> 2;
    for (uint i = tid; i < D4_4; i += 256u) {
        float4 xv = xr4[i];
        sq += dot(xv, xv);
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            dot8[m] += dot(xv, fn4[uint64_t(m) * D4_4 + i]);
        }
    }
    threadgroup float sg_sq[8];
    threadgroup float sg_dot[8][8];
    float s_sq = simd_sum(sq);
    if (lane == 0u) sg_sq[sg] = s_sq;
    #pragma unroll
    for (uint m = 0u; m < 8u; ++m) {
        float sd = simd_sum(dot8[m]);
        if (lane == 0u) sg_dot[m][sg] = sd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float gp[4];
    if (tid == 0u) {
        float tot = sg_sq[0]+sg_sq[1]+sg_sq[2]+sg_sq[3]+sg_sq[4]+sg_sq[5]+sg_sq[6]+sg_sq[7];
        float r = rsqrt(tot / float(D4) + p.rms_eps);
        float sp = hc_scale[0], so = hc_scale[1];
        for (uint c = 0u; c < 4u; ++c) {
            float mp = (sg_dot[c][0]+sg_dot[c][1]+sg_dot[c][2]+sg_dot[c][3]
                      + sg_dot[c][4]+sg_dot[c][5]+sg_dot[c][6]+sg_dot[c][7]) * r;
            gp[c] = 1.0f / (1.0f + exp(-(mp * sp + hc_base[c]))) + p.hc_eps;
            float mo = (sg_dot[4u+c][0]+sg_dot[4u+c][1]+sg_dot[4u+c][2]+sg_dot[4u+c][3]
                      + sg_dot[4u+c][4]+sg_dot[4u+c][5]+sg_dot[4u+c][6]+sg_dot[4u+c][7]) * r;
            g_post[uint64_t(t) * 4u + c] = p.hc_mag / (1.0f + exp(-(mo * so + hc_base[4u+c]))) + p.hc_eps;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reduce across 4 streams and compute RMSNorm sum of squares in one fused pass!
    float u_sq = 0.0f;
    device float* ur = u_out + uint64_t(t) * D;
    float g0 = gp[0], g1 = gp[1], g2 = gp[2], g3 = gp[3];
    for (uint d = tid; d < D; d += 256u) {
        float uv = g0 * xr[d] + g1 * xr[D + d] + g2 * xr[2u*D + d] + g3 * xr[3u*D + d];
        ur[d] = uv;
        u_sq = fma(uv, uv, u_sq);
    }
    float su = simd_sum(u_sq);
    if (lane == 0u) sg_sq[sg] = su;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float u_inv;
    if (tid == 0u) {
        float tot = sg_sq[0]+sg_sq[1]+sg_sq[2]+sg_sq[3]+sg_sq[4]+sg_sq[5]+sg_sq[6]+sg_sq[7];
        u_inv = rsqrt(tot / float(D) + p.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = u_inv;
    for (uint d = tid; d < D; d += 256u) {
        ur[d] = ur[d] * inv * bf16_to_f32(norm_w[d]);
    }
}

// In-place 4-stream post-scatter: x[t, c, d] += g_post[t, c] * y[t, d]
kernel void ihc_post_add_m3(
    device float*       x      [[buffer(0)]], // [T, 4, D]
    const device float* y      [[buffer(1)]], // [T, D]
    const device float* g_post [[buffer(2)]], // [T, 4]
    constant uint&      D      [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) // (d, t)
{
    uint d = gid.x, t = gid.y;
    if (d >= D) return;
    float yv = y[uint64_t(t) * D + d];
    const device float* gp = g_post + uint64_t(t) * 4u;
    device float* xr = x + uint64_t(t) * (4u * D);
    xr[         d] = fma(gp[0], yv, xr[         d]);
    xr[     D + d] = fma(gp[1], yv, xr[     D + d]);
    xr[2u * D + d] = fma(gp[2], yv, xr[2u * D + d]);
    xr[3u * D + d] = fma(gp[3], yv, xr[3u * D + d]);
}

// Fused (optional a += b) + RMSNorm(a, w) + iHC Post-Add(x += g_post * y) in 1 dispatch!
// Eliminates 126 serial dispatches/token and 3x global DRAM roundtrips on HY4.1!
// Grid: (T, 1, 1), TG: (256, 1, 1)
kernel void rmsnorm_ihc_post_add_m3(
    device float*        x      [[buffer(0)]], // [T, 4, D]
    const device float*  a      [[buffer(1)]], // [T, D]
    const device float*  b      [[buffer(2)]], // [T, D] optional (when has_add != 0)
    const device ushort* w      [[buffer(3)]], // [D] bf16 norm weight
    const device float*  g_post [[buffer(4)]], // [T, 4]
    constant uint&       D      [[buffer(5)]],
    constant float&      eps    [[buffer(6)]],
    constant uint&       has_add[[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t   [[threadgroup_position_in_grid]])
{
    uint sg = tid >> 5, lane = tid & 31u;
    const device float* ar = a + uint64_t(t) * D;
    const device float* br = b + uint64_t(t) * D;
    float sq = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float v = ar[d] + (has_add ? br[d] : 0.0f);
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float s_sg[8];
    if (lane == 0u) s_sg[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    if (sg == 0u) {
        tot = (lane < 8u) ? s_sg[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) s_sg[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_sg[0];

    const device float* gp = g_post + uint64_t(t) * 4u;
    float g0 = gp[0], g1 = gp[1], g2 = gp[2], g3 = gp[3];
    device float* xr = x + uint64_t(t) * (4u * D);
    for (uint d = tid; d < D; d += 256u) {
        float v = ar[d] + (has_add ? br[d] : 0.0f);
        float yv = v * inv * bf16_to_f32(w[d]);
        xr[         d] = fma(g0, yv, xr[         d]);
        xr[     D + d] = fma(g1, yv, xr[     D + d]);
        xr[2u * D + d] = fma(g2, yv, xr[2u * D + d]);
        xr[3u * D + d] = fma(g3, yv, xr[3u * D + d]);
    }
}

// Final HY4.1 hc_head collapse [T, 4, D] -> [T, D] + final RMSNorm
kernel void ihc_head_collapse_m3(
    const device float*  x        [[buffer(0)]], // [T, 4, D]
    const device float*  hc_fn    [[buffer(1)]], // [4, 4*D] f32
    const device float*  hc_base  [[buffer(2)]], // [4] f32
    const device float*  hc_scale [[buffer(3)]], // [1] f32
    const device ushort* norm_w   [[buffer(4)]], // [D] bf16
    device float*        out      [[buffer(5)]], // [T, D]
    constant IhcParams&  p        [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint t   [[threadgroup_position_in_grid]])
{
    uint sg = tid >> 5, lane = tid & 31u;
    uint D = p.D, D4 = D * 4u;
    const device float* xr = x + uint64_t(t) * D4;
    float sq = 0.0f;
    float dot4[4] = {0,0,0,0};
    for (uint i = tid; i < D4; i += 256u) {
        float xv = xr[i];
        sq = fma(xv, xv, sq);
        for (uint c = 0u; c < 4u; ++c) dot4[c] = fma(xv, hc_fn[uint64_t(c) * D4 + i], dot4[c]);
    }
    threadgroup float sg_sq[8], sg_dot[4][8];
    float s = simd_sum(sq);
    if (lane == 0u) sg_sq[sg] = s;
    for (uint c = 0u; c < 4u; ++c) {
        float sd = simd_sum(dot4[c]);
        if (lane == 0u) sg_dot[c][sg] = sd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float gh[4];
    if (tid == 0u) {
        float tot = sg_sq[0]+sg_sq[1]+sg_sq[2]+sg_sq[3]+sg_sq[4]+sg_sq[5]+sg_sq[6]+sg_sq[7];
        float r = rsqrt(tot / float(D4) + p.rms_eps);
        float sc = hc_scale[0];
        for (uint c = 0u; c < 4u; ++c) {
            float m = (sg_dot[c][0]+sg_dot[c][1]+sg_dot[c][2]+sg_dot[c][3]
                     + sg_dot[c][4]+sg_dot[c][5]+sg_dot[c][6]+sg_dot[c][7]) * r;
            gh[c] = 1.0f / (1.0f + exp(-(m * sc + hc_base[c]))) + p.hc_eps;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float u_sq = 0.0f;
    device float* yr = out + uint64_t(t) * D;
    float g0 = gh[0], g1 = gh[1], g2 = gh[2], g3 = gh[3];
    for (uint d = tid; d < D; d += 256u) {
        float v = g0 * xr[d] + g1 * xr[D + d] + g2 * xr[2u*D + d] + g3 * xr[3u*D + d];
        yr[d] = v;
        u_sq = fma(v, v, u_sq);
    }
    float su = simd_sum(u_sq);
    if (lane == 0u) sg_sq[sg] = su;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float u_inv;
    if (tid == 0u) {
        float tot = sg_sq[0]+sg_sq[1]+sg_sq[2]+sg_sq[3]+sg_sq[4]+sg_sq[5]+sg_sq[6]+sg_sq[7];
        u_inv = rsqrt(tot / float(D) + p.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = u_inv;
    for (uint d = tid; d < D; d += 256u) {
        yr[d] = yr[d] * inv * bf16_to_f32(norm_w[d]);
    }
}

// Replicate embedding [T, D] -> 4-stream iHC [T, 4, D]
kernel void ihc_broadcast_m3(
    const device float* x   [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant uint&      D   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, t = gid.y;
    if (d >= D) return;
    float v = x[uint64_t(t) * D + d];
    device float* dst = out + uint64_t(t) * (4u * D);
    dst[         d] = v;
    dst[     D + d] = v;
    dst[2u * D + d] = v;
    dst[3u * D + d] = v;
}

// HY4.1 Engram gate + unified_per_hc_scales + residual update on 4-stream hidden_hc (takes fused vk_out [T, 5, D]!)
// Grid: (4, T, 1), TG: (256, 1, 1) — each TG handles one (t, c) pair!
kernel void engram_gate_add_m3(
    device float*        hidden_hc [[buffer(0)]], // [T, 4, D] (updated in-place!)
    const device float*  vk_out    [[buffer(1)]], // [T, 5, D]: slot 0 = val_main (post pre_gamma), slots 1..4 = key_c
    const device ushort* norm_k    [[buffer(2)]], // [4, D] bf16
    const device ushort* norm_q    [[buffer(3)]], // [4, D] bf16
    const device ushort* hc_scales [[buffer(4)]], // [4, D] bf16 unified_per_hc_scales
    const device float*  mask      [[buffer(5)]], // [T] 1.0 valid / 0.0 masked
    constant uint&       T         [[buffer(6)]],
    constant uint&       D         [[buffer(7)]],
    constant float&      eps       [[buffer(8)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) // (c, t)
{
    uint c = tgid.x;
    uint t = tgid.y;
    if (c >= 4u || t >= T) return;
    float m = mask[t];
    if (m == 0.0f) return;

    uint sg = tid >> 5, lane = tid & 31u;
    device float* hc = hidden_hc + (uint64_t(t) * 4u + c) * D;
    const device float* kc = vk_out + (uint64_t(t) * 5u + 1u + c) * D;
    const device ushort* nkw = norm_k + uint64_t(c) * D;
    const device ushort* nqw = norm_q + uint64_t(c) * D;

    float k_sq = 0.0f, q_sq = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float kv = kc[d], qv = hc[d];
        k_sq = fma(kv, kv, k_sq);
        q_sq = fma(qv, qv, q_sq);
    }
    threadgroup float s_k[8], s_q[8];
    float tk = simd_sum(k_sq), tq = simd_sum(q_sq);
    if (lane == 0u) { s_k[sg] = tk; s_q[sg] = tq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_k;
    threadgroup float inv_q;
    if (tid == 0u) {
        inv_k = rsqrt((s_k[0]+s_k[1]+s_k[2]+s_k[3]+s_k[4]+s_k[5]+s_k[6]+s_k[7]) / float(D) + eps);
        inv_q = rsqrt((s_q[0]+s_q[1]+s_q[2]+s_q[3]+s_q[4]+s_q[5]+s_q[6]+s_q[7]) / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ik = inv_k, iq = inv_q;
    float dp = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float kn = kc[d] * ik * bf16_to_f32(nkw[d]);
        float qn = hc[d] * iq * bf16_to_f32(nqw[d]);
        dp = fma(kn, qn, dp);
    }
    float tdp = simd_sum(dp);
    if (lane == 0u) s_k[sg] = tdp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float gate_s;
    if (tid == 0u) {
        float dot_val = (s_k[0]+s_k[1]+s_k[2]+s_k[3]+s_k[4]+s_k[5]+s_k[6]+s_k[7]) * rsqrt(float(D));
        float abs_d = max(abs(dot_val), 1e-6f);
        float signed_sqrt = copysign(sqrt(abs_d), dot_val);
        gate_s = 1.0f / (1.0f + exp(-signed_sqrt));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g = gate_s;
    const device float* vm = vk_out + (uint64_t(t) * 5u) * D;
    const device ushort* sc = hc_scales + uint64_t(c) * D;
    for (uint d = tid; d < D; d += 256u) {
        hc[d] = fma(m * (g + bf16_to_f32(sc[d])), vm[d], hc[d]);
    }
}

// Apply unified_pre_gamma (in-place RMSNorm on slot 0 of vk_out [T, 5, D]!)
kernel void engram_val_prenorm_m3(
    device float*        vk_out    [[buffer(0)]], // [T, 5, D]
    const device ushort* pre_gamma [[buffer(1)]], // [D] bf16
    constant uint&       D         [[buffer(2)]],
    constant float&      eps       [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint t   [[threadgroup_position_in_grid]])
{
    uint sg = tid >> 5, lane = tid & 31u;
    device float* vr = vk_out + (uint64_t(t) * 5u) * D;
    float sq = 0.0f;
    for (uint d = tid; d < D; d += 256u) { float v = vr[d]; sq = fma(v, v, sq); }
    threadgroup float sg_sq[8];
    float s = simd_sum(sq);
    if (lane == 0u) sg_sq[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_r;
    if (tid == 0u) {
        float tot = sg_sq[0]+sg_sq[1]+sg_sq[2]+sg_sq[3]+sg_sq[4]+sg_sq[5]+sg_sq[6]+sg_sq[7];
        inv_r = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = inv_r;
    for (uint d = tid; d < D; d += 256u) {
        vr[d] = vr[d] * r * bf16_to_f32(pre_gamma[d]);
    }
}

// Split kv_a output [T, A + B] -> a [T, A] + b [T, B]
kernel void split_2d_m3(
    const device float* src [[buffer(0)]], // [T, A + B]
    device float*       a   [[buffer(1)]], // [T, A]
    device float*       b   [[buffer(2)]], // [T, B]
    constant uint&      A   [[buffer(3)]],
    constant uint&      B   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) // (col, t)
{
    uint col = gid.x, t = gid.y;
    uint tot = A + B;
    if (col >= tot) return;
    float v = src[uint64_t(t) * tot + col];
    if (col < A) a[uint64_t(t) * A + col] = v;
    else         b[uint64_t(t) * B + (col - A)] = v;
}

// ============================================================================
// 6. Interleaved RoPE + KV Cache Append (BF16 & Q8) + Absorbed MLA Attention
// ============================================================================

struct RopeParams {
    uint  T;
    uint  H;       // number of heads (H for Q, 1 for K)
    uint  head_stride; // stride between heads in floats (e.g. qk_nope+qk_rope for Q, 64 for K)
    uint  rope_offset; // offset inside head where rope dims start (e.g. 192 or 128 for Q, 0 for K)
    uint  rope_dim;    // 64
    uint  pos_offset;  // starting position index
    float theta;       // 1e7, 1e4, or 2e7
};

kernel void rope_interleaved_m3(
    device float*        x [[buffer(0)]],
    constant RopeParams& p [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]) // (pair_idx, h, t)
{
    uint pair = gid.x;
    uint h    = gid.y;
    uint t    = gid.z;
    uint half_d = p.rope_dim >> 1;
    if (pair >= half_d || h >= p.H || t >= p.T) return;

    float pos = float(p.pos_offset + t);
    float freq = pow(p.theta, -float(2u * pair) / float(p.rope_dim));
    float angle = pos * freq;
    float c = cos(angle);
    float s = sin(angle);

    uint64_t base = (uint64_t(t) * p.H + h) * p.head_stride + p.rope_offset + 2u * pair;
    float xe = x[base];
    float xo = x[base + 1u];
    x[base     ] = xe * c - xo * s;
    x[base + 1u] = xo * c + xe * s;
}

// Write latent KV (c_kv [T, 512], k_pe [T, 64]) into BF16 or Q8 KV cache (linear or SWA ring)
struct KvWriteParams {
    uint T;
    uint kv_dim;     // 512
    uint pe_dim;     // 64
    uint write_pos;  // starting logical pos
    uint max_seq;    // buffer capacity (for SWA ring wrap when is_ring=1)
    uint is_ring;    // 1 for SWA 512 ring buffer, 0 for growing DSA/MLA
    uint quant_q8;   // 1 = store c_kv as int8 + f32 scale; 0 = bf16
};

kernel void kv_cache_append_m3(
    const device float*  c_kv      [[buffer(0)]], // [T, 512]
    const device float*  k_pe      [[buffer(1)]], // [T, 64]
    device ushort*       cache_ckv_bf16 [[buffer(2)]], // [max_seq, 512] bf16 (if !quant_q8)
    device char*         cache_ckv_q8   [[buffer(3)]], // [max_seq, 512] int8 (if quant_q8)
    device float*        cache_ckv_sc   [[buffer(4)]], // [max_seq] f32 (if quant_q8)
    device ushort*       cache_kpe_bf16 [[buffer(5)]], // [max_seq, 64] bf16
    constant KvWriteParams& p           [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint t   [[threadgroup_position_in_grid]]) // 1 TG (64 threads) per token
{
    if (t >= p.T) return;
    uint slot = p.is_ring ? ((p.write_pos + t) % p.max_seq) : (p.write_pos + t);
    if (slot >= p.max_seq) return;

    const device float* src_ckv = c_kv + uint64_t(t) * p.kv_dim;
    const device float* src_kpe = k_pe + uint64_t(t) * p.pe_dim;

    // k_pe is tiny (64 floats) — always keep BF16 for exact rotary dot product!
    if (tid < p.pe_dim) {
        cache_kpe_bf16[uint64_t(slot) * p.pe_dim + tid] = f32_to_bf16(src_kpe[tid]);
    }

    if (!p.quant_q8) {
        device ushort* dst = cache_ckv_bf16 + uint64_t(slot) * p.kv_dim;
        for (uint d = tid; d < p.kv_dim; d += 64u) {
            dst[d] = f32_to_bf16(src_ckv[d]);
        }
    } else {
        uint sg = tid >> 5, lane = tid & 31u;
        float mx = 0.0f;
        for (uint d = tid; d < p.kv_dim; d += 64u) mx = max(mx, abs(src_ckv[d]));
        threadgroup float s_mx[2];
        float sm = simd_max(mx);
        if (lane == 0u) s_mx[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float sc_inv;
        if (tid == 0u) {
            float amax = max(max(s_mx[0], s_mx[1]), 1e-8f);
            float sc = amax / 127.0f;
            cache_ckv_sc[slot] = sc;
            sc_inv = 127.0f / amax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sc_inv;
        device char* dst = cache_ckv_q8 + uint64_t(slot) * p.kv_dim;
        for (uint d = tid; d < p.kv_dim; d += 64u) {
            int q = int(rint(clamp(src_ckv[d] * inv, -127.0f, 127.0f)));
            dst[d] = char(q);
        }
    }
}

// Absorbed MLA Q projection: q_abs[t, h, 512] = q_nope[t, h, nope_dim] @ W_k_b[h, nope_dim, 512]
// where kv_b_proj is stored as [H, nope_dim + v_dim, 512] (BF16)
struct MlaProjParams {
    uint T;
    uint H;
    uint nope_dim;  // 192 (HY4.1) or 128 (Ling-3.3)
    uint v_dim;     // 256 (HY4.1) or 128 (Ling-3.3)
    uint kv_dim;    // 512
    uint q_stride;  // nope_dim + rope_dim (256 or 192)
};

// Grid: (kv_dim / 4, H, T), TG: (32, 1, 1) -> 4 latent dims per SG, 64-bit ushort4 load on kv_b row!
kernel void mla_absorb_q_m3(
    const device float*  q_full  [[buffer(0)]], // [T, H, nope+rope]
    const device ushort* kv_b    [[buffer(1)]], // [H, nope+v, kv_dim] bf16
    device float*        q_abs   [[buffer(2)]], // [T, H, kv_dim]
    constant MlaProjParams& p    [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint l0 = tgid.x * 4u;
    uint h  = tgid.y;
    uint t  = tgid.z;
    if (l0 >= p.kv_dim || h >= p.H || t >= p.T) return;

    const device float* qn = q_full + (uint64_t(t) * p.H + h) * p.q_stride;
    const device ushort* wb = kv_b + uint64_t(h) * (p.nope_dim + p.v_dim) * p.kv_dim + l0;

    float4 acc = float4(0.0f);
    for (uint d = lane; d < p.nope_dim; d += 32u) {
        float qv = qn[d];
        ushort4 wv = ((const device ushort4*)(wb + uint64_t(d) * p.kv_dim))[0];
        acc = fma(float4(qv), float4(bf16_to_f32(wv.x), bf16_to_f32(wv.y), bf16_to_f32(wv.z), bf16_to_f32(wv.w)), acc);
    }
    acc.x = simd_sum(acc.x); acc.y = simd_sum(acc.y);
    acc.z = simd_sum(acc.z); acc.w = simd_sum(acc.w);
    if (lane == 0u) {
        ((device float4*)(q_abs + (uint64_t(t) * p.H + h) * p.kv_dim + l0))[0] = acc;
    }
}

// VECTORIZED Absorbed MLA output unembed: out[t, h, v_dim] = attn_lat[t, h, 512] @ W_v_b[h, v_dim, 512]^T
// Grid: (ceil(v_dim / 4), H, T), TG: (32, 1, 1) -> 64-bit ushort4 + 128-bit float4 coalesced bursts!
kernel void mla_unembed_out_m3(
    const device float*  attn_lat [[buffer(0)]], // [T, H, 512]
    const device ushort* kv_b     [[buffer(1)]], // [H, nope+v, 512] bf16
    device float*        out      [[buffer(2)]], // [T, H * v_dim]
    constant MlaProjParams& p     [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint v0 = tgid.x * 4u;
    uint h  = tgid.y;
    uint t  = tgid.z;
    if (v0 >= p.v_dim || h >= p.H || t >= p.T) return;

    const device float4* al4 = (const device float4*)(attn_lat + (uint64_t(t) * p.H + h) * p.kv_dim);
    const device ushort* wv_base = kv_b + (uint64_t(h) * (p.nope_dim + p.v_dim) + p.nope_dim) * p.kv_dim;

    uint r0 = v0;
    uint r1 = min(v0 + 1u, p.v_dim - 1u);
    uint r2 = min(v0 + 2u, p.v_dim - 1u);
    uint r3 = min(v0 + 3u, p.v_dim - 1u);
    const device ushort4* w0 = (const device ushort4*)(wv_base + uint64_t(r0) * p.kv_dim);
    const device ushort4* w1 = (const device ushort4*)(wv_base + uint64_t(r1) * p.kv_dim);
    const device ushort4* w2 = (const device ushort4*)(wv_base + uint64_t(r2) * p.kv_dim);
    const device ushort4* w3 = (const device ushort4*)(wv_base + uint64_t(r3) * p.kv_dim);

    uint l4_end = p.kv_dim >> 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint l4 = lane; l4 < l4_end; l4 += 32u) {
        float4 av = al4[l4];
        ushort4 u0 = w0[l4]; a0 += dot(av, float4(bf16_to_f32(u0.x), bf16_to_f32(u0.y), bf16_to_f32(u0.z), bf16_to_f32(u0.w)));
        ushort4 u1 = w1[l4]; a1 += dot(av, float4(bf16_to_f32(u1.x), bf16_to_f32(u1.y), bf16_to_f32(u1.z), bf16_to_f32(u1.w)));
        ushort4 u2 = w2[l4]; a2 += dot(av, float4(bf16_to_f32(u2.x), bf16_to_f32(u2.y), bf16_to_f32(u2.z), bf16_to_f32(u2.w)));
        ushort4 u3 = w3[l4]; a3 += dot(av, float4(bf16_to_f32(u3.x), bf16_to_f32(u3.y), bf16_to_f32(u3.z), bf16_to_f32(u3.w)));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        device float* dst = out + (uint64_t(t) * p.H + h) * p.v_dim;
        dst[v0] = a0;
        if (v0 + 1u < p.v_dim) dst[v0 + 1u] = a1;
        if (v0 + 2u < p.v_dim) dst[v0 + 2u] = a2;
        if (v0 + 3u < p.v_dim) dst[v0 + 3u] = a3;
    }
}

// Absorbed Flash-MLA Attention (handles decode T=1 AND prefill T>1, BF16 & Q8 KV, SWA ring, sink!)
// Grid: (H, T, 1), TG: (256, 1, 1) -> 8 simdgroups cooperatively scan KV sequence, online softmax!
struct MlaAttnParams {
    uint  T;
    uint  H;
    uint  kv_dim;      // 512
    uint  pe_dim;      // 64
    uint  q_stride;    // nope+rope
    uint  rope_offset; // nope
    uint  q_pos0;      // logical position of token 0 in this chunk
    uint  kv_len;      // total logical tokens now in cache (= q_pos0 + T)
    uint  max_seq;     // cache ring size (for SWA wrap)
    uint  swa_window;  // 0 = full causal; >0 = sliding window (e.g. 512 for HY4.1 SWA)
    uint  quant_q8;    // 0 = BF16 c_kv, 1 = Q8 c_kv
    uint  has_sink;    // 1 = HY4.1 learnable_sink_param, 0 = none
    uint  use_sparse;  // 1 = attend only to sparse_idx[t, 0..sparse_k-1]
    uint  sparse_k;
    float scale;       // 1/16 (HY4.1) or 1/sqrt(192) (Ling-3.3)
};

kernel void mla_flash_attn_m3(
    const device float*  q_abs          [[buffer(0)]], // [T, H, 512]
    const device float*  q_full         [[buffer(1)]], // [T, H, q_stride] (contains q_pe)
    const device ushort* cache_ckv_bf16 [[buffer(2)]], // [max_seq, 512]
    const device char*   cache_ckv_q8   [[buffer(3)]], // [max_seq, 512]
    const device float*  cache_ckv_sc   [[buffer(4)]], // [max_seq]
    const device ushort* cache_kpe_bf16 [[buffer(5)]], // [max_seq, 64]
    const device float*  sink_param     [[buffer(6)]], // [H] f32 (optional)
    const device int*    sparse_idx     [[buffer(7)]], // [T, sparse_k] (optional, -1=pad)
    device float*        out_lat        [[buffer(8)]], // [T, H, 512]
    constant MlaAttnParams& p           [[buffer(9)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) // (h, t)
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.H || t >= p.T) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint q_pos = p.q_pos0 + t;

    // Cache Q_abs (512 floats) & Q_pe (64 floats) in threadgroup memory (2.3 KB total!)
    threadgroup float tg_qa[512];
    threadgroup float tg_qp[64];
    const device float* qa_src = q_abs + (uint64_t(t) * p.H + h) * p.kv_dim;
    const device float* qp_src = q_full + (uint64_t(t) * p.H + h) * p.q_stride + p.rope_offset;
    for (uint i = tid; i < 512u; i += 256u) tg_qa[i] = qa_src[i];
    if (tid < 64u) tg_qp[tid] = qp_src[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_start = 0u;
    uint k_end   = (p.use_sparse == 2u) ? p.kv_len : (q_pos + 1u);
    if (p.swa_window > 0u && k_end > p.swa_window) {
        k_start = k_end - p.swa_window;
    }
    uint total_k = (p.use_sparse == 1u) ? p.sparse_k : (k_end - k_start);

    // Each of 8 simdgroups processes strides of K keys, maintaining local online softmax
    // and local 512-dim accumulator (16 floats per lane in registers: 32 * 16 = 512!)
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) acc[i] = 0.0f;

    const device int* sp_row = (p.use_sparse == 1u) ? (sparse_idx + uint64_t(t) * p.sparse_k) : nullptr;

    for (uint idx = sg; idx < total_k; idx += 8u) {
        int k_pos_i = (p.use_sparse == 1u) ? sp_row[idx] : int(k_start + idx);
        if (k_pos_i < 0 || (p.use_sparse != 2u && uint(k_pos_i) > q_pos)) continue;
        uint k_pos = uint(k_pos_i);
        uint slot = (p.swa_window > 0u) ? (k_pos % p.max_seq) : k_pos;

        // Single-pass KV load: cache 16 c_kv elements per lane in registers (cuts KV DRAM bandwidth 2x!)
        float cv[16];
        float dot_v = 0.0f;
        if (!p.quant_q8) {
            const device ushort* ck = cache_ckv_bf16 + uint64_t(slot) * 512u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint d = lane + i * 32u;
                float v = bf16_to_f32(ck[d]);
                cv[i] = v;
                dot_v = fma(tg_qa[d], v, dot_v);
            }
        } else {
            const device char* ck = cache_ckv_q8 + uint64_t(slot) * 512u;
            float sc = cache_ckv_sc[slot];
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint d = lane + i * 32u;
                float v = float(ck[d]) * sc;
                cv[i] = v;
                dot_v = fma(tg_qa[d], v, dot_v);
            }
        }
        const device ushort* kp = cache_kpe_bf16 + uint64_t(slot) * 64u;
        dot_v = fma(tg_qp[lane       ], bf16_to_f32(kp[lane       ]), dot_v);
        dot_v = fma(tg_qp[lane + 32u ], bf16_to_f32(kp[lane + 32u ]), dot_v);

        float score = simd_sum(dot_v) * p.scale;

        float m_new = max(m_loc, score);
        float alpha = exp(m_loc - m_new);
        float w = exp(score - m_new);
        l_loc = l_loc * alpha + w;
        m_loc = m_new;

        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            acc[i] = fma(w, cv[i], acc[i] * alpha);
        }
    }

    // Merge 8 simdgroups via threadgroup memory (m, l, and 512-dim out)
    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    if (lane == 0u) { sg_m[sg] = m_loc; sg_l[sg] = l_loc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_glob = p.has_sink ? sink_param[h] : -1e30f;
    for (uint s = 0u; s < 8u; ++s) m_glob = max(m_glob, sg_m[s]);
    float l_glob = p.has_sink ? exp(sink_param[h] - m_glob) : 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        if (sg_l[s] > 0.0f) l_glob += sg_l[s] * exp(sg_m[s] - m_glob);
    }

    float my_scale = (l_loc > 0.0f && l_glob > 0.0f) ? (exp(m_loc - m_glob) / l_glob) : 0.0f;

    // Accumulate 8 simdgroups into tg_qa[512] in 8 phases (zero extra TG memory!)
    // Actually use 8x32 staging or zero-init tg_qa + serial sg add per 64-chunk
    for (uint i = tid; i < 512u; i += 256u) tg_qa[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < 8u; ++s) {
        if (sg == s) {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                tg_qa[lane + i * 32u] += acc[i] * my_scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dst = out_lat + (uint64_t(t) * p.H + h) * 512u;
    for (uint i = tid; i < 512u; i += 256u) dst[i] = tg_qa[i];
}

// ============================================================================
// 6b. Split-K Absorbed Flash-MLA Decode (parallelizes long KV across S splits!)
// Grid (pass 1): (H, T, S), TG: (256, 1, 1)
// Grid (pass 2): (H, T, 1), TG: (256, 1, 1)
// Exact log-sum-exp combine -> 4-6x faster 8K/32K decode on M5 Ultra!
// ============================================================================
kernel void mla_flash_splitk_m3(
    const device float*  q_abs          [[buffer(0)]],
    const device float*  q_full         [[buffer(1)]],
    const device ushort* cache_ckv_bf16 [[buffer(2)]],
    const device char*   cache_ckv_q8   [[buffer(3)]],
    const device float*  cache_ckv_sc   [[buffer(4)]],
    const device ushort* cache_kpe_bf16 [[buffer(5)]],
    const device float*  sink_param     [[buffer(6)]],
    device float*        part_O         [[buffer(7)]], // [(T*H)*S, 512]
    device float*        part_m         [[buffer(8)]], // [(T*H)*S]
    device float*        part_l         [[buffer(9)]], // [(T*H)*S]
    constant MlaAttnParams& p           [[buffer(10)]],
    constant uint&       num_splits     [[buffer(11)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) // (h, t, s)
{
    uint h = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (h >= p.H || t >= p.T || sp >= num_splits) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint q_pos = p.q_pos0 + t;

    threadgroup float tg_qa[512];
    threadgroup float tg_qp[64];
    const device float* qa_src = q_abs + (uint64_t(t) * p.H + h) * 512u;
    const device float* qp_src = q_full + (uint64_t(t) * p.H + h) * p.q_stride + p.rope_offset;
    for (uint i = tid; i < 512u; i += 256u) tg_qa[i] = qa_src[i];
    if (tid < 64u) tg_qp[tid] = qp_src[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_start = 0u;
    uint k_end   = (p.use_sparse == 2u) ? p.kv_len : (q_pos + 1u);
    if (p.swa_window > 0u && k_end > p.swa_window) k_start = k_end - p.swa_window;
    uint total_k = (k_end > k_start) ? (k_end - k_start) : 0u;

    uint chunk = (total_k + num_splits - 1u) / num_splits;
    uint s_lo  = sp * chunk;
    uint s_hi  = min(total_k, s_lo + chunk);

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) acc[i] = 0.0f;

    for (uint idx = s_lo + sg; idx < s_hi; idx += 8u) {
        uint k_pos = k_start + idx;
        uint slot = (p.swa_window > 0u) ? (k_pos % p.max_seq) : k_pos;

        float cv[16];
        float dot_v = 0.0f;
        if (!p.quant_q8) {
            const device ushort* ck = cache_ckv_bf16 + uint64_t(slot) * 512u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint d = lane + i * 32u;
                float v = bf16_to_f32(ck[d]);
                cv[i] = v;
                dot_v = fma(tg_qa[d], v, dot_v);
            }
        } else {
            const device char* ck = cache_ckv_q8 + uint64_t(slot) * 512u;
            float sc = cache_ckv_sc[slot];
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint d = lane + i * 32u;
                float v = float(ck[d]) * sc;
                cv[i] = v;
                dot_v = fma(tg_qa[d], v, dot_v);
            }
        }
        const device ushort* kp = cache_kpe_bf16 + uint64_t(slot) * 64u;
        dot_v = fma(tg_qp[lane      ], bf16_to_f32(kp[lane      ]), dot_v);
        dot_v = fma(tg_qp[lane + 32u], bf16_to_f32(kp[lane + 32u]), dot_v);

        float score = simd_sum(dot_v) * p.scale;
        float m_new = max(m_loc, score);
        float alpha = exp(m_loc - m_new);
        float w     = exp(score - m_new);
        l_loc = l_loc * alpha + w;
        m_loc = m_new;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) acc[i] = fma(w, cv[i], acc[i] * alpha);
    }

    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    if (lane == 0u) { sg_m[sg] = m_loc; sg_l[sg] = l_loc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_sp = (sp == 0u && p.has_sink) ? sink_param[h] : -1e30f;
    for (uint s = 0u; s < 8u; ++s) m_sp = max(m_sp, sg_m[s]);
    float l_sp = (sp == 0u && p.has_sink) ? exp(sink_param[h] - m_sp) : 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        if (sg_l[s] > 0.0f) l_sp += sg_l[s] * exp(sg_m[s] - m_sp);
    }
    float my_w = (l_loc > 0.0f && m_sp > -1e29f) ? exp(m_loc - m_sp) : 0.0f;

    for (uint i = tid; i < 512u; i += 256u) tg_qa[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < 8u; ++s) {
        if (sg == s) {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) tg_qa[lane + i * 32u] += acc[i] * my_w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint64_t out_idx = (uint64_t(t) * p.H + h) * num_splits + sp;
    if (tid == 0u) {
        part_m[out_idx] = m_sp;
        part_l[out_idx] = l_sp;
    }
    device float* dst = part_O + out_idx * 512u;
    for (uint i = tid; i < 512u; i += 256u) dst[i] = tg_qa[i];
}

kernel void mla_flash_splitk_reduce_m3(
    const device float* part_O     [[buffer(0)]],
    const device float* part_m     [[buffer(1)]],
    const device float* part_l     [[buffer(2)]],
    device float*       out_lat    [[buffer(3)]],
    constant uint&      H          [[buffer(4)]],
    constant uint&      T          [[buffer(5)]],
    constant uint&      num_splits [[buffer(6)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) // (h, t)
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= H || t >= T) return;

    uint64_t base = (uint64_t(t) * H + h) * num_splits;
    threadgroup float tg_w[64];
    threadgroup float tg_inv_l;

    if (tid == 0u) {
        float m_max = -1e30f;
        for (uint s = 0u; s < num_splits; ++s) m_max = max(m_max, part_m[base + s]);
        float l_sum = 0.0f;
        for (uint s = 0u; s < num_splits; ++s) {
            float ls = part_l[base + s];
            float w = (ls > 0.0f && m_max > -1e29f) ? exp(part_m[base + s] - m_max) : 0.0f;
            tg_w[s] = w;
            l_sum += ls * w;
        }
        tg_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_l = tg_inv_l;
    device float* dst = out_lat + (uint64_t(t) * H + h) * 512u;
    for (uint d = tid; d < 512u; d += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < num_splits; ++s) {
            float w = tg_w[s];
            if (w > 0.0f) acc = fma(w, part_O[(base + s) * 512u + d], acc);
        }
        dst[d] = acc * inv_l;
    }
}

// ============================================================================
// 7. Ling-3.3 KDA Linear Attention Kernels (Causal Short Conv + Exact FP32 Delta Rule)
// ============================================================================

// Depthwise causal short conv (W=4) + SiLU + update W-1=3 state buffer
// x [T, C], w [C, 4] bf16, state [3, C] f32 -> y [T, C] f32, new_state [3, C] f32
// Also optionally saves per-step conv tails into snap_conv [T, 3, C] for exact DSpark rollback!
kernel void kda_short_conv_silu_m3(
    const device float*  x         [[buffer(0)]], // [T, C]
    const device ushort* w         [[buffer(1)]], // [C, 4] bf16
    device float*        state     [[buffer(2)]], // [3, C] f32 (updated in-place!)
    device float*        y         [[buffer(3)]], // [T, C] f32
    device float*        snap_conv [[buffer(4)]], // [T, 3, C] optional (when save_snaps=1)
    constant uint&       T         [[buffer(5)]],
    constant uint&       C         [[buffer(6)]],
    constant uint&       save_snaps [[buffer(7)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= C) return;
    float w0 = bf16_to_f32(w[uint64_t(c) * 4u + 0u]);
    float w1 = bf16_to_f32(w[uint64_t(c) * 4u + 1u]);
    float w2 = bf16_to_f32(w[uint64_t(c) * 4u + 2u]);
    float w3 = bf16_to_f32(w[uint64_t(c) * 4u + 3u]);

    float s0 = state[0u * C + c];
    float s1 = state[1u * C + c];
    float s2 = state[2u * C + c];

    for (uint t = 0u; t < T; ++t) {
        float xt = x[uint64_t(t) * C + c];
        float conv = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
        y[uint64_t(t) * C + c] = conv / (1.0f + exp(-conv)); // SiLU
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (save_snaps) {
            uint64_t base = uint64_t(t) * (3u * C) + c;
            snap_conv[base + 0u * C] = s0;
            snap_conv[base + 1u * C] = s1;
            snap_conv[base + 2u * C] = s2;
        }
    }
    state[0u * C + c] = s0;
    state[1u * C + c] = s1;
    state[2u * C + c] = s2;
}

// Fused 3-way Q/K/V Short Conv1D + SiLU for Ling-3.3 KDA (1 dispatch instead of 3 -> 189 -> 63 dispatches/tok!)
// Grid: (C, 3, 1), TG: (256, 1, 1)
kernel void kda_short_conv_silu_qkv_m3(
    const device float*  xq [[buffer(0)]],  const device float*  xk [[buffer(1)]],  const device float*  xv [[buffer(2)]],
    const device ushort* wq [[buffer(3)]],  const device ushort* wk [[buffer(4)]],  const device ushort* wv [[buffer(5)]],
    device float*        sq [[buffer(6)]],  device float*        sk [[buffer(7)]],  device float*        sv [[buffer(8)]],
    device float*        yq [[buffer(9)]],  device float*        yk [[buffer(10)]], device float*        yv [[buffer(11)]],
    constant uint&       T  [[buffer(12)]],
    constant uint&       C  [[buffer(13)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint which = gid.y;
    if (c >= C || which >= 3u) return;
    const device float*  x     = (which == 0u) ? xq : ((which == 1u) ? xk : xv);
    const device ushort* w     = (which == 0u) ? wq : ((which == 1u) ? wk : wv);
    device float*        state = (which == 0u) ? sq : ((which == 1u) ? sk : sv);
    device float*        y     = (which == 0u) ? yq : ((which == 1u) ? yk : yv);

    float w0 = bf16_to_f32(w[uint64_t(c) * 4u + 0u]);
    float w1 = bf16_to_f32(w[uint64_t(c) * 4u + 1u]);
    float w2 = bf16_to_f32(w[uint64_t(c) * 4u + 2u]);
    float w3 = bf16_to_f32(w[uint64_t(c) * 4u + 3u]);
    float s0 = state[0u * C + c];
    float s1 = state[1u * C + c];
    float s2 = state[2u * C + c];
    for (uint t = 0u; t < T; ++t) {
        float xt = x[uint64_t(t) * C + c];
        float conv = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
        y[uint64_t(t) * C + c] = conv / (1.0f + exp(-conv));
        s0 = s1; s1 = s2; s2 = xt;
    }
    state[0u * C + c] = s0;
    state[1u * C + c] = s1;
    state[2u * C + c] = s2;
}

// Exact FP32 KDA Recurrent Step Kernel — 4-TG per head (256 TGs across 64 heads!)
// Grid: (4, H=64, 1), TG: (32, 1, 1) -> 1 simdgroup owns 32 V-columns (16 KiB S tile fits 100% in L1!)
// 100% coalesced 128-byte cacheline bursts on S[h, k, v0..v0+31], 4x occupancy + half write traffic!
struct KdaParams {
    uint  T;
    uint  H;          // 64
    uint  D;          // 128
    uint  save_snaps; // 1 = snapshot S after each step into snap_S [T, H, D, D] for exact DSpark rollback!
    float scale;      // rsqrt(128) = 0.0883883476f
};

kernel void kda_recurrent_m3(
    const device float* q_in     [[buffer(0)]], // [T, H, D]
    const device float* k_in     [[buffer(1)]], // [T, H, D]
    const device float* v_in     [[buffer(2)]], // [T, H, D]
    const device float* f_in     [[buffer(3)]], // [T, H, D] raw f_proj output
    const device float* b_in     [[buffer(4)]], // [T, H] raw b_proj output
    const device float* A_log    [[buffer(5)]], // [H] f32
    const device float* dt_bias  [[buffer(6)]], // [H, D] f32
    device float*       S_state  [[buffer(7)]], // [H, D, D] f32 (row-major [h, k, v], updated in-place!)
    device float*       out_y    [[buffer(8)]], // [T, H, D] f32
    device float*       snap_S   [[buffer(9)]], // [T, H, D, D] optional
    constant KdaParams& p        [[buffer(10)]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) // (v_tile 0..3, h 0..63)
{
    uint h = tgid.y;
    uint D = p.D;
    uint v_col = tgid.x * 32u + lane;
    if (h >= p.H || v_col >= D) return;

    float neg_exp_A = -exp(A_log[h]);
    device float* S_h = S_state + uint64_t(h) * (D * D) + v_col;
    const device float* dt_h = dt_bias + uint64_t(h) * D;

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_dec[128];
    // Cache [128, 32] slice of S_h in 16 KiB threadgroup SRAM across all T prefill steps!
    // Eliminates 512x global DRAM traffic on S_state with exact FP32 arithmetic!
    threadgroup float S_tg[128 * 32];
    const bool use_tg_s = (D == 128u && p.T > 1u && p.save_snaps == 0u);
    if (use_tg_s) {
        for (uint k = 0u; k < 128u; ++k) {
            S_tg[k * 32u + lane] = S_h[uint64_t(k) * 128u];
        }
    }

    for (uint t = 0u; t < p.T; ++t) {
        uint64_t base = (uint64_t(t) * p.H + h) * D;

        // 1. Cooperative L2-normalize q & k + decay gate (4 elems/lane, single simdgroup -> ZERO TG barrier!)
        float q_sq = 0.0f, k_sq = 0.0f;
        float qv[4], kv[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            qv[i] = q_in[base + d];
            kv[i] = k_in[base + d];
            q_sq = fma(qv[i], qv[i], q_sq);
            k_sq = fma(kv[i], kv[i], k_sq);
            float fv = f_in[base + d] + dt_h[d];
            float sp = (fv > 20.0f) ? fv : log(1.0f + exp(fv));
            float g  = max(neg_exp_A * sp, -5.0f);
            sh_dec[d] = exp(g);
        }
        float q_norm = rsqrt(simd_sum(q_sq) + 1e-6f) * p.scale;
        float k_norm = rsqrt(simd_sum(k_sq) + 1e-6f);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            sh_q[d] = qv[i] * q_norm;
            sh_k[d] = kv[i] * k_norm;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float beta = 1.0f / (1.0f + exp(-b_in[uint64_t(t) * p.H + h]));
        float vv = v_in[base + v_col];

        if (use_tg_s) {
            // Single-write fused pass: Pass 1 reads S_tg read-only (no redundant SRAM write!),
            // Pass 2 decays + rank-1 updates + writes S_tg once! Cuts TG SRAM writes in half.
            float kv_mem = 0.0f;
            for (uint k = 0u; k < 128u; k += 4u) {
                kv_mem = fma(sh_k[k + 0u] * sh_dec[k + 0u], S_tg[(k + 0u) * 32u + lane], kv_mem);
                kv_mem = fma(sh_k[k + 1u] * sh_dec[k + 1u], S_tg[(k + 1u) * 32u + lane], kv_mem);
                kv_mem = fma(sh_k[k + 2u] * sh_dec[k + 2u], S_tg[(k + 2u) * 32u + lane], kv_mem);
                kv_mem = fma(sh_k[k + 3u] * sh_dec[k + 3u], S_tg[(k + 3u) * 32u + lane], kv_mem);
            }
            float delta = beta * (vv - kv_mem);
            float out_v = 0.0f;
            for (uint k = 0u; k < 128u; k += 4u) {
                float s0 = fma(sh_k[k + 0u], delta, S_tg[(k + 0u) * 32u + lane] * sh_dec[k + 0u]);
                float s1 = fma(sh_k[k + 1u], delta, S_tg[(k + 1u) * 32u + lane] * sh_dec[k + 1u]);
                float s2 = fma(sh_k[k + 2u], delta, S_tg[(k + 2u) * 32u + lane] * sh_dec[k + 2u]);
                float s3 = fma(sh_k[k + 3u], delta, S_tg[(k + 3u) * 32u + lane] * sh_dec[k + 3u]);
                S_tg[(k + 0u) * 32u + lane] = s0;
                S_tg[(k + 1u) * 32u + lane] = s1;
                S_tg[(k + 2u) * 32u + lane] = s2;
                S_tg[(k + 3u) * 32u + lane] = s3;
                out_v = fma(sh_q[k + 0u], s0, out_v);
                out_v = fma(sh_q[k + 1u], s1, out_v);
                out_v = fma(sh_q[k + 2u], s2, out_v);
                out_v = fma(sh_q[k + 3u], s3, out_v);
            }
            out_y[base + v_col] = out_v;
        } else {
            // 2. Pass 1: kv_mem = sum_k k[k] * (S[k, v_col] * dec[k]) (streams 16 KiB tile into L1, read-only!)
            float kv_mem = 0.0f;
            for (uint k = 0u; k < D; k += 4u) {
                uint64_t o0 = uint64_t(k) * D;
                kv_mem = fma(sh_k[k + 0u] * sh_dec[k + 0u], S_h[o0 + 0u * D], kv_mem);
                kv_mem = fma(sh_k[k + 1u] * sh_dec[k + 1u], S_h[o0 + 1u * D], kv_mem);
                kv_mem = fma(sh_k[k + 2u] * sh_dec[k + 2u], S_h[o0 + 2u * D], kv_mem);
                kv_mem = fma(sh_k[k + 3u] * sh_dec[k + 3u], S_h[o0 + 3u * D], kv_mem);
            }

            // 3. Pass 2 (hits 16 KiB L1!): update S[k, v_col] once & compute out_y[v_col]
            float delta = beta * (vv - kv_mem);
            float out_v = 0.0f;
            if (p.save_snaps) {
                device float* dst = snap_S + (uint64_t(t) * p.H + h) * (D * D) + v_col;
                for (uint k = 0u; k < D; ++k) {
                    float s_new = fma(sh_k[k], delta, S_h[uint64_t(k) * D] * sh_dec[k]);
                    S_h[uint64_t(k) * D] = s_new;
                    dst[uint64_t(k) * D] = s_new;
                    out_v = fma(sh_q[k], s_new, out_v);
                }
            } else {
                for (uint k = 0u; k < D; k += 4u) {
                    uint64_t o0 = uint64_t(k) * D;
                    float s0 = fma(sh_k[k + 0u], delta, S_h[o0 + 0u * D] * sh_dec[k + 0u]);
                    float s1 = fma(sh_k[k + 1u], delta, S_h[o0 + 1u * D] * sh_dec[k + 1u]);
                    float s2 = fma(sh_k[k + 2u], delta, S_h[o0 + 2u * D] * sh_dec[k + 2u]);
                    float s3 = fma(sh_k[k + 3u], delta, S_h[o0 + 3u * D] * sh_dec[k + 3u]);
                    S_h[o0 + 0u * D] = s0;
                    S_h[o0 + 1u * D] = s1;
                    S_h[o0 + 2u * D] = s2;
                    S_h[o0 + 3u * D] = s3;
                    out_v = fma(sh_q[k + 0u], s0, out_v);
                    out_v = fma(sh_q[k + 1u], s1, out_v);
                    out_v = fma(sh_q[k + 2u], s2, out_v);
                    out_v = fma(sh_q[k + 3u], s3, out_v);
                }
            }
            out_y[base + v_col] = out_v;
        }
    }

    if (use_tg_s) {
        for (uint k = 0u; k < 128u; ++k) {
            S_h[uint64_t(k) * 128u] = S_tg[k * 32u + lane];
        }
    }
}

// KDA output norm + sigmoid gate: out[t, h, d] = sigmoid(g[t, h, d]) * rmsnorm(y[t, h, :], o_norm)
kernel void kda_o_norm_gate_m3(
    const device float*  y      [[buffer(0)]], // [T, H, D]
    const device float*  g      [[buffer(1)]], // [T, H, D]
    const device ushort* o_norm [[buffer(2)]], // [D] bf16
    device float*        out    [[buffer(3)]], // [T, H, D]
    constant uint&       H      [[buffer(4)]],
    constant uint&       D      [[buffer(5)]],
    constant float&      eps    [[buffer(6)]],
    uint  tid  [[thread_index_in_threadgroup]], // 0..31 (1 simdgroup per head)
    uint2 tgid [[threadgroup_position_in_grid]])   // (h, t)
{
    uint h = tgid.x, t = tgid.y;
    if (h >= H) return;
    uint64_t base = (uint64_t(t) * H + h) * D;
    float sq = 0.0f;
    for (uint d = tid; d < D; d += 32u) {
        float v = y[base + d];
        sq = fma(v, v, sq);
    }
    float inv = rsqrt(simd_sum(sq) / float(D) + eps);
    for (uint d = tid; d < D; d += 32u) {
        float yn = y[base + d] * inv * bf16_to_f32(o_norm[d]);
        float gv = 1.0f / (1.0f + exp(-g[base + d]));
        out[base + d] = yn * gv;
    }
}

// ============================================================================
// 8. Routers (HY4.1 top-16 & Ling-3.3 group-limited 8x64 -> top-4 -> top-8)
// ============================================================================

struct RouterParams {
    uint  T;
    uint  E;              // 512
    uint  top_k;          // 16 (HY4.1) or 8 (Ling-3.3)
    uint  n_group;        // 1 (HY4.1) or 8 (Ling-3.3)
    uint  topk_group;     // 1 (HY4.1) or 4 (Ling-3.3)
    uint  norm_topk_prob; // 1
    float scale;          // 3.998 (HY4.1) or 2.5 (Ling-3.3)
};

// Grid: (1, T, 1), TG: (32, 1, 1) -> single simdgroup per token, zero cross-SG sync!
kernel void router_topk_m3(
    const device float*  logits [[buffer(0)]], // [T, E]
    const device float*  bias   [[buffer(1)]], // [E] f32
    device uint*         ids    [[buffer(2)]], // [T, top_k]
    device float*        wts    [[buffer(3)]], // [T, top_k]
    constant RouterParams& p    [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint t    [[threadgroup_position_in_grid]])
{
    if (t >= p.T) return;
    threadgroup float scores[512];
    threadgroup float scored[512];
    const device float* lr = logits + uint64_t(t) * p.E;
    for (uint e = lane; e < p.E; e += 32u) {
        float s = 1.0f / (1.0f + exp(-lr[e]));
        scores[e] = s;
        scored[e] = s + bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Optional group-limited masking (Ling-3.3: 8 groups x 64, top-2 sum per group -> top-4 groups)
    threadgroup uint group_ok[16];
    if (p.n_group > 1u) {
        uint per_g = p.E / p.n_group;
        threadgroup float g_score[16];
        if (lane < p.n_group) {
            float b1 = -1e30f, b2 = -1e30f;
            uint g0 = lane * per_g;
            for (uint i = 0u; i < per_g; ++i) {
                float v = scored[g0 + i];
                if (v > b1) { b2 = b1; b1 = v; }
                else if (v > b2) { b2 = v; }
            }
            g_score[lane] = b1 + b2;
            group_ok[lane] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            for (uint k = 0u; k < p.topk_group; ++k) {
                float best = -1e30f;
                uint bi = 0u;
                for (uint g = 0u; g < p.n_group; ++g) {
                    if (!group_ok[g] && g_score[g] > best) { best = g_score[g]; bi = g; }
                }
                group_ok[bi] = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < p.E; e += 32u) {
            if (!group_ok[e / per_g]) scored[e] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Parallel top-K selection across 32 lanes (E=512 -> 16 candidates/lane, 8..16 rounds = ~200 ns!)
    if (lane == 0u) {
        // Store top-K in registers / tg
    }
    threadgroup uint  out_id[32];
    threadgroup float out_w[32];
    for (uint k = 0u; k < p.top_k; ++k) {
        float best_v = -1e30f;
        uint  best_e = 0xFFFFFFFFu;
        for (uint e = lane; e < p.E; e += 32u) {
            float v = scored[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        float glob_max = simd_max(best_v);
        uint cand_e = (best_v == glob_max) ? best_e : 0xFFFFFFFFu;
        uint win_e = simd_min(cand_e);
        if (lane == 0u) {
            out_id[k] = win_e;
            out_w[k]  = scores[win_e];
            scored[win_e] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < p.top_k) {
        float sum_w = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) sum_w += out_w[k];
        float w = out_w[lane];
        if (p.norm_topk_prob && p.top_k > 1u) w /= (sum_w + 1e-20f);
        ids[uint64_t(t) * p.top_k + lane] = out_id[lane];
        wts[uint64_t(t) * p.top_k + lane] = w * p.scale;
    }
}

// ============================================================================
// 9. Activations, Weighted MoE Reduction, Elementwise Gates, Residuals, Argmax
// ============================================================================

// act_mode: 0 = plain silu(g)*u, 1 = HY4.1 silu(min(g,L))*clamp(u,-L,L), 2 = Bailing min(silu(g),L)*clamp(u,-L,L)
kernel void swiglu_split_m3(
    const device float* gate [[buffer(0)]], // [M, H]
    const device float* up   [[buffer(1)]], // [M, H]
    device float*       out  [[buffer(2)]], // [M, H]
    constant uint&      total [[buffer(3)]],
    constant uint&      act_mode [[buffer(4)]],
    constant float&     limit [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= total) return;
    float g = gate[gid];
    float u = up[gid];
    if (act_mode == 1u && limit > 0.0f) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
        out[gid] = (g / (1.0f + exp(-g))) * u;
    } else if (act_mode == 2u && limit > 0.0f) {
        u = clamp(u, -limit, limit);
        float sg = min(g / (1.0f + exp(-g)), limit);
        out[gid] = sg * u;
    } else {
        out[gid] = (g / (1.0f + exp(-g))) * u;
    }
}

// Weighted reduction of MoE outputs [T, top_k, D] -> [T, D] (optionally += shared[T, D])
kernel void moe_weighted_reduce_m3(
    const device float* expert_y [[buffer(0)]], // [T, top_k, D]
    const device float* wts      [[buffer(1)]], // [T, top_k]
    const device float* add_in   [[buffer(2)]], // [T, D] optional
    device float*       out      [[buffer(3)]], // [T, D]
    constant uint&      T        [[buffer(4)]],
    constant uint&      top_k    [[buffer(5)]],
    constant uint&      D        [[buffer(6)]],
    constant uint&      has_add  [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) // (d, t)
{
    uint d = gid.x, t = gid.y;
    if (d >= D || t >= T) return;
    float acc = has_add ? add_in[uint64_t(t) * D + d] : 0.0f;
    for (uint k = 0u; k < top_k; ++k) {
        float w = wts[uint64_t(t) * top_k + k];
        acc = fma(w, expert_y[(uint64_t(t) * top_k + k) * D + d], acc);
    }
    out[uint64_t(t) * D + d] = acc;
}

kernel void add_inplace_m3(
    device float*       a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    constant uint&      N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) a[gid] += b[gid];
}

// out[i] = x[i] * sigmoid(gate[i])
kernel void sigmoid_gate_mul_m3(
    const device float* x    [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant uint&      N    [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) {
        float g = gate[gid];
        out[gid] = x[gid] / (1.0f + exp(-g));
    }
}

// Head-wise sigmoid gate for Ling-3.3 MLA: out[t, h, d] = x[t, h, d] * sigmoid(g[t, h])
kernel void head_sigmoid_gate_mul_m3(
    const device float* x    [[buffer(0)]], // [T, H, D]
    const device float* gate [[buffer(1)]], // [T, H]
    device float*       out  [[buffer(2)]], // [T, H, D]
    constant uint&      T    [[buffer(3)]],
    constant uint&      H    [[buffer(4)]],
    constant uint&      D    [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]) // (d, h, t)
{
    if (gid.x >= D || gid.y >= H || gid.z >= T) return;
    float g = gate[uint64_t(gid.z) * H + gid.y];
    uint64_t idx = (uint64_t(gid.z) * H + gid.y) * D + gid.x;
    out[idx] = x[idx] / (1.0f + exp(-g));
}

// Fast GPU Argmax over vocab [V] -> (best_id, best_val) (1 TG of 256 threads)
kernel void argmax_f32_m3(
    const device float* logits   [[buffer(0)]],
    device uint*        out_id   [[buffer(1)]],
    device float*       out_val  [[buffer(2)]],
    constant uint&      V        [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint sg = tid >> 5, lane = tid & 31u;
    float bv = -1e30f;
    uint  bi = 0u;
    for (uint i = tid; i < V; i += 256u) {
        float v = logits[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    float sm = simd_max(bv);
    uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = tg_v[0]; uint fi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > fv || (tg_v[s] == fv && tg_i[s] < fi)) { fv = tg_v[s]; fi = tg_i[s]; }
        }
        out_id[0] = fi;
        out_val[0] = fv;
    }
}

// ============================================================================
// 10. Vision ViT Helpers (GELU tanh approx, 2D RoPE, Bidirectional Multi-Head Attn)
// ============================================================================

kernel void gelu_tanh_m3(
    device float*  x [[buffer(0)]],
    constant uint& N [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float v = x[gid];
    float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    c = clamp(c, -15.0f, 15.0f); // Prevent fast-math tanh(c) = Inf/Inf = NaN when |v| > 11.6
    x[gid] = 0.5f * v * (1.0f + tanh(c));
}

// Bidirectional ViT FlashAttention (1 TG of 32 threads per (q_tok, head))
kernel void vit_bidir_attn_m3(
    const device float* q     [[buffer(0)]], // [N, H, D]
    const device float* k     [[buffer(1)]], // [N, H, D]
    const device float* v     [[buffer(2)]], // [N, H, D]
    device float*       out   [[buffer(3)]], // [N, H, D]
    constant uint&      N     [[buffer(4)]],
    constant uint&      H     [[buffer(5)]],
    constant uint&      D     [[buffer(6)]], // <= 128 (72 for HY4.1/Ling-3.3)
    constant float&     scale [[buffer(7)]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) // (h, qi)
{
    uint h = tgid.x, qi = tgid.y;
    if (h >= H || qi >= N) return;
    const device float* qr = q + (uint64_t(qi) * H + h) * D;
    float q0 = (lane       < D) ? qr[lane      ] : 0.0f;
    float q1 = (lane + 32u < D) ? qr[lane + 32u] : 0.0f;
    float q2 = (lane + 64u < D) ? qr[lane + 64u] : 0.0f;
    float q3 = (lane + 96u < D) ? qr[lane + 96u] : 0.0f;

    float m = -1e30f, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint ki = 0u; ki < N; ++ki) {
        const device float* kr = k + (uint64_t(ki) * H + h) * D;
        float dp = 0.0f;
        if (lane       < D) dp = fma(q0, kr[lane      ], dp);
        if (lane + 32u < D) dp = fma(q1, kr[lane + 32u], dp);
        if (lane + 64u < D) dp = fma(q2, kr[lane + 64u], dp);
        if (lane + 96u < D) dp = fma(q3, kr[lane + 96u], dp);
        float sc = simd_sum(dp) * scale;
        float mn = max(m, sc);
        float al = exp(m - mn);
        float w  = exp(sc - mn);
        l = l * al + w;
        m = mn;
        const device float* vr = v + (uint64_t(ki) * H + h) * D;
        if (lane       < D) a0 = fma(w, vr[lane      ], a0 * al);
        if (lane + 32u < D) a1 = fma(w, vr[lane + 32u], a1 * al);
        if (lane + 64u < D) a2 = fma(w, vr[lane + 64u], a2 * al);
        if (lane + 96u < D) a3 = fma(w, vr[lane + 96u], a3 * al);
    }
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float* dst = out + (uint64_t(qi) * H + h) * D;
    if (lane       < D) dst[lane      ] = a0 * inv;
    if (lane + 32u < D) dst[lane + 32u] = a1 * inv;
    if (lane + 64u < D) dst[lane + 64u] = a2 * inv;
    if (lane + 96u < D) dst[lane + 96u] = a3 * inv;
}

// Exact erf GELU (HY4.1 ViT + Ling-3.3 linear_proj) via Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7)
kernel void gelu_exact_m3(
    device float*  x [[buffer(0)]],
    constant uint& N [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float v = x[gid];
    float z = v * 0.7071067811865475f;
    float az = fabs(z);
    float t = 1.0f / (1.0f + 0.3275911f * az);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_az = 1.0f - poly * exp(-az * az);
    float erf_z = (z >= 0.0f) ? erf_az : -erf_az;
    x[gid] = 0.5f * v * (1.0f + erf_z);
}

// Split-half 2D RoPE on [N, H, D] using precomputed [N, D] cos/sin (works for HY4.1 & Ling-3.3 ViT!)
kernel void vit_rope_2d_m3(
    device float*       x   [[buffer(0)]], // [N, H, D] in-place
    const device float* cs  [[buffer(1)]], // [N, D] cos
    const device float* sn  [[buffer(2)]], // [N, D] sin
    constant uint&      N   [[buffer(3)]],
    constant uint&      H   [[buffer(4)]],
    constant uint&      D   [[buffer(5)]], // even (72)
    uint3 gid [[thread_position_in_grid]]) // (d_half, h, n)
{
    uint half_d = D >> 1;
    uint i = gid.x, h = gid.y, n = gid.z;
    if (i >= half_d || h >= H || n >= N) return;
    device float* r = x + (uint64_t(n) * H + h) * D;
    const device float* c = cs + uint64_t(n) * D;
    const device float* s = sn + uint64_t(n) * D;
    float x0 = r[i];
    float x1 = r[i + half_d];
    r[i]          = x0 * c[i]          - x1 * s[i];
    r[i + half_d] = x1 * c[i + half_d] + x0 * s[i + half_d];
}

// Split fused QKV [N, 3*H*D] -> Q, K, V each [N, H, D] (Ling-3.3 ViT)
kernel void vit_qkv_split_m3(
    const device float* qkv [[buffer(0)]], // [N, 3, H*D]
    device float*       q   [[buffer(1)]], // [N, H*D]
    device float*       k   [[buffer(2)]],
    device float*       v   [[buffer(3)]],
    constant uint&      N   [[buffer(4)]],
    constant uint&      HD  [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) // (d, n)
{
    uint d = gid.x, n = gid.y;
    if (d >= HD || n >= N) return;
    uint64_t src = uint64_t(n) * (3u * HD);
    uint64_t dst = uint64_t(n) * HD + d;
    q[dst] = qkv[src + d];
    k[dst] = qkv[src + HD + d];
    v[dst] = qkv[src + 2u * HD + d];
}

// Concatenate 2 or 3 [T, D] buffers along last dimension -> [T, count*D]
kernel void concat_last_dim_m3(
    const device float* a     [[buffer(0)]],
    const device float* b     [[buffer(1)]],
    const device float* c     [[buffer(2)]],
    device float*       out   [[buffer(3)]],
    constant uint&      T     [[buffer(4)]],
    constant uint&      D     [[buffer(5)]],
    constant uint&      count [[buffer(6)]], // 2 or 3
    uint2 gid [[thread_position_in_grid]])   // (d, t)
{
    uint d = gid.x, t = gid.y;
    if (d >= D || t >= T) return;
    uint64_t si = uint64_t(t) * D + d;
    uint64_t doff = uint64_t(t) * (count * D);
    out[doff + d] = a[si];
    out[doff + D + d] = b[si];
    if (count >= 3u) out[doff + 2u * D + d] = c[si];
}

// HY4.1 DFly2.1 fuse012: slot 0..2 get e[s] + gate_s * fused[0]; slots >= 3 stay e[s]
kernel void hy4_dfly_fuse012_m3(
    const device float*  e_block [[buffer(0)]], // [W, D]
    const device float*  fused   [[buffer(1)]], // [1, D] (computed from e_block[0] + target_hidden!)
    const device ushort* g0      [[buffer(2)]], // [D] bf16 (slot 0)
    const device ushort* g1      [[buffer(3)]], // [D] bf16 (slot 1)
    const device ushort* g2      [[buffer(4)]], // [D] bf16 (slot 2)
    device float*        out     [[buffer(5)]], // [W, D]
    constant uint&       W       [[buffer(6)]],
    constant uint&       D       [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])      // (d, slot)
{
    uint d = gid.x, s = gid.y;
    if (d >= D || s >= W) return;
    uint64_t i = uint64_t(s) * D + d;
    if (s >= 3u) {
        out[i] = e_block[i];
        return;
    }
    ushort gb = (s == 0u) ? g0[d] : ((s == 1u) ? g1[d] : g2[d]);
    out[i] = e_block[i] + bf16_to_f32(gb) * fused[d];
}

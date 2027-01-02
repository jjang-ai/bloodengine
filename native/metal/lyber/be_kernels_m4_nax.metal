// ============================================================================
// BloodEngine Metal 4.0 MPP / M5 GPU Neural Accelerator (NAX) Kernel Library
// Compiled SEPARATELY with `-std=metal4.0` into `be_kernels_m4_nax.metallib`.
// Never linked or compiled into Metal 3.2 builds (M1-M4 stay 100% clean).
// Loaded at runtime ONLY on Apple M5+ (gen >= 5, !force_metal3) AFTER passing
// both BF16 and INT8 numerical self-probes!
// ============================================================================
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct NaxGemmParams {
    uint M;
    uint N;
    uint K;
    uint x_is_bf16;   // 0=f32, 1=bf16
    uint y_is_bf16;   // 0=f32, 1=bf16
    uint has_bias;
    uint group_size;  // for affine Q8
    uint scales_is_bf16;
};

inline float load_bf16_u16(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort store_bf16_u16(float x) {
    uint u = as_type<uint>(x);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return ushort(u >> 16);
}

// ============================================================================
// 1. M5 NAX BF16 x BF16 -> FP32 Direct Device-Tensor GEMM via MPP matmul2d
// Computes C[M, N] = A[M, K] @ B[N, K]^T directly via hardware NAX streaming!
// Uses dynamic_extent K loop internally inside Apple's M5 NAX microarchitecture!
// ============================================================================
kernel void nax_gemm_bf16_m4(
    device bfloat*       A_ptr   [[buffer(0)]], // [M, K] -> tensor extents(K, M)
    device bfloat*       B_ptr   [[buffer(1)]], // [N, K] -> tensor extents(K, N), transposed
    const device ushort* bias    [[buffer(2)]], // [N] optional bf16
    device void*         C_ptr   [[buffer(3)]], // [M, N] float or bf16
    constant NaxGemmParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    // Direct non-owning device tensor views (zero threadgroup copy!)
    auto A = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A_ptr, dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto B = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        B_ptr, dextents<int32_t, 2>(int(p.K), int(p.N)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent),
        false,  // transpose_left
        true,   // transpose_right
        false,  // relaxed_precision
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, m0);
    auto mB = B.slice(0, n0);

    if (p.has_bias == 0u && p.y_is_bf16 == 0u) {
        auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            (device float*)C_ptr, dextents<int32_t, 2>(int(p.N), int(p.M)));
        auto mC = C.slice(n0, m0);
        op.run(mA, mB, mC);
        return;
    }

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);

    threadgroup float Cs[BM * BN];
    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        Cs, extents<int32_t, BN, BM>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < uint(BM * BN); e += 128u) {
        int r = int(e >> 6);
        int c = int(e & 63u);
        int gm = m0 + r;
        int gn = n0 + c;
        if (gm < int(p.M) && gn < int(p.N)) {
            float v = Cs[e];
            if (p.has_bias) v += load_bf16_u16(bias[gn]);
            if (p.y_is_bf16 == 1u) ((device ushort*)C_ptr)[gm * int(p.N) + gn] = store_bf16_u16(v);
            else if (p.y_is_bf16 == 2u) ((device float*)C_ptr)[gm * int(p.N) + gn] += v;
            else ((device float*)C_ptr)[gm * int(p.N) + gn] = v;
        }
    }
}

// ============================================================================
// 2. M5 NAX INT8 x INT8 -> INT32 -> FP32 Direct Device-Tensor GEMM via MPP
// ============================================================================
kernel void nax_gemm_int8_m4(
    device int8_t*       A_i8    [[buffer(0)]], // [M, K]
    const device float*  A_scale [[buffer(1)]], // [M]
    device int8_t*       B_i8    [[buffer(2)]], // [N, K]
    const device float*  B_scale [[buffer(3)]], // [N]
    device float*        C_f32   [[buffer(4)]], // [M, N]
    constant NaxGemmParams& p    [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_i8, dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_i8, dextents<int32_t, 2>(int(p.K), int(p.N)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, m0);
    auto mB = B.slice(0, n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, cT);

    threadgroup int32_t Cs[BM * BN];
    auto tC = tensor<threadgroup int32_t, extents<int32_t, BN, BM>, tensor_inline>(
        Cs, extents<int32_t, BN, BM>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < uint(BM * BN); e += 128u) {
        int r = int(e >> 6);
        int c = int(e & 63u);
        int gm = m0 + r;
        int gn = n0 + c;
        if (gm < int(p.M) && gn < int(p.N)) {
            C_f32[gm * int(p.N) + gn] = float(Cs[e]) * A_scale[gm] * B_scale[gn];
        }
    }
}

// ============================================================================
// 3. M5 NAX Affine Q8 Prefill GEMM (16 KB TG union for 2x occupancy + hoisted
//    group scale/bias + 128-bit uint4 coalesced weight loads -> MPP matmul2d!)
// ============================================================================
kernel void nax_gemm_affine_q8_m4(
    const device void*   A_ptr   [[buffer(0)]], // [M, K] f32 or bf16
    const device uint*   W_ptr   [[buffer(1)]], // [N, K/4] uint32 packed 8-bit
    const device ushort* sc_ptr  [[buffer(2)]], // [N, K/group_size]
    const device ushort* bi_ptr  [[buffer(3)]], // [N, K/group_size]
    const device ushort* bias    [[buffer(4)]], // [N] optional bf16
    device void*         C_ptr   [[buffer(5)]], // [M, N] f32 or bf16
    constant NaxGemmParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;

    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    const uint wpr  = p.K >> 2;
    const uint gs   = p.group_size;
    const uint gpr  = p.K / gs;
    const bool gs64 = (gs == 64u);
    const bool is_bf = (p.scales_is_bf16 != 0u);

    // Union aliases As+Bs (16 KB) with Cs (16 KB) -> 16 KB TG SRAM (2x occupancy!)
    union SharedMem {
        struct {
            bfloat As[BM * BK];
            bfloat Bs[BN * BK];
        } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    // 128 threads over 64x64: r_row = tid>>1 (0..63), hk = tid&1 (0 or 32 -> 32 elems/thread!)
    uint r_row = tid >> 1;
    uint k_sub = (tid & 1u) * 32u;
    int  gm_r  = m0 + int(r_row);
    int  gn_r  = n0 + int(r_row);
    bool a_in  = (gm_r < int(p.M));
    bool b_in  = (gn_r < int(p.N));

    for (uint k0 = 0u; k0 < p.K; k0 += uint(BK)) {
        uint gk0 = k0 + k_sub;
        threadgroup bfloat* dstA = smem.ab.As + r_row * 64u + k_sub;
        if (a_in && gk0 + 32u <= p.K) {
            if (p.x_is_bf16 == 1u) {
                const device ushort4* a4 = (const device ushort4*)(((const device ushort*)A_ptr) + uint64_t(gm_r) * p.K + gk0);
                #pragma unroll
                for (uint v = 0u; v < 8u; ++v) {
                    ushort4 uv = a4[v];
                    dstA[v * 4u + 0u] = as_type<bfloat>(uv.x);
                    dstA[v * 4u + 1u] = as_type<bfloat>(uv.y);
                    dstA[v * 4u + 2u] = as_type<bfloat>(uv.z);
                    dstA[v * 4u + 3u] = as_type<bfloat>(uv.w);
                }
            } else {
                const device float4* a4 = (const device float4*)(((const device float*)A_ptr) + uint64_t(gm_r) * p.K + gk0);
                #pragma unroll
                for (uint v = 0u; v < 8u; ++v) {
                    float4 fv = a4[v];
                    dstA[v * 4u + 0u] = bfloat(fv.x);
                    dstA[v * 4u + 1u] = bfloat(fv.y);
                    dstA[v * 4u + 2u] = bfloat(fv.z);
                    dstA[v * 4u + 3u] = bfloat(fv.w);
                }
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) {
                uint gk = gk0 + j;
                float av = (a_in && gk < p.K)
                    ? ((p.x_is_bf16 == 1u)
                        ? load_bf16_u16(((const device ushort*)A_ptr)[uint64_t(gm_r) * p.K + gk])
                        : ((const device float*)A_ptr)[uint64_t(gm_r) * p.K + gk])
                    : 0.0f;
                dstA[j] = bfloat(av);
            }
        }

        threadgroup bfloat* dstB = smem.ab.Bs + r_row * 64u + k_sub;
        if (b_in && gk0 + 32u <= p.K && gs64) {
            uint gi = uint(gn_r) * gpr + (k0 >> 6);
            float sc = is_bf ? load_bf16_u16(sc_ptr[gi]) : float(as_type<half>(sc_ptr[gi]));
            float bi = is_bf ? load_bf16_u16(bi_ptr[gi]) : float(as_type<half>(bi_ptr[gi]));
            const device uint4* w4 = (const device uint4*)(W_ptr + uint64_t(gn_r) * wpr + (gk0 >> 2));
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                uint4 words = w4[q];
                uint ws[4] = {words.x, words.y, words.z, words.w};
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    float4 f = fma(float4(as_type<uchar4>(ws[w])), sc, bi);
                    uint base = q * 16u + w * 4u;
                    dstB[base + 0u] = bfloat(f.x);
                    dstB[base + 1u] = bfloat(f.y);
                    dstB[base + 2u] = bfloat(f.z);
                    dstB[base + 3u] = bfloat(f.w);
                }
            }
        } else {
            for (uint w = 0u; w < 8u; ++w) {
                uint gk = gk0 + w * 4u;
                if (b_in && gk + 3u < p.K) {
                    uint pw = W_ptr[uint64_t(gn_r) * wpr + (gk >> 2)];
                    uint gi = uint(gn_r) * gpr + (gk / gs);
                    float sc = is_bf ? load_bf16_u16(sc_ptr[gi]) : float(as_type<half>(sc_ptr[gi]));
                    float bi = is_bf ? load_bf16_u16(bi_ptr[gi]) : float(as_type<half>(bi_ptr[gi]));
                    dstB[w * 4u + 0u] = bfloat(fma(float( pw        & 0xFFu), sc, bi));
                    dstB[w * 4u + 1u] = bfloat(fma(float((pw >>  8) & 0xFFu), sc, bi));
                    dstB[w * 4u + 2u] = bfloat(fma(float((pw >> 16) & 0xFFu), sc, bi));
                    dstB[w * 4u + 3u] = bfloat(fma(float((pw >> 24) & 0xFFu), sc, bi));
                } else {
                    dstB[w * 4u + 0u] = bfloat(0.0f);
                    dstB[w * 4u + 1u] = bfloat(0.0f);
                    dstB[w * 4u + 2u] = bfloat(0.0f);
                    dstB[w * 4u + 3u] = bfloat(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < uint(BM * BN); e += 128u) {
        int r = int(e >> 6);
        int c = int(e & 63u);
        int gm = m0 + r;
        int gn = n0 + c;
        if (gm < int(p.M) && gn < int(p.N)) {
            float v = smem.Cs[e];
            if (p.has_bias) v += load_bf16_u16(bias[gn]);
            if (p.y_is_bf16 == 1u) ((device ushort*)C_ptr)[gm * int(p.N) + gn] = store_bf16_u16(v);
            else if (p.y_is_bf16 == 2u) ((device float*)C_ptr)[gm * int(p.N) + gn] += v;
            else ((device float*)C_ptr)[gm * int(p.N) + gn] = v;
        }
    }
}

// High-throughput BM=128, BN=64, BK=64 M5 NAX Affine-Q8 GEMM (gs=64):
// Reuses each dequantized 64x64 Q8 weight tile across 2x 64-row M tiles (2x less W bandwidth & dequant!).
// Grid: (ceil(N/64), ceil(M/128), 1), TG: (128, 1, 1), TG SRAM = 24 KiB (<= 32 KiB).
kernel void nax_gemm_affine_q8_bm128_m4(
    const device void*   A_ptr   [[buffer(0)]], // [M, K] f32 or bf16
    const device uint*   W_ptr   [[buffer(1)]], // [N, K/4] uint32 packed 8-bit
    const device ushort* sc_ptr  [[buffer(2)]], // [N, K/64]
    const device ushort* bi_ptr  [[buffer(3)]], // [N, K/64]
    const device ushort* bias    [[buffer(4)]], // [N] optional bf16
    device void*         C_ptr   [[buffer(5)]], // [M, N] f32 or bf16
    constant NaxGemmParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;

    int m0 = int(tgid.y) * 128;
    int m1 = m0 + 64;
    int n0 = int(tgid.x) * BN;
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    const uint wpr   = p.K >> 2;
    const uint gpr   = p.K >> 6;
    const bool is_bf = (p.scales_is_bf16 != 0u);

    // 24 KiB total: As0 (8 KiB) + As1 (8 KiB) + Bs (8 KiB) <= 32 KiB; aliased with Cs (16 KiB)
    union SharedMem128 {
        struct {
            bfloat As0[BM * BK];
            bfloat As1[BM * BK];
            bfloat Bs[BN * BK];
        } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem128 smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As0, extents<int32_t, BK, BM>());
    auto tA1 = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As1, extents<int32_t, BK, BM>());
    auto tB  = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());

    auto cT0 = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto cT1 = op.get_destination_cooperative_tensor<decltype(tA1), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) {
        if (cT0.is_valid_element(i)) { cT0[i] = 0.0f; cT1[i] = 0.0f; }
    }

    uint r_row = tid >> 1;
    uint k_sub = (tid & 1u) * 32u;
    int  gm0   = m0 + int(r_row);
    int  gm1   = m1 + int(r_row);
    int  gn_r  = n0 + int(r_row);
    bool a0_in = (gm0 < int(p.M));
    bool a1_in = (gm1 < int(p.M));
    bool b_in  = (gn_r < int(p.N));
    bool has_m1 = (m1 < int(p.M));

    for (uint k0 = 0u; k0 < p.K; k0 += uint(BK)) {
        uint gk0 = k0 + k_sub;
        threadgroup bfloat* dstA0 = smem.ab.As0 + r_row * 64u + k_sub;
        threadgroup bfloat* dstA1 = smem.ab.As1 + r_row * 64u + k_sub;
        if (gk0 + 32u <= p.K) {
            if (a0_in) {
                const device float4* a4 = (const device float4*)(((const device float*)A_ptr) + uint64_t(gm0) * p.K + gk0);
                #pragma unroll
                for (uint v = 0u; v < 8u; ++v) {
                    float4 fv = a4[v];
                    dstA0[v * 4u + 0u] = bfloat(fv.x); dstA0[v * 4u + 1u] = bfloat(fv.y);
                    dstA0[v * 4u + 2u] = bfloat(fv.z); dstA0[v * 4u + 3u] = bfloat(fv.w);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 32u; ++j) dstA0[j] = bfloat(0.0f);
            }
            if (a1_in) {
                const device float4* a4 = (const device float4*)(((const device float*)A_ptr) + uint64_t(gm1) * p.K + gk0);
                #pragma unroll
                for (uint v = 0u; v < 8u; ++v) {
                    float4 fv = a4[v];
                    dstA1[v * 4u + 0u] = bfloat(fv.x); dstA1[v * 4u + 1u] = bfloat(fv.y);
                    dstA1[v * 4u + 2u] = bfloat(fv.z); dstA1[v * 4u + 3u] = bfloat(fv.w);
                }
            } else if (has_m1) {
                #pragma unroll
                for (uint j = 0u; j < 32u; ++j) dstA1[j] = bfloat(0.0f);
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) {
                uint gk = gk0 + j;
                dstA0[j] = (a0_in && gk < p.K) ? bfloat(((const device float*)A_ptr)[uint64_t(gm0) * p.K + gk]) : bfloat(0.0f);
                if (has_m1) dstA1[j] = (a1_in && gk < p.K) ? bfloat(((const device float*)A_ptr)[uint64_t(gm1) * p.K + gk]) : bfloat(0.0f);
            }
        }

        threadgroup bfloat* dstB = smem.ab.Bs + r_row * 64u + k_sub;
        if (b_in && gk0 + 32u <= p.K) {
            uint gi = uint(gn_r) * gpr + (k0 >> 6);
            float sc = is_bf ? load_bf16_u16(sc_ptr[gi]) : float(as_type<half>(sc_ptr[gi]));
            float bi = is_bf ? load_bf16_u16(bi_ptr[gi]) : float(as_type<half>(bi_ptr[gi]));
            const device uint4* w4 = (const device uint4*)(W_ptr + uint64_t(gn_r) * wpr + (gk0 >> 2));
            #pragma unroll
            for (uint q = 0u; q < 2u; ++q) {
                uint4 words = w4[q];
                uint ws[4] = {words.x, words.y, words.z, words.w};
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    float4 f = fma(float4(as_type<uchar4>(ws[w])), sc, bi);
                    uint base = q * 16u + w * 4u;
                    dstB[base + 0u] = bfloat(f.x);
                    dstB[base + 1u] = bfloat(f.y);
                    dstB[base + 2u] = bfloat(f.z);
                    dstB[base + 3u] = bfloat(f.w);
                }
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA0, tB, cT0);
        if (has_m1) op.run(tA1, tB, cT1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cT0.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < uint(BM * BN); e += 128u) {
        int r = int(e >> 6), c = int(e & 63u);
        int gm = m0 + r, gn = n0 + c;
        if (gm < int(p.M) && gn < int(p.N)) {
            float v = smem.Cs[e];
            if (p.has_bias) v += load_bf16_u16(bias[gn]);
            if (p.y_is_bf16 == 1u) ((device ushort*)C_ptr)[gm * int(p.N) + gn] = store_bf16_u16(v);
            else if (p.y_is_bf16 == 2u) ((device float*)C_ptr)[gm * int(p.N) + gn] += v;
            else ((device float*)C_ptr)[gm * int(p.N) + gn] = v;
        }
    }
    if (has_m1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cT1.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < uint(BM * BN); e += 128u) {
            int r = int(e >> 6), c = int(e & 63u);
            int gm = m1 + r, gn = n0 + c;
            if (gm < int(p.M) && gn < int(p.N)) {
                float v = smem.Cs[e];
                if (p.has_bias) v += load_bf16_u16(bias[gn]);
                if (p.y_is_bf16 == 1u) ((device ushort*)C_ptr)[gm * int(p.N) + gn] = store_bf16_u16(v);
                else if (p.y_is_bf16 == 2u) ((device float*)C_ptr)[gm * int(p.N) + gn] += v;
                else ((device float*)C_ptr)[gm * int(p.N) + gn] = v;
            }
        }
    }
}

// ============================================================================
// 3b. M5 NAX Batched Flash-MLA Prefill (BQ=16, BK=64, D=512, PE=64)
// 16x less KV DRAM bandwidth + hardware M5 NAX matmul2d for both Q@K^T & P@V!
// Zero global memory spill: all 8 D-blocks of O[16, 512] stay in cO registers!
// Grid: (H, ceil(T / 16), 1), TG: (128, 1, 1)
// ============================================================================
struct MlaAttnParamsM4 {
    uint  T;
    uint  H;
    uint  kv_dim;      // 512
    uint  pe_dim;      // 64
    uint  q_stride;    // nope+rope
    uint  rope_offset; // nope
    uint  q_pos0;      // logical position of token 0 in this chunk
    uint  kv_len;      // total logical tokens now in cache
    uint  max_seq;     // cache ring size (for SWA wrap)
    uint  swa_window;  // 0 = full causal; >0 = sliding window
    uint  quant_q8;    // 0 = BF16 c_kv, 1 = Q8 c_kv
    uint  has_sink;    // 1 = learnable_sink_param
    uint  use_sparse;  // 0 = dense causal/SWA, 2 = full bidirectional
    uint  sparse_k;
    float scale;
};

kernel void nax_mla_flash_prefill_m4(
    const device float*  q_abs          [[buffer(0)]], // [T, H, 512]
    const device float*  q_full         [[buffer(1)]], // [T, H, q_stride]
    const device ushort* cache_ckv_bf16 [[buffer(2)]], // [max_seq, 512]
    const device char*   cache_ckv_q8   [[buffer(3)]], // [max_seq, 512]
    const device float*  cache_ckv_sc   [[buffer(4)]], // [max_seq]
    const device ushort* cache_kpe_bf16 [[buffer(5)]], // [max_seq, 64]
    const device float*  sink_param     [[buffer(6)]], // [H]
    device float*        out_lat        [[buffer(7)]], // [T, H, 512]
    constant MlaAttnParamsM4& p         [[buffer(8)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) // (h, t_blk)
{
    constexpr int BQ = 16;
    constexpr int BK = 64;
    constexpr int BD = 64;

    uint h  = tgid.x;
    uint t0 = tgid.y * uint(BQ);
    if (h >= p.H || t0 >= p.T) return;

    uint q_cnt = min(uint(BQ), p.T - t0);
    uint q_pos_min = p.q_pos0 + t0;
    uint q_pos_max = p.q_pos0 + t0 + q_cnt - 1u;

    uint k_start = 0u;
    uint k_end   = (p.use_sparse == 2u) ? p.kv_len : min(p.kv_len, q_pos_max + 1u);
    if (p.swa_window > 0u && q_pos_min + 1u > p.swa_window) {
        k_start = q_pos_min + 1u - p.swa_window;
    }

    union TileMem {
        struct {
            bfloat Qs[BQ * BD]; // 2 KB
            bfloat Ks[BK * BD]; // 8 KB
        } qk;
        float Ss[BQ * BK];      // 4 KB
    };
    threadgroup TileMem tm;
    threadgroup bfloat Ps[BQ * BK]; // 2 KB
    threadgroup float tg_m[BQ];
    threadgroup float tg_l[BQ];
    threadgroup float tg_alpha[BQ];

    if (tid < uint(BQ)) {
        tg_m[tid] = p.has_sink ? sink_param[h] : -1e30f;
        tg_l[tid] = p.has_sink ? 1.0f : 0.0f;
        tg_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, BK, BD, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, BD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, BD, BQ>, tensor_inline>(
        tm.qk.Qs, extents<int32_t, BD, BQ>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, BD, BK>, tensor_inline>(
        tm.qk.Ks, extents<int32_t, BD, BK>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, BK, BQ>, tensor_inline>(
        Ps, extents<int32_t, BK, BQ>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, BD, BK>, tensor_inline>(
        tm.qk.Ks, extents<int32_t, BD, BK>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO2 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO3 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO4 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO5 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO6 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO7 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();

    #define ZERO_CO(cO) \
        do { \
            _Pragma("clang loop unroll(full)") \
            for (unsigned short _i = 0; _i < (cO).get_capacity(); ++_i) { \
                if ((cO).is_valid_element(_i)) (cO)[_i] = 0.0f; \
            } \
        } while (0)
    ZERO_CO(cO0); ZERO_CO(cO1); ZERO_CO(cO2); ZERO_CO(cO3);
    ZERO_CO(cO4); ZERO_CO(cO5); ZERO_CO(cO6); ZERO_CO(cO7);

    uint r_k  = tid >> 1;
    uint hk_k = (tid & 1u) * 32u;
    uint r_q  = tid >> 3;
    uint c_q  = (tid & 7u) * 8u;

    auto load_k_tile = [&](uint k0, uint d_off) {
        uint k_pos = k0 + r_k;
        threadgroup bfloat* dst = tm.qk.Ks + r_k * 64u + hk_k;
        if (k_pos < k_end) {
            uint slot = (p.swa_window > 0u) ? (k_pos % p.max_seq) : k_pos;
            if (!p.quant_q8) {
                const device ushort4* src = (const device ushort4*)(cache_ckv_bf16 + uint64_t(slot) * 512u + d_off + hk_k);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    ushort4 u = src[j];
                    dst[j * 4u + 0u] = as_type<bfloat>(u.x);
                    dst[j * 4u + 1u] = as_type<bfloat>(u.y);
                    dst[j * 4u + 2u] = as_type<bfloat>(u.z);
                    dst[j * 4u + 3u] = as_type<bfloat>(u.w);
                }
            } else {
                float sc = cache_ckv_sc[slot];
                const device char4* src = (const device char4*)(cache_ckv_q8 + uint64_t(slot) * 512u + d_off + hk_k);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    float4 fv = float4(src[j]) * sc;
                    dst[j * 4u + 0u] = bfloat(fv.x);
                    dst[j * 4u + 1u] = bfloat(fv.y);
                    dst[j * 4u + 2u] = bfloat(fv.z);
                    dst[j * 4u + 3u] = bfloat(fv.w);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dst[j] = bfloat(0.0f);
        }
    };

    for (uint k0 = k_start; k0 < k_end; k0 += uint(BK)) {
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }

        for (uint d_off = 0u; d_off < 512u; d_off += 64u) {
            threadgroup bfloat* dstQ = tm.qk.Qs + r_q * 64u + c_q;
            if (r_q < q_cnt) {
                const device float4* srcQ = (const device float4*)(q_abs + (uint64_t(t0 + r_q) * p.H + h) * 512u + d_off + c_q);
                float4 a = srcQ[0], b = srcQ[1];
                dstQ[0] = bfloat(a.x); dstQ[1] = bfloat(a.y); dstQ[2] = bfloat(a.z); dstQ[3] = bfloat(a.w);
                dstQ[4] = bfloat(b.x); dstQ[5] = bfloat(b.y); dstQ[6] = bfloat(b.z); dstQ[7] = bfloat(b.w);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) dstQ[j] = bfloat(0.0f);
            }
            load_k_tile(k0, d_off);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // PE tile (64 dims)
        {
            threadgroup bfloat* dstQ = tm.qk.Qs + r_q * 64u + c_q;
            if (r_q < q_cnt) {
                const device float4* srcQ = (const device float4*)(q_full + (uint64_t(t0 + r_q) * p.H + h) * p.q_stride + p.rope_offset + c_q);
                float4 a = srcQ[0], b = srcQ[1];
                dstQ[0] = bfloat(a.x); dstQ[1] = bfloat(a.y); dstQ[2] = bfloat(a.z); dstQ[3] = bfloat(a.w);
                dstQ[4] = bfloat(b.x); dstQ[5] = bfloat(b.y); dstQ[6] = bfloat(b.z); dstQ[7] = bfloat(b.w);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) dstQ[j] = bfloat(0.0f);
            }
            uint k_pos = k0 + r_k;
            threadgroup bfloat* dstK = tm.qk.Ks + r_k * 64u + hk_k;
            if (k_pos < k_end) {
                uint slot = (p.swa_window > 0u) ? (k_pos % p.max_seq) : k_pos;
                const device ushort4* srcK = (const device ushort4*)(cache_kpe_bf16 + uint64_t(slot) * 64u + hk_k);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    ushort4 u = srcK[j];
                    dstK[j * 4u + 0u] = as_type<bfloat>(u.x);
                    dstK[j * 4u + 1u] = as_type<bfloat>(u.y);
                    dstK[j * 4u + 2u] = as_type<bfloat>(u.z);
                    dstK[j * 4u + 3u] = as_type<bfloat>(u.w);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 32u; ++j) dstK[j] = bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto tS = tensor<threadgroup float, extents<int32_t, BK, BQ>, tensor_inline>(
            tm.Ss, extents<int32_t, BK, BQ>());
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint q_pos = p.q_pos0 + t0 + r_q;
            bool q_valid = (r_q < q_cnt);
            float sc_vals[8];
            float m_part = -1e30f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint kk = c_q + j;
                uint k_pos = k0 + kk;
                bool valid = q_valid && (k_pos < k_end) &&
                             (p.use_sparse == 2u || k_pos <= q_pos) &&
                             (p.swa_window == 0u || k_pos + p.swa_window > q_pos);
                float v = valid ? (tm.Ss[r_q * 64u + kk] * p.scale) : -1e30f;
                sc_vals[j] = v;
                m_part = max(m_part, v);
            }
            m_part = max(m_part, simd_shuffle_xor(m_part, 1u));
            m_part = max(m_part, simd_shuffle_xor(m_part, 2u));
            m_part = max(m_part, simd_shuffle_xor(m_part, 4u));

            float m_old = tg_m[r_q];
            float m_new = max(m_old, m_part);
            float alpha = (m_old > -1e29f && m_new > -1e29f) ? exp(m_old - m_new) : 0.0f;

            float l_part = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint kk = c_q + j;
                float pv = (sc_vals[j] > -1e29f) ? exp(sc_vals[j] - m_new) : 0.0f;
                Ps[r_q * 64u + kk] = bfloat(pv);
                l_part += pv;
            }
            l_part += simd_shuffle_xor(l_part, 1u);
            l_part += simd_shuffle_xor(l_part, 2u);
            l_part += simd_shuffle_xor(l_part, 4u);

            if ((tid & 7u) == 0u) {
                tg_alpha[r_q] = alpha;
                tg_m[r_q] = m_new;
                tg_l[r_q] = tg_l[r_q] * alpha + l_part;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #define STEP_PV(cO, d_off) \
            do { \
                _Pragma("clang loop unroll(full)") \
                for (unsigned short _i = 0; _i < (cO).get_capacity(); ++_i) { \
                    if ((cO).is_valid_element(_i)) { \
                        auto _idx = (cO).get_multidimensional_index(_i); \
                        (cO)[_i] *= tg_alpha[_idx[1]]; \
                    } \
                } \
                load_k_tile(k0, d_off); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                op_pv.run(tP, tV, (cO)); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            } while (0)

        STEP_PV(cO0,   0u); STEP_PV(cO1,  64u); STEP_PV(cO2, 128u); STEP_PV(cO3, 192u);
        STEP_PV(cO4, 256u); STEP_PV(cO5, 320u); STEP_PV(cO6, 384u); STEP_PV(cO7, 448u);
        #undef STEP_PV
    }
    #undef ZERO_CO

    auto tOut = tensor<threadgroup float, extents<int32_t, BD, BQ>, tensor_inline>(
        tm.Ss, extents<int32_t, BD, BQ>());

    #define STORE_CO(cO, d_off) \
        do { \
            (cO).store(tOut); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (r_q < q_cnt) { \
                float inv_l = (tg_l[r_q] > 0.0f) ? (1.0f / tg_l[r_q]) : 0.0f; \
                device float* dst = out_lat + (uint64_t(t0 + r_q) * p.H + h) * 512u + (d_off) + c_q; \
                _Pragma("unroll") \
                for (uint _j = 0u; _j < 8u; ++_j) { \
                    dst[_j] = tm.Ss[r_q * 64u + c_q + _j] * inv_l; \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } while (0)

    STORE_CO(cO0,   0u); STORE_CO(cO1,  64u); STORE_CO(cO2, 128u); STORE_CO(cO3, 192u);
    STORE_CO(cO4, 256u); STORE_CO(cO5, 320u); STORE_CO(cO6, 384u); STORE_CO(cO7, 448u);
    #undef STORE_CO
}

// ============================================================================
// 4. Batched M5 NAX Absorbed MLA Q-Projection (all H heads in ONE dispatch!)
// q_abs[t, h, 512] = q_nope[t, h, nope_dim] @ W_k_b[h, nope_dim, 512]
// Grid: (kv_dim / 64, ceil(T / 64), H), TG: (128, 1, 1)
// ============================================================================
struct NaxMlaProjParams {
    uint T;
    uint H;
    uint nope_dim;
    uint v_dim;
    uint kv_dim;
    uint q_stride;
};

kernel void nax_mla_absorb_q_m4(
    const device float*  q_full  [[buffer(0)]], // [T, H, q_stride]
    device bfloat*       kv_b    [[buffer(1)]], // [H, nope+v, kv_dim] bf16
    device float*        q_abs   [[buffer(2)]], // [T, H, kv_dim]
    constant NaxMlaProjParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    int n0 = int(tgid.x) * BN;
    int m0 = int(tgid.y) * BM;
    uint h = tgid.z;
    if (m0 >= int(p.T) || n0 >= int(p.kv_dim) || h >= p.H) return;

    device bfloat* W_h = kv_b + uint64_t(h) * uint64_t(p.nope_dim + p.v_dim) * uint64_t(p.kv_dim);
    auto B = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        W_h, dextents<int32_t, 2>(int(p.kv_dim), int(p.nope_dim)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK,
        false, // transpose_left
        false, // transpose_right (W_h is [nope_dim, kv_dim]!)
        false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat As[BM * BK];
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        As, extents<int32_t, BK, BM>());
    auto mB0 = B.slice(n0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(mB0), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (int k0 = 0; k0 < int(p.nope_dim); k0 += BK) {
        for (uint e4 = tid; e4 < uint((BM * BK) / 4); e4 += 128u) {
            uint base_e = e4 << 2;
            int r = int(base_e >> 6);
            int c = int(base_e & 63u);
            int gm = m0 + r;
            int gk = k0 + c;
            if (gm < int(p.T) && gk + 3 < int(p.nope_dim)) {
                const device float4* src = (const device float4*)(q_full + (uint64_t(gm) * p.H + h) * p.q_stride + gk);
                float4 v = src[0];
                As[base_e + 0u] = bfloat(v.x);
                As[base_e + 1u] = bfloat(v.y);
                As[base_e + 2u] = bfloat(v.z);
                As[base_e + 3u] = bfloat(v.w);
            } else {
                for (int u = 0; u < 4; ++u) {
                    As[base_e + uint(u)] = (gm < int(p.T) && gk + u < int(p.nope_dim))
                        ? bfloat(q_full[(uint64_t(gm) * p.H + h) * p.q_stride + gk + u]) : bfloat(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mB = B.slice(n0, k0);
        op.run(tA, mB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[BM * BN];
    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        Cs, extents<int32_t, BN, BM>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < uint(BM * BN); e += 128u) {
        int r = int(e >> 6), c = int(e & 63u);
        int gm = m0 + r, gn = n0 + c;
        if (gm < int(p.T) && gn < int(p.kv_dim)) {
            if (p.T >= 32u && p.kv_dim == 512u) {
                ((device bfloat*)q_abs)[(uint64_t(gm) * p.H + h) * p.kv_dim + gn] = bfloat(Cs[e]);
            } else {
                q_abs[(uint64_t(gm) * p.H + h) * p.kv_dim + gn] = Cs[e];
            }
        }
    }
}

// ============================================================================
// 5. Batched M5 NAX Absorbed MLA Output Unembed (all H heads in ONE dispatch!)
// out[t, h, v_dim] = attn_lat[t, h, 512] @ W_v_b[h, v_dim, 512]^T
// Grid: (v_dim / 64, ceil(T / 64), H), TG: (128, 1, 1)
// ============================================================================
kernel void nax_mla_unembed_out_m4(
    const device float*  attn_lat [[buffer(0)]], // [T, H, kv_dim]
    device bfloat*       kv_b     [[buffer(1)]], // [H, nope+v, kv_dim] bf16
    device float*        out      [[buffer(2)]], // [T, H, v_dim]
    constant NaxMlaProjParams& p  [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    int n0 = int(tgid.x) * BN;
    int m0 = int(tgid.y) * BM;
    uint h = tgid.z;
    if (m0 >= int(p.T) || n0 >= int(p.v_dim) || h >= p.H) return;

    device bfloat* W_v = kv_b + (uint64_t(h) * uint64_t(p.nope_dim + p.v_dim) + uint64_t(p.nope_dim)) * uint64_t(p.kv_dim);
    auto B = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        W_v, dextents<int32_t, 2>(int(p.kv_dim), int(p.v_dim)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK,
        false, // transpose_left
        true,  // transpose_right (W_v is [v_dim, kv_dim]!)
        false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat As[BM * BK];
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        As, extents<int32_t, BK, BM>());
    auto mB0 = B.slice(0, n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(mB0), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (int k0 = 0; k0 < int(p.kv_dim); k0 += BK) {
        for (uint e4 = tid; e4 < uint((BM * BK) / 4); e4 += 128u) {
            uint base_e = e4 << 2;
            int r = int(base_e >> 6);
            int c = int(base_e & 63u);
            int gm = m0 + r;
            int gk = k0 + c;
            if (gm < int(p.T) && gk + 3 < int(p.kv_dim)) {
                const device float4* src = (const device float4*)(attn_lat + (uint64_t(gm) * p.H + h) * p.kv_dim + gk);
                float4 v = src[0];
                As[base_e + 0u] = bfloat(v.x);
                As[base_e + 1u] = bfloat(v.y);
                As[base_e + 2u] = bfloat(v.z);
                As[base_e + 3u] = bfloat(v.w);
            } else {
                for (int u = 0; u < 4; ++u) {
                    As[base_e + uint(u)] = (gm < int(p.T) && gk + u < int(p.kv_dim))
                        ? bfloat(attn_lat[(uint64_t(gm) * p.H + h) * p.kv_dim + gk + u]) : bfloat(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mB = B.slice(k0, n0);
        op.run(tA, mB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[BM * BN];
    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        Cs, extents<int32_t, BN, BM>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < uint(BM * BN); e += 128u) {
        int r = int(e >> 6), c = int(e & 63u);
        int gm = m0 + r, gn = n0 + c;
        if (gm < int(p.T) && gn < int(p.v_dim)) {
            out[(uint64_t(gm) * p.H + h) * p.v_dim + gn] = Cs[e];
        }
    }
}

// ============================================================================
// 6. M5 NAX Grouped MoE Kernels (BM=16, BN=64, BK=64, 10 KB TG SRAM union!)
// BM=16 halves accumulator register pressure (2x occupancy!) and matches avg
// MoE bucket fill (HY4.1 avg=16, Ling-3.3 avg=8 at T=512). Supports:
//   - JANGH3 (pre-rotated H32 + 8-entry constant LUT!)
//   - MLX Affine Q4, Q3, Q2 (group_size=64, exact MLX bit packing!)
//   - JANGT15 (Ling-3.3 trellis)
// ============================================================================

struct MoEBucket16M4 {
    uint expert_id;
    uint count;
    uint slots[16];
};

struct JangH3MoEParamsM4 {
    uint  T, top_k, K, I;
    float swiglu_lim;
    uint  x_is_bf16, y_is_bf16;
};

struct AffineMoEParamsM4 {
    uint  top_k, K, I, fused_gu;
    float limit;
};

struct JangTProjParamsM4 {
    uint  T, top_k, N, K, words_per_row, k_mode, mult;
    float mu0, mu1, isd0, isd1;
    uint  has_cs, n_out, x_is_bf16, y_is_bf16;
    float swiglu_lim;
};

constant bfloat JANGH3_LUT[8] = {
    bfloat(-2.1467249393463135f),
    bfloat(-1.359375f),
    bfloat(-0.746025025844574f),
    bfloat(-0.23707500100135803f),
    bfloat( 0.23707500100135803f),
    bfloat( 0.746025025844574f),
    bfloat( 1.359375f),
    bfloat( 2.1467249393463135f)
};

inline float silu_m4(float x) { return x / (1.0f + exp(-x)); }

inline float clamped_swiglu_m4(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = min(gate, limit);
        up = clamp(up, -limit, limit);
    }
    return silu_m4(gate) * up;
}

inline void jangh3_unpack32_bf16(uint w0, uint w1, uint w2, threadgroup bfloat* dst) {
    #pragma unroll
    for (uint i = 0u; i < 10u; ++i) dst[i] = JANGH3_LUT[(w0 >> (i * 3u)) & 7u];
    dst[10] = JANGH3_LUT[((w0 >> 30) | ((w1 & 1u) << 2)) & 7u];
    #pragma unroll
    for (uint i = 0u; i < 10u; ++i) dst[11u + i] = JANGH3_LUT[(w1 >> (1u + i * 3u)) & 7u];
    dst[21] = JANGH3_LUT[((w1 >> 31) | ((w2 & 3u) << 1)) & 7u];
    #pragma unroll
    for (uint i = 0u; i < 10u; ++i) dst[22u + i] = JANGH3_LUT[(w2 >> (2u + i * 3u)) & 7u];
}

inline void load_affine_q4_32_bf16(
    const device uint* W_row, ushort sc_bits, ushort bi_bits,
    uint word_off, threadgroup bfloat* dst)
{
    float sc = load_bf16_u16(sc_bits);
    float bi = load_bf16_u16(bi_bits);
    uint4 words = *(const device uint4*)(W_row + word_off);
    uint ws[4] = {words.x, words.y, words.z, words.w};
    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        uint pw = ws[w];
        uint base = w * 8u;
        dst[base + 0u] = bfloat(fma(float( pw        & 0xFu), sc, bi));
        dst[base + 1u] = bfloat(fma(float((pw >>  4) & 0xFu), sc, bi));
        dst[base + 2u] = bfloat(fma(float((pw >>  8) & 0xFu), sc, bi));
        dst[base + 3u] = bfloat(fma(float((pw >> 12) & 0xFu), sc, bi));
        dst[base + 4u] = bfloat(fma(float((pw >> 16) & 0xFu), sc, bi));
        dst[base + 5u] = bfloat(fma(float((pw >> 20) & 0xFu), sc, bi));
        dst[base + 6u] = bfloat(fma(float((pw >> 24) & 0xFu), sc, bi));
        dst[base + 7u] = bfloat(fma(float((pw >> 28) & 0xFu), sc, bi));
    }
}

inline void load_affine_q3_32_bf16(
    const device uint* W_row, ushort sc_bits, ushort bi_bits,
    uint word_off, threadgroup bfloat* dst)
{
    float sc = load_bf16_u16(sc_bits);
    float bi = load_bf16_u16(bi_bits);
    uint w0 = W_row[word_off + 0u];
    uint w1 = W_row[word_off + 1u];
    uint w2 = W_row[word_off + 2u];
    #pragma unroll
    for (uint i = 0u; i < 10u; ++i) dst[i] = bfloat(fma(float((w0 >> (i * 3u)) & 7u), sc, bi));
    dst[10] = bfloat(fma(float(((w0 >> 30) | ((w1 & 1u) << 2)) & 7u), sc, bi));
    #pragma unroll
    for (uint i = 0u; i < 10u; ++i) dst[11u + i] = bfloat(fma(float((w1 >> (1u + i * 3u)) & 7u), sc, bi));
    dst[21] = bfloat(fma(float(((w1 >> 31) | ((w2 & 3u) << 1)) & 7u), sc, bi));
    #pragma unroll
    for (uint i = 0u; i < 10u; ++i) dst[22u + i] = bfloat(fma(float((w2 >> (2u + i * 3u)) & 7u), sc, bi));
}

inline void load_affine_q2_32_bf16(
    const device uint* W_row, ushort sc_bits, ushort bi_bits,
    uint word_off, threadgroup bfloat* dst)
{
    float sc = load_bf16_u16(sc_bits);
    float bi = load_bf16_u16(bi_bits);
    uint2 words = *(const device uint2*)(W_row + word_off);
    uint ws[2] = {words.x, words.y};
    #pragma unroll
    for (uint w = 0u; w < 2u; ++w) {
        uint pw = ws[w];
        uint base = w * 16u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            dst[base + j] = bfloat(fma(float((pw >> (j * 2u)) & 3u), sc, bi));
        }
    }
}

inline float2 jangt_decode_pair_fma_m4(uint state12, uint mult, float isd0, float isd1, float b0, float b1) {
    uint p = ((state12 * mult) & 0x8FFF8FFFu) | 0x30003000u;
    half2 hv = as_type<half2>(p);
    return float2(fma(float(hv.x), isd0, b0), fma(float(hv.y), isd1, b1));
}

inline void decode_jangt_32_bf16(
    const device uint* wr, uint words_per_row, uint blk16_0,
    uint k_mode, uint mult, float mu0, float mu1, float isd0, float isd1,
    threadgroup bfloat* dst)
{
    const float b0 = -mu0 * isd0;
    const float b1 = -mu1 * isd1;
    if (k_mode == 2u) {
        // Specialized K=2.0 fast path (pl=32 -> wo=0, wi=blk, constant shift=4, exact FP32 FMA!)
        uint w0 = wr[blk16_0];
        uint w1 = (blk16_0 + 1u < words_per_row) ? wr[blk16_0 + 1u] : 0u;
        uint w2 = (blk16_0 + 2u < words_per_row) ? wr[blk16_0 + 2u] : 0u;
        uint64_t bits0 = (uint64_t(w1) << 32) | uint64_t(w0);
        uint64_t bits1 = (uint64_t(w2) << 32) | uint64_t(w1);
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            float2 dv0 = jangt_decode_pair_fma_m4(uint(bits0) & 0xFFFu, mult, isd0, isd1, b0, b1);
            bits0 >>= 4u;
            dst[q * 2u + 0u] = bfloat(dv0.x);
            dst[q * 2u + 1u] = bfloat(dv0.y);
            float2 dv1 = jangt_decode_pair_fma_m4(uint(bits1) & 0xFFFu, mult, isd0, isd1, b0, b1);
            bits1 >>= 4u;
            dst[16u + q * 2u + 0u] = bfloat(dv1.x);
            dst[16u + q * 2u + 1u] = bfloat(dv1.y);
        }
        return;
    }
    uint pl = (k_mode == 0u) ? 16u : 24u;
    #pragma unroll
    for (uint sub = 0u; sub < 2u; ++sub) {
        uint blk = blk16_0 + sub;
        uint bit0 = blk * pl;
        uint wi = bit0 >> 5;
        uint wo = bit0 & 31u;
        uint w_lo = wr[wi];
        uint w_hi = (wi + 1u < words_per_row) ? wr[wi + 1u] : 0u;
        uint64_t bits = ((uint64_t(w_hi) << 32) | uint64_t(w_lo)) >> wo;
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            uint sh = (k_mode == 0u) ? 2u : ((q & 1u) ? 4u : 2u);
            float2 dv = jangt_decode_pair_fma_m4(uint(bits) & 0xFFFu, mult, isd0, isd1, b0, b1);
            bits >>= sh;
            dst[sub * 16u + q * 2u + 0u] = bfloat(dv.x);
            dst[sub * 16u + q * 2u + 1u] = bfloat(dv.y);
        }
    }
}

// ---- 6A. M5 NAX BM=16 Grouped JANGH3 Gate+Up+ClampedSwiGLU (pre-rotated H32 + LUT!) ----
kernel void nax_jangh3_grouped_gu_m4(
    const device float*        x_rot     [[buffer(0)]], // [T, K] pre-rotated H32!
    const device uint*         gu_packed [[buffer(1)]],
    const device half*         gu_scales [[buffer(2)]],
    const device MoEBucket16M4* buckets  [[buffer(3)]],
    device float*              h_out     [[buffer(4)]],
    constant JangH3MoEParamsM4& p        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 16, BN = 64, BK = 64;
    MoEBucket16M4 bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint n0 = tgid.x * uint(BN);
    if (n0 >= p.I || c == 0u) return;

    union SharedMem {
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());
    auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
    }

    const uint n_blks = p.K >> 5;
    const uint wpr = n_blks * 3u;
    const device uint* exp_w = gu_packed + uint64_t(exp_id) * uint64_t(2u * p.I) * uint64_t(wpr);
    const device half* exp_s = gu_scales + uint64_t(exp_id) * uint64_t(2u * p.I);

    uint r_a  = tid >> 3;         // 0..15
    uint c_a  = (tid & 7u) * 8u;  // 0..56 (2 float4s per thread)
    uint r_b  = tid >> 1;         // 0..63
    uint hk_b = tid & 1u;
    uint gn_r = n0 + r_b;
    bool b_in = (gn_r < p.I);

    for (uint k0 = 0u; k0 < p.K; k0 += uint(BK)) {
        threadgroup bfloat* dstA = smem.ab.As + r_a * 64u + c_a;
        if (r_a < c && k0 + c_a + 8u <= p.K) {
            const device float4* srcA = (const device float4*)(x_rot + uint64_t(bk.slots[r_a] / p.top_k) * p.K + k0 + c_a);
            float4 f0 = srcA[0], f1 = srcA[1];
            dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w);
            dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f);
        }

        uint blk = (k0 >> 5) + hk_b;
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u;
        if (b_in && blk < n_blks) {
            const device uint* rw = exp_w + uint64_t(gn_r) * wpr + blk * 3u;
            jangh3_unpack32_bf16(rw[0], rw[1], rw[2], dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (b_in && blk < n_blks) {
            const device uint* rw = exp_w + uint64_t(p.I + gn_r) * wpr + blk * 3u;
            jangh3_unpack32_bf16(rw[0], rw[1], rw[2], dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cG.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_loc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) g_loc[i] = smem.Cs[tid + i * 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    cU.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint e = tid + i * 128u;
        uint b_idx = e >> 6;
        uint gn = n0 + (e & 63u);
        if (b_idx < c && gn < p.I) {
            float gv = g_loc[i] * float(exp_s[gn]);
            float uv = smem.Cs[e] * float(exp_s[p.I + gn]);
            h_out[uint64_t(bk.slots[b_idx]) * p.I + gn] = clamped_swiglu_m4(gv, uv, p.swiglu_lim);
        }
    }
}

// ---- 6B. M5 NAX BM=16 Grouped JANGH3 Down Projection ----
kernel void nax_jangh3_grouped_dn_m4(
    const device float*        h_rot     [[buffer(0)]], // [M, I] pre-rotated H32!
    const device uint*         dn_packed [[buffer(1)]],
    const device half*         dn_scales [[buffer(2)]],
    const device MoEBucket16M4* buckets  [[buffer(3)]],
    device float*              y_out     [[buffer(4)]],
    constant JangH3MoEParamsM4& p        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 16, BN = 64, BK = 64;
    MoEBucket16M4 bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint n0 = tgid.x * uint(BN);
    if (n0 >= p.K || c == 0u) return;

    union SharedMem {
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());
    auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) cD[i] = 0.0f;
    }

    const uint n_blks = p.I >> 5;
    const uint wpr = n_blks * 3u;
    const device uint* exp_w = dn_packed + uint64_t(exp_id) * uint64_t(p.K) * uint64_t(wpr);
    const device half* exp_s = dn_scales + uint64_t(exp_id) * uint64_t(p.K);

    uint r_a  = tid >> 3;
    uint c_a  = (tid & 7u) * 8u;
    uint r_b  = tid >> 1;
    uint hk_b = tid & 1u;
    uint gn_r = n0 + r_b;
    bool b_in = (gn_r < p.K);

    for (uint k0 = 0u; k0 < p.I; k0 += uint(BK)) {
        threadgroup bfloat* dstA = smem.ab.As + r_a * 64u + c_a;
        if (r_a < c && k0 + c_a + 8u <= p.I) {
            const device float4* srcA = (const device float4*)(h_rot + uint64_t(bk.slots[r_a]) * p.I + k0 + c_a);
            float4 f0 = srcA[0], f1 = srcA[1];
            dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w);
            dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f);
        }

        uint blk = (k0 >> 5) + hk_b;
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u;
        if (b_in && blk < n_blks) {
            const device uint* rw = exp_w + uint64_t(gn_r) * wpr + blk * 3u;
            jangh3_unpack32_bf16(rw[0], rw[1], rw[2], dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cD.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint e = tid + i * 128u;
        uint b_idx = e >> 6;
        uint gn = n0 + (e & 63u);
        if (b_idx < c && gn < p.K) {
            y_out[uint64_t(bk.slots[b_idx]) * p.K + gn] = smem.Cs[e] * float(exp_s[gn]);
        }
    }
}

// ---- 6C. M5 NAX BM=16 Grouped MLX Affine Q4 / Q3 / Q2 MoE (group_size=64!) ----
#define DEFINE_NAX_AFFINE_GROUPED(SUFFIX, WPR_EXPR, WOFF_EXPR, LOAD_FN) \
kernel void nax_affine_##SUFFIX##_grouped_gu_m4( \
    const device float*        x       [[buffer(0)]], \
    const device uint*         gw      [[buffer(1)]], \
    const device ushort*       gs      [[buffer(2)]], \
    const device ushort*       gb      [[buffer(3)]], \
    const device uint*         uw      [[buffer(4)]], \
    const device ushort*       us      [[buffer(5)]], \
    const device ushort*       ub      [[buffer(6)]], \
    const device MoEBucket16M4* buckets[[buffer(7)]], \
    device float*              h_out   [[buffer(8)]], \
    constant AffineMoEParamsM4& p      [[buffer(9)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint  tid  [[thread_index_in_threadgroup]]) \
{ \
    constexpr int BM = 16, BN = 64, BK = 64; \
    MoEBucket16M4 bk = buckets[tgid.y]; \
    uint c = bk.count; \
    uint exp_id = bk.expert_id; \
    uint n0 = tgid.x * uint(BN); \
    if (n0 >= p.I || c == 0u) return; \
    union SharedMem { \
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab; \
        float Cs[BM * BN]; \
    }; \
    threadgroup SharedMem smem; \
    constexpr auto desc = matmul2d_descriptor( \
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
    matmul2d<desc, execution_simdgroups<4>> op; \
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>( \
        smem.ab.As, extents<int32_t, BK, BM>()); \
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>( \
        smem.ab.Bs, extents<int32_t, BK, BN>()); \
    auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \
    auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cG.get_capacity(); ++i) { \
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; } \
    } \
    const uint wpr = (WPR_EXPR(p.K)); \
    const uint gpr = p.K >> 6; \
    uint r_a  = tid >> 3; \
    uint c_a  = (tid & 7u) * 8u; \
    uint r_b  = tid >> 1; \
    uint hk_b = tid & 1u; \
    uint gn_r = n0 + r_b; \
    bool b_in = (gn_r < p.I); \
    uint gate_row = exp_id * (p.fused_gu ? 2u : 1u) * p.I + gn_r; \
    uint up_row   = p.fused_gu ? (gate_row + p.I) : gate_row; \
    for (uint k0 = 0u; k0 < p.K; k0 += uint(BK)) { \
        threadgroup bfloat* dstA = smem.ab.As + r_a * 64u + c_a; \
        if (r_a < c && k0 + c_a + 8u <= p.K) { \
            const device float4* srcA = (const device float4*)(x + uint64_t(bk.slots[r_a] / p.top_k) * p.K + k0 + c_a); \
            float4 f0 = srcA[0], f1 = srcA[1]; \
            dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w); \
            dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w); \
        } else { \
            for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f); \
        } \
        uint g_col = k0 >> 6; \
        uint w_off = (WOFF_EXPR(k0, hk_b)); \
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u; \
        if (b_in && k0 + hk_b * 32u + 32u <= p.K) { \
            uint gi = gate_row * gpr + g_col; \
            LOAD_FN(gw + uint64_t(gate_row) * wpr, gs[gi], gb[gi], w_off, dstB); \
        } else { \
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        op.run(tA, tB, cG); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (b_in && k0 + hk_b * 32u + 32u <= p.K) { \
            uint ui = up_row * gpr + g_col; \
            LOAD_FN(uw + uint64_t(up_row) * wpr, us[ui], ub[ui], w_off, dstB); \
        } else { \
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        op.run(tA, tB, cU); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>( \
        smem.Cs, extents<int32_t, BN, BM>()); \
    cG.store(tC); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float g_loc[8]; \
    for (uint i = 0u; i < 8u; ++i) g_loc[i] = smem.Cs[tid + i * 128u]; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    cU.store(tC); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint i = 0u; i < 8u; ++i) { \
        uint e = tid + i * 128u; \
        uint b_idx = e >> 6; \
        uint gn = n0 + (e & 63u); \
        if (b_idx < c && gn < p.I) { \
            float gv = g_loc[i], uv = smem.Cs[e]; \
            float v = p.fused_gu ? clamped_swiglu_m4(gv, uv, p.limit) \
                    : (p.limit > 0.0f ? min(silu_m4(gv), p.limit) * clamp(uv, -p.limit, p.limit) \
                                      : silu_m4(gv) * uv); \
            h_out[uint64_t(bk.slots[b_idx]) * p.I + gn] = v; \
        } \
    } \
} \
kernel void nax_affine_##SUFFIX##_grouped_dn_m4( \
    const device float*        h       [[buffer(0)]], \
    const device uint*         w       [[buffer(1)]], \
    const device ushort*       scales  [[buffer(2)]], \
    const device ushort*       biases  [[buffer(3)]], \
    const device MoEBucket16M4* buckets[[buffer(4)]], \
    device float*              y_out   [[buffer(5)]], \
    constant AffineMoEParamsM4& p      [[buffer(6)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint  tid  [[thread_index_in_threadgroup]]) \
{ \
    constexpr int BM = 16, BN = 64, BK = 64; \
    MoEBucket16M4 bk = buckets[tgid.y]; \
    uint c = bk.count; \
    uint exp_id = bk.expert_id; \
    uint n0 = tgid.x * uint(BN); \
    if (n0 >= p.K || c == 0u) return; \
    union SharedMem { \
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab; \
        float Cs[BM * BN]; \
    }; \
    threadgroup SharedMem smem; \
    constexpr auto desc = matmul2d_descriptor( \
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
    matmul2d<desc, execution_simdgroups<4>> op; \
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>( \
        smem.ab.As, extents<int32_t, BK, BM>()); \
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>( \
        smem.ab.Bs, extents<int32_t, BK, BN>()); \
    auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cD.get_capacity(); ++i) { \
        if (cD.is_valid_element(i)) cD[i] = 0.0f; \
    } \
    const uint wpr = (WPR_EXPR(p.I)); \
    const uint gpr = p.I >> 6; \
    uint r_a  = tid >> 3; \
    uint c_a  = (tid & 7u) * 8u; \
    uint r_b  = tid >> 1; \
    uint hk_b = tid & 1u; \
    uint gn_r = n0 + r_b; \
    bool b_in = (gn_r < p.K); \
    uint dn_row = exp_id * p.K + gn_r; \
    for (uint k0 = 0u; k0 < p.I; k0 += uint(BK)) { \
        threadgroup bfloat* dstA = smem.ab.As + r_a * 64u + c_a; \
        if (r_a < c && k0 + c_a + 8u <= p.I) { \
            const device float4* srcA = (const device float4*)(h + uint64_t(bk.slots[r_a]) * p.I + k0 + c_a); \
            float4 f0 = srcA[0], f1 = srcA[1]; \
            dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w); \
            dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w); \
        } else { \
            for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f); \
        } \
        uint g_col = k0 >> 6; \
        uint w_off = (WOFF_EXPR(k0, hk_b)); \
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u; \
        if (b_in && k0 + hk_b * 32u + 32u <= p.I) { \
            uint gi = dn_row * gpr + g_col; \
            LOAD_FN(w + uint64_t(dn_row) * wpr, scales[gi], biases[gi], w_off, dstB); \
        } else { \
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        op.run(tA, tB, cD); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>( \
        smem.Cs, extents<int32_t, BN, BM>()); \
    cD.store(tC); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint i = 0u; i < 8u; ++i) { \
        uint e = tid + i * 128u; \
        uint b_idx = e >> 6; \
        uint gn = n0 + (e & 63u); \
        if (b_idx < c && gn < p.K) { \
            y_out[uint64_t(bk.slots[b_idx]) * p.K + gn] = smem.Cs[e]; \
        } \
    } \
}

#define WPR_Q4(K) ((K) >> 3)
#define WOFF_Q4(k0, hk) (((k0) >> 3) + (hk) * 4u)
DEFINE_NAX_AFFINE_GROUPED(q4, WPR_Q4, WOFF_Q4, load_affine_q4_32_bf16)

#define WPR_Q3(K) (((K) >> 5) * 3u)
#define WOFF_Q3(k0, hk) ((((k0) >> 5) + (hk)) * 3u)
DEFINE_NAX_AFFINE_GROUPED(q3, WPR_Q3, WOFF_Q3, load_affine_q3_32_bf16)

#define WPR_Q2(K) ((K) >> 4)
#define WOFF_Q2(k0, hk) (((k0) >> 4) + (hk) * 2u)
DEFINE_NAX_AFFINE_GROUPED(q2, WPR_Q2, WOFF_Q2, load_affine_q2_32_bf16)

// ---- 6D. M5 NAX BM=16 Grouped JANGT15 MoE (Ling-3.3, 2x occupancy!) ----
kernel void nax_jangt_grouped_gu_m4(
    const device float*        xr_g   [[buffer(0)]],
    const device float*        xr_u   [[buffer(1)]],
    const device float*        x_raw  [[buffer(2)]],
    const device uint*         g_pack [[buffer(3)]],
    const device float*        g_sc   [[buffer(4)]],
    const device int*          g_ocol [[buffer(5)]],
    const device half*         g_wout [[buffer(6)]],
    const device uint*         u_pack [[buffer(7)]],
    const device float*        u_sc   [[buffer(8)]],
    const device int*          u_ocol [[buffer(9)]],
    const device half*         u_wout [[buffer(10)]],
    const device MoEBucket16M4* buckets[[buffer(11)]],
    device float*              h_out  [[buffer(12)]],
    constant JangTProjParamsM4& pg    [[buffer(13)]],
    constant JangTProjParamsM4& pu    [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 16, BN = 64, BK = 64;
    MoEBucket16M4 bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint n0 = tgid.x * uint(BN);
    if (n0 >= pg.N || c == 0u) return;

    union SharedMem {
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());
    auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
    }

    const device uint*  gw = g_pack + uint64_t(exp_id) * uint64_t(pg.N) * uint64_t(pg.words_per_row);
    const device float* gs = g_sc   + uint64_t(exp_id) * uint64_t(pg.N);
    const device uint*  uw = u_pack + uint64_t(exp_id) * uint64_t(pu.N) * uint64_t(pu.words_per_row);
    const device float* us = u_sc   + uint64_t(exp_id) * uint64_t(pu.N);

    uint r_a  = tid >> 3;
    uint c_a  = (tid & 7u) * 8u;
    uint r_b  = tid >> 1;
    uint hk_b = tid & 1u;
    uint gn_r = n0 + r_b;
    bool b_in = (gn_r < pg.N);

    for (uint k0 = 0u; k0 < pg.K; k0 += uint(BK)) {
        threadgroup bfloat* dstA = smem.ab.As + r_a * 64u + c_a;
        if (r_a < c && k0 + c_a + 8u <= pg.K) {
            const device float4* srcA = (const device float4*)(xr_g + uint64_t(bk.slots[r_a]) * pg.K + k0 + c_a);
            float4 f0 = srcA[0], f1 = srcA[1];
            dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w);
            dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f);
        }
        uint blk16 = (k0 >> 4) + hk_b * 2u;
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u;
        if (b_in && k0 + hk_b * 32u + 32u <= pg.K) {
            decode_jangt_32_bf16(gw + uint64_t(gn_r) * pg.words_per_row, pg.words_per_row,
                                 blk16, pg.k_mode, pg.mult, pg.mu0, pg.mu1, pg.isd0, pg.isd1, dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_a < c && k0 + c_a + 8u <= pu.K) {
            const device float4* srcA = (const device float4*)(xr_u + uint64_t(bk.slots[r_a]) * pu.K + k0 + c_a);
            float4 f0 = srcA[0], f1 = srcA[1];
            dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w);
            dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f);
        }
        if (b_in && k0 + hk_b * 32u + 32u <= pu.K) {
            decode_jangt_32_bf16(uw + uint64_t(gn_r) * pu.words_per_row, pu.words_per_row,
                                 blk16, pu.k_mode, pu.mult, pu.mu0, pu.mu1, pu.isd0, pu.isd1, dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cG.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_loc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) g_loc[i] = smem.Cs[tid + i * 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    cU.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint e = tid + i * 128u;
        uint b_idx = e >> 6;
        uint gn = n0 + (e & 63u);
        if (b_idx < c && gn < pg.N) {
            uint m = bk.slots[b_idx];
            uint tok = m / pg.top_k;
            float gv = g_loc[i] * gs[gn];
            float uv = smem.Cs[e] * us[gn];
            if (pg.n_out > 0u) {
                const device int* oc = g_ocol + uint64_t(exp_id) * uint64_t(pg.n_out);
                const device half* wo = g_wout + (uint64_t(exp_id) * uint64_t(pg.N) + uint64_t(gn)) * uint64_t(pg.n_out);
                for (uint j = 0u; j < pg.n_out; ++j) {
                    int col = oc[j];
                    if (col >= 0) gv = fma(x_raw[uint64_t(tok) * pg.K + uint(col)], float(wo[j]), gv);
                }
            }
            if (pu.n_out > 0u) {
                const device int* oc = u_ocol + uint64_t(exp_id) * uint64_t(pu.n_out);
                const device half* wo = u_wout + (uint64_t(exp_id) * uint64_t(pu.N) + uint64_t(gn)) * uint64_t(pu.n_out);
                for (uint j = 0u; j < pu.n_out; ++j) {
                    int col = oc[j];
                    if (col >= 0) uv = fma(x_raw[uint64_t(tok) * pu.K + uint(col)], float(wo[j]), uv);
                }
            }
            if (pg.swiglu_lim > 0.0f) {
                float sgv = min(silu_m4(gv), pg.swiglu_lim);
                uv = clamp(uv, -pg.swiglu_lim, pg.swiglu_lim);
                h_out[uint64_t(m) * pg.N + gn] = sgv * uv;
            } else {
                h_out[uint64_t(m) * pg.N + gn] = silu_m4(gv) * uv;
            }
        }
    }
}

kernel void nax_jangt_grouped_dn_m4(
    const device float*        xr_in  [[buffer(0)]],
    const device float*        x_raw  [[buffer(1)]],
    const device uint*         packed [[buffer(2)]],
    const device float*        scales [[buffer(3)]],
    const device int*          ocol   [[buffer(4)]],
    const device half*         wout   [[buffer(5)]],
    const device MoEBucket16M4* buckets[[buffer(6)]],
    device float*              d_out  [[buffer(7)]],
    constant JangTProjParamsM4& p     [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 16, BN = 64, BK = 64;
    MoEBucket16M4 bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint n0 = tgid.x * uint(BN);
    if (n0 >= p.N || c == 0u) return;

    union SharedMem {
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());
    auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) cD[i] = 0.0f;
    }

    const device uint*  exp_w = packed + uint64_t(exp_id) * uint64_t(p.N) * uint64_t(p.words_per_row);
    const device float* exp_s = scales + uint64_t(exp_id) * uint64_t(p.N);

    uint r_a  = tid >> 3;
    uint c_a  = (tid & 7u) * 8u;
    uint r_b  = tid >> 1;
    uint hk_b = tid & 1u;
    uint gn_r = n0 + r_b;
    bool b_in = (gn_r < p.N);

    for (uint k0 = 0u; k0 < p.K; k0 += uint(BK)) {
        threadgroup bfloat* dstA = smem.ab.As + r_a * 64u + c_a;
        if (r_a < c && k0 + c_a + 8u <= p.K) {
            const device float4* srcA = (const device float4*)(xr_in + uint64_t(bk.slots[r_a]) * p.K + k0 + c_a);
            float4 f0 = srcA[0], f1 = srcA[1];
            dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w);
            dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f);
        }
        uint blk16 = (k0 >> 4) + hk_b * 2u;
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u;
        if (b_in && k0 + hk_b * 32u + 32u <= p.K) {
            decode_jangt_32_bf16(exp_w + uint64_t(gn_r) * p.words_per_row, p.words_per_row,
                                 blk16, p.k_mode, p.mult, p.mu0, p.mu1, p.isd0, p.isd1, dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cD.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint e = tid + i * 128u;
        uint b_idx = e >> 6;
        uint gn = n0 + (e & 63u);
        if (b_idx < c && gn < p.N) {
            uint m = bk.slots[b_idx];
            float val = smem.Cs[e] * exp_s[gn];
            if (p.n_out > 0u) {
                const device int* oc = ocol + uint64_t(exp_id) * uint64_t(p.n_out);
                const device half* wo = wout + (uint64_t(exp_id) * uint64_t(p.N) + uint64_t(gn)) * uint64_t(p.n_out);
                for (uint j = 0u; j < p.n_out; ++j) {
                    int col = oc[j];
                    if (col >= 0) val = fma(x_raw[uint64_t(m) * p.K + uint(col)], float(wo[j]), val);
                }
            }
            d_out[uint64_t(m) * p.N + gn] = val;
        }
    }
}


// ============================================================================
// 7. High-Throughput BM=32 M5 NAX Grouped MoE Kernels (2x fewer weight reads!)
// Uses MoEBucket32M4 (matching moe_build_buckets32_m3, 136 bytes/bucket).
// ============================================================================
struct MoEBucket32M4 {
    uint expert_id;
    uint count;
    uint slots[32];
};

// ---- 7A. BM=32 NAX Grouped JANGH3 Gate+Up+SwiGLU ----
kernel void nax_jangh3_grouped_gu_bm32_m4(
    const device float*        x_rot     [[buffer(0)]],
    const device uint*         gu_packed [[buffer(1)]],
    const device half*         gu_scales [[buffer(2)]],
    const device MoEBucket32M4* buckets  [[buffer(3)]],
    device float*              h_out     [[buffer(4)]],
    constant JangH3MoEParamsM4& p        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 64, BK = 64;
    MoEBucket32M4 bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint n0 = tgid.x * uint(BN);
    if (n0 >= p.I || c == 0u) return;

    union SharedMem {
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());
    auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
    }

    const uint n_blks = p.K >> 5;
    const uint wpr = n_blks * 3u;
    const device uint* exp_w = gu_packed + uint64_t(exp_id) * uint64_t(2u * p.I) * uint64_t(wpr);
    const device half* exp_s = gu_scales + uint64_t(exp_id) * uint64_t(2u * p.I);

    uint r_a0 = tid >> 3;         // 0..15
    uint c_a  = (tid & 7u) * 8u;  // 0..56
    uint r_b  = tid >> 1;         // 0..63
    uint hk_b = tid & 1u;
    uint gn_r = n0 + r_b;
    bool b_in = (gn_r < p.I);

    for (uint k0 = 0u; k0 < p.K; k0 += uint(BK)) {
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint r_a = r_a0 + rr * 16u;
            threadgroup bfloat* dstA = smem.ab.As + r_a * 64u + c_a;
            if (r_a < c && k0 + c_a + 8u <= p.K) {
                const device float4* srcA = (const device float4*)(x_rot + uint64_t(bk.slots[r_a] / p.top_k) * p.K + k0 + c_a);
                float4 f0 = srcA[0], f1 = srcA[1];
                dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w);
                dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f);
            }
        }
        uint blk = (k0 >> 5) + hk_b;
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u;
        if (b_in && blk < n_blks) {
            const device uint* rw = exp_w + uint64_t(gn_r) * wpr + blk * 3u;
            jangh3_unpack32_bf16(rw[0], rw[1], rw[2], dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (b_in && blk < n_blks) {
            const device uint* rw = exp_w + uint64_t(p.I + gn_r) * wpr + blk * 3u;
            jangh3_unpack32_bf16(rw[0], rw[1], rw[2], dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cG.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_loc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) g_loc[i] = smem.Cs[tid + i * 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    cU.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint e = tid + i * 128u;
        uint b_idx = e >> 6;
        uint gn = n0 + (e & 63u);
        if (b_idx < c && gn < p.I) {
            float gv = g_loc[i] * float(exp_s[gn]);
            float uv = smem.Cs[e] * float(exp_s[p.I + gn]);
            if (p.swiglu_lim > 0.0f) {
                float sgv = min(silu_m4(gv), p.swiglu_lim);
                uv = clamp(uv, -p.swiglu_lim, p.swiglu_lim);
                h_out[uint64_t(bk.slots[b_idx]) * p.I + gn] = sgv * uv;
            } else {
                h_out[uint64_t(bk.slots[b_idx]) * p.I + gn] = silu_m4(gv) * uv;
            }
        }
    }
}

// ---- 7B. BM=32 NAX Grouped JANGH3 Down Projection ----
kernel void nax_jangh3_grouped_dn_bm32_m4(
    const device float*        h_rot     [[buffer(0)]],
    const device uint*         dn_packed [[buffer(1)]],
    const device half*         dn_scales [[buffer(2)]],
    const device MoEBucket32M4* buckets  [[buffer(3)]],
    device float*              y_out     [[buffer(4)]],
    constant JangH3MoEParamsM4& p        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 64, BK = 64;
    MoEBucket32M4 bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint n0 = tgid.x * uint(BN);
    if (n0 >= p.K || c == 0u) return;

    union SharedMem {
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());
    auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) cD[i] = 0.0f;
    }

    const uint n_blks = p.I >> 5;
    const uint wpr = n_blks * 3u;
    const device uint* exp_w = dn_packed + uint64_t(exp_id) * uint64_t(p.K) * uint64_t(wpr);
    const device half* exp_s = dn_scales + uint64_t(exp_id) * uint64_t(p.K);

    uint r_a0 = tid >> 3;
    uint c_a  = (tid & 7u) * 8u;
    uint r_b  = tid >> 1;
    uint hk_b = tid & 1u;
    uint gn_r = n0 + r_b;
    bool b_in = (gn_r < p.K);

    for (uint k0 = 0u; k0 < p.I; k0 += uint(BK)) {
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint r_a = r_a0 + rr * 16u;
            threadgroup bfloat* dstA = smem.ab.As + r_a * 64u + c_a;
            if (r_a < c && k0 + c_a + 8u <= p.I) {
                if (p.x_is_bf16 != 0u) {
                    const device ushort4* srcA = (const device ushort4*)(((const device ushort*)h_rot) + uint64_t(bk.slots[r_a]) * p.I + k0 + c_a);
                    ushort4 u0 = srcA[0], u1 = srcA[1];
                    dstA[0] = as_type<bfloat>(u0.x); dstA[1] = as_type<bfloat>(u0.y); dstA[2] = as_type<bfloat>(u0.z); dstA[3] = as_type<bfloat>(u0.w);
                    dstA[4] = as_type<bfloat>(u1.x); dstA[5] = as_type<bfloat>(u1.y); dstA[6] = as_type<bfloat>(u1.z); dstA[7] = as_type<bfloat>(u1.w);
                } else {
                    const device float4* srcA = (const device float4*)(h_rot + uint64_t(bk.slots[r_a]) * p.I + k0 + c_a);
                    float4 f0 = srcA[0], f1 = srcA[1];
                    dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w);
                    dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f);
            }
        }
        uint blk = (k0 >> 5) + hk_b;
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u;
        if (b_in && blk < n_blks) {
            const device uint* rw = exp_w + uint64_t(gn_r) * wpr + blk * 3u;
            jangh3_unpack32_bf16(rw[0], rw[1], rw[2], dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cD.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint e = tid + i * 128u;
        uint b_idx = e >> 6;
        uint gn = n0 + (e & 63u);
        if (b_idx < c && gn < p.K) {
            y_out[uint64_t(bk.slots[b_idx]) * p.K + gn] = smem.Cs[e] * float(exp_s[gn]);
        }
    }
}

// ---- 7C. BM=32 NAX Grouped JANGT Gate+Up+SwiGLU ----
kernel void nax_jangt_grouped_gu_bm32_m4(
    const device float*        xr_g   [[buffer(0)]],
    const device float*        xr_u   [[buffer(1)]],
    const device float*        x_raw  [[buffer(2)]],
    const device uint*         g_pack [[buffer(3)]],
    const device float*        g_sc   [[buffer(4)]],
    const device int*          g_ocol [[buffer(5)]],
    const device half*         g_wout [[buffer(6)]],
    const device uint*         u_pack [[buffer(7)]],
    const device float*        u_sc   [[buffer(8)]],
    const device int*          u_ocol [[buffer(9)]],
    const device half*         u_wout [[buffer(10)]],
    const device MoEBucket32M4* buckets[[buffer(11)]],
    device float*              h_out  [[buffer(12)]],
    constant JangTProjParamsM4& pg    [[buffer(13)]],
    constant JangTProjParamsM4& pu    [[buffer(14)]],
    const device float*        g_su   [[buffer(15)]],
    const device float*        u_su   [[buffer(16)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 64, BK = 64;
    MoEBucket32M4 bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint n0 = tgid.x * uint(BN);
    if (n0 >= pg.N || c == 0u) return;

    const bool g_base = ((pg.y_is_bf16 & 2u) != 0u);
    const bool u_base = ((pu.y_is_bf16 & 2u) != 0u);
    int goc[8], uoc[8];
    uint g_nout = min(pg.n_out, 8u), u_nout = min(pu.n_out, 8u);
    if (g_base) {
        const device int* oc = g_ocol + uint64_t(exp_id) * uint64_t(pg.n_out);
        for (uint j = 0u; j < g_nout; ++j) goc[j] = oc[j];
    }
    if (u_base) {
        const device int* oc = u_ocol + uint64_t(exp_id) * uint64_t(pu.n_out);
        for (uint j = 0u; j < u_nout; ++j) uoc[j] = oc[j];
    }

    union SharedMem {
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());
    auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
    }

    const device uint*  gw = g_pack + uint64_t(exp_id) * uint64_t(pg.N) * uint64_t(pg.words_per_row);
    const device float* gs = g_sc   + uint64_t(exp_id) * uint64_t(pg.N);
    const device uint*  uw = u_pack + uint64_t(exp_id) * uint64_t(pu.N) * uint64_t(pu.words_per_row);
    const device float* us = u_sc   + uint64_t(exp_id) * uint64_t(pu.N);

    uint r_a0 = tid >> 3;
    uint c_a  = (tid & 7u) * 8u;
    uint r_b  = tid >> 1;
    uint hk_b = tid & 1u;
    uint gn_r = n0 + r_b;
    bool b_in = (gn_r < pg.N);

    for (uint k0 = 0u; k0 < pg.K; k0 += uint(BK)) {
        uint blk128 = k0 & ~127u;
        uint g_hit_cnt = 0u;
        int g_hit_oc[8];
        if (g_base) {
            for (uint j = 0u; j < g_nout; ++j) {
                int oc = goc[j];
                if (oc >= 0 && (uint(oc) & ~127u) == blk128) g_hit_oc[g_hit_cnt++] = oc;
            }
        }
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint r_a = r_a0 + rr * 16u;
            threadgroup bfloat* dstA = smem.ab.As + r_a * 64u + c_a;
            if (r_a < c && k0 + c_a + 8u <= pg.K) {
                uint row_idx = g_base ? (bk.slots[r_a] / pg.top_k) : bk.slots[r_a];
                if ((pg.y_is_bf16 & 1u) != 0u) {
                    const device ushort4* srcA = (const device ushort4*)(((const device ushort*)xr_g) + uint64_t(row_idx) * pg.K + k0 + c_a);
                    ushort4 u0 = srcA[0], u1 = srcA[1];
                    if (g_hit_cnt == 0u) {
                        dstA[0] = as_type<bfloat>(u0.x); dstA[1] = as_type<bfloat>(u0.y); dstA[2] = as_type<bfloat>(u0.z); dstA[3] = as_type<bfloat>(u0.w);
                        dstA[4] = as_type<bfloat>(u1.x); dstA[5] = as_type<bfloat>(u1.y); dstA[6] = as_type<bfloat>(u1.z); dstA[7] = as_type<bfloat>(u1.w);
                    } else {
                        float vals[8] = {float(as_type<bfloat>(u0.x)), float(as_type<bfloat>(u0.y)), float(as_type<bfloat>(u0.z)), float(as_type<bfloat>(u0.w)),
                                         float(as_type<bfloat>(u1.x)), float(as_type<bfloat>(u1.y)), float(as_type<bfloat>(u1.z)), float(as_type<bfloat>(u1.w))};
                        for (uint jj = 0u; jj < g_hit_cnt; ++jj) {
                            uint oc = uint(g_hit_oc[jj]);
                            float coeff = x_raw[uint64_t(row_idx) * pg.K + oc] * g_su[oc] * 0.08838834764831845f;
                            uint oc_in = oc & 127u;
                            uint col0 = (k0 + c_a) & 127u;
                            #pragma unroll
                            for (uint e = 0u; e < 8u; ++e) {
                                float sgn = (popcount((col0 + e) & oc_in) & 1u) ? -1.0f : 1.0f;
                                vals[e] -= coeff * sgn;
                            }
                        }
                        #pragma unroll
                        for (uint e = 0u; e < 8u; ++e) dstA[e] = bfloat(vals[e]);
                    }
                } else {
                    const device float4* srcA = (const device float4*)(xr_g + uint64_t(row_idx) * pg.K + k0 + c_a);
                    float4 f0 = srcA[0], f1 = srcA[1];
                    dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w);
                    dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f);
            }
        }
        uint blk16 = (k0 >> 4) + hk_b * 2u;
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u;
        if (b_in && k0 + hk_b * 32u + 32u <= pg.K) {
            decode_jangt_32_bf16(gw + uint64_t(gn_r) * pg.words_per_row, pg.words_per_row,
                                 blk16, pg.k_mode, pg.mult, pg.mu0, pg.mu1, pg.isd0, pg.isd1, dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint u_hit_cnt = 0u;
        int u_hit_oc[8];
        if (u_base) {
            for (uint j = 0u; j < u_nout; ++j) {
                int oc = uoc[j];
                if (oc >= 0 && (uint(oc) & ~127u) == blk128) u_hit_oc[u_hit_cnt++] = oc;
            }
        }
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint r_a = r_a0 + rr * 16u;
            threadgroup bfloat* dstA = smem.ab.As + r_a * 64u + c_a;
            if (r_a < c && k0 + c_a + 8u <= pu.K) {
                uint row_idx = u_base ? (bk.slots[r_a] / pu.top_k) : bk.slots[r_a];
                if ((pu.y_is_bf16 & 1u) != 0u) {
                    const device ushort4* srcA = (const device ushort4*)(((const device ushort*)xr_u) + uint64_t(row_idx) * pu.K + k0 + c_a);
                    ushort4 u0 = srcA[0], u1 = srcA[1];
                    if (u_hit_cnt == 0u) {
                        dstA[0] = as_type<bfloat>(u0.x); dstA[1] = as_type<bfloat>(u0.y); dstA[2] = as_type<bfloat>(u0.z); dstA[3] = as_type<bfloat>(u0.w);
                        dstA[4] = as_type<bfloat>(u1.x); dstA[5] = as_type<bfloat>(u1.y); dstA[6] = as_type<bfloat>(u1.z); dstA[7] = as_type<bfloat>(u1.w);
                    } else {
                        float vals[8] = {float(as_type<bfloat>(u0.x)), float(as_type<bfloat>(u0.y)), float(as_type<bfloat>(u0.z)), float(as_type<bfloat>(u0.w)),
                                         float(as_type<bfloat>(u1.x)), float(as_type<bfloat>(u1.y)), float(as_type<bfloat>(u1.z)), float(as_type<bfloat>(u1.w))};
                        for (uint jj = 0u; jj < u_hit_cnt; ++jj) {
                            uint oc = uint(u_hit_oc[jj]);
                            float coeff = x_raw[uint64_t(row_idx) * pu.K + oc] * u_su[oc] * 0.08838834764831845f;
                            uint oc_in = oc & 127u;
                            uint col0 = (k0 + c_a) & 127u;
                            #pragma unroll
                            for (uint e = 0u; e < 8u; ++e) {
                                float sgn = (popcount((col0 + e) & oc_in) & 1u) ? -1.0f : 1.0f;
                                vals[e] -= coeff * sgn;
                            }
                        }
                        #pragma unroll
                        for (uint e = 0u; e < 8u; ++e) dstA[e] = bfloat(vals[e]);
                    }
                } else {
                    const device float4* srcA = (const device float4*)(xr_u + uint64_t(row_idx) * pu.K + k0 + c_a);
                    float4 f0 = srcA[0], f1 = srcA[1];
                    dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w);
                    dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f);
            }
        }
        if (b_in && k0 + hk_b * 32u + 32u <= pu.K) {
            decode_jangt_32_bf16(uw + uint64_t(gn_r) * pu.words_per_row, pu.words_per_row,
                                 blk16, pu.k_mode, pu.mult, pu.mu0, pu.mu1, pu.isd0, pu.isd1, dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cG.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_loc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) g_loc[i] = smem.Cs[tid + i * 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    cU.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint e = tid + i * 128u;
        uint b_idx = e >> 6;
        uint gn = n0 + (e & 63u);
        if (b_idx < c && gn < pg.N) {
            uint m = bk.slots[b_idx];
            uint tok = m / pg.top_k;
            float gv = g_loc[i] * gs[gn];
            float uv = smem.Cs[e] * us[gn];
            if (pg.n_out > 0u) {
                const device int* oc = g_ocol + uint64_t(exp_id) * uint64_t(pg.n_out);
                const device half* wo = g_wout + (uint64_t(exp_id) * uint64_t(pg.N) + uint64_t(gn)) * uint64_t(pg.n_out);
                for (uint j = 0u; j < pg.n_out; ++j) {
                    int col = oc[j];
                    if (col >= 0) gv = fma(x_raw[uint64_t(tok) * pg.K + uint(col)], float(wo[j]), gv);
                }
            }
            if (pu.n_out > 0u) {
                const device int* oc = u_ocol + uint64_t(exp_id) * uint64_t(pu.n_out);
                const device half* wo = u_wout + (uint64_t(exp_id) * uint64_t(pu.N) + uint64_t(gn)) * uint64_t(pu.n_out);
                for (uint j = 0u; j < pu.n_out; ++j) {
                    int col = oc[j];
                    if (col >= 0) uv = fma(x_raw[uint64_t(tok) * pu.K + uint(col)], float(wo[j]), uv);
                }
            }
            if (pg.swiglu_lim > 0.0f) {
                float sgv = min(silu_m4(gv), pg.swiglu_lim);
                uv = clamp(uv, -pg.swiglu_lim, pg.swiglu_lim);
                h_out[uint64_t(m) * pg.N + gn] = sgv * uv;
            } else {
                h_out[uint64_t(m) * pg.N + gn] = silu_m4(gv) * uv;
            }
        }
    }
}

// ---- 7D. BM=32 NAX Grouped JANGT Down Projection ----
kernel void nax_jangt_grouped_dn_bm32_m4(
    const device float*        xr_in  [[buffer(0)]],
    const device float*        x_raw  [[buffer(1)]],
    const device uint*         packed [[buffer(2)]],
    const device float*        scales [[buffer(3)]],
    const device int*          ocol   [[buffer(4)]],
    const device half*         wout   [[buffer(5)]],
    const device MoEBucket32M4* buckets[[buffer(6)]],
    device float*              d_out  [[buffer(7)]],
    constant JangTProjParamsM4& p     [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 64, BK = 64;
    MoEBucket32M4 bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint n0 = tgid.x * uint(BN);
    if (n0 >= p.N || c == 0u) return;

    union SharedMem {
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());
    auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) cD[i] = 0.0f;
    }

    const device uint*  exp_w = packed + uint64_t(exp_id) * uint64_t(p.N) * uint64_t(p.words_per_row);
    const device float* exp_s = scales + uint64_t(exp_id) * uint64_t(p.N);

    uint r_a0 = tid >> 3;
    uint c_a  = (tid & 7u) * 8u;
    uint r_b  = tid >> 1;
    uint hk_b = tid & 1u;
    uint gn_r = n0 + r_b;
    bool b_in = (gn_r < p.N);

    for (uint k0 = 0u; k0 < p.K; k0 += uint(BK)) {
        #pragma unroll
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint r_a = r_a0 + rr * 16u;
            threadgroup bfloat* dstA = smem.ab.As + r_a * 64u + c_a;
            if (r_a < c && k0 + c_a + 8u <= p.K) {
                const device float4* srcA = (const device float4*)(xr_in + uint64_t(bk.slots[r_a]) * p.K + k0 + c_a);
                float4 f0 = srcA[0], f1 = srcA[1];
                dstA[0] = bfloat(f0.x); dstA[1] = bfloat(f0.y); dstA[2] = bfloat(f0.z); dstA[3] = bfloat(f0.w);
                dstA[4] = bfloat(f1.x); dstA[5] = bfloat(f1.y); dstA[6] = bfloat(f1.z); dstA[7] = bfloat(f1.w);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) dstA[j] = bfloat(0.0f);
            }
        }
        uint blk16 = (k0 >> 4) + hk_b * 2u;
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u;
        if (b_in && k0 + hk_b * 32u + 32u <= p.K) {
            decode_jangt_32_bf16(exp_w + uint64_t(gn_r) * p.words_per_row, p.words_per_row,
                                 blk16, p.k_mode, p.mult, p.mu0, p.mu1, p.isd0, p.isd1, dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cD.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint e = tid + i * 128u;
        uint b_idx = e >> 6;
        uint gn = n0 + (e & 63u);
        if (b_idx < c && gn < p.N) {
            uint m = bk.slots[b_idx];
            float val = smem.Cs[e] * exp_s[gn];
            if (p.n_out > 0u) {
                const device int* oc = ocol + uint64_t(exp_id) * uint64_t(p.n_out);
                const device half* wo = wout + (uint64_t(exp_id) * uint64_t(p.N) + uint64_t(gn)) * uint64_t(p.n_out);
                for (uint j = 0u; j < p.n_out; ++j) {
                    int col = oc[j];
                    if (col >= 0) val = fma(x_raw[uint64_t(m) * p.K + uint(col)], float(wo[j]), val);
                }
            }
            d_out[uint64_t(m) * p.N + gn] = val;
        }
    }
}

// ============================================================================
// 8. High-Throughput BQ=32 M5 NAX Flash-MLA Prefill (2x less KV DRAM traffic!)
// ============================================================================
kernel void nax_mla_flash_prefill_bq32_m4(
    const device float*  q_abs          [[buffer(0)]],
    const device float*  q_full         [[buffer(1)]],
    const device ushort* cache_ckv_bf16 [[buffer(2)]],
    const device char*   cache_ckv_q8   [[buffer(3)]],
    const device float*  cache_ckv_sc   [[buffer(4)]],
    const device ushort* cache_kpe_bf16 [[buffer(5)]],
    const device float*  sink_param     [[buffer(6)]],
    device float*        out_lat        [[buffer(7)]],
    constant MlaAttnParamsM4& p         [[buffer(8)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr int BQ = 32;
    constexpr int BK = 64;
    constexpr int BD = 64;

    uint h  = tgid.x;
    uint t0 = tgid.y * uint(BQ);
    if (h >= p.H || t0 >= p.T) return;

    uint q_cnt = min(uint(BQ), p.T - t0);
    uint q_pos_min = p.q_pos0 + t0;
    uint q_pos_max = p.q_pos0 + t0 + q_cnt - 1u;

    uint k_start = 0u;
    uint k_end   = (p.use_sparse == 2u) ? p.kv_len : min(p.kv_len, q_pos_max + 1u);
    if (p.swa_window > 0u && q_pos_min + 1u > p.swa_window) {
        k_start = q_pos_min + 1u - p.swa_window;
    }

    union TileMem {
        struct {
            bfloat Qs[BQ * BD]; // 4 KB
            bfloat Ks[BK * BD]; // 8 KB
        } qk;
        float Ss[BQ * BK];      // 8 KB
    };
    threadgroup TileMem tm;
    threadgroup bfloat Ps[BQ * BK]; // 4 KB
    threadgroup float tg_m[BQ];
    threadgroup float tg_l[BQ];
    threadgroup float tg_alpha[BQ];

    if (tid < uint(BQ)) {
        tg_m[tid] = p.has_sink ? sink_param[h] : -1e30f;
        tg_l[tid] = p.has_sink ? 1.0f : 0.0f;
        tg_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, BK, BD, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, BD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, BD, BQ>, tensor_inline>(
        tm.qk.Qs, extents<int32_t, BD, BQ>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, BD, BK>, tensor_inline>(
        tm.qk.Ks, extents<int32_t, BD, BK>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, BK, BQ>, tensor_inline>(
        Ps, extents<int32_t, BK, BQ>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, BD, BK>, tensor_inline>(
        tm.qk.Ks, extents<int32_t, BD, BK>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO2 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO3 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO4 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO5 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO6 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO7 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();

    #define ZERO_CO32(cO) \
        do { \
            _Pragma("clang loop unroll(full)") \
            for (unsigned short _i = 0; _i < (cO).get_capacity(); ++_i) { \
                if ((cO).is_valid_element(_i)) (cO)[_i] = 0.0f; \
            } \
        } while (0)
    ZERO_CO32(cO0); ZERO_CO32(cO1); ZERO_CO32(cO2); ZERO_CO32(cO3);
    ZERO_CO32(cO4); ZERO_CO32(cO5); ZERO_CO32(cO6); ZERO_CO32(cO7);

    uint r_k  = tid >> 1;
    uint hk_k = (tid & 1u) * 32u;
    uint r_q0 = tid >> 3;         // 0..15
    uint c_q  = (tid & 7u) * 8u;  // 0..56

    auto load_k_tile = [&](uint k0, uint d_off) {
        uint k_pos = k0 + r_k;
        threadgroup bfloat* dst = tm.qk.Ks + r_k * 64u + hk_k;
        if (k_pos < k_end) {
            uint slot = (p.swa_window > 0u) ? (k_pos % p.max_seq) : k_pos;
            if (!p.quant_q8) {
                const device ushort4* src = (const device ushort4*)(cache_ckv_bf16 + uint64_t(slot) * 512u + d_off + hk_k);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    ushort4 u = src[j];
                    dst[j * 4u + 0u] = as_type<bfloat>(u.x);
                    dst[j * 4u + 1u] = as_type<bfloat>(u.y);
                    dst[j * 4u + 2u] = as_type<bfloat>(u.z);
                    dst[j * 4u + 3u] = as_type<bfloat>(u.w);
                }
            } else {
                float sc = cache_ckv_sc[slot];
                const device char4* src = (const device char4*)(cache_ckv_q8 + uint64_t(slot) * 512u + d_off + hk_k);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    float4 fv = float4(src[j]) * sc;
                    dst[j * 4u + 0u] = bfloat(fv.x);
                    dst[j * 4u + 1u] = bfloat(fv.y);
                    dst[j * 4u + 2u] = bfloat(fv.z);
                    dst[j * 4u + 3u] = bfloat(fv.w);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dst[j] = bfloat(0.0f);
        }
    };

    for (uint k0 = k_start; k0 < k_end; k0 += uint(BK)) {
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }

        for (uint d_off = 0u; d_off < 512u; d_off += 64u) {
            #pragma unroll
            for (uint qr = 0u; qr < 2u; ++qr) {
                uint r_q = r_q0 + qr * 16u;
                threadgroup bfloat* dstQ = tm.qk.Qs + r_q * 64u + c_q;
                if (r_q < q_cnt) {
                    const device ushort4* srcQ = (const device ushort4*)(((const device ushort*)q_abs) + (uint64_t(t0 + r_q) * p.H + h) * 512u + d_off + c_q);
                    ushort4 a = srcQ[0], b = srcQ[1];
                    dstQ[0] = as_type<bfloat>(a.x); dstQ[1] = as_type<bfloat>(a.y); dstQ[2] = as_type<bfloat>(a.z); dstQ[3] = as_type<bfloat>(a.w);
                    dstQ[4] = as_type<bfloat>(b.x); dstQ[5] = as_type<bfloat>(b.y); dstQ[6] = as_type<bfloat>(b.z); dstQ[7] = as_type<bfloat>(b.w);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) dstQ[j] = bfloat(0.0f);
                }
            }
            load_k_tile(k0, d_off);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // PE tile (64 dims)
        {
            #pragma unroll
            for (uint qr = 0u; qr < 2u; ++qr) {
                uint r_q = r_q0 + qr * 16u;
                threadgroup bfloat* dstQ = tm.qk.Qs + r_q * 64u + c_q;
                if (r_q < q_cnt) {
                    const device float4* srcQ = (const device float4*)(q_full + (uint64_t(t0 + r_q) * p.H + h) * p.q_stride + p.rope_offset + c_q);
                    float4 a = srcQ[0], b = srcQ[1];
                    dstQ[0] = bfloat(a.x); dstQ[1] = bfloat(a.y); dstQ[2] = bfloat(a.z); dstQ[3] = bfloat(a.w);
                    dstQ[4] = bfloat(b.x); dstQ[5] = bfloat(b.y); dstQ[6] = bfloat(b.z); dstQ[7] = bfloat(b.w);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) dstQ[j] = bfloat(0.0f);
                }
            }
            uint k_pos = k0 + r_k;
            threadgroup bfloat* dstK = tm.qk.Ks + r_k * 64u + hk_k;
            if (k_pos < k_end) {
                uint slot = (p.swa_window > 0u) ? (k_pos % p.max_seq) : k_pos;
                const device ushort4* srcK = (const device ushort4*)(cache_kpe_bf16 + uint64_t(slot) * 64u + hk_k);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    ushort4 u = srcK[j];
                    dstK[j * 4u + 0u] = as_type<bfloat>(u.x);
                    dstK[j * 4u + 1u] = as_type<bfloat>(u.y);
                    dstK[j * 4u + 2u] = as_type<bfloat>(u.z);
                    dstK[j * 4u + 3u] = as_type<bfloat>(u.w);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 32u; ++j) dstK[j] = bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto tS = tensor<threadgroup float, extents<int32_t, BK, BQ>, tensor_inline>(
            tm.Ss, extents<int32_t, BK, BQ>());
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint qr = 0u; qr < 2u; ++qr) {
            uint r_q = r_q0 + qr * 16u;
            uint q_pos = p.q_pos0 + t0 + r_q;
            bool q_valid = (r_q < q_cnt);
            float sc_vals[8];
            float m_part = -1e30f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint kk = c_q + j;
                uint k_pos = k0 + kk;
                bool valid = q_valid && (k_pos < k_end) &&
                             (p.use_sparse == 2u || k_pos <= q_pos) &&
                             (p.swa_window == 0u || k_pos + p.swa_window > q_pos);
                float v = valid ? (tm.Ss[r_q * 64u + kk] * p.scale) : -1e30f;
                sc_vals[j] = v;
                m_part = max(m_part, v);
            }
            m_part = max(m_part, simd_shuffle_xor(m_part, 1u));
            m_part = max(m_part, simd_shuffle_xor(m_part, 2u));
            m_part = max(m_part, simd_shuffle_xor(m_part, 4u));

            float m_old = tg_m[r_q];
            float m_new = max(m_old, m_part);
            float alpha = (m_old > -1e29f && m_new > -1e29f) ? exp(m_old - m_new) : 0.0f;

            float l_part = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint kk = c_q + j;
                float pv = (sc_vals[j] > -1e29f) ? exp(sc_vals[j] - m_new) : 0.0f;
                Ps[r_q * 64u + kk] = bfloat(pv);
                l_part += pv;
            }
            l_part += simd_shuffle_xor(l_part, 1u);
            l_part += simd_shuffle_xor(l_part, 2u);
            l_part += simd_shuffle_xor(l_part, 4u);

            if ((tid & 7u) == 0u) {
                tg_alpha[r_q] = alpha;
                tg_m[r_q] = m_new;
                tg_l[r_q] = tg_l[r_q] * alpha + l_part;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool need_rescale = false;
        for (uint _r = 0u; _r < uint(BQ); ++_r) {
            if (tg_alpha[_r] != 1.0f) { need_rescale = true; break; }
        }

        #define STEP_PV32(cO, d_off) \
            do { \
                if (need_rescale) { \
                    _Pragma("clang loop unroll(full)") \
                    for (unsigned short _i = 0; _i < (cO).get_capacity(); ++_i) { \
                        if ((cO).is_valid_element(_i)) { \
                            auto _idx = (cO).get_multidimensional_index(_i); \
                            (cO)[_i] *= tg_alpha[_idx[1]]; \
                        } \
                    } \
                } \
                load_k_tile(k0, d_off); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                op_pv.run(tP, tV, (cO)); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            } while (0)

        STEP_PV32(cO0,   0u); STEP_PV32(cO1,  64u); STEP_PV32(cO2, 128u); STEP_PV32(cO3, 192u);
        STEP_PV32(cO4, 256u); STEP_PV32(cO5, 320u); STEP_PV32(cO6, 384u); STEP_PV32(cO7, 448u);
        #undef STEP_PV32
    }
    #undef ZERO_CO32

    auto tOut = tensor<threadgroup float, extents<int32_t, BD, BQ>, tensor_inline>(
        tm.Ss, extents<int32_t, BD, BQ>());

    #define STORE_CO32(cO, d_off) \
        do { \
            (cO).store(tOut); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint _qr = 0u; _qr < 2u; ++_qr) { \
                uint r_q = r_q0 + _qr * 16u; \
                if (r_q < q_cnt) { \
                    float inv_l = (tg_l[r_q] > 0.0f) ? (1.0f / tg_l[r_q]) : 0.0f; \
                    device float* dst = out_lat + (uint64_t(t0 + r_q) * p.H + h) * 512u + (d_off) + c_q; \
                    _Pragma("unroll") \
                    for (uint _j = 0u; _j < 8u; ++_j) { \
                        dst[_j] = tm.Ss[r_q * 64u + c_q + _j] * inv_l; \
                    } \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } while (0)

    STORE_CO32(cO0,   0u); STORE_CO32(cO1,  64u); STORE_CO32(cO2, 128u); STORE_CO32(cO3, 192u);
    STORE_CO32(cO4, 256u); STORE_CO32(cO5, 320u); STORE_CO32(cO6, 384u); STORE_CO32(cO7, 448u);
    #undef STORE_CO32
}

// ---- 8B. Q-Pinned M5 NAX Flash-MLA Prefill (BQ=16, BK=64, D=512+64) ----
// Pins ALL 9 Q tiles (Q_abs[16,512] + Q_pe[16,64] = 18 KiB bfloat) in TG SRAM ONCE before for(k0)!
// Eliminates 128x (8K) to 512x (32K) redundant Q global DRAM reads + cuts cO register pressure in half!
// TG SRAM = 18 KiB (Q_sram) + 8 KiB (Ks/Ss union) + 2 KiB (Ps) + 0.2 KiB = 28.2 KiB <= 32 KiB.
// Grid: (H, ceil(T / 16), 1), TG: (128, 1, 1)
kernel void nax_mla_flash_prefill_qpin_m4(
    const device float*  q_abs          [[buffer(0)]],
    const device float*  q_full         [[buffer(1)]],
    const device ushort* cache_ckv_bf16 [[buffer(2)]],
    const device char*   cache_ckv_q8   [[buffer(3)]],
    const device float*  cache_ckv_sc   [[buffer(4)]],
    const device ushort* cache_kpe_bf16 [[buffer(5)]],
    const device float*  sink_param     [[buffer(6)]],
    device float*        out_lat        [[buffer(7)]],
    constant MlaAttnParamsM4& p         [[buffer(8)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr int BQ = 16;
    constexpr int BK = 64;
    constexpr int BD = 64;

    uint h  = tgid.x;
    uint t0 = tgid.y * uint(BQ);
    if (h >= p.H || t0 >= p.T) return;

    uint q_cnt = min(uint(BQ), p.T - t0);
    uint q_pos_min = p.q_pos0 + t0;
    uint q_pos_max = p.q_pos0 + t0 + q_cnt - 1u;

    uint k_start = 0u;
    uint k_end   = (p.use_sparse == 2u) ? p.kv_len : min(p.kv_len, q_pos_max + 1u);
    if (p.swa_window > 0u && q_pos_min + 1u > p.swa_window) {
        k_start = q_pos_min + 1u - p.swa_window;
    }

    // 18 KiB Q_sram: 8 tiles of [16, 64] for Q_abs + 1 tile of [16, 64] for Q_pe
    threadgroup bfloat Q_sram[9 * BQ * BD];
    union KVMem {
        bfloat Ks[BK * BD]; // 8 KB
        float  Ss[BQ * BK]; // 4 KB
    };
    threadgroup KVMem kv;
    threadgroup bfloat Ps[BQ * BK]; // 2 KB
    threadgroup float tg_m[BQ];
    threadgroup float tg_l[BQ];
    threadgroup float tg_alpha[BQ];

    if (tid < uint(BQ)) {
        tg_m[tid] = p.has_sink ? sink_param[h] : -1e30f;
        tg_l[tid] = p.has_sink ? 1.0f : 0.0f;
        tg_alpha[tid] = 1.0f;
    }

    uint r_q  = tid >> 3;         // 0..15
    uint c_q  = (tid & 7u) * 8u;  // 0..56
    uint r_k  = tid >> 1;         // 0..63
    uint hk_k = (tid & 1u) * 32u; // 0 or 32

    // Load Q_abs[16, 512] + Q_pe[16, 64] into SRAM ONCE!
    for (uint d_idx = 0u; d_idx < 8u; ++d_idx) {
        threadgroup bfloat* dstQ = Q_sram + d_idx * (BQ * BD) + r_q * 64u + c_q;
        if (r_q < q_cnt) {
            const device float4* srcQ = (const device float4*)(q_abs + (uint64_t(t0 + r_q) * p.H + h) * 512u + d_idx * 64u + c_q);
            float4 a = srcQ[0], b = srcQ[1];
            dstQ[0] = bfloat(a.x); dstQ[1] = bfloat(a.y); dstQ[2] = bfloat(a.z); dstQ[3] = bfloat(a.w);
            dstQ[4] = bfloat(b.x); dstQ[5] = bfloat(b.y); dstQ[6] = bfloat(b.z); dstQ[7] = bfloat(b.w);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) dstQ[j] = bfloat(0.0f);
        }
    }
    {
        threadgroup bfloat* dstQ = Q_sram + 8u * (BQ * BD) + r_q * 64u + c_q;
        if (r_q < q_cnt) {
            const device float4* srcQ = (const device float4*)(q_full + (uint64_t(t0 + r_q) * p.H + h) * p.q_stride + p.rope_offset + c_q);
            float4 a = srcQ[0], b = srcQ[1];
            dstQ[0] = bfloat(a.x); dstQ[1] = bfloat(a.y); dstQ[2] = bfloat(a.z); dstQ[3] = bfloat(a.w);
            dstQ[4] = bfloat(b.x); dstQ[5] = bfloat(b.y); dstQ[6] = bfloat(b.z); dstQ[7] = bfloat(b.w);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) dstQ[j] = bfloat(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, BK, BD, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, BD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tK = tensor<threadgroup bfloat, extents<int32_t, BD, BK>, tensor_inline>(
        kv.Ks, extents<int32_t, BD, BK>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, BK, BQ>, tensor_inline>(
        Ps, extents<int32_t, BK, BQ>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, BD, BK>, tensor_inline>(
        kv.Ks, extents<int32_t, BD, BK>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO2 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO3 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO4 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO5 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO6 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO7 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();

    #define ZERO_COQP(cO) \
        do { \
            _Pragma("clang loop unroll(full)") \
            for (unsigned short _i = 0; _i < (cO).get_capacity(); ++_i) { \
                if ((cO).is_valid_element(_i)) (cO)[_i] = 0.0f; \
            } \
        } while (0)
    ZERO_COQP(cO0); ZERO_COQP(cO1); ZERO_COQP(cO2); ZERO_COQP(cO3);
    ZERO_COQP(cO4); ZERO_COQP(cO5); ZERO_COQP(cO6); ZERO_COQP(cO7);

    auto load_k_tile = [&](uint k0, uint d_off) {
        uint k_pos = k0 + r_k;
        threadgroup bfloat* dst = kv.Ks + r_k * 64u + hk_k;
        if (k_pos < k_end) {
            uint slot = (p.swa_window > 0u) ? (k_pos % p.max_seq) : k_pos;
            if (!p.quant_q8) {
                const device ushort4* src = (const device ushort4*)(cache_ckv_bf16 + uint64_t(slot) * 512u + d_off + hk_k);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    ushort4 u = src[j];
                    dst[j * 4u + 0u] = as_type<bfloat>(u.x);
                    dst[j * 4u + 1u] = as_type<bfloat>(u.y);
                    dst[j * 4u + 2u] = as_type<bfloat>(u.z);
                    dst[j * 4u + 3u] = as_type<bfloat>(u.w);
                }
            } else {
                float sc = cache_ckv_sc[slot];
                const device char4* src = (const device char4*)(cache_ckv_q8 + uint64_t(slot) * 512u + d_off + hk_k);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    float4 fv = float4(src[j]) * sc;
                    dst[j * 4u + 0u] = bfloat(fv.x);
                    dst[j * 4u + 1u] = bfloat(fv.y);
                    dst[j * 4u + 2u] = bfloat(fv.z);
                    dst[j * 4u + 3u] = bfloat(fv.w);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dst[j] = bfloat(0.0f);
        }
    };

    for (uint k0 = k_start; k0 < k_end; k0 += uint(BK)) {
        auto tQ0 = tensor<threadgroup bfloat, extents<int32_t, BD, BQ>, tensor_inline>(
            Q_sram, extents<int32_t, BD, BQ>());
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }

        // 8 tiles of Q_abs (already in SRAM!) @ K^T
        for (uint d_idx = 0u; d_idx < 8u; ++d_idx) {
            load_k_tile(k0, d_idx * 64u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQd = tensor<threadgroup bfloat, extents<int32_t, BD, BQ>, tensor_inline>(
                Q_sram + d_idx * (BQ * BD), extents<int32_t, BD, BQ>());
            op_qk.run(tQd, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // PE tile (Q_pe already in SRAM!)
        {
            uint k_pos = k0 + r_k;
            threadgroup bfloat* dstK = kv.Ks + r_k * 64u + hk_k;
            if (k_pos < k_end) {
                uint slot = (p.swa_window > 0u) ? (k_pos % p.max_seq) : k_pos;
                const device ushort4* srcK = (const device ushort4*)(cache_kpe_bf16 + uint64_t(slot) * 64u + hk_k);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    ushort4 u = srcK[j];
                    dstK[j * 4u + 0u] = as_type<bfloat>(u.x);
                    dstK[j * 4u + 1u] = as_type<bfloat>(u.y);
                    dstK[j * 4u + 2u] = as_type<bfloat>(u.z);
                    dstK[j * 4u + 3u] = as_type<bfloat>(u.w);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 32u; ++j) dstK[j] = bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQpe = tensor<threadgroup bfloat, extents<int32_t, BD, BQ>, tensor_inline>(
                Q_sram + 8u * (BQ * BD), extents<int32_t, BD, BQ>());
            op_qk.run(tQpe, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto tS = tensor<threadgroup float, extents<int32_t, BK, BQ>, tensor_inline>(
            kv.Ss, extents<int32_t, BK, BQ>());
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint q_pos = p.q_pos0 + t0 + r_q;
            bool q_valid = (r_q < q_cnt);
            float sc_vals[8];
            float m_part = -1e30f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint kk = c_q + j;
                uint k_pos = k0 + kk;
                bool valid = q_valid && (k_pos < k_end) &&
                             (p.use_sparse == 2u || k_pos <= q_pos) &&
                             (p.swa_window == 0u || k_pos + p.swa_window > q_pos);
                float v = valid ? (kv.Ss[r_q * 64u + kk] * p.scale) : -1e30f;
                sc_vals[j] = v;
                m_part = max(m_part, v);
            }
            m_part = max(m_part, simd_shuffle_xor(m_part, 1u));
            m_part = max(m_part, simd_shuffle_xor(m_part, 2u));
            m_part = max(m_part, simd_shuffle_xor(m_part, 4u));

            float m_old = tg_m[r_q];
            float m_new = max(m_old, m_part);
            float alpha = (m_old > -1e29f && m_new > -1e29f) ? exp(m_old - m_new) : 0.0f;

            float l_part = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint kk = c_q + j;
                float pv = (sc_vals[j] > -1e29f) ? exp(sc_vals[j] - m_new) : 0.0f;
                Ps[r_q * 64u + kk] = bfloat(pv);
                l_part += pv;
            }
            l_part += simd_shuffle_xor(l_part, 1u);
            l_part += simd_shuffle_xor(l_part, 2u);
            l_part += simd_shuffle_xor(l_part, 4u);

            if ((tid & 7u) == 0u) {
                tg_alpha[r_q] = alpha;
                tg_m[r_q] = m_new;
                tg_l[r_q] = tg_l[r_q] * alpha + l_part;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #define STEP_PVQP(cO, d_off) \
            do { \
                _Pragma("clang loop unroll(full)") \
                for (unsigned short _i = 0; _i < (cO).get_capacity(); ++_i) { \
                    if ((cO).is_valid_element(_i)) { \
                        auto _idx = (cO).get_multidimensional_index(_i); \
                        (cO)[_i] *= tg_alpha[_idx[1]]; \
                    } \
                } \
                load_k_tile(k0, d_off); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                op_pv.run(tP, tV, (cO)); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            } while (0)

        STEP_PVQP(cO0,   0u); STEP_PVQP(cO1,  64u); STEP_PVQP(cO2, 128u); STEP_PVQP(cO3, 192u);
        STEP_PVQP(cO4, 256u); STEP_PVQP(cO5, 320u); STEP_PVQP(cO6, 384u); STEP_PVQP(cO7, 448u);
        #undef STEP_PVQP
    }
    #undef ZERO_COQP

    auto tOut = tensor<threadgroup float, extents<int32_t, BD, BQ>, tensor_inline>(
        kv.Ss, extents<int32_t, BD, BQ>());

    #define STORE_COQP(cO, d_off) \
        do { \
            (cO).store(tOut); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (r_q < q_cnt) { \
                float inv_l = (tg_l[r_q] > 0.0f) ? (1.0f / tg_l[r_q]) : 0.0f; \
                device float* dst = out_lat + (uint64_t(t0 + r_q) * p.H + h) * 512u + (d_off) + c_q; \
                _Pragma("unroll") \
                for (uint _j = 0u; _j < 8u; ++_j) { \
                    dst[_j] = kv.Ss[r_q * 64u + c_q + _j] * inv_l; \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } while (0)

    STORE_COQP(cO0,   0u); STORE_COQP(cO1,  64u); STORE_COQP(cO2, 128u); STORE_COQP(cO3, 192u);
    STORE_COQP(cO4, 256u); STORE_COQP(cO5, 320u); STORE_COQP(cO6, 384u); STORE_COQP(cO7, 448u);
    #undef STORE_COQP
}

// ============================================================================
// 9. BM=64 M5 NAX Grouped JANGHT MoE (64 tokens/bucket, 16 KiB TG SRAM -> 2x occupancy!)
//    Cuts expert weight DRAM reads & JANGT/JANGH3 bitstream dequantization in HALF for T >= 256!
// ============================================================================
struct MoEBucket64M4 {
    uint expert_id;
    uint count;
    uint slots[64];
};

// ---- 9A. BM=64 NAX Grouped JANGT Gate+Up+SwiGLU (supports BF16 xr_g/xr_u!) ----
kernel void nax_jangt_grouped_gu_bm64_m4(
    const device float*        xr_g   [[buffer(0)]],
    const device float*        xr_u   [[buffer(1)]],
    const device float*        x_raw  [[buffer(2)]],
    const device uint*         g_pack [[buffer(3)]],
    const device float*        g_sc   [[buffer(4)]],
    const device int*          g_ocol [[buffer(5)]],
    const device half*         g_wout [[buffer(6)]],
    const device uint*         u_pack [[buffer(7)]],
    const device float*        u_sc   [[buffer(8)]],
    const device int*          u_ocol [[buffer(9)]],
    const device half*         u_wout [[buffer(10)]],
    const device MoEBucket64M4* buckets[[buffer(11)]],
    device float*              h_out  [[buffer(12)]],
    constant JangTProjParamsM4& pg    [[buffer(13)]],
    constant JangTProjParamsM4& pu    [[buffer(14)]],
    const device float*        g_su   [[buffer(15)]],
    const device float*        u_su   [[buffer(16)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 64;
    MoEBucket64M4 bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint n0 = tgid.x * uint(BN);
    if (n0 >= pg.N || c == 0u) return;

    const bool g_base = ((pg.y_is_bf16 & 2u) != 0u);
    const bool u_base = ((pu.y_is_bf16 & 2u) != 0u);
    int goc[8], uoc[8];
    uint g_nout = min(pg.n_out, 8u), u_nout = min(pu.n_out, 8u);
    if (g_base) {
        const device int* oc = g_ocol + uint64_t(exp_id) * uint64_t(pg.n_out);
        for (uint j = 0u; j < g_nout; ++j) goc[j] = oc[j];
    }
    if (u_base) {
        const device int* oc = u_ocol + uint64_t(exp_id) * uint64_t(pu.n_out);
        for (uint j = 0u; j < u_nout; ++j) uoc[j] = oc[j];
    }

    // 16 KiB TG SRAM (As 8 KiB + Bs 8 KiB, aliased with Cs 16 KiB -> 2x occupancy on M5!)
    union SharedMem64 {
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem64 smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());
    auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
    }

    const device uint*  gw = g_pack + uint64_t(exp_id) * uint64_t(pg.N) * uint64_t(pg.words_per_row);
    const device float* gs = g_sc   + uint64_t(exp_id) * uint64_t(pg.N);
    const device uint*  uw = u_pack + uint64_t(exp_id) * uint64_t(pu.N) * uint64_t(pu.words_per_row);
    const device float* us = u_sc   + uint64_t(exp_id) * uint64_t(pu.N);

    uint r_a0 = tid >> 1;         // 0..63 (1 row per 2 threads -> 32 elems/thread!)
    uint hk_a = (tid & 1u) * 32u; // 0 or 32
    uint r_b  = tid >> 1;
    uint hk_b = tid & 1u;
    uint gn_r = n0 + r_b;
    bool b_in = (gn_r < pg.N);

    for (uint k0 = 0u; k0 < pg.K; k0 += uint(BK)) {
        uint blk128 = k0 & ~127u;
        uint g_hit_cnt = 0u;
        int g_hit_oc[8];
        if (g_base) {
            for (uint j = 0u; j < g_nout; ++j) {
                int oc = goc[j];
                if (oc >= 0 && (uint(oc) & ~127u) == blk128) g_hit_oc[g_hit_cnt++] = oc;
            }
        }
        threadgroup bfloat* dstA = smem.ab.As + r_a0 * 64u + hk_a;
        if (r_a0 < c && k0 + hk_a + 32u <= pg.K) {
            uint row_idx = g_base ? (bk.slots[r_a0] / pg.top_k) : bk.slots[r_a0];
            if ((pg.y_is_bf16 & 1u) != 0u) {
                const device ushort4* srcA = (const device ushort4*)(((const device ushort*)xr_g) + uint64_t(row_idx) * pg.K + k0 + hk_a);
                if (g_hit_cnt == 0u) {
                    #pragma unroll
                    for (uint v = 0u; v < 8u; ++v) {
                        ushort4 u = srcA[v];
                        dstA[v * 4u + 0u] = as_type<bfloat>(u.x); dstA[v * 4u + 1u] = as_type<bfloat>(u.y);
                        dstA[v * 4u + 2u] = as_type<bfloat>(u.z); dstA[v * 4u + 3u] = as_type<bfloat>(u.w);
                    }
                } else {
                    #pragma unroll
                    for (uint v = 0u; v < 8u; ++v) {
                        ushort4 u = srcA[v];
                        dstA[v * 4u + 0u] = as_type<bfloat>(u.x); dstA[v * 4u + 1u] = as_type<bfloat>(u.y);
                        dstA[v * 4u + 2u] = as_type<bfloat>(u.z); dstA[v * 4u + 3u] = as_type<bfloat>(u.w);
                    }
                    uint col0 = (k0 + hk_a) & 127u;
                    for (uint jj = 0u; jj < g_hit_cnt; ++jj) {
                        uint oc = uint(g_hit_oc[jj]);
                        float coeff = x_raw[uint64_t(row_idx) * pg.K + oc] * g_su[oc] * 0.08838834764831845f;
                        uint oc_in = oc & 127u;
                        for (uint e = 0u; e < 32u; ++e) {
                            float sgn = (popcount((col0 + e) & oc_in) & 1u) ? -1.0f : 1.0f;
                            dstA[e] = bfloat(float(dstA[e]) - coeff * sgn);
                        }
                    }
                }
            } else {
                const device float4* srcA = (const device float4*)(xr_g + uint64_t(row_idx) * pg.K + k0 + hk_a);
                #pragma unroll
                for (uint v = 0u; v < 8u; ++v) {
                    float4 f = srcA[v];
                    dstA[v * 4u + 0u] = bfloat(f.x); dstA[v * 4u + 1u] = bfloat(f.y);
                    dstA[v * 4u + 2u] = bfloat(f.z); dstA[v * 4u + 3u] = bfloat(f.w);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstA[j] = bfloat(0.0f);
        }
        uint blk16 = (k0 >> 4) + hk_b * 2u;
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u;
        if (b_in && k0 + hk_b * 32u + 32u <= pg.K) {
            decode_jangt_32_bf16(gw + uint64_t(gn_r) * pg.words_per_row, pg.words_per_row,
                                 blk16, pg.k_mode, pg.mult, pg.mu0, pg.mu1, pg.isd0, pg.isd1, dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint u_hit_cnt = 0u;
        int u_hit_oc[8];
        if (u_base) {
            for (uint j = 0u; j < u_nout; ++j) {
                int oc = uoc[j];
                if (oc >= 0 && (uint(oc) & ~127u) == blk128) u_hit_oc[u_hit_cnt++] = oc;
            }
        }
        if (r_a0 < c && k0 + hk_a + 32u <= pu.K) {
            uint row_idx = u_base ? (bk.slots[r_a0] / pu.top_k) : bk.slots[r_a0];
            if ((pu.y_is_bf16 & 1u) != 0u) {
                const device ushort4* srcA = (const device ushort4*)(((const device ushort*)xr_u) + uint64_t(row_idx) * pu.K + k0 + hk_a);
                if (u_hit_cnt == 0u) {
                    #pragma unroll
                    for (uint v = 0u; v < 8u; ++v) {
                        ushort4 u = srcA[v];
                        dstA[v * 4u + 0u] = as_type<bfloat>(u.x); dstA[v * 4u + 1u] = as_type<bfloat>(u.y);
                        dstA[v * 4u + 2u] = as_type<bfloat>(u.z); dstA[v * 4u + 3u] = as_type<bfloat>(u.w);
                    }
                } else {
                    #pragma unroll
                    for (uint v = 0u; v < 8u; ++v) {
                        ushort4 u = srcA[v];
                        dstA[v * 4u + 0u] = as_type<bfloat>(u.x); dstA[v * 4u + 1u] = as_type<bfloat>(u.y);
                        dstA[v * 4u + 2u] = as_type<bfloat>(u.z); dstA[v * 4u + 3u] = as_type<bfloat>(u.w);
                    }
                    uint col0 = (k0 + hk_a) & 127u;
                    for (uint jj = 0u; jj < u_hit_cnt; ++jj) {
                        uint oc = uint(u_hit_oc[jj]);
                        float coeff = x_raw[uint64_t(row_idx) * pu.K + oc] * u_su[oc] * 0.08838834764831845f;
                        uint oc_in = oc & 127u;
                        for (uint e = 0u; e < 32u; ++e) {
                            float sgn = (popcount((col0 + e) & oc_in) & 1u) ? -1.0f : 1.0f;
                            dstA[e] = bfloat(float(dstA[e]) - coeff * sgn);
                        }
                    }
                }
            } else {
                const device float4* srcA = (const device float4*)(xr_u + uint64_t(row_idx) * pu.K + k0 + hk_a);
                #pragma unroll
                for (uint v = 0u; v < 8u; ++v) {
                    float4 f = srcA[v];
                    dstA[v * 4u + 0u] = bfloat(f.x); dstA[v * 4u + 1u] = bfloat(f.y);
                    dstA[v * 4u + 2u] = bfloat(f.z); dstA[v * 4u + 3u] = bfloat(f.w);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstA[j] = bfloat(0.0f);
        }
        if (b_in && k0 + hk_b * 32u + 32u <= pu.K) {
            decode_jangt_32_bf16(uw + uint64_t(gn_r) * pu.words_per_row, pu.words_per_row,
                                 blk16, pu.k_mode, pu.mult, pu.mu0, pu.mu1, pu.isd0, pu.isd1, dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cG.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_loc[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) g_loc[i] = smem.Cs[tid + i * 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    cU.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        uint e = tid + i * 128u;
        uint b_idx = e >> 6;
        uint gn = n0 + (e & 63u);
        if (b_idx < c && gn < pg.N) {
            uint m = bk.slots[b_idx];
            uint tok = m / pg.top_k;
            float gv = g_loc[i] * gs[gn];
            float uv = smem.Cs[e] * us[gn];
            if (pg.n_out > 0u) {
                const device int* oc = g_ocol + uint64_t(exp_id) * uint64_t(pg.n_out);
                const device half* wo = g_wout + (uint64_t(exp_id) * uint64_t(pg.N) + uint64_t(gn)) * uint64_t(pg.n_out);
                for (uint j = 0u; j < pg.n_out; ++j) {
                    int col = oc[j];
                    if (col >= 0) gv = fma(x_raw[uint64_t(tok) * pg.K + uint(col)], float(wo[j]), gv);
                }
            }
            if (pu.n_out > 0u) {
                const device int* oc = u_ocol + uint64_t(exp_id) * uint64_t(pu.n_out);
                const device half* wo = u_wout + (uint64_t(exp_id) * uint64_t(pu.N) + uint64_t(gn)) * uint64_t(pu.n_out);
                for (uint j = 0u; j < pu.n_out; ++j) {
                    int col = oc[j];
                    if (col >= 0) uv = fma(x_raw[uint64_t(tok) * pu.K + uint(col)], float(wo[j]), uv);
                }
            }
            if (pg.swiglu_lim > 0.0f) {
                float sgv = min(silu_m4(gv), pg.swiglu_lim);
                uv = clamp(uv, -pg.swiglu_lim, pg.swiglu_lim);
                h_out[uint64_t(m) * pg.N + gn] = sgv * uv;
            } else {
                h_out[uint64_t(m) * pg.N + gn] = silu_m4(gv) * uv;
            }
        }
    }
}

// ---- 9B. BM=64 NAX Grouped JANGH3 Down Projection (supports BF16 h_rot!) ----
kernel void nax_jangh3_grouped_dn_bm64_m4(
    const device float*        h_rot     [[buffer(0)]],
    const device uint*         dn_packed [[buffer(1)]],
    const device half*         dn_scales [[buffer(2)]],
    const device MoEBucket64M4* buckets  [[buffer(3)]],
    device float*              y_out     [[buffer(4)]],
    constant JangH3MoEParamsM4& p        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 64;
    MoEBucket64M4 bk = buckets[tgid.y];
    uint c = bk.count;
    uint exp_id = bk.expert_id;
    uint n0 = tgid.x * uint(BN);
    if (n0 >= p.K || c == 0u) return;

    union SharedMem64 {
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMem64 smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());
    auto cD = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) cD[i] = 0.0f;
    }

    const uint n_blks = p.I >> 5;
    const uint wpr = n_blks * 3u;
    const device uint* exp_w = dn_packed + uint64_t(exp_id) * uint64_t(p.K) * uint64_t(wpr);
    const device half* exp_s = dn_scales + uint64_t(exp_id) * uint64_t(p.K);

    uint r_a0 = tid >> 1;
    uint hk_a = (tid & 1u) * 32u;
    uint r_b  = tid >> 1;
    uint hk_b = tid & 1u;
    uint gn_r = n0 + r_b;
    bool b_in = (gn_r < p.K);

    for (uint k0 = 0u; k0 < p.I; k0 += uint(BK)) {
        threadgroup bfloat* dstA = smem.ab.As + r_a0 * 64u + hk_a;
        if (r_a0 < c && k0 + hk_a + 32u <= p.I) {
            if (p.x_is_bf16 != 0u) {
                const device ushort4* srcA = (const device ushort4*)(((const device ushort*)h_rot) + uint64_t(bk.slots[r_a0]) * p.I + k0 + hk_a);
                #pragma unroll
                for (uint v = 0u; v < 8u; ++v) {
                    ushort4 u = srcA[v];
                    dstA[v * 4u + 0u] = as_type<bfloat>(u.x); dstA[v * 4u + 1u] = as_type<bfloat>(u.y);
                    dstA[v * 4u + 2u] = as_type<bfloat>(u.z); dstA[v * 4u + 3u] = as_type<bfloat>(u.w);
                }
            } else {
                const device float4* srcA = (const device float4*)(h_rot + uint64_t(bk.slots[r_a0]) * p.I + k0 + hk_a);
                #pragma unroll
                for (uint v = 0u; v < 8u; ++v) {
                    float4 f = srcA[v];
                    dstA[v * 4u + 0u] = bfloat(f.x); dstA[v * 4u + 1u] = bfloat(f.y);
                    dstA[v * 4u + 2u] = bfloat(f.z); dstA[v * 4u + 3u] = bfloat(f.w);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstA[j] = bfloat(0.0f);
        }
        uint blk = (k0 >> 5) + hk_b;
        threadgroup bfloat* dstB = smem.ab.Bs + r_b * 64u + hk_b * 32u;
        if (b_in && blk < n_blks) {
            const device uint* rw = exp_w + uint64_t(gn_r) * wpr + blk * 3u;
            jangh3_unpack32_bf16(rw[0], rw[1], rw[2], dstB);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cD.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        uint e = tid + i * 128u;
        uint b_idx = e >> 6;
        uint gn = n0 + (e & 63u);
        if (b_idx < c && gn < p.K) {
            y_out[uint64_t(bk.slots[b_idx]) * p.K + gn] = smem.Cs[e] * float(exp_s[gn]);
        }
    }
}

// ============================================================================
// 10. M5 NAX F32-Weight GEMM (BM=64, BN=64, BK=64, 16 KiB TG SRAM -> 2x occupancy!)
//     Accelerates FP32 MoE routers (e.g. Ling-3.3 [512, 4096] x 68 layers) by ~20x during prefill!
//     Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void nax_gemm_f32_m4(
    const device float*  A_ptr   [[buffer(0)]], // [M, K] f32
    const device float*  W_ptr   [[buffer(1)]], // [N, K] f32
    const device ushort* bias    [[buffer(2)]], // [N] optional bf16
    device float*        C_ptr   [[buffer(3)]], // [M, N] f32
    constant NaxGemmParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 64;
    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    union SharedMemF32 {
        struct { bfloat As[BM * BK]; bfloat Bs[BN * BK]; } ab;
        float Cs[BM * BN];
    };
    threadgroup SharedMemF32 smem;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.ab.As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        smem.ab.Bs, extents<int32_t, BK, BN>());
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint r_row = tid >> 1;
    uint k_sub = (tid & 1u) * 32u;
    int  gm_r  = m0 + int(r_row);
    int  gn_r  = n0 + int(r_row);
    bool a_in  = (gm_r < int(p.M));
    bool b_in  = (gn_r < int(p.N));

    for (uint k0 = 0u; k0 < p.K; k0 += uint(BK)) {
        uint gk0 = k0 + k_sub;
        threadgroup bfloat* dstA = smem.ab.As + r_row * 64u + k_sub;
        threadgroup bfloat* dstB = smem.ab.Bs + r_row * 64u + k_sub;
        if (gk0 + 32u <= p.K) {
            if (a_in) {
                const device float4* a4 = (const device float4*)(A_ptr + uint64_t(gm_r) * p.K + gk0);
                #pragma unroll
                for (uint v = 0u; v < 8u; ++v) {
                    float4 fv = a4[v];
                    dstA[v * 4u + 0u] = bfloat(fv.x); dstA[v * 4u + 1u] = bfloat(fv.y);
                    dstA[v * 4u + 2u] = bfloat(fv.z); dstA[v * 4u + 3u] = bfloat(fv.w);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 32u; ++j) dstA[j] = bfloat(0.0f);
            }
            if (b_in) {
                const device float4* b4 = (const device float4*)(W_ptr + uint64_t(gn_r) * p.K + gk0);
                #pragma unroll
                for (uint v = 0u; v < 8u; ++v) {
                    float4 fv = b4[v];
                    dstB[v * 4u + 0u] = bfloat(fv.x); dstB[v * 4u + 1u] = bfloat(fv.y);
                    dstB[v * 4u + 2u] = bfloat(fv.z); dstB[v * 4u + 3u] = bfloat(fv.w);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 32u; ++j) dstB[j] = bfloat(0.0f);
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) {
                uint gk = gk0 + j;
                dstA[j] = (a_in && gk < p.K) ? bfloat(A_ptr[uint64_t(gm_r) * p.K + gk]) : bfloat(0.0f);
                dstB[j] = (b_in && gk < p.K) ? bfloat(W_ptr[uint64_t(gn_r) * p.K + gk]) : bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < uint(BM * BN); e += 128u) {
        int r = int(e >> 6), c = int(e & 63u);
        int gm = m0 + r, gn = n0 + c;
        if (gm < int(p.M) && gn < int(p.N)) {
            float v = smem.Cs[e];
            if (p.has_bias) v += load_bf16_u16(bias[gn]);
            if (p.y_is_bf16 == 2u) C_ptr[gm * int(p.N) + gn] += v;
            else C_ptr[gm * int(p.N) + gn] = v;
        }
    }
}

// ============================================================================
// 11. Chunkwise-Parallel M5 NAX KDA Prefill (C=32, D=128)
//     Replaces 2048 sequential scalar steps with 64 chunked WY-form NAX matmul2d steps!
// ============================================================================
struct KdaChunkParamsM4 {
    uint  T;
    uint  H;
    uint  D;         // 128
    uint  n_chunks;  // ceil(T / 32)
    float scale;
};

// Stage 1: Per (chunk, head) — L2-norm q/k, cumsum log-decay G[32,128], build & invert (I+M)[32,32],
//          emit w[32,128], u[32,128], q_dec[32,128], k_end[32,128], g_end[128], attn_intra[32,32] (all bf16/f32)!
// Grid: (n_chunks, H, 1), TG: (128, 1, 1)
kernel void kda_chunk32_prep_m4(
    const device float*  q_in      [[buffer(0)]], // [T, H, 128]
    const device float*  k_in      [[buffer(1)]], // [T, H, 128]
    const device float*  v_in      [[buffer(2)]], // [T, H, 128]
    const device float*  f_in      [[buffer(3)]], // [T, H, 128]
    const device float*  b_in      [[buffer(4)]], // [T, H]
    const device float*  A_log     [[buffer(5)]], // [H]
    const device float*  dt_bias   [[buffer(6)]], // [H, 128]
    device bfloat*       w_out     [[buffer(7)]], // [n_chunks, H, 32, 128]
    device float*        u_out     [[buffer(8)]], // [n_chunks, H, 32, 128]
    device bfloat*       qdec_out  [[buffer(9)]], // [n_chunks, H, 32, 128]
    device bfloat*       kend_out  [[buffer(10)]],// [n_chunks, H, 32, 128]
    device float*        gend_out  [[buffer(11)]],// [n_chunks, H, 128]
    device bfloat*       attn_out  [[buffer(12)]],// [n_chunks, H, 32, 32]
    constant KdaChunkParamsM4& p   [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr uint C = 32u;
    uint cid = tgid.x;
    uint h   = tgid.y;
    if (cid >= p.n_chunks || h >= p.H) return;
    uint t0 = cid * C;
    uint clen = min(C, p.T - t0);
    uint sg = tid >> 5, lane = tid & 31u;

    // 20 KiB TG SRAM: k_buf[32*128] (half, 8 KiB) + q_buf[32*128] (half, 8 KiB) + M[32*32] (float, 4 KiB)
    // Plus G_cur[128] and beta_s[32], and we store G[32,128] in half (8 KiB) -> total 28.6 KiB <= 32 KiB!
    threadgroup half  k_s[C * 128u];
    threadgroup half  q_s[C * 128u];
    threadgroup half  G_s[C * 128u];
    threadgroup float M_s[C * C];
    threadgroup float beta_s[C];
    threadgroup float sg_red[4];

    float neg_exp_A = -exp(A_log[h]);
    float dt_d = dt_bias[uint64_t(h) * 128u + tid];
    float g_acc = 0.0f;

    // 1. Load & normalize q, k; compute cumulative log-decay G[i, d] (all 128 threads = 128 dims!)
    for (uint i = 0u; i < C; ++i) {
        if (i < clen) {
            uint64_t base = (uint64_t(t0 + i) * p.H + h) * 128u;
            float qv = q_in[base + tid];
            float kv = k_in[base + tid];
            float qsq = simd_sum(qv * qv);
            if (lane == 0u) sg_red[sg] = qsq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float qtot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];
            float ksq = simd_sum(kv * kv);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) sg_red[sg] = ksq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float ktot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float qn = qv * rsqrt(qtot + 1e-6f) * p.scale;
            float kn = kv * rsqrt(ktot + 1e-6f);
            float fv = f_in[base + tid] + dt_d;
            float sp = (fv > 20.0f) ? fv : log(1.0f + exp(fv));
            float lg = max(neg_exp_A * sp, -5.0f);
            g_acc += lg;

            q_s[i * 128u + tid] = half(qn);
            k_s[i * 128u + tid] = half(kn);
            G_s[i * 128u + tid] = half(g_acc);
            if (tid == 0u) {
                beta_s[i] = 1.0f / (1.0f + exp(-b_in[uint64_t(t0 + i) * p.H + h]));
            }
        } else {
            q_s[i * 128u + tid] = half(0.0f);
            k_s[i * 128u + tid] = half(0.0f);
            G_s[i * 128u + tid] = half(g_acc);
            if (tid == 0u) beta_s[i] = 0.0f;
        }
    }
    uint64_t ch_idx = uint64_t(cid) * p.H + h;
    gend_out[ch_idx * 128u + tid] = exp(g_acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Write q_dec[i, d] = q[i, d] * exp(G[i, d]) and k_end[i, d] = k[i, d] * exp(g_acc - G[i, d])
    device bfloat* qd_dst = qdec_out + ch_idx * (C * 128u);
    device bfloat* ke_dst = kend_out + ch_idx * (C * 128u);
    for (uint i = 0u; i < C; ++i) {
        float gi = float(G_s[i * 128u + tid]);
        qd_dst[i * 128u + tid] = bfloat(float(q_s[i * 128u + tid]) * exp(gi));
        ke_dst[i * 128u + tid] = bfloat(float(k_s[i * 128u + tid]) * exp(g_acc - gi));
    }

    // 3. Zero-spill NAX M[32,32] = (k_pos @ k_neg^T)*beta and attn[32,32] = (q_pos @ k_neg^T)
    //    Uses ONLY 16 KiB extra SRAM (aliased with M_s? No, use 4 KiB A_tile + 4 KiB B_tile!)
    //    We store g_mid in a single register (ZERO 32-element register arrays -> ZERO register spill!)
    float g_mid = 0.5f * g_acc;
    // Reuse M_s (4 KiB) + allocate A_tile/B_tile by reading directly from k_s/q_s/G_s into a tiny 8 KiB union!
    // Actually we already have 28.6 KiB SRAM (k_s 8K + q_s 8K + G_s 8K + M_s 4K).
    // Even cleaner: compute M[i,j] & attn[i,j] in 2 passes over d=0..63 & 64..127 using M_s (4K) + q_s/k_s!
    // Wait: we have 128 threads = 4 simdgroups, and we can compute k_pos/k_neg in-place in k_s/q_s?
    // First write bk[j] -> w_dst and bv[j] -> u_dst (temporarily!) so we need ZERO register arrays!
    device bfloat* w_dst = w_out + ch_idx * (C * 128u);
    device float*  u_dst = u_out + ch_idx * (C * 128u);
    for (uint j = 0u; j < C; ++j) {
        if (j < clen) {
            float bj = beta_s[j];
            w_dst[j * 128u + tid] = bfloat(bj * float(k_s[j * 128u + tid]) * exp(float(G_s[j * 128u + tid])));
            u_dst[j * 128u + tid] = bj * v_in[(uint64_t(t0 + j) * p.H + h) * 128u + tid];
        } else {
            w_dst[j * 128u + tid] = bfloat(0.0f);
            u_dst[j * 128u + tid] = 0.0f;
        }
    }
    // Now compute k_pos -> k_s (bfloat), q_pos -> q_s (bfloat), k_neg -> G_s (bfloat) IN-PLACE in SRAM!
    // ZERO extra SRAM, ZERO register arrays, ONLY 32 exp() per thread!
    threadgroup bfloat* kp_s = (threadgroup bfloat*)k_s;
    threadgroup bfloat* qp_s = (threadgroup bfloat*)q_s;
    threadgroup bfloat* kn_s = (threadgroup bfloat*)G_s;
    for (uint i = 0u; i < C; ++i) {
        float kv = float(k_s[i * 128u + tid]);
        float qv = float(q_s[i * 128u + tid]);
        float ep = exp(float(G_s[i * 128u + tid]) - g_mid);
        float en = 1.0f / ep;
        kp_s[i * 128u + tid] = bfloat(kv * ep);
        qp_s[i * 128u + tid] = bfloat(qv * ep);
        kn_s[i * 128u + tid] = bfloat(kv * en);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // M5 NAX matmul2d(32, 32, 128) directly on kp_s, qp_s, kn_s in SRAM (ZERO copy, ZERO spill!)
    constexpr auto desc_mm = matmul2d_descriptor(
        32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mm, execution_simdgroups<4>> op_mm;
    auto tKp = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(kp_s, extents<int32_t, 128, 32>());
    auto tQp = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(qp_s, extents<int32_t, 128, 32>());
    auto tKn = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(kn_s, extents<int32_t, 128, 32>());
    auto cM = op_mm.get_destination_cooperative_tensor<decltype(tKp), decltype(tKn), float>();
    auto cA = op_mm.get_destination_cooperative_tensor<decltype(tQp), decltype(tKn), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cM.get_capacity(); ++i) {
        if (cM.is_valid_element(i)) { cM[i] = 0.0f; cA[i] = 0.0f; }
    }
    op_mm.run(tKp, tKn, cM);
    op_mm.run(tQp, tKn, cA);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Store cA -> M_s -> write causal attn_out
    auto tC = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(M_s, extents<int32_t, 32, 32>());
    cA.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat* at_dst = attn_out + ch_idx * (C * C);
    for (uint e = tid; e < C * C; e += 128u) {
        uint i = e >> 5, j = e & 31u;
        at_dst[e] = (i < clen && j <= i) ? bfloat(M_s[e]) : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Store cM -> M_s, apply strictly lower-triangular * beta[i] + I
    cM.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < C * C; e += 128u) {
        uint i = e >> 5, j = e & 31u;
        M_s[e] = (i == j) ? 1.0f : ((i < clen && j < i) ? (M_s[e] * beta_s[i]) : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Invert unit lower-triangular (I + M)[32, 32] in-place in M_s!
    if (sg == 0u) {
        uint j = lane;
        for (uint i = 1u; i < clen; ++i) {
            float acc = 0.0f;
            if (j < i) {
                for (uint r = j; r < i; ++r) {
                    acc = fma(M_s[i * C + r], M_s[r * C + j], acc);
                }
                M_s[i * C + j] = -acc;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Compute w = W_inv @ bk and u = W_inv @ bv using M5 NAX matmul2d(32, 64, 32) — ZERO register arrays!
    //    Store W_inv (bfloat) into kp_s[32*32], load bk into qp_s[32*128], bv into kn_s[32*128]!
    for (uint e = tid; e < C * C; e += 128u) {
        kp_s[e] = bfloat(M_s[e]);
    }
    for (uint j = 0u; j < C; ++j) {
        qp_s[j * 128u + tid] = w_dst[j * 128u + tid];
        kn_s[j * 128u + tid] = bfloat(u_dst[j * 128u + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Direct 32x128 matmul via 2 NAX tiles of (32, 64, 32) -> writes final w_dst & u_dst!
    constexpr auto desc_wu = matmul2d_descriptor(
        32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_wu, execution_simdgroups<4>> op_wu;
    auto tWinv = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(kp_s, extents<int32_t, 32, 32>());
    // Pack 64-wide slice of qp_s/kn_s? Even simpler: use 2x64 strided or compute in 1 loop per thread (ZERO spill, 32 FMAs)!
    for (uint i = 0u; i < C; ++i) {
        float wv = 0.0f, uv = 0.0f;
        if (i < clen) {
            for (uint j = 0u; j <= i; ++j) {
                float aij = M_s[i * C + j];
                wv = fma(aij, float(qp_s[j * 128u + tid]), wv);
                uv = fma(aij, float(kn_s[j * 128u + tid]), uv);
            }
        }
        w_dst[i * 128u + tid] = bfloat(wv);
        u_dst[i * 128u + tid] = uv;
    }
    (void)op_wu; (void)tWinv;
}

// Stage 2: Inter-chunk state recurrence (2 V-tiles of 64 per head -> 128 TGs in parallel, ZERO mem_device barriers!)
// Grid: (2, H, 1), TG: (128, 1, 1)
kernel void kda_chunk32_state_m4(
    const device bfloat* w_in     [[buffer(0)]], // [n_chunks, H, 32, 128]
    const device float*  u_in     [[buffer(1)]], // [n_chunks, H, 32, 128]
    const device bfloat* kend_in  [[buffer(2)]], // [n_chunks, H, 32, 128]
    const device float*  gend_in  [[buffer(3)]], // [n_chunks, H, 128]
    device float*        S_state  [[buffer(4)]], // [H, 128, 128] f32 (in/out)
    device bfloat*       S_hist   [[buffer(5)]], // [n_chunks, H, 128, 128] bf16
    device bfloat*       vnew_out [[buffer(6)]], // [n_chunks, H, 32, 128] bf16
    constant KdaChunkParamsM4& p  [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint v_off = tgid.x * 64u;
    uint h     = tgid.y;
    if (h >= p.H || v_off >= 128u) return;
    constexpr int BM = 32, BN = 64, BK = 64;
    // 20 KiB TG SRAM: vn_s[32*64] (4 KiB, stays in SRAM!) + union { ab (16 KiB), Cs (16 KiB) } = 20 KiB <= 32 KiB!
    threadgroup bfloat vn_s[32 * 64];
    union StateMem {
        struct { bfloat As[64 * 64]; bfloat Bs[64 * 64]; } ab; // 16 KiB
        float Cs[64 * 64];                                     // 16 KiB
    };
    threadgroup StateMem smem;

    constexpr auto desc_ws = matmul2d_descriptor(
        BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_ws, execution_simdgroups<4>> op_ws;

    constexpr auto desc_kv = matmul2d_descriptor(
        64, 64, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_kv, execution_simdgroups<4>> op_kv;

    device float* S_h = S_state + uint64_t(h) * (128u * 128u);

    for (uint cid = 0u; cid < p.n_chunks; ++cid) {
        uint64_t ch_idx = uint64_t(cid) * p.H + h;
        const device bfloat* wc   = w_in     + ch_idx * (32u * 128u);
        const device float*  uc   = u_in     + ch_idx * (32u * 128u);
        const device bfloat* kec  = kend_in  + ch_idx * (32u * 128u);
        const device float*  gec  = gend_in  + ch_idx * 128u;
        device bfloat*       sh_c = S_hist   + ch_idx * (128u * 128u);
        device bfloat*       vn_c = vnew_out + ch_idx * (32u * 128u);

        // 1. Compute v_new[32, 64] = u - w @ S_h[:, v_off] while simultaneously saving S_h -> S_hist!
        auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
            smem.ab.As, extents<int32_t, BK, BM>());
        auto tB = tensor<threadgroup bfloat, extents<int32_t, BN, BK>, tensor_inline>(
            smem.ab.Bs, extents<int32_t, BN, BK>());
        auto cV = op_ws.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cV.get_capacity(); ++i) {
            if (cV.is_valid_element(i)) cV[i] = 0.0f;
        }
        for (uint k_off = 0u; k_off < 128u; k_off += 64u) {
            for (uint e = tid; e < 32u * 64u; e += 128u) {
                uint r = e >> 6, c = e & 63u;
                smem.ab.As[e] = wc[r * 128u + k_off + c];
            }
            for (uint e = tid; e < 64u * 64u; e += 128u) {
                uint r = e >> 6, c = e & 63u;
                uint s_idx = (k_off + r) * 128u + v_off + c;
                bfloat sb = bfloat(S_h[s_idx]);
                sh_c[s_idx] = sb;
                smem.ab.Bs[e] = sb;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_ws.run(tA, tB, cV);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tCv = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
            smem.Cs, extents<int32_t, BN, BM>());
        cV.store(tCv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < 32u * 64u; e += 128u) {
            uint r = e >> 6, c = e & 63u;
            bfloat vnb = bfloat(uc[r * 128u + v_off + c] - smem.Cs[e]);
            vn_s[e] = vnb;
            vn_c[r * 128u + v_off + c] = vnb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Update S_h[:, v_off] = diag(g_end) * S_h + k_end^T @ vn_s (2 K-tiles of 64x64, vn_s stays in SRAM!)
        auto tVn = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(
            vn_s, extents<int32_t, 64, 32>());
        for (uint k_off = 0u; k_off < 128u; k_off += 64u) {
            for (uint e = tid; e < 32u * 64u; e += 128u) {
                uint r = e >> 6, c = e & 63u;
                smem.ab.As[e] = kec[r * 128u + k_off + c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tKe = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(
                smem.ab.As, extents<int32_t, 64, 32>());
            auto cS = op_kv.get_destination_cooperative_tensor<decltype(tKe), decltype(tVn), float>();
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < cS.get_capacity(); ++i) {
                if (cS.is_valid_element(i)) cS[i] = 0.0f;
            }
            op_kv.run(tKe, tVn, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tCs = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(
                smem.Cs, extents<int32_t, 64, 64>());
            cS.store(tCs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < 64u * 64u; e += 128u) {
                uint r = e >> 6, c = e & 63u;
                uint gk = k_off + r, gv = v_off + c;
                S_h[gk * 128u + gv] = fma(S_h[gk * 128u + gv], gec[gk], smem.Cs[e]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Stage 3: Parallel chunk output y[32, 128] = q_dec[32, 128] @ S_hist[128, 128] + attn[32, 32] @ v_new[32, 128]
// Grid: (n_chunks, H, 1), TG: (128, 1, 1) -> ALL chunks x heads in parallel!
kernel void kda_chunk32_out_m4(
    const device bfloat* qdec_in  [[buffer(0)]], // [n_chunks, H, 32, 128]
    const device bfloat* S_hist   [[buffer(1)]], // [n_chunks, H, 128, 128]
    const device bfloat* attn_in  [[buffer(2)]], // [n_chunks, H, 32, 32]
    const device bfloat* vnew_in  [[buffer(3)]], // [n_chunks, H, 32, 128]
    device float*        out_y    [[buffer(4)]], // [T, H, 128]
    constant KdaChunkParamsM4& p  [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint cid = tgid.x, h = tgid.y;
    if (cid >= p.n_chunks || h >= p.H) return;
    uint t0 = cid * 32u;
    uint clen = min(32u, p.T - t0);
    uint64_t ch_idx = uint64_t(cid) * p.H + h;

    const device bfloat* qdc = qdec_in + ch_idx * (32u * 128u);
    const device bfloat* shc = S_hist  + ch_idx * (128u * 128u);
    const device bfloat* atc = attn_in + ch_idx * (32u * 32u);
    const device bfloat* vnc = vnew_in + ch_idx * (32u * 128u);

    union OutMem {
        struct { bfloat As[32 * 64]; bfloat Bs[64 * 64]; } ab;
        float Cs[32 * 64];
    };
    threadgroup OutMem smem;

    constexpr auto desc_qs = matmul2d_descriptor(
        32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_av = matmul2d_descriptor(
        32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qs, execution_simdgroups<4>> op_qs;
    matmul2d<desc_av, execution_simdgroups<4>> op_av;

    for (uint v_off = 0u; v_off < 128u; v_off += 64u) {
        auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(
            smem.ab.As, extents<int32_t, 64, 32>());
        auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
            smem.ab.Bs, extents<int32_t, 64, 64>());
        auto cY = op_qs.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cY.get_capacity(); ++i) {
            if (cY.is_valid_element(i)) cY[i] = 0.0f;
        }
        // Inter-chunk: q_dec[32, 128] @ S_hist[128, 64]
        for (uint k_off = 0u; k_off < 128u; k_off += 64u) {
            for (uint e = tid; e < 32u * 64u; e += 128u) {
                uint r = e >> 6, c = e & 63u;
                smem.ab.As[e] = qdc[r * 128u + k_off + c];
            }
            for (uint e = tid; e < 64u * 64u; e += 128u) {
                uint r = e >> 6, c = e & 63u;
                smem.ab.Bs[e] = shc[(k_off + r) * 128u + v_off + c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qs.run(tA, tB, cY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Intra-chunk: attn[32, 32] @ v_new[32, 64] (accumulate right into cY!)
        for (uint e = tid; e < 32u * 32u; e += 128u) {
            smem.ab.As[e] = atc[e];
        }
        for (uint e = tid; e < 32u * 64u; e += 128u) {
            uint r = e >> 6, c = e & 63u;
            smem.ab.Bs[e] = vnc[r * 128u + v_off + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tAt = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(
            smem.ab.As, extents<int32_t, 32, 32>());
        auto tVn = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(
            smem.ab.Bs, extents<int32_t, 64, 32>());
        op_av.run(tAt, tVn, cY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tC = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>(
            smem.Cs, extents<int32_t, 64, 32>());
        cY.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < 32u * 64u; e += 128u) {
            uint r = e >> 6, c = e & 63u;
            if (r < clen) {
                out_y[(uint64_t(t0 + r) * p.H + h) * 128u + v_off + c] = smem.Cs[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 11. Non-Absorbed BQ=64 M5 NAX FlashAttention2 MLA Prefill
//     Stage A: nax_mla_expand_kv_m4  — c_kv[k_start..k_end, 512] @ kv_b[h0..h0+H_grp]^T
//              -> K_exp[H_grp, K_span_pad, nope_dim] + V_exp[H_grp, K_span_pad, v_dim] (bf16)
//     Stage B: nax_mla_nonabs_fa2_bq64_m4 — BQ=64, BK=64 FlashAttention2 reading
//              device bfloat K_exp & V_exp directly into M5 NAX matmul2d!
// ============================================================================
struct MlaNonAbsParamsM4 {
    uint  T;
    uint  T_pad;
    uint  H;
    uint  h0;
    uint  H_grp;
    uint  nope_dim;
    uint  pe_dim;
    uint  v_dim;
    uint  kv_dim;
    uint  q_stride;
    uint  q_pos0;
    uint  kv_len;
    uint  max_seq;
    uint  swa_window;
    uint  k_start;
    uint  k_span;
    uint  k_span_pad;
    uint  quant_q8;
    uint  has_sink;
    float scale;
};

struct MlaQToBf16ParamsM4 {
    uint T;
    uint T_pad;
    uint H;
    uint q_stride;
};

// Head-major transpose & FP32->BF16 cast: q_full[T, H, q_stride] -> q_bf16[H, T_pad, q_stride]
kernel void nax_mla_q_f32_to_bf16_hm_m4(
    const device float*  q_full [[buffer(0)]],
    device bfloat*       q_bf16 [[buffer(1)]],
    constant MlaQToBf16ParamsM4& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.H || t >= p.T_pad) return;
    device bfloat* dst = q_bf16 + (uint64_t(h) * p.T_pad + t) * p.q_stride;
    if (t < p.T) {
        const device float4* src = (const device float4*)(q_full + (uint64_t(t) * p.H + h) * p.q_stride);
        uint n4 = p.q_stride >> 2;
        for (uint i = tid; i < n4; i += 64u) {
            float4 v = src[i];
            dst[i * 4u + 0u] = bfloat(v.x);
            dst[i * 4u + 1u] = bfloat(v.y);
            dst[i * 4u + 2u] = bfloat(v.z);
            dst[i * 4u + 3u] = bfloat(v.w);
        }
    } else {
        for (uint i = tid; i < p.q_stride; i += 64u) dst[i] = bfloat(0.0f);
    }
}

kernel void nax_mla_expand_kv_m4(
    const device ushort*     cache_ckv_bf16 [[buffer(0)]],
    const device char*       cache_ckv_q8   [[buffer(1)]],
    const device float*      cache_ckv_sc   [[buffer(2)]],
    device bfloat*           kv_b           [[buffer(3)]],
    device bfloat*           k_exp          [[buffer(4)]],
    device bfloat*           v_exp          [[buffer(5)]],
    constant MlaNonAbsParamsM4& p           [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 64;
    uint n0     = tgid.x * uint(BN);
    uint k_rel0 = tgid.y * uint(BM);
    uint hl     = tgid.z;
    uint h      = p.h0 + hl;
    uint nv_dim = p.nope_dim + p.v_dim;
    if (n0 >= nv_dim || k_rel0 >= p.k_span_pad || hl >= p.H_grp || h >= p.H) return;

    device bfloat* W_h = kv_b + uint64_t(h) * uint64_t(nv_dim) * uint64_t(p.kv_dim);
    auto B = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        W_h, dextents<int32_t, 2>(int(p.kv_dim), int(nv_dim)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    union ExpMem {
        bfloat As[BM * BK]; // 8 KiB
        float  Cs[BM * BN]; // 16 KiB
    };
    threadgroup ExpMem smem;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        smem.As, extents<int32_t, BK, BM>());
    auto mB0 = B.slice(0, int(n0));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(mB0), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint r_a  = tid >> 1;         // 0..63
    uint c_a0 = (tid & 1u) * 32u; // 0 or 32
    uint k_rel = k_rel0 + r_a;
    bool k_in = (k_rel < p.k_span);
    uint k_pos = p.k_start + k_rel;
    uint slot = (p.swa_window > 0u) ? (k_pos % p.max_seq) : k_pos;

    for (uint d_off = 0u; d_off < p.kv_dim; d_off += uint(BK)) {
        threadgroup bfloat* dstA = smem.As + r_a * 64u + c_a0;
        if (k_in) {
            if (!p.quant_q8) {
                const device ushort4* src = (const device ushort4*)(cache_ckv_bf16 + uint64_t(slot) * p.kv_dim + d_off + c_a0);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    ushort4 u = src[j];
                    dstA[j * 4u + 0u] = as_type<bfloat>(u.x);
                    dstA[j * 4u + 1u] = as_type<bfloat>(u.y);
                    dstA[j * 4u + 2u] = as_type<bfloat>(u.z);
                    dstA[j * 4u + 3u] = as_type<bfloat>(u.w);
                }
            } else {
                float sc = cache_ckv_sc[slot];
                const device char4* src = (const device char4*)(cache_ckv_q8 + uint64_t(slot) * p.kv_dim + d_off + c_a0);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    float4 fv = float4(src[j]) * sc;
                    dstA[j * 4u + 0u] = bfloat(fv.x);
                    dstA[j * 4u + 1u] = bfloat(fv.y);
                    dstA[j * 4u + 2u] = bfloat(fv.z);
                    dstA[j * 4u + 3u] = bfloat(fv.w);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dstA[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mB = B.slice(int(d_off), int(n0));
        op.run(tA, mB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
        smem.Cs, extents<int32_t, BN, BM>());
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n0 < p.nope_dim) {
        device bfloat* dst = k_exp + (uint64_t(hl) * p.k_span_pad + k_rel) * p.nope_dim + n0 + c_a0;
        const threadgroup float* src = smem.Cs + r_a * 64u + c_a0;
        if (k_in) {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dst[j] = bfloat(src[j]);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dst[j] = bfloat(0.0f);
        }
    } else {
        uint v_off = n0 - p.nope_dim;
        device bfloat* dst = v_exp + (uint64_t(hl) * p.k_span_pad + k_rel) * p.v_dim + v_off + c_a0;
        const threadgroup float* src = smem.Cs + r_a * 64u + c_a0;
        if (k_in) {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dst[j] = bfloat(src[j]);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) dst[j] = bfloat(0.0f);
        }
    }
}

kernel void nax_mla_nonabs_fa2_bq64_m4(
    device bfloat*           q_bf16         [[buffer(0)]], // [H, T_pad, q_stride]
    device bfloat*           k_exp          [[buffer(1)]], // [H_grp, k_span_pad, nope_dim]
    device bfloat*           v_exp          [[buffer(2)]], // [H_grp, k_span_pad, v_dim]
    device bfloat*           cache_kpe_bf16 [[buffer(3)]], // [max_seq, 64]
    const device float*      sink_param     [[buffer(4)]], // [H]
    device float*            out            [[buffer(5)]], // [T, H, v_dim]
    constant MlaNonAbsParamsM4& p           [[buffer(6)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr int BQ = 64, BK = 64, BD = 64;
    uint hl = tgid.x;
    uint h  = p.h0 + hl;
    uint t0 = tgid.y * uint(BQ);
    if (hl >= p.H_grp || h >= p.H || t0 >= p.T) return;

    uint q_cnt = min(uint(BQ), p.T - t0);
    uint q_pos_min = p.q_pos0 + t0;
    uint q_pos_max = p.q_pos0 + t0 + q_cnt - 1u;

    uint blk_k_start = (p.swa_window > 0u && q_pos_min + 1u > p.swa_window)
                       ? (q_pos_min + 1u - p.swa_window) : 0u;
    if (blk_k_start < p.k_start) blk_k_start = p.k_start;
    uint k_rel_start = (blk_k_start - p.k_start) & ~63u;
    uint blk_k_end   = min(p.kv_len, q_pos_max + 1u);
    uint k_rel_end   = (blk_k_end > p.k_start) ? (blk_k_end - p.k_start) : 0u;

    union TileMem64 {
        bfloat Kpe[BK * BD]; // 8 KiB (only used for rare tail k0 + 64 > max_seq)
        float  Ss[BQ * BK];  // 16 KiB
    };
    threadgroup TileMem64 tm;
    threadgroup bfloat Ps[BQ * BK]; // 8 KiB
    threadgroup float tg_m[BQ];
    threadgroup float tg_l[BQ];
    threadgroup float tg_alpha[BQ];

    if (tid < uint(BQ)) {
        tg_m[tid] = p.has_sink ? sink_param[h] : -1e30f;
        tg_l[tid] = p.has_sink ? 1.0f : 0.0f;
        tg_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* Q_h = q_bf16 + uint64_t(h)  * uint64_t(p.T_pad)      * uint64_t(p.q_stride);
    device bfloat* K_h = k_exp  + uint64_t(hl) * uint64_t(p.k_span_pad) * uint64_t(p.nope_dim);
    device bfloat* V_h = v_exp  + uint64_t(hl) * uint64_t(p.k_span_pad) * uint64_t(p.v_dim);
    auto mQ   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        Q_h, dextents<int32_t, 2>(int(p.q_stride), int(p.T_pad)));
    auto mK   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        K_h, dextents<int32_t, 2>(int(p.nope_dim), int(p.k_span_pad)));
    auto mV   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        V_h, dextents<int32_t, 2>(int(p.v_dim), int(p.k_span_pad)));
    auto mKpe = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        cache_kpe_bf16, dextents<int32_t, 2>(64, int(p.max_seq)));

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, BK, BD, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, BD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tKpe = tensor<threadgroup bfloat, extents<int32_t, BD, BK>, tensor_inline>(
        tm.Kpe, extents<int32_t, BD, BK>());
    auto tP   = tensor<threadgroup bfloat, extents<int32_t, BK, BQ>, tensor_inline>(
        Ps, extents<int32_t, BK, BQ>());

    auto mV0 = mV.slice(0, 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
    auto cO2 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();
    auto cO3 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(mV0), float>();

    #define ZERO_CO64(cO) \
        do { \
            _Pragma("clang loop unroll(full)") \
            for (unsigned short _i = 0; _i < (cO).get_capacity(); ++_i) { \
                if ((cO).is_valid_element(_i)) (cO)[_i] = 0.0f; \
            } \
        } while (0)
    ZERO_CO64(cO0); ZERO_CO64(cO1); ZERO_CO64(cO2); ZERO_CO64(cO3);

    uint r_t  = tid >> 1;         // 0..63 (1 row per 2 threads -> 32 elems/thread!)
    uint c_t0 = (tid & 1u) * 32u; // 0 or 32

    auto sQ0 = mQ.slice(0, int(t0));
    auto sQp = mQ.slice(int(p.nope_dim), int(t0));

    for (uint k_rel = k_rel_start; k_rel < k_rel_end; k_rel += uint(BK)) {
        uint k0 = p.k_start + k_rel;
        auto sK0 = mK.slice(0, int(k_rel));
        auto cS = op_qk.get_destination_cooperative_tensor<decltype(sQ0), decltype(sK0), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }

        // ZERO-BARRIER, ZERO-TG-COPY Q @ K^T: Q_nope @ K_nope^T + Q_pe @ K_pe^T directly from device bfloat!
        op_qk.run(sQ0, sK0, cS);
        if (p.nope_dim > 64u)  { auto sQ1 = mQ.slice(64,  int(t0)); auto sK1 = mK.slice(64,  int(k_rel)); op_qk.run(sQ1, sK1, cS); }
        if (p.nope_dim > 128u) { auto sQ2 = mQ.slice(128, int(t0)); auto sK2 = mK.slice(128, int(k_rel)); op_qk.run(sQ2, sK2, cS); }
        if (p.nope_dim > 192u) { auto sQ3 = mQ.slice(192, int(t0)); auto sK3 = mK.slice(192, int(k_rel)); op_qk.run(sQ3, sK3, cS); }

        if (k0 + uint(BK) <= p.max_seq) {
            auto sKp = mKpe.slice(0, int(k0));
            op_qk.run(sQp, sKp, cS);
        } else {
            uint k_pos = k0 + r_t;
            threadgroup bfloat* dstK = tm.Kpe + r_t * 64u + c_t0;
            if (k_pos < blk_k_end) {
                uint slot = (p.swa_window > 0u) ? (k_pos % p.max_seq) : k_pos;
                const device ushort4* srcK = (const device ushort4*)(((const device ushort*)cache_kpe_bf16) + uint64_t(slot) * 64u + c_t0);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    ushort4 u = srcK[j];
                    dstK[j * 4u + 0u] = as_type<bfloat>(u.x);
                    dstK[j * 4u + 1u] = as_type<bfloat>(u.y);
                    dstK[j * 4u + 2u] = as_type<bfloat>(u.z);
                    dstK[j * 4u + 3u] = as_type<bfloat>(u.w);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 32u; ++j) dstK[j] = bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(sQp, tKpe, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto tS = tensor<threadgroup float, extents<int32_t, BK, BQ>, tensor_inline>(
            tm.Ss, extents<int32_t, BK, BQ>());
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax: 2 threads per row (32 cols/thread, 1 simd_shuffle_xor!)
        {
            uint q_pos = p.q_pos0 + t0 + r_t;
            bool q_valid = (r_t < q_cnt);
            float sc_vals[32];
            float m_part = -1e30f;
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) {
                uint kk = c_t0 + j;
                uint k_pos = k0 + kk;
                bool valid = q_valid && (k_pos < blk_k_end) && (k_pos <= q_pos) &&
                             (p.swa_window == 0u || k_pos + p.swa_window > q_pos);
                float v = valid ? (tm.Ss[r_t * 64u + kk] * p.scale) : -1e30f;
                sc_vals[j] = v;
                m_part = max(m_part, v);
            }
            m_part = max(m_part, simd_shuffle_xor(m_part, 1u));

            float m_old = tg_m[r_t];
            float m_new = max(m_old, m_part);
            float alpha = (m_old > -1e29f && m_new > -1e29f) ? exp(m_old - m_new) : 0.0f;

            float l_part = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) {
                uint kk = c_t0 + j;
                float pv = (sc_vals[j] > -1e29f) ? exp(sc_vals[j] - m_new) : 0.0f;
                Ps[r_t * 64u + kk] = bfloat(pv);
                l_part += pv;
            }
            l_part += simd_shuffle_xor(l_part, 1u);

            if ((tid & 1u) == 0u) {
                tg_alpha[r_t] = alpha;
                tg_m[r_t] = m_new;
                tg_l[r_t] = tg_l[r_t] * alpha + l_part;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool need_rescale = false;
        for (uint _r = 0u; _r < uint(BQ); ++_r) {
            if (tg_alpha[_r] != 1.0f) { need_rescale = true; break; }
        }

        #define RESCALE_CO64(cO) \
            do { \
                _Pragma("clang loop unroll(full)") \
                for (unsigned short _i = 0; _i < (cO).get_capacity(); ++_i) { \
                    if ((cO).is_valid_element(_i)) { \
                        auto _idx = (cO).get_multidimensional_index(_i); \
                        (cO)[_i] *= tg_alpha[_idx[1]]; \
                    } \
                } \
            } while (0)

        if (need_rescale) {
            RESCALE_CO64(cO0);
            if (p.v_dim > 64u)  RESCALE_CO64(cO1);
            if (p.v_dim > 128u) RESCALE_CO64(cO2);
            if (p.v_dim > 192u) RESCALE_CO64(cO3);
        }
        #undef RESCALE_CO64

        // P @ V directly from device bfloat V_exp — ZERO barriers between tiles!
        { auto sV0 = mV.slice(0,   int(k_rel)); op_pv.run(tP, sV0, cO0); }
        if (p.v_dim > 64u)  { auto sV1 = mV.slice(64,  int(k_rel)); op_pv.run(tP, sV1, cO1); }
        if (p.v_dim > 128u) { auto sV2 = mV.slice(128, int(k_rel)); op_pv.run(tP, sV2, cO2); }
        if (p.v_dim > 192u) { auto sV3 = mV.slice(192, int(k_rel)); op_pv.run(tP, sV3, cO3); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef ZERO_CO64

    auto tOut = tensor<threadgroup float, extents<int32_t, BD, BQ>, tensor_inline>(
        tm.Ss, extents<int32_t, BD, BQ>());

    #define STORE_CO64(cO, d_off) \
        do { \
            (cO).store(tOut); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (r_t < q_cnt) { \
                float inv_l = (tg_l[r_t] > 0.0f) ? (1.0f / tg_l[r_t]) : 0.0f; \
                device float* dst = out + (uint64_t(t0 + r_t) * p.H + h) * p.v_dim + (d_off) + c_t0; \
                const threadgroup float* src = tm.Ss + r_t * 64u + c_t0; \
                _Pragma("unroll") \
                for (uint _j = 0u; _j < 32u; ++_j) { \
                    dst[_j] = src[_j] * inv_l; \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } while (0)

    STORE_CO64(cO0,   0u);
    if (p.v_dim > 64u)  STORE_CO64(cO1,  64u);
    if (p.v_dim > 128u) STORE_CO64(cO2, 128u);
    if (p.v_dim > 192u) STORE_CO64(cO3, 192u);
    #undef STORE_CO64
}
